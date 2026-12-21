// lokinfer-server engine (include/lokinfer/server/engine.h).
#include "lokinfer/server/engine.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include "lokinfer/text/stop.h"

namespace lk::server {

using text::Finish;
using text::OutputEvent;

ServeEngine::ServeEngine(std::shared_ptr<Model> model, EngineOptions opts) : model_(std::move(model)), opts_(opts) {
  opts_.slots = std::max(1, opts_.slots);
  for (int i = 0; i < opts_.slots; ++i) slots_.push_back(model_->newSlot());
  lastUsed_.assign(slots_.size(), 0);
  slotUser_.assign(slots_.size(), {});
  slotCached_.assign(slots_.size(), 0);
  slotPrompt_.assign(slots_.size(), 0);
  busy_.assign(slots_.size(), 0);
  if (const char* t = std::getenv("LOKINFER_SERVER_TRACE"); t && *t) trace_ = std::fopen(t, "w");
  thread_ = std::thread([this] { loop(); });
}

ServeEngine::~ServeEngine() { shutdown(); }

void ServeEngine::shutdown() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
    for (auto& j : queue_) j->cancel.store(true);
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
  if (trace_) {
    std::fclose(trace_);
    trace_ = nullptr;
  }
}

bool ServeEngine::submit(const std::shared_ptr<Job>& job) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_ || static_cast<int>(queue_.size()) + running_ >= opts_.maxQueue) return false;
    job->submitNs = text::nowNs();
    queue_.push_back(job);
  }
  cv_.notify_one();
  return true;
}

EngineStats ServeEngine::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  EngineStats s;
  s.queued = static_cast<int>(queue_.size());
  s.running = running_;
  s.completed = completed_;
  s.cancelled = cancelled_;
  s.failed = failed_;
  for (size_t i = 0; i < slots_.size(); ++i) s.slots.push_back({slotCached_[i], lastUsed_[i], slotUser_[i]});
  s.cancels.assign(cancels_.begin(), cancels_.end());
  return s;
}

SlotChoice ServeEngine::chooseSlot(const Job& job) const {
  const int n = static_cast<int>(slots_.size());
  if (!job.user.empty())
    for (int i = 0; i < n; ++i)
      if (!busy_[i] && slotUser_[i] == job.user) return {i};
  const double P = static_cast<double>(job.promptIds.size());
  std::vector<size_t> reuse(static_cast<size_t>(n), 0);
  int best = -1, bestIdle = -1;  // the longest reusable prefix: any slot (a copy source) / an idle one (a target)
  if (job.cachePrompt)
    for (int i = 0; i < n; ++i) {
      reuse[i] = slots_[i]->reusablePrefix(job.promptIds);
      if (reuse[i] > 0 && (best < 0 || reuse[i] > reuse[best])) best = i;
      if (!busy_[i] && reuse[i] > 0 && (bestIdle < 0 || reuse[i] > reuse[bestIdle])) bestIdle = i;
    }
  const auto similar = [&](int i) { return i >= 0 && static_cast<double>(reuse[i]) >= opts_.minReuseFraction * P; };
  // warm: the prompt diverges from the slot only in its last request's generation-prompt tail or later (a template
  // that renders the generation prompt differently from the same turn in history: Gemma 4's empty thought channel)
  if (similar(bestIdle) && reuse[bestIdle] + static_cast<size_t>(std::max(0, opts_.warmTailIds)) >=
                              std::min(slotPrompt_[bestIdle], slots_[bestIdle]->cachedTokens()))
    return {bestIdle};
  // cold: an empty idle slot (the shared prefix copied in), else the similar idle slot (reused in place), else the
  // least recently used idle one
  int target = -1;
  for (int i = 0; i < n && target < 0; ++i)
    if (!busy_[i] && slots_[i]->cachedTokens() == 0) target = i;
  if (target < 0 && similar(bestIdle)) target = bestIdle;
  if (target < 0)
    for (int i = 0; i < n; ++i)
      if (!busy_[i] && (target < 0 || lastUsed_[i] < lastUsed_[target])) target = i;
  if (target < 0) return {-1};  // every slot is busy
  SlotChoice c{target};
  if (similar(best) && best != target && reuse[best] > reuse[target]) c.copyFrom = best, c.copyTokens = reuse[best];
  return c;
}

namespace {

void post(Job& job, std::vector<OutputEvent>& evs) {
  if (evs.empty()) return;
  const uint64_t t = text::nowNs();
  {
    std::lock_guard<std::mutex> lk(job.mu);
    for (auto& e : evs) job.events.push_back({std::move(e), t});
  }
  job.cv.notify_one();
  evs.clear();
}

}  // namespace

// A job on its slot: the parser / stop-string state and the slot request (alive until the slot is done).
struct ServeEngine::Active {
  std::shared_ptr<Job> job;
  int slot = -1;
  std::unique_ptr<text::OutputParser> parser;
  std::unique_ptr<text::StopMatcher> stopper;
  std::vector<OutputEvent> evs, outEvs;
  bool stopString = false;
  bool begun = false;  // the slot's generation started (beginPrefill)
  SlotRequest req;

  // content goes through the stop strings; any other event releases what they hold (a match cannot span it)
  void route() {
    for (auto& e : evs) {
      if (stopString) break;
      if (!stopper) {
        outEvs.push_back(std::move(e));
        continue;
      }
      if (e.kind == OutputEvent::Kind::Content) {
        std::string t = stopper->feed(e.text);
        if (!t.empty()) outEvs.push_back({OutputEvent::Kind::Content, -1, std::move(t)});
        if (stopper->done()) stopString = true;
      } else {
        std::string held = stopper->finish();
        if (!held.empty()) outEvs.push_back({OutputEvent::Kind::Content, -1, std::move(held)});
        stopper = std::make_unique<text::StopMatcher>(job->stop);
        outEvs.push_back(std::move(e));
      }
    }
    evs.clear();
  }
};

bool ServeEngine::start(const std::shared_ptr<Job>& jp) {
  Job& job = *jp;
  const ModelInfo& info = model_->info();
  if (job.cancel.load()) {  // the client left while queued
    job.startNs = text::nowNs();
    std::lock_guard<std::mutex> lk(job.mu);
    job.cancelled = job.done = true;
    job.endNs = text::nowNs();
    job.cv.notify_all();
    std::lock_guard<std::mutex> lk2(mu_);
    ++cancelled_;
    return true;
  }
  const SlotChoice choice = chooseSlot(job);
  if (choice.slot < 0) return false;
  job.startNs = text::nowNs();
  const int s = choice.slot;
  job.slot = s;
  {
    std::lock_guard<std::mutex> lk(mu_);
    busy_[s] = 1;
    ++running_;
  }
  {
    std::lock_guard<std::mutex> lk(job.mu);
    job.started = true;
  }
  job.cv.notify_one();

  auto a = std::make_unique<Active>();
  Active& A = *a;
  A.job = jp;
  A.slot = s;
  A.parser = std::make_unique<text::OutputParser>(info.output, model_->vocab(), job.promptIds, job.parseTools);
  A.parser->holdToolCalls(opts_.holdToolCalls);
  if (!job.stop.empty()) A.stopper = std::make_unique<text::StopMatcher>(job.stop);
  SlotRequest& req = A.req;
  req.promptIds = job.promptIds;
  req.messages = &job.messages;
  req.maxTokens = job.maxTokens;
  req.ignoreEos = job.ignoreEos;
  req.keepCache = job.cachePrompt;
  req.temperature = job.temperature;
  req.topP = job.topP;
  req.minP = job.minP;
  req.topK = job.topK;
  req.seed = job.seed;
  req.cancel = &job.cancel;
  req.onToken = [&A, &info](int32_t id) -> bool {
    Job& j = *A.job;
    if (j.cancel.load(std::memory_order_relaxed)) {
      ++j.tokensAfterCancel;
      return false;
    }
    const bool isStop = !j.ignoreEos && std::find(info.stopIds.begin(), info.stopIds.end(), id) != info.stopIds.end();
    if (isStop) return true;  // the slot ends with finish Eos
    if (j.returnIds) {
      std::lock_guard<std::mutex> lk(j.mu);
      j.outputIds.push_back(id);
    }
    A.parser->push(id, A.evs);
    A.route();
    post(j, A.outEvs);
    return !A.stopString;
  };
  active_.push_back(std::move(a));  // begin() when it is the oldest job to prefill (beginPrefill)
  return true;
}

// The job's turn to prefill (prefills run one at a time, oldest first): copy a prefix shared with another slot now,
// not at admission, so a job that arrived with another one sharing its system prompt starts from that job's
// just-prefilled rows (SGLang's scheduler defers such a request for the same reason) instead of prefilling them twice.
void ServeEngine::beginPrefill(Active& A) {
  Job& job = *A.job;
  const int s = A.slot, n = static_cast<int>(slots_.size());
  if (job.cachePrompt) {
    const size_t own = slots_[s]->reusablePrefix(job.promptIds);
    int src = -1;
    size_t best = own;
    for (int i = 0; i < n; ++i)
      if (i != s) {
        const size_t r = slots_[i]->reusablePrefix(job.promptIds);
        if (r > best) src = i, best = r;
      }
    if (src >= 0 && static_cast<double>(best) >= opts_.minReuseFraction * static_cast<double>(job.promptIds.size()))
      job.copiedTokens = slots_[s]->copyPrefixFrom(*slots_[src], best);
  }
  slots_[s]->begin(A.req);
  A.begun = true;
}

void ServeEngine::finish(Active& A) {
  Job& job = *A.job;
  const int s = A.slot;
  SlotResult r = slots_[s]->result();
  const uint64_t end = text::nowNs();

  if (!job.cancel.load()) {
    A.parser->finish(A.evs);
    A.route();
    if (A.stopper && !A.stopString) {
      std::string held = A.stopper->finish();
      if (!held.empty()) A.outEvs.push_back({OutputEvent::Kind::Content, -1, std::move(held)});
    }
    post(job, A.outEvs);
  }

  Usage& u = job.usage;
  u.promptTokens = static_cast<int>(job.promptIds.size());
  u.cachedTokens = r.cachedTokens;
  u.completionTokens = r.outputTokens;
  u.reasoningTokens = A.parser->reasoningTokens();
  u.queueMs = static_cast<double>(job.startNs - job.submitNs) / 1e6;
  const uint64_t pd = r.prefillDoneNs ? r.prefillDoneNs : end;
  u.promptMs = static_cast<double>(pd - job.startNs) / 1e6;
  u.predictedMs = static_cast<double>(end - pd) / 1e6;

  FinishReason fr = FinishReason::Stop;
  if (r.finish == Finish::Length || r.finish == Finish::Context) fr = FinishReason::Length;
  else if (A.parser->toolCalls() > 0 && !A.stopString) fr = FinishReason::ToolCalls;

  const bool cancelled = job.cancel.load();
  {
    std::lock_guard<std::mutex> lk(mu_);
    lastUsed_[s] = end;
    slotUser_[s] = job.user;
    slotPrompt_[s] = job.promptIds.size();
    slotCached_[s] = slots_[s]->cachedTokens();
    busy_[s] = 0;
    --running_;
    if (cancelled) {
      ++cancelled_;
      cancels_.push_back({job.cancelNs.load(), end, job.tokensAfterCancel});
      if (cancels_.size() > 64) cancels_.pop_front();
    } else if (r.finish == Finish::Error) {
      ++failed_;
    } else {
      ++completed_;
    }
  }
  {
    std::lock_guard<std::mutex> lk(job.mu);
    job.prefillDoneNs = r.prefillDoneNs;
    job.endNs = end;
    job.finish = fr;
    job.cancelled = cancelled;
    if (r.finish == Finish::Error) {
      ApiError e;
      e.status = 500;
      e.type = "server_error";
      e.message = r.error.empty() ? "generation failed" : r.error;
      job.error = e;
    }
    job.done = true;
  }
  job.cv.notify_all();
}

// The scheduler (S5; vLLM's decode-first step, chunked prefill interleaved): admit queued jobs while an idle slot
// exists (FIFO), then rounds of: one decode step for every decoding slot (one batched forward when the model has it),
// then one prefill chunk for the oldest prefilling job (capped at prefillChunkWhileDecoding while others decode).
void ServeEngine::loop() {
  for (;;) {
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return stop_ || !queue_.empty() || !active_.empty(); });
      if (stop_ && queue_.empty() && active_.empty()) {
        // finish the slots' GPU work on this thread: the GPU context's autorelease pool belongs to the thread that
        // opened it (draining it later from the main thread, after this one exited, corrupts the pool at exit)
        for (auto& sl : slots_) sl->reset();
        return;
      }
      if (stop_)
        for (auto& a : active_) a->job->cancel.store(true);  // shutting down: running jobs end at their next step
    }
    // admission (FIFO: the head waits for an idle slot)
    for (;;) {
      std::shared_ptr<Job> job;
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (queue_.empty() || static_cast<int>(active_.size()) >= static_cast<int>(slots_.size())) break;
        job = queue_.front();
        queue_.pop_front();
      }
      if (!start(job)) {  // no idle slot after all: back to the head
        std::lock_guard<std::mutex> lk(mu_);
        queue_.push_front(job);
        break;
      }
    }
    const uint64_t t0 = trace_ ? text::nowNs() : 0;
    std::vector<Slot*> decoding;
    Active* prefill = nullptr;
    for (auto& a : active_) {
      Slot* sl = slots_[a->slot].get();
      if (!a->begun || sl->prefilling()) {
        if (!prefill) prefill = a.get();
      } else if (!sl->done()) {
        decoding.push_back(sl);
      }
    }
    if (decoding.size() == 1) decoding[0]->step(0);
    else if (!decoding.empty()) model_->decodeStep(decoding);
    const uint64_t t1 = trace_ ? text::nowNs() : 0;
    const int cap = decoding.empty() ? 0 : opts_.prefillChunkWhileDecoding;
    if (prefill) {
      if (!prefill->begun) beginPrefill(*prefill);
      Slot* sl = slots_[prefill->slot].get();
      if (!sl->done()) sl->step(cap);  // (done: refused at begin, e.g. a prompt longer than the context)
    }
    if (trace_) {  // LOKINFER_SERVER_TRACE: one line per round (profiling the scheduler, S5)
      const uint64_t t2 = text::nowNs();
      std::fprintf(trace_, "{\"t\":%llu,\"decode\":%zu,\"decode_ms\":%.3f,\"prefill_slot\":%d,\"cap\":%d,"
                   "\"prefill_ms\":%.3f,\"active\":%zu}\n",
                   static_cast<unsigned long long>(t0), decoding.size(), (t1 - t0) / 1e6,
                   prefill ? prefill->slot : -1, cap, (t2 - t1) / 1e6, active_.size());
    }
    for (size_t i = 0; i < active_.size();) {
      if (active_[i]->begun && slots_[active_[i]->slot]->done()) {
        finish(*active_[i]);
        active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(i));
      } else {
        ++i;
      }
    }
  }
}

}  // namespace lk::server
