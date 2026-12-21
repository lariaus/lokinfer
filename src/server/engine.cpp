// lokinfer-server engine (include/lokinfer/server/engine.h).
#include "lokinfer/server/engine.h"

#include <algorithm>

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
}

bool ServeEngine::submit(const std::shared_ptr<Job>& job) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_ || static_cast<int>(queue_.size()) + (running_ ? 1 : 0) >= opts_.maxQueue) return false;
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
  s.running = running_ ? 1 : 0;
  s.completed = completed_;
  s.cancelled = cancelled_;
  s.failed = failed_;
  for (size_t i = 0; i < slots_.size(); ++i) s.slots.push_back({slotCached_[i], lastUsed_[i], slotUser_[i]});
  s.cancels.assign(cancels_.begin(), cancels_.end());
  return s;
}

int ServeEngine::pickSlot(const Job& job) const {
  const int n = static_cast<int>(slots_.size());
  if (!job.user.empty())
    for (int i = 0; i < n; ++i)
      if (slotUser_[i] == job.user) return i;
  int best = -1;
  size_t bestReuse = 0;
  if (job.cachePrompt) {
    for (int i = 0; i < n; ++i) {
      const size_t r = slots_[i]->reusablePrefix(job.promptIds);
      if (r > bestReuse) best = i, bestReuse = r;
    }
  }
  if (best >= 0 && static_cast<double>(bestReuse) >= opts_.minReuseFraction * static_cast<double>(job.promptIds.size()))
    return best;
  for (int i = 0; i < n; ++i)
    if (slots_[i]->cachedTokens() == 0) return i;
  int lru = 0;
  for (int i = 1; i < n; ++i)
    if (lastUsed_[i] < lastUsed_[lru]) lru = i;
  return lru;
}

void ServeEngine::loop() {
  for (;;) {
    std::shared_ptr<Job> job;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
      if (queue_.empty()) return;  // stop_ and nothing left
      job = std::move(queue_.front());
      queue_.pop_front();
      running_ = true;
    }
    run(job);
    {
      std::lock_guard<std::mutex> lk(mu_);
      running_ = false;
    }
  }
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

void ServeEngine::run(const std::shared_ptr<Job>& jp) {
  Job& job = *jp;
  job.startNs = text::nowNs();
  const ModelInfo& info = model_->info();
  if (job.cancel.load()) {  // the client left while queued
    std::lock_guard<std::mutex> lk(job.mu);
    job.cancelled = job.done = true;
    job.endNs = text::nowNs();
    job.cv.notify_all();
    std::lock_guard<std::mutex> lk2(mu_);
    ++cancelled_;
    return;
  }
  const int s = pickSlot(job);
  job.slot = s;
  {
    std::lock_guard<std::mutex> lk(job.mu);
    job.started = true;
  }
  job.cv.notify_one();

  text::OutputParser parser(info.output, model_->vocab(), job.promptIds, job.parseTools);
  parser.holdToolCalls(opts_.holdToolCalls);
  std::unique_ptr<text::StopMatcher> stopper =
      job.stop.empty() ? nullptr : std::make_unique<text::StopMatcher>(job.stop);
  std::vector<OutputEvent> evs, outEvs;
  bool stopString = false;

  // content goes through the stop strings; any other event releases what they hold (a match cannot span it)
  auto route = [&](std::vector<OutputEvent>& in) {
    for (auto& e : in) {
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
        stopper = std::make_unique<text::StopMatcher>(job.stop);
        outEvs.push_back(std::move(e));
      }
    }
    in.clear();
  };

  SlotRequest req;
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
  req.onToken = [&](int32_t id) -> bool {
    if (job.cancel.load(std::memory_order_relaxed)) {
      ++job.tokensAfterCancel;
      return false;
    }
    const bool isStop = !job.ignoreEos && std::find(info.stopIds.begin(), info.stopIds.end(), id) != info.stopIds.end();
    if (isStop) return true;  // the slot ends with finish Eos
    if (job.returnIds) {
      std::lock_guard<std::mutex> lk(job.mu);
      job.outputIds.push_back(id);
    }
    parser.push(id, evs);
    route(evs);
    post(job, outEvs);
    return !stopString;
  };
  SlotResult r = slots_[s]->generate(req);
  const uint64_t end = text::nowNs();

  if (!job.cancel.load()) {
    parser.finish(evs);
    route(evs);
    if (stopper && !stopString) {
      std::string held = stopper->finish();
      if (!held.empty()) outEvs.push_back({OutputEvent::Kind::Content, -1, std::move(held)});
    }
    post(job, outEvs);
  }

  Usage& u = job.usage;
  u.promptTokens = static_cast<int>(job.promptIds.size());
  u.cachedTokens = r.cachedTokens;
  u.completionTokens = r.outputTokens;
  u.reasoningTokens = parser.reasoningTokens();
  u.queueMs = static_cast<double>(job.startNs - job.submitNs) / 1e6;
  const uint64_t pd = r.prefillDoneNs ? r.prefillDoneNs : end;
  u.promptMs = static_cast<double>(pd - job.startNs) / 1e6;
  u.predictedMs = static_cast<double>(end - pd) / 1e6;

  FinishReason fr = FinishReason::Stop;
  if (r.finish == Finish::Length || r.finish == Finish::Context) fr = FinishReason::Length;
  else if (parser.toolCalls() > 0 && !stopString) fr = FinishReason::ToolCalls;

  const bool cancelled = job.cancel.load();
  {
    std::lock_guard<std::mutex> lk(mu_);
    lastUsed_[s] = end;
    slotUser_[s] = job.user;
    slotCached_[s] = slots_[s]->cachedTokens();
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

}  // namespace lk::server
