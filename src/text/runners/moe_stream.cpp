// Out-of-core MoE runner: see moe_stream.h. Port of models/mn5/model.py ExpertCache (default options: cold_prefill,
// pf_cold, host level, prefetch of the next block's predicted experts) and Mn5.forward / Mn5.prefill.
#include "moe_stream.h"

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace lk::text {

namespace {
// Memory macOS can hand out now without compressing anyone: free + speculative + purgeable pages + the inactive
// file-backed ones (clean file cache: dropped for free). Inactive ANONYMOUS pages belong to other apps: taking them means
// compressing / swapping those apps (12-22: counting all inactive pages sized the host level ~5 GB too big on a busy
// Mac -> the compressor took our own host level at 256k: 10k decompressions / s, TPOT 30 -> 450 ms). The file-backed
// share of the inactive list is not reported: min(inactive, file-backed) bounds it. 0 when unknown.
double availableGb() {
  vm_statistics64_data_t v{};
  mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&v), &n) != KERN_SUCCESS)
    return 0;
  const double page = static_cast<double>(vm_page_size);
  const double fileInactive = std::min<double>(v.inactive_count, v.external_page_count);
  return (static_cast<double>(v.free_count) + v.speculative_count + v.purgeable_count + fileInactive) * page / 1e9;
}
uint64_t nowNs() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

rt::TensorView hostView(void* data, DType dt, std::vector<int64_t> shape) {
  rt::TensorView v;
  v.data = data;
  v.dtype = dt;
  v.shape = std::move(shape);
  return v;
}

rt::TensorView ownedView(const rt::OwnedTensor& t) {
  rt::TensorView v;
  v.data = t.data();
  v.dtype = t.dtype;
  v.shape = t.shape;
  v.mtlBuffer = t.storage->mtlBuffer;
  v.mtlOffset = t.byteOffset;
  v.owner = t.storage;
  return v;
}
}  // namespace

void ExpertJob::finish(bool good) {
  {
    std::lock_guard<std::mutex> l(mu);
    ok = good;
    finished.store(true, std::memory_order_release);
  }
  cv.notify_all();
}

bool ExpertJob::wait() {
  if (!done()) {
    std::unique_lock<std::mutex> l(mu);
    cv.wait(l, [&] { return done(); });
  }
  return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
ExpertCache::ExpertCache(const std::string& file, size_t slotBytes, int nExperts, int nSlots, int nHost,
                         rt::GpuContext* gpu, const Options& o)
    : slot_(slotBytes), nExp_(nExperts), n_(nSlots), nHost_(nHost), o_(o) {
  fd_ = ::open(file.c_str(), O_RDONLY);
  if (fd_ < 0) {
    status_ = Status::error("expert file: cannot open " + file);
    return;
  }
  fcntl(fd_, F_NOCACHE, 1);  // bypass the unified buffer cache: every expert read goes straight into its slot
  pool_ = rt::allocateStorage(static_cast<size_t>(n_) * slot_, gpu);
  if (!pool_ || !pool_->mtlBuffer) {
    status_ = Status::error("out of GPU memory for the expert pool");
    return;
  }
  l1_ = static_cast<uint8_t*>(pool_->data);
  // Pre-fault the pool (MN5 L3.8): fresh pages fault on their first write (~204 faults per 3.34 MB slot), which
  // otherwise lands inside the first prompt's expert reads (TTFT +2 % vs the Python pool, which is zero-filled at
  // creation). One write per 16 KiB page on 4 threads, at load.
  {
    constexpr size_t page = 16384, nt = 4;
    const size_t bytes = static_cast<size_t>(n_) * slot_;
    std::vector<std::thread> th;
    for (size_t t = 0; t < nt; ++t)
      th.emplace_back([this, bytes, t] {
        const size_t lo = bytes / nt * t, hi = t + 1 == nt ? bytes : bytes / nt * (t + 1);
        for (size_t o = lo / page * page; o < hi; o += page) l1_[o] = 0;
      });
    for (auto& x : th) x.join();
  }
  if (nHost_ > 0) {  // pages appear on first use (anonymous memory)
    l2Bytes_ = static_cast<size_t>(nHost_) * slot_;
    void* p = mmap(nullptr, l2Bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) {
      status_ = Status::error("out of memory for the host expert level");
      return;
    }
    l2_ = static_cast<uint8_t*>(p);
  }
  st_.gpuSlots = n_;
  st_.hostSlots = nHost_;
  for (int s = n_ - 1; s >= 0; --s) free_.push_back(s);
  for (int s = nHost_ - 1; s >= 0; --s) free2_.push_back(s);
  for (int i = 0; i < std::max(1, o_.readers); ++i) threads_.emplace_back([this] { readerLoop(q_, qcv_); });
  for (int i = 0; i < o_.copiers; ++i) threads_.emplace_back([this] { readerLoop(cq_, ccv_); });
  if (const char* t = std::getenv("LOKINFER_MN5_PRESSURE_AT")) {  // "fwd:level,fwd:level"
    for (const char* p = t; *p;) {
      char* e = nullptr;
      const long long f = std::strtoll(p, &e, 10);
      if (e == p || *e != ':') break;
      const long lv = std::strtol(e + 1, &e, 10);
      pressureAt_.emplace_back(f, static_cast<int>(lv));
      p = *e == ',' ? e + 1 : e;
    }
  }
  if (nHost_ > 0 && o_.pressure) {
    dispatch_source_t src = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
        DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
        pressureQ_ = dispatch_queue_create("lokinfer.mn5.pressure", DISPATCH_QUEUE_SERIAL));
    if (src) {
      dispatch_set_context(src, this);
      dispatch_source_set_event_handler_f(src, [](void* ctx) {
        auto* self = static_cast<ExpertCache*>(ctx);
        const unsigned long f = dispatch_source_get_data(static_cast<dispatch_source_t>(self->pressureSrc_));
        self->pressure_.store((f & DISPATCH_MEMORYPRESSURE_CRITICAL) ? 2 : (f & DISPATCH_MEMORYPRESSURE_WARN) ? 1 : 0);
      });
      pressureSrc_ = src;
      dispatch_resume(src);
    }
  }
}

// Apply a pending memory-pressure level: retire host slots (free ones first, then the host LRU's oldest finished
// entries) and hand their pages back (MADV_FREE_REUSABLE); NORMAL brings them back. Runs on the load path only.
void ExpertCache::applyPressure() {
  const int p = pressure_.exchange(-1);
  if (p == 0) {
    toRetire_ = 0;
    for (int h : retired_) free2_.push_back(h);
    st_.hostSlots += static_cast<int>(retired_.size());
    retired_.clear();
  } else if (p > 0) {
    const int active = nHost_ - static_cast<int>(retired_.size());
    toRetire_ = std::max(toRetire_, p == 2 ? active : active / 2);
    ++st_.pressureEvents;
  }
  while (toRetire_ > 0) {
    int h = -1;
    if (!free2_.empty()) {
      h = free2_.back();
      free2_.pop_back();
    } else if (!lru2_.empty() && (!lru2_.front().second.second || lru2_.front().second.second->done())) {
      h = lru2_.front().second.first;
      map2_.erase(lru2_.front().first);
      lru2_.pop_front();
    } else {
      break;  // the rest are still being copied: next load
    }
    madvise(l2_ + static_cast<size_t>(h) * slot_, slot_, MADV_FREE_REUSABLE);
    retired_.push_back(h);
    --toRetire_;
    --st_.hostSlots;
  }
}

ExpertCache::~ExpertCache() {
  if (pressureSrc_) {
    auto src = static_cast<dispatch_source_t>(pressureSrc_);
    dispatch_source_cancel(src);
    dispatch_sync_f(pressureQ_, nullptr, [](void*) {});  // a handler still running finishes first
    dispatch_release(src);
    dispatch_release(pressureQ_);
  }
  {
    std::lock_guard<std::mutex> l(qmu_);
    stop_ = true;
  }
  qcv_.notify_all();
  ccv_.notify_all();
  for (auto& t : threads_) t.join();
  if (fd_ >= 0) ::close(fd_);
  if (l2_) munmap(l2_, l2Bytes_);
}

void ExpertCache::readerLoop(std::deque<std::function<void()>>& q, std::condition_variable& cv) {
  for (;;) {
    std::function<void()> fn;
    {
      std::unique_lock<std::mutex> l(qmu_);
      cv.wait(l, [&] { return stop_ || !q.empty(); });
      if (q.empty()) return;
      fn = std::move(q.front());
      q.pop_front();
    }
    fn();
  }
}

void ExpertCache::submitCopy(std::function<void()> fn) {
  if (o_.copiers <= 0) return submit(std::move(fn));
  {
    std::lock_guard<std::mutex> l(qmu_);
    cq_.push_back(std::move(fn));
  }
  ccv_.notify_one();
}

void ExpertCache::submit(std::function<void()> fn) {
  {
    std::lock_guard<std::mutex> l(qmu_);
    q_.push_back(std::move(fn));
  }
  qcv_.notify_one();
}

void ExpertCache::dropDone() {
  for (auto it = inflight_.begin(); it != inflight_.end();)
    it = it->second->done() ? inflight_.erase(it) : std::next(it);
}

// A GPU slot for key k (a free one or the LRU victim, demoted to the host level) and the job filling it; false when
// every slot is needed by the current block or being filled.
bool ExpertCache::load(Key k, int keepMi, const std::unordered_set<int>& keep, int& slot, JobRef& job) {
  Key vk = -1;
  if (!free_.empty()) {
    slot = free_.back();
    free_.pop_back();
  } else {
    auto it = lru_.begin();
    for (; it != lru_.end(); ++it) {
      const Key c = it->first;
      const bool needed = c / nExp_ == keepMi && keep.count(static_cast<int>(c % nExp_));
      if (!needed && !inflight_.count(c)) break;
    }
    if (it == lru_.end()) return false;
    vk = it->first;
    slot = it->second;
    map_.erase(vk);
    lru_.erase(it);
    pfKeys_.erase(vk);
  }
  int demoteTo = -1;
  JobRef demoteDep;
  if (!pressureAt_.empty() && st_.forwards >= pressureAt_.front().first) {
    pressure_.store(pressureAt_.front().second);
    pressureAt_.erase(pressureAt_.begin());
  }
  if (nHost_ > 0 && (pressure_.load(std::memory_order_relaxed) >= 0 || toRetire_ > 0)) applyPressure();
  if (vk >= 0 && nHost_ > 0) {
    if (free2_.empty()) {  // release the host slots whose promotion copy is done
      std::vector<std::pair<int, JobRef>> keepHeld;
      for (auto& [h, f] : held2_) {
        if (f->done()) free2_.push_back(h);  // (applyPressure() retires from free2_ first)
        else keepHeld.emplace_back(h, f);
      }
      held2_.swap(keepHeld);
    }
    if (!free2_.empty()) {
      demoteTo = free2_.back();
      free2_.pop_back();
    } else if (!lru2_.empty()) {  // drop the host LRU; wait for its demotion copy
      auto& f = lru2_.front();
      demoteTo = f.second.first;
      demoteDep = f.second.second;
      map2_.erase(f.first);
      lru2_.pop_front();
    }
  }
  Src src;
  if (auto h = map2_.find(k); h != map2_.end()) {
    src.host = true;
    src.hostSlot = h->second->second.first;
    src.hostDep = h->second->second.second;
    if (src.hostDep) ++src.hostDep->copiedFrom;
    lru2_.erase(h->second);
    map2_.erase(h);
    ++st_.hostHits;
    ++st_.hostLoads;
  } else {
    src.off = static_cast<uint64_t>(k) * slot_;
    ++st_.ssdLoads;
  }
  job = std::make_shared<ExpertJob>();
  job->kind = (src.host ? 1 : 0) + (inPf_ ? 2 : 0);
  const int s = slot;
  last_ = LoadInfo{vk, demoteTo, src.host};
  auto read = [this, s, src, job] {
    bool ok = true;
    uint8_t* dst = l1_ + static_cast<size_t>(s) * slot_;
    if (src.host) {
      if (src.hostDep) src.hostDep->wait();
      std::memcpy(dst, l2_ + static_cast<size_t>(src.hostSlot) * slot_, slot_);
    } else {
      size_t got = 0;
      while (got < slot_) {
        const ssize_t r = pread(fd_, dst + got, slot_ - got, static_cast<off_t>(src.off + got));
        if (r <= 0) {
          ok = false;
          break;
        }
        got += static_cast<size_t>(r);
      }
    }
    job->finish(ok);
  };
  auto demote = [this, s, demoteTo, demoteDep] {
    if (demoteTo < 0) return;
    if (demoteDep) demoteDep->wait();
    std::memcpy(l2_ + static_cast<size_t>(demoteTo) * slot_, l1_ + static_cast<size_t>(s) * slot_, slot_);
  };
  if (o_.copiers > 0 && !multi_ && (src.host || demoteTo >= 0)) {  // (prefill: everything on the readers)
    // copies on the copiers; an SSD read into a demoted slot is queued to the readers once the demotion is done
    submitCopy([this, src, job, read, demote] {
      if (src.host) {
        if (int q = 0; !job->state.compare_exchange_strong(q, 1)) return;  // cancelled while queued (pf_cancel)
        demote();
        read();
        return;
      }
      if (int q = 0; !job->state.compare_exchange_strong(q, 3)) return;
      demote();
      job->state.store(4);  // cancellable again until the read starts
      submit([job, read] {
        if (int q = 4; !job->state.compare_exchange_strong(q, 1)) return;  // cancelled after its demotion
        read();
      });
    });
  } else {
    submit([job, read, demote] {
      if (int q = 0; !job->state.compare_exchange_strong(q, 1)) return;  // cancelled while queued (pf_cancel)
      demote();
      read();
    });
  }
  if (src.host) held2_.emplace_back(src.hostSlot, job);
  if (demoteTo >= 0) ++st_.demotions;
  if (demoteTo >= 0) {
    lru2_.emplace_back(vk, std::make_pair(demoteTo, job));
    map2_[vk] = std::prev(lru2_.end());
  }
  lru_.emplace_back(k, slot);
  map_[k] = std::prev(lru_.end());
  inflight_[k] = job;
  if (cold_) coldKeys_.insert(k);
  return true;
}

void ExpertCache::begin(int mi, const int32_t* ids, size_t count, bool multiRow, std::vector<int32_t>& slotsOut,
                        std::vector<JobRef>& pending) {
  const uint64_t t0 = nowNs();
  dropDone();
  std::vector<int> need(ids, ids + count);
  std::sort(need.begin(), need.end());
  need.erase(std::unique(need.begin(), need.end()), need.end());
  std::unordered_set<int> keep(need.begin(), need.end());
  curMi_ = mi;
  curKeep_ = keep;
  const Key base = static_cast<Key>(mi) * nExp_;
  if (!pfUndo_.empty()) {  // pf_cancel: this block's wrong prefetches still queued -> undone; used / finished ones forgotten
    for (auto it = pfUndo_.begin(); it != pfUndo_.end();) {
      const Key k = it->first;
      if (k / nExp_ == mi && !keep.count(static_cast<int>(k % nExp_)) && cancelPf(k, it->second)) {
        it = pfUndo_.erase(it);
      } else if (k / nExp_ == mi || it->second.job->done()) {
        it = pfUndo_.erase(it);
      } else {
        ++it;
      }
    }
  }
  auto toFront = [&](Key k) {
    if (auto it = map_.find(k); it != map_.end()) lru_.splice(lru_.begin(), lru_, it->second);
  };
  if (!coldKeys_.empty()) {  // the previous prefill block's loads become the first victims
    for (auto it = coldKeys_.begin(); it != coldKeys_.end();) {
      if (*it / nExp_ != mi || !keep.count(static_cast<int>(*it % nExp_))) {
        toFront(*it);
        it = coldKeys_.erase(it);
      } else {
        ++it;
      }
    }
  }
  cold_ = o_.coldPrefill && multiRow;
  multi_ = multiRow;
  if (o_.pfCold) {  // this block's mispredicted prefetches: the first victims
    for (auto it = pfKeys_.begin(); it != pfKeys_.end();) {
      if (*it / nExp_ == mi && !keep.count(static_cast<int>(*it % nExp_))) {
        ++st_.pfWasted;
        toFront(*it);
        it = pfKeys_.erase(it);
      } else {
        ++it;
      }
    }
  }
  std::unordered_map<int, int> out;
  out.reserve(need.size() * 2);
  for (int e : need) {
    const Key k = base + e;
    auto it = map_.find(k);
    if (it == map_.end()) continue;
    if (!cold_) lru_.splice(lru_.end(), lru_, it->second);
    ++st_.hits;
    out[e] = it->second->second;
    if (pfKeys_.erase(k)) ++st_.pfUsed;
    if (auto f = inflight_.find(k); f != inflight_.end()) pending.push_back(f->second);
  }
  for (int e : need) {
    if (out.count(e)) continue;
    ++st_.misses;
    int s = -1;
    JobRef j;
    if (!load(base + e, mi, keep, s, j)) {
      status_ = Status::error("expert cache: every slot is needed or being read");
      s = 0;
    } else {
      pending.push_back(j);
    }
    out[e] = s;
  }
  slotsOut.resize(count);
  for (size_t i = 0; i < count; ++i) slotsOut[i] = out[ids[i]];
  st_.beginNs += nowNs() - t0;
}

bool ExpertCache::finish(const std::vector<JobRef>& pending) {
  const uint64_t t0 = nowNs();
  bool ok = true;
  for (const auto& j : pending) {
    // waiter_help 3: as 1, but not while j's own work already runs on another thread (a copy here would delay the
    // reaction to j by up to ~0.23 ms)
    while (o_.waiterHelp > 0 && !j->done() && !(o_.waiterHelp == 3 && j->state.load() == 1)) {
      std::function<void()> fn;
      {
        std::lock_guard<std::mutex> l(qmu_);
        if (!cq_.empty()) {
          fn = std::move(cq_.front());
          cq_.pop_front();
        } else if (o_.waiterHelp == 2 && !q_.empty()) {
          fn = std::move(q_.front());
          q_.pop_front();
        }
      }
      if (!fn) break;
      const uint64_t h0 = nowNs();
      fn();
      st_.helpedNs += nowNs() - h0;
      ++st_.helped;
    }
    if (!multi_ && !j->done()) {
      const uint64_t w0 = nowNs();
      const bool queued = j->state.load() == 0;
      ok = j->wait() && ok;
      const uint64_t dw = nowNs() - w0;
      st_.waitKindNs[j->kind & 3] += dw;
      ++st_.waitKindN[j->kind & 3];
      if (queued) st_.waitQueuedNs += dw;
    } else {
      ok = j->wait() && ok;
    }
  }
  st_.waitNs += nowNs() - t0;
  return ok;
}

void ExpertCache::prefetch(int mi, const int32_t* ids, size_t count, int topk, int phase) {
  const uint64_t t0 = nowNs();
  const bool oneRow = count <= static_cast<size_t>(topk);
  std::vector<int> u;
  if (!oneRow) {  // experts enough rows agree on (pf_votes), most-voted first: with pf_cancel the doubtful ones are
                  // still queued when the block's real experts arrive (SeqMoE: high-frequency experts first)
    std::unordered_map<int, int> votes;
    for (size_t i = 0; i < count; ++i) ++votes[ids[i]];
    std::vector<std::pair<int, int>> ev;
    for (auto& [e, v] : votes)
      if (v >= std::max(1, o_.pfVotes)) ev.emplace_back(-v, e);
    std::sort(ev.begin(), ev.end());
    for (auto& [nv, e] : ev) u.push_back(e);
  } else {
    u.assign(ids, ids + count);
  }
  const Key base = static_cast<Key>(mi) * nExp_;
  for (size_t r = 0; r < u.size(); ++r) {
    const int e = u[r];
    const Key k = base + e;
    if (map_.count(k)) continue;
    // pf_defer_rank: phase 1 also makes the SSD prefetches of the R most confident picks (the router's order)
    if (phase == 1 && !map2_.count(k) && !(oneRow && static_cast<int>(r) < o_.pfDeferRank)) continue;
    if (oneRow && o_.pfSsdRank > 0 && static_cast<int>(r) >= o_.pfSsdRank && !map2_.count(k)) {
      ++st_.pfSkipped;
      continue;
    }
    int s;
    JobRef j;
    inPf_ = true;
    const bool got = load(k, curMi_, curKeep_, s, j);
    inPf_ = false;
    if (!got) break;
    ++st_.pfReads;
    pfKeys_.insert(k);
    if (o_.pfCancel && !last_.host) pfUndo_[k] = PfUndo{s, last_.victim, last_.demoteTo, j};
  }
  st_.beginNs += nowNs() - t0;
}

// Undo a queued SSD prefetch of key k: its slot goes back to the evicted victim (its bytes are untouched: the job never
// ran) or to the free list; the victim's host demotion entry is released. false (nothing changed) once the job runs,
// or when the victim was loaded again meanwhile (its host copy may feed that load).
bool ExpertCache::cancelPf(Key k, const PfUndo& u) {
  if (u.job->copiedFrom > 0 || (u.victim >= 0 && map_.count(u.victim))) return false;
  if (int q = 0; !u.job->state.compare_exchange_strong(q, 2)) {
    if (int d = 4; !u.job->state.compare_exchange_strong(d, 2)) return false;  // demoted, read not started yet
  }
  if (auto it = map_.find(k); it != map_.end()) {
    lru_.erase(it->second);
    map_.erase(it);
  }
  pfKeys_.erase(k);
  inflight_.erase(k);
  coldKeys_.erase(k);
  if (u.victim >= 0) {
    lru_.emplace_front(u.victim, u.slot);
    map_[u.victim] = lru_.begin();
    if (auto h = map2_.find(u.victim); h != map2_.end() && h->second->second.second == u.job) {
      free2_.push_back(h->second->second.first);
      lru2_.erase(h->second);
      map2_.erase(h);
    }
  } else {
    free_.push_back(u.slot);
  }
  ++st_.pfCancelled;
  --st_.ssdLoads;
  u.job->finish(true);  // (a later load waiting for this job's demotion copy finds its host slot released)
  return true;
}

// ---------------------------------------------------------------------------------------------------------------------
Expected<std::unique_ptr<MoeStreamRunner>> MoeStreamRunner::create(const json::Value& r, std::shared_ptr<rt::Executable> exe,
                                                                   const json::Value& stateSpec, rt::GpuContext* gpu) {
  auto run = std::unique_ptr<MoeStreamRunner>(new MoeStreamRunner());
  MoeStreamRunner& m = *run;
  m.exe_ = std::move(exe);
  m.topk_ = static_cast<int>(r["top_k"].asInt(10));
  m.chunk_ = static_cast<int>(r["prefill_chunk"].asInt(1024));
  {
    const char* v = std::getenv("LOKINFER_MN5_PREFILL_WINDOW");
    const int w = v ? std::atoi(v) : static_cast<int>(r["prefill_window"].asInt(0));
    m.window_ = w > 0 ? std::max(1, w / m.chunk_) * m.chunk_ : 0;
  }
  m.predicts_ = r["predicts_next"].kind != json::Value::Kind::Bool || r["predicts_next"].boolean;
  m.gpu_ = gpu;
  {
    const char* v = std::getenv("LOKINFER_MN5_ASYNC_MIX");
    m.asyncMix_ = v ? std::atoi(v) != 0 : r["async_mix"].kind == json::Value::Kind::Bool && r["async_mix"].boolean;
    const char* ra = std::getenv("LOKINFER_MN5_RELEASE_ARENAS");
    m.releaseArenas_ = ra ? std::atoi(ra) != 0
                          : r["release_arenas"].kind == json::Value::Kind::Bool && r["release_arenas"].boolean;
    m.mixShared_ = r["mix_shared"].kind == json::Value::Kind::Bool && r["mix_shared"].boolean;
    const char* pd = std::getenv("LOKINFER_MN5_PF_DEFER");
    m.pfDefer_ = pd ? std::atoi(pd) != 0 : r["pf_defer"].kind == json::Value::Kind::Bool && r["pf_defer"].boolean;
    const char* em = std::getenv("LOKINFER_MN5_EARLY_MIX");
    m.earlyMix_ = m.asyncMix_ && (em ? std::atoi(em) != 0
                                     : r["early_mix"].kind == json::Value::Kind::Bool && r["early_mix"].boolean);
  }
  // a layer's state tensors in the session's kv list (manifest "state" order = kv_groups order)
  int k = 0;
  for (const auto& s : stateSpec.array) {
    const int layer = static_cast<int>(s["layer"].asInt());
    if (static_cast<int>(m.layerFirst_.size()) <= layer) {
      m.layerFirst_.resize(static_cast<size_t>(layer) + 1, -1);
      m.layerCount_.resize(static_cast<size_t>(layer) + 1, 0);
    }
    m.layerFirst_[static_cast<size_t>(layer)] = k;
    m.layerCount_[static_cast<size_t>(layer)] = static_cast<int>(s["tensors"].array.size());
    k += m.layerCount_[static_cast<size_t>(layer)];
  }
  const size_t nMoe = r["moe_layers"].array.size();
  m.mix_.resize(nMoe);
  m.ffn_.resize(nMoe);
  std::unordered_map<int, size_t> moeOf;
  for (size_t i = 0; i < nMoe; ++i) moeOf[static_cast<int>(r["moe_layers"].array[i].asInt())] = i;
  bool first = true;
  for (const auto& sg : r["segments"].array) {
    const std::string& name = sg["entry"].asString();
    rt::Executable* e = first ? m.exe_.get() : m.exe_->entry(name);
    first = false;
    if (!e) return Status::error("moe_stream: the graph has no entry '" + name + "'");
    Seg seg;
    seg.exe = e;
    for (const auto& v : sg["states"].array) seg.states.push_back(static_cast<int>(v.asInt()));
    const std::string& kind = sg["kind"].asString();
    if (kind == "start") {
      m.start_ = seg;
    } else if (kind == "mix" || kind == "ffn") {
      auto it = moeOf.find(static_cast<int>(sg["layer"].asInt()));
      if (it == moeOf.end()) return Status::error("moe_stream: segment '" + name + "' is not on a MoE layer");
      (kind == "mix" ? m.mix_ : m.ffn_)[it->second] = seg;
    }  // other entries (e.g. "embed", "start2" of optional paths) are unused here
  }
  if (!m.start_.exe) return Status::error("moe_stream: no start segment");
  for (size_t i = 0; i < nMoe; ++i)
    if (!m.mix_[i].exe || !m.ffn_[i].exe) return Status::error("moe_stream: a MoE block lacks its mix / ffn segment");
  const json::Value& ec = r["expert_cache"];
  const size_t slot = static_cast<size_t>(ec["slot_bytes"].asInt());
  const double trunkGb = static_cast<double>(r["trunk_bytes"].asInt(0)) / 1e9;
  // A/B knobs for the two levels (LOKINFER_MN5_GPU_GB / LOKINFER_MN5_HOST_GB override the manifest)
  auto gbKnob = [&](const char* key, const char* env, double def) {
    const char* v = std::getenv(env);
    return v ? std::atof(v) : ec[key].asDouble(def);
  };
  double gpuGb = gbKnob("gpu_cache_gb", "LOKINFER_MN5_GPU_GB", 0.0);
  if (gpuGb <= 0) gpuGb = ec["gpu_budget_gb"].asDouble(11.0) - ec["other_gb"].asDouble(0.6) - trunkGb;
  const int nSlots = std::max(64, static_cast<int>(static_cast<int64_t>(gpuGb * 1e9) / static_cast<int64_t>(slot)));
  // host_gb: the host level's size, or with host_auto its cap: min(cap, available now - the GPU pool - headroom), so
  // a busy machine gets a smaller level instead of paging (12-22 A/B 12-14: 6 -> 11 GB = TPOT -25 %, no swap-outs on
  // an idle 32 GB Mac). LOKINFER_MN5_HOST_GB forces a size.
  double hostGb = gbKnob("host_gb", "LOKINFER_MN5_HOST_GB", 6.0);
  if (!std::getenv("LOKINFER_MN5_HOST_GB") && ec["host_auto"].kind == json::Value::Kind::Bool && ec["host_auto"].boolean) {
    // a session's state (DSA KV at the export's capacity + the GDP states) is allocated after this sizing: count it
    // here, so a long-context export gives up host-level room instead of eating the headroom kept for other apps
    double stateGb = 0;
    for (const auto& L : stateSpec.array)
      for (const auto& t : L["tensors"].array) {
        double n = t["dtype"].asString() == "f32" ? 4 : 2;
        for (const auto& d : t["shape"].array) n *= static_cast<double>(d.asInt());
        stateGb += n / 1e9;
      }
    const double avail = availableGb();
    if (avail > 0)
      // work_gb: the forward's own arenas (prefill chunk activations, indexer scores, decode graphs), allocated after
      // this sizing too: measured +1.0..1.7 GB wired after the first turn (12-22, 32k / 128k / 256k exports)
      hostGb = std::clamp(avail - static_cast<double>(nSlots) * static_cast<double>(slot) / 1e9 - stateGb -
                              ec["work_gb"].asDouble(2.0) - ec["host_headroom_gb"].asDouble(4.0),
                          std::min(ec["host_min_gb"].asDouble(2.0), hostGb), hostGb);
  }
  const int nHost = static_cast<int>(static_cast<int64_t>(hostGb * 1e9) / static_cast<int64_t>(slot));
  if (std::getenv("LOKINFER_MN5_SIZING"))
  {
    vm_statistics64_data_t v{};
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&v), &n);
    const double pg = static_cast<double>(vm_page_size) / 1e9;
    std::fprintf(stderr, "moe_stream: expert cache GPU %.2f GB + host %.2f GB (available at sizing %.2f GB: free %.2f, "
                 "wired %.2f, file-backed %.2f, inactive %.2f)\n",
                 static_cast<double>(nSlots) * static_cast<double>(slot) / 1e9, hostGb, availableGb(),
                 v.free_count * pg, v.wire_count * pg, v.external_page_count * pg, v.inactive_count * pg);
  }
  ExpertCache::Options o;
  o.readers = static_cast<int>(ec["readers"].asInt(4));
  // A/B knobs: the manifest's expert_cache values, overridden by the environment (LOKINFER_MN5_PF_VOTES, ..._PF_SSD_RANK)
  auto knob = [&](const char* key, const char* env, int def) {
    const char* v = std::getenv(env);
    return v ? std::atoi(v) : static_cast<int>(ec[key].asInt(def));
  };
  o.pfVotes = knob("pf_votes", "LOKINFER_MN5_PF_VOTES", 0);
  o.pfSsdRank = knob("pf_ssd_rank", "LOKINFER_MN5_PF_SSD_RANK", 0);
  o.pfCancel = knob("pf_cancel", "LOKINFER_MN5_PF_CANCEL", 0) != 0;
  o.copiers = knob("copiers", "LOKINFER_MN5_COPIERS", 0);
  o.pressure = knob("pressure", "LOKINFER_MN5_PRESSURE", 1) != 0;
  o.waiterHelp = knob("waiter_help", "LOKINFER_MN5_HELP", 0);
  o.pfDeferRank = knob("pf_defer_rank", "LOKINFER_MN5_PF_DEFER_RANK", 0);
  m.cache_ = std::make_unique<ExpertCache>(ec["file"].asString(), slot, static_cast<int>(r["n_experts"].asInt(512)),
                                           nSlots, nHost, gpu, o);
  if (!m.cache_->status().isOk()) return m.cache_->status();
  return run;
}

void MoeStreamRunner::addStates(const Seg& s, const std::vector<rt::TensorView>& kv,
                                std::vector<rt::TensorView>& in) const {
  for (int layer : s.states) {
    const int f = layerFirst_[static_cast<size_t>(layer)];
    for (int t = 0; t < layerCount_[static_cast<size_t>(layer)]; ++t) in.push_back(kv[static_cast<size_t>(f + t)]);
  }
}

Status MoeStreamRunner::call(Seg& s, std::vector<rt::TensorView>& in, std::vector<rt::OwnedTensor>& out,
                             const rt::TensorView* logits) {
  const uint64_t t0 = nowNs();
  out.clear();
  Status st = logits ? s.exe->run(in, out, std::span<const rt::TensorView>(logits, 1)) : s.exe->run(in, out);
  stats().graphNs += nowNs() - t0;
  ++stats().graphCalls;
  return st;
}

// Per chunk c: start -> outs[c] = (streams, expert ids, weights, router input[, predicted ids, predicted weights]).
// Per MoE block: the union of every chunk's experts is loaded once (begin), the next block's predicted experts are
// queued behind (prefetch), the block's mixer runs over every chunk while they are read, then its FFN per chunk.
// Chunks go through each block in order: the state sees the same sequence as a chunk-by-chunk forward.
Status MoeStreamRunner::forward(const int64_t* ids, int n, int64_t pos, const std::vector<rt::TensorView>& kv,
                                const rt::TensorView& logits) {
  if (window_ <= 0 || n <= window_) return forwardWindow(ids, n, pos, kv, logits);
  for (int b = 0; b < n; b += window_)  // every window writes the logits row: the last one's stays
    LK_RETURN_IF_ERROR(forwardWindow(ids + b, std::min(window_, n - b), pos + b, kv, logits));
  return Status::ok();
}

Status MoeStreamRunner::forwardWindow(const int64_t* ids, int n, int64_t pos, const std::vector<rt::TensorView>& kv,
                                      const rt::TensorView& logits) {
  ++stats().forwards;
  MoeStreamStats& S = stats();
  const bool pre = n > 1;
  const uint64_t w0 = S.waitNs, g0 = S.graphNs, t0 = nowNs();
  const int64_t s0 = S.ssdLoads, h0 = S.hostLoads;
  struct Account {  // the prefill share, on every return path
    MoeStreamStats& S;
    bool pre;
    uint64_t w0, g0, t0;
    int64_t s0, h0;
    MoeStreamRunner* release;  // release_arenas: the skeleton's shared pools + every segment's overflow storages
    ~Account() {
      if (!pre) return;
      if (release) {  // every call of this forward has completed
        release->exe_->releaseArenas();
        release->start_.exe->releaseArenas();
        for (auto& g : release->mix_) g.exe->releaseArenas();
        for (auto& g : release->ffn_) g.exe->releaseArenas();
        rt::trimStoragePool();  // the released arenas went to the recycling pool: free them for real
      }
      S.prefillWaitNs += S.waitNs - w0;
      S.prefillGraphNs += S.graphNs - g0;
      S.prefillNs += nowNs() - t0;
      S.prefillSsdLoads += S.ssdLoads - s0;
      S.prefillHostLoads += S.hostLoads - h0;
    }
  } acct{S, pre, w0, g0, t0, s0, h0, releaseArenas_ ? this : nullptr};
  const int nc = (n + chunk_ - 1) / chunk_;
  std::vector<int64_t> poss(static_cast<size_t>(nc));
  std::vector<std::vector<rt::OwnedTensor>> outs(static_cast<size_t>(nc));
  std::vector<rt::TensorView> in;
  for (int c = 0; c < nc; ++c) {
    const int b = c * chunk_, e = std::min(n, b + chunk_);
    poss[static_cast<size_t>(c)] = pos + b;
    in.clear();
    in.push_back(hostView(const_cast<int64_t*>(ids + b), DType::I64, {e - b}));
    in.push_back(hostView(&poss[static_cast<size_t>(c)], DType::I64, {1}));
    addStates(start_, kv, in);
    LK_RETURN_IF_ERROR(call(start_, in, outs[static_cast<size_t>(c)], nullptr));
  }
  std::vector<int32_t> eids, pred, slots;
  std::vector<JobRef> pending;
  std::vector<rt::OwnedTensor> mixed(static_cast<size_t>(nc)), tmp;
  std::vector<std::array<rt::OwnedTensor, 2>> mixedAux(static_cast<size_t>(nc));  // mix_shared: (shared, z)
  // a possibly host-memory tensor as a GPU view (runAsync inputs): copied into stage_[k]
  auto gpuView = [&](const rt::OwnedTensor& x, int k) -> rt::TensorView {
    if (x.storage->mtlBuffer) return ownedView(x);
    size_t bytes = dtypeSize(x.dtype);
    for (int64_t d : x.shape) bytes *= static_cast<size_t>(d);
    auto& st = stage_[k];
    if (!st || st->size < bytes) st = rt::allocateStorage(std::max<size_t>(bytes, 256), gpu_);
    std::memcpy(st->data, x.data(), bytes);
    rt::TensorView v;
    v.data = st->data;
    v.dtype = x.dtype;
    v.shape = x.shape;
    v.mtlBuffer = st->mtlBuffer;
    v.owner = st;
    return v;
  };
  const rt::TensorView poolBase = [&] {
    rt::TensorView v;
    v.data = cache_->pool()->data;
    v.dtype = DType::U8;
    v.mtlBuffer = cache_->pool()->mtlBuffer;
    v.owner = cache_->pool();
    return v;
  }();
  // LOKINFER_MN5_EARLY_MIX, when set, is re-read per forward: in-process A/B arms on one loaded model
  const char* emEnv = std::getenv("LOKINFER_MN5_EARLY_MIX");
  const bool earlyOn = emEnv ? (asyncMix_ && std::atoi(emEnv) != 0) : earlyMix_;
  const char* pdEnv = std::getenv("LOKINFER_MN5_PF_DEFER");  // (same: re-read per forward when set)
  const bool deferPf = (pdEnv ? std::atoi(pdEnv) != 0 : pfDefer_) && !pre;
  // the async mixer of block j (one chunk): src = its input streams (GPU), output into the block's mix buffer
  auto commitMix = [&](size_t j, const rt::OwnedTensor& src, const rt::OwnedTensor& sc) -> Status {
    size_t bytes = dtypeSize(src.dtype);
    for (int64_t d : src.shape) bytes *= static_cast<size_t>(d);
    if (!posBuf_) posBuf_ = rt::allocateStorage(sizeof(int64_t), gpu_);
    if (mixBytes_ < bytes) {
      mixBuf_ = rt::allocateStorage(bytes, gpu_);
      mixBuf2_ = rt::allocateStorage(bytes, gpu_);
      mixBytes_ = bytes;
    }
    const auto& buf = (earlyOn && (j & 1)) ? mixBuf2_ : mixBuf_;
    *static_cast<int64_t*>(posBuf_->data) = poss[0];
    rt::TensorView pv, mv;
    pv.data = posBuf_->data;
    pv.dtype = DType::I64;
    pv.shape = {1};
    pv.mtlBuffer = posBuf_->mtlBuffer;
    pv.owner = posBuf_;
    mv.data = buf->data;
    mv.dtype = src.dtype;
    mv.shape = src.shape;
    mv.mtlBuffer = buf->mtlBuffer;
    mv.owner = buf;
    in.clear();
    in.push_back(ownedView(src));
    if (mixShared_) in.push_back(gpuView(sc, 3));
    in.push_back(pv);
    addStates(mix_[j], kv, in);
    rt::TensorView ov[3] = {mv, {}, {}};
    if (mixShared_) {  // (shared f16[T, 3072], z f16[T, 768]) into this parity's buffers
      const int64_t rows = src.shape[1];
      const int64_t w[2] = {3072, 768};
      for (int k = 0; k < 2; ++k) {
        const size_t b = static_cast<size_t>(rows * w[k]) * sizeof(uint16_t);
        auto& ab = mixAux_[j & 1][k];
        if (!ab || ab->size < b) ab = rt::allocateStorage(std::max<size_t>(b, 256), gpu_);
        ov[k + 1].data = ab->data;
        ov[k + 1].dtype = DType::F16;
        ov[k + 1].shape = {rows, w[k]};
        ov[k + 1].mtlBuffer = ab->mtlBuffer;
        ov[k + 1].owner = ab;
        rt::OwnedTensor& ao = mixedAux[0][static_cast<size_t>(k)];
        ao.storage = ab;
        ao.byteOffset = 0;
        ao.dtype = DType::F16;
        ao.shape = {rows, w[k]};
      }
    }
    const uint64_t t1 = nowNs();
    auto tk = mix_[j].exe->runAsync(in, std::span<const rt::TensorView>(ov, mixShared_ ? 3 : 1));
    S.graphNs += nowNs() - t1;
    ++S.graphCalls;
    if (!tk) return tk.status();
    rt::OwnedTensor& mo = mixed[0];
    mo.storage = buf;
    mo.byteOffset = 0;
    mo.dtype = src.dtype;
    mo.shape = src.shape;
    return Status::ok();
  };
  const bool early = earlyOn && nc == 1 && !pre;
  if (early && ffnMeta_.size() != mix_.size()) ffnMeta_.assign(mix_.size(), {});
  bool mixDone = false;  // block i's mixer was already committed behind block i-1's FFN
  for (size_t i = 0; i < mix_.size(); ++i) {
    eids.clear();
    pred.clear();
    for (auto& o : outs) {
      const auto* p = static_cast<const int32_t*>(o[1].data());
      size_t cnt = 1;
      for (int64_t d : o[1].shape) cnt *= static_cast<size_t>(d);
      eids.insert(eids.end(), p, p + cnt);
      if (o.size() > 4) {
        const auto* q = static_cast<const int32_t*>(o[4].data());
        size_t cq = 1;
        for (int64_t d : o[4].shape) cq *= static_cast<size_t>(d);
        pred.insert(pred.end(), q, q + cq);
      }
    }
    pending.clear();
    cache_->begin(static_cast<int>(i), eids.data(), eids.size(), eids.size() > static_cast<size_t>(topk_), slots,
                  pending);
    LK_RETURN_IF_ERROR(cache_->status());
    const bool doPf = predicts_ && !pred.empty() && i + 1 < mix_.size();
    if (doPf) cache_->prefetch(static_cast<int>(i + 1), pred.data(), pred.size(), topk_, deferPf ? 1 : 0);
    if (mixDone) {
      mixDone = false;  // mixed[0] already points at its output
    } else if (asyncMix_ && nc == 1) {
      // commit the mixer, don't wait: the FFN below is committed behind it (same GPU queue, in order)
      LK_RETURN_IF_ERROR(commitMix(i, outs[0][0], outs[0][3]));
    } else {
      for (int c = 0; c < nc; ++c) {
        in.clear();
        in.push_back(ownedView(outs[static_cast<size_t>(c)][0]));
        if (mixShared_) in.push_back(ownedView(outs[static_cast<size_t>(c)][3]));
        in.push_back(hostView(&poss[static_cast<size_t>(c)], DType::I64, {1}));
        addStates(mix_[i], kv, in);
        LK_RETURN_IF_ERROR(call(mix_[i], in, tmp, nullptr));
        mixed[static_cast<size_t>(c)] = tmp[0];
        if (mixShared_) mixedAux[static_cast<size_t>(c)] = {tmp[1], tmp[2]};
      }
    }
    if (!cache_->finish(pending)) return Status::error("expert read failed");
    if (doPf && deferPf) cache_->prefetch(static_cast<int>(i + 1), pred.data(), pred.size(), topk_, 2);
    rt::TensorView pool = poolBase;
    // (the storage size is rounded up to a page: the row width is the slot size, not size / slots)
    pool.shape = {cache_->slots(), static_cast<int64_t>(cache_->slotBytes())};
    size_t off = 0;
    const bool last = i + 1 == mix_.size();
    if (early && !last && !ffnMeta_[i].empty()) {
      // early mixer: FFN i async into ffnOut_[i & 1], mixer i+1 behind it, then wait for the FFN (expert ids)
      auto& o = outs[0];
      const int64_t rows = o[1].shape[0];
      const size_t sb = static_cast<size_t>(rows * topk_) * sizeof(int32_t);
      auto& sbuf = slotBuf_[i & 1];
      if (!sbuf || sbuf->size < sb) sbuf = rt::allocateStorage(std::max<size_t>(sb, 4096), gpu_);
      std::memcpy(sbuf->data, slots.data(), sb);
      rt::TensorView sv;
      sv.data = sbuf->data;
      sv.dtype = DType::I32;
      sv.shape = {rows, topk_};
      sv.mtlBuffer = sbuf->mtlBuffer;
      sv.owner = sbuf;
      rt::TensorView pv;
      pv.data = posBuf_->data;
      pv.dtype = DType::I64;
      pv.shape = {1};
      pv.mtlBuffer = posBuf_->mtlBuffer;
      pv.owner = posBuf_;
      const auto& meta = ffnMeta_[i];
      auto& set = ffnOut_[i & 1];
      if (set.size() < meta.size()) set.resize(meta.size());
      std::vector<rt::TensorView> co(meta.size());
      std::vector<rt::OwnedTensor> next(meta.size());
      for (size_t k = 0; k < meta.size(); ++k) {
        size_t bytes = dtypeSize(meta[k].first);
        for (int64_t d : meta[k].second) bytes *= static_cast<size_t>(d);
        if (!set[k] || set[k]->size < bytes) set[k] = rt::allocateStorage(std::max<size_t>(bytes, 256), gpu_);
        co[k].data = set[k]->data;
        co[k].dtype = meta[k].first;
        co[k].shape = meta[k].second;
        co[k].mtlBuffer = set[k]->mtlBuffer;
        co[k].owner = set[k];
        next[k].storage = set[k];
        next[k].byteOffset = 0;
        next[k].dtype = meta[k].first;
        next[k].shape = meta[k].second;
      }
      // inputs from a synchronous call (the first early block) may be host memory: gpuView stages them on the GPU
      in.clear();
      in.push_back(ownedView(mixed[0]));
      if (mixShared_) {
        in.push_back(ownedView(mixedAux[0][0]));
        in.push_back(ownedView(mixedAux[0][1]));
      } else {
        in.push_back(gpuView(o[3], 0));
      }
      in.push_back(sv);
      in.push_back(gpuView(o[2], 1));
      in.push_back(pool);
      in.push_back(gpuView(o[1], 2));
      in.push_back(pv);
      addStates(ffn_[i], kv, in);
      uint64_t t1 = nowNs();
      auto tk = ffn_[i].exe->runAsync(in, co);
      S.graphNs += nowNs() - t1;
      ++S.graphCalls;
      if (!tk) return tk.status();
      LK_RETURN_IF_ERROR(commitMix(i + 1, next[0], next[3]));
      mixDone = true;
      t1 = nowNs();
      LK_RETURN_IF_ERROR(ffn_[i].exe->wait(*tk));
      S.graphNs += nowNs() - t1;
      o = std::move(next);
      continue;
    }
    for (int c = 0; c < nc; ++c) {
      auto& o = outs[static_cast<size_t>(c)];
      const int64_t rows = o[1].shape[0];
      in.clear();
      in.push_back(ownedView(mixed[static_cast<size_t>(c)]));
      if (mixShared_) {
        in.push_back(ownedView(mixedAux[static_cast<size_t>(c)][0]));
        in.push_back(ownedView(mixedAux[static_cast<size_t>(c)][1]));
      } else {
        in.push_back(ownedView(o[3]));
      }
      in.push_back(hostView(slots.data() + off, DType::I32, {rows, topk_}));
      in.push_back(ownedView(o[2]));
      in.push_back(pool);
      in.push_back(ownedView(o[1]));
      in.push_back(hostView(&poss[static_cast<size_t>(c)], DType::I64, {1}));
      addStates(ffn_[i], kv, in);
      off += static_cast<size_t>(rows * topk_);
      // the last block's FFN ends with the head: only the last chunk's logits are kept (into the caller's row)
      const bool head = last && c == nc - 1;
      LK_RETURN_IF_ERROR(call(ffn_[i], in, tmp, head ? &logits : nullptr));
      if (early && !last) {  // learn the decode FFN's outputs: the next one-token forward runs it async
        auto& meta = ffnMeta_[i];
        meta.clear();
        for (const auto& x : tmp) meta.emplace_back(x.dtype, x.shape);
      }
      if (!last) o = tmp;
    }
  }
  return Status::ok();
}

}  // namespace lk::text
