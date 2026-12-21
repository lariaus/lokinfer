// Out-of-core MoE runner: see moe_stream.h. Port of models/mn5/model.py ExpertCache (default options: cold_prefill,
// pf_cold, host level, prefetch of the next block's predicted experts) and Mn5.forward / Mn5.prefill.
#include "moe_stream.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>

namespace lk::text {

namespace {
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
  if (nHost_ > 0) {  // pages appear on first use (anonymous memory)
    l2Bytes_ = static_cast<size_t>(nHost_) * slot_;
    void* p = mmap(nullptr, l2Bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) {
      status_ = Status::error("out of memory for the host expert level");
      return;
    }
    l2_ = static_cast<uint8_t*>(p);
  }
  for (int s = n_ - 1; s >= 0; --s) free_.push_back(s);
  for (int s = nHost_ - 1; s >= 0; --s) free2_.push_back(s);
  for (int i = 0; i < std::max(1, o_.readers); ++i) threads_.emplace_back([this] { readerLoop(); });
}

ExpertCache::~ExpertCache() {
  {
    std::lock_guard<std::mutex> l(qmu_);
    stop_ = true;
  }
  qcv_.notify_all();
  for (auto& t : threads_) t.join();
  if (fd_ >= 0) ::close(fd_);
  if (l2_) munmap(l2_, l2Bytes_);
}

void ExpertCache::readerLoop() {
  for (;;) {
    std::function<void()> fn;
    {
      std::unique_lock<std::mutex> l(qmu_);
      qcv_.wait(l, [&] { return stop_ || !q_.empty(); });
      if (q_.empty()) return;
      fn = std::move(q_.front());
      q_.pop_front();
    }
    fn();
  }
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
  if (vk >= 0 && nHost_ > 0) {
    if (free2_.empty()) {  // release the host slots whose promotion copy is done
      std::vector<std::pair<int, JobRef>> keepHeld;
      for (auto& [h, f] : held2_) {
        if (f->done()) free2_.push_back(h);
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
    lru2_.erase(h->second);
    map2_.erase(h);
    ++st_.hostHits;
    ++st_.hostLoads;
  } else {
    src.off = static_cast<uint64_t>(k) * slot_;
    ++st_.ssdLoads;
  }
  job = std::make_shared<ExpertJob>();
  const int s = slot;
  submit([this, s, demoteTo, demoteDep, src, job] {
    bool ok = true;
    uint8_t* dst = l1_ + static_cast<size_t>(s) * slot_;
    if (demoteTo >= 0) {
      if (demoteDep) demoteDep->wait();
      std::memcpy(l2_ + static_cast<size_t>(demoteTo) * slot_, dst, slot_);
    }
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
  });
  if (src.host) held2_.emplace_back(src.hostSlot, job);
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
  for (const auto& j : pending) ok = j->wait() && ok;
  st_.waitNs += nowNs() - t0;
  return ok;
}

void ExpertCache::prefetch(int mi, const int32_t* ids, size_t count) {
  const uint64_t t0 = nowNs();
  std::vector<int> u(ids, ids + count);
  std::sort(u.begin(), u.end());
  u.erase(std::unique(u.begin(), u.end()), u.end());
  const Key base = static_cast<Key>(mi) * nExp_;
  for (int e : u) {
    const Key k = base + e;
    if (map_.count(k)) continue;
    int s;
    JobRef j;
    if (!load(k, curMi_, curKeep_, s, j)) break;
    ++st_.pfReads;
    pfKeys_.insert(k);
  }
  st_.beginNs += nowNs() - t0;
}

// ---------------------------------------------------------------------------------------------------------------------
Expected<std::unique_ptr<MoeStreamRunner>> MoeStreamRunner::create(const json::Value& r, std::shared_ptr<rt::Executable> exe,
                                                                   const json::Value& stateSpec, rt::GpuContext* gpu) {
  auto run = std::unique_ptr<MoeStreamRunner>(new MoeStreamRunner());
  MoeStreamRunner& m = *run;
  m.exe_ = std::move(exe);
  m.topk_ = static_cast<int>(r["top_k"].asInt(10));
  m.chunk_ = static_cast<int>(r["prefill_chunk"].asInt(1024));
  m.predicts_ = r["predicts_next"].kind != json::Value::Kind::Bool || r["predicts_next"].boolean;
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
  double gpuGb = ec["gpu_cache_gb"].asDouble(0.0);
  if (gpuGb <= 0) gpuGb = ec["gpu_budget_gb"].asDouble(11.0) - ec["other_gb"].asDouble(0.6) - trunkGb;
  const int nSlots = std::max(64, static_cast<int>(static_cast<int64_t>(gpuGb * 1e9) / static_cast<int64_t>(slot)));
  const int nHost = static_cast<int>(static_cast<int64_t>(ec["host_gb"].asDouble(6.0) * 1e9) / static_cast<int64_t>(slot));
  ExpertCache::Options o;
  o.readers = static_cast<int>(ec["readers"].asInt(4));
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
  ++stats().forwards;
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
  const rt::TensorView poolBase = [&] {
    rt::TensorView v;
    v.data = cache_->pool()->data;
    v.dtype = DType::U8;
    v.mtlBuffer = cache_->pool()->mtlBuffer;
    v.owner = cache_->pool();
    return v;
  }();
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
    if (predicts_ && !pred.empty() && i + 1 < mix_.size()) cache_->prefetch(static_cast<int>(i + 1), pred.data(), pred.size());
    for (int c = 0; c < nc; ++c) {
      in.clear();
      in.push_back(ownedView(outs[static_cast<size_t>(c)][0]));
      in.push_back(hostView(&poss[static_cast<size_t>(c)], DType::I64, {1}));
      addStates(mix_[i], kv, in);
      LK_RETURN_IF_ERROR(call(mix_[i], in, tmp, nullptr));
      mixed[static_cast<size_t>(c)] = tmp[0];
    }
    if (!cache_->finish(pending)) return Status::error("expert read failed");
    rt::TensorView pool = poolBase;
    // (the storage size is rounded up to a page: the row width is the slot size, not size / slots)
    pool.shape = {cache_->slots(), static_cast<int64_t>(cache_->slotBytes())};
    size_t off = 0;
    const bool last = i + 1 == mix_.size();
    for (int c = 0; c < nc; ++c) {
      auto& o = outs[static_cast<size_t>(c)];
      const int64_t rows = o[1].shape[0];
      in.clear();
      in.push_back(ownedView(mixed[static_cast<size_t>(c)]));
      in.push_back(ownedView(o[3]));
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
      if (!last) o = tmp;
    }
  }
  return Status::ok();
}

}  // namespace lk::text
