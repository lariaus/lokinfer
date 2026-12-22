// Out-of-core MoE runner (manifest "runner": {"kind": "moe_stream"}; MN5 L3.8, docs/impl-notes/mn5-cpp-driver-plan.md):
// the model's experts stay in one file on the SSD and are streamed into a GPU slot pool (+ a host-RAM second level)
// as the router picks them. The forward pass is a chain of graph entries of ONE multi-entry executable ("segments"):
// start -> per MoE block (mix_i while its experts are read, then ffn_i with the slot table) -> the last row's logits.
// The C++ port of models/mn5/model.py (ExpertCache + Mn5.forward / prefill) with the same defaults, so the same tokens.
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <dispatch/dispatch.h>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "lokinfer/ir/status.h"
#include "lokinfer/runtime/runtime.h"
#include "lokinfer/text/json.h"

namespace lk::text {

// A job's completion (a reader thread fills a GPU slot). Shared by the cache's maps and the waiters.
struct ExpertJob {
  std::mutex mu;
  std::condition_variable cv;
  std::atomic<bool> finished{false};
  // 0 queued, 1 running (the read / copy into the slot), 2 cancelled (pf_cancel), 3 demoting (copiers), 4 demoted and
  // queued for its SSD read (still cancellable: the slot's bytes are untouched)
  std::atomic<int> state{0};
  int kind = 0;  // wait split: 0 SSD demand, 1 host demand, 2 SSD prefetch, 3 host prefetch
  int copiedFrom = 0;         // later promotions reading the host slot this job demotes into (never cancelled then)
  bool ok = true;
  void finish(bool good);
  bool wait();  // -> ok
  bool done() const { return finished.load(std::memory_order_acquire); }
};
using JobRef = std::shared_ptr<ExpertJob>;

struct MoeStreamStats {
  int64_t hits = 0, misses = 0, hostHits = 0, ssdLoads = 0, hostLoads = 0, pfReads = 0, pfUsed = 0, pfWasted = 0;
  int64_t pfSkipped = 0;  // pf_ssd_rank: SSD prefetches not made
  int64_t demotions = 0;  // GPU evictions copied to the host level
  int64_t pfCancelled = 0;  // pf_cancel: queued SSD prefetches dropped once the block's real experts were known
  int64_t gpuSlots = 0, hostSlots = 0;  // the two levels' sizes (host_auto picks the host one at load; pressure shrinks it)
  uint64_t waitKindNs[4] = {0, 0, 0, 0}, waitQueuedNs = 0;  // decode wait split (see ExpertJob::kind)
  int64_t waitKindN[4] = {0, 0, 0, 0};
  int64_t helped = 0;  // tasks the waiting main thread ran itself (waiter_help)
  uint64_t helpedNs = 0;  // time inside those tasks (part of waitNs)
  int64_t pressureEvents = 0;  // memory-pressure warnings that shrank the host level
  int64_t forwards = 0, graphCalls = 0;
  uint64_t waitNs = 0, beginNs = 0, graphNs = 0;  // read wait (finish), cache bookkeeping, graph calls
  // the prefill share (forward calls of > 1 row) of the totals above
  uint64_t prefillWaitNs = 0, prefillGraphNs = 0, prefillNs = 0;
  int64_t prefillSsdLoads = 0, prefillHostLoads = 0;
};

class ExpertCache {
 public:
  struct Options {
    bool coldPrefill = true, pfCold = true;
    int readers = 4;
    // pf_votes: a multi-row (prefill) prefetch only reads experts at least this many rows predict (0 = all; 3 = the
    // 12-21 sweep's knee: prefill SSD 27.87 -> 25.63 GB, TTFT -8 %, same tokens)
    int pfVotes = 0;
    // pf_ssd_rank: a one-row (decode) prefetch from the SSD only for prediction ranks < k (rank precision 0.97 .. 0.38);
    // host-level copies always (~0.1 ms vs ~0.6 ms per read); 0 = every rank
    int pfSsdRank = 0;
    // pf_cancel: begin() cancels the block's still-queued SSD prefetches its real experts don't need (the evicted
    // victim, untouched in its slot, comes back; its host demotion is undone). Prefill is SSD-bound with a deep queue:
    // most wrong prefill prefetches are still queued when the real ids arrive.
    bool pfCancel = false;
    // copiers (Fix D): host-level copies (promotions, and the demotion before an SSD read into the victim's slot) run
    // on their own threads, so the readers keep SSD reads in flight; 0 = everything on the readers
    int copiers = 0;
    // memory pressure: the host level shrinks on WARN (half) / CRITICAL (all) and regrows on NORMAL
    bool pressure = true;
    // waiter_help: the waiting main thread runs queued tasks (1 copier queue, 2 copier + reader queues, 3 as 1 but
    // not while the awaited job already runs), 0 = sleeps
    int waiterHelp = 0;
    // pf_defer (runner): SSD prefetches of router rank < this are not deferred (0 = all deferred)
    int pfDeferRank = 0;
  };
  ExpertCache(const std::string& file, size_t slotBytes, int nExperts, int nSlots, int nHost, rt::GpuContext* gpu,
              const Options& o);
  ~ExpertCache();
  Status status() const { return status_; }
  int slots() const { return n_; }
  size_t slotBytes() const { return slot_; }
  const std::shared_ptr<rt::Storage>& pool() const { return pool_; }
  // slots for the experts ids[rows * k] of MoE block mi; starts the missing reads; pending: what finish() waits for
  void begin(int mi, const int32_t* ids, size_t count, bool multiRow, std::vector<int32_t>& slotsOut,
             std::vector<JobRef>& pending);
  bool finish(const std::vector<JobRef>& pending);
  // ids[rows * k] in rank order per row (the router's top-k, best first)
  // phase: 0 every predicted expert, 1 only those in the host level (copies), 2 the rest (SSD reads; pf_defer)
  void prefetch(int mi, const int32_t* ids, size_t count, int k, int phase = 0);
  MoeStreamStats& stats() { return st_; }

 private:
  using Key = int64_t;  // mi * nExperts + e
  struct Src {
    bool host = false;
    int hostSlot = -1;
    JobRef hostDep;  // the demotion that wrote the host slot
    uint64_t off = 0;
  };
  bool load(Key k, int keepMi, const std::unordered_set<int>& keep, int& slot, JobRef& job);
  // what the last load() did (for pf_cancel's undo)
  struct LoadInfo {
    Key victim = -1;
    int demoteTo = -1;
    bool host = false;
  } last_;
  struct PfUndo {
    int slot;
    Key victim;
    int demoteTo;
    JobRef job;
  };
  std::unordered_map<Key, PfUndo> pfUndo_;
  bool cancelPf(Key k, const PfUndo& u);
  void submit(std::function<void()> fn);
  void submitCopy(std::function<void()> fn);  // the copier queue (the readers' queue without copiers)
  void dropDone();
  void readerLoop(std::deque<std::function<void()>>& q, std::condition_variable& cv);

  Status status_ = Status::ok();
  size_t slot_;
  int nExp_, n_, nHost_;
  Options o_;
  int fd_ = -1;
  std::shared_ptr<rt::Storage> pool_;
  uint8_t* l1_ = nullptr;
  uint8_t* l2_ = nullptr;
  size_t l2Bytes_ = 0;
  // LRU (front = least recent) key -> GPU slot
  std::list<std::pair<Key, int>> lru_;
  std::unordered_map<Key, std::list<std::pair<Key, int>>::iterator> map_;
  // host level LRU key -> (host slot, demotion job)
  std::list<std::pair<Key, std::pair<int, JobRef>>> lru2_;
  std::unordered_map<Key, decltype(lru2_)::iterator> map2_;
  std::vector<int> free_, free2_;
  std::vector<std::pair<int, JobRef>> held2_;
  std::unordered_map<Key, JobRef> inflight_;
  std::unordered_set<Key> pfKeys_, coldKeys_;
  int curMi_ = -1;
  std::unordered_set<int> curKeep_;
  bool cold_ = false;
  MoeStreamStats st_;
  // readers
  std::mutex qmu_;
  std::condition_variable qcv_;
  std::deque<std::function<void()>> q_;
  bool stop_ = false;
  std::vector<std::thread> threads_;
  std::deque<std::function<void()>> cq_;  // copiers (guarded by qmu_, woken by ccv_)
  std::condition_variable ccv_;
  bool inPf_ = false;  // load() called from prefetch()
  bool multi_ = false;  // the current block is a multi-row (prefill) one: its copies stay on the readers
  // memory pressure (dispatch source -> atomics, applied in load()): host slots given back to the OS
  std::atomic<int> pressure_{-1};  // -1 none pending, 0 normal, 1 warn, 2 critical
  int toRetire_ = 0;
  std::vector<int> retired_;
  void* pressureSrc_ = nullptr;
  dispatch_queue_t pressureQ_ = nullptr;  // serial: the destructor drains it after cancelling the source
  void applyPressure();
  std::vector<std::pair<int64_t, int>> pressureAt_;  // test hook (LOKINFER_MN5_PRESSURE_AT)
};

class MoeStreamRunner {
 public:
  // exe: the manifest's runner graph (multi-entry); kvGroups: how many state tensors the session passes (in order)
  static Expected<std::unique_ptr<MoeStreamRunner>> create(const json::Value& runner, std::shared_ptr<rt::Executable> exe,
                                                           const json::Value& stateSpec, rt::GpuContext* gpu);
  // ids[n] at positions pos .. pos + n - 1 (layer-major over chunks of runner.prefill_chunk rows); the last row's
  // logits f32[1, V] into `logits` (GPU-visible). kv: the session's state tensors (manifest kv_groups order).
  // A prompt longer than prefill_window rows runs as consecutive windows (each one layer-major through every block;
  // the session state carries over as between chat turns): the held activations (~80 KB / row: the f32[3, T, 3072]
  // residual in + out, the mixer aux) stay bounded at the cost of one more expert sweep per window.
  Status forward(const int64_t* ids, int n, int64_t pos, const std::vector<rt::TensorView>& kv,
                 const rt::TensorView& logits);
  MoeStreamStats& stats() { return cache_->stats(); }
  int chunk() const { return chunk_; }

 private:
  struct Seg {
    rt::Executable* exe = nullptr;
    std::vector<int> states;  // layers whose state tensors follow the fixed inputs
  };
  Status call(Seg& s, std::vector<rt::TensorView>& in, std::vector<rt::OwnedTensor>& out,
              const rt::TensorView* logits);
  void addStates(const Seg& s, const std::vector<rt::TensorView>& kv, std::vector<rt::TensorView>& in) const;

  std::shared_ptr<rt::Executable> exe_;
  Seg start_;
  std::vector<Seg> mix_, ffn_;  // per MoE block
  std::vector<int> layerFirst_, layerCount_;  // a layer's state tensors in kv
  std::unique_ptr<ExpertCache> cache_;
  int topk_ = 10, chunk_ = 1024;
  int window_ = 0;  // prefill_window rows (a multiple of chunk_); 0 = the whole prompt in one layer-major pass
  Status forwardWindow(const int64_t* ids, int n, int64_t pos, const std::vector<rt::TensorView>& kv,
                       const rt::TensorView& logits);
  bool predicts_ = true;
  // async_mix (MN5 L3.8 step 8): a one-chunk forward commits each block's mixer without waiting for it (runAsync into
  // mixBuf_, position in posBuf_); its FFN, committed once the experts are read, queues behind it on the GPU
  rt::GpuContext* gpu_ = nullptr;
  bool asyncMix_ = false;
  bool releaseArenas_ = false;  // free the prefill-sized arenas after each prefill forward (runner release_arenas)
  std::shared_ptr<rt::Storage> posBuf_, mixBuf_;
  size_t mixBytes_ = 0;
  // early_mix (MN5 L3, 2026-12-22): a one-token forward commits block i's FFN without waiting (runAsync into ffnOut_,
  // double-buffered), then block i+1's mixer behind it (its input = the FFN's streams, on the GPU), THEN waits for the
  // FFN and reads the next expert ids: the mixer runs while the host does the readback round trip. Needs async_mix.
  bool earlyMix_ = false;
  // pf_defer: decode makes the host-level prefetches at once but submits the SSD ones only after the block's demand
  // reads landed (they share the SSD: a read takes 0.89 ms alone, 1.83 ms with 3 others in flight)
  bool pfDefer_ = false;
  std::shared_ptr<rt::Storage> mixBuf2_;  // the mixer output of odd blocks (mixBuf_ = even): never aliases in flight
  std::shared_ptr<rt::Storage> slotBuf_[2];
  std::shared_ptr<rt::Storage> stage_[4];  // host-memory inputs copied to the GPU (early FFN: 0-2, the mixer's sc: 3)
  // mix_shared (manifest runner, 12-22): mix_i(s, sc, pos, st) -> (s, shared f16[T, 3072], z f16[T, 768]) and ffn_i
  // takes (s, shared, z, slots, ...): the shared expert + latent_down run in the mixer, before the expert wait
  bool mixShared_ = false;
  std::shared_ptr<rt::Storage> mixAux_[2][2];  // [block parity][shared, z]: the async mixer's extra outputs
  std::vector<std::shared_ptr<rt::Storage>> ffnOut_[2];
  std::vector<size_t> ffnOutBytes_;
  // per block, the decode FFN's outputs (dtype, shape), learned from its first synchronous one-token call
  std::vector<std::vector<std::pair<DType, std::vector<int64_t>>>> ffnMeta_;
};

}  // namespace lk::text
