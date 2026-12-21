// Out-of-core MoE runner (manifest "runner": {"kind": "moe_stream"}; MN5 L3.8, docs/impl-notes/mn5-cpp-driver-plan.md):
// the model's experts stay in one file on the SSD and are streamed into a GPU slot pool (+ a host-RAM second level)
// as the router picks them. The forward pass is a chain of graph entries of ONE multi-entry executable ("segments"):
// start -> per MoE block (mix_i while its experts are read, then ffn_i with the slot table) -> the last row's logits.
// The C++ port of models/mn5/model.py (ExpertCache + Mn5.forward / prefill) with the same defaults, so the same tokens.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <memory>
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
  bool ok = true;
  void finish(bool good);
  bool wait();  // -> ok
  bool done() const { return finished.load(std::memory_order_acquire); }
};
using JobRef = std::shared_ptr<ExpertJob>;

struct MoeStreamStats {
  int64_t hits = 0, misses = 0, hostHits = 0, ssdLoads = 0, hostLoads = 0, pfReads = 0, pfUsed = 0, pfWasted = 0;
  int64_t forwards = 0, graphCalls = 0;
  uint64_t waitNs = 0, beginNs = 0, graphNs = 0;  // read wait (finish), cache bookkeeping, graph calls
};

class ExpertCache {
 public:
  struct Options {
    bool coldPrefill = true, pfCold = true;
    int readers = 4;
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
  void prefetch(int mi, const int32_t* ids, size_t count);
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
  void submit(std::function<void()> fn);
  void dropDone();
  void readerLoop();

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
};

class MoeStreamRunner {
 public:
  // exe: the manifest's runner graph (multi-entry); kvGroups: how many state tensors the session passes (in order)
  static Expected<std::unique_ptr<MoeStreamRunner>> create(const json::Value& runner, std::shared_ptr<rt::Executable> exe,
                                                           const json::Value& stateSpec, rt::GpuContext* gpu);
  // ids[n] at positions pos .. pos + n - 1 (layer-major over chunks of runner.prefill_chunk rows); the last row's
  // logits f32[1, V] into `logits` (GPU-visible). kv: the session's state tensors (manifest kv_groups order).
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
  bool predicts_ = true;
};

}  // namespace lk::text
