// Metal 4 GPU context (internal to the runtime and GPU kernels).
//
// One command queue, a reused allocator/command buffer, one compute encoder
// per GPU segment, an argument table and a residency set holding every
// buffer the runtime creates. Kernel parameters go in a per-segment ring
// buffer (Metal 4 has no setBytes). Baseline barrier policy: a dispatch->
// dispatch barrier before every dispatch after the first in an encoder
// (correct for any dependency; dependency-level barriers come later).
#pragma once

#include <cstddef>
#include <atomic>
#include <functional>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "lokinfer/ir/ir.h"
#include "lokinfer/ir/status.h"

namespace MTL {
class Device;
class Buffer;
class ComputePipelineState;
class ResidencySet;
class SharedEvent;
class Library;
class IndirectCommandBuffer;
class Allocation;
}  // namespace MTL
namespace MTL4 {
class CommandQueue;
class CommandAllocator;
class CommandBuffer;
class CommitOptions;
class CommitFeedback;
class ComputeCommandEncoder;
class ArgumentTable;
}  // namespace MTL4

namespace lk::rt {

class GpuReplay;  // gpu_replay.h

// Overrides where the kernel metallib is loaded from (default: build-time
// path, or $LOKINFER_METALLIB).
void setMetallibPath(std::string path);
// The metallib path in use (setMetallibPath / $LOKINFER_METALLIB / build-time default). Optional libraries (megakernels/)
// load their own metallib from the same directory.
std::string currentMetallibPath();

class GpuContext {
 public:
  ~GpuContext();
  // Process-wide context (one device, queue and residency set shared by every
  // executable and tensor). Created on first use.
  static Expected<GpuContext*> shared();
  // Whether a shared context already exists (without creating one).
  static GpuContext* existing();

  MTL::Device* device() const { return device_; }
  // Cached pipeline for a kernel function in the metallib (null + error log if missing).
  // optional: a missing function returns nullptr without the "not in metallib" warning
  MTL::ComputePipelineState* pipeline(const std::string& function, bool optional = false);
  // The models a LOKINFER_MODELS build's metallib was built for ("kokoro", comma-separated; from its empty marker
  // kernels lk_build_model_<name>), "" for an all-models metallib.
  std::string builtModels();
  // Same, specialized with bool function constants {index, value} (cached per function + values). For vendored kernels
  // that use [[function_constant]] (MLX's steel *_nax GEMMs: has_batch 10, use_out_source 100, do_axpby 110, align_* 200-202).
  MTL::ComputePipelineState* pipelineBools(const std::string& function, const std::vector<std::pair<int, bool>>& constants);

  // ---- encoding (used by GPU kernel run functions)
  // Opens the command buffer / encoder if needed and inserts the barrier policy.
  MTL4::ComputeCommandEncoder* beginDispatch();
  // Binds buffer index `slot` to a GPU address.
  void bind(uint32_t slot, MTL::Buffer* buffer, uint64_t offset);
  // Copies `size` bytes of parameters into the ring buffer and binds them at `slot`.
  void bindParams(uint32_t slot, const void* data, size_t size);
  // Dispatches with the current argument table.
  void dispatch(MTL::ComputePipelineState* pso, uint64_t gridX, uint64_t gridY, uint64_t gridZ, uint64_t tgX,
                uint64_t tgY, uint64_t tgZ);
  void dispatchThreadgroups(MTL::ComputePipelineState* pso, uint64_t groupsX, uint64_t groupsY, uint64_t groupsZ,
                            uint64_t tgX, uint64_t tgY, uint64_t tgZ);

  // Barrier policy for the next dispatch: the executable clears it when the
  // next kernel's buffer ranges don't conflict with any dispatch since the
  // last barrier. Every later dispatch (e.g. a kernel's 2nd internal
  // dispatch) defaults back to a barrier.
  void setNextBarrier(bool needed) { nextBarrier_ = needed; }
  // Incremented whenever a segment is committed (hazard tracking resets).
  uint64_t segmentId() const { return segmentId_; }

  // Library kernels (MPS) that encode their own dispatch call this afterwards;
  // our argument table is re-bound before the next dispatch.
  void noteExternalDispatch() {
    ++dispatchesInEncoder_;
    tableDirty_ = true;
    if (profiling_) profileLogDispatch(nullptr, 0, 0, 0, 0, 0, 0, false);
    if (recorder_) recorderFail("a kernel encoded its own GPU work (MPS)");
  }

  // ---- record/replay (gpu_replay.h). While a recorder is set, every dispatch is also teed into it.
  // A kernel the replay can't reproduce calls this during its run (e.g. the megakernels: raw GPU addresses of their
  // operands inside a params block, which the replay would freeze at the recorded call's buffers; a persistent
  // pipeline not built for indirect command buffers): record/replay turns off for that executable.
  void disableReplay(const char* why) {
    if (recorder_) recorderFail(why);
  }
  void setRecorder(GpuReplay* r) { recorder_ = r; }
  GpuReplay* recorder() const { return recorder_; }
  // The hazard tracker's decision for the next kernel (the executable sets it before each GPU kernel).
  bool nextBarrierPending() const { return nextBarrier_; }
  // Encodes `count` commands of an indirect command buffer into the current segment, after a barrier when the
  // encoder already holds work; later dispatches get a barrier against it.
  // exec != nullptr: copy icb into exec first and execute exec (icb itself is never executed)
  void executeIndirect(MTL::IndirectCommandBuffer* icb, uint32_t count, MTL::IndirectCommandBuffer* exec = nullptr);
  // A GPU copy in the open command buffer, ordered after every earlier dispatch (runAsync: an output that can't be
  // written in place is copied into the caller's buffer on the GPU instead of a commit + wait + memcpy).
  void copyBuffer(void* srcMtl, size_t srcOff, void* dstMtl, size_t dstOff, size_t bytes);
  // `pso`'s function compiled with supportIndirectCommandBuffers (cached; made resident, as ICBs require).
  MTL::ComputePipelineState* icbPipeline(MTL::ComputePipelineState* pso);
  // Adds an allocation (ICB, buffer) to the residency set.
  void makeResident(MTL::Allocation* a);

  // Takes ownership of one +1 reference to an Objective-C object (CFRelease'd
  // after the current segment completes).
  void keepAlive(void* retainedObject) { keepAlive_.push_back(retainedObject); }

  // Ends the segment, commits and waits for completion of everything committed (no-op if nothing encoded or
  // in flight).
  void commitAndWait();
  // commitAndWait, then commits pending residency-set removals now. The set keeps every allocation it holds alive
  // until it is committed, and it was only committed at the next encode: a freed model's weights (3.6 GB for
  // Qwen3-ASR) stayed allocated until the next GPU call (2026-11-06; on the iPhone, through a following CPU-only
  // session). Call after freeing big buffers outside a run.
  void trim();
  // Commits the residency set and requests residency now (2026-11-13, I4.37): wrapping a model's weights only adds
  // them to the set; making them resident costs ~240 ms per 2.6 GB (per byte, not per buffer) and used to land on the
  // model's first call. Also starts the keep-alive window, so the weights stay wired until the first call.
  void makeResident();
  // The context is one shared encoder: every thread that encodes, commits or waits holds this (recursive: kernels
  // commit inside a run). Executable::run holds it for the whole call; the entry points below lock it themselves.
  std::recursive_mutex& mutex() { return mu_; }
  // Ends the segment and commits it without waiting, so the CPU can work while the GPU runs it. At most one
  // segment is in flight: the next segment's first dispatch (or commitAndWait) waits for it, then releases
  // its deferred buffers / objects.
  void commitAsync();
  // The event value the last committed segment signals: a ticket for waitUpTo (Executable::runAsync).
  uint64_t lastCommitted() const { return eventValue_; }
  // Waits until every segment committed up to `value` completed and releases what they held; later segments stay in
  // flight. When nothing is left in flight, also checks the commit sentinels and drains the segment pool (as
  // commitAndWait does when the GPU goes idle).
  void waitUpTo(uint64_t value);
  // Estimated GPU work (FLOPs) a kernel just encoded. With a work budget (iOS), the open command buffer is committed
  // once the work encoded into it passes the budget: iOS aborts a command buffer that runs too long ("GPU timeout",
  // MTL4CommandQueueErrorDomain 1), e.g. a 1473-row Qwen3-ASR prefill, ~0.6 s of GPU work per buffer when only the
  // params ring split them. Decode GEMVs report ~no work: no extra commits.
  void addWork(double flops);
  // Non-perturbing GPU timing (prof-lokinfer overhead): with recording on, every committed command buffer's
  // GPUStartTime / GPUEndTime from its commit feedback (seconds, the host clock of hostTime()). No per-kernel
  // timestamps, so calls run at full speed.
  void setRecordCommandBufferTimes(bool on);
  std::vector<std::pair<double, double>> takeCommandBufferTimes();
  static double hostTime();
  uint64_t residencyCommits() const { return residencyCommits_; }
  uint64_t commits() const { return commits_.load(); }
  uint64_t dispatchCount() const { return dispatchCount_; }
  uint64_t barrierCount() const { return barrierCount_; }  // mach_absolute_time in seconds (CACurrentMediaTime's clock)
  double workBudget() const { return workBudget_; }
  void setWorkBudget(double flops) { workBudget_ = flops; }  // per call (RuntimeOptions gpu.work_budget_gflop)
  bool hasOpenSegment() const { return cmdOpen_; }
  // A committed command buffer failed (GPU fault, timeout, out of memory; reported by Metal's commit feedback):
  // returns the error once and clears it. Waits stop blocking while an error is pending (a failed command buffer
  // may never signal its event, which used to hang the caller forever).
  std::string takeGpuError();
  // Command buffers that may exist at once (open + in flight); see slots_.
  size_t maxSegments() const { return slots_.size(); }
  // Changes it (1-4; drains the GPU first). Tests and A/B runs; the default comes from $LOKINFER_GPU_INFLIGHT.
  void setMaxSegments(size_t n);

  // ---- memory
  bool threadgroupFits(MTL::ComputePipelineState* pso, uint64_t threads);  // else records a GPU error
  MTL::Buffer* wrapNoCopy(void* data, size_t size);
  MTL::Buffer* newSharedBuffer(size_t size);  // measurement only (LOKINFER_EXP_METAL_ALLOC)  // retained; added to the residency set
  void releaseBuffer(MTL::Buffer* b);
  // Commits the residency set's pending changes now (bug X1): a released allocation is only removed from the set
  // (which keeps it alive, memory included) at the next commit, i.e. the next GPU call. Freeing a big model and
  // building another before any GPU call left the old one's memory allocated until then.
  void commitPendingResidency();
  // Same deferred release for any resident allocation (indirect command buffers).
  void releaseAllocation(MTL::Allocation* a);
  // Adopts a foreign MTLBuffer (e.g. a torch MPS tensor's) into the residency set.
  void adopt(MTL::Buffer* b);
  static void* contents(void* mtlBuffer);

  // ---- profiling (prof-lokinfer, docs/profiling.md). Inert unless an executable records a profile: the only
  // cost when off is one predictable branch per dispatch.
  // Starts recording a call: per-kernel GPU timestamps in a Metal 4 counter heap (room for `maxStamps`) and a
  // log of every dispatch. Returns false when timestamps are unavailable (the dispatch log still works).
  bool profileStart(uint32_t maxStamps, bool dispatchStamps = false);
  // Tags the following dispatches with kernel `tag`; the kernel's first dispatch writes its begin timestamp right
  // after its barrier, profileKernelEnd() the end timestamp after its last dispatch.
  void profileKernelBegin(int32_t tag) {
    profTag_ = tag;
    profBeginPending_ = profiling_;
  }
  void profileKernelEnd();
  // CPU time spent waiting for the in-flight segment (waitInflight) since the last call: the part of a GPU kernel's
  // "encode" wall time that is really the CPU blocked on the previous segment (one segment in flight at a time).
  int64_t profileTakeWaitNs() {
    int64_t w = profWaitNs_;
    profWaitNs_ = 0;
    return w;
  }
  struct ProfStamp {
    int32_t tag;
    int64_t beginNs, endNs;  // CLOCK_UPTIME_RAW nanoseconds; -1 when missing
  };
  struct ProfDispatch {
    int32_t tag;
    std::string function;  // metallib function, or "(MPS)" for library-encoded work
    uint32_t grid[3], group[3];
    bool threadgroups;  // grid counts threadgroups (dispatchThreadgroups) instead of threads
    uint32_t stampSlot = ~0u;  // per-dispatch end timestamp (profile level 2), resolved into endNs
    int64_t endNs = -1;
  };
  bool profDispatchStamps_ = false;  // profile level 2: a timestamp after every dispatch
  // Ends the recording (call after gpuFinish): resolves the timestamps.
  void profileStop(std::vector<ProfStamp>& stamps, std::vector<ProfDispatch>& dispatches);
  // Device info + pipeline statistics of metallib functions (all when `functions` is empty) as JSON; with
  // `archivePath`, also serializes a binary archive holding their native GPU code.
  std::string inspectJson(const std::vector<std::string>& functions, const std::string& archivePath);

 private:
  GpuContext() = default;
  static Expected<std::unique_ptr<GpuContext>> create();
  void commitResidency();
  void endAndCommit();
  double workBudget_ = 0;  // FLOPs per command buffer (0 = no budget); see addWork
  // Residency keep-alive (llama.cpp ggml-metal-device.m, PR 17766): macOS unwires a residency set's memory after ~1 s
  // without GPU work, and the next calls page it back in (llama.cpp: 192 -> 300-1377 ms per decode; ours: Qwen
  // decode 9.5 -> 44 ms after a 2 s pause). A heartbeat thread re-requests residency every 5 ms until keepAliveS_
  // seconds after the last commit (LOKINFER_GPU_KEEP_ALIVE_S; 0 = off).
  std::atomic<double> keepAliveS_{180};
  std::atomic<int64_t> lastCommitNs_{0};
  std::atomic<bool> heartbeatStop_{false};
  std::thread heartbeat_;
  void startHeartbeat();

 public:
  void setKeepAlive(double s);
  // gpu.detach_min_mb: allocations of at least `minBytes` created from now on go to the side set, attached to every
  // command buffer instead of the queue (0 = off)
  void setDetach(size_t minBytes);
  std::atomic<int64_t> waitSpinUs_{2000};  // gpu.wait_spin_ms: GPU waits spin this long before blocking
  void setWaitSpinMs(double ms) { waitSpinUs_ = int64_t(ms * 1000.0); }
  // gpu.wait_predict (2026-12-01): sleep through the predicted part of a GPU wait, then spin for the rest (waitEvent)
  std::atomic<int> waitPredict_{0};  // off: Mac qkv 2048 11.6 -> 11.9-12.4 ms, 32 rows 0.37 -> 0.42 (sleeping slows the call)
  void setWaitPredict(bool on) { waitPredict_ = on ? 1 : 0; }
  std::atomic<int> waitSpinLong_{0};  // gpu.wait_spin_long: 1 = spin the window even for waits predicted longer
  void setWaitSpinLong(bool on) { waitSpinLong_ = on ? 1 : 0; }
  int64_t waitNs_[2] = {0, 0};  // the last two measured waits (ns); prediction = the smaller (calls of mixed sizes)  // gpu.keep_alive_s (process-wide); starts the heartbeat on first use

 private:
  double workEncoded_ = 0;
  void waitInflight();
  void waitEvent(uint64_t value);

  MTL::Device* device_ = nullptr;
  MTL::Library* library_ = nullptr;
  MTL4::CommandQueue* queue_ = nullptr;
  MTL4::CommandAllocator* allocator_ = nullptr;
  MTL4::CommandBuffer* cmd_ = nullptr;
  MTL4::ComputeCommandEncoder* encoder_ = nullptr;
  MTL4::ArgumentTable* table_ = nullptr;
  MTL::ResidencySet* residency_ = nullptr;
  // gpu.detach_min_mb (env LOKINFER_GPU_DETACH_MIN_MB, default 0 = off; MN5 L3.8 step 8c): allocations of at least
  // this size go into a second set that is committed + requested resident but NOT attached to the queue. A queue-
  // attached set past ~12 GB costs every back-to-back command buffer ~0.45 ms on the GPU (12-22 micro-test: 16 GB
  // attached 0.494 ms / buffer vs 0.048 detached); keeping the big expert pool out of it lets a ~16 GB working set run
  // without that cliff.
  MTL::ResidencySet* side_ = nullptr;
  size_t sideMinBytes_ = 0;
  // LOKINFER_GPU_DETACH_PERCB=1: every command buffer attaches the side set (useResidencySet: Metal's documented
  // route; 12-22 micro-test: a 10 GB set attached per buffer costs nothing, the same set on the queue past ~12 GB
  // does); 0: the side set is only requested resident
  bool sidePerCb_ = false;
  std::unordered_set<MTL::Allocation*> sideAllocs_;
  void addAllocationFor(MTL::Allocation* b, size_t size);
  void dropAllocation(MTL::Allocation* b);
  MTL::SharedEvent* event_ = nullptr;
  uint64_t eventValue_ = 0;
  bool residencyDirty_ = false;
  // Wrapped (host-allocated) buffers are committed + requested resident every residentChunk_ bytes as they are created,
  // not only when the model is built (2026-12-18, Qwen3.8 27B: 18 GB of freshly written weight copies sat unwired until
  // the build, the memory compressor packed them (18 GB compressed, swap growing, pressure "warn", the desktop froze),
  // then unpacked them to wire them). 0 = off. LOKINFER_GPU_RESIDENT_CHUNK_MB.
  size_t residentChunk_ = size_t(1) << 30;
  size_t pendingWrapBytes_ = 0;
  bool cmdOpen_ = false;
  bool tableDirty_ = false;
  bool nextBarrier_ = true;
  bool lastBarrier_ = false;  // the barrier decision of the latest beginDispatch (recorded with the dispatch)
  uint64_t segmentId_ = 0;
  uint32_t dispatchesInEncoder_ = 0;
  // Parameter ring (shared memory, reset per segment).
  MTL::Buffer* params_ = nullptr;
  size_t paramsOffset_ = 0;
  size_t paramsCapacity_ = 0;
  std::unordered_map<std::string, MTL::ComputePipelineState*> pipelines_;
  std::unordered_map<MTL::Buffer*, int> adopted_;
  std::vector<void*> keepAlive_;
  std::vector<MTL::Allocation*> pendingRelease_;
  void* segmentPool_ = nullptr;  // NS::AutoreleasePool* spanning one segment
  // The committed-but-unfinished segment (commitAsync) and what to release once it completes.
  // Committed-but-unfinished segments, oldest first (commitAsync), each with what to release once it completes.
  // At most `slots_.size()` command buffers exist at a time (open + in flight): $LOKINFER_GPU_INFLIGHT, default 2
  // (1 = the open segment waits for the previous one); each slot owns an allocator, a command buffer and a params ring.
  struct Inflight {
    uint64_t value;  // event value signaled when it completes
    std::vector<void*> keepAlive;
    std::vector<MTL::Allocation*> release;
    void* pool;
  };
  std::vector<Inflight> inflight_;
  struct SegSlot {
    MTL4::CommandAllocator* allocator;
    MTL4::CommandBuffer* cmd;
    MTL::Buffer* params;
  };
  std::vector<SegSlot> slots_;
  size_t nextSlot_ = 0;
  size_t lastSlot_ = 0;  // slot of the most recent segment (reused while nothing is in flight)
  bool queueBarrier_ = false;
  std::function<void(MTL4::CommitFeedback*)> onFeedback_;  // attached to every commit's options (endAndCommit)
  uint64_t dispatchCount_ = 0, barrierCount_ = 0;          // dispatches / barriers encoded so far (overhead tool)
  uint64_t residencyCommits_ = 0;                          // residency-set commits so far (overhead tool)
  bool cbTimesOn_ = false;                                 // record each command buffer's GPU start / end
  std::vector<std::pair<double, double>> cbTimes_;         // guarded by gpuErrorMu_ (written on Metal's thread)
  std::atomic<bool> gpuFailed_{false};
  std::mutex gpuErrorMu_;
  // Commit feedback arrives on Metal's thread, possibly after the event signal a wait returned on: commitAndWait waits
  // until every commit so far has its feedback, so a failure is reported by the call that caused it (never a later
  // call, never lost). Guarded by gpuErrorMu_.
  std::atomic<uint64_t> commits_{0};
  std::atomic<uint64_t> feedbacks_{0};
  std::condition_variable feedbackCv_;
  void waitFeedback();
  // Sentinel: a 1-thread dispatch at the end of every command buffer copies req[slot] to res[slot] (one shared
  // buffer: 4096 request words, then 4096 result words). After the completion event, res == req for every committed
  // segment means success with no feedback wait; a missing marker = a failed buffer: wait for its feedback (error).
  static constexpr uint32_t kSentinelSlots = 4096;
  MTL::Buffer* sentinel_ = nullptr;
  MTL::ComputePipelineState* sentinelPso_ = nullptr;
  std::vector<std::pair<uint32_t, uint32_t>> pendingSentinels_;  // (slot, marker) committed since the last check
  void encodeSentinel();
  void checkSentinels();
  std::recursive_mutex mu_;
  std::string gpuError_;
  uint64_t skipUpTo_ = 0;  // events up to this value belong to failed work: never wait for them  // the open segment must wait for the queue's earlier (in-flight) work
  void waitOldest();
  void retire(Inflight& f);
  // Profiling state (see profileStart).
  void profileStamp(int32_t tag, bool begin);
  void profileLogDispatch(MTL::ComputePipelineState* pso, uint64_t gx, uint64_t gy, uint64_t gz, uint64_t tx,
                          uint64_t ty, uint64_t tz, bool groups);
  bool profiling_ = false;
  int64_t profWaitNs_ = 0;
  bool profBeginPending_ = false;
  bool profKernelStamped_ = false;
  int32_t profTag_ = -1;
  void* counterHeap_ = nullptr;  // MTL4::CounterHeap*
  uint32_t counterCapacity_ = 0;
  uint32_t stampCount_ = 0;
  struct StampSlots {
    int32_t tag;
    uint32_t begin, end;  // counter heap indices; ~0u when not written
  };
  std::vector<StampSlots> stamps_;
  std::vector<ProfDispatch> profDispatches_;
  std::unordered_map<const void*, std::string> psoNames_;
  // LOKINFER_DEBUG_SKIP_KERNELS="name,name": dispatches of kernels whose function name contains one of these are not
  // encoded (WRONG results; timing-only bounds: "what would removing this kernel save?", I4.55)
  std::vector<std::string> debugSkip_;
  bool skipDispatch(const void* pso) const;
  // record/replay
  void recorderFail(const char* why);
  GpuReplay* recorder_ = nullptr;
  std::unordered_map<const void*, MTL::ComputePipelineState*> icbPipelines_;
};

// Hooks used by the executable.
void* gpuWrapNoCopy(GpuContext* gpu, void* data, size_t size);
void gpuReleaseBuffer(void* mtlBuffer);
void gpuSync(GpuContext& gpu, SyncKind kind);
void gpuFinish(GpuContext& gpu);
// MTLDevice.currentAllocatedSize of the shared context (0 when none exists yet).
uint64_t gpuAllocatedBytes();
// Bug X1 (docs/impl-notes/bug-x1-large-weights.md): "" if `bytes` more GPU memory fits the GPU working-set limit,
// else the error. Every allocation sits in the context's one residency set, so the GPU must wire all of it; past the
// OS wire limit (macOS: vm.global_user_wire_limit, ~= recommendedMaxWorkingSetSize) newBuffer still succeeds but
// the kernel refuses to wire part of it and the GPU reads zeros (or pages until the watchdog fires) with no error.
// Limit: recommendedMaxWorkingSetSize on macOS, off on iOS (jetsam limits apply there instead);
// $LOKINFER_GPU_WORKING_SET_LIMIT_MB overrides it (0 = off; tests use a small value).
std::string gpuWorkingSetCheck(GpuContext* gpu, size_t bytes);

}  // namespace lk::rt
