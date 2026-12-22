// metal-cpp implementation of GpuContext (the only TU defining the
// metal-cpp private implementation symbols).
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#include <mach/mach_time.h>
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <CoreFoundation/CoreFoundation.h>
#include <TargetConditionals.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstring>

#include "gpu_internal.h"
#include "gpu_replay.h"

namespace lk::rt {

namespace {

std::string& metallibPath() {
  static std::string p = [] {
    if (const char* env = std::getenv("LOKINFER_METALLIB")) return std::string(env);
#ifdef LOKINFER_DEFAULT_METALLIB
    return std::string(LOKINFER_DEFAULT_METALLIB);
#else
    return std::string("lokinfer.metallib");
#endif
  }();
  return p;
}

constexpr size_t kParamsCapacity = 1 << 20;
constexpr uint32_t kMaxBindings = 16;

}  // namespace

void setMetallibPath(std::string path) { metallibPath() = std::move(path); }
std::string currentMetallibPath() { return metallibPath(); }

GpuContext::~GpuContext() {
  commitAndWait();
  heartbeatStop_ = true;
  if (heartbeat_.joinable()) heartbeat_.join();
  for (auto& [n, p] : pipelines_) p->release();
  if (counterHeap_) static_cast<MTL4::CounterHeap*>(counterHeap_)->release();
  for (SegSlot& sl : slots_) {
    sl.params->release();
    sl.cmd->release();
    sl.allocator->release();
  }
  if (table_) table_->release();
  if (sentinel_) sentinel_->release();
  if (queue_) queue_->release();
  if (event_) event_->release();
  if (residency_) residency_->release();
  if (side_) side_->release();
  if (library_) library_->release();
  if (device_) device_->release();
}

Expected<std::unique_ptr<GpuContext>> GpuContext::create() {
  std::unique_ptr<GpuContext> g(new GpuContext());
  NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
  g->device_ = MTL::CreateSystemDefaultDevice();
  if (!g->device_) {
    pool->release();
    return Status::error("no Metal device");
  }
  if (!g->device_->supportsFamily(MTL::GPUFamilyMetal4)) {
    pool->release();
    return Status::error("Metal 4 not supported on this GPU");
  }
  NS::Error* err = nullptr;
  NS::String* path = NS::String::string(metallibPath().c_str(), NS::UTF8StringEncoding);
  g->library_ = g->device_->newLibrary(NS::URL::fileURLWithPath(path), &err);
  if (!g->library_) {
    std::string msg = "cannot load metallib '" + metallibPath() + "'";
    if (err) msg += std::string(": ") + err->localizedDescription()->utf8String();
    pool->release();
    return Status::error(msg);
  }
  g->queue_ = g->device_->newMTL4CommandQueue();
  auto* atd = MTL4::ArgumentTableDescriptor::alloc()->init();
  atd->setMaxBufferBindCount(kMaxBindings);
  g->table_ = g->device_->newArgumentTable(atd, &err);
  atd->release();
  auto* rsd = MTL::ResidencySetDescriptor::alloc()->init();
  g->residency_ = g->device_->newResidencySet(rsd, &err);
  g->side_ = g->device_->newResidencySet(rsd, &err);
  if (const char* e = std::getenv("LOKINFER_GPU_DETACH_MIN_MB")) g->sideMinBytes_ = size_t(std::atoll(e)) << 20;
  if (const char* e = std::getenv("LOKINFER_GPU_DETACH_PERCB")) g->sidePerCb_ = std::atoi(e) != 0;
  rsd->release();
  g->event_ = g->device_->newSharedEvent();
  if (!g->queue_ || !g->table_ || !g->residency_ || !g->event_) {
    pool->release();
    return Status::error("failed to create Metal 4 objects");
  }
  g->queue_->addResidencySet(g->residency_);
  g->sentinel_ = g->device_->newBuffer(2 * kSentinelSlots * sizeof(uint32_t),
                                       MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked);
  if (!g->sentinel_) return Status::error("failed to create the GPU sentinel buffer");
  std::memset(g->sentinel_->contents(), 0, 2 * kSentinelSlots * sizeof(uint32_t));
  g->residency_->addAllocation(g->sentinel_);
#if TARGET_OS_IPHONE
  g->workBudget_ = 2e11;  // ~0.1 s per command buffer at the A20 GPU's ~2.4 TF/s (Qwen3-ASR f16 GEMMs, 2026-11-06)
#endif
  if (const char* e = std::getenv("LOKINFER_GPU_WORK_BUDGET_GFLOP")) g->workBudget_ = std::atof(e) * 1e9;
  if (const char* e = std::getenv("LOKINFER_GPU_KEEP_ALIVE_S")) g->keepAliveS_ = std::atof(e);
  if (const char* e = std::getenv("LOKINFER_GPU_RESIDENT_CHUNK_MB")) g->residentChunk_ = size_t(std::atoll(e)) << 20;
  if (const char* e = std::getenv("LOKINFER_GPU_WAIT_SPIN_MS")) g->setWaitSpinMs(std::atof(e));
  if (const char* e = std::getenv("LOKINFER_GPU_WAIT_PREDICT")) g->setWaitPredict(std::atoi(e) != 0);
  if (const char* e = std::getenv("LOKINFER_GPU_WAIT_SPIN_LONG")) g->setWaitSpinLong(std::atoi(e) != 0);
  if (const char* e = std::getenv("LOKINFER_DEBUG_SKIP_KERNELS"); e && *e) {
    for (std::string v = e; !v.empty();) {
      const size_t c = v.find(',');
      if (c) g->debugSkip_.push_back(v.substr(0, c));
      v = c == std::string::npos ? "" : v.substr(c + 1);
    }
    std::fprintf(stderr, "lokinfer: LOKINFER_DEBUG_SKIP_KERNELS=%s: matching dispatches skipped (wrong results)\n", e);
  }
  g->residency_->requestResidency();
  if (g->keepAliveS_ > 0) g->startHeartbeat();
  // Commit feedback: a failed command buffer (GPU fault / timeout / OOM) is recorded so waits don't hang on an event
  // it will never signal, and the call returns the error.
  // The handler is attached to a fresh MTL4::CommitOptions for EVERY commit (endAndCommit): measured 2026-11-05, an
  // options object reused across commits delivered feedback for its first commit only, so every later GPU failure
  // was silent (zeros returned as success).
  GpuContext* selfp = g.get();
  g->onFeedback_ = [selfp](MTL4::CommitFeedback* fb) {
    NS::Error* e = fb ? fb->error() : nullptr;
    std::lock_guard<std::mutex> lock(selfp->gpuErrorMu_);
    if (e) {
      if (selfp->gpuError_.empty()) {
        const char* d = e->localizedDescription() ? e->localizedDescription()->utf8String() : nullptr;
        selfp->gpuError_ = std::string("GPU command buffer failed: ") + (d ? d : "unknown error");
        if (e->code() == 1)  // MTL4CommandQueueErrorTimeout: the GPU stopped a command buffer that ran too long
          selfp->gpuError_ += " (GPU timeout: a kernel ran too long; split the work into shorter dispatches)";
      }
      selfp->gpuFailed_ = true;
    }
    if (fb && selfp->cbTimesOn_) selfp->cbTimes_.emplace_back(fb->GPUStartTime(), fb->GPUEndTime());
    selfp->feedbacks_.fetch_add(1, std::memory_order_release);
    selfp->feedbackCv_.notify_all();
  };
  g->paramsCapacity_ = kParamsCapacity;
  // Command buffers that may exist at once (docs/runtime.md). macOS: 2 (one in flight while the next is encoded;
  // interleaved A/B 2026-11-02: Kokoro app59f GPU 50.7 -> 50.1 ms, GPT-2 prefill T=128 5.04 -> 4.90, decode
  // 2.17 -> 2.03; 3 no better). iOS: 2 as well since the slot-reuse fix + early commit (interleaved A/B x2,
  // 2026-11-02: GPT-2 prefill T=128 11.44 -> 11.29 / 11.30 ms (no bimodality), decode 5.58 -> 5.56, Kokoro app59f
  // 65.3 -> 64.6); before them it was 1 (T=128 bimodal 11.3 / 12.9 ms at 2).
#if TARGET_OS_IPHONE
  int segments = 2;
#else
  int segments = 2;
#endif
  if (const char* e = std::getenv("LOKINFER_GPU_INFLIGHT")) segments = std::atoi(e);
  segments = std::min(std::max(segments, 1), 4);
  for (int i = 0; i < segments; ++i) {
    SegSlot sl{g->device_->newCommandAllocator(), g->device_->newCommandBuffer(),
               g->device_->newBuffer(kParamsCapacity, MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked)};
    if (!sl.allocator || !sl.cmd || !sl.params) {
      pool->release();
      return Status::error("failed to create Metal 4 command buffers");
    }
    g->residency_->addAllocation(sl.params);
    g->slots_.push_back(sl);
  }
  g->allocator_ = g->slots_[0].allocator;
  g->cmd_ = g->slots_[0].cmd;
  g->params_ = g->slots_[0].params;
  g->residencyDirty_ = true;
  pool->release();
  return g;
}

MTL::ComputePipelineState* GpuContext::pipeline(const std::string& function, bool optional) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  auto it = pipelines_.find(function);
  if (it != pipelines_.end()) return it->second;
  NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
  MTL::ComputePipelineState* pso = nullptr;
  NS::String* nsName = NS::String::string(function.c_str(), NS::UTF8StringEncoding);  // nil for invalid UTF-8
  MTL::Function* fn = nsName ? library_->newFunction(nsName) : nullptr;
  if (fn && fn->functionConstantsDictionary() && fn->functionConstantsDictionary()->count() > 0) {
    // a kernel with function constants (e.g. lk_q_al, index 40) needs a specialized function: all left undefined here
    // (is_function_constant_defined() false = the generic variant); pipelineBools sets them
    fn->release();
    MTL::FunctionConstantValues* none = MTL::FunctionConstantValues::alloc()->init();
    NS::Error* ferr = nullptr;
    fn = library_->newFunction(nsName, none, &ferr);
    none->release();
  }
  if (fn) {
    NS::Error* err = nullptr;
    pso = device_->newComputePipelineState(fn, &err);
    if (!pso && err) std::fprintf(stderr, "lokinfer: pipeline %s: %s\n", function.c_str(), err->localizedDescription()->utf8String());
    fn->release();
  } else if (!optional) {
    std::fprintf(stderr, "lokinfer: kernel function '%s' not in metallib\n", function.c_str());
  }
  pool->release();
  if (pso) {
    pipelines_[function] = pso;
    psoNames_[pso] = function;
  }
  return pso;
}

std::string GpuContext::builtModels() {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
  std::string out;
  NS::Array* all = library_->functionNames();
  static constexpr std::string_view kMarker = "lk_build_model_";
  for (NS::UInteger i = 0; i < all->count(); ++i) {
    std::string_view n = all->object<NS::String>(i)->utf8String();
    if (n.starts_with(kMarker)) out += (out.empty() ? "" : ",") + std::string(n.substr(kMarker.size()));
  }
  pool->release();
  return out;
}

MTL::ComputePipelineState* GpuContext::pipelineBools(const std::string& function,
                                                    const std::vector<std::pair<int, bool>>& constants) {
  std::string key = function + "#";
  for (const auto& c : constants) key += std::to_string(c.first) + (c.second ? "t" : "f");
  std::lock_guard<std::recursive_mutex> lock(mu_);
  auto it = pipelines_.find(key);
  if (it != pipelines_.end()) return it->second;
  NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
  MTL::ComputePipelineState* pso = nullptr;
  MTL::FunctionConstantValues* fcv = MTL::FunctionConstantValues::alloc()->init();
  for (const auto& c : constants) {
    const bool v = c.second;
    fcv->setConstantValue(&v, MTL::DataTypeBool, NS::UInteger(c.first));
  }
  NS::Error* err = nullptr;
  NS::String* nsName = NS::String::string(function.c_str(), NS::UTF8StringEncoding);
  MTL::Function* fn = nsName ? library_->newFunction(nsName, fcv, &err) : nullptr;
  if (fn) {
    pso = device_->newComputePipelineState(fn, &err);
    if (!pso && err) std::fprintf(stderr, "lokinfer: pipeline %s: %s\n", key.c_str(), err->localizedDescription()->utf8String());
    fn->release();
  } else {
    std::fprintf(stderr, "lokinfer: kernel function '%s' (constants) not in metallib%s%s\n", function.c_str(),
                 err ? ": " : "", err ? err->localizedDescription()->utf8String() : "");
  }
  fcv->release();
  pool->release();
  if (pso) {
    pipelines_[key] = pso;
    psoNames_[pso] = function;
  }
  return pso;
}

void GpuContext::setKeepAlive(double s) {
  keepAliveS_ = s;
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (s > 0 && !heartbeat_.joinable()) startHeartbeat();
}

void GpuContext::setDetach(size_t minBytes) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  sideMinBytes_ = minBytes;
  // the documented route (useResidencySet per command buffer); LOKINFER_GPU_DETACH_PERCB=0 keeps the side set only
  // requested resident (experiments)
  const char* e = std::getenv("LOKINFER_GPU_DETACH_PERCB");
  sidePerCb_ = minBytes > 0 && (!e || std::atoi(e) != 0);
}

void GpuContext::startHeartbeat() {
  heartbeat_ = std::thread([this] {
    while (!heartbeatStop_.load(std::memory_order_relaxed)) {
      const int64_t window = int64_t(keepAliveS_.load(std::memory_order_relaxed) * 1e9);
      const int64_t now = std::chrono::steady_clock::now().time_since_epoch().count();
      const int64_t last = lastCommitNs_.load(std::memory_order_relaxed);
      // MTLResidencySet documents no thread safety: request only while no other thread is encoding / committing /
      // changing the set (they hold mu_; a busy context means GPU work is under way anyway)
      if (last != 0 && now - last < window && mu_.try_lock()) {
        NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
        residency_->requestResidency();
        if (!sideAllocs_.empty()) side_->requestResidency();
        pool->release();
        mu_.unlock();
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  });
}

void GpuContext::makeResident() {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
  commitResidency();
  residency_->requestResidency();
  if (!sideAllocs_.empty()) side_->requestResidency();
  pool->release();
  if (heartbeat_.joinable())
    lastCommitNs_.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_relaxed);
}

void GpuContext::commitResidency() {
  if (residencyDirty_) {
    residency_->commit();
    ++residencyCommits_;
    residencyDirty_ = false;
  }
}

MTL4::ComputeCommandEncoder* GpuContext::beginDispatch() {
  if (!cmdOpen_) {
    // The next slot's allocator, command buffer and params ring are reused: wait until it is free (with one slot,
    // until the previous segment completed).
    while (inflight_.size() >= slots_.size()) waitOldest();
    // Nothing in flight: reuse the last slot (warm allocator / command buffer / params ring). Rotating through the
    // slots on every call made single-segment models slower on the iPhone (GPT-2 prefill T=128 GPU 11.6 -> 12.9 ms).
    if (inflight_.empty()) nextSlot_ = lastSlot_;
    lastSlot_ = nextSlot_;
    const SegSlot& sl = slots_[nextSlot_];
    nextSlot_ = (nextSlot_ + 1) % slots_.size();
    allocator_ = sl.allocator;
    cmd_ = sl.cmd;
    params_ = sl.params;
    queueBarrier_ = !inflight_.empty();
    // One autorelease pool spans every open / in-flight segment and drains when the GPU is idle (commitAndWait):
    // pools are LIFO, so per-segment pools can't retire out of order with several segments in flight.
    if (!segmentPool_) segmentPool_ = NS::AutoreleasePool::alloc()->init();
    allocator_->reset();
    cmd_->beginCommandBuffer(allocator_);
    if (sidePerCb_ && !sideAllocs_.empty()) cmd_->useResidencySet(side_);
    cmdOpen_ = true;
    paramsOffset_ = 0;
  }
  if (!encoder_) {
    encoder_ = cmd_->computeCommandEncoder();
    encoder_->setArgumentTable(table_);
    dispatchesInEncoder_ = 0;
    if (queueBarrier_) {  // order after the in-flight segments' dispatches (Metal 4 doesn't across command buffers)
      encoder_->barrierAfterQueueStages(MTL::StageDispatch, MTL::StageDispatch, MTL4::VisibilityOptionDevice);
      queueBarrier_ = false;
    }
  }
  if (tableDirty_) {
    encoder_->setArgumentTable(table_);
    tableDirty_ = false;
  }
  ++dispatchCount_;
  if (dispatchesInEncoder_ > 0 && nextBarrier_) {
    // after every earlier dispatch of this command buffer (a failed buffer is aborted before reaching it); each
    // buffer carries its own marker, so no queue-wide barrier is needed
    encoder_->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch, MTL4::VisibilityOptionNone);
    ++barrierCount_;
  }
  lastBarrier_ = nextBarrier_;
  nextBarrier_ = true;
  if (profBeginPending_) {  // profiling: the kernel's begin timestamp, after its barrier
    profBeginPending_ = false;
    profileStamp(profTag_, true);
  }
  return encoder_;
}

void GpuContext::bind(uint32_t slot, MTL::Buffer* buffer, uint64_t offset) {
  table_->setAddress(buffer->gpuAddress() + offset, slot);
  if (recorder_) recorder_->onBind(slot, buffer, offset);
}

void GpuContext::bindParams(uint32_t slot, const void* data, size_t size) {
  size_t off = (paramsOffset_ + 15) & ~size_t(15);
  if (off + size > paramsCapacity_) {
    // Ring full mid-segment: flush and start over.
    if (recorder_) recorderFail("params ring flushed mid-call");
    commitAndWait();
    beginDispatch();
    off = 0;
  }
  std::memcpy(static_cast<char*>(params_->contents()) + off, data, size);
  paramsOffset_ = off + size;
  table_->setAddress(params_->gpuAddress() + off, slot);
  if (recorder_) recorder_->onParams(slot, data, size);
}

// A threadgroup larger than the pipeline allows (its register use can lower the limit below 1024) is not run by
// Metal and leaves the outputs as garbage, silently (2026-11-10: a 512-thread GEMV whose registers grew). It fails
// the call instead, through the command-buffer error path.
bool GpuContext::threadgroupFits(MTL::ComputePipelineState* pso, uint64_t threads) {
  const uint64_t maxT = pso->maxTotalThreadsPerThreadgroup();
  if (threads <= maxT) return true;
  std::lock_guard<std::mutex> lock(gpuErrorMu_);
  if (gpuError_.empty()) {
    std::string fn = "?";
    for (const auto& [name, p] : pipelines_)
      if (p == pso) fn = name;
    gpuError_ = "GPU dispatch of " + std::to_string(threads) + " threads per threadgroup exceeds " + fn + "'s maximum " +
                std::to_string(maxT) + " (its register use)";
  }
  gpuFailed_ = true;
  return false;
}

bool GpuContext::skipDispatch(const void* pso) const {
  if (debugSkip_.empty()) return false;
  auto it = psoNames_.find(pso);
  if (it == psoNames_.end()) return false;
  for (const std::string& s : debugSkip_)
    if (it->second.find(s) != std::string::npos) return true;
  return false;
}

void GpuContext::dispatch(MTL::ComputePipelineState* pso, uint64_t gx, uint64_t gy, uint64_t gz, uint64_t tx,
                          uint64_t ty, uint64_t tz) {
  if (!threadgroupFits(pso, tx * ty * tz) || skipDispatch(pso)) return;
  encoder_->setComputePipelineState(pso);
  encoder_->dispatchThreads(MTL::Size(gx, gy, gz), MTL::Size(tx, ty, tz));
  ++dispatchesInEncoder_;
  if (recorder_) recorder_->onDispatch(pso, gx, gy, gz, tx, ty, tz, false, lastBarrier_);
  if (profiling_) profileLogDispatch(pso, gx, gy, gz, tx, ty, tz, false);
}

void GpuContext::dispatchThreadgroups(MTL::ComputePipelineState* pso, uint64_t gx, uint64_t gy, uint64_t gz,
                                      uint64_t tx, uint64_t ty, uint64_t tz) {
  if (!threadgroupFits(pso, tx * ty * tz) || skipDispatch(pso)) return;
  encoder_->setComputePipelineState(pso);
  encoder_->dispatchThreadgroups(MTL::Size(gx, gy, gz), MTL::Size(tx, ty, tz));
  ++dispatchesInEncoder_;
  if (recorder_) recorder_->onDispatch(pso, gx, gy, gz, tx, ty, tz, true, lastBarrier_);
  if (profiling_) profileLogDispatch(pso, gx, gy, gz, tx, ty, tz, true);
}

void GpuContext::encodeSentinel() {
  if (!sentinelPso_) sentinelPso_ = pipeline("lk_runtime_sentinel");
  if (!sentinelPso_) return;  // no metallib function: fall back to the feedback wait (checkSentinels)
  const uint32_t slot = static_cast<uint32_t>(segmentId_ % kSentinelSlots);
  const uint32_t marker = static_cast<uint32_t>(segmentId_ + 1) | 1u;  // never 0 (the buffer starts zeroed)
  static_cast<uint32_t*>(sentinel_->contents())[slot] = marker;  // request, visible to the GPU at commit
  if (!encoder_) {
    encoder_ = cmd_->computeCommandEncoder();
    encoder_->setArgumentTable(table_);
  } else {
    // after every earlier dispatch of this command buffer (a failed buffer is aborted before reaching it); each
    // buffer carries its own marker, so no queue-wide barrier is needed
    encoder_->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch, MTL4::VisibilityOptionNone);
  }
  table_->setAddress(sentinel_->gpuAddress() + slot * sizeof(uint32_t), 0);
  table_->setAddress(sentinel_->gpuAddress() + (kSentinelSlots + slot) * sizeof(uint32_t), 1);
  encoder_->setArgumentTable(table_);
  tableDirty_ = true;  // the next dispatch re-sets its own bindings
  encoder_->setComputePipelineState(sentinelPso_);
  encoder_->dispatchThreads(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
  pendingSentinels_.emplace_back(slot, marker);
}

void GpuContext::checkSentinels() {
  const auto* res = static_cast<const volatile uint32_t*>(sentinel_->contents()) + kSentinelSlots;
  bool ok = sentinelPso_ != nullptr;
  for (auto [slot, marker] : pendingSentinels_)
    if (res[slot] != marker) ok = false;
  pendingSentinels_.clear();
  if (!ok) waitFeedback();  // a marker is missing: a buffer failed (or no sentinel): wait for its error
}

void GpuContext::endAndCommit() {
  workEncoded_ = 0;
  encodeSentinel();
  if (encoder_) {
    encoder_->endEncoding();
    encoder_ = nullptr;
  }
  cmd_->endCommandBuffer();
  commitResidency();
  const MTL4::CommandBuffer* cbs[1] = {cmd_};
  commits_.fetch_add(1);
  MTL4::CommitOptions* opts = MTL4::CommitOptions::alloc()->init();
  opts->addFeedbackHandler(onFeedback_);
  queue_->commit(cbs, 1, opts);
  opts->release();
  if (heartbeat_.joinable())
    lastCommitNs_.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_relaxed);
  queue_->signalEvent(event_, ++eventValue_);
  cmdOpen_ = false;
  ++segmentId_;
}

void GpuContext::setRecordCommandBufferTimes(bool on) {
  commitAndWait();  // earlier command buffers' feedback is not mixed in
  std::lock_guard<std::mutex> lock(gpuErrorMu_);
  cbTimesOn_ = on;
  cbTimes_.clear();
}

std::vector<std::pair<double, double>> GpuContext::takeCommandBufferTimes() {
  commitAndWait();
  // On success commitAndWait doesn't wait for feedback (the sentinels tell success): wait until every commit's
  // feedback (and so its times) has arrived.
  std::unique_lock<std::mutex> lock(gpuErrorMu_);
  const uint64_t want = commits_.load();
  feedbackCv_.wait_for(lock, std::chrono::seconds(10), [&] { return feedbacks_.load() >= want; });
  std::vector<std::pair<double, double>> out;
  out.swap(cbTimes_);
  return out;
}

double GpuContext::hostTime() {
  static const double tick = [] {
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    return double(tb.numer) / double(tb.denom) * 1e-9;
  }();
  return double(mach_absolute_time()) * tick;
}

void GpuContext::addWork(double flops) {
  if (workBudget_ <= 0 || !cmdOpen_) return;
  workEncoded_ += flops;
  if (workEncoded_ < workBudget_) return;
  if (recorder_) recorderFail("work budget commit mid-call");
  // Profiling: the budget commit closes the encoder inside the op (addWork follows its big GEMM dispatch), so the op's
  // end stamp would find no encoder and be lost (2026-11-10: iPhone prefill showed gemm_add_w12 at "34 TF/s", 56 of
  // its 230 ms). Stamp the end now; a later dispatch of the same op re-stamps it in the next command buffer.
  if (profiling_ && profKernelStamped_ && !stamps_.empty() && stamps_.back().tag == profTag_) profileStamp(profTag_, false);
  commitAsync();
}

void GpuContext::commitAsync() {
  if (!cmdOpen_) return;
  endAndCommit();
  inflight_.push_back(Inflight{eventValue_, std::move(keepAlive_), std::move(pendingRelease_), nullptr});
  keepAlive_.clear();
  pendingRelease_.clear();
}

// Spin on the event's value for up to 2 ms before falling back to the blocking wait: the blocking path adds ~100 us of
// wake-up latency per call (M2 Max: wait 180 -> 75 us for a 1-kernel graph), which dominated small models
// (MNIST, DCGAN / MobileNetV2 at batch 1).
//
// gpu.wait_predict (2026-12-01, L8.22): a wait longer than the spin window ended in the blocking path, whose wake-up
// costs ~0.1-0.15 ms per call (iPhone qkv 2048: 0.149 ms from GPU end to the call's return; Apple forum: ~0.12 ms per
// waitUntilCompleted on an M2 Max). With a prediction from the last waits, the thread sleeps until shortly before the
// expected completion and spins only the remainder: no blocking wake-up, and less spinning than a 2 ms spin. A wait
// that finds its work already done after the sleep halves the prediction (a shorter call never ratchets it up).
void GpuContext::waitEvent(uint64_t value) {
  if (value <= skipUpTo_) return;
  const auto t0 = std::chrono::steady_clock::now();
  bool measured = event_->signaledValue() < value;  // a wait that is already over measures nothing
  int64_t spinExtra = 0;  // after a predictive sleep, spin at least this long (ns) before blocking
  if (measured && waitPredict_.load(std::memory_order_relaxed)) {
    const int64_t pred = std::min(waitNs_[0], waitNs_[1]);
    // v1 woke 0.4 ms / 12 % early: Mac qkv 2048 got slower (11.5 -> 12.2 ms; sleep_for overshoots: timer slack)
    const int64_t margin = std::max<int64_t>(1000000, pred / 4);
    spinExtra = 2 * margin;
    if (pred > margin + 200000) {
      std::this_thread::sleep_for(std::chrono::nanoseconds(pred - margin));
      if (event_->signaledValue() >= value) {  // overslept: the work got shorter
        waitNs_[1] = waitNs_[0];
        waitNs_[0] = (pred - margin) / 2;
        return;
      }
    }
  }
  struct Record {  // the measured wait feeds the next prediction
    GpuContext* g;
    std::chrono::steady_clock::time_point t0;
    bool on;
    ~Record() {
      if (!on) return;
      g->waitNs_[1] = g->waitNs_[0];
      g->waitNs_[0] = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    }
  } record{this, t0, measured};
  // gpu.wait_spin_long = 0 (2026-12-02): a wait predicted longer than the spin window (the smaller of the last two)
  // blocks at once instead of spinning the whole window first: on the iPhone a 10 ms spin before a 12 ms attention
  // call only heated the CPU (sustained run: 12.55 vs 12.03 ms), while short calls keep the full spin
  const int64_t spinUs = waitSpinUs_.load(std::memory_order_relaxed);
  const bool longWait = !waitSpinLong_.load(std::memory_order_relaxed) && spinExtra == 0 && waitNs_[0] > 0 && waitNs_[1] > 0 &&
                        std::min(waitNs_[0], waitNs_[1]) > spinUs * 1000;
  // 2026-12-02: a predicted-long wait still spins the old default 2 ms (blocking at once regressed the iPhone forward
  // pass: decode x0.98, prefill 48 @ 1199 x0.89 vs the references)
  const auto deadline = std::chrono::steady_clock::now() +
                        (longWait ? std::chrono::microseconds(std::min<int64_t>(spinUs, 2000))
                                  : std::max<std::chrono::nanoseconds>(std::chrono::microseconds(spinUs),
                                                                       std::chrono::nanoseconds(spinExtra)));
  while (event_->signaledValue() < value) {
    if (gpuFailed_) {  // a failed command buffer may never signal: don't wait for it (takeGpuError reports it)
      skipUpTo_ = eventValue_;
      return;
    }
    if (std::chrono::steady_clock::now() > deadline) {
      // Blocking wait in 100 ms slices so a failure reported meanwhile ends it.
      while (!event_->waitUntilSignaledValue(value, 100)) {
        if (gpuFailed_) {
          skipUpTo_ = eventValue_;
          return;
        }
      }
      return;
    }
  }
}

void GpuContext::waitFeedback() {
  // Only on the failure path (checkSentinels found a missing marker): feedback follows completion by ~50 us; spin
  // briefly, then block; the bound guards a feedback that never comes.
  const uint64_t want = commits_.load();
  const auto spinUntil = std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
  while (feedbacks_.load(std::memory_order_acquire) < want)
    if (std::chrono::steady_clock::now() > spinUntil) {
      std::unique_lock<std::mutex> lock(gpuErrorMu_);
      feedbackCv_.wait_for(lock, std::chrono::seconds(10), [&] { return feedbacks_.load() >= want; });
      return;
    }
}

std::string GpuContext::takeGpuError() {
  if (!gpuFailed_) return {};
  std::lock_guard<std::mutex> lock(gpuErrorMu_);
  std::string e;
  e.swap(gpuError_);
  gpuFailed_ = false;
  return e.empty() ? "GPU command buffer failed" : e;
}

void GpuContext::retire(Inflight& f) {
  for (MTL::Allocation* b : f.release) {
    dropAllocation(b);
    b->release();
  }
  for (void* o : f.keepAlive) CFRelease(o);
  if (f.pool) static_cast<NS::AutoreleasePool*>(f.pool)->release();
}

void GpuContext::setMaxSegments(size_t n) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  n = std::min<size_t>(std::max<size_t>(n, 1), 4);
  commitAndWait();
  while (slots_.size() > n) {
    SegSlot sl = slots_.back();
    slots_.pop_back();
    residency_->removeAllocation(sl.params);
    residencyDirty_ = true;
    sl.params->release();
    sl.cmd->release();
    sl.allocator->release();
  }
  while (slots_.size() < n) {
    SegSlot sl{device_->newCommandAllocator(), device_->newCommandBuffer(),
               device_->newBuffer(kParamsCapacity, MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked)};
    residency_->addAllocation(sl.params);
    residencyDirty_ = true;
    slots_.push_back(sl);
  }
  nextSlot_ = 0;
  lastSlot_ = 0;
}

// Waits for the oldest in-flight segment and releases what it held.
void GpuContext::waitOldest() {
  if (inflight_.empty()) return;
  const auto t0 = profiling_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  waitEvent(inflight_.front().value);
  if (profiling_)
    profWaitNs_ += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
  retire(inflight_.front());
  inflight_.erase(inflight_.begin());
}

// Waits for every in-flight segment (the queue signals in commit order, so the newest value covers all).
void GpuContext::waitInflight() {
  if (inflight_.empty()) return;
  const auto t0 = profiling_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  waitEvent(inflight_.back().value);
  if (profiling_)
    profWaitNs_ += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
  for (Inflight& f : inflight_) retire(f);
  inflight_.clear();
}

void GpuContext::waitUpTo(uint64_t value) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  while (!inflight_.empty() && inflight_.front().value <= value) waitOldest();
  if (inflight_.empty() && !cmdOpen_) {
    checkSentinels();
    if (segmentPool_) {
      static_cast<NS::AutoreleasePool*>(segmentPool_)->release();
      segmentPool_ = nullptr;
    }
  }
}

void GpuContext::commitAndWait() {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (!cmdOpen_) {
    waitInflight();
    checkSentinels();  // every committed buffer's outcome is known before the caller checks takeGpuError
    if (segmentPool_) {
      static_cast<NS::AutoreleasePool*>(segmentPool_)->release();
      segmentPool_ = nullptr;
    }
    return;
  }
  endAndCommit();
  waitEvent(eventValue_);
  waitInflight();  // everything committed earlier completed too
  checkSentinels();  // the event can signal before a failed buffer's feedback arrives: markers tell success at once
  for (MTL::Allocation* b : pendingRelease_) {
    dropAllocation(b);
    b->release();
  }
  pendingRelease_.clear();
  for (void* o : keepAlive_) CFRelease(o);
  keepAlive_.clear();
  if (segmentPool_) {
    static_cast<NS::AutoreleasePool*>(segmentPool_)->release();
    segmentPool_ = nullptr;
  }
}

void GpuContext::trim() {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  commitAndWait();
  commitResidency();
}

MTL::Buffer* GpuContext::wrapNoCopy(void* data, size_t size) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  MTL::Buffer* b = device_->newBuffer(data, size,
                                      MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked,
                                      nullptr);
  if (b) {
    addAllocationFor(b, size);
    pendingWrapBytes_ += size;
    if (residentChunk_ > 0 && pendingWrapBytes_ >= residentChunk_) {  // wire as we go (see residentChunk_)
      pendingWrapBytes_ = 0;
      commitResidency();
      residency_->requestResidency();
    }
  }
  return b;
}

void GpuContext::releaseBuffer(MTL::Buffer* b) { releaseAllocation(b); }

void GpuContext::commitPendingResidency() {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (!residencyDirty_) return;
  NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
  commitResidency();  // removals pending here are of allocations no open / in-flight work uses (releaseAllocation)
  pool->release();
}

void GpuContext::releaseAllocation(MTL::Allocation* b) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  // An open or in-flight segment may still reference it: release after that segment
  // completes instead of forcing a commit + wait mid-call.
  if (cmdOpen_) {
    pendingRelease_.push_back(b);
    return;
  }
  if (!inflight_.empty()) {
    inflight_.back().release.push_back(b);
    return;
  }
  dropAllocation(b);
  b->release();
}

void GpuContext::addAllocationFor(MTL::Allocation* b, size_t size) {
  if (sideMinBytes_ > 0 && size >= sideMinBytes_) {
    side_->addAllocation(b);
    side_->commit();
    side_->requestResidency();
    sideAllocs_.insert(b);
    return;
  }
  residency_->addAllocation(b);
  residencyDirty_ = true;
}

void GpuContext::dropAllocation(MTL::Allocation* b) {
  if (sideAllocs_.erase(b)) {
    side_->removeAllocation(b);
    side_->commit();
    return;
  }
  residency_->removeAllocation(b);
  residencyDirty_ = true;
}


// ---- record/replay (gpu_replay.cpp) -------------------------------------------------------------------------------

void GpuContext::recorderFail(const char* why) {
  GpuReplay* r = recorder_;
  recorder_ = nullptr;
  r->fail(why);
}

void GpuContext::makeResident(MTL::Allocation* a) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  residency_->addAllocation(a);
  residencyDirty_ = true;
}

MTL::ComputePipelineState* GpuContext::icbPipeline(MTL::ComputePipelineState* pso) {
  if (auto it = icbPipelines_.find(pso); it != icbPipelines_.end()) return it->second;
  auto name = psoNames_.find(pso);
  if (name == psoNames_.end()) return nullptr;
  NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
  MTL::ComputePipelineState* out = nullptr;
  NS::String* nsName = NS::String::string(name->second.c_str(), NS::UTF8StringEncoding);
  if (MTL::Function* fn = nsName ? library_->newFunction(nsName) : nullptr) {
    auto* d = MTL::ComputePipelineDescriptor::alloc()->init();
    d->setComputeFunction(fn);
    d->setSupportIndirectCommandBuffers(true);
    NS::Error* err = nullptr;
    out = device_->newComputePipelineState(d, MTL::PipelineOptionNone, nullptr, &err);
    if (!out && err)
      std::fprintf(stderr, "lokinfer: ICB pipeline %s: %s\n", name->second.c_str(), err->localizedDescription()->utf8String());
    d->release();
    fn->release();
  }
  pool->release();
  if (out) {
    makeResident(out);  // Metal 4: pipelines an ICB references must be resident
    icbPipelines_[pso] = out;
    psoNames_[out] = name->second;
  }
  return out;
}

void GpuContext::executeIndirect(MTL::IndirectCommandBuffer* icb, uint32_t count, MTL::IndirectCommandBuffer* exec) {
  nextBarrier_ = true;  // the replayed commands depend on whatever came before in this encoder
  beginDispatch();
  if (exec) {
    // the previous execution of exec (this or an earlier command buffer) must finish before it is overwritten, and
    // the copy must land before the execution
    encoder_->barrierAfterQueueStages(MTL::StageDispatch, MTL::StageBlit, MTL4::VisibilityOptionNone);
    encoder_->copyIndirectCommandBuffer(icb, NS::Range(0, count), exec, 0);
    encoder_->barrierAfterEncoderStages(MTL::StageBlit, MTL::StageDispatch, MTL4::VisibilityOptionDevice);
    icb = exec;
  }
  encoder_->executeCommandsInBuffer(icb, NS::Range(0, count));
  ++dispatchesInEncoder_;
}

void GpuContext::copyBuffer(void* srcMtl, size_t srcOff, void* dstMtl, size_t dstOff, size_t bytes) {
  beginDispatch();
  encoder_->barrierAfterEncoderStages(MTL::StageDispatch | MTL::StageBlit, MTL::StageBlit, MTL4::VisibilityOptionDevice);
  encoder_->copyFromBuffer(static_cast<MTL::Buffer*>(srcMtl), srcOff, static_cast<MTL::Buffer*>(dstMtl), dstOff, bytes);
  encoder_->barrierAfterEncoderStages(MTL::StageBlit, MTL::StageDispatch | MTL::StageBlit, MTL4::VisibilityOptionDevice);
  ++dispatchesInEncoder_;
  // both buffers live until this command buffer completes (the source can be a per-call output alloc the runtime
  // drops right after the call)
  keepAlive(static_cast<MTL::Buffer*>(srcMtl)->retain());
  keepAlive(static_cast<MTL::Buffer*>(dstMtl)->retain());
}

// ---- profiling ---------------------------------------------------------------------------------------------------

bool GpuContext::profileStart(uint32_t maxStamps, bool dispatchStamps) {
  profiling_ = true;
  profDispatchStamps_ = dispatchStamps;
  profWaitNs_ = 0;
  profBeginPending_ = false;
  profTag_ = -1;
  stampCount_ = 0;
  stamps_.clear();
  profDispatches_.clear();
  // Metal caps a timestamp counter heap at 4096 entries (M2 Max, 2026-11-09: "max is 4096"); asking for more fails
  // the whole profile (profile level 2 on Qwen decode asked ~4.3k). Stamps beyond the capacity are dropped.
  maxStamps = std::min<uint32_t>(maxStamps, 4096);
  if (counterCapacity_ < maxStamps) {
    if (counterHeap_) static_cast<MTL4::CounterHeap*>(counterHeap_)->release();
    counterHeap_ = nullptr;
    counterCapacity_ = 0;
    auto* d = MTL4::CounterHeapDescriptor::alloc()->init();
    d->setType(MTL4::CounterHeapTypeTimestamp);
    d->setCount(maxStamps);
    NS::Error* err = nullptr;
    counterHeap_ = device_->newCounterHeap(d, &err);
    d->release();
    if (counterHeap_) counterCapacity_ = maxStamps;
  }
  return counterHeap_ != nullptr;
}

// Writes a timestamp for kernel `tag` into the counter heap. "Precise" granularity: the GPU writes it exactly
// between the surrounding dispatches (Metal may serialize there), so begin/end bracket the kernel's own work.
// LOKINFER_PROFILE_STAMPS=relaxed lets Metal coalesce them (cheaper, coarser).
void GpuContext::profileStamp(int32_t tag, bool begin) {
  static const auto granularity = [] {
    const char* e = std::getenv("LOKINFER_PROFILE_STAMPS");
    return e && std::strcmp(e, "relaxed") == 0 ? MTL4::TimestampGranularityRelaxed : MTL4::TimestampGranularityPrecise;
  }();
  if (!counterHeap_ || !encoder_) return;
  if (begin) {
    if (stampCount_ + 2 > counterCapacity_) return;  // full: the rest of the call has no GPU times
    encoder_->writeTimestamp(granularity, static_cast<MTL4::CounterHeap*>(counterHeap_), stampCount_);
    stamps_.push_back({tag, stampCount_, ~0u});
    stampCount_ += 2;  // the end stamp goes right after
    profKernelStamped_ = true;
    return;
  }
  StampSlots& s = stamps_.back();
  encoder_->writeTimestamp(granularity, static_cast<MTL4::CounterHeap*>(counterHeap_), s.begin + 1);
  s.end = s.begin + 1;
}

void GpuContext::profileKernelEnd() {
  if (!profiling_) return;
  profBeginPending_ = false;
  if (profKernelStamped_ && !stamps_.empty() && stamps_.back().tag == profTag_) profileStamp(profTag_, false);
  profKernelStamped_ = false;
  profTag_ = -1;
}

void GpuContext::profileLogDispatch(MTL::ComputePipelineState* pso, uint64_t gx, uint64_t gy, uint64_t gz,
                                    uint64_t tx, uint64_t ty, uint64_t tz, bool groups) {
  ProfDispatch d{profTag_, "(MPS)", {uint32_t(gx), uint32_t(gy), uint32_t(gz)}, {uint32_t(tx), uint32_t(ty), uint32_t(tz)},
                 groups};
  if (pso) {
    auto it = psoNames_.find(pso);
    d.function = it != psoNames_.end() ? it->second : "(unknown pipeline)";
  }
  // level 2: the dispatch's end timestamp (precise granularity: written after this dispatch's work)
  if (profDispatchStamps_ && counterHeap_ && encoder_ && stampCount_ + 1 <= counterCapacity_) {
    encoder_->writeTimestamp(MTL4::TimestampGranularityPrecise, static_cast<MTL4::CounterHeap*>(counterHeap_), stampCount_);
    d.stampSlot = stampCount_++;
  }
  profDispatches_.push_back(std::move(d));
}

void GpuContext::profileStop(std::vector<ProfStamp>& stamps, std::vector<ProfDispatch>& dispatches) {
  profiling_ = false;
  profBeginPending_ = false;
  profKernelStamped_ = false;
  stamps.clear();
  dispatches.swap(profDispatches_);
  profDispatches_.clear();
  if (!counterHeap_ || stampCount_ == 0) return;
  NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
  NS::Data* data = static_cast<MTL4::CounterHeap*>(counterHeap_)->resolveCounterRange(NS::Range(0, stampCount_));
  // Counter-heap timestamps tick at queryTimestampFrequency(); sampleTimestamps() pairs the GPU clock with the CPU's
  // (CLOCK_UPTIME_RAW ns), which puts both on one timeline.
  MTL::Timestamp cpuNow = 0, gpuNow = 0;
  device_->sampleTimestamps(&cpuNow, &gpuNow);
  const double freq = static_cast<double>(device_->queryTimestampFrequency());
  const auto* raw = data ? static_cast<const uint64_t*>(data->bytes()) : nullptr;
  const size_t n = data ? data->length() / sizeof(uint64_t) : 0;
  // Apple GPUs write heap timestamps in mach_absolute_time ticks (queryTimestampFrequency() = 24 MHz), while
  // sampleTimestamps() returns nanoseconds; accept either domain, whichever lands near the sampled GPU time.
  const double gpuNowNs = static_cast<double>(gpuNow), shift = static_cast<double>(cpuNow) - gpuNowNs;
  auto toNs = [&](uint32_t i) -> int64_t {
    if (!raw || i >= n || raw[i] == 0 || raw[i] == ~0ull) return -1;
    const double asTicks = static_cast<double>(raw[i]) * 1e9 / freq, asNs = static_cast<double>(raw[i]);
    if (std::fabs(asTicks - gpuNowNs) < 600e9) return static_cast<int64_t>(asTicks + shift);
    if (std::fabs(asNs - gpuNowNs) < 600e9) return static_cast<int64_t>(asNs + shift);
    return -1;
  };
  for (const StampSlots& s : stamps_)
    stamps.push_back({s.tag, toNs(s.begin), s.end == ~0u ? -1 : toNs(s.end)});
  for (ProfDispatch& d : dispatches)
    if (d.stampSlot != ~0u) d.endNs = toNs(d.stampSlot);
  stamps_.clear();
  stampCount_ = 0;
  pool->release();
}

namespace {
std::string jsonStr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\', o += c;
    else if (static_cast<unsigned char>(c) < 0x20) o += ' ';
    else o += c;
  }
  return o + "\"";
}
}  // namespace

std::string GpuContext::inspectJson(const std::vector<std::string>& functions, const std::string& archivePath) {
  NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
  std::string o = "{\"device\":{";
  o += "\"name\":" + jsonStr(device_->name()->utf8String());
  if (auto* a = device_->architecture()) o += ",\"architecture\":" + jsonStr(a->name()->utf8String());
  o += ",\"max_threadgroup_memory\":" + std::to_string(device_->maxThreadgroupMemoryLength());
  MTL::Size mt = device_->maxThreadsPerThreadgroup();
  o += ",\"max_threads_per_threadgroup\":[" + std::to_string(mt.width) + "," + std::to_string(mt.height) + "," +
       std::to_string(mt.depth) + "]";
  o += ",\"recommended_max_working_set\":" + std::to_string(device_->recommendedMaxWorkingSetSize());
  o += ",\"unified_memory\":" + std::string(device_->hasUnifiedMemory() ? "true" : "false");
  o += ",\"timestamp_frequency\":" + std::to_string(device_->queryTimestampFrequency());
  o += ",\"metallib\":" + jsonStr(metallibPath());
  o += "},\"functions\":[";
  std::vector<std::string> names = functions;
  if (names.empty()) {
    NS::Array* all = library_->functionNames();
    for (NS::UInteger i = 0; i < all->count(); ++i) names.push_back(all->object<NS::String>(i)->utf8String());
  }
  MTL::BinaryArchive* archive = nullptr;
  if (!archivePath.empty()) {
    auto* bd = MTL::BinaryArchiveDescriptor::alloc()->init();
    NS::Error* err = nullptr;
    archive = device_->newBinaryArchive(bd, &err);
    bd->release();
  }
  bool first = true;
  for (const std::string& name : names) {
    NS::String* nsName = NS::String::string(name.c_str(), NS::UTF8StringEncoding);  // nil for invalid UTF-8
    MTL::Function* fn = nsName ? library_->newFunction(nsName) : nullptr;
    if (!first) o += ",";
    first = false;
    o += "{\"name\":" + jsonStr(name);
    if (!fn) {
      o += ",\"error\":\"not in metallib\"}";
      continue;
    }
    // 2026-12-03: a function with function constants cannot build a pipeline without values (Metal's validation
    // aborts the process). 2026-12-15: bool constants are specialized to true (the aligned production variants of
    // the GEMMs, e.g. lk_q_al / lk_gemm_al) so their occupancy is reported; any other constant type is still
    // reported as an error
    if (auto* fc = fn->functionConstantsDictionary(); fc && fc->count() > 0) {
      auto* cv = MTL::FunctionConstantValues::alloc()->init();
      bool allBool = true;
      std::string fcNames;
      NS::Array* keys = fc->keyEnumerator<NS::Object>()->allObjects();
      for (NS::UInteger i = 0; i < keys->count(); ++i) {
        auto* c = fc->object<MTL::FunctionConstant>(keys->object(i));
        if (c->type() != MTL::DataTypeBool) {
          allBool = false;
          break;
        }
        const bool v = true;
        cv->setConstantValue(&v, MTL::DataTypeBool, c->index());
        fcNames += (fcNames.empty() ? "" : " ") + std::to_string(c->index());
      }
      fn->release();
      NS::Error* ferr = nullptr;
      fn = allBool ? library_->newFunction(nsName, cv, &ferr) : nullptr;
      cv->release();
      if (!fn) {
        o += ",\"error\":\"needs function constant values\"}";
        continue;
      }
      o += ",\"function_constants_true\":" + jsonStr(fcNames);
    }
    NS::Error* err = nullptr;
    auto t0 = std::chrono::steady_clock::now();
    MTL::ComputePipelineState* pso = device_->newComputePipelineState(fn, &err);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!pso) {
      o += ",\"error\":" + jsonStr(err ? err->localizedDescription()->utf8String() : "pipeline creation failed") + "}";
      fn->release();
      continue;
    }
    o += ",\"max_total_threads_per_threadgroup\":" + std::to_string(pso->maxTotalThreadsPerThreadgroup());
    o += ",\"thread_execution_width\":" + std::to_string(pso->threadExecutionWidth());
    o += ",\"static_threadgroup_memory\":" + std::to_string(pso->staticThreadgroupMemoryLength());
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.3f", ms);
    o += ",\"pipeline_create_ms\":" + std::string(buf);
    if (archive) {
      auto* cd = MTL::ComputePipelineDescriptor::alloc()->init();
      cd->setComputeFunction(fn);
      NS::Error* aerr = nullptr;
      bool ok = archive->addComputePipelineFunctions(cd, &aerr);
      cd->release();
      if (!ok) o += ",\"archive_error\":" + jsonStr(aerr ? aerr->localizedDescription()->utf8String() : "failed");
    }
    o += "}";
    pso->release();
    fn->release();
  }
  o += "]";
  if (archive) {
    NS::Error* err = nullptr;
    NS::String* path = NS::String::string(archivePath.c_str(), NS::UTF8StringEncoding);
    bool ok = archive->serializeToURL(NS::URL::fileURLWithPath(path), &err);
    o += ",\"archive\":" + (ok ? jsonStr(archivePath)
                               : "{\"error\":" + jsonStr(err ? err->localizedDescription()->utf8String() : "failed") + "}");
    archive->release();
  }
  o += "}";
  pool->release();
  return o;
}

namespace {
std::unique_ptr<GpuContext>& sharedSlot() {
  // Intentionally leaked at exit: Metal objects must not be torn down during
  // static destruction (Storage destructors may still run after).
  static auto* slot = new std::unique_ptr<GpuContext>();
  return *slot;
}
}  // namespace

Expected<GpuContext*> GpuContext::shared() {
  auto& slot = sharedSlot();
  if (!slot) {
    auto g = create();
    if (!g) return g.status();
    slot = g.take();
  }
  return slot.get();
}

GpuContext* GpuContext::existing() { return sharedSlot().get(); }

void GpuContext::adopt(MTL::Buffer* b) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (adopted_[b]++ == 0) {
    residency_->addAllocation(b);
    residencyDirty_ = true;
  }
}

void* GpuContext::contents(void* mtlBuffer) { return static_cast<MTL::Buffer*>(mtlBuffer)->contents(); }

void* gpuWrapNoCopy(GpuContext* gpu, void* data, size_t size) { return gpu->wrapNoCopy(data, size); }
// MEASUREMENT ONLY (2026-12-01, L8.22): a Metal-allocated shared buffer (MLX allocates this way; lokinfer wraps host
// memory), added to the residency set like a wrapped one; LOKINFER_EXP_METAL_ALLOC=1 in allocateStorage uses it.
void* gpuNewSharedBuffer(GpuContext* gpu, size_t size) { return gpu->newSharedBuffer(size); }
void* gpuBufferContents(void* b) { return static_cast<MTL::Buffer*>(b)->contents(); }
MTL::Buffer* GpuContext::newSharedBuffer(size_t size) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  MTL::Buffer* b = device_->newBuffer(size, MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked);
  if (b) addAllocationFor(b, size);
  return b;
}

void gpuReleaseBuffer(void* mtlBuffer) {
  if (GpuContext* g = GpuContext::existing()) g->releaseBuffer(static_cast<MTL::Buffer*>(mtlBuffer));
  else static_cast<MTL::Buffer*>(mtlBuffer)->release();
}

void gpuSync(GpuContext& gpu, SyncKind kind) {
  if (kind == SyncKind::GpuToCpu) gpu.commitAndWait();
}

void gpuFinish(GpuContext& gpu) { gpu.commitAndWait(); }

std::string gpuWorkingSetCheck(GpuContext* gpu, size_t bytes) {
  if (!gpu) return {};
  static const uint64_t envLimit = [] {
    const char* e = std::getenv("LOKINFER_GPU_WORKING_SET_LIMIT_MB");
    return e && *e ? uint64_t(std::strtoull(e, nullptr, 10)) << 20 : ~uint64_t(0);
  }();
#if TARGET_OS_IPHONE
  const uint64_t limit = envLimit == ~uint64_t(0) ? 0 : envLimit;
#else
  const uint64_t limit = envLimit == ~uint64_t(0) ? gpu->device()->recommendedMaxWorkingSetSize() : envLimit;
#endif
  if (limit == 0) return {};
  uint64_t have = gpu->device()->currentAllocatedSize();
  if (have + bytes > limit) {
    // Freed allocations stay allocated while an open or in-flight command buffer may use them (releaseAllocation
    // defers them to its completion), and until the residency set's next commit. Finish that work first: after a
    // model's last run nothing else completes it (2026-11-30: a dropped 8B graph's 16 GB stayed allocated into the
    // next test, whose 8-bit 8B graph was then refused at 26.68 + 1.05 GB > 26.80 GB).
    gpu->commitAndWait();
    gpu->commitPendingResidency();
    have = gpu->device()->currentAllocatedSize();
  }
  if (have + bytes <= limit) return {};
  char buf[512];
  std::snprintf(buf, sizeof buf,
                "GPU memory exhausted: %.2f GB allocated + %.2f GB requested > the GPU working-set limit %.2f GB "
                "(the OS cannot keep more GPU memory resident: kernels would read zeros); free other models first",
                have / 1e9, bytes / 1e9, limit / 1e9);
  return buf;
}

uint64_t gpuAllocatedBytes() {
  GpuContext* g = GpuContext::existing();
  return g ? g->device()->currentAllocatedSize() : 0;
}

}  // namespace lk::rt
