// Runtime: lowers a compiled Model into an Executable and runs it
// (see docs/impl-notes/design-runtime-and-kernels.md §3).
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "lokinfer/ir/ir.h"
#include "lokinfer/ir/status.h"
#include "lokinfer/runtime/kernel.h"

namespace lk::rt {

// Page-aligned (16 KiB) host memory; GPU-visible when a GpuContext wraps it
// as a no-copy shared MTLBuffer.
struct Storage {
  void* data = nullptr;
  size_t size = 0;
  void* mtlBuffer = nullptr;  // MTL::Buffer*, owned (released in destructor)
  bool ownsData = true;       // false: wraps memory owned by `keep` (mmapped weights, caller arrays)
  std::shared_ptr<const void> keep;
  ~Storage();
};
std::shared_ptr<Storage> allocateStorage(size_t bytes, GpuContext* gpu);
// Frees the GPU storages the recycling pool holds (freed storages stay wrapped and resident for reuse, up to 512 MB);
// returns the bytes released. For callers that just dropped large one-off buffers (e.g. a long prefill's arenas).
size_t trimStoragePool();
// GPU-visible view of existing memory without copying: wraps the page range
// enclosing [data, data + bytes) (unaligned data is fine; the slot uses an
// offset). `keep` must keep the memory alive; nullptr when it can't be wrapped
// (no GPU, or no owner to keep the pages mapped). `offset` receives
// data - storage->data.
std::shared_ptr<Storage> wrapStorage(void* data, size_t bytes, std::shared_ptr<const void> keep, GpuContext* gpu,
                                     uint64_t& offset);

// A borrowed tensor (inputs, external constants). Scalars: empty shape.
struct TensorView {
  void* data = nullptr;
  DType dtype = DType::F32;
  std::vector<int64_t> shape;
  void* mtlBuffer = nullptr;  // optional; GPU kernels need it (or a copy is made)
  uint64_t mtlOffset = 0;
  // Keeps `data` alive. With an owner, GPU models wrap caller memory with no
  // copy; without one they must copy (the runtime can't keep it mapped).
  std::shared_ptr<const void> owner;
};

struct OwnedTensor {
  std::shared_ptr<Storage> storage;
  size_t byteOffset = 0;
  DType dtype = DType::F32;
  std::vector<int64_t> shape;
  void* data() const { return static_cast<char*>(storage->data) + byteOffset; }
};

struct ExternalBinding {
  std::string name;
  TensorView view;
  std::shared_ptr<void> keepAlive;  // keeps the owner (e.g. a Python tensor) alive
};

struct RuntimeOptions {
  bool enableGpu = true;  // create a GpuContext if the model has GPU kernels
  // GPU record/replay through an indirect command buffer (docs/runtime.md): -1 = $LOKINFER_GPU_REPLAY (default off),
  // 0 off, 1 on for eligible (static-shape, single-segment) models. Same as settings["gpu.replay"].
  int gpuReplay = -1;
  // Named runtime / kernel settings (docs/runtime.md "Runtime options"; the keys are listed by runtimeSettings()),
  // e.g. {"gpu.early_commit": "4", "f16.tensor_tile": "64x128"}. Each key's environment variable, when set and
  // non-empty, overrides the value here (one-off A/B runs); a key missing from both uses the built-in default.
  // Unknown keys are rejected by Executable::create.
  std::map<std::string, std::string> settings;
  // Apply the model file's tuned settings for this device (Model::metadata "runtime_options.<device>.<key>", written
  // from models/<m>/runtime_options.json at export) for every key not in `settings`. false = built-in defaults only.
  bool modelSettings = true;
  // The value of `key`: its environment variable, else settings[key], else `def`.
  std::string get(std::string_view key, std::string_view def = {}) const;
  int64_t getInt(std::string_view key, int64_t def) const;
  double getDouble(std::string_view key, double def) const;
};

// One known runtime setting: key, the environment variable that overrides it, scope and meaning.
struct RuntimeSetting {
  const char* key;
  const char* env;
  const char* scope;  // "model" (per executable) or "process" (applied to the shared GPU context)
  const char* help;
};
const std::vector<RuntimeSetting>& runtimeSettings();
// This process's device key in runtime_options files: "mac-gpu" / "mac-cpu" / "iphone-gpu" / "iphone-cpu".
std::string runtimeDeviceKey(bool gpu);
// Error naming the first unknown key (with the known ones), or ok.
Status validateRuntimeOptions(const RuntimeOptions& opts);

// Structured profiling (prof-lokinfer; docs/profiling.md). Off by default; when off it costs one branch per
// instruction.
struct ProfileOptions {
  int level = 0;              // 0 off; 1 records every exec call (kernels, GPU timestamps, dispatches, syncs, arenas);
                              // 2: also a GPU timestamp after every dispatch (per-dispatch times; more serialization)
  bool gpuSerialize = false;  // commit + wait after every GPU kernel (no CPU/GPU overlap; the GPU times stay exact)
};

// GPU device info and pipeline statistics of metallib functions (all when `functions` is empty), as JSON; with
// `archivePath`, also writes a binary archive holding their native GPU code. {"error": ...} without a GPU.
std::string gpuInspectJson(const std::vector<std::string>& functions, const std::string& archivePath);

class Executable {
 public:
  ~Executable();
  // `model` must be in final (post-pipeline) buffer form. Runs init.
  static Expected<std::unique_ptr<Executable>> create(std::shared_ptr<const Model> model,
                                                      std::vector<ExternalBinding> externals,
                                                      const RuntimeOptions& opts = {});

  // Synchronous call. Inputs are checked against the exec signature.
  Status run(std::span<const TensorView> inputs, std::vector<OwnedTensor>& outputs);
  // Same, writing output k into callerOutputs[k] when its `data` is set (empty span or null data: allocate as usual).
  // The model computes straight into the caller's memory (no copy) when output k is (a zero-offset view of) one of
  // the call's own output allocations, and the caller's memory is GPU-visible or can be wrapped (it has an owner);
  // otherwise the result is copied into it. dtype and shape must match the output exactly. outputs[k].storage is
  // null for those outputs (the data is in the caller's memory).
  Status run(std::span<const TensorView> inputs, std::vector<OwnedTensor>& outputs,
             std::span<const TensorView> callerOutputs);
  // Asynchronous call (GPU models; phase 3 P5, the pipelined decode loop): runs like run(inputs, outputs,
  // callerOutputs) but commits the GPU work without waiting for it, and returns a ticket for wait(). Every non-scalar
  // input must be GPU memory (mtlBuffer set: nothing is copied into runtime memory a later call reuses while this one
  // may still read it) and every output must go to a GPU-visible caller tensor (callerOutputs[k].mtlBuffer); the
  // inputs and outputs must stay alive and untouched by the CPU until wait(ticket) returns. Calls are executed by the
  // GPU in submission order, so a later call may take an earlier call's output buffer as its input. A graph with a
  // GPU -> CPU sync or an output that can't be written in place still runs correctly but waits (no overlap).
  Expected<uint64_t> runAsync(std::span<const TensorView> inputs, std::span<const TensorView> callerOutputs);
  // Waits for the GPU work of runAsync calls up to `ticket` (later calls keep running); reports a failed command
  // buffer. No-op for CPU models.
  Status wait(uint64_t ticket);

  bool usesGpu() const;

  // mem.plan: results are cached per plan, keyed by the values of the symbols the plan depends on (a hit skips size
  // evaluation and planning); the plans of a call share one arena per pool (0: CPU-touched, 1: gpu_only).
  struct MemPlanStats {
    int64_t hits = 0, misses = 0, overflows = 0;  // overflow: a later plan didn't fit the pool's arena this call
    size_t arenaBytes[2] = {0, 0};
  };
  MemPlanStats memPlanStats() const;
  // Frees the intermediate arena pools shared by the model's entry points (and this executable's per-instruction
  // overflow storages); the next call regrows them to its own need.
  // For callers that alternate one large call (a long prefill) with many small ones (decode): the pools otherwise keep
  // the largest size ever needed. Call only with no call of this model in flight.
  void releaseArenas();

  // Host pointer to exec state value i (an init result) after init ran (bake-init reads it; GPU work is finished).
  const void* stateData(size_t i) const;
  // "none", "direct", "direct (replay: <why not>)" or "replay (...)": how GPU work is submitted.
  std::string gpuStrategy() const;
  // A runtime setting's effective value (caller's options, the model file's for this device, env), "" = built-in default.
  std::string setting(std::string_view key) const;
  const Model& model() const { return *model_; }

  // Profiling: see ProfileOptions. takeProfileJson returns the calls recorded since the last take (and forgets
  // them): {"version", "ops": static kernel table, "calls": [...]} (schema in docs/profiling.md).
  void setProfile(const ProfileOptions& opts);
  std::string takeProfileJson();

  // Multi-entry models (docs/compiler.md "Multiple entry points"): the executable of an extra entry point (owned by
  // this one; same init results, constants and arena pools; never run two entries of a model concurrently), or null.
  Executable* entry(std::string_view name);
  std::vector<std::string> entryNames() const;
  // The exec region this executable runs (model().exec, or its entry's region): its args / results.
  const Region& execRegion() const;

 private:
  struct Impl;
  explicit Executable(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
  std::shared_ptr<const Model> model_;
  std::vector<std::unique_ptr<Executable>> entries_;
};

}  // namespace lk::rt
