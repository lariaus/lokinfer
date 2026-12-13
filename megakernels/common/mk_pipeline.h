// Host side of lokinfer's megakernels: their own metallib (megakernels.metallib, next to lokinfer.metallib) and
// persistent compute pipelines (optimizeForPersistentKernel + SIMD-group-parallel forward progress).
#pragma once

#include <cstdint>
#include <string>

#include "lokinfer/ir/status.h"

namespace MTL {
class Buffer;
class ComputePipelineState;
}  // namespace MTL

namespace lk::rt {
class GpuContext;
struct PrepareCtx;
}  // namespace lk::rt

namespace lk::mk {

// $LOKINFER_MK_METALLIB, else megakernels.metallib in the directory of the runtime's metallib.
std::string metallibPath();

struct PersistentPipeline {
  MTL::ComputePipelineState* pso = nullptr;
  uint32_t threads = 0;  // per threadgroup
  uint32_t groups = 0;   // grid size: the driver's recommendation, else the fallback (see persistentPipeline)
  uint32_t recommended = 0;
};

// Cached per function + threads. `groups`: kernel setting `mk.groups` (env LOKINFER_MK_GROUPS) if set, else
// recommendedPersistentThreadgroupsPerGrid (7 at 1024 threads on the A20 Pro), else `fallbackGroups` (GPUs without
// persistent support report 0, e.g. the M2 Max: functional runs only, no co-residency guarantee).
Expected<PersistentPipeline> persistentPipeline(rt::PrepareCtx& pc, const std::string& function, uint32_t threads,
                                                uint32_t fallbackGroups);

// A zeroed, resident shared buffer owned by a kernel's state (grid sync counters, scratch).
MTL::Buffer* newZeroedBuffer(rt::GpuContext& g, size_t bytes);
void releaseBuffer(rt::GpuContext* g, MTL::Buffer* b);

}  // namespace lk::mk
