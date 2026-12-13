// K1 smoke megakernel op: mk_smoke_gpu(x i64[N]) -> i64[4] (reads x[0]) (megakernels/smoke/mk_smoke.metal).
#include <Metal/Metal.hpp>

#include <cstdlib>

#include "../../src/runtime/gpu_internal.h"
#include "../common/mk_pipeline.h"
#include "lokinfer/runtime/kernel.h"

namespace lk::mk {
namespace {

constexpr uint32_t kThreads = 1024;
// GPUs without persistent support (recommended = 0, e.g. the M2 Max): one threadgroup, the only grid that can't wait on
// a group that never gets scheduled (2026-12-13: 2 x 1024 threads on the M2 Max stalled a barrier for 37 s, the
// second group never ran until the first left)
constexpr uint32_t kFallbackGroups = 1;
constexpr uint32_t kSlotsOffset = 16 * 4;
constexpr uint32_t kRounds = 64;  // x 2 grid barriers per run

struct SmokeState {
  rt::GpuContext* gpu;
  PersistentPipeline pp;
  MTL::Buffer* sync;
  uint32_t rounds;
  uint32_t spinLimit;  // polls per barrier before the timeout flag (env LOKINFER_MK_SPIN)
};

Status prepareSmoke(rt::PrepareCtx& pc, const Op&, void** state) {
  auto pp = persistentPipeline(pc, "mk_smoke", kThreads, kFallbackGroups);
  if (!pp) return pp.status();
  MTL::Buffer* sync = newZeroedBuffer(*pc.gpu, kSlotsOffset + 4 * pp->groups);
  if (!sync) return Status::error("mk_smoke_gpu: cannot allocate the sync buffer");
  const char* spin = std::getenv("LOKINFER_MK_SPIN");
  *state = new SmokeState{pc.gpu, *pp, sync, kRounds, spin && *spin ? static_cast<uint32_t>(std::atol(spin)) : 1u << 22};
  return Status::ok();
}

void destroySmoke(void* s) {
  auto* st = static_cast<SmokeState*>(s);
  releaseBuffer(st->gpu, st->sync);
  delete st;
}

// ptrs: x, out. ints: x(N), out(4)
void runSmoke(rt::ExecCtx& ctx, const rt::KernelArgs& a) {
  const auto* st = static_cast<const SmokeState*>(a.state);
  rt::GpuContext& g = *ctx.gpu;
  struct {
    uint32_t rounds, spinLimit;
  } p{st->rounds, st->spinLimit};
  g.beginDispatch();
  for (uint32_t i = 0; i < 2; ++i) g.bind(i, static_cast<MTL::Buffer*>(a.bufs[i].mtlBuffer), a.bufs[i].offset);
  g.bind(2, st->sync, 0);
  g.bind(3, st->sync, kSlotsOffset);
  g.bindParams(4, &p, sizeof p);
  g.dispatchThreadgroups(st->pp.pso, st->pp.groups, 1, 1, st->pp.threads, 1, 1);
}

[[maybe_unused]] const bool registered = [] {
  rt::registerKernel({"mk_smoke_gpu", rt::Device::Gpu, prepareSmoke, runSmoke, destroySmoke});
  return true;
}();

}  // namespace
}  // namespace lk::mk
