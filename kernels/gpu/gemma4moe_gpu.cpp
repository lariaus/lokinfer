// Gemma 4 MoE basic GPU kernels: dispatch of kernels/gpu/gemma4moe_basic.metal (the 26B-A4B QAT Q4_0 GGUF port,
// docs/impl-notes/gemma4-26b-port-plan.md G26.7). Python ops: python/lokinfer/ops/f16_gpu.py ("Gemma 4 MoE" section).
// KernelArgs.ints: the operands' dims in order (inputs, outputs, scratch), then the int attributes in name order.
#include <Metal/Metal.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>

#include "../../src/runtime/gpu_internal.h"
#include "lokinfer/runtime/kernel.h"

namespace lk::rt {

namespace {

struct PsoState {
  MTL::ComputePipelineState* pso;
};

template <const char* Function>
Status preparePso(PrepareCtx& pc, const Op&, void** state) {
  MTL::ComputePipelineState* pso = pc.gpu->pipeline(Function);
  if (!pso) return Status::error(std::string("missing GPU kernel function ") + Function);
  *state = new PsoState{pso};
  return Status::ok();
}
void destroyPso(void* s) { delete static_cast<PsoState*>(s); }
MTL::ComputePipelineState* psoOf(const KernelArgs& a) { return static_cast<const PsoState*>(a.state)->pso; }
void bindArg(GpuContext& g, uint32_t slot, const KernelArgs& a, uint32_t i) {
  g.bind(slot, static_cast<MTL::Buffer*>(a.bufs[i].mtlBuffer), a.bufs[i].offset);
}
uint32_t u32(int64_t v) { return static_cast<uint32_t>(v); }

// moe_router_g4: ptrs h, w, scale, pes, ids, wts. ints h(T, D), w(E, D), scale(D), pes(E), ids(T, k), wts(T, k), k;
// floats eps.
void runMoeRouter(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], d = a.ints[1], e = a.ints[2], k = a.ints[10];
  if (d > 4096 || e > 1024 || k < 1 || k > e) {
    ctx.error = "moe_router_g4_f32_gpu: needs D <= 4096, E <= 1024, 1 <= k <= E";
    return;
  }
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const struct {
    uint32_t d, e, k;
    float eps, root;
  } p{u32(d), u32(e), u32(k), static_cast<float>(a.floats[0]), static_cast<float>(1.0 / std::sqrt(double(d)))};
  g.beginDispatch();
  for (uint32_t i = 0; i < 6; ++i) bindArg(g, i, a, i);
  g.bindParams(6, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), uint64_t(t), 1, 1, 256, 1, 1);
}

// moe_gemm_q40: ptrs x, q, s, ids, out. ints x(R, K), q(E nt, K / 2), s(E nt, K / 32), ids(T, k), out(T k, rows),
// experts, row0, rows.
void runMoeGemmQ40(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t r = a.ints[0], kdim = a.ints[1], ent = a.ints[2], t = a.ints[6], kk = a.ints[7];
  const int64_t experts = a.ints[10], row0 = a.ints[11], rows = a.ints[12];
  if (kdim % 32 != 0 || experts < 1 || ent % experts != 0 || row0 < 0 || row0 + rows > ent / experts) {
    ctx.error = "moe_gemm_q40_f16_gpu: K must be 32 * blocks, q rows = experts * nt, row0 + rows <= nt";
    return;
  }
  if (t == 0 || rows == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t p[7] = {u32(kdim), u32(ent / experts), u32(row0), u32(rows), u32(experts), u32(kk),
                         r == t ? 1u : 0u};
  g.beginDispatch();
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  g.bindParams(5, p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), uint64_t(rows), uint64_t(t * kk), 1, 32, 1, 1);
}

// moe_wsum: ptrs y, wts, out. ints y(T k, N), wts(T, k), out(T, N).
void runMoeWsum(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t n = a.ints[1], t = a.ints[2], kk = a.ints[3];
  if (t == 0 || n == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t p[2] = {u32(n), u32(kk)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  g.bindParams(3, p, sizeof p);
  g.dispatch(psoOf(a), uint64_t(n), uint64_t(t), 1, 256, 1, 1);
}

// moe_router_opt_g4: ptrs h, w, scale, pes, ids, wts, logits (scratch f32[T, E]). ints h(T, D), w(E, D), scale(D),
// pes(E), ids(T, k), wts(T, k), logits(T, E), k; floats eps. Two dispatches: lk_moe_router_logits_{1,8} (one simdgroup
// per (expert, row block)), lk_moe_topk (one simdgroup per row).
struct RouterOptState {
  MTL::ComputePipelineState* logits[2];
  MTL::ComputePipelineState* topk;
};
Status prepareRouterOpt(PrepareCtx& pc, const Op&, void** state) {
  auto* st = new RouterOptState{{pc.gpu->pipeline("lk_moe_router_logits_1"), pc.gpu->pipeline("lk_moe_router_logits_8")},
                                pc.gpu->pipeline("lk_moe_topk")};
  if (!st->logits[0] || !st->logits[1] || !st->topk) {
    delete st;
    return Status::error("missing GPU kernel function lk_moe_router_logits_* / lk_moe_topk");
  }
  *state = st;
  return Status::ok();
}
void destroyRouterOpt(void* s) { delete static_cast<RouterOptState*>(s); }

void runMoeRouterOpt(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], d = a.ints[1], e = a.ints[2], k = a.ints[12];
  if (d % 128 != 0 || e % 32 != 0 || e > 256 || k < 1 || k > 32 || k > e) {
    ctx.error = "moe_router_opt_g4_f32_gpu: needs D % 128 == 0, E % 32 == 0, E <= 256, 1 <= k <= min(32, E)";
    return;
  }
  if (t == 0) return;
  const auto* st = static_cast<const RouterOptState*>(a.state);
  GpuContext& g = *ctx.gpu;
  const int rb = t >= 8 ? 8 : 1;
  const struct {
    uint32_t t, d, e;
    float eps, root;
  } lp{u32(t), u32(d), u32(e), static_cast<float>(a.floats[0]), static_cast<float>(1.0 / std::sqrt(double(d)))};
  g.beginDispatch();
  bindArg(g, 0, a, 0);
  bindArg(g, 1, a, 1);
  bindArg(g, 2, a, 2);
  bindArg(g, 3, a, 6);
  g.bindParams(4, &lp, sizeof lp);
  g.dispatchThreadgroups(st->logits[rb == 8 ? 1 : 0], uint64_t(e / 4), uint64_t((t + rb - 1) / rb), 1, 128, 1, 1);
  const uint32_t tp[3] = {u32(t), u32(e), u32(k)};
  g.beginDispatch();
  bindArg(g, 0, a, 6);
  bindArg(g, 1, a, 3);
  bindArg(g, 2, a, 4);
  bindArg(g, 3, a, 5);
  g.bindParams(4, tp, sizeof tp);
  g.dispatchThreadgroups(st->topk, uint64_t((t + 3) / 4), 1, 1, 128, 1, 1);
}

// moe_gateup_geglu_q40: ptrs x, q, s, ids, out. ints x(R, K), q(E 2F, K / 2), s(E 2F, K / 32), ids(T, k), out(T k, F),
// experts. Kernel lk_moe_gateup_geglu_{1,2,4} (moe.gu_nr outputs per simdgroup).
struct GateUpState {
  MTL::ComputePipelineState* pso;
  int nr;
};
Status prepareGateUp(PrepareCtx& pc, const Op&, void** state) {
  const int nr = std::atoi(kernelSetting(pc, "moe.gu_nr", "2").c_str());
  if (nr != 1 && nr != 2 && nr != 4) return Status::error("moe.gu_nr: expected 1, 2 or 4");
  MTL::ComputePipelineState* pso = pc.gpu->pipeline("lk_moe_gateup_geglu_" + std::to_string(nr));
  if (!pso) return Status::error("missing GPU kernel function lk_moe_gateup_geglu_" + std::to_string(nr));
  *state = new GateUpState{pso, nr};
  return Status::ok();
}
void destroyGateUp(void* s) { delete static_cast<GateUpState*>(s); }

void runMoeGateUp(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t r = a.ints[0], kdim = a.ints[1], ent = a.ints[2], t = a.ints[6], kk = a.ints[7], f = a.ints[9];
  const int64_t experts = a.ints[10];
  if (kdim % 32 != 0 || experts < 1 || ent != experts * 2 * f) {
    ctx.error = "moe_gateup_geglu_q40_f16_gpu: K must be 32 * blocks, q rows = experts * 2F";
    return;
  }
  if (t == 0) return;
  const auto* st = static_cast<const GateUpState*>(a.state);
  GpuContext& g = *ctx.gpu;
  const uint32_t p[5] = {u32(kdim), u32(f), u32(experts), u32(kk), r == t ? 1u : 0u};
  g.beginDispatch();
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  g.bindParams(5, p, sizeof p);
  const int64_t per = 4 * st->nr;
  g.dispatchThreadgroups(st->pso, uint64_t((f + per - 1) / per), uint64_t(t * kk), 1, 128, 1, 1);
}

// moe_down_combine_q40: ptrs e, q, s, ids, wts, out. ints e(T k, F), q(E N, F / 2), s(E N, F / 32), ids(T, k),
// wts(T, k), out(T, N), experts. Kernel lk_moe_down_combine_{1,2,4} (moe.dn_nr outputs per simdgroup).
Status prepareDown(PrepareCtx& pc, const Op&, void** state) {
  const int nr = std::atoi(kernelSetting(pc, "moe.dn_nr", "2").c_str());
  if (nr != 1 && nr != 2 && nr != 4) return Status::error("moe.dn_nr: expected 1, 2 or 4");
  MTL::ComputePipelineState* pso = pc.gpu->pipeline("lk_moe_down_combine_" + std::to_string(nr));
  if (!pso) return Status::error("missing GPU kernel function lk_moe_down_combine_" + std::to_string(nr));
  *state = new GateUpState{pso, nr};
  return Status::ok();
}

void runMoeDown(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t fdim = a.ints[1], ent = a.ints[2], t = a.ints[6], kk = a.ints[7], n = a.ints[11];
  const int64_t experts = a.ints[12];
  if (fdim % 32 != 0 || experts < 1 || ent != experts * n) {
    ctx.error = "moe_down_combine_q40_f16_gpu: F must be 32 * blocks, q rows = experts * N";
    return;
  }
  if (t == 0) return;
  const auto* st = static_cast<const GateUpState*>(a.state);
  GpuContext& g = *ctx.gpu;
  const uint32_t p[4] = {u32(fdim), u32(n), u32(experts), u32(kk)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 6; ++i) bindArg(g, i, a, i);
  g.bindParams(6, p, sizeof p);
  const int64_t per = 4 * st->nr;
  g.dispatchThreadgroups(st->pso, uint64_t((n + per - 1) / per), uint64_t(t), 1, 128, 1, 1);
}

// moe_postnorm3_add_rms_g4: ptrs a, g1, b, g2, g, res, gn, h, y. ints a(R, C) 0-1, g1(C) 2, b(R, C) 3-4, g2 5, g 6,
// res(R, C) 7-8, gn 9, h(R, C) 10-11, y(R, C) 12-13; floats eps, s. rmsnorm_g4's VEC threadgroup size (C / 4 rounded
// up to 32): the same sums of squares, bit-identical to the separate ops.
void runMoePost3(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t rows = a.ints[0], cols = a.ints[1];
  bool ok = cols % 4 == 0 && cols <= 8192;
  for (int i = 0; i < 9; ++i) ok = ok && a.bufs[i].offset % 8 == 0;
  if (!ok) {
    ctx.error = "moe_postnorm3_add_rms_g4_f16_gpu: needs C % 4 == 0, C <= 8192, 8-byte aligned operands";
    return;
  }
  if (rows == 0) return;
  GpuContext& g = *ctx.gpu;
  const float s = static_cast<float>(a.floats[1]);
  const struct {
    uint32_t cols;
    float eps, s;
    uint32_t hasS;
  } p{u32(cols), static_cast<float>(a.floats[0]), s, s != 1.0f ? 1u : 0u};
  const uint32_t threads = std::min<uint32_t>(1024, std::max<uint32_t>(32, (u32(cols) / 4 + 31) / 32 * 32));
  g.beginDispatch();
  for (uint32_t i = 0; i < 9; ++i) bindArg(g, i, a, i);
  g.bindParams(9, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), uint64_t(rows), 1, 1, threads, 1, 1);
}

constexpr char kMoeRouter[] = "lk_moe_router";
constexpr char kMoeGemmQ40[] = "lk_moe_gemm_q40";
constexpr char kMoeWsum[] = "lk_moe_wsum";
constexpr char kMoePost3[] = "lk_moe_postnorm3_add_rms";

}  // namespace

void registerGpuGemma4MoeKernels() {
  registerKernel({"moe_router_g4_f32_gpu", Device::Gpu, preparePso<kMoeRouter>, runMoeRouter, destroyPso});
  registerKernel({"moe_router_opt_g4_f32_gpu", Device::Gpu, prepareRouterOpt, runMoeRouterOpt, destroyRouterOpt});
  registerKernel({"moe_gemm_q40_f16_gpu", Device::Gpu, preparePso<kMoeGemmQ40>, runMoeGemmQ40, destroyPso});
  registerKernel({"moe_gateup_geglu_q40_f16_gpu", Device::Gpu, prepareGateUp, runMoeGateUp, destroyGateUp});
  registerKernel({"moe_down_combine_q40_f16_gpu", Device::Gpu, prepareDown, runMoeDown, destroyGateUp});
  registerKernel({"moe_postnorm3_add_rms_g4_f16_gpu", Device::Gpu, preparePso<kMoePost3>, runMoePost3, destroyPso});
  registerKernel({"moe_wsum_f16_gpu", Device::Gpu, preparePso<kMoeWsum>, runMoeWsum, destroyPso});
}

}  // namespace lk::rt
