// Gemma 4 MoE basic GPU kernels: dispatch of kernels/gpu/gemma4moe_basic.metal (the 26B-A4B QAT Q4_0 GGUF port,
// docs/impl-notes/gemma4-26b-port-plan.md G26.7). Python ops: python/lokinfer/ops/f16_gpu.py ("Gemma 4 MoE" section).
// KernelArgs.ints: the operands' dims in order (inputs, outputs, scratch), then the int attributes in name order.
#include <Metal/Metal.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
// per (expert, row block)), lk_moe_topk (one simdgroup per row). From moe.router_mma_min_t tokens: lk_moe_router_mma
// (tiled f32 MMA GEMM of the raw dots, 16 rows x 32 experts per threadgroup) + lk_moe_topk_rms (row factor per row).
struct RouterOptState {
  MTL::ComputePipelineState* logits[2];
  MTL::ComputePipelineState* topk;
  MTL::ComputePipelineState* mma;
  MTL::ComputePipelineState* topkRms;
  int64_t mmaMinT;
  MTL::ComputePipelineState* ks = nullptr;  // moe.router_ks: one-row K-split logits
  MTL::ComputePipelineState* ksTopk = nullptr;  // moe.router_fuse_topk: the top k in the last threadgroup
  void* cntMem = nullptr;                        // its counter (private, zeroed once, reset by the last threadgroup)
  MTL::Buffer* cnt = nullptr;
  int ksN = 0;
};
void destroyRouterOpt(void* s);
Status prepareRouterOpt(PrepareCtx& pc, const Op&, void** state) {
  auto* st = new RouterOptState{{pc.gpu->pipeline("lk_moe_router_logits_1"), pc.gpu->pipeline("lk_moe_router_logits_8")},
                                pc.gpu->pipeline("lk_moe_topk"), pc.gpu->pipeline("lk_moe_router_mma"),
                                pc.gpu->pipeline("lk_moe_topk_rms"), 0};
  if (!st->logits[0] || !st->logits[1] || !st->topk || !st->mma || !st->topkRms) {
    delete st;
    return Status::error("missing GPU kernel function lk_moe_router_logits_* / lk_moe_router_mma / lk_moe_topk*");
  }
  st->mmaMinT = std::atoll(kernelSetting(pc, "moe.router_mma_min_t", "32").c_str());
  st->ksN = std::atoi(kernelSetting(pc, "moe.router_ks", "0").c_str());
  if (st->ksN) {
    if (st->ksN != 4) {
      delete st;
      return Status::error("moe.router_ks: expected 0 or 4");
    }
    st->ks = pc.gpu->pipeline("lk_moe_router_logits_ks" + std::to_string(st->ksN));
    if (!st->ks) {
      delete st;
      return Status::error("missing GPU kernel function lk_moe_router_logits_ks*");
    }
    if (kernelSetting(pc, "moe.router_fuse_topk", "0") != "0") {
      st->ksTopk = pc.gpu->pipeline("lk_moe_router_logits_ks4_topk");
      constexpr size_t bytes = 16384;
      if (posix_memalign(&st->cntMem, 16384, bytes) == 0) {
        std::memset(st->cntMem, 0, bytes);
        st->cnt = pc.gpu->wrapNoCopy(st->cntMem, bytes);
      }
      if (!st->ksTopk || !st->cnt) {
        destroyRouterOpt(st);
        return Status::error("moe.router_fuse_topk: missing lk_moe_router_logits_ks4_topk or counter alloc failed");
      }
    }
  }
  *state = st;
  return Status::ok();
}
void destroyRouterOpt(void* s) {
  auto* st = static_cast<RouterOptState*>(s);
  if (st->cnt) {
    if (GpuContext* g = GpuContext::existing()) {
      g->commitAndWait();  // may be referenced by a pending segment
      g->releaseBuffer(st->cnt);
    }
  }
  free(st->cntMem);
  delete st;
}

// The router's two dispatches on explicit operand indices (h, w, scale, logits; logits, pes, ids, wts, h).
static void routerLogits(GpuContext& g, const RouterOptState* st, const KernelArgs& a, int64_t t, int64_t d, int64_t e,
                         float eps, uint32_t ih, uint32_t iw, uint32_t is, uint32_t il) {
  const int rb = t >= 8 ? 8 : 1;
  const struct {
    uint32_t t, d, e;
    float eps, root;
  } lp{u32(t), u32(d), u32(e), eps, static_cast<float>(1.0 / std::sqrt(double(d)))};
  const bool mma = st->mmaMinT > 0 && t >= st->mmaMinT;
  g.beginDispatch();
  bindArg(g, 0, a, ih);
  bindArg(g, 1, a, iw);
  bindArg(g, 2, a, is);
  bindArg(g, 3, a, il);
  if (mma) {
    const uint32_t mp[3] = {u32(t), u32(d), u32(e)};
    g.bindParams(4, mp, sizeof mp);
    g.dispatchThreadgroups(st->mma, uint64_t(e / 32), uint64_t((t + 15) / 16), 1, 128, 1, 1);
  } else if (t == 1 && st->ks && d % (4 * st->ksN) == 0) {
    g.bindParams(4, &lp, sizeof lp);
    g.dispatchThreadgroups(st->ks, uint64_t(e), 1, 1, uint64_t(32 * st->ksN), 1, 1);
  } else {
    g.bindParams(4, &lp, sizeof lp);
    g.dispatchThreadgroups(st->logits[rb == 8 ? 1 : 0], uint64_t(e / 4), uint64_t((t + rb - 1) / rb), 1, 128, 1, 1);
  }
}
static void routerTopk(GpuContext& g, const RouterOptState* st, const KernelArgs& a, int64_t t, int64_t d, int64_t e,
                       int64_t k, float eps, uint32_t il, uint32_t ip, uint32_t ii, uint32_t iwt, uint32_t ih) {
  const bool mma = st->mmaMinT > 0 && t >= st->mmaMinT;
  const uint32_t tp[3] = {u32(t), u32(e), u32(k)};
  const struct {
    uint32_t d;
    float eps, root;
  } rp{u32(d), eps, static_cast<float>(1.0 / std::sqrt(double(d)))};
  g.beginDispatch();
  bindArg(g, 0, a, il);
  bindArg(g, 1, a, ip);
  bindArg(g, 2, a, ii);
  bindArg(g, 3, a, iwt);
  g.bindParams(4, tp, sizeof tp);
  bindArg(g, 5, a, ih);
  g.bindParams(6, &rp, sizeof rp);
  g.dispatchThreadgroups(mma ? st->topkRms : st->topk, uint64_t((t + 3) / 4), 1, 1, 128, 1, 1);
}

void runMoeRouterOpt(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], d = a.ints[1], e = a.ints[2], k = a.ints[12];
  if (d % 128 != 0 || e % 32 != 0 || e > 256 || k < 1 || k > 32 || k > e) {
    ctx.error = "moe_router_opt_g4_f32_gpu: needs D % 128 == 0, E % 32 == 0, E <= 256, 1 <= k <= min(32, E)";
    return;
  }
  if (t == 0) return;
  const auto* st = static_cast<const RouterOptState*>(a.state);
  const float eps = static_cast<float>(a.floats[0]);
  const bool mma = st->mmaMinT > 0 && t >= st->mmaMinT;
  if (t == 1 && st->ksTopk && !mma && d % (4 * st->ksN) == 0) {  // one dispatch: the top k in the last threadgroup
    GpuContext& g = *ctx.gpu;
    const struct {
      uint32_t t, d, e;
      float eps, root;
    } lp{1u, u32(d), u32(e), eps, static_cast<float>(1.0 / std::sqrt(double(d)))};
    const uint32_t kk = u32(k);
    g.beginDispatch();
    bindArg(g, 0, a, 0);
    bindArg(g, 1, a, 1);
    bindArg(g, 2, a, 2);
    bindArg(g, 3, a, 6);
    g.bindParams(4, &lp, sizeof lp);
    bindArg(g, 5, a, 3);
    bindArg(g, 6, a, 4);
    bindArg(g, 7, a, 5);
    g.bind(8, st->cnt, 0);
    g.bindParams(9, &kk, sizeof kk);
    g.dispatchThreadgroups(st->ksTopk, uint64_t(e), 1, 1, uint64_t(32 * st->ksN), 1, 1);
    return;
  }
  routerLogits(*ctx.gpu, st, a, t, d, e, eps, 0, 1, 2, 6);
  routerTopk(*ctx.gpu, st, a, t, d, e, k, eps, 6, 3, 4, 5, 0);
}

// moe.gemv_hx: "1" (default) -> the expert GEMVs' subnormal block decode (kernel suffix _hx), "0" -> mask + prescaled x.
static std::string moeHx(PrepareCtx& pc) { return kernelSetting(pc, "moe.gemv_hx", "1") != "0" ? "_hx" : ""; }

// moe_gateup_geglu_q40: ptrs x, q, s, ids, out. ints x(R, K), q(E 2F, K / 2), s(E 2F, K / 32), ids(T, k), out(T k, F),
// experts. Kernel lk_moe_gateup_geglu_{1,2,4} (moe.gu_nr outputs per simdgroup).
struct GateUpState {
  MTL::ComputePipelineState* pso;
  int nr;
};
Status prepareGateUp(PrepareCtx& pc, const Op&, void** state) {
  const int nr = std::atoi(kernelSetting(pc, "moe.gu_nr", "2").c_str());
  if (nr != 1 && nr != 2 && nr != 4) return Status::error("moe.gu_nr: expected 1, 2 or 4");
  MTL::ComputePipelineState* pso = pc.gpu->pipeline("lk_moe_gateup_geglu_" + std::to_string(nr) + moeHx(pc));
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
  MTL::ComputePipelineState* pso = pc.gpu->pipeline("lk_moe_down_combine_" + std::to_string(nr) + moeHx(pc));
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
struct Post3State {
  MTL::ComputePipelineState *plain, *hoist;
};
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
  const auto* st = static_cast<const Post3State*>(a.state);
  g.dispatchThreadgroups(rows == 1 && st->hoist ? st->hoist : st->plain, uint64_t(rows), 1, 1, threads, 1, 1);
}

// moe_experts_q40: ptrs x, gu_q, gu_s, dn_q, dn_s, ids, wts, out, e (f16[T k, F]), y (f16[T k, N]), map (i32[T, 12 k]).
// ints x(R, K) 0-1, gu_q(E 2F, K / 2) 2-3, gu_s 4-5, dn_q(E N, F / 2) 6-7, dn_s 8-9, ids(T, k) 10-11, wts 12-13,
// out(T, N) 14-15, e 16-17, y 18-19, map 20-21, experts 22.
// T < moe.grouped_min_t (default 40 with the HX GEMVs: forward ms GEMV / grouped 90 / 100 at 32 tokens, 133 / 126 at 48; was 24 with the mask decode): the expert GEMVs (lk_moe_gateup_geglu -> e in slot order, lk_moe_down_combine -> out).
// Else: lk_moe_map (map = [ntiles, pad x 3 | tiles int4 x (T k / BM + min(E, T k)) | rank T k | perm T k]), the grouped
// gate_up GeGLU GEMM (e in sorted order), the grouped down GEMM (y in slot order), lk_moe_wsum (out).
struct ExpertsState {
  MTL::ComputePipelineState *gu, *dn, *map, *wsum, *ggu[3], *gdn[3], *fgu = nullptr, *fdn = nullptr;
  int gnr, dnr, minT, bm, frMinT, frMaxT, fr[4];
  int bigMinT = 0;  // moe.grouped_big 64:MIN_T (0 = off)
  // the whole 64-row blocks' kernels (FULL: no row masks; 62 / 67 GPRs vs the masked BM 64's 106 / 104, G26X.8
  // 2026-12-20: moex 1024 -8 %)
  MTL::ComputePipelineState *gguBig = nullptr, *gdnBig = nullptr;
  // moe.single_max (G26X.8): experts with <= this many rows skip the MMA tiles (GEMVs per listed row, beside them)
  int singleMax = 0;
  MTL::ComputePipelineState *sgu = nullptr, *sdn = nullptr;
};
Status prepareExperts(PrepareCtx& pc, const Op&, void** state) {
  auto* st = new ExpertsState{};
  st->gnr = std::atoi(kernelSetting(pc, "moe.gu_nr", "2").c_str());
  st->dnr = std::atoi(kernelSetting(pc, "moe.dn_nr", "2").c_str());
  st->minT = std::atoi(kernelSetting(pc, "moe.grouped_min_t", "40").c_str());
  st->bm = std::atoi(kernelSetting(pc, "moe.grouped_bm", "0").c_str());
  st->singleMax = std::atoi(kernelSetting(pc, "moe.single_max", "0").c_str());
  if (st->singleMax > 0) {
    st->sgu = pc.gpu->pipeline("lk_moe_single_gu_2" + moeHx(pc));
    st->sdn = pc.gpu->pipeline("lk_moe_single_dn_2" + moeHx(pc));
    if (!st->sgu || !st->sdn) {
      delete st;
      return Status::error("missing GPU kernel function lk_moe_single_{gu,dn}_2");
    }
  }
  // moe.grouped_big "64:MIN_T": from MIN_T tokens, each expert's rows fill whole 64-row tiles first (the BM 64 kernel),
  // the remainder 16-row tiles (the BM 16 kernel, dispatched beside it)
  if (const std::string gb = kernelSetting(pc, "moe.grouped_big", ""); !gb.empty()) {
    if (gb.rfind("64:", 0) != 0 || (st->bigMinT = std::atoi(gb.c_str() + 3)) < 1) {
      delete st;
      return Status::error("moe.grouped_big: expected \"64:MIN_T\"");
    }
    st->gguBig = pc.gpu->pipeline("lk_moe_grouped_gu_q40_64f");
    st->gdnBig = pc.gpu->pipeline("lk_moe_grouped_dn_q40_64f");
    if (!st->gguBig || !st->gdnBig) {
      delete st;
      return Status::error("missing GPU kernel function for moe.grouped_big");
    }
  }
  // few-row MMA tiles from moe.grouped_min_t up (2026-12-19, experts GPU ms of the 30 layers, tiled BM 16 vs few-row
  // 1,1,2,1: prefill 128 96.4 / 94.8, 512 246.9 / 245.4, 2048 1010.2 / 988.2; both ALU-bound, F32 ~68 %)
  st->frMaxT = std::atoi(kernelSetting(pc, "moe.fr_max_t", "1073741824").c_str());
  // ... superseded: the tiled grouped GEMMs whose row fragments past a tile's real rows skip the MMA (lkm mma_rows;
  // full fragments keep the hinted loop) win or tie everywhere: experts GPU ms tiled BM 16 / few-row, prefill 64 64.7 /
  // 70.1, 128 82.5 / 95.2, 512 235.4 / 245.4; in-process A/B (wall, sustained) 512 -2.4 %, 1024 tie. The few-row
  // kernels stay available from moe.fr_min_t (default off).
  st->frMinT = std::atoi(kernelSetting(pc, "moe.fr_min_t", "1073741824").c_str());
  {
    const std::string fr = kernelSetting(pc, "moe.fr", "1,1,2,1");
    if (std::sscanf(fr.c_str(), "%d,%d,%d,%d", &st->fr[0], &st->fr[1], &st->fr[2], &st->fr[3]) != 4) {
      delete st;
      return Status::error("moe.fr: expected \"gu_nt,gu_nsg,dn_nt,dn_nsg\"");
    }
    for (int i = 0; i < 4; i += 2) {
      const int nt = st->fr[i], nsg = st->fr[i + 1], nw = i == 0 ? 2 * nt : nt;
      if ((nt != 1 && nt != 2 && nt != 4) || (nsg != 1 && nsg != 2 && nsg != 4) || (nt == 4 && nsg == 4)) {
        (void)nw;
        delete st;
        return Status::error("moe.fr: NT x NSG in 1 / 2 / 4 x 1 / 2 / 4 (not 4 x 4)");
      }
    }
  }
  auto nrOk = [](int v) { return v == 1 || v == 2 || v == 4; };
  if (!nrOk(st->gnr) || !nrOk(st->dnr) || (st->bm != 0 && st->bm != 16 && st->bm != 32 && st->bm != 64)) {
    delete st;
    return Status::error("moe.gu_nr / moe.dn_nr: 1, 2 or 4; moe.grouped_bm: 0, 16, 32 or 64");
  }
  st->gu = pc.gpu->pipeline("lk_moe_gateup_geglu_" + std::to_string(st->gnr) + moeHx(pc));
  st->dn = pc.gpu->pipeline("lk_moe_down_combine_" + std::to_string(st->dnr) + moeHx(pc));
  st->map = pc.gpu->pipeline("lk_moe_map");
  st->wsum = pc.gpu->pipeline("lk_moe_wsum");
  bool ok = st->gu && st->dn && st->map && st->wsum;
  if (st->frMaxT > 0) {
    st->fgu = pc.gpu->pipeline("lk_moe_fr_gu_q40_" + std::to_string(st->fr[0]) + "x" + std::to_string(st->fr[1]));
    st->fdn = pc.gpu->pipeline("lk_moe_fr_dn_q40_" + std::to_string(st->fr[2]) + "x" + std::to_string(st->fr[3]));
    ok = ok && st->fgu && st->fdn;
  }
  static const char* kBm[3] = {"16", "32", "64"};
  for (int i = 0; i < 3; ++i) {
    st->ggu[i] = pc.gpu->pipeline(std::string("lk_moe_grouped_gu_q40_") + kBm[i]);
    st->gdn[i] = pc.gpu->pipeline(std::string("lk_moe_grouped_dn_q40_") + kBm[i]);
    ok = ok && st->ggu[i] && st->gdn[i];
  }
  if (!ok) {
    delete st;
    return Status::error("missing GPU kernel function for moe_experts_q40_f16_gpu");
  }
  *state = st;
  return Status::ok();
}
void destroyExperts(void* s) { delete static_cast<ExpertsState*>(s); }

void bindAt(GpuContext& g, uint32_t slot, const KernelArgs& a, uint32_t i, uint64_t bytes) {
  g.bind(slot, static_cast<MTL::Buffer*>(a.bufs[i].mtlBuffer), a.bufs[i].offset + bytes);
}

void runMoeExperts(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t r = a.ints[0], kdim = a.ints[1], gent = a.ints[2], fdim = a.ints[7] * 2, nent = a.ints[6];
  const int64_t t = a.ints[10], kk = a.ints[11], n = a.ints[15], experts = a.ints[22];
  if (kdim % 32 != 0 || fdim % 32 != 0 || experts < 1 || experts > 256 || gent != experts * 2 * fdim ||
      nent != experts * n || r != t || a.bufs[10].offset % 16 != 0) {
    ctx.error = "moe_experts_q40_f16_gpu: needs K, F multiples of 32, E <= 256, gate_up rows E 2F, down rows E N, "
                "x f16[T, K]";
    return;
  }
  if (t == 0) return;
  const auto* st = static_cast<const ExpertsState*>(a.state);
  GpuContext& g = *ctx.gpu;
  if (t < st->minT || n % 64 != 0) {  // expert GEMVs
    const uint32_t pg[5] = {u32(kdim), u32(fdim), u32(experts), u32(kk), 1u};
    g.beginDispatch();
    for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
    bindArg(g, 3, a, 5);
    bindArg(g, 4, a, 8);
    g.bindParams(5, pg, sizeof pg);
    g.dispatchThreadgroups(st->gu, uint64_t((fdim + 4 * st->gnr - 1) / (4 * st->gnr)), uint64_t(t * kk), 1, 128, 1, 1);
    const uint32_t pd[4] = {u32(fdim), u32(n), u32(experts), u32(kk)};
    g.beginDispatch();
    bindArg(g, 0, a, 8);
    bindArg(g, 1, a, 3);
    bindArg(g, 2, a, 4);
    bindArg(g, 3, a, 5);
    bindArg(g, 4, a, 6);
    bindArg(g, 5, a, 7);
    g.bindParams(6, pd, sizeof pd);
    g.dispatchThreadgroups(st->dn, uint64_t((n + 4 * st->dnr - 1) / (4 * st->dnr)), uint64_t(t), 1, 128, 1, 1);
    return;
  }
  // grouped: tile height 16 (2026-12-19 sweep, GPU ms of the 30 layers' experts, BM 16 / 32 / 64: prefill 16 40.8 /
  // 72.3 / 132.9, 128 96.4 / 141.1 / 238.6, 512 246.7 / 277.8 / 363.1, 2048 999.5 / 999.1 / 1010.7: the bigger
  // tiles never win, even at 128 rows per expert), or forced (moe.grouped_bm)
  const int64_t slots = t * kk;
  const bool fr = t >= st->frMinT && t < st->frMaxT && kdim % 64 == 0 && fdim % 64 == 0;  // few-row MMA tiles (map BM 16)
  const bool big = !fr && st->bigMinT > 0 && t >= st->bigMinT;  // moe.grouped_big: 64-row tiles + 16-row rest
  const int bm = fr || big ? 16 : st->bm ? st->bm : 16;
  const int bi = bm == 16 ? 0 : bm == 32 ? 1 : 2;
  const int64_t maxTiles = (slots + bm - 1) / bm + std::min<int64_t>(experts, slots);
  const int64_t bcap = big ? slots / 64 : 0;  // big tiles first (tiles[0 .. bcap)), the bm-row tiles at tiles[bcap ..)
  const uint64_t tilesB = 16, rankB = tilesB + uint64_t(bcap + maxTiles) * 16, permB = rankB + uint64_t(slots) * 4;
  const uint64_t listB = permB + uint64_t(slots) * 4;  // the single-row experts' sorted rows
  const int64_t single = fr ? 0 : st->singleMax;
  const uint64_t sgrid = uint64_t(std::min<int64_t>(16, std::min<int64_t>(slots, experts * single)));
  if (listB + uint64_t(slots) * 4 > uint64_t(t) * uint64_t(a.ints[21]) * 4) {
    ctx.error = "moe_experts_q40_f16_gpu: map scratch too small";
    return;
  }
  const uint32_t pm[6] = {u32(slots), u32(experts), u32(bm), big ? 64u : 0u, u32(bcap), u32(single)};
  g.beginDispatch();
  bindArg(g, 0, a, 5);
  bindAt(g, 1, a, 10, rankB);
  bindAt(g, 2, a, 10, permB);
  bindAt(g, 3, a, 10, tilesB);
  bindAt(g, 4, a, 10, 0);
  g.bindParams(5, pm, sizeof pm);
  bindAt(g, 6, a, 10, listB);
  g.dispatchThreadgroups(st->map, 1, 1, 1, 1024, 1, 1);
  const uint32_t ps[5] = {u32(kdim), u32(fdim), u32(n), u32(kk), u32(sgrid)};
  auto singles = [&](bool gu) {  // beside the tile kernels: disjoint rows of e / y, no barrier
    g.setNextBarrier(false);
    g.beginDispatch();
    bindArg(g, 0, a, gu ? 0 : 8);
    bindArg(g, 1, a, gu ? 1 : 3);
    bindArg(g, 2, a, gu ? 2 : 4);
    bindArg(g, 3, a, 5);
    bindAt(g, 4, a, 10, permB);
    bindAt(g, 5, a, 10, listB);
    bindAt(g, 6, a, 10, 0);
    bindArg(g, 7, a, gu ? 8 : 9);
    g.bindParams(8, ps, sizeof ps);
    g.dispatchThreadgroups(gu ? st->sgu : st->sdn, uint64_t(((gu ? fdim : n) + 7) / 8), sgrid, 1, 128, 1, 1);
  };
  const int32_t pgu[3] = {int32_t(kdim), int32_t(fdim), int32_t(kk)};
  g.beginDispatch();
  bindArg(g, 0, a, 0);
  bindArg(g, 1, a, 1);
  bindArg(g, 2, a, 2);
  bindAt(g, 3, a, 10, permB);
  bindAt(g, 4, a, 10, tilesB + uint64_t(bcap) * 16);
  bindAt(g, 5, a, 10, 0);
  bindArg(g, 6, a, 8);
  if (fr) {
    const int32_t pf[4] = {int32_t(kdim), int32_t(fdim), int32_t(kk), int32_t(st->fr[1])};
    g.bindParams(7, pf, sizeof pf);
    g.dispatchThreadgroups(st->fgu, uint64_t((fdim + 8 * st->fr[0] - 1) / (8 * st->fr[0])), uint64_t(maxTiles), 1,
                           uint64_t(32 * st->fr[1]), 1, 1);
  } else {
    g.bindParams(7, pgu, sizeof pgu);
    g.dispatchThreadgroups(st->ggu[bi], uint64_t(fdim / 32), uint64_t(maxTiles), 1, 128, 1, 1);
    if (big && bcap > 0) {  // the 64-row tiles: disjoint output rows, no barrier against the 16-row tiles
      g.setNextBarrier(false);
      g.beginDispatch();
      bindArg(g, 0, a, 0);
      bindArg(g, 1, a, 1);
      bindArg(g, 2, a, 2);
      bindAt(g, 3, a, 10, permB);
      bindAt(g, 4, a, 10, tilesB);
      bindAt(g, 5, a, 10, 4);  // ntiles[1]
      bindArg(g, 6, a, 8);
      g.bindParams(7, pgu, sizeof pgu);
      g.dispatchThreadgroups(st->gguBig, uint64_t(fdim / 32), uint64_t(bcap), 1, 128, 1, 1);
    }
    if (single > 0) singles(true);
  }
  const int32_t pdn[3] = {int32_t(fdim), int32_t(n), int32_t(kk)};
  g.beginDispatch();
  bindArg(g, 0, a, 8);
  bindArg(g, 1, a, 3);
  bindArg(g, 2, a, 4);
  bindAt(g, 3, a, 10, permB);
  bindAt(g, 4, a, 10, tilesB + uint64_t(bcap) * 16);
  bindAt(g, 5, a, 10, 0);
  bindArg(g, 6, a, 9);
  if (fr) {
    const int32_t pf[4] = {int32_t(fdim), int32_t(n), int32_t(kk), int32_t(st->fr[3])};
    g.bindParams(7, pf, sizeof pf);
    g.dispatchThreadgroups(st->fdn, uint64_t((n + 8 * st->fr[2] - 1) / (8 * st->fr[2])), uint64_t(maxTiles), 1,
                           uint64_t(32 * st->fr[3]), 1, 1);
  } else {
    g.bindParams(7, pdn, sizeof pdn);
    g.dispatchThreadgroups(st->gdn[bi], uint64_t(n / 64), uint64_t(maxTiles), 1, 128, 1, 1);
    if (big && bcap > 0) {
      g.setNextBarrier(false);
      g.beginDispatch();
      bindArg(g, 0, a, 8);
      bindArg(g, 1, a, 3);
      bindArg(g, 2, a, 4);
      bindAt(g, 3, a, 10, permB);
      bindAt(g, 4, a, 10, tilesB);
      bindAt(g, 5, a, 10, 4);
      bindArg(g, 6, a, 9);
      g.bindParams(7, pdn, sizeof pdn);
      g.dispatchThreadgroups(st->gdnBig, uint64_t(n / 64), uint64_t(bcap), 1, 128, 1, 1);
    }
    if (single > 0) singles(false);
  }
  const uint32_t pw[2] = {u32(n), u32(kk)};
  g.beginDispatch();
  bindArg(g, 0, a, 9);
  bindArg(g, 1, a, 6);
  bindArg(g, 2, a, 7);
  g.bindParams(3, pw, sizeof pw);
  g.dispatch(st->wsum, uint64_t(n), uint64_t(t), 1, 256, 1, 1);
}

// moe_dense_gateup_geglu_q40: ptrs xd, xe, gu_q, gu_s, ids, d_q, d_s, m (out dense f16[T, Fd]), e (out f16[T k, F]).
// ints xd(T, K) 0-1, xe(T, K) 2-3, gu_q(E 2F, K / 2) 4-5, gu_s 6-7, ids(T, k) 8-9, d_q(2 Fd, K / 2) 10-11, d_s 12-13,
// m(T, Fd) 14-15, e(T k, F) 16-17, experts 18. Kernel lk_moe_dense_gateup_geglu_{1,2} (moe.gu_nr; 4 -> 2).
Status prepareDenseGu(PrepareCtx& pc, const Op&, void** state) {
  int nr = std::atoi(kernelSetting(pc, "moe.gu_nr", "2").c_str());
  if (nr != 1 && nr != 2 && nr != 4) return Status::error("moe.gu_nr: expected 1, 2 or 4");
  nr = std::min(nr, 2);
  MTL::ComputePipelineState* pso = pc.gpu->pipeline("lk_moe_dense_gateup_geglu_" + std::to_string(nr) + moeHx(pc));
  if (!pso) return Status::error("missing GPU kernel function lk_moe_dense_gateup_geglu_" + std::to_string(nr));
  *state = new GateUpState{pso, nr};
  return Status::ok();
}

void runMoeDenseGu(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], kdim = a.ints[1], ent = a.ints[4], kk = a.ints[9], fd = a.ints[15], f = a.ints[17];
  const int64_t experts = a.ints[18];
  if (kdim % 32 != 0 || experts < 1 || ent != experts * 2 * f || a.ints[10] != 2 * fd) {
    ctx.error = "moe_dense_gateup_geglu_q40_f16_gpu: K must be 32 * blocks, expert rows E 2F, dense rows 2 Fd";
    return;
  }
  if (t == 0) return;
  const auto* st = static_cast<const GateUpState*>(a.state);
  GpuContext& g = *ctx.gpu;
  const int64_t per = 4 * st->nr, et = (f + per - 1) / per, dt = (fd + per - 1) / per;
  const uint32_t p[8] = {u32(kdim), u32(f), u32(fd), u32(experts), u32(kk), u32(et), u32(dt), u32(t * kk)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 9; ++i) bindArg(g, i, a, i);
  g.bindParams(9, p, sizeof p);
  g.dispatchThreadgroups(st->pso, uint64_t(t * kk * et + t * dt), 1, 1, 128, 1, 1);
}

// moe_dense_down_combine_q40: ptrs e, dn_q, dn_s, ids, wts, m, d_q, d_s, oe (f16[T, N]), od (f16[T, N]). ints e(T k, F)
// 0-1, dn_q(E N, F / 2) 2-3, dn_s 4-5, ids(T, k) 6-7, wts 8-9, m(T, Fd) 10-11, d_q(N, Fd / 2) 12-13, d_s 14-15,
// oe(T, N) 16-17, od 18-19, experts 20. Kernel lk_moe_dense_down_combine_{1,2} (moe.dn_nr; 4 -> 2).
Status prepareDenseDn(PrepareCtx& pc, const Op&, void** state) {
  int nr = std::atoi(kernelSetting(pc, "moe.dense_dn_nr", kernelSetting(pc, "moe.dn_nr", "2")).c_str());
  if (nr < 1 || nr > 4) return Status::error("moe.dense_dn_nr / moe.dn_nr: expected 1, 2, 3 or 4");
  if (nr == 4) nr = 2;
  MTL::ComputePipelineState* pso = pc.gpu->pipeline("lk_moe_dense_down_combine_" + std::to_string(nr) + moeHx(pc));
  if (!pso) return Status::error("missing GPU kernel function lk_moe_dense_down_combine_" + std::to_string(nr));
  *state = new GateUpState{pso, nr};
  return Status::ok();
}

void runMoeDenseDn(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t fdim = a.ints[1], ent = a.ints[2], t = a.ints[6], kk = a.ints[7], fd = a.ints[11], n = a.ints[17];
  const int64_t experts = a.ints[20];
  if (fdim % 32 != 0 || fd % 32 != 0 || experts < 1 || ent != experts * n || a.ints[12] != n) {
    ctx.error = "moe_dense_down_combine_q40_f16_gpu: F, Fd multiples of 32, expert rows E N, dense rows N";
    return;
  }
  if (t == 0) return;
  const auto* st = static_cast<const GateUpState*>(a.state);
  GpuContext& g = *ctx.gpu;
  const uint32_t p[5] = {u32(fdim), u32(fd), u32(n), u32(experts), u32(kk)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 10; ++i) bindArg(g, i, a, i);
  g.bindParams(10, p, sizeof p);
  const int64_t per = 4 * st->nr;
  g.dispatchThreadgroups(st->pso, uint64_t((n + per - 1) / per), uint64_t(t), 1, 128, 1, 1);
}

// moe_postnorm_add_rms2_g4: ptrs x, g, res, g1, g2, h, y1, y2. ints x(R, C) 0-1, g 2, res(R, C) 3-4, g1 5, g2 6,
// h(R, C) 7-8, y1 9-10, y2 11-12; floats eps.
void runMoePost2(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t rows = a.ints[0], cols = a.ints[1];
  bool ok = cols % 4 == 0 && cols <= 8192;
  for (int i = 0; i < 8; ++i) ok = ok && a.bufs[i].offset % 8 == 0;
  if (!ok) {
    ctx.error = "moe_postnorm_add_rms2_g4_f16_gpu: needs C % 4 == 0, C <= 8192, 8-byte aligned operands";
    return;
  }
  if (rows == 0) return;
  GpuContext& g = *ctx.gpu;
  const struct {
    uint32_t cols;
    float eps;
  } p{u32(cols), static_cast<float>(a.floats[0])};
  const uint32_t threads = std::min<uint32_t>(1024, std::max<uint32_t>(32, (u32(cols) / 4 + 31) / 32 * 32));
  g.beginDispatch();
  for (uint32_t i = 0; i < 8; ++i) bindArg(g, i, a, i);
  g.bindParams(8, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), uint64_t(rows), 1, 1, threads, 1, 1);
}

constexpr char kMoeRouter[] = "lk_moe_router";
constexpr char kMoeGemmQ40[] = "lk_moe_gemm_q40";
constexpr char kMoeWsum[] = "lk_moe_wsum";
constexpr char kMoePost2[] = "lk_moe_postnorm_add_rms2";

}  // namespace

// moe.post_hoist (G26X.8, 2026-12-20): "1" (default) = one-row calls (decode) on the twin with every operand loaded
// before the first barrier and the two post-norm sums in one reduction (bit-identical; ffn 1 151.9 -> 149.8 /
// 152.1 -> 151.2 us in both arm orders); many-row calls keep the plain kernel (the hoisted loads add registers).
Status preparePost3(PrepareCtx& pc, const Op&, void** state) {
  auto* st = new Post3State{pc.gpu->pipeline("lk_moe_postnorm3_add_rms"), nullptr};
  if (kernelSetting(pc, "moe.post_hoist", "1") != "0") st->hoist = pc.gpu->pipeline("lk_moe_postnorm3_add_rms_h");
  if (!st->plain || (kernelSetting(pc, "moe.post_hoist", "1") != "0" && !st->hoist)) {
    delete st;
    return Status::error("missing GPU kernel function lk_moe_postnorm3_add_rms(_h)");
  }
  *state = st;
  return Status::ok();
}
void destroyPost3(void* s) { delete static_cast<Post3State*>(s); }

void registerGpuGemma4MoeKernels() {
  registerKernel({"moe_router_g4_f32_gpu", Device::Gpu, preparePso<kMoeRouter>, runMoeRouter, destroyPso});
  registerKernel({"moe_router_opt_g4_f32_gpu", Device::Gpu, prepareRouterOpt, runMoeRouterOpt, destroyRouterOpt});
  registerKernel({"moe_gemm_q40_f16_gpu", Device::Gpu, preparePso<kMoeGemmQ40>, runMoeGemmQ40, destroyPso});
  registerKernel({"moe_gateup_geglu_q40_f16_gpu", Device::Gpu, prepareGateUp, runMoeGateUp, destroyGateUp});
  registerKernel({"moe_down_combine_q40_f16_gpu", Device::Gpu, prepareDown, runMoeDown, destroyGateUp});
  registerKernel({"moe_postnorm3_add_rms_g4_f16_gpu", Device::Gpu, preparePost3, runMoePost3, destroyPost3});
  registerKernel({"moe_experts_q40_f16_gpu", Device::Gpu, prepareExperts, runMoeExperts, destroyExperts});
  registerKernel({"moe_dense_gateup_geglu_q40_f16_gpu", Device::Gpu, prepareDenseGu, runMoeDenseGu, destroyGateUp});
  registerKernel({"moe_dense_down_combine_q40_f16_gpu", Device::Gpu, prepareDenseDn, runMoeDenseDn, destroyGateUp});
  registerKernel({"moe_postnorm_add_rms2_g4_f16_gpu", Device::Gpu, preparePso<kMoePost2>, runMoePost2, destroyPso});
  registerKernel({"moe_wsum_f16_gpu", Device::Gpu, preparePso<kMoeWsum>, runMoeWsum, destroyPso});
}

}  // namespace lk::rt
