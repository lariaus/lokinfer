#include <algorithm>
// Mistral 5 Nano (NemoChonk MXFP4 GGUF) basic GPU kernels: dispatch of kernels/gpu/mn5_basic.metal (the MN5 port,
// docs/impl-notes/mn5-port-plan.md MN5.8). Python ops: python/lokinfer/ops/f16_gpu.py ("Mistral 5 Nano" section).
// KernelArgs.ints: the operands' dims in order (inputs, outputs, scratch), then the int attributes in name order;
// floats: the float attributes in name order.
#include <Metal/Metal.hpp>

#include <cstdint>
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
int64_t readI64(const KernelArgs& a, uint32_t i) { return static_cast<const int64_t*>(a.ptrs[i])[0]; }

constexpr int64_t kD = 3072;

// hc_read: s(3, T, D) 0-2, r 3, w 4, y 5-6; floats eps
void runHcRead(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[1];
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  struct {
    uint32_t t;
    float eps;
  } p{u32(t), static_cast<float>(a.floats[0])};
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bindParams(4, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), u32(t), 1, 1, 256, 1, 1);
}

// hc_write: s(3, T, D) 0-2, a 3, w 4, u 5-6, out 7-9 (out may alias s)
void runHcWrite(ExecCtx& ctx, const KernelArgs& a) {
  const uint32_t n = u32(a.ints[1] * kD);
  if (n == 0) return;
  GpuContext& g = *ctx.gpu;
  g.beginDispatch();
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  g.bindParams(5, &n, sizeof n);
  g.dispatch(psoOf(a), n, 1, 1, 256, 1, 1);
}

// hc_init: x(T, D) 0-1, s 2-4
void runHcInit(ExecCtx& ctx, const KernelArgs& a) {
  const uint32_t n = u32(a.ints[0] * kD);
  if (n == 0) return;
  GpuContext& g = *ctx.gpu;
  g.beginDispatch();
  for (uint32_t i = 0; i < 2; ++i) bindArg(g, i, a, i);
  g.bindParams(2, &n, sizeof n);
  g.dispatch(psoOf(a), n, 1, 1, 256, 1, 1);
}

struct Pso2State {
  MTL::ComputePipelineState* few;   // T <= kFewT (gdp_rec: the prepass)
  MTL::ComputePipelineState* many;
};
// gdp_rec: ptrs y, b, a, ssm_a, dt, st, pos, out, c (scratch f32[T, 384]). ints y(T, W) 0-1, b 2-3, a 4-5, ssm_a 6, dt 7, st 8-9, pos 10, out
void runGdpRec(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0];
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const auto* st = static_cast<const Pso2State*>(a.state);
  // b (arg 1) and a (arg 2) the same buffer + offset: one packed projection, f16[T, 96] [beta 72 | alpha 24] or
  // f16[T, 18560] [qkv 16896 | beta 72 | alpha 24 | zero 32 | gate 1536]. ints y(T, W) 0-1, b(T, BW) 2-3.
  const bool packed = a.bufs[1].mtlBuffer == a.bufs[2].mtlBuffer && a.bufs[1].offset == a.bufs[2].offset;
  const uint32_t bw = u32(a.ints[3]), boff = packed && bw == 18560 ? 16896u : 0u;
  const uint32_t pp[5] = {u32(t), packed ? bw : 72u, packed ? bw : 24u, packed ? boff + 72u : 0u, boff};
  g.beginDispatch();  // prep: per (t, h) scalars into the scratch c (arg 8)
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  bindArg(g, 5, a, 8);
  g.bindParams(6, pp, sizeof pp);
  g.dispatchThreadgroups(st->few, u32((t * 24 + 7) / 8), 1, 1, 256, 1, 1);
  const uint32_t p[2] = {u32(t), readI64(a, 6) == 0 ? 1u : 0u};
  g.beginDispatch();
  bindArg(g, 0, a, 0);
  bindArg(g, 1, a, 8);
  bindArg(g, 2, a, 5);
  bindArg(g, 3, a, 7);
  g.bindParams(4, p, sizeof p);
  g.dispatchThreadgroups(st->many, 64 / 4, 24, 1, 128, 1, 1);
  g.addWork(3.0 * 4.0 * 64 * 128 * 24 * double(t));
}

// gated_norm64: o(R, C) 0-1, z(R, LDZ) 2-3, w 4, y 5-6; floats eps. LDZ >= C: z = the last C columns of a packed row.
void runGatedNorm64(ExecCtx& ctx, const KernelArgs& a) {
  const uint32_t groups = u32(a.ints[0] * a.ints[1] / 64);
  if (groups == 0) return;
  GpuContext& g = *ctx.gpu;
  struct {
    uint32_t groups, width;
    float eps;
    uint32_t ldz, zoff;
  } p{groups, u32(a.ints[1]), static_cast<float>(a.floats[0]), u32(a.ints[3]), u32(a.ints[3] - a.ints[1])};
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bindParams(4, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), (groups + 15) / 16, 1, 1, 256, 1, 1);  // 16 lanes per group
}

// relu2c: x(R, C) 0-1, y 2-3
void runRelu2c(ExecCtx& ctx, const KernelArgs& a) {
  const uint32_t n = u32(a.ints[0] * a.ints[1]);
  if (n == 0) return;
  GpuContext& g = *ctx.gpu;
  g.beginDispatch();
  for (uint32_t i = 0; i < 2; ++i) bindArg(g, i, a, i);
  g.bindParams(2, &n, sizeof n);
  g.dispatch(psoOf(a), n, 1, 1, 256, 1, 1);
}

// rmsnorm_f32in: x(R, C) 0-1, w 2, y 3-4; floats eps
void runRmsF32(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t r = a.ints[0];
  if (r == 0) return;
  GpuContext& g = *ctx.gpu;
  struct {
    uint32_t c;
    float eps;
  } p{u32(a.ints[1]), static_cast<float>(a.floats[0])};
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  g.bindParams(3, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), u32(r), 1, 1, 256, 1, 1);
}

// layernorm: x(R, C) 0-1, w 2, b 3, y 4-5; floats eps
void runLayerNorm(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t r = a.ints[0];
  if (r == 0) return;
  GpuContext& g = *ctx.gpu;
  struct {
    uint32_t c;
    float eps;
  } p{u32(a.ints[1]), static_cast<float>(a.floats[0])};
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bindParams(4, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), u32(r), 1, 1, 256, 1, 1);
}

// router: x(T, D) 0-1, w 2-3, bias 4, ids 5-6, wts 7-8; floats scale
void runRouter(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0];
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const float scale = static_cast<float>(a.floats[0]);
  g.beginDispatch();
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  g.bindParams(5, &scale, sizeof scale);
  g.dispatchThreadgroups(psoOf(a), u32(t), 1, 1, 512, 1, 1);
}

// moe_up: z(T, 768) 0-1, pool 2-3, slots 4-5, h 6-7
void runMoeUp(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0];
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.dispatchThreadgroups(psoOf(a), 4096 / 8, u32(t * 10), 1, 256, 1, 1);
}

// moe_down: h(T, 40960) 0-1, pool 2-3, slots 4-5, wts 6-7, y 8-9
void runMoeDown(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0];
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  g.beginDispatch();
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  g.dispatchThreadgroups(psoOf(a), 768 / 8, u32(t), 1, 256, 1, 1);
}

// rows_write: x(T, W) 0-1, cache(P, W) 2-3, pos 4 (cache in place)
void runRowsWrite(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], w = a.ints[1], cap = a.ints[2];
  if (t == 0) return;
  const int64_t pos = readI64(a, 2);
  if (pos < 0 || pos + t > cap) {
    ctx.error = "mn5_rows_write_f16_gpu: pos + T exceeds the cache";
    return;
  }
  GpuContext& g = *ctx.gpu;
  const uint32_t p[3] = {u32(t * w), u32(w), u32(pos)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 2; ++i) bindArg(g, i, a, i);
  g.bindParams(2, p, sizeof p);
  g.dispatch(psoOf(a), u32(t * w), 1, 1, 256, 1, 1);
}

// kvi_write: kvi(T, LD) 0-1 (its last 640 columns: LD 640, or 4736 = packed [q | k | v | ik]), w 2, b 3, kc(P, 256)
// 4-5, vc 6-7, ikc(P, 128) 8-9; pos = ptr 6; floats eps
void runKviWrite(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], cap = a.ints[4];
  if (t == 0) return;
  const int64_t pos = readI64(a, 6);
  if (pos < 0 || pos + t > cap) {
    ctx.error = "mn5_kvi_write_f16_gpu: pos + T exceeds the cache";
    return;
  }
  GpuContext& g = *ctx.gpu;
  struct {
    uint32_t pos;
    float eps;
    uint32_t ld, off;
  } p{u32(pos), static_cast<float>(a.floats[0]), u32(a.ints[1]), u32(a.ints[1] - 640)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 6; ++i) bindArg(g, i, a, i);
  g.bindParams(6, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), u32(t), 1, 1, 128, 1, 1);
}

// indexer_topk: ptrs qi, w, kc, pos, sel, scratch. ints qi(T, 512) 0-1, w 2-3, kc(P, 128) 4-5, pos 6, sel 7-8,
// scratch 9-10, topk 11; floats wscale
void runIndexerTopk(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], cap = a.ints[4];
  if (t == 0) return;
  const int64_t pos = readI64(a, 3);
  if (pos < 0 || pos + t > cap) {
    ctx.error = "mn5_indexer_topk_f16_gpu: pos + T exceeds the cache";
    return;
  }
  GpuContext& g = *ctx.gpu;
  struct {
    uint32_t pos, cap, topk;
    float wscale;
  } p{u32(pos), u32(cap), u32(a.ints[11]), static_cast<float>(a.floats[0])};
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  bindArg(g, 3, a, 4);
  bindArg(g, 4, a, 5);
  g.bindParams(5, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), u32(t), 1, 1, 1024, 1, 1);
}

// indexer_topk opt: MMA scores (8 rows x 64 keys per threadgroup) into the f32 scratch, then a radix select per row;
// the basic kernel when the cache is not a multiple of 8 rows. Same arguments as runIndexerTopk.
struct IdxOptState {
  MTL::ComputePipelineState *scores, *select, *basic, *scoresDec;
};
Status prepareIdxOpt(PrepareCtx& pc, const Op&, void** state) {
  auto* st = new IdxOptState{pc.gpu->pipeline("lk_mn5_idx_scores"), pc.gpu->pipeline("lk_mn5_idx_select"),
                             pc.gpu->pipeline("lk_mn5_indexer_topk"), pc.gpu->pipeline("lk_mn5_idx_scores_dec")};
  if (!st->scores || !st->select || !st->basic || !st->scoresDec) {
    delete st;
    return Status::error("missing GPU kernel function for mn5_indexer_topk_opt_f16_gpu");
  }
  *state = st;
  return Status::ok();
}
void destroyIdxOpt(void* state) { delete static_cast<IdxOptState*>(state); }
void runIdxOpt(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], cap = a.ints[4];
  if (t == 0) return;
  const int64_t pos = readI64(a, 3);
  if (pos < 0 || pos + t > cap) {
    ctx.error = "mn5_indexer_topk_opt_f16_gpu: pos + T exceeds the cache";
    return;
  }
  const auto* st = static_cast<const IdxOptState*>(a.state);
  GpuContext& g = *ctx.gpu;
  struct {
    uint32_t pos, cap, topk;
    float wscale;
  } p{u32(pos), u32(cap), u32(a.ints[11]), static_cast<float>(a.floats[0])};
  if (cap % 8 != 0) {
    g.beginDispatch();
    for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
    bindArg(g, 3, a, 4);
    bindArg(g, 4, a, 5);
    g.bindParams(5, &p, sizeof p);
    g.dispatchThreadgroups(st->basic, u32(t), 1, 1, 1024, 1, 1);
    return;
  }
  if (pos + t > p.topk) {  // rows with <= topk keys take them all (the select kernel fills those)
    const uint32_t nk[2] = {u32(t), u32(std::min<int64_t>(cap, (pos + t + 7) / 8 * 8))};
    g.beginDispatch();
    for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
    bindArg(g, 3, a, 5);
    g.bindParams(4, &p, sizeof p);
    g.bindParams(5, nk, sizeof nk);
    if (t <= 4)
      g.dispatchThreadgroups(st->scoresDec, (nk[1] + 31) / 32, 1, 1, 256, 1, 1);
    else
      g.dispatchThreadgroups(st->scores, (nk[1] + 63) / 64, u32((t + 7) / 8), 1, 256, 1, 1);
  }
  g.beginDispatch();
  bindArg(g, 0, a, 5);
  bindArg(g, 1, a, 4);
  g.bindParams(2, &p, sizeof p);
  g.dispatchThreadgroups(st->select, u32(t), 1, 1, 1024, 1, 1);
}

// dsa_attn: q(T, 4096) 0-1, kc 2-3, vc 4-5, sel(T, K) 6-7, o 8-9
void runDsaAttn(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0];
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t topk = u32(a.ints[7]);
  g.beginDispatch();
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  g.bindParams(5, &topk, sizeof topk);
  g.dispatchThreadgroups(psoOf(a), 16, u32(t), 1, 32, 1, 1);
}

// gemm_f32w: x(T, K) 0-1, w(N, K) 2-3, y 4-5
void runGemmF32w(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], k = a.ints[1], n = a.ints[2];
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t p[3] = {u32(t), u32(n), u32(k)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  g.bindParams(3, p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), u32((t * n + 7) / 8), 1, 1, 256, 1, 1);
}

// ---- optimized kernels (kernels/gpu/mn5_opt.metal) -----------------------------------------------------------------
// hc_read2: s(3, T, D) 0-2, r 3, w 4, y16 5-6, y32 7-8; floats eps
void runHcRead2(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[1];
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  struct {
    uint32_t t;
    float eps;
  } p{u32(t), static_cast<float>(a.floats[0])};
  g.beginDispatch();
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  g.bindParams(5, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), u32(t), 1, 1, 256, 1, 1);
}

template <const char* Few, const char* Many>
Status preparePso2(PrepareCtx& pc, const Op&, void** state) {
  MTL::ComputePipelineState* a = pc.gpu->pipeline(Few);
  MTL::ComputePipelineState* b = pc.gpu->pipeline(Many);
  if (!a || !b) return Status::error(std::string("missing GPU kernel function ") + (a ? Many : Few));
  *state = new Pso2State{a, b};
  return Status::ok();
}
void destroyPso2(void* s) { delete static_cast<Pso2State*>(s); }

// router logits split K: slices used for T rows with a logits buffer of `cap` slices (columns 512 * cap). The 32 x 32
// MMA grid has 16 x ceil(T / 32) threadgroups; split until ~1024 (raced 12-20, see mn5_opt.metal).
uint32_t routerSlices(int64_t t, int64_t cap) {
  if (t <= 8) return 1;
  int64_t s = 1024 / (16 * ((t + 31) / 32));
  s = std::max<int64_t>(1, std::min<int64_t>({s, cap, 4}));
  if (s == 3) s = 2;  // D / s must stay a multiple of the K step (3072 / 3 = 1024 is, but keep powers of two)
  return u32(s);
}

// router_logits: x f32(T, 3072) 0-1, W f32(512, 3072) 2-3, l f32(T, 512 S) 4-5 (S = slice capacity). T <= 8: GEMV
// (64 threadgroups of 8 rows, slice 0); else 32 x 32 MMA tiles (half in threadgroup memory, f32 accumulate), K split into routerSlices slices (grid z).
void runRouterLogits(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0];
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const auto* st = static_cast<const Pso2State*>(a.state);
  const uint32_t s = routerSlices(t, a.ints[5] / 512);
  const struct {
    uint32_t t, s, ld;
  } p{u32(t), s, u32(a.ints[5])};
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  g.bindParams(3, &p, sizeof p);
  if (t <= 8) {
    g.dispatchThreadgroups(st->few, 512 / 8, 1, 1, 256, 1, 1);
  } else {
    g.dispatchThreadgroups(st->many, 512 / 32, u32((t + 31) / 32), s, 256, 1, 1);
  }
}

// router_topk: l f32(T, 512 S) 0-1 (the logits' K slices summed), bias 2, ids (T, 10) 3-4, wts (T, 10) 5-6; floats
// scale. 4 tokens per threadgroup.
void runRouterTopk(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0];
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  struct {
    uint32_t t;
    float scale;
    uint32_t s, ld;
  } p{u32(t), static_cast<float>(a.floats[0]), routerSlices(t, a.ints[1] / 512), u32(a.ints[1])};
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bindParams(4, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), u32((t + 3) / 4), 1, 1, 128, 1, 1);
}

// moe_up_opt / moe_down_opt: the basic operands; T <= 8: the decode kernels (mn5_opt.metal), else the basic ones
void runMoeUpOpt(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0];
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const auto* st = static_cast<const Pso2State*>(a.state);
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  if (t <= 8)
    g.dispatchThreadgroups(st->few, 4096 / 16, u32(t * 10), 1, 256, 1, 1);
  else
    g.dispatchThreadgroups(st->many, 4096 / 8, u32(t * 10), 1, 256, 1, 1);
}
void runMoeDownOpt(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0];
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const auto* st = static_cast<const Pso2State*>(a.state);
  g.beginDispatch();
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  g.dispatchThreadgroups(t <= 8 ? st->few : st->many, 768 / 8, u32(t), 1, 256, 1, 1);
}
constexpr char kUpDec[] = "lk_mn5_moe_up_dec";
constexpr char kDownDec[] = "lk_mn5_moe_down_dec";
constexpr char kUpBasic[] = "lk_mn5_moe_up";
constexpr char kDownBasic[] = "lk_mn5_moe_down";

// experts_opt: z(T, 768) 0-1, pool 2-3, ids (T, 10) 4-5, slots (T, 10) 6-7, wts 8-9, y (T, 768) 10-11; scratch
// hs (T 10, 4096) 12-13, ys (T 10, 768) 14-15, map (T 10 + 2048, 4) 16-17. bufs: z 0, pool 1, ids 2, slots 3, wts 4,
// y 5, hs 6, ys 7, map 8. T <= 32: the decode kernels (hs = h in (t, k) order); else map + grouped up / down + combine.
struct ExpertsOptState {
  MTL::ComputePipelineState *upDec, *downDec, *map, *gup, *gdown, *combine, *gup32, *gdown32, *downPart;
  bool partial;  // LOKINFER_MN5_DEC_PARTIAL (A/B): decode down as per-expert partials + the k-ordered combine
};
Status prepareExpertsOpt(PrepareCtx& pc, const Op&, void** state) {
  auto* st = new ExpertsOptState{pc.gpu->pipeline("lk_mn5_moe_up_dec"), pc.gpu->pipeline("lk_mn5_moe_down_dec"),
                                 pc.gpu->pipeline("lk_mn5_moe_map"), pc.gpu->pipeline("lk_mn5_moe_grouped_up_16_64_2_4_64"),
                                 pc.gpu->pipeline("lk_mn5_moe_grouped_down_16_64_2_4_64"), pc.gpu->pipeline("lk_mn5_moe_combine"), pc.gpu->pipeline("lk_mn5_moe_grouped_up_32_64_4_2_64_pf"),
                                 pc.gpu->pipeline("lk_mn5_moe_grouped_down_32_64_4_2_64_pf"),
                                 pc.gpu->pipeline("lk_mn5_moe_down_part_dec"), false};
  const char* dp = std::getenv("LOKINFER_MN5_DEC_PARTIAL");
  st->partial = dp && std::atoi(dp) != 0;
  if (!st->downPart || !st->gup32 || !st->gdown32 || !st->upDec || !st->downDec || !st->map || !st->gup || !st->gdown || !st->combine) {
    delete st;
    return Status::error("missing GPU kernel function for mn5_moe_experts_opt_f16_gpu");
  }
  *state = st;
  return Status::ok();
}
void destroyExpertsOpt(void* s) { delete static_cast<ExpertsOptState*>(s); }
void bindAt(GpuContext& g, uint32_t slot, const KernelArgs& a, uint32_t i, uint64_t bytes) {
  g.bind(slot, static_cast<MTL::Buffer*>(a.bufs[i].mtlBuffer), a.bufs[i].offset + bytes);
}
// dsa attention: q 0, kc 1, vc 2, sel 3, o 4, part 5 (scratch f32[8 * 64 * 16 * 258]); ints: q [T, 4096] 0-1, kc 2-3,
// vc 4-5, sel [T, K] 6-7
struct DsaOptState {
  MTL::ComputePipelineState *combine, *dec, *mma;
};
Status prepareDsaOpt(PrepareCtx& pc, const Op&, void** state) {
  auto* st = new DsaOptState{pc.gpu->pipeline("lk_mn5_dsa_combine"), pc.gpu->pipeline("lk_mn5_dsa_attn_dec"),
                             pc.gpu->pipeline("lk_mn5_dsa_attn_mma_32_16")};
  if (!st->combine || !st->dec || !st->mma) {
    delete st;
    return Status::error("missing GPU kernel function for mn5_dsa_attn_opt_f16_gpu");
  }
  *state = st;
  return Status::ok();
}
void destroyDsaOpt(void* state) { delete static_cast<DsaOptState*>(state); }
void runDsaOpt(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0];
  if (t == 0) return;
  const auto* st = static_cast<const DsaOptState*>(a.state);
  GpuContext& g = *ctx.gpu;
  const uint32_t topk = u32(a.ints[7]);
  if (t <= 8) {  // decode form: one threadgroup per (32-key block, row), partials + combine
    const uint32_t nb = (topk + 31) / 32;
    const uint32_t prm[3] = {topk, nb, u32(a.ints[1])};  // ldq: q(T, LDQ) ints 0-1
    g.beginDispatch();
    for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
    bindArg(g, 4, a, 5);
    g.bindParams(5, prm, sizeof prm);
    g.dispatchThreadgroups(st->dec, nb, u32(t), 1, 512, 1, 1);
    g.beginDispatch();
    bindArg(g, 0, a, 5);
    bindArg(g, 1, a, 4);
    g.bindParams(2, prm, sizeof prm);
    g.dispatchThreadgroups(st->combine, 16, u32(t), 1, 512, 1, 1);
    return;
  }
  // prefill rows: one threadgroup per token on MMA, 32-key blocks of the selection gathered once for the 16 heads
  const uint32_t prm[3] = {topk, 1, u32(a.ints[1])};
  g.beginDispatch();
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  g.bindParams(5, prm, sizeof prm);
  g.dispatchThreadgroups(st->mma, u32(t), 1, 1, 512, 1, 1);
}

void runExpertsOpt(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0];
  if (t == 0) return;
  const auto* st = static_cast<const ExpertsOptState*>(a.state);
  GpuContext& g = *ctx.gpu;
  // decode kernels up to 32 rows (12-20, vs MLX gather_qmm mxfp4 at T 16 / 24 / 32: grouped 1.40 / 1.26 / 1.14, decode
  // 0.91 / 0.91 / 0.91; at 48 the grouped kernel wins: ~1 routed row per expert below 32 tokens)
  if (t <= 32) {
    g.beginDispatch();
    bindArg(g, 0, a, 0);
    bindArg(g, 1, a, 1);
    bindArg(g, 2, a, 3);
    bindArg(g, 3, a, 6);
    g.dispatchThreadgroups(st->upDec, 4096 / 16, u32(t * 10), 1, 256, 1, 1);
    if (st->partial) {  // per-expert partials into ys, then wts-weighted sum in k order
      g.beginDispatch();
      bindArg(g, 0, a, 6);
      bindArg(g, 1, a, 1);
      bindArg(g, 2, a, 3);
      bindArg(g, 3, a, 7);
      g.dispatchThreadgroups(st->downPart, 768 / 8, u32(t * 10), 1, 256, 1, 1);
      g.beginDispatch();
      bindArg(g, 0, a, 7);
      bindArg(g, 1, a, 4);
      bindArg(g, 2, a, 5);
      g.dispatchThreadgroups(st->combine, 768 / 256, u32(t), 1, 256, 1, 1);
      return;
    }
    g.beginDispatch();
    bindArg(g, 0, a, 6);
    bindArg(g, 1, a, 1);
    bindArg(g, 2, a, 3);
    bindArg(g, 3, a, 4);
    bindArg(g, 4, a, 5);
    g.dispatchThreadgroups(st->downDec, 768 / 8, u32(t), 1, 256, 1, 1);
    return;
  }
  // tiles of 16 rows (an expert's rows ~T / 51) up to ~800 rows, then 32 (the weights dequantized once for twice the
  // rows): raced 12-20, 16 rows 14.7 / 25.4 ms vs 32 rows 17.6 / 23.2 at T 512 / 1024
  const bool big = t > 768;
  const int32_t bmT = big ? 32 : 16;
  const int64_t rows = t * 10, maxTiles = (rows + bmT - 1) / bmT + 512;
  const uint64_t tilesB = 16, rankB = tilesB + uint64_t(maxTiles) * 16, permB = rankB + uint64_t(rows) * 4;
  if (permB + uint64_t(rows) * 4 > uint64_t(rows + 2048) * 16) {
    ctx.error = "mn5_moe_experts_opt_f16_gpu: map scratch too small";
    return;
  }
  const struct {
    uint32_t n;
    int32_t bm;
  } mp{u32(rows), bmT};
  g.beginDispatch();
  bindArg(g, 0, a, 2);
  bindArg(g, 1, a, 3);
  bindAt(g, 2, a, 8, rankB);
  bindAt(g, 3, a, 8, permB);
  bindAt(g, 4, a, 8, tilesB);
  bindAt(g, 5, a, 8, 0);
  g.bindParams(6, &mp, sizeof mp);
  g.dispatchThreadgroups(st->map, 1, 1, 1, 1024, 1, 1);
  for (int up = 1; up >= 0; --up) {
    MTL::ComputePipelineState* pso = big ? (up ? st->gup32 : st->gdown32) : (up ? st->gup : st->gdown);
    g.beginDispatch();
    bindArg(g, 0, a, up ? 0 : 6);
    bindArg(g, 1, a, 1);
    bindAt(g, 2, a, 8, permB);
    bindAt(g, 3, a, 8, tilesB);
    bindAt(g, 4, a, 8, 0);
    bindArg(g, 5, a, 6);
    bindArg(g, 6, a, 7);
    g.dispatchThreadgroups(pso, (up ? 4096 : 768) / 64, u32(maxTiles), 1, 256, 1, 1);
  }
  g.beginDispatch();
  bindArg(g, 0, a, 7);
  bindArg(g, 1, a, 4);
  bindArg(g, 2, a, 5);
  g.dispatchThreadgroups(st->combine, 768 / 256, u32(t), 1, 256, 1, 1);
}

constexpr char kHcRead2[] = "lk_mn5_hc_read2";
constexpr char kLogitsGemv[] = "lk_mn5_router_logits_gemv";
constexpr char kLogitsMma[] = "lk_mn5_router_logits_mma_32_32_2_4_32_half";
constexpr char kRouterTopk[] = "lk_mn5_router_topk";

constexpr char kGemmF32w[] = "lk_mn5_gemm_f32w";
constexpr char kHcRead[] = "lk_mn5_hc_read";
constexpr char kHcWrite[] = "lk_mn5_hc_write";
constexpr char kHcInit[] = "lk_mn5_hc_init";
constexpr char kGdpPrep[] = "lk_mn5_gdp_prep";  // batched form (mn5_opt.metal): prepass + recurrence, every T
constexpr char kGdpRec[] = "lk_mn5_gdp_rec_b";
constexpr char kGatedNorm64[] = "lk_mn5_gated_norm64_v";  // 12-20: was lk_mn5_gated_norm64 (one simdgroup per group)
constexpr char kRelu2c[] = "lk_mn5_relu2c";
constexpr char kRmsF32[] = "lk_mn5_rmsnorm_f32";
constexpr char kLayerNorm[] = "lk_mn5_layernorm";
constexpr char kRouter[] = "lk_mn5_router";
constexpr char kMoeUp[] = "lk_mn5_moe_up";
constexpr char kMoeDown[] = "lk_mn5_moe_down";
constexpr char kRowsWrite[] = "lk_mn5_rows_write";
constexpr char kKviWrite[] = "lk_mn5_kvi_write";
constexpr char kIndexer[] = "lk_mn5_indexer_topk";
constexpr char kDsaAttn[] = "lk_mn5_dsa_attn";

}  // namespace

void registerGpuMn5Kernels() {
  registerKernel({"mn5_hc_read_f32_gpu", Device::Gpu, preparePso<kHcRead>, runHcRead, destroyPso});
  registerKernel({"mn5_hc_write_f32_gpu", Device::Gpu, preparePso<kHcWrite>, runHcWrite, destroyPso});
  registerKernel({"mn5_hc_init_f32_gpu", Device::Gpu, preparePso<kHcInit>, runHcInit, destroyPso});
  registerKernel({"mn5_gdp_rec_f16_gpu", Device::Gpu, preparePso2<kGdpPrep, kGdpRec>, runGdpRec, destroyPso2});
  registerKernel({"mn5_gated_norm64_f16_gpu", Device::Gpu, preparePso<kGatedNorm64>, runGatedNorm64, destroyPso});
  registerKernel({"mn5_relu2c_f16_gpu", Device::Gpu, preparePso<kRelu2c>, runRelu2c, destroyPso});
  registerKernel({"mn5_rmsnorm_f32in_gpu", Device::Gpu, preparePso<kRmsF32>, runRmsF32, destroyPso});
  registerKernel({"mn5_layernorm_f16_gpu", Device::Gpu, preparePso<kLayerNorm>, runLayerNorm, destroyPso});
  registerKernel({"mn5_router_f32_gpu", Device::Gpu, preparePso<kRouter>, runRouter, destroyPso});
  registerKernel({"mn5_hc_read2_f32_gpu", Device::Gpu, preparePso<kHcRead2>, runHcRead2, destroyPso});
  registerKernel({"mn5_router_logits_f32_gpu", Device::Gpu, preparePso2<kLogitsGemv, kLogitsMma>, runRouterLogits,
                  destroyPso2});
  registerKernel({"mn5_router_topk_f32_gpu", Device::Gpu, preparePso<kRouterTopk>, runRouterTopk, destroyPso});
  registerKernel({"mn5_moe_experts_opt_f16_gpu", Device::Gpu, prepareExpertsOpt, runExpertsOpt, destroyExpertsOpt});
  registerKernel({"mn5_dsa_attn_opt_f16_gpu", Device::Gpu, prepareDsaOpt, runDsaOpt, destroyDsaOpt});
  registerKernel({"mn5_indexer_topk_opt_f16_gpu", Device::Gpu, prepareIdxOpt, runIdxOpt, destroyIdxOpt});
  registerKernel({"mn5_moe_up_opt_f16_gpu", Device::Gpu, preparePso2<kUpDec, kUpBasic>, runMoeUpOpt, destroyPso2});
  registerKernel({"mn5_moe_down_opt_f16_gpu", Device::Gpu, preparePso2<kDownDec, kDownBasic>, runMoeDownOpt,
                  destroyPso2});
  registerKernel({"mn5_moe_up_f16_gpu", Device::Gpu, preparePso<kMoeUp>, runMoeUp, destroyPso});
  registerKernel({"mn5_moe_down_f16_gpu", Device::Gpu, preparePso<kMoeDown>, runMoeDown, destroyPso});
  registerKernel({"mn5_rows_write_f16_gpu", Device::Gpu, preparePso<kRowsWrite>, runRowsWrite, destroyPso});
  registerKernel({"mn5_kvi_write_f16_gpu", Device::Gpu, preparePso<kKviWrite>, runKviWrite, destroyPso});
  registerKernel({"mn5_indexer_topk_f16_gpu", Device::Gpu, preparePso<kIndexer>, runIndexerTopk, destroyPso});
  registerKernel({"mn5_gemm_f32w_gpu", Device::Gpu, preparePso<kGemmF32w>, runGemmF32w, destroyPso});
  registerKernel({"mn5_dsa_attn_f16_gpu", Device::Gpu, preparePso<kDsaAttn>, runDsaAttn, destroyPso});
}

}  // namespace lk::rt
