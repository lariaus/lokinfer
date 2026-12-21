// f16 GPU kernels (Qwen3-ASR phase 1, docs/impl-notes/qwen3-asr-port-plan.md Q2/Q5): dispatch of
// kernels/gpu/f16_basic.metal and of the Q5 optimized kernels in f16_fused.metal. half storage, float accumulators.
// The op contracts are docs/impl-notes/qwen3-asr-f16-kernels.md and qwen3-asr-f16-opt-kernels.md; the Python ops are
// python/lokinfer/ops/f16_gpu.py.
//
// Data-dependent errors (an id out of range, more pad ids than audio rows, a KV write past the cache) are detected
// on the CPU at encode time from the operand's memory (unified): those operands (ids, pos) are graph inputs, written
// before the call, as runAttnGen in transformer_gpu.cpp also assumes for pos. The kernels never read or write out of
// bounds even when the check would have failed.
#include <Metal/Metal.hpp>
#include <TargetConditionals.h>

#include "lokinfer/runtime/tune_rule.h"

#include <algorithm>
#include <array>
#include <sstream>
#include <map>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#include "../../src/runtime/gpu_internal.h"
#include "lokinfer/runtime/kernel.h"

namespace lk::rt {

// kernels/gpu/mps.mm (Objective-C++): f16 GEMM through MPSNDArrayMatrixMultiplication (f16.mps_gemm_min_rows)
void* mpsF16GemmCreate(GpuContext& g);
void mpsF16GemmDestroy(void* s);
// wt: w stored [N, K] (default) or [K, N] (false: B as stored, 2026-12-11)
void encodeMpsF16GemmNt(GpuContext& g, void* state, const BufRef& a, uint64_t aOff, const BufRef& w, const BufRef* res,
                        const BufRef& out, uint64_t outOff, int64_t m, int64_t n, int64_t k, bool wt = true);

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

// A basic kernel + a vectorized variant picked by a kernel setting (Setting: "1" = basic, else the variant's width);
// the run function falls back to the basic kernel when a shape / alignment does not fit the variant.
struct VecPsoState : PsoState {
  MTL::ComputePipelineState* vec;
  int v;
};
template <const char* Basic, const char* Vec, const char* Setting, const char* Default>
Status prepareVecPso(PrepareCtx& pc, const Op&, void** state) {
  MTL::ComputePipelineState* pso = pc.gpu->pipeline(Basic);
  MTL::ComputePipelineState* vec = pc.gpu->pipeline(Vec);
  if (!pso || !vec) return Status::error(std::string("missing GPU kernel function ") + (pso ? Vec : Basic));
  *state = new VecPsoState{{pso}, vec, std::atoi(kernelSetting(pc, Setting, Default).c_str())};
  return Status::ok();
}
void destroyVecPso(void* s) { delete static_cast<VecPsoState*>(s); }

void bindArg(GpuContext& g, uint32_t slot, const KernelArgs& a, uint32_t i, uint64_t extraOffset = 0) {
  g.bind(slot, static_cast<MTL::Buffer*>(a.bufs[i].mtlBuffer), a.bufs[i].offset + extraOffset);
}
uint32_t u32(int64_t v) { return static_cast<uint32_t>(v); }
int64_t readI64(const KernelArgs& a, uint32_t i, int64_t k = 0) { return static_cast<const int64_t*>(a.ptrs[i])[k]; }

// ---- elementwise: ptrs x, y, out (or x, out). ints x(R, C), ... ; floats [lim] ---------------------------------

struct EltParams {
  uint32_t n;
  float lim;
};

template <uint32_t Operands>
void runElt(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  EltParams p{u32(a.ints[0] * a.ints[1]), 0.f};
  if (p.n == 0) return;
  g.beginDispatch();
  for (uint32_t i = 0; i <= Operands; ++i) bindArg(g, i, a, i);
  g.bindParams(Operands + 1, &p, sizeof p);
  g.dispatch(psoOf(a), p.n, 1, 1, 256, 1, 1);
}

void runAddClamp(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  EltParams p{u32(a.ints[0] * a.ints[1]), static_cast<float>(a.floats[0])};
  if (p.n == 0) return;
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  g.bindParams(3, &p, sizeof p);
  g.dispatch(psoOf(a), p.n, 1, 1, 256, 1, 1);
}

// ---- add_pos_prefix: ptrs x, pos, out. ints x(n, P, D), pos(P, D), out(rows, D), rows ---------------------------

void runAddPosPrefix(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t n = a.ints[0], period = a.ints[1], d = a.ints[2], rows = a.ints[7];
  if (rows > n * period) {
    ctx.error = "add_pos_prefix_f16_gpu: rows exceeds chunks * positions";
    return;
  }
  if (rows == 0) return;
  GpuContext& g = *ctx.gpu;
  struct {
    uint32_t rows, d, period, vec;
  } p{u32(rows), u32(d), u32(period), d % 8 == 0 ? 8u : 1u};
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  g.bindParams(3, &p, sizeof p);
  g.dispatch(psoOf(a), p.d / p.vec, p.rows, 1, p.vec == 8 ? 128 : 256, p.vec == 8 ? 2 : 1, 1);
}

// ---- GEMM -------------------------------------------------------------------------------------------------------

struct GemmParams {
  uint32_t m, n, k, has_bias;
};

// Encodes out = a @ b (+ bias) with lk_f16_gemm; the buffers are given as (buffer, offset) pairs.
void encodeGemm(GpuContext& g, MTL::ComputePipelineState* pso, const BufRef& a, uint64_t aOff, const BufRef& b,
                const BufRef* bias, const BufRef& out, uint64_t outOff, uint32_t m, uint32_t n, uint32_t k) {
  GemmParams p{m, n, k, bias ? 1u : 0u};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(a.mtlBuffer), a.offset + aOff);
  g.bind(1, static_cast<MTL::Buffer*>(b.mtlBuffer), b.offset);
  const BufRef& bb = bias ? *bias : out;  // unused when has_bias = 0
  g.bind(2, static_cast<MTL::Buffer*>(bb.mtlBuffer), bb.offset);
  g.bind(3, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset + outOff);
  g.bindParams(4, &p, sizeof p);
  g.dispatchThreadgroups(pso, (n + 15) / 16, (m + 15) / 16, 1, 16, 16, 1);
}

// ptrs: x, w, [bias], out. ints: x(M, K), w(K, N), [bias(N)], out(M, N)
template <bool Bias>
void runGemm(ExecCtx& ctx, const KernelArgs& a) {
  const uint32_t m = u32(a.ints[0]), k = u32(a.ints[1]), n = u32(a.ints[3]);
  if (m == 0 || n == 0) return;
  encodeGemm(*ctx.gpu, psoOf(a), a.bufs[0], 0, a.bufs[1], Bias ? &a.bufs[2] : nullptr, a.bufs[Bias ? 3 : 2], 0, m, n,
             k);
  // the work budget (gpu.work_budget_gflop) splits long prefills into short command buffers: the basic kernels report
  // their work too (2026-12-07: iPhone 1B basic, a 2048-row chunk tripped the GPU watchdog)
  ctx.gpu->addWork(2.0 * m * n * k);
}

// ptrs: x, table, out. ints: x(T, D), table(V, D), out(1, V)
void runLmHeadLast(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  struct {
    uint32_t t, d, v;
  } p{u32(a.ints[0]), u32(a.ints[1]), u32(a.ints[2])};
  if (p.t == 0 || p.v == 0) return;
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  g.bindParams(3, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), (p.v + 7) / 8, 1, 1, 256, 1, 1);
}

// ---- norms ------------------------------------------------------------------------------------------------------

struct NormParams {
  uint32_t rows, cols;
  float eps;
};
uint32_t normThreads(uint32_t cols) { return std::min<uint32_t>(256, std::max<uint32_t>(32, (cols + 31) / 32 * 32)); }

// ptrs: x, g, b, out. ints: x(R, C), g(C), b(C), out(R, C); floats: eps
// layernorm_f16_gpu: lk_f16_layernorm_v4 (row in registers, 8-byte accesses) when cols % 4 == 0, cols <= 4096 and the
// rows are 8-byte aligned; else the strided lk_f16_layernorm.
struct LayerNormPsos {
  MTL::ComputePipelineState* basic = nullptr;
  MTL::ComputePipelineState* v4 = nullptr;  // lk_f16_layernorm_v4_1p (default), or _v4 with f16.layernorm_1pass = 0
};
Status prepareLayerNorm(PrepareCtx& pc, const Op&, void** state) {
  const bool onePass = kernelSetting(pc, "f16.layernorm_1pass", "1") != "0";
  auto* s = new LayerNormPsos{pc.gpu->pipeline("lk_f16_layernorm"),
                              pc.gpu->pipeline(onePass ? "lk_f16_layernorm_v4_1p" : "lk_f16_layernorm_v4")};
  if (!s->basic || !s->v4) {
    delete s;
    return Status::error("missing lk_f16_layernorm / lk_f16_layernorm_v4");
  }
  *state = s;
  return Status::ok();
}
void destroyLayerNorm(void* s) { delete static_cast<LayerNormPsos*>(s); }

void runLayerNorm(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const auto& s = *static_cast<const LayerNormPsos*>(a.state);
  NormParams p{u32(a.ints[0]), u32(a.ints[1]), static_cast<float>(a.floats[0])};
  if (p.rows == 0) return;
  bool aligned = p.cols % 4 == 0 && p.cols <= 4096;
  for (uint32_t i = 0; i < 4 && aligned; ++i) aligned = a.bufs[i].offset % 8 == 0;
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bindParams(4, &p, sizeof p);
  if (aligned)  // threads: a multiple of 32 covering cols / 16 (at most 4 vectors per thread), 32..256
    g.dispatchThreadgroups(s.v4, p.rows, 1, 1, std::min<uint32_t>(256, std::max<uint32_t>(32, (p.cols / 16 + 31) / 32 * 32)),
                           1, 1);
  else
    g.dispatchThreadgroups(s.basic, p.rows, 1, 1, normThreads(p.cols), 1, 1);
}

// ptrs: x, g, out. ints: x(R, C), g(W), out(R, C); floats: eps. W = C (rmsnorm) or 128 (rmsnorm_heads: the rows of
// the [R * C / 128, 128] view).
void runRmsNorm(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const uint32_t w = u32(a.ints[2]);
  NormParams p{u32(a.ints[0] * a.ints[1] / w), w, static_cast<float>(a.floats[0])};
  if (p.rows == 0) return;
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  g.bindParams(3, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), p.rows, 1, 1, normThreads(p.cols), 1, 1);
}

// ---- rmsnorm_row_opt: rmsnorm_f16_gpu's math on ONE row (the prefill head's pruned last row) on lk_f16o_rms_row (256
// threads, half4 loads): 2026-12-10 S10, the tree kernel took 16 us vs MLX's 8.5. Same rounding y = half(g * half(x * r)),
// its own sum order (so not bit-equal to rmsnorm_f16_gpu, which the fused ops' tests hold as their exact reference).
void runRmsRowOpt(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const uint32_t w = u32(a.ints[2]), rows = u32(a.ints[0] * a.ints[1] / w);
  if (rows != 1 || w % 4 != 0) {
    ctx.error = "rmsnorm_row_opt_f16_gpu: one row with C % 4 == 0";
    return;
  }
  const struct {
    uint32_t t, d, v;
  } hr{1u, w, 0u};
  const float eps = static_cast<float>(a.floats[0]);
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  g.bindParams(3, &hr, sizeof hr);
  g.bindParams(4, &eps, sizeof eps);
  g.dispatchThreadgroups(psoOf(a), 1, 1, 1, 256, 1, 1);
}

// ---- RoPE: ptrs x, pos, out. ints x(T, H*128), pos(1), out(T, H*128); floats theta ------------------------------

struct RopeParams {
  uint32_t t, heads;
  float twoPiHi, twoPiLo;
  float invFreq[64];
};
void runRope(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const double theta = a.floats[0], twoPi = 2.0 * M_PI;
  RopeParams p{u32(a.ints[0]), u32(a.ints[1] / 128), static_cast<float>(twoPi), 0.f, {}};
  p.twoPiLo = static_cast<float>(twoPi - double(p.twoPiHi));
  for (int j = 0; j < 64; ++j) p.invFreq[j] = static_cast<float>(std::pow(theta, -2.0 * j / 128.0));
  if (p.t == 0) return;
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  g.bindParams(3, &p, sizeof p);
  g.dispatch(psoOf(a), uint64_t(p.heads) * 64, p.t, 1, 64, 4, 1);
}

// rope_tab: ptrs x, pos, inv_freq, out. ints x(T, C), pos(1), inv_freq(half), out(T, C).
void runRopeTab(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t half = a.ints[3], c = a.ints[1];
  if (half <= 0 || c % (2 * half) != 0) {
    ctx.error = "rope_tab_f16_gpu: C must be a multiple of 2 * len(inv_freq)";
    return;
  }
  if (readI64(a, 1) < 0) {
    ctx.error = "rope_tab_f16_gpu: negative position";
    return;
  }
  GpuContext& g = *ctx.gpu;
  const double twoPi = 2.0 * M_PI;
  struct {
    uint32_t t, heads, half;
    float hi, lo;
  } p{u32(a.ints[0]), u32(c / (2 * half)), u32(half), static_cast<float>(twoPi), 0.f};
  p.lo = static_cast<float>(twoPi - double(p.hi));
  if (p.t == 0) return;
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bindParams(4, &p, sizeof p);
  g.dispatch(psoOf(a), uint64_t(p.heads) * p.half, p.t, 1, p.half, 4, 1);
}

// dequant_q8: ptrs q, scales, biases, out. ints q(N, K), scales(N, G), biases(N, G), out(N, K).
void runDequantQ8(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t n = a.ints[0], k = a.ints[1], g = a.ints[3];
  if (k % 64 != 0 || g * 64 != k) {
    ctx.error = "dequant_q8_f16_gpu: K must be 64 * groups";
    return;
  }
  if (n == 0 || k == 0) return;
  GpuContext& gc = *ctx.gpu;
  const uint32_t p[3] = {u32(n), u32(k), a.ints[8] != 0 ? 1u : 0u};
  gc.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(gc, i, a, i);
  gc.bindParams(4, p, sizeof p);
  gc.dispatch(psoOf(a), uint64_t(k), uint64_t(n), 1, 256, 1, 1);
}

// dequant_q80 (Q8_0, the GGUF ports): ptrs q, scales, biases (= scales), out. ints q(N, K), scales(N, K / 32), ...
void runDequantQ80(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t n = a.ints[0], k = a.ints[1], g = a.ints[3];
  if (k % 32 != 0 || g * 32 != k) {
    ctx.error = "dequant_q80_f16_gpu: K must be 32 * blocks";
    return;
  }
  if (n == 0 || k == 0) return;
  GpuContext& gc = *ctx.gpu;
  const uint32_t p[3] = {u32(n), u32(k), a.ints[8] != 0 ? 1u : 0u};
  gc.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(gc, i, a, i);
  gc.bindParams(4, p, sizeof p);
  gc.dispatch(psoOf(a), uint64_t(k), uint64_t(n), 1, 256, 1, 1);
}

// concat_cols: ptrs a, b, out. ints a(T, N1), b(T, N2), out(T, N1 + N2).
void runConcatCols(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], n1 = a.ints[1], n2 = a.ints[3];
  if (t == 0 || n1 + n2 == 0) return;
  GpuContext& gc = *ctx.gpu;
  // 16-byte copies when both widths are multiples of 8 halves and every operand starts 16-byte aligned (views may not)
  const bool vec = n1 % 8 == 0 && n2 % 8 == 0 && a.bufs[0].offset % 16 == 0 && a.bufs[1].offset % 16 == 0 &&
                   a.bufs[2].offset % 16 == 0;
  const uint32_t p[4] = {u32(t), u32(n1), u32(n2), vec ? 1u : 0u};
  gc.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(gc, i, a, i);
  gc.bindParams(3, p, sizeof p);
  gc.dispatch(psoOf(a), uint64_t(vec ? (n1 + n2) / 8 : n1 + n2), uint64_t(t), 1, 256, 1, 1);
}

// rmsnorm_gemv_qkv_q4k[_q4k|_q6k]_opt (F11 2026-11-28): the decode qkv of the K-quant ports in one dispatch
// (lk_qkv_rmsi_gemv: rmsnorm folded, Q4_K rows [0, N1) + a second weight's rows [N1, N1 + N2), no concat).
// ptrs x, g, q1, a1[, q2, a2 (Q4_K) | q2, h2, m2 (Q6_K)], out. ints x(1, K), g(K), q1(N1, K / 2), a1(..), q2(N2, K / 2) ...; floats eps.
// Setting f16.qkv_rmsi = <SG>x<R> (default 4x4; 4x2, 8x2).
struct QkvState {
  MTL::ComputePipelineState* pso = nullptr;
  uint32_t sg = 4, r = 4;
};
template <int V>
Status prepareQkvRmsi(PrepareCtx& pc, const Op&, void** state) {
  auto* st = new QkvState;
  const std::string v = kernelSetting(pc, "f16.qkv_rmsi", "4x4");
  if (std::sscanf(v.c_str(), "%ux%u", &st->sg, &st->r) != 2) {
    delete st;
    return Status::error("f16.qkv_rmsi: expected SGxR, got " + v);
  }
  const std::string fn = "lk_qkv_rmsi_gemv_" + std::to_string(st->sg) + "x" + std::to_string(st->r) + "_v" + std::to_string(V == 0 ? 4 : V);
  if (!(st->pso = pc.gpu->pipeline(fn))) {
    delete st;
    return Status::error("missing " + fn + " (f16.qkv_rmsi: 4x4, 4x2, 8x2)");
  }
  *state = st;
  return Status::ok();
}
void destroyQkv(void* s) { delete static_cast<QkvState*>(s); }
template <int V>
void runQkvRmsi(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const auto& st = *static_cast<const QkvState*>(a.state);
  const int64_t m = a.ints[0], k = a.ints[1], n1 = a.ints[3], n2 = V == 0 ? 0 : a.ints[7];
  if (m != 1 || k % 512 != 0 || n1 % st.r != 0) {
    ctx.error = "rmsnorm_gemv_qkv: needs 1 row, K % 512 == 0 and N1 % R == 0";
    return;
  }
  const struct {
    uint32_t k, n1, n2;
    float eps;
  } p{u32(k), u32(n1), u32(n2), static_cast<float>(a.floats[0])};
  const uint32_t out = V == 0 ? 4 : V == 4 ? 6 : 7;  // inputs: x, g, q1, a1 [, q2, a2 | q2, h2, m2]
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  for (uint32_t i = 4; i < 7; ++i) bindArg(g, i, a, V == 0 ? 2 + (i == 4 ? 0 : 1) : (V == 4 && i == 6 ? 5 : i));
  bindArg(g, 7, a, out);
  g.bindParams(8, &p, sizeof p);
  g.dispatchThreadgroups(st.pso, (u32(n1 + n2) + st.r - 1) / st.r, 1, 1, st.sg * 32, 1, 1);
}

// dequant_q4k / dequant_q6k (the GGUF Q4_K_M port): ptrs q, a, b, out. ints q(N, K / 2), a(..), b(..), out(N, K or
// K, N), transpose (ints[8]).
template <int Bits = 0>
void runDequantQkB(ExecCtx& ctx, const KernelArgs& a);
void runDequantQk(ExecCtx& ctx, const KernelArgs& a) { runDequantQkB<0>(ctx, a); }
void runDequantQ6h(ExecCtx& ctx, const KernelArgs& a) { runDequantQkB<62>(ctx, a); }
template <int Bits>
void runDequantQkB(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t n = a.ints[0], k = Bits == 62 ? a.ints[1] / 5 * 8 : 2 * a.ints[1];
  if (k % 256 != 0) {
    ctx.error = "dequant_q4k / q6k: K must be a multiple of 256";
    return;
  }
  if (n == 0 || k == 0) return;
  GpuContext& gc = *ctx.gpu;
  const uint32_t p[3] = {u32(n), u32(k), a.ints[8] != 0 ? 1u : 0u};
  gc.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(gc, i, a, i);
  gc.bindParams(4, p, sizeof p);
  gc.dispatch(psoOf(a), uint64_t(k), uint64_t(n), 1, 256, 1, 1);
}

// dequant_q4: ptrs q, scales, biases, out. ints q(N, K / 2), scales(N, G), biases(N, G), out(N, K).
void runDequantQ4(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t n = a.ints[0], k = 2 * a.ints[1], g = a.ints[3];
  if (g * 64 != k) {
    ctx.error = "dequant_q4_f16_gpu: q must be u8[N, K / 2] with K = 64 * groups";
    return;
  }
  if (n == 0 || k == 0) return;
  GpuContext& gc = *ctx.gpu;
  const uint32_t p[3] = {u32(n), u32(k), a.ints[8] != 0 ? 1u : 0u};
  gc.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(gc, i, a, i);
  gc.bindParams(4, p, sizeof p);
  gc.dispatch(psoOf(a), uint64_t(k), uint64_t(n), 1, 256, 1, 1);
}

// ---- gathers ----------------------------------------------------------------------------------------------------

// f16.embedding_vec "VEC" or "VECxTG" (2026-12-11, iPhone qemb 508 rows 1.03 vs MLX's gather_front: 2 halves per
// thread, ~1024-thread groups): halves per thread (1 / 2 / 4 / 8 / 16) and threads per group along the row
struct EmbPsos {
  MTL::ComputePipelineState* pso;  // first: psoOf() reads it
  uint32_t vec = 8, tg = 128;
};
Status prepareEmbedding(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new EmbPsos{pc.gpu->pipeline("lk_f16_embedding")};
  if (!s->pso) {
    delete s;
    return Status::error("missing lk_f16_embedding");
  }
  const std::string v = kernelSetting(pc, "f16.embedding_vec", "8");
  s->vec = uint32_t(std::strtoul(v.c_str(), nullptr, 10));
  if (const auto x = v.find('x'); x != std::string::npos) s->tg = uint32_t(std::strtoul(v.c_str() + x + 1, nullptr, 10));
  if (s->vec != 1 && s->vec != 2 && s->vec != 4 && s->vec != 8 && s->vec != 16) s->vec = 8;
  *state = s;
  return Status::ok();
}
void destroyEmb(void* s) { delete static_cast<EmbPsos*>(s); }
void dispatchEmbedding(GpuContext& g, const KernelArgs& a, int64_t t, int64_t v) {
  const auto& st = *static_cast<const EmbPsos*>(a.state);
  const uint32_t d = u32(a.ints[2]), vec = d % st.vec == 0 ? st.vec : 1;
  struct {
    uint32_t t, d, v, vec;
  } p{u32(t), d, u32(v), vec};
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  g.bindParams(3, &p, sizeof p);
  const uint32_t tg = vec == 8 && st.vec == 8 && st.tg == 128 ? 128 : vec == 1 ? 256 : st.tg;  // default: the 8 x (128 x 2) shape
  g.dispatch(st.pso, d / vec, p.t, 1, tg, vec == 8 && tg == 128 ? 2 : 1, 1);
}

// ptrs: ids, table, out. ints: ids(T), table(V, D), out(T, D)
void runEmbedding(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], v = a.ints[1];
  for (int64_t i = 0; i < t; ++i) {
    const int64_t id = readI64(a, 0, i);
    if (id < 0 || id >= v) {
      ctx.error = "embedding_f16_gpu: id out of range";
      return;
    }
  }
  if (t == 0) return;
  dispatchEmbedding(*ctx.gpu, a, t, v);
}

// embedding_dev: the same gather with ids the GPU writes (the previous decode step's argmax): never read on the CPU
// (they don't exist yet at encode time); the kernel zero-fills an out-of-range id's row.
void runEmbeddingDev(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], v = a.ints[1];
  if (t == 0) return;
  dispatchEmbedding(*ctx.gpu, a, t, v);
}

// argmax: ptrs x f32[1, N], out i64[1]. ints: x(1, N), out(1). One threadgroup of 1024 threads.
void runArgmax(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  struct {
    uint32_t n;
  } p{u32(a.ints[1])};
  g.beginDispatch();
  for (uint32_t i = 0; i < 2; ++i) bindArg(g, i, a, i);
  g.bindParams(2, &p, sizeof p);
  g.dispatch(psoOf(a), 1024, 1, 1, 1024, 1, 1);
}

// ---- measurement probes (prof-lokinfer peaks / access-pattern) ----

// ptrs: x, sink. ints: x(N), sink(1), threads
void runProbeRead(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  struct {
    uint32_t count;
  } p{u32(a.ints[0] / 4)};
  const uint32_t threads = u32(a.ints[2]);
  g.beginDispatch();
  for (uint32_t i = 0; i < 2; ++i) bindArg(g, i, a, i);
  g.bindParams(2, &p, sizeof p);
  g.dispatch(psoOf(a), threads, 1, 1, 1024, 1, 1);
}

// ptrs: x, sink. ints: x(rows, cols), sink(1), step, tiled
void runProbeRows(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  struct {
    uint32_t rows, rowBytes, step, tiled;
  } p{u32(a.ints[0]), u32(a.ints[1] * 4), u32(a.ints[3]), u32(a.ints[4])};
  g.beginDispatch();
  for (uint32_t i = 0; i < 2; ++i) bindArg(g, i, a, i);
  g.bindParams(2, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), p.rows / 32, 1, 1, 32, 1, 1);
}

// ptrs: x, ids, audio, out. ints: x(T, D), ids(T), audio(A, D), out(T, D), pad_id
void runScatterAudio(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], rowsA = a.ints[3], padId = a.ints[7];
  int64_t pads = 0;
  for (int64_t i = 0; i < t; ++i) pads += readI64(a, 1, i) == padId;
  if (pads > rowsA) {
    ctx.error = "scatter_audio_f16_gpu: more pad ids than audio rows";
    return;
  }
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  struct {
    uint32_t t, d, a;
    int64_t padId;
  } p{u32(t), u32(a.ints[1]), u32(rowsA), padId};
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bindParams(4, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), p.t, 1, 1, 256, 1, 1);
}

// ---- attention --------------------------------------------------------------------------------------------------

struct AttnParams {
  uint32_t t, qHeads, kvHeads, headDim, window, cap;
  float scale;
  uint32_t k0 = 0, k1 = 0, first = 1, last = 1;  // attention_gqa: key chunk [k0, k1) and its place
};

// ptrs: q, k, v, out. ints: q(S, C), k(S, C), v(S, C), out(S, C), heads, window
void runAttentionWindow(ExecCtx& ctx, const KernelArgs& a) {
  const uint32_t s = u32(a.ints[0]), c = u32(a.ints[1]), heads = u32(a.ints[8]);
  if (s == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t hd = c / heads;
  AttnParams p{s, heads, heads, hd, u32(a.ints[9]), 0, 1.0f / std::sqrt(static_cast<float>(hd))};
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bindParams(4, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), (s + 3) / 4, heads, 1, 128, 1, 1);
}

// ptrs: q, kc, vc, pos, out, st. ints: q(T, Hq*hd), kc(cap, Hkv*hd), vc(cap, Hkv*hd), pos(1), out(T, Hq*hd),
// st(T, Hq*(hd+2)) (f32 scratch), kv_heads, q_heads
void runAttentionGqa(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], cap = a.ints[2], pos = readI64(a, 3);
  if (pos < 0 || pos + t > cap) {
    ctx.error = "attention_gqa_f16_gpu: pos + T exceeds the cache";
    return;
  }
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t kvHeads = u32(a.ints[11]), qHeads = u32(a.ints[12]), hd = u32(a.ints[1]) / qHeads;
  AttnParams p{u32(t), qHeads, kvHeads, hd, 0, u32(cap), 1.0f / std::sqrt(static_cast<float>(hd))};
  // Key chunks of <= 2048 keys, one dispatch each, the softmax state carried in the scratch (2026-12-07): see
  // lk_f16_attention_gqa. Each chunk reports its own work so a work budget can commit between them.
  constexpr int64_t kKeys = 2048;
  const int64_t keys = pos + t;
  for (int64_t k0 = 0; k0 < keys; k0 += kKeys) {
    const int64_t k1 = std::min(keys, k0 + kKeys);
    p.k0 = u32(k0);
    p.k1 = u32(k1);
    p.first = k0 == 0;
    p.last = k1 == keys;
    g.beginDispatch();
    for (uint32_t i = 0; i < 6; ++i) bindArg(g, i, a, i);
    g.bindParams(6, &p, sizeof p);
    g.dispatchThreadgroups(psoOf(a), u32((t + 3) / 4), qHeads, 1, 128, 1, 1);
    // causal: row i attends keys < pos + i + 1; QK^T + PV = 4 * head_dim FLOPs per (row, key, head) (see runGemm)
    // rows i >= r0 see min(k1, pos + i + 1) - k0 keys of this chunk; rows < rFull see only part of it
    const int64_t r0 = std::max<int64_t>(k0 - pos, 0), rFull = std::clamp<int64_t>(k1 - pos - 1, r0, t);
    const double pairs =
        double(rFull - r0) * (double(pos - k0) + 0.5 * double(r0 + rFull + 1)) + double(t - rFull) * double(k1 - k0);
    g.addWork(4.0 * hd * qHeads * pairs);
  }
}

// ptrs: kc, vc, k, v, pos. ints: kc(cap, D), vc(cap, D), k(T, D), v(T, D), pos(1)
void runKvWrite(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t cap = a.ints[0], t = a.ints[4], pos = readI64(a, 4);
  if (pos < 0 || pos + t > cap) {
    ctx.error = "kv_write_f16_gpu: pos + T exceeds the cache";
    return;
  }
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  struct {
    uint32_t t, d, cap;
  } p{u32(t), u32(a.ints[1]), u32(cap)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  g.bindParams(5, &p, sizeof p);
  // f16.kv_write_v 8: 8 halves (16 bytes) per thread when every row start is 16-byte aligned
  const auto& s = *static_cast<const VecPsoState*>(a.state);
  // from 32768 halves per cache (2026-12-18 race, D 1024: 1 row 5.4 vs 5.6 us scalar better, 16 rows tie, 128+ v 8)
  bool vec = s.v == 8 && p.d % 8 == 0 && uint64_t(p.t) * p.d >= 32768;
  for (uint32_t i = 0; i < 4 && vec; ++i) vec = a.bufs[i].offset % 16 == 0;
  if (vec)
    g.dispatch(s.vec, p.d / 8, p.t, 1, std::min<uint32_t>(256, p.d / 8), 1, 1);
  else
    g.dispatch(s.pso, p.d, p.t, 1, 256, 1, 1);
}

// ---- audio_cnn --------------------------------------------------------------------------------------------------
// One chunk at a time: per chunk c, conv1 (from features[c]) -> s1, conv2 -> s2, conv3 -> s3, s3 viewed as
// [H3, W3 * Co] @ w_out -> out[c]. s1..s3 are one chunk's intermediates in a scratch buffer owned by the op instance
// (allocated at the first call: the per-chunk sizes are static), reused by every chunk; consecutive dispatches are
// separated by barriers (the context's default for a kernel's later dispatches; forced for the first one, which
// overwrites the scratch a previous call of this op may still be reading in the same segment).

struct CnnState {
  MTL::ComputePipelineState* conv1;
  MTL::ComputePipelineState* conv;
  MTL::ComputePipelineState* gemm;
  void* mem = nullptr;
  MTL::Buffer* scratch = nullptr;
  size_t bytes = 0;
};

Status prepareCnn(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new CnnState{pc.gpu->pipeline("lk_f16_conv1_feat"), pc.gpu->pipeline("lk_f16_conv3x3s2_gelu"),
                         pc.gpu->pipeline("lk_f16_gemm")};
  if (!s->conv1 || !s->conv || !s->gemm) {
    delete s;
    return Status::error("missing GPU kernel function lk_f16_conv1_feat / lk_f16_conv3x3s2_gelu / lk_f16_gemm");
  }
  *state = s;
  return Status::ok();
}
void destroyCnn(void* p) {
  auto* s = static_cast<CnnState*>(p);
  if (s->scratch) {
    if (GpuContext* g = GpuContext::existing()) {
      g->commitAndWait();  // the scratch may be referenced by a pending segment
      g->releaseBuffer(s->scratch);
    }
  }
  free(s->mem);
  delete s;
}

uint32_t convOut(uint32_t n) { return (n + 2 - 3) / 2 + 1; }  // 3x3, stride 2, pad 1

struct ConvParams {
  uint32_t hIn, wIn, hOut, wOut, ci, co;
};

// ptrs: features, w1, b1, w2, b2, w3, b3, w_out, out. ints: features(n, F, Tm), w1(Co, 3, 3, 1), b1(Co),
// w2(Co, 3, 3, Co), b2(Co), w3(Co, 3, 3, Co), b3(Co), w_out(W3 * Co, D), out(n, H3, D)
void runAudioCnn(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  auto* s = const_cast<CnnState*>(static_cast<const CnnState*>(a.state));
  const uint32_t n = u32(a.ints[0]), f = u32(a.ints[1]), tm = u32(a.ints[2]), co = u32(a.ints[3]);
  const uint32_t d = u32(a.ints[19]);
  const uint32_t h1 = convOut(tm), w1 = convOut(f), h2 = convOut(h1), w2 = convOut(w1), h3 = convOut(h2),
                 w3 = convOut(w2);
  const size_t s1 = size_t(h1) * w1 * co * 2, s2 = size_t(h2) * w2 * co * 2, s3 = size_t(h3) * w3 * co * 2;
  const size_t off2 = (s1 + 255) / 256 * 256, off3 = off2 + (s2 + 255) / 256 * 256;
  const size_t need = (off3 + s3 + 16383) / 16384 * 16384;
  if (n == 0) return;
  if (s->bytes < need) {  // first call (sizes are static per op, so this never grows later)
    if (s->scratch) {
      g.commitAndWait();
      g.releaseBuffer(s->scratch);
      free(s->mem);
      s->scratch = nullptr;
      s->mem = nullptr;
      s->bytes = 0;
    }
    if (posix_memalign(&s->mem, 16384, need) != 0) {
      s->mem = nullptr;
      ctx.error = "audio_cnn_f16_gpu: scratch allocation failed";
      return;
    }
    s->scratch = g.wrapNoCopy(s->mem, need);
    s->bytes = need;
  }
  const BufRef scratch{s->scratch, 0};
  const size_t featChunk = size_t(f) * tm * sizeof(float), outChunk = size_t(h3) * d * 2;
  const ConvParams p1{tm, f, h1, w1, 1, co}, p2{h1, w1, h2, w2, co, co}, p3{h2, w2, h3, w3, co, co};
  for (uint32_t c = 0; c < n; ++c) {
    if (c == 0) g.setNextBarrier(true);
    g.beginDispatch();
    bindArg(g, 0, a, 0, c * featChunk);
    bindArg(g, 1, a, 1);
    bindArg(g, 2, a, 2);
    g.bind(3, s->scratch, 0);
    g.bindParams(4, &p1, sizeof p1);
    g.dispatch(s->conv1, co, w1, h1, 32, 4, 2);

    g.beginDispatch();
    g.bind(0, s->scratch, 0);
    bindArg(g, 1, a, 3);
    bindArg(g, 2, a, 4);
    g.bind(3, s->scratch, off2);
    g.bindParams(4, &p2, sizeof p2);
    g.dispatchThreadgroups(s->conv, (co + 15) / 16, (h2 * w2 + 15) / 16, 1, 16, 16, 1);

    g.beginDispatch();
    g.bind(0, s->scratch, off2);
    bindArg(g, 1, a, 5);
    bindArg(g, 2, a, 6);
    g.bind(3, s->scratch, off3);
    g.bindParams(4, &p3, sizeof p3);
    g.dispatchThreadgroups(s->conv, (co + 15) / 16, (h3 * w3 + 15) / 16, 1, 16, 16, 1);

    encodeGemm(g, s->gemm, scratch, off3, a.bufs[7], nullptr, a.bufs[8], c * outChunk, h3, d, w3 * co);
  }
}

// =================================================================================================================
// Q5 optimized kernels (kernels/gpu/f16_fused.metal; contract docs/impl-notes/qwen3-asr-f16-opt-kernels.md)
// =================================================================================================================

// Tuning constants (A/B'd on the M2 Max and the iPhone 18 Pro Max; numbers in docs/models/qwen3-asr.md, "Q5 GPU
// kernels"). Steel 64x64 tiles once the grid has at least kOptMinTiles64 of them, else 32x32 (more threadgroups for
// small M). GEMV: the widest column block (4 * cw columns per threadgroup, 16 B ... 128 B per weight row) that still
// gives at least kOptGemvGroups threadgroups. Decode attention: one key split per kOptKeysPerSplit keys (at most
// kOptMaxSplits). audio_cnn: kOptCnnBatch chunks per batch (scratch ~11 MB per chunk).
#if TARGET_OS_IPHONE
constexpr uint64_t kOptMinTiles64 = 24;
constexpr int kOptMin64Rows = 0;
constexpr uint32_t kOptGemvGroups = 16;
constexpr uint32_t kOptCnnBatch = 4;
#else
constexpr uint64_t kOptMinTiles64 = 128;
// 64x64 tiles only from this many rows (in-model A/B 2026-11-05, Qwen3-ASR GPU: 32x32 everywhere vs the tile-count
// rule alone: prefill 10 s (M = 149) 77.5 -> 65.9 ms, 30 s (M = 401) 161.9 -> 144.3, enc 30 s 56.7 -> 54.2; a
// 2048-row prefill chunk 736 (64) vs 826 ms (32): the M padding of 64-row tiles costs more than the tile size gains
// for small M; prefill 60 s (M = 789), alternating runs: 32x32 278-294 ms vs 64x64 291-335)
constexpr int kOptMin64Rows = 1024;
constexpr uint32_t kOptGemvGroups = 128;  // in-model A/B 2026-11-05, Qwen3-ASR decode C=480 (DRAM-bound): >= 32 groups 12.74 ms, 64 12.25, 128 12.14, 256 13.02 (the kernel bench reuses its weights from the SLC and showed no difference)
constexpr uint32_t kOptCnnBatch = 8;
#endif
// (2026-11-05, decode C = 15,600, alternating runs: <= 32 splits of >= 256 keys 6.0-6.7 ms of attention per step;
// <= 64: 6.4; <= 128 of 128 keys: 7.5)
// Decode key-split size: 0 = auto split count (default, 2026-11-10 vs 256: Mac C = 480 / 4096 / 15600 −0.7 / −0.9 /
// −5.3 %; iPhone C = 480 / 4096 −0.1 / −0.4 %).
constexpr uint32_t kOptKeysPerSplit = 0;
constexpr uint32_t kOptMaxSplits = 32, kAutoMaxSplits = 16;

// Tensor-op GEMMs (f16_tensor.metal, Metal 4 matmul2d) for M > 1: meant for GPUs with neural accelerators (Apple10
// family and later: A19 / M5; the iPhone 18 Pro Max), on by default there since 2026-11-07 21:17 (validated on the
// phone: test_f16_fused_gpu.py + test_f16_rms_gemm.py --run-slow 193 passed, Qwen model tests --run-slow CPU + GPU 56
// passed, transcripts golden; the M2 Max keeps steel: tensor ops are slower there). LOKINFER_F16_GEMM=tensor | steel
// overrides (tests of the tensor kernels on the Mac, A/B); LOKINFER_F16T_TILE=128x128 | 64x128 | 64x64 forces one tile shape (tuning).
// Read when a kernel is prepared (model load).
enum TensorTile { kT128x128 = 0, kT64x128 = 1, kT64x64 = 2, kTensorTiles = 3 };
constexpr int kTensorTileBm[kTensorTiles] = {128, 64, 64}, kTensorTileBn[kTensorTiles] = {128, 128, 64};
constexpr int kTensorTileThreads[kTensorTiles] = {512, 256, 128};

struct SteelTile {
  int bm, bn, bk, wm, wn;
};
struct OptGemmPsos {
  SteelTile tile[2] = {{64, 64, 32, 2, 2}, {32, 32, 32, 2, 2}};  // [big / small] (f16.steel_big / f16.steel_small)
  // f16.steel_mid (2026-12-06, Mac Llama prefill 256): plain GEMMs that would take the big tile but have
  // m < f16.steel_mid_max_rows and n <= f16.steel_mid_max_n run this tile instead (in-process arms: o / down at 256 rows
  // x1.026 / 1.023 on 64x32; qkv (n 6144) and every 512-row case keep the big tile)
  SteelTile midTile{64, 32, 32, 2, 2};
  int midMaxRows = 0, midMaxN = 0;
  MTL::ComputePipelineState* gemmMid[2] = {};
  MTL::ComputePipelineState* gemmMidAl[2] = {};
  MTL::ComputePipelineState* gemmDb = nullptr;  // f16.gemm_db: double-buffered aligned 64x64 nt (function constant 41)
  // f16.gemm_own = 1 (2026-12-01, L8.23): lokinfer's own non-MLX GEMM (f16_gemm_own.metal) for [N, K] weights on the
  // default 64x64x32 / 32x32x32 2x2 tiles; [big / small]
  MTL::ComputePipelineState* own[2] = {};
  MTL::ComputePipelineState* ownSw[2] = {};  // lk_f16g_gemm_swiglu_nt_{64x64,32x32}
  // f16.gemm_own_plain_big_min_rows (2026-12-01): with f16.gemm_own, plain (non-SwiGLU) GEMMs take the 64x64 tile only
  // from this many rows (in-process A/B at 256 rows: own 32x32 / steel 64x64 time qkv 0.991, o 0.958, down 0.940; own
  // 32x32 / steel 32x32 0.978 / 0.974 / 0.966; the SwiGLU keeps f16.steel_big_min_rows: its 32x32 was 1.074)
  int ownPlainBigMin = 512;
  // f16.gemm_own_swiglu1 (2026-12-01): the one-loop SwiGLU (lk_f16g_gemm_swiglu1_nt_{64x64,32x64}: A staged once per K
  // step, gate + up rows in one weight tile, BM x 32 outputs per threadgroup); [big / small rows]
  MTL::ComputePipelineState* ownSw1[2] = {};
  // f16.swiglu_il = BMxBNxBK_WMxWN (2026-12-03): fused SwiGLU on the interleaved view of [gate ; up]
  // (lk_f16o_gemm_swiglu_il_*: one accumulator set, BN / 2 outputs per threadgroup; [N, K] weights, K % BK == 0)
  MTL::ComputePipelineState* swIl = nullptr;
  int ilBm = 0, ilBn = 0, ilBk = 0, ilWm = 0, ilWn = 0;
  // f16.gemm_own_tile = BMxBN (64x64 / 48x48 / 64x32 / 32x64): that own tile for every GEMM with >= bigMinRows rows
  MTL::ComputePipelineState* ownF = nullptr;
  int ownFbm = 0, ownFbn = 0;
  bool ownFdirect = false;  // direct_<BM>x<BN>_k<KU> (2026-12-02): lk_f16g_gemm_direct_nt, full tiles only
  int bigMinRows = kOptMin64Rows;  // f16.steel_big_min_rows: the big tile only from this many rows (I4.56)
  int bigMinN = 0;  // f16.steel_big_min_n: ... and only for N >= this (v0.0.3 T4: keeps N = 480 conv GEMMs on 32x32)
  // f16.mps_gemm_min_rows (> 0): [N, K] GEMMs without epilogue or with a residual run on MPS's NDArray matmul from this
  // many rows (I4.60d)
  int mpsMinRows = 0;
  std::shared_ptr<void> mps;
  // f16.mps_gemm_epi (2026-12-11): ... and those WITH a bias (+ clamp / GELU) epilogue: MPS (res + x w^T), then
  // lk_f16_bias_epi4 in place (N % 4 == 0). 1 = only GEMMs with a residual (the extra pass is over a narrow output:
  // iPhone fc2 3902 rows x0.88, fc1 GELU 4096 wide x1.09), 2 = every bias GEMM
  MTL::ComputePipelineState* mpsEpi = nullptr;
  bool mpsEpiAll = false;
  int mpsEpiMinK = 0;  // f16.mps_gemm_epi_min_k: the MPS epilogue path only for K >= this
  MTL::ComputePipelineState* gemm[2][2] = {};  // [tile 64 / 32][B transposed]
  MTL::ComputePipelineState* gemmAl[2][2] = {};  // the same, aligned variant (function constant 41)
  MTL::ComputePipelineState* swiglu[2][2] = {};  // [tile 64 / 32][B transposed]
  MTL::ComputePipelineState* gemv[17] = {};    // by cw
  MTL::ComputePipelineState* gemvSw[17] = {};
  bool tensor = false;                                             // M > 1 on the tensor-op kernels
  int tensorTile = -1;                                             // forced tile (LOKINFER_F16T_TILE), else -1
  int tensorTileSw = -1;  // forced tile of the SwiGLU tensor GEMM only (f16.tensor_tile_swiglu; 2026-12-01 iPhone)
  MTL::ComputePipelineState* tgemm[kTensorTiles][2] = {};
  MTL::ComputePipelineState* tgemmV4[kTensorTiles] = {};  // f16.tensor_v4: lk_f16t_gemm_nax_<tile>_v4_nt
  int tensorV4MaxK = 0;  // f16.tensor_v4_max_k: v4 tiles only for K <= this (0 = any K)          // [tile][B transposed]
  MTL::ComputePipelineState* tswiglu[kTensorTiles][2] = {};       // [tile][B transposed]
  MTL::ComputePipelineState* tsk[kTensorTiles] = {};
  MTL::ComputePipelineState* tskS[kTensorTiles] = {};  // f16.tensor_sk_spec: nested-loop twins (partition K % 512 == 0)               // split-K, B transposed (f16.tensor_splitk, I4.57)
  bool tskG1d = false;  // f16.tensor_splitk_grid1d: transposed-B split-K on a 1D partition-major grid (2026-12-11)
  MTL::ComputePipelineState* tskNn[kTensorTiles] = {};  // split-K, B = [K, N] (2026-12-10, the Qwen encoder's weights)
  int tskSplits = 0;
  TuneRule tskRule;  // f16.tensor_splitk as a rows rule ("rows<=40:4; rows<=64:2; *:4"; 0 = no split) (2026-12-11)
  bool tskHasRule = false;
  int tskMaxRows = 0;  // f16.tensor_splitk_max_rows: split K at m <= this regardless of the K rule (2026-12-07)
  int tskMinRows = 0;  // f16.tensor_splitk_min_rows: never split K below this many rows (2026-12-10, iPhone prefill 128)
  int tensorSwz = -1;  // f16.tensor_swizzle: forced swizzle_log for tensor-op GEMMs with > 3 row blocks (-1 = MLX's 1)
  MTL::ComputePipelineState* thin[2] = {};  // f16.tensor_thin: lk_f16t_gemm_thin (plain / SwiGLU), 2026-12-08
  int thinLo = 0, thinHi = -1, thinKs = 4, thinSwKs = 4;
  MTL::ComputePipelineState* mpp[2] = {};  // f16.tensor_mpp: lk_f16t_gemm_mpp (plain / SwiGLU), 2026-12-10
  int mppLo = 0, mppHi = -1, mppOm = 64, mppOn = 64, mppEs = 4;
  MTL::ComputePipelineState* thinKsPso[3] = {};  // plain thin per K split 1 / 2 / 4 (f16.tensor_thin_ks_n)
  TuneRule thinNRule;  // f16.tensor_thin_ks_n: plain thin K split per N
  bool thinByN = false;
  int thinRb = 1;  // f16.tensor_thin_rb: 32-row blocks per threadgroup (2026-12-07)
  MTL::ComputePipelineState* thinF32 = nullptr;  // float-output plain thin GEMM (split SwiGLU, 2026-12-07)
  MTL::ComputePipelineState* thinF32Ks[3] = {};  // per K split 1 / 2 / 4
  TuneRule thinF32Rule;  // f16.tensor_thin_f32_ks: K split per rows ("rows<=64:4; *:1" or one value)
  // f16.tensor_thin_rows / _rows_bigk (2026-12-11, iPhone LM: the thin GEMM wins at 70 / 120 rows but loses at 96 on
  // qkv / o, and loses on down (K 3072) above 64 rows): rows rules "on" / "off" for plain thin GEMMs, K <= 2048 / K > 2048
  TuneRule thinRowsRule, thinRowsBigKRule;
  bool thinByRows = false, thinByRowsBigK = false;
  bool swzFew = false;  // f16.tensor_swizzle_few: 2-3 row blocks -> row blocks fastest (2026-12-08)
  // f16.tensor_small_max_rows (> 0): GEMMs with m <= this many rows run a one-simdgroup tile (f16.tensor_small_tile:
  // 32x32 | 32x64 | 16x64; 2026-12-06, iPhone few-row GEMMs) [B transposed]
  int tensorSmallMax = 0, smallBm = 32, smallBn = 32, smallThreads = 32;
  // f16.tensor_small_min_rows (2026-12-07): the small tile runs only for m >= this (0 = no floor). The Qwen
  // encoder at 2 s (<= 64-row GEMMs) is 3.5-5.5 % faster on the regular tiles while its > 64-row GEMMs at 5 s
  // need the small tile (iPhone A/B6-7); batch-size bands as in llama.cpp's Metal dispatch (PR #20250, #22711)
  int tensorSmallMin = 0;
  MTL::ComputePipelineState* tsmall[2] = {};
  // f16.tensor_small_tile_m64 (2026-12-07): one-simdgroup 64-row tile for m <= 64 (all rows in one tile)
  int small64Bn = 0;
  // f16.tensor_small_kslice (2026-12-07): K split across KS simdgroups of one 32x32 small tile (sliced-K)
  int smallKs = 1;
  // f16.tensor_small_k64 (2026-12-07): the 32x32 small tile with 64-deep K steps (more loads in flight per step)
  MTL::ComputePipelineState* tsmallK64 = nullptr;
  int k64Lo = 0, k64Hi = 1 << 30;  // "a-b": plain GEMMs with a <= m <= b only (SwiGLU keeps 32-deep steps)
  bool k64Plain = false;
  MTL::ComputePipelineState* tswsmallK64 = nullptr;
  MTL::ComputePipelineState* tsmallKs = nullptr;
  MTL::ComputePipelineState* tswsmallKs = nullptr;
  MTL::ComputePipelineState* tsmall64[2] = {};
  MTL::ComputePipelineState* tswsmall64[2] = {};
  MTL::ComputePipelineState* tswsmall[2] = {};
  MTL::ComputePipelineState* t96[2] = {};  // nax 64x96 [B transposed] for N % 96 == 0, N % 128 != 0 (f16.tensor_96)
  MTL::ComputePipelineState* tgemmF[3] = {};  // f16.tensor_fast: lk_f16t_gemm_naxf_<tile>_nt (full tiles, no epilogue)
  MTL::ComputePipelineState* tgemmM[3] = {};  // f16.tensor_fastm: lk_f16t_gemm_naxm_<tile>_nt (any M, no epilogue)
  int fastmLo = 1, fastmHi = 1 << 30, fastmTile = -1;  // f16.tensor_fastm_rows "lo-hi", f16.tensor_fastm_tile
  struct TileRange {
    int lo, hi, t;
  };
  std::vector<TileRange> fastmTileRows;
  // f16.tensor_fastm_shift_rows / f16.tensor_sk_shift_rows "lo-hi; lo-hi": the shift only on the rows a race measured
  // faster (empty = every row)
  std::vector<std::pair<int, int>> fastmShiftRows, skShiftRows;  // f16.tensor_fastm_tile_rows "lo-hi:TILE; ...": per-shape tile overrides
  MTL::ComputePipelineState* tgemmME[3][2][16] = {};  // f16.tensor_fastm_epi: [tile][tb][EPI bits] twins
  int fastmShift = 0;  // f16.tensor_fastm_shift: 0 off, 1 always, 2 ("half") on edge tiles >= half full, below the rows range too
  bool skSpecShiftOnly = false;  // f16.tensor_sk_spec "shift": the nested-loop twin only on shifted (all-full) grids
  int skShift = 0;  // f16.tensor_sk_shift: 0 off, 1 always, 2 ("half") only when the edge tile holds >= half a tile of rows
  int fastmEpiLo = 1, fastmEpiHi = 1 << 30;  // f16.tensor_fastm_epi as "lo-hi": rows range of the epilogue twins
  // split-K for small grids (f16.steel_splitk = target threadgroups, 0 = off; transposed B, residual / no epilogue)
  int skTarget = 0;
  bool shiftM = false;  // f16.steel_shift_m = 1: lk_f16o_gemm's partial last M tile moved up (aligned loads; I4.48)
  // f16.steel_swizzle_mb (2026-11-29, the Llama 3 E2E work; research gemm_mid_m): steel GEMMs whose weight matrix is at
  // least this many MB walk M tiles fastest (swizzle_log = ceil(log2(M tiles))), so the threadgroups sharing one weight
  // tile are co-resident and the weights stream from DRAM about once instead of once per resident M-tile row; 0 = off
  int steelSwzMb = 0;
  MTL::ComputePipelineState* sk = nullptr;
  MTL::ComputePipelineState* skReduce = nullptr;
  // f16.steel_splitk_epi = 1 (2026-12-07): split-K also for B = [K, N] (skNn) and for bias / GELU / clamp epilogues
  // (skReduceEpi), e.g. the Qwen encoder's N = 1024 residual GEMMs (32 threadgroups x 128 K steps on a 38-core GPU)
  MTL::ComputePipelineState* skNn = nullptr;
  MTL::ComputePipelineState* skReduceEpi = nullptr;
  MTL::ComputePipelineState* tskReduceEpi = nullptr;  // tensor split-K with a bias / GELU / clamp epilogue
  MTL::Buffer* skBuf = nullptr;  // shared by every op (dependent dispatches never overlap): kSkBytes of float partials
};
constexpr size_t kSkBytes = size_t(36) << 20;  // 2026-11-14: 36 MB (2 planes of 2048 x 2048 floats for the tensor split-K)
MTL::Buffer* sharedSkBuffer(PrepareCtx& pc) {
  static void* mem = nullptr;
  static MTL::Buffer* buf = nullptr;
  if (!buf && posix_memalign(&mem, 16384, kSkBytes) == 0) {
    std::memset(mem, 0, kSkBytes);
    buf = pc.gpu->wrapNoCopy(mem, kSkBytes);  // process lifetime
  }
  return buf;
}

constexpr bool kTensorGemmDefault = true;  // on for Apple10+ (validated on the phone 2026-11-07)

bool tensorGemmEnabled(PrepareCtx& pc) {
  if (std::string e = kernelSetting(pc, "f16.gemm"); !e.empty()) return e == "tensor";
  return kTensorGemmDefault && pc.gpu->device()->supportsFamily(MTL::GPUFamilyApple10);
}

Status loadGemmPsos(PrepareCtx& pc, OptGemmPsos& s) {
  if (std::string v = kernelSetting(pc, "f16.swiglu_il"); !v.empty() && v != "0" && v != "off") {
    if (std::sscanf(v.c_str(), "%dx%dx%d_%dx%d", &s.ilBm, &s.ilBn, &s.ilBk, &s.ilWm, &s.ilWn) != 5)
      return Status::error("f16.swiglu_il: expected BMxBNxBK_WMxWN, got '" + v + "'");
    if (!(s.swIl = pc.gpu->pipeline("lk_f16o_gemm_swiglu_il_" + v, true)))
      return Status::error("f16.swiglu_il: no kernel lk_f16o_gemm_swiglu_il_" + v + " (64x64x16_1x2, 64x64x32_2x2, 32x64x32_2x2, 32x32x32_2x2)");
  }
  s.skTarget = int(std::strtol(kernelSetting(pc, "f16.steel_splitk", "0").c_str(), nullptr, 10));
  s.shiftM = kernelSetting(pc, "f16.steel_shift_m", "0") == "1";
  s.steelSwzMb = std::atoi(kernelSetting(pc, "f16.steel_swizzle_mb", "0").c_str());
  if (s.skTarget > 0) {
    s.sk = pc.gpu->pipeline("lk_f16o_gemm_sk_nt_32x32x32_2x2");
    s.skReduce = pc.gpu->pipeline("lk_f16o_sk_reduce");
    s.skBuf = sharedSkBuffer(pc);
    if (!s.sk || !s.skReduce || !s.skBuf) s.skTarget = 0;
    if (s.skTarget > 0 && kernelSetting(pc, "f16.steel_splitk_epi", "0") == "1") {
      s.skNn = pc.gpu->pipeline("lk_f16o_gemm_sk_32x32x32_2x2");
      s.skReduceEpi = pc.gpu->pipeline("lk_f16o_sk_reduce_epi");
      if (!s.skNn || !s.skReduceEpi) return Status::error("f16.steel_splitk_epi: missing split-K kernels");
    }
  }
  // Steel tiles: the defaults, or "BMxBNxBK_WMxWN" from f16.steel_big / f16.steel_small (instantiated variants only:
  // f16_fused.metal LKO_GEMM_TILE).
  // Apple-library kernels only behind the master switch gpu.native_apple_kernels (user policy 2026-11-14: use them only
  // where we tried and failed to beat them)
  s.mpsMinRows = kernelSetting(pc, "gpu.native_apple_kernels", "0") == "1"
                     ? int(std::strtol(kernelSetting(pc, "f16.mps_gemm_min_rows", "0").c_str(), nullptr, 10))
                     : 0;
  if (s.mpsMinRows > 0) s.mps = std::shared_ptr<void>(mpsF16GemmCreate(*pc.gpu), mpsF16GemmDestroy);
  if (const std::string ev = kernelSetting(pc, "f16.mps_gemm_epi", "0"); s.mps && (ev == "1" || ev == "2")) {
    if (!(s.mpsEpi = pc.gpu->pipeline("lk_f16_bias_epi4"))) return Status::error("missing lk_f16_bias_epi4");
    s.mpsEpiAll = ev == "2";
    s.mpsEpiMinK = std::atoi(kernelSetting(pc, "f16.mps_gemm_epi_min_k", "0").c_str());
  }
  if (std::string v = kernelSetting(pc, "f16.steel_big_min_rows"); !v.empty()) {
    char* end = nullptr;
    const long r = std::strtol(v.c_str(), &end, 10);
    if (!end || *end || r < 0) return Status::error("f16.steel_big_min_rows: expected a row count, got '" + v + "'");
    s.bigMinRows = int(r);
  }
  if (std::string v = kernelSetting(pc, "f16.steel_big_min_n"); !v.empty()) {
    char* end = nullptr;
    const long r = std::strtol(v.c_str(), &end, 10);
    if (!end || *end || r < 0) return Status::error("f16.steel_big_min_n: expected a column count, got '" + v + "'");
    s.bigMinN = int(r);
  }
  s.midMaxRows = std::atoi(kernelSetting(pc, "f16.steel_mid_max_rows", "0").c_str());
  s.midMaxN = std::atoi(kernelSetting(pc, "f16.steel_mid_max_n", "4096").c_str());
  if (s.midMaxRows > 0) {
    std::string v = kernelSetting(pc, "f16.steel_mid", "64x32x32_2x2");
    if (std::sscanf(v.c_str(), "%dx%dx%d_%dx%d", &s.midTile.bm, &s.midTile.bn, &s.midTile.bk, &s.midTile.wm, &s.midTile.wn) != 5)
      return Status::error("f16.steel_mid: expected BMxBNxBK_WMxWN, got '" + v + "'");
    const std::string base = v == "64x64x32_2x2" ? "64x64" : v == "32x32x32_2x2" ? "32x32" : v;
    for (int tb = 0; tb < 2; ++tb) {
      const std::string g = "lk_f16o_gemm_" + base + (tb ? "_nt" : "");
      if (!(s.gemmMid[tb] = pc.gpu->pipeline(g))) return Status::error("missing " + g + " (f16.steel_mid)");
      if (kernelSetting(pc, "f16.gemm_aligned", "1") != "0") s.gemmMidAl[tb] = pc.gpu->pipelineBools(g, {{41, true}});
    }
  }
  if (kernelSetting(pc, "f16.gemm_db", "0") == "1") s.gemmDb = pc.gpu->pipelineBools("lk_f16o_gemm_64x64_nt_db", {{41, true}});
  const char* key[2] = {"f16.steel_big", "f16.steel_small"};
  for (int t = 0; t < 2; ++t) {
    std::string base = t == 0 ? "64x64" : "32x32";
    if (std::string v = kernelSetting(pc, key[t]); !v.empty()) {
      SteelTile x{};
      if (std::sscanf(v.c_str(), "%dx%dx%d_%dx%d", &x.bm, &x.bn, &x.bk, &x.wm, &x.wn) != 5)
        return Status::error(std::string(key[t]) + ": expected BMxBNxBK_WMxWN, got '" + v + "'");
      s.tile[t] = x;
      base = v == "64x64x32_2x2" ? "64x64" : v == "32x32x32_2x2" ? "32x32" : v;  // the defaults' own names
    }
    // f16.gemm_frag16 = 1: half A / B register fragments with float accumulators (default tiles only; own core
    // lkm::HalfFrag, 2026-12-03 research: llama.cpp mul_mm / metal-flash-attention keep fragments in half)
    const std::string fv = kernelSetting(pc, "f16.gemm_frag16", "0");
    const bool dflt = base == "64x64" || base == "32x32";
    const std::string acc = dflt && fv == "1" ? "_hf" : "";
    // f16.swiglu_one_loop = 1: the one-loop SwiGLU (A staged once per K step; default tiles, f32 accumulators only)
    const bool one = kernelSetting(pc, "f16.swiglu_one_loop", "0") == "1" && acc.empty() &&
                     (base == "64x64" || base == "32x32");
    for (int tb = 0; tb < 2; ++tb) {
      const std::string g = "lk_f16o_gemm_" + base + (tb ? "_nt" : "") + acc,
                        w = std::string(one ? "lk_f16o_gemm_swiglu1_" : "lk_f16o_gemm_swiglu_") + base + (tb ? "_nt" : "") + acc;
      if (!(s.gemm[t][tb] = pc.gpu->pipeline(g))) return Status::error("missing " + g + " (" + key[t] + ")");
      if (kernelSetting(pc, "f16.gemm_aligned", "1") != "0")
        s.gemmAl[t][tb] = pc.gpu->pipelineBools(g, {{41, true}});  // lk_gemm_al: M % BM == N % BN == K % BK == 0
      if (!(s.swiglu[t][tb] = pc.gpu->pipeline(w))) return Status::error("missing " + w + " (" + key[t] + ")");
    }
  }
  if (kernelSetting(pc, "f16.gemm_own", "0") == "1") {
    if (!(s.own[0] = pc.gpu->pipeline("lk_f16g_gemm_nt_64x64"))) return Status::error("missing lk_f16g_gemm_nt_64x64");
    if (!(s.own[1] = pc.gpu->pipeline("lk_f16g_gemm_nt_32x32"))) return Status::error("missing lk_f16g_gemm_nt_32x32");
    if (!(s.ownSw[0] = pc.gpu->pipeline("lk_f16g_gemm_swiglu_nt_64x64"))) return Status::error("missing lk_f16g_gemm_swiglu_nt_64x64");
    if (!(s.ownSw[1] = pc.gpu->pipeline("lk_f16g_gemm_swiglu_nt_32x32"))) return Status::error("missing lk_f16g_gemm_swiglu_nt_32x32");
    s.ownPlainBigMin = std::atoi(kernelSetting(pc, "f16.gemm_own_plain_big_min_rows", "512").c_str());
    if (kernelSetting(pc, "f16.gemm_own_swiglu1", "0") == "1") {
      if (!(s.ownSw1[0] = pc.gpu->pipeline("lk_f16g_gemm_swiglu1_nt_64x64"))) return Status::error("missing lk_f16g_gemm_swiglu1_nt_64x64");
      if (!(s.ownSw1[1] = pc.gpu->pipeline("lk_f16g_gemm_swiglu1_nt_32x64"))) return Status::error("missing lk_f16g_gemm_swiglu1_nt_32x64");
    }
    if (std::string t = kernelSetting(pc, "f16.gemm_own_tile"); !t.empty()) {
      s.ownFdirect = t.rfind("direct_", 0) == 0;
      const std::string fn = s.ownFdirect ? "lk_f16g_gemm_direct_nt_" + t.substr(7) : "lk_f16g_gemm_nt_" + t;
      if (!(s.ownF = pc.gpu->pipeline(fn))) return Status::error("f16.gemm_own_tile: no tile " + t);
      std::sscanf(t.c_str() + (s.ownFdirect ? 7 : t.rfind("db_", 0) == 0 ? 3 : 0), "%dx%d", &s.ownFbm, &s.ownFbn);
      if (s.ownFbm <= 0 || s.ownFbn <= 0) return Status::error("f16.gemm_own_tile: cannot parse " + t);
    }
  }
  for (uint32_t cw : {2u, 4u, 8u, 16u}) {
    const std::string fn = "lk_f16o_gemv_c" + std::to_string(cw);
    if (!(s.gemv[cw] = pc.gpu->pipeline(fn))) return Status::error("missing " + fn);
    if (!(s.gemvSw[cw] = pc.gpu->pipeline(fn + "_swiglu"))) return Status::error("missing " + fn + "_swiglu");
  }
  s.tensor = tensorGemmEnabled(pc);
  if (!s.tensor) return Status::ok();
  // Kernel flavour: "_nax" (MLX's register fragments in the neural accelerators' lane layout: valid on Apple10+ only;
  // iPhone 18 Pro Max, 2026-11-07: ~2x the layout-agnostic kernels, kernel slow tier + Qwen model tests passed) on
  // Apple10+ GPUs, else the layout-agnostic kernels (correct on any GPU: the Mac's forced runs). LOKINFER_F16T_KERNEL=
  // generic | nax | naxr overrides (naxr: the 128x128 plain GEMM with relaxed_precision, a measurement only: no gain).
  std::string flavour = pc.gpu->device()->supportsFamily(MTL::GPUFamilyApple10) ? "nax" : "generic";
  if (std::string e = kernelSetting(pc, "f16.tensor_kernel"); !e.empty()) flavour = e;
  const std::string pre = flavour == "generic" ? "" : "nax_";
  if (std::string e = kernelSetting(pc, "f16.tensor_tile"); !e.empty()) {
    for (int t = 0; t < kTensorTiles; ++t)
      if (std::to_string(kTensorTileBm[t]) + "x" + std::to_string(kTensorTileBn[t]) == e) s.tensorTile = t;
  }
  if (std::string e = kernelSetting(pc, "f16.tensor_tile_swiglu"); !e.empty()) {
    for (int t = 0; t < kTensorTiles; ++t)
      if (std::to_string(kTensorTileBm[t]) + "x" + std::to_string(kTensorTileBn[t]) == e) s.tensorTileSw = t;
  }
  if (flavour == "nax" && kernelSetting(pc, "f16.tensor_fast", "0") == "1")  // 2026-12-01 (L8.22)
    for (int t = 0; t < kTensorTiles; ++t)
      s.tgemmF[t] = pc.gpu->pipeline("lk_f16t_gemm_naxf_" + std::to_string(kTensorTileBm[t]) + "x" +
                                     std::to_string(kTensorTileBn[t]) + "_nt", true);
  if (flavour == "nax" && kernelSetting(pc, "f16.tensor_fastm", "0") == "1")  // 2026-12-11 (iPhone L1 LM qkv)
    for (int t = 0; t < kTensorTiles; ++t)
      if (!(s.tgemmM[t] = pc.gpu->pipeline("lk_f16t_gemm_naxm_" + std::to_string(kTensorTileBm[t]) + "x" +
                                           std::to_string(kTensorTileBn[t]) +
                                           (kernelSetting(pc, "f16.tensor_fastm_vb", "0") == "1" ? "_nt_vb" : "_nt"))))
        return Status::error("missing lk_f16t_gemm_naxm (f16.tensor_fastm)");
  {
    const std::string v = kernelSetting(pc, "f16.tensor_fastm_shift", "0");
    s.fastmShift = v == "1" ? 1 : v == "half" ? 2 : 0;
  }
  {
    const std::string v = kernelSetting(pc, "f16.tensor_sk_shift", "0");
    s.skShift = v == "1" ? 1 : v == "half" ? 2 : 0;
    s.skSpecShiftOnly = kernelSetting(pc, "f16.tensor_sk_spec", "0") == "shift";
  }
  const std::string fmEpiOpt = kernelSetting(pc, "f16.tensor_fastm_epi", "0");
  if (const auto d = fmEpiOpt.find('-'); d != std::string::npos) {
    s.fastmEpiLo = std::atoi(fmEpiOpt.substr(0, d).c_str());
    s.fastmEpiHi = std::atoi(fmEpiOpt.substr(d + 1).c_str());
  }
  if (s.tgemmM[0] && fmEpiOpt != "0" && !fmEpiOpt.empty())  // 2026-12-11 (iPhone L1 enc fc2 / LM o)
    for (int t = 0; t < kTensorTiles; ++t)
      for (int tb = 0; tb < 2; ++tb)
        for (int ep : {0, 1, 2, 3, 5, 9, 11}) {
          if (tb && (ep == 0 || ep > 5)) continue;  // nt e0 = tgemmM; nt has no clamp twins
          const std::string nm = "lk_f16t_gemm_naxm_" + std::to_string(kTensorTileBm[t]) + "x" +
                                 std::to_string(kTensorTileBn[t]) + (tb ? "_nt_e" : "_nn_e") + std::to_string(ep);
          if (!(s.tgemmME[t][tb][ep] = pc.gpu->pipeline(nm))) return Status::error("missing " + nm);
        }
  if (std::string e = kernelSetting(pc, "f16.tensor_fastm_rows"); !e.empty()) {
    const auto d = e.find('-');
    if (d == std::string::npos) return Status::error("f16.tensor_fastm_rows: lo-hi, got " + e);
    s.fastmLo = std::atoi(e.substr(0, d).c_str());
    s.fastmHi = std::atoi(e.substr(d + 1).c_str());
  }
  if (std::string e = kernelSetting(pc, "f16.tensor_fastm_tile"); !e.empty()) {
    for (int t = 0; t < kTensorTiles; ++t)
      if (std::to_string(kTensorTileBm[t]) + "x" + std::to_string(kTensorTileBn[t]) == e) s.fastmTile = t;
    if (s.fastmTile < 0) return Status::error("f16.tensor_fastm_tile: unknown tile " + e);
  }
  for (auto [key, dst] : {std::pair<const char*, std::vector<std::pair<int, int>>*>{"f16.tensor_fastm_shift_rows", &s.fastmShiftRows},
                          {"f16.tensor_sk_shift_rows", &s.skShiftRows}}) {
    const std::string e = kernelSetting(pc, key);
    size_t p0 = 0;
    while (!e.empty() && p0 < e.size()) {
      size_t p1 = e.find(';', p0);
      if (p1 == std::string::npos) p1 = e.size();
      const std::string item = e.substr(p0, p1 - p0);
      const auto d = item.find('-');
      if (d == std::string::npos) return Status::error(std::string(key) + ": lo-hi; lo-hi, got " + e);
      dst->push_back({std::atoi(item.c_str()), std::atoi(item.c_str() + d + 1)});
      p0 = p1 + 1;
    }
  }
  // 2026-12-11 (specialize, never regress): the tile only for the rows where a tune measured it faster
  if (std::string e = kernelSetting(pc, "f16.tensor_fastm_tile_rows"); !e.empty()) {
    size_t p0 = 0;
    while (p0 < e.size()) {
      size_t p1 = e.find(';', p0);
      if (p1 == std::string::npos) p1 = e.size();
      std::string item = e.substr(p0, p1 - p0);
      item.erase(0, item.find_first_not_of(' '));
      const auto d = item.find('-'), c = item.find(':');
      if (d == std::string::npos || c == std::string::npos || c < d)
        return Status::error("f16.tensor_fastm_tile_rows: lo-hi:TILE; ..., got " + e);
      int tt = -1;
      for (int t = 0; t < kTensorTiles; ++t)
        if (std::to_string(kTensorTileBm[t]) + "x" + std::to_string(kTensorTileBn[t]) == item.substr(c + 1)) tt = t;
      if (tt < 0) return Status::error("f16.tensor_fastm_tile_rows: unknown tile in " + item);
      s.fastmTileRows.push_back({std::atoi(item.c_str()), std::atoi(item.c_str() + d + 1), tt});
      p0 = p1 + 1;
    }
  }
  if (flavour == "nax") {
    s.tensorSmallMax = std::atoi(kernelSetting(pc, "f16.tensor_small_max_rows", "0").c_str());
    s.tensorSmallMin = std::atoi(kernelSetting(pc, "f16.tensor_small_min_rows", "0").c_str());
    if (s.tensorSmallMax > 0) {
      const std::string st = kernelSetting(pc, "f16.tensor_small_tile", "32x32");
      if (st != "32x32" && st != "32x64" && st != "16x64" && st != "32x128")
        return Status::error("f16.tensor_small_tile: 32x32 | 32x64 | 16x64 | 32x128, got " + st);
      s.smallBm = st == "16x64" ? 16 : 32;
      s.smallBn = st == "32x32" ? 32 : st == "32x128" ? 128 : 64;
      s.smallThreads = st == "32x128" ? 128 : 32;  // 32x128: 4 simdgroups (1 x 4) of 32x32
      // f16.tensor_small_devb = 1 (2026-12-08): transposed-B small tiles pass the weights to matmul2d as device tensor
      // views (MPP's own load path) instead of hand-loaded fragments; 32x32 / 32x32 k64 / 64x32 only
      const bool devb = kernelSetting(pc, "f16.tensor_small_devb", "0") == "1";
      const std::string db = devb ? "_db" : "";
      for (int tb = 0; tb < 2; ++tb) {
        const std::string sfx = st + (tb && st == "32x32" ? db : "") + (tb ? "_nt" : "");
        if (!(s.tsmall[tb] = pc.gpu->pipeline("lk_f16t_gemm_nax_" + sfx))) return Status::error("missing lk_f16t_gemm_nax_" + sfx);
        if (!(s.tswsmall[tb] = pc.gpu->pipeline("lk_f16t_gemm_swiglu_nax_" + sfx)))
          return Status::error("missing lk_f16t_gemm_swiglu_nax_" + sfx);
      }
      s.smallKs = std::atoi(kernelSetting(pc, "f16.tensor_small_kslice", "1").c_str());
      if (s.smallKs > 1) {
        if (st != "32x32" || (s.smallKs != 2 && s.smallKs != 4))
          return Status::error("f16.tensor_small_kslice: 2 | 4, with f16.tensor_small_tile 32x32");
        // f16.tensor_small_kslice_k64 = 1 (2026-12-08): sliced-K together with 64-deep K steps (MLX's thin-path pairing)
        const bool kk64 = kernelSetting(pc, "f16.tensor_small_kslice_k64", "0") == "1";
        const std::string ks = "32x32_ks" + std::to_string(s.smallKs) + (kk64 ? "_k64" : "") + "_nt";
        if (!(s.tsmallKs = pc.gpu->pipeline("lk_f16t_gemm_nax_" + ks)) ||
            !(s.tswsmallKs = pc.gpu->pipeline("lk_f16t_gemm_swiglu_nax_" + ks)))
          return Status::error("missing lk_f16t_gemm_*nax_" + ks);
      }
      const std::string k64 = kernelSetting(pc, "f16.tensor_small_k64", "0");
      if (k64.find('-') != std::string::npos) {
        s.k64Lo = std::atoi(k64.c_str());
        s.k64Hi = std::atoi(k64.c_str() + k64.find('-') + 1);
        s.k64Plain = true;
      }
      if (k64 == "1" || s.k64Plain) {
        if (st != "32x32") return Status::error("f16.tensor_small_k64 needs f16.tensor_small_tile 32x32");
        if (!(s.tsmallK64 = pc.gpu->pipeline("lk_f16t_gemm_nax_32x32_k64" + db + "_nt")) ||
            !(s.tswsmallK64 = pc.gpu->pipeline("lk_f16t_gemm_swiglu_nax_32x32_k64" + db + "_nt")))
          return Status::error("missing lk_f16t_gemm_*nax_32x32_k64_nt");
      }
      const std::string s64 = kernelSetting(pc, "f16.tensor_small_tile_m64", "");
      if (!s64.empty()) {
        if (s64 != "64x32" && s64 != "64x16") return Status::error("f16.tensor_small_tile_m64: 64x32 | 64x16, got " + s64);
        s.small64Bn = s64 == "64x32" ? 32 : 16;
        for (int tb = 0; tb < 2; ++tb) {
          const std::string sfx = s64 + (tb && s64 == "64x32" ? db : "") + (tb ? "_nt" : "");
          if (!(s.tsmall64[tb] = pc.gpu->pipeline("lk_f16t_gemm_nax_" + sfx)) ||
              !(s.tswsmall64[tb] = pc.gpu->pipeline("lk_f16t_gemm_swiglu_nax_" + sfx)))
            return Status::error("missing lk_f16t_gemm_*nax_" + sfx);
        }
      }
    }
  }
  if (flavour == "nax" && kernelSetting(pc, "f16.tensor_96", "0") == "1") {
    s.t96[0] = pc.gpu->pipeline("lk_f16t_gemm_nax_64x96");
    s.t96[1] = pc.gpu->pipeline("lk_f16t_gemm_nax_64x96_nt");
  }
  for (int t = 0; t < kTensorTiles; ++t) {
    const std::string tile = std::to_string(kTensorTileBm[t]) + "x" + std::to_string(kTensorTileBn[t]);
    // f16.tensor_v4 = 1 (2026-12-11, iPhone LM GEMM losers 88-500 rows): transposed-B NAX tiles with half4 fragment
    // loads in the K loop and a half4 epilogue on full tiles; taken at encode when k, n % 4 == 0 and rows 8-byte aligned
    // f16.tensor_v4_k64 = 1 (2026-12-11): the v4 tiles with 64-deep K steps (KK 4)
    const std::string v4n = kernelSetting(pc, "f16.tensor_v4_k64", "0") == "1" ? "_v4k64_nt" : "_v4_nt";
    if (flavour == "nax" && kernelSetting(pc, "f16.tensor_v4", "0") == "1" &&
        !(s.tgemmV4[t] = pc.gpu->pipeline("lk_f16t_gemm_nax_" + tile + v4n)))
      return Status::error("missing lk_f16t_gemm_nax_" + tile + v4n);
    s.tensorV4MaxK = std::atoi(kernelSetting(pc, "f16.tensor_v4_max_k", "0").c_str());
    for (int tb = 0; tb < 2; ++tb) {
      // f16.tensor_bk = 256 (2026-12-10): the NAX tiles' BK 256 twins (MLX's 's' / 'c' devices; default BK 512)
      const std::string bk = flavour == "nax" && kernelSetting(pc, "f16.tensor_bk", "512") == "256" ? "_bk256" : "";
      std::string fn = "lk_f16t_gemm_" + pre + tile + bk + (tb ? "_nt" : "");
      // f16.tensor_vb = 1 (2026-12-10): the transposed-B NAX tiles with MLX's per-K-step volatile compiler barrier
      if (flavour == "nax" && tb && bk.empty() && kernelSetting(pc, "f16.tensor_vb", "0") == "1") fn = "lk_f16t_gemm_nax_" + tile + "_vb_nt";
      // f16.tensor_trb = 1 (2026-12-11): [K, N] B tiles gather [N, K] fragments and run the transposed-B matmul2d (iPhone:
      // the non-transposed matmul2d was 5-15 % slower at 1455 / 3902 rows, gnt / gnn race)
      if (flavour == "nax" && !tb && bk.empty() && kernelSetting(pc, "f16.tensor_trb", "0") == "1") fn = "lk_f16t_gemm_nax_" + tile + "_trb";
      if (flavour == "naxr" && t == kT128x128 && !tb) fn = "lk_f16t_gemm_naxr_128x128";
      if (flavour == "naxr" && tb) fn = "lk_f16t_gemm_naxr_" + tile + "_nt";  // 2026-12-01: relaxed transposed-B tiles
      if (!(s.tgemm[t][tb] = pc.gpu->pipeline(fn))) return Status::error("missing " + fn);
    }
    for (int tb = 0; tb < 2; ++tb) {
      const std::string fn = "lk_f16t_gemm_swiglu_" + pre + tile + (tb ? "_nt" : "");
      if (!(s.tswiglu[t][tb] = pc.gpu->pipeline(fn))) return Status::error("missing " + fn);
    }
  }
  // f16.tensor_splitk = S (2 / 4; 0 = off): [N, K] GEMMs with K >= 3 max(M, N) (MLX's split-K NAX rule) split K into S
  // threadgroup slices of float partials, summed by lk_f16o_sk_reduce (+ residual)
  s.tensorSwz = int(std::strtol(kernelSetting(pc, "f16.tensor_swizzle", "-1").c_str(), nullptr, 10));
  s.swzFew = kernelSetting(pc, "f16.tensor_swizzle_few", "0") == "1";
  // f16.tensor_thin = "a-b" (2026-12-08): transposed-B GEMMs with a <= rows <= b on lk_f16t_gemm_thin (one 32x32x64
  // matmul2d per K chunk, weights read by MPP from device views, K split over f16.tensor_thin_ks simdgroups)
  if (std::string th = kernelSetting(pc, "f16.tensor_thin", ""); flavour == "nax" && th.find('-') != std::string::npos) {
    s.thinLo = std::atoi(th.c_str());
    s.thinHi = std::atoi(th.c_str() + th.find('-') + 1);
    s.thinKs = std::atoi(kernelSetting(pc, "f16.tensor_thin_ks", "4").c_str());
    s.thinSwKs = std::atoi(kernelSetting(pc, "f16.tensor_thin_sw_ks", std::to_string(s.thinKs)).c_str());
    for (int v : {s.thinKs, s.thinSwKs})
      if (v != 1 && v != 2 && v != 4) return Status::error("f16.tensor_thin_ks: 1 | 2 | 4");
    // f16.tensor_thin_shift = 1 (2026-12-10): the last row block shifted back to a full tile (the *_sh pipelines)
    const std::string sh = kernelSetting(pc, "f16.tensor_thin_shift", "0") == "1" ? "_sh" : "";
    // f16.tensor_thin_bk = 64 | 128 (K per matmul2d chunk), f16.tensor_thin_rb = 1 | 2 (row blocks per threadgroup);
    // 2026-12-07, v0.0.3 T4 (Apple MPP guide BK 128; one threadgroup reading each weight block for all rows)
    const std::string bk = kernelSetting(pc, "f16.tensor_thin_bk", "64"), rb = kernelSetting(pc, "f16.tensor_thin_rb", "1");
    if ((bk != "64" && bk != "128") || (rb != "1" && rb != "2")) return Status::error("f16.tensor_thin_bk: 64 | 128, _rb: 1 | 2");
    s.thinRb = rb == "2" ? 2 : 1;
    const std::string x = (bk == "128" ? std::string("_bk128") : "") + (s.thinRb == 2 ? "_rb2" : "");
    if (!x.empty() && (s.thinKs > 2 || s.thinSwKs > 2)) return Status::error("f16.tensor_thin_bk / _rb need ks 1 | 2");
    auto fr = parseTuneRule(kernelSetting(pc, "f16.tensor_thin_f32_ks", std::to_string(s.thinKs)));
    if (!fr) return Status::error("f16.tensor_thin_f32_ks: " + fr.status().message());
    s.thinF32Rule = std::move(*fr);
    for (size_t i = 0; x.empty() && i <= s.thinF32Rule.steps.size(); ++i) {
      const std::string& c = i < s.thinF32Rule.steps.size() ? s.thinF32Rule.steps[i].second : s.thinF32Rule.otherwise;
      const int ks = std::atoi(c.c_str()), ix = ks == 1 ? 0 : ks == 2 ? 1 : ks == 4 ? 2 : -1;
      if (ix < 0 || std::to_string(ks) != c) return Status::error("f16.tensor_thin_f32_ks: choices 1 | 2 | 4, got '" + c + "'");
      if (!s.thinF32Ks[ix] && !(s.thinF32Ks[ix] = pc.gpu->pipeline("lk_f16t_gemm_thin_ks" + c + "_f32" + sh)))
        return Status::error("missing lk_f16t_gemm_thin_ks" + c + "_f32" + sh);
      s.thinF32 = s.thinF32Ks[ix];
    }
    for (int big = 0; big < 2; ++big) {
      const char* key = big ? "f16.tensor_thin_rows_bigk" : "f16.tensor_thin_rows";
      if (std::string rr = kernelSetting(pc, key); !rr.empty()) {
        auto r = parseTuneRule(rr);
        if (!r) return Status::error(std::string(key) + ": " + r.status().message());
        if (!r->constant() && r->var != "rows") return Status::error(std::string(key) + ": a rule over rows");
        for (size_t i = 0; i <= r->steps.size(); ++i) {
          const std::string& c = i < r->steps.size() ? r->steps[i].second : r->otherwise;
          if (c != "on" && c != "off") return Status::error(std::string(key) + ": values on | off");
        }
        (big ? s.thinRowsBigKRule : s.thinRowsRule) = std::move(*r);
        (big ? s.thinByRowsBigK : s.thinByRows) = true;
      }
    }
    if (std::string nr = kernelSetting(pc, "f16.tensor_thin_ks_n"); !nr.empty()) {
      auto r = parseTuneRule(nr);
      if (!r) return Status::error("f16.tensor_thin_ks_n: " + r.status().message());
      if (!x.empty()) return Status::error("f16.tensor_thin_ks_n: not with f16.tensor_thin_bk / _rb");
      if (!r->constant() && r->var != "n") return Status::error("f16.tensor_thin_ks_n: a rule over n");
      s.thinNRule = std::move(*r);
      s.thinByN = true;
      for (size_t i = 0; i <= s.thinNRule.steps.size(); ++i) {
        const std::string& c = i < s.thinNRule.steps.size() ? s.thinNRule.steps[i].second : s.thinNRule.otherwise;
        if (c == "off") continue;
        const int ks = std::atoi(c.c_str()), ix = ks == 1 ? 0 : ks == 2 ? 1 : ks == 4 ? 2 : -1;
        if (ix < 0 || std::to_string(ks) != c) return Status::error("f16.tensor_thin_ks_n: choices 1 | 2 | 4 | off, got '" + c + "'");
        if (!s.thinKsPso[ix] && !(s.thinKsPso[ix] = pc.gpu->pipeline("lk_f16t_gemm_thin_ks" + c + sh)))
          return Status::error("missing lk_f16t_gemm_thin_ks" + c + sh);
      }
    }
    if (!(s.thin[0] = pc.gpu->pipeline("lk_f16t_gemm_thin_ks" + std::to_string(s.thinKs) + x + sh)) ||
        !(s.thin[1] = pc.gpu->pipeline("lk_f16t_gemm_thin_sw_ks" + std::to_string(s.thinSwKs) + x + sh)))
      return Status::error("missing lk_f16t_gemm_thin_*" + x);
  }
  // f16.tensor_mpp = "a-b" (2026-12-10, S10 iPhone mid-row GEMMs): transposed-B GEMMs with a <= rows <= b on
  // lk_f16t_gemm_mpp (one matmul2d of f16.tensor_mpp_tile per threadgroup, K chunks of f16.tensor_mpp_bk, run by
  // f16.tensor_mpp_sg simdgroups; A and B read by MPP from device views). Takes precedence over f16.tensor_thin.
  if (std::string mr = kernelSetting(pc, "f16.tensor_mpp", ""); flavour == "nax" && mr.find('-') != std::string::npos) {
    s.mppLo = std::atoi(mr.c_str());
    s.mppHi = std::atoi(mr.c_str() + mr.find('-') + 1);
    const std::string tile = kernelSetting(pc, "f16.tensor_mpp_tile", "64x64"), bk = kernelSetting(pc, "f16.tensor_mpp_bk", "64"),
                      sg = kernelSetting(pc, "f16.tensor_mpp_sg", "4");
    s.mppOm = std::atoi(tile.c_str());
    s.mppOn = tile.find('x') != std::string::npos ? std::atoi(tile.c_str() + tile.find('x') + 1) : 0;
    s.mppEs = std::atoi(sg.c_str());
    const std::string suf = tile + "_k" + bk + "_s" + sg;
    if (!(s.mpp[0] = pc.gpu->pipeline("lk_f16t_gemm_mpp_" + suf)) || !(s.mpp[1] = pc.gpu->pipeline("lk_f16t_gemm_mpp_sw_" + suf)))
      return Status::error("missing lk_f16t_gemm_mpp_" + suf + " (f16.tensor_mpp_tile / _bk / _sg)");
  }
  // 2026-12-11 (iPhone encoder fc2: splits 4 best at 26 / 103 rows, 2 at 52): a rows rule picks S per call; tskSplits =
  // the largest choice (setup + enable test)
  {
    const std::string v = kernelSetting(pc, "f16.tensor_splitk", "0");
    if (v.find(':') != std::string::npos) {
      auto r = parseTuneRule(v);
      if (!r) return Status::error("f16.tensor_splitk: " + r.status().message());
      s.tskRule = std::move(*r);
      s.tskHasRule = true;
      s.tskSplits = 0;
      for (size_t i = 0; i <= s.tskRule.steps.size(); ++i) {
        const std::string& c = i < s.tskRule.steps.size() ? s.tskRule.steps[i].second : s.tskRule.otherwise;
        const int x = std::atoi(c.c_str());
        if (std::to_string(x) != c || (x != 0 && x != 1 && x != 2 && x != 4 && x != 8))
          return Status::error("f16.tensor_splitk: choices 0 | 1 | 2 | 4 | 8, got '" + c + "'");
        s.tskSplits = std::max(s.tskSplits, x);
      }
    } else {
      s.tskSplits = int(std::strtol(v.c_str(), nullptr, 10));
    }
  }
  s.tskMaxRows = int(std::strtol(kernelSetting(pc, "f16.tensor_splitk_max_rows", "0").c_str(), nullptr, 10));
  s.tskMinRows = int(std::strtol(kernelSetting(pc, "f16.tensor_splitk_min_rows", "0").c_str(), nullptr, 10));
  if (s.tskSplits > 1 && flavour == "nax") {
    for (int t = 0; t < kTensorTiles; ++t) {
      const std::string tile = std::to_string(kTensorTileBm[t]) + "x" + std::to_string(kTensorTileBn[t]);
      // f16.tensor_splitk_bk = 256 (2026-12-11): the transposed-B split-K tiles' BK 256 twins (MLX's split-K NAX K step)
      const std::string skbk = kernelSetting(pc, "f16.tensor_splitk_bk", "512") == "256" ? "_bk256" : "";
      // f16.tensor_splitk_grid1d = 1 (2026-12-11): MLX's 1D partition-major grid + float4 partial stores (B transposed)
      s.tskG1d = kernelSetting(pc, "f16.tensor_splitk_grid1d", "0") == "1";
      const std::string g1d = s.tskG1d ? "_g1d" : "";
      const std::string skvb = !g1d.empty() && skbk.empty() && kernelSetting(pc, "f16.tensor_sk_vb", "0") == "1" ? "_vb" : "";
      if (!(s.tsk[t] = pc.gpu->pipeline("lk_f16t_gemm_sk_nax_" + tile + skbk + g1d + skvb + "_nt"))) return Status::error("missing tensor split-K " + tile);
      if (!g1d.empty() && kernelSetting(pc, "f16.tensor_sk_spec", "0") != "0" &&
          !(s.tskS[t] = pc.gpu->pipeline("lk_f16t_gemm_sk_nax_" + tile + "_g1d_s_nt")))
        return Status::error("missing lk_f16t_gemm_sk_nax_" + tile + "_g1d_s_nt");
      s.tskNn[t] = pc.gpu->pipeline("lk_f16t_gemm_sk_nax_" + tile);
    }
    if (!s.skReduce) s.skReduce = pc.gpu->pipeline("lk_f16o_sk_reduce");
    s.tskReduceEpi = pc.gpu->pipeline("lk_f16o_sk_reduce_epi");  // bias / GELU / clamp epilogues (2026-12-10)
    if (!s.skBuf) s.skBuf = sharedSkBuffer(pc);
    if (!s.skReduce || !s.skBuf) s.tskSplits = 0;
  } else {
    s.tskSplits = 0;
  }
  return Status::ok();
}

Status prepareOptGemm(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new OptGemmPsos();
  Status st = loadGemmPsos(pc, *s);
  if (!st.isOk()) {
    delete s;
    return st;
  }
  *state = s;
  return Status::ok();
}
void destroyOptGemm(void* s) { delete static_cast<OptGemmPsos*>(s); }

struct OptGemmParams {
  int32_t m, n, k, lda, ldb, ldd, ldr, tilesN, tilesM, swizzleLog, kIters;
  uint32_t hasBias, act, hasRes, hasClamp;
  float lim;
  uint32_t shiftM = 0;  // lk_f16o_gemm: f16.steel_shift_m (partial last M tile moved up, aligned loads)
};

struct Epi {
  const BufRef* bias = nullptr;
  const BufRef* res = nullptr;  // [M, N] row-major, row stride N
  bool gelu = false, clamp = false;
  float lim = 0.f;
};

// Tensor-op tile for an [m, n] output: 64x128 when its grid has kTensorMinTiles threadgroups, else 64x64. 128x128
// (MLX's iPhone tile) only when forced: in-model A/B on the iPhone 2026-11-07 (--quick, forced tile vs a rule that
// started at 128x128): prefill 30 s 150.6 vs 165.3 ms, 300 s 1922 vs 2064, enc 30 s 59.9 vs 62.0, enc 300 s 565 vs
// 590 with 64x128.
constexpr uint64_t kTensorMinTiles = 32;
bool inRows(const std::vector<std::pair<int, int>>& v, int m) {
  if (v.empty()) return true;
  for (const auto& [lo, hi] : v)
    if (m >= lo && m <= hi) return true;
  return false;
}

int tensorTile(const OptGemmPsos& s, int m, int n) {
  if (s.tensorTile >= 0) return s.tensorTile;
  for (int t = kT64x128; t < kTensorTiles - 1; ++t) {
    const uint64_t tiles = uint64_t((m + kTensorTileBm[t] - 1) / kTensorTileBm[t]) *
                           uint64_t((n + kTensorTileBn[t] - 1) / kTensorTileBn[t]);
    if (tiles >= kTensorMinTiles) return t;
  }
  return kTensorTiles - 1;
}

// The tensor-op GEMM (f16_tensor.metal): same buffers and parameter block as the steel kernels (swiglu: a, b, out,
// params at 0..3; else a, b, bias, out, res, params at 0..5). MLX's swizzle for the phone: 1 once the grid has > 3
// row blocks.
void encodeTensor(GpuContext& g, const OptGemmPsos& s, const BufRef& a, uint64_t aOff, const BufRef& b, bool tb,
                  const Epi& e, bool swiglu, const BufRef& out, uint64_t outOff, int m, int n, int k) {
  if (tb && s.mpp[0] && m >= s.mppLo && m <= s.mppHi) {  // f16.tensor_mpp (2026-12-10)
    const int tilesM = (m + s.mppOm - 1) / s.mppOm, tilesN = (n + s.mppOn - 1) / s.mppOn;
    OptGemmParams p{m, n, k, k, k, n, n, tilesN, tilesM, 0, 0,
                    e.bias ? 1u : 0u, e.gelu ? 1u : 0u, e.res ? 1u : 0u, e.clamp ? 1u : 0u, e.lim};
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(a.mtlBuffer), a.offset + aOff);
    g.bind(1, static_cast<MTL::Buffer*>(b.mtlBuffer), b.offset);
    const BufRef& bb = e.bias ? *e.bias : out;
    g.bind(2, static_cast<MTL::Buffer*>(bb.mtlBuffer), bb.offset);
    g.bind(3, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset + outOff);
    const BufRef& rr = e.res ? *e.res : out;
    g.bind(4, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
    g.bindParams(5, &p, sizeof p);
    g.dispatchThreadgroups(s.mpp[swiglu ? 1 : 0], u32(tilesM * tilesN), 1, 1, u32(32 * s.mppEs), 1, 1);
    g.addWork((swiglu ? 4.0 : 2.0) * m * n * k);
    return;
  }
  if (tb && s.thin[0] && m >= s.thinLo && m <= s.thinHi &&
      (swiglu || !s.thinByN || s.thinNRule.pick(n) != "off") &&
      (swiglu || !(k > 2048 ? s.thinByRowsBigK : s.thinByRows) ||
       (k > 2048 ? s.thinRowsBigKRule : s.thinRowsRule).pick(m) != "off")) {  // f16.tensor_thin (2026-12-08)
    const int tilesM = (m + 31) / 32, tilesN = (n + 31) / 32;
    int ks = swiglu ? s.thinSwKs : s.thinKs;
    MTL::ComputePipelineState* tpso = s.thin[swiglu ? 1 : 0];
    if (!swiglu && s.thinByN) {
      ks = std::atoi(s.thinNRule.pick(n).c_str());
      tpso = s.thinKsPso[ks == 1 ? 0 : ks == 2 ? 1 : 2];
    }
    OptGemmParams p{m, n, k, k, k, n, n, tilesN, tilesM, 0, 0,
                    e.bias ? 1u : 0u, e.gelu ? 1u : 0u, e.res ? 1u : 0u, e.clamp ? 1u : 0u, e.lim};
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(a.mtlBuffer), a.offset + aOff);
    g.bind(1, static_cast<MTL::Buffer*>(b.mtlBuffer), b.offset);
    const BufRef& bb = e.bias ? *e.bias : out;
    g.bind(2, static_cast<MTL::Buffer*>(bb.mtlBuffer), bb.offset);
    g.bind(3, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset + outOff);
    const BufRef& rr = e.res ? *e.res : out;
    g.bind(4, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
    g.bindParams(5, &p, sizeof p);
    const int tmg = (tilesM + s.thinRb - 1) / s.thinRb;  // threadgroup rows (f16.tensor_thin_rb blocks each)
    g.dispatchThreadgroups(tpso, u32(tmg * tilesN), 1, 1, u32(32 * ks * s.thinRb), 1, 1);
    g.addWork((swiglu ? 4.0 : 2.0) * m * n * k);
    return;
  }
  // 2026-12-10 (S10 iPhone encoder fc2 26-52 rows 1.45x: MLX's split-K NAX takes every K >= 3 max(M, N) GEMM incl.
  // its bias, matmul.cpp:1050): bias / GELU / clamp epilogues through lk_f16o_sk_reduce_epi when N % 4 == 0
  const bool tskEpi = e.bias || e.gelu || e.clamp;
  if (!swiglu && (tb || s.tskNn[0]) && s.tskSplits > 1 && (!tskEpi || (s.tskReduceEpi && n % 4 == 0)) && m >= s.tskMinRows &&
      (k >= 3 * std::max(m, n) || m <= s.tskMaxRows)) {
    const int S = s.tskHasRule ? std::atoi(s.tskRule.pick(m).c_str()) : s.tskSplits;
    if (S > 1 && k % (S * 32) == 0 && size_t(S) * m * n * 4 <= kSkBytes) {
      const int t = tensorTile(s, m, n), bm = kTensorTileBm[t], bn = kTensorTileBn[t];
      const int tilesM = (m + bm - 1) / bm, tilesN = (n + bn - 1) / bn;
      OptGemmParams p{m, n, k / S, k, tb ? k : n, n, n, tilesN, tilesM, tilesM <= 3 ? 0 : 1, 0, 0, 0, 0, 0, 0.f};
      // 2026-12-11 g43 (LM down): the shifted edge tile wins x0.95-0.96 when m % BM >= BM / 2 (165 / 226 / 244 rows), loses
      // x1.01-1.07 on a thin edge (200 / 394 / 478 rows: 8-30 edge rows)
      p.shiftM = (s.skShift == 1 || (s.skShift == 2 && m % bm >= bm / 2)) && inRows(s.skShiftRows, m) ? 1u : 0u;
      g.beginDispatch();
      g.bind(0, static_cast<MTL::Buffer*>(a.mtlBuffer), a.offset + aOff);
      g.bind(1, static_cast<MTL::Buffer*>(b.mtlBuffer), b.offset);
      g.bind(2, s.skBuf, 0);
      g.bindParams(3, &p, sizeof p);
      const int swz = p.swizzleLog;
      if (tb && s.tskG1d)
        g.dispatchThreadgroups(tb && s.tskS[t] && (k / S) % 512 == 0 && (!s.skSpecShiftOnly || p.shiftM) ? s.tskS[t] : s.tsk[t], u32((tilesN << swz) * ((tilesM + (1 << swz) - 1) >> swz) * S), 1, 1,
                               u32(kTensorTileThreads[t]), 1, 1);
      else
        g.dispatchThreadgroups(tb ? s.tsk[t] : s.tskNn[t], u32(tilesN << swz), u32((tilesM + (1 << swz) - 1) >> swz), u32(S),
                               u32(kTensorTileThreads[t]), 1, 1);
      g.addWork(2.0 * m * n * k);
      if (tskEpi) {
        struct {
          uint32_t mn, S, n, flags;
          float lim;
        } qe{u32(m) * u32(n), u32(S), u32(n),
             (e.bias ? 1u : 0u) | (e.gelu ? 2u : 0u) | (e.res ? 4u : 0u) | (e.clamp ? 8u : 0u), e.lim};
        g.beginDispatch();  // reads the partials: barrier by default
        g.bind(0, s.skBuf, 0);
        const BufRef& rr = e.res ? *e.res : out;
        g.bind(1, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
        g.bind(2, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset + outOff);
        const BufRef& bb = e.bias ? *e.bias : out;
        g.bind(3, static_cast<MTL::Buffer*>(bb.mtlBuffer), bb.offset);
        g.bindParams(4, &qe, sizeof qe);
        g.dispatch(s.tskReduceEpi, (uint64_t(m) * n / 4), 1, 1, 256, 1, 1);
        return;
      }
      const uint32_t q[4] = {u32(m) * u32(n), u32(S), e.res ? 1u : 0u, 0u};
      g.beginDispatch();  // reads the partials: barrier by default
      g.bind(0, s.skBuf, 0);
      const BufRef& rr = e.res ? *e.res : out;
      g.bind(1, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
      g.bind(2, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset + outOff);
      g.bindParams(3, q, sizeof q);
      g.dispatch(s.skReduce, (uint64_t(m) * n / 4), 1, 1, 256, 1, 1);
      return;
    }
  }
  const bool small = m <= s.tensorSmallMax && m >= s.tensorSmallMin && s.tsmall[tb ? 1 : 0];
  const bool small64 = small && m <= 64 && s.tsmall64[tb ? 1 : 0];
  const bool smallKs = small && !small64 && tb && s.smallKs > 1 && s.tsmallKs && k % (s.smallKs * 32) == 0;
  const bool smallK64 = small && !small64 && !smallKs && tb && s.tsmallK64 &&
                        (!s.k64Plain || (!swiglu && m >= s.k64Lo && m <= s.k64Hi));
  // f16.tensor_fastm_rows / _tile (2026-12-11, iPhone L1 LM qkv tune): rows in range -> the any-M specialized kernel on
  // its own tile (64x128 at >= 380 rows: -5..-7 %)
  const int epiBits = (e.bias ? 1 : 0) | (e.res ? 2 : 0) | (e.gelu ? 4 : 0) | (e.clamp ? 8 : 0);
  MTL::ComputePipelineState* fmTwin = nullptr;  // f16.tensor_fastm_epi: the tile is fixed below, so look up per tile
  const bool fmEpi = s.tgemmME[0][0][0] != nullptr;
  // 2026-12-11 g44 (LM qkv): the specialized kernel with the shifted edge tile wins below the rows range too when the
  // edge tile is >= half full (174 / 225 / 382 rows x0.90 / 0.93 / 0.86), loses on a thin edge (146-151 / 200 rows)
  int fmTile = s.fastmTile;
  for (const auto& r : s.fastmTileRows)
    if (m >= r.lo && m <= r.hi) fmTile = r.t;
  const int fmBm = kTensorTileBm[fmTile >= 0 ? fmTile : 1];
  const bool fmHalf = s.fastmShift == 2 && m >= 32 && m % fmBm >= fmBm / 2;
  const bool fm = s.tgemmM[0] && !small && !swiglu && ((m >= s.fastmLo && m <= s.fastmHi) || fmHalf) && k % 512 == 0 && n % 4 == 0 &&
                  (out.offset + outOff) % 8 == 0 &&
                  (fmEpi ? (s.tgemmME[0][tb ? 1 : 0][epiBits] || (tb && epiBits == 0)) &&
                               (tb && epiBits == 0 || (m >= s.fastmEpiLo && m <= s.fastmEpiHi)) &&
                               (!e.bias || e.bias->offset % 8 == 0) && (!e.res || e.res->offset % 8 == 0)
                         : (tb && epiBits == 0));
  const bool use96 = !fm && !small && !swiglu && s.t96[tb ? 1 : 0] && s.tensorTile < 0 && n % 96 == 0 && n % 128 != 0;
  const int t = fm && fmTile >= 0 ? fmTile : swiglu && s.tensorTileSw >= 0 ? s.tensorTileSw : tensorTile(s, m, n),
            bm = small64 ? 64 : small ? s.smallBm : use96 ? 64 : kTensorTileBm[t],
            bn = small64 ? s.small64Bn : small ? s.smallBn : use96 ? 96 : kTensorTileBn[t];
  const int tilesM = (m + bm - 1) / bm, tilesN = (n + bn - 1) / bn;
  // f16.tensor_swizzle_few (2026-12-08, iPhone 48-row chains; MLX thin GEMM: "Threadgroups go along M first, so groups
  // that run together share B"): with 2-3 row blocks and swizzle 0 the grid walks N first, so the row blocks sharing a
  // weight column block run far apart and the weights stream from DRAM once per row block
  const int swz = tilesM <= 3 ? (s.swzFew && tilesM > 1 ? (tilesM == 2 ? 1 : 2) : 0) : (s.tensorSwz >= 0 ? s.tensorSwz : 1);
  OptGemmParams p{m, n, k, k, tb ? k : (swiglu ? 2 * n : n), n, n, tilesN, tilesM, swz, 0,
                  e.bias ? 1u : 0u, e.gelu ? 1u : 0u, e.res ? 1u : 0u, e.clamp ? 1u : 0u, e.lim};
  p.shiftM = fm && (s.fastmShift == 1 ? m >= 32 : fmHalf) && inRows(s.fastmShiftRows, m) ? 1u : 0u;  // f16.tensor_fastm_shift (naxm reads it; SM = 32 on every tile)
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(a.mtlBuffer), a.offset + aOff);
  g.bind(1, static_cast<MTL::Buffer*>(b.mtlBuffer), b.offset);
  if (swiglu) {
    g.bind(2, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset + outOff);
    g.bindParams(3, &p, sizeof p);
  } else {
    const BufRef& bb = e.bias ? *e.bias : out;
    g.bind(2, static_cast<MTL::Buffer*>(bb.mtlBuffer), bb.offset);
    g.bind(3, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset + outOff);
    const BufRef& rr = e.res ? *e.res : out;
    g.bind(4, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
    g.bindParams(5, &p, sizeof p);
  }
  const uint32_t gx = u32(tilesN) << swz, gy = u32((tilesM + (1 << swz) - 1) >> swz);
  // f16.tensor_fast: full tiles, K % 512 == 0, no epilogue, 8-byte aligned rows -> the compile-time specialized kernel
  MTL::ComputePipelineState* fast = !small && !swiglu && tb && !use96 && s.tgemmF[t] && !e.bias && !e.gelu && !e.res && !e.clamp &&
                                            m % bm == 0 && n % bn == 0 && k % 512 == 0 && n % 4 == 0 &&
                                            (out.offset + outOff) % 8 == 0
                                        ? s.tgemmF[t]
                                        : nullptr;
  // f16.tensor_fastm: the same specialization for any M (edge row tile guarded), when only m % bm rules tensor_fast out
  if (!fast && fm && n % bn == 0) {
    fmTwin = tb && epiBits == 0 ? s.tgemmM[t] : s.tgemmME[t][tb ? 1 : 0][epiBits];
    if (fmTwin) fast = fmTwin;
  }
  MTL::ComputePipelineState* pso = smallK64 ? (swiglu ? s.tswsmallK64 : s.tsmallK64)
                                   : smallKs ? (swiglu ? s.tswsmallKs : s.tsmallKs)
                                   : small64 ? (swiglu ? s.tswsmall64[tb ? 1 : 0] : s.tsmall64[tb ? 1 : 0])
                                   : small ? (swiglu ? s.tswsmall[tb ? 1 : 0] : s.tsmall[tb ? 1 : 0])
                                   : fast ? fast : use96 ? s.t96[tb ? 1 : 0] : swiglu ? s.tswiglu[t][tb ? 1 : 0]
                                   : (tb && s.tgemmV4[t] && n % 4 == 0 && k % 4 == 0 && (s.tensorV4MaxK == 0 || k <= s.tensorV4MaxK) && (a.offset + aOff) % 8 == 0 &&
                                      (out.offset + outOff) % 8 == 0 && b.offset % 8 == 0)
                                       ? s.tgemmV4[t]
                                       : s.tgemm[t][tb ? 1 : 0];
  g.dispatchThreadgroups(pso, gx, gy, 1, smallKs ? u32(32 * s.smallKs) : small64 ? 32u : small ? u32(s.smallThreads)
                         : use96 ? 192u : u32(kTensorTileThreads[t]), 1, 1);
  g.addWork((swiglu ? 4.0 : 2.0) * m * n * k);
}

// out (+outOff) [m, n] = epi(a (+aOff) [m, k] @ op(b)), b [k, n] or (tb) [n, k]; steel tiles, 64x64 or 32x32 (or
// the tensor-op kernels when enabled).
// Split-K (f16.steel_splitk = target threadgroup count): when the 32x32 grid has fewer tiles than the target and
// K >= max(M, N) (MLX's rule), S = 2 / 4 slices of K into float partials, then one reduce (+ residual). False = not
// applicable (the caller runs the plain GEMM).
bool encodeSteelSk(GpuContext& g, const OptGemmPsos& s, const BufRef& a, uint64_t aOff, const BufRef& b, const Epi& e,
                   const BufRef& out, uint64_t outOff, int m, int n, int k, bool tb = true) {
  const bool epi = e.bias || e.gelu || e.clamp;
  if (s.skTarget <= 0 || n % 4 || (epi && !s.skReduceEpi) || (!tb && !s.skNn)) return false;
  const int tm = (m + 31) / 32, tn = (n + 31) / 32;
  if (tm * tn >= s.skTarget || k < std::max(m, n)) return false;
  int S = s.skTarget / (tm * tn) >= 4 ? 4 : 2;  // tiles * S ~ the target (MLX: at most a few partitions here)
  while (S > 1 && (k % (S * 32) || size_t(S) * m * n * 4 > kSkBytes)) S /= 2;
  if (S < 2) return false;
  struct {
    int M, N, K, lda, ldb, tiles_n, tiles_m, k_iters, kc, shift_m;
  } p{m, n, k, k, tb ? k : n, tn, tm, k / S / 32, k / S, s.shiftM ? 1 : 0};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(a.mtlBuffer), a.offset + aOff);
  g.bind(1, static_cast<MTL::Buffer*>(b.mtlBuffer), b.offset);
  g.bind(2, s.skBuf, 0);
  g.bindParams(3, &p, sizeof p);
  g.dispatchThreadgroups(tb ? s.sk : s.skNn, u32(tn), u32(tm), u32(S), 128, 1, 1);
  g.addWork(2.0 * m * n * k);
  if (epi) {
    struct {
      uint32_t mn, S, n, flags;
      float lim;
    } q{u32(m) * u32(n), u32(S), u32(n),
        (e.bias ? 1u : 0u) | (e.gelu ? 2u : 0u) | (e.res ? 4u : 0u) | (e.clamp ? 8u : 0u), e.lim};
    g.beginDispatch();
    g.bind(0, s.skBuf, 0);
    const BufRef& rr = e.res ? *e.res : out;
    g.bind(1, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
    g.bind(2, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset + outOff);
    const BufRef& bb = e.bias ? *e.bias : out;
    g.bind(3, static_cast<MTL::Buffer*>(bb.mtlBuffer), bb.offset);
    g.bindParams(4, &q, sizeof q);
    g.dispatch(s.skReduceEpi, (uint64_t(m) * n / 4), 1, 1, 256, 1, 1);
    return true;
  }
  const uint32_t q[4] = {u32(m) * u32(n), u32(S), e.res ? 1u : 0u, 0u};
  g.beginDispatch();  // a later dispatch reading the partials: barrier by default
  g.bind(0, s.skBuf, 0);
  const BufRef& rr = e.res ? *e.res : out;
  g.bind(1, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
  g.bind(2, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset + outOff);
  g.bindParams(3, q, sizeof q);
  g.dispatch(s.skReduce, (uint64_t(m) * n / 4), 1, 1, 256, 1, 1);
  return true;
}

// swizzle_log for a steel GEMM (f16.steel_swizzle_mb): M tiles fastest for weights >= the threshold
int steelSwizzle(const OptGemmPsos& s, int tilesM, double weightBytes) {
  if (s.steelSwzMb <= 0 || weightBytes < s.steelSwzMb * 1e6 || tilesM <= 1) return 0;
  int l = 0;
  while ((1 << l) < tilesM && l < 8) ++l;
  return l;
}

void encodeSteel(GpuContext& g, const OptGemmPsos& s, const BufRef& a, uint64_t aOff, const BufRef& b, bool tb,
                 const Epi& e, const BufRef& out, uint64_t outOff, int m, int n, int k) {
  if (tb && s.mps && m >= s.mpsMinRows && !e.bias && !e.gelu && !e.clamp) {  // f16.mps_gemm_min_rows (I4.60d)
    encodeMpsF16GemmNt(g, s.mps.get(), a, aOff, b, e.res, out, outOff, m, n, k);
    return;
  }
  if (s.mpsEpi && (s.mpsEpiAll || e.res) && m >= s.mpsMinRows && k >= s.mpsEpiMinK && e.bias && n % 4 == 0 && e.bias->offset % 8 == 0 &&
      (out.offset + outOff) % 8 == 0) {  // f16.mps_gemm_epi: MPS (res + x w (^T)), then bias + act in place
    encodeMpsF16GemmNt(g, s.mps.get(), a, aOff, b, e.res, out, outOff, m, n, k, tb);
    struct {
      uint32_t n4, cols4, mode;
      float lim;
    } p{u32(int64_t(m) * n / 4), u32(n / 4), e.clamp ? 1u : e.gelu ? 2u : 0u, e.lim};
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset + outOff);
    g.bind(1, static_cast<MTL::Buffer*>(e.bias->mtlBuffer), e.bias->offset);
    g.bindParams(2, &p, sizeof p);
    g.dispatch(s.mpsEpi, p.n4, 1, 1, 256, 1, 1);
    return;
  }
  if (s.tensor) return encodeTensor(g, s, a, aOff, b, tb, e, false, out, outOff, m, n, k);
  if (s.ownF && tb && m >= s.bigMinRows && n >= s.bigMinN && k % 32 == 0 && n % 4 == 0 && (a.offset + aOff) % 16 == 0 && b.offset % 16 == 0 &&
      (out.offset + outOff) % 8 == 0 &&
      (!s.ownFdirect || (m % s.ownFbm == 0 && n % s.ownFbn == 0))) {  // f16.gemm_own_tile
    OptGemmParams p{m, n, k, k, k, n, n, (n + s.ownFbn - 1) / s.ownFbn, (m + s.ownFbm - 1) / s.ownFbm, 0, k / 32,
                    e.bias ? 1u : 0u, e.gelu ? 1u : 0u, e.res ? 1u : 0u, e.clamp ? 1u : 0u, e.lim, 0u};
    p.swizzleLog = steelSwizzle(s, p.tilesM, 2.0 * n * k);
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(a.mtlBuffer), a.offset + aOff);
    g.bind(1, static_cast<MTL::Buffer*>(b.mtlBuffer), b.offset);
    const BufRef& bb = e.bias ? *e.bias : out;
    g.bind(2, static_cast<MTL::Buffer*>(bb.mtlBuffer), bb.offset);
    g.bind(3, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset + outOff);
    const BufRef& rr = e.res ? *e.res : out;
    g.bind(4, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
    g.bindParams(5, &p, sizeof p);
    const int swz = p.swizzleLog;
    g.dispatchThreadgroups(s.ownF, u32(p.tilesN << swz), u32((p.tilesM + (1 << swz) - 1) >> swz), 1, 128, 1, 1);
    g.addWork(2.0 * m * n * k);
    return;
  }
  if ((tb || s.skNn) && encodeSteelSk(g, s, a, aOff, b, e, out, outOff, m, n, k, tb)) return;
  const int bigMin = s.own[0] && tb ? std::max(s.bigMinRows, s.ownPlainBigMin) : s.bigMinRows;
  const bool big = m >= bigMin && n >= s.bigMinN && uint64_t((m + 63) / 64) * uint64_t((n + 63) / 64) >= kOptMinTiles64;
  const bool mid = big && s.gemmMid[tb ? 1 : 0] && m < s.midMaxRows && n <= s.midMaxN;
  const SteelTile& tl = mid ? s.midTile : s.tile[big ? 0 : 1];
  OptGemmParams p{m, n, k, k, tb ? k : n, n, n, (n + tl.bn - 1) / tl.bn, (m + tl.bm - 1) / tl.bm, 0, k / tl.bk,
                  e.bias ? 1u : 0u, e.gelu ? 1u : 0u, e.res ? 1u : 0u, e.clamp ? 1u : 0u, e.lim, s.shiftM ? 1u : 0u};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(a.mtlBuffer), a.offset + aOff);
  g.bind(1, static_cast<MTL::Buffer*>(b.mtlBuffer), b.offset);
  const BufRef& bb = e.bias ? *e.bias : out;
  g.bind(2, static_cast<MTL::Buffer*>(bb.mtlBuffer), bb.offset);
  g.bind(3, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset + outOff);
  const BufRef& rr = e.res ? *e.res : out;
  g.bind(4, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
  g.bindParams(5, &p, sizeof p);
  const int swz = steelSwizzle(s, p.tilesM, 2.0 * n * k);
  p.swizzleLog = swz;
  g.bindParams(5, &p, sizeof p);
  // f16.gemm_own: the same tile / grid / parameter block on lokinfer's own kernel when its preconditions hold
  const bool ownTile = tl.bk == 32 && tl.wm == 2 && tl.wn == 2 && tl.bm == tl.bn && (tl.bm == 64 || tl.bm == 32);
  MTL::ComputePipelineState* own = tb && ownTile && k % 32 == 0 && n % 4 == 0 && s.own[tl.bm == 64 ? 0 : 1] &&
                                           (a.offset + aOff) % 16 == 0 && b.offset % 16 == 0 && (out.offset + outOff) % 8 == 0
                                       ? s.own[tl.bm == 64 ? 0 : 1]
                                       : nullptr;
  MTL::ComputePipelineState* pso = mid ? s.gemmMid[tb ? 1 : 0] : s.gemm[big ? 0 : 1][tb ? 1 : 0];
  MTL::ComputePipelineState* al = mid ? s.gemmMidAl[tb ? 1 : 0] : s.gemmAl[big ? 0 : 1][tb ? 1 : 0];
  // shift_m makes every M tile full (the last one moved up to end at row M): the aligned twin serves it too (2026-12-09
  // S10: at M = 1872 the generic build's 69 GPRs (704 threads / core vs 832) cost LM qkv ~3 % vs M = 2048)
  if ((m % tl.bm == 0 || (s.shiftM && m >= tl.bm)) && n % tl.bn == 0 && k % tl.bk == 0 && al) pso = al;
  if (pso == al && al && big && !mid && tb && s.gemmDb && tl.bm == 64 && tl.bn == 64 && tl.bk == 32 && tl.wm == 2 && tl.wn == 2)
    pso = s.gemmDb;
  g.dispatchThreadgroups(own ? own : pso, u32(p.tilesN << swz),
                         u32((p.tilesM + (1 << swz) - 1) >> swz), 1, u32(tl.wm * tl.wn * 32), 1, 1);
  g.addWork(2.0 * m * n * k);
}

// tb: b = [gate ; up] [2n, k] (rows) instead of [gate | up] [k, 2n].
void encodeSteelSwiglu(GpuContext& g, const OptGemmPsos& s, const BufRef& a, const BufRef& b, const BufRef& out, int m,
                       int n, int k, bool tb = false) {
  if (s.tensor) return encodeTensor(g, s, a, 0, b, tb, Epi{}, true, out, 0, m, n, k);
  if (tb && s.swIl && k % s.ilBk == 0 && k % 8 == 0 && a.offset % 16 == 0 && b.offset % 16 == 0) {  // f16.swiglu_il
    const int outs = s.ilBn / 2;
    OptGemmParams p{m, n, k, k, k, n, n, (n + outs - 1) / outs, (m + s.ilBm - 1) / s.ilBm, 0, k / s.ilBk, 0, 0, 0, 0, 0.f, 0u};
    p.swizzleLog = steelSwizzle(s, p.tilesM, 4.0 * n * k);
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(a.mtlBuffer), a.offset);
    g.bind(1, static_cast<MTL::Buffer*>(b.mtlBuffer), b.offset);
    g.bind(2, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    g.bindParams(3, &p, sizeof p);
    const int swz = p.swizzleLog;
    g.dispatchThreadgroups(s.swIl, u32(p.tilesN << swz), u32((p.tilesM + (1 << swz) - 1) >> swz), 1,
                           u32(s.ilWm * s.ilWn * 32), 1, 1);
    g.addWork(4.0 * m * n * k);
    return;
  }
  if (tb && s.ownSw1[0] && k % 32 == 0 && n % 2 == 0 && a.offset % 16 == 0 && b.offset % 16 == 0 && out.offset % 4 == 0) {
    const int bm = m >= s.bigMinRows && n >= s.bigMinN ? 64 : 32;  // f16.gemm_own_swiglu1: BM x 32 outputs per threadgroup
    OptGemmParams p{m, n, k, k, k, n, n, (n + 31) / 32, (m + bm - 1) / bm, 0, k / 32, 0, 0, 0, 0, 0.f, 0u};
    p.swizzleLog = steelSwizzle(s, p.tilesM, 4.0 * n * k);
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(a.mtlBuffer), a.offset);
    g.bind(1, static_cast<MTL::Buffer*>(b.mtlBuffer), b.offset);
    g.bind(2, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    g.bindParams(3, &p, sizeof p);
    const int swz = p.swizzleLog;
    g.dispatchThreadgroups(s.ownSw1[bm == 64 ? 0 : 1], u32(p.tilesN << swz), u32((p.tilesM + (1 << swz) - 1) >> swz), 1, 128,
                           1, 1);
    g.addWork(4.0 * m * n * k);
    return;
  }
  const bool big = m >= s.bigMinRows && n >= s.bigMinN && uint64_t((m + 63) / 64) * uint64_t((n + 63) / 64) >= kOptMinTiles64;
  const SteelTile& tl = s.tile[big ? 0 : 1];
  OptGemmParams p{m, n, k, k, tb ? k : 2 * n, n, n, (n + tl.bn - 1) / tl.bn, (m + tl.bm - 1) / tl.bm, 0, k / tl.bk, 0, 0,
                  0, 0, 0.f, s.shiftM ? 1u : 0u};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(a.mtlBuffer), a.offset);
  g.bind(1, static_cast<MTL::Buffer*>(b.mtlBuffer), b.offset);
  g.bind(2, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
  g.bindParams(3, &p, sizeof p);
  const int swz = steelSwizzle(s, p.tilesM, 4.0 * n * k);  // gate + up weights
  p.swizzleLog = swz;
  g.bindParams(3, &p, sizeof p);
  // f16.gemm_own: lokinfer's own SwiGLU kernel on the default tiles ([gate ; up] rows, 16-byte aligned operands)
  const bool ownTile = tl.bk == 32 && tl.wm == 2 && tl.wn == 2 && tl.bm == tl.bn && (tl.bm == 64 || tl.bm == 32);
  MTL::ComputePipelineState* own = tb && ownTile && k % 32 == 0 && n % 2 == 0 && s.ownSw[tl.bm == 64 ? 0 : 1] &&
                                           a.offset % 16 == 0 && b.offset % 16 == 0 && out.offset % 4 == 0
                                       ? s.ownSw[tl.bm == 64 ? 0 : 1]
                                       : nullptr;
  g.dispatchThreadgroups(own ? own : s.swiglu[big ? 0 : 1][tb ? 1 : 0], u32(p.tilesN << swz),
                         u32((p.tilesM + (1 << swz) - 1) >> swz), 1, u32(tl.wm * tl.wn * 32), 1, 1);
  g.addWork(4.0 * m * n * k);  // gate and up
}

uint32_t gemvCw(uint32_t n) {
  for (uint32_t cw : {16u, 8u, 4u}) 
    if ((n + 4 * cw - 1) / (4 * cw) >= kOptGemvGroups) return cw;
  return 2;
}

// M = 1: out [1, n] = epi(x [1, k] @ w [k, ldw]) (ldw = n, or 2n for SwiGLU).
void encodeGemv(GpuContext& g, const OptGemmPsos& s, const BufRef& x, const BufRef& w, const Epi& e, bool swiglu,
                const BufRef& out, uint32_t n, uint32_t k) {
  struct {
    uint32_t k, n, ldw, hasBias, act, hasRes, hasClamp;
    float lim;
  } p{k, n, swiglu ? 2 * n : n, e.bias ? 1u : 0u, e.gelu ? 1u : 0u, e.res ? 1u : 0u, e.clamp ? 1u : 0u, e.lim};
  const uint32_t cw = gemvCw(n);
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
  g.bind(1, static_cast<MTL::Buffer*>(w.mtlBuffer), w.offset);
  const BufRef& bb = e.bias ? *e.bias : out;
  g.bind(2, static_cast<MTL::Buffer*>(bb.mtlBuffer), bb.offset);
  g.bind(3, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
  const BufRef& rr = e.res ? *e.res : out;
  g.bind(4, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
  g.bindParams(5, &p, sizeof p);
  g.dispatchThreadgroups((swiglu ? s.gemvSw : s.gemv)[cw], (n + 4 * cw - 1) / (4 * cw), 1, 1, 256, 1, 1);
}

// gemm*_opt: ptrs x, w, [b], [res], out. ints x(M, K), w(K, Nw), [b(N)], [res(M, N)], out(M, N); floats [lim].
// SwiGLU: Nw = 2N.
// Nk (2026-12-11, *_nk_opt encoder ops): w f16[N, K] (HF Linear's layout; ints x(M, K), w(N, K)) through the same
// GEMM paths with the transposed-B flag: on the A20 the NN matmul2d ([K, N] B) ran 5-15 % slower than NT at the
// encoder's big M (gnt / gnn race, 3902 rows 25.7 vs 29.5 ms). M = 1 takes the GEMM path too (the encoder has no GEMV).
template <bool Bias, bool Gelu, bool Res, bool Clamp, bool Swiglu, bool Nk = false>
void runOptGemm(ExecCtx& ctx, const KernelArgs& a) {
  static_assert(!(Nk && Swiglu), "no [N, K] SwiGLU here (rmsnorm_gemm_swiglu_nk_opt)");
  GpuContext& g = *ctx.gpu;
  const auto& s = *static_cast<const OptGemmPsos*>(a.state);
  const int64_t m = a.ints[0], k = a.ints[1], nw = Nk ? a.ints[2] : a.ints[3], n = Swiglu ? nw / 2 : nw;
  if (m == 0 || n == 0) return;
  constexpr uint32_t bi = 2, ri = 2 + (Bias ? 1 : 0), oi = ri + (Res ? 1 : 0);
  Epi e;
  if (Bias) e.bias = &a.bufs[bi];
  if (Res) e.res = &a.bufs[ri];
  e.gelu = Gelu;
  e.clamp = Clamp;
  e.lim = Clamp ? static_cast<float>(a.floats[0]) : 0.f;
  if (m == 1 && !Nk) return encodeGemv(g, s, a.bufs[0], a.bufs[1], e, Swiglu, a.bufs[oi], u32(n), u32(k));
  if (Swiglu) return encodeSteelSwiglu(g, s, a.bufs[0], a.bufs[1], a.bufs[oi], int(m), int(n), int(k));
  encodeSteel(g, s, a.bufs[0], 0, a.bufs[1], Nk, e, a.bufs[oi], 0, int(m), int(n), int(k));
}

// ---- layernorm_gemm_bias[_gelu]_opt: ptrs x, g, b, w, bias, out, ws. ints x(M, K), g(K), b(K), w(K, N), bias(N),
// out(M, N), ws(M, K); floats eps. LayerNorm fused into the GEMM's A load (lk_f16o_gemm_ln_<tile>: per-threadgroup row
// statistics + normalize the staged A tile; f16.ln_gemm_fused = 1, off by default) when the GEMM would run a plain steel
// tile; else (default; GEMV, tensor-op GEMMs, split-K) the standalone LayerNorm into the scratch ws + the same GEMM as
// gemm_bias[_gelu]_opt. 2026-12-09 race vs MLX (layer_norm + Linears, chained): the fused kernel lost to the two
// dispatches at every encoder row (LN+qkv 26 rows 0.649 vs ~0.62, 383: 1.058, 1455: 1.643; LN+fc1 104: 1.288): every
// column tile re-reads its rows for the statistics (N / BN times) and the A-tile transform slows the K loop.
struct LnGemmPsos {
  OptGemmPsos gemm;
  LayerNormPsos ln;
  MTL::ComputePipelineState* fused[3] = {};  // 32x32x32_2x2, 64x32x32_2x2, 64x64x32_2x2
  bool on = true;
};
Status prepareLnGemm(PrepareCtx& pc, const Op& op, void** state) {
  auto* s = new LnGemmPsos();
  Status st = loadGemmPsos(pc, s->gemm);
  void* lnState = nullptr;
  if (st.isOk()) st = prepareLayerNorm(pc, op, &lnState);
  if (lnState) {
    s->ln = *static_cast<LayerNormPsos*>(lnState);
    destroyLayerNorm(lnState);
  }
  s->on = kernelSetting(pc, "f16.ln_gemm_fused", "0") == "1";
  const char* names[3] = {"lk_f16o_gemm_ln_32x32x32_2x2", "lk_f16o_gemm_ln_64x32x32_2x2", "lk_f16o_gemm_ln_64x64x32_2x2"};
  for (int i = 0; i < 3 && st.isOk(); ++i)
    if (!(s->fused[i] = pc.gpu->pipeline(names[i]))) st = Status::error(std::string("missing ") + names[i]);
  if (!st.isOk()) {
    delete s;
    return st;
  }
  *state = s;
  return Status::ok();
}
void destroyLnGemm(void* s) { delete static_cast<LnGemmPsos*>(s); }

// The fused kernel for the tile encodeSteel would pick for B = [K, N] with a bias (+ GELU) epilogue, or nullptr when
// encodeSteel would take another path (tensor ops, split-K) or the tile has no fused instance.
MTL::ComputePipelineState* lnGemmPick(const LnGemmPsos& s, int m, int n, int k, SteelTile* tl) {
  const OptGemmPsos& g = s.gemm;
  if (!s.on || g.tensor || m < 2 || k % 32 || k % 4) return nullptr;
  if (g.skTarget > 0 && g.skNn && g.skReduceEpi && n % 4 == 0) {  // encodeSteelSk's own test (B = [K, N])
    const int tm = (m + 31) / 32, tn = (n + 31) / 32;
    if (tm * tn < g.skTarget && k >= std::max(m, n)) return nullptr;
  }
  const bool big = m >= g.bigMinRows && n >= g.bigMinN && uint64_t((m + 63) / 64) * uint64_t((n + 63) / 64) >= kOptMinTiles64;
  const bool mid = big && g.gemmMid[0] && m < g.midMaxRows && n <= g.midMaxN;
  *tl = mid ? g.midTile : g.tile[big ? 0 : 1];
  if (tl->bk != 32 || tl->wm != 2 || tl->wn != 2) return nullptr;
  if (tl->bm == 32 && tl->bn == 32) return s.fused[0];
  if (tl->bm == 64 && tl->bn == 32) return s.fused[1];
  if (tl->bm == 64 && tl->bn == 64) return s.fused[2];
  return nullptr;
}

// Nk: w f16[N, K] (ints x(M, K), g(K), b(K), w(N, K)): the standalone LayerNorm + the transposed-B GEMM (the fused
// LN-in-A-load kernels are [K, N] only and lost to the two dispatches anyway, 2026-12-09).
template <bool Gelu, bool Nk = false>
void runLnGemm(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const auto& s = *static_cast<const LnGemmPsos*>(a.state);
  const int64_t m = a.ints[0], k = a.ints[1], n = Nk ? a.ints[4] : a.ints[5];
  if (m == 0 || n == 0) return;
  const float eps = static_cast<float>(a.floats[0]);
  const BufRef &x = a.bufs[0], &gam = a.bufs[1], &bet = a.bufs[2], &w = a.bufs[3], &bias = a.bufs[4], &out = a.bufs[5],
               &ws = a.bufs[6];
  Epi e;
  e.bias = &bias;
  e.gelu = Gelu;
  SteelTile tl{};
  MTL::ComputePipelineState* pso = Nk ? nullptr : lnGemmPick(s, int(m), int(n), int(k), &tl);
  for (const BufRef* r : {&x, &gam, &bet, &w}) pso = r->offset % 8 == 0 ? pso : nullptr;
  if (pso) {
    OptGemmParams p{int(m), int(n), int(k), int(k), int(n), int(n), int(n), (int(n) + tl.bn - 1) / tl.bn,
                    (int(m) + tl.bm - 1) / tl.bm, 0, int(k) / tl.bk, 1u, Gelu ? 1u : 0u, 0u, 0u, 0.f, 0u};
    p.swizzleLog = steelSwizzle(s.gemm, p.tilesM, 2.0 * n * k);
    const float lp[1] = {eps};
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
    g.bind(1, static_cast<MTL::Buffer*>(w.mtlBuffer), w.offset);
    g.bind(2, static_cast<MTL::Buffer*>(bias.mtlBuffer), bias.offset);
    g.bind(3, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    g.bind(4, static_cast<MTL::Buffer*>(gam.mtlBuffer), gam.offset);
    g.bindParams(5, &p, sizeof p);
    g.bind(6, static_cast<MTL::Buffer*>(bet.mtlBuffer), bet.offset);
    g.bindParams(7, lp, sizeof lp);
    const int swz = p.swizzleLog;
    g.dispatchThreadgroups(pso, u32(p.tilesN << swz), u32((p.tilesM + (1 << swz) - 1) >> swz), 1, 128, 1, 1);
    g.addWork(2.0 * m * n * k);
    return;
  }
  // fallback: LayerNorm into ws, then the GEMM
  NormParams np{u32(m), u32(k), eps};
  bool aligned = np.cols % 4 == 0 && np.cols <= 4096 && x.offset % 8 == 0 && gam.offset % 8 == 0 &&
                 bet.offset % 8 == 0 && ws.offset % 8 == 0;
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
  g.bind(1, static_cast<MTL::Buffer*>(gam.mtlBuffer), gam.offset);
  g.bind(2, static_cast<MTL::Buffer*>(bet.mtlBuffer), bet.offset);
  g.bind(3, static_cast<MTL::Buffer*>(ws.mtlBuffer), ws.offset);
  g.bindParams(4, &np, sizeof np);
  if (aligned)
    g.dispatchThreadgroups(s.ln.v4, np.rows, 1, 1,
                           std::min<uint32_t>(256, std::max<uint32_t>(32, (np.cols / 16 + 31) / 32 * 32)), 1, 1);
  else
    g.dispatchThreadgroups(s.ln.basic, np.rows, 1, 1, normThreads(np.cols), 1, 1);
  if (m == 1 && !Nk) return encodeGemv(g, s.gemm, ws, w, e, false, out, u32(n), u32(k));
  encodeSteel(g, s.gemm, ws, 0, w, Nk, e, out, 0, int(m), int(n), int(k));
}

// rmsnorm_gemm[_swiglu]_opt: ptrs x, g, w, out, ws. ints x(M, K), g(K), w(K, Nw), out(M, N), ws(M, K); floats eps.
// M = 1 (decode) and K <= 4096: one fused dispatch (lk_f16o_rms_gemv: each threadgroup normalizes the row itself; ws
// is not written). Else rmsnorm into the workspace ws, then the optimized GEMM / GEMV on it (a kernel's later dispatch
// gets a barrier by default).
struct RmsGemmPsos {
  OptGemmPsos gemm;
  bool fusedRms = true;  // f16.rms_gemv_fused_kn: M = 1 rmsnorm in each GEMV threadgroup (default), else a separate dispatch
  MTL::ComputePipelineState* rms = nullptr;
  MTL::ComputePipelineState* fused[17] = {};  // by cw
  MTL::ComputePipelineState* fusedSw[17] = {};
};
constexpr uint32_t kRmsGemvMaxK = 4096;  // LKO_RMS_MAXK (f16_fused.metal)

Status prepareRmsGemm(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new RmsGemmPsos();
  Status st = loadGemmPsos(pc, s->gemm);
  s->fusedRms = kernelSetting(pc, "f16.rms_gemv_fused_kn", "1") != "0";
  if (st.isOk() && !(s->rms = pc.gpu->pipeline("lk_f16_rmsnorm"))) st = Status::error("missing lk_f16_rmsnorm");
  for (uint32_t cw : {2u, 4u, 8u, 16u}) {
    if (!st.isOk()) break;
    const std::string fn = "lk_f16o_rms_gemv_c" + std::to_string(cw);
    if (!(s->fused[cw] = pc.gpu->pipeline(fn))) st = Status::error("missing " + fn);
    else if (!(s->fusedSw[cw] = pc.gpu->pipeline(fn + "_swiglu"))) st = Status::error("missing " + fn + "_swiglu");
  }
  if (!st.isOk()) {
    delete s;
    return st;
  }
  *state = s;
  return Status::ok();
}
void destroyRmsGemm(void* s) { delete static_cast<RmsGemmPsos*>(s); }

template <bool Swiglu>
void runRmsGemm(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const auto& s = *static_cast<const RmsGemmPsos*>(a.state);
  const int64_t m = a.ints[0], k = a.ints[1], nw = a.ints[4], n = Swiglu ? nw / 2 : nw;
  if (m == 0 || n == 0) return;
  const float eps = static_cast<float>(a.floats[0]);
  const BufRef &x = a.bufs[0], &gam = a.bufs[1], &w = a.bufs[2], &out = a.bufs[3], &ws = a.bufs[4];
  if (m == 1 && k <= kRmsGemvMaxK && s.fusedRms) {
    struct {
      uint32_t k, n, ldw;
      float eps;
    } p{u32(k), u32(n), u32(Swiglu ? 2 * n : n), eps};
    const uint32_t cw = gemvCw(u32(n));
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
    g.bind(1, static_cast<MTL::Buffer*>(gam.mtlBuffer), gam.offset);
    g.bind(2, static_cast<MTL::Buffer*>(w.mtlBuffer), w.offset);
    g.bind(3, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    g.bindParams(4, &p, sizeof p);
    g.dispatchThreadgroups((Swiglu ? s.fusedSw : s.fused)[cw], (u32(n) + 4 * cw - 1) / (4 * cw), 1, 1, 256, 1, 1);
    return;
  }
  NormParams np{u32(m), u32(k), eps};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
  g.bind(1, static_cast<MTL::Buffer*>(gam.mtlBuffer), gam.offset);
  g.bind(2, static_cast<MTL::Buffer*>(ws.mtlBuffer), ws.offset);
  g.bindParams(3, &np, sizeof np);
  g.dispatchThreadgroups(s.rms, np.rows, 1, 1, normThreads(np.cols), 1, 1);
  const Epi e;
  if (m == 1) return encodeGemv(g, s.gemm, ws, w, e, Swiglu, out, u32(n), u32(k));
  if (Swiglu) return encodeSteelSwiglu(g, s.gemm, ws, w, out, int(m), int(n), int(k));
  encodeSteel(g, s.gemm, ws, 0, w, false, e, out, 0, int(m), int(n), int(k));
}

// ---- [N, K] weights (HF Linear's layout; gemm_add_nk_opt / rmsnorm_gemm[_swiglu]_nk_opt) ------------------------
// M = 1: lk_f16o_[rms_]gemv_nk (contiguous weight rows); M > 1: the same GEMMs as the [K, N] ops with B transposed.
// Shape per op (SG simdgroups x R columns each) from RuntimeOptions "f16.gemv_nk" = "<SG>x<R>" (tuning), else the
// default below.
// The rms variants normalize the row in every threadgroup, so they want bigger threadgroups (fewer prologues):
// f16.gemv_nk_rms (in-model 2026-11-09: 8 rows per threadgroup lost 12-16 % to the [K, N] kernels on qkv / gate|up).
struct NkPsos {
  OptGemmPsos gemm;
  MTL::ComputePipelineState* rms = nullptr;  // rmsnorm into ws (M > 1)
  // f16.rms_gemm_epi = "<lo>-<hi>" rows (2026-12-11): rstd per row (lk_f16_rstd) + lk_f16t_rmsgemm_nax (gamma on the A
  // loads, rstd on the output rows): no normalized [M, K] workspace. Non-SwiGLU, regular tensor tiles only.
  MTL::ComputePipelineState* rstd = nullptr;
  MTL::ComputePipelineState* rmsGemm[kTensorTiles] = {};
  MTL::ComputePipelineState* rmsGemmS[kTensorTiles] = {};  // f16.rms_gemm_epi_spec (N % BN, K % 512 == 0)
  int rmsTile = -1;  // f16.rms_gemm_epi_tile
  bool rmsSpecAll = false;  // f16.rms_gemm_epi_spec 1
  std::vector<std::pair<int, int>> rmsShiftRows;  // f16.rms_gemm_shift "lo-hi; ...": spec twin + shifted edge tile there only
  int rmsEpiLo = 0, rmsEpiHi = -1;
  MTL::ComputePipelineState* gemv[2] = {};   // [swiglu]
  MTL::ComputePipelineState* rmsGemv[2] = {};
  uint32_t sg = 4, r = 2;        // plain GEMV shape (f16.gemv_nk)
  uint32_t rsg = 16, rr = 4;     // rms GEMV shape (f16.gemv_nk_rms)
  // "ks<SG>x<R>": lk_f16o_[rms_]gemv_ks (K split across SG simdgroups, R rows per threadgroup; llama.cpp's structure,
  // I4.48: -3 to -10 % vs its kernel_mul_mv_f16_f32_4 on cold Qwen decode weights); the gemv_nk kernels stay loaded
  // as the fallback for K % 16 != 0 / unaligned rows
  bool ks = false, rks = false;
  int v8 = 0, rv8 = 0;  // halves per lane per K step of the _v8 / _v4 kernels (0 = the default 16; 2026-11-30 / 12-01)
  MTL::ComputePipelineState* gemvFb[2] = {};
  MTL::ComputePipelineState* rmsGemvFb[2] = {};
  // f16.swiglu_split (per rows): "split" = gate|up as one float-output steel GEMM over the 2N rows + lk_f16o_swiglu_rows
  // (the w12 path's split; I4.48, 2026-11-13: the [N, K] path ran the fused two-K-loop kernel at 50 rows, 473 us per
  // layer, after nk became the default)
  TuneRule swSplit;
  MTL::ComputePipelineState* swRows = nullptr;
  // f16.rms_gemv_fused = 2: lk_f16o_rmsi_gemv_ks (rmsnorm folded into one pass of the K-split GEMV; shape from
  // f16.gemv_nk_rms when it is ks..., else f16.gemv_nk when ks..., else 8x1)
  bool rmsInline = false;
  uint32_t isg = 8, ir = 1;
  MTL::ComputePipelineState* rmsiGemv[2] = {};
  // f16.rms_gemv_fused: M = 1 rmsnorm in each threadgroup; default off: a separate rmsnorm dispatch + the plain GEMV
  // (in-model A/B 2026-11-09, decode C=480 vs the [K, N] LM: w12 -15.5 / -13.8 % unfused vs -3.6 % fused; nk -2.6 %)
  bool fusedRms = false;
  // f16.gemm_few_max_rows: 2 <= M <= frMax -> lk_f16o_gemm_fr_<NT>x<RT>[_swiglu] ([NT 1/2/4][RT 1/2][swiglu])
  int frMax = 0;
  MTL::ComputePipelineState* fr[3][6][2] = {};  // [NT 1/2/4][RT 1..6][swiglu] (RT 3-6: 2026-12-01, M <= 48 in one block)
  // f16.gemm_few2_max_rows (2026-12-01, L8.22): 17 <= M <= this run lk_f16o_gemm_fr2 (staged activations, all rows of up to
  // 48 in one block): [NT 1/2/4] x RT 6 and NT 2 x RT 4, [swiglu]; 0 = off
  int fr2Max = 0;
  MTL::ComputePipelineState* fr2r6[3][2] = {};
  MTL::ComputePipelineState* fr2r4[2] = {};
};

// "SGxR", "ksSGxR" or "ksSGxRv8" (v8: 8 halves per lane per K step, the _v8 kernels; K-split shapes only)
Status parseGemvShape(PrepareCtx& pc, const char* key, uint32_t& sg, uint32_t& r, bool* ks = nullptr,
                      int* vw = nullptr) {
  if (std::string v = kernelSetting(pc, key); !v.empty()) {
    const bool k = ks && v.rfind("ks", 0) == 0;
    if (k) v = v.substr(2);
    const bool h8 = vw && v.size() > 2 && v.compare(v.size() - 2, 2, "v8") == 0;  // ks..v8 and nk SGxRv8
    const bool h4 = vw && !k && v.size() > 2 && v.compare(v.size() - 2, 2, "v4") == 0;  // nk SGxRv4 (MLX's 4 halves)
    if (h8 || h4) v = v.substr(0, v.size() - 2);
    if (std::sscanf(v.c_str(), "%ux%u", &sg, &r) != 2)
      return Status::error(std::string(key) + ": expected SGxR, ksSGxR or ksSGxRv8, got " + v);
    if (ks) *ks = k;
    if (vw) *vw = h8 ? 8 : h4 ? 4 : 0;
  }
  return Status::ok();
}

Status prepareNk(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new NkPsos();
  Status st = loadGemmPsos(pc, s->gemm);
  if (st.isOk()) st = parseGemvShape(pc, "f16.gemv_nk", s->sg, s->r, &s->ks, &s->v8);
  if (st.isOk()) st = parseGemvShape(pc, "f16.gemv_nk_rms", s->rsg, s->rr, &s->rks, &s->rv8);
  {
    const std::string f = kernelSetting(pc, "f16.rms_gemv_fused", "0");
    s->fusedRms = f == "1";
    s->rmsInline = f == "2";
  }
  if (s->rmsInline) {
    int iv8 = 0;
    if (s->rks) s->isg = s->rsg, s->ir = s->rr, iv8 = s->rv8;
    else if (s->ks) s->isg = s->sg, s->ir = s->r, iv8 = s->v8;
    for (int sw = 0; sw < 2 && st.isOk(); ++sw) {
      const std::string fn = "lk_f16o_rmsi_gemv_ks_" + std::to_string(s->isg) + "x" + std::to_string(s->ir) +
                             (sw ? "_swiglu" : "") + (iv8 ? "_v" + std::to_string(iv8) : "");
      if (!(s->rmsiGemv[sw] = pc.gpu->pipeline(fn))) st = Status::error("missing " + fn + " (rmsi shapes: 8x1, 4x1, 4x2, 8x2, 8x4, 4x4, 4x8, 2x4, 2x8)");
    }
  }
  for (int sw = 0; sw < 2 && st.isOk(); ++sw) {
    const std::string suf = sw ? "_swiglu" : "";
    const std::string a = std::string(s->ks ? "lk_f16o_gemv_ks_" : "lk_f16o_gemv_nk_") + std::to_string(s->sg) + "x" +
                          std::to_string(s->r) + suf + (s->v8 ? "_v" + std::to_string(s->v8) : ""),
                      b = std::string(s->rks ? "lk_f16o_rms_gemv_ks_" : "lk_f16o_rms_gemv_nk_") + std::to_string(s->rsg) +
                          "x" + std::to_string(s->rr) + suf;
    if (!(s->gemv[sw] = pc.gpu->pipeline(a)))
      st = Status::error("missing " + a + " (f16.gemv_nk: 4x2, 8x2, 4x4, 2x4, 8x4, 16x2, 16x4; ks4x1, ks4x2, ks4x4, ks2x2, ks2x4, ks8x1, ks8x2, ks8x4, ks4x8, ks2x8; +v8: ks8x2v8, ks4x2v8, ks4x4v8, ks2x4v8, ks8x4v8)");
    else if (!(s->rmsGemv[sw] = pc.gpu->pipeline(b))) st = Status::error("missing " + b + " (f16.gemv_nk_rms)");
    else if (!(s->gemvFb[sw] = pc.gpu->pipeline("lk_f16o_gemv_nk_4x2" + suf))) st = Status::error("missing lk_f16o_gemv_nk_4x2");
    else if (!(s->rmsGemvFb[sw] = pc.gpu->pipeline("lk_f16o_rms_gemv_nk_16x4" + suf))) st = Status::error("missing lk_f16o_rms_gemv_nk_16x4");
  }
  if (st.isOk() && !(s->rms = pc.gpu->pipeline("lk_f16_rmsnorm"))) st = Status::error("missing lk_f16_rmsnorm");
  if (st.isOk()) {
    const std::string re = kernelSetting(pc, "f16.rms_gemm_epi", "");
    // NAX lane layout: Apple10+ only (elsewhere the option is ignored: the workspace path runs)
    if (!re.empty() && re != "0" && pc.gpu->device()->supportsFamily(MTL::GPUFamilyApple10)) {
      const size_t d = re.find('-');
      if (d == std::string::npos) st = Status::error("f16.rms_gemm_epi: <lo>-<hi> rows, got " + re);
      else {
        s->rmsEpiLo = std::atoi(re.c_str());
        s->rmsEpiHi = std::atoi(re.c_str() + d + 1);
        if (!(s->rstd = pc.gpu->pipeline("lk_f16_rstd"))) st = Status::error("missing lk_f16_rstd");
        s->rmsSpecAll = kernelSetting(pc, "f16.rms_gemm_epi_spec", "0") == "1";
        {
          const std::string e = kernelSetting(pc, "f16.rms_gemm_shift", "");
          size_t p0 = 0;
          while (!e.empty() && p0 < e.size()) {
            size_t p1 = e.find(';', p0);
            if (p1 == std::string::npos) p1 = e.size();
            const std::string item = e.substr(p0, p1 - p0);
            const auto dd = item.find('-');
            if (dd == std::string::npos) {
              st = Status::error("f16.rms_gemm_shift: lo-hi; lo-hi, got " + e);
              break;
            }
            s->rmsShiftRows.push_back({std::atoi(item.c_str()), std::atoi(item.c_str() + dd + 1)});
            p0 = p1 + 1;
          }
        }
        for (int t = 0; st.isOk() && t < kTensorTiles; ++t) {
          const std::string fn = "lk_f16t_rmsgemm_nax_" + std::to_string(kTensorTileBm[t]) + "x" + std::to_string(kTensorTileBn[t]);
          if (!(s->rmsGemm[t] = pc.gpu->pipeline(fn))) st = Status::error("missing " + fn);
          if (st.isOk() && (s->rmsSpecAll || !s->rmsShiftRows.empty()) && !(s->rmsGemmS[t] = pc.gpu->pipeline(fn + "_s")))
            st = Status::error("missing " + fn + "_s");
          if (kernelSetting(pc, "f16.rms_gemm_epi_tile", "") == std::to_string(kTensorTileBm[t]) + "x" + std::to_string(kTensorTileBn[t]))
            s->rmsTile = t;
        }
      }
    }
  }
  // up to 48 rows (2026-12-01, L8.22: the iPhone multiturn prefill of 48 new tokens; RT 3-6 keep all rows in one
  // block, so each weight row is read once instead of once per 16-row block)
  s->frMax = std::min(48, int(std::strtol(kernelSetting(pc, "f16.gemm_few_max_rows", "0").c_str(), nullptr, 10)));
  for (int a = 0; a < 3 && st.isOk() && s->frMax >= 2; ++a)
    for (int b = 0; b < 6 && st.isOk(); ++b)
      for (int sw = 0; sw < 2 && st.isOk(); ++sw) {
        if (b >= 2 && a > 1) continue;  // the RT 3-6 tiles: NT 1 / 2 only (registers)
        const std::string fn = "lk_f16o_gemm_fr_" + std::to_string(1 << a) + "x" + std::to_string(b + 1) + (sw ? "_swiglu" : "");
        if (!(s->fr[a][b][sw] = pc.gpu->pipeline(fn))) st = Status::error("missing " + fn);
      }
  s->fr2Max = std::min(48, int(std::strtol(kernelSetting(pc, "f16.gemm_few2_max_rows", "0").c_str(), nullptr, 10)));
  for (int sw = 0; sw < 2 && st.isOk() && s->fr2Max > 16; ++sw) {
    const std::string su = sw ? "_swiglu" : "";
    for (int a = 0; a < 3 && st.isOk(); ++a) {
      const std::string fn = "lk_f16o_gemm_fr2_" + std::to_string(1 << a) + "x6" + su;
      if (!(s->fr2r6[a][sw] = pc.gpu->pipeline(fn))) st = Status::error("missing " + fn);
    }
    if (st.isOk() && !(s->fr2r4[sw] = pc.gpu->pipeline("lk_f16o_gemm_fr2_2x4" + su))) st = Status::error("missing lk_f16o_gemm_fr2_2x4");
  }
  if (st.isOk()) {
    auto r = parseTuneRule(kernelSetting(pc, "f16.swiglu_split", "fused"));
    if (!r) st = Status::error("f16.swiglu_split: " + r.status().message());
    else s->swSplit = std::move(*r);
  }
  if (st.isOk()) {  // the split-K kernel with one split = a float-output steel GEMM
    s->swRows = pc.gpu->pipeline("lk_f16o_swiglu_rows");
    if (!s->gemm.sk) s->gemm.sk = pc.gpu->pipeline("lk_f16o_gemm_sk_nt_32x32x32_2x2");
    if (!s->gemm.skBuf) s->gemm.skBuf = sharedSkBuffer(pc);
  }
  if (!st.isOk()) {
    delete s;
    return st;
  }
  *state = s;
  return Status::ok();
}
void destroyNk(void* s) { delete static_cast<NkPsos*>(s); }

// Split SwiGLU over [N, K] f16 weights [gate ; up] [2n, k]: one float-output steel GEMM (the split-K kernel with one
// split) into the shared buffer, then SwiGLU with one rounding (the fused kernel's numerics). False = not applicable.
bool encodeSplitSwigluNt(GpuContext& g, MTL::ComputePipelineState* sk, MTL::Buffer* skBuf,
                         MTL::ComputePipelineState* swRows, const BufRef& x, const BufRef& w, const BufRef& out,
                         int64_t m, int64_t n, int64_t k, bool shiftM = false, const OptGemmPsos* opt = nullptr) {
  const int64_t nw = 2 * n;
  // tensor-op GPUs with f16.tensor_thin covering m: the gate|up GEMM on the float-output thin kernel (2026-12-07)
  if (opt && opt->thinF32 && swRows && skBuf && m >= opt->thinLo && m <= opt->thinHi && n % 4 == 0 &&
      size_t(m) * size_t(nw) * 4 <= kSkBytes) {
    const int tilesM = int((m + 31) / 32), tilesN = int((nw + 31) / 32);
    const int fks = std::atoi(opt->thinF32Rule.pick(m).c_str());
    MTL::ComputePipelineState* fpso = opt->thinF32Ks[fks == 1 ? 0 : fks == 2 ? 1 : 2];
    OptGemmParams tp{int(m), int(nw), int(k), int(k), int(k), int(nw), int(nw), tilesN, tilesM, 0, 0, 0u, 0u, 0u, 0u, 0.f};
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
    g.bind(1, static_cast<MTL::Buffer*>(w.mtlBuffer), w.offset);
    g.bind(2, skBuf, 0);
    g.bind(3, skBuf, 0);
    g.bind(4, skBuf, 0);
    g.bindParams(5, &tp, sizeof tp);
    g.dispatchThreadgroups(fpso, u32(tilesM * tilesN), 1, 1, u32(32 * fks), 1, 1);
    g.addWork(2.0 * m * nw * k);
    const uint32_t mn[2] = {u32(m), u32(n)};
    g.beginDispatch();  // reads the GEMM's output: barrier by default
    g.bind(0, skBuf, 0);
    g.bind(1, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    g.bindParams(2, mn, sizeof mn);
    g.dispatch(swRows, uint64_t(m) * n / 4, 1, 1, 256, 1, 1);
    return true;
  }
  if (!sk || !skBuf || !swRows || k % 32 || n % 4 || size_t(m) * size_t(nw) * 4 > kSkBytes) return false;
  struct {
    int M, N, K, lda, ldb, tiles_n, tiles_m, k_iters, kc, shift_m;
  } p{int(m), int(nw), int(k), int(k), int(k), (int(nw) + 31) / 32, (int(m) + 31) / 32, int(k) / 32, int(k), shiftM ? 1 : 0};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
  g.bind(1, static_cast<MTL::Buffer*>(w.mtlBuffer), w.offset);
  g.bind(2, skBuf, 0);
  g.bindParams(3, &p, sizeof p);
  g.dispatchThreadgroups(sk, u32(p.tiles_n), u32(p.tiles_m), 1, 128, 1, 1);
  g.addWork(2.0 * m * nw * k);
  const uint32_t mn[2] = {u32(m), u32(n)};
  g.beginDispatch();  // reads the GEMM's output: barrier by default
  g.bind(0, skBuf, 0);
  g.bind(1, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
  g.bindParams(2, mn, sizeof mn);
  g.dispatch(swRows, uint64_t(m) * n / 4, 1, 1, 256, 1, 1);
  return true;
}

struct GemvNkParams {
  uint32_t k, n, hasRes;
  float eps;
  uint32_t vec;
};

void encodeGemvNk(GpuContext& g, const NkPsos& s, bool rms, bool swiglu, const BufRef& x, const BufRef* gam,
                  const BufRef& w, const BufRef& out, const BufRef* res, uint32_t n, uint32_t k, float eps) {
  // 16-byte steps along K need 8-byte-aligned rows: K % 4 == 0 and aligned bases (the threadgroup copy of the rms
  // variants is aligned by construction)
  const bool vec = k % 4 == 0 && w.offset % 8 == 0 && (rms || x.offset % 8 == 0);
  GemvNkParams p{k, n, res ? 1u : 0u, eps, vec ? 1u : 0u};
  const bool ks = (rms ? s.rks : s.ks) && vec && k % 16 == 0;  // the K-split kernels need 16-half steps
  const bool fb = (rms ? s.rks : s.ks) && !ks;
  const uint32_t sg = fb ? (rms ? 16u : 4u) : (rms ? s.rsg : s.sg), r = fb ? (rms ? 4u : 2u) : (rms ? s.rr : s.r);
  const uint32_t perTg = ks ? r : sg * r;
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
  if (rms) {
    g.bind(1, static_cast<MTL::Buffer*>(gam->mtlBuffer), gam->offset);
    g.bind(2, static_cast<MTL::Buffer*>(w.mtlBuffer), w.offset);
    g.bind(3, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
  } else {
    g.bind(1, static_cast<MTL::Buffer*>(w.mtlBuffer), w.offset);
    g.bind(2, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    const BufRef& rr = res ? *res : out;
    g.bind(3, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
  }
  g.bindParams(4, &p, sizeof p);
  MTL::ComputePipelineState* pso = (fb ? (rms ? s.rmsGemvFb : s.gemvFb) : (rms ? s.rmsGemv : s.gemv))[swiglu ? 1 : 0];
  g.dispatchThreadgroups(pso, (n + perTg - 1) / perTg, 1, 1, sg * 32, 1, 1);
}

// Few-row GEMM (f16.gemm_few_max_rows): out[m, n] = x @ w^T (+ res) or SwiGLU over w = [gate ; up]. Tile choice of
// llama.cpp's ggml_metal_op_mul_mat few-row path (ggml-metal-device.cpp, b12125): RT = 2 above 8 rows; NSG = 16 up to
// N = 6144 else 8, halved while above K / 64; NT from 4, halved while the reduction tile exceeds 16 KB or fewer than
// 128 threadgroups would run. False = not applicable (the caller falls back).
bool encodeFewRows(GpuContext& g, const NkPsos& s, const BufRef& x, const BufRef& w, const BufRef& out, const BufRef* res,
                   bool swiglu, int64_t m, int64_t n, int64_t k) {
  if (m > 16 && m <= s.fr2Max && k % 64 == 0 && x.offset % 8 == 0 && w.offset % 16 == 0) {
    // staged-activation variant: every row in one block (weights read once); staging 64 x 8 RT halves per simdgroup
    // in the 16 KB reduction buffer -> NSG <= 16384 / (1024 RT)
    const uint32_t rt = m <= 32 ? 4 : 6, sw = swiglu ? 2 : 1;
    uint32_t nsg = std::min<uint32_t>(16384 / (1024 * rt), uint32_t(k / 64));
    uint32_t nt = rt == 4 ? 2 : 4;
    while (nt > 1 && (nsg * nt * rt * sw > 64 || uint64_t(n) / (8 * nt) < 128)) nt /= 2;
    while (nsg > 1 && nsg * nt * rt * sw > 64) nsg /= 2;
    MTL::ComputePipelineState* pso = rt == 4 ? (nt == 2 ? s.fr2r4[swiglu ? 1 : 0] : nullptr)
                                             : s.fr2r6[nt == 4 ? 2 : nt == 2 ? 1 : 0][swiglu ? 1 : 0];
    if (pso) {
      const uint32_t p[5] = {u32(m), u32(n), u32(k), nsg, res ? 1u : 0u};
      g.beginDispatch();
      g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
      g.bind(1, static_cast<MTL::Buffer*>(w.mtlBuffer), w.offset);
      g.bind(2, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
      const BufRef& rr = res ? *res : out;
      g.bind(3, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
      g.bindParams(4, p, sizeof p);
      g.dispatchThreadgroups(pso, u32((n + 8 * nt - 1) / (8 * nt)), u32((m + 8 * rt - 1) / (8 * rt)), 1, nsg * 32, 1, 1);
      g.addWork(2.0 * m * n * sw * k);
      return true;
    }
  }
  if (m < 2 || m > s.frMax || k % 64 || x.offset % 16 || w.offset % 16) return false;
  const uint32_t rt = uint32_t(std::min<int64_t>(6, (m + 7) / 8)) == 0 ? 1 : uint32_t(std::min<int64_t>(6, (m + 7) / 8)),
                 sw = swiglu ? 2 : 1;
  uint32_t nsg = n <= 6144 ? 16 : 8;
  while (nsg > 1 && nsg > uint32_t(k / 64)) nsg /= 2;
  uint32_t nt = rt > 2 ? 2 : 4;  // RT 3-6 tiles exist for NT 1 / 2 only
  while (nt > 1 && (nsg * nt * rt * sw > 64 || uint64_t(n) / (8 * nt) < 128)) nt /= 2;
  while (nsg > 1 && nsg * nt * rt * sw > 64) nsg /= 2;
  const int a = nt == 4 ? 2 : nt == 2 ? 1 : 0;
  MTL::ComputePipelineState* pso = s.fr[a][rt - 1][swiglu ? 1 : 0];
  if (!pso) return false;
  // the pipeline's register-limited thread cap (e.g. lk_q6k_gemm_fr_4x1_hd: 448 < 16 simdgroups): fewer K splits
  while (nsg > 1 && nsg * 32 > pso->maxTotalThreadsPerThreadgroup()) nsg /= 2;
  const uint32_t p[5] = {u32(m), u32(n), u32(k), nsg, res ? 1u : 0u};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
  g.bind(1, static_cast<MTL::Buffer*>(w.mtlBuffer), w.offset);
  g.bind(2, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
  const BufRef& rr = res ? *res : out;
  g.bind(3, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
  g.bindParams(4, p, sizeof p);
  g.dispatchThreadgroups(pso, u32((n + 8 * nt - 1) / (8 * nt)), u32((m + 8 * rt - 1) / (8 * rt)), 1, nsg * 32, 1, 1);
  g.addWork(2.0 * m * n * sw * k);
  return true;
}

// gemm_add_nk_opt: ptrs x, w, res, out. ints x(M, K), w(N, K), res(M, N), out(M, N).
void runGemmAddNk(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const auto& s = *static_cast<const NkPsos*>(a.state);
  const int64_t m = a.ints[0], k = a.ints[1], n = a.ints[2];
  if (m == 0 || n == 0) return;
  if (m == 1) return encodeGemvNk(g, s, false, false, a.bufs[0], nullptr, a.bufs[1], a.bufs[3], &a.bufs[2], u32(n), u32(k), 0.f);
  if (encodeFewRows(g, s, a.bufs[0], a.bufs[1], a.bufs[3], &a.bufs[2], false, m, n, k)) return;
  Epi e;
  e.res = &a.bufs[2];
  encodeSteel(g, s.gemm, a.bufs[0], 0, a.bufs[1], true, e, a.bufs[3], 0, int(m), int(n), int(k));
}

// rmsnorm_gemm[_swiglu]_nk_opt: ptrs x, g, w, out, ws. ints x(M, K), g(K), w(Nw, K), out(M, N), ws(M, K); floats eps.
template <bool Swiglu>
void runRmsGemmNk(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const auto& s = *static_cast<const NkPsos*>(a.state);
  const int64_t m = a.ints[0], k = a.ints[1], nw = a.ints[3], n = Swiglu ? nw / 2 : nw;
  if (m == 0 || n == 0) return;
  const float eps = static_cast<float>(a.floats[0]);
  const BufRef &x = a.bufs[0], &gam = a.bufs[1], &w = a.bufs[2], &out = a.bufs[3], &ws = a.bufs[4];
  if (m == 1 && s.rmsInline && k % 16 == 0 && x.offset % 8 == 0 && gam.offset % 8 == 0 && w.offset % 8 == 0) {
    GemvNkParams p{u32(k), u32(n), 0u, eps, 1u};
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
    g.bind(1, static_cast<MTL::Buffer*>(gam.mtlBuffer), gam.offset);
    g.bind(2, static_cast<MTL::Buffer*>(w.mtlBuffer), w.offset);
    g.bind(3, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    g.bindParams(4, &p, sizeof p);
    g.dispatchThreadgroups(s.rmsiGemv[Swiglu ? 1 : 0], (u32(n) + s.ir - 1) / s.ir, 1, 1, s.isg * 32, 1, 1);
    return;
  }
  if (m == 1 && k <= kRmsGemvMaxK && s.fusedRms)
    return encodeGemvNk(g, s, true, Swiglu, x, &gam, w, out, nullptr, u32(n), u32(k), eps);
  NormParams np{u32(m), u32(k), eps};
  if (!Swiglu && s.rstd && m >= s.rmsEpiLo && m <= s.rmsEpiHi && s.gemm.tensor && k % 32 == 0 && n % 4 == 0 &&
      x.offset % 8 == 0 && gam.offset % 8 == 0 && w.offset % 8 == 0 && out.offset % 8 == 0 && ws.offset % 4 == 0) {
    const int t = s.rmsTile >= 0 ? s.rmsTile : tensorTile(s.gemm, int(m), int(n)), bm = kTensorTileBm[t], bn = kTensorTileBn[t];
    const int tilesM = int((m + bm - 1) / bm), tilesN = int((n + bn - 1) / bn);
    const int swz = tilesM <= 3 ? 0 : (s.gemm.tensorSwz >= 0 ? s.gemm.tensorSwz : 1);
    OptGemmParams p{int(m), int(n), int(k), int(k), int(k), int(n), int(n), tilesN, tilesM, swz, 0, 0u, 0u, 0u, 0u, 0.f};
    // 2026-12-11 (specialize, never regress): the spec twin with the shifted edge tile only on f16.rms_gemm_shift's rows
    const bool rshift = !s.rmsShiftRows.empty() && inRows(s.rmsShiftRows, int(m));
    MTL::ComputePipelineState* rpso =
        s.rmsGemmS[t] && n % bn == 0 && k % 512 == 0 && (s.rmsSpecAll || rshift) ? s.rmsGemmS[t] : s.rmsGemm[t];
    p.shiftM = rpso == s.rmsGemmS[t] && rshift ? 1u : 0u;
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
    g.bind(1, static_cast<MTL::Buffer*>(ws.mtlBuffer), ws.offset);
    g.bindParams(2, &np, sizeof np);
    g.dispatchThreadgroups(s.rstd, np.rows, 1, 1, normThreads(np.cols), 1, 1);
    g.beginDispatch();  // reads rstd: barrier by default
    g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
    g.bind(1, static_cast<MTL::Buffer*>(w.mtlBuffer), w.offset);
    g.bind(2, static_cast<MTL::Buffer*>(gam.mtlBuffer), gam.offset);
    g.bind(3, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    g.bind(4, static_cast<MTL::Buffer*>(ws.mtlBuffer), ws.offset);
    g.bindParams(5, &p, sizeof p);
    g.dispatchThreadgroups(rpso, u32(tilesN) << swz, u32((tilesM + (1 << swz) - 1) >> swz), 1,
                           u32(kTensorTileThreads[t]), 1, 1);
    g.addWork(2.0 * m * n * k);
    return;
  }
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
  g.bind(1, static_cast<MTL::Buffer*>(gam.mtlBuffer), gam.offset);
  g.bind(2, static_cast<MTL::Buffer*>(ws.mtlBuffer), ws.offset);
  g.bindParams(3, &np, sizeof np);
  g.dispatchThreadgroups(s.rms, np.rows, 1, 1, normThreads(np.cols), 1, 1);
  if (m == 1) return encodeGemvNk(g, s, false, Swiglu, ws, nullptr, w, out, nullptr, u32(n), u32(k), 0.f);
  if (encodeFewRows(g, s, ws, w, out, nullptr, Swiglu, m, n, k)) return;
  if (Swiglu && s.swSplit.pick(m) == "split" && encodeSplitSwigluNt(g, s.gemm.sk, s.gemm.skBuf, s.swRows, ws, w, out, m, n, k, s.gemm.shiftM, &s.gemm))
    return;
  if (Swiglu) return encodeSteelSwiglu(g, s.gemm, ws, w, out, int(m), int(n), int(k), true);
  encodeSteel(g, s.gemm, ws, 0, w, true, Epi{}, out, 0, int(m), int(n), int(k));
}

// ---- 8-bit weights (MLX affine int8, group 64: *_q8_opt; docs/impl-notes/llama3-q8-port-plan.md) -----------------
// Weights as three buffers: q u8[N, K], scales / biases f16[N, K / 64] (w = s * q + b). M = 1: lk_q8_gemv_ks (K-split
// GEMV, f16.q8_gemv "<SG>x<R>", default 8x1); M > 1: the weight dequantized into the op's f16 scratch [N, K]
// (lk_f16_dequant_q8) + the steel [N, K] GEMM with the f16 ops' epilogues (residual / SwiGLU).
struct Q8Psos {
  int bits = 8;  // 8 (*_q8_opt) or 4 (*_q4_opt: q packed u8[N, K / 2])
  MTL::ComputePipelineState* relu2c = nullptr;  // gemm_relu2c_q80_opt's separate activation (paths without it fused)
  OptGemmPsos gemm;
  MTL::ComputePipelineState* gemv[2] = {};  // [swiglu]
  // v32 one-pass GEMVs (2026-12-19, Q5_K "...v32s"): K = 1024 NSG with NSG 5 / 6 -> NSG simdgroups, every lane exactly
  // one step (the 4-simdgroup shape does K 5120 in 1.25 passes); [NSG - 5][swiglu]
  MTL::ComputePipelineState* gemvOne[2][2] = {};
  // f16.q8_gemv_small "<SG>x<R>:<MAXN>" (2026-12-18): plain GEMVs with N <= MAXN on this shape (small-N projections,
  // e.g. Qwen3.8's packed beta | alpha N 96: fewer, fuller threadgroups than the 8x1 K split)
  MTL::ComputePipelineState* gemvSmall = nullptr;
  uint32_t smallSg = 0, smallR = 0, smallMaxN = 0;
  // f16.q8_gemv_short "<SG>x<R>:<MAXK>" (2026-12-21): plain GEMVs with K <= MAXK on this shape (before gemv_small):
  // at K 768 the 4-simdgroup K split leaves 80 of 128 lanes idle (16 values per lane per step)
  MTL::ComputePipelineState* gemvShort = nullptr;
  uint32_t shortSg = 0, shortR = 0, shortMaxK = 0;
  // f16.q8_gemv_long "<SG>x<R>:<MINK>" (2026-12-21, MN5 dense_down K 12288): plain GEMVs with K >= MINK on this shape
  MTL::ComputePipelineState* gemvLong = nullptr;
  uint32_t longSg = 0, longR = 0, longMinK = 0;
  MTL::ComputePipelineState* dequant = nullptr;
  MTL::ComputePipelineState* rms = nullptr;
  uint32_t sg = 8, r = 1;
  uint32_t swSg = 0, swR = 0;  // the SwiGLU GEMV's shape when it differs (4-bit: f16.q4_gemv_swiglu); 0 = sg / r
  // M > 1 (B11): lk_q8_gemm (steel + a B loader dequantizing int8 tiles) [small, big tile][swiglu] up to directMax rows;
  // above, dequant_q8 into the f16 scratch + the f16 steel GEMM
  MTL::ComputePipelineState* direct[2][2] = {};
  MTL::ComputePipelineState* directAl[2][2] = {};  // the same, function constant 40 (lk_q_al): M % BM == N % BN == 0
  // K-quants (f16.qk_big2_min_rows): the 128x64 tile (4x2 simdgroups) from this many rows (0 = off) [swiglu]
  MTL::ComputePipelineState* direct2[2] = {};
  MTL::ComputePipelineState* direct2Al[2] = {};
  int big2Min = 0;
  // f16.q40_big2_rows "lo,hi[,MINN]" (2026-12-19, Gemma 4 26B L1 qkg 128): Q4_0 GEMMs with lo..hi rows and N >= MINN take
  // the 128x64 tile (4x2 simdgroups) over the k64 / 64x64 choice; default 0 = off
  int b2Lo = 0, b2Hi = -1, b2MinN = 0;
  int directMax = 1024, bigMin = 64, smallBm = 32, bk = 32;
  // f16.q8_tile_small "64x32@N" (2026-12-20, MN5 L1 latent_down 768 x 3072 @ 512: 0.973; N 72-256 lost 17-33 % with
  // 64x32): the 64x32 small tile only for N >= N, the 32x32 one below; directS64 = its pipelines [swiglu]
  int smallAutoN = 0;
  MTL::ComputePipelineState* directS64[2] = {};
  MTL::ComputePipelineState* directS64Al[2] = {};
  // f16.q40_k64_tiles "lo,hi" (2026-12-15, Gemma 4 L1): Q4_0 GEMMs whose 64x64 grid has lo..hi threadgroups take the
  // aligned 32x32x64 tile (q 8192 x 5376 at 128 rows: 256 tiles, 1.025 -> 0.982 vs MLX; o 5376 x 8192 = 168 tiles and
  // qkv 16384 = 512 tiles lost with it: 0.989 -> 1.003, 0.958 -> 0.993)
  MTL::ComputePipelineState* k64[2] = {};  // [swiglu]
  // f16.q40_k64_unaligned "lo,hi" (2026-12-19, Gemma 4 26B L1 oq 51: 32-deep 1.074 vs 64-deep 0.966 vs MLX): row /
  // column counts off the 32 grid take the edge-checked 32x32x64 kernel when the 64x64 grid has lo..hi threadgroups
  // (default 0 = aligned shapes only; qkg 51 = 144 tiles lost its 64x64 tile with it: 0.882 -> 0.948)
  MTL::ComputePipelineState* k64u[2] = {};  // [swiglu]
  int k64Lo = 0, k64Hi = -1, k64uLo = 0, k64uHi = -1;
  // f16.q40_k64_min_n (2026-12-19, Gemma 4 26B L1): the aligned k64 window only for N >= this (the o GEMM, N 2816,
  // at 256 rows = 176 tiles ran 64x64 faster: oq / og 256 0.977 / 0.975 -> 0.931 / 0.927 vs MLX; q at 128 rows keeps k64)
  int k64MinN = 0;
  int bigBm = 64, bigBn = 64, bigThreads = 128;  // f16.q8_tile_big: 64x64 (2x2 simdgroups), 128x64 (4x2), 128x32 (4x1)  // B11 2026-11-17: 64x64 from 64 rows -14 % at M = 128; dequant + f16 GEMM wins at 2048
  // 2 <= M <= frMax (f16.q8_few_max_rows, default 16): lk_q8_gemm_fr_<NT>x<RT>[_swiglu] [NT 1/2/4][RT 1/2][swiglu]
  int frMax = 16;
  // few-row tiles per threadgroup at RT 2 (2026-12-15, Gemma 4 16 rows): Q4_0 half dequant caps NT at 2 -- the 4x2
  // kernel needs 94 GPRs (512 threads) vs 62 (832) for 2x2: q 0.82 vs 0.90, qkg 0.48 vs 0.51, oq 0.83 vs 0.86 (vs MLX)
  int frNtMax2 = 4;
  MTL::ComputePipelineState* fr[3][2][2] = {};
  // split-K (f16.q8_splitk = target threadgroups, 0 = off): non-SwiGLU direct GEMMs whose tile grid is below it
  int skTarget = 0;
  MTL::ComputePipelineState* sk[2] = {};  // [32x32, 64x64]
  MTL::ComputePipelineState* skp = nullptr;  // f16.q80_sk_pf: Q8_0 64x64 full tiles with a register prefetch
  MTL::ComputePipelineState* pt = nullptr;  // f16.q80_pt: Q8_0 aligned 64x64 direct tiles, prefetch + k-major staging
  MTL::ComputePipelineState* pt32 = nullptr;  // f16.q80_pt32: the aligned 64x32 direct tiles on the lean prefetch loop
  // f16.q80_sk_s "MxNxK:S,..." (2026-12-21): measured slice counts for exact aligned Q8_0 split-K shapes on the
  // k-major kernel (skpt); K slices of any multiple of 32 (uneven when S * 64 does not divide K)
  std::vector<std::array<int, 4>> skShapeS;
  // f16.q80_sk_serial "MxNxK:S,..." (2026-12-21): exact shapes split K in S slices only when the call waits for every
  // earlier dispatch (nothing runs beside it: the split fills the GPU); beside independent work they run direct tiles.
  // A split starts right after a barrier (all earlier work drained), so the shared partials need no scratch ordering.
  std::vector<std::array<int, 4>> skSerial;
  // f16.q8_t64x32 "MxNxK,..." (2026-12-21): exact aligned shapes run unsplit 64x32 tiles (the f16.q8_tile_small 64x32
  // kernel, needs it on) instead of split-K / 64x64
  std::vector<std::array<int, 3>> t64x32Shapes;
  int skMaxS = 8;   // f16.q8_splitk_smax: most K slices (MLX qmm_splitk: up to 512 / tiles)
  int skSmallN = 0; // f16.q8_splitk_small_n: N <= this splits on 32x32 tiles even at big-tile rows
  int skMinK = 0;    // f16.q8_splitk_min_k: only GEMMs with K >= this split K (2026-12-19, Gemma 4 26B global o)
  int skMaxRows = 0;  // f16.q8_splitk_max_rows: only GEMMs with M <= this split K (0 = any; 2026-12-19, 26B qkv 51)
  int skMaxTiles = 0;  // f16.q8_splitk_max_tiles: only grids of <= this many tiles split K (0 = any; 26B qkg 51 = 144 lost)
  // f16.q80_hy "MxNxK:F:S,..." (2026-12-21): exact aligned shapes run the DP + split-K hybrid lk_q80_gemm_hy_64x64 (F
  // whole-K tile rows, the other tile rows in S K slices + a reduce over those rows)
  MTL::ComputePipelineState* hy = nullptr;
  // f16.q80_hy2 1 (2026-12-21): the hybrid as two barrier-free dispatches (whole-K tiles, split tail tiles), 67 / 68 GPRs
  MTL::ComputePipelineState* hyFull = nullptr;
  MTL::ComputePipelineState* hyTail = nullptr;
  std::vector<std::array<int, 5>> hyShapes;
  int skDirN = 0, skDirRows = 0;  // f16.q8_splitk_direct "MAXN:MINROWS": N <= MAXN, M >= MINROWS never split K
  bool overlap = false;  // f16.q8_overlap: direct-path calls declare their f16 scratch idle (KernelEntry::scratchIdle)
  // f16.q8_swiglu_split = max rows (0 = off): gate|up as one float-output direct GEMM over the 2N rows (into the
  // split-K buffer) + lk_f16o_swiglu_rows, instead of the fused kernel's two K loops per tile
  int swSplitMax = 0;
  MTL::ComputePipelineState* f32[2] = {};  // [32x32, 64x64]
  MTL::ComputePipelineState* f32Al[2] = {};
  // f16.q40_geglu_gu = min rows (0 = off): Q4_0 GeGLU as one GEMM over a split gate | up B tile (lk_q40_gemm_gu_geglu);
  // 2026-12-15 L1 A B A B vs the split path: 512 / 1024 rows -2 / -2.5 %, 128 rows a tie -> default 512
  int guMinQ40 = 0;
  MTL::ComputePipelineState* gu40[2] = {};  // [edge-checked, aligned]  // the aligned (function constant 40) f32 variants, Q4_0 half dequant
  // Apple10+ (B11): lk_f16t_gemm[_swiglu]_q8_nax [64x128, 64x64][swiglu] for 16 < M <= tensorMax (f16.q8_tensor_max_rows)
  MTL::ComputePipelineState* tq8[2][2] = {};
  MTL::ComputePipelineState* tq8f32[2] = {};  // [64x128, 64x64] float output (the split SwiGLU)
  int tensorMax = 1024;
  // the shared-B-tile variant (lk_f16t_gemm[_swiglu]_q8s_nax, 128 x 128, 512 threads) from this many rows
  MTL::ComputePipelineState* tq8s[2] = {};
  MTL::ComputePipelineState* tq8sf32 = nullptr;
  MTL::ComputePipelineState* tq8gu = nullptr;  // gate-up paired SwiGLU tensor kernel (f16.q8_swiglu_gu)
  int guMax = 0;
  bool tile64 = false;  // f16.q4_tensor_tile = 64x64: the plain tensor GEMMs on 64 x 64 tiles even when N % 128 == 0
  // f16.q4_tensor_small_rows: 2 .. this many rows on 16-row tensor tiles (before the few-row kernel; 0 = off)
  int smallMax = 0;
  MTL::ComputePipelineState* tq8small = nullptr;    // lk_f16t_gemm_q4_nax_16x64[_hd]
  MTL::ComputePipelineState* tq8gusmall = nullptr;  // lk_f16t_gemm_gu_q4_nax_16[_hd]
  int smallBn = 64;  // f16.q4_tensor_small_bn: 64 or 32 (twice the threadgroups: 16x32 plain, 32 columns per gu tile)
  // f16.q4_staged_max_rows: 2 .. this many rows on the staged 4-bit tensor kernels (lk_f16t_gemm[_gu]_q4st_nax_m16 /
  // _m64: contiguous 16-byte weight fetches into a double-buffered threadgroup tile); 0 = off
  int stagedMax = 0;
  int stagedMin = 2;    // f16.q4_staged_min_rows
  int stagedM16Max = 16;  // f16.q4_staged_m16_max_rows: up to this many rows the 2-simdgroup m16 kernel, else m64
  MTL::ComputePipelineState* tq4st[2][2] = {};  // [m16, m64][plain, gu]
  // f16.q4_gemv_nax_rows: 2 .. this many rows (<= 16) on lk_f16t_gemv[_gu]_q4_nax (MLX qmv_nax-style); 0 = off
  int gemvNaxMax = 0;
  int gemvNaxK = 128;  // K multiple the few-row tensor GEMV needs (4-bit 128; Q8_0 64 / 128 with f16.q80_gemv_nax_vl 32)
  MTL::ComputePipelineState* tq4gv[2] = {};  // [plain, gu]  // the shared-B-tile kernel with float output (split SwiGLU)
  int sharedMin = 1 << 30;
  // f16.q8_rms_gemv_fused = 1: M = 1 rmsnorm folded into the GEMV (lk_q8_rmsi_gemv_ks, the f16.q8_gemv shape)
  MTL::ComputePipelineState* rmsi[2] = {};  // [swiglu]
  MTL::ComputePipelineState* swRows = nullptr;
  MTL::ComputePipelineState* skReduce = nullptr;
  MTL::Buffer* skBuf = nullptr;
};

// bits 8 (*_q8_opt) or 4 (*_q4_opt, the 4-bit port: the same kernels with a 4-bit unpack, lk_q4_* / *_q4_nax names)
// or 80 (*_q80_opt, Q8_0 of the GGUF ports: signed int8, one scale per 32, no bias; lk_q80_* / *_q80_nax names, the
// q80-specific keys f16.q80_gemv / f16.q80_half_dequant / f16.q80_swiglu_gu / f16.q80_tensor_tile /
// f16.q80_tensor_small_rows / f16.q80_rms_gemv_fused). The other f16.q8_* settings apply to every width.
Status prepareQBits(PrepareCtx& pc, void** state, int bits) {
  auto* s = new Q8Psos();
  s->bits = bits;
  const bool q80 = bits == 80;
  // MX (bits 88 = mxfp8, 84 = mxfp4; the MX ports G / H): q u8 + E8M0 scales u8 (lk_mx.h). GEMV at M = 1, the tensor
  // loaders (Apple10) for 2 .. tensorMax rows, every other M > 1 through dequant + the f16 GEMM (no steel / few-row
  // MX kernels: the Mac is not an MX target)
  const bool mx = bits == 88 || bits == 84;
  // Q4_K / Q6_K (bits 41 / 61, the GGUF Q4_K_M port): GEMV at M = 1 (f16.q4k_gemv / f16.q6k_gemv), every M > 1 through
  // the dequant into the f16 scratch + the f16 GEMM (first stage; the direct kernels come with F10-F14)
  const bool qk = bits == 41 || bits == 51 || bits == 61;  // 51: Q5_K (the Qwen3.8 port; (q, h, meta) like Q6_K)
  // Q4_0 (bits 40, the Gemma 4 port): the 4-bit kernels with one scale per 32 and b = -8 s (no bias plane); the gated
  // variants are GeGLU (Gemma), named _geglu; no tensor (Apple10) kernels; the M > 1 rmsnorm is Gemma's (lk_g4_rmsnorm:
  // half(x r g), one rounding); keys f16.q40_*
  const bool q40 = bits == 40;
  const std::string glu = q40 ? "_geglu" : "_swiglu";
  const std::string P = bits == 4 ? "lk_q4_" : q40 ? "lk_q40_" : q80 ? "lk_q80_" : bits == 41 ? "lk_q4k_" : bits == 51 ? "lk_q5k_" : bits == 61 ? "lk_q6k_"
                        : bits == 88 ? "lk_mx8_" : bits == 84 ? "lk_mx4_" : "lk_q8_";
  Status st = loadGemmPsos(pc, s->gemm);
  // 4-bit: its own GEMV shape (f16.q4_gemv, default 4x4: 8 B per lane per row, so rows keep the bytes in flight;
  // 2026-11-18 C11, 8B decode C=1024 profile: 4x4 286-297 GB/s vs 8x1 161-171, 4x2 187-205, 2x4 252-270)
  if (bits == 4 || q40) s->sg = 4, s->r = 4;
  // Q4_0 plain decode GEMV: 8 rows per threadgroup (2026-12-17, two-chain decode: L2 decode C=1024 -3.6 %, C=128 tie;
  // the GeGLU GEMV keeps 4x4: its 4x8 twin needs 111 GPRs, 2x4 cost C=128 +0.5 %)
  if (q40) s->r = 8;
  const char* gemvKey = bits == 4 ? "f16.q4_gemv" : q40 ? "f16.q40_gemv" : q80 ? "f16.q80_gemv" : bits == 41 ? "f16.q4k_gemv" : bits == 51 ? "f16.q5k_gemv" : bits == 61 ? "f16.q6k_gemv"
                        : bits == 88 ? "f16.mx8_gemv" : bits == 84 ? "f16.mx4_gemv" : "f16.q8_gemv";
  if (qk || mx) s->sg = 4, s->r = 4;  // 8 bytes of nibbles per lane per row (the 4-bit port's C11 rule)
  std::string gemvSuffix;  // 4-bit "<SG>x<R>v32": 32 values per lane per step (lk_q4_gemv_ks_*v32)
  if (std::string v = kernelSetting(pc, gemvKey); st.isOk() && !v.empty()) {
    if (std::sscanf(v.c_str(), "%ux%u", &s->sg, &s->r) != 2) st = Status::error(std::string(gemvKey) + ": expected SGxR, got " + v);
    if ((bits == 4 || q40 || bits == 41 || bits == 84) && v.find("v32") != std::string::npos) gemvSuffix = "v32";
    if ((q40 || q80 || bits == 41 || bits == 51 || bits == 61) && v.find("v32") == std::string::npos && v.back() == 's') gemvSuffix = "s";  // subnormal decode
    if (bits == 51 && v.size() > 4 && v.compare(v.size() - 4, 4, "v32s") == 0) gemvSuffix = "v32s";  // 32 values per lane, subnormal
  } else if (q40 || bits == 41 || bits == 51 || bits == 61) {
    // Q5_K too (2026-12-17 L1, M = 1 vs MLX: gate 1.20 -> 0.91, qkv 1.18 -> 0.90, z / q / zout / gatedown / qo all
    // flipped; the mask + convert decode was issue-bound at 271 GB/s); Q6_K (gate 1.02 -> 0.90, qkv / zout / gatedown /
    // qo 0.99-1.00 -> 0.86-0.88); Q4_K (its own L1 race, diary)
    gemvSuffix = "s";  // 2026-12-17: the subnormal nibble decode in two fma chains (vs the 12-15 exponent decode: C=1024 ~-6.5 %, diary)
  }
  // 4-bit: the SwiGLU GEMV's own shape (f16.q4_gemv_swiglu, default 4x4: C11, its 2N-row variant spills with v32)
  std::string swSuffix = gemvSuffix;
  if (bits == 4 || q40) {
    const char* swKey = q40 ? "f16.q40_gemv_geglu" : "f16.q4_gemv_swiglu";
    s->swSg = 4, s->swR = 4, swSuffix = q40 ? "s" : "";
    if (std::string v = kernelSetting(pc, swKey); st.isOk() && !v.empty()) {
      if (std::sscanf(v.c_str(), "%ux%u", &s->swSg, &s->swR) != 2) st = Status::error(std::string(swKey) + ": expected SGxR, got " + v);
      swSuffix = v.find("v32") != std::string::npos ? "v32" : (q40 && v.back() == 's') ? "s" : "";
    }
  }
  for (int sw = 0; sw < 2 && st.isOk(); ++sw) {
    const uint32_t gsg = sw && s->swSg ? s->swSg : s->sg, gr = sw && s->swR ? s->swR : s->r;
    const std::string fn = P + "gemv_ks_" + std::to_string(gsg) + "x" + std::to_string(gr) + (sw ? swSuffix : gemvSuffix) +
                           (sw ? glu : "");
    if (!(s->gemv[sw] = pc.gpu->pipeline(fn))) st = Status::error("missing " + fn + " (f16.q8_gemv: 8x1, 4x1, 4x2, 8x2, 2x4, 4x4)");
    if (st.isOk() && (sw ? swSuffix : gemvSuffix) == "v32s")
      for (uint32_t ns = 5; ns <= 6; ++ns)
        s->gemvOne[ns - 5][sw] = pc.gpu->pipeline(P + "gemv_ks_" + std::to_string(ns) + "x" + std::to_string(gr) + "v32s" + (sw ? glu : ""));
  }
  if (std::string v = kernelSetting(pc, "f16.q8_gemv_small"); st.isOk() && !v.empty() && v != "0") {
    if (std::sscanf(v.c_str(), "%ux%u:%u", &s->smallSg, &s->smallR, &s->smallMaxN) != 3)
      st = Status::error("f16.q8_gemv_small: expected SGxR:MAXN, got " + v);
    const std::string fn = P + "gemv_ks_" + std::to_string(s->smallSg) + "x" + std::to_string(s->smallR) + gemvSuffix;
    if (st.isOk() && !(s->gemvSmall = pc.gpu->pipeline(fn))) st = Status::error("missing " + fn + " (f16.q8_gemv_small)");
  }
  if (std::string v = kernelSetting(pc, "f16.q8_gemv_long"); st.isOk() && !v.empty() && v != "0") {
    if (std::sscanf(v.c_str(), "%ux%u:%u", &s->longSg, &s->longR, &s->longMinK) != 3)
      st = Status::error("f16.q8_gemv_long: expected SGxR:MINK, got " + v);
    const std::string fn = P + "gemv_ks_" + std::to_string(s->longSg) + "x" + std::to_string(s->longR) + gemvSuffix;
    if (st.isOk() && !(s->gemvLong = pc.gpu->pipeline(fn))) st = Status::error("missing " + fn + " (f16.q8_gemv_long)");
  }
  if (std::string v = kernelSetting(pc, "f16.q8_gemv_short"); st.isOk() && !v.empty() && v != "0") {
    if (std::sscanf(v.c_str(), "%ux%u:%u", &s->shortSg, &s->shortR, &s->shortMaxK) != 3)
      st = Status::error("f16.q8_gemv_short: expected SGxR:MAXK, got " + v);
    const std::string fn = P + "gemv_ks_" + std::to_string(s->shortSg) + "x" + std::to_string(s->shortR) + gemvSuffix;
    if (st.isOk() && !(s->gemvShort = pc.gpu->pipeline(fn))) st = Status::error("missing " + fn + " (f16.q8_gemv_short)");
  }
  if (st.isOk() && !(s->dequant = pc.gpu->pipeline(bits == 4 ? "lk_f16_dequant_q4" : q40 ? "lk_f16_dequant_q40" : q80 ? "lk_f16_dequant_q80"
                                                    : bits == 41 ? "lk_f16_dequant_q4k" : bits == 51 ? "lk_f16_dequant_q5k" : bits == 61 ? "lk_f16_dequant_q6k"
                                                    : bits == 88 ? "lk_f16_dequant_mx8" : bits == 84 ? "lk_f16_dequant_mx4"
                                                                                       : "lk_f16_dequant_q8")))
    st = Status::error("missing lk_f16_dequant_q" + std::to_string(bits));
  if (st.isOk()) {
    if (std::string v = kernelSetting(pc, "f16.q8_direct_max_rows"); !v.empty()) s->directMax = std::atoi(v.c_str());
    if (std::string v = kernelSetting(pc, "f16.q8_big_min_rows"); !v.empty()) s->bigMin = std::atoi(v.c_str());
    const std::string ts = kernelSetting(pc, "f16.q8_tile_small", "32x32");
    s->smallBm = ts == "64x32" ? 64 : 32;
    if (ts.rfind("64x32@", 0) == 0) s->smallAutoN = std::atoi(ts.c_str() + 6);
    s->bk = !qk && kernelSetting(pc, "f16.q8_bk", "32") == "64" ? 64 : 32;  // Q4_K / Q6_K loaders: bk 32
    if (std::string v = kernelSetting(pc, "f16.q8_few_max_rows"); !v.empty()) s->frMax = std::min(16, std::atoi(v.c_str()));
    // exact half dequant ((v | 0x6400) - 1024 + a half fma; bit-identical weights): 8-bit f16.q8_half_dequant (steel
    // loader only, default off: +0.7 %); 4-bit f16.q4_half_dequant (few-row, steel and tensor loaders, default on:
    // C11 microbench at 16 rows SwiGLU -16 %, iPhone tensor prefill -2 %, Mac steel at 128 rows neutral)
    if (mx) s->directMax = 0;  // MX: few-row (Mac MMA) kernels, no steel ones (dequant + f16 GEMM above the few-row range)
    // K-quants: f16.qk_steel_sn = the steel loader's subnormal decode (bit-identical weights; only the direct
    // M > 16 tiles read it: frHd / th test bits 4 / q40 / q80 explicitly)
    const bool hd = qk ? kernelSetting(pc, "f16.qk_steel_sn", "1") == "1"  // L1 gate 128 rows q5k -2.2 % / q6k -4.0 % / q4k -2.3 % (2026-12-17)
                    : mx ? false  // MX: f32 scale products, one rounding (no half path)
                    : bits == 4 ? kernelSetting(pc, "f16.q4_half_dequant", "1") == "1"
                    : q40     ? kernelSetting(pc, "f16.q40_half_dequant", "1") == "1"
                    : q80     ? kernelSetting(pc, "f16.q80_half_dequant", "0") == "1"
                              : kernelSetting(pc, "f16.q8_half_dequant", "0") == "1";
    // K-quants: f16.qk_fr_sn = the few-row MMA's subnormal decode (bit-identical weights; 2026-12-17)
    const bool qkSn = qk && kernelSetting(pc, "f16.qk_fr_sn", "1") == "1";  // default on: L1 16 rows q5k gate 1.28 -> 1.03, q6k 1.43 -> 0.96 (both orders)
    const std::string frHd = ((bits == 4 || q40) && hd) || qkSn ? "_hd" : "";
    if (q40 && hd) s->frNtMax2 = 2;
    // K-quants: the few-row column tile above 8 rows (f16.qk_fr_nt2: 1 = NT 2, 0 = NT 4). Default NT 2 for Q5_K / Q6_K
    // (L1 gate 16 rows ours / MLX: q5k 1.028 -> 0.896, q6k 0.958 -> 0.841); Q4_K tied (0.884 / 0.884): NT 4 kept
    if (qk && kernelSetting(pc, "f16.qk_fr_nt2", bits == 51 || bits == 61 ? "1" : "0") == "1") s->frNtMax2 = 2;
    for (int a = 0; a < 3 && st.isOk(); ++a)
      for (int b = 0; b < 2 && st.isOk(); ++b)
        for (int sw = 0; sw < 2 && st.isOk(); ++sw) {
          const std::string fn = P + "gemm_fr_" + std::to_string(1 << a) + "x" + std::to_string(b + 1) + (sw ? glu : "") + frHd;
          if (!(s->fr[a][b][sw] = pc.gpu->pipeline(fn))) st = Status::error("missing " + fn);
        }
    const std::string bk = std::to_string(s->bk);
    s->skTarget = std::atoi(kernelSetting(pc, "f16.q8_splitk", "0").c_str());
    s->skMaxS = std::max(2, std::atoi(kernelSetting(pc, "f16.q8_splitk_smax", "8").c_str()));
    s->skSmallN = std::atoi(kernelSetting(pc, "f16.q8_splitk_small_n", "0").c_str());
    s->skMinK = std::atoi(kernelSetting(pc, "f16.q8_splitk_min_k", "0").c_str());
    s->skMaxRows = std::atoi(kernelSetting(pc, "f16.q8_splitk_max_rows", "0").c_str());
    s->skMaxTiles = std::atoi(kernelSetting(pc, "f16.q8_splitk_max_tiles", "0").c_str());
    s->overlap = kernelSetting(pc, "f16.q8_overlap", "0") == "1";
    if (std::string v = kernelSetting(pc, "f16.q8_splitk_direct"); !v.empty() && v != "0") {
      if (std::sscanf(v.c_str(), "%d:%d", &s->skDirN, &s->skDirRows) != 2)
        st = Status::error("f16.q8_splitk_direct: expected MAXN:MINROWS, got " + v);
    }
    s->tensorMax = q40 || bits == 51 ? 0 : std::atoi(kernelSetting(pc, "f16.q8_tensor_max_rows", "1024").c_str());
    if (s->tensorMax > 16 && pc.gpu->device()->supportsFamily(MTL::GPUFamilyApple10)) {
      const std::string qn = bits == 4 ? "q4" : q80 ? "q80" : bits == 41 ? "q4k" : bits == 61 ? "q6k" : bits == 88 ? "mx8" : bits == 84 ? "mx4" : "q8";
      const std::string th = (bits == 4 || q80) && hd ? "_hd" : "";  // 4-bit / Q8_0: the half dequant applies to the tensor loader too
      for (int t = 0; t < 2; ++t)
        for (int sw = 0; sw < 2; ++sw)
          s->tq8[t][sw] = pc.gpu->pipeline("lk_f16t_gemm" + std::string(sw ? "_swiglu_" : "_") + qn + "_nax_" +
                                           (t == 0 ? "64x128" : "64x64") + th);
      s->tq8f32[0] = pc.gpu->pipeline("lk_f16t_gemm_" + qn + "_nax_64x128_f32" + th);
      s->tq8f32[1] = pc.gpu->pipeline("lk_f16t_gemm_" + qn + "_nax_64x64_f32" + th);
      // the shared-B-tile variant (one dequant per 128 rows; off by default: f16.q8_tensor_shared_min_rows; not for K-quants)
      if (!qk && !mx) {
        s->tq8s[0] = pc.gpu->pipeline("lk_f16t_gemm_" + qn + "s_nax" + th);
        s->tq8s[1] = pc.gpu->pipeline("lk_f16t_gemm_swiglu_" + qn + "s_nax" + th);
        s->tq8sf32 = pc.gpu->pipeline("lk_f16t_gemm_" + qn + "s_nax_f32" + th);
      }
      s->guMax = std::atoi(kernelSetting(pc, bits == 4 ? "f16.q4_swiglu_gu" : q80 ? "f16.q80_swiglu_gu" : qk ? "f16.qk_swiglu_gu" : mx ? "f16.mx_swiglu_gu" : "f16.q8_swiglu_gu", mx ? "1024" : "0").c_str());
      s->tile64 = kernelSetting(pc, bits == 4 ? "f16.q4_tensor_tile" : q80 ? "f16.q80_tensor_tile" : qk ? "f16.qk_tensor_tile" : mx ? "f16.mx_tensor_tile" : "f16.q8_tensor_tile", "64x128") == "64x64";
      if (qk || mx) {  // 16-row tensor tiles for 2 .. f16.qk_tensor_small_rows / f16.mx_tensor_small_rows rows
        s->smallMax = std::atoi(kernelSetting(pc, mx ? "f16.mx_tensor_small_rows" : "f16.qk_tensor_small_rows", "0").c_str());
        if (s->smallMax > 1) {
          s->smallBn = 64;
          s->tq8small = pc.gpu->pipeline("lk_f16t_gemm_" + qn + "_nax_16x64");
          s->tq8gusmall = pc.gpu->pipeline("lk_f16t_gemm_gu_" + qn + "_nax_16");
        }
      }
      if (q80) {  // few-row tensor GEMV for 2 .. f16.q80_gemv_nax_rows (<= 16) rows (lk_f16t_gemv[_gu]_q80_nax[_v32])
        s->gemvNaxMax = std::min(16, std::atoi(kernelSetting(pc, "f16.q80_gemv_nax_rows", "0").c_str()));
        if (s->gemvNaxMax > 1) {
          const std::string vl = kernelSetting(pc, "f16.q80_gemv_nax_vl", "16") == "32" ? "_v32" : "";
          s->gemvNaxK = vl.empty() ? 64 : 128;
          s->tq4gv[0] = pc.gpu->pipeline("lk_f16t_gemv_q80_nax" + vl + th);
          s->tq4gv[1] = pc.gpu->pipeline("lk_f16t_gemv_gu_q80_nax" + vl + th);
        }
      }
      if (mx) {  // few-row MX tensor GEMV for 2 .. f16.mx_gemv_nax_rows (<= 16) rows (lk_f16t_gemv[_gu]_mx*_nax[_v32])
        s->gemvNaxMax = std::min(16, std::atoi(kernelSetting(pc, "f16.mx_gemv_nax_rows", "0").c_str()));
        if (s->gemvNaxMax > 1) {
          // per-format width (f16.mx8_gemv_nax_vl / f16.mx4_gemv_nax_vl) over the shared key: 2026-11-28 iPhone prefill
          // 16: MXFP8 VL 32 32.72 vs 16 33.40 ms, MXFP4 VL 16 20.16 vs 32 21.05
          std::string vls = kernelSetting(pc, "f16." + qn + "_gemv_nax_vl");
          if (vls.empty()) vls = kernelSetting(pc, "f16.mx_gemv_nax_vl", "16");
          const std::string vl = vls == "32" ? "_v32" : "";
          s->gemvNaxK = vl.empty() ? 64 : 128;
          s->tq4gv[0] = pc.gpu->pipeline("lk_f16t_gemv_" + qn + "_nax" + vl);
          s->tq4gv[1] = pc.gpu->pipeline("lk_f16t_gemv_gu_" + qn + "_nax" + vl);
          if (!s->tq4gv[0] || !s->tq4gv[1]) st = Status::error("missing lk_f16t_gemv[_gu]_" + qn + "_nax" + vl);
        }
      }
      if (mx) {  // the staged MX tensor GEMM (lk_f16t_gemm[_gu]_mx*st_nax_m16 / _m64; MLX's qmm_t_nax_staged structure)
        s->stagedMax = std::atoi(kernelSetting(pc, "f16.mx_staged_max_rows", "0").c_str());
        s->stagedMin = std::max(2, std::atoi(kernelSetting(pc, "f16.mx_staged_min_rows", "2").c_str()));
        s->stagedM16Max = std::atoi(kernelSetting(pc, "f16.mx_staged_m16_max_rows", "16").c_str());
        if (s->stagedMax > 1)
          for (int a = 0; a < 2 && st.isOk(); ++a)
            for (int gu = 0; gu < 2 && st.isOk(); ++gu) {
              const std::string fn = std::string("lk_f16t_gemm") + (gu ? "_gu" : "") + "_" + qn + "st_nax_" + (a == 0 ? "m16" : "m64");
              if (!(s->tq4st[a][gu] = pc.gpu->pipeline(fn))) st = Status::error("missing " + fn);
            }
      }
      if (q80) {  // 16-row tensor tiles for 2 .. f16.q80_tensor_small_rows rows (the 4-bit port's C18 kernels)
        s->smallMax = std::atoi(kernelSetting(pc, "f16.q80_tensor_small_rows", "0").c_str());
        if (s->smallMax > 1) {
          s->smallBn = 64;
          s->tq8small = pc.gpu->pipeline("lk_f16t_gemm_q80_nax_16x64" + th);
          s->tq8gusmall = pc.gpu->pipeline("lk_f16t_gemm_gu_q80_nax_16" + th);
        }
      }
      if (bits == 4) {
        s->stagedMax = std::atoi(kernelSetting(pc, "f16.q4_staged_max_rows", "0").c_str());
        s->gemvNaxMax = std::min(16, std::atoi(kernelSetting(pc, "f16.q4_gemv_nax_rows", "0").c_str()));
        if (s->gemvNaxMax > 1) {
          s->tq4gv[0] = pc.gpu->pipeline("lk_f16t_gemv_q4_nax" + th);
          s->tq4gv[1] = pc.gpu->pipeline("lk_f16t_gemv_gu_q4_nax" + th);
        }
        s->stagedMin = std::max(2, std::atoi(kernelSetting(pc, "f16.q4_staged_min_rows", "2").c_str()));
        s->stagedM16Max = std::atoi(kernelSetting(pc, "f16.q4_staged_m16_max_rows", "16").c_str());
        if (s->stagedMax > 1)
          for (int a = 0; a < 2; ++a)
            for (int gu = 0; gu < 2; ++gu)
              s->tq4st[a][gu] = pc.gpu->pipeline(std::string("lk_f16t_gemm") + (gu ? "_gu" : "") + "_q4st_nax_" +
                                                (a == 0 ? "m16" : "m64") + th);
        s->smallMax = std::atoi(kernelSetting(pc, "f16.q4_tensor_small_rows", "0").c_str());
        if (s->smallMax > 1) {
          s->smallBn = kernelSetting(pc, "f16.q4_tensor_small_bn", "64") == "32" ? 32 : 64;
          s->tq8small = pc.gpu->pipeline(std::string("lk_f16t_gemm_q4_nax_16x") + (s->smallBn == 32 ? "32" : "64") + th);
          s->tq8gusmall = pc.gpu->pipeline(std::string("lk_f16t_gemm_gu_q4_nax_16") + (s->smallBn == 32 ? "n32" : "") + th);
        }
      }
      if (s->guMax > 0) s->tq8gu = pc.gpu->pipeline("lk_f16t_gemm_gu_" + qn + "_nax" + th);
      s->sharedMin = std::atoi(kernelSetting(pc, "f16.q8_tensor_shared_min_rows", "1073741824").c_str());
    }
    // 1 = both rms ops, 2 = only rmsnorm_gemm_q8 (qkv; the SwiGLU op's 2N-row GEMV pays the fold in every threadgroup)
    // 4-bit: its own key (f16.q4_rms_gemv_fused; C14 microbench: qkv-only fold -5 % on the qkv op, SwiGLU +1 %)
    if (const std::string rf = kernelSetting(pc, bits == 4 ? "f16.q4_rms_gemv_fused" : q40 ? "f16.q40_rms_gemv_fused" : q80 ? "f16.q80_rms_gemv_fused" : mx ? "f16.mx_rms_gemv_fused" : "f16.q8_rms_gemv_fused", q40 ? "1" : "0");
        rf == "1" || rf == "2")
      for (int sw = 0; sw < (rf == "2" ? 1 : 2) && st.isOk(); ++sw) {
        const uint32_t gsg = sw && s->swSg ? s->swSg : s->sg, gr = sw && s->swR ? s->swR : s->r;
        const std::string fn = P + "rmsi_gemv_ks_" + std::to_string(gsg) + "x" + std::to_string(gr) +
                               (mx || (sw ? swSuffix : gemvSuffix) == "s" ? "" : (sw ? swSuffix : gemvSuffix)) +
                               (sw ? glu : "");  // MX: 16 values per lane only; s (subnormal decode): plain GEMV only
        // MX: a missing fused variant (e.g. an older device build, or a shape without one) falls back to rmsnorm + the
        // GEMV instead of failing the op (the run path checks s->rmsi)
        if (!(s->rmsi[sw] = pc.gpu->pipeline(fn)) && !mx) st = Status::error("missing " + fn);
      }
    // 2026-11-17 B11: -2.0 % at prefill 128 (tune, interleaved) -> on in the direct range by default
    if (q40 && hd) {
      s->guMinQ40 = std::atoi(kernelSetting(pc, "f16.q40_geglu_gu", "512").c_str());
      if (s->guMinQ40 > 0) {
        s->gu40[0] = pc.gpu->pipeline("lk_q40_gemm_gu_geglu");
        s->gu40[1] = pc.gpu->pipelineBools("lk_q40_gemm_gu_geglu", {{40, true}});
        if (!s->gu40[0]) st = Status::error("missing lk_q40_gemm_gu_geglu");
      }
    }
    s->swSplitMax = mx ? 0 : std::atoi(kernelSetting(pc, "f16.q8_swiglu_split", "1024").c_str());
    if (s->swSplitMax > 0) {
      // Q4_0: the exact half dequant + the aligned (no edge code) variant (f16.q40_f32_hd, 2026-12-15)
      const std::string fh = q40 && hd && kernelSetting(pc, "f16.q40_f32_hd", "1") == "1" ? "_hd" : "";
      s->f32[0] = pc.gpu->pipeline(P + "gemm_32x32x32_2x2_f32" + fh);
      s->f32[1] = pc.gpu->pipeline(P + "gemm_64x64x32_2x2_f32" + fh);
      if (!fh.empty())
        for (int t = 0; t < 2; ++t)
          s->f32Al[t] = pc.gpu->pipelineBools(P + (t ? "gemm_64x64x32_2x2_f32" : "gemm_32x32x32_2x2_f32") + fh, {{40, true}});
      s->swRows = pc.gpu->pipeline(q40 ? "lk_f16o_geglu_rows" : "lk_f16o_swiglu_rows");
      if (!s->skBuf) s->skBuf = sharedSkBuffer(pc);
      if (!s->f32[0] || !s->f32[1] || !s->swRows || !s->skBuf) st = Status::error("f16.q8_swiglu_split: missing pipelines / buffer");
    }
    if (mx) s->skTarget = 0;
    if (s->skTarget > 0) {
      const std::string skh = qk && hd ? "_hd" : "";  // K-quants: the steel tiles' subnormal decode (2026-12-18)
      s->sk[0] = pc.gpu->pipeline(P + "gemm_sk_32x32x32_2x2" + skh);
      s->sk[1] = pc.gpu->pipeline(P + "gemm_sk_64x64x32_2x2" + skh);
      s->skReduce = pc.gpu->pipeline("lk_f16o_sk_reduce");
      s->skBuf = sharedSkBuffer(pc);
      if (!s->sk[0] || !s->sk[1] || !s->skReduce || !s->skBuf) st = Status::error("f16.q8_splitk: missing pipelines / buffer");
      // f16.q80_sk_pf 1: register prefetch (lk_q80_gemm_skp_64x64); 2: + k-major weight staging (_skpt_)
      if (const std::string pf = kernelSetting(pc, "f16.q80_sk_pf", "0"); st.isOk() && q80 && !hd && (pf == "1" || pf == "2" || pf == "3")) {
        const char* fn = pf == "3" ? "lk_q80_gemm_skpt_64x64_ln" : pf == "2" ? "lk_q80_gemm_skpt_64x64" : "lk_q80_gemm_skp_64x64";
        if (!(s->skp = pc.gpu->pipeline(fn))) st = Status::error(std::string("missing ") + fn);
        if (pf != "1") {
          std::stringstream ss(kernelSetting(pc, "f16.q80_sk_s", ""));
          for (std::string e; std::getline(ss, e, ',');) {
            std::array<int, 4> r{};
            if (std::sscanf(e.c_str(), "%dx%dx%d:%d", &r[0], &r[1], &r[2], &r[3]) != 4 || r[3] < 1) {
              st = Status::error("f16.q80_sk_s: expected MxNxK:S, got " + e);
              break;
            }
            s->skShapeS.push_back(r);
          }
        }
      }
    }
    if (std::string v = kernelSetting(pc, "f16.q80_sk_serial", ""); st.isOk() && q80 && !hd && !v.empty() && v != "0") {
      std::stringstream ss(v);
      for (std::string e; std::getline(ss, e, ',');) {
        std::array<int, 4> r{};
        if (std::sscanf(e.c_str(), "%dx%dx%d:%d", &r[0], &r[1], &r[2], &r[3]) != 4 || r[3] < 2 || r[0] % 64 ||
            r[1] % 64 || r[2] % 32 || r[3] > r[2] / 32) {
          st = Status::error("f16.q80_sk_serial: expected MxNxK:S (M, N % 64, K % 32, 2 <= S <= K / 32), got " + e);
          break;
        }
        s->skSerial.push_back(r);
      }
    }
    if (std::string v = kernelSetting(pc, "f16.q80_hy", ""); st.isOk() && q80 && !hd && !v.empty() && v != "0") {
      std::stringstream ss(v);
      for (std::string e; std::getline(ss, e, ',');) {
        std::array<int, 5> r{};
        if (std::sscanf(e.c_str(), "%dx%dx%d:%d:%d", &r[0], &r[1], &r[2], &r[3], &r[4]) != 5 || r[0] % 64 ||
            r[1] % 64 || r[2] % 32 || r[3] < 0 || r[3] >= r[0] / 64 || r[4] < 2 || r[4] > r[2] / 32) {
          st = Status::error("f16.q80_hy: expected MxNxK:F:S (M, N % 64, K % 32, F < M / 64, 2 <= S <= K / 32), got " + e);
          break;
        }
        s->hyShapes.push_back(r);
      }
      if (st.isOk() && !(s->hy = pc.gpu->pipeline("lk_q80_gemm_hy_64x64"))) st = Status::error("missing lk_q80_gemm_hy_64x64");
      if (st.isOk() && kernelSetting(pc, "f16.q80_hy2", "0") == "1" &&
          (!(s->hyFull = pc.gpu->pipeline("lk_q80_gemm_hy_full_64x64")) ||
           !(s->hyTail = pc.gpu->pipeline("lk_q80_gemm_hy_tail_64x64"))))
        st = Status::error("missing lk_q80_gemm_hy_full_64x64 / lk_q80_gemm_hy_tail_64x64");
    }
    if (st.isOk() && q80 && !hd && kernelSetting(pc, "f16.q80_pt32", "0") == "1" &&
        !(s->pt32 = pc.gpu->pipeline("lk_q80_gemm_pt_64x32_ln")))
      st = Status::error("missing lk_q80_gemm_pt_64x32_ln");
    if (const std::string pt = kernelSetting(pc, "f16.q80_pt", "0"); st.isOk() && q80 && !hd && (pt == "1" || pt == "2")) {
      const char* fn = pt == "2" ? "lk_q80_gemm_pt_64x64_ln" : "lk_q80_gemm_pt_64x64";
      if (!(s->pt = pc.gpu->pipeline(fn))) st = Status::error(std::string("missing ") + fn);
    }
    if (std::string v = kernelSetting(pc, "f16.q8_t64x32", ""); st.isOk() && !v.empty() && v != "0") {
      std::stringstream ss(v);
      for (std::string e; std::getline(ss, e, ',');) {
        std::array<int, 3> r{};
        if (std::sscanf(e.c_str(), "%dx%dx%d", &r[0], &r[1], &r[2]) != 3) {
          st = Status::error("f16.q8_t64x32: expected MxNxK, got " + e);
          break;
        }
        s->t64x32Shapes.push_back(r);
      }
    }
    if (const std::string tb = kernelSetting(pc, "f16.q8_tile_big", "64x64"); tb == "128x64") {
      s->bigBm = 128, s->bigBn = 64, s->bigThreads = 256;
    } else if (tb == "128x32") {
      s->bigBm = 128, s->bigBn = 32, s->bigThreads = 128;
    }
    if (s->bigBm == 128 && s->bk != 32) st = Status::error("f16.q8_tile_big 128xN: f16.q8_bk 32 only");
    if (q40 && hd && s->bk == 32) {
      const std::string v = kernelSetting(pc, "f16.q40_k64_tiles", "200,384");
      s->k64MinN = std::atoi(kernelSetting(pc, "f16.q40_k64_min_n", "0").c_str());
      if (v != "0" && std::sscanf(v.c_str(), "%d,%d", &s->k64Lo, &s->k64Hi) == 2)
        for (int sw = 0; sw < 2 && st.isOk(); ++sw) {
          const std::string fn = P + "gemm_32x32x64_2x2" + (sw ? glu : "") + "_hd";
          if (!(s->k64[sw] = pc.gpu->pipelineBools(fn, {{40, true}}))) st = Status::error("missing aligned " + fn);
          else if (const std::string u = kernelSetting(pc, "f16.q40_k64_unaligned", "0");
                   u != "0" && std::sscanf(u.c_str(), "%d,%d", &s->k64uLo, &s->k64uHi) == 2 && !(s->k64u[sw] = pc.gpu->pipeline(fn)))
            st = Status::error("missing " + fn);
        }
    }
    for (int t = 0; t < 2 && st.isOk() && !mx; ++t)
      for (int sw = 0; sw < 2 && st.isOk(); ++sw) {
        const std::string big = std::to_string(s->bigBm) + "x" + std::to_string(s->bigBn) + "x" + bk +
                                (s->bigBm == 128 ? (s->bigBn == 64 ? "_4x2" : "_4x1") : "_2x2");
        const std::string fn = P + "gemm_" +
                               (t == 0 ? (s->smallBm == 64 ? "64x32x" : "32x32x") + bk + "_2x2" : big) +
                               (sw ? glu : "") + (hd ? "_hd" : "");
        if (!(s->direct[t][sw] = pc.gpu->pipeline(fn))) st = Status::error("missing " + fn);
        else s->directAl[t][sw] = pc.gpu->pipelineBools(fn, {{40, true}});  // null -> the edge-checked kernel
        if (st.isOk() && t == 0 && s->smallAutoN > 0) {
          const std::string f64 = P + "gemm_64x32x" + bk + "_2x2" + (sw ? glu : "") + (hd ? "_hd" : "");
          if (!(s->directS64[sw] = pc.gpu->pipeline(f64))) st = Status::error("missing " + f64);
          else s->directS64Al[sw] = pc.gpu->pipelineBools(f64, {{40, true}});
        }
      }
    if (st.isOk() && q40 && hd && s->bk == 32 && s->bigBm == 64) {
      const std::string v = kernelSetting(pc, "f16.q40_big2_rows", "0");
      if (v != "0" && std::sscanf(v.c_str(), "%d,%d,%d", &s->b2Lo, &s->b2Hi, &s->b2MinN) >= 2)
        for (int sw = 0; sw < 2 && st.isOk(); ++sw) {
          const std::string fn = P + "gemm_128x64x32_4x2" + (sw ? glu : "") + "_hd";
          if (!(s->direct2[sw] = pc.gpu->pipeline(fn))) st = Status::error("missing " + fn);
          else s->direct2Al[sw] = pc.gpu->pipelineBools(fn, {{40, true}});
        }
    }
    // Q5_K / Q6_K: 128x64 from 512 rows (L1 gate 512 rows, both arm orders: q5k -3.1 %, q6k -3.3 %; Q4_K +1.5 %: off)
    if (st.isOk() && qk && s->bk == 32 && s->bigBm == 64) {
      s->big2Min = std::atoi(kernelSetting(pc, "f16.qk_big2_min_rows", bits == 51 || bits == 61 ? "512" : "0").c_str());
      for (int sw = 0; sw < 2 && st.isOk() && s->big2Min > 0; ++sw) {
        const std::string fn = P + "gemm_128x64x32_4x2" + (sw ? glu : "") + (hd ? "_hd" : "");
        if (!(s->direct2[sw] = pc.gpu->pipeline(fn))) st = Status::error("missing " + fn);
        else s->direct2Al[sw] = pc.gpu->pipelineBools(fn, {{40, true}});
      }
    }
  }
  if (st.isOk() && !(s->rms = pc.gpu->pipeline(q40 ? "lk_g4_rmsnorm" : "lk_f16_rmsnorm"))) st = Status::error("missing lk_f16_rmsnorm");
  if (!st.isOk()) {
    delete s;
    return st;
  }
  *state = s;
  return Status::ok();
}
Status prepareQ8(PrepareCtx& pc, const Op&, void** state) { return prepareQBits(pc, state, 8); }
Status prepareQ4(PrepareCtx& pc, const Op&, void** state) { return prepareQBits(pc, state, 4); }
Status prepareQ80(PrepareCtx& pc, const Op&, void** state) { return prepareQBits(pc, state, 80); }
Status prepareQ40(PrepareCtx& pc, const Op&, void** state) { return prepareQBits(pc, state, 40); }
Status prepareQ4k(PrepareCtx& pc, const Op&, void** state) { return prepareQBits(pc, state, 41); }
Status prepareQ5k(PrepareCtx& pc, const Op&, void** state) { return prepareQBits(pc, state, 51); }
Status prepareQ6k(PrepareCtx& pc, const Op&, void** state) { return prepareQBits(pc, state, 61); }
Status prepareMx8(PrepareCtx& pc, const Op&, void** state) { return prepareQBits(pc, state, 88); }
Status prepareMx4(PrepareCtx& pc, const Op&, void** state) { return prepareQBits(pc, state, 84); }
void destroyQ8(void* s) { delete static_cast<Q8Psos*>(s); }

// relu2c (gemm_relu2c_q80_opt): the activation in the GEMV's store (has_res bit 31; lk_q8_gemv_ks only)
void encodeGemvQ8(GpuContext& g, const Q8Psos& s, bool swiglu, const BufRef& x, const BufRef& q, const BufRef& sc,
                  const BufRef& bi, const BufRef& out, const BufRef* res, uint32_t n, uint32_t k, bool relu2c = false) {
  const uint32_t p[3] = {k, n, (res ? 1u : 0u) | (relu2c ? 0x80000000u : 0u)};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
  g.bind(1, static_cast<MTL::Buffer*>(q.mtlBuffer), q.offset);
  g.bind(2, static_cast<MTL::Buffer*>(sc.mtlBuffer), sc.offset);
  g.bind(3, static_cast<MTL::Buffer*>(bi.mtlBuffer), bi.offset);
  g.bind(4, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
  const BufRef& rr = res ? *res : out;
  g.bind(5, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
  g.bindParams(6, p, sizeof p);
  if (!swiglu && s.gemvLong && k >= s.longMinK) {
    g.dispatchThreadgroups(s.gemvLong, (n + s.longR - 1) / s.longR, 1, 1, s.longSg * 32, 1, 1);
    return;
  }
  if (!swiglu && s.gemvShort && k <= s.shortMaxK) {
    g.dispatchThreadgroups(s.gemvShort, (n + s.shortR - 1) / s.shortR, 1, 1, s.shortSg * 32, 1, 1);
    return;
  }
  if (!swiglu && s.gemvSmall && n <= s.smallMaxN) {
    g.dispatchThreadgroups(s.gemvSmall, (n + s.smallR - 1) / s.smallR, 1, 1, s.smallSg * 32, 1, 1);
    return;
  }
  uint32_t sg = swiglu && s.swSg ? s.swSg : s.sg;
  const uint32_t r = swiglu && s.swR ? s.swR : s.r;
  MTL::ComputePipelineState* pso = s.gemv[swiglu ? 1 : 0];
  if (k % 1024 == 0 && k / 1024 >= 5 && k / 1024 <= 6 && s.gemvOne[k / 1024 - 5][swiglu ? 1 : 0])
    pso = s.gemvOne[k / 1024 - 5][swiglu ? 1 : 0], sg = k / 1024;
  g.dispatchThreadgroups(pso, (n + r - 1) / r, 1, 1, sg * 32, 1, 1);
}

void encodeDequantQ8(GpuContext& g, const Q8Psos& s, const BufRef& q, const BufRef& sc, const BufRef& bi,
                     const BufRef& out, uint32_t n, uint32_t k) {
  const uint32_t p[3] = {n, k, 0u};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(q.mtlBuffer), q.offset);
  g.bind(1, static_cast<MTL::Buffer*>(sc.mtlBuffer), sc.offset);
  g.bind(2, static_cast<MTL::Buffer*>(bi.mtlBuffer), bi.offset);
  g.bind(3, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
  g.bindParams(4, p, sizeof p);
  g.dispatch(s.dequant, uint64_t(k), uint64_t(n), 1, 256, 1, 1);
}

// Split-K of the direct q8 GEMM (no SwiGLU): S slices of K (S * tiles ~ the target, kc % 64 == 0) into float
// partials, then lk_f16o_sk_reduce (+ residual). False = not applicable.
// encodeGemmQ8Sk's slice count (< 2 = no split): one function for the encoder and scratchIdleQ8
bool q8T64x32(const Q8Psos& s, int m, int n, int k) {
  if (!s.directS64Al[0] || s.bk != 32 || m % 64 || n % 32 || k % 32) return false;
  for (const auto& r : s.t64x32Shapes)
    if (r[0] == m && r[1] == n && r[2] == k) return true;
  return false;
}
// the f16.q80_hy entry of an exact shape (null: none, or no split-K buffer / reduce, or partials too big)
const std::array<int, 5>* q8Hy(const Q8Psos& s, int m, int n, int k) {
  if (!s.hy || !s.skBuf || !s.skReduce) return nullptr;
  for (const auto& r : s.hyShapes)
    if (r[0] == m && r[1] == n && r[2] == k)
      return size_t(r[4]) * size_t(m - 64 * r[3]) * size_t(n) * 4 <= kSkBytes ? &r : nullptr;
  return nullptr;
}
int q8SkSlices(const Q8Psos& s, int m, int n, int k, bool serial = false) {
  if (const auto* h = q8Hy(s, m, n, k)) return (*h)[4];  // the hybrid writes the shared partials: busy scratch
  if (s.skp && s.skBuf && s.skReduce)  // f16.q80_sk_serial: split only after a barrier (scratchIdleQ8 sees direct: idle)
    for (const auto& r : s.skSerial)
      if (r[0] == m && r[1] == n && r[2] == k)
        return serial && size_t(r[3]) * m * n * 4 <= kSkBytes ? r[3] : 0;
  if (s.skTarget <= 0 || n % 4 || k < s.skMinK || (s.skMaxRows > 0 && m > s.skMaxRows)) return 0;
  if (q8T64x32(s, m, n, k)) return 0;
  const bool big = m >= s.bigMin && n > s.skSmallN;
  const int bt = big ? 64 : 32, tm = (m + bt - 1) / bt, tn = (n + bt - 1) / bt;
  if (tm * tn >= s.skTarget || (s.skMaxTiles > 0 && tm * tn > s.skMaxTiles)) return 0;
  // an explicit f16.q80_sk_s shape entry wins over the f16.q8_splitk_direct rule below (2026-12-21: MN5 idx_qb 512
  // keeps its 9 slices while the other N <= 768 projections go direct)
  if (big && s.skp && m % 64 == 0 && n % 64 == 0 && k % 32 == 0)
    for (const auto& r : s.skShapeS)
      if (r[0] == m && r[1] == n && r[2] == k)
        return r[3] <= k / 32 && size_t(r[3]) * m * n * 4 <= kSkBytes ? r[3] : 0;
  // f16.q8_splitk_direct (2026-12-18): narrow projections at many rows (k / v, beta | alpha) are issued beside
  // independent siblings; with f16.q8_overlap their direct tiles fill each other's last wave, no partials / reduce
  if (s.skDirN > 0 && n <= s.skDirN && m >= s.skDirRows) return 0;
  int S = std::min(s.skMaxS, (s.skTarget + tm * tn - 1) / (tm * tn));
  while (S > 1 && (k % (S * 64) || size_t(S) * m * n * 4 > kSkBytes)) --S;
  return S;
}

bool encodeGemmQ8Sk(GpuContext& g, const Q8Psos& s, const BufRef& x, const BufRef& q, const BufRef& sc, const BufRef& bi,
                    const BufRef& out, const BufRef* res, int m, int n, int k, uint32_t act = 0) {
  const int S = q8SkSlices(s, m, n, k, g.nextBarrierPending());
  if (S < 2) return false;
  if (const auto* h = q8Hy(s, m, n, k)) {  // f16.q80_hy: whole-K tile rows + split tail rows, then the tail's reduce
    const int F = (*h)[3], tn = n / 64, tail = m / 64 - F;
    struct {
      int M, N, K, lda, ldd, ldr, tiles_n, full_rows, S, k_iters, has_res, act;
    } p{m, n, k, k, n, n, tn, F, S, k / 32, res ? 1 : 0, int(act)};
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
    g.bind(1, static_cast<MTL::Buffer*>(q.mtlBuffer), q.offset);
    g.bind(2, static_cast<MTL::Buffer*>(sc.mtlBuffer), sc.offset);
    g.bind(3, static_cast<MTL::Buffer*>(bi.mtlBuffer), bi.offset);
    g.bind(4, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    const BufRef& r0 = res ? *res : out;
    g.bind(5, static_cast<MTL::Buffer*>(r0.mtlBuffer), r0.offset);
    g.bind(6, s.skBuf, 0);
    g.bindParams(7, &p, sizeof p);
    if (s.hyFull && F > 0) {  // f16.q80_hy2: disjoint outputs (out rows < 64 F vs the partials), no barrier between
      g.dispatchThreadgroups(s.hyFull, u32(tn * F), 1, 1, 128, 1, 1);
      g.setNextBarrier(false);
      g.beginDispatch();
      g.dispatchThreadgroups(s.hyTail, u32(tn), u32(tail), u32(S), 128, 1, 1);
    } else {
      g.dispatchThreadgroups(s.hy, u32(tn * F + tn * tail * S), 1, 1, 128, 1, 1);
    }
    g.addWork(2.0 * m * n * k);
    const size_t off = size_t(F) * 64 * size_t(n) * 2;  // the tail rows of out / res
    const uint32_t r[4] = {u32(tail * 64) * u32(n), u32(S), res ? 1u : 0u, act};
    g.beginDispatch();  // reads the partials: barrier by default
    g.bind(0, s.skBuf, 0);
    g.bind(1, static_cast<MTL::Buffer*>(r0.mtlBuffer), r0.offset + off);
    g.bind(2, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset + off);
    g.bindParams(3, r, sizeof r);
    g.dispatch(s.skReduce, uint64_t(tail) * 64 * n / 4, 1, 1, 256, 1, 1);
    return true;
  }
  const bool big = m >= s.bigMin && n > s.skSmallN;
  const int bt = big ? 64 : 32, tm = (m + bt - 1) / bt, tn = (n + bt - 1) / bt;
  struct {
    int M, N, K, lda, ldb, tiles_n, tiles_m, k_iters, kc, shift_m;
  } p{m, n, k, k, k, tn, tm, k / S / 32, k / S, 0};
  if (k % (S * 64)) p.k_iters = k / 32, p.kc = -S;  // uneven slices (f16.q80_sk_s; skpt only)
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
  g.bind(1, static_cast<MTL::Buffer*>(q.mtlBuffer), q.offset);
  g.bind(2, static_cast<MTL::Buffer*>(sc.mtlBuffer), sc.offset);
  g.bind(3, static_cast<MTL::Buffer*>(bi.mtlBuffer), bi.offset);
  g.bind(4, s.skBuf, 0);
  g.bindParams(5, &p, sizeof p);
  MTL::ComputePipelineState* pso = s.sk[big ? 1 : 0];
  if (big && s.skp && m % 64 == 0 && n % 64 == 0) pso = s.skp;
  g.dispatchThreadgroups(pso, u32(tn), u32(tm), u32(S), 128, 1, 1);
  g.addWork(2.0 * m * n * k);
  const uint32_t r[4] = {u32(m) * u32(n), u32(S), res ? 1u : 0u, act};  // act 2: relu2c in the reduce
  g.beginDispatch();  // reads the partials: barrier by default
  g.bind(0, s.skBuf, 0);
  const BufRef& rr = res ? *res : out;
  g.bind(1, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
  g.bind(2, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
  g.bindParams(3, r, sizeof r);
  g.dispatch(s.skReduce, uint64_t(m) * n / 4, 1, 1, 256, 1, 1);
  return true;
}

// out [m, n] = x [m, k] @ W^T (+ res) or SwiGLU over W = [gate ; up] [2n, k], W in 8-bit; M > 1, K % bk == 0.
// act 2 (gemm_relu2c_q80_opt): relu2c in the epilogue, only on the pt kernel; returns whether act was applied
bool encodeGemmQ8(GpuContext& g, const Q8Psos& s, bool swiglu, const BufRef& x, const BufRef& q, const BufRef& sc,
                  const BufRef& bi, const BufRef& out, const BufRef* res, int m, int n, int k, uint32_t act = 0) {
  const bool big0 = m >= s.bigMin && uint64_t((m + s.bigBm - 1) / s.bigBm) * uint64_t((n + s.bigBn - 1) / s.bigBn) >= kOptMinTiles64;
  const int64_t t64 = int64_t((m + 63) / 64) * ((n + 63) / 64);
  const bool k64al = m % 32 == 0 && n % 32 == 0;
  const int sw = swiglu ? 1 : 0;
  const bool b2q = big0 && s.b2Lo > 0 && m >= s.b2Lo && m <= s.b2Hi && n >= s.b2MinN && s.direct2[sw];
  const bool k64 = !b2q && k % 64 == 0 &&
                   (k64al ? s.k64[swiglu ? 1 : 0] && t64 >= s.k64Lo && t64 <= s.k64Hi && n >= s.k64MinN
                          : s.k64u[swiglu ? 1 : 0] && t64 >= s.k64uLo && t64 <= s.k64uHi);
  const bool big = big0 && !k64;
  const bool big2 = big && (b2q || (s.big2Min > 0 && m >= s.big2Min)) && s.direct2[sw];
  const bool s64 = !big && !k64 && s.smallAutoN > 0 && n >= s.smallAutoN && s.directS64[swiglu ? 1 : 0];
  const int bn = big2 ? 64 : big ? s.bigBn : 32, bm = big2 ? 128 : big ? s.bigBm : k64 ? 32 : s64 ? 64 : s.smallBm;
  const bool p32 = !swiglu && q8T64x32(s, m, n, k);
  OptGemmParams p{m, n, k, k, k, n, n, p32 ? n / 32 : (n + bn - 1) / bn, p32 ? m / 64 : (m + bm - 1) / bm, 0,
                  k / (k64 && !p32 ? 64 : s.bk), 0, 0, res ? 1u : 0u, 0, 0.f};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
  g.bind(1, static_cast<MTL::Buffer*>(q.mtlBuffer), q.offset);
  g.bind(2, static_cast<MTL::Buffer*>(sc.mtlBuffer), sc.offset);
  g.bind(3, static_cast<MTL::Buffer*>(bi.mtlBuffer), bi.offset);
  g.bind(4, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
  const BufRef& rr = res ? *res : out;
  g.bind(5, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
  g.bindParams(6, &p, sizeof p);
  MTL::ComputePipelineState* pso = s.direct[big ? 1 : 0][swiglu ? 1 : 0];
  if (m % bm == 0 && n % bn == 0 && s.directAl[big ? 1 : 0][swiglu ? 1 : 0]) pso = s.directAl[big ? 1 : 0][swiglu ? 1 : 0];
  if (s64) pso = m % bm == 0 && n % bn == 0 && s.directS64Al[sw] ? s.directS64Al[sw] : s.directS64[sw];
  if (k64) pso = k64al ? s.k64[swiglu ? 1 : 0] : s.k64u[swiglu ? 1 : 0];
  if (big2) pso = m % bm == 0 && n % bn == 0 && s.direct2Al[sw] ? s.direct2Al[sw] : s.direct2[sw];
  // f16.q80_pt: aligned plain 64 x 64 Q8_0 tiles on the prefetch + k-major staging kernel (lk_q80_gemm_pt_64x64)
  if (s.pt && !swiglu && big && !big2 && bm == 64 && bn == 64 && m % 64 == 0 && n % 64 == 0) pso = s.pt;
  if (p32) pso = s.directS64Al[0];
  // f16.q80_pt32: the aligned 64 x 32 tiles (f16.q8_tile_small / f16.q8_t64x32) on lk_q80_gemm_pt_64x32_ln (BK 32)
  if (s.pt32 && !swiglu && pso == s.directS64Al[0] && s.bk == 32 && m % 64 == 0 && n % 32 == 0 && k % 32 == 0)
    pso = s.pt32;
  const bool actDone = act != 0 && pso != nullptr && (pso == s.pt || pso == s.pt32);
  if (actDone) {  // params were bound above: rebind with the activation
    p.act = act;
    g.bindParams(6, &p, sizeof p);
  }
  g.dispatchThreadgroups(pso, u32(p.tilesN), u32(p.tilesM), 1, p32 ? 128 : big2 ? 256 : big ? s.bigThreads : 128, 1, 1);
  g.addWork((swiglu ? 4.0 : 2.0) * m * n * k);
  return actDone;
}

// Apple10+ few-row 4-bit tensor "GEMV" (f16.q4_gemv_nax_rows). False = not applicable.
bool encodeGemvNaxQ4(GpuContext& g, const Q8Psos& s, bool gu, const BufRef& x, const BufRef& q, const BufRef& sc,
                     const BufRef& bi, const BufRef& out, const BufRef* res, int m, int n, int k) {
  if (m < 2 || m > s.gemvNaxMax || k % s.gemvNaxK != 0 || n % (gu ? 16 : 32) != 0 || !s.tq4gv[gu ? 1 : 0]) return false;
  const int tilesN = n / (gu ? 16 : 32);
  OptGemmParams p{m, n, k, k, k, n, n, tilesN, 1, 0, 0, 0u, 0u, res ? 1u : 0u, 0u, 0.f};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
  g.bind(1, static_cast<MTL::Buffer*>(q.mtlBuffer), q.offset);
  g.bind(2, static_cast<MTL::Buffer*>(sc.mtlBuffer), sc.offset);
  g.bind(3, static_cast<MTL::Buffer*>(bi.mtlBuffer), bi.offset);
  g.bind(4, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
  const BufRef& rr = res ? *res : out;
  g.bind(5, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
  g.bindParams(6, &p, sizeof p);
  g.dispatchThreadgroups(s.tq4gv[gu ? 1 : 0], u32(tilesN), 1, 1, 256, 1, 1);
  g.addWork((gu ? 4.0 : 2.0) * m * n * k);
  return true;
}

// Apple10+ staged 4-bit tensor GEMM (f16.q4_staged_max_rows). False = not applicable.
bool encodeStagedQ4(GpuContext& g, const Q8Psos& s, bool gu, const BufRef& x, const BufRef& q, const BufRef& sc,
                    const BufRef& bi, const BufRef& out, const BufRef* res, int m, int n, int k) {
  if (m < s.stagedMin || m > s.stagedMax || k % 64 != 0 || n % (gu ? 32 : 64) != 0) return false;
  const int a = m <= s.stagedM16Max ? 0 : 1;
  MTL::ComputePipelineState* pso = s.tq4st[a][gu ? 1 : 0];
  if (!pso) return false;
  const int bm = a == 0 ? 16 : 64, tilesM = (m + bm - 1) / bm, tilesN = n / (gu ? 32 : 64);
  const int swz = a == 0 || tilesM <= 3 ? 0 : 1;
  OptGemmParams p{m, n, k, k, k, n, n, tilesN, tilesM, swz, 0, 0u, 0u, res ? 1u : 0u, 0u, 0.f};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
  g.bind(1, static_cast<MTL::Buffer*>(q.mtlBuffer), q.offset);
  g.bind(2, static_cast<MTL::Buffer*>(sc.mtlBuffer), sc.offset);
  g.bind(3, static_cast<MTL::Buffer*>(bi.mtlBuffer), bi.offset);
  g.bind(4, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
  const BufRef& rr = res ? *res : out;
  g.bind(5, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
  g.bindParams(6, &p, sizeof p);
  g.dispatchThreadgroups(pso, u32(tilesN) << swz, u32((tilesM + (1 << swz) - 1) >> swz), 1, a == 0 ? 64 : 128, 1, 1);
  g.addWork((gu ? 4.0 : 2.0) * m * n * k);
  return true;
}

// Apple10+ tensor-op q8 GEMM for frMax < M <= tensorMax (64 x 128 tiles when N % 128 == 0, else 64 x 64). False = not
// applicable.
bool encodeTensorQ8(GpuContext& g, const Q8Psos& s, bool swiglu, const BufRef& x, const BufRef& q, const BufRef& sc,
                    const BufRef& bi, const BufRef& out, const BufRef* res, int m, int n, int k) {
  if (!swiglu && encodeGemvNaxQ4(g, s, false, x, q, sc, bi, out, res, m, n, k)) return true;
  if (!swiglu && encodeStagedQ4(g, s, false, x, q, sc, bi, out, res, m, n, k)) return true;
  if (!s.tq8[0][0] || m > s.tensorMax || k % 32 != 0) return false;
  if (m <= s.smallMax && s.tq8small && !swiglu && n % s.smallBn == 0) {  // 16-row tiles (f16.q4_tensor_small_rows)
    const int tilesM = (m + 15) / 16, tilesN = n / s.smallBn;
    OptGemmParams p{m, n, k, k, k, n, n, tilesN, tilesM, 0, 0, 0u, 0u, res ? 1u : 0u, 0u, 0.f};
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
    g.bind(1, static_cast<MTL::Buffer*>(q.mtlBuffer), q.offset);
    g.bind(2, static_cast<MTL::Buffer*>(sc.mtlBuffer), sc.offset);
    g.bind(3, static_cast<MTL::Buffer*>(bi.mtlBuffer), bi.offset);
    g.bind(4, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    const BufRef& rr = res ? *res : out;
    g.bind(5, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
    g.bindParams(6, &p, sizeof p);
    g.dispatchThreadgroups(s.tq8small, u32(tilesN), u32(tilesM), 1, s.smallBn == 32 ? 32 : 64, 1, 1);
    g.addWork(2.0 * m * n * k);
    return true;
  }
  if (m >= s.sharedMin && n % 128 == 0 && s.tq8s[swiglu ? 1 : 0]) {
    const int tilesM = (m + 127) / 128, tilesN = n / 128, swz = tilesM <= 3 ? 0 : 1;
    OptGemmParams p{m, n, k, k, k, n, n, tilesN, tilesM, swz, 0, 0u, 0u, res ? 1u : 0u, 0u, 0.f};
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
    g.bind(1, static_cast<MTL::Buffer*>(q.mtlBuffer), q.offset);
    g.bind(2, static_cast<MTL::Buffer*>(sc.mtlBuffer), sc.offset);
    g.bind(3, static_cast<MTL::Buffer*>(bi.mtlBuffer), bi.offset);
    g.bind(4, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    const BufRef& rr = res ? *res : out;
    g.bind(5, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
    g.bindParams(6, &p, sizeof p);
    g.dispatchThreadgroups(s.tq8s[swiglu ? 1 : 0], u32(tilesN) << swz, u32((tilesM + (1 << swz) - 1) >> swz), 1, 512, 1, 1);
    g.addWork((swiglu ? 4.0 : 2.0) * m * n * k);
    return true;
  }
  const int t = n % 128 == 0 && !s.tile64 ? 0 : 1, bn = t == 0 ? 128 : 64;
  if (n % bn != 0 || !s.tq8[t][swiglu ? 1 : 0]) return false;
  const int tilesM = (m + 63) / 64, tilesN = n / bn, swz = tilesM <= 3 ? 0 : 1;
  OptGemmParams p{m, n, k, k, k, n, n, tilesN, tilesM, swz, 0, 0u, 0u, res ? 1u : 0u, 0u, 0.f};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
  g.bind(1, static_cast<MTL::Buffer*>(q.mtlBuffer), q.offset);
  g.bind(2, static_cast<MTL::Buffer*>(sc.mtlBuffer), sc.offset);
  g.bind(3, static_cast<MTL::Buffer*>(bi.mtlBuffer), bi.offset);
  g.bind(4, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
  const BufRef& rr = res ? *res : out;
  g.bind(5, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
  g.bindParams(6, &p, sizeof p);
  g.dispatchThreadgroups(s.tq8[t][swiglu ? 1 : 0], u32(tilesN) << swz, u32((tilesM + (1 << swz) - 1) >> swz), 1,
                         t == 0 ? 256 : 128, 1, 1);
  g.addWork((swiglu ? 4.0 : 2.0) * m * n * k);
  return true;
}

// 2 <= M <= frMax: the few-row MMA (lk_q8_gemm_fr; tile choice = the f16 encodeFewRows rule). false: not applicable.
bool encodeFewRowsQ8(GpuContext& g, const Q8Psos& s, bool swiglu, const BufRef& x, const BufRef& q, const BufRef& sc,
                     const BufRef& bi, const BufRef& out, const BufRef* res, int64_t m, int64_t n, int64_t k) {
  if (m < 2 || m > s.frMax || k % 64 || x.offset % 16 || q.offset % 16) return false;
  if (m >= s.stagedMin && m <= s.stagedMax && s.tq4st[0][swiglu ? 1 : 0] && n % (swiglu ? 32 : 64) == 0) return false;
  if (m <= s.gemvNaxMax && s.tq4gv[swiglu ? 1 : 0] && k % s.gemvNaxK == 0 && n % (swiglu ? 16 : 32) == 0) return false;
  if (m <= s.smallMax && s.tq8small && k % 32 == 0 && n % s.smallBn == 0 && (!swiglu || s.tq8gusmall)) return false;  // tensor
  const uint32_t rt = m > 8 ? 2 : 1, sw = swiglu ? 2 : 1;
  uint32_t nsg = n <= 6144 ? 16 : 8;
  while (nsg > 1 && nsg > uint32_t(k / 64)) nsg /= 2;
  uint32_t nt = rt == 2 ? uint32_t(s.frNtMax2) : 4;
  while (nt > 1 && (nsg * nt * rt * sw > 64 || uint64_t(n) / (8 * nt) < 128)) nt /= 2;
  while (nsg > 1 && nsg * nt * rt * sw > 64) nsg /= 2;
  const int a = nt == 4 ? 2 : nt == 2 ? 1 : 0;
  MTL::ComputePipelineState* pso = s.fr[a][rt - 1][swiglu ? 1 : 0];
  if (!pso) return false;
  // the pipeline's register-limited thread cap (e.g. lk_q6k_gemm_fr_4x1_hd: 448 < 16 simdgroups): fewer K splits
  while (nsg > 1 && nsg * 32 > pso->maxTotalThreadsPerThreadgroup()) nsg /= 2;
  const uint32_t p[5] = {u32(m), u32(n), u32(k), nsg, res ? 1u : 0u};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
  g.bind(1, static_cast<MTL::Buffer*>(q.mtlBuffer), q.offset);
  g.bind(2, static_cast<MTL::Buffer*>(sc.mtlBuffer), sc.offset);
  g.bind(3, static_cast<MTL::Buffer*>(bi.mtlBuffer), bi.offset);
  g.bind(4, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
  const BufRef& rr = res ? *res : out;
  g.bind(5, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
  g.bindParams(6, p, sizeof p);
  g.dispatchThreadgroups(pso, u32((n + 8 * nt - 1) / (8 * nt)), u32((m + 8 * rt - 1) / (8 * rt)), 1, nsg * 32, 1, 1);
  g.addWork(2.0 * m * n * sw * k);
  return true;
}

bool q8Shapes(ExecCtx& ctx, int64_t k, const BufRef& x, const char* op) {
  if (k % 64 != 0 || x.offset % 8 != 0) {
    (void)op;
    ctx.error = "q8 op: K must be a multiple of 64 and x 8-byte aligned";
    return false;
  }
  return true;
}

// gemm_add_q8_opt: ptrs x, q, s, b, res, out, wf (scratch f16[N, K]). ints x(M, K), q(N, K), s(N, G), b(N, G),
// res(M, N), out(M, N), wf(N, K).
void runGemmAddQ8(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const auto& s = *static_cast<const Q8Psos*>(a.state);
  const int64_t m = a.ints[0], k = a.ints[1], n = a.ints[2];
  if (m == 0 || n == 0 || !q8Shapes(ctx, k, a.bufs[0], "gemm_add_q8_opt")) return;
  if (m == 1) return encodeGemvQ8(g, s, false, a.bufs[0], a.bufs[1], a.bufs[2], a.bufs[3], a.bufs[5], &a.bufs[4], u32(n), u32(k));
  if (encodeFewRowsQ8(g, s, false, a.bufs[0], a.bufs[1], a.bufs[2], a.bufs[3], a.bufs[5], &a.bufs[4], m, n, k)) return;
  if (encodeTensorQ8(g, s, false, a.bufs[0], a.bufs[1], a.bufs[2], a.bufs[3], a.bufs[5], &a.bufs[4], int(m), int(n), int(k)))
    return;
  if (m <= s.directMax && k % s.bk == 0 &&
      encodeGemmQ8Sk(g, s, a.bufs[0], a.bufs[1], a.bufs[2], a.bufs[3], a.bufs[5], &a.bufs[4], int(m), int(n), int(k)))
    return;
  if (m <= s.directMax && k % s.bk == 0)
    return (void)encodeGemmQ8(g, s, false, a.bufs[0], a.bufs[1], a.bufs[2], a.bufs[3], a.bufs[5], &a.bufs[4], int(m), int(n), int(k));
  encodeDequantQ8(g, s, a.bufs[1], a.bufs[2], a.bufs[3], a.bufs[6], u32(n), u32(k));
  g.setNextBarrier(true);  // the GEMM reads the dequantized scratch
  Epi e;
  e.res = &a.bufs[4];
  encodeSteel(g, s.gemm, a.bufs[0], 0, a.bufs[6], true, e, a.bufs[5], 0, int(m), int(n), int(k));
}

// gemm_iq4_opt / gemm_add_iq4_opt (Qwen3.8 IQ4_XS / IQ4_NL matrices, kernels/gpu/qwen38_opt.metal): ptrs x, q, s,
// [res,] out, wf (scratch f16[N, K]). ints x(M, K) 0-1, q(N, K / 2) 2-3, s(N, K / 32) 4-5, [res 6-7,] out, wf.
// M = 1: lk_iq4_gemv_<f16.iq4_gemv> (default 4x4); M > 1: lk_q38_dequant_iq4 into wf + the steel f16 GEMM.
struct Iq4Psos {
  OptGemmPsos gemm;
  MTL::ComputePipelineState* gemv = nullptr;
  MTL::ComputePipelineState* dequant = nullptr;
  MTL::ComputePipelineState* fr[3][2] = {};  // lk_iq4_gemm_fr_{1,2,4}x{1,2}: 2 <= M <= 16 (f16.iq4_fr)
  uint32_t nsg = 4, nr = 4;
  bool frOn = true;
  // 17 <= M <= steelMax (f16.iq4_steel_max_rows): lk_iq4_gemm_<tile> (steel + the IQ4 B loader, no f16 scratch)
  // [32x32, 64x32, 64x64, 128x64]; [1] = the aligned (function constant 40) twins
  MTL::ComputePipelineState* steel[2][4] = {};
  int steelMax = 0, big2Min = 512;
  int tileForce = -1;  // f16.iq4_tile (race knob): 0..3 = always that tile, -1 = the rule
};
Status prepareIq4(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new Iq4Psos;
  Status st = loadGemmPsos(pc, s->gemm);
  const std::string v = kernelSetting(pc, "f16.iq4_gemv", "4x4");
  unsigned nsg = 0, nr = 0;
  if (st.isOk() && (std::sscanf(v.c_str(), "%ux%u", &nsg, &nr) != 2 || !nsg || !nr))
    st = Status::error("f16.iq4_gemv: NSGxNR, got " + v);
  s->nsg = nsg, s->nr = nr;
  if (st.isOk() && !(s->gemv = pc.gpu->pipeline("lk_iq4_gemv_" + v))) st = Status::error("missing lk_iq4_gemv_" + v);
  if (st.isOk() && !(s->dequant = pc.gpu->pipeline("lk_q38_dequant_iq4"))) st = Status::error("missing lk_q38_dequant_iq4");
  s->frOn = kernelSetting(pc, "f16.iq4_fr", "1") == "1";
  for (int a = 0; st.isOk() && s->frOn && a < 3; ++a)
    for (int r = 0; st.isOk() && r < 2; ++r) {
      const std::string nm = "lk_iq4_gemm_fr_" + std::to_string(1 << a) + "x" + std::to_string(r + 1);
      if (!(s->fr[a][r] = pc.gpu->pipeline(nm))) st = Status::error("missing " + nm);
    }
  s->steelMax = std::atoi(kernelSetting(pc, "f16.iq4_steel_max_rows", "1024").c_str());
  s->big2Min = std::atoi(kernelSetting(pc, "f16.iq4_big2_min_rows", "512").c_str());
  static const char* kTiles[4] = {"32x32x32_2x2", "64x32x32_2x2", "64x64x32_2x2", "128x64x32_4x2"};
  if (const std::string tf = kernelSetting(pc, "f16.iq4_tile"); !tf.empty())
    for (int t = 0; t < 4; ++t)
      if (std::string(kTiles[t]).rfind(tf + "_", 0) == 0) s->tileForce = t;
  for (int t = 0; st.isOk() && s->steelMax > 16 && t < 4; ++t) {
    const std::string nm = std::string("lk_iq4_gemm_") + kTiles[t];
    if (!(s->steel[0][t] = pc.gpu->pipeline(nm))) st = Status::error("missing " + nm);
    else s->steel[1][t] = pc.gpu->pipelineBools(nm, {{40, true}});
  }
  if (!st.isOk()) {
    delete s;
    return st;
  }
  *state = s;
  return Status::ok();
}
void destroyIq4(void* s) { delete static_cast<Iq4Psos*>(s); }
template <bool Res>
void runGemmIq4(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const auto& s = *static_cast<const Iq4Psos*>(a.state);
  const int64_t m = a.ints[0], k = a.ints[1], n = a.ints[2];
  if (m == 0 || n == 0) return;
  const BufRef &x = a.bufs[0], &q = a.bufs[1], &sc = a.bufs[2], &out = a.bufs[Res ? 4 : 3], &wf = a.bufs[Res ? 5 : 4];
  const BufRef* res = Res ? &a.bufs[3] : nullptr;
  if (m == 1) {
    const uint32_t p[3] = {u32(n), u32(k), Res ? 1u : 0u};
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
    g.bind(1, static_cast<MTL::Buffer*>(q.mtlBuffer), q.offset);
    g.bind(2, static_cast<MTL::Buffer*>(sc.mtlBuffer), sc.offset);
    g.bind(3, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    const BufRef& rr = res ? *res : out;
    g.bind(4, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
    g.bindParams(5, p, sizeof p);
    g.dispatchThreadgroups(s.gemv, u32((n + s.nr - 1) / s.nr), 1, 1, s.nsg * 32, 1, 1);
    g.addWork(2.0 * double(n) * double(k));
    return;
  }
  if (s.frOn && m <= 16 && k % 64 == 0 && x.offset % 16 == 0 && q.offset % 16 == 0) {
    // the few-row simdgroup-matrix kernel (encodeFewRowsQ8's NSG / NT rule): weights decoded in registers, no scratch
    const uint32_t rt = m > 8 ? 2 : 1;
    uint32_t nsg = n <= 6144 ? 16 : 8;
    while (nsg > 1 && nsg > uint32_t(k / 64)) nsg /= 2;
    uint32_t nt = 4;
    while (nt > 1 && (nsg * nt * rt > 64 || uint64_t(n) / (8 * nt) < 128)) nt /= 2;
    while (nsg > 1 && nsg * nt * rt > 64) nsg /= 2;
    MTL::ComputePipelineState* pso = s.fr[nt == 4 ? 2 : nt == 2 ? 1 : 0][rt - 1];
    while (nsg > 1 && nsg * 32 > pso->maxTotalThreadsPerThreadgroup()) nsg /= 2;
    const uint32_t p[5] = {u32(m), u32(n), u32(k), nsg, Res ? 1u : 0u};
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
    g.bind(1, static_cast<MTL::Buffer*>(q.mtlBuffer), q.offset);
    g.bind(2, static_cast<MTL::Buffer*>(sc.mtlBuffer), sc.offset);
    g.bind(3, static_cast<MTL::Buffer*>(sc.mtlBuffer), sc.offset);
    g.bind(4, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    const BufRef& rr = res ? *res : out;
    g.bind(5, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
    g.bindParams(6, p, sizeof p);
    g.dispatchThreadgroups(pso, u32((n + 8 * nt - 1) / (8 * nt)), u32((m + 8 * rt - 1) / (8 * rt)), 1, nsg * 32, 1, 1);
    g.addWork(2.0 * double(m) * double(n) * double(k));
    return;
  }
  if (m > 16 && m <= s.steelMax && s.steel[0][0] && k % 32 == 0) {
    // steel tiles with the IQ4 B loader: 64x64 once its grid has >= 256 tiles, else 32x32; 128x64 from big2Min rows.
    // 2026-12-18 L1 vs MLX (ours / MLX, tiles 32x32 | 64x64 | 128x64): gate 17408 @ 128 rows (544 tiles of 64) 0.989 |
    // 0.971 | 1.009; z 6144 @ 128 (192 tiles) 0.989 | 1.024 | 1.158; gate @ 512 11.77 | 11.13 | 10.99 ms, z @ 512
    // 4.02 | 4.07 | 4.07 ms; z @ 32: 64x32 / 64x64 2x slower than 32x32, BK 64 tiles +4..9 %
    const bool big = m >= 64 && uint64_t((m + 63) / 64) * uint64_t((n + 63) / 64) >= 256;
    const int t = s.tileForce >= 0 ? s.tileForce : !big ? 0 : m >= s.big2Min ? 3 : 2;
    static const int kBm[4] = {32, 64, 64, 128}, kBn[4] = {32, 32, 64, 64};
    const int bm = kBm[t], bn = kBn[t];
    OptGemmParams p{int(m), int(n), int(k), int(k), int(k), int(n), int(n), int((n + bn - 1) / bn), int((m + bm - 1) / bm),
                    0, int(k / 32), 0, 0, Res ? 1u : 0u, 0, 0.f};
    MTL::ComputePipelineState* pso = m % bm == 0 && n % bn == 0 && s.steel[1][t] ? s.steel[1][t] : s.steel[0][t];
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
    g.bind(1, static_cast<MTL::Buffer*>(q.mtlBuffer), q.offset);
    g.bind(2, static_cast<MTL::Buffer*>(sc.mtlBuffer), sc.offset);
    g.bind(3, static_cast<MTL::Buffer*>(sc.mtlBuffer), sc.offset);
    g.bind(4, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    const BufRef& rr = res ? *res : out;
    g.bind(5, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
    g.bindParams(6, &p, sizeof p);
    g.dispatchThreadgroups(pso, u32(p.tilesN), u32(p.tilesM), 1, t == 3 ? 256 : 128, 1, 1);
    g.addWork(2.0 * double(m) * double(n) * double(k));
    return;
  }
  const uint32_t p[3] = {u32(n), u32(k), 0u};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(q.mtlBuffer), q.offset);
  g.bind(1, static_cast<MTL::Buffer*>(sc.mtlBuffer), sc.offset);
  g.bind(2, static_cast<MTL::Buffer*>(wf.mtlBuffer), wf.offset);
  g.bindParams(3, p, sizeof p);
  g.dispatch(s.dequant, uint64_t(k), uint64_t(n), 1, 256, 1, 1);
  g.setNextBarrier(true);  // the GEMM reads the dequantized scratch
  Epi e;
  e.res = res;
  encodeSteel(g, s.gemm, x, 0, wf, true, e, out, 0, int(m), int(n), int(k));
}

// The q8-family GEMM ops (gemm[_add]_<fmt>_opt): M = 1 is always the GEMV (x, w, [res,] out only), never the f16
// scratch nor the split-K buffer (KernelEntry::scratchIdle).
bool scratchIdleM1(const KernelArgs& a) { return a.ints[0] == 1; }

// f16.q8_overlap (2026-12-18): also idle when the call takes a direct path (few rows / tensor / steel tile, M <=
// f16.q8_direct_max_rows) without splitting K: those never touch the f16 scratch nor the shared split-K buffer. Every
// q8 op's scratch is the same arena range, so a busy scratch made each GEMM a barrier after the previous one:
// independent projections of one input (q / k / v, gate / up) ran serialized, each kernel's partial last wave idle.
// A split-K call stays busy: its shared partial buffer is ordered by that scratch conflict.
bool scratchIdleQ8(const KernelArgs& a) {
  const int64_t m = a.ints[0], k = a.ints[1], n = a.ints[2];
  if (m == 1) return true;
  const auto& s = *static_cast<const Q8Psos*>(a.state);
  return s.overlap && m <= s.directMax && k % s.bk == 0 && q8SkSlices(s, int(m), int(n), int(k)) < 2;
}

// gemm_q40_opt (the Gemma 4 port: the projections feed a post-norm, no residual): ptrs x, q, s, b (= s), out, scratch
// (f16[N, K]). ints x(M, K), q(N, K / 2), s, b, out(M, N), scratch. runGemmAddQ8 without the residual.
void runGemmQ8NoRes(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const auto& s = *static_cast<const Q8Psos*>(a.state);
  const int64_t m = a.ints[0], k = a.ints[1], n = a.ints[2];
  if (m == 0 || n == 0 || !q8Shapes(ctx, k, a.bufs[0], "gemm_q8_opt")) return;
  const BufRef &x = a.bufs[0], &q = a.bufs[1], &sc = a.bufs[2], &bi = a.bufs[3], &out = a.bufs[4], &wf = a.bufs[5];
  if (m == 1) return encodeGemvQ8(g, s, false, x, q, sc, bi, out, nullptr, u32(n), u32(k));
  if (encodeFewRowsQ8(g, s, false, x, q, sc, bi, out, nullptr, m, n, k)) return;
  if (m <= s.directMax && k % s.bk == 0 && encodeGemmQ8Sk(g, s, x, q, sc, bi, out, nullptr, int(m), int(n), int(k)))
    return;
  if (m <= s.directMax && k % s.bk == 0)
    return (void)encodeGemmQ8(g, s, false, x, q, sc, bi, out, nullptr, int(m), int(n), int(k));
  encodeDequantQ8(g, s, q, sc, bi, wf, u32(n), u32(k));
  g.setNextBarrier(true);
  encodeSteel(g, s.gemm, x, 0, wf, true, Epi{}, out, 0, int(m), int(n), int(k));
}

// gemm_relu2c_q80_opt (2026-12-21, MN5 shared-expert / dense up projections): out = relu2c(half(x @ W^T)) (one-exp
// form, LkoRelu2c). Fused where the kernel has it (split-K reduce, the aligned pt 64x64 tile), else the plain GEMM
// then lk_f16o_relu2c in place. ptrs / ints as gemm_q80_opt.
Status prepareQ80Relu2c(PrepareCtx& pc, const Op& op, void** state) {
  Status st = prepareQ80(pc, op, state);
  if (!st.isOk()) return st;
  auto* s = static_cast<Q8Psos*>(*state);
  s->relu2c = pc.gpu->pipeline("lk_f16o_relu2c");
  if (!s->relu2c) {
    destroyQ8(s);
    *state = nullptr;
    return Status::error("gemm_relu2c_q80_opt: lk_f16o_relu2c missing from the metallib");
  }
  return st;
}

void runGemmRelu2cQ8(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const auto& s = *static_cast<const Q8Psos*>(a.state);
  const int64_t m = a.ints[0], k = a.ints[1], n = a.ints[2];
  if (m == 0 || n == 0 || !q8Shapes(ctx, k, a.bufs[0], "gemm_relu2c_q8_opt")) return;
  const BufRef &x = a.bufs[0], &q = a.bufs[1], &sc = a.bufs[2], &bi = a.bufs[3], &out = a.bufs[4], &wf = a.bufs[5];
  bool done = false;
  if (m == 1) {
    encodeGemvQ8(g, s, false, x, q, sc, bi, out, nullptr, u32(n), u32(k), true);  // every GEMV pso: lk_q8_gemv_ks
    done = true;
  } else if (encodeFewRowsQ8(g, s, false, x, q, sc, bi, out, nullptr, m, n, k)) {
  } else if (m <= s.directMax && k % s.bk == 0 &&
             encodeGemmQ8Sk(g, s, x, q, sc, bi, out, nullptr, int(m), int(n), int(k), 2u)) {
    done = true;
  } else if (m <= s.directMax && k % s.bk == 0) {
    done = encodeGemmQ8(g, s, false, x, q, sc, bi, out, nullptr, int(m), int(n), int(k), 2u);
  } else {
    encodeDequantQ8(g, s, q, sc, bi, wf, u32(n), u32(k));
    g.setNextBarrier(true);
    encodeSteel(g, s.gemm, x, 0, wf, true, Epi{}, out, 0, int(m), int(n), int(k));
  }
  if (done) return;
  const uint32_t cnt = u32(m * n);
  g.setNextBarrier(true);  // the activation reads the GEMM output
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
  g.bindParams(1, &cnt, sizeof cnt);
  g.dispatch(s.relu2c, uint64_t(cnt), 1, 1, 256, 1, 1);
}

// embedding_q8_opt: ptrs ids, q, s, b, out. ints ids(T), q(V, D), s(V, G), b(V, G), out(T, D). Ids read on the GPU
// (out-of-range -> row 0, as embedding_dev).
void runEmbeddingQ8(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], v = a.ints[1], d = a.ints[2];
  if (t == 0) return;
  if (d % 64 != 0) {
    ctx.error = "embedding_q8_opt: D must be a multiple of 64";
    return;
  }
  GpuContext& g = *ctx.gpu;
  const uint32_t p[3] = {u32(t), u32(d), u32(v)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  g.bindParams(5, p, sizeof p);
  g.dispatch(psoOf(a), uint64_t(d), uint64_t(t), 1, 256, 1, 1);
}

// embedding_q80_opt: as runEmbeddingQ8 (Q8_0: no bias), 16 values per thread (D % 32 == 0)
void runEmbeddingQ80(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], v = a.ints[1], d = a.ints[2];
  if (t == 0) return;
  if (d % 32 != 0) {
    ctx.error = "embedding_q80_opt: D must be a multiple of 32";
    return;
  }
  GpuContext& g = *ctx.gpu;
  const uint32_t p[3] = {u32(t), u32(d), u32(v)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  g.bindParams(5, p, sizeof p);
  g.dispatch(psoOf(a), uint64_t(d / 16), uint64_t(t), 1, 256, 1, 1);
}

// embedding_q4_opt: as runEmbeddingQ8 with q packed u8[V, D / 2] (ints q(V, D / 2)).
// embedding_mx8 / mx4 (the MX ports): ptrs ids, q, s, s (biases slot), out. D from the scales: 32 * s(V, D / 32).
void runEmbeddingMx(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], v = a.ints[1], d = 32 * a.ints[4];
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t p[3] = {u32(t), u32(d), u32(v)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  g.bindParams(5, p, sizeof p);
  g.dispatch(psoOf(a), uint64_t(d), uint64_t(t), 1, 256, 1, 1);
}

// dequant_mx8 / mx4: ptrs q, s, s, out. ints q(N, ..), s(N, K / 32), s, out, transpose (ints[8]).
void runDequantMx(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t n = a.ints[0], k = 32 * a.ints[3];
  if (n == 0 || k == 0) return;
  GpuContext& gc = *ctx.gpu;
  const uint32_t p[3] = {u32(n), u32(k), a.ints[8] != 0 ? 1u : 0u};
  gc.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(gc, i, a, i);
  gc.bindParams(4, p, sizeof p);
  gc.dispatch(psoOf(a), uint64_t(k), uint64_t(n), 1, 256, 1, 1);
}

void runEmbeddingQ4(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], v = a.ints[1], d = 2 * a.ints[2];
  if (t == 0) return;
  if (d % 64 != 0) {
    ctx.error = "embedding_q4_opt: D must be a multiple of 64";
    return;
  }
  GpuContext& g = *ctx.gpu;
  const uint32_t p[3] = {u32(t), u32(d), u32(v)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  g.bindParams(5, p, sizeof p);
  g.dispatch(psoOf(a), uint64_t(d), uint64_t(t), 1, 256, 1, 1);
}
// embedding_q4k_opt: f16.qk_emb_v 8 = lk_q4k_embedding8 (8 values per thread; 16-byte aligned out rows)
void runEmbeddingQ4k(ExecCtx& ctx, const KernelArgs& a) {
  const auto& s = *static_cast<const VecPsoState*>(a.state);
  const int64_t t = a.ints[0], v = a.ints[1], d = 2 * a.ints[2];
  if (s.v != 8 || t == 0 || d % 64 != 0 || a.bufs[4].offset % 16 != 0) return runEmbeddingQ4(ctx, a);
  GpuContext& g = *ctx.gpu;
  const uint32_t p[3] = {u32(t), u32(d), u32(v)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  g.bindParams(5, p, sizeof p);
  g.dispatch(s.vec, uint64_t(d / 8), uint64_t(t), 1, 256, 1, 1);
}

// embedding_q6h_opt / dequant_q6h (the certified Q6_K head layout, F11 2026-11-28): q (t5 plane) u8[V, D * 5 / 8].
void runEmbeddingQ6h(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], v = a.ints[1], d = a.ints[2] / 5 * 8;
  if (t == 0) return;
  if (d % 256 != 0 || a.ints[2] % 5 != 0) {
    ctx.error = "embedding_q6h_opt: D must be a multiple of 256";
    return;
  }
  GpuContext& g = *ctx.gpu;
  const uint32_t p[3] = {u32(t), u32(d), u32(v)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  g.bindParams(5, p, sizeof p);
  g.dispatch(psoOf(a), uint64_t(d), uint64_t(t), 1, 256, 1, 1);
}

// lm_head_last_q4_opt: runLmHeadQ8 on the 4x4 4-bit GEMV (4 rows per 128-thread threadgroup; C11: the 8x1 head
// read 231 GB/s on the 8B).
void runLmHeadQ4(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], d = a.ints[1], v = a.ints[2];
  if (t == 0 || v == 0) return;
  const BufRef& x = a.bufs[0];
  const uint64_t off = x.offset + uint64_t(t - 1) * uint64_t(d) * 2;
  if (d % 64 != 0 || off % 8 != 0) {
    ctx.error = "lm_head_last_q4_opt: D must be a multiple of 64 and x 8-byte aligned";
    return;
  }
  GpuContext& g = *ctx.gpu;
  const uint32_t p[3] = {u32(d), u32(v), 0u};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), off);
  for (uint32_t i = 1; i < 4; ++i) bindArg(g, i, a, i);
  bindArg(g, 4, a, 4);
  bindArg(g, 5, a, 4);  // res: unused (has_res 0)
  g.bindParams(6, p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), (u32(v) + 3) / 4, 1, 1, 4 * 32, 1, 1);
}

// lm_head_last_q4k / q6k: runLmHeadQ4 with the shape of f16.qk_head_gemv (<SG>x<R>, default 4x4; F11 2026-11-28:
// K = 3072 splits evenly over 3 / 6 simdgroups).
template <int Bits>
Status prepareQkHead(PrepareCtx& pc, const Op&, void** state) {
  auto* st = new QkvState;
  const std::string v = kernelSetting(pc, "f16.qk_head_gemv", "4x4");
  if (std::sscanf(v.c_str(), "%ux%u", &st->sg, &st->r) != 2) {
    delete st;
    return Status::error("f16.qk_head_gemv: expected SGxR, got " + v);
  }
  // "<SG>x<R>s" (q4k / q6k, 2026-12-18): the subnormal nibble decode (lk_<fmt>_gemv_ks_<SG>x<R>s_f32)
  const std::string sn = (Bits == 41 || Bits == 61) && !v.empty() && v.back() == 's' ? "s" : "";
  const std::string fn = std::string(Bits == 41 ? "lk_q4k" : Bits == 62 ? "lk_q6h" : Bits == 88 ? "lk_mx8" : Bits == 84 ? "lk_mx4" : "lk_q6k") + "_gemv_ks_" + std::to_string(st->sg) + "x" + std::to_string(st->r) + sn + "_f32";
  if (!(st->pso = pc.gpu->pipeline(fn))) {
    delete st;
    return Status::error("missing " + fn);
  }
  *state = st;
  return Status::ok();
}
void runLmHeadQk(ExecCtx& ctx, const KernelArgs& a) {
  const auto& st = *static_cast<const QkvState*>(a.state);
  const int64_t t = a.ints[0], d = a.ints[1], v = a.ints[2];
  if (t == 0 || v == 0) return;
  const BufRef& x = a.bufs[0];
  const uint64_t off = x.offset + uint64_t(t - 1) * uint64_t(d) * 2;
  if (d % 256 != 0 || off % 8 != 0) {
    ctx.error = "lm_head_last_q4k / q6k: D must be a multiple of 256 and x 8-byte aligned";
    return;
  }
  GpuContext& g = *ctx.gpu;
  const uint32_t p[3] = {u32(d), u32(v), 0u};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), off);
  for (uint32_t i = 1; i < 4; ++i) bindArg(g, i, a, i);
  bindArg(g, 4, a, 4);
  bindArg(g, 5, a, 4);  // res: unused (has_res 0)
  g.bindParams(6, p, sizeof p);
  g.dispatchThreadgroups(st.pso, (u32(v) + st.r - 1) / st.r, 1, 1, st.sg * 32, 1, 1);
}

// lm_head_last_q8_opt: ptrs x, q, s, b, out. ints x(T, D), q(V, D), s(V, G), b(V, G), out(1, V). The last row of x
// through the 8-bit head: the K-split int8 GEMV with f32 output (lk_q8_gemv_ks_8x1_f32).
void runLmHeadQ8(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], d = a.ints[1], v = a.ints[2];
  if (t == 0 || v == 0) return;
  const BufRef& x = a.bufs[0];
  const uint64_t off = x.offset + uint64_t(t - 1) * uint64_t(d) * 2;
  if (d % 64 != 0 || off % 8 != 0) {
    ctx.error = "lm_head_last_q8_opt: D must be a multiple of 64 and x 8-byte aligned";
    return;
  }
  GpuContext& g = *ctx.gpu;
  const uint32_t p[3] = {u32(d), u32(v), 0u};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), off);
  for (uint32_t i = 1; i < 4; ++i) bindArg(g, i, a, i);
  bindArg(g, 4, a, 4);
  bindArg(g, 5, a, 4);  // res: unused (has_res 0)
  g.bindParams(6, p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), u32(v), 1, 1, 8 * 32, 1, 1);
}

// rmsnorm_gemm[_swiglu]_q8_opt: ptrs x, g, q, s, b, out, ws (scratch f16[M, K]), wf (scratch f16[Nw, K]).
// ints x(M, K), g(K), q(Nw, K), s(Nw, G), b(Nw, G), out(M, N), ws(M, K), wf(Nw, K); floats eps.
// Pre (2026-12-14, Gemma 4: the post-norm kernel writes the next block's RMSNorm): x is already normalized -- no norm
// dispatch. Buffers then: x, q, s, b, out, wf (ints x(M, K), q(N, K / 2), ...); otherwise x, g, q, s, b, out, ws, wf.
template <bool Swiglu, bool Pre = false>
void runRmsGemmQ8(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const auto& s = *static_cast<const Q8Psos*>(a.state);
  const int64_t m = a.ints[0], k = a.ints[1], nw = a.ints[Pre ? 2 : 3], n = Swiglu ? nw / 2 : nw;
  if (m == 0 || n == 0 || !q8Shapes(ctx, k, a.bufs[0], "rmsnorm_gemm_q8_opt")) return;
  constexpr int o = Pre ? -1 : 0;  // buffer index shift (no gamma)
  const BufRef &x = a.bufs[0], &gam = a.bufs[Pre ? 0 : 1], &out = a.bufs[5 + o], &ws = Pre ? a.bufs[0] : a.bufs[6],
               &wf = a.bufs[7 + 2 * o];
  const BufRef &qb = a.bufs[2 + o], &scb = a.bufs[3 + o], &bib = a.bufs[4 + o];
  if (!Pre && m == 1 && s.rmsi[Swiglu ? 1 : 0] && x.offset % 8 == 0 && gam.offset % 8 == 0) {
    const struct {
      uint32_t k, n;
      float eps;
    } p{u32(k), u32(n), static_cast<float>(a.floats[0])};
    g.beginDispatch();
    const BufRef* b[6] = {&x, &gam, &a.bufs[2], &a.bufs[3], &a.bufs[4], &out};
    for (uint32_t i = 0; i < 6; ++i) g.bind(i, static_cast<MTL::Buffer*>(b[i]->mtlBuffer), b[i]->offset);
    g.bindParams(6, &p, sizeof p);
    const uint32_t isg = Swiglu && s.swSg ? s.swSg : s.sg, ir = Swiglu && s.swR ? s.swR : s.r;
    g.dispatchThreadgroups(s.rmsi[Swiglu ? 1 : 0], (u32(n) + ir - 1) / ir, 1, 1, isg * 32, 1, 1);
    return;
  }
  if (!Pre) {
    // the Q4_0 port's lk_g4_rmsnorm takes a 4th field (vec) and the threads of rmsnorm_g4 (gemma4_gpu.cpp
    // g4RowThreads: same sum order = bit-identical rows); lk_f16_rmsnorm reads the first three
    struct {
      NormParams np;
      uint32_t vec;
    } pp{{u32(m), u32(k), static_cast<float>(a.floats[0])}, 0u};
    const NormParams& np = pp.np;
    uint32_t nthreads = normThreads(np.cols);
    if (s.bits == 40 && np.cols % 4 == 0 && np.cols <= 8192 && x.offset % 8 == 0 && gam.offset % 8 == 0 &&
        ws.offset % 8 == 0) {
      pp.vec = 1;
      nthreads = std::min<uint32_t>(1024, std::max<uint32_t>(32, (np.cols / 4 + 31) / 32 * 32));
    }
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
    g.bind(1, static_cast<MTL::Buffer*>(gam.mtlBuffer), gam.offset);
    g.bind(2, static_cast<MTL::Buffer*>(ws.mtlBuffer), ws.offset);
    g.bindParams(3, &pp, sizeof pp);
    g.dispatchThreadgroups(s.rms, np.rows, 1, 1, nthreads, 1, 1);
  }
  if (m == 1) return encodeGemvQ8(g, s, Swiglu, ws, qb, scb, bib, out, nullptr, u32(n), u32(k));
  if (encodeFewRowsQ8(g, s, Swiglu, ws, qb, scb, bib, out, nullptr, m, n, k)) return;
  if (!Swiglu && encodeTensorQ8(g, s, false, ws, qb, scb, bib, out, nullptr, int(m), int(n), int(k)))
    return;
  // Apple10+: the gate-up paired tensor kernel (one kernel, no float [M, 2N] intermediate; f16.q8_swiglu_gu = max rows)
  if (Swiglu && encodeGemvNaxQ4(g, s, true, ws, qb, scb, bib, out, nullptr, int(m), int(n), int(k)))
    return;
  if (Swiglu && encodeStagedQ4(g, s, true, ws, qb, scb, bib, out, nullptr, int(m), int(n), int(k)))
    return;
  const bool guSmall = Swiglu && s.tq8gusmall && m <= s.smallMax && n % 64 == 0 && k % 32 == 0;
  if (guSmall || (Swiglu && s.tq8gu && m <= s.guMax && m <= s.tensorMax && n % 64 == 0 && k % 32 == 0)) {
    const int bm = guSmall ? 16 : 64, gc = guSmall ? s.smallBn : 64;  // output columns per tile
    const int tilesM = (int(m) + bm - 1) / bm, tilesN = int(n) / gc, swz = guSmall || tilesM <= 3 ? 0 : 1;
    OptGemmParams p{int(m), int(n), int(k), int(k), int(k), int(n), int(n), tilesN, tilesM, swz, 0, 0u, 0u, 0u, 0u, 0.f};
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(ws.mtlBuffer), ws.offset);
    g.bind(1, static_cast<MTL::Buffer*>(qb.mtlBuffer), qb.offset);
    g.bind(2, static_cast<MTL::Buffer*>(scb.mtlBuffer), scb.offset);
    g.bind(3, static_cast<MTL::Buffer*>(bib.mtlBuffer), bib.offset);
    g.bind(4, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    g.bind(5, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    g.bindParams(6, &p, sizeof p);
    g.dispatchThreadgroups(guSmall ? s.tq8gusmall : s.tq8gu, u32(tilesN) << swz, u32((tilesM + (1 << swz) - 1) >> swz), 1,
                           guSmall ? 128 : 256, 1, 1);
    g.addWork(4.0 * m * n * k);
    return;
  }
  if (Swiglu && s.gu40[0] && m >= s.guMinQ40 && n % 32 == 0 && k % 32 == 0) {
    const int tilesN = int(n) / 32, tilesM = (int(m) + 63) / 64;
    OptGemmParams p{int(m), int(n), int(k), int(k), int(k), int(n), int(n), tilesN, tilesM, 0, int(k) / 32, 0, 0, 0u, 0, 0.f};
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(ws.mtlBuffer), ws.offset);
    g.bind(1, static_cast<MTL::Buffer*>(qb.mtlBuffer), qb.offset);
    g.bind(2, static_cast<MTL::Buffer*>(scb.mtlBuffer), scb.offset);
    g.bind(3, static_cast<MTL::Buffer*>(bib.mtlBuffer), bib.offset);
    g.bind(4, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    g.bind(5, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    g.bindParams(6, &p, sizeof p);
    g.dispatchThreadgroups(m % 64 == 0 && s.gu40[1] ? s.gu40[1] : s.gu40[0], u32(tilesN), u32(tilesM), 1, 128, 1, 1);
    g.addWork(4.0 * m * n * k);
    return;
  }
  // rows per chunk: the float [rows, 2N] output fits the split-K buffer (36 MB: 320 rows of Llama 8B's 2 x 14336)
  const int64_t chunk = std::min<int64_t>(m, int64_t(kSkBytes / (size_t(nw) * 4)) / 64 * 64);
  if (Swiglu && m <= s.swSplitMax && k % 32 == 0 && n % 4 == 0 && chunk >= 1)
    for (int64_t r0 = 0; r0 < m; r0 += chunk) {
    const int64_t mc = std::min(chunk, m - r0);
    // Apple10+: the tensor-op q8 GEMM (float out) over the 2N rows (iPhone 3B prefill 512: the fused SwiGLU tensor
    // kernel ran at 5.7 TF/s vs 7.7 for the plain one)
    const int tt = nw % 128 == 0 ? 0 : 1;
    MTL::ComputePipelineState* tps = (mc <= s.tensorMax && nw % (tt == 0 ? 128 : 64) == 0) ? s.tq8f32[tt] : nullptr;
    if (tps && mc >= s.sharedMin && nw % 128 == 0 && s.tq8sf32) {  // shared-B tile, float out (128 x 128, 512 threads)
      const int tM = (int(mc) + 127) / 128, tN = int(nw) / 128, sz = tM <= 3 ? 0 : 1;
      OptGemmParams ps{int(mc), int(nw), int(k), int(k), int(k), int(nw), int(nw), tN, tM, sz, 0, 0u, 0u, 0u, 0u, 0.f};
      g.beginDispatch();
      g.bind(0, static_cast<MTL::Buffer*>(ws.mtlBuffer), ws.offset + uint64_t(r0) * k * 2);
      g.bind(1, static_cast<MTL::Buffer*>(qb.mtlBuffer), qb.offset);
      g.bind(2, static_cast<MTL::Buffer*>(scb.mtlBuffer), scb.offset);
      g.bind(3, static_cast<MTL::Buffer*>(bib.mtlBuffer), bib.offset);
      g.bind(4, s.skBuf, 0);
      g.bind(5, s.skBuf, 0);
      g.bindParams(6, &ps, sizeof ps);
      g.dispatchThreadgroups(s.tq8sf32, u32(tN) << sz, u32((tM + (1 << sz) - 1) >> sz), 1, 512, 1, 1);
      g.addWork(2.0 * mc * nw * k);
    } else {
    const bool big = mc >= s.bigMin;
    const int bt = big ? 64 : 32, tbn = tt == 0 ? 128 : 64;
    const int tilesN = tps ? int(nw) / tbn : (int(nw) + bt - 1) / bt, tilesM = tps ? (int(mc) + 63) / 64 : (int(mc) + bt - 1) / bt;
    const int swz = tps && tilesM > 3 ? 1 : 0;
    OptGemmParams p{int(mc), int(nw), int(k), int(k), int(k), int(nw), int(nw), tilesN, tilesM, swz, int(k) / 32, 0, 0,
                    0u, 0, 0.f};
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(ws.mtlBuffer), ws.offset + uint64_t(r0) * k * 2);
    g.bind(1, static_cast<MTL::Buffer*>(qb.mtlBuffer), qb.offset);
    g.bind(2, static_cast<MTL::Buffer*>(scb.mtlBuffer), scb.offset);
    g.bind(3, static_cast<MTL::Buffer*>(bib.mtlBuffer), bib.offset);
    g.bind(4, s.skBuf, 0);
    g.bind(5, s.skBuf, 0);
    g.bindParams(6, &p, sizeof p);
    if (tps)
      g.dispatchThreadgroups(tps, u32(tilesN) << swz, u32((tilesM + (1 << swz) - 1) >> swz), 1, tt == 0 ? 256 : 128, 1, 1);
    else
      g.dispatchThreadgroups(s.f32Al[big ? 1 : 0] && mc % bt == 0 && nw % bt == 0 ? s.f32Al[big ? 1 : 0] : s.f32[big ? 1 : 0],
                             u32(p.tilesN), u32(p.tilesM), 1, 128, 1, 1);
    g.addWork(2.0 * mc * nw * k);
    }
    const uint32_t mn[2] = {u32(mc), u32(n)};
    g.beginDispatch();  // reads the GEMM's output: barrier by default
    g.bind(0, s.skBuf, 0);
    g.bind(1, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset + uint64_t(r0) * n * 2);
    g.bindParams(2, mn, sizeof mn);
    g.dispatch(s.swRows, uint64_t(mc) * n / 4, 1, 1, 256, 1, 1);
    if (r0 + chunk >= m) return;
    g.setNextBarrier(true);  // the next chunk's GEMM overwrites the buffer the rows kernel reads
  }
  if (!Swiglu && m <= s.directMax && k % s.bk == 0 &&
      encodeGemmQ8Sk(g, s, ws, qb, scb, bib, out, nullptr, int(m), int(n), int(k)))
    return;
  if (m <= s.directMax && k % s.bk == 0)
    return (void)encodeGemmQ8(g, s, Swiglu, ws, qb, scb, bib, out, nullptr, int(m), int(n), int(k));
  encodeDequantQ8(g, s, qb, scb, bib, wf, u32(nw), u32(k));
  g.setNextBarrier(true);
  if (Swiglu) return encodeSteelSwiglu(g, s.gemm, ws, wf, out, int(m), int(n), int(k), true);
  encodeSteel(g, s.gemm, ws, 0, wf, true, Epi{}, out, 0, int(m), int(n), int(k));
}

// ---- 12-bit weights (w12: gemm_add_w12_opt / rmsnorm_gemm[_swiglu]_w12_opt; docs/kernels/gemm.md) -------------
// M = 1: lk_f16o_[rms_]gemv_w12 on the planes + correction list; M > 1: lk_f16o_gemm_w12 (steel with a B loader that
// unpacks 12-bit tiles); no f16 copy of the weights.
struct W12Psos {
  MTL::ComputePipelineState* gemv[2] = {};
  MTL::ComputePipelineState* rmsGemv[2] = {};
  MTL::ComputePipelineState* gemm[2][2] = {};  // [big 64x64 / small 32x32][swiglu]
  MTL::ComputePipelineState* rms = nullptr;
  MTL::ComputePipelineState* unpack = nullptr;   // M > directMaxRows: unpack to f16 scratch + the f16 GEMM
  OptGemmPsos f16;
  uint32_t sg = 4, r = 2;     // f16.gemv_nk
  uint32_t rsg = 16, rr = 4;  // f16.gemv_nk_rms
  // the rmsnorm ops' GEMVs after the separate rmsnorm (qkv, gate|up): f16.gemv_w12_rmsop, default = f16.gemv_nk
  MTL::ComputePipelineState* gemvR[2] = {};
  uint32_t qsg = 4, qr = 2;
  bool fusedRms = false;      // f16.rms_gemv_fused (see NkPsos)
  // I3.7 (decode): the residual GEMV leaves the next rmsnorm's sum of squares (*_w12_ss ops; f16.rms_ss, default 0)
  MTL::ComputePipelineState* gemvSs = nullptr;  // producer, shape f16.gemv_nk
  int ssMode = 1;                               // f16.rms_ss: 1 = last-arrival total, 2 = partials (consumer sums)
  MTL::ComputePipelineState* rmsSs[2] = {};     // consumer [swiglu], shape f16.gemv_w12_rmsop
  bool ss = true;
  void* cntMem = nullptr;  // the producer's last-arrival counter (private, zeroed once, reset by the last threadgroup)
  MTL::Buffer* cnt = nullptr;
  int directMaxRows = 32;     // f16.w12_direct_max_rows
  int bigMinRows = 1024;      // f16.w12_big_min_rows: 64x64 tiles from this many rows
  int smallBm = 32;           // f16.w12_tile_small: rows of the small direct tile (32x32 or 64x32)
  TuneRule swSplit;           // f16.swiglu_split: per rows, "split" = gate|up as one plain GEMM + lk_f16o_swiglu_rows
  MTL::ComputePipelineState* swRows = nullptr;
  MTL::ComputePipelineState* gemmF32 = nullptr;  // the small direct tile with float output (split SwiGLU)
  int bk = 32;                // f16.w12_bk: K tile of the direct w12 GEMM (32 / 64; 64 needs K % 64 == 0)
  // Apple10+ (the iPhone): tensor-op GEMMs reading the 12-bit planes directly, [64x128 / 64x64][swiglu]
  // (f16.w12_tensor; replaces unpack + f16 GEMM above directMaxRows rows when N % 128|64 == 0 and K % 32 == 0)
  MTL::ComputePipelineState* tw12[2][2] = {};
  MTL::ComputePipelineState* tw12s[2] = {};  // shared-B-tile variant [swiglu], above tensorMaxRows (f16.w12_tensor_shared)
  MTL::ComputePipelineState* tw12st[2] = {};  // MLX-staged variant [swiglu] (f16.w12_path choice "staged")
  int tensorMaxRows = 112;    // f16.w12_tensor_max_rows: above, unpack + f16 GEMM (each 64-row tile re-unpacks B)
  // M > 1 path per call (f16.w12_path, a tune rule on `rows`, docs/autotuning.md): direct (steel, 12-bit tiles),
  // tensor (Apple10+ nax, 12-bit fragments), shared (Apple10+ nax, shared unpacked B tile), unpack (+ f16 GEMM).
  // Default built from the older settings: rows<=direct_max:direct; rows<=tensor_max:tensor (Apple10+); *:unpack.
  TuneRule path;
};

Status prepareW12(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new W12Psos();
  // a K-split value ("ks...", the f16 [N, K] kernels) leaves the w12 GEMV shapes at their defaults
  uint32_t sg = s->sg, r = s->r, rsg = s->rsg, rr = s->rr;
  bool ks = false, rks = false;
  Status st = parseGemvShape(pc, "f16.gemv_nk", sg, r, &ks);
  if (st.isOk()) st = parseGemvShape(pc, "f16.gemv_nk_rms", rsg, rr, &rks);
  if (!ks) s->sg = sg, s->r = r;
  if (!rks) s->rsg = rsg, s->rr = rr;
  s->bk = kernelSetting(pc, "f16.w12_bk", "32") == "64" ? 64 : 32;
  s->fusedRms = kernelSetting(pc, "f16.rms_gemv_fused", "0") == "1";  // "2" (one-pass K-split) is f16 [N, K] only
  if (s->sg == 2) s->sg = 4;  // w12 shapes: 4x2, 8x2, 4x4, 8x4, 16x2, 16x4 (2x4 maps to 4x4)
  s->qsg = s->sg;
  s->qr = s->r;
  if (st.isOk()) st = parseGemvShape(pc, "f16.gemv_w12_rmsop", s->qsg, s->qr);
  if (s->qsg == 2) s->qsg = 4;
  for (int sw = 0; sw < 2 && st.isOk(); ++sw) {
    const std::string q = "lk_f16o_gemv_w12_" + std::to_string(s->qsg) + "x" + std::to_string(s->qr) + (sw ? "_swiglu" : "");
    if (!(s->gemvR[sw] = pc.gpu->pipeline(q))) st = Status::error("missing " + q + " (f16.gemv_w12_rmsop)");
  }
  if (s->rsg == 2) s->rsg = 4;
  for (int sw = 0; sw < 2 && st.isOk(); ++sw) {
    const std::string a = "lk_f16o_gemv_w12_" + std::to_string(s->sg) + "x" + std::to_string(s->r) + (sw ? "_swiglu" : ""),
                      b = "lk_f16o_rms_gemv_w12_" + std::to_string(s->rsg) + "x" + std::to_string(s->rr) + (sw ? "_swiglu" : "");
    if (!(s->gemv[sw] = pc.gpu->pipeline(a)) || !(s->rmsGemv[sw] = pc.gpu->pipeline(b))) st = Status::error("missing " + a);
    s->smallBm = kernelSetting(pc, "f16.w12_tile_small", "32x32") == "64x32" ? 64 : 32;
    for (int t = 0; t < 2 && st.isOk(); ++t) {
      const std::string bk = std::to_string(s->bk);
      const std::string g = std::string("lk_f16o_gemm_w12_") + (t ? (s->smallBm == 64 ? "64x32x" : "32x32x") : "64x64x") + bk + "_2x2" + (sw ? "_swiglu" : "") +
                            (kernelSetting(pc, "f16.w12_corr_after", "0") == "1" ? "_ca" : "");
      if (!(s->gemm[t][sw] = pc.gpu->pipeline(g))) st = Status::error("missing " + g);
    }
  }
  if (st.isOk() && !(s->rms = pc.gpu->pipeline("lk_f16_rmsnorm"))) st = Status::error("missing lk_f16_rmsnorm");
  // off by default (2026-11-11: no gain resolvable on the Mac; see docs/kernels/gemm.md "rmsnorm sums of squares")
  {
    auto r = parseTuneRule(kernelSetting(pc, "f16.swiglu_split", "fused"));
    if (!r) st = Status::error("f16.swiglu_split: " + r.status().message());
    else s->swSplit = std::move(*r);
    s->swRows = pc.gpu->pipeline("lk_f16o_swiglu_rows");
  }
  s->ss = kernelSetting(pc, "f16.rms_ss", "0") != "0";
  s->ssMode = kernelSetting(pc, "f16.rms_ss", "0") == "2" ? 2 : 1;
  if (st.isOk()) {
    const std::string pr = std::string(s->ssMode == 2 ? "lk_f16o_gemv_w12_ssp_" : "lk_f16o_gemv_w12_ss_") + std::to_string(s->sg) + "x" + std::to_string(s->r),
                      co = "lk_f16o_rmsss_gemv_w12_" + std::to_string(s->qsg) + "x" + std::to_string(s->qr);
    if (!(s->gemvSs = pc.gpu->pipeline(pr)) || !(s->rmsSs[0] = pc.gpu->pipeline(co)) ||
        !(s->rmsSs[1] = pc.gpu->pipeline(co + "_swiglu")))
      st = Status::error("missing " + pr + " / " + co);
  }
  if (st.isOk()) {  // split SwiGLU on the unpack path: the split-K kernel with one split = a float-output steel GEMM
    if (!s->f16.sk) s->f16.sk = pc.gpu->pipeline("lk_f16o_gemm_sk_nt_32x32x32_2x2");
    if (!s->f16.skBuf) s->f16.skBuf = sharedSkBuffer(pc);
  }
  if (st.isOk() && kernelSetting(pc, "f16.w12_corr_after", "0") == "1")
    s->gemmF32 = pc.gpu->pipeline(std::string("lk_f16o_gemm_w12_") + (s->smallBm == 64 ? "64x32x" : "32x32x") +
                                  std::to_string(s->bk) + "_2x2_ca_f32");
  if (st.isOk() && !(s->unpack = pc.gpu->pipeline("lk_f16o_w12_unpack"))) st = Status::error("missing lk_f16o_w12_unpack");
  if (st.isOk()) st = loadGemmPsos(pc, s->f16);
  s->directMaxRows = int(std::strtol(kernelSetting(pc, "f16.w12_direct_max_rows", "32").c_str(), nullptr, 10));
  s->tensorMaxRows = int(std::strtol(kernelSetting(pc, "f16.w12_tensor_max_rows", "112").c_str(), nullptr, 10));
  if (st.isOk() && kernelSetting(pc, "f16.w12_tensor", "1") != "0" && pc.gpu->device()->supportsFamily(MTL::GPUFamilyApple10)) {
    const char* names[2][2] = {{"lk_f16t_gemm_w12_nax_64x128", "lk_f16t_gemm_swiglu_w12_nax_64x128"},
                               {"lk_f16t_gemm_w12_nax_64x64", "lk_f16t_gemm_swiglu_w12_nax_64x64"}};
    for (int t = 0; t < 2; ++t)
      for (int sw = 0; sw < 2; ++sw) s->tw12[t][sw] = pc.gpu->pipeline(names[t][sw]);
    s->tw12s[0] = pc.gpu->pipeline("lk_f16t_gemm_w12s_nax");
    s->tw12s[1] = pc.gpu->pipeline("lk_f16t_gemm_swiglu_w12s_nax");
    s->tw12st[0] = pc.gpu->pipeline("lk_f16t_gemm_w12st_nax");
    s->tw12st[1] = pc.gpu->pipeline("lk_f16t_gemm_swiglu_w12st_nax");
  }
  if (st.isOk()) {
    std::string def = "rows<=" + std::to_string(s->directMaxRows) + ":direct;";
    if (s->tw12[0][0] && s->tensorMaxRows > s->directMaxRows)
      def += "rows<=" + std::to_string(s->tensorMaxRows) + ":tensor;";
    def += kernelSetting(pc, "f16.w12_tensor_shared", "0") == "1" && s->tw12s[0] ? "*:shared" : "*:unpack";
    auto rule = parseTuneRule(kernelSetting(pc, "f16.w12_path", def));
    if (!rule) st = Status::error("f16.w12_path: " + rule.status().message());
    else s->path = std::move(*rule);
  }
  s->bigMinRows = int(std::strtol(kernelSetting(pc, "f16.w12_big_min_rows", "1024").c_str(), nullptr, 10));
  if (!st.isOk()) {
    delete s;
    return st;
  }
  *state = s;
  return Status::ok();
}
void destroyW12(void* p) {
  auto* s = static_cast<W12Psos*>(p);
  if (s->cnt) {
    if (GpuContext* g = GpuContext::existing()) {
      g->commitAndWait();  // may be referenced by a pending segment
      g->releaseBuffer(s->cnt);
    }
  }
  free(s->cntMem);
  delete s;
}
// The producer op (gemm_add_w12_ss): the shared state + its private counter.
Status prepareW12Ss(PrepareCtx& pc, const Op& op, void** state) {
  LK_RETURN_IF_ERROR(prepareW12(pc, op, state));
  auto* s = static_cast<W12Psos*>(*state);
  constexpr size_t bytes = 16384;
  if (posix_memalign(&s->cntMem, 16384, bytes) == 0) {
    std::memset(s->cntMem, 0, bytes);
    s->cnt = pc.gpu->wrapNoCopy(s->cntMem, bytes);
  }
  if (!s->cnt) {
    destroyW12(s);
    *state = nullptr;
    return Status::error("gemm_add_w12_ss: counter alloc failed");
  }
  return Status::ok();
}

struct W12Bufs {
  const BufRef *hi, *lo, *rowptr, *cols, *delta;
};

// w12 (planes only), M > 1: up to f16.w12_direct_max_rows rows the GEMM reads the 12-bit tiles directly; above, the
// weights are unpacked once into the op's f16 scratch and the f16 GEMM runs. gate|up [12288 x 2048], 2026-11-09 (ms):
// M = 64: f16 0.77, unpack 0.81, direct 0.82; M = 149: 1.15 / 1.38 / 1.75; M = 401: 2.60 / 2.82 / 4.07 (64x64: 3.82).

void encodeW12Unpack(GpuContext& g, const W12Psos& s, const W12Bufs& w, const BufRef& wf, uint32_t nw, uint32_t k) {
  const uint32_t nk[2] = {nw, k};
  g.beginDispatch();
  uint32_t i = 0;
  for (const BufRef* b : {w.hi, w.lo, w.rowptr, w.cols, w.delta}) g.bind(i++, static_cast<MTL::Buffer*>(b->mtlBuffer), b->offset);
  g.bind(5, static_cast<MTL::Buffer*>(wf.mtlBuffer), wf.offset);
  g.bindParams(6, nk, sizeof nk);
  g.dispatch(s.unpack, uint64_t(nw) * k / 8, 1, 1, 256, 1, 1);
}

void encodeGemvW12(GpuContext& g, const W12Psos& s, bool rms, bool swiglu, const BufRef& x, const BufRef* gam,
                   const W12Bufs& w, const BufRef& out, const BufRef* res, uint32_t n, uint32_t k, float eps,
                   bool rmsOp = false) {
  GemvNkParams p{k, n, res ? 1u : 0u, eps, 1u};
  const uint32_t sg = rms ? s.rsg : rmsOp ? s.qsg : s.sg, perTg = sg * (rms ? s.rr : rmsOp ? s.qr : s.r);
  uint32_t i = 0;
  g.beginDispatch();
  g.bind(i++, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
  if (rms) g.bind(i++, static_cast<MTL::Buffer*>(gam->mtlBuffer), gam->offset);
  for (const BufRef* b : {w.hi, w.lo, w.rowptr, w.cols, w.delta}) g.bind(i++, static_cast<MTL::Buffer*>(b->mtlBuffer), b->offset);
  g.bind(i++, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
  if (!rms) {
    const BufRef& rr = res ? *res : out;
    g.bind(i++, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
  }
  g.bindParams(8, &p, sizeof p);
  g.dispatchThreadgroups((rms ? s.rmsGemv : rmsOp ? s.gemvR : s.gemv)[swiglu ? 1 : 0], (n + perTg - 1) / perTg, 1, 1,
                         sg * 32, 1, 1);
}

// out [m, n] = (x [m, k] @ W^T) (+ res) or SwiGLU, W the w12 planes ([n, k] or [2n, k]); M > 1.
void encodeGemmW12(GpuContext& g, const W12Psos& s, bool swiglu, const BufRef& x, const W12Bufs& w, const BufRef& out,
                   const BufRef* res, int m, int n, int k) {
  const bool big = m >= s.bigMinRows && uint64_t((m + 63) / 64) * uint64_t((n + 63) / 64) >= kOptMinTiles64;
  const int bn = big ? 64 : 32, bm = big ? 64 : s.smallBm;
  OptGemmParams p{m, n, k, k, k, n, n, (n + bn - 1) / bn, (m + bm - 1) / bm, 0, k / s.bk, 0, 0, res ? 1u : 0u, 0, 0.f};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
  uint32_t i = 1;
  for (const BufRef* b : {w.hi, w.lo, w.rowptr, w.cols, w.delta}) g.bind(i++, static_cast<MTL::Buffer*>(b->mtlBuffer), b->offset);
  g.bind(6, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
  const BufRef& rr = res ? *res : out;
  g.bind(7, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
  g.bindParams(8, &p, sizeof p);
  g.dispatchThreadgroups(s.gemm[big ? 0 : 1][swiglu ? 1 : 0], u32(p.tilesN), u32(p.tilesM), 1, 128, 1, 1);
  g.addWork((swiglu ? 4.0 : 2.0) * m * n * k);
}

// The 12-bit tensor-op GEMM (Apple10+): false when it doesn't apply (no pipeline, N not a multiple of the tile, K % 32).
bool encodeTensorW12(GpuContext& g, const W12Psos& s, bool swiglu, const BufRef& x, const W12Bufs& w, const BufRef& out,
                     const BufRef* res, int m, int n, int k, bool shared, bool staged = false) {
  if (!s.tw12[0][0] || k % 32 != 0) return false;
  if (staged) {  // MLX's staged structure (64 rows x 64 columns, 128 threads, prefetch + double buffer)
    MTL::ComputePipelineState* ps = s.tw12st[swiglu ? 1 : 0];
    const int bn = swiglu ? 32 : 64;
    if (!ps || n % bn != 0 || k % 64 != 0) return false;
    const int tilesM = (m + 63) / 64, tilesN = n / bn, swz = tilesM <= 3 ? 0 : 1;
    OptGemmParams p{m, n, k, k, k, n, n, tilesN, tilesM, swz, 0, 0u, 0u, res ? 1u : 0u, 0u, 0.f};
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
    uint32_t i = 1;
    for (const BufRef* b : {w.hi, w.lo, w.rowptr, w.cols, w.delta}) g.bind(i++, static_cast<MTL::Buffer*>(b->mtlBuffer), b->offset);
    g.bind(6, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    const BufRef& rr = res ? *res : out;
    g.bind(7, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
    g.bindParams(8, &p, sizeof p);
    g.dispatchThreadgroups(ps, u32(tilesN) << swz, u32((tilesM + (1 << swz) - 1) >> swz), 1, 128, 1, 1);
    g.addWork((swiglu ? 4.0 : 2.0) * m * n * k);
    return true;
  }
  if (shared) {  // the shared-B-tile kernel (128x128 threadgroups, 512 threads)
    MTL::ComputePipelineState* ps = s.tw12s[swiglu ? 1 : 0];
    if (!ps || n % 128 != 0) return false;
    const int tilesM = (m + 127) / 128, tilesN = n / 128, swz = tilesM <= 3 ? 0 : 1;
    OptGemmParams p{m, n, k, k, k, n, n, tilesN, tilesM, swz, 0, 0u, 0u, res ? 1u : 0u, 0u, 0.f};
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
    uint32_t i = 1;
    for (const BufRef* b : {w.hi, w.lo, w.rowptr, w.cols, w.delta}) g.bind(i++, static_cast<MTL::Buffer*>(b->mtlBuffer), b->offset);
    g.bind(6, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    const BufRef& rr = res ? *res : out;
    g.bind(7, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
    g.bindParams(8, &p, sizeof p);
    g.dispatchThreadgroups(ps, u32(tilesN) << swz, u32((tilesM + (1 << swz) - 1) >> swz), 1, 512, 1, 1);
    g.addWork((swiglu ? 4.0 : 2.0) * m * n * k);
    return true;
  }
  const uint64_t tiles128 = uint64_t((m + 63) / 64) * uint64_t((n + 127) / 128);
  const int t = (tiles128 >= kTensorMinTiles && n % 128 == 0) ? 0 : 1;
  const int bn = t == 0 ? 128 : 64;
  if (n % bn != 0 || !s.tw12[t][swiglu ? 1 : 0]) return false;
  const int tilesM = (m + 63) / 64, tilesN = n / bn, swz = tilesM <= 3 ? 0 : 1;
  OptGemmParams p{m, n, k, k, k, n, n, tilesN, tilesM, swz, 0, 0u, 0u, res ? 1u : 0u, 0u, 0.f};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
  uint32_t i = 1;
  for (const BufRef* b : {w.hi, w.lo, w.rowptr, w.cols, w.delta}) g.bind(i++, static_cast<MTL::Buffer*>(b->mtlBuffer), b->offset);
  g.bind(6, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
  const BufRef& rr = res ? *res : out;
  g.bind(7, static_cast<MTL::Buffer*>(rr.mtlBuffer), rr.offset);
  g.bindParams(8, &p, sizeof p);
  const uint32_t gx = u32(tilesN) << swz, gy = u32((tilesM + (1 << swz) - 1) >> swz);
  g.dispatchThreadgroups(s.tw12[t][swiglu ? 1 : 0], gx, gy, 1, t == 0 ? 256 : 128, 1, 1);
  g.addWork((swiglu ? 4.0 : 2.0) * m * n * k);
  return true;
}

// The M > 1 path the rule picks for `m` rows; a choice that doesn't apply to the shape (pipeline missing, N / K not a
// multiple of its tile) falls back to unpack. Returns true when done, false = the caller unpacks.
bool encodeW12Path(GpuContext& g, const W12Psos& s, bool swiglu, const BufRef& x, const W12Bufs& w, const BufRef& out,
                   const BufRef* res, int m, int n, int k) {
  const std::string& c = s.path.pick(m);
  if (c == "direct") {
    if (k % s.bk != 0) return false;
    encodeGemmW12(g, s, swiglu, x, w, out, res, m, n, k);
    return true;
  }
  if (c == "tensor") return encodeTensorW12(g, s, swiglu, x, w, out, res, m, n, k, false);
  if (c == "shared") return encodeTensorW12(g, s, swiglu, x, w, out, res, m, n, k, true);
  if (c == "staged") return encodeTensorW12(g, s, swiglu, x, w, out, res, m, n, k, false, true);
  return false;  // "unpack" (or unknown)
}

// gemm_add_w12_opt: ptrs x, hi, lo, rowptr, cols, delta, res, out, wf (scratch f16[N, K]). ints x(M, K), hi(N, K),
// lo(N, K/2), rowptr(N + 1), cols(E), delta(E), res(M, N), out(M, N), wf(N, K).
// gemm_add_w12f_opt (HasW): ptrs x, w (f16 [N, K]), hi, lo, rowptr, cols, delta, res, out: M > 1 runs the f16 GEMM on w.
template <bool HasW>
void runGemmAddW12(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const auto& s = *static_cast<const W12Psos*>(a.state);
  constexpr uint32_t o = HasW ? 1 : 0;  // operand shift after x
  const int64_t m = a.ints[0], k = a.ints[1], n = a.ints[2];
  if (m == 0 || n == 0) return;
  const W12Bufs w{&a.bufs[1 + o], &a.bufs[2 + o], &a.bufs[3 + o], &a.bufs[4 + o], &a.bufs[5 + o]};
  const BufRef &res = a.bufs[6 + o], &out = a.bufs[7 + o];
  if (m == 1) return encodeGemvW12(g, s, false, false, a.bufs[0], nullptr, w, out, &res, u32(n), u32(k), 0.f);
  Epi e;
  e.res = &res;
  if (HasW) return encodeSteel(g, s.f16, a.bufs[0], 0, a.bufs[1], true, e, out, 0, int(m), int(n), int(k));
  if (encodeW12Path(g, s, false, a.bufs[0], w, out, &res, int(m), int(n), int(k))) return;
  encodeW12Unpack(g, s, w, a.bufs[8], u32(n), u32(k));
  g.setNextBarrier(true);  // the GEMM reads the unpacked scratch
  encodeSteel(g, s.f16, a.bufs[0], 0, a.bufs[8], true, e, out, 0, int(m), int(n), int(k));
}

// rmsnorm_gemm[_swiglu]_w12_opt: ptrs x, g, hi, lo, rowptr, cols, delta, out, ws, wf. ints x(M, K), g(K), hi(Nw, K),
// lo(Nw, K/2), rowptr(Nw + 1), cols(E), delta(E), out(M, N), ws(M, K), wf(Nw, K); floats eps. ws, wf: scratch.
// *_w12f_opt (HasW): ptrs x, g, w (f16 [Nw, K]), hi, lo, rowptr, cols, delta, out, ws (no wf): M > 1 on w.
template <bool Swiglu, bool HasW>
void runRmsGemmW12(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const auto& s = *static_cast<const W12Psos*>(a.state);
  constexpr uint32_t o = HasW ? 1 : 0;
  const int64_t m = a.ints[0], k = a.ints[1], nw = a.ints[3 + (HasW ? 2 : 0)], n = Swiglu ? nw / 2 : nw;
  if (m == 0 || n == 0) return;
  const float eps = static_cast<float>(a.floats[0]);
  const W12Bufs w{&a.bufs[2 + o], &a.bufs[3 + o], &a.bufs[4 + o], &a.bufs[5 + o], &a.bufs[6 + o]};
  const BufRef &x = a.bufs[0], &gam = a.bufs[1], &out = a.bufs[7 + o], &ws = a.bufs[8 + o];
  if (m == 1 && k <= kRmsGemvMaxK && s.fusedRms)
    return encodeGemvW12(g, s, true, Swiglu, x, &gam, w, out, nullptr, u32(n), u32(k), eps);
  NormParams np{u32(m), u32(k), eps};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(x.mtlBuffer), x.offset);
  g.bind(1, static_cast<MTL::Buffer*>(gam.mtlBuffer), gam.offset);
  g.bind(2, static_cast<MTL::Buffer*>(ws.mtlBuffer), ws.offset);
  g.bindParams(3, &np, sizeof np);
  g.dispatchThreadgroups(s.rms, np.rows, 1, 1, normThreads(np.cols), 1, 1);
  if (m == 1) return encodeGemvW12(g, s, false, Swiglu, ws, nullptr, w, out, nullptr, u32(n), u32(k), 0.f, true);
  const BufRef* wf = HasW ? &a.bufs[2] : nullptr;
  if (Swiglu && !HasW && s.swRows && s.gemmF32 && s.swSplit.pick(m) == "split" && s.path.pick(m) == "direct" &&
      k % s.bk == 0 && n % 4 == 0 && uint64_t(m) * 2 <= uint64_t(k) && m < s.bigMinRows) {
    // gate|up as one plain direct GEMM (float output) over the 2N rows into the (otherwise unused) unpack scratch,
    // then SwiGLU with one rounding (the fused kernel's numerics)
    const BufRef& tmp = a.bufs[9];
    const int bn = 32, bm = s.smallBm;
    OptGemmParams p{int(m), int(nw), int(k), int(k), int(k), int(nw), int(nw), (int(nw) + bn - 1) / bn,
                    (int(m) + bm - 1) / bm, 0, int(k) / s.bk, 0, 0, 0u, 0, 0.f};
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(ws.mtlBuffer), ws.offset);
    uint32_t bi = 1;
    for (const BufRef* b : {w.hi, w.lo, w.rowptr, w.cols, w.delta}) g.bind(bi++, static_cast<MTL::Buffer*>(b->mtlBuffer), b->offset);
    g.bind(6, static_cast<MTL::Buffer*>(tmp.mtlBuffer), tmp.offset);
    g.bind(7, static_cast<MTL::Buffer*>(tmp.mtlBuffer), tmp.offset);
    g.bindParams(8, &p, sizeof p);
    g.dispatchThreadgroups(s.gemmF32, u32(p.tilesN), u32(p.tilesM), 1, 128, 1, 1);
    g.addWork(2.0 * m * nw * k);
    const uint32_t mn[2] = {u32(m), u32(n)};
    g.beginDispatch();  // reads the GEMM's output: barrier by default
    g.bind(0, static_cast<MTL::Buffer*>(tmp.mtlBuffer), tmp.offset);
    g.bind(1, static_cast<MTL::Buffer*>(out.mtlBuffer), out.offset);
    g.bindParams(2, mn, sizeof mn);
    g.dispatch(s.swRows, uint64_t(m) * n / 4, 1, 1, 256, 1, 1);
    return;
  }
  if (!HasW) {
    if (encodeW12Path(g, s, Swiglu, ws, w, out, nullptr, int(m), int(n), int(k))) return;
    wf = &a.bufs[9];
    encodeW12Unpack(g, s, w, *wf, u32(nw), u32(k));
    g.setNextBarrier(true);
  }
  // split SwiGLU above the direct range: one plain steel GEMM over the 2N rows (float, in the shared buffer) + SwiGLU
  if (Swiglu && s.swSplit.pick(m) == "split" && encodeSplitSwigluNt(g, s.f16.sk, s.f16.skBuf, s.swRows, ws, *wf, out, m, n, k, s.f16.shiftM))
    return;
  if (Swiglu) return encodeSteelSwiglu(g, s.f16, ws, *wf, out, int(m), int(n), int(k), true);
  encodeSteel(g, s.f16, ws, 0, *wf, true, Epi{}, out, 0, int(m), int(n), int(k));
}

// KernelArgs without one operand (buffer `bi`, its `ni` ints starting at `ii`): the *_ss ops reuse the plain ops' code.
struct DroppedArgs {
  void* ptrs[16];
  BufRef bufs[16];
  int64_t ints[32];
  KernelArgs a;
  DroppedArgs(const KernelArgs& src, uint32_t bi, uint32_t ii, uint32_t ni) : a(src) {
    for (uint32_t i = 0, j = 0; i < src.numPtrs; ++i)
      if (i != bi) {
        ptrs[j] = src.ptrs[i];
        bufs[j++] = src.bufs[i];
      }
    for (uint32_t i = 0, j = 0; i < src.numInts; ++i)
      if (i < ii || i >= ii + ni) ints[j++] = src.ints[i];
    a.ptrs = ptrs;
    a.bufs = bufs;
    a.ints = ints;
    a.numPtrs = src.numPtrs - 1;
    a.numInts = src.numInts - ni;
  }
};

// gemm_add_w12_ss_opt: gemm_add_w12_opt + ss f32[N + 1] (result, before the scratch): M = 1 also leaves the sum of
// squares of the f16 output in ss[0] (I3.7). ptrs x, hi, lo, rowptr, cols, delta, res, out, ss, wf.
void runGemmAddW12Ss(ExecCtx& ctx, const KernelArgs& a) {
  if (a.numPtrs > 16 || a.numInts > 32) {  // DroppedArgs' fixed arrays
    ctx.error = "gemm_add_w12_ss_opt_f16_gpu: unexpected operand count";
    return;
  }
  const auto& s = *static_cast<const W12Psos*>(a.state);
  const int64_t m = a.ints[0], k = a.ints[1], n = a.ints[2];
  if (m != 1 || !s.ss || n == 0) {
    DroppedArgs d(a, 8, 13, 1);
    return runGemmAddW12<false>(ctx, d.a);
  }
  GpuContext& g = *ctx.gpu;
  GemvNkParams p{u32(k), u32(n), 1u, 0.f, 1u};
  const uint32_t perTg = s.sg * s.r;
  g.beginDispatch();
  for (uint32_t i = 0; i < 6; ++i) g.bind(i, static_cast<MTL::Buffer*>(a.bufs[i].mtlBuffer), a.bufs[i].offset);
  g.bind(6, static_cast<MTL::Buffer*>(a.bufs[7].mtlBuffer), a.bufs[7].offset);  // out
  g.bind(7, static_cast<MTL::Buffer*>(a.bufs[6].mtlBuffer), a.bufs[6].offset);  // res
  g.bindParams(8, &p, sizeof p);
  g.bind(9, static_cast<MTL::Buffer*>(a.bufs[8].mtlBuffer), a.bufs[8].offset);  // ss
  g.bind(10, s.cnt, 0);
  g.dispatchThreadgroups(s.gemvSs, (u32(n) + perTg - 1) / perTg, 1, 1, s.sg * 32, 1, 1);
}

// rmsnorm_gemm[_swiglu]_w12_ss_opt: rmsnorm_gemm[_swiglu]_w12_opt with ss f32[K + 1] after x (the producer's): M = 1
// runs one GEMV scaled by rsqrt(ss[0] / K + eps), g * x in its dot loop (no rmsnorm dispatch). ptrs x, ss, g, hi, lo,
// rowptr, cols, delta, out, ws, wf.
template <bool Swiglu>
void runRmsGemmW12Ss(ExecCtx& ctx, const KernelArgs& a) {
  if (a.numPtrs > 16 || a.numInts > 32) {  // DroppedArgs' fixed arrays
    ctx.error = "rmsnorm_gemm_w12_ss_opt_f16_gpu: unexpected operand count";
    return;
  }
  const auto& s = *static_cast<const W12Psos*>(a.state);
  const int64_t m = a.ints[0], k = a.ints[1], nw = a.ints[4], n = Swiglu ? nw / 2 : nw;
  if (m != 1 || !s.ss || n == 0) {
    DroppedArgs d(a, 1, 2, 1);
    return runRmsGemmW12<Swiglu, false>(ctx, d.a);
  }
  GpuContext& g = *ctx.gpu;
  // mode 2: has_res carries the producer's partial count (same f16.gemv_nk shape on both ops: K = its N)
  const uint32_t nparts = s.ssMode == 2 ? (u32(k) + s.sg * s.r - 1) / (s.sg * s.r) : 0u;
  GemvNkParams p{u32(k), u32(n), nparts, static_cast<float>(a.floats[0]), 1u};
  const uint32_t perTg = s.qsg * s.qr;
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(a.bufs[0].mtlBuffer), a.bufs[0].offset);  // x
  for (uint32_t i = 2; i < 9; ++i)  // g, hi, lo, rowptr, cols, delta, out -> 1..7
    g.bind(i - 1, static_cast<MTL::Buffer*>(a.bufs[i].mtlBuffer), a.bufs[i].offset);
  g.bindParams(8, &p, sizeof p);
  g.bind(9, static_cast<MTL::Buffer*>(a.bufs[1].mtlBuffer), a.bufs[1].offset);  // ss
  g.dispatchThreadgroups(s.rmsSs[Swiglu ? 1 : 0], (u32(n) + perTg - 1) / perTg, 1, 1, s.qsg * 32, 1, 1);
}

// w12_unpack_opt: ptrs x, hi, lo, rowptr, cols, delta, out. ints x(M, K), hi(N, K), lo(N, K/2), rowptr(N + 1),
// cols(E), delta(E), out(N, K). The f16 [N, K] weights for a w12f op's prefill GEMM, unpacked ahead of time so the
// unpack (memory-bound) overlaps the previous compute-bound GEMMs; M = 1 (decode): nothing (the w12f op then reads
// the planes, never out).
void runW12Unpack(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const auto& s = *static_cast<const W12Psos*>(a.state);
  const int64_t m = a.ints[0], n = a.ints[2], k = a.ints[3];
  if (m <= 1 || n == 0) return;
  const W12Bufs w{&a.bufs[1], &a.bufs[2], &a.bufs[3], &a.bufs[4], &a.bufs[5]};
  encodeW12Unpack(g, s, w, a.bufs[6], u32(n), u32(k));
}

// The tied embedding / LM head table as w12 planes (Qwen3-ASR: [151936, 2048], 23 % of a decode step's bytes in f16).
struct W12HeadPsos {
  MTL::ComputePipelineState* head = nullptr;
  MTL::ComputePipelineState* embed = nullptr;
  uint32_t sg = 8, r = 4;  // f16.lm_head_w12
};

Status prepareW12Head(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new W12HeadPsos();
  Status st = parseGemvShape(pc, "f16.lm_head_w12", s->sg, s->r);
  const std::string h = "lk_f16o_lm_head_w12_" + std::to_string(s->sg) + "x" + std::to_string(s->r);
  if (st.isOk() && !(s->head = pc.gpu->pipeline(h))) st = Status::error("missing " + h + " (f16.lm_head_w12: 4x2, 8x2, 4x4, 8x4)");
  if (st.isOk() && !(s->embed = pc.gpu->pipeline("lk_f16o_embed_w12"))) st = Status::error("missing lk_f16o_embed_w12");
  if (!st.isOk()) {
    delete s;
    return st;
  }
  *state = s;
  return Status::ok();
}
void destroyW12Head(void* s) { delete static_cast<W12HeadPsos*>(s); }

// lm_head_last_w12_opt: ptrs x, hi, lo, rowptr, cols, delta, out. ints x(T, D), hi(V, D), lo(V, D/2), rowptr(V + 1),
// cols(E), delta(E), out(1, V).
void runLmHeadW12(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const auto& s = *static_cast<const W12HeadPsos*>(a.state);
  const int64_t t = a.ints[0], d = a.ints[1], v = a.ints[2];
  if (t == 0 || v == 0) return;
  GemvNkParams p{u32(d), u32(v), 0u, 0.f, 1u};
  g.beginDispatch();
  g.bind(0, static_cast<MTL::Buffer*>(a.bufs[0].mtlBuffer), a.bufs[0].offset + uint64_t(t - 1) * uint64_t(d) * 2);
  for (uint32_t i = 1; i < 7; ++i) g.bind(i, static_cast<MTL::Buffer*>(a.bufs[i].mtlBuffer), a.bufs[i].offset);
  g.bindParams(8, &p, sizeof p);
  const uint32_t perTg = s.sg * s.r;
  g.dispatchThreadgroups(s.head, (u32(v) + perTg - 1) / perTg, 1, 1, s.sg * 32, 1, 1);
}

// embedding_w12_opt: ptrs ids, hi, lo, rowptr, cols, delta, out. ints ids(T), hi(V, D), lo(V, D/2), rowptr(V + 1),
// cols(E), delta(E), out(T, D).
void runEmbeddingW12(ExecCtx& ctx, const KernelArgs& a) {
  const auto& s = *static_cast<const W12HeadPsos*>(a.state);
  const int64_t t = a.ints[0], v = a.ints[1], d = a.ints[2];
  for (int64_t i = 0; i < t; ++i) {
    const int64_t id = readI64(a, 0, i);
    if (id < 0 || id >= v) {
      ctx.error = "embedding_w12_opt_f16_gpu: id out of range";
      return;
    }
  }
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t tkv[4] = {u32(t), u32(d), u32(v), 0};
  g.beginDispatch();
  for (uint32_t i = 0; i < 7; ++i) g.bind(i, static_cast<MTL::Buffer*>(a.bufs[i].mtlBuffer), a.bufs[i].offset);
  g.bindParams(7, tkv, sizeof tkv);
  g.dispatch(s.embed, uint64_t(t) * uint64_t(d) / 8, 1, 1, 256, 1, 1);
}

// lm_head_last_opt: ptrs x, table, out. ints x(T, D), table(V, D), out(1, V)
// f16.lm_head_ks = <NSG>x<NR>: lk_f16o_lm_head_ks (K split across NSG simdgroups, NR rows per threadgroup; I4.48) when
// D % 16 == 0 and the rows are 8-byte aligned; else lk_f16o_lm_head (4 rows per simdgroup over all of D).
constexpr char kOptLmHeadName[] = "lk_f16o_lm_head";
struct LmHeadState {
  MTL::ComputePipelineState* pso = nullptr;
  MTL::ComputePipelineState* ks = nullptr;
  uint32_t nsg = 8, nr = 1;
};
Status prepareOptLmHead(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new LmHeadState();
  s->pso = pc.gpu->pipeline(kOptLmHeadName);
  if (!s->pso) {
    delete s;
    return Status::error("missing GPU kernel function lk_f16o_lm_head");
  }
  if (std::string v = kernelSetting(pc, "f16.lm_head_ks"); !v.empty() && v != "0") {
    const std::string v8 = v.size() > 2 && v.compare(v.size() - 2, 2, "v8") == 0 ? "_v8" : "";  // "<NSG>x<NR>v8"
    if (std::sscanf(v.c_str(), "%ux%u", &s->nsg, &s->nr) != 2 ||
        !(s->ks = pc.gpu->pipeline("lk_f16o_lm_head_ks_" + std::to_string(s->nsg) + "x" + std::to_string(s->nr) + v8))) {
      delete s;
      return Status::error("f16.lm_head_ks: expected one of 8x1, 4x1, 4x2, 8x2, 4x4, 4x4v8, 4x2v8, 8x2v8, 4x8v8, 2x8v8, got " + v);
    }
  }
  *state = s;
  return Status::ok();
}
void destroyOptLmHead(void* s) { delete static_cast<LmHeadState*>(s); }

// rmsnorm_lm_head_last_opt (2026-12-10 S10): the prefill head with the final RMSNorm folded in (lk_f16o_lm_head_ks_rmsf,
// D = 2048, f16.lm_head_ks shape with a folded twin). ptrs x, g, table, out; ints x(T, D), g(D), table(V, D), out(1, V);
// floats eps.
struct RmsLmHeadState {
  MTL::ComputePipelineState* pso = nullptr;
  uint32_t nsg = 0, nr = 0;
};
Status prepareRmsLmHead(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new RmsLmHeadState();
  std::string v = kernelSetting(pc, "f16.lm_head_ks", "4x2");
  const std::string v8 = v.size() > 2 && v.compare(v.size() - 2, 2, "v8") == 0 ? "_v8" : "";
  if (std::sscanf(v.c_str(), "%ux%u", &s->nsg, &s->nr) != 2 ||
      !(s->pso = pc.gpu->pipeline("lk_f16o_lm_head_ks_rmsf_" + std::to_string(s->nsg) + "x" + std::to_string(s->nr) + v8, true))) {
    s->nsg = 4, s->nr = 2;  // no folded twin for this shape: the default one
    s->pso = pc.gpu->pipeline("lk_f16o_lm_head_ks_rmsf_4x2");
  }
  if (!s->pso) {
    delete s;
    return Status::error("missing lk_f16o_lm_head_ks_rmsf_*");
  }
  *state = s;
  return Status::ok();
}
void destroyRmsLmHead(void* p) { delete static_cast<RmsLmHeadState*>(p); }
void runRmsLmHead(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const auto& s = *static_cast<const RmsLmHeadState*>(a.state);
  struct {
    uint32_t t, d, v;
  } p{u32(a.ints[0]), u32(a.ints[1]), u32(a.ints[3])};
  if (p.t == 0 || p.v == 0) return;
  if (p.d != 2048) {
    ctx.error = "rmsnorm_lm_head_last_opt_f16_gpu: D = 2048 only";
    return;
  }
  const float eps = static_cast<float>(a.floats[0]);
  g.beginDispatch();
  bindArg(g, 0, a, 0);
  bindArg(g, 1, a, 2);
  bindArg(g, 2, a, 3);
  g.bindParams(3, &p, sizeof p);
  bindArg(g, 4, a, 1);
  g.bindParams(5, &eps, sizeof eps);
  g.dispatchThreadgroups(s.pso, (p.v + s.nr - 1) / s.nr, 1, 1, s.nsg * 32, 1, 1);
}

void runOptLmHead(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const auto& s = *static_cast<const LmHeadState*>(a.state);
  struct {
    uint32_t t, d, v;
  } p{u32(a.ints[0]), u32(a.ints[1]), u32(a.ints[2])};
  if (p.t == 0 || p.v == 0) return;
  const bool ks = s.ks && p.d % 16 == 0 && a.bufs[0].offset % 8 == 0 && a.bufs[1].offset % 8 == 0;
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  g.bindParams(3, &p, sizeof p);
  if (ks)
    g.dispatchThreadgroups(s.ks, (p.v + s.nr - 1) / s.nr, 1, 1, s.nsg * 32, 1, 1);
  else
    g.dispatchThreadgroups(s.pso, (p.v + 31) / 32, 1, 1, 256, 1, 1);
}

// lm_head_argmax_cert_opt (phase 3 P11): the decode token = argmax of x[T-1] . table rows, exactly as lm_head_last_opt +
// torch.argmax, through a 6-bit screen (f16_fused.metal "certified LM-head argmax"). ptrs x, table, codes, scales, norms,
// out. ints x(T, D), table(V, D), codes(V, D*3/16), scales(V, D/64), norms(V, 2), out(1). The rescore kernel follows
// f16.lm_head_ks like the dense head (same per-row arithmetic). Scratch (owned by the op instance, ~2 MB): up f32[V],
// tgmax f32[ntg], idx u32[K], ctrl u32[4], vals f32[V], rows u32[V].
constexpr uint32_t kCertK = 256;
struct CertState {
  MTL::ComputePipelineState *screen = nullptr, *select = nullptr, *rescore = nullptr, *argmax = nullptr;
  MTL::ComputePipelineState* screenRms = nullptr;  // rmsnorm_lm_head_argmax_cert_opt: lk_f16o_cert_screen_rms
  uint32_t nsg = 0, nr = 0;  // 0: lk_f16o_cert_rescore (the non-K-split dense head)
  // f16.cert_dense = 1 (2026-12-03, Mac): the dense head (lm_head_last_opt's kernel) into the scratch + lk_argmax_f32:
  // the same token bit for bit; on the M2 Max the screen + fallback cost more than the dense pass (8B: 4.73 vs 2.71 ms)
  MTL::ComputePipelineState *dense = nullptr, *argmaxAll = nullptr;
  MTL::ComputePipelineState* rmsRow = nullptr;  // lk_f16o_rms_row: cert_dense on the fused rmsnorm + head op
  MTL::ComputePipelineState* denseRmsf = nullptr;  // lk_f16o_lm_head_ks_rmsf: the norm folded into the dense head
  uint32_t k = kCertK;  // f16.cert_k: survivor cap (256 default; 16384 = lk_f16o_cert_select_16k)
  void* mem = nullptr;
  MTL::Buffer* scratch = nullptr;
  size_t bytes = 0;
};
Status prepareCert(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new CertState();
  s->screen = pc.gpu->pipeline("lk_f16o_cert_screen");
  s->screenRms = pc.gpu->pipeline("lk_f16o_cert_screen_rms", true);
  if (const std::string ck = kernelSetting(pc, "f16.cert_k", "256"); ck == "16384" || ck == "32768") {
    s->k = ck == "16384" ? 16384 : 32768;
    s->select = pc.gpu->pipeline(ck == "16384" ? "lk_f16o_cert_select_16k" : "lk_f16o_cert_select_32k");
  } else
    s->select = pc.gpu->pipeline("lk_f16o_cert_select");
  s->argmax = pc.gpu->pipeline("lk_f16o_cert_argmax");
  std::string name = "lk_f16o_cert_rescore";
  if (std::string v = kernelSetting(pc, "f16.lm_head_ks"); !v.empty() && v != "0") {
    if (std::sscanf(v.c_str(), "%ux%u", &s->nsg, &s->nr) != 2) {
      delete s;
      return Status::error("f16.lm_head_ks: expected <NSG>x<NR>, got " + v);
    }
    name = "lk_f16o_cert_rescore_ks_" + std::to_string(s->nsg) + "x" + std::to_string(s->nr);
  }
  const bool certDense = kernelSetting(pc, "f16.cert_dense", "0") == "1";
  s->rescore = pc.gpu->pipeline(name, certDense);  // unused on the dense path
  if (certDense) {
    const std::string lv = kernelSetting(pc, "f16.lm_head_ks");
    const std::string v8 = lv.size() > 2 && lv.compare(lv.size() - 2, 2, "v8") == 0 ? "_v8" : "";
    s->dense = pc.gpu->pipeline(s->nsg ? "lk_f16o_lm_head_ks_" + std::to_string(s->nsg) + "x" + std::to_string(s->nr) + v8
                                       : std::string("lk_f16o_lm_head"));
    s->argmaxAll = pc.gpu->pipeline("lk_argmax_f32");
    s->rmsRow = pc.gpu->pipeline("lk_f16o_rms_row", true);
    // f16.lm_head_rmsf = 1: the norm folded into the dense head (one dispatch). Off by default (2026-12-10 S10: every
    // threadgroup re-reduces the row's sum of squares: trace/trace 0.98..1.12 vs the two-dispatch 0.895 at decode)
    if (s->nsg && kernelSetting(pc, "f16.lm_head_rmsf", "0") == "1")
      s->denseRmsf = pc.gpu->pipeline("lk_f16o_lm_head_ks_rmsf_" + std::to_string(s->nsg) + "x" + std::to_string(s->nr) + v8, true);
    if (!s->dense || !s->argmaxAll) {
      delete s;
      return Status::error("f16.cert_dense: missing the dense LM head / lk_argmax_f32 kernel");
    }
  }
  if (!s->screen || !s->select || !s->argmax || (!s->rescore && !s->dense)) {
    delete s;
    return Status::error("missing GPU kernel function for lm_head_argmax_cert_opt (" + name + ")");
  }
  *state = s;
  return Status::ok();
}
void destroyCert(void* p) {
  auto* s = static_cast<CertState*>(p);
  if (s->scratch)
    if (GpuContext* g = GpuContext::existing()) {
      g->commitAndWait();
      g->releaseBuffer(s->scratch);
    }
  free(s->mem);
  delete s;
}
// rms = rmsnorm_lm_head_argmax_cert_opt_f16_gpu (2026-12-09): ptrs x, g, table, codes, scales, norms, out; ints x(T, D),
// g(D), table(V, D), codes, scales, norms, out; floats eps. The screen normalizes x[T-1] itself (lk_f16o_cert_screen_rms)
// and leaves y in the scratch; the rescore reads y. A(i) = this op's buffer index of the plain op's argument i.
void runCertImpl(ExecCtx& ctx, const KernelArgs& a, bool rms) {
  GpuContext& g = *ctx.gpu;
  auto* s = const_cast<CertState*>(static_cast<const CertState*>(a.state));
  auto A = [rms](uint32_t i) { return rms && i > 0 ? i + 1 : i; };
  const int io = rms ? 1 : 0;  // ints shift: g(D) after x(T, D)
  const uint32_t t = u32(a.ints[0]), d = u32(a.ints[1]), v = u32(a.ints[2 + io]);
  if (t == 0 || v == 0) return;
  if (d % 64 != 0 || u32(a.ints[5 + io]) != d / 64 * 12 || u32(a.ints[7 + io]) != d / 64 || u32(a.ints[9 + io]) != 2) {
    ctx.error = "lm_head_argmax_cert_opt_f16_gpu: screening tables don't match the table";
    return;
  }
  if (rms && (d != 2048 || !s->screenRms || (s->dense && !s->rmsRow))) {
    ctx.error = "rmsnorm_lm_head_argmax_cert_opt_f16_gpu: needs D = 2048, lk_f16o_cert_screen_rms (and lk_f16o_rms_row "
                "with f16.cert_dense)";
    return;
  }
  const bool ks = s->nsg && d % 16 == 0 && (rms || a.bufs[0].offset % 8 == 0) && a.bufs[A(1)].offset % 8 == 0;
  if (!ks && d % 8 != 0) {
    ctx.error = "lm_head_argmax_cert_opt_f16_gpu: D must be a multiple of 8";
    return;
  }
  const uint32_t ntg = (v + 63) / 64;  // screen: 8 simdgroups x 8 rows
  auto al = [](size_t n) { return (n + 255) / 256 * 256; };
  const size_t oUp = 0, oTg = al(4ull * v), oIdx = oTg + al(4ull * ntg), oCtrl = oIdx + al(4ull * s->k),
               oVals = oCtrl + 256, oRows = oVals + al(4ull * v), oXn = oRows + al(4ull * v),
               need = (oXn + al(2ull * d) + 16383) / 16384 * 16384;
  if (s->bytes < need) {
    if (s->scratch) {
      g.commitAndWait();
      g.releaseBuffer(s->scratch);
      free(s->mem);
      s->scratch = nullptr, s->mem = nullptr, s->bytes = 0;
    }
    if (posix_memalign(&s->mem, 16384, need) != 0) {
      s->mem = nullptr;
      ctx.error = "lm_head_argmax_cert_opt_f16_gpu: scratch allocation failed";
      return;
    }
    s->scratch = g.wrapNoCopy(s->mem, need);
    s->bytes = need;
  }
  struct {
    uint32_t t, d, v, ntg;
  } cp{t, d, v, ntg};
  struct {
    uint32_t t, d, v;
  } hp{rms ? 1u : t, d, v};  // rms: the rescore reads the one normalized row in the scratch
  MTL::Buffer* sc = s->scratch;
  if (s->dense) {  // f16.cert_dense: dense logits f32[V] into the scratch, then argmax over all rows
    if (rms && s->denseRmsf && d == 2048 && ks) {  // the norm folded into the dense head: one dispatch (2026-12-10)
      const struct {
        uint32_t t, d, v;
      } hr{t, d, v};
      const float eps = static_cast<float>(a.floats[0]);
      g.setNextBarrier(true);
      g.beginDispatch();
      bindArg(g, 0, a, 0);
      bindArg(g, 1, a, A(1));
      g.bind(2, sc, oVals);
      g.bindParams(3, &hr, sizeof hr);
      bindArg(g, 4, a, 1);
      g.bindParams(5, &eps, sizeof eps);
      g.dispatchThreadgroups(s->denseRmsf, (v + s->nr - 1) / s->nr, 1, 1, s->nsg * 32, 1, 1);
      struct {
        uint32_t n;
      } ap{v};
      g.beginDispatch();
      g.bind(0, sc, oVals);
      bindArg(g, 1, a, A(5));
      g.bindParams(2, &ap, sizeof ap);
      g.dispatch(s->argmaxAll, 1024, 1, 1, 1024, 1, 1);
      return;
    }
    if (rms) {  // the final RMSNorm: one simdgroup writes y (row t - 1 normalized) into the scratch, the head reads y
      const struct {
        uint32_t t, d, v;
      } hr{t, d, v};
      const float eps = static_cast<float>(a.floats[0]);
      g.setNextBarrier(true);
      g.beginDispatch();
      bindArg(g, 0, a, 0);
      bindArg(g, 1, a, 1);
      g.bind(2, sc, oXn);
      g.bindParams(3, &hr, sizeof hr);
      g.bindParams(4, &eps, sizeof eps);
      g.dispatchThreadgroups(s->rmsRow, 1, 1, 1, 256, 1, 1);
    }
    g.setNextBarrier(true);
    g.beginDispatch();
    if (rms) g.bind(0, sc, oXn);
    else bindArg(g, 0, a, 0);
    bindArg(g, 1, a, A(1));
    g.bind(2, sc, oVals);
    g.bindParams(3, &hp, sizeof hp);
    if (ks) g.dispatchThreadgroups(s->dense, (v + s->nr - 1) / s->nr, 1, 1, s->nsg * 32, 1, 1);
    else g.dispatchThreadgroups(s->dense, (v + 31) / 32, 1, 1, 256, 1, 1);
    struct {
      uint32_t n;
    } ap{v};
    g.beginDispatch();
    g.bind(0, sc, oVals);
    bindArg(g, 1, a, A(5));
    g.bindParams(2, &ap, sizeof ap);
    g.dispatch(s->argmaxAll, 1024, 1, 1, 1024, 1, 1);
    return;
  }
  // screen
  g.setNextBarrier(true);  // the scratch may still be read by this op's previous call in the same segment
  g.beginDispatch();
  bindArg(g, 0, a, 0);
  for (uint32_t i = 1; i < 4; ++i) bindArg(g, i, a, A(i + 1));  // codes, scales, norms
  g.bind(4, sc, oUp);
  g.bind(5, sc, oTg);
  g.bindParams(6, &cp, sizeof cp);
  if (rms) {
    const float eps = static_cast<float>(a.floats[0]);
    bindArg(g, 7, a, 1);
    g.bind(8, sc, oXn);
    g.bindParams(9, &eps, sizeof eps);
  }
  g.dispatchThreadgroups(rms ? s->screenRms : s->screen, ntg, 1, 1, 256, 1, 1);
  // select
  g.beginDispatch();
  g.bind(0, sc, oUp);
  g.bind(1, sc, oTg);
  g.bind(2, sc, oIdx);
  g.bind(3, sc, oCtrl);
  g.bindParams(4, &cp, sizeof cp);
  g.dispatchThreadgroups(s->select, 1, 1, 1, 1024, 1, 1);
  // rescore (the dense head's arithmetic on the survivors; every row in the fallback)
  g.beginDispatch();
  if (rms) g.bind(0, sc, oXn);
  else bindArg(g, 0, a, 0);
  bindArg(g, 1, a, A(1));
  g.bind(2, sc, oIdx);
  g.bind(3, sc, oCtrl);
  g.bind(4, sc, oVals);
  g.bind(5, sc, oRows);
  g.bindParams(6, &hp, sizeof hp);
  // grid-stride kernels: K / rows-per-threadgroup threadgroups, at most 2048 (the list or the fallback's every row)
  if (ks)
    g.dispatchThreadgroups(s->rescore, std::min<uint32_t>(s->k / s->nr, 2048), 1, 1, s->nsg * 32, 1, 1);
  else
    g.dispatchThreadgroups(s->rescore, std::min<uint32_t>(s->k / 32, 2048), 1, 1, 256, 1, 1);
  // argmax
  g.beginDispatch();
  g.bind(0, sc, oVals);
  g.bind(1, sc, oRows);
  g.bind(2, sc, oCtrl);
  bindArg(g, 3, a, A(5));
  g.dispatchThreadgroups(s->argmax, 1, 1, 1, 1024, 1, 1);
}
void runCert(ExecCtx& ctx, const KernelArgs& a) { runCertImpl(ctx, a, false); }
void runCertRms(ExecCtx& ctx, const KernelArgs& a) { runCertImpl(ctx, a, true); }

// lm_head_argmax_cert_q8_opt (B12): lm_head_argmax_cert_opt for an 8-bit head (q u8[V, D], scales / biases f16[V, D/64]):
// the same 6-bit screen / select / argmax (tables built from the exactly dequantized head) and lk_q8_cert_rescore_ks<8>
// (the dense lm_head_last_q8_opt's per-row arithmetic). ptrs x, q, s, b, codes, scales, norms, out. ints x(T, D),
// q(V, D), s(V, G), b(V, G), codes(V, D*3/16), scales(V, D/64), norms(V, 2), out(1).
Status prepareCertQBits(void** state, PrepareCtx& pc, int bits) {
  auto* s = new CertState();
  s->screen = pc.gpu->pipeline("lk_f16o_cert_screen");
  s->select = pc.gpu->pipeline("lk_f16o_cert_select");
  s->argmax = pc.gpu->pipeline("lk_f16o_cert_argmax");
  s->rescore = pc.gpu->pipeline(bits == 4 ? "lk_q4_cert_rescore_ks_8" : bits == 80 ? "lk_q80_cert_rescore_ks_8" : "lk_q8_cert_rescore_ks_8");
  if (!s->screen || !s->select || !s->argmax || !s->rescore) {
    delete s;
    return Status::error("missing GPU kernel function for lm_head_argmax_cert_q" + std::to_string(bits) + "_opt");
  }
  *state = s;
  return Status::ok();
}
Status prepareCertQ8(PrepareCtx& pc, const Op&, void** state) { return prepareCertQBits(state, pc, 8); }
// lm_head_argmax_cert_q4_opt (the 4-bit port): runCertQ8 with the 4-bit rescore (lk_q8_gemv_ks<.., 4>'s arithmetic)
Status prepareCertQ4(PrepareCtx& pc, const Op&, void** state) { return prepareCertQBits(state, pc, 4); }
Status prepareCertQ80(PrepareCtx& pc, const Op&, void** state) { return prepareCertQBits(state, pc, 80); }
void runCertQ8(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  auto* s = const_cast<CertState*>(static_cast<const CertState*>(a.state));
  const uint32_t t = u32(a.ints[0]), d = u32(a.ints[1]), v = u32(a.ints[2]);
  if (t == 0 || v == 0) return;
  if (d % 64 != 0 || u32(a.ints[9]) != d / 64 * 12 || u32(a.ints[11]) != d / 64 || u32(a.ints[13]) != 2 ||
      (a.bufs[0].offset + uint64_t(t - 1) * d * 2) % 8 != 0) {
    ctx.error = "lm_head_argmax_cert_q8_opt_f16_gpu: screening tables don't match the head (or unaligned x)";
    return;
  }
  const uint32_t ntg = (v + 63) / 64;
  auto al = [](size_t n) { return (n + 255) / 256 * 256; };
  const size_t oUp = 0, oTg = al(4ull * v), oIdx = oTg + al(4ull * ntg), oCtrl = oIdx + al(4ull * kCertK),
               oVals = oCtrl + 256, oRows = oVals + al(4ull * v), need = (oRows + al(4ull * v) + 16383) / 16384 * 16384;
  if (s->bytes < need) {
    if (s->scratch) {
      g.commitAndWait();
      g.releaseBuffer(s->scratch);
      free(s->mem);
      s->scratch = nullptr, s->mem = nullptr, s->bytes = 0;
    }
    if (posix_memalign(&s->mem, 16384, need) != 0) {
      s->mem = nullptr;
      ctx.error = "lm_head_argmax_cert_q8_opt_f16_gpu: scratch allocation failed";
      return;
    }
    s->scratch = g.wrapNoCopy(s->mem, need);
    s->bytes = need;
  }
  struct {
    uint32_t t, d, v, ntg;
  } cp{t, d, v, ntg};
  struct {
    uint32_t t, d, v;
  } hp{t, d, v};
  MTL::Buffer* sc = s->scratch;
  g.setNextBarrier(true);  // the scratch may still be read by this op's previous call in the same segment
  g.beginDispatch();       // screen
  bindArg(g, 0, a, 0);
  for (uint32_t i = 1; i < 4; ++i) bindArg(g, i, a, i + 3);  // codes, scales, norms
  g.bind(4, sc, oUp);
  g.bind(5, sc, oTg);
  g.bindParams(6, &cp, sizeof cp);
  g.dispatchThreadgroups(s->screen, ntg, 1, 1, 256, 1, 1);
  g.beginDispatch();  // select
  g.bind(0, sc, oUp);
  g.bind(1, sc, oTg);
  g.bind(2, sc, oIdx);
  g.bind(3, sc, oCtrl);
  g.bindParams(4, &cp, sizeof cp);
  g.dispatchThreadgroups(s->select, 1, 1, 1, 1024, 1, 1);
  g.beginDispatch();  // rescore: the dense q8 head's arithmetic on the survivors (every row in the fallback)
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bind(4, sc, oIdx);
  g.bind(5, sc, oCtrl);
  g.bind(6, sc, oVals);
  g.bind(7, sc, oRows);
  g.bindParams(8, &hp, sizeof hp);
  g.dispatchThreadgroups(s->rescore, kCertK, 1, 1, 8 * 32, 1, 1);
  g.beginDispatch();  // argmax
  g.bind(0, sc, oVals);
  g.bind(1, sc, oRows);
  g.bind(2, sc, oCtrl);
  bindArg(g, 3, a, 7);
  g.dispatchThreadgroups(s->argmax, 1, 1, 1, 1024, 1, 1);
}

// lm_head_argmax_cert_q6h_opt (F11 2026-11-28): the decode token of a Q6_K head in the q6h layout, exactly as
// lm_head_last_q6h_opt + argmax_f32 (f16_fused.metal "certified Q6_K LM head"): lk_q6h_cert_screen_4x4 (t5 + meta
// only), lk_f16o_cert_select_512, lk_q6h_cert_rescore_ks_<NSG of f16.qk_head_gemv> (the dense head's per-row
// arithmetic), lk_f16o_cert_argmax. ptrs x, t5, rb, meta, norms, out. ints x(T, D), t5(V, D*5/8), rb(V, D/8),
// meta(V, D/256*20), norms(V, 2), out(1).
constexpr uint32_t kCertKQ6h = 512, kQ6hScreenNsg = 4, kQ6hScreenNr = 4;
Status prepareCertQ6h(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new CertState();
  uint32_t sg = 4, r = 4;
  const std::string hv = kernelSetting(pc, "f16.qk_head_gemv", "4x4");
  if (std::sscanf(hv.c_str(), "%ux%u", &sg, &r) != 2) {
    delete s;
    return Status::error("f16.qk_head_gemv: expected SGxR, got " + hv);
  }
  s->nsg = sg;
  s->screen = pc.gpu->pipeline("lk_q6h_cert_screen_4x4");
  s->select = pc.gpu->pipeline("lk_f16o_cert_select_512");
  s->argmax = pc.gpu->pipeline("lk_f16o_cert_argmax");
  s->rescore = pc.gpu->pipeline("lk_q6h_cert_rescore_ks_" + std::to_string(sg));
  if (!s->screen || !s->select || !s->argmax || !s->rescore) {
    delete s;
    return Status::error("missing GPU kernel function for lm_head_argmax_cert_q6h_opt (head shape " + hv + ")");
  }
  *state = s;
  return Status::ok();
}
void runCertQ6h(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  auto* s = const_cast<CertState*>(static_cast<const CertState*>(a.state));
  const uint32_t t = u32(a.ints[0]), d = u32(a.ints[1]), v = u32(a.ints[2]);
  if (t == 0 || v == 0) return;
  if (d % 512 != 0 || u32(a.ints[3]) != d / 8 * 5 || u32(a.ints[5]) != d / 8 || u32(a.ints[7]) != d / 256 * 20 ||
      u32(a.ints[9]) != 2 || (a.bufs[0].offset + uint64_t(t - 1) * d * 2) % 8 != 0) {
    ctx.error = "lm_head_argmax_cert_q6h_opt_f16_gpu: planes / norms don't match the head (or D % 512 / unaligned x)";
    return;
  }
  const uint32_t ntg = (v + kQ6hScreenNr - 1) / kQ6hScreenNr;
  auto al = [](size_t n) { return (n + 255) / 256 * 256; };
  const size_t oUp = 0, oTg = al(4ull * v), oIdx = oTg + al(4ull * ntg), oCtrl = oIdx + al(4ull * kCertKQ6h),
               oVals = oCtrl + 256, oRows = oVals + al(4ull * v), need = (oRows + al(4ull * v) + 16383) / 16384 * 16384;
  if (s->bytes < need) {
    if (s->scratch) {
      g.commitAndWait();
      g.releaseBuffer(s->scratch);
      free(s->mem);
      s->scratch = nullptr, s->mem = nullptr, s->bytes = 0;
    }
    if (posix_memalign(&s->mem, 16384, need) != 0) {
      s->mem = nullptr;
      ctx.error = "lm_head_argmax_cert_q6h_opt_f16_gpu: scratch allocation failed";
      return;
    }
    s->scratch = g.wrapNoCopy(s->mem, need);
    s->bytes = need;
  }
  struct {
    uint32_t t, d, v, ntg;
  } cp{t, d, v, ntg};
  struct {
    uint32_t t, d, v;
  } hp{t, d, v};
  MTL::Buffer* sc = s->scratch;
  g.setNextBarrier(true);  // the scratch may still be read by this op's previous call in the same segment
  g.beginDispatch();       // screen
  bindArg(g, 0, a, 0);
  bindArg(g, 1, a, 1);  // t5
  bindArg(g, 2, a, 3);  // meta
  bindArg(g, 3, a, 4);  // norms
  g.bind(4, sc, oUp);
  g.bind(5, sc, oTg);
  g.bindParams(6, &cp, sizeof cp);
  g.dispatchThreadgroups(s->screen, ntg, 1, 1, kQ6hScreenNsg * 32, 1, 1);
  g.beginDispatch();  // select
  g.bind(0, sc, oUp);
  g.bind(1, sc, oTg);
  g.bind(2, sc, oIdx);
  g.bind(3, sc, oCtrl);
  g.bindParams(4, &cp, sizeof cp);
  g.dispatchThreadgroups(s->select, 1, 1, 1, 1024, 1, 1);
  g.beginDispatch();  // rescore: the dense q6h head's arithmetic on the survivors (every row in the fallback)
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bind(4, sc, oIdx);
  g.bind(5, sc, oCtrl);
  g.bind(6, sc, oVals);
  g.bind(7, sc, oRows);
  g.bindParams(8, &hp, sizeof hp);
  g.dispatchThreadgroups(s->rescore, kCertKQ6h, 1, 1, s->nsg * 32, 1, 1);
  g.beginDispatch();  // argmax
  g.bind(0, sc, oVals);
  g.bind(1, sc, oRows);
  g.bind(2, sc, oCtrl);
  bindArg(g, 3, a, 5);
  g.dispatchThreadgroups(s->argmax, 1, 1, 1, 1024, 1, 1);
}

// qknorm_rope_kv_opt: ptrs qkv, qg, kg, pos, kc, vc, out. ints qkv(T, C), qg(128), kg(128), pos(1), kc(P, W),
// vc(P, W), out(T, Cq); floats eps, theta.
void runOptQkrPad(ExecCtx& ctx, const KernelArgs& a, uint32_t pad) {
  const int64_t t = a.ints[0], c = a.ints[1], cap = a.ints[5], w = a.ints[6], pos = readI64(a, 3);
  if (pos < 0 || pos + t > cap) {
    ctx.error = "qknorm_rope_kv_opt_f16_gpu: pos + T exceeds the cache";
    return;
  }
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  struct {
    uint32_t t, qHeads, kvHeads, cap;
    float eps, twoPiHi, twoPiLo;
    float invFreq[64];
    uint32_t pad;
  } p{u32(t), u32((c - 2 * w) / 128), u32(w / 128), u32(cap), static_cast<float>(a.floats[0]), 0.f, 0.f, {}, pad};
  const double theta = a.floats[1], twoPi = 2.0 * M_PI;
  p.twoPiHi = static_cast<float>(twoPi);
  p.twoPiLo = static_cast<float>(twoPi - double(p.twoPiHi));
  for (int j = 0; j < 64; ++j) p.invFreq[j] = static_cast<float>(std::pow(theta, -2.0 * j / 128.0));
  g.beginDispatch();
  for (uint32_t i = 0; i < 7; ++i) bindArg(g, i, a, i);
  g.bindParams(7, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), p.t + pad, 1, 1, 256, 1, 1);
}
void runOptQkr(ExecCtx& ctx, const KernelArgs& a) { runOptQkrPad(ctx, a, 0); }

// rope_kv_opt (Llama 3): ptrs qkv, inv_freq, pos, kc, vc, out. ints qkv(T, C), inv_freq(H2), pos(1), kc(P, W),
// vc(P, W), out(T, Cq). head_dim = 2 * H2 (64 or 128).
struct RkvPsos {
  MTL::ComputePipelineState *hd64 = nullptr, *hd128 = nullptr;
  MTL::ComputePipelineState* v4 = nullptr;  // f16.rope_kv_v4 = 1 (hd 128): half4 per thread, 16 threads per head
};
Status prepareRkv(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new RkvPsos{pc.gpu->pipeline("lk_f16o_rope_kv_hd64"), pc.gpu->pipeline("lk_f16o_rope_kv_hd128")};
  if (kernelSetting(pc, "f16.rope_kv_v4", "0") == "1") s->v4 = pc.gpu->pipeline("lk_f16o_rope_kv_v4_hd128");
  if (!s->hd64 || !s->hd128) {
    delete s;
    return Status::error("missing GPU kernel function lk_f16o_rope_kv_hd*");
  }
  *state = s;
  return Status::ok();
}
void destroyRkv(void* s) { delete static_cast<RkvPsos*>(s); }
void runRkv(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], c = a.ints[1], h2 = a.ints[2], cap = a.ints[4], w = a.ints[5], pos = readI64(a, 2);
  const int64_t hd = 2 * h2;
  if (hd != 64 && hd != 128) {
    ctx.error = "rope_kv_opt_f16_gpu: head_dim must be 64 or 128";
    return;
  }
  if (pos < 0 || pos + t > cap) {
    ctx.error = "rope_kv_opt_f16_gpu: pos + T exceeds the cache";
    return;
  }
  if (t == 0) return;
  const auto& s = *static_cast<const RkvPsos*>(a.state);
  GpuContext& g = *ctx.gpu;
  const double twoPi = 2.0 * M_PI;
  struct {
    uint32_t t, qHeads, kvHeads, cap;
    float hi, lo;
  } p{u32(t), u32((c - 2 * w) / hd), u32(w / hd), u32(cap), static_cast<float>(twoPi), 0.f};
  p.lo = static_cast<float>(twoPi - double(p.hi));
  g.beginDispatch();
  for (uint32_t i = 0; i < 6; ++i) bindArg(g, i, a, i);
  g.bindParams(6, &p, sizeof p);
  bool v4 = s.v4 && hd == 128;
  for (uint32_t i = 0; i < 6 && v4; ++i) v4 = a.bufs[i].offset % 8 == 0 || i == 1 || i == 2;  // half4 operands
  g.dispatchThreadgroups(v4 ? s.v4 : hd == 64 ? s.hd64 : s.hd128, p.t, 1, 1, 256, 1, 1);
}

// attention_window_qkv_opt: ptrs qkv, out. ints qkv(S, 3C), out(S, C), heads, window
struct WindowPsos {
  MTL::ComputePipelineState* hd64;
  MTL::ComputePipelineState* hd128;
  MTL::ComputePipelineState* tensor[2] = {};  // Apple10+: tensor-op window attention (f16.attn_tensor)
  uint32_t tensorMaxSg = 16;  // f16.attn_window_sg (2026-12-10): simdgroups (16 query rows each) per threadgroup, max
};
Status prepareOptWindow(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new WindowPsos{pc.gpu->pipeline("lk_f16o_attn_window_hd64"), pc.gpu->pipeline("lk_f16o_attn_window_hd128")};
  if (!s->hd64 || !s->hd128) {
    delete s;
    return Status::error("missing GPU kernel function lk_f16o_attn_window_hd*");
  }
  if (kernelSetting(pc, "f16.attn_tensor_window", "1") == "1" && pc.gpu->device()->supportsFamily(MTL::GPUFamilyApple10)) {
    // f16.attn_window_variant (2026-12-11): V bits of lk_f16t_attn_window_nax (16 unguarded vector loads, 8 relaxed,
    // 32 half4 stores, 64 lazy rescale, 128 pointer advance, 256 two-phase window <= 128 keys; built: 16 / 24 / 48 / 56 /
    // 80 / 208 / 240 / 272 / 304 / 312); empty = the guarded baseline
    const std::string wv = kernelSetting(pc, "f16.attn_window_variant", "");
    const std::string pre = wv.empty() ? "lk_f16t_attn_window_nax_hd" : "lk_f16t_attn_window_nax_v" + wv + "_hd";
    s->tensor[0] = pc.gpu->pipeline(pre + "64");
    s->tensor[1] = pc.gpu->pipeline(pre + "128");
    if (!s->tensor[0] || !s->tensor[1]) {
      delete s;
      return Status::error("missing GPU kernel function " + pre + "*");
    }
  }
  // 2026-12-10 (S10 iPhone qwattn 103 / 208 1.18-1.27x): one 104-row window = 16 TGs of 7 sg (latency-bound); MLX's
  // NAX attention runs 64-row query blocks (4 sg) -> 2x the threadgroups
  s->tensorMaxSg = u32(std::clamp(std::atoi(kernelSetting(pc, "f16.attn_window_sg", "16").c_str()), 1, 16));
  *state = s;
  return Status::ok();
}
void destroyOptWindow(void* s) { delete static_cast<WindowPsos*>(s); }

void runOptWindow(ExecCtx& ctx, const KernelArgs& a) {
  const uint32_t s = u32(a.ints[0]), c = u32(a.ints[3]), heads = u32(a.ints[4]), window = u32(a.ints[5]);
  if (s == 0) return;
  GpuContext& g = *ctx.gpu;
  const auto* st = static_cast<const WindowPsos*>(a.state);
  const uint32_t hd = c / heads;
  if (MTL::ComputePipelineState* tp = st->tensor[hd == 64 ? 0 : 1]) {  // 16 query rows per simdgroup
    const uint32_t nsg = std::max<uint32_t>(1, std::min<uint32_t>(st->tensorMaxSg, (std::min(window, s) + 15) / 16));
    const uint32_t qblocks = (std::min(window, s) + 16 * nsg - 1) / (16 * nsg), nwin = (s + window - 1) / window;
    struct {
      uint32_t s, heads, window, qblocks;
      float scale;
    } p{s, heads, window, qblocks, 1.0f / std::sqrt(static_cast<float>(hd))};
    g.beginDispatch();
    bindArg(g, 0, a, 0);
    bindArg(g, 1, a, 1);
    g.bindParams(2, &p, sizeof p);
    g.dispatchThreadgroups(tp, nwin * qblocks, heads, 1, 32 * nsg, 1, 1);
    g.addWork(4.0 * double(s) * double(std::min(window, s)) * double(hd) * double(heads));
    return;
  }
  MTL::ComputePipelineState* pso = hd == 64 ? st->hd64 : st->hd128;
  // One threadgroup per window when it fits (104 rows: 13 simdgroups), K / V tiles loaded once per window.
  const uint32_t maxSg = std::min<uint32_t>(16, u32(pso->maxTotalThreadsPerThreadgroup()) / 32);
  const uint32_t nsg = std::max<uint32_t>(1, std::min<uint32_t>(maxSg, (std::min(window, s) + 7) / 8));
  const uint32_t qblocks = (std::min(window, s) + 8 * nsg - 1) / (8 * nsg), nwin = (s + window - 1) / window;
  struct {
    uint32_t s, heads, window, qblocks;
    float scale;
  } p{s, heads, window, qblocks, 1.0f / std::sqrt(static_cast<float>(hd))};
  g.beginDispatch();
  bindArg(g, 0, a, 0);
  bindArg(g, 1, a, 1);
  g.bindParams(2, &p, sizeof p);
  g.dispatchThreadgroups(pso, nwin * qblocks, heads, 1, 32 * nsg, 1, 1);
  g.addWork(4.0 * double(s) * double(std::min(window, s)) * double(hd) * double(heads));
}

// attention_gqa_opt: ptrs q, kc, vc, pos, out. ints q(T, Cq), kc(P, W), vc(P, W), pos(1), out(T, Cq), kv_heads,
// q_heads. T = 1: key-split decode (+ combine; partials in the op's scratch result); T > 1: flash.
struct GqaState {
  bool keysPadded = false;  // f16.attn_pad_keys: set by runAttnQkv for one call (K / V zeroed to the next 32 keys)
  MTL::ComputePipelineState* flash[2] = {};      // hd 64 / 128
  MTL::ComputePipelineState* decode[2][4] = {};  // [hd 64 / 128][G 1 .. 4] (G 3 / 4: the plain kernel only)
  // f16.attn_decode_tr (2026-12-07): the transpose-reduce decode kernel from trMinKeys keys on (0 = off)
  MTL::ComputePipelineState* decodeTr[2][4] = {};
  uint32_t trMinKeys = 0;
  bool fullGqa = true;  // f16.attn_decode_full_gqa: G = the whole q-head group (<= 4)
  // f16.attn_decode_short_keys = K (2026-12-01, L8.22): decode with n <= K keys runs one split (no combine on the fused
  // path) and one q head per threadgroup (MLX sdpa_vector's single pass: more threadgroups on a short cache); 0 = off
  uint32_t shortKeys = 0;
  MTL::ComputePipelineState* combine[2] = {};
  uint32_t keysPerSplit = kOptKeysPerSplit;  // f16.attn_keys_per_split (decode key-split size)
  uint32_t smallTRows = 0;                     // f16.attn_small_t_rows: T in 2 .. this runs the key-split decode per row
  uint32_t splitFlashMaxT = 0;                 // f16.attn_split_flash_max_t: larger T up to this: key-split flash
  MTL::ComputePipelineState* splitFlash[2] = {};
  TuneRule kpsRule;                           // when the setting is a rule on keys (else constant = keysPerSplit)
  // f16.attn_decode_pos_free = 1 (I4.54): the split count comes from the cache capacity and the kernels derive the
  // split size from pos on the GPU (chunk = 0), so a recorded decode call (gpu.replay) stays valid at every position
  bool posFree = false;
  uint32_t decodeNsg = 8;  // f16.attn_decode_nsg: simdgroups per decode threadgroup (4 / 8; MLX uses 64-thread groups)
  MTL::ComputePipelineState* split128 = nullptr;  // T > 1, HD 128: head-dim split (f16.attn_hd_split)
  MTL::ComputePipelineState* pair[2] = {};         // T > 1: both q heads of a kv head per threadgroup (f16.attn_gqa_pair)
  MTL::ComputePipelineState* tensor[2] = {};       // T > 1: tensor-op flash attention (Apple10+; f16.attn_tensor)
  MTL::ComputePipelineState* tensorA[2] = {};      // its compile-time aligned twin (f16.attn_tensor_aligned, 2026-12-01)
  // f16.attn_tensor_variant_unaligned (2026-12-10, S10 iPhone qlmattn): the variant for calls whose keys do NOT end on
  // a 32-key block (no aligned twin there): iPhone hd 128, v1 beat v7's unaligned build by 4-16 % at 122-281 rows
  MTL::ComputePipelineState* tensorU[2] = {};
  MTL::ComputePipelineState* tensor2[2] = {};  // f16.attn_tensor_gqa2: both q heads of a kv head per simdgroup (I4.60d)
  uint32_t tensorSg = 4;                            // simdgroups (16 query rows each) per threadgroup (f16.attn_tensor_sg)
  uint32_t tensorSgH[2] = {0, 0};                   // per head dim override (f16.attn_blk_sg for the hd-64 blk kernels)
  uint32_t sgShortRows = 0, sgShort = 0;            // f16.attn_tensor_sg_short "R:N": t <= R -> N simdgroups
  // f16.attn_blk_small "a-b:sg" (2026-12-10, iPhone 48 @ 1199): hd-64 chunks of a..b rows skip the 4-head-packed kernel
  // and run the block-uniform kernel with sg simdgroups (more threadgroups on few-row chunks over long caches)
  uint32_t blkSmallLo = 1, blkSmallHi = 0, blkSmallSg = 1;
  uint32_t tensorXp = 1;                            // f16.attn_tensor_xpack: q heads per threadgroup (1 or 4)
  // f16.attn_xpack_max_t (2026-12-01, L8.23): chunks of at most this many rows run the 4-head-packed tensor kernel
  // (iPhone 48 @ 1199: 0.164-0.189 vs 0.247-0.346 ms for the removed MLX attention port; slower than v7 at 2048 rows)
  MTL::ComputePipelineState* tensorX[2] = {};
  MTL::ComputePipelineState* tensorXA[2] = {};
  uint32_t xpackMaxT = 0;
  bool usePair = false;
  bool hdSplit = false;
  bool useFlash2 = false;                                                  // f16.attn_flash2 set
  TuneRule flash2Rule;                                                     // its choice per call, on keys = pos + T
  std::map<std::string, std::array<MTL::ComputePipelineState*, 2>> flash2;  // choice -> [hd 64 / 128]
  // f16.attn_own (2026-12-01, L8.23): lokinfer's own GQA-packed prefill attention (f16_attn_own.metal, no MLX code):
  // sg4 / sg8 / sg16 simdgroups (8 rows each) per kv head; needs q_heads / kv_heads == 4; before flash2
  MTL::ComputePipelineState* own[2] = {};  // [hd 64 / 128]
  MTL::ComputePipelineState* ownA[2] = {};  // the aligned twin (<name>_a, optional): (pos + t) % 32 == 0, 2026-12-03
  uint32_t ownSg = 8, ownG = 4;  // simdgroups, query heads packed per threadgroup
  bool ownSd = false;            // split-D own attention (lk_f16g_attn_sd: 2 simdgroups per 8 rows, 2026-12-03)
  // f16.attn_own as a rule on keys (2026-12-03, e.g. "keys<=4096:sg8_lzflfhv; *:rep2hlv"): one configured variant per
  // choice, picked per call by pos + t
  struct OwnVariant {
    MTL::ComputePipelineState* pso[2] = {};
    MTL::ComputePipelineState* psoA[2] = {};
    uint32_t sg = 8, g = 4, tok = 0, gy = 0;  // tok / gy: explicit tokens per threadgroup / q heads per grid row (0 = derive)
    bool sd = false;
  };
  uint32_t ownTok = 0, ownGy = 0;  // the same overrides for a single (non-rule) variant
  bool ownHasRule = false;
  TuneRule ownRule;
  // f16.attn_own_rows (2026-12-03): a rule on rows = t checked BEFORE the keys rule; a choice names a variant, "keys"
  // defers to f16.attn_own's keys rule (48 new rows over 1202 cached keys: sg4 0.81x MLX vs sg8 1.08x -- 8 threadgroups)
  bool ownHasRowsRule = false;
  TuneRule ownRowsRule;
  std::map<std::string, OwnVariant> ownVariants;
  uint32_t ownMaxT = 0;          // f16.attn_own_max_t: the own kernel only for chunks of at most this many rows (0 = all)
  // f16.attn_prefill_nsg: simdgroups per threadgroup of the T > 1 lko_flash path (8 query rows each), a tune rule on
  // rows = T ("rows<=64:1; *:4"); default 4 (32-row blocks). I4.48: at T = 50 the 32-row blocks are 2 x 16 = 32
  // threadgroups on the 38-core M2 Max.
  bool hasNsgRule = false;
  TuneRule nsgRule;
};
Status prepareOptGqa(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new GqaState();
  const char* hds[2] = {"64", "128"};
  bool ok = true;
  // f16.attn_decode_tr: 0 = off, 1 = always, N > 1 = from N keys (pos + 1) on
  s->trMinKeys = uint32_t(std::strtoul(kernelSetting(pc, "f16.attn_decode_tr", "0").c_str(), nullptr, 10));
  for (int h = 0; h < 2; ++h) {
    ok &= (s->flash[h] = pc.gpu->pipeline(std::string("lk_f16o_attn_gqa_hd") + hds[h])) != nullptr;
    ok &= (s->combine[h] = pc.gpu->pipeline(std::string("lk_f16o_attn_combine_hd") + hds[h])) != nullptr;
    // f16.attn_decode_ne4 = 1 (hd 128): lk_f16o_attn_decode_ne4 (4 keys per simdgroup step, 8 lanes per key; I4.48)
    const bool ne4 = h == 1 && kernelSetting(pc, "f16.attn_decode_ne4", "0") == "1";
    // f16.attn_decode_un = 8 / 16: the plain kernel with more keys per simdgroup step (more loads in flight; B11)
    const std::string un = kernelSetting(pc, "f16.attn_decode_un", "4");
    const std::string sfx = un == "8" || un == "16" ? "_u" + un : "";
    const bool tr = s->trMinKeys > 0;
    for (int gi = 0; gi < 4; ++gi) {
      const bool useNe4 = ne4 && gi < 2 && sfx.empty();
      if (tr)  // f16.attn_decode_tr: shuffle transpose-reduce decode kernel (2026-12-07)
        ok &= (s->decodeTr[h][gi] = pc.gpu->pipeline(std::string("lk_f16o_attn_decode_tr_hd") + hds[h] + "_g" +
                                                     std::to_string(gi + 1))) != nullptr;
      ok &= (s->decode[h][gi] = pc.gpu->pipeline(std::string(useNe4 ? "lk_f16o_attn_decode_ne4_hd" : "lk_f16o_attn_decode_hd") +
                                                 hds[h] + "_g" + std::to_string(gi + 1) + (useNe4 ? "" : sfx))) != nullptr;
    }
  }
  s->fullGqa = kernelSetting(pc, "f16.attn_decode_full_gqa", "1") != "0";
  s->shortKeys = uint32_t(std::strtoul(kernelSetting(pc, "f16.attn_decode_short_keys", "0").c_str(), nullptr, 10));
  if (!ok) {
    delete s;
    return Status::error("missing GPU kernel function lk_f16o_attn_gqa_* / decode / combine");
  }
  // f16.attn_flash2 = bk{8,16,32}_q{0,1}_f{0,1} (or "off" = lko_flash), or a tune rule of them on keys (pos + T):
  // the lko_flash2 variants (MLX steel_attention's register / ALU savings,
  // docs/impl-notes/mlx-attention-vs-lokinfer.md) in place of lko_flash for the T > 1 simdgroup path
  if (std::string v = kernelSetting(pc, "f16.attn_flash2"); !v.empty()) {
    auto rule = parseTuneRule(v);
    if (!rule.isOk()) {
      delete s;
      return Status::error("f16.attn_flash2: bad rule '" + v + "'");
    }
    for (size_t i = 0; i <= rule->steps.size(); ++i) {
      const std::string& c = i < rule->steps.size() ? rule->steps[i].second : rule->otherwise;
      auto& slot = s->flash2[c];
      for (int h = 0; h < 2; ++h) {
        slot[h] = s->flash[h];  // "off", or no such variant at hd 64: lko_flash
        if (c == "off") continue;
        if (auto* p = pc.gpu->pipeline(std::string("lk_f16o_attn_gqa2_hd") + hds[h] + "_" + c, h == 0)) slot[h] = p;
        else if (h == 1) {
          delete s;
          return Status::error("f16.attn_flash2: no variant '" + c + "' (expected off or bk8|bk16|bk32 _q0|_q1 _f0|_f1)");
        }
      }
    }
    s->flash2Rule = std::move(*rule);
    s->useFlash2 = true;
  }
  // configures one f16.attn_own value into s->own* (the body below); used directly or once per rule choice
  auto cfgOwn = [&](const std::string& v) -> Status {
    s->own[0] = s->own[1] = s->ownA[0] = s->ownA[1] = nullptr;
    s->ownSg = 8;
    s->ownG = 4;
    s->ownSd = false;
    s->ownTok = s->ownGy = 0;
    // value: [g1_ | g2_ | g4_]sg4 | sg8 | sg16 [_bk16] (g = query heads packed per threadgroup, default 4)
    std::string w = v;
    if (w.size() > 3 && w[0] == 'g' && w[2] == '_') {
      s->ownG = uint32_t(w[1] - '0');
      w = w.substr(3);
    }
    s->ownSg = w.rfind("sg4", 0) == 0 ? 4 : w.rfind("sg16", 0) == 0 ? 16 : 8;
    const std::string suffix = w.find("_bk") != std::string::npos ? w.substr(w.find("_bk")) : "";
    const char* hds[2] = {"64", "128"};
    for (int h = 0; h < 2; ++h)
      s->own[h] = pc.gpu->pipeline(std::string("lk_f16g_attn_gqa_hd") + hds[h] + "_g" + std::to_string(s->ownG) + "_sg" +
                                       std::to_string(s->ownSg) + suffix, true);
    if (v.rfind("v3_", 0) == 0) {  // v3: v3_sg8_sa4 etc. (hd 128 only): double-buffered 16-key tiles, 1 barrier per block
      s->own[1] = pc.gpu->pipeline("lk_f16g_attn_v3_hd128_g4_" + v.substr(3));
      s->own[0] = nullptr;
      s->ownSg = v.find("sg4") != std::string::npos ? 4 : 8;
      s->ownG = 4;
    }
    if (v.find("_qtg") != std::string::npos || v.find("_sgb") != std::string::npos || v.find("_lz") != std::string::npos || v.find("_lzpi") != std::string::npos || v.find("_lzkt") != std::string::npos || v.find("_lzlb") != std::string::npos || v.find("_lzts") != std::string::npos || v.find("_lzkt16") != std::string::npos || v.find("_lzkt16f") != std::string::npos || v.find("_lzktlb") != std::string::npos || v.find("_lzf") != std::string::npos || v.find("_lzflf") != std::string::npos || v.find("_skv64") != std::string::npos || v.find("_lzflfhv") != std::string::npos || v.find("_lzlfkthv") != std::string::npos) {  // 2026-12-02 v1 variants, hd 128
      // [gN_] prefix = query heads per threadgroup (default 4; g2 = GQA ratio 2, 2026-12-09)
      const std::string nm = "lk_f16g_attn_gqa_hd128_g" + std::to_string(s->ownG) + "_" + w;
      s->own[1] = pc.gpu->pipeline(nm);
      s->ownA[1] = pc.gpu->pipeline(nm + "_a", true);
      s->own[0] = nullptr;
    }
    if (v == "rep2qr") {  // replica (hardware loads) + Q in registers in the aligned twin; general = rep2hlv
      s->own[1] = pc.gpu->pipeline("lk_f16g_attn_rep2hlv_hd128");
      s->ownA[1] = pc.gpu->pipeline("lk_f16g_attn_rep2qr_hd128_a");
      s->own[0] = nullptr;
      s->ownSg = 4;
      s->ownG = 1;
      s->ownSd = false;
    }
    if (v == "rep2bk32") {  // replica (hardware loads) with 32-key blocks
      s->own[1] = pc.gpu->pipeline("lk_f16g_attn_rep2bk32_hd128");
      s->ownA[1] = pc.gpu->pipeline("lk_f16g_attn_rep2bk32_hd128_a", true);
      s->own[0] = nullptr;
      s->ownSg = 4;
      s->ownG = 1;
      s->ownSd = false;
    }
    if (v == "rep2sf") {  // replica + raw-score max / scale folded into exp2's fma
      s->own[1] = pc.gpu->pipeline("lk_f16g_attn_rep2sf_hd128");
      s->ownA[1] = pc.gpu->pipeline("lk_f16g_attn_rep2sf_hd128_a", true);
      s->own[0] = nullptr;
      s->ownSg = 4;
      s->ownG = 1;
      s->ownSd = false;
    }
    if (v == "rep2vd") {  // replica, V straight from device in the aligned twin (general = rep2hlv)
      s->own[1] = pc.gpu->pipeline("lk_f16g_attn_rep2hlv_hd128");
      s->ownA[1] = pc.gpu->pipeline("lk_f16g_attn_rep2vd_hd128_a");
      s->own[0] = nullptr;
      s->ownSg = 4;
      s->ownG = 1;
      s->ownSd = false;
    }
    if (v == "rep4") {  // replica + 2 q heads per simdgroup (K / V fragments feed 2 matmuls): 32 tokens x 2 heads
      s->own[1] = pc.gpu->pipeline("lk_f16g_attn_rep4_hd128");
      s->ownA[1] = pc.gpu->pipeline("lk_f16g_attn_rep4_hd128_a", true);
      s->own[0] = nullptr;
      s->ownSg = 4;
      s->ownG = 2;
      s->ownSd = false;
      s->ownTok = 32;
      s->ownGy = 2;
    }
    if (v == "rep3") {  // rep2hlv + lazy rescale + longest-first (2026-12-03)
      s->own[1] = pc.gpu->pipeline("lk_f16g_attn_rep3_hd128");
      s->ownA[1] = pc.gpu->pipeline("lk_f16g_attn_rep3_hd128_a", true);
      s->own[0] = nullptr;
      s->ownSg = 4;
      s->ownG = 1;
      s->ownSd = false;
    }
    if (v == "rep2hlv") {  // + V fragments via simdgroup_load (half) widened in registers
      s->own[1] = pc.gpu->pipeline("lk_f16g_attn_rep2hlv_hd128");
      s->ownA[1] = pc.gpu->pipeline("lk_f16g_attn_rep2hlv_hd128_a", true);
      s->own[0] = nullptr;
      s->ownSg = 4;
      s->ownG = 1;
      s->ownSd = false;
    }
    if (v == "rep2mh") {  // rep2hlv's half fragments filled by per-lane half2 loads from hoisted lane pointers (2026-12-03)
      s->own[1] = pc.gpu->pipeline("lk_f16g_attn_rep2mh_hd128");
      s->ownA[1] = pc.gpu->pipeline("lk_f16g_attn_rep2mh_hd128_a", true);
      s->own[0] = nullptr;
      s->ownSg = 4;
      s->ownG = 1;
      s->ownSd = false;
    }
    if (v == "rep2hl") {  // replica v2 + hardware simdgroup_load Q / K fragments (half)
      s->own[1] = pc.gpu->pipeline("lk_f16g_attn_rep2hl_hd128");
      s->ownA[1] = pc.gpu->pipeline("lk_f16g_attn_rep2hl_hd128_a", true);
      s->own[0] = nullptr;
      s->ownSg = 4;
      s->ownG = 1;
      s->ownSd = false;
    }
    if (v == "rep2") {  // replica v2 (loader mapping, no act branch, finite max; parity plan step 5)
      s->own[1] = pc.gpu->pipeline("lk_f16g_attn_rep2_hd128");
      s->ownA[1] = pc.gpu->pipeline("lk_f16g_attn_rep2_hd128_a", true);
      s->own[0] = nullptr;
      s->ownSg = 4;
      s->ownG = 1;
      s->ownSd = false;
    }
    if (v == "rep") {  // steel-structure replica in own code (parity plan step 5): 1 q head x 32 rows, 4 simdgroups
      s->own[1] = pc.gpu->pipeline("lk_f16g_attn_rep_hd128");
      s->own[0] = nullptr;
      s->ownSg = 4;
      s->ownG = 1;
      s->ownSd = false;
    }
    if (v.rfind("sd_p", 0) == 0) {  // split-D (2026-12-03): sd_p4 / sd_p8 = pairs per threadgroup, hd 128
      const int np = std::atoi(v.c_str() + 4);
      s->own[1] = pc.gpu->pipeline("lk_f16g_attn_sd_hd128_g4_p" + std::to_string(np));
      s->own[0] = nullptr;
      s->ownSg = uint32_t(2 * np);
      s->ownG = 4;
      s->ownSd = true;
    }
    if (v == "db") {  // v2: MFA-style head-dimension blocking, 4 simdgroups = 4 heads x 8 tokens (hd 128 only)
      s->own[1] = pc.gpu->pipeline("lk_f16g_attn_db_hd128_g4");
      s->own[0] = nullptr;
      s->ownSg = 4;
      s->ownG = 4;
    }
    if (v == "dbg_nopv" || v == "dbg_nosm") {  // measurement only (wrong output): time without P V / softmax
      s->own[1] = pc.gpu->pipeline("lk_f16g_attn_gqa_" + v);
      s->ownSg = 8;
      s->ownG = 4;
    }
    if (!s->own[1]) return Status::error("f16.attn_own: no kernel for '" + v + "' (expected sg4, sg8 or sg16)");
    return Status::ok();
  };
  if (std::string v = kernelSetting(pc, "f16.attn_own"); !v.empty() && v != "off") {
    if (v.find(':') != std::string::npos) {  // a rule on keys (pos + t)
      auto r = parseTuneRule(v);
      if (!r) {
        delete s;
        return Status::error("f16.attn_own: " + r.status().message());
      }
      s->ownRule = std::move(*r);
      s->ownHasRule = true;
      for (size_t i = 0; i <= s->ownRule.steps.size(); ++i) {
        const std::string& c = i < s->ownRule.steps.size() ? s->ownRule.steps[i].second : s->ownRule.otherwise;
        if (c == "off" || s->ownVariants.count(c)) continue;
        if (Status st = cfgOwn(c); !st.isOk()) {
          delete s;
          return st;
        }
        GqaState::OwnVariant ov;
        for (int h = 0; h < 2; ++h) ov.pso[h] = s->own[h], ov.psoA[h] = s->ownA[h];
        ov.sg = s->ownSg, ov.g = s->ownG, ov.sd = s->ownSd, ov.tok = s->ownTok, ov.gy = s->ownGy;
        s->ownVariants[c] = ov;
      }
      if (std::string rv = kernelSetting(pc, "f16.attn_own_rows"); !rv.empty()) {
        auto rr = parseTuneRule(rv);
        if (!rr) {
          delete s;
          return Status::error("f16.attn_own_rows: " + rr.status().message());
        }
        s->ownRowsRule = std::move(*rr);
        s->ownHasRowsRule = true;
        for (size_t i = 0; i <= s->ownRowsRule.steps.size(); ++i) {
          const std::string& c = i < s->ownRowsRule.steps.size() ? s->ownRowsRule.steps[i].second : s->ownRowsRule.otherwise;
          if (c == "keys" || c == "off" || s->ownVariants.count(c)) continue;
          if (Status st = cfgOwn(c); !st.isOk()) {
            delete s;
            return st;
          }
          GqaState::OwnVariant ov;
          for (int h = 0; h < 2; ++h) ov.pso[h] = s->own[h], ov.psoA[h] = s->ownA[h];
          ov.sg = s->ownSg, ov.g = s->ownG, ov.sd = s->ownSd, ov.tok = s->ownTok, ov.gy = s->ownGy;
          s->ownVariants[c] = ov;
        }
      }
      s->own[0] = s->own[1] = s->ownA[0] = s->ownA[1] = nullptr;  // dispatch goes through the rule
    } else if (Status st = cfgOwn(v); !st.isOk()) {
      delete s;
      return st;
    }
    s->ownMaxT = u32(std::strtoul(kernelSetting(pc, "f16.attn_own_max_t", "0").c_str(), nullptr, 10));
  }
  if (std::string v = kernelSetting(pc, "f16.attn_prefill_nsg"); !v.empty()) {
    auto rule = parseTuneRule(v);
    if (!rule) {
      delete s;
      return Status::error("f16.attn_prefill_nsg: bad rule '" + v + "'");
    }
    s->nsgRule = std::move(*rule);
    s->hasNsgRule = true;
  }
  // Mac defaults (2026-11-29 microbench, alternating arms, 8B + 1B shapes at pos 1200..8000): rows for T <= 8 (8B pos 8000
  // T = 2 / 4 / 8: -84 / -74 / -58 %), the key-split flash for T <= 64 on caches of >= 32 T + 1024 keys (8B pos 8000
  // T = 16 / 32 / 48: -44 / -39 / -20 %; shorter caches lose). iPhone: off until its A/B (the tensor-op path).
#if TARGET_OS_IPHONE
  const char* kSmallTRows = "0";
  const char* kSplitFlash = "0";
#else
  const char* kSmallTRows = "8";
  const char* kSplitFlash = "64";
#endif
  s->splitFlashMaxT = u32(std::strtoul(kernelSetting(pc, "f16.attn_split_flash_max_t", kSplitFlash).c_str(), nullptr, 10));
  for (int h = 0; h < 2 && s->splitFlashMaxT; ++h)
    if (!(s->splitFlash[h] = pc.gpu->pipeline(std::string("lk_f16o_attn_gqa_split_kv_hd") + hds[h]))) s->splitFlashMaxT = 0;
  s->smallTRows = std::min<uint32_t>(32, u32(std::strtoul(kernelSetting(pc, "f16.attn_small_t_rows", kSmallTRows).c_str(), nullptr, 10)));
  s->hdSplit = kernelSetting(pc, "f16.attn_hd_split", "0") == "1";
  s->usePair = kernelSetting(pc, "f16.attn_gqa_pair", "0") == "1";
  // Tensor-op prefill attention: the _nax fragment layout, valid on Apple10+ only (refused elsewhere: wrong results).
  // Default there (2026-11-10, iPhone: prefill 300 / 30 s −8.1 / −1.8 %; device kernel + model tests).
  if (kernelSetting(pc, "f16.attn_tensor", "1") == "1" && pc.gpu->device()->supportsFamily(MTL::GPUFamilyApple10))
    for (int h = 0; h < 2; ++h)
    {
      // f16.attn_tensor_variant (KB = 32 only): bit 1 pointer advance, 2 lazy rescale, 4 folded scale (f16_tensor.metal)
      // default 7 (iPhone A/B 2026-11-29, Llama 1B T = 2048 at pos 0 / 2048 / 4096 / 6144: -4.7 / -6.8 / -12.4 / -9.4 %;
      // order 7 >= 3 > 5 > 1 > 0 at every position; device tests vs float64 green)
      const std::string tv = kernelSetting(pc, "f16.attn_tensor_variant", "7");
      const bool kb64 = kernelSetting(pc, "f16.attn_tensor_kb", "32") == "64";
      std::string name = kb64 ? "lk_f16t_attn_gqa_nax_kb64_hd" : "lk_f16t_attn_gqa_nax_hd";
      if (!kb64 && tv.size() == 1 && tv[0] >= '1' && tv[0] <= '7') name = "lk_f16t_attn_gqa_nax_v" + tv + "_hd";
      if (!kb64 && tv == "15") name = "lk_f16t_attn_gqa_nax_v15_hd";
      if (!kb64 && tv == "23") name = "lk_f16t_attn_gqa_nax_v23_hd";
      if (!kb64 && tv == "519") name = "lk_f16t_attn_gqa_nax_v519_hd";
      if (!kb64 && tv == "1031") name = "lk_f16t_attn_gqa_nax_v1031_hd";
      if (!kb64 && (tv == "4103" || tv == "8199" || tv == "16391" || tv == "20487") && h == 0)  // ablations (2026-12-08)
        name = "lk_f16t_attn_gqa_nax_v" + tv + "_hd";  // head-major KV timing experiment (2026-12-07)  // v7 + lockstep barriers (2026-12-03)
      if (!kb64 && (tv == "135" || tv == "263" || tv == "391")) name = "lk_f16t_attn_gqa_nax_v" + tv + "_hd";  // measurement-only time split
      if (!kb64 && (tv == "39" || tv == "103" || tv == "71")) name = "lk_f16t_attn_gqa_nax_v" + tv + "_hd";  // float P / fence  // + vector K / V fragment loads, 2026-12-03  // + relaxed-precision matmuls (MLX nax's), 2026-12-03
      s->tensor[h] = pc.gpu->pipeline(name + hds[h]);
      // the compile-time aligned twin (variant 7 only): chosen per call when the key blocks fit the cache
      if (!kb64 && tv == "7" && kernelSetting(pc, "f16.attn_tensor_aligned", "1") == "1")
        s->tensorA[h] = pc.gpu->pipeline("lk_f16t_attn_gqa_nax_v7a_hd" + std::string(hds[h]), true);
      if (!kb64 && (tv == "2097159" || tv == "65543" || tv == "2055") && h == 1) {  // hd 128 experiments (2026-12-10): two-chain Q K^T / K prefetch / pipelined
        s->tensor[h] = pc.gpu->pipeline("lk_f16t_attn_gqa_nax_v" + tv + "_hd128");
        if (kernelSetting(pc, "f16.attn_tensor_aligned", "1") == "1")
          s->tensorA[h] = pc.gpu->pipeline("lk_f16t_attn_gqa_nax_v" + tv + "a_hd128", true);
      }
      if (!kb64 && (tv == "65543" || tv == "66567" || tv == "131591" || tv == "1047" || tv == "262151" || tv == "524295" || tv == "786439") && h == 0) {  // K register prefetch (+ head-major 66567), 2026-12-08
        s->tensor[h] = pc.gpu->pipeline("lk_f16t_attn_gqa_nax_v" + tv + "_hd64");
        if (kernelSetting(pc, "f16.attn_tensor_aligned", "1") == "1")
          s->tensorA[h] = pc.gpu->pipeline("lk_f16t_attn_gqa_nax_v" + tv + "a_hd64", true);
      }
      if (!kb64 && (tv == "blk" || tv == "blkp" || tv == "blkq" || tv == "blkpq" || tv == "blkpqv" || tv == "blkpqw" || tv == "blkpqh" || tv == "blkpqf") && h == 0) {  // block-uniform kernel (MLX attention_nax's loop design), 2026-12-08; q = one big Q K^T op; v = one big P V op (2026-12-09)
        const std::string b = tv.substr(3);
        s->tensor[h] = pc.gpu->pipeline("lk_f16t_attn_blk_nax" + (b.empty() ? std::string() : "_" + b) + "_hd64");
        if (kernelSetting(pc, "f16.attn_tensor_aligned", "1") == "1")
          s->tensorA[h] = pc.gpu->pipeline("lk_f16t_attn_blk_nax_" + b + "a_hd64", true);
      }
      if (!kb64 && tv == "b64" && h == 0)  // 64-key block-uniform kernel (2026-12-09); no aligned twin (the host's
        s->tensor[h] = pc.gpu->pipeline("lk_f16t_attn_b64_nax_hd64");  // (pos + t) % 32 rule does not cover 64-key blocks)
      if (!kb64 && tv == "blkpqf" && h == 1) {  // blkpqf at hd 128 (2026-12-10, Qwen3-ASR LM on the iPhone)
        s->tensor[h] = pc.gpu->pipeline("lk_f16t_attn_blk_nax_pqf_hd128");
        if (kernelSetting(pc, "f16.attn_tensor_aligned", "1") == "1")
          s->tensorA[h] = pc.gpu->pipeline("lk_f16t_attn_blk_nax_pqfa_hd128", true);
      } else
      if (!kb64 && (tv.rfind("blk", 0) == 0 || tv == "b64") && h != 0) {  // the other block-uniform kernels are hd 64 only: other head dims keep v7
        s->tensor[h] = pc.gpu->pipeline("lk_f16t_attn_gqa_nax_v7_hd" + std::string(hds[h]));
        if (kernelSetting(pc, "f16.attn_tensor_aligned", "1") == "1")
          s->tensorA[h] = pc.gpu->pipeline("lk_f16t_attn_gqa_nax_v7a_hd" + std::string(hds[h]), true);
      }
      if (!kb64 && tv == "2055" && h == 0) {  // FA3-style pipelined Q K^T (2026-12-08), hd 64
        s->tensor[h] = pc.gpu->pipeline("lk_f16t_attn_gqa_nax_v2055_hd64");
        if (kernelSetting(pc, "f16.attn_tensor_aligned", "1") == "1")
          s->tensorA[h] = pc.gpu->pipeline("lk_f16t_attn_gqa_nax_v2055a_hd64", true);
      }
      if (!kb64 && tv == "1031" && h == 0 && kernelSetting(pc, "f16.attn_tensor_aligned", "1") == "1")
        s->tensorA[h] = pc.gpu->pipeline("lk_f16t_attn_gqa_nax_v1031a_hd64", true);  // head-major + aligned (timing)
    }
  if (std::string u = kernelSetting(pc, "f16.attn_tensor_variant_unaligned", ""); !u.empty() && s->tensor[0]) {
    if (u.size() != 1 || u[0] < '1' || u[0] > '7') return Status::error("f16.attn_tensor_variant_unaligned: 1..7");
    for (int h = 0; h < 2; ++h)
      if (!(s->tensorU[h] = pc.gpu->pipeline("lk_f16t_attn_gqa_nax_v" + u + "_hd" + std::string(hds[h]))))
        return Status::error("missing lk_f16t_attn_gqa_nax_v" + u + "_hd*");
  }
  if (std::string v = kernelSetting(pc, "f16.attn_xpack_max_t"); !v.empty() && v != "0" &&
      pc.gpu->device()->supportsFamily(MTL::GPUFamilyApple10)) {
    s->xpackMaxT = u32(std::strtoul(v.c_str(), nullptr, 10));
    for (int h = 0; h < 2; ++h) {
      s->tensorX[h] = pc.gpu->pipeline("lk_f16t_attn_gqa_nax_v7x4_hd" + std::string(hds[h]));
      s->tensorXA[h] = pc.gpu->pipeline("lk_f16t_attn_gqa_nax_v7x4a_hd" + std::string(hds[h]), true);
    }
  }
  // f16.attn_tensor_xpack = 4 (2026-12-01, L8.23): variant 7 with the threadgroup's simdgroups = the 4 q heads of a kv head
  if (s->tensor[0] && kernelSetting(pc, "f16.attn_tensor_xpack", "1") == "4")
    for (int h = 0; h < 2; ++h) {
      s->tensor[h] = pc.gpu->pipeline((kernelSetting(pc, "f16.attn_tensor_variant", "7") == "15" ? "lk_f16t_attn_gqa_nax_v15x4_hd"
                                                                                                 : "lk_f16t_attn_gqa_nax_v7x4_hd") +
                                      std::string(hds[h]));
      s->tensorA[h] = pc.gpu->pipeline("lk_f16t_attn_gqa_nax_v7x4a_hd" + std::string(hds[h]), true);
      s->tensorXp = 4;
    }
  // f16.attn_tensor_gqa2: 1 = 2 q heads per simdgroup (V 0); v7 = with variant 7; r = variant 7 + Q re-read per KV block
  // (2026-12-03, frees the resident Q registers that made G = 2 spill)
  if (std::string g2 = kernelSetting(pc, "f16.attn_tensor_gqa2", "0"); s->tensor[0] && g2 != "0") {
    const std::string nm = g2 == "r" ? "gqa2r" : g2 == "v7" ? "gqa2v7" : "gqa2";
    for (int h = 0; h < 2; ++h) s->tensor2[h] = pc.gpu->pipeline("lk_f16t_attn_" + nm + "_nax_hd" + hds[h]);
  }
  // f16.attn_tensor_qr = 1 (2026-12-03): one q head per simdgroup, variant 7, Q re-read per KV block (lk_..._v7r)
  if (s->tensor[0] && kernelSetting(pc, "f16.attn_tensor_qr", "0") == "1")
    for (int h = 0; h < 2; ++h) s->tensor[h] = pc.gpu->pipeline("lk_f16t_attn_gqa_nax_v7r_hd" + std::string(hds[h]));
  if (std::string v = kernelSetting(pc, "f16.attn_tensor_sg"); !v.empty()) {
    const long n = std::strtol(v.c_str(), nullptr, 10);
    if (n == 1 || n == 2 || n == 4 || n == 8) s->tensorSg = uint32_t(n);
  }
  // f16.attn_blk_sg (2026-12-09): simdgroups per threadgroup for the hd-64 block-uniform kernels (f16.attn_tensor_variant
  // blk*); 4 beat 8 at 2048 @ 2048 / 4096 / 6144 on the iPhone. Other head dims keep f16.attn_tensor_sg (v7).
  for (int h = 0; h < 2; ++h) s->tensorSgH[h] = s->tensorSg;
  // f16.attn_tensor_sg_short = "R:N" (2026-12-11, iPhone qlmattn 98-165 rows: sg 8 = one 128-row threadgroup per head =
  // 16 threadgroups; sg 4 (MLX's bq 64 tile) -7..-13 %, sg 8 stays best at >= 281): calls with t <= R use N simdgroups
  if (std::string v = kernelSetting(pc, "f16.attn_tensor_sg_short", ""); !v.empty()) {
    const size_t c = v.find(':');
    const long r = std::strtol(v.c_str(), nullptr, 10), n = c == std::string::npos ? 0 : std::strtol(v.c_str() + c + 1, nullptr, 10);
    if (r > 0 && (n == 1 || n == 2 || n == 4 || n == 8)) s->sgShortRows = uint32_t(r), s->sgShort = uint32_t(n);
  }
  if (kernelSetting(pc, "f16.attn_tensor_variant", "7").rfind("blk", 0) == 0) {
    const long n = std::strtol(kernelSetting(pc, "f16.attn_blk_sg", "4").c_str(), nullptr, 10);
    if (n == 1 || n == 2 || n == 4 || n == 8) s->tensorSgH[0] = uint32_t(n);
    if (std::string v = kernelSetting(pc, "f16.attn_blk_small", ""); !v.empty()) {
      const size_t d = v.find('-'), c = v.find(':');
      if (d == std::string::npos || c == std::string::npos || c < d) {
        delete s;
        return Status::error("f16.attn_blk_small: expected a-b:sg, got '" + v + "'");
      }
      s->blkSmallLo = u32(std::strtoul(v.c_str(), nullptr, 10));
      s->blkSmallHi = u32(std::strtoul(v.c_str() + d + 1, nullptr, 10));
      const uint32_t g = u32(std::strtoul(v.c_str() + c + 1, nullptr, 10));
      s->blkSmallSg = g == 1 || g == 2 || g == 4 || g == 8 ? g : 1;
    }
  }
  for (int h = 0; h < 2 && s->usePair; ++h)
    if (!(s->pair[h] = pc.gpu->pipeline(std::string("lk_f16o_attn_gqa_pair_hd") + hds[h]))) s->usePair = false;  // opt-in: no Mac gain (2026-11-10), iPhone A/B open
  if (s->hdSplit && !(s->split128 = pc.gpu->pipeline("lk_f16o_attn_gqa_split_hd128"))) {
    delete s;
    return Status::error("missing lk_f16o_attn_gqa_split_hd128");
  }
  if (std::string v = kernelSetting(pc, "f16.attn_keys_per_split"); !v.empty()) {
    // a key count (0 = auto) or a tune rule on keys ("keys<=1024:128; *:0", docs/autotuning.md)
    auto rule = parseTuneRule(v);
    bool ok = rule.isOk();
    for (size_t i = 0; ok && i <= rule->steps.size(); ++i) {
      const std::string& c = i < rule->steps.size() ? rule->steps[i].second : rule->otherwise;
      char* e = nullptr;
      const long kps = std::strtol(c.c_str(), &e, 10);
      ok = !c.empty() && e && !*e && kps >= 0 && kps <= (1 << 20);
    }
    if (!ok) {
      delete s;
      return Status::error("f16.attn_keys_per_split: expected a key count (0 = auto) or a rule of them, got '" + v + "'");
    }
    s->kpsRule = std::move(*rule);
    s->keysPerSplit = uint32_t(std::strtol(s->kpsRule.otherwise.c_str(), nullptr, 10));
  }
  s->posFree = kernelSetting(pc, "f16.attn_decode_pos_free", "0") == "1";
  if (std::string v = kernelSetting(pc, "f16.attn_decode_nsg", "8"); v == "4" || v == "8") {
    s->decodeNsg = uint32_t(std::stoul(v));
  } else {
    delete s;
    return Status::error("f16.attn_decode_nsg: expected 4 or 8, got '" + v + "'");
  }
  *state = s;
  return Status::ok();
}
void destroyOptGqa(void* p) { delete static_cast<GqaState*>(p); }

// Grows an op-owned scratch buffer to `need` bytes (sizes are static per op, so this happens on the first call).
bool ensureScratch(GpuContext& g, void*& mem, MTL::Buffer*& buf, size_t& bytes, size_t need) {
  if (bytes >= need) return true;
  if (buf) {
    g.commitAndWait();
    g.releaseBuffer(buf);
    free(mem);
    buf = nullptr;
    mem = nullptr;
    bytes = 0;
  }
  need = (need + 16383) / 16384 * 16384;
  if (posix_memalign(&mem, 16384, need) != 0) {
    mem = nullptr;
    return false;
  }
  buf = g.wrapNoCopy(mem, need);
  bytes = need;
  return true;
}

void runOptGqa(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], cap = a.ints[2], pos = readI64(a, 3);
  if (pos < 0 || pos + t > cap) {
    ctx.error = "attention_gqa_opt_f16_gpu: pos + T exceeds the cache";
    return;
  }
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  auto* s = const_cast<GqaState*>(static_cast<const GqaState*>(a.state));
  // ints: q(T, Cq) kc(P, W) vc(P, W) pos(1) out(T, Cq) part(S) (scratch), then kv_heads, q_heads
  const uint32_t kvHeads = u32(a.ints[10]), qHeads = u32(a.ints[11]), hd = u32(a.ints[1]) / qHeads;
  const int hi = hd == 64 ? 0 : 1;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  // Small T on a long cache (warm turns, speculative verify): T rows of the key-split decode (row r at pos + r), splits
  // chosen so T x splits <= 32 (the partials scratch); the flash kernel has no key split, so at T = 16, pos 8000 it ran
  // 33 MB of K / V per layer at ~18 GB/s (2026-11-29 microbench; MLX sdpa_vector_2pass for qL <= 8, llama.cpp vec for
  // ne01 < 20).
  if (t > 1 && t <= s->smallTRows && !s->posFree) {
    const uint32_t nmax = u32(pos + t);
    const uint32_t splits = std::max<uint32_t>(1, std::min<uint32_t>(std::min<uint32_t>(kAutoMaxSplits, (nmax + 127) / 128),
                                                                     kOptMaxSplits / u32(t)));
    if (uint64_t(a.ints[9]) < uint64_t(t) * qHeads * splits * (hd + 4)) {
      ctx.error = "attention_gqa_opt_f16_gpu: partials scratch too small (small-T rows)";
      return;
    }
    struct {
      uint32_t qHeads, kvHeads, cap, splits, chunk;
      float scale;
    } p{qHeads, kvHeads, u32(cap), splits, (nmax + splits - 1) / splits, scale};
    const uint32_t grp = qHeads / kvHeads;
    const uint32_t G = s->fullGqa && grp <= 4 && 32 * s->decodeNsg >= 32 * grp ? grp : (grp % 2 == 0 ? 2 : 1);
    g.beginDispatch();
    for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
    bindArg(g, 4, a, 5);
    g.bindParams(5, &p, sizeof p);
    g.dispatchThreadgroups(s->decode[hi][G - 1], qHeads / G, splits, u32(t), 32 * s->decodeNsg, 1, 1);
    g.beginDispatch();
    bindArg(g, 0, a, 5);
    bindArg(g, 1, a, 4);
    g.bindParams(2, &p, sizeof p);
    g.dispatchThreadgroups(s->combine[hi], qHeads, u32(t), 1, 32, 1, 1);
    g.addWork(4.0 * double(t) * double(pos + (t + 1) / 2) * double(hd) * double(qHeads));
    return;
  }
  // Key-split flash (T in (smallTRows, splitFlashMaxT]): the flash kernel's grid is query blocks x heads, too few
  // threadgroups to stream a long cache at small T; splits of >= 256 keys (multiples of 32), as many as the partials
  // scratch holds (T x q_heads x splits x (HD + 4) floats), <= 16. Falls back to the flash kernel when < 2 fit (a graph
  // compiled before the scratch grew) or the cache is short.
  if (t > 1 && u32(t) <= s->splitFlashMaxT && !s->posFree && uint64_t(pos + t) >= 32 * uint64_t(t) + 1024) {
    const uint64_t nmax = uint64_t(pos + t);
    const uint64_t fit = uint64_t(a.ints[9]) / (uint64_t(t) * qHeads * (hd + 4));
    const uint32_t splits = u32(std::min<uint64_t>({16, fit, (nmax + 255) / 256}));
    if (splits >= 2) {
      const uint32_t chunk = u32(((nmax + splits - 1) / splits + 31) / 32 * 32);
      struct {
        uint32_t t, qHeads, kvHeads, cap, splits, chunk;
        float scale;
      } p{u32(t), qHeads, kvHeads, u32(cap), splits, chunk, scale};
      struct {
        uint32_t qHeads, kvHeads, cap, splits, chunk;
        float scale;
      } pc2{qHeads, kvHeads, u32(cap), splits, chunk, scale};
      const uint32_t nsg = 4, rows = 8 * nsg;
      g.beginDispatch();
      for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
      bindArg(g, 4, a, 5);
      g.bindParams(5, &p, sizeof p);
      g.dispatchThreadgroups(s->splitFlash[hi], (u32(t) + rows - 1) / rows, qHeads, splits, 32 * nsg, 1, 1);
      g.beginDispatch();
      bindArg(g, 0, a, 5);
      bindArg(g, 1, a, 4);
      g.bindParams(2, &pc2, sizeof pc2);
      g.dispatchThreadgroups(s->combine[hi], qHeads, u32(t), 1, 32, 1, 1);
      g.addWork(4.0 * double(t) * double(pos + (t + 1) / 2) * double(hd) * double(qHeads));
      return;
    }
  }
  if (t > 1) {
    struct {
      uint32_t t, qHeads, kvHeads, cap;
      float scale;
    } p{u32(t), qHeads, kvHeads, u32(cap), scale};
    // 32-row query blocks by default (8 simdgroups: T = 2048 at pos 13570 60.4 vs 45.7 ms); f16.attn_prefill_nsg
    // (lko_flash path only: 1 / 2 / 4 / 8)
    uint32_t nsg = 4;
    if (s->hasNsgRule) {
      const std::string c = s->nsgRule.pick(t);
      const uint32_t v = u32(std::strtoul(c.c_str(), nullptr, 10));
      if (v == 1 || v == 2 || v == 4 || v == 8) nsg = v;
    }
    const uint32_t rows = 8 * nsg;
    g.beginDispatch();
    for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
    g.bindParams(5, &p, sizeof p);
    const bool blkSmall = hi == 0 && s->tensor[hi] && u32(t) >= s->blkSmallLo && u32(t) <= s->blkSmallHi;
    if (s->tensorX[hi] && u32(t) <= s->xpackMaxT && qHeads % 4 == 0 && !blkSmall) {  // f16.attn_xpack_max_t: 4 heads packed, 8 sg
      const uint32_t rows = 16 * 8 / 4;
      g.dispatchThreadgroups(s->tensorXA[hi] && (pos + t) % 32 == 0 ? s->tensorXA[hi] : s->tensorX[hi], (u32(t) + rows - 1) / rows,
                             qHeads / 4, 1, 32 * 8, 1, 1);
    } else if (s->tensor2[hi] && (qHeads / kvHeads) % 2 == 0)  // both q heads of a kv head per simdgroup
      g.dispatchThreadgroups(s->tensor2[hi], (u32(t) + 16 * s->tensorSg - 1) / (16 * s->tensorSg), qHeads / 2, 1,
                             32 * s->tensorSg, 1, 1);
    else if (s->tensor[hi])  // f16.attn_tensor_sg simdgroups x 16 query rows
      // aligned twin only when the keys end on a block boundary: every loaded row is a written key (rows past pos + t
      // may hold garbage / NaN, and 0 * NaN in P V is NaN even with the score masked; MLX's align_K: kL % bk == 0)
    {
      const uint32_t xp = s->tensorXp > 1 && qHeads % s->tensorXp == 0 && s->tensorSg >= s->tensorXp ? s->tensorXp : 1;
      if (xp == 1 && s->tensorXp > 1) {  // packed pipelines need whole head groups: fall back is not compiled; refuse
        ctx.error = "f16.attn_tensor_xpack: q_heads % 4 / attn_tensor_sg >= 4 required";
        return;
      }
      const uint32_t sgh = blkSmall ? s->blkSmallSg
                           : xp == 1 ? (s->sgShort && u32(t) <= s->sgShortRows ? s->sgShort : s->tensorSgH[hi])
                                     : s->tensorSg;
      const uint32_t rows = 16 * sgh / xp;  // query rows per threadgroup per head
      const bool aligned = (pos + t) % 32 == 0 || s->keysPadded;
      g.dispatchThreadgroups(s->tensorA[hi] && aligned ? s->tensorA[hi] : !aligned && s->tensorU[hi] && xp == 1 && !blkSmall ? s->tensorU[hi] : s->tensor[hi],
                             (u32(t) + rows - 1) / rows, qHeads / xp, 1, 32 * sgh, 1, 1);
    }
    else if (s->usePair && (qHeads / kvHeads) % 2 == 0)  // 2 x nsg simdgroups: both q heads of a kv head
      g.dispatchThreadgroups(s->pair[hi], (u32(t) + rows - 1) / rows, qHeads / 2, 1, 2 * 32 * nsg, 1, 1);
    else if (s->hdSplit && hi == 1)  // 8 simdgroups: 4 blocks of 8 rows x 2 head-dim halves (32 rows per threadgroup)
      g.dispatchThreadgroups(s->split128, (u32(t) + rows - 1) / rows, qHeads, 1, 256, 1, 1);
    else if ((s->own[hi] || s->ownHasRule) && qHeads % kvHeads == 0 && (s->ownMaxT == 0 || u32(t) <= s->ownMaxT) &&
             [&] {  // f16.attn_own (+ _max_t; a rule on keys picks the variant per call, 2026-12-03)
               MTL::ComputePipelineState *ps = s->own[hi], *pa = s->ownA[hi];
               uint32_t sgn = s->ownSg, gg = s->ownG, tk = s->ownTok, gy = s->ownGy;
               bool sd = s->ownSd;
               if (s->ownHasRule) {
                 std::string c = s->ownHasRowsRule ? s->ownRowsRule.pick(int(t)) : std::string("keys");
                 if (c == "keys") c = s->ownRule.pick(int(pos + t));
                 auto it = s->ownVariants.find(c);
                 if (it == s->ownVariants.end()) return false;  // "off" for these keys: the next path
                 ps = it->second.pso[hi], pa = it->second.psoA[hi], sgn = it->second.sg, gg = it->second.g, sd = it->second.sd;
                 tk = it->second.tok, gy = it->second.gy;
               }
               if (!ps) return false;
               // 2026-12-09 (Qwen3-ASR 16 / 8 heads): the gate is per variant. g4 kernels take the kv head from the
               // threadgroup (kvh = tid.y: one GQA group of 4 per threadgroup), so they need q_heads == 4 * kv_heads;
               // the others index kvh = qh / (q_heads / kv_heads) and need only whole head groups per grid row
               if (gg == 4 ? qHeads != 4 * kvHeads : qHeads % (gy ? gy : gg) != 0) return false;
               const uint32_t tok = tk ? tk : (sd ? 4 : 8) * sgn / gg;  // split-D: 2 simdgroups per 8 rows
               if (gy) gg = gy;
               // aligned twins: keys fill whole blocks AND the chunk fills whole 32-row query tiles (2026-12-03: the QR
               // replica loads Q as full 8-row hardware tiles)
               g.dispatchThreadgroups(pa && (pos + t) % 32 == 0 && t % 32 == 0 ? pa : ps, (u32(t) + tok - 1) / tok, qHeads / gg, 1, 32 * sgn,
                                      1, 1);
               return true;
             }()) {
    }
    else
      g.dispatchThreadgroups(s->useFlash2 ? s->flash2.at(s->flash2Rule.pick(pos + t))[hi] : s->flash[hi],
                             (u32(t) + rows - 1) / rows, qHeads, 1, 32 * nsg, 1, 1);
    g.addWork(4.0 * double(t) * double(pos + (t + 1) / 2) * double(hd) * double(qHeads));  // causal QK + PV
    return;
  }
  const uint32_t n = s->posFree ? u32(cap) : u32(pos) + 1;  // posFree: sized for the capacity, chunk on the GPU
  // keysPerSplit 0 (default, "auto"; 2026-11-10 in-model tunes): ceil(n / 128) splits up to 16 (C = 480: 4; C >= 2048:
  // 16, i.e. 1k keys per split at C = 15600); a fixed size (f16.attn_keys_per_split) keeps the old rule (max 32).
  const bool shortN = !s->posFree && s->shortKeys && n <= s->shortKeys;
  const uint32_t kps = s->kpsRule.constant() ? s->keysPerSplit
                                             : uint32_t(std::strtol(s->kpsRule.pick(n).c_str(), nullptr, 10));
  const uint32_t splits = shortN ? 1
                          : kps == 0
                              ? std::min<uint32_t>(kAutoMaxSplits, std::max<uint32_t>(1, (n + 127) / 128))
                              : std::min(kOptMaxSplits, std::max<uint32_t>(1, (n + kps - 1) / kps));
  const uint32_t chunk = s->posFree ? 0 : (n + splits - 1) / splits;
  if (uint64_t(a.ints[9]) < uint64_t(qHeads) * kOptMaxSplits * (hd + 4)) {
    ctx.error = "attention_gqa_opt_f16_gpu: partials scratch too small";
    return;
  }
  struct {
    uint32_t qHeads, kvHeads, cap, splits, chunk;
    float scale;
  } p{qHeads, kvHeads, u32(cap), splits, chunk, scale};
  const uint32_t grp = qHeads / kvHeads;
  const uint32_t G = shortN ? 1 : s->fullGqa && grp <= 4 && 32 * s->decodeNsg >= 32 * grp ? grp : (grp % 2 == 0 ? 2 : 1);
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  bindArg(g, 4, a, 5);  // the partials (scratch result)
  g.bindParams(5, &p, sizeof p);
  const bool tr = s->trMinKeys && n >= s->trMinKeys;
  g.dispatchThreadgroups(tr ? s->decodeTr[hi][G - 1] : s->decode[hi][G - 1], qHeads / G, splits, 1,
                         32 * s->decodeNsg, 1, 1);
  g.beginDispatch();  // a later dispatch of the kernel: barrier by default
  bindArg(g, 0, a, 5);
  bindArg(g, 1, a, 4);
  g.bindParams(2, &p, sizeof p);
  g.dispatchThreadgroups(s->combine[hi], qHeads, 1, 1, 32, 1, 1);
}


// attention_qkv_opt: qknorm_rope_kv_opt + attention_gqa_opt as one op (I4.48). ptrs qkv, qg, kg, pos, kc, vc, out,
// q (scratch), part (scratch). ints qkv(T, C) qg(128) kg(128) pos(1) kc(P, W) vc(P, W) out(T, Cq) q(T, Cq) part(S),
// kv_heads, q_heads; floats eps, theta. T > 1 (or head dim != 128): the two kernels as before (q through the scratch);
// T = 1: lk_f16o_attn_decode_qkr (QK-norm + RoPE + the KV write in the attention prologue) + the combine, one dispatch
// fewer per layer (bound measured -1.7..-2.3 % of a decode step).
struct AttnQkvState {
  PsoState qkr{nullptr};
  void* gqa = nullptr;                            // GqaState (prepareOptGqa)
  MTL::ComputePipelineState* fused[2] = {};       // [G 1 / 2], hd 128
  bool fuse = true;                               // f16.attn_fuse_qkr (default 1)
  bool padKeys = false;                           // f16.attn_pad_keys
};
Status prepareAttnQkv(PrepareCtx& pc, const Op& op, void** state) {
  auto* s = new AttnQkvState();
  s->qkr.pso = pc.gpu->pipeline("lk_f16o_qknorm_rope_kv");
  Status st = s->qkr.pso ? prepareOptGqa(pc, op, &s->gqa) : Status::error("missing lk_f16o_qknorm_rope_kv");
  s->fuse = kernelSetting(pc, "f16.attn_fuse_qkr", "1") != "0";
  s->padKeys = kernelSetting(pc, "f16.attn_pad_keys", "0") == "1";
  for (int gi = 0; gi < 2 && st.isOk(); ++gi)
    if (!(s->fused[gi] = pc.gpu->pipeline("lk_f16o_attn_decode_qkr_hd128_g" + std::to_string(gi + 1))))
      st = Status::error("missing lk_f16o_attn_decode_qkr_hd128_g" + std::to_string(gi + 1));
  if (!st.isOk()) {
    if (s->gqa) destroyOptGqa(s->gqa);
    delete s;
    return st;
  }
  *state = s;
  return Status::ok();
}
// attention_rope_kv_opt (Llama 3): rope_kv_opt + attention_gqa_opt. ptrs qkv, inv_freq, pos, kc, vc, out, q (scratch),
// part (scratch). ints qkv(T, C) inv(H2) pos(1) kc(P, W) vc(P, W) out(T, Cq) q(T, Cq) part(S), kv_heads, q_heads.
// T = 1, head dim 128: lk_f16o_attn_decode_rkv_hd128_g<G> (RoPE + the KV write in the attention prologue) + combine.
struct AttnRkvState {
  void* rkv = nullptr;                       // RkvPsos (prepareRkv)
  void* gqa = nullptr;                       // GqaState (prepareOptGqa)
  MTL::ComputePipelineState* fused[4] = {};    // [G 1 .. 4], head dim 128
  MTL::ComputePipelineState* fused64[4] = {};  // head dim 64 (2026-11-29, the Llama 3.2 1B decode)
  MTL::ComputePipelineState* fusedTr[2][4] = {};  // [hd 64 / 128]: transpose-reduce loop (f16.attn_decode_tr)
  bool fuse = true;
};
Status prepareAttnRkv(PrepareCtx& pc, const Op& op, void** state) {
  auto* s = new AttnRkvState();
  Status st = prepareRkv(pc, op, &s->rkv);
  if (st.isOk()) st = prepareOptGqa(pc, op, &s->gqa);
  s->fuse = kernelSetting(pc, "f16.attn_fuse_qkr", "1") != "0";
  for (int gi = 0; gi < 4 && st.isOk(); ++gi)
    if (!(s->fused[gi] = pc.gpu->pipeline("lk_f16o_attn_decode_rkv_hd128_g" + std::to_string(gi + 1))) ||
        !(s->fused64[gi] = pc.gpu->pipeline("lk_f16o_attn_decode_rkv_hd64_g" + std::to_string(gi + 1))))
      st = Status::error("missing lk_f16o_attn_decode_rkv_hd{64,128}_g" + std::to_string(gi + 1));
  if (st.isOk() && static_cast<GqaState*>(s->gqa)->trMinKeys)
    for (int h = 0; h < 2 && st.isOk(); ++h)
      for (int gi = 0; gi < 4 && st.isOk(); ++gi)
        if (!(s->fusedTr[h][gi] = pc.gpu->pipeline(std::string("lk_f16o_attn_decode_rkv_tr_hd") + (h ? "128" : "64") +
                                                   "_g" + std::to_string(gi + 1))))
          st = Status::error("missing lk_f16o_attn_decode_rkv_tr kernels");
  if (!st.isOk()) {
    if (s->rkv) destroyRkv(s->rkv);
    if (s->gqa) destroyOptGqa(s->gqa);
    delete s;
    return st;
  }
  *state = s;
  return Status::ok();
}
void destroyAttnRkv(void* p) {
  auto* s = static_cast<AttnRkvState*>(p);
  if (s->rkv) destroyRkv(s->rkv);
  if (s->gqa) destroyOptGqa(s->gqa);
  delete s;
}
void runAttnRkv(ExecCtx& ctx, const KernelArgs& a) {
  const auto& s = *static_cast<const AttnRkvState*>(a.state);
  const int64_t t = a.ints[0], c = a.ints[1], h2 = a.ints[2], cap = a.ints[4], w = a.ints[5], cq = a.ints[9];
  const int64_t kvHeads = a.ints[13], qHeads = a.ints[14], hd = 2 * h2;
  if (t == 0) return;
  if (t > 1 || !s.fuse || (hd != 128 && hd != 64)) {
    // rope_kv into the q scratch, then the attention op's own path
    void* p1[6] = {a.ptrs[0], a.ptrs[1], a.ptrs[2], a.ptrs[3], a.ptrs[4], a.ptrs[6]};
    BufRef b1[6] = {a.bufs[0], a.bufs[1], a.bufs[2], a.bufs[3], a.bufs[4], a.bufs[6]};
    int64_t i1[11] = {t, c, h2, a.ints[3], cap, w, a.ints[6], a.ints[7], a.ints[10], a.ints[11], 0};
    KernelArgs k1{p1, b1, i1, a.floats, s.rkv, 6, 10};
    runRkv(ctx, k1);
    if (ctx.error) return;
    void* p2[6] = {a.ptrs[6], a.ptrs[3], a.ptrs[4], a.ptrs[2], a.ptrs[5], a.ptrs[7]};
    BufRef b2[6] = {a.bufs[6], a.bufs[3], a.bufs[4], a.bufs[2], a.bufs[5], a.bufs[7]};
    int64_t i2[12] = {a.ints[10], a.ints[11], cap, w, a.ints[6], a.ints[7], a.ints[3], a.ints[8], a.ints[9], a.ints[12],
                      kvHeads, qHeads};
    KernelArgs k2{p2, b2, i2, a.floats, s.gqa, 6, 12};
    runOptGqa(ctx, k2);
    return;
  }
  const int64_t pos = readI64(a, 2);
  if (pos < 0 || pos + t > cap) {
    ctx.error = "attention_rope_kv_opt_f16_gpu: pos + T exceeds the cache";
    return;
  }
  GpuContext& g = *ctx.gpu;
  const auto* gs = static_cast<const GqaState*>(s.gqa);
  const uint32_t n = gs->posFree ? u32(cap) : u32(pos) + 1;
  const bool shortN = !gs->posFree && gs->shortKeys && n <= gs->shortKeys;
  const uint32_t kps = gs->kpsRule.constant() ? gs->keysPerSplit
                                              : uint32_t(std::strtol(gs->kpsRule.pick(n).c_str(), nullptr, 10));
  const uint32_t splits = shortN ? 1 : kps == 0
                              ? std::min<uint32_t>(kAutoMaxSplits, std::max<uint32_t>(1, (n + 127) / 128))
                              : std::min(kOptMaxSplits, std::max<uint32_t>(1, (n + kps - 1) / kps));
  const uint32_t chunk = gs->posFree ? 0 : (n + splits - 1) / splits;
  if (uint64_t(a.ints[12]) < uint64_t(qHeads) * kOptMaxSplits * (hd + 4)) {
    ctx.error = "attention_rope_kv_opt_f16_gpu: partials scratch too small";
    return;
  }
  // one split (f16.attn_keys_per_split covering n): the kernel writes the output itself, no combine dispatch
  const bool direct = splits == 1 && !gs->posFree;
  struct {
    uint32_t qHeads, kvHeads, cap, splits, chunk;
    float scale, eps, twoPiHi, twoPiLo;
    float invFreq[64];
    uint32_t direct;
  } p{u32(qHeads), u32(kvHeads), u32(cap), splits, chunk, 1.0f / std::sqrt(float(hd)), 0.f, 0.f, 0.f, {}, direct ? 1u : 0u};
  const double twoPi = 2.0 * M_PI;
  p.twoPiHi = static_cast<float>(twoPi);
  p.twoPiLo = static_cast<float>(twoPi - double(p.twoPiHi));
  const uint32_t grp = u32(qHeads / kvHeads);  // the decode attention's G rule (runOptGqa)
  const uint32_t G = shortN ? 1 : gs->fullGqa && grp <= 4 && 32 * gs->decodeNsg >= 32 * grp ? grp : (grp % 2 == 0 ? 2 : 1);
  g.beginDispatch();
  bindArg(g, 0, a, 0);  // qkv
  bindArg(g, 1, a, 0);  // qg: unused (NORM = false)
  bindArg(g, 2, a, 0);  // kg: unused
  bindArg(g, 3, a, 2);  // pos
  bindArg(g, 4, a, 3);  // kc
  bindArg(g, 5, a, 4);  // vc
  bindArg(g, 6, a, 7);  // the partials
  g.bindParams(7, &p, sizeof p);
  bindArg(g, 8, a, 1);  // inv_freq
  bindArg(g, 9, a, 5);  // dout
  const bool tr = gs->trMinKeys && n >= gs->trMinKeys;
  g.dispatchThreadgroups(tr ? s.fusedTr[hd == 64 ? 0 : 1][G - 1] : hd == 64 ? s.fused64[G - 1] : s.fused[G - 1],
                         u32(qHeads) / G, splits, 1, 32 * gs->decodeNsg, 1, 1);
  if (direct) return;
  struct {
    uint32_t qHeads, kvHeads, cap, splits, chunk;
    float scale;
  } pc{u32(qHeads), u32(kvHeads), u32(cap), splits, chunk, p.scale};
  g.beginDispatch();  // reads the partials: barrier by default
  bindArg(g, 0, a, 7);
  bindArg(g, 1, a, 5);
  g.bindParams(2, &pc, sizeof pc);
  g.dispatchThreadgroups(gs->combine[hd == 64 ? 0 : 1], u32(qHeads), 1, 1, 32, 1, 1);
}

void destroyAttnQkv(void* p) {
  auto* s = static_cast<AttnQkvState*>(p);
  if (s->gqa) destroyOptGqa(s->gqa);
  delete s;
}

void runAttnQkv(ExecCtx& ctx, const KernelArgs& a) {
  const auto& s = *static_cast<const AttnQkvState*>(a.state);
  const int64_t t = a.ints[0], c = a.ints[1], cap = a.ints[5], w = a.ints[6], cq = a.ints[9];
  const int64_t kvHeads = a.ints[14], qHeads = a.ints[15], hd = qHeads ? cq / qHeads : 0;
  if (t == 0) return;
  if (t > 1 || !s.fuse || hd != 128) {
    // qknorm_rope_kv into the q scratch, then the attention op's own path
    void* p1[7] = {a.ptrs[0], a.ptrs[1], a.ptrs[2], a.ptrs[3], a.ptrs[4], a.ptrs[5], a.ptrs[7]};
    BufRef b1[7] = {a.bufs[0], a.bufs[1], a.bufs[2], a.bufs[3], a.bufs[4], a.bufs[5], a.bufs[7]};
    int64_t i1[11] = {t, c, a.ints[2], a.ints[3], a.ints[4], cap, w, a.ints[7], a.ints[8], a.ints[11], a.ints[12]};
    KernelArgs k1{p1, b1, i1, a.floats, &s.qkr, 7, 11};
    auto* gq = static_cast<GqaState*>(s.gqa);
    const int64_t pe = readI64(a, 3) + t, pr = (pe + 31) / 32 * 32;  // f16.attn_pad_keys: keys to the block end
    const uint32_t pad = s.padKeys && t > 1 && !gq->posFree && pe % 32 != 0 && pr <= cap ? u32(pr - pe) : 0u;
    runOptQkrPad(ctx, k1, pad);
    if (ctx.error) return;
    gq->keysPadded = pad > 0;
    void* p2[6] = {a.ptrs[7], a.ptrs[4], a.ptrs[5], a.ptrs[3], a.ptrs[6], a.ptrs[8]};
    BufRef b2[6] = {a.bufs[7], a.bufs[4], a.bufs[5], a.bufs[3], a.bufs[6], a.bufs[8]};
    int64_t i2[12] = {a.ints[11], a.ints[12], cap, w, a.ints[7], a.ints[8], a.ints[4], a.ints[9], a.ints[10], a.ints[13],
                      kvHeads, qHeads};
    KernelArgs k2{p2, b2, i2, a.floats, s.gqa, 6, 12};
    runOptGqa(ctx, k2);
    gq->keysPadded = false;
    return;
  }
  const int64_t pos = readI64(a, 3);
  if (pos < 0 || pos + t > cap) {
    ctx.error = "attention_qkv_opt_f16_gpu: pos + T exceeds the cache";
    return;
  }
  GpuContext& g = *ctx.gpu;
  const auto* gs = static_cast<const GqaState*>(s.gqa);
  const uint32_t n = gs->posFree ? u32(cap) : u32(pos) + 1;  // posFree: see GqaState
  const uint32_t kps = gs->kpsRule.constant() ? gs->keysPerSplit
                                              : uint32_t(std::strtol(gs->kpsRule.pick(n).c_str(), nullptr, 10));
  const uint32_t splits = kps == 0
                              ? std::min<uint32_t>(kAutoMaxSplits, std::max<uint32_t>(1, (n + 127) / 128))
                              : std::min(kOptMaxSplits, std::max<uint32_t>(1, (n + kps - 1) / kps));
  const uint32_t chunk = gs->posFree ? 0 : (n + splits - 1) / splits;
  if (uint64_t(a.ints[13]) < uint64_t(qHeads) * kOptMaxSplits * (hd + 4)) {
    ctx.error = "attention_qkv_opt_f16_gpu: partials scratch too small";
    return;
  }
  // one split: the fused kernel writes the output itself, no combine dispatch (as attention_rope_kv_opt; 2026-12-09 S10:
  // decode 1@64 / 1@256 lost 1.51 / 1.32 vs MLX, ~2 us per dependent dispatch)
  const bool direct = splits == 1 && !gs->posFree;
  struct {
    uint32_t qHeads, kvHeads, cap, splits, chunk;
    float scale, eps, twoPiHi, twoPiLo;
    float invFreq[64];
    uint32_t direct;
  } p{u32(qHeads), u32(kvHeads), u32(cap), splits, chunk, 1.0f / std::sqrt(128.0f), static_cast<float>(a.floats[0]),
      0.f, 0.f, {}, direct ? 1u : 0u};
  const double theta = a.floats[1], twoPi = 2.0 * M_PI;
  p.twoPiHi = static_cast<float>(twoPi);
  p.twoPiLo = static_cast<float>(twoPi - double(p.twoPiHi));
  for (int j = 0; j < 64; ++j) p.invFreq[j] = static_cast<float>(std::pow(theta, -2.0 * j / 128.0));
  const uint32_t G = (qHeads / kvHeads) % 2 == 0 ? 2 : 1;
  g.beginDispatch();
  for (uint32_t i = 0; i < 6; ++i) bindArg(g, i, a, i);
  bindArg(g, 6, a, 8);  // the partials
  g.bindParams(7, &p, sizeof p);
  bindArg(g, 8, a, 0);  // invf: unused with the QK-norm (inv_freq from the params)
  bindArg(g, 9, a, 6);  // dout (direct)
  g.dispatchThreadgroups(s.fused[G - 1], u32(qHeads) / G, splits, 1, 32 * gs->decodeNsg, 1, 1);
  if (direct) return;
  struct {
    uint32_t qHeads, kvHeads, cap, splits, chunk;
    float scale;
  } pc{u32(qHeads), u32(kvHeads), u32(cap), splits, chunk, p.scale};
  g.beginDispatch();  // reads the partials: barrier by default
  bindArg(g, 0, a, 8);
  bindArg(g, 1, a, 6);
  g.bindParams(2, &pc, sizeof pc);
  g.dispatchThreadgroups(gs->combine[1], u32(qHeads), 1, 1, 32, 1, 1);
}

// audio_cnn_opt: the basic op's signature and math; per batch of up to kOptCnnBatch chunks: conv1 (direct, Ci = 1),
// then for conv2 / conv3 im2col + the steel GEMM (w [Co, 9 Ci] as B^T) with the bias + GELU epilogue, then conv_out
// as one GEMM over the batch's [chunks * H3, W3 * Co] rows. Scratch (op-owned, reused by every batch): s1 (also s3),
// the im2col matrix, s2.
struct OptCnnState {
  OptGemmPsos gemm;
  MTL::ComputePipelineState* conv1 = nullptr;
  MTL::ComputePipelineState* im2col = nullptr;
  void* mem = nullptr;
  MTL::Buffer* scratch = nullptr;
  size_t bytes = 0;
  MTL::ComputePipelineState* conv1x8 = nullptr;  // 8 output channels per thread (co % 8 == 0)
  MTL::ComputePipelineState* im2col8 = nullptr;  // 16 bytes per thread (co % 8 == 0; f16.im2col_v8)
  uint32_t batch = kOptCnnBatch;                  // chunks per batch (f16.cnn_batch)
};
Status prepareOptCnn(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new OptCnnState();
  Status st = loadGemmPsos(pc, s->gemm);
  s->conv1 = pc.gpu->pipeline("lk_f16o_conv1");
  s->conv1x8 = pc.gpu->pipeline("lk_f16o_conv1x8");
  s->im2col = pc.gpu->pipeline("lk_f16o_im2col3x3s2");
  // 16 bytes per thread: default (2026-11-10: enc 30 s Mac −1.9 %, iPhone −2.2 %)
  if (std::string v = kernelSetting(pc, "f16.cnn_batch"); !v.empty()) {
    const long b = std::strtol(v.c_str(), nullptr, 10);
    if (b < 1 || b > 64) st = Status::error("f16.cnn_batch: expected 1..64 chunks, got '" + v + "'");
    else s->batch = uint32_t(b);
  }
  if (kernelSetting(pc, "f16.im2col_v8", "1") != "0") s->im2col8 = pc.gpu->pipeline("lk_f16o_im2col3x3s2_v8");
  if (st.isOk() && (!s->conv1 || !s->im2col)) st = Status::error("missing lk_f16o_conv1 / lk_f16o_im2col3x3s2");
  if (!st.isOk()) {
    delete s;
    return st;
  }
  *state = s;
  return Status::ok();
}
void destroyOptCnn(void* p) {
  auto* s = static_cast<OptCnnState*>(p);
  if (s->scratch) {
    if (GpuContext* g = GpuContext::existing()) {
      g->commitAndWait();
      g->releaseBuffer(s->scratch);
    }
  }
  free(s->mem);
  delete s;
}

size_t align256(size_t v) { return (v + 255) / 256 * 256; }

// ptrs/ints as audio_cnn_f16_gpu
void runOptCnn(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  auto* s = const_cast<OptCnnState*>(static_cast<const OptCnnState*>(a.state));
  const uint32_t n = u32(a.ints[0]), f = u32(a.ints[1]), tm = u32(a.ints[2]), co = u32(a.ints[3]);
  const uint32_t d = u32(a.ints[19]);
  const uint32_t h1 = convOut(tm), w1 = convOut(f), h2 = convOut(h1), w2 = convOut(w1), h3 = convOut(h2),
                 w3 = convOut(w2);
  if (n == 0) return;
  const uint32_t cb = std::min(n, s->batch);
  const size_t s1 = align256(size_t(cb) * h1 * w1 * co * 2);
  const size_t am = align256(size_t(cb) * std::max(h2 * w2, h3 * w3) * 9 * co * 2);
  const size_t s2 = align256(size_t(cb) * h2 * w2 * co * 2);
  if (!ensureScratch(g, s->mem, s->scratch, s->bytes, s1 + am + s2)) {
    ctx.error = "audio_cnn_opt_f16_gpu: scratch allocation failed";
    return;
  }
  const BufRef scr{s->scratch, 0};
  const uint64_t offS1 = 0, offA = s1, offS2 = s1 + am;
  const size_t featChunk = size_t(f) * tm * sizeof(float), outChunk = size_t(h3) * d * 2;
  const ConvParams p1{tm, f, h1, w1, 1, co}, p2{h1, w1, h2, w2, co, co}, p3{h2, w2, h3, w3, co, co};
  for (uint32_t c0 = 0; c0 < n; c0 += cb) {
    const uint32_t nb = std::min(cb, n - c0);
    if (c0 == 0) g.setNextBarrier(true);  // the scratch may still be read by a previous call of this op
    g.beginDispatch();
    bindArg(g, 0, a, 0, c0 * featChunk);
    bindArg(g, 1, a, 1);
    bindArg(g, 2, a, 2);
    g.bind(3, s->scratch, offS1);
    g.bindParams(4, &p1, sizeof p1);
    if (co % 8 == 0 && s->conv1x8)
      g.dispatch(s->conv1x8, co / 8, w1, uint64_t(nb) * h1, 64, 2, 1);
    else
      g.dispatch(s->conv1, co, w1, uint64_t(nb) * h1, 32, 4, 2);
    // conv2: im2col(s1) -> A, A @ w2^T + b2, GELU -> s2
    g.beginDispatch();
    g.bind(0, s->scratch, offS1);
    g.bind(1, s->scratch, offA);
    g.bindParams(2, &p2, sizeof p2);
    if (co % 8 == 0 && s->im2col8)
      g.dispatch(s->im2col8, co / 8, uint64_t(nb) * h2 * w2 * 9, 1, 64, 4, 1);
    else
      g.dispatch(s->im2col, 9 * co / 4, uint64_t(nb) * h2 * w2, 1, 64, 4, 1);
    Epi e;
    e.bias = &a.bufs[4];
    e.gelu = true;
    encodeSteel(g, s->gemm, scr, offA, a.bufs[3], true, e, scr, offS2, int(nb * h2 * w2), int(co), int(9 * co));
    // conv3: im2col(s2) -> A, A @ w3^T + b3, GELU -> s3 (in s1's place)
    g.beginDispatch();
    g.bind(0, s->scratch, offS2);
    g.bind(1, s->scratch, offA);
    g.bindParams(2, &p3, sizeof p3);
    if (co % 8 == 0 && s->im2col8)
      g.dispatch(s->im2col8, co / 8, uint64_t(nb) * h3 * w3 * 9, 1, 64, 4, 1);
    else
      g.dispatch(s->im2col, 9 * co / 4, uint64_t(nb) * h3 * w3, 1, 64, 4, 1);
    e.bias = &a.bufs[6];
    encodeSteel(g, s->gemm, scr, offA, a.bufs[5], true, e, scr, offS1, int(nb * h3 * w3), int(co), int(9 * co));
    // conv_out: s3 as [nb * H3, W3 * Co] @ w_out -> out rows of chunks c0 ..
    encodeSteel(g, s->gemm, scr, offS1, a.bufs[7], false, Epi{}, a.bufs[8], c0 * outChunk, int(nb * h3), int(d),
                int(w3 * co));
  }
}

constexpr char kAdd[] = "lk_f16_add";
constexpr char kAddClamp[] = "lk_f16_add_clamp";
constexpr char kSiluMul[] = "lk_f16_silu_mul";
constexpr char kGelu[] = "lk_f16_gelu_erf";
constexpr char kAddPos[] = "lk_f16_add_pos_prefix";
constexpr char kGemm[] = "lk_f16_gemm";
constexpr char kLmHead[] = "lk_f16_lm_head_last";
constexpr char kRmsNorm[] = "lk_f16_rmsnorm";
constexpr char kRmsRow[] = "lk_f16o_rms_row";
constexpr char kRope[] = "lk_f16_rope";

constexpr char kArgmax[] = "lk_argmax_f32";
constexpr char kProbeRead[] = "lk_probe_read";
constexpr char kProbeRows[] = "lk_probe_rows";
constexpr char kRopeTab[] = "lk_f16_rope_tab";
constexpr char kDequantQ8[] = "lk_f16_dequant_q8";
constexpr char kDequantQ4[] = "lk_f16_dequant_q4";
constexpr char kEmbQ8[] = "lk_q8_embedding";
constexpr char kLmHeadQ8[] = "lk_q8_gemv_ks_8x1_f32";
constexpr char kEmbQ4[] = "lk_q4_embedding";
constexpr char kLmHeadQ4[] = "lk_q4_gemv_ks_4x4_f32";
constexpr char kDequantQ80[] = "lk_f16_dequant_q80";
constexpr char kEmbQ80[] = "lk_q80_embedding";
constexpr char kLmHeadQ80[] = "lk_q80_gemv_ks_8x1_f32";
constexpr char kLmHeadQ40[] = "lk_q40_gemv_ks_4x4s_f32";  // 2026-12-17: subnormal two-chain decode (was 4x4_f32; L2 C=1024 -1.2..-2.8 %)
constexpr char kDequantQ4k[] = "lk_f16_dequant_q4k";
constexpr char kDequantMx8[] = "lk_f16_dequant_mx8";
constexpr char kDequantMx4[] = "lk_f16_dequant_mx4";
constexpr char kEmbMx8[] = "lk_mx8_embedding";
constexpr char kEmbMx4[] = "lk_mx4_embedding";
constexpr char kConcatCols[] = "lk_f16_concat_cols";
constexpr char kDequantQ6k[] = "lk_f16_dequant_q6k";
constexpr char kDequantQ6h[] = "lk_f16_dequant_q6h";
constexpr char kEmbQ6h[] = "lk_q6h_embedding";
constexpr char kEmbQ4k[] = "lk_q4k_embedding";
constexpr char kEmbQ6k[] = "lk_q6k_embedding";
constexpr char kScatter[] = "lk_f16_scatter_audio";
constexpr char kAttnWindow[] = "lk_f16_attention_window";
constexpr char kAttnGqa[] = "lk_f16_attention_gqa";
constexpr char kKvWrite[] = "lk_f16_kv_write";
constexpr char kKvWrite8[] = "lk_f16_kv_write8";
constexpr char kKvWriteV[] = "f16.kv_write_v";
constexpr char kOne[] = "1";
constexpr char kEmbQ4k8[] = "lk_q4k_embedding8";
constexpr char kQkEmbV[] = "f16.qk_emb_v";
constexpr char kOptLmHead[] = "lk_f16o_lm_head";
constexpr char kOptQkr[] = "lk_f16o_qknorm_rope_kv";

}  // namespace

void registerGpuF16Kernels() {
  registerKernel({"audio_cnn_f16_gpu", Device::Gpu, prepareCnn, runAudioCnn, destroyCnn});
  registerKernel({"add_pos_prefix_f16_gpu", Device::Gpu, preparePso<kAddPos>, runAddPosPrefix, destroyPso});
  registerKernel({"gemm_f16_gpu", Device::Gpu, preparePso<kGemm>, runGemm<false>, destroyPso});
  registerKernel({"gemm_bias_f16_gpu", Device::Gpu, preparePso<kGemm>, runGemm<true>, destroyPso});
  registerKernel({"lm_head_last_f16_gpu", Device::Gpu, preparePso<kLmHead>, runLmHeadLast, destroyPso});
  registerKernel({"gelu_erf_f16_gpu", Device::Gpu, preparePso<kGelu>, runElt<1>, destroyPso});
  registerKernel({"layernorm_f16_gpu", Device::Gpu, prepareLayerNorm, runLayerNorm, destroyLayerNorm});
  registerKernel({"rmsnorm_f16_gpu", Device::Gpu, preparePso<kRmsNorm>, runRmsNorm, destroyPso});
  registerKernel({"rmsnorm_row_opt_f16_gpu", Device::Gpu, preparePso<kRmsRow>, runRmsRowOpt, destroyPso});
  registerKernel({"rmsnorm_heads_f16_gpu", Device::Gpu, preparePso<kRmsNorm>, runRmsNorm, destroyPso});
  registerKernel({"rope_f16_gpu", Device::Gpu, preparePso<kRope>, runRope, destroyPso});
  registerKernel({"rope_tab_f16_gpu", Device::Gpu, preparePso<kRopeTab>, runRopeTab, destroyPso});
  registerKernel({"dequant_q8_f16_gpu", Device::Gpu, preparePso<kDequantQ8>, runDequantQ8, destroyPso});
  registerKernel({"dequant_q4_f16_gpu", Device::Gpu, preparePso<kDequantQ4>, runDequantQ4, destroyPso});
  registerKernel({"dequant_q80_f16_gpu", Device::Gpu, preparePso<kDequantQ80>, runDequantQ80, destroyPso});
  registerKernel({"add_f16_gpu", Device::Gpu, preparePso<kAdd>, runElt<2>, destroyPso});
  registerKernel({"add_clamp_f16_gpu", Device::Gpu, preparePso<kAddClamp>, runAddClamp, destroyPso});
  registerKernel({"silu_mul_f16_gpu", Device::Gpu, preparePso<kSiluMul>, runElt<2>, destroyPso});
  registerKernel({"embedding_f16_gpu", Device::Gpu, prepareEmbedding, runEmbedding, destroyEmb});
  registerKernel({"embedding_dev_f16_gpu", Device::Gpu, prepareEmbedding, runEmbeddingDev, destroyEmb});
  registerKernel({"argmax_f32_gpu", Device::Gpu, preparePso<kArgmax>, runArgmax, destroyPso});
  registerKernel({"probe_read_gpu", Device::Gpu, preparePso<kProbeRead>, runProbeRead, destroyPso});
  registerKernel({"probe_rows_gpu", Device::Gpu, preparePso<kProbeRows>, runProbeRows, destroyPso});
  registerKernel({"scatter_audio_f16_gpu", Device::Gpu, preparePso<kScatter>, runScatterAudio, destroyPso});
  registerKernel({"attention_window_f16_gpu", Device::Gpu, preparePso<kAttnWindow>, runAttentionWindow, destroyPso});
  registerKernel({"kv_write_f16_gpu", Device::Gpu, prepareVecPso<kKvWrite, kKvWrite8, kKvWriteV, kOne>, runKvWrite, destroyVecPso});
  registerKernel({"attention_gqa_f16_gpu", Device::Gpu, preparePso<kAttnGqa>, runAttentionGqa, destroyPso});
  // Q5 optimized kernels (f16_fused.metal)
  registerKernel({"gemm_opt_f16_gpu", Device::Gpu, prepareOptGemm, runOptGemm<false, false, false, false, false>,
                  destroyOptGemm});
  registerKernel({"gemm_bias_opt_f16_gpu", Device::Gpu, prepareOptGemm, runOptGemm<true, false, false, false, false>,
                  destroyOptGemm});
  registerKernel({"layernorm_gemm_bias_opt_f16_gpu", Device::Gpu, prepareLnGemm, runLnGemm<false>, destroyLnGemm});
  registerKernel({"layernorm_gemm_bias_gelu_opt_f16_gpu", Device::Gpu, prepareLnGemm, runLnGemm<true>, destroyLnGemm});
  registerKernel({"gemm_bias_gelu_opt_f16_gpu", Device::Gpu, prepareOptGemm,
                  runOptGemm<true, true, false, false, false>, destroyOptGemm});
  registerKernel({"gemm_add_opt_f16_gpu", Device::Gpu, prepareOptGemm, runOptGemm<false, false, true, false, false>,
                  destroyOptGemm});
  registerKernel({"gemm_bias_add_opt_f16_gpu", Device::Gpu, prepareOptGemm, runOptGemm<true, false, true, false, false>,
                  destroyOptGemm});
  registerKernel({"gemm_bias_add_clamp_opt_f16_gpu", Device::Gpu, prepareOptGemm,
                  runOptGemm<true, false, true, true, false>, destroyOptGemm});
  registerKernel({"gemm_swiglu_opt_f16_gpu", Device::Gpu, prepareOptGemm, runOptGemm<false, false, false, false, true>,
                  destroyOptGemm});
  // [N, K] encoder ops (2026-12-11)
  registerKernel({"gemm_bias_nk_opt_f16_gpu", Device::Gpu, prepareOptGemm,
                  runOptGemm<true, false, false, false, false, true>, destroyOptGemm});
  registerKernel({"gemm_bias_add_nk_opt_f16_gpu", Device::Gpu, prepareOptGemm,
                  runOptGemm<true, false, true, false, false, true>, destroyOptGemm});
  registerKernel({"gemm_bias_add_clamp_nk_opt_f16_gpu", Device::Gpu, prepareOptGemm,
                  runOptGemm<true, false, true, true, false, true>, destroyOptGemm});
  registerKernel({"layernorm_gemm_bias_nk_opt_f16_gpu", Device::Gpu, prepareLnGemm, runLnGemm<false, true>, destroyLnGemm});
  registerKernel({"layernorm_gemm_bias_gelu_nk_opt_f16_gpu", Device::Gpu, prepareLnGemm, runLnGemm<true, true>,
                  destroyLnGemm});
  registerKernel({"rmsnorm_gemm_opt_f16_gpu", Device::Gpu, prepareRmsGemm, runRmsGemm<false>, destroyRmsGemm});
  registerKernel({"rmsnorm_gemm_swiglu_opt_f16_gpu", Device::Gpu, prepareRmsGemm, runRmsGemm<true>, destroyRmsGemm});
  registerKernel({"gemm_add_nk_opt_f16_gpu", Device::Gpu, prepareNk, runGemmAddNk, destroyNk});
  registerKernel({"rmsnorm_gemm_nk_opt_f16_gpu", Device::Gpu, prepareNk, runRmsGemmNk<false>, destroyNk});
  registerKernel({"rmsnorm_gemm_swiglu_nk_opt_f16_gpu", Device::Gpu, prepareNk, runRmsGemmNk<true>, destroyNk});
  registerKernel({"gemm_add_q8_opt_f16_gpu", Device::Gpu, prepareQ8, runGemmAddQ8, destroyQ8, scratchIdleQ8});
  registerKernel({"embedding_q8_opt_f16_gpu", Device::Gpu, preparePso<kEmbQ8>, runEmbeddingQ8, destroyPso});
  registerKernel({"lm_head_last_q8_opt_f16_gpu", Device::Gpu, preparePso<kLmHeadQ8>, runLmHeadQ8, destroyPso});
  registerKernel({"rmsnorm_gemm_q8_opt_f16_gpu", Device::Gpu, prepareQ8, runRmsGemmQ8<false>, destroyQ8});
  registerKernel({"rmsnorm_gemm_swiglu_q8_opt_f16_gpu", Device::Gpu, prepareQ8, runRmsGemmQ8<true>, destroyQ8});
  registerKernel({"gemm_add_q4_opt_f16_gpu", Device::Gpu, prepareQ4, runGemmAddQ8, destroyQ8, scratchIdleQ8});
  registerKernel({"embedding_q4_opt_f16_gpu", Device::Gpu, preparePso<kEmbQ4>, runEmbeddingQ4, destroyPso});
  registerKernel({"lm_head_last_q4_opt_f16_gpu", Device::Gpu, preparePso<kLmHeadQ4>, runLmHeadQ4, destroyPso});
  registerKernel({"rmsnorm_gemm_q4_opt_f16_gpu", Device::Gpu, prepareQ4, runRmsGemmQ8<false>, destroyQ8});
  registerKernel({"rmsnorm_gemm_swiglu_q4_opt_f16_gpu", Device::Gpu, prepareQ4, runRmsGemmQ8<true>, destroyQ8});
  // Q8_0 (the GGUF ports): the q8 host code with bits 80; the ops pass the scales in the biases slot (never read)
  registerKernel({"gemm_add_q80_opt_f16_gpu", Device::Gpu, prepareQ80, runGemmAddQ8, destroyQ8, scratchIdleQ8});
  registerKernel({"gemm_q80_opt_f16_gpu", Device::Gpu, prepareQ80, runGemmQ8NoRes, destroyQ8, scratchIdleQ8});
  registerKernel({"gemm_relu2c_q80_opt_f16_gpu", Device::Gpu, prepareQ80Relu2c, runGemmRelu2cQ8, destroyQ8, scratchIdleQ8});
  registerKernel({"gemm_iq4_opt_f16_gpu", Device::Gpu, prepareIq4, runGemmIq4<false>, destroyIq4, scratchIdleM1});
  registerKernel({"gemm_add_iq4_opt_f16_gpu", Device::Gpu, prepareIq4, runGemmIq4<true>, destroyIq4, scratchIdleM1});
  registerKernel({"embedding_q80_opt_f16_gpu", Device::Gpu, preparePso<kEmbQ80>, runEmbeddingQ80, destroyPso});
  registerKernel({"lm_head_last_q80_opt_f16_gpu", Device::Gpu, preparePso<kLmHeadQ80>, runLmHeadQ8, destroyPso});
  // Q4_0 (the Gemma 4 port): the q8 host code with bits 40 (GeGLU gated ops; the ops pass the scales as biases)
  registerKernel({"gemm_q40_opt_f16_gpu", Device::Gpu, prepareQ40, runGemmQ8NoRes, destroyQ8, scratchIdleQ8});
  registerKernel({"gemm_add_q40_opt_f16_gpu", Device::Gpu, prepareQ40, runGemmAddQ8, destroyQ8, scratchIdleQ8});
  registerKernel({"rmsnorm_gemm_q40_opt_f16_gpu", Device::Gpu, prepareQ40, runRmsGemmQ8<false>, destroyQ8});
  registerKernel({"rmsnorm_gemm_geglu_q40_opt_f16_gpu", Device::Gpu, prepareQ40, runRmsGemmQ8<true>, destroyQ8});
  registerKernel({"gemm_geglu_q40_opt_f16_gpu", Device::Gpu, prepareQ40, runRmsGemmQ8<true, true>, destroyQ8});
  registerKernel({"lm_head_last_q40_opt_f16_gpu", Device::Gpu, preparePso<kLmHeadQ40>, runLmHeadQ4, destroyPso});
  registerKernel({"rmsnorm_gemm_q80_opt_f16_gpu", Device::Gpu, prepareQ80, runRmsGemmQ8<false>, destroyQ8});
  registerKernel({"rmsnorm_gemm_swiglu_q80_opt_f16_gpu", Device::Gpu, prepareQ80, runRmsGemmQ8<true>, destroyQ8});
  // Q4_K / Q6_K (the GGUF Q4_K_M port): the q8 host code with bits 41 / 61; weights (q, meta, meta) / (q, h, meta)
  registerKernel({"gemm_add_q4k_opt_f16_gpu", Device::Gpu, prepareQ4k, runGemmAddQ8, destroyQ8, scratchIdleQ8});
  registerKernel({"gemm_q4k_opt_f16_gpu", Device::Gpu, prepareQ4k, runGemmQ8NoRes, destroyQ8, scratchIdleQ8});
  registerKernel({"rmsnorm_gemm_q4k_opt_f16_gpu", Device::Gpu, prepareQ4k, runRmsGemmQ8<false>, destroyQ8});
  registerKernel({"rmsnorm_gemm_swiglu_q4k_opt_f16_gpu", Device::Gpu, prepareQ4k, runRmsGemmQ8<true>, destroyQ8});
  registerKernel({"embedding_q4k_opt_f16_gpu", Device::Gpu, prepareVecPso<kEmbQ4k, kEmbQ4k8, kQkEmbV, kOne>, runEmbeddingQ4k, destroyVecPso});
  registerKernel({"lm_head_last_q4k_opt_f16_gpu", Device::Gpu, prepareQkHead<41>, runLmHeadQk, destroyQkv});
  registerKernel({"dequant_q4k_f16_gpu", Device::Gpu, preparePso<kDequantQ4k>, runDequantQk, destroyPso});
  // Q5_K (bits 51, the Qwen3.8 UD-Q5_K_M port): weights (q, h 5th bits u8[N, K / 8], meta Q4_K-style)
  registerKernel({"gemm_add_q5k_opt_f16_gpu", Device::Gpu, prepareQ5k, runGemmAddQ8, destroyQ8, scratchIdleQ8});
  registerKernel({"gemm_q5k_opt_f16_gpu", Device::Gpu, prepareQ5k, runGemmQ8NoRes, destroyQ8, scratchIdleQ8});
  registerKernel({"rmsnorm_gemm_q5k_opt_f16_gpu", Device::Gpu, prepareQ5k, runRmsGemmQ8<false>, destroyQ8});
  registerKernel({"rmsnorm_gemm_swiglu_q5k_opt_f16_gpu", Device::Gpu, prepareQ5k, runRmsGemmQ8<true>, destroyQ8});
  registerKernel({"gemm_add_q6k_opt_f16_gpu", Device::Gpu, prepareQ6k, runGemmAddQ8, destroyQ8, scratchIdleQ8});
  registerKernel({"gemm_q6k_opt_f16_gpu", Device::Gpu, prepareQ6k, runGemmQ8NoRes, destroyQ8, scratchIdleQ8});
  registerKernel({"rmsnorm_gemm_q6k_opt_f16_gpu", Device::Gpu, prepareQ6k, runRmsGemmQ8<false>, destroyQ8});
  registerKernel({"rmsnorm_gemm_swiglu_q6k_opt_f16_gpu", Device::Gpu, prepareQ6k, runRmsGemmQ8<true>, destroyQ8});
  registerKernel({"embedding_q6k_opt_f16_gpu", Device::Gpu, preparePso<kEmbQ6k>, runEmbeddingQ4, destroyPso});
  registerKernel({"lm_head_last_q6k_opt_f16_gpu", Device::Gpu, prepareQkHead<61>, runLmHeadQk, destroyQkv});
  registerKernel({"dequant_q6k_f16_gpu", Device::Gpu, preparePso<kDequantQ6k>, runDequantQk, destroyPso});
  // the q6h layout of a Q6_K LM head (+ its tied embedding): the certified head (F11 2026-11-28)
  registerKernel({"embedding_q6h_opt_f16_gpu", Device::Gpu, preparePso<kEmbQ6h>, runEmbeddingQ6h, destroyPso});
  registerKernel({"lm_head_last_q6h_opt_f16_gpu", Device::Gpu, prepareQkHead<62>, runLmHeadQk, destroyQkv});
  registerKernel({"dequant_q6h_f16_gpu", Device::Gpu, preparePso<kDequantQ6h>, runDequantQ6h, destroyPso});
  registerKernel({"lm_head_argmax_cert_q6h_opt_f16_gpu", Device::Gpu, prepareCertQ6h, runCertQ6h, destroyCert});
  registerKernel({"concat_cols_f16_gpu", Device::Gpu, preparePso<kConcatCols>, runConcatCols, destroyPso});
  // MX (the MX ports G / H): the q8 host code with bits 88 / 84; the ops pass the E8M0 scales in the biases slot too
  registerKernel({"gemm_add_mx8_opt_f16_gpu", Device::Gpu, prepareMx8, runGemmAddQ8, destroyQ8});
  registerKernel({"rmsnorm_gemm_mx8_opt_f16_gpu", Device::Gpu, prepareMx8, runRmsGemmQ8<false>, destroyQ8});
  registerKernel({"rmsnorm_gemm_swiglu_mx8_opt_f16_gpu", Device::Gpu, prepareMx8, runRmsGemmQ8<true>, destroyQ8});
  registerKernel({"embedding_mx8_opt_f16_gpu", Device::Gpu, preparePso<kEmbMx8>, runEmbeddingMx, destroyPso});
  registerKernel({"lm_head_last_mx8_opt_f16_gpu", Device::Gpu, prepareQkHead<88>, runLmHeadQk, destroyQkv});
  registerKernel({"dequant_mx8_f16_gpu", Device::Gpu, preparePso<kDequantMx8>, runDequantMx, destroyPso});
  registerKernel({"gemm_add_mx4_opt_f16_gpu", Device::Gpu, prepareMx4, runGemmAddQ8, destroyQ8});
  registerKernel({"rmsnorm_gemm_mx4_opt_f16_gpu", Device::Gpu, prepareMx4, runRmsGemmQ8<false>, destroyQ8});
  registerKernel({"rmsnorm_gemm_swiglu_mx4_opt_f16_gpu", Device::Gpu, prepareMx4, runRmsGemmQ8<true>, destroyQ8});
  registerKernel({"embedding_mx4_opt_f16_gpu", Device::Gpu, preparePso<kEmbMx4>, runEmbeddingMx, destroyPso});
  registerKernel({"lm_head_last_mx4_opt_f16_gpu", Device::Gpu, prepareQkHead<84>, runLmHeadQk, destroyQkv});
  registerKernel({"dequant_mx4_f16_gpu", Device::Gpu, preparePso<kDequantMx4>, runDequantMx, destroyPso});
  registerKernel({"rmsnorm_gemv_qkv_q4k_opt_f16_gpu", Device::Gpu, prepareQkvRmsi<0>, runQkvRmsi<0>, destroyQkv});
  registerKernel({"rmsnorm_gemv_qkv_q4k_q4k_opt_f16_gpu", Device::Gpu, prepareQkvRmsi<4>, runQkvRmsi<4>, destroyQkv});
  registerKernel({"rmsnorm_gemv_qkv_q4k_q6k_opt_f16_gpu", Device::Gpu, prepareQkvRmsi<6>, runQkvRmsi<6>, destroyQkv});
  registerKernel({"gemm_add_w12_opt_f16_gpu", Device::Gpu, prepareW12, runGemmAddW12<false>, destroyW12});
  registerKernel({"rmsnorm_gemm_w12_opt_f16_gpu", Device::Gpu, prepareW12, runRmsGemmW12<false, false>, destroyW12});
  registerKernel({"rmsnorm_gemm_swiglu_w12_opt_f16_gpu", Device::Gpu, prepareW12, runRmsGemmW12<true, false>, destroyW12});
  registerKernel({"w12_unpack_opt_f16_gpu", Device::Gpu, prepareW12, runW12Unpack, destroyW12});
  registerKernel({"gemm_add_w12_ss_opt_f16_gpu", Device::Gpu, prepareW12Ss, runGemmAddW12Ss, destroyW12});
  registerKernel({"rmsnorm_gemm_w12_ss_opt_f16_gpu", Device::Gpu, prepareW12, runRmsGemmW12Ss<false>, destroyW12});
  registerKernel({"rmsnorm_gemm_swiglu_w12_ss_opt_f16_gpu", Device::Gpu, prepareW12, runRmsGemmW12Ss<true>, destroyW12});
  registerKernel({"gemm_add_w12f_opt_f16_gpu", Device::Gpu, prepareW12, runGemmAddW12<true>, destroyW12});
  registerKernel({"rmsnorm_gemm_w12f_opt_f16_gpu", Device::Gpu, prepareW12, runRmsGemmW12<false, true>, destroyW12});
  registerKernel({"rmsnorm_gemm_swiglu_w12f_opt_f16_gpu", Device::Gpu, prepareW12, runRmsGemmW12<true, true>, destroyW12});
  registerKernel({"lm_head_last_w12_opt_f16_gpu", Device::Gpu, prepareW12Head, runLmHeadW12, destroyW12Head});
  registerKernel({"embedding_w12_opt_f16_gpu", Device::Gpu, prepareW12Head, runEmbeddingW12, destroyW12Head});
  registerKernel({"lm_head_last_opt_f16_gpu", Device::Gpu, prepareOptLmHead, runOptLmHead, destroyOptLmHead});
  registerKernel({"rmsnorm_lm_head_last_opt_f16_gpu", Device::Gpu, prepareRmsLmHead, runRmsLmHead, destroyRmsLmHead});
  registerKernel({"lm_head_argmax_cert_opt_f16_gpu", Device::Gpu, prepareCert, runCert, destroyCert});
  registerKernel({"rmsnorm_lm_head_argmax_cert_opt_f16_gpu", Device::Gpu, prepareCert, runCertRms, destroyCert});
  registerKernel({"lm_head_argmax_cert_q8_opt_f16_gpu", Device::Gpu, prepareCertQ8, runCertQ8, destroyCert});
  registerKernel({"lm_head_argmax_cert_q4_opt_f16_gpu", Device::Gpu, prepareCertQ4, runCertQ8, destroyCert});
  registerKernel({"lm_head_argmax_cert_q80_opt_f16_gpu", Device::Gpu, prepareCertQ80, runCertQ8, destroyCert});
  registerKernel({"qknorm_rope_kv_opt_f16_gpu", Device::Gpu, preparePso<kOptQkr>, runOptQkr, destroyPso});
  registerKernel({"rope_kv_opt_f16_gpu", Device::Gpu, prepareRkv, runRkv, destroyRkv});
  registerKernel({"attention_rope_kv_opt_f16_gpu", Device::Gpu, prepareAttnRkv, runAttnRkv, destroyAttnRkv});
  registerKernel({"attention_window_qkv_opt_f16_gpu", Device::Gpu, prepareOptWindow, runOptWindow, destroyOptWindow});
  registerKernel({"attention_gqa_opt_f16_gpu", Device::Gpu, prepareOptGqa, runOptGqa, destroyOptGqa});
  registerKernel({"attention_qkv_opt_f16_gpu", Device::Gpu, prepareAttnQkv, runAttnQkv, destroyAttnQkv});
  registerKernel({"audio_cnn_opt_f16_gpu", Device::Gpu, prepareOptCnn, runOptCnn, destroyOptCnn});
}

}  // namespace lk::rt
