// f16 optimized GPU kernels (Qwen3-ASR phase 1, docs/impl-notes/qwen3-asr-f16-opt-kernels.md, plan Q5). Dispatched by
// kernels/gpu/f16_gpu.cpp. half storage, float accumulators and epilogue math, one rounding at the output (the
// contract's exceptions: qknorm_rope_kv rounds the normalized value and the RoPE input like the basic composition,
// audio_cnn rounds each conv layer's output).
//
//   lk_f16o_gemm_{64x64,32x32}[_nt]     MLX steel GEMM (half in, float simdgroup-matrix accumulators) with a fused
//                                       epilogue: + bias, GELU(erf), + residual, clamp (gemm*_opt, audio_cnn convs)
//   lk_f16o_gemm_swiglu_{64x64,32x32}   gate and up tiles of w = [gate | up] in one threadgroup, silu(g) * u epilogue
//   lk_f16o_gemv_c{2,4,8,16}[_swiglu]   M = 1: bandwidth-bound GEMV (half4 columns, K split over the threadgroup)
//   lk_f16o_lm_head                     x[T-1] . table rows, 4 rows per simdgroup, 16-byte loads -> float logits
//   lk_f16o_qknorm_rope_kv              QK-norm + RoPE of q and k, k / v written to the caches, one simdgroup per head
//   lk_f16o_attn_window_hd{64,128}      simdgroup-matrix flash attention over packed qkv, non-causal windows
//   lk_f16o_attn_gqa_hd{64,128}         simdgroup-matrix flash attention, causal GQA over the caches (T > 1)
//   lk_f16o_attn_decode_hd{64,128}_g{1,2} + lk_f16o_attn_combine_hd{64,128}   T = 1: key-split decode attention
//   lk_f16o_conv1, lk_f16o_im2col3x3s2  audio_cnn: first conv (Ci = 1, from the f32 features), im2col of the others
#include <metal_stdlib>

#include "lk_mma.h"
#include "lk_kquant.h"
#include "lk_mx.h"

using namespace metal;

// IEEE semantics (as f16_basic.metal): precise exp / sin / cos / rsqrt, infinities kept (the online softmax starts at
// -INFINITY), no contraction of a * b + c (RoPE's angle is the rounded f32 product; hot loops write fma themselves).
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// ---- helpers ------------------------------------------------------------------------------------------------------

// erfc(z), relative error < 1.2e-7 (Numerical Recipes' erfcc), so GELU's negative tail keeps its relative accuracy.
// The same function as f16_basic.metal's lk_erfc.
inline float lko_erfc(float z) {
  const float a = fabs(z);
  const float t = 1.0f / (1.0f + 0.5f * a);
  const float poly =
      -1.26551223f +
      t * (1.00002368f +
           t * (0.37409196f +
                t * (0.09678418f +
                     t * (-0.18628806f +
                          t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f))))))));
  const float r = t * exp(-a * a + poly);
  return z >= 0.0f ? r : 2.0f - r;
}
inline float lko_gelu(float x) { return 0.5f * x * lko_erfc(-x * 0.70710678118654752f); }
inline float lko_silu_mul(float g, float u) { return g / (1.0f + exp(-g)) * u; }
// GeGLU (Gemma): gelu_tanh(g) u = g / (1 + exp(-2 z)) u, z = sqrt(2 / pi) (g + 0.044715 g^3) (no 1 + tanh cancellation)
inline float lko_gelu_mul(float g, float u) {
  const float z = 0.7978845608028654f * fma(0.044715f * g, g * g, g);
  return g / (1.0f + exp(-2.0f * z)) * u;
}
template <bool GELU>
inline float lko_glu(float g, float u) { return GELU ? lko_gelu_mul(g, u) : lko_silu_mul(g, u); }

// ---- steel GEMM with fused epilogues ------------------------------------------------------------------------------

struct LkF16oGemmParams {
  int M, N, K, lda, ldb, ldd, ldr, tiles_n, tiles_m, swizzle_log, gemm_k_iterations;
  uint has_bias, act, has_res, has_clamp;  // act: 0 none, 1 gelu_erf (applied after the bias, before the residual)
  float lim;
  // lk_f16o_gemm only (I4.48, f16.steel_shift_m): the partial last M tile is moved up to end at row M (when M >= BM), so
  // it runs the aligned (unsafe-load) loop; it recomputes the overlap rows and stores only its own rows
  uint shift_m;
};

struct LkoAdd {
  METAL_FUNC float apply(float a, half b) const { return a + float(b); }
};
struct LkoGelu {
  METAL_FUNC float apply(float v) const { return lko_gelu(v); }
};
struct LkoClamp {
  float lim;
  METAL_FUNC float apply(float v) const { return clamp(v, -lim, lim); }
};

// Runs steel's tile loop for the tile at (c_row, c_col) into mma_op (aligned fast paths per tile, safe loads at the
// edges; K's tail through the safe last iteration).
template <typename gk, int BM, int BN>
METAL_FUNC void lko_gemm_tile(const device half* A, const device half* B, int lda, int ldb, threadgroup half* As,
                              threadgroup half* Bs, thread typename gk::mma_t& mma_op, short tgp_bm, short tgp_bn,
                              int k_iters, short lbk, uint sg, uint lane) {
  thread typename gk::loader_a_t loader_a(A, lda, As, sg, lane);
  thread typename gk::loader_b_t loader_b(B, ldb, Bs, sg, lane);
  if (tgp_bm == BM && tgp_bn == BN)
    gk::template gemm_loop<true, true, false>(As, Bs, k_iters, loader_a, loader_b, mma_op, tgp_bm, tgp_bn, lbk);
  else if (tgp_bn == BN)
    gk::template gemm_loop<false, true, false>(As, Bs, k_iters, loader_a, loader_b, mma_op, tgp_bm, tgp_bn, lbk);
  else if (tgp_bm == BM)
    gk::template gemm_loop<true, false, false>(As, Bs, k_iters, loader_a, loader_b, mma_op, tgp_bm, tgp_bn, lbk);
  else
    gk::template gemm_loop<false, false, false>(As, Bs, k_iters, loader_a, loader_b, mma_op, tgp_bm, tgp_bn, lbk);
}

// Aligned variant of lk_f16o_gemm (function constant 41, set host-side when M % BM == N % BN == K % BK == 0): only the
// full-tile K loop and unchecked epilogue / store are compiled. M2-class GPUs (before Apple family 9) reserve the
// kernel's PEAK registers, so the three edge loops otherwise set the occupancy (64x64 nt: 69 GPRs / 704 threads ->
// 62 / 832; 2026-12-06, the q8 GEMMs' lk_q_al lesson).
constant bool lk_gemm_al_fc [[function_constant(41)]];
constant bool lk_gemm_al = is_function_constant_defined(lk_gemm_al_fc) && lk_gemm_al_fc;

// D[M, N] = epilogue(A[M, K] @ op(B)), op(B) = B [K, N] or B^T for B [N, K] (TB). Epilogue on the float accumulators:
// + bias[col], GELU(erf), + R[row, col], clamp(+-lim); stored rounded once to half.
template <int BM, int BN, int BK, int WM, int WN, bool TB, typename AT = float, bool DB = false>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void lk_f16o_gemm(
    const device half* A [[buffer(0)]], const device half* B [[buffer(1)]], const device half* bias [[buffer(2)]],
    device half* D [[buffer(3)]], const device half* R [[buffer(4)]], const constant LkF16oGemmParams* p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  using gk = lkm::Gemm<half, half, BM, BN, BK, WM, WN, false, TB, AT>;
  threadgroup half As[(DB ? 2 : 1) * gk::tgp_mem_size_a];  // DB: two K tiles (gemm_loop_db)
  threadgroup half Bs[(DB ? 2 : 1) * gk::tgp_mem_size_b];
  const int tid_y = ((tid.y) << p->swizzle_log) + ((tid.x) & ((1 << p->swizzle_log) - 1));
  const int tid_x = (tid.x) >> p->swizzle_log;
  if (p->tiles_n <= tid_x || p->tiles_m <= tid_y) return;
  const int c_row0 = tid_y * BM, c_col = tid_x * BN;
  // shift_m: a partial last M tile becomes a full one ending at row M (skip = the rows another tile already owns)
  const bool shift = p->shift_m != 0 && p->M - c_row0 < BM && p->M >= BM;
  const int c_row = shift ? p->M - BM : c_row0;
  const short skip = short(c_row0 - c_row);
  const short tgp_bm = min(BM, p->M - c_row), tgp_bn = min(BN, p->N - c_col);
  const short lbk = p->K - p->gemm_k_iterations * BK;
  thread typename gk::mma_t mma_op(sg, lane);
  if (lk_gemm_al) {
    thread typename gk::loader_a_t loader_a(A + size_t(c_row) * p->lda, p->lda, As, sg, lane);
    thread typename gk::loader_b_t loader_b(B + (TB ? size_t(c_col) * p->ldb : size_t(c_col)), p->ldb, Bs, sg, lane);
    if (DB)
      gk::gemm_loop_db(As, Bs, p->gemm_k_iterations, loader_a, loader_b, mma_op);
    else
      gk::template gemm_loop<true, true, true>(As, Bs, p->gemm_k_iterations, loader_a, loader_b, mma_op, BM, BN, 0);
  } else {
    lko_gemm_tile<gk, BM, BN>(A + size_t(c_row) * p->lda, B + (TB ? size_t(c_col) * p->ldb : size_t(c_col)), p->lda,
                              p->ldb, As, Bs, mma_op, tgp_bm, tgp_bn, p->gemm_k_iterations, lbk, sg, lane);
  }
  threadgroup_barrier(mem_flags::mem_none);
  const short2 dims = lk_gemm_al ? short2(BN, BM) : short2(tgp_bn, tgp_bm);
  if (p->has_bias) mma_op.apply_epilogue_safe(bias + c_col, 0, 1, dims, LkoAdd());
  if (p->act == 1) mma_op.apply_epilogue(LkoGelu());
  if (p->has_res) {  // aligned tile: unchecked residual reads (2026-12-07, Qwen encoder residual GEMMs +9-13 %)
    if (lk_gemm_al)
      mma_op.apply_epilogue(R + size_t(c_row) * p->ldr + c_col, p->ldr, 1, LkoAdd());
    else
      mma_op.apply_epilogue_safe(R + size_t(c_row) * p->ldr + c_col, p->ldr, 1, dims, LkoAdd());
  }
  if (p->has_clamp) mma_op.apply_epilogue(LkoClamp{p->lim});
  if (lk_gemm_al && skip > 0)  // shift_m on the aligned twin (2026-12-09): the shifted tile stores its own rows only
    mma_op.store_result_slice(D + size_t(c_row) * p->ldd + c_col, p->ldd, short2(0, skip), short2(BN, BM));
  else if (lk_gemm_al)
    mma_op.store_result(D + size_t(c_row) * p->ldd + c_col, p->ldd);
  else if (skip > 0)
    mma_op.store_result_slice(D + size_t(c_row) * p->ldd + c_col, p->ldd, short2(0, skip), dims);
  else
    mma_op.store_result_safe(D + size_t(c_row) * p->ldd + c_col, p->ldd, dims);
}

#define LKO_GEMM(name, BM, BN, BK, WM, WN, TB)                                                                     \
  template [[host_name(name)]] [[kernel]] void lk_f16o_gemm<BM, BN, BK, WM, WN, TB>(                               \
      const device half*, const device half*, const device half*, device half*, const device half*,                \
      const constant LkF16oGemmParams*, uint, uint, uint3);

// SwiGLU over a [M, 2N] float gate|up GEMM result (one rounding, as the fused kernel) (f16.swiglu_split; 2026-11-11: llama.cpp runs gate and up as plain
// GEMMs + a separate SWIGLU op; at 50 rows our fused two-K-loop SwiGLU GEMM took 18.3 ms vs its 11.9). out[m][j] =
// silu(gu[m][j]) * gu[m][N + j], 4 outputs per thread (N % 4 == 0).
kernel void lk_f16o_swiglu_rows(const device float* gu [[buffer(0)]], device half* out [[buffer(1)]],
                                constant uint2& mn [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  const uint n4 = mn.y / 4, row = gid / n4, c = (gid % n4) * 4;
  if (row >= mn.x) return;
  const float4 g = *(const device float4*)(gu + size_t(row) * 2 * mn.y + c);
  const float4 u = *(const device float4*)(gu + size_t(row) * 2 * mn.y + mn.y + c);
  *(device half4*)(out + size_t(row) * mn.y + c) =
      half4(lko_silu_mul(g.x, u.x), lko_silu_mul(g.y, u.y), lko_silu_mul(g.z, u.z), lko_silu_mul(g.w, u.w));
}
// lk_f16o_swiglu_rows with GeGLU (Gemma; the Q4_0 split path)
kernel void lk_f16o_geglu_rows(const device float* gu [[buffer(0)]], device half* out [[buffer(1)]],
                               constant uint2& mn [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  const uint n4 = mn.y / 4, row = gid / n4, c = (gid % n4) * 4;
  if (row >= mn.x) return;
  const float4 g = *(const device float4*)(gu + size_t(row) * 2 * mn.y + c);
  const float4 u = *(const device float4*)(gu + size_t(row) * 2 * mn.y + mn.y + c);
  *(device half4*)(out + size_t(row) * mn.y + c) =
      half4(lko_gelu_mul(g.x, u.x), lko_gelu_mul(g.y, u.y), lko_gelu_mul(g.z, u.z), lko_gelu_mul(g.w, u.w));
}

// Split-K for small grids (2026-11-11; MLX splits K when the tile count is small and K >= max(M, N): our o / down
// projections at M <= ~256 launch 128 threadgroups on 38 cores). Grid z = split s: A[:, s*kc:(s+1)*kc] @
// B[:, s*kc:(s+1)*kc]^T (B = [N, K] rows) into float partials D[s] ([S, M, N]); lk_f16o_sk_reduce sums them, adds the
// residual and rounds once. kc % BK == 0 (host).
struct LkF16oSkParams {
  int M, N, K, lda, ldb, tiles_n, tiles_m, k_iters, kc;
  int shift_m;  // as LkF16oGemmParams::shift_m (f16.steel_shift_m)
};

// TB = false (2026-12-07, f16.steel_splitk_epi): B = [K, N], the slice is B[s*kc:(s+1)*kc, :]
template <int BM, int BN, int BK, int WM, int WN, bool TB = true>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void lk_f16o_gemm_sk_nt(
    const device half* A [[buffer(0)]], const device half* B [[buffer(1)]], device float* D [[buffer(2)]],
    const constant LkF16oSkParams* p [[buffer(3)]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  using gk = lkm::Gemm<half, float, BM, BN, BK, WM, WN, false, TB, float>;
  threadgroup half As[gk::tgp_mem_size_a];
  threadgroup half Bs[gk::tgp_mem_size_b];
  const int tid_y = tid.y, tid_x = tid.x;
  if (p->tiles_n <= tid_x || p->tiles_m <= tid_y) return;
  const int c_row0 = tid_y * BM, c_col = tid_x * BN, k0 = int(tid.z) * p->kc;
  const bool shift = p->shift_m != 0 && p->M - c_row0 < BM && p->M >= BM;
  const int c_row = shift ? p->M - BM : c_row0;
  const short skip = short(c_row0 - c_row);
  const short tgp_bm = min(BM, p->M - c_row), tgp_bn = min(BN, p->N - c_col);
  thread typename gk::mma_t mma_op(sg, lane);
  const device half* Bt = TB ? B + size_t(c_col) * p->ldb + k0 : B + size_t(k0) * p->ldb + c_col;
  lko_gemm_tile<gk, BM, BN>(A + size_t(c_row) * p->lda + k0, Bt, p->lda, p->ldb, As, Bs, mma_op, tgp_bm, tgp_bn,
                            p->k_iters, 0, sg, lane);
  threadgroup_barrier(mem_flags::mem_none);
  device float* Dt = D + size_t(tid.z) * size_t(p->M) * p->N + size_t(c_row) * p->N + c_col;
  if (skip > 0)
    mma_op.store_result_slice(Dt, p->N, short2(0, skip), short2(tgp_bn, tgp_bm));
  else
    mma_op.store_result_safe(Dt, p->N, short2(tgp_bn, tgp_bm));
}
#define LKO_GEMM_SK(BM, BN, BK, WM, WN)                                                                            \
  template [[host_name("lk_f16o_gemm_sk_nt_" #BM "x" #BN "x" #BK "_" #WM "x" #WN)]] [[kernel]] void                \
  lk_f16o_gemm_sk_nt<BM, BN, BK, WM, WN>(const device half*, const device half*, device float*,                    \
                                         const constant LkF16oSkParams*, uint, uint, uint3);
LKO_GEMM_SK(32, 32, 32, 2, 2)
#undef LKO_GEMM_SK
template [[host_name("lk_f16o_gemm_sk_32x32x32_2x2")]] [[kernel]] void lk_f16o_gemm_sk_nt<32, 32, 32, 2, 2, false>(
    const device half*, const device half*, device float*, const constant LkF16oSkParams*, uint, uint, uint3);

// lk_f16o_sk_reduce with lk_f16o_gemm's full epilogue (2026-12-07, f16.steel_splitk_epi): out = half(clamp(gelu(sum_s
// D[s] + bias[col]) + res)), each step per flag (1 bias, 2 gelu, 4 res, 8 clamp), in lk_f16o_gemm's order
struct LkF16oSkEpi {
  uint mn, S, n, flags;
  float lim;
};
kernel void lk_f16o_sk_reduce_epi(const device float* D [[buffer(0)]], const device half* R [[buffer(1)]],
                                  device half* out [[buffer(2)]], const device half* bias [[buffer(3)]],
                                  constant LkF16oSkEpi& p [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  const uint i = gid * 4;
  if (i >= p.mn) return;
  float4 a = *reinterpret_cast<const device float4*>(D + i);
  for (uint s = 1; s < p.S; ++s) a += *reinterpret_cast<const device float4*>(D + size_t(s) * p.mn + i);
  if (p.flags & 1u) {
    const uint c = i % p.n;  // n % 4 == 0: the 4 elements share a row
    a += float4(float(bias[c]), float(bias[c + 1]), float(bias[c + 2]), float(bias[c + 3]));
  }
  if (p.flags & 2u) a = float4(lko_gelu(a.x), lko_gelu(a.y), lko_gelu(a.z), lko_gelu(a.w));
  if (p.flags & 4u) a += float4(*reinterpret_cast<const device half4*>(R + i));
  if (p.flags & 8u) a = clamp(a, -p.lim, p.lim);
  *reinterpret_cast<device half4*>(out + i) = half4(a);
}

// clamped squared ReLU of the f16-rounded GEMM output (2026-12-21, gemm_relu2c_q80_opt): relu(16 tanh(h / 16))^2,
// h = half(v), with one exp: only h > 0 survives the clamp, where tanh(y) = (1 - e) / (1 + e), e = exp(-2 y) in (0, 1]
// (the MN5 experts kernel's form). precise::tanh in the 64x64 tile epilogue cost more than the separate pass
// (dense_up 512: +1.3 %); this form makes the fused op 1.2-1.3 % faster than GEMM + activation.
struct LkoRelu2c {
  METAL_FUNC float apply(float v) const {
    const float h = float(half(v)), e = exp(-h / 8.0f);
    const float c = h > 0.0f ? 16.0f * (1.0f - e) / (1.0f + e) : 0.0f;
    return c * c;
  }
};
// the same activation in place over f16[n] (gemm_relu2c_q80_opt's paths without it fused: GEMV, few rows)
kernel void lk_f16o_relu2c(device half* y [[buffer(0)]], constant uint& n [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
  if (i < n) y[i] = half(LkoRelu2c().apply(float(y[i])));
}

// out[i] = half(act(sum_s D[s][i] (+ res[i]))) over M * N elements, 4 per thread (N % 4 == 0); act: p.w (0 none,
// 2 relu2c)
kernel void lk_f16o_sk_reduce(const device float* D [[buffer(0)]], const device half* R [[buffer(1)]],
                              device half* out [[buffer(2)]], constant uint4& p [[buffer(3)]],  // {M*N, S, has_res, act}
                              uint gid [[thread_position_in_grid]]) {
  const uint i = gid * 4;
  if (i >= p.x) return;
  float4 a = *reinterpret_cast<const device float4*>(D + i);
  for (uint s = 1; s < p.y; ++s) a += *reinterpret_cast<const device float4*>(D + size_t(s) * p.x + i);
  if (p.z) a += float4(*reinterpret_cast<const device half4*>(R + i));
  if (p.w == 2) {
    const LkoRelu2c r;
    a = float4(r.apply(a.x), r.apply(a.y), r.apply(a.z), r.apply(a.w));
  }
  *reinterpret_cast<device half4*>(out + i) = half4(a);
}

// BK = 32: M2 Max, [2048 x 2048] @ [2048 x 4096]: 4.53 ms vs 5.14 ms with BK = 16 (64x32 / 32x64 / WM 1 and a
// swizzle were not better). The 32x32 tiles serve small grids (more threadgroups), where the GEMM is bandwidth-bound.
LKO_GEMM("lk_f16o_gemm_64x64", 64, 64, 32, 2, 2, false)
LKO_GEMM("lk_f16o_gemm_32x32", 32, 32, 32, 2, 2, false)
LKO_GEMM("lk_f16o_gemm_64x64_nt", 64, 64, 32, 2, 2, true)
// double-buffered aligned variant (used only with function constant 41 = lk_gemm_al: full tiles; f16.gemm_db)
template [[host_name("lk_f16o_gemm_64x64_nt_db")]] [[kernel]] void lk_f16o_gemm<64, 64, 32, 2, 2, true, float, true>(
    const device half*, const device half*, const device half*, device half*, const device half*,
    const constant LkF16oGemmParams*, uint, uint, uint3);
LKO_GEMM("lk_f16o_gemm_32x32_nt", 32, 32, 32, 2, 2, true)
// Tile variants for tuning (RuntimeOptions f16.steel_small / f16.steel_big = "BMxBNxBK_WMxWN"; 2026-11-09). MLX picks
// 64x64x16 (2x2) for half GEMMs on M2 Pro / Max-class GPUs and 64x32x32 for transposed B on other classes.
#define LKO_GEMM_TILE(BM, BN, BK, WM, WN)                                                                          \
  LKO_GEMM("lk_f16o_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN, BM, BN, BK, WM, WN, false)                          \
  LKO_GEMM("lk_f16o_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_nt", BM, BN, BK, WM, WN, true)
LKO_GEMM_TILE(32, 32, 16, 2, 2)
LKO_GEMM_TILE(32, 64, 16, 1, 2)
LKO_GEMM_TILE(32, 64, 32, 2, 2)
LKO_GEMM_TILE(64, 32, 32, 2, 2)
LKO_GEMM_TILE(64, 64, 16, 2, 2)
LKO_GEMM_TILE(64, 64, 16, 1, 2)
// small-M shapes (2026-11-11: few prompt rows x many weight rows; each simdgroup owns a wider N slice)
LKO_GEMM_TILE(32, 128, 32, 1, 4)
LKO_GEMM_TILE(32, 128, 16, 1, 4)
LKO_GEMM_TILE(32, 64, 32, 1, 2)
LKO_GEMM_TILE(64, 128, 32, 2, 4)
LKO_GEMM_TILE(64, 128, 16, 2, 4)
// big-M shapes (I4.60d, 2026-11-14: MPSGraph's GEMM is 5-10 % ahead at M = 2048; more simdgroups per B tile)
LKO_GEMM_TILE(128, 64, 32, 4, 2)
LKO_GEMM_TILE(128, 64, 16, 4, 2)

// ---- LayerNorm fused into the following GEMM (prologue fusion) ------------------------------------------------------
// D[M, N] = epilogue(LN(A)[M, K] @ B[K, N]), LN(a) = half((a - mean) * rstd * gamma + beta) per row, exactly the
// standalone lk_f16_layernorm_v4_1p formula (one shifted float2 reduction). Each threadgroup first computes the row
// statistics of its BM rows over the whole K (the rows are re-read from cache by every column tile: K = 1024 x BM rows
// = 64 KB at 32 rows), then runs the K loop with the A tile normalized in threadgroup memory right after its load (each
// thread transforms only the elements it wrote, so no extra barrier). Encoder ln1 -> qkv and ln2 -> fc1 of Qwen3-ASR
// (2026-12-09, S10: the standalone LayerNorm lost to mx.fast.layer_norm at <= 383 rows; PyTorch "towards free
// normalization" / CUTLASS example 37 apply the normalization in the next GEMM's operand load). K % BK == 0, K % 4 == 0.
struct LkF16oLnParams {
  float eps;
};

template <int BM, int BN, int BK, int WM, int WN>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void lk_f16o_gemm_ln(
    const device half* A [[buffer(0)]], const device half* B [[buffer(1)]], const device half* bias [[buffer(2)]],
    device half* D [[buffer(3)]], const device half* gam [[buffer(4)]], const constant LkF16oGemmParams* p [[buffer(5)]],
    const device half* bet [[buffer(6)]], const constant LkF16oLnParams* lp [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  using gk = lkm::Gemm<half, half, BM, BN, BK, WM, WN, false, false, float>;
  threadgroup half As[gk::tgp_mem_size_a];
  threadgroup half Bs[gk::tgp_mem_size_b];
  threadgroup float mu[BM], rs[BM];
  const int tid_y = ((tid.y) << p->swizzle_log) + ((tid.x) & ((1 << p->swizzle_log) - 1));
  const int tid_x = (tid.x) >> p->swizzle_log;
  if (p->tiles_n <= tid_x || p->tiles_m <= tid_y) return;
  const int c_row = tid_y * BM, c_col = tid_x * BN;
  const short tgp_bm = min(BM, p->M - c_row), tgp_bn = min(BN, p->N - c_col);
  const int K = p->K;
  // row statistics: one simdgroup per row, half4 loads
  for (short r = short(sg); r < tgp_bm; r += WM * WN) {
    const device half* xr = A + size_t(c_row + r) * p->lda;
    const float shift = float(xr[0]);
    float2 acc = float2(0.0f);
    for (int c = int(lane) * 4; c < K; c += 128) {
      const float4 d = float4(*reinterpret_cast<const device half4*>(xr + c)) - shift;
      acc += float2((d.x + d.y) + (d.z + d.w), dot(d, d));
    }
    acc = simd_sum(acc);
    if (lane == 0) {
      const float md = acc.x / float(K);
      mu[r] = shift + md;
      rs[r] = rsqrt(max(acc.y / float(K) - md * md, 0.0f) + lp->eps);
    }
  }
  thread typename gk::mma_t mma_op(sg, lane);
  thread typename gk::loader_a_t la(A + size_t(c_row) * p->lda, p->lda, As, sg, lane);
  thread typename gk::loader_b_t lb(B + size_t(c_col), p->ldb, Bs, sg, lane);
  using LA = typename gk::loader_a_t;
  const short2 da = short2(BK, tgp_bm), db = short2(tgp_bn, BK);
  for (int k = 0; k < p->gemm_k_iterations; ++k) {
    threadgroup_barrier(mem_flags::mem_threadgroup);  // also orders the statistics before their first use
    if (tgp_bm == BM) la.load_unsafe();
    else la.load_safe(da);
    // normalize this thread's own runs of the staged A tile
    const int k0 = k * BK + la.bj;
    float g[LA::VW], b[LA::VW];
    LKM_UNROLL
    for (short e = 0; e < LA::VW; ++e) {
      g[e] = float(gam[k0 + e]);
      b[e] = float(bet[k0 + e]);
    }
    LKM_UNROLL
    for (short r = 0; r < LA::PASSES; ++r) {
      const short row = la.bi + r * LA::TROWS;
      if (!la.row_in(r) || row >= tgp_bm) continue;
      threadgroup half* d = la.dst + r * LA::TROWS * gk::lda_tgp;
      const float m = mu[row], s = rs[row];
      LKM_UNROLL
      for (short e = 0; e < LA::VW; ++e) d[e] = half((float(d[e]) - m) * s * g[e] + b[e]);
    }
    if (tgp_bn == BN) lb.load_unsafe();
    else lb.load_safe(db);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mma_op.mma(As, Bs);
    la.next();
    lb.next();
  }
  threadgroup_barrier(mem_flags::mem_none);
  const short2 dims = short2(tgp_bn, tgp_bm);
  if (p->has_bias) mma_op.apply_epilogue_safe(bias + c_col, 0, 1, dims, LkoAdd());
  if (p->act == 1) mma_op.apply_epilogue(LkoGelu());
  mma_op.store_result_safe(D + size_t(c_row) * p->ldd + c_col, p->ldd, dims);
}

#define LKO_GEMM_LN(BM, BN, BK, WM, WN)                                                                             \
  template [[host_name("lk_f16o_gemm_ln_" #BM "x" #BN "x" #BK "_" #WM "x" #WN)]] [[kernel]] void                    \
  lk_f16o_gemm_ln<BM, BN, BK, WM, WN>(const device half*, const device half*, const device half*, device half*,     \
                                       const device half*, const constant LkF16oGemmParams*, const device half*,     \
                                       const constant LkF16oLnParams*, uint, uint, uint3);
LKO_GEMM_LN(32, 32, 32, 2, 2)
LKO_GEMM_LN(64, 32, 32, 2, 2)
LKO_GEMM_LN(64, 64, 32, 2, 2)
// metal-flash-attention's all-16-bit block (48x48x32, 2x2 simdgroups = 24x24 each; 2026-12-01 research, L8.21)
LKO_GEMM_TILE(48, 48, 32, 2, 2)

// One-loop SwiGLU tile (2026-11-30, E2E L8.10 K1; research docs/impl-notes/llama3-mac-long-prefill-research.md): each
// K step stages the A tile once and both B tiles (gate, up) into two threadgroup buffers, then both MMAs. The two-loop
// kernel below stages A twice and walks K twice (SwiGLU is ~51 % of the 8B prefill GEMM time).
template <typename gk, int BM, int BN, bool MA, bool NA>
METAL_FUNC void lko_swiglu_loop(thread typename gk::loader_a_t& la, thread typename gk::loader_b_t& lg,
                                thread typename gk::loader_b_t& lu, threadgroup half* As, threadgroup half* Bg,
                                threadgroup half* Bu, thread typename gk::mma_t& gate, thread typename gk::mma_t& up,
                                short tgp_bm, short tgp_bn, int k_iters, short lbk, short bk, bool tb) {
  const short2 dA = short2(bk, tgp_bm);
  const short2 dB = tb ? short2(bk, tgp_bn) : short2(tgp_bn, bk);
  for (int k = 0; k < k_iters; k++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (MA) la.load_unsafe(); else la.load_safe(dA);
    if (NA) { lg.load_unsafe(); lu.load_unsafe(); } else { lg.load_safe(dB); lu.load_safe(dB); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gate.mma(As, Bg);
    up.mma(As, Bu);
    la.next();
    lg.next();
    lu.next();
  }
  if (lbk > 0) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    la.load_safe(short2(lbk, tgp_bm));
    const short2 dBl = tb ? short2(lbk, tgp_bn) : short2(tgp_bn, lbk);
    lg.load_safe(dBl);
    lu.load_safe(dBl);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gate.mma(As, Bg);
    up.mma(As, Bu);
  }
}

template <int BM, int BN, int BK, int WM, int WN, bool TB>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void lk_f16o_gemm_swiglu1(
    const device half* A [[buffer(0)]], const device half* B [[buffer(1)]], device half* D [[buffer(2)]],
    const constant LkF16oGemmParams* p [[buffer(3)]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  using gk = lkm::Gemm<half, half, BM, BN, BK, WM, WN, false, TB, float>;
  threadgroup half As[gk::tgp_mem_size_a];
  threadgroup half Bg[gk::tgp_mem_size_b];
  threadgroup half Bu[gk::tgp_mem_size_b];
  const int tid_y = ((tid.y) << p->swizzle_log) + ((tid.x) & ((1 << p->swizzle_log) - 1));
  const int tid_x = (tid.x) >> p->swizzle_log;
  if (p->tiles_n <= tid_x || p->tiles_m <= tid_y) return;
  const int c_row0 = tid_y * BM, c_col = tid_x * BN;
  const bool shift = p->shift_m != 0 && p->M - c_row0 < BM && p->M >= BM;
  const int c_row = shift ? p->M - BM : c_row0;
  const short skip = short(c_row0 - c_row);
  const short tgp_bm = min(BM, p->M - c_row), tgp_bn = min(BN, p->N - c_col);
  const short lbk = p->K - p->gemm_k_iterations * BK;
  const device half* Ar = A + size_t(c_row) * p->lda;
  const device half* Bgp = TB ? B + size_t(c_col) * p->ldb : B + c_col;
  const device half* Bup = TB ? B + size_t(p->N + c_col) * p->ldb : B + p->N + c_col;
  thread typename gk::loader_a_t la(Ar, p->lda, As, sg, lane);
  thread typename gk::loader_b_t lg(Bgp, p->ldb, Bg, sg, lane);
  thread typename gk::loader_b_t lu(Bup, p->ldb, Bu, sg, lane);
  thread typename gk::mma_t gate(sg, lane);
  thread typename gk::mma_t up(sg, lane);
  if (tgp_bm == BM && tgp_bn == BN)
    lko_swiglu_loop<gk, BM, BN, true, true>(la, lg, lu, As, Bg, Bu, gate, up, tgp_bm, tgp_bn, p->gemm_k_iterations, lbk, BK, TB);
  else if (tgp_bn == BN)
    lko_swiglu_loop<gk, BM, BN, false, true>(la, lg, lu, As, Bg, Bu, gate, up, tgp_bm, tgp_bn, p->gemm_k_iterations, lbk, BK, TB);
  else if (tgp_bm == BM)
    lko_swiglu_loop<gk, BM, BN, true, false>(la, lg, lu, As, Bg, Bu, gate, up, tgp_bm, tgp_bn, p->gemm_k_iterations, lbk, BK, TB);
  else
    lko_swiglu_loop<gk, BM, BN, false, false>(la, lg, lu, As, Bg, Bu, gate, up, tgp_bm, tgp_bn, p->gemm_k_iterations, lbk, BK, TB);
  threadgroup_barrier(mem_flags::mem_none);
  constexpr short NE = decltype(gate.Ctile)::kElemsPerTile;
  LKM_UNROLL
  for (short i = 0; i < NE; i++) gate.Ctile.elems()[i] = lko_silu_mul(gate.Ctile.elems()[i], up.Ctile.elems()[i]);
  if (skip > 0)
    gate.store_result_slice(D + size_t(c_row) * p->ldd + c_col, p->ldd, short2(0, skip), short2(tgp_bn, tgp_bm));
  else
    gate.store_result_safe(D + size_t(c_row) * p->ldd + c_col, p->ldd, short2(tgp_bn, tgp_bm));
}
#define LKO_GEMM_SWIGLU1(name, BM, BN, BK, WM, WN, TB)                                                             \
  template [[host_name(name)]] [[kernel]] void lk_f16o_gemm_swiglu1<BM, BN, BK, WM, WN, TB>(                       \
      const device half*, const device half*, device half*, const constant LkF16oGemmParams*, uint, uint, uint3);
LKO_GEMM_SWIGLU1("lk_f16o_gemm_swiglu1_64x64", 64, 64, 32, 2, 2, false)
LKO_GEMM_SWIGLU1("lk_f16o_gemm_swiglu1_32x32", 32, 32, 32, 2, 2, false)
LKO_GEMM_SWIGLU1("lk_f16o_gemm_swiglu1_64x64_nt", 64, 64, 32, 2, 2, true)
LKO_GEMM_SWIGLU1("lk_f16o_gemm_swiglu1_32x32_nt", 32, 32, 32, 2, 2, true)

// SwiGLU GEMM: B = [gate | up] [K, 2N] (N = p->N output columns, ldb = 2N): the threadgroup computes the gate tile
// (columns c_col..) and the up tile (columns N + c_col..) of the same rows, then D = silu(g) * u from the float
// accumulators (one rounding). A is read twice (the second pass mostly from cache).
template <int BM, int BN, int BK, int WM, int WN, bool TB, typename AT = float>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void lk_f16o_gemm_swiglu(
    const device half* A [[buffer(0)]], const device half* B [[buffer(1)]], device half* D [[buffer(2)]],
    const constant LkF16oGemmParams* p [[buffer(3)]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  using gk = lkm::Gemm<half, half, BM, BN, BK, WM, WN, false, TB, AT>;
  threadgroup half As[gk::tgp_mem_size_a];
  threadgroup half Bs[gk::tgp_mem_size_b];
  const int tid_y = ((tid.y) << p->swizzle_log) + ((tid.x) & ((1 << p->swizzle_log) - 1));
  const int tid_x = (tid.x) >> p->swizzle_log;
  if (p->tiles_n <= tid_x || p->tiles_m <= tid_y) return;
  const int c_row0 = tid_y * BM, c_col = tid_x * BN;
  const bool shift = p->shift_m != 0 && p->M - c_row0 < BM && p->M >= BM;  // as lk_f16o_gemm (f16.steel_shift_m)
  const int c_row = shift ? p->M - BM : c_row0;
  const short skip = short(c_row0 - c_row);
  const short tgp_bm = min(BM, p->M - c_row), tgp_bn = min(BN, p->N - c_col);
  const short lbk = p->K - p->gemm_k_iterations * BK;
  const device half* Ar = A + size_t(c_row) * p->lda;
  // TB: B = [gate ; up] [2N, K] (rows), ldb = K; else [gate | up] [K, 2N] (columns), ldb = 2N
  const device half* Bg = TB ? B + size_t(c_col) * p->ldb : B + c_col;
  const device half* Bu = TB ? B + size_t(p->N + c_col) * p->ldb : B + p->N + c_col;
  thread typename gk::mma_t gate(sg, lane);
  lko_gemm_tile<gk, BM, BN>(Ar, Bg, p->lda, p->ldb, As, Bs, gate, tgp_bm, tgp_bn, p->gemm_k_iterations, lbk, sg, lane);
  thread typename gk::mma_t up(sg, lane);
  lko_gemm_tile<gk, BM, BN>(Ar, Bu, p->lda, p->ldb, As, Bs, up, tgp_bm, tgp_bn, p->gemm_k_iterations, lbk, sg, lane);
  threadgroup_barrier(mem_flags::mem_none);
  constexpr short NE = decltype(gate.Ctile)::kElemsPerTile;
  LKM_UNROLL
  for (short i = 0; i < NE; i++) gate.Ctile.elems()[i] = lko_silu_mul(gate.Ctile.elems()[i], up.Ctile.elems()[i]);
  if (skip > 0)
    gate.store_result_slice(D + size_t(c_row) * p->ldd + c_col, p->ldd, short2(0, skip), short2(tgp_bn, tgp_bm));
  else
    gate.store_result_safe(D + size_t(c_row) * p->ldd + c_col, p->ldd, short2(tgp_bn, tgp_bm));
}

#define LKO_GEMM_SWIGLU(name, BM, BN, BK, WM, WN, TB)                                                              \
  template [[host_name(name)]] [[kernel]] void lk_f16o_gemm_swiglu<BM, BN, BK, WM, WN, TB>(                        \
      const device half*, const device half*, device half*, const constant LkF16oGemmParams*, uint, uint, uint3);

LKO_GEMM_SWIGLU("lk_f16o_gemm_swiglu_64x64", 64, 64, 32, 2, 2, false)
LKO_GEMM_SWIGLU("lk_f16o_gemm_swiglu_32x32", 32, 32, 32, 2, 2, false)
LKO_GEMM_SWIGLU("lk_f16o_gemm_swiglu_64x64_nt", 64, 64, 32, 2, 2, true)
LKO_GEMM_SWIGLU("lk_f16o_gemm_swiglu_32x32_nt", 32, 32, 32, 2, 2, true)
// ---- SwiGLU on the interleaved view of [gate ; up] (f16.swiglu_il, 2026-12-03) -------------------------------------
// Research: arXiv 2607.02521 (gate / up in alternating columns, one GEMM, SwiGLU in the epilogue) and cuDNN's SM100
// GEMM+SwiGLU; our disassembly: the fused two-accumulator kernel needs 101 GPRs (64x64) and spills on 1x2 tiles, while
// one accumulator set on the 1x2 tile runs 2.05 instructions per MMA. The B loader builds the interleaved view on the
// fly (no weight layout change): tile row 2i = gate row j0 + i, row 2i + 1 = up row N + j0 + i, so every lane's fragment
// pair (columns 2j, 2j + 1) holds (gate_j, up_j): out[r][j0 + j] = half(silu(g) * u) with one rounding, no shuffles.
template <short BN, short BK, short DLD, short TGP>
struct LkoGuLoaderB {
  LKM_CONST short VW = lkm::run_width(short(BN * BK / TGP), BK);
  LKM_CONST short TCOLS = BK / VW;
  LKM_CONST short TROWS = TGP / TCOLS;
  LKM_CONST short PASSES = BN / TROWS;
  static_assert(TGP % TCOLS == 0 && BN % TROWS == 0 && TROWS % 2 == 0, "gate|up loader: tile / threads");
  struct Run {
    half v[VW];
  };
  const short bi, bj;
  threadgroup half* dst;
  const device half* src;
  const size_t step;  // device distance between this thread's rows of consecutive passes (TROWS / 2 weight rows)

  METAL_FUNC LkoGuLoaderB(const device half* W, int ld, int n, int j0, threadgroup half* dst_, ushort sg, ushort lane)
      : bi(short((sg * 32 + lane) / TCOLS)), bj(short(VW * ((sg * 32 + lane) % TCOLS))), dst(dst_ + bi * DLD + bj),
        src(W + (size_t(bi & 1) * n + j0 + (bi >> 1)) * ld + bj), step(size_t(TROWS / 2) * ld) {}

  METAL_FUNC void load_unsafe() const {
    LKM_UNROLL
    for (short r = 0; r < PASSES; ++r)
      *reinterpret_cast<threadgroup Run*>(dst + r * TROWS * DLD) = *reinterpret_cast<const device Run*>(src + r * step);
  }
  // rows: valid tile rows (2 x valid outputs); K always full (K % BK == 0, the host checks)
  METAL_FUNC void load_safe(short rows) const {
    LKM_UNROLL
    for (short r = 0; r < PASSES; ++r) {
      threadgroup half* d = dst + r * TROWS * DLD;
      if (bi + r * TROWS < rows) *reinterpret_cast<threadgroup Run*>(d) = *reinterpret_cast<const device Run*>(src + r * step);
      else {
        LKM_UNROLL
        for (short e = 0; e < VW; ++e) d[e] = half(0);
      }
    }
  }
  METAL_FUNC void next() thread { src += BK; }
};

// A [M, K] @ view^T: p->N = outputs (n), ldb = K; tile = BM rows x BN interleaved columns (BN / 2 outputs)
template <int BM, int BN, int BK, int WM, int WN>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void lk_f16o_gemm_swiglu_il(
    const device half* A [[buffer(0)]], const device half* B [[buffer(1)]], device half* D [[buffer(2)]],
    const constant LkF16oGemmParams* p [[buffer(3)]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  using gk = lkm::Gemm<half, half, BM, BN, BK, WM, WN, false, true, float>;
  threadgroup half As[gk::tgp_mem_size_a];
  threadgroup half Bs[gk::tgp_mem_size_b];
  const int tid_y = ((tid.y) << p->swizzle_log) + ((tid.x) & ((1 << p->swizzle_log) - 1));
  const int tid_x = (tid.x) >> p->swizzle_log;
  if (p->tiles_n <= tid_x || p->tiles_m <= tid_y) return;
  const int c_row = tid_y * BM, j0 = tid_x * (BN / 2);
  const short tgp_bm = min(BM, p->M - c_row), outs = min(BN / 2, p->N - j0), tgp_rows = short(2 * outs);
  thread typename gk::loader_a_t la(A + size_t(c_row) * p->lda, p->lda, As, sg, lane);
  thread LkoGuLoaderB<BN, BK, gk::ldb_tgp, gk::tgp_size> lb(B, p->ldb, p->N, j0, Bs, sg, lane);
  thread typename gk::mma_t mma(sg, lane);
  const short2 da(BK, tgp_bm);
  const bool full = tgp_bm == BM && outs == BN / 2;
  for (int k = 0; k < p->gemm_k_iterations; ++k) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (full) {
      la.load_unsafe();
      lb.load_unsafe();
    } else {
      la.load_safe(da);
      lb.load_safe(tgp_rows);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mma.mma(As, Bs);
    la.next();
    lb.next();
  }
  // epilogue: fragment pair (columns 2j, 2j + 1 of the tile) = (gate, up) of output j0 + j
  device half* Dr = D + size_t(c_row + mma.sm) * p->ldd + j0 + mma.sn / 2;
  LKM_UNROLL
  for (short i = 0; i < gk::mma_t::TM; ++i) {
    if (mma.sm + i * gk::mma_t::TM_stride >= tgp_bm) continue;
    LKM_UNROLL
    for (short j = 0; j < gk::mma_t::TN; ++j) {
      const short c = mma.sn + j * gk::mma_t::TN_stride;  // even
      if (c >= tgp_rows) continue;
      const thread auto& f = mma.Ctile.frag_at(i, j);
      Dr[size_t(i * gk::mma_t::TM_stride) * p->ldd + (j * gk::mma_t::TN_stride) / 2] = half(lko_silu_mul(f.x, f.y));
    }
  }
}
#define LKO_GEMM_SWIGLU_IL(BM, BN, BK, WM, WN)                                                                     \
  template [[host_name("lk_f16o_gemm_swiglu_il_" #BM "x" #BN "x" #BK "_" #WM "x" #WN)]] [[kernel]] void          \
  lk_f16o_gemm_swiglu_il<BM, BN, BK, WM, WN>(const device half*, const device half*, device half*,                 \
                                             const constant LkF16oGemmParams*, uint, uint, uint3);
LKO_GEMM_SWIGLU_IL(64, 64, 16, 1, 2)
LKO_GEMM_SWIGLU_IL(64, 64, 32, 2, 2)
LKO_GEMM_SWIGLU_IL(32, 64, 32, 2, 2)
LKO_GEMM_SWIGLU_IL(32, 32, 32, 2, 2)

// half A / B fragments, float accumulators (opt-in f16.gemm_frag16 = 1; lkm::HalfFrag, own core, 2026-12-03)
#define LKO_GEMM_HF(BM, BN, BK, WM, WN, TB, sfx)                                                                   \
  template [[host_name("lk_f16o_gemm_" sfx "_hf")]] [[kernel]] void lk_f16o_gemm<BM, BN, BK, WM, WN, TB, lkm::HalfFrag>( \
      const device half*, const device half*, const device half*, device half*, const device half*,                \
      const constant LkF16oGemmParams*, uint, uint, uint3);                                                         \
  template [[host_name("lk_f16o_gemm_swiglu_" sfx "_hf")]] [[kernel]] void                                         \
  lk_f16o_gemm_swiglu<BM, BN, BK, WM, WN, TB, lkm::HalfFrag>(const device half*, const device half*, device half*, \
                                                            const constant LkF16oGemmParams*, uint, uint, uint3);
LKO_GEMM_HF(64, 64, 32, 2, 2, false, "64x64")
LKO_GEMM_HF(64, 64, 32, 2, 2, true, "64x64_nt")
LKO_GEMM_HF(32, 32, 32, 2, 2, false, "32x32")
LKO_GEMM_HF(32, 32, 32, 2, 2, true, "32x32_nt")
// the big-M tiles' SwiGLU twins (f16.steel_big = 128x64x32_4x2 / 128x64x16_4x2 on a Llama graph, 2026-11-30 L8.10 S2)
LKO_GEMM_SWIGLU("lk_f16o_gemm_swiglu_128x64x32_4x2", 128, 64, 32, 4, 2, false)
LKO_GEMM_SWIGLU("lk_f16o_gemm_swiglu_128x64x32_4x2_nt", 128, 64, 32, 4, 2, true)
LKO_GEMM_SWIGLU("lk_f16o_gemm_swiglu_128x64x16_4x2", 128, 64, 16, 4, 2, false)
LKO_GEMM_SWIGLU("lk_f16o_gemm_swiglu_128x64x16_4x2_nt", 128, 64, 16, 4, 2, true)
LKO_GEMM_SWIGLU("lk_f16o_gemm_swiglu_48x48x32_2x2", 48, 48, 32, 2, 2, false)
LKO_GEMM_SWIGLU("lk_f16o_gemm_swiglu_48x48x32_2x2_nt", 48, 48, 32, 2, 2, true)
#define LKO_GEMM_SWIGLU_TILE(BM, BN, BK, WM, WN)                                                                   \
  LKO_GEMM_SWIGLU("lk_f16o_gemm_swiglu_" #BM "x" #BN "x" #BK "_" #WM "x" #WN, BM, BN, BK, WM, WN, false)            \
  LKO_GEMM_SWIGLU("lk_f16o_gemm_swiglu_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_nt", BM, BN, BK, WM, WN, true)
LKO_GEMM_SWIGLU_TILE(32, 32, 16, 2, 2)
LKO_GEMM_SWIGLU_TILE(32, 64, 16, 1, 2)
LKO_GEMM_SWIGLU_TILE(32, 64, 32, 2, 2)
LKO_GEMM_SWIGLU_TILE(64, 32, 32, 2, 2)
LKO_GEMM_SWIGLU_TILE(64, 64, 16, 2, 2)
LKO_GEMM_SWIGLU_TILE(64, 64, 16, 1, 2)
LKO_GEMM_SWIGLU_TILE(32, 128, 32, 1, 4)
LKO_GEMM_SWIGLU_TILE(32, 128, 16, 1, 4)
LKO_GEMM_SWIGLU_TILE(32, 64, 32, 1, 2)
LKO_GEMM_SWIGLU_TILE(64, 128, 32, 2, 4)
LKO_GEMM_SWIGLU_TILE(64, 128, 16, 2, 4)

// ---- M = 1: GEMV ----------------------------------------------------------------------------------------------------

struct LkF16oGemvParams {
  uint k, n, ldw;  // n output columns; w row stride ldw (= n, or 2n for SwiGLU's [gate | up])
  uint has_bias, act, has_res, has_clamp;
  float lim;
};

// Partial sums of columns c .. c+3 over the K slice rows s, s + KS, ... (4 rows in flight per step). Vector loads when
// the row is 8-byte aligned and the 4 columns exist, else guarded scalar loads.
template <uint KS, typename XP>
METAL_FUNC float4 lko_gemv_cols(XP x, const device half* w, uint k, uint ldw, uint n, uint c, uint s,
                                bool vec) {
  float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if (vec) {
    const device half* wc = w + c;
    uint r = s;
    for (; r + 7 * KS < k; r += 8 * KS) {
      half4 wv[8];
      _Pragma("clang loop unroll(full)")
      for (uint u = 0; u < 8; ++u) wv[u] = *reinterpret_cast<const device half4*>(wc + size_t(r + u * KS) * ldw);
      a0 = fma(float(x[r]), float4(wv[0]), a0);
      a1 = fma(float(x[r + KS]), float4(wv[1]), a1);
      a2 = fma(float(x[r + 2 * KS]), float4(wv[2]), a2);
      a3 = fma(float(x[r + 3 * KS]), float4(wv[3]), a3);
      a0 = fma(float(x[r + 4 * KS]), float4(wv[4]), a0);
      a1 = fma(float(x[r + 5 * KS]), float4(wv[5]), a1);
      a2 = fma(float(x[r + 6 * KS]), float4(wv[6]), a2);
      a3 = fma(float(x[r + 7 * KS]), float4(wv[7]), a3);
    }
    for (; r < k; r += KS) a0 = fma(float(x[r]), float4(*reinterpret_cast<const device half4*>(wc + size_t(r) * ldw)), a0);
  } else {
    for (uint r = s; r < k; r += KS) {
      const float xv = float(x[r]);
      const device half* wr = w + size_t(r) * ldw;
      for (uint e = 0; e < 4; ++e)
        if (c + e < n) a0[e] = fma(xv, float(wr[c + e]), a0[e]);
    }
  }
  return (a0 + a1) + (a2 + a3);
}

// Sums the partials of the KS slices of each column group: lanes of one simdgroup first (shuffles), then the 8
// simdgroups through threadgroup memory. Returns the total on threads tid < CW.
template <uint CW>
METAL_FUNC float4 lko_gemv_reduce(float4 acc, threadgroup float4 (*part)[CW], uint tid, uint lane, uint sg) {
  _Pragma("clang loop unroll(full)")
  for (uint o = CW; o < 32; o *= 2) acc += simd_shuffle_xor(acc, o);
  if (lane < CW) part[sg][lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float4 r = 0.0f;
  if (tid < CW) {
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 8; ++i) r += part[i][tid];
  }
  return r;
}

// out[n] = epilogue(sum_k x[k] w[k, n]) for x [1, K], w [K, ldw]. One 256-thread threadgroup per 4 * CW output
// columns: thread = (column group tid % CW, K slice tid / CW). SWIGLU: columns c of the gate half and n + c of the up
// half, out = silu(g) * u.
template <uint CW, bool SWIGLU>
[[kernel]] void lk_f16o_gemv(const device half* x [[buffer(0)]], const device half* w [[buffer(1)]],
                             const device half* bias [[buffer(2)]], device half* out [[buffer(3)]],
                             const device half* res [[buffer(4)]], constant LkF16oGemvParams& p [[buffer(5)]],
                             uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint KS = 256 / CW;
  threadgroup float4 part[8][CW];
  const uint c = (tg * CW + tid % CW) * 4, s = tid / CW;
  const bool live = c < p.n;
  const bool vec = live && c + 4 <= p.n && (p.ldw % 4) == 0 && (!SWIGLU || (p.n % 4) == 0);
  float4 acc = live ? lko_gemv_cols<KS>(x, w, p.k, p.ldw, p.n, c, s, vec) : 0.0f;
  float4 g = lko_gemv_reduce<CW>(acc, part, tid, lane, sg);
  float4 u = 0.0f;
  if (SWIGLU) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc = live ? lko_gemv_cols<KS>(x, w + p.n, p.k, p.ldw, p.n, c, s, vec) : 0.0f;
    u = lko_gemv_reduce<CW>(acc, part, tid, lane, sg);
  }
  if (tid >= CW || !live) return;
  for (uint e = 0; e < 4; ++e) {
    if (c + e >= p.n) break;
    float r = g[e];
    if (SWIGLU) {
      r = lko_silu_mul(r, u[e]);
    } else {
      if (p.has_bias) r += float(bias[c + e]);
      if (p.act == 1) r = lko_gelu(r);
      if (p.has_res) r += float(res[c + e]);
      if (p.has_clamp) r = clamp(r, -p.lim, p.lim);
    }
    out[c + e] = half(r);
  }
}

#define LKO_GEMV(name, CW, SW)                                                                                     \
  template [[host_name(name)]] [[kernel]] void lk_f16o_gemv<CW, SW>(                                               \
      const device half*, const device half*, const device half*, device half*, const device half*,                \
      constant LkF16oGemvParams&, uint, uint, uint, uint);

LKO_GEMV("lk_f16o_gemv_c2", 2, false)
LKO_GEMV("lk_f16o_gemv_c4", 4, false)
LKO_GEMV("lk_f16o_gemv_c8", 8, false)
LKO_GEMV("lk_f16o_gemv_c16", 16, false)
LKO_GEMV("lk_f16o_gemv_c2_swiglu", 2, true)
LKO_GEMV("lk_f16o_gemv_c4_swiglu", 4, true)
LKO_GEMV("lk_f16o_gemv_c8_swiglu", 8, true)
LKO_GEMV("lk_f16o_gemv_c16_swiglu", 16, true)

// ---- rmsnorm + GEMV (M = 1): out = y(rmsnorm(x, gamma) @ w), y = identity or SwiGLU ---------------------------------
// The prologue is lk_f16_rmsnorm with 256 threads (same strided sums, simd_sum, then the 8 simdgroup partials in
// order: the same r, bit for bit), each threadgroup normalizing the row into threadgroup memory; then lk_f16o_gemv's
// K-split over it. Saves the rmsnorm dispatch before the decode step's qkv and gate|up GEMVs.
constant constexpr uint LKO_RMS_MAXK = 4096;
struct LkF16oRmsGemvParams {
  uint k, n, ldw;
  float eps;
};
template <uint CW, bool SWIGLU>
[[kernel]] void lk_f16o_rms_gemv(const device half* x [[buffer(0)]], const device half* gam [[buffer(1)]],
                                 const device half* w [[buffer(2)]], device half* out [[buffer(3)]],
                                 constant LkF16oRmsGemvParams& p [[buffer(4)]],
                                 uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint KS = 256 / CW;
  alignas(16) threadgroup half xs[LKO_RMS_MAXK];  // 16-byte aligned: lko_x4v half4 loads
  threadgroup float red[8];
  threadgroup float4 part[8][CW];
  float s = 0.0f;
  for (uint c = tid; c < p.k; c += 256) {
    const float v = float(x[c]);
    s += v * v;
  }
  s = simd_sum(s);
  if (lane == 0) red[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint i = 0; i < 8; ++i) tot += red[i];
  const float r = rsqrt(tot / float(p.k) + p.eps);
  for (uint c = tid; c < p.k; c += 256) xs[c] = half(float(gam[c]) * float(half(float(x[c]) * r)));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const threadgroup half* xv = xs;
  const uint c = (tg * CW + tid % CW) * 4, sl = tid / CW;
  const bool live = c < p.n;
  const bool vec = live && c + 4 <= p.n && (p.ldw % 4) == 0 && (!SWIGLU || (p.n % 4) == 0);
  float4 acc = live ? lko_gemv_cols<KS>(xv, w, p.k, p.ldw, p.n, c, sl, vec) : 0.0f;
  float4 g = lko_gemv_reduce<CW>(acc, part, tid, lane, sg);
  float4 u = 0.0f;
  if (SWIGLU) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc = live ? lko_gemv_cols<KS>(xv, w + p.n, p.k, p.ldw, p.n, c, sl, vec) : 0.0f;
    u = lko_gemv_reduce<CW>(acc, part, tid, lane, sg);
  }
  if (tid >= CW || !live) return;
  for (uint e = 0; e < 4; ++e) {
    if (c + e >= p.n) break;
    out[c + e] = half(SWIGLU ? lko_silu_mul(g[e], u[e]) : g[e]);
  }
}

#define LKO_RMS_GEMV(name, CW, SW)                                                                                 \
  template [[host_name(name)]] [[kernel]] void lk_f16o_rms_gemv<CW, SW>(                                           \
      const device half*, const device half*, const device half*, device half*, constant LkF16oRmsGemvParams&,     \
      uint, uint, uint, uint);

LKO_RMS_GEMV("lk_f16o_rms_gemv_c2", 2, false)
LKO_RMS_GEMV("lk_f16o_rms_gemv_c4", 4, false)
LKO_RMS_GEMV("lk_f16o_rms_gemv_c8", 8, false)
LKO_RMS_GEMV("lk_f16o_rms_gemv_c16", 16, false)
LKO_RMS_GEMV("lk_f16o_rms_gemv_c2_swiglu", 2, true)
LKO_RMS_GEMV("lk_f16o_rms_gemv_c4_swiglu", 4, true)
LKO_RMS_GEMV("lk_f16o_rms_gemv_c8_swiglu", 8, true)
LKO_RMS_GEMV("lk_f16o_rms_gemv_c16_swiglu", 16, true)

// ---- M = 1 with the weights in [N, K] (each output column's K values contiguous: HF Linear's own layout) ----------
// One simdgroup per R output columns (SwiGLU: R gate rows n and R up rows N + n), SG simdgroups per threadgroup; each
// lane loads 16 contiguous halves (32 B) of a row per step and the simdgroup sums with simd_sum. Weight rows are read
// as contiguous streams instead of 128-byte column strips over K rows 4-24 KB apart. Microbench (M2 Max, 28 distinct
// weights per shape, DRAM-bound; best [K, N] -> best [N, K] GB/s): qkv 310 -> 356, gate|up 342 -> 373, o 292 -> 313,
// down 325 -> 342 (2026-11-09, docs/kernels/gemm.md).
struct LkF16oGemvNkParams {
  uint k, n, has_res;
  float eps;
  uint vec;  // 16-byte row steps allowed: K % 4 == 0 and 8-byte-aligned x / w (else scalar loads)
};

template <typename XP>
METAL_FUNC float4 lko_x4(XP x, uint i) {
  return float4(x[i], x[i + 1], x[i + 2], x[i + 3]);
}
// x as float4 with ONE 8-byte load (i % 4 == 0 and x 8-byte aligned: the vec / K-split GEMV paths, whose hosts check
// it). 2026-11-30 (E2E L8.11/L8.15): the GEMVs read x with 4 scalar loads per float4 (16 x loads + 4 w loads per row
// per iteration); same values and order, so bit-identical.
METAL_FUNC float4 lko_x4v(const device half* x, uint i) {
  return float4(*reinterpret_cast<const device half4*>(x + i));
}
METAL_FUNC float4 lko_x4v(const threadgroup half* x, uint i) {
  return float4(*reinterpret_cast<const threadgroup half4*>(x + i));
}

// acc[r] += sum over this lane's K columns of x[k] * w[rows[r]][k] (K-contiguous rows); x: device or threadgroup.
template <uint NR, typename XP, uint V = 16>
METAL_FUNC void lko_gemv_nk_rows(XP x, const device half* w, uint k, bool vec, uint lane, thread const uint* rows,
                                 thread float* acc) {
  uint k0 = lane * 16;
  if ((V == 8 || V == 4) && vec) {  // V halves per lane per step (16 / 8-byte loads; V = 4 = MLX's gemv tn: 2026-12-01)
    uint j = lane * V;
    for (; j + V <= k; j += 32 * V) {
      const float4 x0 = lko_x4v(x, j), x1 = V == 8 ? lko_x4v(x, j + 4) : float4(0.0f);
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < NR; ++r) {
        const device half4* wr = reinterpret_cast<const device half4*>(w + size_t(rows[r]) * k + j);
        acc[r] += V == 8 ? dot(x0, float4(wr[0])) + dot(x1, float4(wr[1])) : dot(x0, float4(wr[0]));
      }
    }
    for (uint e = 0; j < k && e < V && j + e < k; ++e)  // K % V tail
      for (uint r = 0; r < NR; ++r) acc[r] += float(x[j + e]) * float(w[size_t(rows[r]) * k + j + e]);
    return;
  }
  if (!vec) {  // rows not 8-byte aligned (odd K): scalar loads
    for (; k0 < k; k0 += 32 * 16)
      for (uint e = 0; e < 16 && k0 + e < k; ++e)
        for (uint r = 0; r < NR; ++r) acc[r] += float(x[k0 + e]) * float(w[size_t(rows[r]) * k + k0 + e]);
    return;
  }
  for (; k0 + 16 <= k; k0 += 32 * 16) {
    const float4 x0 = lko_x4v(x, k0), x1 = lko_x4v(x, k0 + 4), x2 = lko_x4v(x, k0 + 8), x3 = lko_x4v(x, k0 + 12);
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NR; ++r) {
      const device half4* wr = reinterpret_cast<const device half4*>(w + size_t(rows[r]) * k + k0);
      acc[r] += (dot(x0, float4(wr[0])) + dot(x1, float4(wr[1]))) + (dot(x2, float4(wr[2])) + dot(x3, float4(wr[3])));
    }
  }
  if (k0 < k)  // K % 16 tail (Qwen3-ASR: K = 2048 / 6144, none)
    for (uint e = 0; e < 16 && k0 + e < k; ++e)
      for (uint r = 0; r < NR; ++r) acc[r] += float(x[k0 + e]) * float(w[size_t(rows[r]) * k + k0 + e]);
}

// out[n] = (sum_k x[k] w[n, k]) (+ res[n]); SWIGLU: w [2N, K], out[n] = silu(g_n) * u_n. Rows n >= N are skipped.
template <uint SG, uint R, bool SWIGLU, typename XP, uint V = 16>
METAL_FUNC void lko_gemv_nk_body(XP x, const device half* w, device half* out, const device half* res, uint k, uint n,
                                 bool has_res, bool vec, uint tg, uint lane, uint sg) {
  constexpr uint NR = SWIGLU ? 2 * R : R;
  const uint row0 = (tg * SG + sg) * R;
  if (row0 >= n) return;
  uint rows[NR];
  float acc[NR];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < R; ++r) {
    const uint rr = min(row0 + r, n - 1);  // clamped: duplicates past N are computed, never stored
    rows[r] = rr;
    if (SWIGLU) rows[R + r] = n + rr;
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) acc[r] = 0.0f;
  lko_gemv_nk_rows<NR, XP, V>(x, w, k, vec, lane, rows, acc);
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) acc[r] = simd_sum(acc[r]);
  if (lane >= R || row0 + lane >= n) return;
  float v = 0.0f;  // lane r stores row r (acc indexed by a constant per unrolled step)
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < R; ++r)
    if (lane == r) v = SWIGLU ? lko_silu_mul(acc[r], acc[R + r]) : acc[r];
  if (!SWIGLU && has_res) v += float(res[row0 + lane]);
  out[row0 + lane] = half(v);
}

template <uint SG, uint R, bool SWIGLU, uint V = 16>
[[kernel]] void lk_f16o_gemv_nk(const device half* x [[buffer(0)]], const device half* w [[buffer(1)]],
                                device half* out [[buffer(2)]], const device half* res [[buffer(3)]],
                                constant LkF16oGemvNkParams& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  lko_gemv_nk_body<SG, R, SWIGLU, const device half*, V>(x, w, out, res, p.k, p.n, p.has_res != 0, p.vec != 0, tg, lane, sg);
}

// rmsnorm + [N, K] GEMV: the row normalized into threadgroup memory first (lk_f16o_rms_gemv's prologue, same
// rounding), then the body above over it.
template <uint SG, uint R, bool SWIGLU>
[[kernel]] void lk_f16o_rms_gemv_nk(const device half* x [[buffer(0)]], const device half* gam [[buffer(1)]],
                                    const device half* w [[buffer(2)]], device half* out [[buffer(3)]],
                                    constant LkF16oGemvNkParams& p [[buffer(4)]],
                                    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint NT = SG * 32;
  alignas(16) threadgroup half xs[LKO_RMS_MAXK];  // 16-byte aligned: lko_x4v half4 loads
  threadgroup float red[SG];
  float s = 0.0f;
  for (uint c = tid; c < p.k; c += NT) {
    const float v = float(x[c]);
    s += v * v;
  }
  s = simd_sum(s);
  if (lane == 0) red[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint i = 0; i < SG; ++i) tot += red[i];
  const float r = rsqrt(tot / float(p.k) + p.eps);
  for (uint c = tid; c < p.k; c += NT) xs[c] = half(float(gam[c]) * float(half(float(x[c]) * r)));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  lko_gemv_nk_body<SG, R, SWIGLU>((const threadgroup half*)xs, w, out, out, p.k, p.n, false, p.vec != 0, tg, lane, sg);
}

#define LKO_GEMV_NK(SG, R)                                                                                         \
  template [[host_name("lk_f16o_gemv_nk_" #SG "x" #R)]] [[kernel]] void lk_f16o_gemv_nk<SG, R, false>(              \
      const device half*, const device half*, device half*, const device half*, constant LkF16oGemvNkParams&, uint, \
      uint, uint);                                                                                                  \
  template [[host_name("lk_f16o_gemv_nk_" #SG "x" #R "_swiglu")]] [[kernel]] void lk_f16o_gemv_nk<SG, R, true>(     \
      const device half*, const device half*, device half*, const device half*, constant LkF16oGemvNkParams&, uint, \
      uint, uint);                                                                                                  \
  template [[host_name("lk_f16o_rms_gemv_nk_" #SG "x" #R)]] [[kernel]] void lk_f16o_rms_gemv_nk<SG, R, false>(      \
      const device half*, const device half*, const device half*, device half*, constant LkF16oGemvNkParams&, uint, \
      uint, uint, uint);                                                                                            \
  template [[host_name("lk_f16o_rms_gemv_nk_" #SG "x" #R "_swiglu")]] [[kernel]] void                               \
  lk_f16o_rms_gemv_nk<SG, R, true>(const device half*, const device half*, const device half*, device half*,        \
                                   constant LkF16oGemvNkParams&, uint, uint, uint, uint);

LKO_GEMV_NK(4, 2)
LKO_GEMV_NK(8, 2)
LKO_GEMV_NK(4, 4)
LKO_GEMV_NK(2, 4)
LKO_GEMV_NK(8, 4)
LKO_GEMV_NK(16, 2)
LKO_GEMV_NK(16, 4)
// V = 8 (8 halves per lane per K step; 2026-12-01: MLX's gemv layout, SG simdgroups x R rows each, no K split)
#define LKO_GEMV_NK_V8(SG, R)                                                                                      \
  template [[host_name("lk_f16o_gemv_nk_" #SG "x" #R "_v8")]] [[kernel]] void lk_f16o_gemv_nk<SG, R, false, 8>(    \
      const device half*, const device half*, device half*, const device half*, constant LkF16oGemvNkParams&, uint, \
      uint, uint);                                                                                                  \
  template [[host_name("lk_f16o_gemv_nk_" #SG "x" #R "_swiglu_v8")]] [[kernel]] void                               \
  lk_f16o_gemv_nk<SG, R, true, 8>(const device half*, const device half*, device half*, const device half*,        \
                                  constant LkF16oGemvNkParams&, uint, uint, uint);
LKO_GEMV_NK_V8(8, 4)
LKO_GEMV_NK_V8(16, 4)
LKO_GEMV_NK_V8(8, 2)
LKO_GEMV_NK_V8(8, 8)
#define LKO_GEMV_NK_V4(SG, R)                                                                                      \
  template [[host_name("lk_f16o_gemv_nk_" #SG "x" #R "_v4")]] [[kernel]] void lk_f16o_gemv_nk<SG, R, false, 4>(    \
      const device half*, const device half*, device half*, const device half*, constant LkF16oGemvNkParams&, uint, \
      uint, uint);                                                                                                  \
  template [[host_name("lk_f16o_gemv_nk_" #SG "x" #R "_swiglu_v4")]] [[kernel]] void                               \
  lk_f16o_gemv_nk<SG, R, true, 4>(const device half*, const device half*, device half*, const device half*,        \
                                  constant LkF16oGemvNkParams&, uint, uint, uint);
LKO_GEMV_NK_V4(8, 4)
LKO_GEMV_NK_V4(8, 8)

// [N, K] GEMV with K split across the threadgroup's simdgroups (I4.48, 2026-11-13: the structure of llama.cpp's
// kernel_mul_mv_f16_f32_4, which beat every lk_f16o_gemv_nk shape by 0-4 % and the [K, N] kernels by 5-27 % on cold
// Qwen decode weights): NR rows per threadgroup; simdgroup s reads the K blocks s, s + NSG, ... of 512 halves (each lane
// 16 contiguous halves = 32 B per row), so a K = 2048 row is one pass; float sums, simd_sum, then the NSG partials of
// each row summed through threadgroup memory. Needs K % 16 == 0 and 8-byte-aligned x / w (the host checks).
template <uint NSG, uint NR, bool SWIGLU, typename XP, uint V = 16>
METAL_FUNC void lko_gemv_ks_body(XP x, const device half* w, device half* out, const device half* res, uint k, uint n,
                                 bool has_res, uint tg, uint lane, uint sg, threadgroup float* red) {
  constexpr uint NA = SWIGLU ? 2 * NR : NR;
  const uint row0 = tg * NR;
  uint rows[NA];
  float acc[NA];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) {
    const uint rr = min(row0 + r, n - 1);  // clamped: duplicates past N are computed, never stored
    rows[r] = rr;
    if (SWIGLU) rows[NR + r] = n + rr;
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NA; ++r) acc[r] = 0.0f;
  // V halves per lane per K step (16: 32 B of a row per lane; 8: 16 B, half the registers per row, twice the steps:
  // 2026-11-30 L8.15, the 16-half step left each thread ONE step at K = 4096 with ~4 instructions per MAC and 35+ GPRs)
  for (uint k0 = (sg * 32 + lane) * V; k0 < k; k0 += NSG * 32 * V) {
    if (V == 16) {
      const float4 x0 = lko_x4v(x, k0), x1 = lko_x4v(x, k0 + 4), x2 = lko_x4v(x, k0 + 8), x3 = lko_x4v(x, k0 + 12);
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < NA; ++r) {
        const device half4* wr = reinterpret_cast<const device half4*>(w + size_t(rows[r]) * k + k0);
        acc[r] += (dot(x0, float4(wr[0])) + dot(x1, float4(wr[1]))) + (dot(x2, float4(wr[2])) + dot(x3, float4(wr[3])));
      }
    } else {
      const float4 x0 = lko_x4v(x, k0), x1 = lko_x4v(x, k0 + 4);
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < NA; ++r) {
        const device half4* wr = reinterpret_cast<const device half4*>(w + size_t(rows[r]) * k + k0);
        acc[r] += dot(x0, float4(wr[0])) + dot(x1, float4(wr[1]));
      }
    }
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NA; ++r) acc[r] = simd_sum(acc[r]);
  if (lane == 0) {
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NA; ++r) red[r * NSG + sg] = acc[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0 || lane >= NR || row0 + lane >= n) return;
  float a = 0.0f, b = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < NSG; ++i) {
    a += red[lane * NSG + i];
    if (SWIGLU) b += red[(NR + lane) * NSG + i];
  }
  float v = SWIGLU ? lko_silu_mul(a, b) : a;
  if (!SWIGLU && has_res) v += float(res[row0 + lane]);
  out[row0 + lane] = half(v);
}

template <uint NSG, uint NR, bool SWIGLU, uint V = 16>
[[kernel]] void lk_f16o_gemv_ks(const device half* x [[buffer(0)]], const device half* w [[buffer(1)]],
                                device half* out [[buffer(2)]], const device half* res [[buffer(3)]],
                                constant LkF16oGemvNkParams& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[(SWIGLU ? 2 : 1) * NR * NSG];
  lko_gemv_ks_body<NSG, NR, SWIGLU, const device half*, V>(x, w, out, res, p.k, p.n, p.has_res != 0, tg, lane, sg, red);
}

// rmsnorm + K-split GEMV: the row normalized into threadgroup memory first (same prologue / rounding as
// lk_f16o_rms_gemv_nk), then the body above over it.
template <uint NSG, uint NR, bool SWIGLU>
[[kernel]] void lk_f16o_rms_gemv_ks(const device half* x [[buffer(0)]], const device half* gam [[buffer(1)]],
                                    const device half* w [[buffer(2)]], device half* out [[buffer(3)]],
                                    constant LkF16oGemvNkParams& p [[buffer(4)]],
                                    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint NT = NSG * 32;
  alignas(16) threadgroup half xs[LKO_RMS_MAXK];  // 16-byte aligned: lko_x4v half4 loads
  threadgroup float red[(SWIGLU ? 2 : 1) * NR * NSG];
  threadgroup float rs[NSG];
  float s = 0.0f;
  for (uint c = tid; c < p.k; c += NT) {
    const float v = float(x[c]);
    s += v * v;
  }
  s = simd_sum(s);
  if (lane == 0) rs[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint i = 0; i < NSG; ++i) tot += rs[i];
  const float r = rsqrt(tot / float(p.k) + p.eps);
  for (uint c = tid; c < p.k; c += NT) xs[c] = half(float(gam[c]) * float(half(float(x[c]) * r)));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  lko_gemv_ks_body<NSG, NR, SWIGLU>((const threadgroup half*)xs, w, out, out, p.k, p.n, false, tg, lane, sg, red);
}

#define LKO_GEMV_KS(NSG, NR)                                                                                        \
  template [[host_name("lk_f16o_gemv_ks_" #NSG "x" #NR)]] [[kernel]] void lk_f16o_gemv_ks<NSG, NR, false>(          \
      const device half*, const device half*, device half*, const device half*, constant LkF16oGemvNkParams&, uint, \
      uint, uint);                                                                                                  \
  template [[host_name("lk_f16o_gemv_ks_" #NSG "x" #NR "_swiglu")]] [[kernel]] void lk_f16o_gemv_ks<NSG, NR, true>( \
      const device half*, const device half*, device half*, const device half*, constant LkF16oGemvNkParams&, uint, \
      uint, uint);                                                                                                  \
  template [[host_name("lk_f16o_rms_gemv_ks_" #NSG "x" #NR)]] [[kernel]] void lk_f16o_rms_gemv_ks<NSG, NR, false>(  \
      const device half*, const device half*, const device half*, device half*, constant LkF16oGemvNkParams&, uint, \
      uint, uint, uint);                                                                                            \
  template [[host_name("lk_f16o_rms_gemv_ks_" #NSG "x" #NR "_swiglu")]] [[kernel]] void                             \
  lk_f16o_rms_gemv_ks<NSG, NR, true>(const device half*, const device half*, const device half*, device half*,      \
                                     constant LkF16oGemvNkParams&, uint, uint, uint, uint);
LKO_GEMV_KS(4, 2)
LKO_GEMV_KS(4, 1)
LKO_GEMV_KS(4, 4)
LKO_GEMV_KS(2, 2)
LKO_GEMV_KS(2, 4)
LKO_GEMV_KS(8, 1)
LKO_GEMV_KS(8, 2)
LKO_GEMV_KS(8, 4)  // L8.11 (2026-11-30): more rows per x load = less on-chip energy per token (MLX gemv: 4 rows/thread)
LKO_GEMV_KS(4, 8)
LKO_GEMV_KS(2, 8)
// V = 8 (16 B per lane per step; names end in _v8)
#define LKO_GEMV_KS_V8(NSG, NR)                                                                                     \
  template [[host_name("lk_f16o_gemv_ks_" #NSG "x" #NR "_v8")]] [[kernel]] void lk_f16o_gemv_ks<NSG, NR, false, 8>( \
      const device half*, const device half*, device half*, const device half*, constant LkF16oGemvNkParams&, uint, \
      uint, uint);                                                                                                  \
  template [[host_name("lk_f16o_gemv_ks_" #NSG "x" #NR "_swiglu_v8")]] [[kernel]] void                             \
  lk_f16o_gemv_ks<NSG, NR, true, 8>(const device half*, const device half*, device half*, const device half*,      \
                                    constant LkF16oGemvNkParams&, uint, uint, uint);
LKO_GEMV_KS_V8(8, 2)
LKO_GEMV_KS_V8(4, 2)
LKO_GEMV_KS_V8(4, 4)
LKO_GEMV_KS_V8(2, 4)
LKO_GEMV_KS_V8(8, 4)

// rmsnorm folded into the K-split GEMV in ONE pass (I4.48, f16.rms_gemv_fused = 2): the threadgroup's simdgroups read
// all of x once anyway (K blocks s, s + NSG, ...), so each lane also accumulates x^2 over its elements and feeds
// x * gamma to the dot products; the threadgroup's sum of squares gives r = rsqrt(ss / K + eps) and the epilogue scales
// each row's dot by r: out = r * sum_k x_k gamma_k w_nk. No prologue pass, no threadgroup copy of the row, no separate
// rmsnorm dispatch. Rounding: no intermediate half rounding of the normalized row (more precise than the two-step
// path). Needs K % 16 == 0, aligned rows (the host checks; else the separate rmsnorm).
template <uint NSG, uint NR, bool SWIGLU, uint V = 16>
[[kernel]] void lk_f16o_rmsi_gemv_ks(const device half* x [[buffer(0)]], const device half* gam [[buffer(1)]],
                                     const device half* w [[buffer(2)]], device half* out [[buffer(3)]],
                                     constant LkF16oGemvNkParams& p [[buffer(4)]],
                                     uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint NA = SWIGLU ? 2 * NR : NR;
  threadgroup float red[(NA + 1) * NSG];
  const uint k = p.k, n = p.n, row0 = tg * NR;
  uint rows[NA];
  float acc[NA];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) {
    const uint rr = min(row0 + r, n - 1);
    rows[r] = rr;
    if (SWIGLU) rows[NR + r] = n + rr;
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NA; ++r) acc[r] = 0.0f;
  float ss = 0.0f;
  for (uint k0 = (sg * 32 + lane) * V; k0 < k; k0 += NSG * 32 * V) {
    float4 xg[V / 4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < V / 4; ++i) {
      const float4 xv = float4(*reinterpret_cast<const device half4*>(x + k0 + 4 * i));
      ss += dot(xv, xv);
      xg[i] = xv * float4(*reinterpret_cast<const device half4*>(gam + k0 + 4 * i));
    }
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NA; ++r) {
      const device half4* wr = reinterpret_cast<const device half4*>(w + size_t(rows[r]) * k + k0);
      float d = dot(xg[0], float4(wr[0])) + dot(xg[1], float4(wr[1]));
      _Pragma("clang loop unroll(full)")
      for (uint i = 2; i < V / 4; i += 2) d += dot(xg[i], float4(wr[i])) + dot(xg[i + 1], float4(wr[i + 1]));
      acc[r] += d;
    }
  }
  ss = simd_sum(ss);
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NA; ++r) acc[r] = simd_sum(acc[r]);
  if (lane == 0) {
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NA; ++r) red[r * NSG + sg] = acc[r];
    red[NA * NSG + sg] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0 || lane >= NR || row0 + lane >= n) return;
  float a = 0.0f, b = 0.0f, t = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < NSG; ++i) {
    a += red[lane * NSG + i];
    if (SWIGLU) b += red[(NR + lane) * NSG + i];
    t += red[NA * NSG + i];
  }
  const float rs = rsqrt(t / float(k) + p.eps);
  out[row0 + lane] = half(SWIGLU ? lko_silu_mul(a * rs, b * rs) : a * rs);
}

#define LKO_RMSI_GEMV_KS(NSG, NR)                                                                                   \
  template [[host_name("lk_f16o_rmsi_gemv_ks_" #NSG "x" #NR)]] [[kernel]] void lk_f16o_rmsi_gemv_ks<NSG, NR, false>( \
      const device half*, const device half*, const device half*, device half*, constant LkF16oGemvNkParams&, uint, \
      uint, uint);                                                                                                  \
  template [[host_name("lk_f16o_rmsi_gemv_ks_" #NSG "x" #NR "_swiglu")]] [[kernel]] void                            \
  lk_f16o_rmsi_gemv_ks<NSG, NR, true>(const device half*, const device half*, const device half*, device half*,     \
                                      constant LkF16oGemvNkParams&, uint, uint, uint);
LKO_RMSI_GEMV_KS(8, 1)
LKO_RMSI_GEMV_KS(4, 1)
LKO_RMSI_GEMV_KS(4, 2)
LKO_RMSI_GEMV_KS(8, 2)
LKO_RMSI_GEMV_KS(8, 4)
LKO_RMSI_GEMV_KS(4, 4)
LKO_RMSI_GEMV_KS(4, 8)
LKO_RMSI_GEMV_KS(2, 4)
LKO_RMSI_GEMV_KS(2, 8)
#define LKO_RMSI_GEMV_KS_V8(NSG, NR)                                                                                \
  template [[host_name("lk_f16o_rmsi_gemv_ks_" #NSG "x" #NR "_v8")]] [[kernel]] void                                \
  lk_f16o_rmsi_gemv_ks<NSG, NR, false, 8>(const device half*, const device half*, const device half*, device half*, \
                                          constant LkF16oGemvNkParams&, uint, uint, uint);                          \
  template [[host_name("lk_f16o_rmsi_gemv_ks_" #NSG "x" #NR "_swiglu_v8")]] [[kernel]] void                         \
  lk_f16o_rmsi_gemv_ks<NSG, NR, true, 8>(const device half*, const device half*, const device half*, device half*,  \
                                         constant LkF16oGemvNkParams&, uint, uint, uint);
LKO_RMSI_GEMV_KS_V8(8, 2)
LKO_RMSI_GEMV_KS_V8(4, 2)
LKO_RMSI_GEMV_KS_V8(4, 4)
LKO_RMSI_GEMV_KS_V8(2, 4)
LKO_RMSI_GEMV_KS_V8(8, 4)

// ---- M = 1 on 12-bit weights ("w12": Qwen3-ASR's bf16-origin f16 weights, lossless; docs/kernels/gemm.md) --------
// Per [N, K] weight: hi u8[N, K] (sign, 4-bit exponent, top 3 mantissa bits), lo u8[N, K / 2] (4 more mantissa bits,
// element 2j in the low nibble), f16 = s 0 eeee mmmmmmm 000; plus an exact correction list for the weights that 12 bits
// can't hold (subnormals with low mantissa bits): rowptr u32[N + 1], idx u32[E] = col (low 16 bits) | 0, delta f16[E]
// (w - approx, exact). 1.5 bytes per weight instead of 2 on the bandwidth-bound decode GEMVs.
struct LkF16oGemvW12Params {
  uint k, n, has_res;
  float eps;
};

METAL_FUNC half4 lko_w12_unpack4(uint hi4, uint lo2) {  // 4 hi bytes + 4 nibbles (low 16 bits of lo2)
  const uint4 h = uint4(hi4 & 0xffu, (hi4 >> 8) & 0xffu, (hi4 >> 16) & 0xffu, hi4 >> 24);
  const uint4 l = uint4(lo2 & 0xfu, (lo2 >> 4) & 0xfu, (lo2 >> 8) & 0xfu, (lo2 >> 12) & 0xfu);
  return as_type<half4>(ushort4(((h & 0x80u) << 8) | ((h & 0x7fu) << 7) | (l << 3)));
}

// x as float4: device memory = one 8-byte load (i % 4 == 0, x 8-byte aligned: K % 32 == 0); anything else elementwise.
template <typename XP>
METAL_FUNC float4 lko_x4w(XP x, uint i) {
  return lko_x4(x, i);
}
METAL_FUNC float4 lko_x4w(const device half* x, uint i) {
  return float4(*reinterpret_cast<const device half4*>(x + int(i)));
}

// acc[r] += this lane's share of sum_k x[k] w[rows[r], k] (dense 12-bit part + the row's corrections). K % 32 == 0.
// x is read with vector loads when it can be. (2026-11-10: per-row pointer arrays hoisted out of the loop raised the
// register count enough that the 512-thread fused-rms SwiGLU pipeline could no longer run 512 threads.)
template <uint NR, typename XP>
METAL_FUNC void lko_gemv_w12_rows(XP x, const device uchar* hi, const device uchar* lo, const device uint* rowptr,
                                  const device ushort* cols, const device half* delta, uint k, uint lane,
                                  thread const uint* rows, thread float* acc) {
  for (uint k0 = lane * 16; k0 < k; k0 += 32 * 16) {
    const float4 x0 = lko_x4w(x, k0), x1 = lko_x4w(x, k0 + 4), x2 = lko_x4w(x, k0 + 8), x3 = lko_x4w(x, k0 + 12);
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NR; ++r) {
      // signed 32-bit offsets (< 2^31: the LM head is 311 M weights): hardware addressing (WWDC16 606); size_t / uint
      // offsets make the compiler compute the 64-bit address itself
      const int base = int(rows[r]) * int(k) + int(k0);
      const uint4 h = *reinterpret_cast<const device uint4*>(hi + base);
      const uint2 l = *reinterpret_cast<const device uint2*>(lo + (base >> 1));
      acc[r] += (dot(x0, float4(lko_w12_unpack4(h.x, l.x))) + dot(x1, float4(lko_w12_unpack4(h.y, l.x >> 16)))) +
                (dot(x2, float4(lko_w12_unpack4(h.z, l.y))) + dot(x3, float4(lko_w12_unpack4(h.w, l.y >> 16))));
    }
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r)
    for (uint e = rowptr[rows[r]] + lane; e < rowptr[rows[r] + 1]; e += 32) acc[r] += float(x[cols[e]]) * float(delta[e]);
}

// RMS: x yields g[k] * x[k] and the result is scaled by r = rsqrt(mean(xraw^2) + eps), summed by each simdgroup after
// its dot loop (xraw is in cache by then): the rmsnorm fused with no pre-pass, no barrier, no threadgroup memory.
template <uint SG, uint R, bool SWIGLU, typename XP, typename OT, bool RMS = false>
METAL_FUNC void lko_gemv_w12_body(XP x, const device uchar* hi, const device uchar* lo, const device uint* rowptr,
                                  const device ushort* cols, const device half* delta, device OT* out,
                                  const device half* res, uint k, uint n, bool has_res, uint tg, uint lane, uint sg,
                                  const device half* xraw = nullptr, float eps = 0.0f,
                                  const device float* ssp = nullptr, uint nparts = 0) {
  constexpr uint NR = SWIGLU ? 2 * R : R;
  const uint row0 = (tg * SG + sg) * R;
  if (row0 >= n) return;
  uint rows[NR];
  float acc[NR];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < R; ++r) {
    const uint rr = min(row0 + r, n - 1);
    rows[r] = rr;
    if (SWIGLU) rows[R + r] = n + rr;
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) acc[r] = 0.0f;
  float pre = 0.0f;  // the producer's per-threadgroup partials (lk_f16o_gemv_w12_ss, LAST = false), loaded before the
  if (RMS && ssp && nparts)  // dot loop so their latency overlaps the weight stream
    for (uint i = lane; i < nparts; i += 32) pre += ssp[1 + i];
  lko_gemv_w12_rows<NR>(x, hi, lo, rowptr, cols, delta, k, lane, rows, acc);
  float scale = 1.0f;
  if (RMS && ssp && nparts) {
    scale = rsqrt(simd_sum(pre) / float(k) + eps);
  } else if (RMS && ssp) {
    scale = rsqrt(ssp[0] / float(k) + eps);  // the producer's sum of squares (lk_f16o_gemv_w12_ss)
  } else if (RMS) {
    float ss = 0.0f;
    for (uint c = lane * 4; c < k; c += 32 * 4) {
      const float4 v = float4(*reinterpret_cast<const device half4*>(xraw + c));
      ss += dot(v, v);
    }
    scale = rsqrt(simd_sum(ss) / float(k) + eps);
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) acc[r] = simd_sum(acc[r]) * scale;
  if (lane >= R || row0 + lane >= n) return;
  float v = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < R; ++r)
    if (lane == r) v = SWIGLU ? lko_silu_mul(acc[r], acc[R + r]) : acc[r];
  if (!SWIGLU && has_res) v += float(res[row0 + lane]);
  out[row0 + lane] = OT(v);
}

template <uint SG, uint R, bool SWIGLU>
[[kernel]] void lk_f16o_gemv_w12(const device half* x [[buffer(0)]], const device uchar* hi [[buffer(1)]],
                                 const device uchar* lo [[buffer(2)]], const device uint* rowptr [[buffer(3)]],
                                 const device ushort* cols [[buffer(4)]], const device half* delta [[buffer(5)]],
                                 device half* out [[buffer(6)]], const device half* res [[buffer(7)]],
                                 constant LkF16oGemvW12Params& p [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  lko_gemv_w12_body<SG, R, SWIGLU>(x, hi, lo, rowptr, cols, delta, out, res, p.k, p.n, p.has_res != 0, tg, lane, sg);
}

// g[k] * x[k] in float (the rmsnorm's scale r is applied to the dot products afterwards).
struct LkoGX {
  const device half* x;
  const device half* g;
  float operator[](uint i) const { return float(g[i]) * float(x[i]); }
};

// rmsnorm fused into the w12 GEMV without threadgroup memory or barriers (2026-11-09; the threadgroup version cost
// 12-16 %): dot(g * x, w) in float, scaled by r at the end (lko_gemv_w12_body RMS). Not the separate rmsnorm's
// roundings: the normalized activation is never rounded to f16 (more exact; within its f16 rounding of the reference).
template <uint SG, uint R, bool SWIGLU>
[[kernel]] void lk_f16o_rms_gemv_w12(const device half* x [[buffer(0)]], const device half* gam [[buffer(1)]],
                                     const device uchar* hi [[buffer(2)]], const device uchar* lo [[buffer(3)]],
                                     const device uint* rowptr [[buffer(4)]], const device ushort* cols [[buffer(5)]],
                                     const device half* delta [[buffer(6)]], device half* out [[buffer(7)]],
                                     constant LkF16oGemvW12Params& p [[buffer(8)]],
                                     uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  lko_gemv_w12_body<SG, R, SWIGLU, LkoGX, half, true>(LkoGX{x, gam}, hi, lo, rowptr, cols, delta, out, out, p.k, p.n,
                                                       false, tg, lane, sg, x, p.eps);
}

// ---- rmsnorm without its own dispatch (2026-11-11, I3.7; decode, M = 1) -------------------------------------------
// The residual GEMV that produces the next rmsnorm's input also leaves the sum of squares of its f16 outputs: each
// threadgroup writes its partial to ss[1 + tg]; the last threadgroup to finish (a device-scope counter in the op's
// private, zero-initialized memory, reset by that threadgroup) sums the partials in a fixed order into ss[0]
// (deterministic). The consumer (lk_f16o_rmsss_gemv_w12) scales its dot products by rsqrt(ss[0] / K + eps) with g * x
// in the dot loop: no rmsnorm dispatch and no per-simdgroup re-reduction of x (that re-reduction is what made the
// barrier-free fused kernel slower than the separate rmsnorm: GPU busy +0.17 ms vs +0.01 for its g * x part).
METAL_FUNC bool lko_last_arrival(device atomic_uint* cnt, uint n, uint tid, threadgroup uint& flag) {
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    flag = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed) == n - 1 ? 1u : 0u;
    if (flag) atomic_store_explicit(cnt, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool last = flag != 0;
  if (last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  return last;
}

template <uint SG, uint R, bool LAST = true>
[[kernel]] void lk_f16o_gemv_w12_ss(const device half* x [[buffer(0)]], const device uchar* hi [[buffer(1)]],
                                    const device uchar* lo [[buffer(2)]], const device uint* rowptr [[buffer(3)]],
                                    const device ushort* cols [[buffer(4)]], const device half* delta [[buffer(5)]],
                                    device half* out [[buffer(6)]], const device half* res [[buffer(7)]],
                                    constant LkF16oGemvW12Params& p [[buffer(8)]], device float* ss [[buffer(9)]],
                                    device atomic_uint* cnt [[buffer(10)]],
                                    uint tg [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]],
                                    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint n = p.n, row0 = (tg * SG + sg) * R;
  uint rows[R];
  float acc[R];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < R; ++r) {
    rows[r] = min(row0 + r, n - 1);
    acc[r] = 0.0f;
  }
  if (row0 < n) lko_gemv_w12_rows<R>(x, hi, lo, rowptr, cols, delta, p.k, lane, rows, acc);
  float v = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < R; ++r) {
    const float t = simd_sum(acc[r]);
    if (lane == r) v = t;
  }
  float sq = 0.0f;
  if (lane < R && row0 + lane < n) {
    if (p.has_res) v += float(res[row0 + lane]);
    const half hv = half(v);
    out[row0 + lane] = hv;
    sq = float(hv) * float(hv);  // what the rmsnorm would read
  }
  sq = simd_sum(sq);
  threadgroup float part[SG];
  threadgroup uint flag;
  if (lane == 0) part[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float t = 0.0f;
    for (uint i = 0; i < SG; ++i) t += part[i];
    ss[1 + tg] = t;
  }
  if (!LAST || !lko_last_arrival(cnt, ntg, tid, flag)) return;
  float t = 0.0f;
  for (uint i = tid; i < ntg; i += SG * 32) t += ss[1 + i];
  t = simd_sum(t);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) part[sg] = t;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float tot = 0.0f;
    for (uint i = 0; i < SG; ++i) tot += part[i];
    ss[0] = tot;
  }
}

template <uint SG, uint R, bool SWIGLU>
[[kernel]] void lk_f16o_rmsss_gemv_w12(const device half* x [[buffer(0)]], const device half* gam [[buffer(1)]],
                                       const device uchar* hi [[buffer(2)]], const device uchar* lo [[buffer(3)]],
                                       const device uint* rowptr [[buffer(4)]], const device ushort* cols [[buffer(5)]],
                                       const device half* delta [[buffer(6)]], device half* out [[buffer(7)]],
                                       constant LkF16oGemvW12Params& p [[buffer(8)]],
                                       const device float* ss [[buffer(9)]],
                                       uint tg [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  lko_gemv_w12_body<SG, R, SWIGLU, LkoGX, half, true>(LkoGX{x, gam}, hi, lo, rowptr, cols, delta, out, out, p.k, p.n,
                                                       false, tg, lane, sg, x, p.eps, ss, p.has_res);
}

#define LKO_GEMV_W12_SS(SG, R)                                                                                     \
  template [[host_name("lk_f16o_gemv_w12_ss_" #SG "x" #R)]] [[kernel]] void lk_f16o_gemv_w12_ss<SG, R>(             \
      const device half*, const device uchar*, const device uchar*, const device uint*, const device ushort*,       \
      const device half*, device half*, const device half*, constant LkF16oGemvW12Params&, device float*,          \
      device atomic_uint*, uint, uint, uint, uint, uint);                                                           \
  template [[host_name("lk_f16o_rmsss_gemv_w12_" #SG "x" #R)]] [[kernel]] void lk_f16o_rmsss_gemv_w12<SG, R, false>( \
      const device half*, const device half*, const device uchar*, const device uchar*, const device uint*,         \
      const device ushort*, const device half*, device half*, constant LkF16oGemvW12Params&, const device float*,   \
      uint, uint, uint);                                                                                            \
  template [[host_name("lk_f16o_rmsss_gemv_w12_" #SG "x" #R "_swiglu")]] [[kernel]] void                            \
  lk_f16o_rmsss_gemv_w12<SG, R, true>(const device half*, const device half*, const device uchar*,                  \
                                      const device uchar*, const device uint*, const device ushort*,               \
                                      const device half*, device half*, constant LkF16oGemvW12Params&,             \
                                      const device float*, uint, uint, uint);
#define LKO_GEMV_W12_SSP(SG, R)                                                                                    \
  template [[host_name("lk_f16o_gemv_w12_ssp_" #SG "x" #R)]] [[kernel]] void lk_f16o_gemv_w12_ss<SG, R, false>(     \
      const device half*, const device uchar*, const device uchar*, const device uint*, const device ushort*,       \
      const device half*, device half*, const device half*, constant LkF16oGemvW12Params&, device float*,          \
      device atomic_uint*, uint, uint, uint, uint, uint);
LKO_GEMV_W12_SSP(4, 2)
LKO_GEMV_W12_SSP(8, 2)
LKO_GEMV_W12_SSP(4, 4)
LKO_GEMV_W12_SSP(8, 4)
LKO_GEMV_W12_SSP(16, 2)
LKO_GEMV_W12_SSP(16, 4)
LKO_GEMV_W12_SS(4, 2)
LKO_GEMV_W12_SS(8, 2)
LKO_GEMV_W12_SS(4, 4)
LKO_GEMV_W12_SS(8, 4)
LKO_GEMV_W12_SS(16, 2)
LKO_GEMV_W12_SS(16, 4)

#define LKO_GEMV_W12(SG, R)                                                                                        \
  template [[host_name("lk_f16o_gemv_w12_" #SG "x" #R)]] [[kernel]] void lk_f16o_gemv_w12<SG, R, false>(            \
      const device half*, const device uchar*, const device uchar*, const device uint*, const device ushort*,       \
      const device half*, device half*, const device half*, constant LkF16oGemvW12Params&, uint, uint, uint);       \
  template [[host_name("lk_f16o_gemv_w12_" #SG "x" #R "_swiglu")]] [[kernel]] void lk_f16o_gemv_w12<SG, R, true>(   \
      const device half*, const device uchar*, const device uchar*, const device uint*, const device ushort*,       \
      const device half*, device half*, const device half*, constant LkF16oGemvW12Params&, uint, uint, uint);       \
  template [[host_name("lk_f16o_rms_gemv_w12_" #SG "x" #R)]] [[kernel]] void lk_f16o_rms_gemv_w12<SG, R, false>(    \
      const device half*, const device half*, const device uchar*, const device uchar*, const device uint*,         \
      const device ushort*, const device half*, device half*, constant LkF16oGemvW12Params&, uint, uint, uint,      \
      uint);                                                                                                        \
  template [[host_name("lk_f16o_rms_gemv_w12_" #SG "x" #R "_swiglu")]] [[kernel]] void                              \
  lk_f16o_rms_gemv_w12<SG, R, true>(const device half*, const device half*, const device uchar*,                    \
                                    const device uchar*, const device uint*, const device ushort*, const device half*, \
                                    device half*, constant LkF16oGemvW12Params&, uint, uint, uint, uint);

LKO_GEMV_W12(4, 2)
LKO_GEMV_W12(8, 2)
LKO_GEMV_W12(4, 4)
LKO_GEMV_W12(8, 4)
LKO_GEMV_W12(16, 2)
LKO_GEMV_W12(16, 4)


// Tied LM head on w12 planes: logits f32[V] = x . table rows, for x = the last row of the final hidden state (bound
// at its offset by the host). The same GEMV body, float output, no residual.
template <uint SG, uint R>
[[kernel]] void lk_f16o_lm_head_w12(const device half* x [[buffer(0)]], const device uchar* hi [[buffer(1)]],
                                    const device uchar* lo [[buffer(2)]], const device uint* rowptr [[buffer(3)]],
                                    const device ushort* cols [[buffer(4)]], const device half* delta [[buffer(5)]],
                                    device float* out [[buffer(6)]], constant LkF16oGemvW12Params& p [[buffer(8)]],
                                    uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  lko_gemv_w12_body<SG, R, false>(x, hi, lo, rowptr, cols, delta, out, x, p.k, p.n, false, tg, lane, sg);
}
#define LKO_LM_HEAD_W12(SG, R)                                                                                     \
  template [[host_name("lk_f16o_lm_head_w12_" #SG "x" #R)]] [[kernel]] void lk_f16o_lm_head_w12<SG, R>(            \
      const device half*, const device uchar*, const device uchar*, const device uint*, const device ushort*,       \
      const device half*, device float*, constant LkF16oGemvW12Params&, uint, uint, uint);
LKO_LM_HEAD_W12(4, 2)
LKO_LM_HEAD_W12(8, 2)
LKO_LM_HEAD_W12(4, 4)
LKO_LM_HEAD_W12(8, 4)

// ---- M > 1 on 12-bit weights: steel GEMMs whose B loader unpacks w12 tiles ------------------------------------------
// B = [N, K] as w12 planes (see lk_f16o_gemv_w12): each thread of the loader unpacks NR contiguous weights of one row
// per K tile into threadgroup memory, then patches that row's corrections in its columns (a cursor per row walks the
// row's sorted list as K advances: ~3 entries per row). K % 32 == 0 (no K tail). A and the MMA are steel's.
template <short BN, short BK, short TGP, bool CORR = true>  // CORR false: corrections added after the K loop
struct LkoW12LoaderB {
  LKM_CONST short NR = BN * BK / TGP;   // weights per thread per row segment (8 / 16 / 32)
  static_assert(NR == 8 || NR % 16 == 0, "w12 B loader: 8 or a multiple of 16 weights per thread");
  LKM_CONST short TCOLS = BK / NR;
  LKM_CONST short TROWS = TGP / TCOLS;
  LKM_CONST short NROWS = (BN + TROWS - 1) / TROWS;
  LKM_CONST short DLD = BK + 8;          // steel's B tile leading dimension (16-byte padding)
  const device uchar* hi;
  const device uchar* lo;
  const device ushort* cols;
  const device half* delta;
  threadgroup half* dst;
  int k;       // row stride (= K)
  int k0;      // the current tile's first column
  short bi, bj;
  uint cur[NROWS], end[NROWS];
  uint nextc[NROWS];  // the column of cols[cur] (0xffffffff: none left): tiles without a correction cost a compare

  METAL_FUNC LkoW12LoaderB(const device uchar* hi_, const device uchar* lo_, const device uint* rowptr,
                           const device ushort* cols_, const device half* delta_, int row0, int n_rows, int k_,
                           threadgroup half* Bs, ushort sg, ushort lane) thread
      : cols(cols_), delta(delta_), k(k_), k0(0) {
    const short tid = sg * 32 + lane;
    bi = tid / TCOLS;
    bj = NR * (tid % TCOLS);
    dst = Bs + bi * DLD + bj;
    hi = hi_ + size_t(row0 + bi) * k_ + bj;
    lo = lo_ + (size_t(row0 + bi) * k_ + bj) / 2;
    LKM_UNROLL
    for (short i = 0; i < NROWS && CORR; i++) {
      const int r = min(row0 + bi + i * TROWS, row0 + max(n_rows - 1, 0));  // clamped (rows past N load zeros)
      cur[i] = rowptr[r];
      end[i] = rowptr[r + 1];
      nextc[i] = cur[i] < end[i] ? uint(cols[cur[i]]) : 0xffffffffu;
    }
  }

  // rows >= valid_rows (relative to the tile) are zeroed
  METAL_FUNC void load(short valid_rows) thread {
    LKM_UNROLL
    for (short i = 0; i < NROWS; i++) {
      threadgroup half* d = dst + i * TROWS * DLD;
      if (bi + i * TROWS >= BN) continue;
      if (bi + i * TROWS >= valid_rows) {
        LKM_UNROLL
        for (short j = 0; j < NR; j++) d[j] = half(0);
        continue;
      }
      const device uchar* h = hi + size_t(i * TROWS) * k;
      const device uchar* l = lo + size_t(i * TROWS) * k / 2;
      if (NR == 8) {  // 8 hi bytes + 4 lo bytes: one load each
        const uint2 hv = *reinterpret_cast<const device uint2*>(h);
        const uint lv = *reinterpret_cast<const device uint*>(l);
        *reinterpret_cast<threadgroup half4*>(d) = lko_w12_unpack4(hv.x, lv);
        *reinterpret_cast<threadgroup half4*>(d + 4) = lko_w12_unpack4(hv.y, lv >> 16);
      } else {  // NR = 16 or 32 (64x64x64: 2026-11-11, it filled 16 of its 32 and read garbage) in 16-weight steps
        LKM_UNROLL
        for (short q = 0; q < NR; q += 16) {
          const uint4 hv = *reinterpret_cast<const device uint4*>(h + q);
          const uint2 lv = *reinterpret_cast<const device uint2*>(l + q / 2);
          *reinterpret_cast<threadgroup half4*>(d + q) = lko_w12_unpack4(hv.x, lv.x);
          *reinterpret_cast<threadgroup half4*>(d + q + 4) = lko_w12_unpack4(hv.y, lv.x >> 16);
          *reinterpret_cast<threadgroup half4*>(d + q + 8) = lko_w12_unpack4(hv.z, lv.y);
          *reinterpret_cast<threadgroup half4*>(d + q + 12) = lko_w12_unpack4(hv.w, lv.y >> 16);
        }
      }
      const uint c0 = uint(k0 + bj), c1 = c0 + NR;
      if (CORR && nextc[i] < c1) {  // rare: this row has corrections at or before this segment
        while (cur[i] < end[i] && uint(cols[cur[i]]) < c0) cur[i]++;
        while (cur[i] < end[i] && uint(cols[cur[i]]) < c1) {
          const uint j = uint(cols[cur[i]]) - c0;
          d[j] = half(float(d[j]) + float(delta[cur[i]]));
          cur[i]++;
        }
        nextc[i] = cur[i] < end[i] ? uint(cols[cur[i]]) : 0xffffffffu;
      }
    }
  }

  METAL_FUNC void next() thread {
    hi += BK;
    lo += BK / 2;
    k0 += BK;
  }
};

// One K loop of the w12 GEMM into acc (rows row0 .. of W): steel's A loader + the w12 B loader + steel's MMA.
template <typename gk, typename LB, int BM, int BK>
METAL_FUNC void lko_w12_kloop(const device half* A, int lda, const device uchar* hi, const device uchar* lo,
                              const device uint* rowptr, const device ushort* cols, const device half* delta, int row0,
                              short tgp_bm, short tgp_bn, int k, int k_iters, threadgroup half* As, threadgroup half* Bs,
                              thread typename gk::mma_t& acc, uint sg, uint lane) {
  thread typename gk::loader_a_t la(A, lda, As, sg, lane);
  thread LB lb(hi, lo, rowptr, cols, delta, row0, tgp_bn, k, Bs, sg, lane);
  const short2 dimsA = short2(BK, tgp_bm);
  for (int kk = 0; kk < k_iters; kk++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tgp_bm == BM) la.load_unsafe();
    else la.load_safe(dimsA);
    lb.load(tgp_bn);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc.mma(As, Bs);
    la.next();
    lb.next();
  }
}

// The w12 corrections after the K loop (CA kernels; 2026-11-11): acc[m][n] += sum over row (row0 + n)'s corrections
// (column c, delta d) of A[m][c] * d, in float, for this thread's own accumulator elements (lkm::BlockMMA's layout:
// rows sm + i * TM_stride, columns sn + j * TN_stride + k). The loader then only unpacks (no per-row cursors).
template <typename mma_t>
METAL_FUNC void lko_w12_corr_after(thread mma_t& acc, const device half* A, int lda, const device uint* rowptr,
                                   const device ushort* cols, const device half* delta, int row0, short tgp_bm,
                                   short tgp_bn) {
  LKM_UNROLL
  for (short j = 0; j < mma_t::TN; j++) {
    LKM_UNROLL
    for (short k = 0; k < 2; k++) {
      const short n = acc.sn + j * mma_t::TN_stride + k;
      if (n >= tgp_bn) continue;
      for (uint e = rowptr[row0 + n], e1 = rowptr[row0 + n + 1]; e < e1; ++e) {
        const uint c = uint(cols[e]);
        const float d = float(delta[e]);
        LKM_UNROLL
        for (short i = 0; i < mma_t::TM; i++) {
          const short m = acc.sm + i * mma_t::TM_stride;
          if (m < tgp_bm) acc.Ctile.frag_at(i, j)[k] += float(A[size_t(m) * lda + c]) * d;
        }
      }
    }
  }
}

// The residual epilogue of the direct w12 GEMM; nothing for the float-output variant (it never has one).
template <typename OT>
struct LkoResEpi {
  template <typename M>
  static METAL_FUNC void run(thread M& acc, const device half* R, int ldr, short2 dims) {
    acc.apply_epilogue_safe(R, ldr, 1, dims, LkoAdd());
  }
};
template <>
struct LkoResEpi<float> {
  template <typename M>
  static METAL_FUNC void run(thread M&, const device half*, int, short2) {}
};

// D[M, N] = epilogue(A[M, K] @ W^T) for W [N, K] in w12 (SWIGLU: W = [gate ; up] [2N, K], D = silu(g) * u).
// CA: corrections after the K loop (lko_w12_corr_after) instead of inside the B loader.
template <int BM, int BN, int BK, int WM, int WN, bool SWIGLU, bool CA = false, typename OT = half>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void lk_f16o_gemm_w12(
    const device half* A [[buffer(0)]], const device uchar* hi [[buffer(1)]], const device uchar* lo [[buffer(2)]],
    const device uint* rowptr [[buffer(3)]], const device ushort* cols [[buffer(4)]],
    const device half* delta [[buffer(5)]], device OT* D [[buffer(6)]], const device half* R [[buffer(7)]],
    const constant LkF16oGemmParams* p [[buffer(8)]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  using gk = lkm::Gemm<half, OT, BM, BN, BK, WM, WN, false, true, float>;
  using LB = LkoW12LoaderB<BN, BK, WM * WN * 32, !CA>;
  threadgroup half As[gk::tgp_mem_size_a];
  threadgroup half Bs[gk::tgp_mem_size_b];
  const int tid_y = ((tid.y) << p->swizzle_log) + ((tid.x) & ((1 << p->swizzle_log) - 1));
  const int tid_x = (tid.x) >> p->swizzle_log;
  if (p->tiles_n <= tid_x || p->tiles_m <= tid_y) return;
  const int c_row = tid_y * BM, c_col = tid_x * BN;
  const short tgp_bm = min(BM, p->M - c_row), tgp_bn = min(BN, p->N - c_col);
  const device half* Ar = A + size_t(c_row) * p->lda;
  thread typename gk::mma_t acc0(sg, lane);
  lko_w12_kloop<gk, LB, BM, BK>(Ar, p->lda, hi, lo, rowptr, cols, delta, c_col, tgp_bm, tgp_bn, p->K,
                                p->gemm_k_iterations, As, Bs, acc0, sg, lane);
  if (CA) lko_w12_corr_after(acc0, Ar, p->lda, rowptr, cols, delta, c_col, tgp_bm, tgp_bn);
  const short2 dims(tgp_bn, tgp_bm);
  if (SWIGLU) {
    thread typename gk::mma_t acc1(sg, lane);
    lko_w12_kloop<gk, LB, BM, BK>(Ar, p->lda, hi, lo, rowptr, cols, delta, p->N + c_col, tgp_bm, tgp_bn, p->K,
                                  p->gemm_k_iterations, As, Bs, acc1, sg, lane);
    if (CA) lko_w12_corr_after(acc1, Ar, p->lda, rowptr, cols, delta, p->N + c_col, tgp_bm, tgp_bn);
    threadgroup_barrier(mem_flags::mem_none);
    constexpr short NE = decltype(acc0.Ctile)::kElemsPerTile;
    LKM_UNROLL
    for (short i = 0; i < NE; i++) acc0.Ctile.elems()[i] = lko_silu_mul(acc0.Ctile.elems()[i], acc1.Ctile.elems()[i]);
  } else {
    threadgroup_barrier(mem_flags::mem_none);
    if (p->has_res) LkoResEpi<OT>::run(acc0, R + size_t(c_row) * p->ldr + c_col, p->ldr, dims);
  }
  acc0.store_result_safe(D + size_t(c_row) * p->ldd + c_col, p->ldd, dims);
}

// w12 planes -> f16 [N, K] (prefill: unpack into a buffer, then the f16 GEMM). Thread = 8 weights of one row; the
// row's corrections in those 8 columns are applied here too (one dispatch: no internal barrier, so the unpack can run
// concurrently with an independent GEMM; the row's rowptr / cols reads hit the cache: ~K / 8 threads share a row).
// The 8 exact weights [c0, c0 + 8) of row `row` (chunk index src = row * K / 8 + c0 / 8): unpack + the row's corrections.
METAL_FUNC void lko_w12_unpack8(const device uchar* hi, const device uchar* lo, const device uint* rowptr,
                                const device ushort* cols, const device half* delta, uint row, uint c0, size_t src,
                                thread half4& a, thread half4& b) {
  const uint2 hv = reinterpret_cast<const device uint2*>(hi)[src];
  const uint lv = reinterpret_cast<const device uint*>(lo)[src];
  a = lko_w12_unpack4(hv.x, lv);
  b = lko_w12_unpack4(hv.y, lv >> 16);
  for (uint e = rowptr[row], e1 = rowptr[row + 1]; e < e1; ++e) {
    const uint c = uint(cols[e]);
    if (c < c0) continue;
    if (c >= c0 + 8) break;  // sorted per row
    const uint j = c - c0;
    if (j < 4) a[j] = half(float(a[j]) + float(delta[e]));
    else b[j - 4] = half(float(b[j - 4]) + float(delta[e]));
  }
}

kernel void lk_f16o_w12_unpack(const device uchar* hi [[buffer(0)]], const device uchar* lo [[buffer(1)]],
                               const device uint* rowptr [[buffer(2)]], const device ushort* cols [[buffer(3)]],
                               const device half* delta [[buffer(4)]], device half* out [[buffer(5)]],
                               constant uint2& nk [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
  const uint per_row = nk.y / 8;
  if (gid >= nk.x * per_row) return;
  const uint row = gid / per_row;
  half4 a, b;
  lko_w12_unpack8(hi, lo, rowptr, cols, delta, row, (gid - row * per_row) * 8, gid, a, b);
  reinterpret_cast<device half4*>(out)[2 * gid] = a;
  reinterpret_cast<device half4*>(out)[2 * gid + 1] = b;
}

// Embedding gather on w12 planes: out[t] = table[ids[t]] (exact f16 rows; the tied table is stored once, as w12).
// Thread = 8 weights of one output row; an id outside [0, V) gives a zero row (the host rejects it first).
kernel void lk_f16o_embed_w12(const device long* ids [[buffer(0)]], const device uchar* hi [[buffer(1)]],
                              const device uchar* lo [[buffer(2)]], const device uint* rowptr [[buffer(3)]],
                              const device ushort* cols [[buffer(4)]], const device half* delta [[buffer(5)]],
                              device half* out [[buffer(6)]], constant uint4& tkv [[buffer(7)]],
                              uint gid [[thread_position_in_grid]]) {
  const uint per_row = tkv.y / 8;
  if (gid >= tkv.x * per_row) return;
  const uint t = gid / per_row, j = gid - t * per_row;
  const long id = ids[t];
  half4 a = half4(0.0h), b = half4(0.0h);
  if (id >= 0 && id < long(tkv.z))
    lko_w12_unpack8(hi, lo, rowptr, cols, delta, uint(id), j * 8, size_t(id) * per_row + j, a, b);
  reinterpret_cast<device half4*>(out)[2 * gid] = a;
  reinterpret_cast<device half4*>(out)[2 * gid + 1] = b;
}

#define LKO_GEMM_W12(BM, BN, BK, WM, WN)                                                                           \
  template [[host_name("lk_f16o_gemm_w12_" #BM "x" #BN "x" #BK "_" #WM "x" #WN)]] [[kernel]] void                   \
  lk_f16o_gemm_w12<BM, BN, BK, WM, WN, false>(const device half*, const device uchar*, const device uchar*,         \
                                              const device uint*, const device ushort*, const device half*,          \
                                              device half*, const device half*, const constant LkF16oGemmParams*,    \
                                              uint, uint, uint3);                                                    \
  template [[host_name("lk_f16o_gemm_w12_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_swiglu")]] [[kernel]] void        \
  lk_f16o_gemm_w12<BM, BN, BK, WM, WN, true>(const device half*, const device uchar*, const device uchar*,          \
                                             const device uint*, const device ushort*, const device half*,           \
                                             device half*, const device half*, const constant LkF16oGemmParams*,     \
                                             uint, uint, uint3);
LKO_GEMM_W12(32, 32, 32, 2, 2)
LKO_GEMM_W12(64, 64, 32, 2, 2)
LKO_GEMM_W12(32, 32, 64, 2, 2)
LKO_GEMM_W12(64, 64, 64, 2, 2)
LKO_GEMM_W12(64, 32, 32, 2, 2)  // 2026-11-11: 64 rows x 32 columns (half the B re-unpacks of 32x32, smaller acc than 64x64)
LKO_GEMM_W12(64, 32, 64, 2, 2)
#define LKO_GEMM_W12_CA(BM, BN, BK, WM, WN)                                                                        \
  template [[host_name("lk_f16o_gemm_w12_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_ca")]] [[kernel]] void            \
  lk_f16o_gemm_w12<BM, BN, BK, WM, WN, false, true>(const device half*, const device uchar*, const device uchar*,   \
                                                    const device uint*, const device ushort*, const device half*,  \
                                                    device half*, const device half*,                              \
                                                    const constant LkF16oGemmParams*, uint, uint, uint3);          \
  template [[host_name("lk_f16o_gemm_w12_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_swiglu_ca")]] [[kernel]] void     \
  lk_f16o_gemm_w12<BM, BN, BK, WM, WN, true, true>(const device half*, const device uchar*, const device uchar*,    \
                                                   const device uint*, const device ushort*, const device half*,   \
                                                   device half*, const device half*,                               \
                                                   const constant LkF16oGemmParams*, uint, uint, uint3);
LKO_GEMM_W12_CA(32, 32, 32, 2, 2)
LKO_GEMM_W12_CA(64, 64, 32, 2, 2)
LKO_GEMM_W12_CA(32, 32, 64, 2, 2)
LKO_GEMM_W12_CA(64, 64, 64, 2, 2)
LKO_GEMM_W12_CA(64, 32, 32, 2, 2)
LKO_GEMM_W12_CA(64, 32, 64, 2, 2)
// float output (f16.swiglu_split: the gate|up GEMM keeps its values unrounded for the separate SwiGLU)
#define LKO_GEMM_W12_CA_F32(BM, BN, BK, WM, WN)                                                                    \
  template [[host_name("lk_f16o_gemm_w12_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_ca_f32")]] [[kernel]] void        \
  lk_f16o_gemm_w12<BM, BN, BK, WM, WN, false, true, float>(const device half*, const device uchar*,                \
                                                           const device uchar*, const device uint*,               \
                                                           const device ushort*, const device half*, device float*,\
                                                           const device half*, const constant LkF16oGemmParams*,  \
                                                           uint, uint, uint3);
LKO_GEMM_W12_CA_F32(32, 32, 32, 2, 2)
LKO_GEMM_W12_CA_F32(32, 32, 64, 2, 2)
LKO_GEMM_W12_CA_F32(64, 32, 32, 2, 2)
LKO_GEMM_W12_CA_F32(64, 32, 64, 2, 2)

// ---- LM head: out[v] = x[t-1] . table[v] (float) --------------------------------------------------------------------

struct LkF16oLmHeadParams {
  uint t, d, v;
};

// 8 simdgroups per threadgroup, 4 table rows per simdgroup: lanes stride over d in 8-half (16-byte) chunks, four
// independent row streams in flight; simd_sum per row. Scalar path when d % 8 != 0.
kernel void lk_f16o_lm_head(const device half* x [[buffer(0)]], const device half* table [[buffer(1)]],
                            device float* out [[buffer(2)]], constant LkF16oLmHeadParams& p [[buffer(3)]],
                            uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint R = 4;
  const uint v0 = (tg * 8 + sg) * R;
  if (v0 >= p.v) return;
  const device half* xr = x + size_t(p.t - 1) * p.d;
  float acc[R] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (p.d % 8 == 0) {
    for (uint c = lane * 8; c < p.d; c += 256) {
      const float4 x0 = float4(*reinterpret_cast<const device half4*>(xr + c));
      const float4 x1 = float4(*reinterpret_cast<const device half4*>(xr + c + 4));
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < R; ++r) {
        const uint v = min(v0 + r, p.v - 1);  // rows past the table re-read the last one (not stored)
        const device half* tr = table + size_t(v) * p.d + c;
        const float4 t0 = float4(*reinterpret_cast<const device half4*>(tr));
        const float4 t1 = float4(*reinterpret_cast<const device half4*>(tr + 4));
        acc[r] += dot(x0, t0) + dot(x1, t1);
      }
    }
  } else {
    for (uint c = lane; c < p.d; c += 32) {
      const float xv = float(xr[c]);
      for (uint r = 0; r < R; ++r) acc[r] = fma(xv, float(table[size_t(min(v0 + r, p.v - 1)) * p.d + c]), acc[r]);
    }
  }
  for (uint r = 0; r < R; ++r) {
    const float s = simd_sum(acc[r]);
    if (lane == 0 && v0 + r < p.v) out[v0 + r] = s;
  }
}

// K-split LM head (I4.48, f16.lm_head_ks = <NSG>x<NR>): the structure of lk_f16o_gemv_ks (K split across NSG
// simdgroups, NR rows per threadgroup, each lane 16 contiguous halves per row) with float logits; x = row t - 1.
// Needs d % 16 == 0 (the host checks; else lk_f16o_lm_head).
template <uint NSG, uint NR, uint V = 16>
[[kernel]] void lk_f16o_lm_head_ks(const device half* x [[buffer(0)]], const device half* table [[buffer(1)]],
                                   device float* out [[buffer(2)]], constant LkF16oLmHeadParams& p [[buffer(3)]],
                                   uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[NR * NSG];
  const uint row0 = tg * NR;
  const device half* xr = x + size_t(p.t - 1) * p.d;
  uint rows[NR];
  float acc[NR];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) rows[r] = min(row0 + r, p.v - 1), acc[r] = 0.0f;
  for (uint k0 = (sg * 32 + lane) * V; k0 < p.d; k0 += NSG * 32 * V) {
    if (V == 16) {
      float4 xv[4];
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 4; ++i) xv[i] = float4(*reinterpret_cast<const device half4*>(xr + k0 + 4 * i));
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < NR; ++r) {
        const device half4* wr = reinterpret_cast<const device half4*>(table + size_t(rows[r]) * p.d + k0);
        acc[r] += (dot(xv[0], float4(wr[0])) + dot(xv[1], float4(wr[1]))) + (dot(xv[2], float4(wr[2])) + dot(xv[3], float4(wr[3])));
      }
    } else {  // V = 8 (2026-12-09): two K steps per lane at D = 2048 with NSG = 4
      const float4 x0 = float4(*reinterpret_cast<const device half4*>(xr + k0)),
                   x1 = float4(*reinterpret_cast<const device half4*>(xr + k0 + 4));
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < NR; ++r) {
        const device half4* wr = reinterpret_cast<const device half4*>(table + size_t(rows[r]) * p.d + k0);
        acc[r] += dot(x0, float4(wr[0])) + dot(x1, float4(wr[1]));
      }
    }
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) acc[r] = simd_sum(acc[r]);
  if (lane == 0) {
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NR; ++r) red[r * NSG + sg] = acc[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0 || lane >= NR || row0 + lane >= p.v) return;
  float a = 0.0f;
  for (uint i = 0; i < NSG; ++i) a += red[lane * NSG + i];
  out[row0 + lane] = a;
}
#define LKO_LM_HEAD_KS(NSG, NR)                                                                                    \
  template [[host_name("lk_f16o_lm_head_ks_" #NSG "x" #NR)]] [[kernel]] void lk_f16o_lm_head_ks<NSG, NR>(          \
      const device half*, const device half*, device float*, constant LkF16oLmHeadParams&, uint, uint, uint);
LKO_LM_HEAD_KS(8, 1)
LKO_LM_HEAD_KS(4, 1)
LKO_LM_HEAD_KS(4, 2)
LKO_LM_HEAD_KS(8, 2)
LKO_LM_HEAD_KS(4, 4)
// The dense K-split LM head with the final RMSNorm folded in (2026-12-10 S10): D = 2048 = NSG * 32 * PER; each lane holds
// its PER elements of x (V-wide steps, the layout of lk_f16o_lm_head_ks<NSG, NR, V>), the sum of squares is reduced once
// per threadgroup (one barrier), y = half(g * half(x * r)) in registers, then the head's dots. One dispatch, no re-reads.
template <uint NSG, uint NR, uint V>
[[kernel]] void lk_f16o_lm_head_ks_rmsf(const device half* x [[buffer(0)]], const device half* table [[buffer(1)]],
                                        device float* out [[buffer(2)]], constant LkF16oLmHeadParams& p [[buffer(3)]],
                                        const device half* gam [[buffer(4)]], constant float& eps [[buffer(5)]],
                                        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 2048, PER = D / (NSG * 32), STEPS = PER / V;
  static_assert(PER % V == 0, "PER must be a multiple of V");
  threadgroup float red[NR * NSG];
  threadgroup float ssr[NSG];
  const uint row0 = tg * NR;
  const device half* xr = x + size_t(p.t - 1) * D;
  float4 y[PER / 4];
  float ss = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint st = 0; st < STEPS; ++st) {
    const uint k0 = (sg * 32 + lane) * V + st * NSG * 32 * V;
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < V / 4; ++i) {
      const float4 v = float4(*reinterpret_cast<const device half4*>(xr + k0 + 4 * i));
      y[st * (V / 4) + i] = v;
      ss += dot(v, v);
    }
  }
  ss = simd_sum(ss);
  if (lane == 0) ssr[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < NSG; ++i) tot += ssr[i];
  const float r = rsqrt(tot / float(D) + eps);
  _Pragma("clang loop unroll(full)")
  for (uint st = 0; st < STEPS; ++st) {
    const uint k0 = (sg * 32 + lane) * V + st * NSG * 32 * V;
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < V / 4; ++i) {
      const half4 h = half4(y[st * (V / 4) + i] * r);
      y[st * (V / 4) + i] = float4(half4(float4(*reinterpret_cast<const device half4*>(gam + k0 + 4 * i)) * float4(h)));
    }
  }
  uint rows[NR];
  float acc[NR];
  _Pragma("clang loop unroll(full)")
  for (uint q = 0; q < NR; ++q) rows[q] = min(row0 + q, p.v - 1), acc[q] = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint st = 0; st < STEPS; ++st) {
    const uint k0 = (sg * 32 + lane) * V + st * NSG * 32 * V;
    _Pragma("clang loop unroll(full)")
    for (uint q = 0; q < NR; ++q) {
      const device half4* wr = reinterpret_cast<const device half4*>(table + size_t(rows[q]) * D + k0);
      float d = 0.0f;
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < V / 4; ++i) d += dot(y[st * (V / 4) + i], float4(wr[i]));
      acc[q] += d;
    }
  }
  _Pragma("clang loop unroll(full)")
  for (uint q = 0; q < NR; ++q) acc[q] = simd_sum(acc[q]);
  if (lane == 0) {
    _Pragma("clang loop unroll(full)")
    for (uint q = 0; q < NR; ++q) red[q * NSG + sg] = acc[q];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0 || lane >= NR || row0 + lane >= p.v) return;
  float a = 0.0f;
  for (uint i = 0; i < NSG; ++i) a += red[lane * NSG + i];
  out[row0 + lane] = a;
}
#define LKO_LM_HEAD_KS_RMSF(NSG, NR, V, SUF)                                                                        \
  template [[host_name("lk_f16o_lm_head_ks_rmsf_" #NSG "x" #NR SUF)]] [[kernel]] void                                \
  lk_f16o_lm_head_ks_rmsf<NSG, NR, V>(const device half*, const device half*, device float*,                          \
                                       constant LkF16oLmHeadParams&, const device half*, constant float&, uint, uint, uint);
LKO_LM_HEAD_KS_RMSF(4, 2, 16, "")
LKO_LM_HEAD_KS_RMSF(4, 4, 16, "")
LKO_LM_HEAD_KS_RMSF(4, 2, 8, "_v8")
LKO_LM_HEAD_KS_RMSF(4, 4, 8, "_v8")
LKO_LM_HEAD_KS_RMSF(4, 8, 8, "_v8")
LKO_LM_HEAD_KS_RMSF(8, 1, 8, "_v8")
LKO_LM_HEAD_KS_RMSF(8, 2, 8, "_v8")
LKO_LM_HEAD_KS_RMSF(2, 8, 8, "_v8")
LKO_LM_HEAD_KS_RMSF(2, 8, 16, "")

#define LKO_LM_HEAD_KS_V8(NSG, NR)                                                                                 \
  template [[host_name("lk_f16o_lm_head_ks_" #NSG "x" #NR "_v8")]] [[kernel]] void lk_f16o_lm_head_ks<NSG, NR, 8>(  \
      const device half*, const device half*, device float*, constant LkF16oLmHeadParams&, uint, uint, uint);
LKO_LM_HEAD_KS_V8(4, 4)
LKO_LM_HEAD_KS_V8(4, 2)
LKO_LM_HEAD_KS_V8(8, 2)
LKO_LM_HEAD_KS_V8(4, 8)
LKO_LM_HEAD_KS_V8(2, 8)

// The decode's final RMSNorm for the dense head (f16.cert_dense on rmsnorm_lm_head_argmax_cert_opt, 2026-12-09): ONE
// simdgroup normalizes row t - 1 in lk_f16o_cert_screen_rms's order (lane-strided sum of squares, simd_sum) and rounding
// (y = half(g * half(x * r))) into y; the dense head then reads y. (A version folding the norm into every simdgroup of the
// head re-summed the row ~300k times: 2.4-8.5x slower.)
kernel void lk_f16o_rms_row(const device half* x [[buffer(0)]], const device half* gam [[buffer(1)]],
                            device half* y [[buffer(2)]], constant LkF16oLmHeadParams& p [[buffer(3)]],
                            constant float& eps [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint nt [[threads_per_threadgroup]]) {
  // 256 threads, half4 loads (2026-12-10: one simdgroup with lane-strided 2-byte loads took 40 us vs MLX's 8.6)
  threadgroup float part[32];
  const device half* xr = x + size_t(p.t - 1) * p.d;
  float ss = 0.0f;
  const uint c0 = tid * 8;
  const bool one = p.d == nt * 8;  // one 8-half chunk per thread: keep x in registers for the write
  float4 a0 = 0.0f, a1 = 0.0f, g0 = 0.0f, g1 = 0.0f;
  if (one) {
    a0 = float4(*reinterpret_cast<const device half4*>(xr + c0));
    a1 = float4(*reinterpret_cast<const device half4*>(xr + c0 + 4));
    g0 = float4(*reinterpret_cast<const device half4*>(gam + c0));  // gamma before the barrier: its load overlaps the reduction
    g1 = float4(*reinterpret_cast<const device half4*>(gam + c0 + 4));
    ss = dot(a0, a0) + dot(a1, a1);
  } else {
    for (uint c = tid * 4; c < p.d; c += nt * 4) {
      const float4 v = float4(*reinterpret_cast<const device half4*>(xr + c));
      ss += dot(v, v);
    }
  }
  ss = simd_sum(ss);
  if (lane == 0) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint i = 0; i < (nt + 31) / 32; ++i) tot += part[i];
  const float r = rsqrt(tot / float(p.d) + eps);
  if (one) {
    const half4 h0 = half4(a0 * r), h1 = half4(a1 * r);
    *reinterpret_cast<device half4*>(y + c0) = half4(g0 * float4(h0));
    *reinterpret_cast<device half4*>(y + c0 + 4) = half4(g1 * float4(h1));
    return;
  }
  for (uint c = tid * 4; c < p.d; c += nt * 4) {
    const half4 h = half4(float4(*reinterpret_cast<const device half4*>(xr + c)) * r);
    *reinterpret_cast<device half4*>(y + c) = half4(float4(*reinterpret_cast<const device half4*>(gam + c)) * float4(h));
  }
}

// ---- certified LM-head argmax (phase 3 P11, docs/impl-notes/phase3-perf-ideas.md) -----------------------------------
// The decode token = argmax over V rows of x . table[v], computed exactly as lk_f16o_lm_head(_ks) + torch.argmax, but
// reading a 6-bit screening copy of the table first: rows whose score provably can't reach the best one are skipped.
//   screen: per row a coarse score c (6-bit codes, one f16 scale per 64 values) and a rigorous slack S covering the
//     quantization error (||x|| ||e_row||, e = table - dequantized) and the f32 rounding of both this pass and the dense
//     kernel; up = c + S per row, the max of lo = c - S per threadgroup.
//   select: T = max lo; rows with !(up < T) survive (a NaN keeps a row), at most LK_CERT_K; more (or none) = fallback to
//     every row. A row that wins (or ties) the dense argmax always survives: dense <= up and dense_best >= T.
//   rescore: the dense kernel's own per-row arithmetic (same code, rows taken from the survivor list) -> bit-identical.
//   argmax: torch's rule over (value, row): NaN is the maximum, ties -> the smallest row.
#define LK_CERT_K 256u
struct LkCertParams {
  uint t, d, v, ntg;
};
// codes: per row D/64 groups of 12 uint32 = 64 six-bit codes (code + 32, little-endian bit stream); scales f16 [V, D/64];
// norms f32 [V, 2] = (||table row||, ||e_row||), both rounded up.
kernel void lk_f16o_cert_screen(const device half* x [[buffer(0)]], const device uint* codes [[buffer(1)]],
                                const device half* scales [[buffer(2)]], const device float* norms [[buffer(3)]],
                                device float* up [[buffer(4)]], device float* tgmax [[buffer(5)]],
                                constant LkCertParams& p [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  // D = 2048 fast path layout: lane = 64-value group (ng = 32); x's group lives in registers for every row; each row's
  // group = 3 x 16-byte loads. Other D: groups g = lane, lane + 32, ... (x reloaded).
  constexpr uint R = 8;
  threadgroup float red[8];
  const device half* xr = x + size_t(p.t - 1) * p.d;
  const uint ng = p.d / 64, words = ng * 12;

  float ss = 0.0f;
  for (uint c = lane; c < p.d; c += 32) { const float xv = float(xr[c]); ss += xv * xv; }
  const float xn = sqrt(simd_sum(ss)) * (1.0f + 1.0f / 65536.0f);
  float best = -INFINITY;
  const uint v0 = (tg * 8 + sg) * R;
  half4 xh[16];
  const bool fast = ng == 32;
  if (fast) {
    const device half4* xg4 = reinterpret_cast<const device half4*>(xr + lane * 64);
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 16; ++i) xh[i] = xg4[i];
  }
  for (uint r = 0; r < R; ++r) {
    const uint v = v0 + r;
    if (v >= p.v) break;
    float acc = 0.0f;
    for (uint g = lane; g < ng; g += 32) {
      const device uint4* w4 = reinterpret_cast<const device uint4*>(codes + size_t(v) * words + g * 12);
      const uint4 a0 = w4[0], a1 = w4[1], a2 = w4[2];
      const uint wv[12] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w, a2.x, a2.y, a2.z, a2.w};
      if (!fast) {
        const device half4* xg4 = reinterpret_cast<const device half4*>(xr + g * 64);
        for (uint i = 0; i < 16; ++i) xh[i] = xg4[i];
      }
      float a = 0.0f;
      _Pragma("clang loop unroll(full)")
      for (uint k = 0; k < 64; ++k) {
        const uint bit = 6 * k, wi = bit >> 5, off = bit & 31;
        uint u = wv[wi] >> off;
        if (off > 26) u |= wv[wi + 1] << (32 - off);
        a += float(int(u & 63u) - 32) * float(xh[k >> 2][k & 3]);
      }
      acc += a * float(scales[size_t(v) * ng + g]);
    }
    const float c = simd_sum(acc);
    if (lane == 0) {
      const float wn = norms[2 * size_t(v)], en = norms[2 * size_t(v) + 1];
      // quantization error + f32 rounding of both passes (<= 128 u * ||x|| * (||w|| + ||e||)), inflated; + |c| 2^-20
      const float slack = (xn * en + 128.0f * 5.9604645e-8f * xn * (wn + en)) * (1.0f + 1.0f / 262144.0f) +
                          fabs(c) * (1.0f / 1048576.0f);
      up[v] = c + slack;
      best = fmax(best, c - slack);
    }
  }
  if (lane == 0) red[sg] = best;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane == 0) {
    float m = red[0];
    for (uint i = 1; i < 8; ++i) m = fmax(m, red[i]);
    tgmax[tg] = m;
  }
}

// lk_f16o_cert_screen_rms (2026-12-09, Qwen3-ASR S10: the decode's final RMSNorm was a dispatch of its own, 12.7 vs
// MLX's 5.4 us): the screen on y = rmsnorm(x) * g, computed in every threadgroup from the raw last row (HF Qwen3RMSNorm
// rounding as lk_f16_rmsnorm: h = f16(x * rsqrt(mean(x^2) + eps)), y = f16(g * h)); every threadgroup reduces in the same
// order, so all see the same y. Threadgroup 0 also stores y (xout [D]) for the rescore, which then reads that row (the
// host passes t = 1 there). D = 2048 only (the register fast path).
kernel void lk_f16o_cert_screen_rms(const device half* x [[buffer(0)]], const device uint* codes [[buffer(1)]],
                                    const device half* scales [[buffer(2)]], const device float* norms [[buffer(3)]],
                                    device float* up [[buffer(4)]], device float* tgmax [[buffer(5)]],
                                    constant LkCertParams& p [[buffer(6)]], const device half* gam [[buffer(7)]],
                                    device half* xout [[buffer(8)]], constant float& eps [[buffer(9)]],
                                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint R = 8, NG = 32, WORDS = NG * 12;
  threadgroup float red[8];
  const device half* xr = x + size_t(p.t - 1) * p.d;
  float ss = 0.0f;
  for (uint c = lane; c < p.d; c += 32) { const float xv = float(xr[c]); ss += xv * xv; }
  const float r = rsqrt(simd_sum(ss) / float(p.d) + eps);
  half4 xh[16];
  float s2 = 0.0f;
  const device half4* xg4 = reinterpret_cast<const device half4*>(xr + lane * 64);
  const device half4* gg4 = reinterpret_cast<const device half4*>(gam + lane * 64);
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < 16; ++i) {
    const half4 h = half4(float4(xg4[i]) * r);
    const half4 y = half4(float4(gg4[i]) * float4(h));
    xh[i] = y;
    const float4 yf = float4(y);
    s2 += dot(yf, yf);
  }
  if (tg == 0 && sg == 0) {
    device half4* o4 = reinterpret_cast<device half4*>(xout + lane * 64);
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 16; ++i) o4[i] = xh[i];
  }
  const float xn = sqrt(simd_sum(s2)) * (1.0f + 1.0f / 65536.0f);
  float best = -INFINITY;
  const uint v0 = (tg * 8 + sg) * R;
  for (uint rr = 0; rr < R; ++rr) {
    const uint v = v0 + rr;
    if (v >= p.v) break;
    const device uint4* w4 = reinterpret_cast<const device uint4*>(codes + size_t(v) * WORDS + lane * 12);
    const uint4 a0 = w4[0], a1 = w4[1], a2 = w4[2];
    const uint wv[12] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w, a2.x, a2.y, a2.z, a2.w};
    float a = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint k = 0; k < 64; ++k) {
      const uint bit = 6 * k, wi = bit >> 5, off = bit & 31;
      uint u = wv[wi] >> off;
      if (off > 26) u |= wv[wi + 1] << (32 - off);
      a += float(int(u & 63u) - 32) * float(xh[k >> 2][k & 3]);
    }
    const float c = simd_sum(a * float(scales[size_t(v) * NG + lane]));
    if (lane == 0) {
      const float wn = norms[2 * size_t(v)], en = norms[2 * size_t(v) + 1];
      const float slack = (xn * en + 128.0f * 5.9604645e-8f * xn * (wn + en)) * (1.0f + 1.0f / 262144.0f) +
                          fabs(c) * (1.0f / 1048576.0f);
      up[v] = c + slack;
      best = fmax(best, c - slack);
    }
  }
  if (lane == 0) red[sg] = best;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane == 0) {
    float m = red[0];
    for (uint i = 1; i < 8; ++i) m = fmax(m, red[i]);
    tgmax[tg] = m;
  }
}

// ctrl[0] = rows to rescore, ctrl[1] = 1 for the fallback (every row; the list unused). One threadgroup of 1024.
// CK = the survivor cap: LK_CERT_K (256; lk_f16o_cert_select) or 512 (lk_f16o_cert_select_512: the Q6_K head, whose
// 5-bit screen keeps up to 352 rows on the 8B, F11 2026-11-28).
template <uint CK>
[[kernel]] void lk_f16o_cert_select_k(const device float* up [[buffer(0)]], const device float* tgmax [[buffer(1)]],
                                device uint* idx [[buffer(2)]], device uint* ctrl [[buffer(3)]],
                                constant LkCertParams& p [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sm[32];
  threadgroup atomic_uint cnt;
  float m = -INFINITY;
  for (uint i = tid; i < p.ntg; i += 1024) m = fmax(m, tgmax[i]);
  m = simd_max(m);
  if (lane == 0) sm[sg] = m;
  if (tid == 0) atomic_store_explicit(&cnt, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float T = sm[0];
  for (uint i = 1; i < 32; ++i) T = fmax(T, sm[i]);
  for (uint v = tid; v < p.v; v += 1024) {
    if (!(up[v] < T)) {
      const uint k = atomic_fetch_add_explicit(&cnt, 1u, memory_order_relaxed);
      if (k < CK) idx[k] = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    const uint n = atomic_load_explicit(&cnt, memory_order_relaxed);
    const bool fb = n == 0 || n > CK;
    ctrl[0] = fb ? p.v : n;
    ctrl[1] = fb ? 1u : 0u;
  }
}
template [[host_name("lk_f16o_cert_select")]] [[kernel]] decltype(lk_f16o_cert_select_k<LK_CERT_K>) lk_f16o_cert_select_k<LK_CERT_K>;
template [[host_name("lk_f16o_cert_select_512")]] [[kernel]] decltype(lk_f16o_cert_select_k<512>) lk_f16o_cert_select_k<512>;
// f16.cert_k = 16384 (2026-12-04, Llama 8B on the Mac: ~8k survivors on a hard token; 256 forced the all-rows fallback)
template [[host_name("lk_f16o_cert_select_16k")]] [[kernel]] decltype(lk_f16o_cert_select_k<16384>) lk_f16o_cert_select_k<16384>;
template [[host_name("lk_f16o_cert_select_32k")]] [[kernel]] decltype(lk_f16o_cert_select_k<32768>) lk_f16o_cert_select_k<32768>;

// The survivors' logits with lk_f16o_lm_head_ks's exact per-row arithmetic (rows from the list, grid-stride over
// ctrl[0] entries): vals[i] = x . table[row_i], rows[i] = row_i.
template <uint NSG, uint NR>
[[kernel]] void lk_f16o_cert_rescore_ks(const device half* x [[buffer(0)]], const device half* table [[buffer(1)]],
                                        const device uint* idx [[buffer(2)]], const device uint* ctrl [[buffer(3)]],
                                        device float* vals [[buffer(4)]], device uint* rowsOut [[buffer(5)]],
                                        constant LkF16oLmHeadParams& p [[buffer(6)]],
                                        uint tg [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]],
                                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[NR * NSG];
  const uint n = ctrl[0];
  const bool fb = ctrl[1] != 0;
  const device half* xr = x + size_t(p.t - 1) * p.d;
  for (uint i0 = tg * NR; i0 < n; i0 += ntg * NR) {
    uint rows[NR];
    float acc[NR];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NR; ++r) {
      const uint i = min(i0 + r, n - 1);
      rows[r] = fb ? i : idx[i];
      acc[r] = 0.0f;
    }
    for (uint k0 = (sg * 32 + lane) * 16; k0 < p.d; k0 += NSG * 512) {
      float4 xv[4];
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 4; ++i) xv[i] = float4(*reinterpret_cast<const device half4*>(xr + k0 + 4 * i));
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < NR; ++r) {
        const device half4* wr = reinterpret_cast<const device half4*>(table + size_t(rows[r]) * p.d + k0);
        acc[r] += (dot(xv[0], float4(wr[0])) + dot(xv[1], float4(wr[1]))) + (dot(xv[2], float4(wr[2])) + dot(xv[3], float4(wr[3])));
      }
    }
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NR; ++r) acc[r] = simd_sum(acc[r]);
    if (lane == 0) {
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < NR; ++r) red[r * NSG + sg] = acc[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < NR && i0 + lane < n) {
      float a = 0.0f;
      for (uint i = 0; i < NSG; ++i) a += red[lane * NSG + i];
      vals[i0 + lane] = a;
      rowsOut[i0 + lane] = rows[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#define LKO_CERT_RESCORE_KS(NSG, NR)                                                                               \
  template [[host_name("lk_f16o_cert_rescore_ks_" #NSG "x" #NR)]] [[kernel]] void lk_f16o_cert_rescore_ks<NSG, NR>( \
      const device half*, const device half*, const device uint*, const device uint*, device float*, device uint*,  \
      constant LkF16oLmHeadParams&, uint, uint, uint, uint);
LKO_CERT_RESCORE_KS(8, 1)
LKO_CERT_RESCORE_KS(4, 1)
LKO_CERT_RESCORE_KS(4, 2)
LKO_CERT_RESCORE_KS(8, 2)
LKO_CERT_RESCORE_KS(4, 4)

// The same for lk_f16o_lm_head (4 rows per simdgroup over all of D, d % 8 == 0 path), 8 simdgroups per threadgroup.
kernel void lk_f16o_cert_rescore(const device half* x [[buffer(0)]], const device half* table [[buffer(1)]],
                                 const device uint* idx [[buffer(2)]], const device uint* ctrl [[buffer(3)]],
                                 device float* vals [[buffer(4)]], device uint* rowsOut [[buffer(5)]],
                                 constant LkF16oLmHeadParams& p [[buffer(6)]],
                                 uint tg [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint R = 4;
  const uint n = ctrl[0];
  const bool fb = ctrl[1] != 0;
  const device half* xr = x + size_t(p.t - 1) * p.d;
  for (uint i0 = (tg * 8 + sg) * R; i0 < n; i0 += ntg * 8 * R) {
    float acc[R] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint rows[R];
    for (uint r = 0; r < R; ++r) { const uint i = min(i0 + r, n - 1); rows[r] = fb ? i : idx[i]; }
    for (uint c = lane * 8; c < p.d; c += 256) {
      const float4 x0 = float4(*reinterpret_cast<const device half4*>(xr + c));
      const float4 x1 = float4(*reinterpret_cast<const device half4*>(xr + c + 4));
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < R; ++r) {
        const device half* tr = table + size_t(rows[r]) * p.d + c;
        const float4 t0 = float4(*reinterpret_cast<const device half4*>(tr));
        const float4 t1 = float4(*reinterpret_cast<const device half4*>(tr + 4));
        acc[r] += dot(x0, t0) + dot(x1, t1);
      }
    }
    for (uint r = 0; r < R; ++r) {
      const float s = simd_sum(acc[r]);
      if (lane == 0 && i0 + r < n) { vals[i0 + r] = s; rowsOut[i0 + r] = rows[r]; }
    }
  }
}

// torch.argmax over (vals[i], rows[i]), i < ctrl[0]: NaN is the maximum, ties -> the smallest row. One threadgroup.
static inline bool lk_cert_better(float v, uint r, float bv, uint br) {
  const bool vn = isnan(v), bn = isnan(bv);
  if (vn != bn) return vn;
  if (vn || v == bv) return r < br;
  return v > bv;
}
kernel void lk_f16o_cert_argmax(const device float* vals [[buffer(0)]], const device uint* rows [[buffer(1)]],
                                const device uint* ctrl [[buffer(2)]], device long* out [[buffer(3)]],
                                uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
  const uint n = ctrl[0];
  float bv = -INFINITY;
  uint br = 0xFFFFFFFFu;
  for (uint i = tid; i < n; i += 1024)
    if (lk_cert_better(vals[i], rows[i], bv, br)) { bv = vals[i]; br = rows[i]; }
  for (ushort off = 16; off > 0; off >>= 1) {
    const float ov = simd_shuffle_down(bv, off);
    const uint orr = simd_shuffle_down(br, off);
    if (lane + off < 32 && lk_cert_better(ov, orr, bv, br)) { bv = ov; br = orr; }
  }
  threadgroup float sv[32];
  threadgroup uint sr[32];
  if (lane == 0) { sv[sg] = bv; sr[sg] = br; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    bv = lane < nsg ? sv[lane] : -INFINITY;
    br = lane < nsg ? sr[lane] : 0xFFFFFFFFu;
    for (ushort off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_down(bv, off);
      const uint orr = simd_shuffle_down(br, off);
      if (lane + off < 32 && lk_cert_better(ov, orr, bv, br)) { bv = ov; br = orr; }
    }
    if (lane == 0) out[0] = br == 0xFFFFFFFFu ? 0 : long(br);
  }
}

// ---- QK-norm + RoPE + KV write ----------------------------------------------------------------------------------

struct LkF16oQkrParams {
  uint t, q_heads, kv_heads, cap;
  float eps;
  float two_pi_hi, two_pi_lo;  // 2 pi = hi + lo
  float inv_freq[64];
  uint pad;  // f16.attn_pad_keys: threadgroups t .. t + pad - 1 zero cache rows pos + t .. (k and v)
};

// qkv [t, (q_heads + 2 kv_heads) * 128]. One 256-thread threadgroup per row i: the row's 64 RoPE cos / sin pairs are
// computed once into threadgroup memory (every head of the row shares them), then simdgroup sg takes head slots sg,
// sg + 8, ...: slots [0, q_heads) are q heads (rmsnorm with qg, RoPE, -> out [t, q_heads * 128]), [q_heads, q_heads +
// kv_heads) k heads (kg, RoPE, -> kc[pos + i]), the rest v heads (copied to vc[pos + i]). Lane l holds dims 2l, 2l + 1
// and 2l + 64, 2l + 65 (the RoPE pairs). The basic composition's roundings: h = half(x * rsqrt(mean(x^2) + eps)),
// y = half(g * h), out = half(rope(y)); the angle and cos / sin as lk_f16_rope. pos + t <= cap is checked on the CPU
// (here an invalid pos writes nothing).
kernel void lk_f16o_qknorm_rope_kv(const device half* qkv [[buffer(0)]], const device half* qg [[buffer(1)]],
                                   const device half* kg [[buffer(2)]], const device long* pos [[buffer(3)]],
                                   device half* kc [[buffer(4)]], device half* vc [[buffer(5)]],
                                   device half* out [[buffer(6)]], constant LkF16oQkrParams& p [[buffer(7)]],
                                   uint i [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float cs[64], sn[64];
  const uint slots = p.q_heads + 2 * p.kv_heads;
  const long pos0 = pos[0];
  if (i >= p.t) {  // f16.attn_pad_keys: zero row pos0 + i of both caches
    if (i < p.t + p.pad && pos0 >= 0 && pos0 + long(p.t + p.pad) <= long(p.cap)) {
      const uint kvd4 = p.kv_heads * 32;  // half4 per row
      device half4* k4 = reinterpret_cast<device half4*>(kc + size_t(pos0 + long(i)) * p.kv_heads * 128);
      device half4* v4 = reinterpret_cast<device half4*>(vc + size_t(pos0 + long(i)) * p.kv_heads * 128);
      for (uint e = tid; e < kvd4; e += 256) k4[e] = v4[e] = half4(0.0h);
    }
    return;
  }
  if (pos0 < 0 || pos0 + long(p.t) > long(p.cap)) return;  // uniform over the threadgroup
  const long row = pos0 + long(i);
  if (tid < 64) {
    const float angle = float(row) * p.inv_freq[tid];  // the position is exact below 2^24
    const float k = rint(angle * 0.15915494309189535f);
    float rr = fma(-k, p.two_pi_hi, angle);
    rr = fma(-k, p.two_pi_lo, rr);
    cs[tid] = cos(rr);
    sn[tid] = sin(rr);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint kvd = p.kv_heads * 128, j = 2 * lane;
  const float2 c = float2(cs[j], cs[j + 1]), s = float2(sn[j], sn[j + 1]);
  for (uint slot = sg; slot < slots; slot += 8) {
    const device half* src = qkv + size_t(i) * slots * 128 + slot * 128;
    if (slot >= p.q_heads + p.kv_heads) {  // v: copy
      device half* dst = vc + size_t(row) * kvd + (slot - p.q_heads - p.kv_heads) * 128;
      *reinterpret_cast<device half2*>(dst + j) = *reinterpret_cast<const device half2*>(src + j);
      *reinterpret_cast<device half2*>(dst + j + 64) = *reinterpret_cast<const device half2*>(src + j + 64);
      continue;
    }
    const bool is_q = slot < p.q_heads;
    const device half* g = is_q ? qg : kg;
    device half* dst = is_q ? out + size_t(i) * p.q_heads * 128 + slot * 128
                            : kc + size_t(row) * kvd + (slot - p.q_heads) * 128;
    const float2 x0 = float2(*reinterpret_cast<const device half2*>(src + j));
    const float2 x1 = float2(*reinterpret_cast<const device half2*>(src + j + 64));
    const float ss = simd_sum(x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y);
    const float r = rsqrt(ss / 128.0f + p.eps);
    const float2 g0 = float2(*reinterpret_cast<const device half2*>(g + j));
    const float2 g1 = float2(*reinterpret_cast<const device half2*>(g + j + 64));
    const float2 y0 = float2(half2(g0 * float2(half2(x0 * r))));
    const float2 y1 = float2(half2(g1 * float2(half2(x1 * r))));
    *reinterpret_cast<device half2*>(dst + j) = half2(y0 * c - y1 * s);
    *reinterpret_cast<device half2*>(dst + j + 64) = half2(y1 * c + y0 * s);
  }
}

// rope_kv (Llama 3: no QK-norm, RoPE from an f32 inv_freq table): qkv [t, (q_heads + 2 kv_heads) * HD]. One 256-thread
// threadgroup per row i: the row's HD / 2 cos / sin pairs into threadgroup memory, then simdgroup sg takes head slots
// sg, sg + 8, ...: q heads -> RoPE -> out [t, q_heads * HD], k heads -> RoPE -> kc[pos + i], v heads -> vc[pos + i].
// HD = 128: lane l holds dims 2l, 2l + 1, 2l + 64, 2l + 65; HD = 64: dims l and l + 32. Arithmetic = lk_f16_rope_tab
// (angle = f32(pos) * inv_freq rounded once, the same reduction and cos / sin, out = half(x0 c - x1 s)): bit-identical
// to the basic rope_tab + kv_write composition.
struct LkF16oRkvParams {
  uint t, q_heads, kv_heads, cap;
  float two_pi_hi, two_pi_lo;
};
template <uint HD>
[[kernel]] void lk_f16o_rope_kv(const device half* qkv [[buffer(0)]], const device float* inv_freq [[buffer(1)]],
                               const device long* pos [[buffer(2)]], device half* kc [[buffer(3)]],
                               device half* vc [[buffer(4)]], device half* out [[buffer(5)]],
                               constant LkF16oRkvParams& p [[buffer(6)]], uint i [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint H2 = HD / 2;
  threadgroup float cs[H2], sn[H2];
  const uint slots = p.q_heads + 2 * p.kv_heads;
  const long pos0 = pos[0];
  if (i >= p.t || pos0 < 0 || pos0 + long(p.t) > long(p.cap)) return;
  const long row = pos0 + long(i);
  if (tid < H2) {
    const float angle = float(row) * inv_freq[tid];
    const float k = rint(angle * 0.15915494309189535f);
    float rr = fma(-k, p.two_pi_hi, angle);
    rr = fma(-k, p.two_pi_lo, rr);
    cs[tid] = cos(rr);
    sn[tid] = sin(rr);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint kvd = p.kv_heads * HD;
  for (uint slot = sg; slot < slots; slot += 8) {
    const device half* src = qkv + size_t(i) * slots * HD + slot * HD;
    const bool is_v = slot >= p.q_heads + p.kv_heads, is_q = slot < p.q_heads;
    device half* dst = is_v ? vc + size_t(row) * kvd + (slot - p.q_heads - p.kv_heads) * HD
                     : is_q ? out + size_t(i) * p.q_heads * HD + slot * HD
                            : kc + size_t(row) * kvd + (slot - p.q_heads) * HD;
    if (HD == 128) {
      const uint j = 2 * lane;
      const half2 a = *reinterpret_cast<const device half2*>(src + j), b = *reinterpret_cast<const device half2*>(src + j + 64);
      if (is_v) {
        *reinterpret_cast<device half2*>(dst + j) = a;
        *reinterpret_cast<device half2*>(dst + j + 64) = b;
        continue;
      }
      const float2 x0 = float2(a), x1 = float2(b), c = float2(cs[j], cs[j + 1]), s = float2(sn[j], sn[j + 1]);
      *reinterpret_cast<device half2*>(dst + j) = half2(x0 * c - x1 * s);
      *reinterpret_cast<device half2*>(dst + j + 64) = half2(x1 * c + x0 * s);
    } else {
      const uint j = lane;
      if (is_v) {
        dst[j] = src[j];
        dst[j + H2] = src[j + H2];
        continue;
      }
      const float x0 = float(src[j]), x1 = float(src[j + H2]), c = cs[j], s = sn[j];
      dst[j] = half(x0 * c - x1 * s);
      dst[j + H2] = half(x1 * c + x0 * s);
    }
  }
}
// rope_kv v4 (f16.rope_kv_v4, 2026-12-03, L1 Mac: the half2-per-lane kernel ran 1.5-1.8x MLX's rope at ~250 GB/s):
// HD = 128 only; thread (slot sub-index, quad) handles dims 4q..4q+3 and 64+4q..64+4q+3 of one head slot with half4
// loads / stores (16 threads per head, 16 heads per 256-thread pass). Same per-element arithmetic as lk_f16o_rope_kv
// (bit-identical); the row's cos / sin from threadgroup memory as before.
[[kernel]] void lk_f16o_rope_kv_v4_hd128(const device half* qkv [[buffer(0)]], const device float* inv_freq [[buffer(1)]],
                                         const device long* pos [[buffer(2)]], device half* kc [[buffer(3)]],
                                         device half* vc [[buffer(4)]], device half* out [[buffer(5)]],
                                         constant LkF16oRkvParams& p [[buffer(6)]], uint i [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint HD = 128, H2 = 64;
  threadgroup float cs[H2], sn[H2];
  const uint slots = p.q_heads + 2 * p.kv_heads;
  const long pos0 = pos[0];
  if (i >= p.t || pos0 < 0 || pos0 + long(p.t) > long(p.cap)) return;
  const long row = pos0 + long(i);
  if (tid < H2) {
    const float angle = float(row) * inv_freq[tid];
    const float k = rint(angle * 0.15915494309189535f);
    float rr = fma(-k, p.two_pi_hi, angle);
    rr = fma(-k, p.two_pi_lo, rr);
    cs[tid] = cos(rr);
    sn[tid] = sin(rr);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint kvd = p.kv_heads * HD;
  const uint q4 = tid % 16, j = 4 * q4;
  const float4 c = float4(cs[j], cs[j + 1], cs[j + 2], cs[j + 3]), sv = float4(sn[j], sn[j + 1], sn[j + 2], sn[j + 3]);
  for (uint slot = tid / 16; slot < slots; slot += 16) {
    const device half* src = qkv + size_t(i) * slots * HD + slot * HD;
    const bool is_v = slot >= p.q_heads + p.kv_heads, is_q = slot < p.q_heads;
    device half* dst = is_v ? vc + size_t(row) * kvd + (slot - p.q_heads - p.kv_heads) * HD
                     : is_q ? out + size_t(i) * p.q_heads * HD + slot * HD
                            : kc + size_t(row) * kvd + (slot - p.q_heads) * HD;
    const half4 a = *reinterpret_cast<const device half4*>(src + j), b = *reinterpret_cast<const device half4*>(src + j + 64);
    if (is_v) {
      *reinterpret_cast<device half4*>(dst + j) = a;
      *reinterpret_cast<device half4*>(dst + j + 64) = b;
      continue;
    }
    const float4 x0 = float4(a), x1 = float4(b);
    *reinterpret_cast<device half4*>(dst + j) = half4(x0 * c - x1 * sv);
    *reinterpret_cast<device half4*>(dst + j + 64) = half4(x1 * c + x0 * sv);
  }
}
template [[host_name("lk_f16o_rope_kv_hd64")]] [[kernel]] decltype(lk_f16o_rope_kv<64>) lk_f16o_rope_kv<64>;
template [[host_name("lk_f16o_rope_kv_hd128")]] [[kernel]] decltype(lk_f16o_rope_kv<128>) lk_f16o_rope_kv<128>;

// ---- flash attention on simdgroup matrices --------------------------------------------------------------------------
// One simdgroup owns 8 query rows; its Q fragments (scaled into the exp2 domain) and O accumulators stay in registers
// as float 8x8 simdgroup matrices. Per 32-key tile, K and V go through threadgroup memory as half, shared by the
// threadgroup's simdgroups, and are multiplied as half fragments (mixed-precision MMA: half operands are exact in the
// float products, accumulation in float). S = Q K^T, online softmax in registers (lane = row fm, columns fn, fn + 1,
// the hardware 8x8 fragment layout; a row lives on lanes {x, x^1, x^8, x^9}), O = diag(corr) O + P V with P float; out = O / l
// rounded once.

constexpr constant uint LKO_BK = 32;

struct LkoFlashArgs {
  const device half* q;   // row 0 of the queries, at the head's column
  const device half* kb;  // key row 0 (absolute index 0), at the head's column
  const device half* vb;
  device half* out;
  uint ldq, ldk, ldo;
  uint r0;            // this simdgroup's first query row
  uint r_end;         // query rows < r_end are valid
  uint k_beg, k_end;  // keys of the threadgroup's tiles: [k_beg, k_end)
  uint k_mine;        // keys this simdgroup needs (< k_end; causal)
  long qpos_base;     // causal: query row i is at position qpos_base + i
  bool causal;
  float scale;
  device float* part;  // PART: row i's partial (m, l, -, -, unnormalized O [HD]) at part + i * part_ld
  uint part_ld;
};

// RB row blocks of 8 query rows per simdgroup (RB = 2: each K / V fragment loaded from threadgroup memory feeds two
// row blocks; prefill). a.r0 = the simdgroup's first row, its rows a.r0 .. a.r0 + 8 RB.
// lko_flash's softmax exponentials: precise exp2 by default; LKO_FLASH_FAST_EXP2 = fast::exp2 like MLX's steel attention
// (I4.58 A/B, 2026-11-14)
#ifdef LKO_FLASH_FAST_EXP2
#define LKO_FLASH_EXP2(x) fast::exp2(x)
#else
#define LKO_FLASH_EXP2(x) exp2(x)
#endif
template <uint HD, uint RB = 1, bool PART = false>
METAL_FUNC void lko_flash(thread const LkoFlashArgs& a, threadgroup half* Ks, threadgroup half* Vs, uint tid,
                          uint nthreads, uint lane) {
  constexpr uint NC = HD / 8, LV = HD + 8, NKB = LKO_BK / 8;
  const uint qid = lane / 4;
  const uint fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
  const float qs = a.scale * M_LOG2E_F;
  simdgroup_float8x8 Qf[RB][NC], Of[RB][NC];
  float m[RB], l[RB];
  _Pragma("clang loop unroll(full)")
  for (uint rb = 0; rb < RB; ++rb) {
    const uint i = a.r0 + rb * 8 + fm;
    _Pragma("clang loop unroll(full)")
    for (uint c = 0; c < NC; ++c) {
      float2 v = 0.0f;
      if (i < a.r_end) v = float2(*reinterpret_cast<const device half2*>(a.q + size_t(i) * a.ldq + c * 8 + fn)) * qs;
      thread auto& qe = Qf[rb][c].thread_elements();
      qe[0] = v.x;
      qe[1] = v.y;
      Of[rb][c] = simdgroup_float8x8(0.0f);
    }
    m[rb] = -INFINITY;
    l[rb] = 0.0f;
  }
  for (uint k0 = a.k_beg; k0 < a.k_end; k0 += LKO_BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < LKO_BK * HD / 4; e += nthreads) {
      const uint r = e / (HD / 4), c = (e % (HD / 4)) * 4, j = k0 + r;
      half4 kv = 0.0h, vv = 0.0h;
      if (j < a.k_end) {
        const int o = int(j) * int(a.ldk) + int(c);
        kv = *reinterpret_cast<const device half4*>(a.kb + o);
        vv = *reinterpret_cast<const device half4*>(a.vb + o);
      }
      *reinterpret_cast<threadgroup half4*>(Ks + r * LV + c) = kv;
      *reinterpret_cast<threadgroup half4*>(Vs + r * LV + c) = vv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 >= a.k_mine) continue;  // causal: past this simdgroup's rows (still loaded for the others)
    simdgroup_float8x8 Sf[RB][NKB];
    _Pragma("clang loop unroll(full)")
    for (uint rb = 0; rb < RB; ++rb)
      _Pragma("clang loop unroll(full)")
      for (uint kb = 0; kb < NKB; ++kb) Sf[rb][kb] = simdgroup_float8x8(0.0f);
    _Pragma("clang loop unroll(full)")
    for (uint c = 0; c < NC; ++c) {
      _Pragma("clang loop unroll(full)")
      for (uint kb = 0; kb < NKB; ++kb) {
        simdgroup_half8x8 Kf;
        simdgroup_load(Kf, Ks + kb * 8 * LV + c * 8, LV, ulong2(0, 0), true);
        _Pragma("clang loop unroll(full)")
        for (uint rb = 0; rb < RB; ++rb) simdgroup_multiply_accumulate(Sf[rb][kb], Qf[rb][c], Kf, Sf[rb][kb]);
      }
    }
    _Pragma("clang loop unroll(full)")
    for (uint rb = 0; rb < RB; ++rb) {
      const uint r0 = a.r0 + rb * 8;
      const long qpos = a.qpos_base + long(r0 + fm);
      const bool edge = k0 + LKO_BK > a.k_end || (a.causal && long(k0 + LKO_BK) > a.qpos_base + long(r0));
      float rmax = -INFINITY;
      _Pragma("clang loop unroll(full)")
      for (uint kb = 0; kb < NKB; ++kb) {
        thread auto& se = Sf[rb][kb].thread_elements();
        if (edge) {
          const uint j = k0 + kb * 8 + fn;
          if (j >= a.k_end || (a.causal && long(j) > qpos)) se[0] = -INFINITY;
          if (j + 1 >= a.k_end || (a.causal && long(j + 1) > qpos)) se[1] = -INFINITY;
        }
        rmax = max(rmax, max(se[0], se[1]));
      }
      rmax = max(rmax, simd_shuffle_xor(rmax, 1));
      rmax = max(rmax, simd_shuffle_xor(rmax, 8));
      const float mn = max(m[rb], rmax);
      const bool none = mn == -INFINITY;
      const float corr = none ? 1.0f : LKO_FLASH_EXP2(m[rb] - mn);
      float ls = 0.0f;
      _Pragma("clang loop unroll(full)")
      for (uint kb = 0; kb < NKB; ++kb) {
        thread auto& se = Sf[rb][kb].thread_elements();
        se[0] = none ? 0.0f : LKO_FLASH_EXP2(se[0] - mn);
        se[1] = none ? 0.0f : LKO_FLASH_EXP2(se[1] - mn);
        ls += se[0] + se[1];
      }
      l[rb] = l[rb] * corr + ls;
      m[rb] = mn;
      _Pragma("clang loop unroll(full)")
      for (uint c = 0; c < NC; ++c) {
        thread auto& oe = Of[rb][c].thread_elements();
        oe[0] *= corr;
        oe[1] *= corr;
      }
    }
    _Pragma("clang loop unroll(full)")
    for (uint kb = 0; kb < NKB; ++kb) {
      _Pragma("clang loop unroll(full)")
      for (uint c = 0; c < NC; ++c) {
        simdgroup_half8x8 Vf;
        simdgroup_load(Vf, Vs + kb * 8 * LV + c * 8, LV);
        _Pragma("clang loop unroll(full)")
        for (uint rb = 0; rb < RB; ++rb) simdgroup_multiply_accumulate(Of[rb][c], Sf[rb][kb], Vf, Of[rb][c]);
      }
    }
  }
  _Pragma("clang loop unroll(full)")
  for (uint rb = 0; rb < RB; ++rb) {
    float lt = l[rb];
    lt += simd_shuffle_xor(lt, 1);
    lt += simd_shuffle_xor(lt, 8);
    const uint i = a.r0 + rb * 8 + fm;
    if (PART) {  // the key-split partial: unnormalized, combined by lk_f16o_attn_combine (empty ranges: m = -inf)
      if (i < a.r_end) {
        device float* pp = a.part + size_t(i) * a.part_ld;
        if (fn == 0) {
          pp[0] = m[rb];
          pp[1] = lt;
        }
        _Pragma("clang loop unroll(full)")
        for (uint c = 0; c < NC; ++c) {
          thread auto& oe = Of[rb][c].thread_elements();
          *reinterpret_cast<device float2*>(pp + 4 + c * 8 + fn) = float2(oe[0], oe[1]);
        }
      }
      continue;
    }
    if (i < a.r_end) {
      _Pragma("clang loop unroll(full)")
      for (uint c = 0; c < NC; ++c) {
        thread auto& oe = Of[rb][c].thread_elements();
        *reinterpret_cast<device half2*>(a.out + size_t(i) * a.ldo + c * 8 + fn) = half2(oe[0] / lt, oe[1] / lt);
      }
    }
  }
}

// Head-dim split (MLX's WN = 2): two simdgroups per 8-row query block, each holding half of Q and O (HD / 2 columns),
// so a simdgroup keeps half the registers of lko_flash (GPU counters 2026-11-09: lko_flash at HD = 128 ran at 12 %
// compute occupancy). Per 32-key tile both halves compute their partial S = Q_h K_h^T, exchange it through
// threadgroup memory (Sx: [blocks][2][8 x 32] floats) and add the peer's; then the same online softmax in both, and
// O_h += P V_h for their half. a.r0 = the block's first row; half = which head-dim half.
template <uint HD>
METAL_FUNC void lko_flash_split(thread const LkoFlashArgs& a, threadgroup half* Ks, threadgroup half* Vs,
                                threadgroup float* Sx, uint blk, uint half_, uint tid, uint nthreads, uint lane) {
  constexpr uint NC = HD / 16, LV = HD + 8, NKB = LKO_BK / 8, SXS = 8 * LKO_BK;  // NC: 8x8 column blocks per half
  const uint qid = lane / 4;
  const uint fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
  const uint i = a.r0 + fm;
  const bool row_ok = i < a.r_end;
  const long qpos = a.qpos_base + long(i);
  const float qs = a.scale * M_LOG2E_F;
  const uint c0 = half_ * (HD / 2);  // this simdgroup's head-dim columns c0 .. c0 + HD / 2
  simdgroup_float8x8 Qf[NC], Of[NC];
  _Pragma("clang loop unroll(full)")
  for (uint c = 0; c < NC; ++c) {
    float2 v = 0.0f;
    if (row_ok) v = float2(*reinterpret_cast<const device half2*>(a.q + size_t(i) * a.ldq + c0 + c * 8 + fn)) * qs;
    thread auto& qe = Qf[c].thread_elements();
    qe[0] = v.x;
    qe[1] = v.y;
    Of[c] = simdgroup_float8x8(0.0f);
  }
  float m = -INFINITY, l = 0.0f;
  threadgroup float* mine = Sx + (blk * 2 + half_) * SXS;
  threadgroup float* peer = Sx + (blk * 2 + (1 - half_)) * SXS;
  for (uint k0 = a.k_beg; k0 < a.k_end; k0 += LKO_BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < LKO_BK * HD / 4; e += nthreads) {
      const uint r = e / (HD / 4), c = (e % (HD / 4)) * 4, j = k0 + r;
      half4 kv = 0.0h, vv = 0.0h;
      if (j < a.k_end) {
        const int o = int(j) * int(a.ldk) + int(c);  // signed 32-bit offset: hardware addressing (WWDC16 606)
        kv = *reinterpret_cast<const device half4*>(a.kb + o);
        vv = *reinterpret_cast<const device half4*>(a.vb + o);
      }
      *reinterpret_cast<threadgroup half4*>(Ks + r * LV + c) = kv;
      *reinterpret_cast<threadgroup half4*>(Vs + r * LV + c) = vv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool active = k0 < a.k_mine;  // uniform for both halves of a block (same rows)
    simdgroup_float8x8 Sf[NKB];
    if (active) {
      _Pragma("clang loop unroll(full)")
      for (uint kb = 0; kb < NKB; ++kb) Sf[kb] = simdgroup_float8x8(0.0f);
      _Pragma("clang loop unroll(full)")
      for (uint c = 0; c < NC; ++c) {
        _Pragma("clang loop unroll(full)")
        for (uint kb = 0; kb < NKB; ++kb) {
          simdgroup_half8x8 Kf;
          simdgroup_load(Kf, Ks + kb * 8 * LV + c0 + c * 8, LV, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(Sf[kb], Qf[c], Kf, Sf[kb]);
        }
      }
      _Pragma("clang loop unroll(full)")
      for (uint kb = 0; kb < NKB; ++kb) simdgroup_store(Sf[kb], mine + kb * 8, LKO_BK);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active) continue;
    _Pragma("clang loop unroll(full)")
    for (uint kb = 0; kb < NKB; ++kb) {
      simdgroup_float8x8 Pf;
      simdgroup_load(Pf, peer + kb * 8, LKO_BK);
      thread auto& se = Sf[kb].thread_elements();
      thread auto& pe = Pf.thread_elements();
      se[0] += pe[0];
      se[1] += pe[1];
    }
    const bool edge = k0 + LKO_BK > a.k_end || (a.causal && long(k0 + LKO_BK) > a.qpos_base + long(a.r0));
    float rmax = -INFINITY;
    _Pragma("clang loop unroll(full)")
    for (uint kb = 0; kb < NKB; ++kb) {
      thread auto& se = Sf[kb].thread_elements();
      if (edge) {
        const uint j = k0 + kb * 8 + fn;
        if (j >= a.k_end || (a.causal && long(j) > qpos)) se[0] = -INFINITY;
        if (j + 1 >= a.k_end || (a.causal && long(j + 1) > qpos)) se[1] = -INFINITY;
      }
      rmax = max(rmax, max(se[0], se[1]));
    }
    rmax = max(rmax, simd_shuffle_xor(rmax, 1));
    rmax = max(rmax, simd_shuffle_xor(rmax, 8));
    const float mn = max(m, rmax);
    const bool none = mn == -INFINITY;
    const float corr = none ? 1.0f : LKO_FLASH_EXP2(m - mn);
    float ls = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint kb = 0; kb < NKB; ++kb) {
      thread auto& se = Sf[kb].thread_elements();
      se[0] = none ? 0.0f : LKO_FLASH_EXP2(se[0] - mn);
      se[1] = none ? 0.0f : LKO_FLASH_EXP2(se[1] - mn);
      ls += se[0] + se[1];
    }
    l = l * corr + ls;
    m = mn;
    _Pragma("clang loop unroll(full)")
    for (uint c = 0; c < NC; ++c) {
      thread auto& oe = Of[c].thread_elements();
      oe[0] *= corr;
      oe[1] *= corr;
    }
    _Pragma("clang loop unroll(full)")
    for (uint kb = 0; kb < NKB; ++kb) {
      _Pragma("clang loop unroll(full)")
      for (uint c = 0; c < NC; ++c) {
        simdgroup_half8x8 Vf;
        simdgroup_load(Vf, Vs + kb * 8 * LV + c0 + c * 8, LV);
        simdgroup_multiply_accumulate(Of[c], Sf[kb], Vf, Of[c]);
      }
    }
  }
  l += simd_shuffle_xor(l, 1);
  l += simd_shuffle_xor(l, 8);
  if (row_ok) {
    _Pragma("clang loop unroll(full)")
    for (uint c = 0; c < NC; ++c) {
      thread auto& oe = Of[c].thread_elements();
      *reinterpret_cast<device half2*>(a.out + size_t(i) * a.ldo + c0 + c * 8 + fn) = half2(oe[0] / l, oe[1] / l);
    }
  }
}

struct LkF16oWindowParams {
  uint s, heads, window, qblocks;  // qblocks: query blocks (of 8 * nsg rows) per window
  float scale;
};

// Encoder self-attention over packed qkv [s, 3 * heads * HD] (q | k | v), non-causal within windows. Grid
// (windows * qblocks, heads), nsg simdgroups per threadgroup (the host picks nsg so a 104-row window is one block).
template <uint HD>
[[kernel]] void lk_f16o_attn_window(const device half* qkv [[buffer(0)]], device half* out [[buffer(1)]],
                                    constant LkF16oWindowParams& p [[buffer(2)]],
                                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint nsg [[simdgroups_per_threadgroup]]) {
  threadgroup half Ks[LKO_BK * (HD + 8)];
  threadgroup half Vs[LKO_BK * (HD + 8)];
  const uint w = tg.x / p.qblocks, qb = tg.x % p.qblocks, h = tg.y;
  const uint w0 = w * p.window, w1 = min(p.s, w0 + p.window), q0 = w0 + qb * 8 * nsg;
  if (q0 >= w1 || h >= p.heads) return;  // uniform over the threadgroup
  const uint d = p.heads * HD;
  LkoFlashArgs a;
  a.q = qkv + h * HD;
  a.kb = qkv + d + h * HD;
  a.vb = qkv + 2 * d + h * HD;
  a.out = out + h * HD;
  a.ldq = 3 * d;
  a.ldk = 3 * d;
  a.ldo = d;
  a.r0 = q0 + sg * 8;
  a.r_end = min(w1, q0 + 8 * nsg);
  a.k_beg = w0;
  a.k_end = w1;
  a.k_mine = w1;
  a.qpos_base = 0;
  a.causal = false;
  a.scale = p.scale;
  lko_flash<HD>(a, Ks, Vs, tid, 32 * nsg, lane);
}

template [[host_name("lk_f16o_attn_window_hd64")]] [[kernel]] decltype(lk_f16o_attn_window<64>) lk_f16o_attn_window<64>;
template [[host_name("lk_f16o_attn_window_hd128")]] [[kernel]] decltype(lk_f16o_attn_window<128>) lk_f16o_attn_window<128>;

struct LkF16oGqaParams {
  uint t, q_heads, kv_heads, cap;
  float scale;
};

// Causal GQA over the caches (T > 1): query row i (position pos + i) of q-head h attends to cache rows 0 .. pos + i of
// kv-head h / (q_heads / kv_heads). q, out [t, q_heads * HD]; kc, vc [cap, kv_heads * HD]. Grid (query blocks of
// 8 * nsg rows, longest first; q_heads).
template <uint HD, uint RB>
[[kernel]] void lk_f16o_attn_gqa(const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                                 const device half* vc [[buffer(2)]], const device long* pos [[buffer(3)]],
                                 device half* out [[buffer(4)]], constant LkF16oGqaParams& p [[buffer(5)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
  threadgroup half Ks[LKO_BK * (HD + 8)];
  threadgroup half Vs[LKO_BK * (HD + 8)];
  const long pos0 = pos[0];
  const uint h = tg.y;
  if (h >= p.q_heads || pos0 < 0 || pos0 + long(p.t) > long(p.cap)) return;
  const uint bq = 8 * RB * nsg, nqb = (p.t + bq - 1) / bq, q0 = (nqb - 1 - tg.x) * bq;
  const uint dq = p.q_heads * HD, dkv = p.kv_heads * HD, kvo = h / (p.q_heads / p.kv_heads) * HD;
  const uint p0 = uint(pos0);
  LkoFlashArgs a;
  a.q = q + h * HD;
  a.kb = kc + kvo;
  a.vb = vc + kvo;
  a.out = out + h * HD;
  a.ldq = dq;
  a.ldk = dkv;
  a.ldo = dq;
  a.r0 = q0 + sg * 8 * RB;
  a.r_end = p.t;
  a.k_beg = 0;
  a.k_end = p0 + min(p.t, q0 + bq);
  a.k_mine = p0 + min(p.t, a.r0 + 8 * RB);
  a.qpos_base = pos0;
  a.causal = true;
  a.scale = p.scale;
  lko_flash<HD, RB>(a, Ks, Vs, tid, 32 * nsg, lane);
}

template [[host_name("lk_f16o_attn_gqa_hd64")]] [[kernel]] decltype(lk_f16o_attn_gqa<64, 1>) lk_f16o_attn_gqa<64, 1>;
template [[host_name("lk_f16o_attn_gqa_hd128")]] [[kernel]] decltype(lk_f16o_attn_gqa<128, 1>) lk_f16o_attn_gqa<128, 1>;

struct LkF16oGqaSplitParams {
  uint t, q_heads, kv_heads, cap, splits, chunk;  // chunk: keys per split (a multiple of LKO_BK)
  float scale;
};

// lk_f16o_attn_gqa_ksplit: lk_f16o_attn_gqa with a key split (f16.attn_split_flash_max_t, 2026-11-29): small T on a long cache has too few
// threadgroups (query blocks x heads) to read the cache at bandwidth. Grid (query blocks of 8 * nsg rows, q_heads,
// splits): split s takes keys [s * chunk, (s + 1) * chunk) of the block's causal range and writes each row's partial to
// part[row][h][s] (HD + 4 floats); lk_f16o_attn_combine (grid q_heads x T) merges them.
template <uint HD>
[[kernel]] void lk_f16o_attn_gqa_ksplit(const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                                       const device half* vc [[buffer(2)]], const device long* pos [[buffer(3)]],
                                       device float* part [[buffer(4)]], constant LkF16oGqaSplitParams& p [[buffer(5)]],
                                       uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint nsg [[simdgroups_per_threadgroup]]) {
  threadgroup half Ks[LKO_BK * (HD + 8)];
  threadgroup half Vs[LKO_BK * (HD + 8)];
  const long pos0 = pos[0];
  const uint h = tg.y, sp = tg.z;
  if (h >= p.q_heads || sp >= p.splits || pos0 < 0 || pos0 + long(p.t) > long(p.cap)) return;
  const uint bq = 8 * nsg, nqb = (p.t + bq - 1) / bq, q0 = (nqb - 1 - tg.x) * bq;
  const uint dq = p.q_heads * HD, dkv = p.kv_heads * HD, kvo = h / (p.q_heads / p.kv_heads) * HD;
  const uint p0 = uint(pos0);
  const uint blk_end = p0 + min(p.t, q0 + bq);
  LkoFlashArgs a;
  a.q = q + h * HD;
  a.kb = kc + kvo;
  a.vb = vc + kvo;
  a.out = nullptr;
  a.ldq = dq;
  a.ldk = dkv;
  a.ldo = dq;
  a.r0 = q0 + sg * 8;
  a.r_end = p.t;
  a.k_beg = min(blk_end, sp * p.chunk);
  a.k_end = min(blk_end, a.k_beg + p.chunk);
  a.k_mine = min(a.k_end, p0 + min(p.t, a.r0 + 8));
  a.qpos_base = pos0;
  a.causal = true;
  a.scale = p.scale;
  a.part = part + (size_t(h) * p.splits + sp) * (HD + 4);
  a.part_ld = p.q_heads * p.splits * (HD + 4);
  lko_flash<HD, 1, true>(a, Ks, Vs, tid, 32 * nsg, lane);
}

template [[host_name("lk_f16o_attn_gqa_split_kv_hd64")]] [[kernel]] decltype(lk_f16o_attn_gqa_ksplit<64>) lk_f16o_attn_gqa_ksplit<64>;
template [[host_name("lk_f16o_attn_gqa_split_kv_hd128")]] [[kernel]] decltype(lk_f16o_attn_gqa_ksplit<128>) lk_f16o_attn_gqa_ksplit<128>;

// ---- lko_flash2: MLX steel_attention's register / ALU savings on top of lko_flash (2026-11-11,
// docs/impl-notes/mlx-attention-vs-lokinfer.md; f16.attn_flash2) --------------------------------------------------
// Same math and layout as lko_flash (RB = 1, k_beg = 0: the causal GQA prefill), plus:
// - BK: 8, 16 or 32 keys per tile (16: S is 2 fragments);
// - QTG: Q staged once in threadgroup memory as half and reloaded one 8x8 fragment per head-dim step (frees the 32
//   floats of register Q); S is scaled into the exp2 domain after the MMA (Q stays exact in half);
// - FENCE: simdgroup_barrier(mem_none) around each fragment load (keeps the unrolled loops from hoisting every load,
//   i.e. bounds the live fragments; MLX does this at head dim 128);
// - always: per-thread loader offsets computed once and bumped per tile, bounds checks only on the tail tile, m starts
//   at -FLT_MAX (no per-element selects: every stored row sees key 0 in the first tile), fast::exp2.
template <uint HD, uint BK, uint QTG, uint FENCE>
METAL_FUNC void lko_flash2(thread const LkoFlashArgs& a, threadgroup half* Ks, threadgroup half* Vs,
                           threadgroup half* Qs, uint sg, uint tid, uint nthreads, uint lane) {
  constexpr uint NC = HD / 8, LV = HD + 8, NKB = BK / 8, CPR = HD / 4;  // CPR: half4 per row
  const uint qid = lane / 4;
  const uint fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
  const float qs = a.scale * M_LOG2E_F;
  simdgroup_float8x8 Qf[NC], Of[NC];  // QTG: Qf unused (eliminated)
  // Q: QTG -> rows a.r0 - 8 sg .. of the threadgroup into Qs (unscaled half); else scaled float registers
  if (QTG) {
    const uint tr0 = a.r0 - 8 * sg;
    for (uint e = tid; e < 8 * (nthreads / 32) * CPR; e += nthreads) {
      const uint r = e / CPR, c = (e % CPR) * 4, i = tr0 + r;
      half4 v = 0.0h;
      if (i < a.r_end) v = *reinterpret_cast<const device half4*>(a.q + size_t(i) * a.ldq + c);
      *reinterpret_cast<threadgroup half4*>(Qs + r * LV + c) = v;
    }
  } else {
    const uint i = a.r0 + fm;
    _Pragma("clang loop unroll(full)")
    for (uint c = 0; c < NC; ++c) {
      float2 v = 0.0f;
      if (i < a.r_end) v = float2(*reinterpret_cast<const device half2*>(a.q + size_t(i) * a.ldq + c * 8 + fn)) * qs;
      thread auto& qe = Qf[c].thread_elements();
      qe[0] = v.x;
      qe[1] = v.y;
    }
  }
  _Pragma("clang loop unroll(full)")
  for (uint c = 0; c < NC; ++c) Of[c] = simdgroup_float8x8(0.0f);
  float m = -FLT_MAX, l = 0.0f;
  // loader: thread -> (row lr, column lc) once; rows step by nthreads / CPR; device offsets in 32 bits
  const uint lr = tid / CPR, lc = (tid % CPR) * 4, rstep = nthreads / CPR;
  const device half* kp = a.kb + lc;
  const device half* vp = a.vb + lc;
  const threadgroup half* qsg = Qs + 8 * sg * LV;
  for (uint k0 = 0; k0 < a.k_end; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint base = (k0 + lr) * a.ldk;
    if (k0 + BK <= a.k_end) {
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < BK; r += rstep) {  // rstep divides BK (128 threads: 4 rows per pass)
        const uint o = base + r * a.ldk;
        *reinterpret_cast<threadgroup half4*>(Ks + (lr + r) * LV + lc) = *reinterpret_cast<const device half4*>(kp + o);
        *reinterpret_cast<threadgroup half4*>(Vs + (lr + r) * LV + lc) = *reinterpret_cast<const device half4*>(vp + o);
      }
    } else {
      for (uint r = 0; r < BK; r += rstep) {
        half4 kv = 0.0h, vv = 0.0h;
        if (k0 + lr + r < a.k_end) {
          const uint o = base + r * a.ldk;
          kv = *reinterpret_cast<const device half4*>(kp + o);
          vv = *reinterpret_cast<const device half4*>(vp + o);
        }
        *reinterpret_cast<threadgroup half4*>(Ks + (lr + r) * LV + lc) = kv;
        *reinterpret_cast<threadgroup half4*>(Vs + (lr + r) * LV + lc) = vv;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 >= a.k_mine) continue;
    simdgroup_float8x8 Sf[NKB];
    _Pragma("clang loop unroll(full)")
    for (uint kb = 0; kb < NKB; ++kb) Sf[kb] = simdgroup_float8x8(0.0f);
    _Pragma("clang loop unroll(full)")
    for (uint c = 0; c < NC; ++c) {
      if (QTG) {
        simdgroup_half8x8 Qh;
        if (FENCE) simdgroup_barrier(mem_flags::mem_none);
        simdgroup_load(Qh, qsg + c * 8, LV);
        _Pragma("clang loop unroll(full)")
        for (uint kb = 0; kb < NKB; ++kb) {
          simdgroup_half8x8 Kf;
          simdgroup_load(Kf, Ks + kb * 8 * LV + c * 8, LV, ulong2(0, 0), true);
          if (FENCE) simdgroup_barrier(mem_flags::mem_none);
          simdgroup_multiply_accumulate(Sf[kb], Qh, Kf, Sf[kb]);
        }
      } else {
        _Pragma("clang loop unroll(full)")
        for (uint kb = 0; kb < NKB; ++kb) {
          simdgroup_half8x8 Kf;
          if (FENCE) simdgroup_barrier(mem_flags::mem_none);
          simdgroup_load(Kf, Ks + kb * 8 * LV + c * 8, LV, ulong2(0, 0), true);
          if (FENCE) simdgroup_barrier(mem_flags::mem_none);
          simdgroup_multiply_accumulate(Sf[kb], Qf[c], Kf, Sf[kb]);
        }
      }
    }
    const long qpos = a.qpos_base + long(a.r0 + fm);
    const bool edge = k0 + BK > a.k_end || (a.causal && long(k0 + BK) > a.qpos_base + long(a.r0));
    float rmax = -FLT_MAX;
    _Pragma("clang loop unroll(full)")
    for (uint kb = 0; kb < NKB; ++kb) {
      thread auto& se = Sf[kb].thread_elements();
      if (QTG) {
        se[0] *= qs;
        se[1] *= qs;
      }
      if (edge) {
        const uint j = k0 + kb * 8 + fn;
        if (j >= a.k_end || (a.causal && long(j) > qpos)) se[0] = -INFINITY;
        if (j + 1 >= a.k_end || (a.causal && long(j + 1) > qpos)) se[1] = -INFINITY;
      }
      rmax = max(rmax, max(se[0], se[1]));
    }
    rmax = max(rmax, simd_shuffle_xor(rmax, 1));
    rmax = max(rmax, simd_shuffle_xor(rmax, 8));
    const float mn = max(m, rmax);
    const float corr = fast::exp2(m - mn);
    float ls = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint kb = 0; kb < NKB; ++kb) {
      thread auto& se = Sf[kb].thread_elements();
      se[0] = fast::exp2(se[0] - mn);
      se[1] = fast::exp2(se[1] - mn);
      ls += se[0] + se[1];
    }
    l = l * corr + ls;
    m = mn;
    _Pragma("clang loop unroll(full)")
    for (uint c = 0; c < NC; ++c) {
      thread auto& oe = Of[c].thread_elements();
      oe[0] *= corr;
      oe[1] *= corr;
    }
    _Pragma("clang loop unroll(full)")
    for (uint kb = 0; kb < NKB; ++kb) {
      _Pragma("clang loop unroll(full)")
      for (uint c = 0; c < NC; ++c) {
        simdgroup_half8x8 Vf;
        if (FENCE) simdgroup_barrier(mem_flags::mem_none);
        simdgroup_load(Vf, Vs + kb * 8 * LV + c * 8, LV);
        if (FENCE) simdgroup_barrier(mem_flags::mem_none);
        simdgroup_multiply_accumulate(Of[c], Sf[kb], Vf, Of[c]);
      }
    }
  }
  float lt = l;
  lt += simd_shuffle_xor(lt, 1);
  lt += simd_shuffle_xor(lt, 8);
  const uint i = a.r0 + fm;
  if (i < a.r_end) {
    _Pragma("clang loop unroll(full)")
    for (uint c = 0; c < NC; ++c) {
      thread auto& oe = Of[c].thread_elements();
      *reinterpret_cast<device half2*>(a.out + size_t(i) * a.ldo + c * 8 + fn) = half2(oe[0] / lt, oe[1] / lt);
    }
  }
}

// lk_f16o_attn_gqa on lko_flash2; 4 simdgroups (32 query rows) per threadgroup, as dispatched.
template <uint HD, uint BK, uint QTG, uint FENCE>
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_f16o_attn_gqa2(
    const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]], const device half* vc [[buffer(2)]],
    const device long* pos [[buffer(3)]], device half* out [[buffer(4)]], constant LkF16oGqaParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]) {
  threadgroup half Ks[BK * (HD + 8)];
  threadgroup half Vs[BK * (HD + 8)];
  threadgroup half Qs[QTG ? 32 * (HD + 8) : 1];
  const long pos0 = pos[0];
  const uint h = tg.y;
  if (h >= p.q_heads || pos0 < 0 || pos0 + long(p.t) > long(p.cap)) return;
  const uint bq = 8 * nsg, nqb = (p.t + bq - 1) / bq, q0 = (nqb - 1 - tg.x) * bq;
  const uint dq = p.q_heads * HD, dkv = p.kv_heads * HD, kvo = h / (p.q_heads / p.kv_heads) * HD;
  const uint p0 = uint(pos0);
  LkoFlashArgs a;
  a.q = q + h * HD;
  a.kb = kc + kvo;
  a.vb = vc + kvo;
  a.out = out + h * HD;
  a.ldq = dq;
  a.ldk = dkv;
  a.ldo = dq;
  a.r0 = q0 + sg * 8;
  a.r_end = p.t;
  a.k_beg = 0;
  a.k_end = p0 + min(p.t, q0 + bq);
  a.k_mine = p0 + min(p.t, a.r0 + 8);
  a.qpos_base = pos0;
  a.causal = true;
  a.scale = p.scale;
  lko_flash2<HD, BK, QTG, FENCE>(a, Ks, Vs, Qs, sg, tid, 32 * nsg, lane);
}

#define LKO_GQA2(HD, BK, Q, F)                                                                                       \
  template [[host_name("lk_f16o_attn_gqa2_hd" #HD "_bk" #BK "_q" #Q "_f" #F)]] [[kernel]]                          \
  decltype(lk_f16o_attn_gqa2<HD, BK, Q, F>) lk_f16o_attn_gqa2<HD, BK, Q, F>;
LKO_GQA2(128, 8, 0, 0)
LKO_GQA2(128, 8, 0, 1)
LKO_GQA2(128, 8, 1, 1)
LKO_GQA2(128, 16, 0, 0)
LKO_GQA2(128, 16, 0, 1)
LKO_GQA2(128, 16, 1, 0)
LKO_GQA2(128, 16, 1, 1)
LKO_GQA2(128, 32, 0, 0)
LKO_GQA2(128, 32, 0, 1)
LKO_GQA2(128, 32, 1, 0)
LKO_GQA2(128, 32, 1, 1)
LKO_GQA2(64, 32, 0, 0)
LKO_GQA2(64, 32, 1, 1)
#undef LKO_GQA2

// The same with the two q heads of a kv head in one threadgroup (2026-11-10, audit P14 #3): simdgroups [0, nsg / 2)
// take q head 2 * tg.y, the others 2 * tg.y + 1; every K / V tile is staged into threadgroup memory once for both.
// Needs q_heads / kv_heads even. Grid (query blocks of 8 * nsg / 2 rows, q_heads / 2).
template <uint HD>
[[kernel]] void lk_f16o_attn_gqa_pair(const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                                      const device half* vc [[buffer(2)]], const device long* pos [[buffer(3)]],
                                      device half* out [[buffer(4)]], constant LkF16oGqaParams& p [[buffer(5)]],
                                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
  threadgroup half Ks[LKO_BK * (HD + 8)];
  threadgroup half Vs[LKO_BK * (HD + 8)];
  const long pos0 = pos[0];
  const uint half_sg = nsg / 2, h = 2 * tg.y + (sg >= half_sg ? 1 : 0), sgi = sg % half_sg;
  if (2 * tg.y >= p.q_heads || pos0 < 0 || pos0 + long(p.t) > long(p.cap)) return;
  const uint bq = 8 * half_sg, nqb = (p.t + bq - 1) / bq, q0 = (nqb - 1 - tg.x) * bq;
  const uint dq = p.q_heads * HD, dkv = p.kv_heads * HD, kvo = h / (p.q_heads / p.kv_heads) * HD;
  const uint p0 = uint(pos0);
  LkoFlashArgs a;
  a.q = q + h * HD;
  a.kb = kc + kvo;
  a.vb = vc + kvo;
  a.out = out + h * HD;
  a.ldq = dq;
  a.ldk = dkv;
  a.ldo = dq;
  a.r0 = q0 + sgi * 8;
  a.r_end = p.t;
  a.k_beg = 0;
  a.k_end = p0 + min(p.t, q0 + bq);
  a.k_mine = p0 + min(p.t, a.r0 + 8);
  a.qpos_base = pos0;
  a.causal = true;
  a.scale = p.scale;
  lko_flash<HD, 1>(a, Ks, Vs, tid, 32 * nsg, lane);
}
template [[host_name("lk_f16o_attn_gqa_pair_hd64")]] [[kernel]] decltype(lk_f16o_attn_gqa_pair<64>) lk_f16o_attn_gqa_pair<64>;
template [[host_name("lk_f16o_attn_gqa_pair_hd128")]] [[kernel]] decltype(lk_f16o_attn_gqa_pair<128>) lk_f16o_attn_gqa_pair<128>;
// Prefill with the head-dim split: 8 simdgroups = 4 query blocks of 8 rows x 2 head-dim halves (32 rows per
// threadgroup, same grid as lk_f16o_attn_gqa).
template <uint HD>
[[kernel]] void lk_f16o_attn_gqa_split(const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                                       const device half* vc [[buffer(2)]], const device long* pos [[buffer(3)]],
                                       device half* out [[buffer(4)]], constant LkF16oGqaParams& p [[buffer(5)]],
                                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half Ks[LKO_BK * (HD + 8)];
  threadgroup half Vs[LKO_BK * (HD + 8)];
  threadgroup float Sx[4 * 2 * 8 * LKO_BK];
  const long pos0 = pos[0];
  const uint h = tg.y;
  if (h >= p.q_heads || pos0 < 0 || pos0 + long(p.t) > long(p.cap)) return;
  constexpr uint bq = 32;
  const uint nqb = (p.t + bq - 1) / bq, q0 = (nqb - 1 - tg.x) * bq;
  const uint dq = p.q_heads * HD, dkv = p.kv_heads * HD, kvo = h / (p.q_heads / p.kv_heads) * HD;
  const uint p0 = uint(pos0), blk = sg / 2, half_ = sg % 2;
  LkoFlashArgs a;
  a.q = q + h * HD;
  a.kb = kc + kvo;
  a.vb = vc + kvo;
  a.out = out + h * HD;
  a.ldq = dq;
  a.ldk = dkv;
  a.ldo = dq;
  a.r0 = q0 + blk * 8;
  a.r_end = p.t;
  a.k_beg = 0;
  a.k_end = p0 + min(p.t, q0 + bq);
  a.k_mine = p0 + min(p.t, a.r0 + 8);
  a.qpos_base = pos0;
  a.causal = true;
  a.scale = p.scale;
  lko_flash_split<HD>(a, Ks, Vs, Sx, blk, half_, tid, 256, lane);
}
template [[host_name("lk_f16o_attn_gqa_split_hd128")]] [[kernel]] decltype(lk_f16o_attn_gqa_split<128>) lk_f16o_attn_gqa_split<128>;

// RB = 2 (16 query rows per simdgroup) measured 2026-11-09, M2 Max: T = 2048 pos 0 5.8 vs 3.8 ms, pos 13570 74.5 vs
// 46.6 (twice the float Q / O fragments: register spills); not instantiated.

// ---- decode attention (T = 1): keys split over threadgroups --------------------------------------------------------

struct LkF16oDecodeParams {
  uint q_heads, kv_heads, cap, splits, chunk;  // split s takes keys [s * chunk, min(n, (s + 1) * chunk))
  float scale;
};

// Merges a q head's splits: out = sum_s 2^(m_s - M) acc_s / sum_s 2^(m_s - M) l_s (empty splits have m = -inf).
template <uint HD>
METAL_FUNC void lko_attn_combine_head(const device float* part, device half* out, constant LkF16oDecodeParams& p,
                                      uint h, uint lane) {
  constexpr uint PER = HD / 32, PS = HD + 4;
  const device float* ph = part + size_t(h) * p.splits * PS;
  float M = -INFINITY;
  for (uint s = 0; s < p.splits; ++s) M = max(M, ph[s * PS]);
  float L = 0.0f, o[PER];
  for (uint e = 0; e < PER; ++e) o[e] = 0.0f;
  for (uint s = 0; s < p.splits; ++s) {
    const float ms = ph[s * PS];
    if (ms == -INFINITY) continue;
    const float w = exp2(ms - M);
    L += w * ph[s * PS + 1];
    for (uint e = 0; e < PER; ++e) o[e] = fma(w, ph[s * PS + 4 + lane * PER + e], o[e]);
  }
  for (uint e = 0; e < PER; ++e) out[h * HD + lane * PER + e] = half(o[e] / L);
}

// One query (position pos) against cache rows 0 .. pos. Grid (q_heads / G, splits): the threadgroup takes G q heads of
// one kv head (they share every K / V row read) and one key range; lanes hold HD / 32 contiguous dims of a row, the
// dot products are simd_sums; simdgroup sg takes keys j_beg + sg + nsg * u, four at a time, with its own online
// softmax (exp2 domain), merged across the simdgroups through threadgroup memory. Writes the split's partial
// (max m, sum l, unnormalized acc [HD]) to part[hq][split] (HD + 4 floats); lk_f16o_attn_combine merges them.
template <uint HD, uint G, uint UN = 4>  // UN: keys per simdgroup step (loads issued first; B11: 8 / 16 for more in flight)
[[kernel]] void lk_f16o_attn_decode(const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                                    const device half* vc [[buffer(2)]], const device long* pos [[buffer(3)]],
                                    device float* part [[buffer(4)]], constant LkF16oDecodeParams& p [[buffer(5)]],
                                    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint nsg [[simdgroups_per_threadgroup]]) {
  constexpr uint PER = HD / 32, PS = HD + 4;
  threadgroup float tm[8][G];  // nsg <= 8
  threadgroup float tl[8][G];
  threadgroup float tacc[8][G][HD];
  // grid z = query row r (the small-T rows path, f16.attn_small_t_rows): row r is a decode at pos + r (causal), its
  // partials at part[r][hq][split]; z = 0 is the plain decode
  const uint row = tg.z;
  const long pos0 = pos[0] + long(row);
  const uint hq0 = tg.x * G, s = tg.y;
  if (hq0 >= p.q_heads || s >= p.splits || pos0 < 0 || pos0 >= long(p.cap)) return;
  q += size_t(row) * p.q_heads * HD;
  part += size_t(row) * p.q_heads * p.splits * (HD + 4);
  const uint n = uint(pos0) + 1, chunk = p.chunk ? p.chunk : (n + p.splits - 1) / p.splits;  // 0: from pos (I4.54)
  const uint j_beg = min(n, s * chunk), j_end = min(n, j_beg + chunk);
  const uint dkv = p.kv_heads * HD, kvo = hq0 / (p.q_heads / p.kv_heads) * HD + lane * PER;
  const float qs = p.scale * M_LOG2E_F;
  float qv[G][PER], acc[G][PER], m[G], l[G];
  for (uint g = 0; g < G; ++g) {
    for (uint e = 0; e < PER; ++e) {
      qv[g][e] = float(q[(hq0 + g) * HD + lane * PER + e]) * qs;
      acc[g][e] = 0.0f;
    }
    m[g] = -INFINITY;
    l[g] = 0.0f;
  }
  for (uint j0 = j_beg + sg; j0 < j_end; j0 += UN * nsg) {
    half kr[UN][PER], vr[UN][PER];
    float sc[UN][G];
    _Pragma("clang loop unroll(full)")
    for (uint u = 0; u < UN; ++u) {
      const uint j = j0 + u * nsg;
      const bool ok = j < j_end;
      const device half* kp = kc + size_t(ok ? j : j_beg) * dkv + kvo;
      const device half* vp = vc + size_t(ok ? j : j_beg) * dkv + kvo;
      if (PER == 4) {
        const half4 k4 = *reinterpret_cast<const device half4*>(kp);
        const half4 v4 = *reinterpret_cast<const device half4*>(vp);
        for (uint e = 0; e < 4; ++e) kr[u][e] = k4[e], vr[u][e] = v4[e];
      } else {
        const half2 k2 = *reinterpret_cast<const device half2*>(kp);
        const half2 v2 = *reinterpret_cast<const device half2*>(vp);
        for (uint e = 0; e < 2; ++e) kr[u][e] = k2[e], vr[u][e] = v2[e];
      }
    }
    _Pragma("clang loop unroll(full)")
    for (uint u = 0; u < UN; ++u) {
      const bool ok = j0 + u * nsg < j_end;
      for (uint g = 0; g < G; ++g) {
        float d = 0.0f;
        for (uint e = 0; e < PER; ++e) d = fma(qv[g][e], float(kr[u][e]), d);
        d = simd_sum(d);
        sc[u][g] = ok ? d : -INFINITY;
      }
    }
    for (uint g = 0; g < G; ++g) {
      float mx = m[g];
      for (uint u = 0; u < UN; ++u) mx = max(mx, sc[u][g]);  // finite: key j0 is always valid
      const float corr = exp2(m[g] - mx);
      l[g] *= corr;
      for (uint e = 0; e < PER; ++e) acc[g][e] *= corr;
      for (uint u = 0; u < UN; ++u) {
        const float w = exp2(sc[u][g] - mx);
        l[g] += w;
        for (uint e = 0; e < PER; ++e) acc[g][e] = fma(w, float(vr[u][e]), acc[g][e]);
      }
      m[g] = mx;
    }
  }
  for (uint g = 0; g < G; ++g) {
    if (lane == 0) {
      tm[sg][g] = m[g];
      tl[sg][g] = l[g];
    }
    for (uint e = 0; e < PER; ++e) tacc[sg][g][lane * PER + e] = acc[g][e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < G) {
    const uint g = sg;  // simdgroup g merges q head hq0 + g
    float M = -INFINITY;
    for (uint k = 0; k < nsg; ++k) M = max(M, tm[k][g]);
    float L = 0.0f, o[PER];
    for (uint e = 0; e < PER; ++e) o[e] = 0.0f;
    if (M != -INFINITY) {
      for (uint k = 0; k < nsg; ++k) {
        const float mk = tm[k][g];
        if (mk == -INFINITY) continue;
        const float w = exp2(mk - M);
        L += w * tl[k][g];
        for (uint e = 0; e < PER; ++e) o[e] = fma(w, tacc[k][g][lane * PER + e], o[e]);
      }
    }
    device float* pp = part + (size_t(hq0 + g) * p.splits + s) * PS;
    if (lane == 0) {
      pp[0] = M;
      pp[1] = L;
    }
    for (uint e = 0; e < PER; ++e) pp[4 + lane * PER + e] = o[e];
  }
}

template [[host_name("lk_f16o_attn_decode_hd64_g1")]] [[kernel]] decltype(lk_f16o_attn_decode<64, 1>) lk_f16o_attn_decode<64, 1>;
template [[host_name("lk_f16o_attn_decode_hd64_g2")]] [[kernel]] decltype(lk_f16o_attn_decode<64, 2>) lk_f16o_attn_decode<64, 2>;
template [[host_name("lk_f16o_attn_decode_hd128_g1")]] [[kernel]] decltype(lk_f16o_attn_decode<128, 1>) lk_f16o_attn_decode<128, 1>;
template [[host_name("lk_f16o_attn_decode_hd128_g2")]] [[kernel]] decltype(lk_f16o_attn_decode<128, 2>) lk_f16o_attn_decode<128, 2>;
// the whole GQA group per threadgroup (f16.attn_decode_full_gqa, B11 2026-11-17: Llama 3.2 3B has 3 q heads per kv head,
// which ran G = 1 and read every K / V row 3 times; 4-head groups (Llama 1B / 8B) ran G = 2)
template [[host_name("lk_f16o_attn_decode_hd64_g3")]] [[kernel]] decltype(lk_f16o_attn_decode<64, 3>) lk_f16o_attn_decode<64, 3>;
template [[host_name("lk_f16o_attn_decode_hd64_g4")]] [[kernel]] decltype(lk_f16o_attn_decode<64, 4>) lk_f16o_attn_decode<64, 4>;
template [[host_name("lk_f16o_attn_decode_hd128_g3")]] [[kernel]] decltype(lk_f16o_attn_decode<128, 3>) lk_f16o_attn_decode<128, 3>;
template [[host_name("lk_f16o_attn_decode_hd128_g4")]] [[kernel]] decltype(lk_f16o_attn_decode<128, 4>) lk_f16o_attn_decode<128, 4>;
#define LKO_ATTN_DECODE_UN(HD, G, UN)                                                                               \
  template [[host_name("lk_f16o_attn_decode_hd" #HD "_g" #G "_u" #UN)]] [[kernel]]                                  \
  decltype(lk_f16o_attn_decode<HD, G, UN>) lk_f16o_attn_decode<HD, G, UN>;
LKO_ATTN_DECODE_UN(128, 1, 8) LKO_ATTN_DECODE_UN(128, 2, 8) LKO_ATTN_DECODE_UN(128, 3, 8) LKO_ATTN_DECODE_UN(128, 4, 8)
LKO_ATTN_DECODE_UN(128, 1, 16) LKO_ATTN_DECODE_UN(128, 2, 16) LKO_ATTN_DECODE_UN(128, 3, 16) LKO_ATTN_DECODE_UN(128, 4, 16)
LKO_ATTN_DECODE_UN(64, 1, 8) LKO_ATTN_DECODE_UN(64, 2, 8) LKO_ATTN_DECODE_UN(64, 3, 8) LKO_ATTN_DECODE_UN(64, 4, 8)
LKO_ATTN_DECODE_UN(64, 1, 16) LKO_ATTN_DECODE_UN(64, 2, 16) LKO_ATTN_DECODE_UN(64, 3, 16) LKO_ATTN_DECODE_UN(64, 4, 16)

// Decode attention, 4 keys per simdgroup step (I4.48, f16.attn_decode_ne4; llama.cpp's flash_attn_ext_vec NE = 4 idea):
// lane = 8 * kg + il: key group kg (0..3) takes key j0 + kg, lane il holds 16 contiguous dims (32 B of K and of V), the
// q.k dot is reduced over the group's 8 lanes (3 shuffle levels instead of 5, for 4 keys at once). Each key group
// keeps its own online softmax (exp2 domain); the 4 groups are merged inside the simdgroup (2 shuffle rounds), then
// across simdgroups exactly as lk_f16o_attn_decode (same partials / combine). HD = 128 only. Control flow around the
// shuffles is uniform (out-of-range keys are clamped and masked).
template <uint G>
[[kernel]] void lk_f16o_attn_decode_ne4(const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                                        const device half* vc [[buffer(2)]], const device long* pos [[buffer(3)]],
                                        device float* part [[buffer(4)]], constant LkF16oDecodeParams& p [[buffer(5)]],
                                        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint nsg [[simdgroups_per_threadgroup]]) {
  constexpr uint HD = 128, NE = 4, DPL = 16, PER = HD / 32, PS = HD + 4;
  threadgroup float tm[8][G];
  threadgroup float tl[8][G];
  threadgroup float tacc[8][G][HD];
  const long pos0 = pos[0];
  const uint hq0 = tg.x * G, s = tg.y;
  if (hq0 >= p.q_heads || s >= p.splits || pos0 < 0 || pos0 >= long(p.cap)) return;
  const uint n = uint(pos0) + 1, chunk = p.chunk ? p.chunk : (n + p.splits - 1) / p.splits;  // 0: from pos (I4.54)
  const uint j_beg = min(n, s * chunk), j_end = min(n, j_beg + chunk);
  const uint kg = lane / 8, il = lane % 8;
  const uint dkv = p.kv_heads * HD, kvo = hq0 / (p.q_heads / p.kv_heads) * HD + il * DPL;
  const float qs = p.scale * M_LOG2E_F;
  float qv[G][DPL], acc[G][DPL], m[G], l[G];
  for (uint g = 0; g < G; ++g) {
    for (uint e = 0; e < DPL; ++e) {
      qv[g][e] = float(q[(hq0 + g) * HD + il * DPL + e]) * qs;
      acc[g][e] = 0.0f;
    }
    m[g] = -INFINITY;
    l[g] = 0.0f;
  }
  for (uint j0 = j_beg + sg * NE; j0 < j_end; j0 += NE * nsg) {
    const uint j = j0 + kg;
    const bool ok = j < j_end;
    const device half4* kp = reinterpret_cast<const device half4*>(kc + size_t(ok ? j : j_beg) * dkv + kvo);
    const device half4* vp = reinterpret_cast<const device half4*>(vc + size_t(ok ? j : j_beg) * dkv + kvo);
    float4 kr[4], vr[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 4; ++i) kr[i] = float4(kp[i]), vr[i] = float4(vp[i]);
    _Pragma("clang loop unroll(full)")
    for (uint g = 0; g < G; ++g) {
      float d = 0.0f;
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 4; ++i)
        d += dot(float4(qv[g][4 * i], qv[g][4 * i + 1], qv[g][4 * i + 2], qv[g][4 * i + 3]), kr[i]);
      d += simd_shuffle_xor(d, 1u);
      d += simd_shuffle_xor(d, 2u);
      d += simd_shuffle_xor(d, 4u);
      if (ok) {
        const float mx = max(m[g], d);
        const float corr = exp2(m[g] - mx), w = exp2(d - mx);
        l[g] = l[g] * corr + w;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 4; ++i)
          for (uint e = 0; e < 4; ++e) acc[g][4 * i + e] = fma(w, vr[i][e], acc[g][4 * i + e] * corr);
        m[g] = mx;
      }
    }
  }
  // merge the 4 key groups (lanes il, il + 8, il + 16, il + 24 hold the same dims)
  for (uint g = 0; g < G; ++g) {
    for (uint off = 8; off <= 16; off *= 2) {
      const float mo = simd_shuffle_xor(m[g], ushort(off)), lo = simd_shuffle_xor(l[g], ushort(off));
      const float M = max(m[g], mo);
      const float a = M == -INFINITY ? 0.0f : exp2(m[g] - M), b = M == -INFINITY ? 0.0f : exp2(mo - M);
      for (uint e = 0; e < DPL; ++e) {
        const float ao = simd_shuffle_xor(acc[g][e], ushort(off));
        acc[g][e] = acc[g][e] * a + ao * b;
      }
      l[g] = l[g] * a + lo * b;
      m[g] = M;
    }
    if (lane == 0) {
      tm[sg][g] = m[g];
      tl[sg][g] = l[g];
    }
    if (kg == 0)
      for (uint e = 0; e < DPL; ++e) tacc[sg][g][il * DPL + e] = acc[g][e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < G) {
    const uint g = sg;
    float M = -INFINITY;
    for (uint k = 0; k < nsg; ++k) M = max(M, tm[k][g]);
    float L = 0.0f, o[PER];
    for (uint e = 0; e < PER; ++e) o[e] = 0.0f;
    if (M != -INFINITY) {
      for (uint k = 0; k < nsg; ++k) {
        const float mk = tm[k][g];
        if (mk == -INFINITY) continue;
        const float w = exp2(mk - M);
        L += w * tl[k][g];
        for (uint e = 0; e < PER; ++e) o[e] = fma(w, tacc[k][g][lane * PER + e], o[e]);
      }
    }
    device float* pp = part + (size_t(hq0 + g) * p.splits + s) * PS;
    if (lane == 0) {
      pp[0] = M;
      pp[1] = L;
    }
    for (uint e = 0; e < PER; ++e) pp[4 + lane * PER + e] = o[e];
  }
}

// Decode attention with QK-norm + RoPE + the KV write folded in (I4.48, f16.attn_fuse_qkr; attention_qkv_opt at
// T = 1): the same split / partials / combine as lk_f16o_attn_decode<128, G>, plus a prologue per threadgroup (kv head,
// split): the 64 RoPE cos / sin of the position into threadgroup memory, simdgroup g < G normalizes + rotates q head
// hq0 + g into threadgroup memory (lk_f16o_qknorm_rope_kv's exact roundings), and the threadgroup whose split holds
// the new position writes its kv head's k (normalized, rotated) and v to the caches before reading them. Other
// splits never read that row. Saves the separate qknorm_rope_kv dispatch per layer.
struct LkF16oDecodeQkrParams {
  uint q_heads, kv_heads, cap, splits, chunk;
  float scale;
  float eps, two_pi_hi, two_pi_lo;
  float inv_freq[64];
  uint direct;  // 1 (with splits == 1): write out = half(o / L) here (the combine's arithmetic for one split), no combine
};

// The transpose-reduce key loop (f16.attn_decode_tr, 2026-12-07; see lk_f16o_attn_decode_tr): 8 contiguous keys per
// simdgroup step, partial dots folded by recursive-halving shuffles (no simd_sum per key and head), one exp2 per lane.
// In: qv (pre-scaled by scale * log2 e), acc = 0, m = -inf. Out: m, l (the full sum over this simdgroup's keys, on
// every lane), acc (unnormalized, the lane's PER dims) -- what the plain loop leaves for the cross-simdgroup merge.
template <uint HD, uint G>
METAL_FUNC void lko_decode_tr_loop(const device half* kc, const device half* vc, uint n, uint j_beg, uint j_end,
                                   uint dkv, uint kvo, uint lane, uint sg, uint nsg, thread float (&qv)[G][HD / 32],
                                   thread float (&acc)[G][HD / 32], thread float (&m)[G], thread float (&l)[G]) {
  constexpr uint PER = HD / 32, NK = 8;
  const bool b16 = (lane & 16u) != 0, b8 = (lane & 8u) != 0, b4 = (lane & 4u) != 0;
  const uint myu = (b16 ? 4u : 0u) + (b8 ? 2u : 0u) + (b4 ? 1u : 0u);
  float lp[G];
  for (uint g = 0; g < G; ++g) lp[g] = 0.0f;
  for (uint j0 = j_beg + sg * NK; j0 < j_end; j0 += NK * nsg) {
    half kr[NK][PER], vr[NK][PER];
    _Pragma("clang loop unroll(full)")
    for (uint u = 0; u < NK; ++u) {
      const uint off = min(j0 + u, n - 1) * dkv + kvo;  // rows past the split's end: clamped (masked below)
      if (PER == 4) {
        const half4 k4 = *reinterpret_cast<const device half4*>(kc + off);
        const half4 v4 = *reinterpret_cast<const device half4*>(vc + off);
        for (uint e = 0; e < 4; ++e) kr[u][e] = k4[e], vr[u][e] = v4[e];
      } else {
        const half2 k2 = *reinterpret_cast<const device half2*>(kc + off);
        const half2 v2 = *reinterpret_cast<const device half2*>(vc + off);
        for (uint e = 0; e < 2; ++e) kr[u][e] = k2[e], vr[u][e] = v2[e];
      }
    }
    const bool valid = j0 + myu < j_end;
    _Pragma("clang loop unroll(full)")
    for (uint g = 0; g < G; ++g) {
      float d[NK];
      _Pragma("clang loop unroll(full)")
      for (uint u = 0; u < NK; ++u) {
        float t = 0.0f;
        for (uint e = 0; e < PER; ++e) t = fma(qv[g][e], float(kr[u][e]), t);
        d[u] = t;
      }
      float d4[4], d2[2];
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 4; ++i) {
        const float snd = b16 ? d[i] : d[i + 4], kp = b16 ? d[i + 4] : d[i];
        d4[i] = kp + simd_shuffle_xor(snd, ushort(16));
      }
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 2; ++i) {
        const float snd = b8 ? d4[i] : d4[i + 2], kp = b8 ? d4[i + 2] : d4[i];
        d2[i] = kp + simd_shuffle_xor(snd, ushort(8));
      }
      const float snd = b4 ? d2[0] : d2[1], kp = b4 ? d2[1] : d2[0];
      float sc = kp + simd_shuffle_xor(snd, ushort(4));
      sc += simd_shuffle_xor(sc, ushort(2));
      sc += simd_shuffle_xor(sc, ushort(1));
      sc = valid ? sc : -INFINITY;
      float bm = max(sc, simd_shuffle_xor(sc, ushort(4)));
      bm = max(bm, simd_shuffle_xor(bm, ushort(8)));
      bm = max(bm, simd_shuffle_xor(bm, ushort(16)));  // finite: key j0 is always valid
      const float mx = max(m[g], bm);
      const float corr = exp2(m[g] - mx);
      const float w = exp2(sc - mx);
      lp[g] = fma(lp[g], corr, w);
      for (uint e = 0; e < PER; ++e) acc[g][e] *= corr;
      _Pragma("clang loop unroll(full)")
      for (uint u = 0; u < NK; ++u) {
        const float pu = simd_shuffle(w, ushort(((u >> 2) & 1u) * 16u + ((u >> 1) & 1u) * 8u + (u & 1u) * 4u));
        for (uint e = 0; e < PER; ++e) acc[g][e] = fma(pu, float(vr[u][e]), acc[g][e]);
      }
      m[g] = mx;
    }
  }
  for (uint g = 0; g < G; ++g) {  // each key's weight sits on 4 lanes (bits 1, 0): sum over bits 4, 3, 2 only
    float t = lp[g] + simd_shuffle_xor(lp[g], ushort(4));
    t += simd_shuffle_xor(t, ushort(8));
    l[g] = t + simd_shuffle_xor(t, ushort(16));
  }
}

// NORM = false (Llama 3, attention_rope_kv_opt; the 4-bit port C12): no QK-norm, the RoPE angles from the f32 inv_freq
// table in buffer 8 (lk_f16o_rope_kv's arithmetic: bit-identical to rope_kv_opt + attention_gqa_opt).
template <uint G, bool NORM = true, uint HD = 128, bool TR = false>
[[kernel]] void lk_f16o_attn_decode_qkr(const device half* qkv [[buffer(0)]], const device half* qg [[buffer(1)]],
                                        const device half* kg [[buffer(2)]], const device long* pos [[buffer(3)]],
                                        device half* kc [[buffer(4)]], device half* vc [[buffer(5)]],
                                        device float* part [[buffer(6)]], constant LkF16oDecodeQkrParams& p [[buffer(7)]],
                                        const device float* invf [[buffer(8)]], device half* dout [[buffer(9)]],
                                        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint nsg [[simdgroups_per_threadgroup]]) {
  static_assert(HD == 128 || (HD == 64 && !NORM), "the QK-norm variant is head dim 128 only");
  constexpr uint PER = HD / 32, UN = 4, PS = HD + 4, H2 = HD / 2;
  threadgroup float tm[8][G];
  threadgroup float tl[8][G];
  threadgroup float tacc[8][G][HD];
  threadgroup float cs[64], sn[64];
  threadgroup half tq[G][HD];
  const long pos0 = pos[0];
  const uint hq0 = tg.x * G, s = tg.y;
  if (hq0 >= p.q_heads || s >= p.splits || pos0 < 0 || pos0 >= long(p.cap)) return;
  const uint n = uint(pos0) + 1, chunk = p.chunk ? p.chunk : (n + p.splits - 1) / p.splits;  // 0: from pos (I4.54)
  const uint j_beg = min(n, s * chunk), j_end = min(n, j_beg + chunk);
  const uint kvh = hq0 / (p.q_heads / p.kv_heads), dkv = p.kv_heads * HD, kvo = kvh * HD + lane * PER;
  const uint row_w = (p.q_heads + 2 * p.kv_heads) * HD;
  // ---- prologue: RoPE table, q heads, and (in the split holding pos) the new k / v row
  const uint tid = sg * 32 + lane;
  if (tid < H2) {
    const float angle = float(pos0) * (NORM ? p.inv_freq[tid] : invf[tid]);
    const float k = rint(angle * 0.15915494309189535f);
    float rr = fma(-k, p.two_pi_hi, angle);
    rr = fma(-k, p.two_pi_lo, rr);
    cs[tid] = cos(rr);
    sn[tid] = sin(rr);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool owns_pos = uint(pos0) >= j_beg && uint(pos0) < j_end;
  if (HD == 64 && (sg < G || (sg == G && owns_pos))) {
    // head dim 64 (Llama 3.2 1B): lane l holds dims l and l + 32, lk_f16o_rope_kv<64>'s exact arithmetic
    const uint j = lane;
    const bool is_q = sg < G;
    const device half* src = qkv + (is_q ? (hq0 + sg) * HD : (p.q_heads + kvh) * HD);
    const float x0 = float(src[j]), x1 = float(src[j + H2]), c = cs[j], s1 = sn[j];
    const half o0 = half(x0 * c - x1 * s1), o1 = half(x1 * c + x0 * s1);
    if (is_q) {
      tq[sg][j] = o0, tq[sg][j + H2] = o1;
    } else {
      device half* kd = kc + size_t(pos0) * dkv + kvh * HD;
      kd[j] = o0, kd[j + H2] = o1;
      const device half* vs = qkv + (p.q_heads + p.kv_heads + kvh) * HD;
      device half* vd = vc + size_t(pos0) * dkv + kvh * HD;
      vd[j] = vs[j], vd[j + H2] = vs[j + H2];
    }
  } else if (HD == 128 && (sg < G || (sg == G && owns_pos))) {
    const uint j = 2 * lane;
    const float2 c = float2(cs[j], cs[j + 1]), sv = float2(sn[j], sn[j + 1]);
    const bool is_q = sg < G;
    const device half* src = qkv + (is_q ? (hq0 + sg) * HD : (p.q_heads + kvh) * HD);
    const float2 x0 = float2(*reinterpret_cast<const device half2*>(src + j));
    const float2 x1 = float2(*reinterpret_cast<const device half2*>(src + j + 64));
    float2 y0 = x0, y1 = x1;
    if (NORM) {
      const device half* g = is_q ? qg : kg;
      const float ss = simd_sum(x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y);
      const float r = rsqrt(ss / 128.0f + p.eps);
      const float2 g0 = float2(*reinterpret_cast<const device half2*>(g + j));
      const float2 g1 = float2(*reinterpret_cast<const device half2*>(g + j + 64));
      y0 = float2(half2(g0 * float2(half2(x0 * r))));
      y1 = float2(half2(g1 * float2(half2(x1 * r))));
    }
    const half2 o0 = half2(y0 * c - y1 * sv), o1 = half2(y1 * c + y0 * sv);
    if (is_q) {
      tq[sg][j] = o0.x, tq[sg][j + 1] = o0.y, tq[sg][j + 64] = o1.x, tq[sg][j + 65] = o1.y;
    } else {
      device half* kd = kc + size_t(pos0) * dkv + kvh * HD;
      *reinterpret_cast<device half2*>(kd + j) = o0;
      *reinterpret_cast<device half2*>(kd + j + 64) = o1;
      const device half* vs = qkv + (p.q_heads + p.kv_heads + kvh) * HD;
      device half* vd = vc + size_t(pos0) * dkv + kvh * HD;
      *reinterpret_cast<device half2*>(vd + j) = *reinterpret_cast<const device half2*>(vs + j);
      *reinterpret_cast<device half2*>(vd + j + 64) = *reinterpret_cast<const device half2*>(vs + j + 64);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  (void)row_w;
  // ---- the decode attention body (lk_f16o_attn_decode<128, G>), q from threadgroup memory
  const float qs = p.scale * M_LOG2E_F;
  float qv[G][PER], acc[G][PER], m[G], l[G];
  for (uint g = 0; g < G; ++g) {
    for (uint e = 0; e < PER; ++e) {
      qv[g][e] = float(tq[g][lane * PER + e]) * qs;
      acc[g][e] = 0.0f;
    }
    m[g] = -INFINITY;
    l[g] = 0.0f;
  }
  if (TR) lko_decode_tr_loop<HD, G>(kc, vc, n, j_beg, j_end, dkv, kvo, lane, sg, nsg, qv, acc, m, l);
  else for (uint j0 = j_beg + sg; j0 < j_end; j0 += UN * nsg) {
    float kr[UN][PER], vr[UN][PER], sc[UN][G];
    _Pragma("clang loop unroll(full)")
    for (uint u = 0; u < UN; ++u) {
      const uint j = j0 + u * nsg;
      const bool ok = j < j_end;
      const device half* kp = kc + size_t(ok ? j : j_beg) * dkv + kvo;
      const device half* vp = vc + size_t(ok ? j : j_beg) * dkv + kvo;
      if (PER == 4) {
        const float4 k4 = float4(*reinterpret_cast<const device half4*>(kp));
        const float4 v4 = float4(*reinterpret_cast<const device half4*>(vp));
        for (uint e = 0; e < 4; ++e) kr[u][e] = k4[e], vr[u][e] = v4[e];
      } else {
        const float2 k2 = float2(*reinterpret_cast<const device half2*>(kp));
        const float2 v2 = float2(*reinterpret_cast<const device half2*>(vp));
        for (uint e = 0; e < PER; ++e) kr[u][e] = k2[e], vr[u][e] = v2[e];
      }
    }
    _Pragma("clang loop unroll(full)")
    for (uint u = 0; u < UN; ++u) {
      const bool ok = j0 + u * nsg < j_end;
      for (uint g = 0; g < G; ++g) {
        float d = 0.0f;
        for (uint e = 0; e < PER; ++e) d = fma(qv[g][e], kr[u][e], d);
        d = simd_sum(d);
        sc[u][g] = ok ? d : -INFINITY;
      }
    }
    for (uint g = 0; g < G; ++g) {
      float mx = m[g];
      for (uint u = 0; u < UN; ++u) mx = max(mx, sc[u][g]);
      const float corr = exp2(m[g] - mx);
      l[g] *= corr;
      for (uint e = 0; e < PER; ++e) acc[g][e] *= corr;
      for (uint u = 0; u < UN; ++u) {
        const float w = exp2(sc[u][g] - mx);
        l[g] += w;
        for (uint e = 0; e < PER; ++e) acc[g][e] = fma(w, vr[u][e], acc[g][e]);
      }
      m[g] = mx;
    }
  }
  for (uint g = 0; g < G; ++g) {
    if (lane == 0) {
      tm[sg][g] = m[g];
      tl[sg][g] = l[g];
    }
    for (uint e = 0; e < PER; ++e) tacc[sg][g][lane * PER + e] = acc[g][e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < G) {
    const uint g = sg;
    float M = -INFINITY;
    for (uint k = 0; k < nsg; ++k) M = max(M, tm[k][g]);
    float L = 0.0f, o[PER];
    for (uint e = 0; e < PER; ++e) o[e] = 0.0f;
    if (M != -INFINITY) {
      for (uint k = 0; k < nsg; ++k) {
        const float mk = tm[k][g];
        if (mk == -INFINITY) continue;
        const float w = exp2(mk - M);
        L += w * tl[k][g];
        for (uint e = 0; e < PER; ++e) o[e] = fma(w, tacc[k][g][lane * PER + e], o[e]);
      }
    }
    if (p.direct) {  // one split: lko_attn_combine_head's result (w = exp2(0) = 1: L and o unchanged)
      for (uint e = 0; e < PER; ++e) dout[(hq0 + g) * HD + lane * PER + e] = half(o[e] / L);
      return;
    }
    device float* pp = part + (size_t(hq0 + g) * p.splits + s) * PS;
    if (lane == 0) {
      pp[0] = M;
      pp[1] = L;
    }
    for (uint e = 0; e < PER; ++e) pp[4 + lane * PER + e] = o[e];
  }
}
template [[host_name("lk_f16o_attn_decode_qkr_hd128_g1")]] [[kernel]] decltype(lk_f16o_attn_decode_qkr<1>) lk_f16o_attn_decode_qkr<1>;
template [[host_name("lk_f16o_attn_decode_qkr_hd128_g2")]] [[kernel]] decltype(lk_f16o_attn_decode_qkr<2>) lk_f16o_attn_decode_qkr<2>;
template [[host_name("lk_f16o_attn_decode_rkv_hd128_g1")]] [[kernel]] decltype(lk_f16o_attn_decode_qkr<1, false>) lk_f16o_attn_decode_qkr<1, false>;
template [[host_name("lk_f16o_attn_decode_rkv_hd128_g2")]] [[kernel]] decltype(lk_f16o_attn_decode_qkr<2, false>) lk_f16o_attn_decode_qkr<2, false>;
template [[host_name("lk_f16o_attn_decode_rkv_hd128_g3")]] [[kernel]] decltype(lk_f16o_attn_decode_qkr<3, false>) lk_f16o_attn_decode_qkr<3, false>;
template [[host_name("lk_f16o_attn_decode_rkv_hd128_g4")]] [[kernel]] decltype(lk_f16o_attn_decode_qkr<4, false>) lk_f16o_attn_decode_qkr<4, false>;
template [[host_name("lk_f16o_attn_decode_rkv_hd64_g1")]] [[kernel]] decltype(lk_f16o_attn_decode_qkr<1, false, 64>) lk_f16o_attn_decode_qkr<1, false, 64>;
template [[host_name("lk_f16o_attn_decode_rkv_hd64_g2")]] [[kernel]] decltype(lk_f16o_attn_decode_qkr<2, false, 64>) lk_f16o_attn_decode_qkr<2, false, 64>;
template [[host_name("lk_f16o_attn_decode_rkv_hd64_g3")]] [[kernel]] decltype(lk_f16o_attn_decode_qkr<3, false, 64>) lk_f16o_attn_decode_qkr<3, false, 64>;
template [[host_name("lk_f16o_attn_decode_rkv_hd64_g4")]] [[kernel]] decltype(lk_f16o_attn_decode_qkr<4, false, 64>) lk_f16o_attn_decode_qkr<4, false, 64>;
template [[host_name("lk_f16o_attn_decode_rkv_tr_hd128_g1")]] [[kernel]] decltype(lk_f16o_attn_decode_qkr<1, false, 128, true>) lk_f16o_attn_decode_qkr<1, false, 128, true>;
template [[host_name("lk_f16o_attn_decode_rkv_tr_hd128_g2")]] [[kernel]] decltype(lk_f16o_attn_decode_qkr<2, false, 128, true>) lk_f16o_attn_decode_qkr<2, false, 128, true>;
template [[host_name("lk_f16o_attn_decode_rkv_tr_hd128_g3")]] [[kernel]] decltype(lk_f16o_attn_decode_qkr<3, false, 128, true>) lk_f16o_attn_decode_qkr<3, false, 128, true>;
template [[host_name("lk_f16o_attn_decode_rkv_tr_hd128_g4")]] [[kernel]] decltype(lk_f16o_attn_decode_qkr<4, false, 128, true>) lk_f16o_attn_decode_qkr<4, false, 128, true>;
template [[host_name("lk_f16o_attn_decode_rkv_tr_hd64_g1")]] [[kernel]] decltype(lk_f16o_attn_decode_qkr<1, false, 64, true>) lk_f16o_attn_decode_qkr<1, false, 64, true>;
template [[host_name("lk_f16o_attn_decode_rkv_tr_hd64_g2")]] [[kernel]] decltype(lk_f16o_attn_decode_qkr<2, false, 64, true>) lk_f16o_attn_decode_qkr<2, false, 64, true>;
template [[host_name("lk_f16o_attn_decode_rkv_tr_hd64_g3")]] [[kernel]] decltype(lk_f16o_attn_decode_qkr<3, false, 64, true>) lk_f16o_attn_decode_qkr<3, false, 64, true>;
template [[host_name("lk_f16o_attn_decode_rkv_tr_hd64_g4")]] [[kernel]] decltype(lk_f16o_attn_decode_qkr<4, false, 64, true>) lk_f16o_attn_decode_qkr<4, false, 64, true>;

template [[host_name("lk_f16o_attn_decode_ne4_hd128_g1")]] [[kernel]] decltype(lk_f16o_attn_decode_ne4<1>) lk_f16o_attn_decode_ne4<1>;
template [[host_name("lk_f16o_attn_decode_ne4_hd128_g2")]] [[kernel]] decltype(lk_f16o_attn_decode_ne4<2>) lk_f16o_attn_decode_ne4<2>;

// Decode attention with a shuffle transpose-reduce instead of one simd_sum per key and head (f16.attn_decode_tr = 1;
// 2026-12-07, Mac 8B decode at C=16384 ALU-bound: GPU counters ALU limiter 79 %, buffer read 33 %; the key loop spent
// ~39 % of its cycles in simd_sum (SUM<F32> ~14.5 cycles per simdgroup vs ~2 for a shuffle, ~4 for exp2:
// github.com/philipturner/metal-benchmarks) and ran exp2 for every key on all 32 lanes). Same loads as
// lk_f16o_attn_decode (lane = PER dims of each key row: coalesced 32-lane rows), but 8 contiguous keys per simdgroup
// step: each lane's 8 partial dots are folded by recursive halving (xor 16 / 8 / 4, keeping the half chosen by the
// lane bit) and two plain xor steps (2, 1), 9 shuffles per 8 keys and head; lane l then holds the full score of key
// u(l) = 4 b16 + 2 b8 + b4 (4 lanes per key). Block max over xor 4 / 8 / 16, ONE exp2 per lane, the weights reach the
// P V loop by broadcast from lane_of(u). Per-lane l sums only the lane's own key; reduced over xor 4 / 8 / 16 once at
// the end. Partials / merge as lk_f16o_attn_decode (same combine). Exact float math in a different summation order.
template <uint HD, uint G>
[[kernel]] void lk_f16o_attn_decode_tr(const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                                       const device half* vc [[buffer(2)]], const device long* pos [[buffer(3)]],
                                       device float* part [[buffer(4)]], constant LkF16oDecodeParams& p [[buffer(5)]],
                                       uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint nsg [[simdgroups_per_threadgroup]]) {
  constexpr uint PER = HD / 32, PS = HD + 4;
  threadgroup float tm[8][G];
  threadgroup float tl[8][G];
  threadgroup float tacc[8][G][HD];
  const uint row = tg.z;
  const long pos0 = pos[0] + long(row);
  const uint hq0 = tg.x * G, s = tg.y;
  if (hq0 >= p.q_heads || s >= p.splits || pos0 < 0 || pos0 >= long(p.cap)) return;
  q += size_t(row) * p.q_heads * HD;
  part += size_t(row) * p.q_heads * p.splits * (HD + 4);
  const uint n = uint(pos0) + 1, chunk = p.chunk ? p.chunk : (n + p.splits - 1) / p.splits;
  const uint j_beg = min(n, s * chunk), j_end = min(n, j_beg + chunk);
  const uint dkv = p.kv_heads * HD, kvo = hq0 / (p.q_heads / p.kv_heads) * HD + lane * PER;
  const float qs = p.scale * M_LOG2E_F;
  float qv[G][PER], acc[G][PER], m[G], l[G];
  for (uint g = 0; g < G; ++g) {
    for (uint e = 0; e < PER; ++e) {
      qv[g][e] = float(q[(hq0 + g) * HD + lane * PER + e]) * qs;
      acc[g][e] = 0.0f;
    }
    m[g] = -INFINITY;
    l[g] = 0.0f;
  }
  lko_decode_tr_loop<HD, G>(kc, vc, n, j_beg, j_end, dkv, kvo, lane, sg, nsg, qv, acc, m, l);
  for (uint g = 0; g < G; ++g) {
    if (lane == 0) {
      tm[sg][g] = m[g];
      tl[sg][g] = l[g];
    }
    for (uint e = 0; e < PER; ++e) tacc[sg][g][lane * PER + e] = acc[g][e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < G) {
    const uint g = sg;
    float M = -INFINITY;
    for (uint k = 0; k < nsg; ++k) M = max(M, tm[k][g]);
    float L = 0.0f, o[PER];
    for (uint e = 0; e < PER; ++e) o[e] = 0.0f;
    if (M != -INFINITY) {
      for (uint k = 0; k < nsg; ++k) {
        const float mk = tm[k][g];
        if (mk == -INFINITY) continue;
        const float w = exp2(mk - M);
        L += w * tl[k][g];
        for (uint e = 0; e < PER; ++e) o[e] = fma(w, tacc[k][g][lane * PER + e], o[e]);
      }
    }
    device float* pp = part + (size_t(hq0 + g) * p.splits + s) * PS;
    if (lane == 0) {
      pp[0] = M;
      pp[1] = L;
    }
    for (uint e = 0; e < PER; ++e) pp[4 + lane * PER + e] = o[e];
  }
}
#define LKO_ATTN_DECODE_TR(HD, G)                                                                                   \
  template [[host_name("lk_f16o_attn_decode_tr_hd" #HD "_g" #G)]] [[kernel]]                                        \
  decltype(lk_f16o_attn_decode_tr<HD, G>) lk_f16o_attn_decode_tr<HD, G>;
LKO_ATTN_DECODE_TR(128, 1) LKO_ATTN_DECODE_TR(128, 2) LKO_ATTN_DECODE_TR(128, 3) LKO_ATTN_DECODE_TR(128, 4)
LKO_ATTN_DECODE_TR(64, 1) LKO_ATTN_DECODE_TR(64, 2) LKO_ATTN_DECODE_TR(64, 3) LKO_ATTN_DECODE_TR(64, 4)

// Merges the splits: one simdgroup per q head, out = sum_s 2^(m_s - M) acc_s / sum_s 2^(m_s - M) l_s (empty splits
// have m = -inf).
template <uint HD>
[[kernel]] void lk_f16o_attn_combine(const device float* part [[buffer(0)]], device half* out [[buffer(1)]],
                                     constant LkF16oDecodeParams& p [[buffer(2)]],
                                     uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, row = tg.y;  // row: the small-T rows path (grid y = T; 0 for decode)
  if (h >= p.q_heads) return;
  lko_attn_combine_head<HD>(part + size_t(row) * p.q_heads * p.splits * (HD + 4), out + size_t(row) * p.q_heads * HD, p,
                            h, lane);
}

template [[host_name("lk_f16o_attn_combine_hd64")]] [[kernel]] decltype(lk_f16o_attn_combine<64>) lk_f16o_attn_combine<64>;
template [[host_name("lk_f16o_attn_combine_hd128")]] [[kernel]] decltype(lk_f16o_attn_combine<128>) lk_f16o_attn_combine<128>;

// ---- audio_cnn ------------------------------------------------------------------------------------------------------

struct LkF16oConvParams {
  uint h_in, w_in, h_out, w_out, ci, co;
};

// First conv layer for a batch of chunks, straight from the features: x[t, f] = half(features[c, f, t]), Ci = 1,
// 3x3 stride 2 pad 1, + bias, GELU(erf), one rounding. w [co, 3, 3, 1], out [chunks, h_out, w_out, co]. Grid
// (co, w_out, chunks * h_out).
// conv1 with 8 output channels per thread (co % 8 == 0): the 9 inputs are read once for 8 channels, the 8 x 9 weights
// as one contiguous 144-byte run, the 8 results written as two half4 (2026-11-09: the one-channel-per-thread kernel
// took 3.8 ms of the 30 s encoder for 0.8 GFLOP and a 92 MB write). Grid (co / 8, w_out, chunks * h_out).
kernel void lk_f16o_conv1x8(const device float* feat [[buffer(0)]], const device half* w [[buffer(1)]],
                            const device half* bias [[buffer(2)]], device half* out [[buffer(3)]],
                            constant LkF16oConvParams& p [[buffer(4)]], uint3 gid [[thread_position_in_grid]]) {
  const uint c8 = gid.x * 8, ow = gid.y, ch = gid.z / p.h_out, oh = gid.z % p.h_out;
  if (c8 >= p.co || ow >= p.w_out) return;
  const device float* f = feat + size_t(ch) * p.w_in * p.h_in;  // [F = w_in, T = h_in]
  float xin[9];
  for (uint kt = 0; kt < 3; ++kt) {
    const int ih = int(oh * 2 + kt) - 1;
    for (uint kf = 0; kf < 3; ++kf) {
      const int iw = int(ow * 2 + kf) - 1;
      const bool ok = ih >= 0 && ih < int(p.h_in) && iw >= 0 && iw < int(p.w_in);
      xin[kt * 3 + kf] = ok ? float(half(f[size_t(iw) * p.h_in + uint(ih)])) : 0.0f;
    }
  }
  float acc[8];
  const device half* wc = w + size_t(c8) * 9;
  _Pragma("clang loop unroll(full)")
  for (uint c = 0; c < 8; ++c) {
    float a = float(bias[c8 + c]);
    _Pragma("clang loop unroll(full)")
    for (uint t = 0; t < 9; ++t) a += xin[t] * float(wc[c * 9 + t]);  // same tap order as lk_f16o_conv1
    acc[c] = lko_gelu(a);
  }
  device half* o = out + ((size_t(ch) * p.h_out + oh) * p.w_out + ow) * p.co + c8;
  *reinterpret_cast<device half4*>(o) = half4(acc[0], acc[1], acc[2], acc[3]);
  *reinterpret_cast<device half4*>(o + 4) = half4(acc[4], acc[5], acc[6], acc[7]);
}

kernel void lk_f16o_conv1(const device float* feat [[buffer(0)]], const device half* w [[buffer(1)]],
                          const device half* bias [[buffer(2)]], device half* out [[buffer(3)]],
                          constant LkF16oConvParams& p [[buffer(4)]], uint3 gid [[thread_position_in_grid]]) {
  const uint co = gid.x, ow = gid.y, ch = gid.z / p.h_out, oh = gid.z % p.h_out;
  if (co >= p.co || ow >= p.w_out) return;
  const device float* f = feat + size_t(ch) * p.w_in * p.h_in;  // [F = w_in, T = h_in]
  float acc = float(bias[co]);
  for (uint kt = 0; kt < 3; ++kt) {
    const int ih = int(oh * 2 + kt) - 1;
    if (ih < 0 || ih >= int(p.h_in)) continue;
    for (uint kf = 0; kf < 3; ++kf) {
      const int iw = int(ow * 2 + kf) - 1;
      if (iw < 0 || iw >= int(p.w_in)) continue;
      acc += float(half(f[size_t(iw) * p.h_in + uint(ih)])) * float(w[(co * 3 + kt) * 3 + kf]);
    }
  }
  out[((size_t(ch) * p.h_out + oh) * p.w_out + ow) * p.co + co] = half(lko_gelu(acc));
}

// im2col for a 3x3 stride-2 pad-1 conv over a batch of chunks: in [chunks, h_in, w_in, ci] -> A [chunks * h_out *
// w_out, 9 * ci], A[m, (kt * 3 + kf) * ci + c] = in[2 oh + kt - 1, 2 ow + kf - 1, c] (0 in the padding): the weight's
// own [co, 3, 3, ci] flattening, so the conv is A @ w^T. 4 channels per thread (ci % 4 == 0). Grid
// (9 * ci / 4, chunks * h_out * w_out).
// The same matrix, 16 contiguous bytes (8 channels of one tap) per thread: grid (ci / 8, rows * 9); the row / tap
// index math is paid per 16 B instead of per 8 B (2026-11-10 audit: ~195 GB/s for the 8-byte version). ci % 8 == 0.
kernel void lk_f16o_im2col3x3s2_v8(const device half* in [[buffer(0)]], device half* a [[buffer(1)]],
                                   constant LkF16oConvParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x * 8, mt = gid.y, k = 9 * p.ci;
  if (c >= p.ci) return;
  const uint m = mt / 9, tap = mt - m * 9;
  const uint npos = p.h_out * p.w_out;
  const uint ch = m / npos, r = m - ch * npos, oh = r / p.w_out, ow = r - oh * p.w_out;
  const int ih = int(2 * oh + tap / 3) - 1, iw = int(2 * ow + tap % 3) - 1;
  uint4 v = uint4(0);
  if (ih >= 0 && ih < int(p.h_in) && iw >= 0 && iw < int(p.w_in))
    v = *reinterpret_cast<const device uint4*>(in + ((size_t(ch) * p.h_in + uint(ih)) * p.w_in + uint(iw)) * p.ci + c);
  *reinterpret_cast<device uint4*>(a + size_t(m) * k + tap * p.ci + c) = v;
}

kernel void lk_f16o_im2col3x3s2(const device half* in [[buffer(0)]], device half* a [[buffer(1)]],
                                constant LkF16oConvParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint kk = gid.x * 4, m = gid.y, k = 9 * p.ci;
  const uint npos = p.h_out * p.w_out;
  if (kk >= k) return;
  const uint ch = m / npos, r = m % npos, oh = r / p.w_out, ow = r % p.w_out;
  const uint tap = kk / p.ci, c = kk % p.ci;
  const int ih = int(2 * oh + tap / 3) - 1, iw = int(2 * ow + tap % 3) - 1;
  half4 v = 0.0h;
  if (ih >= 0 && ih < int(p.h_in) && iw >= 0 && iw < int(p.w_in))
    v = *reinterpret_cast<const device half4*>(in + ((size_t(ch) * p.h_in + uint(ih)) * p.w_in + uint(iw)) * p.ci + c);
  *reinterpret_cast<device half4*>(a + size_t(m) * k + kk) = v;
}

// ---- few-row [N, K] GEMM (2 <= M <= 16 activation rows: small prefills, verify / speculative steps) --------------
// llama.cpp's kernel_mul_mv_mma (ggml-metal kernels/mul_mv_mma.metal, PR #29869, pinned b12125): 8x8 float simdgroup
// MMA with the weights loaded straight into registers (no threadgroup staging), each lane reading 16 contiguous halves
// (32 B) of one weight row per 64-wide K chunk; the NSG simdgroups of a threadgroup split K (chunks sg, sg + NSG, ...);
// one threadgroup reduction of the partial 8*NT x 8*RT tiles at the end. Lane l of an 8x8 fragment holds row fm(l),
// columns fn(l), fn(l) + 1; MMA step s at k index j covers chunk element 16*(j/2) + 8*(j%2) + s.
// out[M, N] (half) = x[M, K] @ w[N, K]^T (+ res[M, N]); SWIGLU: w = [gate ; up] [2N, K], out = silu(gate) * up.
// Needs K % 64 == 0 and 16-byte aligned x / w (the host checks); nsg * RT * (SWIGLU ? 2 : 1) * NT <= 64.
struct LkF16oFrParams {
  uint m, n, k, nsg, has_res;
};

inline short lko_fr_fm(ushort l) { return ((l / 4) & 4) + ((l / 2) % 4); }
inline short lko_fr_fn(ushort l) { return ((l / 4) & 2) * 2 + (l % 2) * 2; }

template <uint NT, uint RT, bool SWIGLU>
[[kernel]] void lk_f16o_gemm_fr(const device half* x [[buffer(0)]], const device half* w [[buffer(1)]],
                                device half* out [[buffer(2)]], const device half* res [[buffer(3)]],
                                constant LkF16oFrParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint NW = SWIGLU ? 2 * NT : NT;  // weight tiles: [gate tiles, up tiles]
  threadgroup float red[4096];
  const short fm = lko_fr_fm(lane), fn = lko_fr_fn(lane);
  const uint r0 = tg.x * (8 * NT), m0 = tg.y * (8 * RT), k = p.k, n = p.n;
  const device half* wp[NW];
  _Pragma("clang loop unroll(full)")
  for (uint t = 0; t < NT; ++t) {
    const uint row = min(r0 + 8 * t + fm, n - 1);  // clamped: duplicates past N are computed, never stored
    wp[t] = w + size_t(row) * k + 16 * (fn / 2);
    if (SWIGLU) wp[NT + t] = w + size_t(n + row) * k + 16 * (fn / 2);
  }
  const device half* xp[RT][2];
  _Pragma("clang loop unroll(full)")
  for (uint rt = 0; rt < RT; ++rt) {
    _Pragma("clang loop unroll(full)")
    for (uint e = 0; e < 2; ++e) {
      const uint row = min(m0 + 8 * rt + fn + e, p.m - 1);
      xp[rt][e] = x + size_t(row) * k + 16 * (fm / 2) + 8 * (fm % 2);
    }
  }
  simdgroup_float8x8 mc[RT][NW];
  _Pragma("clang loop unroll(full)")
  for (uint rt = 0; rt < RT; ++rt) {
    _Pragma("clang loop unroll(full)")
    for (uint t = 0; t < NW; ++t) mc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
  }
  const uint nch = k / 64;
  for (uint g = sg; g < nch; g += p.nsg) {
    simdgroup_float8x8 mb[RT][8];
    _Pragma("clang loop unroll(full)")
    for (uint rt = 0; rt < RT; ++rt) {
      const half4 a0 = *(const device half4*)(xp[rt][0] + 64 * g), a1 = *(const device half4*)(xp[rt][0] + 64 * g + 4);
      const half4 b0 = *(const device half4*)(xp[rt][1] + 64 * g), b1 = *(const device half4*)(xp[rt][1] + 64 * g + 4);
      _Pragma("clang loop unroll(full)")
      for (uint s = 0; s < 4; ++s) {
        mb[rt][s].thread_elements()[0] = float(a0[s]);
        mb[rt][s].thread_elements()[1] = float(b0[s]);
        mb[rt][s + 4].thread_elements()[0] = float(a1[s]);
        mb[rt][s + 4].thread_elements()[1] = float(b1[s]);
      }
    }
    _Pragma("clang loop unroll(full)")
    for (uint t = 0; t < NW; ++t) {
      const device half4* wr = (const device half4*)(wp[t] + 64 * g);
      const half4 w0 = wr[0], w1 = wr[1], w2 = wr[2], w3 = wr[3];
      _Pragma("clang loop unroll(full)")
      for (uint s = 0; s < 8; ++s) {
        simdgroup_float8x8 ma;
        ma.thread_elements()[0] = float(s < 4 ? w0[s % 4] : w1[s % 4]);
        ma.thread_elements()[1] = float(s < 4 ? w2[s % 4] : w3[s % 4]);
        _Pragma("clang loop unroll(full)")
        for (uint rt = 0; rt < RT; ++rt) simdgroup_multiply_accumulate(mc[rt][t], ma, mb[rt][s], mc[rt][t]);
      }
    }
  }
  _Pragma("clang loop unroll(full)")
  for (uint rt = 0; rt < RT; ++rt) {
    _Pragma("clang loop unroll(full)")
    for (uint t = 0; t < NW; ++t) {
      red[((sg * RT + rt) * NW + t) * 64 + 2 * lane + 0] = mc[rt][t].thread_elements()[0];
      red[((sg * RT + rt) * NW + t) * 64 + 2 * lane + 1] = mc[rt][t].thread_elements()[1];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = sg * 32 + lane; idx < RT * NT * 64; idx += p.nsg * 32) {
    const uint rt = idx / (NT * 64), t = (idx / 64) % NT, q = idx % 64;
    float a = 0.0f, b = 0.0f;
    for (uint s = 0; s < p.nsg; ++s) {
      a += red[((s * RT + rt) * NW + t) * 64 + q];
      if (SWIGLU) b += red[((s * RT + rt) * NW + NT + t) * 64 + q];
    }
    const uint row = r0 + 8 * t + lko_fr_fm(q / 2), col = m0 + 8 * rt + lko_fr_fn(q / 2) + q % 2;
    if (row < n && col < p.m) {
      float v = SWIGLU ? lko_silu_mul(a, b) : a;
      if (!SWIGLU && p.has_res) v += float(res[size_t(col) * n + row]);
      out[size_t(col) * n + row] = half(v);
    }
  }
}

#define LKO_GEMM_FR(NT, RT)                                                                                          \
  template [[host_name("lk_f16o_gemm_fr_" #NT "x" #RT)]] [[kernel]] void lk_f16o_gemm_fr<NT, RT, false>(             \
      const device half*, const device half*, device half*, const device half*, constant LkF16oFrParams&, uint2,     \
      ushort, ushort);                                                                                               \
  template [[host_name("lk_f16o_gemm_fr_" #NT "x" #RT "_swiglu")]] [[kernel]] void lk_f16o_gemm_fr<NT, RT, true>(   \
      const device half*, const device half*, device half*, const device half*, constant LkF16oFrParams&, uint2,     \
      ushort, ushort);
LKO_GEMM_FR(1, 1)
LKO_GEMM_FR(2, 1)
LKO_GEMM_FR(4, 1)
LKO_GEMM_FR(1, 2)
LKO_GEMM_FR(2, 2)
LKO_GEMM_FR(4, 2)
// 2026-12-01 (L8.22): up to 48 rows in one block (weights read once): RT 3-6, NT 1 / 2
LKO_GEMM_FR(1, 3)
LKO_GEMM_FR(2, 3)
LKO_GEMM_FR(1, 4)
LKO_GEMM_FR(2, 4)
LKO_GEMM_FR(1, 5)
LKO_GEMM_FR(2, 5)
LKO_GEMM_FR(1, 6)
LKO_GEMM_FR(2, 6)

// ---- few-row GEMM, staged activations (2026-12-01, L8.22: iPhone prefill of 17-48 rows, e.g. a multi-turn chat's 48
// new tokens; research: weights read once from DRAM, all M rows in one threadgroup, activations staged). Same weight
// path as lk_f16o_gemm_fr (each lane loads 16 contiguous halves of a W row per 64-wide K chunk straight into registers;
// MMA step s uses chunk element 8 j + s for fragment column j), but the activation fragments come from threadgroup
// memory instead of registers: each simdgroup stages its chunk's x[m0 .. m0 + 8 RT, 64] permuted (slot 8 s + j holds
// k = 8 j + s) so step s is one simdgroup_load per row tile. Registers: RT x NW accumulators + 1 activation fragment.
// The staging area aliases the reduction buffer (used only after the K loop). NSG simdgroups split K.
template <uint NT, uint RT, bool SWIGLU>
[[kernel]] void lk_f16o_gemm_fr2(const device half* x [[buffer(0)]], const device half* w [[buffer(1)]],
                                 device half* out [[buffer(2)]], const device half* res [[buffer(3)]],
                                 constant LkF16oFrParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint NW = SWIGLU ? 2 * NT : NT;
  constexpr uint XS = 64 * 8 * RT;  // halves per simdgroup staging slot: 64 k x 8 RT rows
  threadgroup float red[4096];
  threadgroup half* xs = reinterpret_cast<threadgroup half*>(red) + sg * XS;
  const short fm = lko_fr_fm(lane), fn = lko_fr_fn(lane);
  const uint r0 = tg.x * (8 * NT), m0 = tg.y * (8 * RT), k = p.k, n = p.n;
  const device half* wp[NW];
  _Pragma("clang loop unroll(full)")
  for (uint t = 0; t < NT; ++t) {
    const uint row = min(r0 + 8 * t + fm, n - 1);
    wp[t] = w + size_t(row) * k + 16 * (fn / 2);
    if (SWIGLU) wp[NT + t] = w + size_t(n + row) * k + 16 * (fn / 2);
  }
  simdgroup_float8x8 mc[RT][NW];
  _Pragma("clang loop unroll(full)")
  for (uint rt = 0; rt < RT; ++rt) {
    _Pragma("clang loop unroll(full)")
    for (uint t = 0; t < NW; ++t) mc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
  }
  const uint nch = k / 64;
  for (uint g = sg; g < nch; g += p.nsg) {
    // stage x[m0 + r, 64 g + kk] at slot (8 (kk % 8) + kk / 8) * (8 RT) + r (rows past M: zero)
    for (uint idx = lane; idx < 8 * RT * 16; idx += 32) {
      const uint r = idx / 16, q = idx % 16;  // row r, 4-wide k group q (kk = 4 q .. 4 q + 3)
      const uint row = m0 + r;
      half4 v = row < p.m ? *(const device half4*)(x + size_t(row) * k + 64 * g + 4 * q) : half4(0.0h);
      _Pragma("clang loop unroll(full)")
      for (uint e = 0; e < 4; ++e) {
        const uint kk = 4 * q + e;
        xs[(8 * (kk % 8) + kk / 8) * (8 * RT) + r] = v[e];
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    half4 wv[NW][4];
    _Pragma("clang loop unroll(full)")
    for (uint t = 0; t < NW; ++t) {
      const device half4* wr = (const device half4*)(wp[t] + 64 * g);
      wv[t][0] = wr[0]; wv[t][1] = wr[1]; wv[t][2] = wr[2]; wv[t][3] = wr[3];
    }
    _Pragma("clang loop unroll(full)")
    for (uint s = 0; s < 8; ++s) {
      simdgroup_half8x8 mb[RT];
      _Pragma("clang loop unroll(full)")
      for (uint rt = 0; rt < RT; ++rt) simdgroup_load(mb[rt], xs + (8 * s) * (8 * RT) + 8 * rt, 8 * RT);
      _Pragma("clang loop unroll(full)")
      for (uint t = 0; t < NW; ++t) {
        simdgroup_half8x8 ma;
        ma.thread_elements()[0] = s < 4 ? wv[t][0][s % 4] : wv[t][1][s % 4];
        ma.thread_elements()[1] = s < 4 ? wv[t][2][s % 4] : wv[t][3][s % 4];
        _Pragma("clang loop unroll(full)")
        for (uint rt = 0; rt < RT; ++rt) simdgroup_multiply_accumulate(mc[rt][t], ma, mb[rt], mc[rt][t]);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);  // staging done: red is the reduction buffer from here on
  _Pragma("clang loop unroll(full)")
  for (uint rt = 0; rt < RT; ++rt) {
    _Pragma("clang loop unroll(full)")
    for (uint t = 0; t < NW; ++t) {
      red[((sg * RT + rt) * NW + t) * 64 + 2 * lane + 0] = mc[rt][t].thread_elements()[0];
      red[((sg * RT + rt) * NW + t) * 64 + 2 * lane + 1] = mc[rt][t].thread_elements()[1];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = sg * 32 + lane; idx < RT * NT * 64; idx += p.nsg * 32) {
    const uint rt = idx / (NT * 64), t = (idx / 64) % NT, q = idx % 64;
    float a = 0.0f, b = 0.0f;
    for (uint s2 = 0; s2 < p.nsg; ++s2) {
      a += red[((s2 * RT + rt) * NW + t) * 64 + q];
      if (SWIGLU) b += red[((s2 * RT + rt) * NW + NT + t) * 64 + q];
    }
    const uint row = r0 + 8 * t + lko_fr_fm(q / 2), col = m0 + 8 * rt + lko_fr_fn(q / 2) + q % 2;
    if (row < n && col < p.m) {
      float v = SWIGLU ? lko_silu_mul(a, b) : a;
      if (!SWIGLU && p.has_res) v += float(res[size_t(col) * n + row]);
      out[size_t(col) * n + row] = half(v);
    }
  }
}

#define LKO_GEMM_FR2(NT, RT)                                                                                         \
  template [[host_name("lk_f16o_gemm_fr2_" #NT "x" #RT)]] [[kernel]] void lk_f16o_gemm_fr2<NT, RT, false>(           \
      const device half*, const device half*, device half*, const device half*, constant LkF16oFrParams&, uint2,     \
      ushort, ushort);                                                                                               \
  template [[host_name("lk_f16o_gemm_fr2_" #NT "x" #RT "_swiglu")]] [[kernel]] void lk_f16o_gemm_fr2<NT, RT, true>( \
      const device half*, const device half*, device half*, const device half*, constant LkF16oFrParams&, uint2,     \
      ushort, ushort);
LKO_GEMM_FR2(1, 6)
LKO_GEMM_FR2(2, 6)
LKO_GEMM_FR2(4, 6)
LKO_GEMM_FR2(2, 4)

// ---- 8-bit weights: MLX affine int8, group 64 (the Llama 3 8-bit port; docs/impl-notes/llama3-q8-port-plan.md) ----
// Weights q u8[N, K], scales / biases f16[N, K / 64]: w = s * q + b. Decode (M = 1) GEMV with K split across the
// threadgroup's NSG simdgroups (the lk_f16o_gemv_ks structure, the f16 decode default): each lane reads 16 contiguous
// bytes of a row per step (4 lanes = one group), float accumulation of s * sum(x q) + b * sum(x) per 16-value slice
// (the 4 slices' bias terms add up to the group's b * sum(x): no separate pass over x, MLX's qdot form). NR rows per
// threadgroup; SWIGLU: rows r (gate) and N + r (up) of w = [gate ; up]. Needs K % 64 == 0, 8-byte-aligned x.
struct LkQ8GemvParams {
  uint k, n, has_res;  // bit 31: the clamped squared ReLU on the output (gemm_relu2c_q80_opt)
};

// 4-bit dot of one lane's 16 values (the 4-bit port, docs/impl-notes/llama3-q4-port-plan.md): 8 bytes = 4 ushorts of
// packed nibbles (value j at bits 4 (j % 4) of ushort j / 4), x pre-scaled by 1, 1/16, 1/256, 1/4096 so masked nibbles
// need no shift (MLX qdot): x_j * (16^(j%4) v_j) / 16^(j%4) is exactly x_j v_j in float (power-of-two scaling).
inline float lk_q4_dot16(const float4 xp0, const float4 xp1, const float4 xp2, const float4 xp3, const ushort4 w) {
  const ushort4 m = ushort4(0x000f, 0x00f0, 0x0f00, 0xf000);
  return (dot(xp0, float4(ushort4(w.x) & m)) + dot(xp1, float4(ushort4(w.y) & m))) +
         (dot(xp2, float4(ushort4(w.z) & m)) + dot(xp3, float4(ushort4(w.w) & m)));
}
constant float4 kLkQ4Pre = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
// Q4_0 GEMV subnormal decode (HX, 2026-12-17; the GEMV is issue-bound at the sustained post-prefill clock; the mask +
// float convert decode above is ~3.2 instructions per weight): per uint of 8 nibbles (values 8i .. 8i + 7, value 8i + t
// at bits 4t), one AND makes two halves at once whose bits are the nibbles: f16 SUBNORMALS q 2^-24 (bits 0-3) or
// 16 q 2^-24 (bits 4-7), exact (the M2 GPU keeps f16 subnormals through the free half -> float operand conversion:
// scratch test 2026-12-17; MSL 8.1 / 8.5 only permit flushing), the second byte pair after one shift. x unscaled:
// the 2^-24 lanes (A, C: values 8i + 0 / 2 / 4 / 6) and the 2^-20 lanes (B, D: 8i + 1 / 3 /
// 5 / 7) summed in two fma chains over the lane's 16 values; the step value is fma(lo, 16, hi) (2^20 units, applied
// once after the K loop); lo starts at -8 sum(x) 2^-24 (Q4_0's zero point). The first version pre-scaled x by
// 2^24 / 2^20: the compiler rematerialized that per row (fmul32 + fmadd32 per weight, 75 GPRs in the GeGLU kernel);
// the chains: 70 GPRs, 476 -> 444 instructions, bench_gemma4 decode C=1024 / 4096 -3.7 / -3.5 % (hot), C=128 -0.8 %.
// Replaced the 2026-12-15 exponent decode ((w & mask) | 0x6400 = 1024 + q, one OR more per half pair + a 1024 offset;
// pre-scaled subnormals alone: C=1024 69.23 / 69.89 vs 71.41 / 71.77 ms; diary 2026-12-17).
inline void lk_q40_sn2_acc8(const float4 xa, const float4 xb, const uint w, thread float& lo, thread float& hi) {
  const uint w8 = w >> 8;
  const half2 A = as_type<half2>(w & 0x000F000Fu), B = as_type<half2>(w & 0x00F000F0u);
  const half2 C = as_type<half2>(w8 & 0x000F000Fu), D = as_type<half2>(w8 & 0x00F000F0u);
  lo = fma(xa.x, float(A.x), lo), lo = fma(xa.z, float(C.x), lo), lo = fma(xb.x, float(A.y), lo), lo = fma(xb.z, float(C.y), lo);
  hi = fma(xa.y, float(B.x), hi), hi = fma(xa.w, float(D.x), hi), hi = fma(xb.y, float(B.y), hi), hi = fma(xb.w, float(D.y), hi);
}

// Q5_K GEMV (2026-12-18): the 5th bits added above their nibbles inside the half patterns, so the 5-bit q is one exact
// f16 subnormal = one fma per weight (was one fma for the nibble + one for the bit). Plane order unchanged (bit t of
// byte j = value 8 j + t). For the uint u of 8 nibbles (pair order: value t at bits 4 t, values 0-3 / 4-7 in its low /
// high half) and its 5th-bit byte hb: wa = hb * 0x1001 holds bit t at t in the low half and bit 4 + t at bit t of the
// high half. Every pattern {t, t + 4} is the nibble pair moved down to bits 0-3 of each half (u >> 4 t) plus wa bit t
// moved up to bit 4 by the add's free left shift (applegpu iadd ... lsl 1..4): A {0, 4} << 4, B {1, 5} << 3, C {2, 6}
// << 2, D {3, 7} << 1. All patterns are in 2^-24 units (one scale for both fma chains). Writing B / D as 16 x pattern
// (u & 0x00F000F0 + bit << 7 / << 5) made LLVM split the long shifts into standalone adds (4 extra per uint).
inline void lk_q5k_sn_pat(const uint w, const uint hb, thread half2& A, thread half2& B, thread half2& C, thread half2& D) {
  const uint wa = hb * 0x1001u, w4 = w >> 4, w8 = w >> 8, w12 = w >> 12;
  A = as_type<half2>((w & 0x000F000Fu) + ((wa & 0x00010001u) << 4));
  B = as_type<half2>((w4 & 0x000F000Fu) + ((wa & 0x00020002u) << 3));
  C = as_type<half2>((w8 & 0x000F000Fu) + ((wa & 0x00040004u) << 2));
  D = as_type<half2>((w12 & 0x000F000Fu) + ((wa & 0x00080008u) << 1));
}
inline void lk_q5k_sn_acc8(const float4 xa, const float4 xb, const uint w, const uint hb, thread float& lo, thread float& hi) {
  half2 A, B, C, D;
  lk_q5k_sn_pat(w, hb, A, B, C, D);
  lo = fma(xa.x, float(A.x), lo), lo = fma(xa.z, float(C.x), lo), lo = fma(xb.x, float(A.y), lo), lo = fma(xb.z, float(C.y), lo);
  hi = fma(xa.y, float(B.x), hi), hi = fma(xa.w, float(D.x), hi), hi = fma(xb.y, float(B.y), hi), hi = fma(xb.w, float(D.y), hi);
}

// Q6_K GEMV (2026-12-18): the same merge for the 2-bit highs: q6 = nibble + 16 hi as one exact f16 subnormal, one fma
// per weight (was one fma for the nibble + one for the high field). hw = the two high bytes of the uint's 8 values
// zero-extended into its halves (byte j -> low half, byte j + 1 -> high half; field t = bits 2 t = value 4 j + t), so
// pattern {t, t + 4} takes field t of both halves: A {0, 4} field 0 << 4, C {2, 6} field 2 in place, B {1, 5} field 1
// << 6 (hw << 4 shared, then a free << 2), D {3, 7} field 3 << 2.
inline void lk_q6k_sn_pat(const uint w, const uint hw, thread half2& A, thread half2& B, thread half2& C, thread half2& D) {
  const uint w8 = w >> 8, hb4 = hw << 4;
  A = as_type<half2>((w & 0x000F000Fu) + ((hw & 0x00030003u) << 4));
  C = as_type<half2>((w8 & 0x000F000Fu) + (hw & 0x00300030u));
  B = as_type<half2>((w & 0x00F000F0u) + ((hb4 & 0x00C000C0u) << 2));
  D = as_type<half2>((w8 & 0x00F000F0u) + ((hw & 0x00C000C0u) << 2));
}
inline void lk_q6k_sn_acc8(const float4 xa, const float4 xb, const uint w, const uint hw, thread float& lo, thread float& hi) {
  half2 A, B, C, D;
  lk_q6k_sn_pat(w, hw, A, B, C, D);
  lo = fma(xa.x, float(A.x), lo), lo = fma(xa.z, float(C.x), lo), lo = fma(xb.x, float(A.y), lo), lo = fma(xb.z, float(C.y), lo);
  hi = fma(xa.y, float(B.x), hi), hi = fma(xa.w, float(D.x), hi), hi = fma(xb.y, float(B.y), hi), hi = fma(xb.w, float(D.y), hi);
}

// Q8_0 GEMV subnormal decode (2026-12-19, HX): the signed bytes XOR 0x80 = q + 128 in 0..255, read as two exact f16
// subnormals per AND (bytes 0 / 2 and 1 / 3 of the uint): no int8 -> float converts; the 128 sum(x) offset comes off
// once per row and step (d = (lo + hi) 2^24 - 128 xs).
inline void lk_q80_sn_acc4(const float4 xa, const uint u, thread float& lo, thread float& hi) {
  const half2 A = as_type<half2>(u & 0x00FF00FFu), B = as_type<half2>((u >> 8) & 0x00FF00FFu);
  lo = fma(xa.x, float(A.x), lo), lo = fma(xa.z, float(A.y), lo);
  hi = fma(xa.y, float(B.x), hi), hi = fma(xa.w, float(B.y), hi);
}

// Q6_K LM-head layout "q6h" (BITS 62; the certified K-quant head, F11 2026-11-28): q6 = 2 t + r with t = q6 >> 1 (5 bits)
// = A + 16 C, r = q6 & 1. Per row: plane t5 = per 256 values 160 bytes {A nibbles in pair order [128], C bits [32]
// (byte j bit b = value 8 j + b)}, plane rb = the r bits [K / 8] (same bit order), meta = the Q6_K meta {i8 sc[16],
// f16 d, pad} [K / 256 * 20]. The certified head's screen reads t5 + meta (5.6 bits per weight); the dense GEMV,
// embedding and dequant read all three (6.6, as Q6_K). Lossless: the same q6 values.
struct LkQ6hPre {
  float4 cp[4], rp[4];
};
inline LkQ6hPre lk_q6h_pre(const float4 x0, const float4 x1, const float4 x2, const float4 x3) {
  // value i of the lane's 16 is bit i of a ushort: (bits & (1 << i)) * 2^-i (exact powers of two); C weighs 32
  LkQ6hPre p;
  const float4 xs4[4] = {x0, x1, x2, x3};
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < 4; ++i) {
    const float e = 1.0f / float(1u << (4 * i));
    p.rp[i] = xs4[i] * float4(e, e * 0.5f, e * 0.25f, e * 0.125f);
    p.cp[i] = p.rp[i] * 32.0f;
  }
  return p;
}
inline float lk_q6h_bits16(const thread float4 (&pre)[4], const uint b) {  // sum_i pre_i * (b & (1 << i))
  float a = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < 4; ++i) {
    const uint s = 4 * i;
    a += dot(pre[i], float4(b & (1u << s), b & (2u << s), b & (4u << s), b & (8u << s)));
  }
  return a;
}
inline const device uchar* lk_q6h_t5(const device uchar* t5_row, uint k0) { return t5_row + (k0 / 256) * 160; }
// sum over the lane's 16 values of x q6 (the dense head's per-row step; also the certified rescore's: same function)
inline float lk_q6h_dot16(const float4 p0, const float4 p1, const float4 p2, const float4 p3, const thread LkQ6hPre& pre,
                          const device uchar* t5_row, const device uchar* rb_row, uint k0) {
  const device uchar* blk = lk_q6h_t5(t5_row, k0);
  const float da = lk_q4_dot16(p0, p1, p2, p3, *reinterpret_cast<const device ushort4*>(blk + (k0 % 256) / 2));
  const uint cb = uint(*reinterpret_cast<const device ushort*>(blk + 128 + (k0 % 256) / 8));
  const uint rb = uint(*reinterpret_cast<const device ushort*>(rb_row + k0 / 8));
  return (2.0f * da + lk_q6h_bits16(pre.cp, cb)) + lk_q6h_bits16(pre.rp, rb);
}

// Q8_0 (llama.cpp GGUF, the GGUF ports: docs/impl-notes/llama3-gguf-port-plan.md) = BITS 80 on the 8-bit kernels:
// q int8 [N, K] (signed, the planar repack of the 34-byte blocks), one f16 scale d per 32 values (sc f16[N, K / 32]),
// w = d * q, no bias (bi is never read). Same lanes / steps as BITS 8; a 16-value lane slice lies in one block.
// MX (BITS 88 = mxfp8, 84 = mxfp4; lk_mx.h): one E8M0 scale per 32 values, no bias, like Q8_0
// Q4_0 (llama.cpp GGUF; the Gemma 4 port, docs/impl-notes/gemma4-31b-port-plan.md) = BITS 40: q = pair-order nibbles
// u8 [N, K / 2] (BITS 4's layout), one f16 d per 32 values (sc f16[N, K / 32]), w = d (q - 8), no bias plane: the
// kernels fold the -8 into the x sum (acc += d (sum x q - 8 sum x)) or dequantize with b = -8 d.
constexpr uint lk_qgs(uint bits) { return (bits == 80 || bits == 88 || bits == 84 || bits == 40) ? 32 : 64; }

// Q4_K / Q6_K (the GGUF Q4_K_M port, docs/impl-notes/llama3-gguf-port-plan.md "Q4_K_M (F)") = BITS 41 / 61, the planar
// repack of models/llama3/gguf.py (planar_q4_k / planar_q6_k): q = pair-order nibbles u8 [N, K / 2] for both;
// Q4_K: the second buffer ("sc") = 16-byte meta per 256 values {f16 d, f16 dmin, 12 bytes of 6-bit scales / mins};
// Q6_K: "sc" = the high 2 bits u8 [N, K / 4] (value 4j + t at bits 2t of byte j), the third buffer ("bi") = 20-byte
// meta per 256 {i8 sc[16], f16 d, pad}. Scales are exact f32 products: Q4_K w = s q - o with s = d sc, o = dmin m
// per 32 values; Q6_K w = s (q - 32) with s = d sc per 16.
// lk_q4k_so / lk_q6k_s: kernels/gpu/lk_kquant.h (shared with f16_tensor.metal)
// the 16 high-bit values of a lane slice (4 bytes) dotted with x0..x3 (value 4i + t: bits 2t of byte i)
inline float lk_q6k_hdot16(const float4 x0, const float4 x1, const float4 x2, const float4 x3, const uint h) {
  const uchar4 b = as_type<uchar4>(h);
  float acc = 0.0f;
  const float4 xs[4] = {x0, x1, x2, x3};
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < 4; ++i) {
    const uint v = b[i];
    acc += dot(xs[i], float4(v & 3u, (v >> 2) & 3u, (v >> 4) & 3u, v >> 6));
  }
  return acc;
}

// BITS = 4: q packed u8[N, K / 2]; the same lanes / steps (16 values = 8 bytes per lane per step).
// VPL (BITS = 4 only): values per lane per step: 16 (8 bytes per row) or 32 (one uint4 = 16 bytes per row, half a
// group; C11: more bytes in flight per lane, K = 4096 in one pass at NSG = 4).
template <uint NSG, uint NR, bool SWIGLU, typename OutT = half, uint BITS = 8, uint VPL = 16, bool RS = false,
          bool GELU = false, bool HX = false>
[[kernel]] void lk_q8_gemv_ks(const device half* x [[buffer(0)]], const device uchar* q [[buffer(1)]],
                              const device half* sc [[buffer(2)]], const device half* bi [[buffer(3)]],
                              device OutT* out [[buffer(4)]], const device half* res [[buffer(5)]],
                              constant LkQ8GemvParams& p [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]], uint sg_ [[simdgroup_index_in_threadgroup]]) {
  constexpr uint NA = SWIGLU ? 2 * NR : NR, KS = RS ? 1 : NSG;  // KS: simdgroups splitting K
  threadgroup float red[NA * NSG];
  const uint sg = RS ? 0 : sg_;
  const uint k = p.k, n = p.n, groups = k / lk_qgs(BITS), row0 = RS ? (tg * NSG + sg_) * NR : tg * NR;
  uint rows[NA];
  float acc[NA];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) {
    const uint rr = min(row0 + r, n - 1);  // clamped: duplicates past N are computed, never stored
    rows[r] = rr;
    if (SWIGLU) rows[NR + r] = n + rr;
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NA; ++r) acc[r] = 0.0f;
  static_assert(VPL == 16 || (VPL == 32 && (BITS == 4 || BITS == 40 || BITS == 41 || BITS == 84 || (BITS == 51 && HX))),
                "32 values per lane: 4-bit / Q4_0 / Q4_K / mxfp4 / subnormal Q5_K only");
  if (VPL == 32 && BITS == 51 && HX) {
    // Q5_K subnormal decode, 32 values per lane = one whole sub-block (2026-12-19): one row address set and one
    // scale / min decode per 32 weights (VPL 16: per 16); same patterns (lk_q5k_sn_acc8), 2^-24 units, x 2^20 at the end
    for (uint k0 = (sg * 32 + lane) * 32; k0 < k; k0 += KS * 1024) {
      const device half4* xv = reinterpret_cast<const device half4*>(x + k0);
      float4 xf[8];
      float4 xsum = 0.0f;
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 8; ++i) xf[i] = float4(xv[i]), xsum += xf[i];
      const float xs20 = dot(xsum, float4(1.0f)) * (1.0f / 1048576.0f);
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < NA; ++r) {
        const uint4 w4 = *reinterpret_cast<const device uint4*>(q + size_t(rows[r]) * (k / 2) + k0 / 2);
        const uint hb = *reinterpret_cast<const device uint*>(reinterpret_cast<const device uchar*>(sc) + size_t(rows[r]) * (k / 8) + k0 / 8);
        float lo = 0.0f, hi = 0.0f;
        lk_q5k_sn_acc8(xf[0], xf[1], w4.x, hb & 0xFFu, lo, hi);
        lk_q5k_sn_acc8(xf[2], xf[3], w4.y, (hb >> 8) & 0xFFu, lo, hi);
        lk_q5k_sn_acc8(xf[4], xf[5], w4.z, (hb >> 16) & 0xFFu, lo, hi);
        lk_q5k_sn_acc8(xf[6], xf[7], w4.w, hb >> 24, lo, hi);
        const float2 so = lk_q4k_so(reinterpret_cast<const device uchar*>(bi) + size_t(rows[r]) * lk_q4k_meta_row(k), k0);
        acc[r] = fma(so.x, (lo + hi) * 16.0f, fma(-so.y, xs20, acc[r]));
      }
    }
  } else if (VPL == 32) {
    for (uint k0 = (sg * 32 + lane) * 32; k0 < k; k0 += KS * 1024) {
      const device half4* xv = reinterpret_cast<const device half4*>(x + k0);
      float4 xp[8];
      float4 xsum = 0.0f;
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 8; ++i) {
        const float4 xi = float4(xv[i]);
        xsum += xi;
        xp[i] = xi * kLkQ4Pre;
      }
      const float xs = dot(xsum, float4(1.0f));
      const uint gi = k0 / lk_qgs(BITS);
      uint4 w[NA];
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < NA; ++r) w[r] = *reinterpret_cast<const device uint4*>(q + size_t(rows[r]) * (k / 2) + k0 / 2);
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < NA; ++r) {
        if (BITS == 84) {  // mxfp4: the lane's 32 values = one group (16 bytes): 8 exact raw half4, one scale
          const uint ws[4] = {w[r].x, w[r].y, w[r].z, w[r].w};
          float d = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (uint i = 0; i < 4; ++i) {
            half4 A, B;
            lk_mx4_raw8(ws[i], A, B);  // values 8i .. 8i + 3, 8i + 4 .. 8i + 7
            d += dot(float4(xv[2 * i]), float4(A)) + dot(float4(xv[2 * i + 1]), float4(B));
          }
          const uint e = reinterpret_cast<const device uchar*>(sc)[size_t(rows[r]) * groups + k0 / 32];
          acc[r] = fma(lk_mx_scale(e, BITS), d, acc[r]);
          continue;
        }
        const float d = lk_q4_dot16(xp[0], xp[1], xp[2], xp[3], as_type<ushort4>(w[r].xy)) +
                        lk_q4_dot16(xp[4], xp[5], xp[6], xp[7], as_type<ushort4>(w[r].zw));
        if (BITS == 41) {  // Q4_K: the lane's 32 values = one sub-block: one (d sc, dmin m) decode (llama.cpp's mul_mv)
          const float2 so = lk_q4k_so(reinterpret_cast<const device uchar*>(sc) + size_t(rows[r]) * lk_q4k_meta_row(k), k0);
          acc[r] = fma(so.x, d, fma(-so.y, xs, acc[r]));
          continue;
        }
        const size_t si = size_t(rows[r]) * groups + gi;
        if (BITS == 40) {  // Q4_0: the lane's 32 values = one block
          acc[r] = fma(float(sc[si]), fma(-8.0f, xs, d), acc[r]);
          continue;
        }
        acc[r] = fma(float(sc[si]), d, fma(float(bi[si]), xs, acc[r]));
      }
    }
  } else
  for (uint k0 = (sg * 32 + lane) * 16; k0 < k; k0 += KS * 512) {
    const device half4* xv = reinterpret_cast<const device half4*>(x + k0);
    const float4 x0 = float4(xv[0]), x1 = float4(xv[1]), x2 = float4(xv[2]), x3 = float4(xv[3]);
    const float xs = dot(x0 + x1 + x2 + x3, float4(1.0f));
    const uint gi = k0 / lk_qgs(BITS);
    const float4 p0 = x0 * kLkQ4Pre, p1 = x1 * kLkQ4Pre, p2 = x2 * kLkQ4Pre, p3 = x3 * kLkQ4Pre;
    float hoff = 0.0f;
    if (BITS == 40 && HX) hoff = -8.0f / 16777216.0f * xs;  // Q4_0's -8 zero point: the lo chain's start (2^-24 units)
    // Q6_K high bits (F11 2026-11-28): value 4i + t = (h >> (8i + 2t)) & 3 of the lane's uint h; x pre-scaled by
    // 16 * 2^-(8i + 2t) (exact powers of two) once per step, so each row needs only h & mask -> float -> fma (no shifts,
    // no byte extracts; llama.cpp mul_mv's mask trick); the 16 of q = lo + 16 hi folded in.
    float4 hp[4];
    if (BITS == 61) {
      const float4 xs4[4] = {x0, x1, x2, x3};
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 4; ++i) {
        const float e = 16.0f / float(1u << (8 * i));
        hp[i] = xs4[i] * float4(e, e * 0.25f, e * 0.0625f, e * 0.015625f);
      }
    }
    // Q5_K 5th bits (BITS 51): value v of the lane's 16 = bit v of the lane's ushort h; x pre-scaled by 16 * 2^-v
    // (exact powers of two), so each row needs h & mask -> float -> dot (the Q6_K trick above, 1 bit per value)
    float4 hp5[4];
    // HX (subnormal Q5_K decode, 2026-12-17; 2026-12-18 the 5th bits merged into the half patterns: lk_q5k_sn_acc8)
    const float xs20 = xs * (1.0f / 1048576.0f);  // the -dmin m sum(x) term in 2^-20 units
    if (BITS == 51 && !HX) {
      const float4 xs4[4] = {x0, x1, x2, x3};
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 4; ++i) {
        const float e = 16.0f / float(1u << (4 * i));
        hp5[i] = xs4[i] * float4(e, e * 0.5f, e * 0.25f, e * 0.125f);
      }
    }
    LkQ6hPre q6p;
    if (BITS == 62) q6p = lk_q6h_pre(x0, x1, x2, x3);
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NA; ++r) {
      if (BITS == 62) {  // the q6h head layout: lk_q6h_dot16 (lk_q6h_cert_rescore_ks repeats this exact step)
        const float dq = lk_q6h_dot16(p0, p1, p2, p3, q6p, q + size_t(rows[r]) * (k / 256) * 160,
                                      reinterpret_cast<const device uchar*>(sc) + size_t(rows[r]) * (k / 8), k0);
        const float s6 = lk_q6k_s(reinterpret_cast<const device uchar*>(bi) + size_t(rows[r]) * (k / 256) * 20, k0);
        acc[r] = fma(s6, dq - 32.0f * xs, acc[r]);
        continue;
      }
      if (BITS == 41 || BITS == 51 || BITS == 61) {  // Q4_K / Q5_K / Q6_K: f32 per-sub-block scales from the meta plane
        const float dl = lk_q4_dot16(p0, p1, p2, p3, *reinterpret_cast<const device ushort4*>(q + size_t(rows[r]) * (k / 2) + k0 / 2));
        if (BITS == 51 && HX) {  // Q5_K subnormal decode: nibbles in two fma chains (lk_q40_sn2_acc8), 5th bits as pairs
          const uint2 w2 = *reinterpret_cast<const device uint2*>(q + size_t(rows[r]) * (k / 2) + k0 / 2);
          const uchar2 hb = *reinterpret_cast<const device packed_uchar2*>(
              reinterpret_cast<const device uchar*>(sc) + size_t(rows[r]) * (k / 8) + k0 / 8);
          float lo = 0.0f, hi = 0.0f;
          lk_q5k_sn_acc8(x0, x1, w2.x, uint(hb.x), lo, hi);
          lk_q5k_sn_acc8(x2, x3, w2.y, uint(hb.y), lo, hi);
          const float dh = (lo + hi) * 16.0f;  // 5-bit q in 2^-20 units (both chains in 2^-24 units)
          const float2 so = lk_q4k_so(reinterpret_cast<const device uchar*>(bi) + size_t(rows[r]) * lk_q4k_meta_row(k), k0);
          acc[r] = fma(so.x, dh, fma(-so.y, xs20, acc[r]));  // x 2^20 after the K loop
        } else if (BITS == 51) {  // Q5_K: sc = the 5th-bit plane u8[N, K / 8], bi = the Q4_K-style meta
          const uint h = *reinterpret_cast<const device ushort*>(reinterpret_cast<const device uchar*>(sc) + size_t(rows[r]) * (k / 8) + k0 / 8);
          float dh = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (uint i = 0; i < 4; ++i) {
            const uint b = 4 * i;
            dh += dot(hp5[i], float4(h & (1u << b), h & (2u << b), h & (4u << b), h & (8u << b)));
          }
          const float2 so = lk_q4k_so(reinterpret_cast<const device uchar*>(bi) + size_t(rows[r]) * lk_q4k_meta_row(k), k0);
          acc[r] = fma(so.x, dl + dh, fma(-so.y, xs, acc[r]));
        } else if (BITS == 41 && HX) {  // Q4_K subnormal decode: nibbles in two fma chains (2^-20 units)
          const uint2 w2 = *reinterpret_cast<const device uint2*>(q + size_t(rows[r]) * (k / 2) + k0 / 2);
          float lo = 0.0f, hi = 0.0f;
          lk_q40_sn2_acc8(x0, x1, w2.x, lo, hi);
          lk_q40_sn2_acc8(x2, x3, w2.y, lo, hi);
          const float2 so = lk_q4k_so(reinterpret_cast<const device uchar*>(sc) + size_t(rows[r]) * lk_q4k_meta_row(k), k0);
          acc[r] = fma(so.x, fma(lo, 16.0f, hi), fma(-so.y, xs20, acc[r]));  // x 2^20 after the K loop
        } else if (BITS == 41) {
          const float2 so = lk_q4k_so(reinterpret_cast<const device uchar*>(sc) + size_t(rows[r]) * lk_q4k_meta_row(k), k0);
          acc[r] = fma(so.x, dl, fma(-so.y, xs, acc[r]));
        } else if (HX) {  // Q6_K subnormal decode: 6-bit q = nibble + 16 hi as one f16 subnormal (lk_q6k_sn_acc8)
          const uint2 w2 = *reinterpret_cast<const device uint2*>(q + size_t(rows[r]) * (k / 2) + k0 / 2);
          const uint2 hw = as_type<uint2>(ushort4(*reinterpret_cast<const device packed_uchar4*>(
              reinterpret_cast<const device uchar*>(sc) + size_t(rows[r]) * (k / 4) + k0 / 4)));
          float lo = 0.0f, hi = 0.0f;
          lk_q6k_sn_acc8(x0, x1, w2.x, hw.x, lo, hi);
          lk_q6k_sn_acc8(x2, x3, w2.y, hw.y, lo, hi);
          const float dh = fma(lo, 16.0f, hi);  // 6-bit q in 2^-20 units
          const float s6 = lk_q6k_s(reinterpret_cast<const device uchar*>(bi) + size_t(rows[r]) * (k / 256) * 20, k0);
          acc[r] = fma(s6, fma(-32.0f, xs20, dh), acc[r]);  // x 2^20 after the K loop
        } else {
          const uint h = *reinterpret_cast<const device uint*>(reinterpret_cast<const device uchar*>(sc) + size_t(rows[r]) * (k / 4) + k0 / 4);
          float dh = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (uint i = 0; i < 4; ++i) {
            const uint b = 8 * i;
            dh += dot(hp[i], float4(h & (3u << b), h & (12u << b), h & (48u << b), h & (192u << b)));
          }
          const float s6 = lk_q6k_s(reinterpret_cast<const device uchar*>(bi) + size_t(rows[r]) * (k / 256) * 20, k0);
          acc[r] = fma(s6, dl + dh - 32.0f * xs, acc[r]);
        }
        continue;
      }
      if (BITS == 88 || BITS == 84) {  // MX: exact raw halves (lk_mx.h), float dot, the group scale folded once
        half4 h0, h1, h2, h3;
        if (BITS == 88) {
          const uint4 w4 = *reinterpret_cast<const device uint4*>(q + size_t(rows[r]) * k + k0);
          h0 = lk_mx8_raw4(w4.x), h1 = lk_mx8_raw4(w4.y), h2 = lk_mx8_raw4(w4.z), h3 = lk_mx8_raw4(w4.w);
        } else {
          const uint2 w2 = *reinterpret_cast<const device uint2*>(q + size_t(rows[r]) * (k / 2) + k0 / 2);
          lk_mx4_raw8(w2.x, h0, h1);
          lk_mx4_raw8(w2.y, h2, h3);
        }
        const float d = (dot(x0, float4(h0)) + dot(x1, float4(h1))) + (dot(x2, float4(h2)) + dot(x3, float4(h3)));
        const uint e = reinterpret_cast<const device uchar*>(sc)[size_t(rows[r]) * groups + gi];
        acc[r] = fma(lk_mx_scale(e, BITS), d, acc[r]);
        continue;
      }
      float d;
      if (BITS == 40) {  // Q4_0: 16 values in one block of 32
        if (HX) {
          const uint2 w2 = *reinterpret_cast<const device uint2*>(q + size_t(rows[r]) * (k / 2) + k0 / 2);
          float lo = hoff, hi = 0.0f;
          lk_q40_sn2_acc8(x0, x1, w2.x, lo, hi);
          lk_q40_sn2_acc8(x2, x3, w2.y, lo, hi);
          d = fma(lo, 16.0f, hi);  // x 2^20 after the K loop
          acc[r] = fma(float(sc[size_t(rows[r]) * groups + gi]), d, acc[r]);
          continue;
        } else {
          d = lk_q4_dot16(p0, p1, p2, p3, *reinterpret_cast<const device ushort4*>(q + size_t(rows[r]) * (k / 2) + k0 / 2));
        }
        acc[r] = fma(float(sc[size_t(rows[r]) * groups + gi]), fma(-8.0f, xs, d), acc[r]);
        continue;
      }
      if (BITS == 4) {
        d = lk_q4_dot16(p0, p1, p2, p3, *reinterpret_cast<const device ushort4*>(q + size_t(rows[r]) * (k / 2) + k0 / 2));
      } else if (BITS == 80 && HX) {
        const uint4 w4 = *reinterpret_cast<const device uint4*>(q + size_t(rows[r]) * k + k0) ^ 0x80808080u;
        float lo = 0.0f, hi = 0.0f;
        lk_q80_sn_acc4(x0, w4.x, lo, hi);
        lk_q80_sn_acc4(x1, w4.y, lo, hi);
        lk_q80_sn_acc4(x2, w4.z, lo, hi);
        lk_q80_sn_acc4(x3, w4.w, lo, hi);
        d = fma(lo + hi, 16777216.0f, -128.0f * xs);
      } else if (BITS == 80) {
        const device char4* qr = reinterpret_cast<const device char4*>(q + size_t(rows[r]) * k + k0);
        d = (dot(x0, float4(qr[0])) + dot(x1, float4(qr[1]))) + (dot(x2, float4(qr[2])) + dot(x3, float4(qr[3])));
      } else {
        const device uchar4* qr = reinterpret_cast<const device uchar4*>(q + size_t(rows[r]) * k + k0);
        d = (dot(x0, float4(qr[0])) + dot(x1, float4(qr[1]))) + (dot(x2, float4(qr[2])) + dot(x3, float4(qr[3])));
      }
      const size_t si = size_t(rows[r]) * groups + gi;
      acc[r] = BITS == 80 ? fma(float(sc[si]), d, acc[r]) : fma(float(sc[si]), d, fma(float(bi[si]), xs, acc[r]));
    }
  }
  if ((BITS == 40 || BITS == 41 || BITS == 51 || BITS == 61) && HX) {
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NA; ++r) acc[r] *= 1048576.0f;
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NA; ++r) acc[r] = simd_sum(acc[r]);
  float a = 0.0f, b = 0.0f;
  if (RS) {  // the simdgroup's own rows: no threadgroup reduction
    if (lane >= NR || row0 + lane >= n) return;
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NR; ++r)
      if (lane == r) {
        a = acc[r];
        if (SWIGLU) b = acc[NR + r];
      }
  } else {
    if (lane == 0) {
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < NA; ++r) red[r * NSG + sg] = acc[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0 || lane >= NR || row0 + lane >= n) return;
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < NSG; ++i) {
      a += red[lane * NSG + i];
      if (SWIGLU) b += red[(NR + lane) * NSG + i];
    }
  }
  float v = SWIGLU ? lko_glu<GELU>(a, b) : a;
  if (!SWIGLU && (p.has_res & 0x7FFFFFFFu)) v += float(res[row0 + lane]);
  if (!SWIGLU && (p.has_res & 0x80000000u)) v = LkoRelu2c().apply(v);  // gemm_relu2c_q80_opt decode (2026-12-21)
  out[row0 + lane] = OutT(v);
}

#define LK_Q8_GEMV(NSG, NR)                                                                                          \
  template [[host_name("lk_q8_gemv_ks_" #NSG "x" #NR)]] [[kernel]] void lk_q8_gemv_ks<NSG, NR, false>(               \
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkQ8GemvParams&, uint, uint, uint);                                              \
  template [[host_name("lk_q8_gemv_ks_" #NSG "x" #NR "_swiglu")]] [[kernel]] void lk_q8_gemv_ks<NSG, NR, true>(     \
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkQ8GemvParams&, uint, uint, uint);
LK_Q8_GEMV(8, 1)
LK_Q8_GEMV(4, 1)
// The certified LM head's rescore on an 8-bit head (B12, lm_head_argmax_cert_q8_opt): lk_q8_gemv_ks<NSG, 1, false,
// float>'s per-row arithmetic (the dense lm_head_last_q8_opt) on the screen's survivors (every row in the fallback),
// so each value equals the dense head's bit for bit. One row per threadgroup, rows i = tg, tg + ntg, ...
struct LkQ8CertParams {
  uint t, d, v;
};

template <uint NSG, uint BITS = 8>
[[kernel]] void lk_q8_cert_rescore_ks(const device half* x [[buffer(0)]], const device uchar* q [[buffer(1)]],
                                      const device half* sc [[buffer(2)]], const device half* bi [[buffer(3)]],
                                      const device uint* idx [[buffer(4)]], const device uint* ctrl [[buffer(5)]],
                                      device float* vals [[buffer(6)]], device uint* rowsOut [[buffer(7)]],
                                      constant LkQ8CertParams& p [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                                      uint ntg [[threadgroups_per_grid]], uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[NSG];
  const uint n = ctrl[0], k = p.d, groups = k / lk_qgs(BITS);
  const bool fb = ctrl[1] != 0;
  const device half* xr = x + size_t(p.t - 1) * k;
  for (uint i = tg; i < n; i += ntg) {
    const uint row = fb ? i : idx[i];
    float acc = 0.0f;
    for (uint k0 = (sg * 32 + lane) * 16; k0 < k; k0 += NSG * 512) {
      const device half4* xv = reinterpret_cast<const device half4*>(xr + k0);
      const float4 x0 = float4(xv[0]), x1 = float4(xv[1]), x2 = float4(xv[2]), x3 = float4(xv[3]);
      const float xs = dot(x0 + x1 + x2 + x3, float4(1.0f));
      const uint gi = k0 / lk_qgs(BITS);
      float d;
      if (BITS == 4) {  // lk_q8_gemv_ks<.., 4>'s arithmetic
        d = lk_q4_dot16(x0 * kLkQ4Pre, x1 * kLkQ4Pre, x2 * kLkQ4Pre, x3 * kLkQ4Pre,
                        *reinterpret_cast<const device ushort4*>(q + size_t(row) * (k / 2) + k0 / 2));
      } else if (BITS == 80) {  // lk_q8_gemv_ks<.., 80>'s arithmetic
        const device char4* qr = reinterpret_cast<const device char4*>(q + size_t(row) * k + k0);
        d = (dot(x0, float4(qr[0])) + dot(x1, float4(qr[1]))) + (dot(x2, float4(qr[2])) + dot(x3, float4(qr[3])));
      } else {
        const device uchar4* qr = reinterpret_cast<const device uchar4*>(q + size_t(row) * k + k0);
        d = (dot(x0, float4(qr[0])) + dot(x1, float4(qr[1]))) + (dot(x2, float4(qr[2])) + dot(x3, float4(qr[3])));
      }
      const size_t si = size_t(row) * groups + gi;
      acc = BITS == 80 ? fma(float(sc[si]), d, acc) : fma(float(sc[si]), d, fma(float(bi[si]), xs, acc));
    }
    acc = simd_sum(acc);
    if (lane == 0) red[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
      float a = 0.0f;
      for (uint j = 0; j < NSG; ++j) a += red[j];
      vals[i] = a;
      rowsOut[i] = row;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
template [[host_name("lk_q8_cert_rescore_ks_8")]] [[kernel]] void lk_q8_cert_rescore_ks<8>(
    const device half*, const device uchar*, const device half*, const device half*, const device uint*,
    const device uint*, device float*, device uint*, constant LkQ8CertParams&, uint, uint, uint, uint);
template [[host_name("lk_q4_cert_rescore_ks_8")]] [[kernel]] void lk_q8_cert_rescore_ks<8, 4>(
    const device half*, const device uchar*, const device half*, const device half*, const device uint*,
    const device uint*, device float*, device uint*, constant LkQ8CertParams&, uint, uint, uint, uint);
template [[host_name("lk_q80_cert_rescore_ks_8")]] [[kernel]] void lk_q8_cert_rescore_ks<8, 80>(
    const device half*, const device uchar*, const device half*, const device half*, const device uint*,
    const device uint*, device float*, device uint*, constant LkQ8CertParams&, uint, uint, uint, uint);

// ---- certified Q6_K LM head on the q6h layout (F11 2026-11-28; lm_head_argmax_cert_q6h_opt) -----------------------
// screen: per row c = sum_k x_k s_k (2 t_k + 0.5 - 32) (t = q6 >> 1: reads t5 + meta only, 5.6 of the 6.6 bits per
// weight); the exact weight is s (2 t + r - 32), so |w - w_t| = 0.5 |s| for every weight and ||e_row|| = 0.5 ||s_row||
// exactly (norms[2 v + 1], rounded up at fold time). Slack = lk_f16o_cert_screen's (quantization ||x|| ||e|| + f32
// rounding of both passes, 128 u ||x|| (wn + en)), with wn = ||w_row|| + 95 ||s_row|| (rounded up) covering the
// x . (q6 + 32) magnitudes the two passes really round (q6 - 32 cancels). Same up / tgmax outputs as the 6-bit screen;
// select / argmax are shared; rescore = the dense q6h GEMV's step (lk_q6h_dot16) per survivor -> bit-identical.
template <uint NSG, uint NR>
[[kernel]] void lk_q6h_cert_screen(const device half* x [[buffer(0)]], const device uchar* t5 [[buffer(1)]],
                                   const device uchar* meta [[buffer(2)]], const device float* norms [[buffer(3)]],
                                   device float* up [[buffer(4)]], device float* tgmax [[buffer(5)]],
                                   constant LkCertParams& p [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[(NR + 1) * NSG];
  const uint k = p.d, row0 = tg * NR;
  const device half* xr = x + size_t(p.t - 1) * k;
  uint rows[NR];
  float acc[NR];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) {
    rows[r] = min(row0 + r, p.v - 1);
    acc[r] = 0.0f;
  }
  float ss = 0.0f;
  for (uint k0 = (sg * 32 + lane) * 16; k0 < k; k0 += NSG * 512) {
    const device half4* xv = reinterpret_cast<const device half4*>(xr + k0);
    const float4 x0 = float4(xv[0]), x1 = float4(xv[1]), x2 = float4(xv[2]), x3 = float4(xv[3]);
    ss += (dot(x0, x0) + dot(x1, x1)) + (dot(x2, x2) + dot(x3, x3));
    const float xs = dot(x0 + x1 + x2 + x3, float4(1.0f));
    const float4 p0 = x0 * kLkQ4Pre, p1 = x1 * kLkQ4Pre, p2 = x2 * kLkQ4Pre, p3 = x3 * kLkQ4Pre;
    const LkQ6hPre pre = lk_q6h_pre(x0, x1, x2, x3);
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NR; ++r) {
      const device uchar* blk = lk_q6h_t5(t5 + size_t(rows[r]) * (k / 256) * 160, k0);
      const float da = lk_q4_dot16(p0, p1, p2, p3, *reinterpret_cast<const device ushort4*>(blk + (k0 % 256) / 2));
      const uint cb = uint(*reinterpret_cast<const device ushort*>(blk + 128 + (k0 % 256) / 8));
      const float s6 = lk_q6k_s(meta + size_t(rows[r]) * (k / 256) * 20, k0);
      acc[r] = fma(s6, (2.0f * da + lk_q6h_bits16(pre.cp, cb)) - 31.5f * xs, acc[r]);
    }
  }
  ss = simd_sum(ss);
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) acc[r] = simd_sum(acc[r]);
  if (lane == 0) {
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NR; ++r) red[r * NSG + sg] = acc[r];
    red[NR * NSG + sg] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  float lo = -INFINITY;
  if (lane < NR && row0 + lane < p.v) {
    float c = 0.0f, t = 0.0f;
    for (uint i = 0; i < NSG; ++i) {
      c += red[lane * NSG + i];
      t += red[NR * NSG + i];
    }
    const float xn = sqrt(t) * (1.0f + 1.0f / 65536.0f);
    const uint v = row0 + lane;
    const float wn = norms[2 * size_t(v)], en = norms[2 * size_t(v) + 1];
    const float slack = (xn * en + 128.0f * 5.9604645e-8f * xn * (wn + en)) * (1.0f + 1.0f / 262144.0f) +
                        fabs(c) * (1.0f / 1048576.0f);
    up[v] = c + slack;
    lo = c - slack;
  }
  lo = simd_max(lo);
  if (lane == 0) tgmax[tg] = lo;
}
template [[host_name("lk_q6h_cert_screen_4x4")]] [[kernel]] void lk_q6h_cert_screen<4, 4>(
    const device half*, const device uchar*, const device uchar*, const device float*, device float*, device float*,
    constant LkCertParams&, uint, uint, uint);

// The survivors' logits with lk_q8_gemv_ks<NSG, *, false, float, 62>'s exact per-row arithmetic (the dense
// lm_head_last_q6h, shape f16.qk_head_gemv): one row per threadgroup, rows i = tg, tg + ntg, ...
template <uint NSG>
[[kernel]] void lk_q6h_cert_rescore_ks(const device half* x [[buffer(0)]], const device uchar* q [[buffer(1)]],
                                       const device half* sc [[buffer(2)]], const device half* bi [[buffer(3)]],
                                       const device uint* idx [[buffer(4)]], const device uint* ctrl [[buffer(5)]],
                                       device float* vals [[buffer(6)]], device uint* rowsOut [[buffer(7)]],
                                       constant LkQ8CertParams& p [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                                       uint ntg [[threadgroups_per_grid]], uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[NSG];
  const uint n = ctrl[0], k = p.d;
  const bool fb = ctrl[1] != 0;
  const device half* xr = x + size_t(p.t - 1) * k;
  for (uint i = tg; i < n; i += ntg) {
    const uint row = fb ? i : idx[i];
    float acc = 0.0f;
    for (uint k0 = (sg * 32 + lane) * 16; k0 < k; k0 += NSG * 512) {
      const device half4* xv = reinterpret_cast<const device half4*>(xr + k0);
      const float4 x0 = float4(xv[0]), x1 = float4(xv[1]), x2 = float4(xv[2]), x3 = float4(xv[3]);
      const float xs = dot(x0 + x1 + x2 + x3, float4(1.0f));
      const float4 p0 = x0 * kLkQ4Pre, p1 = x1 * kLkQ4Pre, p2 = x2 * kLkQ4Pre, p3 = x3 * kLkQ4Pre;
      const LkQ6hPre q6p = lk_q6h_pre(x0, x1, x2, x3);
      const float dq = lk_q6h_dot16(p0, p1, p2, p3, q6p, q + size_t(row) * (k / 256) * 160,
                                    reinterpret_cast<const device uchar*>(sc) + size_t(row) * (k / 8), k0);
      const float s6 = lk_q6k_s(reinterpret_cast<const device uchar*>(bi) + size_t(row) * (k / 256) * 20, k0);
      acc = fma(s6, dq - 32.0f * xs, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) red[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
      float a = 0.0f;
      for (uint j = 0; j < NSG; ++j) a += red[j];
      vals[i] = a;
      rowsOut[i] = row;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#define LK_Q6H_RESCORE(NSG)                                                                                         \
  template [[host_name("lk_q6h_cert_rescore_ks_" #NSG)]] [[kernel]] void lk_q6h_cert_rescore_ks<NSG>(              \
      const device half*, const device uchar*, const device half*, const device half*, const device uint*,           \
      const device uint*, device float*, device uint*, constant LkQ8CertParams&, uint, uint, uint, uint);
LK_Q6H_RESCORE(2)
LK_Q6H_RESCORE(3)
LK_Q6H_RESCORE(4)
LK_Q6H_RESCORE(6)
LK_Q6H_RESCORE(8)

// rmsnorm folded into the 8-bit K-split GEMV (B11, f16.q8_rms_gemv_fused; the f16 lk_f16o_rmsi_gemv_ks design): each
// lane accumulates x^2 and feeds xg = x * gamma to the group dots (s * dot(xg, q) + b * sum(xg)); the epilogue scales by
// r = rsqrt(ss / K + eps). No half-rounded normalized row, no separate rmsnorm dispatch. K % 64 == 0 (the host).
struct LkQ8RmsiParams {
  uint k, n;
  float eps;
};

template <uint NSG, uint NR, bool SWIGLU, uint BITS = 8>
[[kernel]] void lk_q8_rmsi_gemv_ks(const device half* x [[buffer(0)]], const device half* gam [[buffer(1)]],
                                   const device uchar* q [[buffer(2)]], const device half* sc [[buffer(3)]],
                                   const device half* bi [[buffer(4)]], device half* out [[buffer(5)]],
                                   constant LkQ8RmsiParams& p [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint NA = SWIGLU ? 2 * NR : NR;
  threadgroup float red[(NA + 1) * NSG];
  const uint k = p.k, n = p.n, groups = k / lk_qgs(BITS), row0 = tg * NR;
  uint rows[NA];
  float acc[NA];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) {
    const uint rr = min(row0 + r, n - 1);
    rows[r] = rr;
    if (SWIGLU) rows[NR + r] = n + rr;
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NA; ++r) acc[r] = 0.0f;
  float ss = 0.0f;
  for (uint k0 = (sg * 32 + lane) * 16; k0 < k; k0 += NSG * 512) {
    float4 xg[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 4; ++i) {
      const float4 xv = float4(*reinterpret_cast<const device half4*>(x + k0 + 4 * i));
      ss += dot(xv, xv);
      xg[i] = xv * float4(*reinterpret_cast<const device half4*>(gam + k0 + 4 * i));
    }
    const float xs = dot(xg[0] + xg[1] + xg[2] + xg[3], float4(1.0f));
    const uint gi = k0 / lk_qgs(BITS);
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NA; ++r) {
      float d;
      if (BITS == 88 || BITS == 84) {  // MX (lk_mx.h): exact raw halves, the group's power of two folded once
        half4 h0, h1, h2, h3;
        if (BITS == 88) {
          const uint4 w4 = *reinterpret_cast<const device uint4*>(q + size_t(rows[r]) * k + k0);
          h0 = lk_mx8_raw4(w4.x), h1 = lk_mx8_raw4(w4.y), h2 = lk_mx8_raw4(w4.z), h3 = lk_mx8_raw4(w4.w);
        } else {
          const uint2 w2 = *reinterpret_cast<const device uint2*>(q + size_t(rows[r]) * (k / 2) + k0 / 2);
          lk_mx4_raw8(w2.x, h0, h1);
          lk_mx4_raw8(w2.y, h2, h3);
        }
        d = (dot(xg[0], float4(h0)) + dot(xg[1], float4(h1))) + (dot(xg[2], float4(h2)) + dot(xg[3], float4(h3)));
        const uint e = reinterpret_cast<const device uchar*>(sc)[size_t(rows[r]) * groups + gi];
        acc[r] = fma(lk_mx_scale(e, BITS), d, acc[r]);
        continue;
      }
      if (BITS == 80) {
        const device char4* qr = reinterpret_cast<const device char4*>(q + size_t(rows[r]) * k + k0);
        d = (dot(xg[0], float4(qr[0])) + dot(xg[1], float4(qr[1]))) + (dot(xg[2], float4(qr[2])) + dot(xg[3], float4(qr[3])));
      } else {
        const device uchar4* qr = reinterpret_cast<const device uchar4*>(q + size_t(rows[r]) * k + k0);
        d = (dot(xg[0], float4(qr[0])) + dot(xg[1], float4(qr[1]))) + (dot(xg[2], float4(qr[2])) + dot(xg[3], float4(qr[3])));
      }
      const size_t si = size_t(rows[r]) * groups + gi;
      acc[r] = BITS == 80 ? fma(float(sc[si]), d, acc[r]) : fma(float(sc[si]), d, fma(float(bi[si]), xs, acc[r]));
    }
  }
  ss = simd_sum(ss);
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NA; ++r) acc[r] = simd_sum(acc[r]);
  if (lane == 0) {
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NA; ++r) red[r * NSG + sg] = acc[r];
    red[NA * NSG + sg] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0 || lane >= NR || row0 + lane >= n) return;
  float a = 0.0f, b = 0.0f, t = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < NSG; ++i) {
    a += red[lane * NSG + i];
    if (SWIGLU) b += red[(NR + lane) * NSG + i];
    t += red[NA * NSG + i];
  }
  const float rs = rsqrt(t / float(k) + p.eps);
  out[row0 + lane] = half(SWIGLU ? lko_silu_mul(a * rs, b * rs) : a * rs);
}
#define LK_Q8_RMSI_GEMV(NSG, NR)                                                                                     \
  template [[host_name("lk_q8_rmsi_gemv_ks_" #NSG "x" #NR)]] [[kernel]] void lk_q8_rmsi_gemv_ks<NSG, NR, false>(     \
      const device half*, const device half*, const device uchar*, const device half*, const device half*,          \
      device half*, constant LkQ8RmsiParams&, uint, uint, uint);                                                    \
  template [[host_name("lk_q8_rmsi_gemv_ks_" #NSG "x" #NR "_swiglu")]] [[kernel]] void                             \
  lk_q8_rmsi_gemv_ks<NSG, NR, true>(const device half*, const device half*, const device uchar*, const device half*,\
                                    const device half*, device half*, constant LkQ8RmsiParams&, uint, uint, uint);
// 4-bit rmsnorm-folded GEMV (C11; lk_q8_rmsi_gemv_ks's single pass with lk_q8_gemv_ks<.., 4, VPL>'s nibble dot): the
// lanes' x reads give the sum of squares, xg = x * gamma feeds the group dots, the epilogue scales by
// rsqrt(ss / K + eps). No normalized-row dispatch (the separate rmsnorm: 64 per 8B decode token).
template <uint NSG, uint NR, bool SWIGLU, uint VPL, uint BITS = 4, bool GELU = false>
[[kernel]] void lk_q4_rmsi_gemv_ks(const device half* x [[buffer(0)]], const device half* gam [[buffer(1)]],
                                   const device uchar* q [[buffer(2)]], const device half* sc [[buffer(3)]],
                                   const device half* bi [[buffer(4)]], device half* out [[buffer(5)]],
                                   constant LkQ8RmsiParams& p [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint NA = SWIGLU ? 2 * NR : NR, NV = VPL / 4;  // NV float4 of x per lane step
  threadgroup float red[(NA + 1) * NSG];
  const uint k = p.k, n = p.n, groups = k / lk_qgs(BITS), row0 = tg * NR;
  uint rows[NA];
  float acc[NA];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) {
    const uint rr = min(row0 + r, n - 1);
    rows[r] = rr;
    if (SWIGLU) rows[NR + r] = n + rr;
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NA; ++r) acc[r] = 0.0f;
  float ss = 0.0f;
  for (uint k0 = (sg * 32 + lane) * VPL; k0 < k; k0 += NSG * 32 * VPL) {
    float4 xp[NV];
    float4 xsum = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < NV; ++i) {
      const float4 xv = float4(*reinterpret_cast<const device half4*>(x + k0 + 4 * i));
      ss += dot(xv, xv);
      const float4 xg = xv * float4(*reinterpret_cast<const device half4*>(gam + k0 + 4 * i));
      xsum += xg;
      xp[i] = xg * kLkQ4Pre;
    }
    const float xs = dot(xsum, float4(1.0f));
    const uint gi = k0 / lk_qgs(BITS);
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NA; ++r) {
      const device uchar* qr = q + size_t(rows[r]) * (k / 2) + k0 / 2;
      float d;
      if (VPL == 32) {
        const uint4 w = *reinterpret_cast<const device uint4*>(qr);
        d = lk_q4_dot16(xp[0], xp[1], xp[2], xp[3], as_type<ushort4>(w.xy)) +
            lk_q4_dot16(xp[NV / 2], xp[NV / 2 + 1], xp[NV / 2 + 2], xp[NV / 2 + 3], as_type<ushort4>(w.zw));
      } else {
        d = lk_q4_dot16(xp[0], xp[1], xp[2], xp[3], *reinterpret_cast<const device ushort4*>(qr));
      }
      const size_t si = size_t(rows[r]) * groups + gi;
      acc[r] = BITS == 40 ? fma(float(sc[si]), fma(-8.0f, xs, d), acc[r]) : fma(float(sc[si]), d, fma(float(bi[si]), xs, acc[r]));
    }
  }
  ss = simd_sum(ss);
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NA; ++r) acc[r] = simd_sum(acc[r]);
  if (lane == 0) {
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NA; ++r) red[r * NSG + sg] = acc[r];
    red[NA * NSG + sg] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0 || lane >= NR || row0 + lane >= n) return;
  float a = 0.0f, b = 0.0f, t = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < NSG; ++i) {
    a += red[lane * NSG + i];
    if (SWIGLU) b += red[(NR + lane) * NSG + i];
    t += red[NA * NSG + i];
  }
  const float rs = rsqrt(t / float(k) + p.eps);
  out[row0 + lane] = half(SWIGLU ? lko_glu<GELU>(a * rs, b * rs) : a * rs);
}
#define LK_Q4_RMSI_GEMV(NSG, NR, VPL, SFX)                                                                           \
  template [[host_name("lk_q4_rmsi_gemv_ks_" #NSG "x" #NR SFX)]] [[kernel]] void                                     \
  lk_q4_rmsi_gemv_ks<NSG, NR, false, VPL>(const device half*, const device half*, const device uchar*,              \
                                          const device half*, const device half*, device half*,                     \
                                          constant LkQ8RmsiParams&, uint, uint, uint);                              \
  template [[host_name("lk_q4_rmsi_gemv_ks_" #NSG "x" #NR SFX "_swiglu")]] [[kernel]] void                          \
  lk_q4_rmsi_gemv_ks<NSG, NR, true, VPL>(const device half*, const device half*, const device uchar*,               \
                                         const device half*, const device half*, device half*,                      \
                                         constant LkQ8RmsiParams&, uint, uint, uint);
LK_Q4_RMSI_GEMV(4, 4, 16, "")
LK_Q4_RMSI_GEMV(4, 2, 32, "v32")
LK_Q4_RMSI_GEMV(4, 2, 16, "")
LK_Q4_RMSI_GEMV(2, 4, 16, "")
LK_Q4_RMSI_GEMV(8, 2, 32, "v32")
LK_Q4_RMSI_GEMV(4, 4, 32, "v32")
// Q4_0 (BITS 40, the Gemma 4 port): lk_q40_gemv_ks_* [v32] (+ _geglu: GeGLU on [gate ; up]), lk_q40_rmsi_gemv_ks_*
#define LK_Q40_GEMV(NSG, NR, VPL, SFX)                                                                               \
  template [[host_name("lk_q40_gemv_ks_" #NSG "x" #NR SFX)]] [[kernel]] void                                         \
  lk_q8_gemv_ks<NSG, NR, false, half, 40, VPL>(const device half*, const device uchar*, const device half*,         \
                                               const device half*, device half*, const device half*,                \
                                               constant LkQ8GemvParams&, uint, uint, uint);                         \
  template [[host_name("lk_q40_gemv_ks_" #NSG "x" #NR SFX "_geglu")]] [[kernel]] void                                \
  lk_q8_gemv_ks<NSG, NR, true, half, 40, VPL, false, true>(const device half*, const device uchar*,                 \
                                                           const device half*, const device half*, device half*,    \
                                                           const device half*, constant LkQ8GemvParams&, uint,      \
                                                           uint, uint);                                             \
  template [[host_name("lk_q40_rmsi_gemv_ks_" #NSG "x" #NR SFX)]] [[kernel]] void                                    \
  lk_q4_rmsi_gemv_ks<NSG, NR, false, VPL, 40>(const device half*, const device half*, const device uchar*,          \
                                              const device half*, const device half*, device half*,                 \
                                              constant LkQ8RmsiParams&, uint, uint, uint);                          \
  template [[host_name("lk_q40_rmsi_gemv_ks_" #NSG "x" #NR SFX "_geglu")]] [[kernel]] void                           \
  lk_q4_rmsi_gemv_ks<NSG, NR, true, VPL, 40, true>(const device half*, const device half*, const device uchar*,     \
                                                   const device half*, const device half*, device half*,            \
                                                   constant LkQ8RmsiParams&, uint, uint, uint);
LK_Q40_GEMV(4, 4, 16, "")
LK_Q40_GEMV(4, 2, 16, "")
LK_Q40_GEMV(2, 4, 16, "")
LK_Q40_GEMV(8, 1, 16, "")
LK_Q40_GEMV(4, 8, 16, "")
LK_Q40_GEMV(4, 2, 32, "v32")
LK_Q40_GEMV(8, 2, 32, "v32")
LK_Q40_GEMV(4, 4, 32, "v32")
LK_Q40_GEMV(2, 4, 32, "v32")
LK_Q40_GEMV(4, 8, 32, "v32")
// HX: the subnormal decode (lk_q40_sn2_acc8), VPL 16 only
#define LK_Q40_GEMV_SN(NSG, NR)                                                                                      \
  template [[host_name("lk_q40_gemv_ks_" #NSG "x" #NR "s")]] [[kernel]] void                                         \
  lk_q8_gemv_ks<NSG, NR, false, half, 40, 16, false, false, true>(const device half*, const device uchar*,             \
                                                               const device half*, const device half*,              \
                                                               device half*, const device half*,                    \
                                                               constant LkQ8GemvParams&, uint, uint, uint);         \
  template [[host_name("lk_q40_gemv_ks_" #NSG "x" #NR "s_geglu")]] [[kernel]] void                                   \
  lk_q8_gemv_ks<NSG, NR, true, half, 40, 16, false, true, true>(const device half*, const device uchar*,               \
                                                             const device half*, const device half*,                \
                                                             device half*, const device half*,                      \
                                                             constant LkQ8GemvParams&, uint, uint, uint);
LK_Q40_GEMV_SN(4, 4)
LK_Q40_GEMV_SN(4, 2)
LK_Q40_GEMV_SN(8, 1)
LK_Q40_GEMV_SN(4, 8)
// the tied LM head (f32 out)
template [[host_name("lk_q40_gemv_ks_4x4v32_f32")]] [[kernel]] void lk_q8_gemv_ks<4, 4, false, float, 40, 32>(
    const device half*, const device uchar*, const device half*, const device half*, device float*,
    const device half*, constant LkQ8GemvParams&, uint, uint, uint);
// the tied LM head with the subnormal two-chain decode (2026-12-17)
template [[host_name("lk_q40_gemv_ks_4x4s_f32")]] [[kernel]] void lk_q8_gemv_ks<4, 4, false, float, 40, 16, false, false, true>(
    const device half*, const device uchar*, const device half*, const device half*, device float*,
    const device half*, constant LkQ8GemvParams&, uint, uint, uint);
template [[host_name("lk_q40_gemv_ks_4x4_f32")]] [[kernel]] void lk_q8_gemv_ks<4, 4, false, float, 40, 16>(
    const device half*, const device uchar*, const device half*, const device half*, device float*,
    const device half*, constant LkQ8GemvParams&, uint, uint, uint);
LK_Q8_RMSI_GEMV(8, 1)
LK_Q8_RMSI_GEMV(4, 1)
LK_Q8_RMSI_GEMV(4, 2)
LK_Q8_RMSI_GEMV(8, 2)
LK_Q8_RMSI_GEMV(2, 4)
LK_Q8_RMSI_GEMV(4, 4)
// Q8_0 (BITS 80): lk_q80_gemv_ks_* / lk_q80_rmsi_gemv_ks_* (the f16.q80_gemv shapes)
#define LK_Q80_GEMV(NSG, NR)                                                                                         \
  template [[host_name("lk_q80_gemv_ks_" #NSG "x" #NR)]] [[kernel]] void lk_q8_gemv_ks<NSG, NR, false, half, 80>(     \
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkQ8GemvParams&, uint, uint, uint);                                              \
  template [[host_name("lk_q80_gemv_ks_" #NSG "x" #NR "_swiglu")]] [[kernel]] void                                   \
  lk_q8_gemv_ks<NSG, NR, true, half, 80>(const device half*, const device uchar*, const device half*,               \
                                         const device half*, device half*, const device half*,                      \
                                         constant LkQ8GemvParams&, uint, uint, uint);                               \
  template [[host_name("lk_q80_rmsi_gemv_ks_" #NSG "x" #NR)]] [[kernel]] void                                        \
  lk_q8_rmsi_gemv_ks<NSG, NR, false, 80>(const device half*, const device half*, const device uchar*,               \
                                         const device half*, const device half*, device half*,                      \
                                         constant LkQ8RmsiParams&, uint, uint, uint);                               \
  template [[host_name("lk_q80_rmsi_gemv_ks_" #NSG "x" #NR "_swiglu")]] [[kernel]] void                              \
  lk_q8_rmsi_gemv_ks<NSG, NR, true, 80>(const device half*, const device half*, const device uchar*,                \
                                        const device half*, const device half*, device half*,                       \
                                        constant LkQ8RmsiParams&, uint, uint, uint);
#define LK_Q80_GEMV_SN(NSG, NR)                                                                                      \
  template [[host_name("lk_q80_gemv_ks_" #NSG "x" #NR "s")]] [[kernel]] void                                         \
  lk_q8_gemv_ks<NSG, NR, false, half, 80, 16, false, false, true>(const device half*, const device uchar*,             \
                                                               const device half*, const device half*,              \
                                                               device half*, const device half*,                    \
                                                               constant LkQ8GemvParams&, uint, uint, uint);         \
  template [[host_name("lk_q80_gemv_ks_" #NSG "x" #NR "s_swiglu")]] [[kernel]] void                                  \
  lk_q8_gemv_ks<NSG, NR, true, half, 80, 16, false, false, true>(const device half*, const device uchar*,              \
                                                              const device half*, const device half*,               \
                                                              device half*, const device half*,                     \
                                                              constant LkQ8GemvParams&, uint, uint, uint);
LK_Q80_GEMV_SN(8, 1)
LK_Q80_GEMV_SN(4, 2)
LK_Q80_GEMV_SN(4, 4)
LK_Q80_GEMV_SN(2, 4)
LK_Q80_GEMV_SN(2, 8)
LK_Q80_GEMV_SN(1, 8)
LK_Q80_GEMV_SN(2, 2)
LK_Q80_GEMV(8, 1)
LK_Q80_GEMV(4, 1)
LK_Q80_GEMV(4, 2)
LK_Q80_GEMV(8, 2)
LK_Q80_GEMV(2, 4)
LK_Q80_GEMV(4, 4)
// MX (BITS 88 / 84): lk_mx8_gemv_ks_* / lk_mx4_gemv_ks_*[v32] (+ _swiglu), heads _f32 (f16.mx8_gemv / f16.mx4_gemv)
#define LK_MX_GEMV(P, B, NSG, NR, VPL, SFX)                                                                          \
  template [[host_name("lk_" #P "_gemv_ks_" #NSG "x" #NR SFX)]] [[kernel]] void                                      \
  lk_q8_gemv_ks<NSG, NR, false, half, B, VPL>(const device half*, const device uchar*, const device half*,           \
                                             const device half*, device half*, const device half*,                   \
                                             constant LkQ8GemvParams&, uint, uint, uint);                            \
  template [[host_name("lk_" #P "_gemv_ks_" #NSG "x" #NR SFX "_swiglu")]] [[kernel]] void                            \
  lk_q8_gemv_ks<NSG, NR, true, half, B, VPL>(const device half*, const device uchar*, const device half*,            \
                                            const device half*, device half*, const device half*,                    \
                                            constant LkQ8GemvParams&, uint, uint, uint);                             \
  template [[host_name("lk_" #P "_gemv_ks_" #NSG "x" #NR SFX "_f32")]] [[kernel]] void                               \
  lk_q8_gemv_ks<NSG, NR, false, float, B, VPL>(const device half*, const device uchar*, const device half*,          \
                                              const device half*, device float*, const device half*,                 \
                                              constant LkQ8GemvParams&, uint, uint, uint);
LK_MX_GEMV(mx8, 88, 8, 1, 16, "")
LK_MX_GEMV(mx8, 88, 4, 1, 16, "")
LK_MX_GEMV(mx8, 88, 4, 2, 16, "")
LK_MX_GEMV(mx8, 88, 8, 2, 16, "")
LK_MX_GEMV(mx8, 88, 2, 4, 16, "")
LK_MX_GEMV(mx8, 88, 4, 4, 16, "")
LK_MX_GEMV(mx8, 88, 3, 4, 16, "")
LK_MX_GEMV(mx4, 84, 4, 4, 16, "")
LK_MX_GEMV(mx4, 84, 4, 2, 16, "")
LK_MX_GEMV(mx4, 84, 8, 2, 16, "")
LK_MX_GEMV(mx4, 84, 2, 4, 16, "")
LK_MX_GEMV(mx4, 84, 8, 1, 16, "")
LK_MX_GEMV(mx4, 84, 3, 4, 16, "")
LK_MX_GEMV(mx4, 84, 4, 4, 32, "v32")
LK_MX_GEMV(mx4, 84, 4, 2, 32, "v32")
LK_MX_GEMV(mx4, 84, 8, 2, 32, "v32")
LK_MX_GEMV(mx4, 84, 3, 4, 32, "v32")
// the rmsnorm-folded MX GEMVs (f16.mx_rms_gemv_fused): lk_mx8_rmsi_gemv_ks_* / lk_mx4_rmsi_gemv_ks_* (16 values per lane)
#define LK_MX_RMSI(P, B, NSG, NR)                                                                                    \
  template [[host_name("lk_" #P "_rmsi_gemv_ks_" #NSG "x" #NR)]] [[kernel]] void                                    \
  lk_q8_rmsi_gemv_ks<NSG, NR, false, B>(const device half*, const device half*, const device uchar*,                \
                                        const device half*, const device half*, device half*,                       \
                                        constant LkQ8RmsiParams&, uint, uint, uint);                                \
  template [[host_name("lk_" #P "_rmsi_gemv_ks_" #NSG "x" #NR "_swiglu")]] [[kernel]] void                          \
  lk_q8_rmsi_gemv_ks<NSG, NR, true, B>(const device half*, const device half*, const device uchar*,                 \
                                       const device half*, const device half*, device half*,                        \
                                       constant LkQ8RmsiParams&, uint, uint, uint);
LK_MX_RMSI(mx8, 88, 8, 1)
LK_MX_RMSI(mx8, 88, 4, 1)
LK_MX_RMSI(mx8, 88, 4, 2)
LK_MX_RMSI(mx8, 88, 8, 2)
LK_MX_RMSI(mx8, 88, 2, 4)
LK_MX_RMSI(mx8, 88, 4, 4)
LK_MX_RMSI(mx8, 88, 3, 4)
LK_MX_RMSI(mx4, 84, 4, 4)
LK_MX_RMSI(mx4, 84, 4, 2)
LK_MX_RMSI(mx4, 84, 8, 2)
LK_MX_RMSI(mx4, 84, 2, 4)
LK_MX_RMSI(mx4, 84, 8, 1)
LK_MX_RMSI(mx4, 84, 3, 4)
// Decode qkv of the GGUF K-quant ports in ONE dispatch (F11 2026-11-28): rmsnorm folded (lk_q8_rmsi_gemv_ks's
// arithmetic: out = rsqrt(ss / K + eps) * sum(w (x g))), rows [0, n1) from a Q4_K weight (q1, a1), rows [n1, n1 + n2)
// from the second weight (V = 6: Q6_K q2 / h2 / m2; V = 4: Q4_K q2 / meta in slot 5; n2 = 0: one Q4_K qkv), written
// straight into qkv [1, n1 + n2]: replaces rmsnorm + two GEMVs + concat_cols (14 of the 3B's layers have v in Q6_K).
// n1 % NR == 0 (each threadgroup in one segment). 16 values per lane and step.
struct LkQkvRmsiParams {
  uint k, n1, n2;
  float eps;
};
template <uint NSG, uint NR, uint V>
[[kernel]] void lk_qkv_rmsi_gemv(const device half* x [[buffer(0)]], const device half* gam [[buffer(1)]],
                                 const device uchar* q1 [[buffer(2)]], const device uchar* a1 [[buffer(3)]],
                                 const device uchar* q2 [[buffer(4)]], const device uchar* b2 [[buffer(5)]],
                                 const device uchar* c2 [[buffer(6)]], device half* out [[buffer(7)]],
                                 constant LkQkvRmsiParams& p [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[(NR + 1) * NSG];
  const uint k = p.k, n = p.n1 + p.n2, row0 = tg * NR;
  const bool s2 = row0 >= p.n1;
  const bool q6 = s2 && V == 6;
  const device uchar* q = s2 ? q2 : q1;
  const device uchar* am = s2 ? b2 : a1;  // Q4_K meta (seg 1, or seg 2 with V = 4); Q6_K: the high-bit plane
  uint rows[NR];
  float acc[NR];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) {
    rows[r] = min(row0 + r, n - 1) - (s2 ? p.n1 : 0u);
    acc[r] = 0.0f;
  }
  float ss = 0.0f;
  for (uint k0 = (sg * 32 + lane) * 16; k0 < k; k0 += NSG * 512) {
    float4 xg[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 4; ++i) {
      const float4 xv = float4(*reinterpret_cast<const device half4*>(x + k0 + 4 * i));
      ss += dot(xv, xv);
      xg[i] = xv * float4(*reinterpret_cast<const device half4*>(gam + k0 + 4 * i));
    }
    const float xs = dot(xg[0] + xg[1] + xg[2] + xg[3], float4(1.0f));
    const float4 p0 = xg[0] * kLkQ4Pre, p1 = xg[1] * kLkQ4Pre, p2 = xg[2] * kLkQ4Pre, p3 = xg[3] * kLkQ4Pre;
    if (!q6) {
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < NR; ++r) {
        const float dl = lk_q4_dot16(p0, p1, p2, p3, *reinterpret_cast<const device ushort4*>(q + size_t(rows[r]) * (k / 2) + k0 / 2));
        const float2 so = lk_q4k_so(am + size_t(rows[r]) * lk_q4k_meta_row(k), k0);
        acc[r] = fma(so.x, dl, fma(-so.y, xs, acc[r]));
      }
    } else {
      float4 hp[4];
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 4; ++i) {
        const float e = 16.0f / float(1u << (8 * i));
        hp[i] = xg[i] * float4(e, e * 0.25f, e * 0.0625f, e * 0.015625f);
      }
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < NR; ++r) {
        const float dl = lk_q4_dot16(p0, p1, p2, p3, *reinterpret_cast<const device ushort4*>(q + size_t(rows[r]) * (k / 2) + k0 / 2));
        const uint h = *reinterpret_cast<const device uint*>(am + size_t(rows[r]) * (k / 4) + k0 / 4);
        float dh = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 4; ++i) {
          const uint b = 8 * i;
          dh += dot(hp[i], float4(h & (3u << b), h & (12u << b), h & (48u << b), h & (192u << b)));
        }
        acc[r] = fma(lk_q6k_s(c2 + size_t(rows[r]) * (k / 256) * 20, k0), dl + dh - 32.0f * xs, acc[r]);
      }
    }
  }
  ss = simd_sum(ss);
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) acc[r] = simd_sum(acc[r]);
  if (lane == 0) {
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NR; ++r) red[r * NSG + sg] = acc[r];
    red[NR * NSG + sg] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0 || lane >= NR || row0 + lane >= n) return;
  float a = 0.0f, t = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < NSG; ++i) {
    a += red[lane * NSG + i];
    t += red[NR * NSG + i];
  }
  out[row0 + lane] = half(a * rsqrt(t / float(k) + p.eps));
}
#define LK_QKV_RMSI(NSG, NR, V)                                                                                      \
  template [[host_name("lk_qkv_rmsi_gemv_" #NSG "x" #NR "_v" #V)]] [[kernel]] void lk_qkv_rmsi_gemv<NSG, NR, V>(    \
      const device half*, const device half*, const device uchar*, const device uchar*, const device uchar*,        \
      const device uchar*, const device uchar*, device half*, constant LkQkvRmsiParams&, uint, uint, uint);
LK_QKV_RMSI(4, 4, 4)
LK_QKV_RMSI(4, 4, 6)
LK_QKV_RMSI(4, 2, 4)
LK_QKV_RMSI(4, 2, 6)
LK_QKV_RMSI(8, 2, 4)
LK_QKV_RMSI(8, 2, 6)
// Q4_K / Q6_K (BITS 41 / 61): lk_q4k_* / lk_q6k_* GEMVs
#define LK_QK_GEMV(P, B, NSG, NR)                                                                                    \
  template [[host_name("lk_" #P "_gemv_ks_" #NSG "x" #NR)]] [[kernel]] void lk_q8_gemv_ks<NSG, NR, false, half, B>(  \
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkQ8GemvParams&, uint, uint, uint);                                              \
  template [[host_name("lk_" #P "_gemv_ks_" #NSG "x" #NR "_swiglu")]] [[kernel]] void                                \
  lk_q8_gemv_ks<NSG, NR, true, half, B>(const device half*, const device uchar*, const device half*,                \
                                        const device half*, device half*, const device half*,                       \
                                        constant LkQ8GemvParams&, uint, uint, uint);
LK_QK_GEMV(q4k, 41, 8, 1)
LK_QK_GEMV(q4k, 41, 4, 2)
LK_QK_GEMV(q4k, 41, 4, 4)
LK_QK_GEMV(q4k, 41, 2, 4)
LK_QK_GEMV(q4k, 41, 8, 2)
LK_QK_GEMV(q4k, 41, 4, 1)
#define LK_Q4K_GEMV32(NSG, NR)                                                                                       \
  template [[host_name("lk_q4k_gemv_ks_" #NSG "x" #NR "v32")]] [[kernel]] void                                       \
  lk_q8_gemv_ks<NSG, NR, false, half, 41, 32>(const device half*, const device uchar*, const device half*,            \
                                              const device half*, device half*, const device half*,                  \
                                              constant LkQ8GemvParams&, uint, uint, uint);                           \
  template [[host_name("lk_q4k_gemv_ks_" #NSG "x" #NR "v32_swiglu")]] [[kernel]] void                                \
  lk_q8_gemv_ks<NSG, NR, true, half, 41, 32>(const device half*, const device uchar*, const device half*,             \
                                             const device half*, device half*, const device half*,                   \
                                             constant LkQ8GemvParams&, uint, uint, uint);
LK_Q4K_GEMV32(4, 4)  // F11: 32 values (one Q4_K sub-block, 16 bytes) per lane per row and step
LK_Q4K_GEMV32(4, 2)
LK_Q4K_GEMV32(2, 4)
LK_Q4K_GEMV32(8, 2)
LK_Q4K_GEMV32(3, 4)
LK_Q4K_GEMV32(7, 2)
LK_Q4K_GEMV32(7, 1)
#define LK_Q5K_GEMV_SN(NSG, NR)                                                                                      \
  template [[host_name("lk_q5k_gemv_ks_" #NSG "x" #NR "s")]] [[kernel]] void                                         \
  lk_q8_gemv_ks<NSG, NR, false, half, 51, 16, false, false, true>(const device half*, const device uchar*,             \
                                                               const device half*, const device half*,              \
                                                               device half*, const device half*,                    \
                                                               constant LkQ8GemvParams&, uint, uint, uint);         \
  template [[host_name("lk_q5k_gemv_ks_" #NSG "x" #NR "s_swiglu")]] [[kernel]] void                                  \
  lk_q8_gemv_ks<NSG, NR, true, half, 51, 16, false, false, true>(const device half*, const device uchar*,              \
                                                              const device half*, const device half*,               \
                                                              device half*, const device half*,                     \
                                                              constant LkQ8GemvParams&, uint, uint, uint);
#define LK_Q6K_GEMV_SN(NSG, NR)                                                                                      \
  template [[host_name("lk_q6k_gemv_ks_" #NSG "x" #NR "s")]] [[kernel]] void                                         \
  lk_q8_gemv_ks<NSG, NR, false, half, 61, 16, false, false, true>(const device half*, const device uchar*,             \
                                                               const device half*, const device half*,              \
                                                               device half*, const device half*,                    \
                                                               constant LkQ8GemvParams&, uint, uint, uint);         \
  template [[host_name("lk_q6k_gemv_ks_" #NSG "x" #NR "s_swiglu")]] [[kernel]] void                                  \
  lk_q8_gemv_ks<NSG, NR, true, half, 61, 16, false, false, true>(const device half*, const device uchar*,              \
                                                              const device half*, const device half*,               \
                                                              device half*, const device half*,                     \
                                                              constant LkQ8GemvParams&, uint, uint, uint);
#define LK_Q4K_GEMV_SN(NSG, NR)                                                                                      \
  template [[host_name("lk_q4k_gemv_ks_" #NSG "x" #NR "s")]] [[kernel]] void                                         \
  lk_q8_gemv_ks<NSG, NR, false, half, 41, 16, false, false, true>(const device half*, const device uchar*,             \
                                                               const device half*, const device half*,              \
                                                               device half*, const device half*,                    \
                                                               constant LkQ8GemvParams&, uint, uint, uint);         \
  template [[host_name("lk_q4k_gemv_ks_" #NSG "x" #NR "s_swiglu")]] [[kernel]] void                                  \
  lk_q8_gemv_ks<NSG, NR, true, half, 41, 16, false, false, true>(const device half*, const device uchar*,              \
                                                              const device half*, const device half*,               \
                                                              device half*, const device half*,                     \
                                                              constant LkQ8GemvParams&, uint, uint, uint);
// Q4_K subnormal decode (HX, 2026-12-17)
LK_Q4K_GEMV_SN(8, 1)
LK_Q4K_GEMV_SN(4, 2)
LK_Q4K_GEMV_SN(4, 4)
LK_Q4K_GEMV_SN(2, 4)
LK_Q4K_GEMV_SN(8, 2)
LK_Q4K_GEMV_SN(4, 1)
// Q6_K subnormal decode (HX, 2026-12-17)
LK_Q6K_GEMV_SN(8, 1)
LK_Q6K_GEMV_SN(4, 2)
LK_Q6K_GEMV_SN(4, 4)
LK_Q6K_GEMV_SN(2, 4)
LK_Q6K_GEMV_SN(8, 2)
LK_Q6K_GEMV_SN(4, 1)
// Q5_K subnormal decode (HX, 2026-12-17: the mask + convert decode is issue-bound, 271 GB/s at M = 1)
LK_Q5K_GEMV_SN(8, 1)
LK_Q5K_GEMV_SN(4, 2)
LK_Q5K_GEMV_SN(4, 4)
LK_Q5K_GEMV_SN(2, 4)
LK_Q5K_GEMV_SN(8, 2)
LK_Q5K_GEMV_SN(4, 1)
#define LK_Q5K_GEMV_SN32(NSG, NR)                                                                                    \
  template [[host_name("lk_q5k_gemv_ks_" #NSG "x" #NR "v32s")]] [[kernel]] void                                      \
  lk_q8_gemv_ks<NSG, NR, false, half, 51, 32, false, false, true>(const device half*, const device uchar*,             \
                                                               const device half*, const device half*,              \
                                                               device half*, const device half*,                    \
                                                               constant LkQ8GemvParams&, uint, uint, uint);         \
  template [[host_name("lk_q5k_gemv_ks_" #NSG "x" #NR "v32s_swiglu")]] [[kernel]] void                               \
  lk_q8_gemv_ks<NSG, NR, true, half, 51, 32, false, false, true>(const device half*, const device uchar*,              \
                                                              const device half*, const device half*,               \
                                                              device half*, const device half*,                     \
                                                              constant LkQ8GemvParams&, uint, uint, uint);
// Q5_K subnormal decode, 32 values per lane (2026-12-19)
LK_Q5K_GEMV_SN32(4, 4)
LK_Q5K_GEMV_SN32(4, 2)
LK_Q5K_GEMV_SN32(5, 4)
LK_Q5K_GEMV_SN32(6, 4)
LK_Q5K_GEMV_SN32(8, 2)
LK_QK_GEMV(q5k, 51, 8, 1)  // Q5_K (the Qwen3.8 UD-Q5_K_M port): the Q4_K shapes
LK_QK_GEMV(q5k, 51, 4, 2)
LK_QK_GEMV(q5k, 51, 4, 4)
LK_QK_GEMV(q5k, 51, 2, 4)
LK_QK_GEMV(q5k, 51, 8, 2)
LK_QK_GEMV(q5k, 51, 4, 1)
LK_QK_GEMV(q6k, 61, 8, 1)
LK_QK_GEMV(q6k, 61, 4, 2)
LK_QK_GEMV(q6k, 61, 4, 4)
LK_QK_GEMV(q6k, 61, 2, 4)
LK_QK_GEMV(q6k, 61, 8, 2)
LK_QK_GEMV(q6k, 61, 4, 1)
template [[host_name("lk_q4k_gemv_ks_8x1_f32")]] [[kernel]] void lk_q8_gemv_ks<8, 1, false, float, 41>(
    const device half*, const device uchar*, const device half*, const device half*, device float*,
    const device half*, constant LkQ8GemvParams&, uint, uint, uint);
template [[host_name("lk_q6k_gemv_ks_8x1_f32")]] [[kernel]] void lk_q8_gemv_ks<8, 1, false, float, 61>(
    const device half*, const device uchar*, const device half*, const device half*, device float*,
    const device half*, constant LkQ8GemvParams&, uint, uint, uint);
#define LK_QK_HEAD(P, B, NSG, NR)                                                                                    \
  template [[host_name("lk_" #P "_gemv_ks_" #NSG "x" #NR "_f32")]] [[kernel]] void lk_q8_gemv_ks<NSG, NR, false, float, B>(\
      const device half*, const device uchar*, const device half*, const device half*, device float*,               \
      const device half*, constant LkQ8GemvParams&, uint, uint, uint);
// the subnormal-decode GEMV (lk_<P>_gemv_ks_<NSG>x<NR>s) with float logits: f16.qk_head_gemv "<SG>x<R>s" (2026-12-18)
#define LK_QK_HEAD_SN(P, B, NSG, NR)                                                                                 \
  template [[host_name("lk_" #P "_gemv_ks_" #NSG "x" #NR "s_f32")]] [[kernel]] void                                  \
  lk_q8_gemv_ks<NSG, NR, false, float, B, 16, false, false, true>(const device half*, const device uchar*,           \
                                                                const device half*, const device half*,            \
                                                                device float*, const device half*,                 \
                                                                constant LkQ8GemvParams&, uint, uint, uint);
LK_QK_HEAD_SN(q6k, 61, 4, 4)
LK_QK_HEAD_SN(q6k, 61, 8, 2)
LK_QK_HEAD_SN(q6k, 61, 4, 2)
LK_QK_HEAD_SN(q6k, 61, 8, 1)
LK_QK_HEAD_SN(q6k, 61, 2, 4)
LK_QK_HEAD_SN(q4k, 41, 4, 4)
// F11 2026-11-28: K = 3072 (the 3B head) is 6 steps of 512 per row: 3 / 6 simdgroups split it evenly (4x4: 2/2/1/1)
LK_QK_HEAD(q6k, 61, 3, 4)
LK_QK_HEAD(q6k, 61, 6, 2)
LK_QK_HEAD(q6k, 61, 3, 2)
LK_QK_HEAD(q6k, 61, 2, 4)
LK_QK_HEAD(q6k, 61, 8, 2)
LK_QK_HEAD(q6h, 62, 4, 4)
LK_QK_HEAD(q6h, 62, 3, 4)
LK_QK_HEAD(q6h, 62, 6, 2)
LK_QK_HEAD(q6h, 62, 3, 2)
LK_QK_HEAD(q6h, 62, 2, 4)
LK_QK_HEAD(q6h, 62, 8, 2)
LK_QK_HEAD(q4k, 41, 3, 4)
LK_QK_HEAD(q4k, 41, 6, 2)
LK_QK_HEAD(q4k, 41, 3, 2)
LK_QK_HEAD(q4k, 41, 2, 4)
LK_QK_HEAD(q4k, 41, 8, 2)
LK_QK_GEMV(q6k, 61, 3, 4)
LK_QK_GEMV(q6k, 61, 6, 2)
LK_QK_GEMV(q6k, 61, 3, 2)
template [[host_name("lk_q4k_gemv_ks_4x4_f32")]] [[kernel]] void lk_q8_gemv_ks<4, 4, false, float, 41>(
    const device half*, const device uchar*, const device half*, const device half*, device float*,
    const device half*, constant LkQ8GemvParams&, uint, uint, uint);
template [[host_name("lk_q6k_gemv_ks_4x4_f32")]] [[kernel]] void lk_q8_gemv_ks<4, 4, false, float, 61>(
    const device half*, const device uchar*, const device half*, const device half*, device float*,
    const device half*, constant LkQ8GemvParams&, uint, uint, uint);
template [[host_name("lk_q80_gemv_ks_8x1_f32")]] [[kernel]] void lk_q8_gemv_ks<8, 1, false, float, 80>(
    const device half*, const device uchar*, const device half*, const device half*, device float*,
    const device half*, constant LkQ8GemvParams&, uint, uint, uint);
template [[host_name("lk_q80_gemv_ks_4x2_f32")]] [[kernel]] void lk_q8_gemv_ks<4, 2, false, float, 80>(
    const device half*, const device uchar*, const device half*, const device half*, device float*,
    const device half*, constant LkQ8GemvParams&, uint, uint, uint);

#define LK_Q4_GEMV(NSG, NR)                                                                                          \
  template [[host_name("lk_q4_gemv_ks_" #NSG "x" #NR)]] [[kernel]] void lk_q8_gemv_ks<NSG, NR, false, half, 4>(       \
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkQ8GemvParams&, uint, uint, uint);                                              \
  template [[host_name("lk_q4_gemv_ks_" #NSG "x" #NR "_swiglu")]] [[kernel]] void lk_q8_gemv_ks<NSG, NR, true, half, 4>(\
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkQ8GemvParams&, uint, uint, uint);
LK_Q4_GEMV(8, 1)
LK_Q4_GEMV(4, 1)
LK_Q4_GEMV(4, 2)
LK_Q4_GEMV(8, 2)
LK_Q4_GEMV(2, 4)
LK_Q4_GEMV(4, 4)
LK_Q4_GEMV(8, 4)  // C11: wider 4-bit shapes (8 B per lane per row: rows keep the bytes in flight; MLX / llama.cpp: 4 rows)
LK_Q4_GEMV(4, 8)
LK_Q4_GEMV(2, 8)
LK_Q4_GEMV(3, 4)  // C11: 3 x 512 = 1536 values per pass: K = 3072 (the 3B) in exactly 2 passes (4x4: 1.5)
#define LK_Q4_GEMV32(NSG, NR)                                                                                        \
  template [[host_name("lk_q4_gemv_ks_" #NSG "x" #NR "v32")]] [[kernel]] void                                        \
  lk_q8_gemv_ks<NSG, NR, false, half, 4, 32>(const device half*, const device uchar*, const device half*,             \
                                             const device half*, device half*, const device half*,                   \
                                             constant LkQ8GemvParams&, uint, uint, uint);                            \
  template [[host_name("lk_q4_gemv_ks_" #NSG "x" #NR "v32_swiglu")]] [[kernel]] void                                 \
  lk_q8_gemv_ks<NSG, NR, true, half, 4, 32>(const device half*, const device uchar*, const device half*,              \
                                            const device half*, device half*, const device half*,                    \
                                            constant LkQ8GemvParams&, uint, uint, uint);
LK_Q4_GEMV32(4, 4)  // C11: 32 values (16 bytes) per lane per row and step
LK_Q4_GEMV32(4, 2)
LK_Q4_GEMV32(2, 4)
LK_Q4_GEMV32(8, 2)
LK_Q4_GEMV32(3, 4)
LK_Q4_GEMV32(7, 2)  // C11: K = 14336 (the 8B's down) = 7 x 2048: exactly 2 passes at 32 values per lane
LK_Q4_GEMV32(7, 1)
LK_Q4_GEMV(7, 2)    // 7 x 512 = 3584: 4 passes of 16 values
template [[host_name("lk_q4_gemv_ks_8x1_f32")]] [[kernel]] void lk_q8_gemv_ks<8, 1, false, float, 4>(
    const device half*, const device uchar*, const device half*, const device half*, device float*,
    const device half*, constant LkQ8GemvParams&, uint, uint, uint);
template [[host_name("lk_q4_gemv_ks_4x4_f32")]] [[kernel]] void lk_q8_gemv_ks<4, 4, false, float, 4>(
    const device half*, const device uchar*, const device half*, const device half*, device float*,
    const device half*, constant LkQ8GemvParams&, uint, uint, uint);

// f32 logits for the LM head (lm_head_last_q8_opt: the caller contract's f32 [1, V])
template [[host_name("lk_q8_gemv_ks_8x1_f32")]] [[kernel]] void lk_q8_gemv_ks<8, 1, false, float>(
    const device half*, const device uchar*, const device half*, const device half*, device float*,
    const device half*, constant LkQ8GemvParams&, uint, uint, uint);
template [[host_name("lk_q8_gemv_ks_4x2_f32")]] [[kernel]] void lk_q8_gemv_ks<4, 2, false, float>(
    const device half*, const device uchar*, const device half*, const device half*, device float*,
    const device half*, constant LkQ8GemvParams&, uint, uint, uint);

// 8-bit embedding: out[i] = s * q + b of row ids[i] (ids validated on the CPU; an out-of-range id reads row 0).
// Grid (d, t).
struct LkQ8EmbParams {
  uint t, d, v;
};
[[kernel]] void lk_q8_embedding(const device long* ids [[buffer(0)]], const device uchar* q [[buffer(1)]],
                                const device half* sc [[buffer(2)]], const device half* bi [[buffer(3)]],
                                device half* out [[buffer(4)]], constant LkQ8EmbParams& p [[buffer(5)]],
                                uint2 gid [[thread_position_in_grid]]) {
  const uint j = gid.x, i = gid.y;
  if (j >= p.d || i >= p.t) return;
  const long id = ids[i];
  const size_t r = (id >= 0 && id < long(p.v)) ? size_t(id) : 0;
  const size_t gi = r * (p.d / 64) + j / 64;
  out[size_t(i) * p.d + j] = half(fma(float(sc[gi]), float(q[r * p.d + j]), float(bi[gi])));
}
LK_Q8_GEMV(4, 2)
LK_Q8_GEMV(8, 2)
LK_Q8_GEMV(2, 4)
LK_Q8_GEMV(4, 4)

// 4-bit embedding (q packed u8[V, D / 2]): lk_q8_embedding with value j = nibble j % 2 of byte j / 2.
[[kernel]] void lk_q4_embedding(const device long* ids [[buffer(0)]], const device uchar* q [[buffer(1)]],
                                const device half* sc [[buffer(2)]], const device half* bi [[buffer(3)]],
                                device half* out [[buffer(4)]], constant LkQ8EmbParams& p [[buffer(5)]],
                                uint2 gid [[thread_position_in_grid]]) {
  const uint j = gid.x, i = gid.y;
  if (j >= p.d || i >= p.t) return;
  const long id = ids[i];
  const size_t r = (id >= 0 && id < long(p.v)) ? size_t(id) : 0;
  const size_t gi = r * (p.d / 64) + j / 64;
  const uint v = (uint(q[r * (p.d / 2) + j / 2]) >> (4 * (j % 2))) & 0xFu;
  out[size_t(i) * p.d + j] = half(fma(float(sc[gi]), float(v), float(bi[gi])));
}

// Q4_K / Q6_K value k of row r (the planar layouts; f32 exact) and the embedding / dequant kernels on them
inline float lk_qk_value(uint BITS_, const device uchar* q, const device half* sc, const device half* bi, size_t r, uint k,
                         uint kdim) {
  if (BITS_ == 88 || BITS_ == 84) {  // MX: the exact weight in float (lk_mx.h)
    const uint e = reinterpret_cast<const device uchar*>(sc)[r * (kdim / 32) + k / 32];
    const half raw = BITS_ == 88 ? lk_mx8_raw4(uint(q[r * kdim + k])).x
                                 : lk_mx4_raw4((uint(q[r * (kdim / 2) + k / 2]) >> (4 * (k % 2))) & 0xFu).x;
    return float(raw) * lk_mx_scale(e, BITS_);
  }
  if (BITS_ == 62) {  // q6h: q6 = 2 (A + 16 C) + r
    const device uchar* blk = q + r * (kdim / 256) * 160 + (k / 256) * 160;
    const uint o = k % 256;
    const uint a = (uint(blk[o / 2]) >> (4 * (o % 2))) & 0xFu, cbit = (uint(blk[128 + o / 8]) >> (o % 8)) & 1u;
    const uint rbit = (uint(reinterpret_cast<const device uchar*>(sc)[r * (kdim / 8) + k / 8]) >> (k % 8)) & 1u;
    return lk_q6k_s(reinterpret_cast<const device uchar*>(bi) + r * (kdim / 256) * 20, k) *
           (float(2u * (a + 16u * cbit) + rbit) - 32.0f);
  }
  const uint v = (uint(q[r * (kdim / 2) + k / 2]) >> (4 * (k % 2))) & 0xFu;
  if (BITS_ == 51) {  // Q5_K: sc = 5th-bit plane (value k at bit k % 8 of byte k / 8), bi = Q4_K-style meta
    const uint hb = (uint(reinterpret_cast<const device uchar*>(sc)[r * (kdim / 8) + k / 8]) >> (k % 8)) & 1u;
    const float2 so = lk_q4k_so(reinterpret_cast<const device uchar*>(bi) + r * lk_q4k_meta_row(kdim), k);
    return fma(so.x, float(v | (hb << 4)), -so.y);
  }
  if (BITS_ == 41) {
    const float2 so = lk_q4k_so(reinterpret_cast<const device uchar*>(sc) + r * lk_q4k_meta_row(kdim), k);
    return fma(so.x, float(v), -so.y);
  }
  const uint h = (uint(reinterpret_cast<const device uchar*>(sc)[r * (kdim / 4) + k / 4]) >> (2 * (k % 4))) & 3u;
  return lk_q6k_s(reinterpret_cast<const device uchar*>(bi) + r * (kdim / 256) * 20, k) * (float(v | (h << 4)) - 32.0f);
}
template <uint BITS>
[[kernel]] void lk_qk_embedding(const device long* ids [[buffer(0)]], const device uchar* q [[buffer(1)]],
                                const device half* sc [[buffer(2)]], const device half* bi [[buffer(3)]],
                                device half* out [[buffer(4)]], constant LkQ8EmbParams& p [[buffer(5)]],
                                uint2 gid [[thread_position_in_grid]]) {
  const uint j = gid.x, i = gid.y;
  if (j >= p.d || i >= p.t) return;
  const long id = ids[i];
  const size_t r = (id >= 0 && id < long(p.v)) ? size_t(id) : 0;
  out[size_t(i) * p.d + j] = half(lk_qk_value(BITS, q, sc, bi, r, j, p.d));
}
template [[host_name("lk_q4k_embedding")]] [[kernel]] decltype(lk_qk_embedding<41>) lk_qk_embedding<41>;
// lk_qk_embedding with 8 consecutive values per thread (f16.qk_emb_v 8, Q4_K only, 2026-12-18): one 32-bit load of the
// 8 nibbles (value k = nibble k % 2 of byte k / 2, so values 8c .. 8c + 7 are the 4 bytes at 4c), one scale / offset
// decode (8 values never cross a 32-value sub-block), the same fma per value as lk_qk_value, one 16-byte store.
// Bit-identical to lk_q4k_embedding. Needs D % 8 == 0 and 16-byte aligned out rows (the host checks).
[[kernel]] void lk_q4k_embedding8(const device long* ids [[buffer(0)]], const device uchar* q [[buffer(1)]],
                                  const device half* sc [[buffer(2)]], const device half* bi [[buffer(3)]],
                                  device half* out [[buffer(4)]], constant LkQ8EmbParams& p [[buffer(5)]],
                                  uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x, i = gid.y;
  if (c >= p.d / 8 || i >= p.t) return;
  const long id = ids[i];
  const size_t r = (id >= 0 && id < long(p.v)) ? size_t(id) : 0;
  const uint k = 8 * c;
  const uint w = *reinterpret_cast<const device uint*>(q + r * (p.d / 2) + k / 2);
  const float2 so = lk_q4k_so(reinterpret_cast<const device uchar*>(sc) + r * lk_q4k_meta_row(p.d), k);
  half o[8];
  for (uint e = 0; e < 8; ++e) o[e] = half(fma(so.x, float((w >> (4 * e)) & 0xFu), -so.y));
  *reinterpret_cast<device half4*>(out + size_t(i) * p.d + k) = half4(o[0], o[1], o[2], o[3]);
  *reinterpret_cast<device half4*>(out + size_t(i) * p.d + k + 4) = half4(o[4], o[5], o[6], o[7]);
}
template [[host_name("lk_q6k_embedding")]] [[kernel]] decltype(lk_qk_embedding<61>) lk_qk_embedding<61>;
template [[host_name("lk_q6h_embedding")]] [[kernel]] decltype(lk_qk_embedding<62>) lk_qk_embedding<62>;
template [[host_name("lk_mx8_embedding")]] [[kernel]] decltype(lk_qk_embedding<88>) lk_qk_embedding<88>;
template [[host_name("lk_mx4_embedding")]] [[kernel]] decltype(lk_qk_embedding<84>) lk_qk_embedding<84>;
struct LkQkDequantParams {
  uint n, k, transpose;
};
template <uint BITS>
[[kernel]] void lk_f16_dequant_qk(const device uchar* q [[buffer(0)]], const device half* sc [[buffer(1)]],
                                  const device half* bi [[buffer(2)]], device half* out [[buffer(3)]],
                                  constant LkQkDequantParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint j = gid.x, r = gid.y;
  if (j >= p.k || r >= p.n) return;
  const half v = half(lk_qk_value(BITS, q, sc, bi, r, j, p.k));
  out[p.transpose ? size_t(j) * p.n + r : size_t(r) * p.k + j] = v;
}
template [[host_name("lk_f16_dequant_q4k")]] [[kernel]] decltype(lk_f16_dequant_qk<41>) lk_f16_dequant_qk<41>;
template [[host_name("lk_f16_dequant_q6k")]] [[kernel]] decltype(lk_f16_dequant_qk<61>) lk_f16_dequant_qk<61>;
template [[host_name("lk_f16_dequant_q5k")]] [[kernel]] decltype(lk_f16_dequant_qk<51>) lk_f16_dequant_qk<51>;
template [[host_name("lk_f16_dequant_q6h")]] [[kernel]] decltype(lk_f16_dequant_qk<62>) lk_f16_dequant_qk<62>;
template [[host_name("lk_f16_dequant_mx8")]] [[kernel]] decltype(lk_f16_dequant_qk<88>) lk_f16_dequant_qk<88>;
template [[host_name("lk_f16_dequant_mx4")]] [[kernel]] decltype(lk_f16_dequant_qk<84>) lk_f16_dequant_qk<84>;

// Q8_0 embedding (q int8 [V, D], d f16[V, D / 32]): out = half(d * q) (exact in float, one rounding); bi unused.
[[kernel]] void lk_q80_embedding(const device long* ids [[buffer(0)]], const device uchar* q [[buffer(1)]],
                                 const device half* sc [[buffer(2)]], const device half* bi [[buffer(3)]],
                                 device half* out [[buffer(4)]], constant LkQ8EmbParams& p [[buffer(5)]],
                                 uint2 gid [[thread_position_in_grid]]) {
  // 16 values per thread (one 16-byte load, one scale, two 16-byte stores): 1 value per thread was 3.7x llama.cpp's
  // get_rows at 1024 rows of the MN5 table (2026-12-20)
  const uint j = gid.x * 16, i = gid.y;
  if (j >= p.d || i >= p.t) return;
  const long id = ids[i];
  const size_t r = (id >= 0 && id < long(p.v)) ? size_t(id) : 0;
  const uint4 w = *reinterpret_cast<const device uint4*>(q + r * p.d + j);
  const float s = float(sc[r * (p.d / 32) + j / 32]);
  device half4* o = reinterpret_cast<device half4*>(out + size_t(i) * p.d + j);
  o[0] = half4(s * float4(as_type<char4>(w.x)));
  o[1] = half4(s * float4(as_type<char4>(w.y)));
  o[2] = half4(s * float4(as_type<char4>(w.z)));
  o[3] = half4(s * float4(as_type<char4>(w.w)));
}

// ---- M > 1 on 8-bit weights: steel GEMMs whose B loader dequantizes int8 tiles (Llama 3 8-bit port, B11) ------------
// MLX qmm_t's design (QuantizedBlockLoader: dequant to half into threadgroup memory, then the MMA) on lokinfer's steel
// GEMM, as the w12 direct path. Each loader thread dequantizes NR contiguous bytes of one row per K tile with that
// row's group scale / bias: w = half(fma(s, q, b)), the dequant_q8 kernel's exact value (so the GEMM equals dequant +
// steel bit for bit, up to the K-loop order, which is steel's). Requires K % BK == 0 and NR | 64 (a segment never
// crosses a 64-group).
// Q80 (Q8_0, the GGUF ports): signed bytes, one scale per 32 values, no bias (NR | 32: a segment stays in one block).
template <short BN, short BK, short TGP, bool HD = false, bool Q80 = false>  // HD: bytes -> half exactly (q | 0x6400) - 1024, half fma
struct LkQ8LoaderB {
  LKM_CONST short NR = BN * BK / TGP;  // bytes per thread per row segment
  LKM_CONST short GS = Q80 ? 32 : 64;  // values per scale
  static_assert(NR == 8 || NR == 16 || NR == 32, "q8 B loader: 8, 16 or 32 weights per thread");
  LKM_CONST short TCOLS = BK / NR;
  LKM_CONST short TROWS = TGP / TCOLS;
  LKM_CONST short NROWS = (BN + TROWS - 1) / TROWS;
  LKM_CONST short DLD = BK + 8;  // steel's B tile leading dimension
  const device uchar* q;
  const device half* sc;
  const device half* bi;
  threadgroup half* dst;
  int k, g;  // row stride (K), groups per row
  int k0;
  short ri, cj;

  METAL_FUNC LkQ8LoaderB(const device uchar* q_, const device half* sc_, const device half* bi_, int row0, int k_,
                         threadgroup half* Bs, ushort sgi, ushort lane) thread
      : k(k_), g(k_ / GS), k0(0) {
    const short tid = sgi * 32 + lane;
    ri = tid / TCOLS;
    cj = NR * (tid % TCOLS);
    dst = Bs + ri * DLD + cj;
    q = q_ + size_t(row0 + ri) * k_ + cj;
    sc = sc_ + size_t(row0 + ri) * g;
    bi = bi_ + size_t(row0 + ri) * g;
  }

  METAL_FUNC void load(short valid_rows) thread {
    const int grp = (k0 + cj) / GS;
    LKM_UNROLL
    for (short i = 0; i < NROWS; i++) {
      threadgroup half* d = dst + i * TROWS * DLD;
      // Q8_0: compile-time false when the rows tile BN (no divergent region: the B loads hoist above the A wait; L1
      // q8_0 k 512 rows 1.010 -> 1.003, 2026-12-18); the other 8-bit users keep the runtime test (not raced)
      if ((Q80 ? NROWS * TROWS > BN : true) && ri + i * TROWS >= BN) continue;
      if (ri + i * TROWS >= valid_rows) {
        LKM_UNROLL
        for (short j = 0; j < NR; j++) d[j] = half(0);
        continue;
      }
      const device uchar* src = q + size_t(i * TROWS) * k;
      if (Q80 && HD) {  // signed bytes: (q ^ 0x80) = q + 128 -> half(1024 + q + 128) - 1152 exactly; half(d * q)
        const half s = sc[size_t(i * TROWS) * g + grp];
        LKM_UNROLL
        for (short o = 0; o < NR; o += 8) {
          const uint2 v = *reinterpret_cast<const device uint2*>(src + o) ^ uint2(0x80808080u);
          const half2 e0 = as_type<half2>((v.x & 0x00ff00ffu) | 0x64006400u) - half2(1152.0h);
          const half2 o0 = as_type<half2>(((v.x >> 8) & 0x00ff00ffu) | 0x64006400u) - half2(1152.0h);
          const half2 e1 = as_type<half2>((v.y & 0x00ff00ffu) | 0x64006400u) - half2(1152.0h);
          const half2 o1 = as_type<half2>(((v.y >> 8) & 0x00ff00ffu) | 0x64006400u) - half2(1152.0h);
          *reinterpret_cast<threadgroup half4*>(d + o) = half4(s) * half4(e0.x, o0.x, e0.y, o0.y);
          *reinterpret_cast<threadgroup half4*>(d + o + 4) = half4(s) * half4(e1.x, o1.x, e1.y, o1.y);
        }
        continue;
      }
      if (Q80) {
        const float s = float(sc[size_t(i * TROWS) * g + grp]);
        LKM_UNROLL
        for (short o = 0; o < NR; o += 8) {
          const uint2 v = *reinterpret_cast<const device uint2*>(src + o);
          *reinterpret_cast<threadgroup half4*>(d + o) = half4(s * float4(as_type<char4>(v.x)));
          *reinterpret_cast<threadgroup half4*>(d + o + 4) = half4(s * float4(as_type<char4>(v.y)));
        }
        continue;
      }
      if (HD) {
        const half s = sc[size_t(i * TROWS) * g + grp], b = bi[size_t(i * TROWS) * g + grp];
        LKM_UNROLL
        for (short o = 0; o < NR; o += 8) {
          const uint2 v = *reinterpret_cast<const device uint2*>(src + o);
          // bytes 0, 2 / 1, 3 of each word -> half2 exactly (0x6400 = 1024.0h, the byte in the low mantissa bits)
          const half2 e0 = as_type<half2>((v.x & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
          const half2 o0 = as_type<half2>(((v.x >> 8) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
          const half2 e1 = as_type<half2>((v.y & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
          const half2 o1 = as_type<half2>(((v.y >> 8) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
          *reinterpret_cast<threadgroup half4*>(d + o) = fma(half4(s), half4(e0.x, o0.x, e0.y, o0.y), half4(b));
          *reinterpret_cast<threadgroup half4*>(d + o + 4) = fma(half4(s), half4(e1.x, o1.x, e1.y, o1.y), half4(b));
        }
        continue;
      }
      const float s = float(sc[size_t(i * TROWS) * g + grp]), b = float(bi[size_t(i * TROWS) * g + grp]);
      LKM_UNROLL
      for (short o = 0; o < NR; o += 8) {
        const uint2 v = *reinterpret_cast<const device uint2*>(src + o);
        const uchar4 a = as_type<uchar4>(v.x), c = as_type<uchar4>(v.y);
        *reinterpret_cast<threadgroup half4*>(d + o) =
            half4(fma(s, float4(a), b));
        *reinterpret_cast<threadgroup half4*>(d + o + 4) = half4(fma(s, float4(c), b));
      }
    }
  }

  METAL_FUNC void next() thread {
    q += BK;
    k0 += BK;
  }

  METAL_FUNC void skip(int kk) thread {  // start at column kk (split-K slices)
    q += kk;
    k0 += kk;
  }
};

// 8 nibbles of a word (value i at bits 4i) -> exact halves: (0, 4) -> a, (1, 5) -> c, (2, 6) -> e, (3, 7) -> f.
// A low nibble under the exponent of 1024.0h (0x6400) is 1024 + q; a nibble at bits 4-7 under 64.0h (0x5400, ulp
// 1 / 16) is 64 + q, so only the >> 8 shift remains (32-bit shifts run at quarter rate on Apple7/8, philipturner
// metal-benchmarks; llama.cpp keeps high nibbles in place too). Used by the few-row kernel's 4-bit (BITS 4) path;
// Q4_0 moved to the subnormal decode (no OR / offset: lk_q40_sn2_acc8, LkQ4LoaderB) on 2026-12-17.
METAL_FUNC void lk_q4_nib8(uint v, thread half2& a, thread half2& c, thread half2& e, thread half2& f) {
  const uint w = v >> 8;
  a = as_type<half2>((v & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
  c = as_type<half2>((v & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
  e = as_type<half2>((w & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
  f = as_type<half2>((w & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
}

// The 4-bit B loader (q packed u8[N, K / 2]): LkQ8LoaderB's tiles and threads; each thread reads NR / 2 bytes (NR
// nibbles) of one row per K tile, w = half(fma(s, q, b)) (dequant_q4's value); HD: nibble -> half exactly
// ((v | 0x6400) - 1024 on the word's 0x000f000f lanes) + a half fma.
// Q40 (Q4_0, BITS 40): one scale per 32 values, b = -8 s (no bias plane read; s (q - 8) rounded once either way).
template <short BN, short BK, short TGP, bool HD = false, bool Q40 = false>
struct LkQ4LoaderB {
  LKM_CONST short NR = BN * BK / TGP;  // values per thread per row segment
  LKM_CONST int GS = Q40 ? 32 : 64;    // values per scale
  static_assert(NR == 8 || NR == 16 || NR == 32, "q4 B loader: 8, 16 or 32 weights per thread");
  LKM_CONST short TCOLS = BK / NR;
  LKM_CONST short TROWS = TGP / TCOLS;
  LKM_CONST short NROWS = (BN + TROWS - 1) / TROWS;
  LKM_CONST short DLD = BK + 8;
  const device uchar* q;
  const device half* sc;
  const device half* bi;
  threadgroup half* dst;
  int kb, g;  // row stride in bytes (K / 2), groups per row
  int k0;
  short ri, cj;

  // split: the tile's upper half (rows >= BN / 2) starts split rows further (the fused GeGLU tile: 32 gate rows + the
  // matching 32 up rows of W = [gate ; up], split = N - BN / 2; one row per thread)
  METAL_FUNC LkQ4LoaderB(const device uchar* q_, const device half* sc_, const device half* bi_, int row0, int k_,
                         threadgroup half* Bs, ushort sgi, ushort lane, int split = 0) thread
      : kb(k_ / 2), g(k_ / GS), k0(0) {
    const short tid = sgi * 32 + lane;
    ri = tid / TCOLS;
    cj = NR * (tid % TCOLS);
    dst = Bs + ri * DLD + cj;
    const int row = row0 + ri + (ri >= BN / 2 ? split : 0);
    q = q_ + size_t(row) * kb + cj / 2;
    sc = sc_ + size_t(row) * g;
    bi = bi_ + size_t(row) * g;
  }

  METAL_FUNC void load(short valid_rows) thread {
    static_assert(!Q40 || NR <= 32, "Q4_0: a thread's values in one block");
    const int grp = (k0 + cj) / GS;
    LKM_UNROLL
    for (short i = 0; i < NROWS; i++) {
      threadgroup half* d = dst + i * TROWS * DLD;
      if (ri + i * TROWS >= BN) continue;
      // rows past the edge: read the tile's row 0 (always in bounds) with scale = bias = 0 -> exact zeros, no branch
      const bool ok = ri + i * TROWS < valid_rows;
      const int ro = ok ? i * TROWS : -ri;
      const device uchar* src = q + long(ro) * kb;
      if (HD && Q40) {
        // Q4_0 (2026-12-17): the masked nibbles read as f16 SUBNORMALS (q 2^-24 at bits 0-3, 16 q 2^-24 at bits 4-7:
        // exact, the M2 GPU keeps them through the free half -> float operand conversion) times s 2^24 / s 2^20 in
        // f32, -8 s added in the same fma, rounded once to half: bit-identical to the 1024-exponent decode below,
        // 1 shift + 4 and + 8 fma per word instead of 3 shifts + 4 and + 4 or + 4 sub + 8 fma
        const float s = ok ? float(sc[size_t(i * TROWS) * g + grp]) : 0.0f;
        const float4 sv = float4(s * 16777216.0f, s * 1048576.0f, s * 16777216.0f, s * 1048576.0f), bv = float4(-8.0f * s);
        LKM_UNROLL
        for (short o = 0; o < NR; o += 8) {
          const uint v = *reinterpret_cast<const device uint*>(src + o / 2), w = v >> 8;
          const half2 a = as_type<half2>(v & 0x000f000fu), c = as_type<half2>(v & 0x00f000f0u);
          const half2 e = as_type<half2>(w & 0x000f000fu), f = as_type<half2>(w & 0x00f000f0u);
          *reinterpret_cast<threadgroup half4*>(d + o) = half4(fma(sv, float4(a.x, c.x, e.x, f.x), bv));
          *reinterpret_cast<threadgroup half4*>(d + o + 4) = half4(fma(sv, float4(a.y, c.y, e.y, f.y), bv));
        }
        continue;
      }
      if (HD) {
        const half s = ok ? sc[size_t(i * TROWS) * g + grp] : half(0);
        const half b = Q40 ? half(-8.0h) * s : ok ? bi[size_t(i * TROWS) * g + grp] : half(0);
        LKM_UNROLL
        for (short o = 0; o < NR; o += 8) {
          const uint v = *reinterpret_cast<const device uint*>(src + o / 2);
          // lanes (values 0, 4), (1, 5), (2, 6), (3, 7) of the word -> half2 exactly (0x6400 = 1024.0h)
          const half2 a = as_type<half2>((v & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
          const half2 c = as_type<half2>(((v >> 4) & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
          const half2 e = as_type<half2>(((v >> 8) & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
          const half2 f = as_type<half2>(((v >> 12) & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
          *reinterpret_cast<threadgroup half4*>(d + o) = fma(half4(s), half4(a.x, c.x, e.x, f.x), half4(b));
          *reinterpret_cast<threadgroup half4*>(d + o + 4) = fma(half4(s), half4(a.y, c.y, e.y, f.y), half4(b));
        }
        continue;
      }
      const float s = ok ? float(sc[size_t(i * TROWS) * g + grp]) : 0.0f;
      const float b = Q40 ? -8.0f * s : ok ? float(bi[size_t(i * TROWS) * g + grp]) : 0.0f;
      LKM_UNROLL
      for (short o = 0; o < NR; o += 8) {
        const uint v = *reinterpret_cast<const device uint*>(src + o / 2);
        const float4 lo = float4(v & 0xfu, (v >> 4) & 0xfu, (v >> 8) & 0xfu, (v >> 12) & 0xfu);
        const float4 hi = float4((v >> 16) & 0xfu, (v >> 20) & 0xfu, (v >> 24) & 0xfu, v >> 28);
        *reinterpret_cast<threadgroup half4*>(d + o) = half4(fma(s, lo, b));
        *reinterpret_cast<threadgroup half4*>(d + o + 4) = half4(fma(s, hi, b));
      }
    }
  }

  METAL_FUNC void next() thread {
    q += BK / 2;
    k0 += BK;
  }

  METAL_FUNC void skip(int kk) thread {
    q += kk / 2;
    k0 += kk;
  }
};

// The Q4_K / Q6_K B loader (BITS 41 / 61, the GGUF Q4_K_M port): LkQ4LoaderB's tiles and threads on the planar
// repack; each thread forms NR weights of one row per K tile as half(fma(s, q, -o)) / half(s * (q - 32)) from the
// exact f32 sub-block scales (one rounding; never a half d * sc product). NR | 32 (Q4_K) or NR | 16 (Q6_K).
// HD (f16.qk_steel_sn): the subnormal decode. Nibble pairs (v, v + 4) of a uint masked in place (0x000f000f /
// 0x00f000f0, plus once >> 8) are exact f16 subnormals in 2^-24 / 2^-20 units; the high bits of the same pair (Q5_K:
// the byte duplicated into both halves; Q6_K: the two bytes in the two halves) masked in place too; one f32 fma per
// pair rebuilds the exact integer q (in the pair's unit) and the usual single-rounding fma(s, q, -o) / s6 (q - 32)
// uses the scale pre-multiplied by 2^24 / 2^20 (exact): bit-identical weights, no int -> float converts (4-cycle
// quarter-rate pipe: ~12 -> ~2.4 issue slots per weight).
template <short BN, short BK, short TGP, int BITS, bool HD = false>
struct LkQkLoaderB {
  LKM_CONST short NR = BN * BK / TGP;
  static_assert(NR == 8 || NR == 16 || (NR == 32 && (BITS == 41 || BITS == 51)), "qk B loader: 8 / 16 (Q6_K) or 32 (Q4_K / Q5_K) weights per thread");
  LKM_CONST short TCOLS = BK / NR;
  LKM_CONST short TROWS = TGP / TCOLS;
  LKM_CONST short NROWS = (BN + TROWS - 1) / TROWS;
  LKM_CONST short DLD = BK + 8;
  const device uchar* q;
  const device uchar* a;  // Q4_K meta / Q6_K high bits, row ri
  const device uchar* b;  // Q6_K meta, row ri
  threadgroup half* dst;
  int kb, k, k0;
  short ri, cj;

  METAL_FUNC LkQkLoaderB(const device uchar* q_, const device half* sc_, const device half* bi_, int row0, int k_,
                         threadgroup half* Bs, ushort sgi, ushort lane) thread
      : kb(k_ / 2), k(k_), k0(0) {
    const short tid = sgi * 32 + lane;
    ri = tid / TCOLS;
    cj = NR * (tid % TCOLS);
    dst = Bs + ri * DLD + cj;
    q = q_ + size_t(row0 + ri) * kb + cj / 2;
    a = reinterpret_cast<const device uchar*>(sc_) + size_t(row0 + ri) * (BITS == 41 ? lk_q4k_meta_row(k_) : BITS == 51 ? k_ / 8 : k_ / 4);
    b = reinterpret_cast<const device uchar*>(bi_) + size_t(row0 + ri) * (BITS == 51 ? lk_q4k_meta_row(k_) : (k_ / 256) * 20);
  }

  METAL_FUNC void load(short valid_rows) thread {
    const uint kk = uint(k0 + cj);
    LKM_UNROLL
    for (short i = 0; i < NROWS; i++) {
      threadgroup half* d = dst + i * TROWS * DLD;
      if (ri + i * TROWS >= BN) continue;  // runtime test on purpose: the compile-time form cost q5k z->out 512 rows +4 % (2026-12-18)
      if (ri + i * TROWS >= valid_rows) {
        LKM_UNROLL
        for (short j = 0; j < NR; j++) d[j] = half(0);
        continue;
      }
      const size_t ro = size_t(i * TROWS);
      const device uchar* src = q + ro * kb;
      float2 so = 0.0f;
      float s6 = 0.0f;
      if (BITS == 41) so = lk_q4k_so(a + ro * lk_q4k_meta_row(k), kk);
      else if (BITS == 51) so = lk_q4k_so(b + ro * lk_q4k_meta_row(k), kk);
      else s6 = lk_q6k_s(b + ro * (k / 256) * 20, kk);
      if (HD) {
        const float sa = BITS == 61 ? s6 : so.x, sb = BITS == 61 ? -32.0f * s6 : -so.y;
        const float s24 = sa * 16777216.0f, s20 = sa * 1048576.0f;
        LKM_UNROLL
        for (short o = 0; o < NR; o += 8) {
          const uint v = *reinterpret_cast<const device uint*>(src + o / 2), v8 = v >> 8;
          float2 q04, q15, q26, q37;
          if (BITS == 51) {  // 2026-12-19: 5th bits merged into the patterns (lk_q5k_sn_pat): all four in 2^-24 units
            half2 A, B, C, D;
            lk_q5k_sn_pat(v, a[ro * (k / 8) + (kk + o) / 8], A, B, C, D);
            q04 = float2(A), q15 = float2(B), q26 = float2(C), q37 = float2(D);  // q15 / q37 scaled by s24 below
          } else if (BITS == 61) {  // 2026-12-19: 2-bit highs merged (lk_q6k_sn_pat): A / C 2^-24, B / D 2^-20 units
            half2 A, B, C, D;
            lk_q6k_sn_pat(v, as_type<uint>(ushort2(*reinterpret_cast<const device packed_uchar2*>(a + ro * (k / 4) + (kk + o) / 4))), A, B, C, D);
            q04 = float2(A), q15 = float2(B), q26 = float2(C), q37 = float2(D);
          } else {
            q04 = float2(as_type<half2>(v & 0x000f000fu)), q15 = float2(as_type<half2>(v & 0x00f000f0u));
            q26 = float2(as_type<half2>(v8 & 0x000f000fu)), q37 = float2(as_type<half2>(v8 & 0x00f000f0u));
          }
          const float s15 = BITS == 51 ? s24 : s20;  // Q5_K: all four patterns in 2^-24 units
          const float2 w04 = fma(s24, q04, sb), w15 = fma(s15, q15, sb), w26 = fma(s24, q26, sb), w37 = fma(s15, q37, sb);
          *reinterpret_cast<threadgroup half4*>(d + o) = half4(float4(w04.x, w15.x, w26.x, w37.x));
          *reinterpret_cast<threadgroup half4*>(d + o + 4) = half4(float4(w04.y, w15.y, w26.y, w37.y));
        }
        continue;
      }
      LKM_UNROLL
      for (short o = 0; o < NR; o += 8) {
        const uint v = *reinterpret_cast<const device uint*>(src + o / 2);
        float4 lo = float4(v & 0xfu, (v >> 4) & 0xfu, (v >> 8) & 0xfu, (v >> 12) & 0xfu);
        float4 hi = float4((v >> 16) & 0xfu, (v >> 20) & 0xfu, (v >> 24) & 0xfu, v >> 28);
        if (BITS == 41) {
          lo = fma(so.x, lo, -so.y);
          hi = fma(so.x, hi, -so.y);
        } else if (BITS == 51) {  // 8 values = one byte of 5th bits
          const uint hb = a[ro * (k / 8) + (kk + o) / 8];
          lo = fma(so.x, lo + 16.0f * float4(hb & 1u, (hb >> 1) & 1u, (hb >> 2) & 1u, (hb >> 3) & 1u), -so.y);
          hi = fma(so.x, hi + 16.0f * float4((hb >> 4) & 1u, (hb >> 5) & 1u, (hb >> 6) & 1u, hb >> 7), -so.y);
        } else {
          const ushort hb = *reinterpret_cast<const device ushort*>(a + ro * (k / 4) + (kk + o) / 4);
          const uint h0 = hb & 0xffu, h1 = hb >> 8;
          lo = s6 * (lo + 16.0f * float4(h0 & 3u, (h0 >> 2) & 3u, (h0 >> 4) & 3u, h0 >> 6) - 32.0f);
          hi = s6 * (hi + 16.0f * float4(h1 & 3u, (h1 >> 2) & 3u, (h1 >> 4) & 3u, h1 >> 6) - 32.0f);
        }
        *reinterpret_cast<threadgroup half4*>(d + o) = half4(lo);
        *reinterpret_cast<threadgroup half4*>(d + o + 4) = half4(hi);
      }
    }
  }

  METAL_FUNC void next() thread {
    q += BK / 2;
    k0 += BK;
  }

  METAL_FUNC void skip(int kk) thread {
    q += kk / 2;
    k0 += kk;
  }
};

// the IQ4 codebook (kvalues_iq4nl; GGUF IQ4_XS / IQ4_NL)
constant half kLkIq4Tab[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// The IQ4 B loader (BITS 44, the Qwen3.8 UD-Q5_K_M port's IQ4_XS matrices): q u8[N, K / 2] codebook indices in pair
// order (byte j = values 2 j (low nibble), 2 j + 1), s f32[N, K / 32] (the exact block scale, passed as sc).
// LkQ8LoaderB's tiles and threads; one byte -> two codebook values through a 256-entry half2 table in threadgroup
// memory right after the B tile (the kernel declares Bs 512 halves longer for BITS 44; built by the constructor, the
// K loop's first barrier publishes it); w = half(s * kv) in f32 (exact product, one rounding = lk_q38_dequant_iq4).
template <short BN, short BK, short TGP>
struct LkIq4LoaderB {
  LKM_CONST short NR = BN * BK / TGP;
  static_assert(NR == 8 || NR == 16 || NR == 32, "iq4 B loader: 8, 16 or 32 weights per thread (one 32-block)");
  LKM_CONST short TCOLS = BK / NR;
  LKM_CONST short TROWS = TGP / TCOLS;
  LKM_CONST short NROWS = (BN + TROWS - 1) / TROWS;
  LKM_CONST short DLD = BK + 8;
  const device uchar* q;
  const device float* sc;
  threadgroup half2* tab;
  threadgroup half* dst;
  int kb, g, k0;
  short ri, cj;

  METAL_FUNC LkIq4LoaderB(const device uchar* q_, const device half* sc_, const device half*, int row0, int k_,
                          threadgroup half* Bs, ushort sgi, ushort lane) thread
      : kb(k_ / 2), g(k_ / 32), k0(0) {
    const short tid = sgi * 32 + lane;
    tab = reinterpret_cast<threadgroup half2*>(Bs + BN * DLD);
    for (short i = tid; i < 256; i += TGP) tab[i] = half2(kLkIq4Tab[i & 15], kLkIq4Tab[i >> 4]);
    ri = tid / TCOLS;
    cj = NR * (tid % TCOLS);
    dst = Bs + ri * DLD + cj;
    q = q_ + size_t(row0 + ri) * kb + cj / 2;
    sc = reinterpret_cast<const device float*>(sc_) + size_t(row0 + ri) * g;
  }

  METAL_FUNC void load(short valid_rows) thread {
    const int grp = (k0 + cj) / 32;
    LKM_UNROLL
    for (short i = 0; i < NROWS; i++) {
      threadgroup half* d = dst + i * TROWS * DLD;
      // compile-time false when the rows tile BN (2026-12-18, L1: iq4 z 512 0.999 -> 0.980, z 128 0.989 -> 0.961,
      // gate->down 128 0.991 -> 0.966): no divergent region, the B loads hoist above the A wait
      if (NROWS * TROWS > BN && ri + i * TROWS >= BN) continue;
      // rows past the edge: the tile's row 0 (in bounds) with s = 0 -> exact zeros
      const bool ok = ri + i * TROWS < valid_rows;
      const int ro = ok ? i * TROWS : -ri;
      const device uchar* src = q + long(ro) * kb;
      const float s = ok ? sc[size_t(i * TROWS) * g + grp] : 0.0f;
      LKM_UNROLL
      for (short o = 0; o < NR; o += 8) {
        const uint v = *reinterpret_cast<const device uint*>(src + o / 2);
        const half2 h0 = tab[v & 0xffu], h1 = tab[(v >> 8) & 0xffu], h2 = tab[(v >> 16) & 0xffu], h3 = tab[v >> 24];
        *reinterpret_cast<threadgroup half4*>(d + o) = half4(s * float4(h0.x, h0.y, h1.x, h1.y));
        *reinterpret_cast<threadgroup half4*>(d + o + 4) = half4(s * float4(h2.x, h2.y, h3.x, h3.y));
      }
    }
  }

  METAL_FUNC void next() thread {
    q += BK / 2;
    k0 += BK;
  }

  METAL_FUNC void skip(int kk) thread {
    q += kk / 2;
    k0 += kk;
  }
};

template <int BITS, short BN, short BK, short TGP, bool HD>
struct LkQLoaderSel {
  using type = LkQ8LoaderB<BN, BK, TGP, HD>;
};
template <short BN, short BK, short TGP, bool HD>
struct LkQLoaderSel<4, BN, BK, TGP, HD> {
  using type = LkQ4LoaderB<BN, BK, TGP, HD>;
};
template <short BN, short BK, short TGP, bool HD>
struct LkQLoaderSel<41, BN, BK, TGP, HD> {
  using type = LkQkLoaderB<BN, BK, TGP, 41, HD>;
};
template <short BN, short BK, short TGP, bool HD>
struct LkQLoaderSel<51, BN, BK, TGP, HD> {
  using type = LkQkLoaderB<BN, BK, TGP, 51, HD>;
};
template <short BN, short BK, short TGP, bool HD>
struct LkQLoaderSel<61, BN, BK, TGP, HD> {
  using type = LkQkLoaderB<BN, BK, TGP, 61, HD>;
};
template <short BN, short BK, short TGP, bool HD>
struct LkQLoaderSel<80, BN, BK, TGP, HD> {
  using type = LkQ8LoaderB<BN, BK, TGP, HD, true>;
};
template <short BN, short BK, short TGP, bool HD>
struct LkQLoaderSel<40, BN, BK, TGP, HD> {
  using type = LkQ4LoaderB<BN, BK, TGP, HD, true>;
};
template <short BN, short BK, short TGP, bool HD>
struct LkQLoaderSel<44, BN, BK, TGP, HD> {
  using type = LkIq4LoaderB<BN, BK, TGP>;
};

// Aligned specialization (function constant 40, set host-side when M % BM == 0 and N % BN == 0): no edge code at all.
// M2-class GPUs (before Apple family 9) reserve a SIMD-group's PEAK register count for the whole kernel, so even
// rarely-run edge code sets the occupancy class (q8 64x64: 68 GPRs / 768 threads with edges, 64 / 832 without).
constant bool lk_q_aligned_fc [[function_constant(40)]];
constant bool lk_q_al = is_function_constant_defined(lk_q_aligned_fc) && lk_q_aligned_fc;

template <typename gk, typename LB, int BM, int BK>
METAL_FUNC void lk_q8_kloop(const device half* A, int lda, const device uchar* q, const device half* sc,
                            const device half* bi, int row0, short tgp_bm, short tgp_bn, int k, int k_iters,
                            threadgroup half* As, threadgroup half* Bs, thread typename gk::mma_t& acc, uint sgi,
                            uint lane) {
  thread typename gk::loader_a_t la(A, lda, As, sgi, lane);
  thread LB lb(q, sc, bi, row0, k, Bs, sgi, lane);
  for (int kk = 0; kk < k_iters; kk++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lk_q_al) la.load_unsafe();
    else la.load_rows(tgp_bm);  // K % BK == 0: rows only (load_safe's per-column edge code cost the 768-thread class)
    lb.load(lk_q_al ? short(32767) : tgp_bn);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc.mma(As, Bs);
    la.next();
    lb.next();
  }
}

// D[M, N] = epilogue(A[M, K] @ W^T) for W [N, K] in 8-bit (SWIGLU: W = [gate ; up] [2N, K], D = silu(g) * u).
template <int BM, int BN, int BK, int WM, int WN, bool SWIGLU, bool HD = false, typename OT = half, int BITS = 8,
          bool GELU = false>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void lk_q8_gemm(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* sc [[buffer(2)]],
    const device half* bi [[buffer(3)]], device OT* D [[buffer(4)]], const device half* R [[buffer(5)]],
    const constant LkF16oGemmParams* p [[buffer(6)]], uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  using gk = lkm::Gemm<half, OT, BM, BN, BK, WM, WN, false, true, float>;
  using LB = typename LkQLoaderSel<BITS, BN, BK, WM * WN * 32, HD>::type;
  static_assert(BITS != 44 || (!SWIGLU && gk::tgp_mem_size_b == BN * (BK + 8)), "IQ4: plain GEMM, table after the B tile");
  threadgroup half As[gk::tgp_mem_size_a];
  threadgroup half Bs[gk::tgp_mem_size_b + (BITS == 44 ? 512 : 0)];  // IQ4: + the 256-entry half2 byte table
  const int tid_y = ((tid.y) << p->swizzle_log) + ((tid.x) & ((1 << p->swizzle_log) - 1));
  const int tid_x = (tid.x) >> p->swizzle_log;
  if (p->tiles_n <= tid_x || p->tiles_m <= tid_y) return;
  const int c_row = tid_y * BM, c_col = tid_x * BN;
  const short tgp_bm = min(BM, p->M - c_row), tgp_bn = min(BN, p->N - c_col);
  const device half* Ar = A + size_t(c_row) * p->lda;
  thread typename gk::mma_t acc0(sgi, lane);
  lk_q8_kloop<gk, LB, BM, BK>(Ar, p->lda, q, sc, bi, c_col, tgp_bm, tgp_bn, p->K, p->gemm_k_iterations, As, Bs, acc0,
                                sgi, lane);
  const short2 dims = lk_q_al ? short2(BN, BM) : short2(tgp_bn, tgp_bm);
  if (SWIGLU) {
    thread typename gk::mma_t acc1(sgi, lane);
    lk_q8_kloop<gk, LB, BM, BK>(Ar, p->lda, q, sc, bi, p->N + c_col, tgp_bm, tgp_bn, p->K, p->gemm_k_iterations, As,
                                  Bs, acc1, sgi, lane);
    threadgroup_barrier(mem_flags::mem_none);
    constexpr short NE = decltype(acc0.Ctile)::kElemsPerTile;
    LKM_UNROLL
    for (short i = 0; i < NE; i++) acc0.Ctile.elems()[i] = lko_glu<GELU>(acc0.Ctile.elems()[i], acc1.Ctile.elems()[i]);
  } else {
    threadgroup_barrier(mem_flags::mem_none);
    if (p->has_res) LkoResEpi<OT>::run(acc0, R + size_t(c_row) * p->ldr + c_col, p->ldr, dims);
  }
  if (lk_q_al) acc0.store_result(D + size_t(c_row) * p->ldd + c_col, p->ldd);
  else acc0.store_result_safe(D + size_t(c_row) * p->ldd + c_col, p->ldd, dims);
}
#define LK_Q8_GEMM(BM, BN, BK, WM, WN)                                                                              \
  template [[host_name("lk_q8_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN)]] [[kernel]] void                          \
  lk_q8_gemm<BM, BN, BK, WM, WN, false>(const device half*, const device uchar*, const device half*,                \
                                        const device half*, device half*, const device half*,                       \
                                        const constant LkF16oGemmParams*, uint, uint, uint3);                       \
  template [[host_name("lk_q8_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_swiglu")]] [[kernel]] void               \
  lk_q8_gemm<BM, BN, BK, WM, WN, true>(const device half*, const device uchar*, const device half*,                 \
                                       const device half*, device half*, const device half*,                        \
                                       const constant LkF16oGemmParams*, uint, uint, uint3);                        \
  template [[host_name("lk_q8_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_hd")]] [[kernel]] void                   \
  lk_q8_gemm<BM, BN, BK, WM, WN, false, true>(const device half*, const device uchar*, const device half*,          \
                                              const device half*, device half*, const device half*,                 \
                                              const constant LkF16oGemmParams*, uint, uint, uint3);                 \
  template [[host_name("lk_q8_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_swiglu_hd")]] [[kernel]] void            \
  lk_q8_gemm<BM, BN, BK, WM, WN, true, true>(const device half*, const device uchar*, const device half*,           \
                                             const device half*, device half*, const device half*,                  \
                                             const constant LkF16oGemmParams*, uint, uint, uint3);
LK_Q8_GEMM(32, 32, 32, 2, 2)
// float output, no epilogue (B11: the split SwiGLU = one GEMM over the [gate ; up] rows + lk_f16o_swiglu_rows)
#define LK_Q8_GEMM_F32(BM, BN, BK, WM, WN)                                                                          \
  template [[host_name("lk_q8_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_f32")]] [[kernel]] void                   \
  lk_q8_gemm<BM, BN, BK, WM, WN, false, false, float>(const device half*, const device uchar*, const device half*,  \
                                                      const device half*, device float*, const device half*,        \
                                                      const constant LkF16oGemmParams*, uint, uint, uint3);
LK_Q8_GEMM_F32(32, 32, 32, 2, 2)
LK_Q8_GEMM_F32(64, 64, 32, 2, 2)
LK_Q8_GEMM(64, 32, 32, 2, 2)
LK_Q8_GEMM(64, 64, 32, 2, 2)
LK_Q8_GEMM(32, 32, 64, 2, 2)
LK_Q8_GEMM(64, 32, 64, 2, 2)
LK_Q8_GEMM(64, 64, 64, 2, 2)
LK_Q8_GEMM(128, 64, 32, 4, 2)  // B11: each weight tile dequantized once per 128 rows
LK_Q8_GEMM(128, 32, 32, 4, 1)
// 4-bit (BITS = 4): lk_q4_gemm_* (same names / tiles)
#define LK_Q4_GEMM(BM, BN, BK, WM, WN)                                                                              \
  template [[host_name("lk_q4_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN)]] [[kernel]] void                          \
  lk_q8_gemm<BM, BN, BK, WM, WN, false, false, half, 4>(const device half*, const device uchar*, const device half*,\
                                        const device half*, device half*, const device half*,                       \
                                        const constant LkF16oGemmParams*, uint, uint, uint3);                       \
  template [[host_name("lk_q4_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_swiglu")]] [[kernel]] void               \
  lk_q8_gemm<BM, BN, BK, WM, WN, true, false, half, 4>(const device half*, const device uchar*, const device half*, \
                                       const device half*, device half*, const device half*,                        \
                                       const constant LkF16oGemmParams*, uint, uint, uint3);                        \
  template [[host_name("lk_q4_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_hd")]] [[kernel]] void                   \
  lk_q8_gemm<BM, BN, BK, WM, WN, false, true, half, 4>(const device half*, const device uchar*, const device half*, \
                                              const device half*, device half*, const device half*,                 \
                                              const constant LkF16oGemmParams*, uint, uint, uint3);                 \
  template [[host_name("lk_q4_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_swiglu_hd")]] [[kernel]] void            \
  lk_q8_gemm<BM, BN, BK, WM, WN, true, true, half, 4>(const device half*, const device uchar*, const device half*,  \
                                             const device half*, device half*, const device half*,                  \
                                             const constant LkF16oGemmParams*, uint, uint, uint3);
LK_Q4_GEMM(32, 32, 32, 2, 2)
LK_Q4_GEMM(64, 32, 32, 2, 2)
LK_Q4_GEMM(64, 64, 32, 2, 2)
LK_Q4_GEMM(32, 32, 64, 2, 2)
LK_Q4_GEMM(64, 32, 64, 2, 2)
LK_Q4_GEMM(64, 64, 64, 2, 2)
LK_Q4_GEMM(128, 64, 32, 4, 2)
LK_Q4_GEMM(128, 32, 32, 4, 1)
#define LK_Q4_GEMM_F32(BM, BN, BK, WM, WN)                                                                          \
  template [[host_name("lk_q4_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_f32")]] [[kernel]] void                   \
  lk_q8_gemm<BM, BN, BK, WM, WN, false, false, float, 4>(const device half*, const device uchar*, const device half*,\
                                                      const device half*, device float*, const device half*,        \
                                                      const constant LkF16oGemmParams*, uint, uint, uint3);
LK_Q4_GEMM_F32(32, 32, 32, 2, 2)
LK_Q4_GEMM_F32(64, 64, 32, 2, 2)
// Q4_0 GeGLU as one GEMM (2026-12-15, f16.q40_geglu_gu): a 64x64 tile over 32 gate rows + the matching 32 up rows of
// W = [gate ; up] (the loader's upper half starts at row N). With 2 x 2 simdgroups a lane's fragment j covers columns
// sn + 16 j, so fragment j (< 2: gate column c) and j + 2 (up column c + 32) sit in the same lane: the GLU runs in
// registers and the tile stores 64 x 32 halves. No float [M, 2N] intermediate, one dispatch (the pairing of adjacent
// 32-column blocks of fused GEMM + SwiGLU epilogues). N % 32 == 0, K % 32 == 0.
template <bool GELU>
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_q40_gemm_gu(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* sc [[buffer(2)]],
    const device half* bi [[buffer(3)]], device half* D [[buffer(4)]], const device half* R [[buffer(5)]],
    const constant LkF16oGemmParams* p [[buffer(6)]], uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr int BM = 64, BN = 64, BK = 32, WM = 2, WN = 2;
  using gk = lkm::Gemm<half, half, BM, BN, BK, WM, WN, false, true, float>;
  using LB = LkQ4LoaderB<BN, BK, WM * WN * 32, true, true>;
  static_assert(LB::NROWS == 1 && gk::mma_t::TN == 4, "q40 gu: one B row per thread, 4 column fragments per lane");
  threadgroup half As[gk::tgp_mem_size_a];
  threadgroup half Bs[gk::tgp_mem_size_b];
  const int tid_y = ((tid.y) << p->swizzle_log) + ((tid.x) & ((1 << p->swizzle_log) - 1));
  const int tid_x = (tid.x) >> p->swizzle_log;
  if (p->tiles_n <= tid_x || p->tiles_m <= tid_y) return;
  const int c_row = tid_y * BM, c_out = tid_x * (BN / 2);
  const short tgp_bm = min(BM, p->M - c_row);
  thread typename gk::mma_t acc(sgi, lane);
  thread typename gk::loader_a_t la(A + size_t(c_row) * p->lda, p->lda, As, sgi, lane);
  thread LB lb(q, sc, bi, c_out, p->K, Bs, sgi, lane, p->N - BN / 2);
  for (int kk = 0; kk < p->gemm_k_iterations; kk++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lk_q_al) la.load_unsafe();
    else la.load_rows(tgp_bm);
    lb.load(short(32767));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc.mma(As, Bs);
    la.next();
    lb.next();
  }
  device half* d0 = D + size_t(c_row + acc.sm) * p->ldd + c_out + acc.sn;
  LKM_UNROLL
  for (short i = 0; i < gk::mma_t::TM; ++i) {
    const short r = i * gk::mma_t::TM_stride;
    if (!lk_q_al && acc.sm + r >= tgp_bm) continue;
    LKM_UNROLL
    for (short j = 0; j < 2; ++j) {
      const thread auto& gv = acc.Ctile.frag_at(i, j);
      const thread auto& uv = acc.Ctile.frag_at(i, j + 2);
      device half* d = d0 + r * p->ldd + j * gk::mma_t::TN_stride;
      d[0] = half(lko_glu<GELU>(gv.x, uv.x));
      d[1] = half(lko_glu<GELU>(gv.y, uv.y));
    }
  }
}
template [[host_name("lk_q40_gemm_gu_geglu")]] [[kernel]] void lk_q40_gemm_gu<true>(
    const device half*, const device uchar*, const device half*, const device half*, device half*, const device half*,
    const constant LkF16oGemmParams*, uint, uint, uint3);

// ---- MoE grouped expert GEMMs (Gemma 4 26B-A4B prefill, G26.10): the rows routed to one expert form tiles of up to BM
// rows (lk_moe_map: perm = the slots sorted by expert, tiles = (expert, first sorted row, rows)); grid (N / 32 or N / 64
// column tiles, max tiles), tiles past the real count exit. A tile reads its expert's Q4_0 rows once per BM routed rows
// (weight-stationary: the steel MMA on threadgroup tiles, LkQ4LoaderB's exact subnormal decode). A rows are gathered
// (GU: x[perm[r] / k], the input shared by a token's k slots) or contiguous (down: GU's output, stored in sorted
// order); padded rows load zeros and are never stored.
// GU: gate_up + GeGLU, a 64-wide tile = 32 gate + the matching 32 up columns (lk_q40_gemm_gu's pairing; weights
// [gate ; up] per expert, 2N rows), out[r, N] in sorted order. !GU: down, out[perm[r], N] (slot order, unweighted).
struct LkMoeGroupedParams {
  int K, N, kk;
};
// FULL (G26X.8, 2026-12-20): every tile has BM rows (the moe.grouped_big whole-block list): no row masks and no
// row-skipping MMA loop. M2-class GPUs reserve a kernel's PEAK registers, and the partial-tile paths set them.
template <int BM, bool GU, bool FULL = false>
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_moe_grouped_q40(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* sc [[buffer(2)]],
    const device int* perm [[buffer(3)]], const device int4* tiles [[buffer(4)]], const device int* ntiles [[buffer(5)]],
    device half* D [[buffer(6)]], const constant LkMoeGroupedParams& p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr int BN = 64, BK = 32, WM = 2, WN = 2;
  using gk = lkm::Gemm<half, half, BM, BN, BK, WM, WN, false, true, float>;
  using LB = LkQ4LoaderB<BN, BK, WM * WN * 32, true, true>;
  constexpr int LDA = gk::lda_tgp, CH = BM * BK / 128, TPR = BK / CH;
  static_assert(CH % 4 == 0 && TPR * CH == BK, "A loader: half4 chunks");
  static_assert(!GU || (LB::NROWS == 1 && gk::mma_t::TN == 4), "GU: one B row per thread, 4 column fragments");
  threadgroup half As[gk::tgp_mem_size_a];
  threadgroup half Bs[gk::tgp_mem_size_b];
  const int tile = int(tid.y);
  if (tile >= ntiles[0]) return;
  const int4 te = tiles[tile];  // (expert, first sorted row, rows, -)
  const int e = te.x, r0 = te.y, rows = FULL ? BM : te.z, K = p.K, N = p.N;
  const int c0 = int(tid.x) * (GU ? BN / 2 : BN);
  // A loader: thread t -> tile row t / TPR, columns (t % TPR) CH .. + CH
  const int t = int(sgi * 32 + lane), ar = t / TPR, ac = (t % TPR) * CH;
  const bool aok = FULL || ar < rows;
  const int src = aok ? (GU ? perm[r0 + ar] / p.kk : r0 + ar) : 0;
  const device half* ap = A + size_t(src) * K + ac;
  threadgroup half* ad = As + ar * LDA + ac;
  // B: expert e's rows (GU: 2N rows [gate ; up], the tile's upper half at + N - BN / 2)
  const size_t erows = size_t(e) * (GU ? 2 * N : N);
  thread LB lb(q + erows * (K / 2), sc + erows * (K / 32), sc + erows * (K / 32), c0, K, Bs, sgi, lane,
               GU ? N - BN / 2 : 0);
  thread typename gk::mma_t acc(sgi, lane);
  const short bvalid = GU ? short(32767) : short(min(BN, N - c0));
  // row fragments of this simdgroup holding real rows (fragment i = tile rows 8 (sgi / WN) + 8 WM i ..)
  const short nfr = short(clamp((rows - 8 * int(sgi / WN) + 8 * WM - 1) / (8 * WM), 0, int(gk::mma_t::TM)));
  for (int k0 = 0; k0 < K; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    LKM_UNROLL
    for (int c = 0; c < CH; c += 4)
      *reinterpret_cast<threadgroup half4*>(ad + c) =
          aok ? *reinterpret_cast<const device half4*>(ap + k0 + c) : half4(0.0h);
    lb.load(bvalid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (FULL || nfr == gk::mma_t::TM) acc.mma(As, Bs);  // full fragments: the hinted loop
    else acc.mma_rows(As, Bs, nfr);
    lb.next();
  }
  LKM_UNROLL
  for (short i = 0; i < gk::mma_t::TM; ++i) {
    const int r = acc.sm + i * gk::mma_t::TM_stride;
    if (!FULL && r >= rows) continue;
    if (GU) {
      device half* d = D + size_t(r0 + r) * N + c0 + acc.sn;
      LKM_UNROLL
      for (short j = 0; j < 2; ++j) {
        const thread auto& gv = acc.Ctile.frag_at(i, j);
        const thread auto& uv = acc.Ctile.frag_at(i, j + 2);
        d[j * gk::mma_t::TN_stride] = half(lko_glu<true>(gv.x, uv.x));
        d[j * gk::mma_t::TN_stride + 1] = half(lko_glu<true>(gv.y, uv.y));
      }
    } else {
      device half* d = D + size_t(perm[r0 + r]) * N + c0 + acc.sn;
      LKM_UNROLL
      for (short j = 0; j < gk::mma_t::TN; ++j) {
        const thread auto& v = acc.Ctile.frag_at(i, j);
        const int c = c0 + acc.sn + j * gk::mma_t::TN_stride;
        if (c < N) d[j * gk::mma_t::TN_stride] = half(v.x);
        if (c + 1 < N) d[j * gk::mma_t::TN_stride + 1] = half(v.y);
      }
    }
  }
}
#define LK_MOE_GROUPED(BM)                                                                                          \
  template [[host_name("lk_moe_grouped_gu_q40_" #BM)]] [[kernel]] void lk_moe_grouped_q40<BM, true>(               \
      const device half*, const device uchar*, const device half*, const device int*, const device int4*,          \
      const device int*, device half*, const constant LkMoeGroupedParams&, uint, uint, uint3);                      \
  template [[host_name("lk_moe_grouped_dn_q40_" #BM)]] [[kernel]] void lk_moe_grouped_q40<BM, false>(              \
      const device half*, const device uchar*, const device half*, const device int*, const device int4*,          \
      const device int*, device half*, const constant LkMoeGroupedParams&, uint, uint, uint3);
LK_MOE_GROUPED(16)
LK_MOE_GROUPED(32)
LK_MOE_GROUPED(64)
template [[host_name("lk_moe_grouped_gu_q40_64f")]] [[kernel]] void lk_moe_grouped_q40<64, true, true>(
    const device half*, const device uchar*, const device half*, const device int*, const device int4*, const device int*,
    device half*, const constant LkMoeGroupedParams&, uint, uint, uint3);
template [[host_name("lk_moe_grouped_dn_q40_64f")]] [[kernel]] void lk_moe_grouped_q40<64, false, true>(
    const device half*, const device uchar*, const device half*, const device int*, const device int4*, const device int*,
    device half*, const constant LkMoeGroupedParams&, uint, uint, uint3);
// Q4_0 (BITS 40, the Gemma 4 port): lk_q40_gemm_* (+ _geglu, _hd, _f32)
#define LK_Q40_GEMM(BM, BN, BK, WM, WN, HD, SFX)                                                                    \
  template [[host_name("lk_q40_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN SFX)]] [[kernel]] void                     \
  lk_q8_gemm<BM, BN, BK, WM, WN, false, HD, half, 40>(const device half*, const device uchar*, const device half*,  \
                                                      const device half*, device half*, const device half*,         \
                                                      const constant LkF16oGemmParams*, uint, uint, uint3);         \
  template [[host_name("lk_q40_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_geglu" SFX)]] [[kernel]] void            \
  lk_q8_gemm<BM, BN, BK, WM, WN, true, HD, half, 40, true>(const device half*, const device uchar*,                 \
                                                           const device half*, const device half*, device half*,    \
                                                           const device half*, const constant LkF16oGemmParams*,    \
                                                           uint, uint, uint3);
#define LK_Q40_GEMM2(BM, BN, BK, WM, WN) LK_Q40_GEMM(BM, BN, BK, WM, WN, false, "") LK_Q40_GEMM(BM, BN, BK, WM, WN, true, "_hd")
LK_Q40_GEMM2(32, 32, 32, 2, 2)
LK_Q40_GEMM2(64, 32, 32, 2, 2)
LK_Q40_GEMM2(64, 64, 32, 2, 2)
LK_Q40_GEMM2(128, 64, 32, 4, 2)
LK_Q40_GEMM2(128, 32, 32, 4, 1)
LK_Q40_GEMM2(32, 32, 64, 2, 2)
LK_Q40_GEMM2(64, 64, 64, 2, 2)
template [[host_name("lk_q40_gemm_32x32x32_2x2_f32")]] [[kernel]] void lk_q8_gemm<32, 32, 32, 2, 2, false, false, float, 40>(
    const device half*, const device uchar*, const device half*, const device half*, device float*, const device half*,
    const constant LkF16oGemmParams*, uint, uint, uint3);
template [[host_name("lk_q40_gemm_64x64x32_2x2_f32")]] [[kernel]] void lk_q8_gemm<64, 64, 32, 2, 2, false, false, float, 40>(
    const device half*, const device uchar*, const device half*, const device half*, device float*, const device half*,
    const constant LkF16oGemmParams*, uint, uint, uint3);
// float output with the exact half dequant (the split GeGLU's gate|up GEMM, 2026-12-15)
template [[host_name("lk_q40_gemm_32x32x32_2x2_f32_hd")]] [[kernel]] void lk_q8_gemm<32, 32, 32, 2, 2, false, true, float, 40>(
    const device half*, const device uchar*, const device half*, const device half*, device float*, const device half*,
    const constant LkF16oGemmParams*, uint, uint, uint3);
template [[host_name("lk_q40_gemm_64x64x32_2x2_f32_hd")]] [[kernel]] void lk_q8_gemm<64, 64, 32, 2, 2, false, true, float, 40>(
    const device half*, const device uchar*, const device half*, const device half*, device float*, const device half*,
    const constant LkF16oGemmParams*, uint, uint, uint3);
// Q8_0 (BITS 80): lk_q80_gemm_* (same names / tiles)
#define LK_Q80_GEMM(BM, BN, BK, WM, WN)                                                                             \
  template [[host_name("lk_q80_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN)]] [[kernel]] void                         \
  lk_q8_gemm<BM, BN, BK, WM, WN, false, false, half, 80>(const device half*, const device uchar*, const device half*,\
                                        const device half*, device half*, const device half*,                       \
                                        const constant LkF16oGemmParams*, uint, uint, uint3);                       \
  template [[host_name("lk_q80_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_swiglu")]] [[kernel]] void              \
  lk_q8_gemm<BM, BN, BK, WM, WN, true, false, half, 80>(const device half*, const device uchar*, const device half*, \
                                       const device half*, device half*, const device half*,                        \
                                       const constant LkF16oGemmParams*, uint, uint, uint3);                        \
  template [[host_name("lk_q80_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_hd")]] [[kernel]] void                  \
  lk_q8_gemm<BM, BN, BK, WM, WN, false, true, half, 80>(const device half*, const device uchar*, const device half*, \
                                              const device half*, device half*, const device half*,                 \
                                              const constant LkF16oGemmParams*, uint, uint, uint3);                 \
  template [[host_name("lk_q80_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_swiglu_hd")]] [[kernel]] void           \
  lk_q8_gemm<BM, BN, BK, WM, WN, true, true, half, 80>(const device half*, const device uchar*, const device half*,  \
                                             const device half*, device half*, const device half*,                  \
                                             const constant LkF16oGemmParams*, uint, uint, uint3);
LK_Q80_GEMM(32, 32, 32, 2, 2)
LK_Q80_GEMM(64, 32, 32, 2, 2)
LK_Q80_GEMM(64, 64, 32, 2, 2)
LK_Q80_GEMM(32, 32, 64, 2, 2)
LK_Q80_GEMM(64, 32, 64, 2, 2)
LK_Q80_GEMM(64, 64, 64, 2, 2)
LK_Q80_GEMM(128, 64, 32, 4, 2)
LK_Q80_GEMM(128, 32, 32, 4, 1)
#define LK_QK_GEMM(P, B, BM, BN, BK, WM, WN)                                                                        \
  template [[host_name("lk_" #P "_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN)]] [[kernel]] void                       \
  lk_q8_gemm<BM, BN, BK, WM, WN, false, false, half, B>(const device half*, const device uchar*, const device half*, \
                                        const device half*, device half*, const device half*,                       \
                                        const constant LkF16oGemmParams*, uint, uint, uint3);                       \
  template [[host_name("lk_" #P "_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_swiglu")]] [[kernel]] void            \
  lk_q8_gemm<BM, BN, BK, WM, WN, true, false, half, B>(const device half*, const device uchar*, const device half*,  \
                                       const device half*, device half*, const device half*,                        \
                                       const constant LkF16oGemmParams*, uint, uint, uint3);
#define LK_QK_GEMM_HD(P, B, BM, BN, BK, WM, WN)                                                                     \
  template [[host_name("lk_" #P "_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_hd")]] [[kernel]] void                 \
  lk_q8_gemm<BM, BN, BK, WM, WN, false, true, half, B>(const device half*, const device uchar*, const device half*,  \
                                        const device half*, device half*, const device half*,                       \
                                        const constant LkF16oGemmParams*, uint, uint, uint3);                       \
  template [[host_name("lk_" #P "_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN "_swiglu_hd")]] [[kernel]] void         \
  lk_q8_gemm<BM, BN, BK, WM, WN, true, true, half, B>(const device half*, const device uchar*, const device half*,   \
                                       const device half*, device half*, const device half*,                        \
                                       const constant LkF16oGemmParams*, uint, uint, uint3);
#define LK_QK_GEMM_ALL(P, B)                                                                                         \
  LK_QK_GEMM(P, B, 32, 32, 32, 2, 2) LK_QK_GEMM(P, B, 64, 32, 32, 2, 2) LK_QK_GEMM(P, B, 64, 64, 32, 2, 2)        \
  LK_QK_GEMM(P, B, 128, 64, 32, 4, 2) LK_QK_GEMM(P, B, 128, 32, 32, 4, 1)                                          \
  LK_QK_GEMM_HD(P, B, 32, 32, 32, 2, 2) LK_QK_GEMM_HD(P, B, 64, 32, 32, 2, 2) LK_QK_GEMM_HD(P, B, 64, 64, 32, 2, 2) \
  LK_QK_GEMM_HD(P, B, 128, 64, 32, 4, 2) LK_QK_GEMM_HD(P, B, 128, 32, 32, 4, 1)                                    \
  template [[host_name("lk_" #P "_gemm_32x32x32_2x2_f32")]] [[kernel]] void                                         \
  lk_q8_gemm<32, 32, 32, 2, 2, false, false, float, B>(const device half*, const device uchar*, const device half*,  \
      const device half*, device float*, const device half*, const constant LkF16oGemmParams*, uint, uint, uint3); \
  template [[host_name("lk_" #P "_gemm_64x64x32_2x2_f32")]] [[kernel]] void                                         \
  lk_q8_gemm<64, 64, 32, 2, 2, false, false, float, B>(const device half*, const device uchar*, const device half*,  \
      const device half*, device float*, const device half*, const constant LkF16oGemmParams*, uint, uint, uint3); \
  template [[host_name("lk_" #P "_gemm_sk_64x64x32_2x2")]] [[kernel]] void lk_q8_gemm_sk<64, 64, 32, 2, 2, B>(      \
      const device half*, const device uchar*, const device half*, const device half*, device float*,               \
      const constant LkF16oSkParams*, uint, uint, uint3);                                                           \
  template [[host_name("lk_" #P "_gemm_sk_32x32x32_2x2")]] [[kernel]] void lk_q8_gemm_sk<32, 32, 32, 2, 2, B>(      \
      const device half*, const device uchar*, const device half*, const device half*, device float*,               \
      const constant LkF16oSkParams*, uint, uint, uint3);                                                           \
  template [[host_name("lk_" #P "_gemm_sk_64x64x32_2x2_hd")]] [[kernel]] void                                       \
  lk_q8_gemm_sk<64, 64, 32, 2, 2, B, true>(const device half*, const device uchar*, const device half*,             \
      const device half*, device float*, const constant LkF16oSkParams*, uint, uint, uint3);                        \
  template [[host_name("lk_" #P "_gemm_sk_32x32x32_2x2_hd")]] [[kernel]] void                                       \
  lk_q8_gemm_sk<32, 32, 32, 2, 2, B, true>(const device half*, const device uchar*, const device half*,             \
      const device half*, device float*, const constant LkF16oSkParams*, uint, uint, uint3);
template [[host_name("lk_q80_gemm_32x32x32_2x2_f32")]] [[kernel]] void lk_q8_gemm<32, 32, 32, 2, 2, false, false, float, 80>(
    const device half*, const device uchar*, const device half*, const device half*, device float*, const device half*,
    const constant LkF16oGemmParams*, uint, uint, uint3);
template [[host_name("lk_q80_gemm_64x64x32_2x2_f32")]] [[kernel]] void lk_q8_gemm<64, 64, 32, 2, 2, false, false, float, 80>(
    const device half*, const device uchar*, const device half*, const device half*, device float*, const device half*,
    const constant LkF16oGemmParams*, uint, uint, uint3);

#define LK_IQ4_GEMM(BM, BN, BK, WM, WN)                                                                             \
  template [[host_name("lk_iq4_gemm_" #BM "x" #BN "x" #BK "_" #WM "x" #WN)]] [[kernel]] void                         \
  lk_q8_gemm<BM, BN, BK, WM, WN, false, false, half, 44>(const device half*, const device uchar*, const device half*, \
                                        const device half*, device half*, const device half*,                       \
                                        const constant LkF16oGemmParams*, uint, uint, uint3);
LK_IQ4_GEMM(32, 32, 32, 2, 2)
LK_IQ4_GEMM(64, 32, 32, 2, 2)
LK_IQ4_GEMM(64, 64, 32, 2, 2)
LK_IQ4_GEMM(128, 64, 32, 4, 2)

// ---- 8-bit few-row GEMM (2 <= M <= 16; B11): lk_f16o_gemm_fr with int8 weights ---------------------------------------
// llama.cpp's kernel_mul_mv_mma (PR #29869) / MLX affine_qmv_mma structure: weights straight into 8x8 float fragments
// (no threadgroup staging), K split across the NSG simdgroups, one threadgroup reduction. Each lane reads 16
// contiguous bytes of one row per 64-wide K chunk = one quantization group: one scale / bias per row and chunk. The
// weight is rounded to half (half(fma(s, q, b)), the dequant_q8 value), so every M > 1 path computes x @ f16(w)^T.
// BITS = 4 (q packed u8[N, K / 2]): each lane reads 8 bytes = the same 16 values of the row's group.
// HD (4-bit): nibbles -> half exactly ((v | 0x6400) - 1024 on 0x000f000f lanes) + one half fma (the same f16 weight).
template <uint NT, uint RT, bool SWIGLU, uint BITS = 8, bool HD = false, bool GELU = false>
[[kernel]] void lk_q8_gemm_fr(const device half* x [[buffer(0)]], const device uchar* q [[buffer(1)]],
                              const device half* sc [[buffer(2)]], const device half* bi [[buffer(3)]],
                              device half* out [[buffer(4)]], const device half* res [[buffer(5)]],
                              constant LkF16oFrParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                              ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint NW = SWIGLU ? 2 * NT : NT;
  threadgroup float red[4096];
  // BITS 44 (IQ4_NL / IQ4_XS codebook, the Qwen3.8 port): a byte-indexed half2 table (kv[b & 15], kv[b >> 4])
  threadgroup half2 iq4tab[BITS == 44 ? 256 : 1];
  if (BITS == 44) {
    for (uint i = sg * 32 + lane; i < 256; i += p.nsg * 32) iq4tab[i] = half2(kLkIq4Tab[i & 15u], kLkIq4Tab[i >> 4]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const short fm = lko_fr_fm(lane), fn = lko_fr_fn(lane);
  const uint r0 = tg.x * (8 * NT), m0 = tg.y * (8 * RT), k = p.k, n = p.n, G = k / 64;
  constexpr bool QK = BITS == 41 || BITS == 51 || BITS == 61;  // Q4_K / Q5_K / Q6_K: nibbles + meta planes (per-row byte pointers below)
  constexpr bool MX = BITS == 88 || BITS == 84;  // MX: E8M0 scale bytes per 32 (sp = the row's scale bytes)
  constexpr uint QB = BITS == 4 || BITS == 40 || QK || BITS == 84 || BITS == 44 ? 2 : 1;  // values per byte
  // Q8_0: the lane's 16 bytes of a 64-chunk lie in block 2g + (fn / 2) / 2 of the row (scales f16[N, K / 32])
  const uint qb = (fn / 2) / 2;
  const device uchar* wp[NW];
  const device half* sp[NW];
  const device half* bp[NW];
  _Pragma("clang loop unroll(full)")
  for (uint t = 0; t < NT; ++t) {
    const uint row = min(r0 + 8 * t + fm, n - 1);
    wp[t] = q + size_t(row) * (k / QB) + 16 / QB * (fn / 2);
    // QK: sp = Q4_K meta row (16 B per 256) or Q6_K high-bit row (k / 4 B); bp = Q6_K meta row (20 B per 256)
    sp[t] = MX ? reinterpret_cast<const device half*>(reinterpret_cast<const device uchar*>(sc) + size_t(row) * (k / 32))
          : BITS == 44 ? reinterpret_cast<const device half*>(reinterpret_cast<const device float*>(sc) + size_t(row) * (k / 32))
          : QK ? reinterpret_cast<const device half*>(reinterpret_cast<const device uchar*>(sc) + size_t(row) * (BITS == 41 ? lk_q4k_meta_row(k) : BITS == 51 ? k / 8 : k / 4))
               : sc + size_t(row) * G * (BITS == 80 || BITS == 40 ? 2 : 1);
    bp[t] = QK ? reinterpret_cast<const device half*>(reinterpret_cast<const device uchar*>(bi) + size_t(row) * (BITS == 51 ? lk_q4k_meta_row(k) : (k / 256) * 20))
               : bi + size_t(row) * G;
    if (SWIGLU) {
      wp[NT + t] = q + size_t(n + row) * (k / QB) + 16 / QB * (fn / 2);
      sp[NT + t] = MX ? reinterpret_cast<const device half*>(reinterpret_cast<const device uchar*>(sc) + size_t(n + row) * (k / 32))
                 : QK ? reinterpret_cast<const device half*>(reinterpret_cast<const device uchar*>(sc) + size_t(n + row) * (BITS == 41 ? lk_q4k_meta_row(k) : BITS == 51 ? k / 8 : k / 4))
                      : sc + size_t(n + row) * G * (BITS == 80 || BITS == 40 ? 2 : 1);
      bp[NT + t] = QK ? reinterpret_cast<const device half*>(reinterpret_cast<const device uchar*>(bi) + size_t(n + row) * (BITS == 51 ? lk_q4k_meta_row(k) : (k / 256) * 20))
                      : bi + size_t(n + row) * G;
    }
  }
  const device half* xp[RT][2];
  _Pragma("clang loop unroll(full)")
  for (uint rt = 0; rt < RT; ++rt) {
    _Pragma("clang loop unroll(full)")
    for (uint e = 0; e < 2; ++e) {
      const uint row = min(m0 + 8 * rt + fn + e, p.m - 1);
      xp[rt][e] = x + size_t(row) * k + 16 * (fm / 2) + 8 * (fm % 2);
    }
  }
  simdgroup_float8x8 mc[RT][NW];
  _Pragma("clang loop unroll(full)")
  for (uint rt = 0; rt < RT; ++rt) {
    _Pragma("clang loop unroll(full)")
    for (uint t = 0; t < NW; ++t) mc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
  }
  for (uint g = sg; g < G; g += p.nsg) {
    simdgroup_float8x8 mb[RT][8];
    _Pragma("clang loop unroll(full)")
    for (uint rt = 0; rt < RT; ++rt) {
      const half4 a0 = *(const device half4*)(xp[rt][0] + 64 * g), a1 = *(const device half4*)(xp[rt][0] + 64 * g + 4);
      const half4 b0 = *(const device half4*)(xp[rt][1] + 64 * g), b1 = *(const device half4*)(xp[rt][1] + 64 * g + 4);
      _Pragma("clang loop unroll(full)")
      for (uint s = 0; s < 4; ++s) {
        mb[rt][s].thread_elements()[0] = float(a0[s]);
        mb[rt][s].thread_elements()[1] = float(b0[s]);
        mb[rt][s + 4].thread_elements()[0] = float(a1[s]);
        mb[rt][s + 4].thread_elements()[1] = float(b1[s]);
      }
    }
    _Pragma("clang loop unroll(full)")
    for (uint t = 0; t < NW; ++t) {
      half4 w0, w1, w2, w3;
      if (QK) {  // 16 values k0 .. k0 + 15 of the row: w = s q - o (Q4_K) / s (q - 32) (Q6_K) in float, one rounding
        const uint k0 = 64 * g + 16 * (fn / 2);
        const uint2 v = *(const device uint2*)(wp[t] + 32 * g);
        float4 f[4];
        // HD: f holds the raw subnormals (q x 2^-24 for nibbles at bits 0-3 of a half, q x 2^-20 at bits 4-7); the unit
        // goes into the scale (2026-12-19: fma(s / u, q u, -o) = the same exact product and one rounding, bit-identical;
        // was one fmul per value to scale f back to integers)
        const float4 su = !HD ? float4(1.0f) : BITS == 51 ? float4(16777216.0f) : float4(16777216.0f, 1048576.0f, 16777216.0f, 1048576.0f);
        if (HD) {  // subnormal decode (2026-12-17): masked nibbles / high bits read as f16 subnormals, scaled back to the
                   // exact integers by powers of two (no shifts but one per uint, no int -> float converts); then the
                   // same float formula and the same one rounding to half as below: bit-identical weights
          // Q5_K / Q6_K (2026-12-19): the 5th bits / 2-bit highs merged into the patterns (lk_q5k_sn_pat / lk_q6k_sn_pat,
          // as in the GEMV): one subnormal per value, no fma per bit (Q5_K patterns all in 2^-24 units). Q6_K 16 rows
          // -2.5..-4.9 %; Q5_K lost (+1.7 %, 72 -> 75 GPRs) until the unit went into the scale, then 73 -> 71 GPRs, -1..-3 %.
          uint2 hw6 = 0;
          if (BITS == 51) {
            const uchar2 hb = *reinterpret_cast<const device packed_uchar2*>(reinterpret_cast<const device uchar*>(sp[t]) + k0 / 8);
            hw6 = uint2(hb.x, hb.y);
          } else if (BITS == 61) {
            hw6 = as_type<uint2>(ushort4(*reinterpret_cast<const device packed_uchar4*>(reinterpret_cast<const device uchar*>(sp[t]) + k0 / 4)));
          }
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 2; ++j) {
            const uint u = j == 0 ? v.x : v.y;
            half2 a, b, c, d;
            if (BITS == 51) {
              lk_q5k_sn_pat(u, hw6[j], a, b, c, d);
            } else if (BITS == 61) {
              lk_q6k_sn_pat(u, hw6[j], a, b, c, d);
            } else {
              const uint u8 = u >> 8;
              a = as_type<half2>(u & 0x000f000fu), b = as_type<half2>(u & 0x00f000f0u);
              c = as_type<half2>(u8 & 0x000f000fu), d = as_type<half2>(u8 & 0x00f000f0u);
            }
            f[2 * j] = float4(a.x, b.x, c.x, d.x);
            f[2 * j + 1] = float4(a.y, b.y, c.y, d.y);
          }
        } else {
          f[0] = float4(v.x & 0xfu, (v.x >> 4) & 0xfu, (v.x >> 8) & 0xfu, (v.x >> 12) & 0xfu);
          f[1] = float4((v.x >> 16) & 0xfu, (v.x >> 20) & 0xfu, (v.x >> 24) & 0xfu, v.x >> 28);
          f[2] = float4(v.y & 0xfu, (v.y >> 4) & 0xfu, (v.y >> 8) & 0xfu, (v.y >> 12) & 0xfu);
          f[3] = float4((v.y >> 16) & 0xfu, (v.y >> 20) & 0xfu, (v.y >> 24) & 0xfu, v.y >> 28);
        }
        if (BITS == 41) {
          const float2 so = lk_q4k_so(reinterpret_cast<const device uchar*>(sp[t]), k0);
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 4; ++j) f[j] = fma(so.x * su, f[j], -so.y);
        } else if (BITS == 51 && HD) {  // the 5th bits are already in f
          const float2 so = lk_q4k_so(reinterpret_cast<const device uchar*>(bp[t]), k0);
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 4; ++j) f[j] = fma(so.x * su, f[j], -so.y);
        } else if (BITS == 61 && HD) {  // the high bits are already in f
          const float s6 = lk_q6k_s(reinterpret_cast<const device uchar*>(bp[t]), k0);
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 4; ++j) f[j] = fma(s6 * su, f[j], -32.0f * s6);  // s6 (q - 32), exact -32 s6, one rounding
        } else if (BITS == 51) {  // Q5_K: sp = the row's 5th-bit plane (2 bytes per 16 values), bp = its meta
          const uint hb = *reinterpret_cast<const device ushort*>(reinterpret_cast<const device uchar*>(sp[t]) + k0 / 8);
          const float2 so = lk_q4k_so(reinterpret_cast<const device uchar*>(bp[t]), k0);
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 4; ++j) {
            const uint hv = hb >> (4 * j);
            f[j] = fma(so.x, f[j] + 16.0f * float4(hv & 1u, (hv >> 1) & 1u, (hv >> 2) & 1u, (hv >> 3) & 1u), -so.y);
          }
        } else {
          const uchar4 hb = as_type<uchar4>(*reinterpret_cast<const device uint*>(reinterpret_cast<const device uchar*>(sp[t]) + k0 / 4));
          const float s6 = lk_q6k_s(reinterpret_cast<const device uchar*>(bp[t]), k0);
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 4; ++j) {
            const uint hv = hb[j];
            f[j] = s6 * (f[j] + 16.0f * float4(hv & 3u, (hv >> 2) & 3u, (hv >> 4) & 3u, hv >> 6) - 32.0f);
          }
        }
        w0 = half4(f[0]), w1 = half4(f[1]), w2 = half4(f[2]), w3 = half4(f[3]);
      } else if (MX) {  // the lane's 16 values lie in block 2g + qb: exact f16(w) (lk_mx.h)
        const float s_ = lk_mx_scale(reinterpret_cast<const device uchar*>(sp[t])[2 * g + qb], BITS);
        if (BITS == 88) {
          const uint4 v = *(const device uint4*)(wp[t] + 64 * g);
          w0 = lk_mx_w4(lk_mx8_raw4(v.x), s_), w1 = lk_mx_w4(lk_mx8_raw4(v.y), s_);
          w2 = lk_mx_w4(lk_mx8_raw4(v.z), s_), w3 = lk_mx_w4(lk_mx8_raw4(v.w), s_);
        } else {
          const uint2 v = *(const device uint2*)(wp[t] + 32 * g);
          half4 a, b, c, d;
          lk_mx4_raw8(v.x, a, b);
          lk_mx4_raw8(v.y, c, d);
          w0 = lk_mx_w4(a, s_), w1 = lk_mx_w4(b, s_), w2 = lk_mx_w4(c, s_), w3 = lk_mx_w4(d, s_);
        }
      } else if (BITS == 44) {  // IQ4: the lane's 16 values lie in block 2g + qb; w = half(s kv[q]) (exact product, one rounding)
        const float s_ = reinterpret_cast<const device float*>(sp[t])[2 * g + qb];
        const uint2 v = *(const device uint2*)(wp[t] + 32 * g);
        const uchar4 a = as_type<uchar4>(v.x), b = as_type<uchar4>(v.y);
        const half2 t0 = iq4tab[a.x], t1 = iq4tab[a.y], t2 = iq4tab[a.z], t3 = iq4tab[a.w];
        const half2 t4 = iq4tab[b.x], t5 = iq4tab[b.y], t6 = iq4tab[b.z], t7 = iq4tab[b.w];
        w0 = half4(s_ * float4(t0.x, t0.y, t1.x, t1.y));
        w1 = half4(s_ * float4(t2.x, t2.y, t3.x, t3.y));
        w2 = half4(s_ * float4(t4.x, t4.y, t5.x, t5.y));
        w3 = half4(s_ * float4(t6.x, t6.y, t7.x, t7.y));
      } else if (BITS == 80) {
        const float s_ = float(sp[t][2 * g + qb]);
        const uint4 v = *(const device uint4*)(wp[t] + 64 * g);
        w0 = half4(s_ * float4(as_type<char4>(v.x)));
        w1 = half4(s_ * float4(as_type<char4>(v.y)));
        w2 = half4(s_ * float4(as_type<char4>(v.z)));
        w3 = half4(s_ * float4(as_type<char4>(v.w)));
      } else if (BITS == 40 && !HD) {  // Q4_0: the lane's 16 values lie in block 2g + qb; w = half(s (q - 8))
        const float s_ = float(sp[t][2 * g + qb]), b_ = -8.0f * s_;
        const uint2 v = *(const device uint2*)(wp[t] + 32 * g);
        w0 = half4(fma(s_, float4(v.x & 0xfu, (v.x >> 4) & 0xfu, (v.x >> 8) & 0xfu, (v.x >> 12) & 0xfu), b_));
        w1 = half4(fma(s_, float4((v.x >> 16) & 0xfu, (v.x >> 20) & 0xfu, (v.x >> 24) & 0xfu, v.x >> 28), b_));
        w2 = half4(fma(s_, float4(v.y & 0xfu, (v.y >> 4) & 0xfu, (v.y >> 8) & 0xfu, (v.y >> 12) & 0xfu), b_));
        w3 = half4(fma(s_, float4((v.y >> 16) & 0xfu, (v.y >> 20) & 0xfu, (v.y >> 24) & 0xfu, v.y >> 28), b_));
      } else if (BITS == 40 && HD) {  // Q4_0: the subnormal nibble decode (LkQ4LoaderB's; 2026-12-17: 16 rows -4..-5 % L1)
        const uint2 v = *(const device uint2*)(wp[t] + 32 * g);
        const float s_ = float(sp[t][2 * g + qb]);
        const float4 sv = float4(s_ * 16777216.0f, s_ * 1048576.0f, s_ * 16777216.0f, s_ * 1048576.0f), bv = float4(-8.0f * s_);
        half4 hw[4];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 2; ++j) {
          const uint u = j == 0 ? v.x : v.y, u8 = u >> 8;
          const half2 a = as_type<half2>(u & 0x000f000fu), c = as_type<half2>(u & 0x00f000f0u);
          const half2 e = as_type<half2>(u8 & 0x000f000fu), f = as_type<half2>(u8 & 0x00f000f0u);
          hw[2 * j] = half4(fma(sv, float4(a.x, c.x, e.x, f.x), bv));
          hw[2 * j + 1] = half4(fma(sv, float4(a.y, c.y, e.y, f.y), bv));
        }
        w0 = hw[0], w1 = hw[1], w2 = hw[2], w3 = hw[3];
      } else if (BITS == 4 && HD) {
        const uint2 v = *(const device uint2*)(wp[t] + 32 * g);
        const half4 hs = half4(sp[t][g]), hb = half4(bp[t][g]);
        half4 hw[4];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 2; ++j) {
          const uint u = j == 0 ? v.x : v.y;
          half2 a, c, e, f;
          lk_q4_nib8(u, a, c, e, f);
          hw[2 * j] = fma(hs, half4(a.x, c.x, e.x, f.x), hb);
          hw[2 * j + 1] = fma(hs, half4(a.y, c.y, e.y, f.y), hb);
        }
        w0 = hw[0], w1 = hw[1], w2 = hw[2], w3 = hw[3];
      } else if (BITS == 4) {
        const float s_ = float(sp[t][g]), b_ = float(bp[t][g]);
        const uint2 v = *(const device uint2*)(wp[t] + 32 * g);
        w0 = half4(fma(s_, float4(v.x & 0xfu, (v.x >> 4) & 0xfu, (v.x >> 8) & 0xfu, (v.x >> 12) & 0xfu), b_));
        w1 = half4(fma(s_, float4((v.x >> 16) & 0xfu, (v.x >> 20) & 0xfu, (v.x >> 24) & 0xfu, v.x >> 28), b_));
        w2 = half4(fma(s_, float4(v.y & 0xfu, (v.y >> 4) & 0xfu, (v.y >> 8) & 0xfu, (v.y >> 12) & 0xfu), b_));
        w3 = half4(fma(s_, float4((v.y >> 16) & 0xfu, (v.y >> 20) & 0xfu, (v.y >> 24) & 0xfu, v.y >> 28), b_));
      } else {
        const float s_ = float(sp[t][g]), b_ = float(bp[t][g]);
        const uint4 v = *(const device uint4*)(wp[t] + 64 * g);
        w0 = half4(fma(s_, float4(as_type<uchar4>(v.x)), b_));
        w1 = half4(fma(s_, float4(as_type<uchar4>(v.y)), b_));
        w2 = half4(fma(s_, float4(as_type<uchar4>(v.z)), b_));
        w3 = half4(fma(s_, float4(as_type<uchar4>(v.w)), b_));
      }
      _Pragma("clang loop unroll(full)")
      for (uint s = 0; s < 8; ++s) {
        simdgroup_float8x8 ma;
        ma.thread_elements()[0] = float(s < 4 ? w0[s % 4] : w1[s % 4]);
        ma.thread_elements()[1] = float(s < 4 ? w2[s % 4] : w3[s % 4]);
        _Pragma("clang loop unroll(full)")
        for (uint rt = 0; rt < RT; ++rt) simdgroup_multiply_accumulate(mc[rt][t], ma, mb[rt][s], mc[rt][t]);
      }
    }
  }
  _Pragma("clang loop unroll(full)")
  for (uint rt = 0; rt < RT; ++rt) {
    _Pragma("clang loop unroll(full)")
    for (uint t = 0; t < NW; ++t) {
      red[((sg * RT + rt) * NW + t) * 64 + 2 * lane + 0] = mc[rt][t].thread_elements()[0];
      red[((sg * RT + rt) * NW + t) * 64 + 2 * lane + 1] = mc[rt][t].thread_elements()[1];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = sg * 32 + lane; idx < RT * NT * 64; idx += p.nsg * 32) {
    const uint rt = idx / (NT * 64), t = (idx / 64) % NT, qq = idx % 64;
    float a = 0.0f, b = 0.0f;
    for (uint s = 0; s < p.nsg; ++s) {
      a += red[((s * RT + rt) * NW + t) * 64 + qq];
      if (SWIGLU) b += red[((s * RT + rt) * NW + NT + t) * 64 + qq];
    }
    const uint row = r0 + 8 * t + lko_fr_fm(qq / 2), col = m0 + 8 * rt + lko_fr_fn(qq / 2) + qq % 2;
    if (row < n && col < p.m) {
      float v = SWIGLU ? lko_glu<GELU>(a, b) : a;
      if (!SWIGLU && p.has_res) v += float(res[size_t(col) * n + row]);
      out[size_t(col) * n + row] = half(v);
    }
  }
}
#define LK_Q8_GEMM_FR(NT, RT)                                                                                       \
  template [[host_name("lk_q8_gemm_fr_" #NT "x" #RT)]] [[kernel]] void lk_q8_gemm_fr<NT, RT, false>(                \
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkF16oFrParams&, uint2, ushort, ushort);                                         \
  template [[host_name("lk_q8_gemm_fr_" #NT "x" #RT "_swiglu")]] [[kernel]] void lk_q8_gemm_fr<NT, RT, true>(       \
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkF16oFrParams&, uint2, ushort, ushort);
LK_Q8_GEMM_FR(1, 1)
LK_Q8_GEMM_FR(2, 1)
LK_Q8_GEMM_FR(4, 1)
LK_Q8_GEMM_FR(1, 2)
LK_Q8_GEMM_FR(2, 2)
LK_Q8_GEMM_FR(4, 2)
#define LK_Q4_GEMM_FR(NT, RT)                                                                                       \
  template [[host_name("lk_q4_gemm_fr_" #NT "x" #RT)]] [[kernel]] void lk_q8_gemm_fr<NT, RT, false, 4>(             \
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkF16oFrParams&, uint2, ushort, ushort);                                         \
  template [[host_name("lk_q4_gemm_fr_" #NT "x" #RT "_swiglu")]] [[kernel]] void lk_q8_gemm_fr<NT, RT, true, 4>(    \
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkF16oFrParams&, uint2, ushort, ushort);
LK_Q4_GEMM_FR(1, 1)
LK_Q4_GEMM_FR(2, 1)
LK_Q4_GEMM_FR(4, 1)
LK_Q4_GEMM_FR(1, 2)
LK_Q4_GEMM_FR(2, 2)
LK_Q4_GEMM_FR(4, 2)
#define LK_Q4_GEMM_FR_HD(NT, RT)                                                                                    \
  template [[host_name("lk_q4_gemm_fr_" #NT "x" #RT "_hd")]] [[kernel]] void lk_q8_gemm_fr<NT, RT, false, 4, true>( \
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkF16oFrParams&, uint2, ushort, ushort);                                         \
  template [[host_name("lk_q4_gemm_fr_" #NT "x" #RT "_swiglu_hd")]] [[kernel]] void                                 \
  lk_q8_gemm_fr<NT, RT, true, 4, true>(const device half*, const device uchar*, const device half*,                 \
                                       const device half*, device half*, const device half*, constant LkF16oFrParams&,\
                                       uint2, ushort, ushort);
LK_Q4_GEMM_FR_HD(1, 1)
LK_Q4_GEMM_FR_HD(2, 1)
LK_Q4_GEMM_FR_HD(4, 1)
LK_Q4_GEMM_FR_HD(1, 2)
LK_Q4_GEMM_FR_HD(2, 2)
LK_Q4_GEMM_FR_HD(4, 2)
// MX few-row (Mac MMA; the MX ports): lk_mx8_gemm_fr_* / lk_mx4_gemm_fr_*
#define LK_MX_GEMM_FR(P, B, NT, RT)                                                                                  \
  template [[host_name("lk_" #P "_gemm_fr_" #NT "x" #RT)]] [[kernel]] void lk_q8_gemm_fr<NT, RT, false, B>(         \
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkF16oFrParams&, uint2, ushort, ushort);                                               \
  template [[host_name("lk_" #P "_gemm_fr_" #NT "x" #RT "_swiglu")]] [[kernel]] void lk_q8_gemm_fr<NT, RT, true, B>(\
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkF16oFrParams&, uint2, ushort, ushort);
LK_MX_GEMM_FR(mx8, 88, 1, 1)
LK_MX_GEMM_FR(mx8, 88, 1, 2)
LK_MX_GEMM_FR(mx8, 88, 2, 1)
LK_MX_GEMM_FR(mx8, 88, 2, 2)
LK_MX_GEMM_FR(mx8, 88, 4, 1)
LK_MX_GEMM_FR(mx8, 88, 4, 2)
LK_MX_GEMM_FR(mx4, 84, 1, 1)
LK_MX_GEMM_FR(mx4, 84, 1, 2)
LK_MX_GEMM_FR(mx4, 84, 2, 1)
LK_MX_GEMM_FR(mx4, 84, 2, 2)
LK_MX_GEMM_FR(mx4, 84, 4, 1)
LK_MX_GEMM_FR(mx4, 84, 4, 2)
#define LK_Q80_GEMM_FR(NT, RT)                                                                                      \
  template [[host_name("lk_q80_gemm_fr_" #NT "x" #RT)]] [[kernel]] void lk_q8_gemm_fr<NT, RT, false, 80>(           \
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkF16oFrParams&, uint2, ushort, ushort);                                         \
  template [[host_name("lk_q80_gemm_fr_" #NT "x" #RT "_swiglu")]] [[kernel]] void lk_q8_gemm_fr<NT, RT, true, 80>(  \
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkF16oFrParams&, uint2, ushort, ushort);
#define LK_IQ4_GEMM_FR(NT, RT)                                                                                      \
  template [[host_name("lk_iq4_gemm_fr_" #NT "x" #RT)]] [[kernel]] void lk_q8_gemm_fr<NT, RT, false, 44>(           \
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkF16oFrParams&, uint2, ushort, ushort);
LK_IQ4_GEMM_FR(1, 1)
LK_IQ4_GEMM_FR(2, 1)
LK_IQ4_GEMM_FR(4, 1)
LK_IQ4_GEMM_FR(1, 2)
LK_IQ4_GEMM_FR(2, 2)
LK_IQ4_GEMM_FR(4, 2)
LK_Q80_GEMM_FR(1, 1)
LK_Q80_GEMM_FR(2, 1)
LK_Q80_GEMM_FR(4, 1)
LK_Q80_GEMM_FR(1, 2)
LK_Q80_GEMM_FR(2, 2)
LK_Q80_GEMM_FR(4, 2)
// Q4_0 (BITS 40, the Gemma 4 port): few-row lk_q40_gemm_fr_* (+ _geglu, _hd)
#define LK_Q40_GEMM_FR(NT, RT, HD, SFX)                                                                             \
  template [[host_name("lk_q40_gemm_fr_" #NT "x" #RT SFX)]] [[kernel]] void lk_q8_gemm_fr<NT, RT, false, 40, HD>(   \
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkF16oFrParams&, uint2, ushort, ushort);                                         \
  template [[host_name("lk_q40_gemm_fr_" #NT "x" #RT "_geglu" SFX)]] [[kernel]] void                                \
  lk_q8_gemm_fr<NT, RT, true, 40, HD, true>(const device half*, const device uchar*, const device half*,            \
                                            const device half*, device half*, const device half*,                   \
                                            constant LkF16oFrParams&, uint2, ushort, ushort);
LK_Q40_GEMM_FR(1, 1, false, "")
LK_Q40_GEMM_FR(2, 1, false, "")
LK_Q40_GEMM_FR(4, 1, false, "")
LK_Q40_GEMM_FR(1, 2, false, "")
LK_Q40_GEMM_FR(2, 2, false, "")
LK_Q40_GEMM_FR(4, 2, false, "")
LK_Q40_GEMM_FR(1, 1, true, "_hd")
LK_Q40_GEMM_FR(2, 1, true, "_hd")
LK_Q40_GEMM_FR(4, 1, true, "_hd")
LK_Q40_GEMM_FR(1, 2, true, "_hd")
LK_Q40_GEMM_FR(2, 2, true, "_hd")
LK_Q40_GEMM_FR(4, 2, true, "_hd")
#define LK_QK_GEMM_FR(P, B, NT, RT)                                                                                 \
  template [[host_name("lk_" #P "_gemm_fr_" #NT "x" #RT)]] [[kernel]] void lk_q8_gemm_fr<NT, RT, false, B>(         \
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkF16oFrParams&, uint2, ushort, ushort);                                         \
  template [[host_name("lk_" #P "_gemm_fr_" #NT "x" #RT "_swiglu")]] [[kernel]] void lk_q8_gemm_fr<NT, RT, true, B>(\
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkF16oFrParams&, uint2, ushort, ushort);
#define LK_QK_GEMM_FR_ALL(P, B) LK_QK_GEMM_FR(P, B, 1, 1) LK_QK_GEMM_FR(P, B, 2, 1) LK_QK_GEMM_FR(P, B, 4, 1) \
  LK_QK_GEMM_FR(P, B, 1, 2) LK_QK_GEMM_FR(P, B, 2, 2) LK_QK_GEMM_FR(P, B, 4, 2)
LK_QK_GEMM_FR_ALL(q4k, 41)
LK_QK_GEMM_FR_ALL(q5k, 51)
LK_QK_GEMM_FR_ALL(q6k, 61)
// the subnormal decode (HD = true for the K-quants, 2026-12-17): "_hd" names, bit-identical weights
#define LK_QK_GEMM_FR_SN(P, B, NT, RT)                                                                              \
  template [[host_name("lk_" #P "_gemm_fr_" #NT "x" #RT "_hd")]] [[kernel]] void lk_q8_gemm_fr<NT, RT, false, B, true>(\
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, constant LkF16oFrParams&, uint2, ushort, ushort);                                         \
  template [[host_name("lk_" #P "_gemm_fr_" #NT "x" #RT "_swiglu_hd")]] [[kernel]] void                             \
  lk_q8_gemm_fr<NT, RT, true, B, true>(const device half*, const device uchar*, const device half*,                 \
                                       const device half*, device half*, const device half*,                        \
                                       constant LkF16oFrParams&, uint2, ushort, ushort);
#define LK_QK_GEMM_FR_SN_ALL(P, B) LK_QK_GEMM_FR_SN(P, B, 1, 1) LK_QK_GEMM_FR_SN(P, B, 2, 1) \
  LK_QK_GEMM_FR_SN(P, B, 4, 1) LK_QK_GEMM_FR_SN(P, B, 1, 2) LK_QK_GEMM_FR_SN(P, B, 2, 2) LK_QK_GEMM_FR_SN(P, B, 4, 2)
LK_QK_GEMM_FR_SN_ALL(q4k, 41)
LK_QK_GEMM_FR_SN_ALL(q5k, 51)
LK_QK_GEMM_FR_SN_ALL(q6k, 61)

// ---- 8-bit split-K (B11): grid z = K slice s, float partials D[s] [S, M, N], summed by lk_f16o_sk_reduce (+ residual,
// one rounding). For small grids (64x64 tiles at M = 128 give 128 threadgroups on 38 cores; MLX qmm_splitk aims at ~512,
// metal-flash-attention at ~9 per core on M1 / M2). kc % 64 == 0 (the host): a slice starts on a group.
// HD (2026-12-18): the K-quant steel loaders' subnormal decode (bit-identical weights), as lk_q8_gemm's _hd tiles
template <int BM, int BN, int BK, int WM, int WN, int BITS = 8, bool HD = false>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void lk_q8_gemm_sk(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* sc [[buffer(2)]],
    const device half* bi [[buffer(3)]], device float* D [[buffer(4)]], const constant LkF16oSkParams* p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  using gk = lkm::Gemm<half, float, BM, BN, BK, WM, WN, false, true, float>;
  using LB = typename LkQLoaderSel<BITS, BN, BK, WM * WN * 32, HD>::type;
  threadgroup half As[gk::tgp_mem_size_a];
  threadgroup half Bs[gk::tgp_mem_size_b];
  if (p->tiles_n <= int(tid.x) || p->tiles_m <= int(tid.y)) return;
  const int c_row = tid.y * BM, c_col = tid.x * BN, k0 = int(tid.z) * p->kc;
  const short tgp_bm = min(BM, p->M - c_row), tgp_bn = min(BN, p->N - c_col);
  thread typename gk::mma_t acc(sgi, lane);
  thread typename gk::loader_a_t la(A + size_t(c_row) * p->lda + k0, p->lda, As, sgi, lane);
  thread LB lb(q, sc, bi, c_col, p->K, Bs, sgi, lane);
  lb.skip(k0);
  const short2 dimsA = short2(BK, tgp_bm);
  for (int kk = 0; kk < p->k_iters; kk++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tgp_bm == BM) la.load_unsafe();
    else la.load_safe(dimsA);
    lb.load(tgp_bn);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc.mma(As, Bs);
    la.next();
    lb.next();
  }
  threadgroup_barrier(mem_flags::mem_none);
  acc.store_result_safe(D + size_t(tid.z) * size_t(p->M) * p->N + size_t(c_row) * p->N + c_col, p->N,
                        short2(tgp_bn, tgp_bm));
}
#define LK_Q8_GEMM_SK(BM, BN, BK, WM, WN)                                                                           \
  template [[host_name("lk_q8_gemm_sk_" #BM "x" #BN "x" #BK "_" #WM "x" #WN)]] [[kernel]] void                       \
  lk_q8_gemm_sk<BM, BN, BK, WM, WN>(const device half*, const device uchar*, const device half*, const device half*, \
                                    device float*, const constant LkF16oSkParams*, uint, uint, uint3);
LK_Q8_GEMM_SK(64, 64, 32, 2, 2)
LK_Q8_GEMM_SK(32, 32, 32, 2, 2)
template [[host_name("lk_q4_gemm_sk_64x64x32_2x2")]] [[kernel]] void lk_q8_gemm_sk<64, 64, 32, 2, 2, 4>(
    const device half*, const device uchar*, const device half*, const device half*, device float*,
    const constant LkF16oSkParams*, uint, uint, uint3);
template [[host_name("lk_q4_gemm_sk_32x32x32_2x2")]] [[kernel]] void lk_q8_gemm_sk<32, 32, 32, 2, 2, 4>(
    const device half*, const device uchar*, const device half*, const device half*, device float*,
    const constant LkF16oSkParams*, uint, uint, uint3);
// Q8_0 split-K with a register prefetch (f16.q80_sk_pf, 2026-12-20): full 64 x 64 tiles only. The next K step's x run
// (16 halves) and weight run (16 bytes + its scale) are loaded into registers before this step's MMA, so the device
// latency overlaps the math (llama.cpp's mul_mm loads before its barrier; the steel order exposes it every step).
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_q80_gemm_skp_64x64(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* sc [[buffer(2)]],
    const device half* bi [[buffer(3)]], device float* D [[buffer(4)]], const constant LkF16oSkParams* p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  using gk = lkm::Gemm<half, float, 64, 64, 32, 2, 2, false, true, float>;
  using LA = typename gk::loader_a_t;
  using LB = LkQ8LoaderB<64, 32, 128, false, true>;
  static_assert(LA::PASSES == 1 && LB::NROWS == 1 && LB::NR == 16, "skp: one run per thread");
  threadgroup half As[gk::tgp_mem_size_a];
  threadgroup half Bs[gk::tgp_mem_size_b];
  const int c_row = tid.y * 64, c_col = tid.x * 64, k0 = int(tid.z) * p->kc;
  thread typename gk::mma_t acc(sgi, lane);
  thread LA la(A + size_t(c_row) * p->lda + k0, p->lda, As, sgi, lane);
  thread LB lb(q, sc, bi, c_col, p->K, Bs, sgi, lane);
  lb.skip(k0);
  using Run = typename LA::Run;
  Run ra = *reinterpret_cast<const device Run*>(la.src);
  uint4 rb = *reinterpret_cast<const device uint4*>(lb.q);
  float rs = float(lb.sc[(lb.k0 + lb.cj) / 32]);
  for (int kk = 0; kk < p->k_iters; kk++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    *reinterpret_cast<threadgroup Run*>(la.dst) = ra;
    threadgroup half4* d = reinterpret_cast<threadgroup half4*>(lb.dst);
    d[0] = half4(rs * float4(as_type<char4>(rb.x)));
    d[1] = half4(rs * float4(as_type<char4>(rb.y)));
    d[2] = half4(rs * float4(as_type<char4>(rb.z)));
    d[3] = half4(rs * float4(as_type<char4>(rb.w)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kk + 1 < p->k_iters) {
      la.next();
      lb.next();
      ra = *reinterpret_cast<const device Run*>(la.src);
      rb = *reinterpret_cast<const device uint4*>(lb.q);
      rs = float(lb.sc[(lb.k0 + lb.cj) / 32]);
    }
    acc.mma(As, Bs);
  }
  threadgroup_barrier(mem_flags::mem_none);
  acc.store_result_safe(D + size_t(tid.z) * size_t(p->M) * p->N + size_t(c_row) * p->N + c_col, p->N, short2(64, 64));
}
// Q8_0 split-K, register prefetch + k-major weight staging (f16.q80_sk_pf 2, 2026-12-21): the dequantized weights are
// stored [BK][BN] (16 scattered half stores per thread) so each B fragment pair (k, n), (k, n + 1) is one 32-bit
// threadgroup load: 32 instead of 48 threadgroup loads per 64 MMAs (the [BN][BK] layout needs two 16-bit loads per
// pair). MN5 Q8_0 cells at 512 rows vs the [BN][BK] skp: -1.5..-2 % (llama.cpp's mul_mm makes the same trade).
// the shared K loop: k_iters steps of 32 from k0 of rows A (lda) x weight rows c_col.. (64 x 64 tile, 128 threads)
template <typename MMA>
METAL_FUNC void lk_q80_pt_loop(const device half* A, int lda, const device uchar* q, const device half* sc,
                               const device half* bi, int c_col, int K, int k0, int k_iters, threadgroup half* As,
                               threadgroup half* Bt, thread MMA& acc, uint sgi, uint lane) {
  using gk = lkm::Gemm<half, float, 64, 64, 32, 2, 2, false, true, float>;
  using LA = typename gk::loader_a_t;
  using LB = LkQ8LoaderB<64, 32, 128, false, true>;
  static_assert(LA::PASSES == 1 && LB::NROWS == 1 && LB::NR == 16, "pt: one run per thread");
  constexpr short LDBT = 64 + 8;
  thread LA la(A + k0, lda, As, sgi, lane);
  thread LB lb(q, sc, bi, c_col, K, As, sgi, lane);  // dst unused
  lb.skip(k0);
  const short t = short(sgi * 32 + lane), ri = t / 2, cj = 16 * (t % 2);
  threadgroup half* bd = Bt + cj * LDBT + ri;
  using Run = typename LA::Run;
  Run ra = *reinterpret_cast<const device Run*>(la.src);
  uint4 rb = *reinterpret_cast<const device uint4*>(lb.q);
  float rs = float(lb.sc[(lb.k0 + lb.cj) / 32]);
  for (int kk = 0; kk < k_iters; kk++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    *reinterpret_cast<threadgroup Run*>(la.dst) = ra;
    const uint w4[4] = {rb.x, rb.y, rb.z, rb.w};
    for (short v = 0; v < 4; ++v) {
      const half4 h = half4(rs * float4(as_type<char4>(w4[v])));
      bd[(4 * v + 0) * LDBT] = h.x;
      bd[(4 * v + 1) * LDBT] = h.y;
      bd[(4 * v + 2) * LDBT] = h.z;
      bd[(4 * v + 3) * LDBT] = h.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kk + 1 < k_iters) {
      la.next();
      lb.next();
      ra = *reinterpret_cast<const device Run*>(la.src);
      rb = *reinterpret_cast<const device uint4*>(lb.q);
      rs = float(lb.sc[(lb.k0 + lb.cj) / 32]);
    }
    acc.mma(As, Bt);
  }
}
using LkQ80PtGkLn = lkm::Gemm<half, float, 64, 64, 32, 2, 2, false, true, float>;
// Lean twin of lk_q80_pt_loop (f16.q80_pt 2 / f16.q80_sk_pf 3, 2026-12-21): the same staging with 32-bit element
// offsets from the uniform base pointers instead of per-thread 64-bit loader pointers (fewer GPRs: 704 -> 768 threads
// per core = 6 instead of 5 resident 128-thread tiles; the ALU peaks at ~24 simdgroups per core, metal-benchmarks).
template <typename MMA, short BN = 64>
METAL_FUNC void lk_q80_pt_loop_ln(const device half* A, uint a0, int lda, const device uchar* q, const device half* sc,
                                  int c_col, int K, int k0, int k_iters, threadgroup half* As, threadgroup half* Bt,
                                  thread MMA& acc, uint sgi, uint lane) {
  // BN 64: a thread stages 16 weight bytes of one row; BN 32 (lk_q80_gemm_pt_64x32_ln): 8 bytes
  constexpr short LDA = LkQ80PtGkLn::lda_tgp, LDBT = BN + 8, TPR = 128 / BN, NB = 32 / TPR;
  using RB = vec<uint, NB / 4>;
  struct Run {
    half v[16];
  };
  const short t = short(sgi * 32 + lane), ar = t / 2, ac = 16 * (t % 2), ri = t / TPR, cj = NB * (t % TPR);
  threadgroup Run* ad = reinterpret_cast<threadgroup Run*>(As + ar * LDA + ac);
  threadgroup half* bd = Bt + cj * LDBT + ri;
  uint ao = a0 + uint(ar) * uint(lda) + uint(k0 + ac);  // a0: the tile's first row (uniform A base)
  uint qo = uint(c_col + ri) * uint(K) + uint(k0 + cj);
  Run ra = *reinterpret_cast<const device Run*>(A + ao);
  RB rb = *reinterpret_cast<const device RB*>(q + qo);
  half rs = sc[qo >> 5];  // the block's scale: qo / 32 (cj < 32, K % 32 == 0)
  for (int kk = 0; kk < k_iters; kk++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    *ad = ra;
    LKM_UNROLL
    for (short v = 0; v < NB / 4; ++v) {
      const half4 h = half4(float(rs) * float4(as_type<char4>(rb[v])));
      bd[(4 * v + 0) * LDBT] = h.x;
      bd[(4 * v + 1) * LDBT] = h.y;
      bd[(4 * v + 2) * LDBT] = h.z;
      bd[(4 * v + 3) * LDBT] = h.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kk + 1 < k_iters) {
      ao += 32, qo += 32;
      ra = *reinterpret_cast<const device Run*>(A + ao);
      rb = *reinterpret_cast<const device RB*>(q + qo);
      rs = sc[qo >> 5];
    }
    acc.mma(As, Bt);
  }
}
using LkQ80PtGk = lkm::Gemm<half, float, 64, 64, 32, 2, 2, false, true, float>;
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_q80_gemm_skpt_64x64(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* sc [[buffer(2)]],
    const device half* bi [[buffer(3)]], device float* D [[buffer(4)]], const constant LkF16oSkParams* p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  using MMA = lkm::BlockMMA<half, float, 64, 64, 32, 2, 2, false, false, LkQ80PtGk::lda_tgp, 72, float>;
  threadgroup half As[LkQ80PtGk::tgp_mem_size_a];
  threadgroup half Bt[32 * 72];
  const int c_row = tid.y * 64, c_col = tid.x * 64;
  int k0 = int(tid.z) * p->kc, iters = p->k_iters;
  if (p->kc < 0) {  // uneven slices (f16.q80_sk_s): -kc slices of k_iters K steps in total
    const int S = -p->kc, b = int(tid.z) * p->k_iters / S;
    k0 = b * 32, iters = (int(tid.z) + 1) * p->k_iters / S - b;
  }
  thread MMA acc(sgi, lane);
  lk_q80_pt_loop(A + size_t(c_row) * p->lda, p->lda, q, sc, bi, c_col, p->K, k0, iters, As, Bt, acc, sgi, lane);
  threadgroup_barrier(mem_flags::mem_none);
  acc.store_result_safe(D + size_t(tid.z) * size_t(p->M) * p->N + size_t(c_row) * p->N + c_col, p->N, short2(64, 64));
}
// lean-offset twin (f16.q80_pt 2 / f16.q80_sk_pf 3, 2026-12-21)
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_q80_gemm_skpt_64x64_ln(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* sc [[buffer(2)]],
    const device half* bi [[buffer(3)]], device float* D [[buffer(4)]], const constant LkF16oSkParams* p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  using MMA = lkm::BlockMMA<half, float, 64, 64, 32, 2, 2, false, false, LkQ80PtGk::lda_tgp, 72, float>;
  threadgroup half As[LkQ80PtGk::tgp_mem_size_a];
  threadgroup half Bt[32 * 72];
  const int c_row = tid.y * 64, c_col = tid.x * 64;
  int k0 = int(tid.z) * p->kc, iters = p->k_iters;
  if (p->kc < 0) {  // uneven slices (f16.q80_sk_s): -kc slices of k_iters K steps in total
    const int S = -p->kc, b = int(tid.z) * p->k_iters / S;
    k0 = b * 32, iters = (int(tid.z) + 1) * p->k_iters / S - b;
  }
  const uint dof = (uint(tid.z) * uint(p->M) + uint(c_row)) * uint(p->N) + uint(c_col);
  thread MMA acc(sgi, lane);
  lk_q80_pt_loop_ln(A, uint(c_row) * uint(p->lda), p->lda, q, sc, c_col, p->K, k0, iters, As, Bt, acc, sgi, lane);
  threadgroup_barrier(mem_flags::mem_none);
  acc.store_result(D + dof, p->N);  // whole 64 x 64 tiles (skp: M, N % 64 == 0)
}
// The direct (unsplit) twin for aligned tiles (f16.q80_pt 1, 2026-12-21): full K, half out (+ residual).
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_q80_gemm_pt_64x64(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* sc [[buffer(2)]],
    const device half* bi [[buffer(3)]], device half* D [[buffer(4)]], const device half* R [[buffer(5)]],
    const constant LkF16oGemmParams* p [[buffer(6)]], uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  using MMA = lkm::BlockMMA<half, half, 64, 64, 32, 2, 2, false, false, LkQ80PtGk::lda_tgp, 72, float>;
  threadgroup half As[LkQ80PtGk::tgp_mem_size_a];
  threadgroup half Bt[32 * 72];
  const int tid_y = ((tid.y) << p->swizzle_log) + ((tid.x) & ((1 << p->swizzle_log) - 1));
  const int tid_x = (tid.x) >> p->swizzle_log;
  if (p->tiles_n <= tid_x || p->tiles_m <= tid_y) return;
  const int c_row = tid_y * 64, c_col = tid_x * 64;
  thread MMA acc(sgi, lane);
  lk_q80_pt_loop(A + size_t(c_row) * p->lda, p->lda, q, sc, bi, c_col, p->K, 0, p->gemm_k_iterations, As, Bt, acc,
                 sgi, lane);
  threadgroup_barrier(mem_flags::mem_none);
  if (p->has_res) LkoResEpi<half>::run(acc, R + size_t(c_row) * p->ldr + c_col, p->ldr, short2(64, 64));
  if (p->act == 2) acc.apply_epilogue(LkoRelu2c());  // gemm_relu2c_q80_opt (2026-12-21)
  acc.store_result(D + size_t(c_row) * p->ldd + c_col, p->ldd);
}
// lean-offset twin (f16.q80_pt 2 / f16.q80_sk_pf 3, 2026-12-21)
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_q80_gemm_pt_64x64_ln(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* sc [[buffer(2)]],
    const device half* bi [[buffer(3)]], device half* D [[buffer(4)]], const device half* R [[buffer(5)]],
    const constant LkF16oGemmParams* p [[buffer(6)]], uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  using MMA = lkm::BlockMMA<half, half, 64, 64, 32, 2, 2, false, false, LkQ80PtGk::lda_tgp, 72, float>;
  threadgroup half As[LkQ80PtGk::tgp_mem_size_a];
  threadgroup half Bt[32 * 72];
  const int tid_y = ((tid.y) << p->swizzle_log) + ((tid.x) & ((1 << p->swizzle_log) - 1));
  const int tid_x = (tid.x) >> p->swizzle_log;
  if (p->tiles_n <= tid_x || p->tiles_m <= tid_y) return;
  const int c_row = tid_y * 64, c_col = tid_x * 64;
  thread MMA acc(sgi, lane);
  lk_q80_pt_loop_ln(A, uint(c_row) * uint(p->lda), p->lda, q, sc, c_col, p->K, 0, p->gemm_k_iterations, As, Bt, acc,
                 sgi, lane);
  threadgroup_barrier(mem_flags::mem_none);
  if (p->has_res) LkoResEpi<half>::run(acc, R + size_t(c_row) * p->ldr + c_col, p->ldr, short2(64, 64));
  if (p->act == 2) acc.apply_epilogue(LkoRelu2c());  // gemm_relu2c_q80_opt (2026-12-21)
  acc.store_result(D + size_t(c_row) * p->ldd + c_col, p->ldd);
}
// 64 x 32 twin (f16.q80_pt32 1, 2026-12-21): the narrow aligned tiles (f16.q8_tile_small 64x32 / f16.q8_t64x32)
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_q80_gemm_pt_64x32_ln(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* sc [[buffer(2)]],
    const device half* bi [[buffer(3)]], device half* D [[buffer(4)]], const device half* R [[buffer(5)]],
    const constant LkF16oGemmParams* p [[buffer(6)]], uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  using MMA = lkm::BlockMMA<half, half, 64, 32, 32, 2, 2, false, false, LkQ80PtGk::lda_tgp, 40, float>;
  threadgroup half As[LkQ80PtGk::tgp_mem_size_a];
  threadgroup half Bt[32 * 40];
  const int tid_y = ((tid.y) << p->swizzle_log) + ((tid.x) & ((1 << p->swizzle_log) - 1));
  const int tid_x = (tid.x) >> p->swizzle_log;
  if (p->tiles_n <= tid_x || p->tiles_m <= tid_y) return;
  const int c_row = tid_y * 64, c_col = tid_x * 32;
  thread MMA acc(sgi, lane);
  lk_q80_pt_loop_ln<MMA, 32>(A, uint(c_row) * uint(p->lda), p->lda, q, sc, c_col, p->K, 0, p->gemm_k_iterations, As, Bt, acc,
                 sgi, lane);
  threadgroup_barrier(mem_flags::mem_none);
  if (p->has_res) LkoResEpi<half>::run(acc, R + size_t(c_row) * p->ldr + c_col, p->ldr, short2(32, 64));
  if (p->act == 2) acc.apply_epilogue(LkoRelu2c());  // gemm_relu2c_q80_opt (2026-12-21)
  acc.store_result(D + size_t(c_row) * p->ldd + c_col, p->ldd);
}
// Data-parallel + split-K hybrid (f16.q80_hy, 2026-12-21; stream-K's "DP + SK" schedule, arXiv 2301.03598): the first
// full_rows 64-row tile rows run whole-K tiles straight to half (+ residual, relu2c), the remaining tile rows run in S K
// slices into float partials P [S][tail rows][N] (summed by lk_f16o_sk_reduce over the tail rows only). For grids of a
// few waves (MN5 gdp_out 1024: 768 tiles on 30 cores): the last, partial wave becomes S shorter waves.
struct LkQ80HyParams {
  int M, N, K, lda, ldd, ldr, tiles_n, full_rows, S, k_iters, has_res, act;
};
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_q80_gemm_hy_64x64(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* sc [[buffer(2)]],
    const device half* bi [[buffer(3)]], device half* D [[buffer(4)]], const device half* R [[buffer(5)]],
    device float* P [[buffer(6)]], const constant LkQ80HyParams* p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  threadgroup half As[LkQ80PtGk::tgp_mem_size_a];
  threadgroup half Bt[32 * 72];
  const int tn = p->tiles_n, nfull = tn * p->full_rows, id = int(tid.x);
  if (id < nfull) {
    using MMA = lkm::BlockMMA<half, half, 64, 64, 32, 2, 2, false, false, LkQ80PtGk::lda_tgp, 72, float>;
    const int c_row = (id / tn) * 64, c_col = (id % tn) * 64;
    const uint dof = uint(c_row) * uint(p->ldd) + uint(c_col), rof = uint(c_row) * uint(p->ldr) + uint(c_col);
    thread MMA acc(sgi, lane);
    lk_q80_pt_loop_ln(A, uint(c_row) * uint(p->lda), p->lda, q, sc, c_col, p->K, 0, p->k_iters, As, Bt, acc, sgi, lane);
    threadgroup_barrier(mem_flags::mem_none);
    if (p->has_res) LkoResEpi<half>::run(acc, R + rof, p->ldr, short2(64, 64));
    if (p->act == 2) acc.apply_epilogue(LkoRelu2c());
    acc.store_result(D + dof, p->ldd);
    return;
  }
  using MMAf = lkm::BlockMMA<half, float, 64, 64, 32, 2, 2, false, false, LkQ80PtGk::lda_tgp, 72, float>;
  const int tail = p->M / 64 - p->full_rows, ntail = tn * tail, j = id - nfull;
  const int slice = j / ntail, t = j % ntail, r = t / tn, c_col = (t % tn) * 64, c_row = (p->full_rows + r) * 64;
  const int b = slice * p->k_iters / p->S, iters = (slice + 1) * p->k_iters / p->S - b;
  const uint pof = (uint(slice) * uint(tail * 64) + uint(r * 64)) * uint(p->N) + uint(c_col);
  thread MMAf acc(sgi, lane);
  lk_q80_pt_loop_ln(A, uint(c_row) * uint(p->lda), p->lda, q, sc, c_col, p->K, b * 32, iters, As, Bt, acc, sgi, lane);
  threadgroup_barrier(mem_flags::mem_none);
  acc.store_result(P + pof, p->N);  // whole 64 x 64 tiles (M, N % 64 == 0)
}
// Two-dispatch form of the hybrid (f16.q80_hy2 1, 2026-12-21): the whole-K tiles and the K-sliced tail tiles as separate
// kernels with no barrier between them (disjoint outputs), so neither carries the other branch's registers (67 / 68
// GPRs instead of 69: 6 tiles per core).
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_q80_gemm_hy_full_64x64(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* sc [[buffer(2)]],
    const device half* bi [[buffer(3)]], device half* D [[buffer(4)]], const device half* R [[buffer(5)]],
    device float* P [[buffer(6)]], const constant LkQ80HyParams* p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  threadgroup half As[LkQ80PtGk::tgp_mem_size_a];
  threadgroup half Bt[32 * 72];
  const int tn = p->tiles_n, nfull = tn * p->full_rows, id = int(tid.x);
  if (id < nfull) {
    using MMA = lkm::BlockMMA<half, half, 64, 64, 32, 2, 2, false, false, LkQ80PtGk::lda_tgp, 72, float>;
    const int c_row = (id / tn) * 64, c_col = (id % tn) * 64;
    const uint dof = uint(c_row) * uint(p->ldd) + uint(c_col), rof = uint(c_row) * uint(p->ldr) + uint(c_col);
    thread MMA acc(sgi, lane);
    lk_q80_pt_loop_ln(A, uint(c_row) * uint(p->lda), p->lda, q, sc, c_col, p->K, 0, p->k_iters, As, Bt, acc, sgi, lane);
    threadgroup_barrier(mem_flags::mem_none);
    if (p->has_res) LkoResEpi<half>::run(acc, R + rof, p->ldr, short2(64, 64));
    if (p->act == 2) acc.apply_epilogue(LkoRelu2c());
    acc.store_result(D + dof, p->ldd);
    return;
  }
}
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_q80_gemm_hy_tail_64x64(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* sc [[buffer(2)]],
    const device half* bi [[buffer(3)]], device half* D [[buffer(4)]], const device half* R [[buffer(5)]],
    device float* P [[buffer(6)]], const constant LkQ80HyParams* p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  threadgroup half As[LkQ80PtGk::tgp_mem_size_a];
  threadgroup half Bt[32 * 72];
  using MMAf = lkm::BlockMMA<half, float, 64, 64, 32, 2, 2, false, false, LkQ80PtGk::lda_tgp, 72, float>;
  // grid (tiles_n, tail rows, S): no index divisions
  const int slice = int(tid.z), r = int(tid.y), c_col = int(tid.x) * 64, c_row = (p->full_rows + r) * 64;
  const int b = slice * p->k_iters / p->S, iters = (slice + 1) * p->k_iters / p->S - b;
  const uint pof = (uint(slice) * uint(p->M - p->full_rows * 64) + uint(r * 64)) * uint(p->N) + uint(c_col);
  thread MMAf acc(sgi, lane);
  lk_q80_pt_loop_ln(A, uint(c_row) * uint(p->lda), p->lda, q, sc, c_col, p->K, b * 32, iters, As, Bt, acc, sgi, lane);
  threadgroup_barrier(mem_flags::mem_none);
  acc.store_result(P + pof, p->N);  // whole 64 x 64 tiles (M, N % 64 == 0)
}
template [[host_name("lk_q80_gemm_sk_64x64x32_2x2")]] [[kernel]] void lk_q8_gemm_sk<64, 64, 32, 2, 2, 80>(
    const device half*, const device uchar*, const device half*, const device half*, device float*,
    const constant LkF16oSkParams*, uint, uint, uint3);
template [[host_name("lk_q80_gemm_sk_32x32x32_2x2")]] [[kernel]] void lk_q8_gemm_sk<32, 32, 32, 2, 2, 80>(
    const device half*, const device uchar*, const device half*, const device half*, device float*,
    const constant LkF16oSkParams*, uint, uint, uint3);
template [[host_name("lk_q40_gemm_sk_64x64x32_2x2")]] [[kernel]] void lk_q8_gemm_sk<64, 64, 32, 2, 2, 40>(
    const device half*, const device uchar*, const device half*, const device half*, device float*,
    const constant LkF16oSkParams*, uint, uint, uint3);
template [[host_name("lk_q40_gemm_sk_32x32x32_2x2")]] [[kernel]] void lk_q8_gemm_sk<32, 32, 32, 2, 2, 40>(
    const device half*, const device uchar*, const device half*, const device half*, device float*,
    const constant LkF16oSkParams*, uint, uint, uint3);
// Q4_K / Q6_K steel GEMMs (BITS 41 / 61; LkQkLoaderB): lk_q4k_gemm_* / lk_q6k_gemm_* (bk 32 only)
LK_QK_GEMM_ALL(q4k, 41)
LK_QK_GEMM_ALL(q5k, 51)
LK_QK_GEMM_ALL(q6k, 61)
