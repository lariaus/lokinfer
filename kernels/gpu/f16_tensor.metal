// f16 GEMMs on Metal 4 tensor ops (MetalPerformancePrimitives `matmul2d`): the M > 1 path of the Qwen3-ASR optimized
// GEMM ops (docs/impl-notes/qwen3-asr-f16-opt-kernels.md) on GPUs with neural accelerators (the iPhone 18 Pro Max's
// A20 Pro; dispatch rules in kernels/gpu/f16_gpu.cpp, docs/kernels/gemm.md "f16 tensor-op GEMM"). Same contract as
// the steel kernels of f16_fused.metal: half in, float accumulation (relaxed_precision = false), the fused epilogue
// (+ bias, GELU(erf), + residual, clamp, or SwiGLU) on the float accumulators, one rounding at the store.
//
// Structure after MLX's NAX GEMM (mlx 0.33, steel/gemm/nax.h + gemm_nax.h, MIT, (c) 2025 Apple Inc.): no threadgroup
// memory; each simdgroup owns an SM x SN block of the output, held in the float destination cooperative tensor of a
// matmul2d<(SM, SN, 32), execution_simdgroup> op across the whole K loop, and loads its A and B operands for each K
// step of 32 straight from device memory into the op's input cooperative tensors. A threadgroup barrier (mem_none)
// every BK keeps the simdgroups in lockstep (shared cache lines of A and B). Unlike MLX, which hard-codes the
// cooperative tensors' lane layout of the neural-accelerator GPUs, every element's position comes from the tensor's
// get_multidimensional_index (index 0 = the column / inner dimension, 1 = the row): the same kernel is correct on
// GPUs without neural accelerators (the M2 Max, where matmul2d runs on the shader ALUs with another layout: the MLX
// layout gave wrong results there, 2026-11-07).
//
//   lk_f16t_gemm_<BM>x<BN>[_nt]     D = epi(A @ op(B)), op(B) = B [K, N] or B^T for B [N, K] (audio_cnn's convs)
//   lk_f16t_gemm_swiglu_<BM>x<BN>   D = silu(A @ Bg) * (A @ Bu), B = [gate | up] [K, 2N]: both accumulators per
//                                   simdgroup share the A operand
//   lk_f16t_gemm[_swiglu]_nax_*     the same with MLX's fixed neural-accelerator fragment layout (Apple10+ only; opt-in
//                                   until validated on the phone: LOKINFER_F16T_KERNEL=nax), lk_f16t_gemm_naxr_128x128
//                                   with relaxed_precision (measurement only)
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "lk_kquant.h"
#include "lk_mx.h"

using namespace metal;

// As f16_fused.metal: precise exp (GELU, SiLU), no contraction of a * b + c.
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

#define LKT_UNROLL _Pragma("clang loop unroll(full)")
#define LKT_NO_UNROLL _Pragma("clang loop unroll(disable)")

// erfc / GELU / SiLU: the same functions as f16_fused.metal (lko_erfc: Numerical Recipes' erfcc, rel. err < 1.2e-7).
inline float lkt_erfc(float z) {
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
inline float lkt_gelu(float x) { return 0.5f * x * lkt_erfc(-x * 0.70710678118654752f); }
inline float lkt_silu_mul(float g, float u) { return g / (1.0f + exp(-g)) * u; }

// The steel kernels' parameter block (LkF16oGemmParams), so the host fills both the same way.
struct LkF16tGemmParams {
  int M, N, K, lda, ldb, ldd, ldr, tiles_n, tiles_m, swizzle_log, gemm_k_iterations;
  uint has_bias, act, has_res, has_clamp;
  float lim;
  uint shift_m;  // lk_f16t_gemm_naxm: 1 = the edge row tile's simdgroups move up to rows [M - SM, M) (needs M >= SM)
};

// ---- the simdgroup's K loop ----------------------------------------------------------------------------------------

constant constexpr short LKT_SK = 32;  // K per step

template <short SM, short SN, bool TB>
struct LktOp {
  using op_t = mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(
                                             SM, SN, LKT_SK, false, TB, false,
                                             mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
                                         execution_simdgroup>;
  using a_t = typename op_t::template cooperative_tensor_left_input_t<half, half, float>;
  using b_t = typename op_t::template cooperative_tensor_right_input_t<half, half, float>;
  using c_t = typename op_t::template cooperative_tensor_destination_t<a_t, b_t, float>;
};

// The op's left operand (A [SM rows, SK] at A, leading dimension lda) into a; SAFE: rows >= sm or columns >= sk read 0.
template <class CT, bool SAFE>
inline void lkt_fill(thread CT& t, const device half* p, int ld, short rows, short cols) {
  LKT_UNROLL
  for (ushort i = 0; i < t.get_capacity(); i++) {
    if (!t.is_valid_element(i)) continue;
    const auto ix = t.get_multidimensional_index(i);  // [0] = column, [1] = row
    if (SAFE)
      t[i] = (ix[1] < rows && ix[0] < cols) ? p[ix[1] * ld + ix[0]] : half(0);
    else
      t[i] = p[ix[1] * ld + ix[0]];
  }
}

// One K step of sk (<= SK) at (A, B): C[nb] += A @ op(B + nb * boff) for NB column blocks (SwiGLU: gate, up).
template <short SM, short SN, short NB, bool TB, bool SAFE>
inline void lkt_step(thread typename LktOp<SM, SN, TB>::c_t& C0, thread typename LktOp<SM, SN, TB>::c_t& C1,
                     const device half* A, const device half* B,
                     int lda, int ldb, int boff, short sm, short sn, short sk) {
  using O = LktOp<SM, SN, TB>;
  typename O::op_t op;
  auto a = op.template get_left_input_cooperative_tensor<half, half, float>();
  lkt_fill<decltype(a), SAFE>(a, A, lda, sm, sk);
  LKT_UNROLL
  for (short nb = 0; nb < NB; nb++) {
    auto b = op.template get_right_input_cooperative_tensor<half, half, float>();
    if (TB)  // B [N, K]: rows n, columns k
      lkt_fill<decltype(b), SAFE>(b, B + nb * boff, ldb, sn, sk);
    else  // B [K, N]: rows k, columns n
      lkt_fill<decltype(b), SAFE>(b, B + nb * boff, ldb, sk, sn);
    if (nb == 0)
      op.run(a, b, C0);
    else
      op.run(a, b, C1);
  }
}

// C[nb] = A [sm rows, K] @ op(B) for the simdgroup's block. Full SK steps (a mem_none threadgroup barrier every BK),
// then K's tail (< SK) with K-guarded loads. ALIGNED: the block has SM rows and SN columns (unguarded loads in the full
// steps). All simdgroups run the barriers, those without output (sm or sn <= 0) skip the work.
template <short SM, short SN, short NB, int BK, bool TB, bool ALIGNED>
inline void lkt_kloop(thread typename LktOp<SM, SN, TB>::c_t& C0, thread typename LktOp<SM, SN, TB>::c_t& C1,
                      const device half* A, const device half* B,
                      int lda, int ldb, int boff, int K, short sm, short sn) {
  const bool has_output = sm > 0 && sn > 0;
  const int a_step = LKT_SK, b_step = TB ? LKT_SK : LKT_SK * ldb;
  // One flat loop over the full K steps (nesting the BK loop around the SK loop lost the accumulator between
  // iterations on the M2's matmul2d: only the last K step survived, 2026-11-07), the barrier every BK / SK steps.
  constexpr int per_barrier = BK / LKT_SK;
  const int full = K / LKT_SK, barrier_steps = K / BK * per_barrier;
  LKT_NO_UNROLL
  for (int s = 0; s < full; s++) {
    if (s < barrier_steps && s % per_barrier == 0) threadgroup_barrier(mem_flags::mem_none);
    if (!ALIGNED && !has_output) continue;
    lkt_step<SM, SN, NB, TB, !ALIGNED>(C0, C1, A, B, lda, ldb, boff, sm, sn, LKT_SK);
    A += a_step;
    B += b_step;
  }
  if (!ALIGNED && !has_output) return;
  const int rest = K - full * LKT_SK;
  const short tail = short(rest);
  if (tail > 0) lkt_step<SM, SN, NB, TB, true>(C0, C1, A, B, lda, ldb, boff, sm, sn, tail);
}

template <class CT>
inline void lkt_clear(thread CT& C) {
  LKT_UNROLL
  for (ushort i = 0; i < C.get_capacity(); i++)
    if (C.is_valid_element(i)) C[i] = 0.0f;
}

// ---- kernels -------------------------------------------------------------------------------------------------------

// Tile (tid) -> (column block, row block); MLX's swizzle (swizzle_log 0: plain).
inline int2 lkt_tile(uint3 tid, int swizzle_log) {
  const int ty = (int(tid.y) << swizzle_log) + (int(tid.x) & ((1 << swizzle_log) - 1));
  const int tx = int(tid.x) >> swizzle_log;
  return int2(tx, ty);
}

// D[M, N] = epilogue(A[M, K] @ op(B)): + bias[col], GELU(erf), + R[row, col], clamp(+-lim), each on the float
// accumulator (the steel kernel's order), rounded once to half.
template <int BM, int BN, int WM, int WN, int BK, bool TB>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void lk_f16t_gemm(
    const device half* A [[buffer(0)]], const device half* B [[buffer(1)]], const device half* bias [[buffer(2)]],
    device half* D [[buffer(3)]], const device half* R [[buffer(4)]], const constant LkF16tGemmParams* p [[buffer(5)]],
    ushort sg [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short SM = BM / WM, SN = BN / WN;
  const int2 t = lkt_tile(tid, p->swizzle_log);
  if (p->tiles_n <= t.x || p->tiles_m <= t.y) return;
  const int row0 = t.y * BM + SM * (sg / WN), col0 = t.x * BN + SN * (sg % WN);
  const short sm = short(clamp(p->M - row0, -1, int(SM))), sn = short(clamp(p->N - col0, -1, int(SN)));
  const device half* Ab = A + size_t(row0) * p->lda;
  const device half* Bb = B + (TB ? size_t(col0) * p->ldb : size_t(col0));
  typename LktOp<SM, SN, TB>::c_t C;
  lkt_clear(C);
  if (sm == SM && sn == SN)
    lkt_kloop<SM, SN, 1, BK, TB, true>(C, C, Ab, Bb, p->lda, p->ldb, 0, p->K, sm, sn);
  else
    lkt_kloop<SM, SN, 1, BK, TB, false>(C, C, Ab, Bb, p->lda, p->ldb, 0, p->K, sm, sn);
  if (sm <= 0 || sn <= 0) return;
  LKT_UNROLL
  for (ushort i = 0; i < C.get_capacity(); i++) {
    if (!C.is_valid_element(i)) continue;
    const auto ix = C.get_multidimensional_index(i);
    if (ix[1] >= sm || ix[0] >= sn) continue;
    const int row = row0 + ix[1], col = col0 + ix[0];
    float v = C[i];
    if (p->has_bias) v = v + float(bias[col]);
    if (p->act == 1) v = lkt_gelu(v);
    if (p->has_res) v = v + float(R[size_t(row) * p->ldr + col]);
    if (p->has_clamp) v = clamp(v, -p->lim, p->lim);
    D[size_t(row) * p->ldd + col] = half(v);
  }
}

#define LKT_GEMM(name, BM, BN, WM, WN, BK, TB)                                                                     \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm<BM, BN, WM, WN, BK, TB>(                               \
      const device half*, const device half*, const device half*, device half*, const device half*,                \
      const constant LkF16tGemmParams*, ushort, uint3);

// 128 x 128 with 4 x 4 simdgroups and BK 512: MLX's iPhone configuration; 64 x 128 / 64 x 64 for smaller grids.
LKT_GEMM("lk_f16t_gemm_128x128", 128, 128, 4, 4, 512, false)
LKT_GEMM("lk_f16t_gemm_64x128", 64, 128, 2, 4, 512, false)
LKT_GEMM("lk_f16t_gemm_64x64", 64, 64, 2, 2, 512, false)
LKT_GEMM("lk_f16t_gemm_128x128_nt", 128, 128, 4, 4, 512, true)
LKT_GEMM("lk_f16t_gemm_64x128_nt", 64, 128, 2, 4, 512, true)
LKT_GEMM("lk_f16t_gemm_64x64_nt", 64, 64, 2, 2, 512, true)

// SwiGLU: B = [gate | up] [K, 2N] (ldb = 2N, N = p->N output columns): each simdgroup accumulates its gate block
// (columns col0..) and up block (N + col0..) from the same A operand, then D = silu(g) * u (one rounding).
template <int BM, int BN, int WM, int WN, int BK, bool TB>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void lk_f16t_gemm_swiglu(
    const device half* A [[buffer(0)]], const device half* B [[buffer(1)]], device half* D [[buffer(2)]],
    const constant LkF16tGemmParams* p [[buffer(3)]], ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short SM = BM / WM, SN = BN / WN;
  const int2 t = lkt_tile(tid, p->swizzle_log);
  if (p->tiles_n <= t.x || p->tiles_m <= t.y) return;
  const int row0 = t.y * BM + SM * (sg / WN), col0 = t.x * BN + SN * (sg % WN);
  const short sm = short(clamp(p->M - row0, -1, int(SM))), sn = short(clamp(p->N - col0, -1, int(SN)));
  const device half* Ab = A + size_t(row0) * p->lda;
  // TB: B = [gate ; up] [2N, K]: the up block is N rows further; else [gate | up] [K, 2N]: N columns further
  const device half* Bb = B + (TB ? size_t(col0) * p->ldb : size_t(col0));
  const int boff = TB ? p->N * p->ldb : p->N;
  typename LktOp<SM, SN, TB>::c_t G, U;
  lkt_clear(G);
  lkt_clear(U);
  if (sm == SM && sn == SN)
    lkt_kloop<SM, SN, 2, BK, TB, true>(G, U, Ab, Bb, p->lda, p->ldb, boff, p->K, sm, sn);
  else
    lkt_kloop<SM, SN, 2, BK, TB, false>(G, U, Ab, Bb, p->lda, p->ldb, boff, p->K, sm, sn);
  if (sm <= 0 || sn <= 0) return;
  LKT_UNROLL
  for (ushort i = 0; i < G.get_capacity(); i++) {
    if (!G.is_valid_element(i)) continue;
    const auto ix = G.get_multidimensional_index(i);
    if (ix[1] >= sm || ix[0] >= sn) continue;
    D[size_t(row0 + ix[1]) * p->ldd + col0 + ix[0]] = half(lkt_silu_mul(G[i], U[i]));
  }
}

#define LKT_GEMM_SWIGLU(name, BM, BN, WM, WN, BK, TB)                                                              \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_swiglu<BM, BN, WM, WN, BK, TB>(                        \
      const device half*, const device half*, device half*, const constant LkF16tGemmParams*, ushort, uint3);

LKT_GEMM_SWIGLU("lk_f16t_gemm_swiglu_128x128", 128, 128, 4, 4, 512, false)
LKT_GEMM_SWIGLU("lk_f16t_gemm_swiglu_64x128", 64, 128, 2, 4, 512, false)
LKT_GEMM_SWIGLU("lk_f16t_gemm_swiglu_64x64", 64, 64, 2, 2, 512, false)
LKT_GEMM_SWIGLU("lk_f16t_gemm_swiglu_128x128_nt", 128, 128, 4, 4, 512, true)
LKT_GEMM_SWIGLU("lk_f16t_gemm_swiglu_64x128_nt", 64, 128, 2, 4, 512, true)
LKT_GEMM_SWIGLU("lk_f16t_gemm_swiglu_64x64_nt", 64, 64, 2, 2, 512, true)

// ---- neural-accelerator layout variant (lk_f16t_*_nax) ---------------------------------------------------------------
// MLX's scheme exactly: the accumulators live in 16 x 16 float register fragments, operands are loaded as 16 x 16 half
// fragments in the lane layout of the neural accelerators' matmul2d (16, 32, 16) cooperative tensors (lane l: rows fm,
// fm + 8, columns fn .. fn + 3; 4 contiguous halves per row: vector loads), copied into the op's cooperative tensors
// for each run. Only valid where that layout holds (Apple10+ GPUs; wrong on the M2): tested on the phone.

typedef vec<half, 8> lkt_hfrag;
typedef vec<float, 8> lkt_ffrag;

inline short2 lkt_coord(ushort lane) {
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  return short2(fn, fm);
}
inline void lkt_fload(thread lkt_hfrag& f, const device half* src, int ld, short2 sc) {
  src += sc.y * ld + sc.x;
  LKT_UNROLL
  for (short i = 0; i < 2; i++) {
    LKT_UNROLL
    for (short j = 0; j < 4; j++) f[i * 4 + j] = src[i * 8 * ld + j];
  }
}
// The same fragment read from threadgroup memory (2026-12-08, V 131072: K blocks staged once per threadgroup)
inline void lkt_fload_tg(thread lkt_hfrag& f, const threadgroup half* src, int ld, short2 sc) {
  src += sc.y * ld + sc.x;
  LKT_UNROLL
  for (short i = 0; i < 2; i++) {
    LKT_UNROLL
    for (short j = 0; j < 4; j++) f[i * 4 + j] = src[i * 8 * ld + j];
  }
}
// 2 x 4-wide vector loads per lane (2026-12-03: the per-KV-block cost of our attention grows faster than MLX nax's;
// lkt_fload's 8 scalar half reads may not be merged by the compiler). Needs src + sc.x 8-byte aligned (ld % 4 == 0).
inline void lkt_fload4(thread lkt_hfrag& f, const device half* src, int ld, short2 sc) {
  src += sc.y * ld + sc.x;
  const half4 r0 = *(const device half4*)src, r1 = *(const device half4*)(src + 8 * ld);
  f[0] = r0.x, f[1] = r0.y, f[2] = r0.z, f[3] = r0.w, f[4] = r1.x, f[5] = r1.y, f[6] = r1.z, f[7] = r1.w;
}
// TRB (2026-12-11, iPhone: B [K, N] (encoder weights) ran the non-transposed matmul2d 5-15 % slower than B [N, K] at
// 1455 / 3902 rows, gnt / gnn race): the [N, K] fragment (row n, col k) gathered from [K, N] memory (src = &B[k0][n0])
inline void lkt_fload_tr(thread lkt_hfrag& f, const device half* src, int ld, short2 sc) {
  src += sc.x * ld + sc.y;
  LKT_UNROLL
  for (short i = 0; i < 2; i++) {
    LKT_UNROLL
    for (short j = 0; j < 4; j++) f[i * 4 + j] = src[j * ld + i * 8];
  }
}
inline void lkt_fload_tr_safe(thread lkt_hfrag& f, const device half* src, int ld, short2 sc, short rows, short cols) {
  src += sc.x * ld + sc.y;
  const short lr = rows - sc.y, lc = cols - sc.x;
  LKT_UNROLL
  for (short i = 0; i < 2; i++) {
    LKT_UNROLL
    for (short j = 0; j < 4; j++) f[i * 4 + j] = (i * 8 < lr && j < lc) ? src[j * ld + i * 8] : half(0);
  }
}
inline void lkt_fload_safe(thread lkt_hfrag& f, const device half* src, int ld, short2 sc, short rows, short cols) {
  src += sc.y * ld + sc.x;
  const short lr = rows - sc.y, lc = cols - sc.x;
  LKT_UNROLL
  for (short i = 0; i < 2; i++) {
    LKT_UNROLL
    for (short j = 0; j < 4; j++) f[i * 4 + j] = (i * 8 < lr && j < lc) ? src[i * 8 * ld + j] : half(0);
  }
}

// float left operand (P V with P kept in float, as MLX attention_nax / Apple's WWDC26 sample: no P -> half convert)
template <bool RELAXED>
inline void lkt_fmma_fa(thread lkt_ffrag& c0, thread lkt_ffrag& c1, thread const lkt_ffrag& a, thread const lkt_hfrag& b0,
                        thread const lkt_hfrag& b1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, false, RELAXED, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<float, half, float>();
  auto cb = op.template get_right_input_cooperative_tensor<float, half, float>();
  auto cc = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ca)>,
                                                           remove_addrspace_t<decltype(cb)>, float>();
  LKT_UNROLL
  for (short i = 0; i < 8; i++) {
    ca[i] = a[i];
    cb[i] = b0[i];
    cb[8 + i] = b1[i];
    cc[i] = c0[i];
    cc[8 + i] = c1[i];
  }
  op.run(ca, cb, cc);
  LKT_UNROLL
  for (short i = 0; i < 8; i++) {
    c0[i] = cc[i];
    c1[i] = cc[8 + i];
  }
}
// 2026-12-08 (V 262144 / 524288): the right operand passed to matmul2d as a device-memory tensor view (tensor_inline
// over the KV cache, row stride ld) instead of fragments loaded by hand -- MPP's own load path (MPPTensorOpsMatMul2d.h:
// "A and B can be tensor_handle, tensor_offset, and tensor_inline"; left / destination stay cooperative). Unmeasured
// anywhere we found (PyTorch's MPP attention and ours both load fragments by hand); the ablation put K loads at 31-34 %.
// TB = true: B is 32 rows (keys) x 16 contiguous columns (Q K^T); TB = false: B is 16 rows (keys) x 32 columns (P V).
template <bool TB, bool RELAXED, typename AT>
inline void lkt_fmma_dev(thread lkt_ffrag& c0, thread lkt_ffrag& c1, thread const vec<AT, 8>& a, const device half* bp, int ld) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, TB, RELAXED, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
  using BE = metal::conditional_t<TB, metal::extents<int32_t, 16, 32>, metal::extents<int32_t, 32, 16>>;
  metal::tensor<device half, BE, metal::tensor_inline> bt(const_cast<device half*>(bp), BE(), metal::array<int32_t, 2>{1, ld});
  auto ca = op.template get_left_input_cooperative_tensor<AT, half, float>();
  auto cc = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ca)>, decltype(bt), float>();
  LKT_UNROLL
  for (short i = 0; i < 8; i++) {
    ca[i] = a[i];
    cc[i] = c0[i];
    cc[8 + i] = c1[i];
  }
  op.run(ca, bt, cc);
  LKT_UNROLL
  for (short i = 0; i < 8; i++) {
    c0[i] = cc[i];
    c1[i] = cc[8 + i];
  }
}
template <bool TB, bool RELAXED>
inline void lkt_fmma(thread lkt_ffrag& c0, thread lkt_ffrag& c1, thread const lkt_hfrag& a, thread const lkt_hfrag& b0,
                     thread const lkt_hfrag& b1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, TB, RELAXED, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto cc = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ca)>,
                                                           remove_addrspace_t<decltype(cb)>, float>();
  LKT_UNROLL
  for (short i = 0; i < 8; i++) {
    ca[i] = a[i];
    cb[i] = b0[i];
    cb[8 + i] = b1[i];
    cc[i] = c0[i];
    cc[8 + i] = c1[i];
  }
  op.run(ca, cb, cc);
  LKT_UNROLL
  for (short i = 0; i < 8; i++) {
    c0[i] = cc[i];
    c1[i] = cc[8 + i];
  }
}

// One K step (sk <= 32) for an SM x SN block, NB column blocks (B + nb * boff).
// AG (2026-12-11, f16.rms_gemm_epi): A fragments scaled by the per-column gamma G[k] as loaded (x * g rounded to half;
// the caller scales output rows by rstd), so rmsnorm + GEMM needs no normalized [M, K] workspace. Needs K % 32 == 0
// (G read 4 columns at a time, no tail) and G 8-byte aligned.
template <short TM, short TN, short NB, bool TB, bool SAFE, bool RELAXED, short KK = 2, bool DB = false, bool TRB = false,
          bool LD4 = false, bool AG = false>
inline void lkt_fstep(thread lkt_ffrag (&C)[NB][TM][TN], const device half* A, const device half* B, int lda, int ldb,
                      int boff, short2 sc, short sm, short sn, short sk, const device half* G = nullptr) {
  lkt_hfrag af[TM][KK];
  LKT_UNROLL
  for (short mm = 0; mm < TM; mm++) {
    LKT_UNROLL
    for (short kk = 0; kk < KK; kk++) {
      const device half* p = A + (mm * 16) * lda + kk * 16;
      if (SAFE)
        lkt_fload_safe(af[mm][kk], p, lda, sc, short(sm - mm * 16), short(sk - kk * 16));
      else if (LD4)
        lkt_fload4(af[mm][kk], p, lda, sc);
      else
        lkt_fload(af[mm][kk], p, lda, sc);
    }
  }
  if (AG) {
    LKT_UNROLL
    for (short kk = 0; kk < KK; kk++) {
      const half4 gv = *(const device half4*)(G + kk * 16 + sc.x);
      LKT_UNROLL
      for (short mm = 0; mm < TM; mm++) {
        af[mm][kk][0] *= gv.x, af[mm][kk][1] *= gv.y, af[mm][kk][2] *= gv.z, af[mm][kk][3] *= gv.w;
        af[mm][kk][4] *= gv.x, af[mm][kk][5] *= gv.y, af[mm][kk][6] *= gv.z, af[mm][kk][7] *= gv.w;
      }
    }
  }
  if (DB && TB && !SAFE && TN % 2 == 0) {  // DB (2026-12-08): B (weights) read by matmul2d as a device tensor view
    LKT_UNROLL
    for (short nb = 0; nb < NB; nb++)
      LKT_UNROLL
      for (short mm = 0; mm < TM; mm++)
        LKT_UNROLL
        for (short nn = 0; nn < TN; nn += 2)
          LKT_UNROLL
          for (short kk = 0; kk < KK; kk++)
            lkt_fmma_dev<true, RELAXED, half>(C[nb][mm][nn], C[nb][mm][nn + 1], af[mm][kk], B + nb * boff + (nn * 16) * ldb + kk * 16, ldb);
    return;
  }
  LKT_UNROLL
  for (short nb = 0; nb < NB; nb++) {
    lkt_hfrag bf[KK][TN];
    LKT_UNROLL
    for (short kk = 0; kk < KK; kk++) {
      LKT_UNROLL
      for (short nn = 0; nn < TN; nn++) {
        if (TB) {
          const device half* p = B + nb * boff + (nn * 16) * ldb + kk * 16;
          if (SAFE)
            lkt_fload_safe(bf[kk][nn], p, ldb, sc, short(sn - nn * 16), short(sk - kk * 16));
          else if (LD4)
            lkt_fload4(bf[kk][nn], p, ldb, sc);
          else
            lkt_fload(bf[kk][nn], p, ldb, sc);
        } else if (TRB) {  // [N, K] fragment (rows n, cols k) read from [K, N] memory
          const device half* p = B + nb * boff + (kk * 16) * ldb + nn * 16;
          if (SAFE)
            lkt_fload_tr_safe(bf[kk][nn], p, ldb, sc, short(sn - nn * 16), short(sk - kk * 16));
          else
            lkt_fload_tr(bf[kk][nn], p, ldb, sc);
        } else {
          const device half* p = B + nb * boff + (kk * 16) * ldb + nn * 16;
          if (SAFE)
            lkt_fload_safe(bf[kk][nn], p, ldb, sc, short(sk - kk * 16), short(sn - nn * 16));
          else
            lkt_fload(bf[kk][nn], p, ldb, sc);
        }
      }
    }
    LKT_UNROLL
    for (short mm = 0; mm < TM; mm++) {
      LKT_UNROLL
      for (short nn = 0; nn < TN; nn += 2) {
        LKT_UNROLL
        for (short kk = 0; kk < KK; kk++)
          lkt_fmma<TB || TRB, RELAXED>(C[nb][mm][nn], C[nb][mm][nn + 1], af[mm][kk], bf[kk][nn], bf[kk][nn + 1]);
      }
    }
  }
}

// KK: 16-wide K fragments per step (2 = 32 deep, the default; 4 = 64 deep: twice the independent loads in flight per
// step, 2026-12-07 for the latency-bound few-row tiles)
// VB (2026-12-10, S10 iPhone: MLX's 128x128 NAX tile beats our identical-design tile by ~35 %; gemm_nax.h:66 declares a
// `volatile int compiler_barrier` per K step): a volatile local per step keeps the compiler from hoisting the next
// step's fragment loads into this one (register pressure -> resident simdgroups)
template <short TM, short TN, short NB, int BK, bool TB, bool ALIGNED, bool RELAXED, short KK = 2, bool DB = false, bool VB = false,
          bool TRB = false, bool LD4 = false, bool AG = false>
inline void lkt_fkloop(thread lkt_ffrag (&C)[NB][TM][TN], const device half* A, const device half* B, int lda, int ldb,
                       int boff, int K, short2 sc, short sm, short sn, const device half* G = nullptr) {
  constexpr short SK = 16 * KK;
  const bool has_output = sm > 0 && sn > 0;
  const int a_step = SK, b_step = TB ? SK : SK * ldb;
  constexpr int per_barrier = BK / SK;
  const int full = K / SK, barrier_steps = K / BK * per_barrier;
  LKT_NO_UNROLL
  for (int s = 0; s < full; s++) {
    if (s < barrier_steps && s % per_barrier == 0) threadgroup_barrier(mem_flags::mem_none);
    if (!ALIGNED && !has_output) continue;
    if (VB) {
      volatile int compiler_barrier;
      lkt_fstep<TM, TN, NB, TB, !ALIGNED, RELAXED, KK, DB, TRB, LD4, AG>(C, A, B, lda, ldb, boff, sc, sm, sn, SK, G);
      (void)compiler_barrier;
    } else {
      lkt_fstep<TM, TN, NB, TB, !ALIGNED, RELAXED, KK, DB, TRB, LD4, AG>(C, A, B, lda, ldb, boff, sc, sm, sn, SK, G);
    }
    A += a_step;
    B += b_step;
    if (AG) G += a_step;
  }
  if (!ALIGNED && !has_output) return;
  const short tail = short(K - full * SK);  // AG: the host guarantees K % 32 == 0 (no tail)
  if (!AG && tail > 0) lkt_fstep<TM, TN, NB, TB, true, RELAXED, KK, false, TRB>(C, A, B, lda, ldb, boff, sc, sm, sn, tail);
}

// K slices inside a threadgroup (2026-12-07, iPhone L1 few-row GEMMs; CUTLASS-style "sliced-K"): KS simdgroups share
// one output tile, each runs the K loop over its own K / KS range; slices 1.. add their accumulators into slice 0
// through threadgroup memory. Every simdgroup reaches the barrier (callers keep the K loop's barrier counts equal: the
// host only picks KS > 1 when K % (KS * 32) == 0 and WM = WN = 1).
template <short NB, short TM, short TN, short KS>
inline bool lkt_kslice_reduce(thread lkt_ffrag (&C)[NB][TM][TN], threadgroup float* red, ushort slice, ushort lane) {
  constexpr int FR = NB * TM * TN * 8;  // floats per lane
  if (slice > 0) {
    int i = 0;
    LKT_UNROLL
    for (short nb = 0; nb < NB; nb++)
      LKT_UNROLL
      for (short mm = 0; mm < TM; mm++)
        LKT_UNROLL
        for (short nn = 0; nn < TN; nn++)
          LKT_UNROLL
          for (short e = 0; e < 8; e++, i++) red[(int(slice - 1) * FR + i) * 32 + lane] = C[nb][mm][nn][e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (slice > 0) return false;
  for (short k = 0; k < KS - 1; k++) {
    int i = 0;
    LKT_UNROLL
    for (short nb = 0; nb < NB; nb++)
      LKT_UNROLL
      for (short mm = 0; mm < TM; mm++)
        LKT_UNROLL
        for (short nn = 0; nn < TN; nn++)
          LKT_UNROLL
          for (short e = 0; e < 8; e++, i++) C[nb][mm][nn][e] += red[(int(k) * FR + i) * 32 + lane];
  }
  return true;
}

template <int BM, int BN, int WM, int WN, int BK, bool TB, bool RELAXED, bool FAST = false, short KS = 1, short KK = 2, bool DB = false, bool VB = false,
          bool TRB = false, bool V4 = false>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32 * KS)]] void lk_f16t_gemm_nax(
    const device half* A [[buffer(0)]], const device half* B [[buffer(1)]], const device half* bias [[buffer(2)]],
    device half* D [[buffer(3)]], const device half* R [[buffer(4)]], const constant LkF16tGemmParams* p [[buffer(5)]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short SM = BM / WM, SN = BN / WN, TM = SM / 16, TN = SN / 16;
  const int2 t = lkt_tile(tid, p->swizzle_log);
  if (p->tiles_n <= t.x || p->tiles_m <= t.y) return;
  const ushort slice = KS > 1 ? sg / (WM * WN) : 0, ts = KS > 1 ? sg % (WM * WN) : sg;
  const int row0 = t.y * BM + SM * (ts / WN), col0 = t.x * BN + SN * (ts % WN);
  const short sm = short(clamp(p->M - row0, -1, int(SM))), sn = short(clamp(p->N - col0, -1, int(SN)));
  const short2 sc = lkt_coord(lane);
  const int kc = p->K / KS, k0 = int(slice) * kc;
  const device half* Ab = A + size_t(row0) * p->lda + k0;
  const device half* Bb = B + (TB ? size_t(col0) * p->ldb + k0 : size_t(col0) + size_t(k0) * p->ldb);
  lkt_ffrag C[1][TM][TN];
  LKT_UNROLL
  for (short mm = 0; mm < TM; mm++) {
    LKT_UNROLL
    for (short nn = 0; nn < TN; nn++) C[0][mm][nn] = 0.0f;
  }
  if (FAST) {
    // 2026-12-01 (L8.22, MLX's align_M / N / K specialization, gemm_nax.h:52-95): the host guarantees full tiles, K % BK
    // == 0 and no epilogue -> a nested K loop (one barrier per BK, no modulo) and contiguous half4 stores below
    const int a_step = LKT_SK, b_step = TB ? LKT_SK : LKT_SK * p->ldb;
    const device half* Ak = Ab;
    const device half* Bk = Bb;
    LKT_NO_UNROLL
    for (int kb = 0; kb < p->K / BK; kb++) {
      threadgroup_barrier(mem_flags::mem_none);
      LKT_NO_UNROLL
      for (int s = 0; s < BK / LKT_SK; s++) {
        lkt_fstep<TM, TN, 1, TB, false, RELAXED>(C, Ak, Bk, p->lda, p->ldb, 0, sc, sm, sn, LKT_SK);
        Ak += a_step;
        Bk += b_step;
      }
    }
    LKT_UNROLL
    for (short mm = 0; mm < TM; mm++) {
      LKT_UNROLL
      for (short nn = 0; nn < TN; nn++) {
        LKT_UNROLL
        for (short h = 0; h < 2; h++) {
          const int row = row0 + mm * 16 + sc.y + h * 8, col = col0 + nn * 16 + sc.x;
          const lkt_ffrag f = C[0][mm][nn];
          *reinterpret_cast<device half4*>(D + size_t(row) * p->ldd + col) =
              h ? half4(f[4], f[5], f[6], f[7]) : half4(f[0], f[1], f[2], f[3]);
        }
      }
    }
    return;
  }
  if (sm == SM && sn == SN)
    lkt_fkloop<TM, TN, 1, BK, TB, true, RELAXED, KK, DB, VB, TRB, V4>(C, Ab, Bb, p->lda, p->ldb, 0, kc, sc, sm, sn);
  else
    lkt_fkloop<TM, TN, 1, BK, TB, false, RELAXED, KK, false, VB, TRB>(C, Ab, Bb, p->lda, p->ldb, 0, kc, sc, sm, sn);
  if (KS > 1) {
    threadgroup float red[(KS > 1 ? KS - 1 : 1) * TM * TN * 8 * 32];
    if (!lkt_kslice_reduce<1, TM, TN, KS>(C, red, slice, lane)) return;
  }
  if (sm <= 0 || sn <= 0) return;
  if (V4 && sm == SM && sn == SN) {  // f16.tensor_v4 (2026-12-11): 4 contiguous columns per load / store (host: N, ldd, ldr % 4 == 0)
    LKT_UNROLL
    for (short mm = 0; mm < TM; mm++) {
      LKT_UNROLL
      for (short nn = 0; nn < TN; nn++) {
        LKT_UNROLL
        for (short h = 0; h < 2; h++) {
          const int row = row0 + mm * 16 + sc.y + h * 8, col = col0 + nn * 16 + sc.x;
          const lkt_ffrag f = C[0][mm][nn];
          float4 v = h ? float4(f[4], f[5], f[6], f[7]) : float4(f[0], f[1], f[2], f[3]);
          if (p->has_bias) v += float4(*reinterpret_cast<const device half4*>(bias + col));
          if (p->act == 1) v = float4(lkt_gelu(v.x), lkt_gelu(v.y), lkt_gelu(v.z), lkt_gelu(v.w));
          if (p->has_res) v += float4(*reinterpret_cast<const device half4*>(R + size_t(row) * p->ldr + col));
          if (p->has_clamp) v = clamp(v, -p->lim, p->lim);
          *reinterpret_cast<device half4*>(D + size_t(row) * p->ldd + col) = half4(v);
        }
      }
    }
    return;
  }
  LKT_UNROLL
  for (short mm = 0; mm < TM; mm++) {
    LKT_UNROLL
    for (short nn = 0; nn < TN; nn++) {
      LKT_UNROLL
      for (short i = 0; i < 8; i++) {
        const short r = mm * 16 + sc.y + (i >> 2) * 8, c = nn * 16 + sc.x + (i & 3);
        if (r >= sm || c >= sn) continue;
        const int row = row0 + r, col = col0 + c;
        float v = C[0][mm][nn][i];
        if (p->has_bias) v = v + float(bias[col]);
        if (p->act == 1) v = lkt_gelu(v);
        if (p->has_res) v = v + float(R[size_t(row) * p->ldr + col]);
        if (p->has_clamp) v = clamp(v, -p->lim, p->lim);
        D[size_t(row) * p->ldd + col] = half(v);
      }
    }
  }
}

#define LKT_GEMM_NAX(name, BM, BN, WM, WN, BK, TB, RELAXED)                                                        \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_nax<BM, BN, WM, WN, BK, TB, RELAXED>(                  \
      const device half*, const device half*, const device half*, device half*, const device half*,                \
      const constant LkF16tGemmParams*, ushort, ushort, uint3);

// rmsnorm + GEMM without the normalized workspace (2026-12-11, f16.rms_gemm_epi; FlashNorm arXiv 2407.09577 / PyTorch
// "towards free normalization": defer the row's 1 / rms to the output): D[m, n] = rstd[m] * sum_k half(x[m, k] g[k]) W[n, k]
// with rstd from lk_f16_rstd (float per row). Transposed-B ([N, K] weights), K % 32 == 0, no other epilogue.
// SPEC (2026-12-11, f16.rms_gemm_epi_spec): host guarantees N % BN == 0 and K % BK == 0 -> full row tiles run the nested
// K loop (one barrier per BK, no modulo; MLX align_M = false / align_N / align_K = true), as lk_f16t_gemm_naxm
template <int BM, int BN, int WM, int WN, int BK, bool SPEC = false>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void lk_f16t_rmsgemm_nax(
    const device half* A [[buffer(0)]], const device half* B [[buffer(1)]], const device half* G [[buffer(2)]],
    device half* D [[buffer(3)]], const device float* RS [[buffer(4)]], const constant LkF16tGemmParams* p [[buffer(5)]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short SM = BM / WM, SN = BN / WN, TM = SM / 16, TN = SN / 16;
  const int2 t = lkt_tile(tid, p->swizzle_log);
  if (p->tiles_n <= t.x || p->tiles_m <= t.y) return;
  const int row0n = t.y * BM + SM * (sg / WN), col0 = t.x * BN + SN * (sg % WN);
  // f16.rms_gemm_shift (2026-12-11, SPEC twins only; as lk_f16t_gemm_naxm's shift + MLX gemm_nax.h has_output): in the
  // edge row tile every simdgroup reads rows [min(row0, M - SM), + SM) unguarded, stores only its own rows (r >= skip);
  // a simdgroup with no rows of its own keeps only the barriers
  const bool full = (t.y + 1) * BM <= int(p->M);
  const bool shift = SPEC && !full && p->shift_m != 0 && int(p->M) >= SM;
  const int row0 = shift ? min(row0n, int(p->M) - SM) : row0n, skip = row0n - row0;
  const bool idle = shift && row0n >= int(p->M);
  const short sm = shift ? short(SM) : short(clamp(int(p->M) - row0, -1, int(SM))),
              smst = shift ? short(min(int(p->M) - row0, int(SM))) : sm,
              sn = short(clamp(int(p->N) - col0, -1, int(SN)));
  const short2 sc = lkt_coord(lane);
  const device half* Ab = A + size_t(row0) * p->lda;
  const device half* Bb = B + size_t(col0) * p->ldb;
  lkt_ffrag C[1][TM][TN];
  LKT_UNROLL
  for (short mm = 0; mm < TM; mm++) {
    LKT_UNROLL
    for (short nn = 0; nn < TN; nn++) C[0][mm][nn] = 0.0f;
  }
  if (SPEC && (full || shift)) {
    const device half* Ak = Ab;
    const device half* Bk = Bb;
    const device half* Gk = G;
    LKT_NO_UNROLL
    for (int kb = 0; kb < p->K / BK; kb++) {
      threadgroup_barrier(mem_flags::mem_none);
      if (idle) continue;
      LKT_NO_UNROLL
      for (int s = 0; s < BK / LKT_SK; s++) {
        lkt_fstep<TM, TN, 1, true, false, false, 2, false, false, true, true>(C, Ak, Bk, p->lda, p->ldb, 0, sc, sm, sn, LKT_SK, Gk);
        Ak += LKT_SK;
        Bk += LKT_SK;
        Gk += LKT_SK;
      }
    }
  } else if (sm == SM && sn == SN)
    lkt_fkloop<TM, TN, 1, BK, true, true, false, 2, false, false, false, true, true>(C, Ab, Bb, p->lda, p->ldb, 0, p->K, sc, sm, sn, G);
  else
    lkt_fkloop<TM, TN, 1, BK, true, false, false, 2, false, false, false, false, true>(C, Ab, Bb, p->lda, p->ldb, 0, p->K, sc, sm, sn, G);
  if (smst <= skip || sm <= 0 || sn <= 0) return;
  LKT_UNROLL
  for (short mm = 0; mm < TM; mm++) {
    LKT_UNROLL
    for (short h = 0; h < 2; h++) {
      const short r = mm * 16 + sc.y + h * 8;
      if (r >= smst || r < skip) continue;
      const int row = row0 + r;
      const float rs = RS[row];
      LKT_UNROLL
      for (short nn = 0; nn < TN; nn++) {
        const short c = nn * 16 + sc.x;
        const lkt_ffrag f = C[0][mm][nn];
        const float4 v = rs * (h ? float4(f[4], f[5], f[6], f[7]) : float4(f[0], f[1], f[2], f[3]));
        if (c + 3 < sn) {
          *reinterpret_cast<device half4*>(D + size_t(row) * p->ldd + col0 + c) = half4(v);
        } else {
          for (short j = 0; j < 4; j++)
            if (c + j < sn) D[size_t(row) * p->ldd + col0 + c + j] = half(v[j]);
        }
      }
    }
  }
}
#define LKT_RMSGEMM_NAX(name, BM, BN, WM, WN)                                                                      \
  template [[host_name(name)]] [[kernel]] void lk_f16t_rmsgemm_nax<BM, BN, WM, WN, 512>(                          \
      const device half*, const device half*, const device half*, device half*, const device float*,               \
      const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_RMSGEMM_NAX("lk_f16t_rmsgemm_nax_128x128", 128, 128, 4, 4)
LKT_RMSGEMM_NAX("lk_f16t_rmsgemm_nax_64x128", 64, 128, 2, 4)
LKT_RMSGEMM_NAX("lk_f16t_rmsgemm_nax_64x64", 64, 64, 2, 2)
#define LKT_RMSGEMM_NAXS(name, BM, BN, WM, WN)                                                                     \
  template [[host_name(name)]] [[kernel]] void lk_f16t_rmsgemm_nax<BM, BN, WM, WN, 512, true>(                    \
      const device half*, const device half*, const device half*, device half*, const device float*,               \
      const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_RMSGEMM_NAXS("lk_f16t_rmsgemm_nax_128x128_s", 128, 128, 4, 4)
LKT_RMSGEMM_NAXS("lk_f16t_rmsgemm_nax_64x128_s", 64, 128, 2, 4)
LKT_RMSGEMM_NAXS("lk_f16t_rmsgemm_nax_64x64_s", 64, 64, 2, 2)

// Small tiles, one simdgroup per threadgroup (2026-12-06, iPhone few-row GEMMs after the MLX thin-GEMM port was deleted:
// 48 / 128-row GEMMs ran 2x behind MLX Swift on the 64x64 tile; research: tessl's skinny rule, more threadgroups for
// small M): f16.tensor_small_max_rows / f16.tensor_small_tile.
LKT_GEMM_NAX("lk_f16t_gemm_nax_32x32", 32, 32, 1, 1, 512, false, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_32x32_nt", 32, 32, 1, 1, 512, true, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_32x64", 32, 64, 1, 1, 512, false, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_32x64_nt", 32, 64, 1, 1, 512, true, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_16x64", 16, 64, 1, 1, 512, false, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_16x64_nt", 16, 64, 1, 1, 512, true, false)
// 2026-12-07 (iPhone L1, prefill chunks of <= 64 rows): all rows in ONE tile, so every weight is read once (32-row
// tiles read the gate|up weights twice at 48 rows); f16.tensor_small_tile_m64
LKT_GEMM_NAX("lk_f16t_gemm_nax_64x32", 64, 32, 1, 1, 512, false, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_64x32_nt", 64, 32, 1, 1, 512, true, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_64x16", 64, 16, 1, 1, 512, false, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_64x16_nt", 64, 16, 1, 1, 512, true, false)
// 2026-12-07 (iPhone L1; Apple MPP guide: matmul2d hides memory latency through occupancy, not software pipelining):
// the 32x32 per-simdgroup block of the small tile, 4 simdgroups side by side (1 x 4) -> 128-thread threadgroups
LKT_GEMM_NAX("lk_f16t_gemm_nax_32x128", 32, 128, 1, 4, 512, false, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_32x128_nt", 32, 128, 1, 4, 512, true, false)
#define LKT_GEMM_NAX_KS(name, KS)                                                                                   \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_nax<32, 32, 1, 1, 512, true, false, false, KS>(          \
      const device half*, const device half*, const device half*, device half*, const device half*,                \
      const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_NAX_KS("lk_f16t_gemm_nax_32x32_ks2_nt", 2)
LKT_GEMM_NAX_KS("lk_f16t_gemm_nax_32x32_ks4_nt", 4)
template [[host_name("lk_f16t_gemm_nax_32x32_ks4_k64_nt")]] [[kernel]] void lk_f16t_gemm_nax<32, 32, 1, 1, 512, true, false, false, 4, 4>(
    const device half*, const device half*, const device half*, device half*, const device half*,
    const constant LkF16tGemmParams*, ushort, ushort, uint3);
template [[host_name("lk_f16t_gemm_nax_32x32_ks2_k64_nt")]] [[kernel]] void lk_f16t_gemm_nax<32, 32, 1, 1, 512, true, false, false, 2, 4>(
    const device half*, const device half*, const device half*, device half*, const device half*,
    const constant LkF16tGemmParams*, ushort, ushort, uint3);
template [[host_name("lk_f16t_gemm_nax_32x32_k64_nt")]] [[kernel]] void lk_f16t_gemm_nax<32, 32, 1, 1, 512, true, false, false, 1, 4>(
    const device half*, const device half*, const device half*, device half*, const device half*,
    const constant LkF16tGemmParams*, ushort, ushort, uint3);
// 2026-12-08 (f16.tensor_small_devb): weights read by matmul2d as device tensor views (MPP's own load path)
template [[host_name("lk_f16t_gemm_nax_32x32_db_nt")]] [[kernel]] void lk_f16t_gemm_nax<32, 32, 1, 1, 512, true, false, false, 1, 2, true>(
    const device half*, const device half*, const device half*, device half*, const device half*,
    const constant LkF16tGemmParams*, ushort, ushort, uint3);
template [[host_name("lk_f16t_gemm_nax_32x32_k64_db_nt")]] [[kernel]] void lk_f16t_gemm_nax<32, 32, 1, 1, 512, true, false, false, 1, 4, true>(
    const device half*, const device half*, const device half*, device half*, const device half*,
    const constant LkF16tGemmParams*, ushort, ushort, uint3);
template [[host_name("lk_f16t_gemm_nax_64x32_db_nt")]] [[kernel]] void lk_f16t_gemm_nax<64, 32, 1, 1, 512, true, false, false, 1, 2, true>(
    const device half*, const device half*, const device half*, device half*, const device half*,
    const constant LkF16tGemmParams*, ushort, ushort, uint3);

// ---- thin GEMM for few-row prefill chunks (2026-12-08, iPhone L1 48-row chain losers) --------------------------------
// Own code after the design of MLX's gemm_thin_nax (MLX matmul.cpp case 2: M <= 64 with transposed B): each simdgroup
// owns a 32 x 32 output block and runs ONE matmul2d(32, 32, 64) per 64-deep K chunk -- A loaded into the op's left
// cooperative tensor from a device tensor view, B (the weights) handed to the op as a device tensor view (MPP reads it)
// -- KS simdgroups split K (partials summed through threadgroup memory), a mem_none barrier every 4 chunks keeps them
// near each other in K, and the grid walks row blocks first (the blocks that share a weight block run together).
// Transposed B only ([N, K] weights). Edge blocks use views that stop at the matrix edge (MPP masks the rest).
// NB = 2: SwiGLU (gate at B, up at B + N rows; D = silu(gate) * up). Exact contract of lk_f16t_gemm_nax: float
// accumulation, R = relaxed_precision (false = the lossless default), epilogue + bias / GELU / residual / clamp.
// SH (2026-12-10, iPhone 48 @ 1199): when M >= 32 the last row block is shifted back to end at row M (e.g. rows 16-47
// at M = 48), so every block takes the full-tile path (A in the op's cooperative tensor) instead of the edge path (A as
// a device view on every K step); a shifted block stores only the rows past the previous block.
// BK_ (2026-12-07, v0.0.3 T4 iPhone prefill 2s; Apple MPP guide 2.3.4 "BK == 128 is a good starting point"): K per
// matmul2d chunk, 64 | 128. RB (same day): row blocks per threadgroup (RB simdgroup groups of KS, each its own 32-row
// block of the SAME 32 output columns walking the same K chunks together, so the second block's weight reads hit the
// cache the first block just filled, instead of relying on two threadgroups running close together).
// OF (2026-12-07): float output, no epilogue (NB = 1): the split SwiGLU's gate|up GEMM over the 2N rows into a float
// scratch, then lk_f16o_swiglu_rows (v0.0.2's few-row SwiGLU shape: one GEMM, 2x the column blocks of the fused one).
template <short KS, short NB, bool R, bool SH = false, short BK_ = 64, short RB = 1, bool OF = false>
[[kernel, max_total_threads_per_threadgroup(32 * KS * RB)]] void lk_f16t_gemm_thin(
    const device half* A [[buffer(0)]], const device half* B [[buffer(1)]], const device half* bias [[buffer(2)]],
    device half* D [[buffer(3)]], const device half* Rs [[buffer(4)]], const constant LkF16tGemmParams* p [[buffer(5)]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  using ext_t = metal::dextents<int32_t, 2>;
  using str_t = metal::array<int32_t, 2>;
  using ten_t = metal::tensor<device half, ext_t, metal::tensor_inline>;
  constexpr int TS = 32, BK = BK_;
  const int M = p->M, N = p->N, K = p->K;
  const int tmg = (p->tiles_m + RB - 1) / RB;  // threadgroup rows (RB row blocks each)
  const short rb = short(sg / KS), kg = short(sg % KS);
  const int tm = (int(tid.x) % tmg) * RB + rb, tn = int(tid.x) / tmg;
  const bool active = tm < p->tiles_m;  // the last threadgroup row may hold fewer than RB blocks (still in barriers)
  const int m_base = min(tm, p->tiles_m - 1) * TS, n_off = tn * TS;
  const int m_off = SH && M >= TS ? min(m_base, M - TS) : m_base;
  const int rows = min(TS, M - m_off), cols = min(TS, N - n_off);
  const bool inside = rows == TS && cols == TS;
  const device half* Ab = A + size_t(m_off) * p->lda;
  const device half* Bb = B + size_t(n_off) * p->ldb;
  ten_t tA(const_cast<device half*>(Ab), ext_t(K, rows), str_t{1, p->lda});
  ten_t tB0(const_cast<device half*>(Bb), ext_t(K, cols), str_t{1, p->ldb});
  ten_t tB1(const_cast<device half*>(Bb + (NB > 1 ? size_t(N) * p->ldb : 0)), ext_t(K, cols), str_t{1, p->ldb});
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      TS, TS, BK, false, true, R, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
  using ach_t = decltype(tA.template slice<BK, TS>(0, 0));
  using bch_t = decltype(tB0.template slice<BK, TS>(0, 0));
  auto C0 = op.template get_destination_cooperative_tensor<ach_t, bch_t, float>();
  auto C1 = op.template get_destination_cooperative_tensor<ach_t, bch_t, float>();
  LKT_UNROLL
  for (ushort i = 0; i < C0.get_capacity(); i++) C0[i] = 0.0f, C1[i] = 0.0f;
  auto Ar = op.template get_left_input_cooperative_tensor<half, half, float>();
  const int k_iters = ((K + BK - 1) / BK + KS - 1) / KS;
  LKT_NO_UNROLL
  for (int it = 0; it < k_iters; it++) {
    if ((it & 3) == 0) threadgroup_barrier(mem_flags::mem_none);
    const int k = (it * KS + kg) * BK;
    if (k >= K || !active) continue;
    if (inside && k + BK <= K) {
      auto a = tA.template slice<BK, TS>(k, 0);
      Ar.load(a);
      auto b0 = tB0.template slice<BK, TS>(k, 0);
      op.run(Ar, b0, C0);
      if (NB > 1) {
        auto b1 = tB1.template slice<BK, TS>(k, 0);
        op.run(Ar, b1, C1);
      }
    } else {
      const int kk = min(BK, K - k);
      ten_t vA(const_cast<device half*>(Ab) + k, ext_t(kk, rows), str_t{1, p->lda});
      ten_t vB0(const_cast<device half*>(Bb) + k, ext_t(kk, cols), str_t{1, p->ldb});
      op.run(vA, vB0, C0);
      if (NB > 1) {
        ten_t vB1(const_cast<device half*>(Bb + size_t(N) * p->ldb) + k, ext_t(kk, cols), str_t{1, p->ldb});
        op.run(vA, vB1, C1);
      }
    }
  }
  if (KS > 1) {  // slices 1.. hand their partials to slice 0 (same layout in every simdgroup: element i of lane l)
    constexpr int CAP = TS * TS / 32;
    constexpr int PS = (KS > 1 ? KS - 1 : 1) * NB * CAP * 32;  // partials per row block
    threadgroup float part[RB * PS];
    threadgroup float* pp = part + rb * PS;
    if (kg > 0) {
      LKT_UNROLL
      for (ushort i = 0; i < C0.get_capacity(); i++) {
        pp[((kg - 1) * NB * CAP + i) * 32 + lane] = C0[i];
        if (NB > 1) pp[((kg - 1) * NB * CAP + CAP + i) * 32 + lane] = C1[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kg > 0) return;
    for (short g = 0; g < KS - 1; g++)
      LKT_UNROLL
      for (ushort i = 0; i < C0.get_capacity(); i++) {
        C0[i] += pp[(g * NB * CAP + i) * 32 + lane];
        if (NB > 1) C1[i] += pp[(g * NB * CAP + CAP + i) * 32 + lane];
      }
  }
  if (!active) return;
  LKT_UNROLL
  for (ushort i = 0; i < C0.get_capacity(); i++) {
    if (!C0.is_valid_element(i)) continue;
    const auto ix = C0.get_multidimensional_index(i);  // [0] = column, [1] = row
    if (ix[1] >= rows || ix[0] >= cols) continue;
    const int row = m_off + ix[1], col = n_off + ix[0];
    if (SH && row < m_base) continue;  // a shifted block: these rows belong to the previous block
    if (OF) {
      reinterpret_cast<device float*>(D)[size_t(row) * p->ldd + col] = C0[i];
    } else if (NB > 1) {
      D[size_t(row) * p->ldd + col] = half(lkt_silu_mul(C0[i], C1[i]));
    } else {
      float v = C0[i];
      if (p->has_bias) v = v + float(bias[col]);
      if (p->act == 1) v = lkt_gelu(v);
      if (p->has_res) v = v + float(Rs[size_t(row) * p->ldr + col]);
      if (p->has_clamp) v = clamp(v, -p->lim, p->lim);
      D[size_t(row) * p->ldd + col] = half(v);
    }
  }
}
#define LKT_GEMM_THIN(name, KS, NB, R)                                                                              \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_thin<KS, NB, R, false>(                                \
      const device half*, const device half*, const device half*, device half*, const device half*,                \
      const constant LkF16tGemmParams*, ushort, ushort, uint3);                                                    \
  template [[host_name(name "_sh")]] [[kernel]] void lk_f16t_gemm_thin<KS, NB, R, true>(                           \
      const device half*, const device half*, const device half*, device half*, const device half*,                \
      const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_THIN("lk_f16t_gemm_thin_ks4", 4, 1, false)
LKT_GEMM_THIN("lk_f16t_gemm_thin_ks2", 2, 1, false)
LKT_GEMM_THIN("lk_f16t_gemm_thin_ks1", 1, 1, false)
LKT_GEMM_THIN("lk_f16t_gemm_thin_sw_ks4", 4, 2, false)
LKT_GEMM_THIN("lk_f16t_gemm_thin_sw_ks2", 2, 2, false)
LKT_GEMM_THIN("lk_f16t_gemm_thin_sw_ks1", 1, 2, false)
// opt-in f16.tensor_thin_bk = 128 / f16.tensor_thin_rb = 2 (2026-12-07): "_bk128" / "_rb2" / "_bk128_rb2" suffixes
#define LKT_GEMM_THIN_X(name, KS, NB, BK, RB)                                                                       \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_thin<KS, NB, false, false, BK, RB>(                    \
      const device half*, const device half*, const device half*, device half*, const device half*,                \
      const constant LkF16tGemmParams*, ushort, ushort, uint3);                                                    \
  template [[host_name(name "_sh")]] [[kernel]] void lk_f16t_gemm_thin<KS, NB, false, true, BK, RB>(               \
      const device half*, const device half*, const device half*, device half*, const device half*,                \
      const constant LkF16tGemmParams*, ushort, ushort, uint3);
#define LKT_GEMM_THIN_XS(base, KS, NB)                                                                              \
  LKT_GEMM_THIN_X(base "_bk128", KS, NB, 128, 1)                                                                     \
  LKT_GEMM_THIN_X(base "_rb2", KS, NB, 64, 2)                                                                        \
  LKT_GEMM_THIN_X(base "_bk128_rb2", KS, NB, 128, 2)
#define LKT_GEMM_THIN_F32(name, KS)                                                                                 \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_thin<KS, 1, false, false, 64, 1, true>(                \
      const device half*, const device half*, const device half*, device half*, const device half*,                \
      const constant LkF16tGemmParams*, ushort, ushort, uint3);                                                    \
  template [[host_name(name "_sh")]] [[kernel]] void lk_f16t_gemm_thin<KS, 1, false, true, 64, 1, true>(           \
      const device half*, const device half*, const device half*, device half*, const device half*,                \
      const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_THIN_F32("lk_f16t_gemm_thin_ks1_f32", 1)
LKT_GEMM_THIN_F32("lk_f16t_gemm_thin_ks2_f32", 2)
LKT_GEMM_THIN_F32("lk_f16t_gemm_thin_ks4_f32", 4)
LKT_GEMM_THIN_XS("lk_f16t_gemm_thin_ks2", 2, 1)
LKT_GEMM_THIN_XS("lk_f16t_gemm_thin_ks1", 1, 1)
LKT_GEMM_THIN_XS("lk_f16t_gemm_thin_sw_ks2", 2, 2)
LKT_GEMM_THIN_XS("lk_f16t_gemm_thin_sw_ks1", 1, 2)
// ---- MPP-op GEMM for mid-row prefill chunks (2026-12-10, S10 iPhone L1: o / qkv 129-512 rows 3-12 % behind MLX) -------
// Own code after llama.cpp's tensor mul_mm (kernels/mul_mm_tensor.metal: ONE matmul2d(128, 64) per threadgroup run by
// execution_simdgroups<4>, the float accumulator a cooperative tensor live across the K loop) and its PR 33917 (f16
// weights handed to the op as device tensor views, no threadgroup staging; Apple MPP guide 2.3: "threadgroup memory
// staging isn't necessary", overlap from occupancy). Generalizes lk_f16t_gemm_thin (= OM 32, ON 32, ES 1, A loaded into
// the left cooperative tensor): here A and B are both device views of OM x BK / BK x ON chunks, one op of OM x ON per
// threadgroup run by ES simdgroups. Grid 1D: row tiles fastest (the threadgroups sharing a weight block run together).
// Transposed B only. NB = 2: SwiGLU (gate at B, up at B + N rows). Lossless default (relaxed = false); epilogue as thin.
template <short OM, short ON, short BK, short ES, short NB>
[[kernel, max_total_threads_per_threadgroup(32 * ES)]] void lk_f16t_gemm_mpp(
    const device half* A [[buffer(0)]], const device half* B [[buffer(1)]], const device half* bias [[buffer(2)]],
    device half* D [[buffer(3)]], const device half* Rs [[buffer(4)]], const constant LkF16tGemmParams* p [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  using ext_t = metal::dextents<int32_t, 2>;
  using str_t = metal::array<int32_t, 2>;
  using ten_t = metal::tensor<device half, ext_t, metal::tensor_inline>;
  const int M = p->M, N = p->N, K = p->K;
  const int tm = int(tid.x) % p->tiles_m, tn = int(tid.x) / p->tiles_m;
  const int m_off = tm * OM, n_off = tn * ON;
  const int rows = min(int(OM), M - m_off), cols = min(int(ON), N - n_off);
  const bool inside = rows == OM && cols == ON;
  const device half* Ab = A + size_t(m_off) * p->lda;
  const device half* Bb = B + size_t(n_off) * p->ldb;
  ten_t tA(const_cast<device half*>(Ab), ext_t(K, rows), str_t{1, p->lda});
  ten_t tB0(const_cast<device half*>(Bb), ext_t(K, cols), str_t{1, p->ldb});
  ten_t tB1(const_cast<device half*>(Bb + (NB > 1 ? size_t(N) * p->ldb : 0)), ext_t(K, cols), str_t{1, p->ldb});
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      OM, ON, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroups<ES>> op;
  using ach_t = decltype(tA.template slice<BK, OM>(0, 0));
  using bch_t = decltype(tB0.template slice<BK, ON>(0, 0));
  auto C0 = op.template get_destination_cooperative_tensor<ach_t, bch_t, float>();
  auto C1 = op.template get_destination_cooperative_tensor<ach_t, bch_t, float>();
  LKT_UNROLL
  for (ushort i = 0; i < C0.get_capacity(); i++) C0[i] = 0.0f, C1[i] = 0.0f;
  const int kfull = inside ? K / BK * BK : 0;
  LKT_NO_UNROLL
  for (int k = 0; k < kfull; k += BK) {
    auto a = tA.template slice<BK, OM>(k, 0);
    auto b0 = tB0.template slice<BK, ON>(k, 0);
    op.run(a, b0, C0);
    if (NB > 1) {
      auto b1 = tB1.template slice<BK, ON>(k, 0);
      op.run(a, b1, C1);
    }
  }
  LKT_NO_UNROLL
  for (int k = kfull; k < K; k += BK) {  // edge tiles (whole K) and the K tail: views that stop at the matrix edge
    const int kk = min(int(BK), K - k);
    ten_t vA(const_cast<device half*>(Ab) + k, ext_t(kk, rows), str_t{1, p->lda});
    ten_t vB0(const_cast<device half*>(Bb) + k, ext_t(kk, cols), str_t{1, p->ldb});
    op.run(vA, vB0, C0);
    if (NB > 1) {
      ten_t vB1(const_cast<device half*>(Bb + size_t(N) * p->ldb) + k, ext_t(kk, cols), str_t{1, p->ldb});
      op.run(vA, vB1, C1);
    }
  }
  LKT_UNROLL
  for (ushort i = 0; i < C0.get_capacity(); i++) {
    if (!C0.is_valid_element(i)) continue;
    const auto ix = C0.get_multidimensional_index(i);  // [0] = column, [1] = row
    if (ix[1] >= rows || ix[0] >= cols) continue;
    const int row = m_off + ix[1], col = n_off + ix[0];
    if (NB > 1) {
      D[size_t(row) * p->ldd + col] = half(lkt_silu_mul(C0[i], C1[i]));
    } else {
      float v = C0[i];
      if (p->has_bias) v = v + float(bias[col]);
      if (p->act == 1) v = lkt_gelu(v);
      if (p->has_res) v = v + float(Rs[size_t(row) * p->ldr + col]);
      if (p->has_clamp) v = clamp(v, -p->lim, p->lim);
      D[size_t(row) * p->ldd + col] = half(v);
    }
  }
}
#define LKT_GEMM_MPP(OM, ON, BK, ES)                                                                                \
  template [[host_name("lk_f16t_gemm_mpp_" #OM "x" #ON "_k" #BK "_s" #ES)]] [[kernel]] void                          \
  lk_f16t_gemm_mpp<OM, ON, BK, ES, 1>(const device half*, const device half*, const device half*, device half*,      \
                                      const device half*, const constant LkF16tGemmParams*, uint3);                  \
  template [[host_name("lk_f16t_gemm_mpp_sw_" #OM "x" #ON "_k" #BK "_s" #ES)]] [[kernel]] void                       \
  lk_f16t_gemm_mpp<OM, ON, BK, ES, 2>(const device half*, const device half*, const device half*, device half*,      \
                                      const device half*, const constant LkF16tGemmParams*, uint3);
LKT_GEMM_MPP(32, 32, 64, 1)
LKT_GEMM_MPP(64, 32, 64, 1)
LKT_GEMM_MPP(32, 64, 64, 1)
LKT_GEMM_MPP(64, 64, 64, 4)
LKT_GEMM_MPP(64, 64, 64, 2)
LKT_GEMM_MPP(128, 64, 64, 4)
LKT_GEMM_MPP(64, 128, 64, 4)
LKT_GEMM_MPP(128, 128, 64, 4)
LKT_GEMM_MPP(64, 64, 128, 4)
LKT_GEMM_MPP(128, 64, 128, 4)
LKT_GEMM_MPP(128, 64, 32, 4)

LKT_GEMM_NAX("lk_f16t_gemm_nax_128x128", 128, 128, 4, 4, 512, false, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_64x128", 64, 128, 2, 4, 512, false, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_64x64", 64, 64, 2, 2, 512, false, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_128x128_nt", 128, 128, 4, 4, 512, true, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_64x128_nt", 64, 128, 2, 4, 512, true, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_64x64_nt", 64, 64, 2, 2, 512, true, false)
#define LKT_GEMM_NAX_TRB(name, BM, BN, WM, WN)                                                                     \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_nax<BM, BN, WM, WN, 512, false, false, false, 1, 2, false, false, true>( \
      const device half*, const device half*, const device half*, device half*, const device half*,                \
      const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_NAX_TRB("lk_f16t_gemm_nax_128x128_trb", 128, 128, 4, 4)
LKT_GEMM_NAX_TRB("lk_f16t_gemm_nax_64x128_trb", 64, 128, 2, 4)
LKT_GEMM_NAX_TRB("lk_f16t_gemm_nax_64x64_trb", 64, 64, 2, 2)
#define LKT_GEMM_NAX_VB(name, BM, BN, WM, WN)                                                                      \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_nax<BM, BN, WM, WN, 512, true, false, false, 1, 2, false, true>( \
      const device half*, const device half*, const device half*, device half*, const device half*,                \
      const constant LkF16tGemmParams*, ushort, ushort, uint3);
#define LKT_GEMM_NAX_V4(name, BM, BN, WM, WN, TB)                                                                  \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_nax<BM, BN, WM, WN, 512, TB, false, false, 1, 2, false, false, false, true>( \
      const device half*, const device half*, const device half*, device half*, const device half*,                \
      const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_NAX_V4("lk_f16t_gemm_nax_128x128_v4_nt", 128, 128, 4, 4, true)  // f16.tensor_v4 (2026-12-11)
LKT_GEMM_NAX_V4("lk_f16t_gemm_nax_64x128_v4_nt", 64, 128, 2, 4, true)
LKT_GEMM_NAX_V4("lk_f16t_gemm_nax_64x64_v4_nt", 64, 64, 2, 2, true)
// f16.tensor_v4_k64 (2026-12-11, iPhone LM qkv GEMM 150-500 rows at 0.90-0.96x MLX): the v4 tiles with 64-deep K steps
// (KK = 4: twice the fragment loads in flight per step; MLX's thin path pairs its K split with 64-deep steps)
#define LKT_GEMM_NAX_V4K64(name, BM, BN, WM, WN)                                                                    \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_nax<BM, BN, WM, WN, 512, true, false, false, 1, 4, false, false, false, true>( \
      const device half*, const device half*, const device half*, device half*, const device half*,                \
      const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_NAX_V4K64("lk_f16t_gemm_nax_128x128_v4k64_nt", 128, 128, 4, 4)
LKT_GEMM_NAX_V4K64("lk_f16t_gemm_nax_64x128_v4k64_nt", 64, 128, 2, 4)
LKT_GEMM_NAX_V4K64("lk_f16t_gemm_nax_64x64_v4k64_nt", 64, 64, 2, 2)
LKT_GEMM_NAX_VB("lk_f16t_gemm_nax_128x128_vb_nt", 128, 128, 4, 4)  // f16.tensor_vb (2026-12-10)
LKT_GEMM_NAX_VB("lk_f16t_gemm_nax_64x128_vb_nt", 64, 128, 2, 4)
LKT_GEMM_NAX_VB("lk_f16t_gemm_nax_64x64_vb_nt", 64, 64, 2, 2)
// BK 256 twins (2026-12-10, S10 iPhone L1: MLX's regular NAX GEMM runs BK 256 on 's' / 'c' devices,
// mlx/backend/metal/matmul.cpp steel_matmul_regular_axpby_nax; ours BK 512): f16.tensor_bk = 256
LKT_GEMM_NAX("lk_f16t_gemm_nax_128x128_bk256", 128, 128, 4, 4, 256, false, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_64x128_bk256", 64, 128, 2, 4, 256, false, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_64x64_bk256", 64, 64, 2, 2, 256, false, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_128x128_bk256_nt", 128, 128, 4, 4, 256, true, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_64x128_bk256_nt", 64, 128, 2, 4, 256, true, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_64x64_bk256_nt", 64, 64, 2, 2, 256, true, false)
LKT_GEMM_NAX("lk_f16t_gemm_naxr_128x128", 128, 128, 4, 4, 512, false, true)  // relaxed_precision: measurement only
// 2026-12-01 (L8.22, research: MLX's NAX GEMM passes relaxed_precision = true, nax.h:401-408): transposed-B twins
LKT_GEMM_NAX("lk_f16t_gemm_naxr_128x128_nt", 128, 128, 4, 4, 512, true, true)
LKT_GEMM_NAX("lk_f16t_gemm_naxr_64x128_nt", 64, 128, 2, 4, 512, true, true)
LKT_GEMM_NAX("lk_f16t_gemm_naxr_64x64_nt", 64, 64, 2, 2, 512, true, true)
// full tiles, K % 512 == 0, no epilogue (f16.tensor_fast, 2026-12-01)
#define LKT_GEMM_NAXF(name, BM, BN, WM, WN, BK, TB)                                                                \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_nax<BM, BN, WM, WN, BK, TB, false, true>(              \
      const device half*, const device half*, const device half*, device half*, const device half*,                \
      const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_NAXF("lk_f16t_gemm_naxf_128x128_nt", 128, 128, 4, 4, 512, true)
LKT_GEMM_NAXF("lk_f16t_gemm_naxf_64x128_nt", 64, 128, 2, 4, 512, true)
LKT_GEMM_NAXF("lk_f16t_gemm_naxf_64x64_nt", 64, 64, 2, 2, 512, true)

// f16.tensor_fastm (2026-12-11, S10 iPhone: tensor_fast's compile-time specialization was x0.957-0.98 on full-tile qkv
// 384 / 512 rows, and 128x128 -8 %; the LM losers have uneven rows): MLX's unaligned-M variant (gemm_nax.h align_M =
// false): N % BN == 0, K % BK == 0, transposed B, no epilogue (host-checked); threadgroups of full row tiles run the
// nested K loop, the edge row tile the guarded loop; half4 stores with a row check.
// EPI bits (compile time, 2026-12-11, MLX's per-epilogue function constants in steel_gemm_fused_nax.h): 1 bias, 2
// residual, 4 GELU (after bias), 8 clamp (+-p->lim, last). TB false = [K, N] weights (the encoder's, ldb = N).
template <int BM, int BN, int WM, int WN, int BK, bool TB = true, int EPI = 0, bool VB = false>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void lk_f16t_gemm_naxm(
    const device half* A [[buffer(0)]], const device half* B [[buffer(1)]], const device half* bias [[buffer(2)]],
    device half* D [[buffer(3)]], const device half* R [[buffer(4)]], const constant LkF16tGemmParams* p [[buffer(5)]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short SM = BM / WM, SN = BN / WN, TM = SM / 16, TN = SN / 16;
  const int2 t = lkt_tile(tid, p->swizzle_log);
  if (p->tiles_n <= t.x || p->tiles_m <= t.y) return;
  const int row0n = t.y * BM + SM * (sg / WN), col0 = t.x * BN + SN * (sg % WN);
  const bool full = (t.y + 1) * BM <= p->M;
  // f16.tensor_fastm_shift (2026-12-11; the thin GEMM's f16.tensor_thin_shift, CUTLASS-style "no per-step predicates"):
  // in the edge row tile every simdgroup reads rows [min(row0, M - SM), + SM) -- always in bounds -- runs the unguarded
  // nested loop, and stores only its own rows (skip = rows it shares with the simdgroup above / past M)
  const bool shift = !full && p->shift_m != 0;
  const int row0 = shift ? min(row0n, p->M - SM) : row0n, skip = row0n - row0;
  const short sm = shift ? short(clamp(p->M - row0n, -1, int(SM))) + short(skip) : short(clamp(p->M - row0, -1, int(SM))),
              sn = short(SN);
  const short2 sc = lkt_coord(lane);
  const device half* Ab = A + size_t(row0) * p->lda;
  const device half* Bb = B + (TB ? size_t(col0) * p->ldb : size_t(col0));
  lkt_ffrag C[1][TM][TN];
  LKT_UNROLL
  for (short mm = 0; mm < TM; mm++) {
    LKT_UNROLL
    for (short nn = 0; nn < TN; nn++) C[0][mm][nn] = 0.0f;
  }
  // 2026-12-11 (MLX gemm_nax.h `has_output`): in the shifted edge tile a simdgroup with no rows of its own (row0n >= M)
  // keeps only the barriers -- no loads, no MMAs (it used to recompute rows [M - SM, M) and store nothing)
  const bool idle = shift && row0n >= int(p->M);
  if (full || shift) {  // a full row tile (or the shifted edge tile): every simdgroup reads SM valid rows
    const device half* Ak = Ab;
    const device half* Bk = Bb;
    const int b_step = TB ? LKT_SK : LKT_SK * p->ldb;
    LKT_NO_UNROLL
    for (int kb = 0; kb < p->K / BK; kb++) {
      threadgroup_barrier(mem_flags::mem_none);
      if (idle) continue;
      LKT_NO_UNROLL
      for (int s = 0; s < BK / LKT_SK; s++) {
        // VB (f16.tensor_fastm_vb, 2026-12-11): MLX gemm_nax.h's per-step `volatile int compiler_barrier` (keeps the
        // next step's loads out of this one: fewer live registers, more resident simdgroups on the 16-simdgroup tile)
        if (VB) {
          volatile int compiler_barrier;
          lkt_fstep<TM, TN, 1, TB, false, false>(C, Ak, Bk, p->lda, p->ldb, 0, sc, sm, sn, LKT_SK);
          (void)compiler_barrier;
        } else {
          lkt_fstep<TM, TN, 1, TB, false, false>(C, Ak, Bk, p->lda, p->ldb, 0, sc, sm, sn, LKT_SK);
        }
        Ak += LKT_SK;
        Bk += b_step;
      }
    }
  } else {  // the edge row tile (same barrier count: K / BK)
    lkt_fkloop<TM, TN, 1, BK, TB, false, false>(C, Ab, Bb, p->lda, p->ldb, 0, p->K, sc, sm, sn);
  }
  if (sm <= 0) return;
  LKT_UNROLL
  for (short mm = 0; mm < TM; mm++) {
    LKT_UNROLL
    for (short h = 0; h < 2; h++) {
      const short r = mm * 16 + sc.y + h * 8;
      if (r >= sm || r < skip) continue;
      const int row = row0 + r;
      LKT_UNROLL
      for (short nn = 0; nn < TN; nn++) {
        const int col = col0 + nn * 16 + sc.x;
        const lkt_ffrag f = C[0][mm][nn];
        if (EPI == 0) {
          *reinterpret_cast<device half4*>(D + size_t(row) * p->ldd + col) =
              h ? half4(f[4], f[5], f[6], f[7]) : half4(f[0], f[1], f[2], f[3]);
        } else {
          float4 v = h ? float4(f[4], f[5], f[6], f[7]) : float4(f[0], f[1], f[2], f[3]);
          if (EPI & 1) v += float4(*reinterpret_cast<const device half4*>(bias + col));
          if (EPI & 4) v = float4(lkt_gelu(v.x), lkt_gelu(v.y), lkt_gelu(v.z), lkt_gelu(v.w));
          if (EPI & 2) v += float4(*reinterpret_cast<const device half4*>(R + size_t(row) * p->ldr + col));
          if (EPI & 8) v = clamp(v, -p->lim, p->lim);
          *reinterpret_cast<device half4*>(D + size_t(row) * p->ldd + col) = half4(v);
        }
      }
    }
  }
}
#define LKT_GEMM_NAXM_E(name, BM, BN, WM, WN, TB, EPI)                                                             \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_naxm<BM, BN, WM, WN, 512, TB, EPI>(                   \
      const device half*, const device half*, const device half*, device half*, const device half*,                \
      const constant LkF16tGemmParams*, ushort, ushort, uint3);
#define LKT_GEMM_NAXM(name, BM, BN, WM, WN) LKT_GEMM_NAXM_E(name, BM, BN, WM, WN, true, 0)
LKT_GEMM_NAXM("lk_f16t_gemm_naxm_128x128_nt", 128, 128, 4, 4)
LKT_GEMM_NAXM("lk_f16t_gemm_naxm_64x128_nt", 64, 128, 2, 4)
LKT_GEMM_NAXM("lk_f16t_gemm_naxm_64x64_nt", 64, 64, 2, 2)
// f16.tensor_fastm_epi: the epilogue / [K, N] twins, name _<nt|nn>_e<EPI> (EPI 0 1 2 3 5 9 11)
#define LKT_GEMM_NAXM_TILE(T, BM, BN, WM, WN)                                                                     \
  LKT_GEMM_NAXM_E("lk_f16t_gemm_naxm_" T "_nt_e1", BM, BN, WM, WN, true, 1)                                       \
  LKT_GEMM_NAXM_E("lk_f16t_gemm_naxm_" T "_nt_e2", BM, BN, WM, WN, true, 2)                                       \
  LKT_GEMM_NAXM_E("lk_f16t_gemm_naxm_" T "_nt_e3", BM, BN, WM, WN, true, 3)                                       \
  LKT_GEMM_NAXM_E("lk_f16t_gemm_naxm_" T "_nt_e5", BM, BN, WM, WN, true, 5)                                       \
  LKT_GEMM_NAXM_E("lk_f16t_gemm_naxm_" T "_nn_e0", BM, BN, WM, WN, false, 0)                                      \
  LKT_GEMM_NAXM_E("lk_f16t_gemm_naxm_" T "_nn_e1", BM, BN, WM, WN, false, 1)                                      \
  LKT_GEMM_NAXM_E("lk_f16t_gemm_naxm_" T "_nn_e2", BM, BN, WM, WN, false, 2)                                      \
  LKT_GEMM_NAXM_E("lk_f16t_gemm_naxm_" T "_nn_e3", BM, BN, WM, WN, false, 3)                                      \
  LKT_GEMM_NAXM_E("lk_f16t_gemm_naxm_" T "_nn_e5", BM, BN, WM, WN, false, 5)                                      \
  LKT_GEMM_NAXM_E("lk_f16t_gemm_naxm_" T "_nn_e9", BM, BN, WM, WN, false, 9)                                      \
  LKT_GEMM_NAXM_E("lk_f16t_gemm_naxm_" T "_nn_e11", BM, BN, WM, WN, false, 11)
LKT_GEMM_NAXM_TILE("128x128", 128, 128, 4, 4)
LKT_GEMM_NAXM_TILE("64x128", 64, 128, 2, 4)
LKT_GEMM_NAXM_TILE("64x64", 64, 64, 2, 2)
#define LKT_GEMM_NAXM_VB(name, BM, BN, WM, WN)                                                                     \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_naxm<BM, BN, WM, WN, 512, true, 0, true>(            \
      const device half*, const device half*, const device half*, device half*, const device half*,                \
      const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_NAXM_VB("lk_f16t_gemm_naxm_128x128_nt_vb", 128, 128, 4, 4)
LKT_GEMM_NAXM_VB("lk_f16t_gemm_naxm_64x128_nt_vb", 64, 128, 2, 4)
LKT_GEMM_NAXM_VB("lk_f16t_gemm_naxm_64x64_nt_vb", 64, 64, 2, 2)
// 96 columns (3 simdgroups x 32): N = 480 (audio_cnn's conv GEMMs) without the 512-column round-up of 64 / 128 tiles
// Split-K (I4.57, MLX's steel_gemm_splitk_nax for K >= 3 max(M, N): Qwen's down projection): threadgroup z takes K
// columns [z * p->K, (z + 1) * p->K) of A [M, Ktot] (lda) and B [N, Ktot] (ldb, transposed) and writes its float partial
// to P[z][M][N] (row stride ldd); lk_f16o_sk_reduce sums the planes (+ residual) into half.
// TB = false (2026-12-10, S10 iPhone encoder fc2: [K, N] weights, MLX split-K NAX at K >= 3 max(M, N)): B rows are K
// G1D (2026-12-11, iPhone LM down 148-478 rows 1.10-1.15x vs MLX; MLX matmul.cpp steel_gemm_splitk_axpby_nax: "1D grid with
// K-partition-major layout ... to prevent driver/HW from using its own heuristic to exploit 2D locality"): tid.x =
// partition * (swizzled tiles) + tile; partials stored as float4 (a fragment row's 4 columns are contiguous)
template <int BM, int BN, int WM, int WN, int BK, bool TB = true, bool G1D = false, bool VB = false, bool SPEC = false>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void lk_f16t_gemm_sk_nax_nt(
    const device half* A [[buffer(0)]], const device half* B [[buffer(1)]], device float* P [[buffer(2)]],
    const constant LkF16tGemmParams* p [[buffer(3)]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], uint3 tid0 [[threadgroup_position_in_grid]]) {
  constexpr short SM = BM / WM, SN = BN / WN, TM = SM / 16, TN = SN / 16;
  uint3 tid = tid0;
  if (G1D) {
    const int tnS = p->tiles_n << p->swizzle_log;
    const int tmS = (p->tiles_m + (1 << p->swizzle_log) - 1) >> p->swizzle_log;
    const int per = tnS * tmS, xy = int(tid0.x) % per;
    tid = uint3(uint(xy % tnS), uint(xy / tnS), uint(int(tid0.x) / per));
  }
  const int2 t = lkt_tile(tid, p->swizzle_log);
  if (p->tiles_n <= t.x || p->tiles_m <= t.y) return;
  const int row0n = t.y * BM + SM * (sg / WN), col0 = t.x * BN + SN * (sg % WN);
  const short smn = short(clamp(p->M - row0n, -1, int(SM))), sn = short(clamp(p->N - col0, -1, int(SN)));
  // f16.tensor_sk_shift (2026-12-11, as lk_f16t_gemm_naxm's f16.tensor_fastm_shift): partial-row simdgroups read rows
  // [M - SM, M) (in bounds), run the unguarded loop and store only their own rows (r >= skip)
  const bool shift = p->shift_m != 0 && smn < SM && sn == SN && p->M >= SM;
  const int row0 = shift ? min(row0n, p->M - SM) : row0n, skip = row0n - row0;
  const short sm = shift ? short(SM) : smn, smst = shift ? short(smn + skip) : smn;
  const short2 sc = lkt_coord(lane);
  const size_t k0 = size_t(tid.z) * size_t(p->K);
  const device half* Ab = A + size_t(row0) * p->lda + k0;
  const device half* Bb = B + (TB ? size_t(col0) * p->ldb + k0 : size_t(col0) + k0 * size_t(p->ldb));
  lkt_ffrag C[1][TM][TN];
  LKT_UNROLL
  for (short mm = 0; mm < TM; mm++) {
    LKT_UNROLL
    for (short nn = 0; nn < TN; nn++) C[0][mm][nn] = 0.0f;
  }
  if (SPEC && sm == SM && sn == SN) {
    // SPEC (f16.tensor_sk_spec, 2026-12-11; the specialized GEMM's nested loop, which won 5-9 % on the plain GEMMs):
    // the host guarantees each partition's K % BK == 0 -> one barrier per BK, no per-step modulo / tail
    const device half* Ak = Ab;
    const device half* Bk = Bb;
    const int b_step = TB ? LKT_SK : LKT_SK * p->ldb;
    const bool idle = smn <= 0;  // no rows of its own (shifted edge): barriers only (MLX gemm_nax.h `has_output`)
    LKT_NO_UNROLL
    for (int kb = 0; kb < p->K / BK; kb++) {
      threadgroup_barrier(mem_flags::mem_none);
      if (idle) continue;
      LKT_NO_UNROLL
      for (int s = 0; s < BK / LKT_SK; s++) {
        lkt_fstep<TM, TN, 1, TB, false, false>(C, Ak, Bk, p->lda, p->ldb, 0, sc, sm, sn, LKT_SK);
        Ak += LKT_SK;
        Bk += b_step;
      }
    }
  } else if (sm == SM && sn == SN)  // VB: MLX's per-step volatile compiler barrier (f16.tensor_sk_vb, 2026-12-11)
    lkt_fkloop<TM, TN, 1, BK, TB, true, false, 2, false, VB>(C, Ab, Bb, p->lda, p->ldb, 0, p->K, sc, sm, sn);
  else
    lkt_fkloop<TM, TN, 1, BK, TB, false, false>(C, Ab, Bb, p->lda, p->ldb, 0, p->K, sc, sm, sn);
  if (smst <= skip || sn <= 0) return;
  device float* Pz = P + size_t(tid.z) * size_t(p->M) * size_t(p->N);
  if (G1D && smst == SM && skip == 0 && sn == SN && (p->ldd & 3) == 0) {
    LKT_UNROLL
    for (short mm = 0; mm < TM; mm++) {
      LKT_UNROLL
      for (short nn = 0; nn < TN; nn++) {
        LKT_UNROLL
        for (short h = 0; h < 2; h++) {
          const short r = mm * 16 + sc.y + h * 8, c = nn * 16 + sc.x;
          *reinterpret_cast<device float4*>(Pz + size_t(row0 + r) * p->ldd + col0 + c) =
              float4(C[0][mm][nn][h * 4], C[0][mm][nn][h * 4 + 1], C[0][mm][nn][h * 4 + 2], C[0][mm][nn][h * 4 + 3]);
        }
      }
    }
    return;
  }
  LKT_UNROLL
  for (short mm = 0; mm < TM; mm++) {
    LKT_UNROLL
    for (short nn = 0; nn < TN; nn++) {
      LKT_UNROLL
      for (short i = 0; i < 8; i++) {
        const short r = mm * 16 + sc.y + (i >> 2) * 8, c = nn * 16 + sc.x + (i & 3);
        if (r >= smst || r < skip || c >= sn) continue;
        Pz[size_t(row0 + r) * p->ldd + col0 + c] = C[0][mm][nn][i];
      }
    }
  }
}
#define LKT_GEMM_SK_NAX(name, BM, BN, WM, WN, BK)                                                                   \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_sk_nax_nt<BM, BN, WM, WN, BK>(                         \
      const device half*, const device half*, device float*, const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_SK_NAX("lk_f16t_gemm_sk_nax_128x128_nt", 128, 128, 4, 4, 512)
LKT_GEMM_SK_NAX("lk_f16t_gemm_sk_nax_64x128_nt", 64, 128, 2, 4, 512)
LKT_GEMM_SK_NAX("lk_f16t_gemm_sk_nax_64x64_nt", 64, 64, 2, 2, 512)
#define LKT_GEMM_SK_NAX_G1D(name, BM, BN, WM, WN, BK)                                                               \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_sk_nax_nt<BM, BN, WM, WN, BK, true, true>(             \
      const device half*, const device half*, device float*, const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_SK_NAX_G1D("lk_f16t_gemm_sk_nax_128x128_g1d_nt", 128, 128, 4, 4, 512)
#define LKT_GEMM_SK_NAX_G1D_VB(name, BM, BN, WM, WN, BK)                                                            \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_sk_nax_nt<BM, BN, WM, WN, BK, true, true, true>(       \
      const device half*, const device half*, device float*, const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_SK_NAX_G1D_VB("lk_f16t_gemm_sk_nax_128x128_g1d_vb_nt", 128, 128, 4, 4, 512)
LKT_GEMM_SK_NAX_G1D_VB("lk_f16t_gemm_sk_nax_64x128_g1d_vb_nt", 64, 128, 2, 4, 512)
LKT_GEMM_SK_NAX_G1D_VB("lk_f16t_gemm_sk_nax_64x64_g1d_vb_nt", 64, 64, 2, 2, 512)
#define LKT_GEMM_SK_NAX_G1D_S(name, BM, BN, WM, WN, BK)                                                             \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_sk_nax_nt<BM, BN, WM, WN, BK, true, true, false, true>( \
      const device half*, const device half*, device float*, const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_SK_NAX_G1D_S("lk_f16t_gemm_sk_nax_128x128_g1d_s_nt", 128, 128, 4, 4, 512)
LKT_GEMM_SK_NAX_G1D_S("lk_f16t_gemm_sk_nax_64x128_g1d_s_nt", 64, 128, 2, 4, 512)
LKT_GEMM_SK_NAX_G1D_S("lk_f16t_gemm_sk_nax_64x64_g1d_s_nt", 64, 64, 2, 2, 512)
LKT_GEMM_SK_NAX_G1D("lk_f16t_gemm_sk_nax_64x128_g1d_nt", 64, 128, 2, 4, 512)
LKT_GEMM_SK_NAX_G1D("lk_f16t_gemm_sk_nax_64x64_g1d_nt", 64, 64, 2, 2, 512)
LKT_GEMM_SK_NAX_G1D("lk_f16t_gemm_sk_nax_128x128_bk256_g1d_nt", 128, 128, 4, 4, 256)
LKT_GEMM_SK_NAX_G1D("lk_f16t_gemm_sk_nax_64x128_bk256_g1d_nt", 64, 128, 2, 4, 256)
LKT_GEMM_SK_NAX_G1D("lk_f16t_gemm_sk_nax_64x64_bk256_g1d_nt", 64, 64, 2, 2, 256)
// BK 256 twins (2026-12-11, iPhone LM down K 3072: MLX's split-K NAX runs 64x64 tiles, bk 256 for K <= 4096,
// matmul.cpp steel_gemm_splitk_axpby_nax): f16.tensor_splitk_bk = 256
LKT_GEMM_SK_NAX("lk_f16t_gemm_sk_nax_128x128_bk256_nt", 128, 128, 4, 4, 256)
LKT_GEMM_SK_NAX("lk_f16t_gemm_sk_nax_64x128_bk256_nt", 64, 128, 2, 4, 256)
LKT_GEMM_SK_NAX("lk_f16t_gemm_sk_nax_64x64_bk256_nt", 64, 64, 2, 2, 256)
#define LKT_GEMM_SK_NAX_NN(name, BM, BN, WM, WN, BK)                                                                \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_sk_nax_nt<BM, BN, WM, WN, BK, false>(                  \
      const device half*, const device half*, device float*, const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_SK_NAX_NN("lk_f16t_gemm_sk_nax_128x128", 128, 128, 4, 4, 512)
LKT_GEMM_SK_NAX_NN("lk_f16t_gemm_sk_nax_64x128", 64, 128, 2, 4, 512)
LKT_GEMM_SK_NAX_NN("lk_f16t_gemm_sk_nax_64x64", 64, 64, 2, 2, 512)

LKT_GEMM_NAX("lk_f16t_gemm_nax_64x96", 64, 96, 2, 3, 512, false, false)
LKT_GEMM_NAX("lk_f16t_gemm_nax_64x96_nt", 64, 96, 2, 3, 512, true, false)

template <int BM, int BN, int WM, int WN, int BK, bool TB, short KS = 1, short KK = 2, bool DB = false>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32 * KS)]] void lk_f16t_gemm_swiglu_nax(
    const device half* A [[buffer(0)]], const device half* B [[buffer(1)]], device half* D [[buffer(2)]],
    const constant LkF16tGemmParams* p [[buffer(3)]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short SM = BM / WM, SN = BN / WN, TM = SM / 16, TN = SN / 16;
  const int2 t = lkt_tile(tid, p->swizzle_log);
  if (p->tiles_n <= t.x || p->tiles_m <= t.y) return;
  const ushort slice = KS > 1 ? sg / (WM * WN) : 0, ts = KS > 1 ? sg % (WM * WN) : sg;
  const int row0 = t.y * BM + SM * (ts / WN), col0 = t.x * BN + SN * (ts % WN);
  const short sm = short(clamp(p->M - row0, -1, int(SM))), sn = short(clamp(p->N - col0, -1, int(SN)));
  const short2 sc = lkt_coord(lane);
  const int kc = p->K / KS, k0 = int(slice) * kc;
  const device half* Ab = A + size_t(row0) * p->lda + k0;
  const device half* Bb = B + (TB ? size_t(col0) * p->ldb + k0 : size_t(col0) + size_t(k0) * p->ldb);
  const int boff = TB ? p->N * p->ldb : p->N;
  lkt_ffrag C[2][TM][TN];
  LKT_UNROLL
  for (short nb = 0; nb < 2; nb++) {
    LKT_UNROLL
    for (short mm = 0; mm < TM; mm++) {
      LKT_UNROLL
      for (short nn = 0; nn < TN; nn++) C[nb][mm][nn] = 0.0f;
    }
  }
  if (sm == SM && sn == SN)
    lkt_fkloop<TM, TN, 2, BK, TB, true, false, KK, DB>(C, Ab, Bb, p->lda, p->ldb, boff, kc, sc, sm, sn);
  else
    lkt_fkloop<TM, TN, 2, BK, TB, false, false, KK>(C, Ab, Bb, p->lda, p->ldb, boff, kc, sc, sm, sn);
  if (KS > 1) {
    threadgroup float red[(KS > 1 ? KS - 1 : 1) * 2 * TM * TN * 8 * 32];
    if (!lkt_kslice_reduce<2, TM, TN, KS>(C, red, slice, lane)) return;
  }
  if (sm <= 0 || sn <= 0) return;
  LKT_UNROLL
  for (short mm = 0; mm < TM; mm++) {
    LKT_UNROLL
    for (short nn = 0; nn < TN; nn++) {
      LKT_UNROLL
      for (short i = 0; i < 8; i++) {
        const short r = mm * 16 + sc.y + (i >> 2) * 8, c = nn * 16 + sc.x + (i & 3);
        if (r >= sm || c >= sn) continue;
        D[size_t(row0 + r) * p->ldd + col0 + c] = half(lkt_silu_mul(C[0][mm][nn][i], C[1][mm][nn][i]));
      }
    }
  }
}

#define LKT_GEMM_SWIGLU_NAX(name, BM, BN, WM, WN, BK, TB)                                                          \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_swiglu_nax<BM, BN, WM, WN, BK, TB>(                    \
      const device half*, const device half*, device half*, const constant LkF16tGemmParams*, ushort, ushort, uint3);

LKT_GEMM_SWIGLU_NAX("lk_f16t_gemm_swiglu_nax_32x32", 32, 32, 1, 1, 512, false)
LKT_GEMM_SWIGLU_NAX("lk_f16t_gemm_swiglu_nax_32x32_nt", 32, 32, 1, 1, 512, true)
LKT_GEMM_SWIGLU_NAX("lk_f16t_gemm_swiglu_nax_32x64", 32, 64, 1, 1, 512, false)
LKT_GEMM_SWIGLU_NAX("lk_f16t_gemm_swiglu_nax_32x64_nt", 32, 64, 1, 1, 512, true)
LKT_GEMM_SWIGLU_NAX("lk_f16t_gemm_swiglu_nax_16x64", 16, 64, 1, 1, 512, false)
LKT_GEMM_SWIGLU_NAX("lk_f16t_gemm_swiglu_nax_16x64_nt", 16, 64, 1, 1, 512, true)
LKT_GEMM_SWIGLU_NAX("lk_f16t_gemm_swiglu_nax_64x32", 64, 32, 1, 1, 512, false)
LKT_GEMM_SWIGLU_NAX("lk_f16t_gemm_swiglu_nax_64x32_nt", 64, 32, 1, 1, 512, true)
template [[host_name("lk_f16t_gemm_swiglu_nax_32x32_db_nt")]] [[kernel]] void lk_f16t_gemm_swiglu_nax<32, 32, 1, 1, 512, true, 1, 2, true>(
    const device half*, const device half*, device half*, const constant LkF16tGemmParams*, ushort, ushort, uint3);
template [[host_name("lk_f16t_gemm_swiglu_nax_32x32_k64_db_nt")]] [[kernel]] void lk_f16t_gemm_swiglu_nax<32, 32, 1, 1, 512, true, 1, 4, true>(
    const device half*, const device half*, device half*, const constant LkF16tGemmParams*, ushort, ushort, uint3);
template [[host_name("lk_f16t_gemm_swiglu_nax_64x32_db_nt")]] [[kernel]] void lk_f16t_gemm_swiglu_nax<64, 32, 1, 1, 512, true, 1, 2, true>(
    const device half*, const device half*, device half*, const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_SWIGLU_NAX("lk_f16t_gemm_swiglu_nax_64x16", 64, 16, 1, 1, 512, false)
LKT_GEMM_SWIGLU_NAX("lk_f16t_gemm_swiglu_nax_64x16_nt", 64, 16, 1, 1, 512, true)
LKT_GEMM_SWIGLU_NAX("lk_f16t_gemm_swiglu_nax_32x128", 32, 128, 1, 4, 512, false)
LKT_GEMM_SWIGLU_NAX("lk_f16t_gemm_swiglu_nax_32x128_nt", 32, 128, 1, 4, 512, true)
#define LKT_GEMM_SWIGLU_NAX_KS(name, KS)                                                                            \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_swiglu_nax<32, 32, 1, 1, 512, true, KS>(                \
      const device half*, const device half*, device half*, const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_SWIGLU_NAX_KS("lk_f16t_gemm_swiglu_nax_32x32_ks2_nt", 2)
LKT_GEMM_SWIGLU_NAX_KS("lk_f16t_gemm_swiglu_nax_32x32_ks4_nt", 4)
template [[host_name("lk_f16t_gemm_swiglu_nax_32x32_ks4_k64_nt")]] [[kernel]] void lk_f16t_gemm_swiglu_nax<32, 32, 1, 1, 512, true, 4, 4>(
    const device half*, const device half*, device half*, const constant LkF16tGemmParams*, ushort, ushort, uint3);
template [[host_name("lk_f16t_gemm_swiglu_nax_32x32_ks2_k64_nt")]] [[kernel]] void lk_f16t_gemm_swiglu_nax<32, 32, 1, 1, 512, true, 2, 4>(
    const device half*, const device half*, device half*, const constant LkF16tGemmParams*, ushort, ushort, uint3);
template [[host_name("lk_f16t_gemm_swiglu_nax_32x32_k64_nt")]] [[kernel]] void lk_f16t_gemm_swiglu_nax<32, 32, 1, 1, 512, true, 1, 4>(
    const device half*, const device half*, device half*, const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_SWIGLU_NAX("lk_f16t_gemm_swiglu_nax_128x128", 128, 128, 4, 4, 512, false)
LKT_GEMM_SWIGLU_NAX("lk_f16t_gemm_swiglu_nax_64x128", 64, 128, 2, 4, 512, false)
LKT_GEMM_SWIGLU_NAX("lk_f16t_gemm_swiglu_nax_64x64", 64, 64, 2, 2, 512, false)
LKT_GEMM_SWIGLU_NAX("lk_f16t_gemm_swiglu_nax_128x128_nt", 128, 128, 4, 4, 512, true)
LKT_GEMM_SWIGLU_NAX("lk_f16t_gemm_swiglu_nax_64x128_nt", 64, 128, 2, 4, 512, true)
LKT_GEMM_SWIGLU_NAX("lk_f16t_gemm_swiglu_nax_64x64_nt", 64, 64, 2, 2, 512, true)

// ---- causal GQA flash attention on tensor ops (prefill, T > 1; Apple10+ only: the _nax fragment layout) ----------------
// 2026-11-10: the simdgroup-matrix flash kernel runs at ~2.3 TF/s on the iPhone (24 % of prefill 300 s) while the
// tensor-op GEMMs reach 8.4-8.65. Same contract as lk_f16o_attn_gqa (q, out [t, q_heads * HD]; caches [cap, kv_heads *
// HD]; query row i at position pos + i attends to cache rows 0 .. pos + i). Each simdgroup owns 16 query rows: per
// 32-key block S = Q K^T (tensor ops, scale applied to S in float), online softmax in registers (exp2 domain; rows
// fm / fm + 8 of the lane, row reductions over lanes ^1 / ^8), P rounded to half, O += P V (tensor ops). K / V
// fragments come straight from device memory (no threadgroup memory, no barriers). Grid (query blocks of 16 * NSG
// rows, longest first; q_heads).
struct LktGqaParams {
  uint t, q_heads, kv_heads, cap;
  float scale;
};

// KB keys per block (32 or 64): KB / 32 pairs of 16-key score fragments per block.
// The softmax exponentials: precise exp2 (default). fast::exp2 like MLX's NAX attention (LKT_ATTN_FAST_EXP2) measured no
// gain on the iPhone (2026-11-14, I4.60f: prefill 111 / 300 s -0.3 / +0.2 %, 1 round).
#ifdef LKT_ATTN_FAST_EXP2
#define LKT_ATTN_EXP2(x) fast::exp2(x)
#else
#define LKT_ATTN_EXP2(x) exp2(x)
#endif
// V (f16.attn_tensor_variant bits, research 2026-11-29: docs/impl-notes/llama3-iphone-prefill-attention-research.md):
//   1 = K / V block pointers advance per block (no per-load 64-bit row * stride products; MLX; bit-identical);
//   2 = lazy rescale (FlashAttention-4 / llama.cpp fa_tensor): the running max only moves when a row's block max exceeds
//       it by > 8 (log2 domain, P <= 2^8 stays exact enough in half), and O is rescaled only when some row moved;
//   4 = scale folded into the exponent (FlashAttention-2: exp2(fma(s, scale, -m)), max over the raw scores).
//  32 = P V with P left in float + relaxed (MLX attention_nax / WWDC26 sample: no per-block P -> half convert);
//  64 = simdgroup_barrier(mem_none) before P V (MLX nax). 2026-12-03.
//   8 = relaxed_precision matmul2d for Q K^T and P V (2026-12-03, research: MLX's attention_nax builds both matmuls with
//       relaxed_precision = true; ours used false) -- the reference engine's own numerics.
// AL = 1 (2026-12-01, MLX's align_K as a compile-time constant): the host saw (pos + t) % KB == 0, so every key block
// is loaded unguarded: all its rows are written keys (rows past this simdgroup's causal end are masked by the edge
// test; rows past pos + t would be unwritten cache, possibly NaN, and 0 * NaN poisons P V); no safe-load path.
// XP > 1 (2026-12-01, L8.23; research: FlashInfer head-group fusion / MpFA one KV head per CTA -- mostly for short
// query lengths): the threadgroup's simdgroups are the XP query heads of one kv head (simdgroup s: head tg.y * XP + s % XP,
// query block s / XP) instead of nsg query blocks of one head; each simdgroup keeps one head's registers (the in-
// simdgroup packing G = 2 spilled), the XP heads read the same K / V rows at the same time (L1 hits).
// V bit 16 (2026-12-03): interior K / V fragments with 2 vector loads per lane (lkt_fload4) instead of 8 scalar reads
#define LKT_KVLOAD(f, src, ld, sc) ((V & 16) ? lkt_fload4(f, src, ld, sc) : lkt_fload(f, src, ld, sc))
// QR (2026-12-03, research: MLX's attention_nax re-reads Q from device memory on every KV block; our G = 2 spilled
// with Q resident): Q fragments are loaded per KV block (L1 hits) instead of kept in registers, freeing NC * G half
// fragments so G = 2 (each K / V fragment feeds 2 heads' matmuls; research lever: register-level K / V reuse) fits.
template <int HD, int KB, int G = 1, int V = 0, int AL = 0, int XP = 1, bool QR = false>
[[kernel]] void lk_f16t_attn_gqa_nax(const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                                     const device half* vc [[buffer(2)]], const device long* pos [[buffer(3)]],
                                     device half* out [[buffer(4)]], constant LktGqaParams& p [[buffer(5)]],
                                     uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort nsg [[simdgroups_per_threadgroup]]) {
  constexpr int NC = HD / 16, NP = KB / 32;
  const long pos0 = pos[0];
  const uint h = XP > 1 ? tg.y * XP + sg % XP : tg.y * G;  // G = 2 (f16.attn_tensor_gqa2): both q heads share K / V loads
  if (h >= p.q_heads || pos0 < 0 || pos0 + long(p.t) > long(p.cap)) return;
  const uint bq = 16 * (nsg / XP), nqb = (p.t + bq - 1) / bq, q0 = (nqb - 1 - tg.x) * bq;
  const uint r0 = q0 + (sg / XP) * 16;
  // V 512 (2026-12-03; Apple MPP guide 2.3.4: a barrier every ~128 along the reduction axis keeps the simdgroups of a
  // threadgroup in step so their K / V reads share the cache; our loss vs MLX grows with KV length = drift time): every
  // simdgroup loops to the threadgroup's last key, skips the math past its own causal end, and meets a
  // threadgroup_barrier(mem_none) every 4 key blocks (uniform trip counts: no early return in this mode)
  constexpr bool LS = (V & 512) != 0;
  const bool alive = r0 < p.t;
  if (!LS && !alive) return;
  // V 1024 (2026-12-07, measurement experiment): HEAD-MAJOR K / V caches [kv_heads, cap, HD] (MLX-style; a 16-row
  // fragment's rows 128 B apart instead of kv_heads * HD * 2 B) -- tests whether the token-major layout costs the deep
  // positions; the model's caches stay token-major (this variant reads them as head-major: timing only)
  const int ldq = int(p.q_heads) * HD, ldk = (V & 1024) ? HD : int(p.kv_heads) * HD;
  const uint kvo = (V & 1024) ? h / (p.q_heads / p.kv_heads) * p.cap * HD : h / (p.q_heads / p.kv_heads) * HD,
             p0 = uint(pos0);
  const uint k_end = p0 + min(p.t, r0 + 16);  // the keys this simdgroup's rows can see (causal)
  const short2 sc = lkt_coord(lane);
  const float qs = p.scale * M_LOG2E_F;
  const device half* kb = kc + kvo;
  const device half* vb = vc + kvo;
  const short qrows = alive ? short(min(16u, p.t - r0)) : short(0);
  const uint k_end_tg = p0 + min(p.t, q0 + bq);  // LS: the threadgroup's last visible key + 1
  lkt_hfrag Qf[QR ? 1 : G][QR ? 1 : NC];
  lkt_ffrag Of[G][NC];
  const device half* qbase = q + size_t(r0) * ldq + h * HD;
  LKT_UNROLL
  for (short g = 0; g < G; g++)
    LKT_UNROLL
    for (short c = 0; c < NC; c++) {
      if (!QR) lkt_fload_safe(Qf[g][c], qbase + g * HD + c * 16, ldq, sc, qrows, short(16));
      Of[g][c] = lkt_ffrag(0.0f);
    }
  float m[G][2], l[G][2];
  LKT_UNROLL
  for (short g = 0; g < G; g++) m[g][0] = m[g][1] = -INFINITY, l[g][0] = l[g][1] = 0.0f;
  const long qpos[2] = {pos0 + long(r0 + sc.y), pos0 + long(r0 + sc.y + 8)};
  // Per-block K / V base pointers advance by KB rows (no per-load 64-bit row * stride products; MLX does the same,
  // research 2026-11-29: docs/impl-notes/llama3-iphone-prefill-attention-research.md change 2).
  const device half* kbp = kb;
  const device half* vbp = vb;
  const size_t kstep = size_t(KB) * ldk;
#define KBLK(r) ((V & 1) ? kbp + (r) * ldk : kb + size_t(k0 + (r)) * ldk)
#define VBLK(r) ((V & 1) ? vbp + (r) * ldk : vb + size_t(k0 + (r)) * ldk)
  // V 2048 (2026-12-08, FlashAttention-3 two-stage pipelining; arXiv 2407.08608): the next key block's Q K^T is issued
  // before this block's softmax + P V, so the tensor unit can work while the ALU runs the softmax (lossless: same math,
  // same order per block). Sn holds the next block's raw scores.
  constexpr bool PIPE = (V & 2048) != 0;
  lkt_ffrag Sn[G][2 * NP];
  // V 2097152 (2026-12-10, iPhone Qwen hd 128 short prefills: ~45 us per call at 8 tokens = latency, not work): Q K^T
  // accumulated in two independent chains (even / odd head-dim chunks), summed after -- halves the dependent matmul
  // chain per key block (8 -> 4 at hd 128). Same products, one extra rounding-free float add order change per score.
  constexpr bool SA = (V & 2097152) != 0;
  lkt_ffrag SA2[G][2 * NP];
  if (SA) LKT_UNROLL for (short g = 0; g < G; g++) LKT_UNROLL for (short b = 0; b < 2 * NP; b++) SA2[g][b] = lkt_ffrag(0.0f);
#define LKT_QK_BLOCK(K0, DST)                                                                                          \
  {                                                                                                                    \
    const uint kq0 = (K0);                                                                                             \
    short krq[2 * NP];                                                                                                 \
    LKT_UNROLL for (short b = 0; b < 2 * NP; b++)                                                                      \
      krq[b] = AL ? short(16) : short(k_end > kq0 + 16 * b ? min(16u, k_end - kq0 - 16 * b) : 0u);                    \
    const bool fq = AL || kq0 + KB <= k_end;                                                                           \
    LKT_UNROLL for (short g = 0; g < G; g++) LKT_UNROLL for (short b = 0; b < 2 * NP; b++) DST[g][b] = SA2[g][b] = lkt_ffrag(0.0f);\
    LKT_UNROLL for (short c = 0; c < NC; c++) LKT_UNROLL for (short pp = 0; pp < NP; pp++) {                         \
      lkt_hfrag b0, b1;                                                                                                \
      const device half* kq = kb + size_t(kq0 + 32 * pp) * ldk + c * 16;                                             \
      if (fq) {                                                                                                        \
        LKT_KVLOAD(b0, kq, ldk, sc);                                                                                   \
        LKT_KVLOAD(b1, kq + 16 * ldk, ldk, sc);                                                                        \
      } else {                                                                                                         \
        lkt_fload_safe(b0, kq, ldk, sc, krq[2 * pp], short(16));                                                       \
        lkt_fload_safe(b1, kq + 16 * ldk, ldk, sc, krq[2 * pp + 1], short(16));                                        \
      }                                                                                                                \
      LKT_UNROLL for (short g = 0; g < G; g++) {                                                                       \
        if (SA && (c & 1))                                                                                             \
          lkt_fmma<true, (V & 8) != 0>(SA2[g][2 * pp], SA2[g][2 * pp + 1], Qf[0][c], b0, b1);                          \
        else                                                                                                           \
          lkt_fmma<true, (V & 8) != 0>(DST[g][2 * pp], DST[g][2 * pp + 1], Qf[0][c], b0, b1);                          \
      }                                                                                                                \
    }                                                                                                                  \
    if (SA) LKT_UNROLL for (short g = 0; g < G; g++) LKT_UNROLL for (short b = 0; b < 2 * NP; b++) DST[g][b] += SA2[g][b]; \
  }
  static_assert(!PIPE || (G == 1 && !QR && !LS), "V 2048: one head per simdgroup, Q in registers, no lockstep");
  // V 65536 (2026-12-08, K register prefetch): the ablation showed K loads cost 31-34 % at deep positions vs 13-15 % for
  // V with the same load count -- K's loads sit right before the Q K^T that needs them (latency exposed), V's overlap
  // the softmax. So the NEXT block's K fragments are loaded right after this block's Q K^T, landing during the softmax
  // + P V (Metal has no cp.async; plain loads only block at first use). Lossless: same values, same math.
  constexpr bool KPF = (V & 65536) != 0;
  static_assert(!KPF || (G == 1 && !QR && !LS && !PIPE && NP == 1), "V 65536: KB 32, one head per simdgroup");
  lkt_hfrag kn[NC][2];
#define LKT_KPF_LOAD(K0)                                                                                               \
  {                                                                                                                    \
    const uint kq0 = (K0);                                                                                             \
    const bool fq = AL || kq0 + KB <= k_end;                                                                           \
    const short r0q = AL ? short(16) : short(k_end > kq0 ? min(16u, k_end - kq0) : 0u);                                \
    const short r1q = AL ? short(16) : short(k_end > kq0 + 16 ? min(16u, k_end - kq0 - 16) : 0u);                      \
    LKT_UNROLL for (short c = 0; c < NC; c++) {                                                                        \
      const device half* kq = kb + size_t(kq0) * ldk + c * 16;                                                         \
      if (fq) {                                                                                                        \
        LKT_KVLOAD(kn[c][0], kq, ldk, sc);                                                                             \
        LKT_KVLOAD(kn[c][1], kq + 16 * ldk, ldk, sc);                                                                  \
      } else {                                                                                                         \
        lkt_fload_safe(kn[c][0], kq, ldk, sc, r0q, short(16));                                                         \
        lkt_fload_safe(kn[c][1], kq + 16 * ldk, ldk, sc, r1q, short(16));                                              \
      }                                                                                                                \
    }                                                                                                                  \
  }
  if (KPF && k_end > 0) LKT_KPF_LOAD(0u)
  if (PIPE && k_end > 0) LKT_QK_BLOCK(0u, Sn)
  // V 131072 (2026-12-08; the ablation: K loads = 31-34 % of the deep positions, every simdgroup re-reading the same K
  // block): each K block is copied ONCE per threadgroup into threadgroup memory (all threads, coalesced, rows clamped to
  // the last visible key -- finite values the causal mask sets to -inf), then every simdgroup reads its fragments from
  // there. Needs the lockstep loop (V 512): all simdgroups walk the same blocks.
  constexpr bool KTG = (V & 131072) != 0;
  static_assert(!KTG || (LS && XP == 1 && NP == 1 && !PIPE && !KPF), "V 131072: lockstep, KB 32");
  threadgroup half ktg[KTG ? KB * HD : 1];
  const ushort tlin = sg * 32 + lane;
  LKT_NO_UNROLL
  for (uint k0 = 0; k0 < (LS ? k_end_tg : k_end); k0 += KB, kbp += kstep, vbp += kstep) {
    if (KTG) {
      threadgroup_barrier(mem_flags::mem_threadgroup);  // the previous block's readers are done
      for (uint e = uint(tlin) * 4; e < uint(KB * HD); e += uint(nsg) * 32 * 4) {
        const uint r = e / HD, c = e % HD;
        const uint row = min(k0 + r, k_end_tg - 1);
        *reinterpret_cast<threadgroup half4*>(ktg + r * HD + c) = *reinterpret_cast<const device half4*>(kb + size_t(row) * ldk + c);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!alive || k0 >= k_end) continue;
    } else if (LS) {
      if (((k0 / KB) & 3) == 0) threadgroup_barrier(mem_flags::mem_none);
      if (!alive || k0 >= k_end) continue;
    }
    lkt_ffrag S[G][2 * NP];
    short kr[2 * NP];
    LKT_UNROLL
    for (short b = 0; b < 2 * NP; b++) kr[b] = AL ? short(16) : short(k_end > k0 + 16 * b ? min(16u, k_end - k0 - 16 * b) : 0u);
    const bool full = AL || k0 + KB <= k_end;
    if (PIPE) {
      LKT_UNROLL
      for (short g = 0; g < G; g++)
        LKT_UNROLL
        for (short b = 0; b < 2 * NP; b++) S[g][b] = Sn[g][b];
      if (k0 + KB < k_end) LKT_QK_BLOCK(k0 + KB, Sn)
    } else {
      LKT_UNROLL
      for (short g = 0; g < G; g++)
        LKT_UNROLL
        for (short b = 0; b < 2 * NP; b++) S[g][b] = lkt_ffrag(0.0f);
      LKT_UNROLL
      for (short c = 0; c < NC; c++)
        LKT_UNROLL
        for (short pp = 0; pp < NP; pp++) {
          lkt_hfrag b0, b1;
          if (V & 4096) {  // measurement only (2026-12-08 ablation): no K loads, reuse registers
            b0 = Qf[0][c];
            b1 = Qf[0][c];
          } else if (KPF) {
            b0 = kn[c][0];
            b1 = kn[c][1];
          } else if (KTG) {
            lkt_fload_tg(b0, ktg + (32 * pp) * HD + c * 16, HD, sc);
            lkt_fload_tg(b1, ktg + (32 * pp + 16) * HD + c * 16, HD, sc);
          } else if ((V & 262144) && full) {  // K read by matmul2d from device memory (2026-12-08)
            LKT_UNROLL
            for (short g = 0; g < G; g++)
              lkt_fmma_dev<true, (V & 8) != 0>(S[g][2 * pp], S[g][2 * pp + 1], Qf[QR ? 0 : g][QR ? 0 : c], KBLK(32 * pp) + c * 16, ldk);
            continue;
          } else if (full) {  // interior block: unguarded vector loads (MLX's aligned path; I4.60d)
            LKT_KVLOAD(b0, KBLK(32 * pp) + c * 16, ldk, sc);
            LKT_KVLOAD(b1, KBLK(32 * pp + 16) + c * 16, ldk, sc);
          } else {
            lkt_fload_safe(b0, KBLK(32 * pp) + c * 16, ldk, sc, kr[2 * pp], short(16));
            lkt_fload_safe(b1, KBLK(32 * pp + 16) + c * 16, ldk, sc, kr[2 * pp + 1], short(16));
          }
          LKT_UNROLL
          for (short g = 0; g < G; g++) {
            if (QR) {
              lkt_hfrag qf;
              lkt_fload_safe(qf, qbase + g * HD + c * 16, ldq, sc, qrows, short(16));
              lkt_fmma<true, (V & 8) != 0>(S[g][2 * pp], S[g][2 * pp + 1], qf, b0, b1);
            } else {
              lkt_fmma<true, (V & 8) != 0>(S[g][2 * pp], S[g][2 * pp + 1], Qf[QR ? 0 : g][QR ? 0 : c], b0, b1);
            }
          }
        }
    }
    if (KPF && k0 + KB < k_end) LKT_KPF_LOAD(k0 + KB)
    const bool edge = k0 + KB > k_end || long(k0 + KB) > pos0 + long(r0);
    if (!(V & 128)) {  // V 128 (measurement only, wrong output): no softmax / rescale -- the time split
    float corr[G][2];
    LKT_UNROLL
    for (short g = 0; g < G; g++) {
    LKT_UNROLL
    for (short i = 0; i < 2; i++) {
      float rmax = -INFINITY;
      LKT_UNROLL
      for (short b = 0; b < 2 * NP; b++)
        LKT_UNROLL
        for (short j = 0; j < 4; j++) {
          float a = (V & 4) ? S[g][b][i * 4 + j] : S[g][b][i * 4 + j] * qs;
          if (edge) {
            const long ka = long(k0 + 16 * b + sc.x + j);
            if (ka >= long(k_end) || ka > qpos[i]) a = -INFINITY;
          }
          S[g][b][i * 4 + j] = a;
          rmax = max(rmax, a);
        }
      rmax = max(rmax, simd_shuffle_xor(rmax, ushort(1)));
      rmax = max(rmax, simd_shuffle_xor(rmax, ushort(8)));
      if (V & 4) rmax *= qs;  // raw-score max (qs > 0 commutes with max), scaled once per row
      float mn = max(m[g][i], rmax);
      if (V & 2) mn = rmax > m[g][i] + 8.0f ? mn : m[g][i];
      const bool none = mn == -INFINITY;
      corr[g][i] = none ? 1.0f : LKT_ATTN_EXP2(m[g][i] - mn);
      float ls = 0.0f;
      LKT_UNROLL
      for (short b = 0; b < 2 * NP; b++)
        LKT_UNROLL
        for (short j = 0; j < 4; j++) {
          const float ea = (V & 4) ? fma(S[g][b][i * 4 + j], qs, -mn) : S[g][b][i * 4 + j] - mn;
          const float a = none ? 0.0f : ((V & 8192) ? ea : LKT_ATTN_EXP2(ea));  // V 8192: measurement only, no exp2
          S[g][b][i * 4 + j] = a;
          ls += a;
        }
      l[g][i] = l[g][i] * corr[g][i] + ls;
      m[g][i] = mn;
    }
    if (!(V & 2) || simd_any(corr[g][0] != 1.0f || corr[g][1] != 1.0f))
    LKT_UNROLL
    for (short c = 0; c < NC; c++)
      LKT_UNROLL
      for (short e = 0; e < 8; e++) Of[g][c][e] *= corr[g][e / 4];
    }
    }  // V 128
    if (V & 64) simdgroup_barrier(mem_flags::mem_none);  // MLX nax: fence before P V
    LKT_UNROLL
    for (short b = 0; b < ((V & 256) ? 0 : 2 * NP); b++) {  // V 256 (measurement only): no P V
      lkt_hfrag P[G];
      if (!(V & 32))
        LKT_UNROLL
        for (short g = 0; g < G; g++)
          LKT_UNROLL
          for (short e = 0; e < 8; e++) P[g][e] = half(S[g][b][e]);
      LKT_UNROLL
      for (short c2 = 0; c2 < NC; c2 += 2) {
        lkt_hfrag v0, v1;
        if (V & 16384) {  // measurement only (2026-12-08 ablation): no V loads, reuse registers
          v0 = Qf[0][c2];
          v1 = Qf[0][c2 + 1];
        } else if ((V & 524288) && full && !(V & 32)) {  // V read by matmul2d from device memory (2026-12-08)
          LKT_UNROLL
          for (short g = 0; g < G; g++) lkt_fmma_dev<false, (V & 8) != 0>(Of[g][c2], Of[g][c2 + 1], P[g], VBLK(16 * b) + c2 * 16, ldk);
          continue;
        } else if (full) {
          LKT_KVLOAD(v0, VBLK(16 * b) + c2 * 16, ldk, sc);
          LKT_KVLOAD(v1, VBLK(16 * b) + (c2 + 1) * 16, ldk, sc);
        } else {
          lkt_fload_safe(v0, VBLK(16 * b) + c2 * 16, ldk, sc, kr[b], short(16));
          lkt_fload_safe(v1, VBLK(16 * b) + (c2 + 1) * 16, ldk, sc, kr[b], short(16));
        }
        LKT_UNROLL
        for (short g = 0; g < G; g++) {
          if (V & 32)
            lkt_fmma_fa<true>(Of[g][c2], Of[g][c2 + 1], S[g][b], v0, v1);  // float P, relaxed (MLX nax)
          else
            lkt_fmma<false, (V & 8) != 0>(Of[g][c2], Of[g][c2 + 1], P[g], v0, v1);
        }
      }
    }
  }
  LKT_UNROLL
  for (short g = 0; g < G; g++) {
    device half* ob = out + size_t(r0) * ldq + (h + g) * HD;
    LKT_UNROLL
    for (short i = 0; i < 2; i++) {
      float lt = l[g][i];
      lt += simd_shuffle_xor(lt, ushort(1));
      lt += simd_shuffle_xor(lt, ushort(8));
      const short row = sc.y + 8 * i;
      if (row >= qrows) continue;
      LKT_UNROLL
      for (short c = 0; c < NC; c++)
        LKT_UNROLL
        for (short j = 0; j < 4; j++) ob[row * ldq + c * 16 + sc.x + j] = half(Of[g][c][i * 4 + j] / lt);
    }
  }
}
#undef KBLK
#undef VBLK
#undef LKT_QK_BLOCK
#undef LKT_KPF_LOAD

template [[host_name("lk_f16t_attn_gqa2_nax_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 2>) lk_f16t_attn_gqa_nax<64, 32, 2>;
template [[host_name("lk_f16t_attn_gqa2_nax_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 2>) lk_f16t_attn_gqa_nax<128, 32, 2>;
template [[host_name("lk_f16t_attn_gqa_nax_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32>) lk_f16t_attn_gqa_nax<64, 32>;
template [[host_name("lk_f16t_attn_gqa_nax_v1031_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 1031>) lk_f16t_attn_gqa_nax<64, 32, 1, 1031>;
template [[host_name("lk_f16t_attn_gqa_nax_v1031_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 1031>) lk_f16t_attn_gqa_nax<128, 32, 1, 1031>;
template [[host_name("lk_f16t_attn_gqa_nax_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32>) lk_f16t_attn_gqa_nax<128, 32>;
template [[host_name("lk_f16t_attn_gqa_nax_v1_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 1>) lk_f16t_attn_gqa_nax<64, 32, 1, 1>;
template [[host_name("lk_f16t_attn_gqa_nax_v1_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 1>) lk_f16t_attn_gqa_nax<128, 32, 1, 1>;
template [[host_name("lk_f16t_attn_gqa_nax_v2_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 2>) lk_f16t_attn_gqa_nax<64, 32, 1, 2>;
template [[host_name("lk_f16t_attn_gqa_nax_v2_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 2>) lk_f16t_attn_gqa_nax<128, 32, 1, 2>;
template [[host_name("lk_f16t_attn_gqa_nax_v3_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 3>) lk_f16t_attn_gqa_nax<64, 32, 1, 3>;
template [[host_name("lk_f16t_attn_gqa_nax_v3_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 3>) lk_f16t_attn_gqa_nax<128, 32, 1, 3>;
template [[host_name("lk_f16t_attn_gqa_nax_v4_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 4>) lk_f16t_attn_gqa_nax<64, 32, 1, 4>;
template [[host_name("lk_f16t_attn_gqa_nax_v4_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 4>) lk_f16t_attn_gqa_nax<128, 32, 1, 4>;
template [[host_name("lk_f16t_attn_gqa_nax_v5_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 5>) lk_f16t_attn_gqa_nax<64, 32, 1, 5>;
template [[host_name("lk_f16t_attn_gqa_nax_v5_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 5>) lk_f16t_attn_gqa_nax<128, 32, 1, 5>;
template [[host_name("lk_f16t_attn_gqa_nax_v6_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 6>) lk_f16t_attn_gqa_nax<64, 32, 1, 6>;
template [[host_name("lk_f16t_attn_gqa_nax_v6_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 6>) lk_f16t_attn_gqa_nax<128, 32, 1, 6>;
template [[host_name("lk_f16t_attn_gqa_nax_v7_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 7>) lk_f16t_attn_gqa_nax<64, 32, 1, 7>;
template [[host_name("lk_f16t_attn_gqa_nax_v7_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 7>) lk_f16t_attn_gqa_nax<128, 32, 1, 7>;
template [[host_name("lk_f16t_attn_gqa_nax_v7x4_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 7, 0, 4>) lk_f16t_attn_gqa_nax<64, 32, 1, 7, 0, 4>;
template [[host_name("lk_f16t_attn_gqa_nax_v7x4_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 7, 0, 4>) lk_f16t_attn_gqa_nax<128, 32, 1, 7, 0, 4>;
template [[host_name("lk_f16t_attn_gqa_nax_v7x4a_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 7, 1, 4>) lk_f16t_attn_gqa_nax<64, 32, 1, 7, 1, 4>;
template [[host_name("lk_f16t_attn_gqa_nax_v7x4a_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 7, 1, 4>) lk_f16t_attn_gqa_nax<128, 32, 1, 7, 1, 4>;
// hd 128 experiments (2026-12-10, iPhone Qwen short prefills): SA two-chain Q K^T, K prefetch, pipelined Q K^T
template [[host_name("lk_f16t_attn_gqa_nax_v2097159_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 2097159, 0>) lk_f16t_attn_gqa_nax<128, 32, 1, 2097159, 0>;
template [[host_name("lk_f16t_attn_gqa_nax_v2097159a_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 2097159, 1>) lk_f16t_attn_gqa_nax<128, 32, 1, 2097159, 1>;
template [[host_name("lk_f16t_attn_gqa_nax_v65543_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 65543, 0>) lk_f16t_attn_gqa_nax<128, 32, 1, 65543, 0>;
template [[host_name("lk_f16t_attn_gqa_nax_v65543a_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 65543, 1>) lk_f16t_attn_gqa_nax<128, 32, 1, 65543, 1>;
template [[host_name("lk_f16t_attn_gqa_nax_v2055_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 2055, 0>) lk_f16t_attn_gqa_nax<128, 32, 1, 2055, 0>;
template [[host_name("lk_f16t_attn_gqa_nax_v2055a_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 2055, 1>) lk_f16t_attn_gqa_nax<128, 32, 1, 2055, 1>;
template [[host_name("lk_f16t_attn_gqa_nax_v7a_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 7, 1>) lk_f16t_attn_gqa_nax<64, 32, 1, 7, 1>;
template [[host_name("lk_f16t_attn_gqa_nax_v4103_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 4103>) lk_f16t_attn_gqa_nax<64, 32, 1, 4103>;
template [[host_name("lk_f16t_attn_gqa_nax_v8199_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 8199>) lk_f16t_attn_gqa_nax<64, 32, 1, 8199>;
template [[host_name("lk_f16t_attn_gqa_nax_v16391_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 16391>) lk_f16t_attn_gqa_nax<64, 32, 1, 16391>;
template [[host_name("lk_f16t_attn_gqa_nax_v20487_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 20487>) lk_f16t_attn_gqa_nax<64, 32, 1, 20487>;
template [[host_name("lk_f16t_attn_gqa_nax_v65543_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 65543, 0>) lk_f16t_attn_gqa_nax<64, 32, 1, 65543, 0>;
template [[host_name("lk_f16t_attn_gqa_nax_v65543a_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 65543, 1>) lk_f16t_attn_gqa_nax<64, 32, 1, 65543, 1>;
template [[host_name("lk_f16t_attn_gqa_nax_v66567_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 66567, 0>) lk_f16t_attn_gqa_nax<64, 32, 1, 66567, 0>;
template [[host_name("lk_f16t_attn_gqa_nax_v66567a_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 66567, 1>) lk_f16t_attn_gqa_nax<64, 32, 1, 66567, 1>;
template [[host_name("lk_f16t_attn_gqa_nax_v131591_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 131591, 0>) lk_f16t_attn_gqa_nax<64, 32, 1, 131591, 0>;
template [[host_name("lk_f16t_attn_gqa_nax_v131591a_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 131591, 1>) lk_f16t_attn_gqa_nax<64, 32, 1, 131591, 1>;
template [[host_name("lk_f16t_attn_gqa_nax_v1047_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 1047, 0>) lk_f16t_attn_gqa_nax<64, 32, 1, 1047, 0>;
template [[host_name("lk_f16t_attn_gqa_nax_v1047a_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 1047, 1>) lk_f16t_attn_gqa_nax<64, 32, 1, 1047, 1>;
template [[host_name("lk_f16t_attn_gqa_nax_v2055_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 2055>) lk_f16t_attn_gqa_nax<64, 32, 1, 2055>;
template [[host_name("lk_f16t_attn_gqa_nax_v2055a_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 2055, 1>) lk_f16t_attn_gqa_nax<64, 32, 1, 2055, 1>;
template [[host_name("lk_f16t_attn_gqa_nax_v1031a_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 1031, 1>) lk_f16t_attn_gqa_nax<64, 32, 1, 1031, 1>;
template [[host_name("lk_f16t_attn_gqa_nax_v262151_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 262151, 0>) lk_f16t_attn_gqa_nax<64, 32, 1, 262151, 0>;
template [[host_name("lk_f16t_attn_gqa_nax_v262151a_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 262151, 1>) lk_f16t_attn_gqa_nax<64, 32, 1, 262151, 1>;
template [[host_name("lk_f16t_attn_gqa_nax_v524295_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 524295, 0>) lk_f16t_attn_gqa_nax<64, 32, 1, 524295, 0>;
template [[host_name("lk_f16t_attn_gqa_nax_v524295a_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 524295, 1>) lk_f16t_attn_gqa_nax<64, 32, 1, 524295, 1>;
template [[host_name("lk_f16t_attn_gqa_nax_v786439_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 786439, 0>) lk_f16t_attn_gqa_nax<64, 32, 1, 786439, 0>;
template [[host_name("lk_f16t_attn_gqa_nax_v786439a_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 786439, 1>) lk_f16t_attn_gqa_nax<64, 32, 1, 786439, 1>;

// ---- block-uniform prefill attention (2026-12-08, iPhone L1 deep-position losers) ----------------------------------
// Own code following the loop structure of MLX's attention_nax (a port of its design, user-approved): every simdgroup
// of the threadgroup walks the SAME key blocks (the threadgroup's causal limit), Q fragments are re-read from device per
// head-dim chunk (no resident Q registers), masking only on the blocks that cross the diagonal / the key end (a finite
// minimum, no -inf special cases; precise exp2: lossless rule), an unconditional online rescale, P kept in float for P V, and a simdgroup fence
// before P V. Measured: MLX's kernel run inside lokinfer was 9.20 / 12.20 ms at 2048 @ 4096 / 6144 vs our v7 9.7 / 13.8.
// Grid: (query blocks of 16 * nsg rows, q heads); q block order reversed (heaviest first), as lk_f16t_attn_gqa_nax.
// AL: (pos + t) % 32 == 0 (every key block is whole: no key-end masking / guarded loads). R: relaxed matmuls.
// BQ (2026-12-08, after the thin GEMM's win: one big MPP op beat 8 hand-fed 16x32x16 runs): Q K^T of a whole key block
// as ONE matmul2d(16, 32, HD) -- Q in the op's left cooperative tensor (loaded once from a device view), the K block
// handed to MPP as a device view; the destination is copied into the 16x32 score fragments (same lane layout as the
// (16, 32, 16) op: checked on the phone against v7). Edge blocks keep the hand-fed path.
// BV (2026-12-09, Apple's WWDC26 Metal-tensors attention pattern): the softmaxed Q K^T destination cooperative tensor
// is reused as the float left input of ONE matmul2d(16, HD, 32) for P V, the V block handed to MPP as a device view,
// O kept as that op's destination cooperative tensor (P stays float: no half rounding of P).
// BV 1: direct reuse (is_compatible path); BV 2: through threadgroup memory (Apple's fallback path).
// FS (2026-12-09, exact per-block savings): row max on the raw scores, the softmax scale folded into the exp2 argument
// (exp2(fma(s, qs, -m qs)): no 16 score multiplies), and the O rescale skipped when no row max of the simdgroup moved
// (fac == 1 exactly: a multiply by 1 is the identity).
template <int HD, int AL, bool R, bool BQ = false, int BV = 0, bool FS = false>
[[kernel]] void lk_f16t_attn_blk_nax(const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                                     const device half* vc [[buffer(2)]], const device long* pos [[buffer(3)]],
                                     device half* out [[buffer(4)]], constant LktGqaParams& p [[buffer(5)]],
                                     uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort nsg [[simdgroups_per_threadgroup]]) {
  constexpr int NC = HD / 16;
  constexpr float kMin = -3.0e38f;
  const long pos0 = pos[0];
  const uint h = tg.y;
  if (h >= p.q_heads || pos0 < 0 || pos0 + long(p.t) > long(p.cap)) return;
  const uint bq = 16 * nsg, nqb = (p.t + bq - 1) / bq, q0 = (nqb - 1 - tg.x) * bq;
  const uint r0 = q0 + sg * 16;
  const int ldq = int(p.q_heads) * HD, ldk = int(p.kv_heads) * HD;
  const uint kvh = h / (p.q_heads / p.kv_heads), p0 = uint(pos0);
  const uint kend = p0 + min(p.t, q0 + bq);   // keys the threadgroup can see (block-uniform trip count)
  const uint kdiag = p0 + q0;                 // first key that some row of the threadgroup cannot see
  const uint nkb = (kend + 31) / 32, kb_mask = kdiag / 32;
  const short2 sc = lkt_coord(lane);
  const float qs = p.scale * M_LOG2E_F;
  const short qrows = r0 < p.t ? short(min(16u, p.t - r0)) : short(0);
  const bool qfull = qrows == 16;
  const device half* qb = q + size_t(r0) * ldq + h * HD;
  const device half* kp = kc + kvh * HD;
  const device half* vp = vc + kvh * HD;
  lkt_ffrag O[NC];
  LKT_UNROLL
  for (short c = 0; c < NC; c++) O[c] = lkt_ffrag(0.0f);
  float mx[2] = {kMin, kMin}, sm[2] = {0.0f, 0.0f};
  const long rowpos[2] = {pos0 + long(r0 + sc.y), pos0 + long(r0 + sc.y + 8)};
  using bq_ext = metal::dextents<int32_t, 2>;
  using bq_ten = metal::tensor<device half, bq_ext, metal::tensor_inline>;
  constexpr auto bq_desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, HD, false, true, R,
                                                                 mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<bq_desc, execution_simdgroup> bq_op;
  auto bq_a = bq_op.template get_left_input_cooperative_tensor<half, half, float>();
  if (BQ) {
    bq_ten qv(const_cast<device half*>(qb), bq_ext(HD, max(1, int(qrows))), metal::array<int32_t, 2>{1, ldq});
    bq_a.load(qv);
  }
  auto sc_ = bq_op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(bq_a)>, bq_ten, float>();
  constexpr auto sv_desc = mpp::tensor_ops::matmul2d_descriptor(16, HD, 32, false, false, R,
                                                                 mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<sv_desc, execution_simdgroup> sv_op;
  using sv_l = remove_addrspace_t<decltype(sv_op.template get_left_input_cooperative_tensor<float, half, float>())>;
  mpp::tensor_ops::matmul2d<sv_desc, execution_simdgroup> sv_op4;
  using sv_l4 = remove_addrspace_t<decltype(sv_op4.template get_left_input_cooperative_tensor<half, half, float>())>;
  using sv_lx = metal::conditional_t<BV == 4, sv_l4, sv_l>;
  auto Oc = sv_op.template get_destination_cooperative_tensor<sv_lx, bq_ten, float>();
  threadgroup float ptg[BV == 2 ? 8 * 16 * 32 : 1];
  ushort ofi[HD / 2];  // which of the lane's two rows each O element is
  if constexpr (BV) {
    LKT_UNROLL
    for (ushort i = 0; i < Oc.get_capacity(); i++) {
      Oc[i] = 0.0f;
      const auto ix = Oc.get_multidimensional_index(i);
      ofi[i] = ix[1] >= 8 ? 1 : 0;
      if ((ix[1] & 7) != sc.y && Oc.is_valid_element(i)) ofi[i] = 2;  // tripwire: the lane holds a row it has no stats for
    }
  }
  LKT_NO_UNROLL
  for (uint kb = 0; kb < nkb; kb++, kp += 32 * ldk, vp += 32 * ldk) {
    const uint k0 = kb * 32;
    const bool kfull = AL || k0 + 32 <= kend;
    const short kr0 = short(min(16u, kend - k0)), kr1 = short(k0 + 16 < kend ? min(16u, kend - k0 - 16) : 0u);
    lkt_ffrag S[2] = {lkt_ffrag(0.0f), lkt_ffrag(0.0f)};
    if (BQ && kfull) {
      bq_ten kv(const_cast<device half*>(kp), bq_ext(HD, 32), metal::array<int32_t, 2>{1, ldk});
      bq_op.run(bq_a, kv, sc_);
      LKT_UNROLL
      for (short i = 0; i < 8; i++) S[0][i] = sc_[i], S[1][i] = sc_[8 + i];
    } else
    _Pragma("clang loop unroll_count(4)")
    for (short c = 0; c < NC; c++) {
      lkt_hfrag qf, b0, b1;
      if (qfull) lkt_fload(qf, qb + c * 16, ldq, sc);
      else lkt_fload_safe(qf, qb + c * 16, ldq, sc, qrows, short(16));
      if (kfull) {
        lkt_fload(b0, kp + c * 16, ldk, sc);
        lkt_fload(b1, kp + 16 * ldk + c * 16, ldk, sc);
      } else {
        lkt_fload_safe(b0, kp + c * 16, ldk, sc, kr0, short(16));
        lkt_fload_safe(b1, kp + 16 * ldk + c * 16, ldk, sc, kr1, short(16));
      }
      lkt_fmma<true, R>(S[0], S[1], qf, b0, b1);
    }
    if (!FS) {
      LKT_UNROLL
      for (short b = 0; b < 2; b++) S[b] *= qs;
    }
    if (kb >= kb_mask || !kfull) {  // the diagonal / the key end: finite-minimum mask
      LKT_UNROLL
      for (short b = 0; b < 2; b++)
        LKT_UNROLL
        for (short e = 0; e < 8; e++) {
          const long ka = long(k0 + 16 * b + sc.x + (e & 3));
          if (ka >= long(kend) || ka > rowpos[e >> 2]) S[b][e] = kMin;
        }
    }
    float fac[2];
    LKT_UNROLL
    for (short i = 0; i < 2; i++) {
      float m = mx[i];
      LKT_UNROLL
      for (short b = 0; b < 2; b++)
        LKT_UNROLL
        for (short j = 0; j < 4; j++) m = max(m, S[b][i * 4 + j]);
      m = max(m, simd_shuffle_xor(m, ushort(1)));
      m = max(m, simd_shuffle_xor(m, ushort(8)));
      float ls = 0.0f;
      const float mq = FS ? m * qs : m;
      LKT_UNROLL
      for (short b = 0; b < 2; b++)
        LKT_UNROLL
        for (short j = 0; j < 4; j++) {
          const float e = FS ? exp2(fma(S[b][i * 4 + j], qs, -mq)) : exp2(S[b][i * 4 + j] - m);
          S[b][i * 4 + j] = e;
          ls += e;
        }
      fac[i] = FS ? (mx[i] == m ? 1.0f : exp2((mx[i] - m) * qs)) : exp2(mx[i] - m);
      mx[i] = m;
      ls += simd_shuffle_xor(ls, ushort(1));
      ls += simd_shuffle_xor(ls, ushort(8));
      sm[i] = sm[i] * fac[i] + ls;
    }
    if constexpr (BV) {
      LKT_UNROLL
      for (short i = 0; i < 8; i++) sc_[i] = S[0][i], sc_[8 + i] = S[1][i];
      LKT_UNROLL
      for (ushort i = 0; i < Oc.get_capacity(); i++) Oc[i] *= ofi[i] == 2 ? NAN : fac[ofi[i]];
      bq_ten vv(const_cast<device half*>(vp), bq_ext(HD, kfull ? 32 : int(kend - k0)), metal::array<int32_t, 2>{1, ldk});
      if constexpr (BV == 4) {  // half P filled by hand into the big op's left cooperative tensor (blkp's rounding)
        auto pin = sv_op4.template get_left_input_cooperative_tensor<half, half, float>();
        LKT_UNROLL
        for (short i = 0; i < 8; i++) pin[i] = half(S[0][i]), pin[8 + i] = half(S[1][i]);
        sv_op4.run(pin, vv, Oc);
      } else if constexpr (BV == 1) {
        simdgroup_barrier(mem_flags::mem_none);
        if (!sv_op.template is_compatible_as_left_input<float, half, float>(sc_)) ofi[0] = 2;  // tripwire: NaN output
        auto pin = sv_op.template get_left_input_cooperative_tensor<float, half, float>(sc_);
        sv_op.run(pin, vv, Oc);
      } else {
        metal::tensor<threadgroup float, bq_ext, metal::tensor_inline> pt(ptg + sg * 512, bq_ext(32, 16), metal::array<int32_t, 2>{1, 32});
        sc_.store(pt);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto pin = sv_op.template get_left_input_cooperative_tensor<float, half, float>();
        pin.load(pt);
        sv_op.run(pin, vv, Oc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      continue;
    }
    if (!FS || !simd_all(fac[0] == 1.0f && fac[1] == 1.0f))
      LKT_UNROLL
      for (short c = 0; c < NC; c++)
        LKT_UNROLL
        for (short e = 0; e < 8; e++) O[c][e] *= fac[e >> 2];
    simdgroup_barrier(mem_flags::mem_none);
    LKT_UNROLL
    for (short c2 = 0; c2 < NC; c2 += 2)
      LKT_UNROLL
      for (short b = 0; b < 2; b++) {
        lkt_hfrag v0, v1;
        const device half* vr = vp + (16 * b) * ldk + c2 * 16;
        if (kfull) {
          lkt_fload(v0, vr, ldk, sc);
          lkt_fload(v1, vr + 16, ldk, sc);
        } else {
          const short kr = b ? kr1 : kr0;
          lkt_fload_safe(v0, vr, ldk, sc, kr, short(16));
          lkt_fload_safe(v1, vr + 16, ldk, sc, kr, short(16));
        }
        if (R) {
          lkt_fmma_fa<true>(O[c2], O[c2 + 1], S[b], v0, v1);  // float P (relaxed only: the non-relaxed float-left
        } else {                                             // layout differs, wrong results on the A20, 2026-12-08)
          lkt_hfrag ph;
          LKT_UNROLL
          for (short e = 0; e < 8; e++) ph[e] = half(S[b][e]);
          lkt_fmma<false, false>(O[c2], O[c2 + 1], ph, v0, v1);
        }
      }
  }
  threadgroup_barrier(mem_flags::mem_none);
  device half* ob = out + size_t(r0) * ldq + h * HD;
  if constexpr (BV) {
    const float inv[2] = {1.0f / sm[0], 1.0f / sm[1]};
    LKT_UNROLL
    for (ushort i = 0; i < Oc.get_capacity(); i++) {
      if (!Oc.is_valid_element(i)) continue;
      const auto ix = Oc.get_multidimensional_index(i);  // [0] = column, [1] = row
      if (ix[1] >= qrows) continue;
      ob[ix[1] * ldq + ix[0]] = half(ofi[i] == 2 ? NAN : Oc[i] * inv[ofi[i]]);
    }
    return;
  }
  LKT_UNROLL
  for (short i = 0; i < 2; i++) {
    const short row = sc.y + 8 * i;
    if (row >= qrows) continue;
    const float inv = 1.0f / sm[i];
    LKT_UNROLL
    for (short c = 0; c < NC; c++)
      LKT_UNROLL
      for (short j = 0; j < 4; j++) ob[row * ldq + c * 16 + sc.x + j] = half(O[c][i * 4 + j] * inv);
  }
}
template [[host_name("lk_f16t_attn_blk_nax_hd64")]] [[kernel]] decltype(lk_f16t_attn_blk_nax<64, 0, true>) lk_f16t_attn_blk_nax<64, 0, true>;
template [[host_name("lk_f16t_attn_blk_nax_a_hd64")]] [[kernel]] decltype(lk_f16t_attn_blk_nax<64, 1, true>) lk_f16t_attn_blk_nax<64, 1, true>;
template [[host_name("lk_f16t_attn_blk_nax_p_hd64")]] [[kernel]] decltype(lk_f16t_attn_blk_nax<64, 0, false>) lk_f16t_attn_blk_nax<64, 0, false>;
template [[host_name("lk_f16t_attn_blk_nax_pa_hd64")]] [[kernel]] decltype(lk_f16t_attn_blk_nax<64, 1, false>) lk_f16t_attn_blk_nax<64, 1, false>;
template [[host_name("lk_f16t_attn_blk_nax_q_hd64")]] [[kernel]] decltype(lk_f16t_attn_blk_nax<64, 0, true, true>) lk_f16t_attn_blk_nax<64, 0, true, true>;
template [[host_name("lk_f16t_attn_blk_nax_qa_hd64")]] [[kernel]] decltype(lk_f16t_attn_blk_nax<64, 1, true, true>) lk_f16t_attn_blk_nax<64, 1, true, true>;
template [[host_name("lk_f16t_attn_blk_nax_pq_hd64")]] [[kernel]] decltype(lk_f16t_attn_blk_nax<64, 0, false, true>) lk_f16t_attn_blk_nax<64, 0, false, true>;
template [[host_name("lk_f16t_attn_blk_nax_pqa_hd64")]] [[kernel]] decltype(lk_f16t_attn_blk_nax<64, 1, false, true>) lk_f16t_attn_blk_nax<64, 1, false, true>;
template [[host_name("lk_f16t_attn_blk_nax_pqv_hd64")]] [[kernel]] decltype(lk_f16t_attn_blk_nax<64, 0, false, true, 1>) lk_f16t_attn_blk_nax<64, 0, false, true, 1>;
template [[host_name("lk_f16t_attn_blk_nax_pqva_hd64")]] [[kernel]] decltype(lk_f16t_attn_blk_nax<64, 1, false, true, 1>) lk_f16t_attn_blk_nax<64, 1, false, true, 1>;
template [[host_name("lk_f16t_attn_blk_nax_pqh_hd64")]] [[kernel]] decltype(lk_f16t_attn_blk_nax<64, 0, false, true, 4>) lk_f16t_attn_blk_nax<64, 0, false, true, 4>;
template [[host_name("lk_f16t_attn_blk_nax_pqha_hd64")]] [[kernel]] decltype(lk_f16t_attn_blk_nax<64, 1, false, true, 4>) lk_f16t_attn_blk_nax<64, 1, false, true, 4>;
template [[host_name("lk_f16t_attn_blk_nax_pqf_hd64")]] [[kernel]] decltype(lk_f16t_attn_blk_nax<64, 0, false, true, 0, true>) lk_f16t_attn_blk_nax<64, 0, false, true, 0, true>;
template [[host_name("lk_f16t_attn_blk_nax_pqfa_hd64")]] [[kernel]] decltype(lk_f16t_attn_blk_nax<64, 1, false, true, 0, true>) lk_f16t_attn_blk_nax<64, 1, false, true, 0, true>;
// hd 128 (2026-12-10, iPhone Qwen3-ASR LM prefill attention: 16 q / 8 kv heads x 128; MLX attention_nax D 128 = the
// same 16-row-per-simdgroup design with a 16 x 128 float O): blkpqf + its aligned twin
template [[host_name("lk_f16t_attn_blk_nax_pqf_hd128")]] [[kernel]] decltype(lk_f16t_attn_blk_nax<128, 0, false, true, 0, true>) lk_f16t_attn_blk_nax<128, 0, false, true, 0, true>;
template [[host_name("lk_f16t_attn_blk_nax_pqfa_hd128")]] [[kernel]] decltype(lk_f16t_attn_blk_nax<128, 1, false, true, 0, true>) lk_f16t_attn_blk_nax<128, 1, false, true, 0, true>;
template [[host_name("lk_f16t_attn_blk_nax_pqw_hd64")]] [[kernel]] decltype(lk_f16t_attn_blk_nax<64, 0, false, true, 2>) lk_f16t_attn_blk_nax<64, 0, false, true, 2>;
template [[host_name("lk_f16t_attn_blk_nax_pqwa_hd64")]] [[kernel]] decltype(lk_f16t_attn_blk_nax<64, 1, false, true, 2>) lk_f16t_attn_blk_nax<64, 1, false, true, 2>;
template [[host_name("lk_f16t_attn_gqa_nax_v7a_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 7, 1>) lk_f16t_attn_gqa_nax<128, 32, 1, 7, 1>;
// QR variants (2026-12-03): v7 + Q re-read per KV block; gqa2r = 2 q heads per simdgroup sharing each K / V fragment
template [[host_name("lk_f16t_attn_gqa_nax_v7r_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 7, 0, 1, true>) lk_f16t_attn_gqa_nax<64, 32, 1, 7, 0, 1, true>;
template [[host_name("lk_f16t_attn_gqa_nax_v7r_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 7, 0, 1, true>) lk_f16t_attn_gqa_nax<128, 32, 1, 7, 0, 1, true>;
template [[host_name("lk_f16t_attn_gqa2r_nax_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 2, 7, 0, 1, true>) lk_f16t_attn_gqa_nax<64, 32, 2, 7, 0, 1, true>;
template [[host_name("lk_f16t_attn_gqa2r_nax_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 2, 7, 0, 1, true>) lk_f16t_attn_gqa_nax<128, 32, 2, 7, 0, 1, true>;
template [[host_name("lk_f16t_attn_gqa2v7_nax_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 2, 7>) lk_f16t_attn_gqa_nax<64, 32, 2, 7>;
template [[host_name("lk_f16t_attn_gqa2v7_nax_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 2, 7>) lk_f16t_attn_gqa_nax<128, 32, 2, 7>;
template [[host_name("lk_f16t_attn_gqa_nax_v15_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 15>) lk_f16t_attn_gqa_nax<64, 32, 1, 15>;
template [[host_name("lk_f16t_attn_gqa_nax_v15_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 15>) lk_f16t_attn_gqa_nax<128, 32, 1, 15>;
template [[host_name("lk_f16t_attn_gqa_nax_v15x4_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 15, 0, 4>) lk_f16t_attn_gqa_nax<64, 32, 1, 15, 0, 4>;
template [[host_name("lk_f16t_attn_gqa_nax_v15x4_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 15, 0, 4>) lk_f16t_attn_gqa_nax<128, 32, 1, 15, 0, 4>;
template [[host_name("lk_f16t_attn_gqa_nax_v23_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 23>) lk_f16t_attn_gqa_nax<64, 32, 1, 23>;
template [[host_name("lk_f16t_attn_gqa_nax_v23_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 23>) lk_f16t_attn_gqa_nax<128, 32, 1, 23>;
template [[host_name("lk_f16t_attn_gqa_nax_v39_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 39>) lk_f16t_attn_gqa_nax<64, 32, 1, 39>;
template [[host_name("lk_f16t_attn_gqa_nax_v39_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 39>) lk_f16t_attn_gqa_nax<128, 32, 1, 39>;
template [[host_name("lk_f16t_attn_gqa_nax_v103_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 103>) lk_f16t_attn_gqa_nax<64, 32, 1, 103>;
template [[host_name("lk_f16t_attn_gqa_nax_v103_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 103>) lk_f16t_attn_gqa_nax<128, 32, 1, 103>;
template [[host_name("lk_f16t_attn_gqa_nax_v71_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 71>) lk_f16t_attn_gqa_nax<64, 32, 1, 71>;
template [[host_name("lk_f16t_attn_gqa_nax_v71_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 71>) lk_f16t_attn_gqa_nax<128, 32, 1, 71>;
template [[host_name("lk_f16t_attn_gqa_nax_v135_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 135>) lk_f16t_attn_gqa_nax<64, 32, 1, 135>;
template [[host_name("lk_f16t_attn_gqa_nax_v263_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 263>) lk_f16t_attn_gqa_nax<64, 32, 1, 263>;
template [[host_name("lk_f16t_attn_gqa_nax_v391_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 391>) lk_f16t_attn_gqa_nax<64, 32, 1, 391>;
template [[host_name("lk_f16t_attn_gqa_nax_v135_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 135>) lk_f16t_attn_gqa_nax<128, 32, 1, 135>;
template [[host_name("lk_f16t_attn_gqa_nax_v263_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 263>) lk_f16t_attn_gqa_nax<128, 32, 1, 263>;
template [[host_name("lk_f16t_attn_gqa_nax_v391_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 391>) lk_f16t_attn_gqa_nax<128, 32, 1, 391>;
template [[host_name("lk_f16t_attn_gqa_nax_v519_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 32, 1, 519>) lk_f16t_attn_gqa_nax<64, 32, 1, 519>;
template [[host_name("lk_f16t_attn_gqa_nax_v519_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 32, 1, 519>) lk_f16t_attn_gqa_nax<128, 32, 1, 519>;
template [[host_name("lk_f16t_attn_gqa_nax_kb64_hd64")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<64, 64>) lk_f16t_attn_gqa_nax<64, 64>;
template [[host_name("lk_f16t_attn_gqa_nax_kb64_hd128")]] [[kernel]] decltype(lk_f16t_attn_gqa_nax<128, 64>) lk_f16t_attn_gqa_nax<128, 64>;

// ---- tensor-op GEMMs on 12-bit weights (w12; Apple10+ only: the _nax fragment layout) ----------------------------------
// 2026-11-10: on the iPhone the w12 prefill path unpacked every layer's weights to f16 first (41 ms of prefill 30 s).
// D = epilogue(A[M, K] @ W^T) for W [N, K] (SWIGLU: [gate ; up] = [2N, K]) as w12 planes: hi u8[N, K], lo u8[N, K/2],
// the exact correction list (rowptr / cols / delta). B fragments are unpacked from the planes as they load (lane: rows
// n, n + 8; 4 consecutive k: one u32 of hi, one u16 of lo); the corrections are added after the K loop, in float, to
// each lane's own output columns (x[m][col] * delta for row n's corrections), before the epilogue. Needs N % BN == 0
// and K % 32 == 0 (the host falls back to unpack + f16 GEMM otherwise).
inline half4 lkt_w12_unpack4(uint hi4, uint lo2) {
  const uint4 h = uint4(hi4 & 0xffu, (hi4 >> 8) & 0xffu, (hi4 >> 16) & 0xffu, hi4 >> 24);
  const uint4 l = uint4(lo2 & 0xfu, (lo2 >> 4) & 0xfu, (lo2 >> 8) & 0xfu, (lo2 >> 12) & 0xfu);
  return as_type<half4>(ushort4(((h & 0x80u) << 8) | ((h & 0x7fu) << 7) | (l << 3)));
}

inline void lkt_fload_w12(thread lkt_hfrag& f, const device uchar* hi, const device uchar* lo, uint K, uint n0,
                          uint k0, short2 sc) {
  LKT_UNROLL
  for (short i = 0; i < 2; i++) {
    const size_t base = size_t(n0 + uint(sc.y) + uint(i) * 8) * K + k0 + uint(sc.x);
    const uint h = *reinterpret_cast<const device uint*>(hi + base);
    const uint l = uint(*reinterpret_cast<const device ushort*>(lo + base / 2));
    const half4 w = lkt_w12_unpack4(h, l);
    LKT_UNROLL
    for (short j = 0; j < 4; j++) f[i * 4 + j] = w[j];
  }
}

struct LktW12 {
  const device uchar* hi;
  const device uchar* lo;
  const device uint* rowptr;
  const device ushort* cols;
  const device half* delta;
};

template <short TM, short TN, short NB, bool SAFE>
inline void lkt_w12_kloop(thread lkt_ffrag (&C)[NB][TM][TN], const device half* A, int lda, thread const LktW12& w,
                          uint K, uint n0, uint nboff, short2 sc, short sm, int BK) {
  const int per_barrier = BK / LKT_SK, steps = int(K) / LKT_SK;
  LKT_NO_UNROLL
  for (int s = 0; s < steps; s++) {
    if (s % per_barrier == 0) threadgroup_barrier(mem_flags::mem_none);
    const uint k0 = uint(s) * LKT_SK;
    lkt_hfrag af[TM][2];
    LKT_UNROLL
    for (short mm = 0; mm < TM; mm++)
      LKT_UNROLL
      for (short kk = 0; kk < 2; kk++) {
        const device half* p = A + (mm * 16) * lda + k0 + kk * 16;
        if (SAFE)
          lkt_fload_safe(af[mm][kk], p, lda, sc, short(sm - mm * 16), short(16));
        else
          lkt_fload(af[mm][kk], p, lda, sc);
      }
    LKT_UNROLL
    for (short nb = 0; nb < NB; nb++) {
      lkt_hfrag bf[2][TN];
      LKT_UNROLL
      for (short kk = 0; kk < 2; kk++)
        LKT_UNROLL
        for (short nn = 0; nn < TN; nn++) lkt_fload_w12(bf[kk][nn], w.hi, w.lo, K, n0 + nb * nboff + nn * 16, k0 + kk * 16, sc);
      LKT_UNROLL
      for (short mm = 0; mm < TM; mm++)
        LKT_UNROLL
        for (short nn = 0; nn < TN; nn += 2)
          LKT_UNROLL
          for (short kk = 0; kk < 2; kk++)
            lkt_fmma<true, false>(C[nb][mm][nn], C[nb][mm][nn + 1], af[mm][kk], bf[kk][nn], bf[kk][nn + 1]);
    }
  }
}

// The corrections of the lane's output columns, into the float accumulators (rows < sm).
template <short TM, short TN, short NB>
inline void lkt_w12_corrections(thread lkt_ffrag (&C)[NB][TM][TN], const device half* A, int lda,
                                thread const LktW12& w, uint n0, uint nboff, short2 sc, short sm) {
  LKT_UNROLL
  for (short nb = 0; nb < NB; nb++)
    LKT_UNROLL
    for (short nn = 0; nn < TN; nn++)
      LKT_UNROLL
      for (short j = 0; j < 4; j++) {
        const uint n = n0 + nb * nboff + nn * 16 + uint(sc.x) + uint(j);
        for (uint e = w.rowptr[n], e1 = w.rowptr[n + 1]; e < e1; ++e) {
          const uint col = uint(w.cols[e]);
          const float d = float(w.delta[e]);
          LKT_UNROLL
          for (short mm = 0; mm < TM; mm++)
            LKT_UNROLL
            for (short i = 0; i < 2; i++) {
              const short r = mm * 16 + sc.y + i * 8;
              if (r < sm) C[nb][mm][nn][i * 4 + j] += float(A[r * lda + col]) * d;
            }
        }
      }
}

template <int BM, int BN, int WM, int WN, int BK, bool SWIGLU>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void lk_f16t_gemm_w12_nax(
    const device half* A [[buffer(0)]], const device uchar* hi [[buffer(1)]], const device uchar* lo [[buffer(2)]],
    const device uint* rowptr [[buffer(3)]], const device ushort* cols [[buffer(4)]],
    const device half* delta [[buffer(5)]], device half* D [[buffer(6)]], const device half* R [[buffer(7)]],
    const constant LkF16tGemmParams* p [[buffer(8)]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short SM = BM / WM, SN = BN / WN, TM = SM / 16, TN = SN / 16, NB = SWIGLU ? 2 : 1;
  const int2 t = lkt_tile(tid, p->swizzle_log);
  if (p->tiles_n <= t.x || p->tiles_m <= t.y) return;
  const int row0 = t.y * BM + SM * (sg / WN), col0 = t.x * BN + SN * (sg % WN);
  const short sm = short(clamp(p->M - row0, -1, int(SM)));
  const short2 sc = lkt_coord(lane);
  const device half* Ab = A + size_t(max(row0, 0)) * p->lda;
  const LktW12 w{hi, lo, rowptr, cols, delta};
  lkt_ffrag C[NB][TM][TN];
  LKT_UNROLL
  for (short nb = 0; nb < NB; nb++)
    LKT_UNROLL
    for (short mm = 0; mm < TM; mm++)
      LKT_UNROLL
      for (short nn = 0; nn < TN; nn++) C[nb][mm][nn] = 0.0f;
  const uint nboff = uint(p->N);
  if (sm == SM)
    lkt_w12_kloop<TM, TN, NB, false>(C, Ab, p->lda, w, uint(p->K), uint(col0), nboff, sc, sm, BK);
  else
    lkt_w12_kloop<TM, TN, NB, true>(C, Ab, p->lda, w, uint(p->K), uint(col0), nboff, sc, sm, BK);
  if (sm <= 0) return;
  lkt_w12_corrections<TM, TN, NB>(C, Ab, p->lda, w, uint(col0), nboff, sc, sm);
  LKT_UNROLL
  for (short mm = 0; mm < TM; mm++)
    LKT_UNROLL
    for (short nn = 0; nn < TN; nn++)
      LKT_UNROLL
      for (short i = 0; i < 8; i++) {
        const short r = mm * 16 + sc.y + (i >> 2) * 8, c = nn * 16 + sc.x + (i & 3);
        if (r >= sm) continue;
        const int row = row0 + r, col = col0 + c;
        float v;
        if (SWIGLU) {
          v = lkt_silu_mul(C[0][mm][nn][i], C[NB - 1][mm][nn][i]);
        } else {
          v = C[0][mm][nn][i];
          if (p->has_res) v = v + float(R[size_t(row) * p->ldr + col]);
        }
        D[size_t(row) * p->ldd + col] = half(v);
      }
}

#define LKT_GEMM_W12_NAX(name, BM, BN, WM, WN, BK, SW)                                                             \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_w12_nax<BM, BN, WM, WN, BK, SW>(                       \
      const device half*, const device uchar*, const device uchar*, const device uint*, const device ushort*,       \
      const device half*, device half*, const device half*, const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_W12_NAX("lk_f16t_gemm_w12_nax_64x128", 64, 128, 2, 4, 512, false)
LKT_GEMM_W12_NAX("lk_f16t_gemm_w12_nax_64x64", 64, 64, 2, 2, 512, false)
LKT_GEMM_W12_NAX("lk_f16t_gemm_swiglu_w12_nax_64x128", 64, 128, 2, 4, 512, true)
LKT_GEMM_W12_NAX("lk_f16t_gemm_swiglu_w12_nax_64x64", 64, 64, 2, 2, 512, true)

// ---- tensor-op GEMMs on 8-bit weights (MLX affine int8, group 64; the Llama 3 8-bit port, B11; Apple10+ only) -------
// lk_f16t_gemm_w12_nax with an int8 B loader: lane rows n, n + 8, 4 consecutive k (one u32 of q) and the row's group
// scale / bias: w = half(fma(s, q, b)), dequant_q8's value (every M > 1 path computes x @ f16(w)^T). No corrections.
// Needs N % BN == 0 and K % 32 == 0 (the host falls back otherwise).
struct LktQ8 {
  const device uchar* q;
  const device half* sc;
  const device half* bi;
};

// BITS = 4 (the 4-bit port): q packed u8[N, K / 2]; the lane's 4 consecutive k = one ushort of nibbles. HD (4-bit
// only, f16.q8_half_dequant): nibbles -> half exactly ((v | 0x6400) - 1024 on 0x000f000f lanes) + one half fma (the
// same f16 weight: test_half_dequant_bit_exact_q4).
template <int BITS = 8, bool HD = false>
// BITS = 80 (Q8_0, the GGUF ports): signed int8, one scale per 32 k, no bias: half(d * q) (HD: q -> half exactly via
// (q ^ 0x80) | 0x6400 - 1152, then one half multiply: the same rounded product).
inline void lkt_fload_q8(thread lkt_hfrag& f, thread const LktQ8& w, uint K, uint n0, uint k0, short2 sc) {
  const uint G = K / ((BITS == 80 || BITS == 88 || BITS == 84) ? 32 : 64);
  LKT_UNROLL
  for (short i = 0; i < 2; i++) {
    const uint n = n0 + uint(sc.y) + uint(i) * 8, k = k0 + uint(sc.x);
    if (BITS == 88 || BITS == 84) {  // MX (lk_mx.h): 4 values k .. k + 3, exact f16(w) (float product, one rounding)
      const half4 raw = BITS == 88 ? lk_mx8_raw4(*reinterpret_cast<const device uint*>(w.q + size_t(n) * K + k))
                                   : lk_mx4_raw4(uint(*reinterpret_cast<const device ushort*>(w.q + size_t(n) * (K / 2) + k / 2)));
      const half4 h = lk_mx_w4(raw, lk_mx_scale(reinterpret_cast<const device uchar*>(w.sc)[size_t(n) * G + k / 32], BITS));
      LKT_UNROLL
      for (short j = 0; j < 4; j++) f[i * 4 + j] = h[j];
      continue;
    }
    if (BITS == 41 || BITS == 61) {  // Q4_K / Q6_K: 4 values k .. k + 3, w in float from the exact scales, one rounding
      const uint v = uint(*reinterpret_cast<const device ushort*>(w.q + size_t(n) * (K / 2) + k / 2));
      float4 fv = float4(v & 0xfu, (v >> 4) & 0xfu, (v >> 8) & 0xfu, v >> 12);
      if (BITS == 41) {
        const float2 so = lk_q4k_so(reinterpret_cast<const device uchar*>(w.sc) + size_t(n) * lk_q4k_meta_row(K), k);
        fv = fma(so.x, fv, -so.y);
      } else {
        const uint hb = reinterpret_cast<const device uchar*>(w.sc)[size_t(n) * (K / 4) + k / 4];
        fv = lk_q6k_s(reinterpret_cast<const device uchar*>(w.bi) + size_t(n) * (K / 256) * 20, k) *
            (fv + 16.0f * float4(hb & 3u, (hb >> 2) & 3u, (hb >> 4) & 3u, hb >> 6) - 32.0f);
      }
      const half4 h = half4(fv);
      LKT_UNROLL
      for (short j = 0; j < 4; j++) f[i * 4 + j] = h[j];
      continue;
    }
    if (BITS == 80) {
      const uint v = *reinterpret_cast<const device uint*>(w.q + size_t(n) * K + k);
      const half s = w.sc[size_t(n) * G + k / 32];
      half4 h;
      if (HD) {
        const uint u = v ^ 0x80808080u;
        const half2 e = as_type<half2>((u & 0x00ff00ffu) | 0x64006400u) - half2(1152.0h);         // bytes 0, 2
        const half2 o = as_type<half2>(((u >> 8) & 0x00ff00ffu) | 0x64006400u) - half2(1152.0h);  // bytes 1, 3
        h = half4(s) * half4(e.x, o.x, e.y, o.y);
      } else {
        h = half4(float(s) * float4(as_type<char4>(v)));
      }
      LKT_UNROLL
      for (short j = 0; j < 4; j++) f[i * 4 + j] = h[j];
      continue;
    }
    if (BITS == 4 && HD) {
      const uint v = uint(*reinterpret_cast<const device ushort*>(w.q + size_t(n) * (K / 2) + k / 2));
      const uint p = (v & 0xfu) | ((v & 0xf0u) << 12);          // values 0, 1 in the two half lanes
      const uint r = ((v >> 8) & 0xfu) | ((v & 0xf000u) << 4);  // values 2, 3
      const half2 a = as_type<half2>(p | 0x64006400u) - half2(1024.0h);
      const half2 c = as_type<half2>(r | 0x64006400u) - half2(1024.0h);
      const size_t gi = size_t(n) * G + k / 64;
      const half4 h = fma(half4(w.sc[gi]), half4(a.x, a.y, c.x, c.y), half4(w.bi[gi]));
      LKT_UNROLL
      for (short j = 0; j < 4; j++) f[i * 4 + j] = h[j];
      continue;
    }
    float4 qv;
    if (BITS == 4) {
      const uint v = uint(*reinterpret_cast<const device ushort*>(w.q + size_t(n) * (K / 2) + k / 2));
      qv = float4(v & 0xfu, (v >> 4) & 0xfu, (v >> 8) & 0xfu, v >> 12);
    } else {
      qv = float4(as_type<uchar4>(*reinterpret_cast<const device uint*>(w.q + size_t(n) * K + k)));
    }
    const size_t gi = size_t(n) * G + k / 64;
    const float s = float(w.sc[gi]), b = float(w.bi[gi]);
    const half4 h = half4(fma(s, qv, b));
    LKT_UNROLL
    for (short j = 0; j < 4; j++) f[i * 4 + j] = h[j];
  }
}

template <short TM, short TN, short NB, bool SAFE, int BITS = 8, bool HD = false>
inline void lkt_q8_kloop(thread lkt_ffrag (&C)[NB][TM][TN], const device half* A, int lda, thread const LktQ8& w,
                         uint K, uint n0, uint nboff, short2 sc, short sm, int BK) {
  const int per_barrier = BK / LKT_SK, steps = int(K) / LKT_SK;
  LKT_NO_UNROLL
  for (int s = 0; s < steps; s++) {
    if (s % per_barrier == 0) threadgroup_barrier(mem_flags::mem_none);
    const uint k0 = uint(s) * LKT_SK;
    lkt_hfrag af[TM][2];
    LKT_UNROLL
    for (short mm = 0; mm < TM; mm++)
      LKT_UNROLL
      for (short kk = 0; kk < 2; kk++) {
        const device half* p = A + (mm * 16) * lda + k0 + kk * 16;
        if (SAFE)
          lkt_fload_safe(af[mm][kk], p, lda, sc, short(sm - mm * 16), short(16));
        else
          lkt_fload(af[mm][kk], p, lda, sc);
      }
    LKT_UNROLL
    for (short nb = 0; nb < NB; nb++) {
      lkt_hfrag bf[2][TN];
      LKT_UNROLL
      for (short kk = 0; kk < 2; kk++)
        LKT_UNROLL
        for (short nn = 0; nn < TN; nn++) lkt_fload_q8<BITS, HD>(bf[kk][nn], w, K, n0 + nb * nboff + nn * 16, k0 + kk * 16, sc);
      LKT_UNROLL
      for (short mm = 0; mm < TM; mm++)
        LKT_UNROLL
        for (short nn = 0; nn < TN; nn += 2)
          LKT_UNROLL
          for (short kk = 0; kk < 2; kk++)
            lkt_fmma<true, false>(C[nb][mm][nn], C[nb][mm][nn + 1], af[mm][kk], bf[kk][nn], bf[kk][nn + 1]);
    }
  }
}

template <int BM, int BN, int WM, int WN, int BK, bool SWIGLU, typename OT = half, int BITS = 8, bool HD = false>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void lk_f16t_gemm_q8_nax(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* scl [[buffer(2)]],
    const device half* bia [[buffer(3)]], device OT* D [[buffer(4)]], const device half* R [[buffer(5)]],
    const constant LkF16tGemmParams* p [[buffer(6)]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short SM = BM / WM, SN = BN / WN, TM = SM / 16, TN = SN / 16, NB = SWIGLU ? 2 : 1;
  const int2 t = lkt_tile(tid, p->swizzle_log);
  if (p->tiles_n <= t.x || p->tiles_m <= t.y) return;
  const int row0 = t.y * BM + SM * (sg / WN), col0 = t.x * BN + SN * (sg % WN);
  const short sm = short(clamp(p->M - row0, -1, int(SM)));
  const short2 sc = lkt_coord(lane);
  const device half* Ab = A + size_t(max(row0, 0)) * p->lda;
  const LktQ8 w{q, scl, bia};
  lkt_ffrag C[NB][TM][TN];
  LKT_UNROLL
  for (short nb = 0; nb < NB; nb++)
    LKT_UNROLL
    for (short mm = 0; mm < TM; mm++)
      LKT_UNROLL
      for (short nn = 0; nn < TN; nn++) C[nb][mm][nn] = 0.0f;
  const uint nboff = uint(p->N);
  if (sm == SM)
    lkt_q8_kloop<TM, TN, NB, false, BITS, HD>(C, Ab, p->lda, w, uint(p->K), uint(col0), nboff, sc, sm, BK);
  else
    lkt_q8_kloop<TM, TN, NB, true, BITS, HD>(C, Ab, p->lda, w, uint(p->K), uint(col0), nboff, sc, sm, BK);
  if (sm <= 0) return;
  LKT_UNROLL
  for (short mm = 0; mm < TM; mm++)
    LKT_UNROLL
    for (short nn = 0; nn < TN; nn++)
      LKT_UNROLL
      for (short i = 0; i < 8; i++) {
        const short r = mm * 16 + sc.y + (i >> 2) * 8, c = nn * 16 + sc.x + (i & 3);
        if (r >= sm) continue;
        const int row = row0 + r, col = col0 + c;
        float v;
        if (SWIGLU) {
          v = lkt_silu_mul(C[0][mm][nn][i], C[NB - 1][mm][nn][i]);
        } else {
          v = C[0][mm][nn][i];
          if (p->has_res) v = v + float(R[size_t(row) * p->ldr + col]);
        }
        D[size_t(row) * p->ldd + col] = OT(v);
      }
}

// ---- gate-up paired SwiGLU tensor GEMM (Apple10+; 2026-11-18, the 4-bit iPhone prefill) -------------------------
// out [M, N] = silu(A W_g^T) * (A W_u^T) for the [gate ; up] weights ([2N, K] rows, as the q8 / q4 ops store them),
// without the split path's float [M, 2N] intermediate and its second kernel, and without the fused kernel's two
// accumulator sets per simdgroup: a 64 x 128 tile covers 64 output columns; simdgroups 0-1 of a row (wn < 2) load
// the gate rows j0 .. j0 + 63, simdgroups 2-3 the up rows N + j0 .. (one accumulator set each, like the plain kernel).
// Epilogue: the gate half goes through threadgroup memory (64 x 64 float = 16 KB); the up half computes
// silu(g) * u in float (one rounding, as the fused / split paths) and writes half. N % 64 == 0, K % 32 == 0.
template <int BITS = 8, bool HD = false, int BM = 64, int WM = 2, int SN = 32>
[[kernel, max_total_threads_per_threadgroup(256)]] void lk_f16t_gemm_gu_q8_nax(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* scl [[buffer(2)]],
    const device half* bia [[buffer(3)]], device half* D [[buffer(4)]], const device half* R [[buffer(5)]],
    const constant LkF16tGemmParams* p [[buffer(6)]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short WN = 4, SM = BM / WM, TM = SM / 16, TN = SN / 16, GC = 2 * SN;  // GC output columns per tile
  threadgroup float G[BM][GC];
  const int2 t = lkt_tile(tid, p->swizzle_log);
  if (p->tiles_n <= t.x || p->tiles_m <= t.y) return;
  const short wm = short(sg / WN), wn = short(sg % WN);
  const int row0 = t.y * BM + SM * wm;
  const short ct0 = short(SN * wn);  // the simdgroup's first tile column: < GC gate, >= GC up
  const bool gate = ct0 < GC;
  const uint wrow0 = uint(t.x * GC + (gate ? ct0 : ct0 - GC)) + (gate ? 0u : uint(p->N));
  const short sm = short(clamp(p->M - row0, -1, int(SM)));
  const short2 sc = lkt_coord(lane);
  const device half* Ab = A + size_t(max(min(row0, p->M - 1), 0)) * p->lda;
  const LktQ8 w{q, scl, bia};
  lkt_ffrag C[1][TM][TN];
  LKT_UNROLL
  for (short mm = 0; mm < TM; mm++)
    LKT_UNROLL
    for (short nn = 0; nn < TN; nn++) C[0][mm][nn] = 0.0f;
  if (sm == SM)
    lkt_q8_kloop<TM, TN, 1, false, BITS, HD>(C, Ab, p->lda, w, uint(p->K), wrow0, 0u, sc, sm, 512);
  else
    lkt_q8_kloop<TM, TN, 1, true, BITS, HD>(C, Ab, p->lda, w, uint(p->K), wrow0, 0u, sc, max(sm, short(0)), 512);
  if (gate) {
    LKT_UNROLL
    for (short mm = 0; mm < TM; mm++)
      LKT_UNROLL
      for (short nn = 0; nn < TN; nn++)
        LKT_UNROLL
        for (short i = 0; i < 8; i++)
          G[SM * wm + mm * 16 + sc.y + (i >> 2) * 8][ct0 + nn * 16 + sc.x + (i & 3)] = C[0][mm][nn][i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (gate || sm <= 0) return;
  LKT_UNROLL
  for (short mm = 0; mm < TM; mm++)
    LKT_UNROLL
    for (short nn = 0; nn < TN; nn++)
      LKT_UNROLL
      for (short i = 0; i < 8; i++) {
        const short r = mm * 16 + sc.y + (i >> 2) * 8, c = short(ct0 - GC + nn * 16 + sc.x + (i & 3));
        if (r >= sm) continue;
        D[size_t(row0 + r) * p->ldd + t.x * GC + c] = half(lkt_silu_mul(G[SM * wm + r][c], C[0][mm][nn][i]));
      }
}
template [[host_name("lk_f16t_gemm_gu_q8_nax")]] [[kernel]] decltype(lk_f16t_gemm_gu_q8_nax<8>) lk_f16t_gemm_gu_q8_nax<8>;
template [[host_name("lk_f16t_gemm_gu_q4_nax")]] [[kernel]] decltype(lk_f16t_gemm_gu_q8_nax<4>) lk_f16t_gemm_gu_q8_nax<4>;
template [[host_name("lk_f16t_gemm_gu_q4_nax_hd")]] [[kernel]] decltype(lk_f16t_gemm_gu_q8_nax<4, true>) lk_f16t_gemm_gu_q8_nax<4, true>;
template [[host_name("lk_f16t_gemm_gu_q4_nax_16_hd")]] [[kernel]] decltype(lk_f16t_gemm_gu_q8_nax<4, true, 16, 1>) lk_f16t_gemm_gu_q8_nax<4, true, 16, 1>;
template [[host_name("lk_f16t_gemm_gu_q4_nax_16")]] [[kernel]] decltype(lk_f16t_gemm_gu_q8_nax<4, false, 16, 1>) lk_f16t_gemm_gu_q8_nax<4, false, 16, 1>;
template [[host_name("lk_f16t_gemm_gu_q4_nax_16n32_hd")]] [[kernel]] decltype(lk_f16t_gemm_gu_q8_nax<4, true, 16, 1, 16>) lk_f16t_gemm_gu_q8_nax<4, true, 16, 1, 16>;
template [[host_name("lk_f16t_gemm_gu_q4_nax_16n32")]] [[kernel]] decltype(lk_f16t_gemm_gu_q8_nax<4, false, 16, 1, 16>) lk_f16t_gemm_gu_q8_nax<4, false, 16, 1, 16>;
// Q8_0 (BITS 80, the GGUF ports): lk_f16t_gemm_gu_q80_nax[_16][_hd]
template [[host_name("lk_f16t_gemm_gu_q80_nax")]] [[kernel]] decltype(lk_f16t_gemm_gu_q8_nax<80>) lk_f16t_gemm_gu_q8_nax<80>;
template [[host_name("lk_f16t_gemm_gu_q80_nax_hd")]] [[kernel]] decltype(lk_f16t_gemm_gu_q8_nax<80, true>) lk_f16t_gemm_gu_q8_nax<80, true>;
template [[host_name("lk_f16t_gemm_gu_q80_nax_16")]] [[kernel]] decltype(lk_f16t_gemm_gu_q8_nax<80, false, 16, 1>) lk_f16t_gemm_gu_q8_nax<80, false, 16, 1>;
template [[host_name("lk_f16t_gemm_gu_q80_nax_16_hd")]] [[kernel]] decltype(lk_f16t_gemm_gu_q8_nax<80, true, 16, 1>) lk_f16t_gemm_gu_q8_nax<80, true, 16, 1>;

#define LKT_GEMM_Q8_NAX(name, BM, BN, WM, WN, BK, SW)                                                              \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_q8_nax<BM, BN, WM, WN, BK, SW>(                        \
      const device half*, const device uchar*, const device half*, const device half*, device half*,                \
      const device half*, const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_Q8_NAX("lk_f16t_gemm_q8_nax_64x128", 64, 128, 2, 4, 512, false)
LKT_GEMM_Q8_NAX("lk_f16t_gemm_q8_nax_64x64", 64, 64, 2, 2, 512, false)
LKT_GEMM_Q8_NAX("lk_f16t_gemm_swiglu_q8_nax_64x128", 64, 128, 2, 4, 512, true)
LKT_GEMM_Q8_NAX("lk_f16t_gemm_swiglu_q8_nax_64x64", 64, 64, 2, 2, 512, true)
// float output, no residual (the split SwiGLU: one GEMM over the [gate ; up] rows + lk_f16o_swiglu_rows)
template [[host_name("lk_f16t_gemm_q8_nax_64x128_f32")]] [[kernel]] void lk_f16t_gemm_q8_nax<64, 128, 2, 4, 512, false, float>(
    const device half*, const device uchar*, const device half*, const device half*, device float*, const device half*,
    const constant LkF16tGemmParams*, ushort, ushort, uint3);
template [[host_name("lk_f16t_gemm_q8_nax_64x64_f32")]] [[kernel]] void lk_f16t_gemm_q8_nax<64, 64, 2, 2, 512, false, float>(
    const device half*, const device uchar*, const device half*, const device half*, device float*, const device half*,
    const constant LkF16tGemmParams*, ushort, ushort, uint3);
// 4-bit (the 4-bit port): lk_f16t_gemm[_swiglu]_q4_nax_*
#define LKT_GEMM_Q4_NAX(name, BM, BN, WM, WN, BK, SW, OT)                                                          \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_q8_nax<BM, BN, WM, WN, BK, SW, OT, 4>(                  \
      const device half*, const device uchar*, const device half*, const device half*, device OT*,                  \
      const device half*, const constant LkF16tGemmParams*, ushort, ushort, uint3);                                 \
  template [[host_name(name "_hd")]] [[kernel]] void lk_f16t_gemm_q8_nax<BM, BN, WM, WN, BK, SW, OT, 4, true>(      \
      const device half*, const device uchar*, const device half*, const device half*, device OT*,                  \
      const device half*, const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_Q4_NAX("lk_f16t_gemm_q4_nax_64x128", 64, 128, 2, 4, 512, false, half)
LKT_GEMM_Q4_NAX("lk_f16t_gemm_q4_nax_64x64", 64, 64, 2, 2, 512, false, half)
LKT_GEMM_Q4_NAX("lk_f16t_gemm_swiglu_q4_nax_64x128", 64, 128, 2, 4, 512, true, half)
LKT_GEMM_Q4_NAX("lk_f16t_gemm_swiglu_q4_nax_64x64", 64, 64, 2, 2, 512, true, half)
LKT_GEMM_Q4_NAX("lk_f16t_gemm_q4_nax_64x128_f32", 64, 128, 2, 4, 512, false, float)
LKT_GEMM_Q4_NAX("lk_f16t_gemm_q4_nax_64x64_f32", 64, 64, 2, 2, 512, false, float)
// small-M tiles (2026-11-18, iPhone prefill 16 vs MLX main: its qmm_nax runs 32-row tiles at M <= 32)
LKT_GEMM_Q4_NAX("lk_f16t_gemm_q4_nax_16x64", 16, 64, 1, 2, 512, false, half)
LKT_GEMM_Q4_NAX("lk_f16t_gemm_q4_nax_32x64", 32, 64, 2, 2, 512, false, half)
LKT_GEMM_Q4_NAX("lk_f16t_gemm_q4_nax_16x32", 16, 32, 1, 1, 512, false, half)
// Q4_K / Q6_K (BITS 41 / 61, the GGUF Q4_K_M port): lk_f16t_gemm[_swiglu]_q4k_nax_* / _q6k_nax_*
#define LKT_GEMM_QK_NAX(name, BM, BN, WM, WN, BK, SW, OT, B)                                                       \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_q8_nax<BM, BN, WM, WN, BK, SW, OT, B>(                  \
      const device half*, const device uchar*, const device half*, const device half*, device OT*,                  \
      const device half*, const constant LkF16tGemmParams*, ushort, ushort, uint3);
#define LKT_GEMM_QK_NAX_ALL(P, B)                                                                                    \
  LKT_GEMM_QK_NAX("lk_f16t_gemm_" P "_nax_64x128", 64, 128, 2, 4, 512, false, half, B)                               \
  LKT_GEMM_QK_NAX("lk_f16t_gemm_" P "_nax_64x64", 64, 64, 2, 2, 512, false, half, B)                                 \
  LKT_GEMM_QK_NAX("lk_f16t_gemm_swiglu_" P "_nax_64x128", 64, 128, 2, 4, 512, true, half, B)                         \
  LKT_GEMM_QK_NAX("lk_f16t_gemm_swiglu_" P "_nax_64x64", 64, 64, 2, 2, 512, true, half, B)                           \
  LKT_GEMM_QK_NAX("lk_f16t_gemm_" P "_nax_64x128_f32", 64, 128, 2, 4, 512, false, float, B)                          \
  LKT_GEMM_QK_NAX("lk_f16t_gemm_" P "_nax_64x64_f32", 64, 64, 2, 2, 512, false, float, B)                            \
  LKT_GEMM_QK_NAX("lk_f16t_gemm_" P "_nax_16x64", 16, 64, 1, 2, 512, false, half, B)
LKT_GEMM_QK_NAX_ALL("q4k", 41)
LKT_GEMM_QK_NAX_ALL("mx8", 88)  // MX (the MX ports G / H): the same tiles, lk_mx.h loaders
LKT_GEMM_QK_NAX_ALL("mx4", 84)
LKT_GEMM_QK_NAX_ALL("q6k", 61)
template [[host_name("lk_f16t_gemm_gu_q4k_nax")]] [[kernel]] decltype(lk_f16t_gemm_gu_q8_nax<41>) lk_f16t_gemm_gu_q8_nax<41>;
template [[host_name("lk_f16t_gemm_gu_q4k_nax_16")]] [[kernel]] decltype(lk_f16t_gemm_gu_q8_nax<41, false, 16, 1>) lk_f16t_gemm_gu_q8_nax<41, false, 16, 1>;
template [[host_name("lk_f16t_gemm_gu_q6k_nax")]] [[kernel]] decltype(lk_f16t_gemm_gu_q8_nax<61>) lk_f16t_gemm_gu_q8_nax<61>;
template [[host_name("lk_f16t_gemm_gu_mx8_nax")]] [[kernel]] decltype(lk_f16t_gemm_gu_q8_nax<88>) lk_f16t_gemm_gu_q8_nax<88>;
template [[host_name("lk_f16t_gemm_gu_mx8_nax_16")]] [[kernel]] decltype(lk_f16t_gemm_gu_q8_nax<88, false, 16, 1>) lk_f16t_gemm_gu_q8_nax<88, false, 16, 1>;
template [[host_name("lk_f16t_gemm_gu_mx4_nax")]] [[kernel]] decltype(lk_f16t_gemm_gu_q8_nax<84>) lk_f16t_gemm_gu_q8_nax<84>;
template [[host_name("lk_f16t_gemm_gu_mx4_nax_16")]] [[kernel]] decltype(lk_f16t_gemm_gu_q8_nax<84, false, 16, 1>) lk_f16t_gemm_gu_q8_nax<84, false, 16, 1>;
template [[host_name("lk_f16t_gemm_gu_q6k_nax_16")]] [[kernel]] decltype(lk_f16t_gemm_gu_q8_nax<61, false, 16, 1>) lk_f16t_gemm_gu_q8_nax<61, false, 16, 1>;
// Q8_0 (BITS 80, the GGUF ports): lk_f16t_gemm[_swiglu]_q80_nax_*[_hd]
#define LKT_GEMM_Q80_NAX(name, BM, BN, WM, WN, BK, SW, OT)                                                         \
  template [[host_name(name)]] [[kernel]] void lk_f16t_gemm_q8_nax<BM, BN, WM, WN, BK, SW, OT, 80>(                 \
      const device half*, const device uchar*, const device half*, const device half*, device OT*,                  \
      const device half*, const constant LkF16tGemmParams*, ushort, ushort, uint3);                                 \
  template [[host_name(name "_hd")]] [[kernel]] void lk_f16t_gemm_q8_nax<BM, BN, WM, WN, BK, SW, OT, 80, true>(     \
      const device half*, const device uchar*, const device half*, const device half*, device OT*,                  \
      const device half*, const constant LkF16tGemmParams*, ushort, ushort, uint3);
LKT_GEMM_Q80_NAX("lk_f16t_gemm_q80_nax_64x128", 64, 128, 2, 4, 512, false, half)
LKT_GEMM_Q80_NAX("lk_f16t_gemm_q80_nax_64x64", 64, 64, 2, 2, 512, false, half)
LKT_GEMM_Q80_NAX("lk_f16t_gemm_swiglu_q80_nax_64x128", 64, 128, 2, 4, 512, true, half)
LKT_GEMM_Q80_NAX("lk_f16t_gemm_swiglu_q80_nax_64x64", 64, 64, 2, 2, 512, true, half)
LKT_GEMM_Q80_NAX("lk_f16t_gemm_q80_nax_64x128_f32", 64, 128, 2, 4, 512, false, float)
LKT_GEMM_Q80_NAX("lk_f16t_gemm_q80_nax_64x64_f32", 64, 64, 2, 2, 512, false, float)
LKT_GEMM_Q80_NAX("lk_f16t_gemm_q80_nax_16x64", 16, 64, 1, 2, 512, false, half)
LKT_GEMM_Q80_NAX("lk_f16t_gemm_q80_nax_16x32", 16, 32, 1, 1, 512, false, half)

// ---- encoder windowed attention on tensor ops (Apple10+; 2026-11-10) -------------------------------------------------
// lk_f16o_attn_window's contract (packed qkv [s, 3 * heads * HD] = q | k | v, out [s, heads * HD], non-causal within
// windows of `window` rows) with lk_f16t_attn_gqa_nax's inner loop: 16 query rows per simdgroup, S = Q K^T and O += P V
// on matmul2d, softmax in registers, P rounded to half. Grid (windows * qblocks of 16 * nsg rows, heads).
struct LktWindowParams {
  uint s, heads, window, qblocks;
  float scale;
};

// V bits (2026-12-11, iPhone qwattnc 32-130 rows x1.13-1.45 vs MLX; research: MLX attention_nax loads interior K / V
// tiles unguarded (align_K) with vector reads, our GQA kernel's V 16 / 8 won the same way; this kernel guarded every
// scalar load): 16 = full key blocks + full query blocks with 2 vector loads per fragment (no bounds test), 8 =
// relaxed_precision matmul2d (MLX's attention numerics), 32 = half4 output stores. 64 = folded scale + lazy rescale,
// 128 = per-block K / V pointer advance (2026-12-11: the GQA kernel's V 4 / 2 / 1). 256 = two-phase short window
// (2026-12-11, iPhone qwattnc 103 x1.13 after the concat fix: one 103-row window = 4 serial key blocks per simdgroup,
// each load -> QK -> online softmax -> rescale -> PV; more threadgroups never shortened it): windows of <= 128 keys
// keep all 8 score fragments in registers: every QK first (independent MMAs), one max / exp2 / sum, every PV;
// no running max, no O rescale (the two-pass form when the keys fit on chip).
template <int HD, int V = 0>
[[kernel]] void lk_f16t_attn_window_nax(const device half* qkv [[buffer(0)]], device half* out [[buffer(1)]],
                                        constant LktWindowParams& p [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                                        ushort lane [[thread_index_in_simdgroup]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort nsg [[simdgroups_per_threadgroup]]) {
  constexpr int NC = HD / 16;
  const uint w = tg.x / p.qblocks, qb = tg.x % p.qblocks, h = tg.y;
  const uint w0 = w * p.window, w1 = min(p.s, w0 + p.window);
  const uint r0 = w0 + (qb * nsg + sg) * 16;
  if (r0 >= w1 || h >= p.heads) return;
  const int d = int(p.heads) * HD, ld = 3 * d;
  const short2 sc = lkt_coord(lane);
  const float qs = p.scale * M_LOG2E_F;
  const device half* qb_ = qkv + size_t(r0) * ld + h * HD;
  const device half* kb = qkv + d + h * HD;
  const device half* vb = qkv + 2 * d + h * HD;
  const short qrows = short(min(16u, w1 - r0));
  lkt_hfrag Qf[NC];
  lkt_ffrag Of[NC];
  LKT_UNROLL
  for (short c = 0; c < NC; c++) {
    if ((V & 16) && qrows == 16)
      lkt_fload4(Qf[c], qb_ + c * 16, ld, sc);
    else
      lkt_fload_safe(Qf[c], qb_ + c * 16, ld, sc, qrows, short(16));
    Of[c] = lkt_ffrag(0.0f);
  }
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
  const device half* kp = kb + size_t(w0) * ld;
  const device half* vp = vb + size_t(w0) * ld;
  const bool two = (V & 256) && w1 - w0 <= 128;
  if (V & 256) {
    if (two) {
      const uint nk = w1 - w0;
      lkt_ffrag S[8];
      LKT_UNROLL
      for (short b = 0; b < 4; b++) {
        S[2 * b] = lkt_ffrag(0.0f);
        S[2 * b + 1] = lkt_ffrag(0.0f);
        const uint k0 = w0 + 32 * b;
        if (k0 >= w1) continue;
        const device half* kk = kb + size_t(k0) * ld;
        const short kr0 = short(min(16u, w1 - k0)), kr1 = short(w1 > k0 + 16 ? min(16u, w1 - k0 - 16) : 0u);
        const bool edge = k0 + 32 > w1;
        LKT_UNROLL
        for (short c = 0; c < NC; c++) {
          lkt_hfrag b0, b1;
          if (!edge) {
            lkt_fload4(b0, kk + c * 16, ld, sc);
            lkt_fload4(b1, kk + 16 * ld + c * 16, ld, sc);
          } else {
            lkt_fload_safe(b0, kk + c * 16, ld, sc, kr0, short(16));
            lkt_fload_safe(b1, kk + 16 * ld + c * 16, ld, sc, kr1, short(16));
          }
          lkt_fmma<true, (V & 8) != 0>(S[2 * b], S[2 * b + 1], Qf[c], b0, b1);
        }
      }
      LKT_UNROLL
      for (short i = 0; i < 2; i++) {
        float rmax = -INFINITY;
        LKT_UNROLL
        for (short b = 0; b < 4; b++)
          LKT_UNROLL
          for (short j = 0; j < 4; j++) {
            const uint kc = 32 * b + uint(sc.x + j);
            if (kc >= nk) S[2 * b][i * 4 + j] = -INFINITY;
            if (kc + 16 >= nk) S[2 * b + 1][i * 4 + j] = -INFINITY;
            rmax = max(rmax, max(S[2 * b][i * 4 + j], S[2 * b + 1][i * 4 + j]));
          }
        rmax = max(rmax, simd_shuffle_xor(rmax, ushort(1)));
        rmax = max(rmax, simd_shuffle_xor(rmax, ushort(8)));
        const float mn = rmax * qs;  // raw-score max, scaled once (qs > 0); masked scores: exp2(-inf) = 0
        float ls = 0.0f;
        LKT_UNROLL
        for (short b = 0; b < 4; b++)
          LKT_UNROLL
          for (short j = 0; j < 4; j++) {
            const float a = exp2(fma(S[2 * b][i * 4 + j], qs, -mn)), e = exp2(fma(S[2 * b + 1][i * 4 + j], qs, -mn));
            S[2 * b][i * 4 + j] = a;
            S[2 * b + 1][i * 4 + j] = e;
            ls += a + e;
          }
        l[i] = ls;
      }
      LKT_UNROLL
      for (short b = 0; b < 4; b++) {
        const uint k0 = w0 + 32 * b;
        if (k0 >= w1) continue;
        const device half* vv = vb + size_t(k0) * ld;
        const short kr0 = short(min(16u, w1 - k0)), kr1 = short(w1 > k0 + 16 ? min(16u, w1 - k0 - 16) : 0u);
        const bool edge = k0 + 32 > w1;
        lkt_hfrag P0, P1;
        LKT_UNROLL
        for (short e = 0; e < 8; e++) {
          P0[e] = half(S[2 * b][e]);
          P1[e] = half(S[2 * b + 1][e]);
        }
        LKT_UNROLL
        for (short c2 = 0; c2 < NC; c2 += 2) {
          lkt_hfrag v00, v01, v10, v11;
          if (!edge) {
            lkt_fload4(v00, vv + c2 * 16, ld, sc);
            lkt_fload4(v01, vv + (c2 + 1) * 16, ld, sc);
            lkt_fload4(v10, vv + 16 * ld + c2 * 16, ld, sc);
            lkt_fload4(v11, vv + 16 * ld + (c2 + 1) * 16, ld, sc);
          } else {
            lkt_fload_safe(v00, vv + c2 * 16, ld, sc, kr0, short(16));
            lkt_fload_safe(v01, vv + (c2 + 1) * 16, ld, sc, kr0, short(16));
            lkt_fload_safe(v10, vv + 16 * ld + c2 * 16, ld, sc, kr1, short(16));
            lkt_fload_safe(v11, vv + 16 * ld + (c2 + 1) * 16, ld, sc, kr1, short(16));
          }
          lkt_fmma<false, (V & 8) != 0>(Of[c2], Of[c2 + 1], P0, v00, v01);
          lkt_fmma<false, (V & 8) != 0>(Of[c2], Of[c2 + 1], P1, v10, v11);
        }
      }
    }
  }
  if (!two)
  LKT_NO_UNROLL
  for (uint k0 = w0; k0 < w1; k0 += 32, kp += 32 * ld, vp += 32 * ld) {
    const device half* kk = (V & 128) ? kp : kb + size_t(k0) * ld;
    const device half* vv = (V & 128) ? vp : vb + size_t(k0) * ld;
    const short kr0 = short(min(16u, w1 - k0)), kr1 = short(w1 > k0 + 16 ? min(16u, w1 - k0 - 16) : 0u);
    lkt_ffrag s0 = lkt_ffrag(0.0f), s1 = lkt_ffrag(0.0f);
    const bool edge = k0 + 32 > w1;
    LKT_UNROLL
    for (short c = 0; c < NC; c++) {
      lkt_hfrag b0, b1;
      if ((V & 16) && !edge) {
        lkt_fload4(b0, kk + c * 16, ld, sc);
        lkt_fload4(b1, kk + 16 * ld + c * 16, ld, sc);
      } else {
        lkt_fload_safe(b0, kk + c * 16, ld, sc, kr0, short(16));
        lkt_fload_safe(b1, kk + 16 * ld + c * 16, ld, sc, kr1, short(16));
      }
      lkt_fmma<true, (V & 8) != 0>(s0, s1, Qf[c], b0, b1);
    }
    float corr[2];
    LKT_UNROLL
    for (short i = 0; i < 2; i++) {
      float rmax = -INFINITY;
      LKT_UNROLL
      for (short j = 0; j < 4; j++) {
        float a = (V & 64) ? s0[i * 4 + j] : s0[i * 4 + j] * qs, b = (V & 64) ? s1[i * 4 + j] : s1[i * 4 + j] * qs;
        if (edge) {
          if (k0 + uint(sc.x + j) >= w1) a = -INFINITY;
          if (k0 + 16 + uint(sc.x + j) >= w1) b = -INFINITY;
        }
        s0[i * 4 + j] = a;
        s1[i * 4 + j] = b;
        rmax = max(rmax, max(a, b));
      }
      rmax = max(rmax, simd_shuffle_xor(rmax, ushort(1)));
      rmax = max(rmax, simd_shuffle_xor(rmax, ushort(8)));
      if (V & 64) rmax *= qs;  // raw-score max, scaled once per row (qs > 0)
      float mn = max(m[i], rmax);
      if (V & 64) mn = rmax > m[i] + 8.0f ? mn : m[i];  // lazy: P <= 2^8 stays exact enough in half
      const bool none = mn == -INFINITY;
      corr[i] = none ? 1.0f : exp2(m[i] - mn);
      float ls = 0.0f;
      LKT_UNROLL
      for (short j = 0; j < 4; j++) {
        const float ea = (V & 64) ? fma(s0[i * 4 + j], qs, -mn) : s0[i * 4 + j] - mn;
        const float eb = (V & 64) ? fma(s1[i * 4 + j], qs, -mn) : s1[i * 4 + j] - mn;
        const float a = none ? 0.0f : exp2(ea), b = none ? 0.0f : exp2(eb);
        s0[i * 4 + j] = a;
        s1[i * 4 + j] = b;
        ls += a + b;
      }
      l[i] = l[i] * corr[i] + ls;
      m[i] = mn;
    }
    lkt_hfrag P0, P1;
    LKT_UNROLL
    for (short e = 0; e < 8; e++) {
      P0[e] = half(s0[e]);
      P1[e] = half(s1[e]);
    }
    if (!(V & 64) || simd_any(corr[0] != 1.0f || corr[1] != 1.0f))
    LKT_UNROLL
    for (short c = 0; c < NC; c++)
      LKT_UNROLL
      for (short e = 0; e < 8; e++) Of[c][e] *= corr[e / 4];
    LKT_UNROLL
    for (short c2 = 0; c2 < NC; c2 += 2) {
      lkt_hfrag v00, v01, v10, v11;
      if ((V & 16) && !edge) {
        lkt_fload4(v00, vv + c2 * 16, ld, sc);
        lkt_fload4(v01, vv + (c2 + 1) * 16, ld, sc);
        lkt_fload4(v10, vv + 16 * ld + c2 * 16, ld, sc);
        lkt_fload4(v11, vv + 16 * ld + (c2 + 1) * 16, ld, sc);
      } else {
        lkt_fload_safe(v00, vv + c2 * 16, ld, sc, kr0, short(16));
        lkt_fload_safe(v01, vv + (c2 + 1) * 16, ld, sc, kr0, short(16));
        lkt_fload_safe(v10, vv + 16 * ld + c2 * 16, ld, sc, kr1, short(16));
        lkt_fload_safe(v11, vv + 16 * ld + (c2 + 1) * 16, ld, sc, kr1, short(16));
      }
      lkt_fmma<false, (V & 8) != 0>(Of[c2], Of[c2 + 1], P0, v00, v01);
      lkt_fmma<false, (V & 8) != 0>(Of[c2], Of[c2 + 1], P1, v10, v11);
    }
  }
  device half* ob = out + size_t(r0) * d + h * HD;
  LKT_UNROLL
  for (short i = 0; i < 2; i++) {
    float lt = l[i];
    lt += simd_shuffle_xor(lt, ushort(1));
    lt += simd_shuffle_xor(lt, ushort(8));
    const short row = sc.y + 8 * i;
    if (row >= qrows) continue;
    const float il = 1.0f / lt;
    LKT_UNROLL
    for (short c = 0; c < NC; c++) {
      if (V & 32) {
        *reinterpret_cast<device half4*>(ob + row * d + c * 16 + sc.x) =
            half4(float4(Of[c][i * 4], Of[c][i * 4 + 1], Of[c][i * 4 + 2], Of[c][i * 4 + 3]) * il);
      } else {
        LKT_UNROLL
        for (short j = 0; j < 4; j++) ob[row * d + c * 16 + sc.x + j] = half(Of[c][i * 4 + j] / lt);
      }
    }
  }
}

#define LKT_WIN_V(v)                                                                                                   \
  template [[host_name("lk_f16t_attn_window_nax_v" #v "_hd64")]] [[kernel]] decltype(lk_f16t_attn_window_nax<64, v>)   \
      lk_f16t_attn_window_nax<64, v>;                                                                                  \
  template [[host_name("lk_f16t_attn_window_nax_v" #v "_hd128")]] [[kernel]] decltype(lk_f16t_attn_window_nax<128, v>) \
      lk_f16t_attn_window_nax<128, v>;
LKT_WIN_V(16)
LKT_WIN_V(24)
LKT_WIN_V(48)
LKT_WIN_V(56)
LKT_WIN_V(80)
LKT_WIN_V(208)
LKT_WIN_V(240)
LKT_WIN_V(272)
LKT_WIN_V(304)
LKT_WIN_V(312)
template [[host_name("lk_f16t_attn_window_nax_hd64")]] [[kernel]] decltype(lk_f16t_attn_window_nax<64>) lk_f16t_attn_window_nax<64>;
template [[host_name("lk_f16t_attn_window_nax_hd128")]] [[kernel]] decltype(lk_f16t_attn_window_nax<128>) lk_f16t_attn_window_nax<128>;

// ---- 12-bit tensor-op GEMM with the unpacked B tile shared in threadgroup memory (Apple10+; 2026-11-10) -----------
// lk_f16t_gemm_w12_nax re-unpacks B per 32-row simdgroup block (M / 32 unpacks per weight: +43 % at T = 401). Here the
// threadgroup (BM = 128 rows, 4 x 4 simdgroups) unpacks each 32-wide K step of its B tile [NB][BN][32] once into
// threadgroup memory (double-buffered, one barrier per step) and all its row simdgroups read their fragments from there:
// M / 128 unpacks per weight. Corrections and epilogue as lk_f16t_gemm_w12_nax. Needs N % 128 == 0, K % 32 == 0.
constant constexpr short LKT_BLD = 40;  // B tile row stride in threadgroup memory (32 + 8 halves)

inline void lkt_fload_tg(thread lkt_hfrag& f, const threadgroup half* src, short2 sc) {
  src += sc.y * LKT_BLD + sc.x;
  LKT_UNROLL
  for (short i = 0; i < 2; i++)
    LKT_UNROLL
    for (short j = 0; j < 4; j++) f[i * 4 + j] = src[i * 8 * LKT_BLD + j];
}

template <bool SWIGLU>
[[kernel, max_total_threads_per_threadgroup(512)]] void lk_f16t_gemm_w12s_nax(
    const device half* A [[buffer(0)]], const device uchar* hi [[buffer(1)]], const device uchar* lo [[buffer(2)]],
    const device uint* rowptr [[buffer(3)]], const device ushort* cols [[buffer(4)]],
    const device half* delta [[buffer(5)]], device half* D [[buffer(6)]], const device half* R [[buffer(7)]],
    const constant LkF16tGemmParams* p [[buffer(8)]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort tid [[thread_index_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]) {
  constexpr short BM = 128, BN = 128, WM = 4, WN = 4, SM = BM / WM, SN = BN / WN, TM = SM / 16, TN = SN / 16;
  constexpr short NB = SWIGLU ? 2 : 1, NBUF = SWIGLU ? 1 : 2;  // 32 KB of threadgroup memory: SwiGLU single-buffers
  threadgroup half Bs[NBUF][NB][BN * LKT_BLD];
  const int2 t = lkt_tile(tgp, p->swizzle_log);
  if (p->tiles_n <= t.x || p->tiles_m <= t.y) return;
  const int tm0 = t.y * BM, tn0 = t.x * BN;
  const int row0 = tm0 + SM * (sg / WN), col0 = tn0 + SN * (sg % WN);
  const short sm = short(clamp(p->M - row0, -1, int(SM)));
  const short2 sc = lkt_coord(lane);
  const device half* Ab = A + size_t(max(min(row0, p->M - 1), 0)) * p->lda;
  const uint K = uint(p->K), nboff = uint(p->N);
  const LktW12 w{hi, lo, rowptr, cols, delta};
  lkt_ffrag C[NB][TM][TN];
  LKT_UNROLL
  for (short nb = 0; nb < NB; nb++)
    LKT_UNROLL
    for (short mm = 0; mm < TM; mm++)
      LKT_UNROLL
      for (short nn = 0; nn < TN; nn++) C[nb][mm][nn] = 0.0f;
  // the threadgroup's unpack share: thread tid -> row tid / 4, 8 consecutive k at (tid % 4) * 8, per nb
  const short urow = short(tid >> 2), ucol = short((tid & 3) * 8);
  auto unpack_step = [&](uint k0, short buf) {
    LKT_UNROLL
    for (short nb = 0; nb < NB; nb++) {
      const size_t base = size_t(uint(tn0) + nb * nboff + uint(urow)) * K + k0 + uint(ucol);
      const uint2 hv = *reinterpret_cast<const device uint2*>(hi + base);
      const uint lv = *reinterpret_cast<const device uint*>(lo + base / 2);
      const half4 a0 = lkt_w12_unpack4(hv.x, lv), a1 = lkt_w12_unpack4(hv.y, lv >> 16);
      threadgroup half* dst = &Bs[buf][nb][urow * LKT_BLD + ucol];
      *reinterpret_cast<threadgroup half4*>(dst) = a0;
      *reinterpret_cast<threadgroup half4*>(dst + 4) = a1;
    }
  };
  const int steps = int(K) / LKT_SK;
  unpack_step(0, 0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  LKT_NO_UNROLL
  for (int s = 0; s < steps; s++) {
    const short buf = NBUF == 2 ? short(s & 1) : short(0);
    if (NBUF == 2 && s + 1 < steps) unpack_step(uint(s + 1) * LKT_SK, short(buf ^ 1));  // next tile, other buffer
    const uint k0 = uint(s) * LKT_SK;
    lkt_hfrag af[TM][2];
    LKT_UNROLL
    for (short mm = 0; mm < TM; mm++)
      LKT_UNROLL
      for (short kk = 0; kk < 2; kk++) lkt_fload_safe(af[mm][kk], Ab + (mm * 16) * p->lda + k0 + kk * 16, p->lda, sc,
                                                      short(sm - mm * 16), short(16));
    LKT_UNROLL
    for (short nb = 0; nb < NB; nb++) {
      lkt_hfrag bf[2][TN];
      LKT_UNROLL
      for (short kk = 0; kk < 2; kk++)
        LKT_UNROLL
        for (short nn = 0; nn < TN; nn++)
          lkt_fload_tg(bf[kk][nn], &Bs[buf][nb][(SN * (sg % WN) + nn * 16) * LKT_BLD + kk * 16], sc);
      LKT_UNROLL
      for (short mm = 0; mm < TM; mm++)
        LKT_UNROLL
        for (short nn = 0; nn < TN; nn += 2)
          LKT_UNROLL
          for (short kk = 0; kk < 2; kk++)
            lkt_fmma<true, false>(C[nb][mm][nn], C[nb][mm][nn + 1], af[mm][kk], bf[kk][nn], bf[kk][nn + 1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (NBUF == 1 && s + 1 < steps) {  // single buffer: refill after everyone read it
      unpack_step(uint(s + 1) * LKT_SK, 0);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (sm <= 0) return;
  lkt_w12_corrections<TM, TN, NB>(C, Ab, p->lda, w, uint(col0), nboff, sc, sm);
  LKT_UNROLL
  for (short mm = 0; mm < TM; mm++)
    LKT_UNROLL
    for (short nn = 0; nn < TN; nn++)
      LKT_UNROLL
      for (short i = 0; i < 8; i++) {
        const short r = mm * 16 + sc.y + (i >> 2) * 8, c = nn * 16 + sc.x + (i & 3);
        if (r >= sm) continue;
        const int row = row0 + r, col = col0 + c;
        float v;
        if (SWIGLU) {
          v = lkt_silu_mul(C[0][mm][nn][i], C[NB - 1][mm][nn][i]);
        } else {
          v = C[0][mm][nn][i];
          if (p->has_res) v = v + float(R[size_t(row) * p->ldr + col]);
        }
        D[size_t(row) * p->ldd + col] = half(v);
      }
}
template [[host_name("lk_f16t_gemm_w12s_nax")]] [[kernel]] decltype(lk_f16t_gemm_w12s_nax<false>) lk_f16t_gemm_w12s_nax<false>;
template [[host_name("lk_f16t_gemm_swiglu_w12s_nax")]] [[kernel]] decltype(lk_f16t_gemm_w12s_nax<true>) lk_f16t_gemm_w12s_nax<true>;

// ---- 8-bit tensor-op GEMM with the dequantized B tile shared in threadgroup memory (Apple10+; B11) -------------------
// lk_f16t_gemm_w12s_nax with an int8 loader: each 32-wide K step of the B tile is dequantized once per 128 rows (vs
// once per 32-row simdgroup block in lk_f16t_gemm_q8_nax). Same weight values (half(fma(s, q, b))). N % 128 == 0.
// BITS = 4 (2026-11-18, the 4-bit iPhone prefill): q packed u8[N, K / 2], the thread's 8 consecutive k = one u32 of
// nibbles; HD: lkt_fload_q8's exact nibble -> half trick + one half fma (the same f16 weights as the q4_nax loaders).
// OT = float: the split SwiGLU's float output over the 2N rows (no residual).
template <bool SWIGLU, int BITS = 8, bool HD = false, typename OT = half>
[[kernel, max_total_threads_per_threadgroup(512)]] void lk_f16t_gemm_q8s_nax(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* scl [[buffer(2)]],
    const device half* bia [[buffer(3)]], device OT* D [[buffer(4)]], const device half* R [[buffer(5)]],
    const constant LkF16tGemmParams* p [[buffer(6)]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort tid [[thread_index_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]) {
  constexpr short BM = 128, BN = 128, WM = 4, WN = 4, SM = BM / WM, SN = BN / WN, TM = SM / 16, TN = SN / 16;
  constexpr short NB = SWIGLU ? 2 : 1, NBUF = SWIGLU ? 1 : 2;  // 32 KB of threadgroup memory: SwiGLU single-buffers
  threadgroup half Bs[NBUF][NB][BN * LKT_BLD];
  const int2 t = lkt_tile(tgp, p->swizzle_log);
  if (p->tiles_n <= t.x || p->tiles_m <= t.y) return;
  const int tm0 = t.y * BM, tn0 = t.x * BN;
  const int row0 = tm0 + SM * (sg / WN), col0 = tn0 + SN * (sg % WN);
  const short sm = short(clamp(p->M - row0, -1, int(SM)));
  const short2 sc = lkt_coord(lane);
  const device half* Ab = A + size_t(max(min(row0, p->M - 1), 0)) * p->lda;
  const uint K = uint(p->K), nboff = uint(p->N);
  lkt_ffrag C[NB][TM][TN];
  LKT_UNROLL
  for (short nb = 0; nb < NB; nb++)
    LKT_UNROLL
    for (short mm = 0; mm < TM; mm++)
      LKT_UNROLL
      for (short nn = 0; nn < TN; nn++) C[nb][mm][nn] = 0.0f;
  // the threadgroup's unpack share: thread tid -> row tid / 4, 8 consecutive k at (tid % 4) * 8, per nb
  const short urow = short(tid >> 2), ucol = short((tid & 3) * 8);
  auto unpack_step = [&](uint k0, short buf) {
    LKT_UNROLL
    for (short nb = 0; nb < NB; nb++) {
      const size_t n = size_t(uint(tn0) + nb * nboff + uint(urow)), kk = k0 + uint(ucol);
      const size_t gi = BITS == 80 ? n * (K / 32) + kk / 32 : n * (K / 64) + kk / 64;
      half4 a0, a1;
      if (BITS == 80) {  // Q8_0: signed bytes, scale only
        const uint2 v = *reinterpret_cast<const device uint2*>(q + n * K + kk);
        const float s_ = float(scl[gi]);
        a0 = half4(s_ * float4(as_type<char4>(v.x)));
        a1 = half4(s_ * float4(as_type<char4>(v.y)));
      } else if (BITS == 4) {
        const uint v = *reinterpret_cast<const device uint*>(q + n * (K / 2) + kk / 2);
        if (HD) {
          const half4 s4 = half4(scl[gi]), b4 = half4(bia[gi]);
          LKT_UNROLL
          for (short h = 0; h < 2; h++) {
            const uint u = (v >> (16 * h)) & 0xffffu;
            const uint pp = (u & 0xfu) | ((u & 0xf0u) << 12), rr = ((u >> 8) & 0xfu) | ((u & 0xf000u) << 4);
            const half2 x = as_type<half2>(pp | 0x64006400u) - half2(1024.0h);
            const half2 y = as_type<half2>(rr | 0x64006400u) - half2(1024.0h);
            const half4 hv = fma(s4, half4(x.x, x.y, y.x, y.y), b4);
            if (h == 0) a0 = hv; else a1 = hv;
          }
        } else {
          const float s_ = float(scl[gi]), b_ = float(bia[gi]);
          a0 = half4(fma(s_, float4(v & 0xfu, (v >> 4) & 0xfu, (v >> 8) & 0xfu, (v >> 12) & 0xfu), b_));
          a1 = half4(fma(s_, float4((v >> 16) & 0xfu, (v >> 20) & 0xfu, (v >> 24) & 0xfu, v >> 28), b_));
        }
      } else {
        const uint2 v = *reinterpret_cast<const device uint2*>(q + n * K + kk);
        const float s_ = float(scl[gi]), b_ = float(bia[gi]);
        a0 = half4(fma(s_, float4(as_type<uchar4>(v.x)), b_));
        a1 = half4(fma(s_, float4(as_type<uchar4>(v.y)), b_));
      }
      threadgroup half* dst = &Bs[buf][nb][urow * LKT_BLD + ucol];
      *reinterpret_cast<threadgroup half4*>(dst) = a0;
      *reinterpret_cast<threadgroup half4*>(dst + 4) = a1;
    }
  };
  const int steps = int(K) / LKT_SK;
  unpack_step(0, 0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  LKT_NO_UNROLL
  for (int s = 0; s < steps; s++) {
    const short buf = NBUF == 2 ? short(s & 1) : short(0);
    if (NBUF == 2 && s + 1 < steps) unpack_step(uint(s + 1) * LKT_SK, short(buf ^ 1));  // next tile, other buffer
    const uint k0 = uint(s) * LKT_SK;
    lkt_hfrag af[TM][2];
    LKT_UNROLL
    for (short mm = 0; mm < TM; mm++)
      LKT_UNROLL
      for (short kk = 0; kk < 2; kk++) lkt_fload_safe(af[mm][kk], Ab + (mm * 16) * p->lda + k0 + kk * 16, p->lda, sc,
                                                      short(sm - mm * 16), short(16));
    LKT_UNROLL
    for (short nb = 0; nb < NB; nb++) {
      lkt_hfrag bf[2][TN];
      LKT_UNROLL
      for (short kk = 0; kk < 2; kk++)
        LKT_UNROLL
        for (short nn = 0; nn < TN; nn++)
          lkt_fload_tg(bf[kk][nn], &Bs[buf][nb][(SN * (sg % WN) + nn * 16) * LKT_BLD + kk * 16], sc);
      LKT_UNROLL
      for (short mm = 0; mm < TM; mm++)
        LKT_UNROLL
        for (short nn = 0; nn < TN; nn += 2)
          LKT_UNROLL
          for (short kk = 0; kk < 2; kk++)
            lkt_fmma<true, false>(C[nb][mm][nn], C[nb][mm][nn + 1], af[mm][kk], bf[kk][nn], bf[kk][nn + 1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (NBUF == 1 && s + 1 < steps) {  // single buffer: refill after everyone read it
      unpack_step(uint(s + 1) * LKT_SK, 0);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (sm <= 0) return;
  LKT_UNROLL
  for (short mm = 0; mm < TM; mm++)
    LKT_UNROLL
    for (short nn = 0; nn < TN; nn++)
      LKT_UNROLL
      for (short i = 0; i < 8; i++) {
        const short r = mm * 16 + sc.y + (i >> 2) * 8, c = nn * 16 + sc.x + (i & 3);
        if (r >= sm) continue;
        const int row = row0 + r, col = col0 + c;
        float v;
        if (SWIGLU) {
          v = lkt_silu_mul(C[0][mm][nn][i], C[NB - 1][mm][nn][i]);
        } else {
          v = C[0][mm][nn][i];
          if (p->has_res) v = v + float(R[size_t(row) * p->ldr + col]);
        }
        D[size_t(row) * p->ldd + col] = OT(v);
      }
}
template [[host_name("lk_f16t_gemm_q8s_nax")]] [[kernel]] decltype(lk_f16t_gemm_q8s_nax<false>) lk_f16t_gemm_q8s_nax<false>;
template [[host_name("lk_f16t_gemm_swiglu_q8s_nax")]] [[kernel]] decltype(lk_f16t_gemm_q8s_nax<true>) lk_f16t_gemm_q8s_nax<true>;
template [[host_name("lk_f16t_gemm_q8s_nax_f32")]] [[kernel]] decltype(lk_f16t_gemm_q8s_nax<false, 8, false, float>) lk_f16t_gemm_q8s_nax<false, 8, false, float>;
#define LKT_GEMM_Q4S(sfx, HD)                                                                                         \
  template [[host_name("lk_f16t_gemm_q4s_nax" sfx)]] [[kernel]] decltype(lk_f16t_gemm_q8s_nax<false, 4, HD>)              \
      lk_f16t_gemm_q8s_nax<false, 4, HD>;                                                                              \
  template [[host_name("lk_f16t_gemm_swiglu_q4s_nax" sfx)]] [[kernel]] decltype(lk_f16t_gemm_q8s_nax<true, 4, HD>)        \
      lk_f16t_gemm_q8s_nax<true, 4, HD>;                                                                               \
  template [[host_name("lk_f16t_gemm_q4s_nax_f32" sfx)]] [[kernel]] decltype(lk_f16t_gemm_q8s_nax<false, 4, HD, float>)   \
      lk_f16t_gemm_q8s_nax<false, 4, HD, float>;
LKT_GEMM_Q4S("", false)
LKT_GEMM_Q4S("_hd", true)
// Q8_0 shared-B: the plain and the half-dequant (_hd) variants; f16_gpu.cpp asks for "_hd" when the half dequant is on
// (2026-11-29 full test: the _hd names were missing, "not in metallib" x 3 per Q8_0 graph build on the phone)
#define LKT_GEMM_Q80S(sfx, HD)                                                                                        \
  template [[host_name("lk_f16t_gemm_q80s_nax" sfx)]] [[kernel]] decltype(lk_f16t_gemm_q8s_nax<false, 80, HD>)            \
      lk_f16t_gemm_q8s_nax<false, 80, HD>;                                                                             \
  template [[host_name("lk_f16t_gemm_swiglu_q80s_nax" sfx)]] [[kernel]] decltype(lk_f16t_gemm_q8s_nax<true, 80, HD>)      \
      lk_f16t_gemm_q8s_nax<true, 80, HD>;                                                                              \
  template [[host_name("lk_f16t_gemm_q80s_nax_f32" sfx)]] [[kernel]] decltype(lk_f16t_gemm_q8s_nax<false, 80, HD, float>) \
      lk_f16t_gemm_q8s_nax<false, 80, HD, float>;
LKT_GEMM_Q80S("", false)
LKT_GEMM_Q80S("_hd", true)

// MLX's staged quantized-matmul structure (quantized_nax.h qmm_t_nax_staged_impl; 2026-11-11, docs/impl-notes/
// research-dequant-gemm-prefill.md) on the 12-bit planes: 128 threads = 4 simdgroups x 16 rows (BM = 64), BN = 64
// columns (SwiGLU: 32 gate + 32 up), BK = 64 per step. Each step: fetch the NEXT step's packed weights (and A
// fragments) into registers, run the MMAs on the current dequantized tile, unpack the prefetched bytes into the other
// half of a double-buffered padded tile, one barrier. Tile reads are half4 (not scalar). Corrections after the K loop
// (lkt_w12_corrections). N % BN == 0, K % 64 == 0.
constant constexpr short LKT_SBLD = 72;  // 64 + 8 halves
inline void lkt_fload_tg72(thread lkt_hfrag& f, const threadgroup half* src, short2 sc) {
  src += sc.y * LKT_SBLD + sc.x;
  LKT_UNROLL
  for (short i = 0; i < 2; i++) {
    const half4 v = *reinterpret_cast<const threadgroup half4*>(src + i * 8 * LKT_SBLD);
    f[i * 4 + 0] = v.x;
    f[i * 4 + 1] = v.y;
    f[i * 4 + 2] = v.z;
    f[i * 4 + 3] = v.w;
  }
}

template <bool SWIGLU>
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_f16t_gemm_w12st_nax(
    const device half* A [[buffer(0)]], const device uchar* hi [[buffer(1)]], const device uchar* lo [[buffer(2)]],
    const device uint* rowptr [[buffer(3)]], const device ushort* cols [[buffer(4)]],
    const device half* delta [[buffer(5)]], device half* D [[buffer(6)]], const device half* R [[buffer(7)]],
    const constant LkF16tGemmParams* p [[buffer(8)]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort tid [[thread_index_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]) {
  constexpr short NB = SWIGLU ? 2 : 1, BN = SWIGLU ? 32 : 64, TN = BN / 16, BK = 64, BM = 64;
  threadgroup half Ws[2][NB][BN * LKT_SBLD];
  const int2 t = lkt_tile(tgp, p->swizzle_log);
  if (p->tiles_n <= t.x || p->tiles_m <= t.y) return;
  const int tm0 = t.y * BM, tn0 = t.x * BN, row0 = tm0 + 16 * sg, col0 = tn0;
  const short sm = short(clamp(p->M - row0, -1, 16));
  const short2 sc = lkt_coord(lane);
  const device half* Ab = A + size_t(max(min(row0, p->M - 1), 0)) * p->lda;
  const uint K = uint(p->K), nboff = uint(p->N);
  const LktW12 w{hi, lo, rowptr, cols, delta};
  lkt_ffrag C[NB][1][TN];
  LKT_UNROLL
  for (short nb = 0; nb < NB; nb++)
    LKT_UNROLL
    for (short nn = 0; nn < TN; nn++) C[nb][0][nn] = 0.0f;
  // loader: thread -> one 32-weight chunk: nb = tid / (2 BN), row r, k offset kc (0 / 32) within the 64-k step
  const short lnb = short(tid / (2 * BN)), lr = short((tid % (2 * BN)) / 2), lkc = short((tid & 1) * 32);
  const size_t lrow = size_t(uint(tn0) + uint(lnb) * nboff + uint(lr)) * K + uint(lkc);
  uint4 h0, h1, lv;
  auto fetch = [&](uint k0) {
    h0 = *reinterpret_cast<const device uint4*>(hi + lrow + k0);
    h1 = *reinterpret_cast<const device uint4*>(hi + lrow + k0 + 16);
    lv = *reinterpret_cast<const device uint4*>(lo + (lrow + k0) / 2);
  };
  auto store = [&](short buf) {
    threadgroup half* d = &Ws[buf][lnb][lr * LKT_SBLD + lkc];
    const uint hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
    const uint lw[4] = {lv.x, lv.y, lv.z, lv.w};
    LKT_UNROLL
    for (short q = 0; q < 8; q++)
      *reinterpret_cast<threadgroup half4*>(d + 4 * q) = lkt_w12_unpack4(hw[q], (q & 1) ? (lw[q >> 1] >> 16) : lw[q >> 1]);
  };
  lkt_hfrag acur[BK / 16], anext[BK / 16];
  auto loadA = [&](thread lkt_hfrag (&af)[BK / 16], uint k0) {
    LKT_UNROLL
    for (short kk = 0; kk < BK / 16; kk++) lkt_fload_safe(af[kk], Ab + k0 + kk * 16, p->lda, sc, sm, short(16));
  };
  const int steps = int(K) / BK;
  fetch(0);
  store(0);
  loadA(acur, 0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  LKT_NO_UNROLL
  for (int s = 0; s < steps; s++) {
    const short buf = short(s & 1);
    const bool more = s + 1 < steps;
    if (more) {
      fetch(uint(s + 1) * BK);  // device reads of step s + 1 in flight during the MMAs of step s
      loadA(anext, uint(s + 1) * BK);
    }
    LKT_UNROLL
    for (short nb = 0; nb < NB; nb++)
      LKT_UNROLL
      for (short kk = 0; kk < BK / 16; kk++) {
        lkt_hfrag bf[TN];
        LKT_UNROLL
        for (short nn = 0; nn < TN; nn++) lkt_fload_tg72(bf[nn], &Ws[buf][nb][(nn * 16) * LKT_SBLD + kk * 16], sc);
        LKT_UNROLL
        for (short nn = 0; nn < TN; nn += 2)
          lkt_fmma<true, false>(C[nb][0][nn], C[nb][0][nn + 1], acur[kk], bf[nn], bf[nn + 1]);
      }
    if (more) store(short(buf ^ 1));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (more) {
      LKT_UNROLL
      for (short kk = 0; kk < BK / 16; kk++) acur[kk] = anext[kk];
    }
  }
  if (sm <= 0) return;
  lkt_w12_corrections<1, TN, NB>(C, Ab, p->lda, w, uint(col0), nboff, sc, sm);
  LKT_UNROLL
  for (short nn = 0; nn < TN; nn++)
    LKT_UNROLL
    for (short i = 0; i < 8; i++) {
      const short r = sc.y + (i >> 2) * 8, c = nn * 16 + sc.x + (i & 3);
      if (r >= sm) continue;
      const int row = row0 + r, col = col0 + c;
      float v;
      if (SWIGLU) {
        v = lkt_silu_mul(C[0][0][nn][i], C[NB - 1][0][nn][i]);
      } else {
        v = C[0][0][nn][i];
        if (p->has_res) v = v + float(R[size_t(row) * p->ldr + col]);
      }
      D[size_t(row) * p->ldd + col] = half(v);
    }
}
template [[host_name("lk_f16t_gemm_w12st_nax")]] [[kernel]] decltype(lk_f16t_gemm_w12st_nax<false>) lk_f16t_gemm_w12st_nax<false>;
template [[host_name("lk_f16t_gemm_swiglu_w12st_nax")]] [[kernel]] decltype(lk_f16t_gemm_w12st_nax<true>) lk_f16t_gemm_w12st_nax<true>;


// ---- 4-bit staged tensor GEMM (Apple10+; 2026-11-18, C18 / C19: MLX main's QuantizedBlockLoaderStaged on our 4-bit
// format) ---------------------------------------------------------------------------------------------------------
// Each 64-k step (= one quantization group) stages 64 weight rows x 32 packed bytes: a thread fetches whole 16-byte
// chunks of one row (contiguous, the tiled read pattern: 110 vs 81 GB/s row-wise on the iPhone), the NEXT step's
// chunks are fetched into registers during the MMAs of the current one, then dequantized into the other half of a
// double-buffered padded tile (exactly lkt_fload_q8's f16 weights: the half trick + one half fma with HD, else
// half(fma(s, q, b)) in float), one barrier per step.
// NSGM = 4: 128 threads, 4 simdgroups x 16 rows (BM = 64), each over all 64 staged rows. NSGM = 1: 64 threads,
// 2 simdgroups on the same 16 rows (BM = 16), each over 32 staged rows. GU (SwiGLU): the staged rows are 32 gate
// rows + the 32 matching up rows (N + ..), 32 output columns per tile; silu * mul in registers (NSGM = 4) or through
// threadgroup memory (NSGM = 1). Plain: 64 output columns per tile. N % 64 (GU: % 32) == 0, K % 64 == 0.
template <bool HD>
inline half4 lkt_q4_deq4(uint u, half hs, half hb, float fs, float fb) {
  if (HD) {
    const uint pp = (u & 0xfu) | ((u & 0xf0u) << 12), rr = ((u >> 8) & 0xfu) | ((u & 0xf000u) << 4);
    const half2 x = as_type<half2>(pp | 0x64006400u) - half2(1024.0h);
    const half2 y = as_type<half2>(rr | 0x64006400u) - half2(1024.0h);
    return fma(half4(hs), half4(x.x, x.y, y.x, y.y), half4(hb));
  }
  return half4(fma(fs, float4(u & 0xfu, (u >> 4) & 0xfu, (u >> 8) & 0xfu, (u >> 12) & 0xfu), fb));
}

template <int NSGM, bool GU, bool HD>
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_f16t_gemm_q4st_nax(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* scl [[buffer(2)]],
    const device half* bia [[buffer(3)]], device half* D [[buffer(4)]], const device half* R [[buffer(5)]],
    const constant LkF16tGemmParams* p [[buffer(6)]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort tid [[thread_index_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]) {
  // v2 (2026-11-18, after reading MLX's qmm_t_nax_staged_impl line by line): no lambdas over thread arrays (they
  // were spilled), activations as half4 loads from row pointers clamped once (no per-element bounds checks),
  // simdgroups without rows skip the MMAs.
  constexpr short BK = 64, RB = 64;
  constexpr short NT = NSGM == 4 ? 128 : 64, NCH = RB * 2 / NT;
  constexpr short OC = GU ? 32 : 64;
  constexpr short SB = NSGM == 4 ? RB : 32, TN = SB / 16;
  constexpr short BM = NSGM == 4 ? 64 : 16;
  constexpr int tile = RB * LKT_SBLD;
  threadgroup half Ws[2 * tile];
  threadgroup float G[NSGM == 1 && GU ? 16 : 1][NSGM == 1 && GU ? 32 : 1];
  const int2 t = lkt_tile(tgp, p->swizzle_log);
  if (p->tiles_n <= t.x || p->tiles_m <= t.y) return;
  const int M = p->M;
  const int row0 = t.y * BM + (NSGM == 4 ? 16 * int(sg) : 0);
  const int rows = min(16, M - row0);
  const short2 sc = lkt_coord(lane);
  const uint K = uint(p->K), G64 = K / 64, KB = K / 2;
  const short sb0 = NSGM == 4 ? 0 : short(32 * sg);
  // this thread's loader chunks: staged row j, k offset kc (0 / 32 values = 0 / 16 bytes)
  const device uchar* qp[NCH];
  const device half* sp[NCH];
  const device half* bp[NCH];
  short dofs[NCH];
  LKT_UNROLL
  for (short c = 0; c < NCH; c++) {
    const short ch = short(tid + c * NT), j = short(ch >> 1), kc = short((ch & 1) * 32);
    const uint n = GU ? (j < 32 ? uint(t.x * 32 + j) : uint(p->N) + uint(t.x * 32 + j - 32)) : uint(t.x * 64 + j);
    qp[c] = q + size_t(n) * KB + uint(kc) / 2;
    sp[c] = scl + size_t(n) * G64;
    bp[c] = bia + size_t(n) * G64;
    dofs[c] = short(j * LKT_SBLD + kc);
  }
  uint4 raw[NCH];
  half hs[NCH], hb[NCH];
  // activations: the lane's two fragment rows, clamped once
  const int ra = min(row0 + int(sc.y), M - 1), rb = min(row0 + int(sc.y) + 8, M - 1);
  const device half* x0 = A + size_t(max(ra, 0)) * p->lda + sc.x;
  const device half* x1 = A + size_t(max(rb, 0)) * p->lda + sc.x;
  half4 acur[BK / 16][2], anext[BK / 16][2];
  lkt_ffrag C[TN];
  LKT_UNROLL
  for (short nn = 0; nn < TN; nn++) C[nn] = 0.0f;

#define LKT_Q4ST_FETCH(k0)                                                                                           \
  LKT_UNROLL                                                                                                         \
  for (short c = 0; c < NCH; c++) {                                                                                  \
    raw[c] = *reinterpret_cast<const device uint4*>(qp[c] + (k0) / 2);                                               \
    hs[c] = sp[c][(k0) / 64];                                                                                        \
    hb[c] = bp[c][(k0) / 64];                                                                                        \
  }
#define LKT_Q4ST_STORE(base)                                                                                         \
  LKT_UNROLL                                                                                                         \
  for (short c = 0; c < NCH; c++) {                                                                                  \
    threadgroup half* d = Ws + (base) + dofs[c];                                                                     \
    const float fs = float(hs[c]), fb = float(hb[c]);                                                                \
    const uint w4[4] = {raw[c].x, raw[c].y, raw[c].z, raw[c].w};                                                     \
    LKT_UNROLL                                                                                                       \
    for (short wq = 0; wq < 4; wq++) {                                                                               \
      *reinterpret_cast<threadgroup half4*>(d + 8 * wq) = lkt_q4_deq4<HD>(w4[wq] & 0xffffu, hs[c], hb[c], fs, fb);  \
      *reinterpret_cast<threadgroup half4*>(d + 8 * wq + 4) = lkt_q4_deq4<HD>(w4[wq] >> 16, hs[c], hb[c], fs, fb);  \
    }                                                                                                                \
  }

  LKT_Q4ST_FETCH(0u)
  LKT_Q4ST_STORE(0)
  if (rows > 0)
    LKT_UNROLL
    for (short s = 0; s < BK / 16; s++) {
      acur[s][0] = *reinterpret_cast<const device half4*>(x0 + s * 16);
      acur[s][1] = *reinterpret_cast<const device half4*>(x1 + s * 16);
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint kend = K;
  LKT_NO_UNROLL
  for (uint k = 0, it = 0; k < kend; k += BK, it++) {
    const bool more = k + BK < kend;
    if (more) {
      LKT_Q4ST_FETCH(k + BK)
    }
    if (rows > 0) {
      const uint kn = more ? k + BK : k;
      LKT_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        anext[s][0] = *reinterpret_cast<const device half4*>(x0 + kn + s * 16);
        anext[s][1] = *reinterpret_cast<const device half4*>(x1 + kn + s * 16);
      }
      const threadgroup half* ws = Ws + (it & 1) * tile + (sb0 + sc.y) * LKT_SBLD + sc.x;
      LKT_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        lkt_hfrag a;
        LKT_UNROLL
        for (short c = 0; c < 4; c++) {
          a[c] = acur[s][0][c];
          a[4 + c] = acur[s][1][c];
        }
        LKT_UNROLL
        for (short jn = 0; jn < TN; jn += 2) {
          const threadgroup half* p0 = ws + (jn * 16) * LKT_SBLD + s * 16;
          const threadgroup half* p1 = p0 + 16 * LKT_SBLD;
          lkt_hfrag b0, b1;
          LKT_UNROLL
          for (short h = 0; h < 2; h++) {
            const half4 u0 = *reinterpret_cast<const threadgroup half4*>(p0 + h * 8 * LKT_SBLD);
            const half4 u1 = *reinterpret_cast<const threadgroup half4*>(p1 + h * 8 * LKT_SBLD);
            LKT_UNROLL
            for (short c = 0; c < 4; c++) {
              b0[h * 4 + c] = u0[c];
              b1[h * 4 + c] = u1[c];
            }
          }
          lkt_fmma<true, false>(C[jn], C[jn + 1], a, b0, b1);
        }
      }
      LKT_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        acur[s][0] = anext[s][0];
        acur[s][1] = anext[s][1];
      }
    }
    if (more) {
      LKT_Q4ST_STORE(((it + 1) & 1) * tile)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#undef LKT_Q4ST_FETCH
#undef LKT_Q4ST_STORE
  if (GU && NSGM == 1) {  // simdgroup 0 holds gate, 1 holds up (same rows, same 32 output columns)
    if (sg == 0)
      LKT_UNROLL
      for (short nn = 0; nn < TN; nn++)
        LKT_UNROLL
        for (short i = 0; i < 8; i++) G[sc.y + (i >> 2) * 8][nn * 16 + sc.x + (i & 3)] = C[nn][i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) return;
  }
  if (rows <= 0) return;
  LKT_UNROLL
  for (short nn = 0; nn < (GU && NSGM == 4 ? TN / 2 : TN); nn++)
    LKT_UNROLL
    for (short i = 0; i < 8; i++) {
      const short r = sc.y + (i >> 2) * 8, c = nn * 16 + sc.x + (i & 3);
      if (r >= rows) continue;
      const int row = row0 + r;
      if (GU) {
        const float g = NSGM == 4 ? C[nn][i] : G[r][c];
        const float u = NSGM == 4 ? C[nn + TN / 2][i] : C[nn][i];
        D[size_t(row) * p->ldd + t.x * OC + c] = half(lkt_silu_mul(g, u));
      } else {
        float v = C[nn][i];
        const int col = t.x * OC + sb0 + c;
        if (p->has_res) v = v + float(R[size_t(row) * p->ldr + col]);
        D[size_t(row) * p->ldd + col] = half(v);
      }
    }
}
#define LKT_GEMM_Q4ST(name, NSGM, GU)                                                                                \
  template [[host_name(name)]] [[kernel]] decltype(lk_f16t_gemm_q4st_nax<NSGM, GU, false>)                            \
      lk_f16t_gemm_q4st_nax<NSGM, GU, false>;                                                                        \
  template [[host_name(name "_hd")]] [[kernel]] decltype(lk_f16t_gemm_q4st_nax<NSGM, GU, true>)                       \
      lk_f16t_gemm_q4st_nax<NSGM, GU, true>;
LKT_GEMM_Q4ST("lk_f16t_gemm_q4st_nax_m16", 1, false)
LKT_GEMM_Q4ST("lk_f16t_gemm_q4st_nax_m64", 4, false)
LKT_GEMM_Q4ST("lk_f16t_gemm_gu_q4st_nax_m16", 1, true)
LKT_GEMM_Q4ST("lk_f16t_gemm_gu_q4st_nax_m64", 4, true)

// ---- MX staged tensor GEMM (the MX ports, 2026-11-28): lk_f16t_gemm_q4st_nax with MX weights (BITS 84 = mxfp4 u8
// [N, K / 2], 88 = mxfp8 u8 [N, K]; E8M0 scales u8 [N, K / 32]; lk_mx.h). A loader chunk = 32 values of one row = one MX
// block (one scale byte): mxfp4 one uint4, mxfp8 two; dequantized to exact f16(w) (= lkt_fload_q8 / dequant_mx*).
template <int NSGM, bool GU, uint BITS>
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_f16t_gemm_mxst_nax(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* scl [[buffer(2)]],
    const device half* bia [[buffer(3)]], device half* D [[buffer(4)]], const device half* R [[buffer(5)]],
    const constant LkF16tGemmParams* p [[buffer(6)]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort tid [[thread_index_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]) {
  // v2 (2026-11-18, after reading MLX's qmm_t_nax_staged_impl line by line): no lambdas over thread arrays (they
  // were spilled), activations as half4 loads from row pointers clamped once (no per-element bounds checks),
  // simdgroups without rows skip the MMAs.
  constexpr short BK = 64, RB = 64;
  constexpr short NT = NSGM == 4 ? 128 : 64, NCH = RB * 2 / NT;
  constexpr short OC = GU ? 32 : 64;
  constexpr short SB = NSGM == 4 ? RB : 32, TN = SB / 16;
  constexpr short BM = NSGM == 4 ? 64 : 16;
  constexpr int tile = RB * LKT_SBLD;
  threadgroup half Ws[2 * tile];
  threadgroup float G[NSGM == 1 && GU ? 16 : 1][NSGM == 1 && GU ? 32 : 1];
  const int2 t = lkt_tile(tgp, p->swizzle_log);
  if (p->tiles_n <= t.x || p->tiles_m <= t.y) return;
  const int M = p->M;
  const int row0 = t.y * BM + (NSGM == 4 ? 16 * int(sg) : 0);
  const int rows = min(16, M - row0);
  const short2 sc = lkt_coord(lane);
  const uint K = uint(p->K), G32 = K / 32, KB = BITS == 88 ? K : K / 2;  // KB: row bytes
  const short sb0 = NSGM == 4 ? 0 : short(32 * sg);
  // this thread's loader chunks: staged row j, k offset kc (0 / 32 values = 0 / 16 bytes)
  const device uchar* qp[NCH];
  const device uchar* sp[NCH];
  short dofs[NCH];
  LKT_UNROLL
  for (short c = 0; c < NCH; c++) {
    const short ch = short(tid + c * NT), j = short(ch >> 1), kc = short((ch & 1) * 32);
    const uint n = GU ? (j < 32 ? uint(t.x * 32 + j) : uint(p->N) + uint(t.x * 32 + j - 32)) : uint(t.x * 64 + j);
    qp[c] = q + size_t(n) * KB + uint(BITS == 88 ? kc : kc / 2);
    sp[c] = reinterpret_cast<const device uchar*>(scl) + size_t(n) * G32 + uint(kc) / 32;
    dofs[c] = short(j * LKT_SBLD + kc);
  }
  constexpr short NV = BITS == 88 ? 2 : 1;  // uint4 per chunk
  uint4 raw[NCH][NV];
  uint hs[NCH];
  // activations: the lane's two fragment rows, clamped once
  const int ra = min(row0 + int(sc.y), M - 1), rb = min(row0 + int(sc.y) + 8, M - 1);
  const device half* x0 = A + size_t(max(ra, 0)) * p->lda + sc.x;
  const device half* x1 = A + size_t(max(rb, 0)) * p->lda + sc.x;
  half4 acur[BK / 16][2], anext[BK / 16][2];
  lkt_ffrag C[TN];
  LKT_UNROLL
  for (short nn = 0; nn < TN; nn++) C[nn] = 0.0f;

#define LKT_MXST_FETCH(k0)                                                                                           \
  LKT_UNROLL                                                                                                         \
  for (short c = 0; c < NCH; c++) {                                                                                  \
    LKT_UNROLL                                                                                                       \
    for (short v = 0; v < NV; v++)                                                                                   \
      raw[c][v] = *reinterpret_cast<const device uint4*>(qp[c] + (BITS == 88 ? (k0) : (k0) / 2) + 16 * v);           \
    hs[c] = sp[c][(k0) / 32];                                                                                        \
  }
#define LKT_MXST_STORE(base)                                                                                         \
  LKT_UNROLL                                                                                                         \
  for (short c = 0; c < NCH; c++) {                                                                                  \
    threadgroup half* d = Ws + (base) + dofs[c];                                                                     \
    const float fs = lk_mx_scale(hs[c], BITS);                                                                       \
    LKT_UNROLL                                                                                                       \
    for (short v = 0; v < NV; v++) {                                                                                 \
      const uint w4[4] = {raw[c][v].x, raw[c][v].y, raw[c][v].z, raw[c][v].w};                                       \
      LKT_UNROLL                                                                                                     \
      for (short wq = 0; wq < 4; wq++) {                                                                             \
        if (BITS == 88) {                                                                                            \
          *reinterpret_cast<threadgroup half4*>(d + 16 * v + 4 * wq) = lk_mx_w4(lk_mx8_raw4(w4[wq]), fs);            \
        } else {                                                                                                     \
          half4 ha, hb4;                                                                                             \
          lk_mx4_raw8(w4[wq], ha, hb4);                                                                              \
          *reinterpret_cast<threadgroup half4*>(d + 8 * wq) = lk_mx_w4(ha, fs);                                      \
          *reinterpret_cast<threadgroup half4*>(d + 8 * wq + 4) = lk_mx_w4(hb4, fs);                                 \
        }                                                                                                            \
      }                                                                                                              \
    }                                                                                                                \
  }

  LKT_MXST_FETCH(0u)
  LKT_MXST_STORE(0)
  if (rows > 0)
    LKT_UNROLL
    for (short s = 0; s < BK / 16; s++) {
      acur[s][0] = *reinterpret_cast<const device half4*>(x0 + s * 16);
      acur[s][1] = *reinterpret_cast<const device half4*>(x1 + s * 16);
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint kend = K;
  LKT_NO_UNROLL
  for (uint k = 0, it = 0; k < kend; k += BK, it++) {
    const bool more = k + BK < kend;
    if (more) {
      LKT_MXST_FETCH(k + BK)
    }
    if (rows > 0) {
      const uint kn = more ? k + BK : k;
      LKT_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        anext[s][0] = *reinterpret_cast<const device half4*>(x0 + kn + s * 16);
        anext[s][1] = *reinterpret_cast<const device half4*>(x1 + kn + s * 16);
      }
      const threadgroup half* ws = Ws + (it & 1) * tile + (sb0 + sc.y) * LKT_SBLD + sc.x;
      LKT_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        lkt_hfrag a;
        LKT_UNROLL
        for (short c = 0; c < 4; c++) {
          a[c] = acur[s][0][c];
          a[4 + c] = acur[s][1][c];
        }
        LKT_UNROLL
        for (short jn = 0; jn < TN; jn += 2) {
          const threadgroup half* p0 = ws + (jn * 16) * LKT_SBLD + s * 16;
          const threadgroup half* p1 = p0 + 16 * LKT_SBLD;
          lkt_hfrag b0, b1;
          LKT_UNROLL
          for (short h = 0; h < 2; h++) {
            const half4 u0 = *reinterpret_cast<const threadgroup half4*>(p0 + h * 8 * LKT_SBLD);
            const half4 u1 = *reinterpret_cast<const threadgroup half4*>(p1 + h * 8 * LKT_SBLD);
            LKT_UNROLL
            for (short c = 0; c < 4; c++) {
              b0[h * 4 + c] = u0[c];
              b1[h * 4 + c] = u1[c];
            }
          }
          lkt_fmma<true, false>(C[jn], C[jn + 1], a, b0, b1);
        }
      }
      LKT_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        acur[s][0] = anext[s][0];
        acur[s][1] = anext[s][1];
      }
    }
    if (more) {
      LKT_MXST_STORE(((it + 1) & 1) * tile)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#undef LKT_MXST_FETCH
#undef LKT_MXST_STORE
  if (GU && NSGM == 1) {  // simdgroup 0 holds gate, 1 holds up (same rows, same 32 output columns)
    if (sg == 0)
      LKT_UNROLL
      for (short nn = 0; nn < TN; nn++)
        LKT_UNROLL
        for (short i = 0; i < 8; i++) G[sc.y + (i >> 2) * 8][nn * 16 + sc.x + (i & 3)] = C[nn][i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) return;
  }
  if (rows <= 0) return;
  LKT_UNROLL
  for (short nn = 0; nn < (GU && NSGM == 4 ? TN / 2 : TN); nn++)
    LKT_UNROLL
    for (short i = 0; i < 8; i++) {
      const short r = sc.y + (i >> 2) * 8, c = nn * 16 + sc.x + (i & 3);
      if (r >= rows) continue;
      const int row = row0 + r;
      if (GU) {
        const float g = NSGM == 4 ? C[nn][i] : G[r][c];
        const float u = NSGM == 4 ? C[nn + TN / 2][i] : C[nn][i];
        D[size_t(row) * p->ldd + t.x * OC + c] = half(lkt_silu_mul(g, u));
      } else {
        float v = C[nn][i];
        const int col = t.x * OC + sb0 + c;
        if (p->has_res) v = v + float(R[size_t(row) * p->ldr + col]);
        D[size_t(row) * p->ldd + col] = half(v);
      }
    }
}
#define LKT_GEMM_MXST(P, B)                                                                                          \
  template [[host_name("lk_f16t_gemm_" P "st_nax_m16")]] [[kernel]] decltype(lk_f16t_gemm_mxst_nax<1, false, B>)        \
      lk_f16t_gemm_mxst_nax<1, false, B>;                                                                            \
  template [[host_name("lk_f16t_gemm_" P "st_nax_m64")]] [[kernel]] decltype(lk_f16t_gemm_mxst_nax<4, false, B>)        \
      lk_f16t_gemm_mxst_nax<4, false, B>;                                                                            \
  template [[host_name("lk_f16t_gemm_gu_" P "st_nax_m16")]] [[kernel]] decltype(lk_f16t_gemm_mxst_nax<1, true, B>)      \
      lk_f16t_gemm_mxst_nax<1, true, B>;                                                                             \
  template [[host_name("lk_f16t_gemm_gu_" P "st_nax_m64")]] [[kernel]] decltype(lk_f16t_gemm_mxst_nax<4, true, B>)      \
      lk_f16t_gemm_mxst_nax<4, true, B>;
LKT_GEMM_MXST("mx4", 84)
LKT_GEMM_MXST("mx8", 88)

// ---- few-row 4-bit "GEMV" on tensor ops (Apple10+; 2026-11-19, C18: inspired by MLX main's affine_qmv_nax, #4781) --
// out [M <= 16, N] = x [M, K] @ W^T: no threadgroup staging and no barrier in the K loop. The fragment's k index is
// permuted (a matmul sums over k, so A and B only have to agree): each lane takes 32 CONTIGUOUS values of its two
// rows per 128-k step (one 16-byte load per row: the tiled read pattern) where the standard layout gives 4. 8
// simdgroups split K; partials meet in threadgroup memory. 32 output columns per threadgroup; GU (SwiGLU): 16 gate
// rows + the 16 matching up rows (N + ..), silu * mul after the reduction. Weights exactly as lkt_fload_q8 forms them
// (HD: the half trick). K % 128 == 0, N % 32 (GU: % 16) == 0.
template <bool HD, bool GU>
[[kernel, max_total_threads_per_threadgroup(256)]] void lk_f16t_gemv_q4_nax(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* scl [[buffer(2)]],
    const device half* bia [[buffer(3)]], device half* D [[buffer(4)]], const device half* R [[buffer(5)]],
    const constant LkF16tGemmParams* p [[buffer(6)]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], uint3 tgp [[threadgroup_position_in_grid]]) {
  constexpr short WK = 8, BK = 128, TN = 2, OC = GU ? 16 : 32;
  const short2 sc = lkt_coord(lane);
  const short fm = sc.y;
  const int kl = 8 * int(sc.x);  // the lane's 32 values within a 128-k step
  const int M = p->M, N = p->N;
  const uint K = uint(p->K), KB = K / 2, G64 = K / 64;
  const int col0 = int(tgp.x) * OC;
  // weight rows of fragment t, row half r
  const device uchar* wq[TN][2];
  const device half* ws[TN][2];
  const device half* wb[TN][2];
  LKT_UNROLL
  for (short t = 0; t < TN; t++)
    LKT_UNROLL
    for (short r = 0; r < 2; r++) {
      const int n = GU ? (t == 0 ? col0 : N + col0) + fm + 8 * r : col0 + 16 * t + fm + 8 * r;
      wq[t][r] = q + size_t(n) * KB + uint(kl) / 2;
      ws[t][r] = scl + size_t(n) * G64;
      wb[t][r] = bia + size_t(n) * G64;
    }
  const bool xr[2] = {fm < M, fm + 8 < M};
  const device half* xp[2] = {A + size_t(min(int(fm), M - 1)) * p->lda + kl,
                              A + size_t(min(int(fm) + 8, M - 1)) * p->lda + kl};
  lkt_ffrag C[TN];
  LKT_UNROLL
  for (short t = 0; t < TN; t++) C[t] = 0.0f;
  LKT_NO_UNROLL
  for (uint k = uint(sg) * BK; k < K; k += WK * BK) {
    half4 xs[2][8];
    LKT_UNROLL
    for (short r = 0; r < 2; r++)
      LKT_UNROLL
      for (short i = 0; i < 8; i++)
        xs[r][i] = xr[r] ? *reinterpret_cast<const device half4*>(xp[r] + k + 4 * i) : half4(0.0h);
    uint4 wv[TN][2];
    half hs[TN][2], hb[TN][2];
    const uint g = (k + uint(kl)) / 64;
    LKT_UNROLL
    for (short t = 0; t < TN; t++)
      LKT_UNROLL
      for (short r = 0; r < 2; r++) {
        wv[t][r] = *reinterpret_cast<const device uint4*>(wq[t][r] + k / 2);
        hs[t][r] = ws[t][r][g];
        hb[t][r] = wb[t][r][g];
      }
    LKT_UNROLL
    for (short f = 0; f < 8; f++) {  // values 4f .. 4f + 3 of the lane's 32
      lkt_hfrag a;
      LKT_UNROLL
      for (short j = 0; j < 4; j++) {
        a[j] = xs[0][f][j];
        a[4 + j] = xs[1][f][j];
      }
      lkt_hfrag b[TN];
      LKT_UNROLL
      for (short t = 0; t < TN; t++)
        LKT_UNROLL
        for (short r = 0; r < 2; r++) {
          const uint w = wv[t][r][f >> 1], u = (f & 1) ? (w >> 16) : (w & 0xffffu);
          const half4 h = lkt_q4_deq4<HD>(u, hs[t][r], hb[t][r], float(hs[t][r]), float(hb[t][r]));
          LKT_UNROLL
          for (short j = 0; j < 4; j++) b[t][4 * r + j] = h[j];
        }
      lkt_fmma<true, false>(C[0], C[1], a, b[0], b[1]);
    }
  }
  threadgroup float P[WK - 1][16][32];
  if (sg > 0)
    LKT_UNROLL
    for (short t = 0; t < TN; t++)
      LKT_UNROLL
      for (short i = 0; i < 8; i++) P[sg - 1][sc.y + (i >> 2) * 8][16 * t + sc.x + (i & 3)] = C[t][i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  LKT_UNROLL
  for (short i = 0; i < 8; i++) {
    const short r = sc.y + (i >> 2) * 8;
    if (r >= M) continue;
    float v[TN];
    LKT_UNROLL
    for (short t = 0; t < TN; t++) {
      v[t] = C[t][i];
      for (short w = 0; w < WK - 1; w++) v[t] += P[w][r][16 * t + sc.x + (i & 3)];
    }
    const short c = sc.x + (i & 3);
    if (GU) {
      D[size_t(r) * p->ldd + col0 + c] = half(lkt_silu_mul(v[0], v[1]));
    } else {
      LKT_UNROLL
      for (short t = 0; t < TN; t++) {
        const int col = col0 + 16 * t + c;
        float o = v[t];
        if (p->has_res) o += float(R[size_t(r) * p->ldr + col]);
        D[size_t(r) * p->ldd + col] = half(o);
      }
    }
  }
}
template [[host_name("lk_f16t_gemv_q4_nax")]] [[kernel]] decltype(lk_f16t_gemv_q4_nax<false, false>) lk_f16t_gemv_q4_nax<false, false>;
template [[host_name("lk_f16t_gemv_q4_nax_hd")]] [[kernel]] decltype(lk_f16t_gemv_q4_nax<true, false>) lk_f16t_gemv_q4_nax<true, false>;
template [[host_name("lk_f16t_gemv_gu_q4_nax")]] [[kernel]] decltype(lk_f16t_gemv_q4_nax<false, true>) lk_f16t_gemv_q4_nax<false, true>;
template [[host_name("lk_f16t_gemv_gu_q4_nax_hd")]] [[kernel]] decltype(lk_f16t_gemv_q4_nax<true, true>) lk_f16t_gemv_q4_nax<true, true>;

// ---- few-row Q8_0 "GEMV" on tensor ops (Apple10+; 2026-11-19, the GGUF Q8_0 port E11): lk_f16t_gemv_q4_nax for
// Q8_0 weights (q int8 [N, K], d f16 [N, K / 32], w = half(d q)). Each lane takes VL CONTIGUOUS int8 of its two rows
// per 4 * VL-k step (VL / 16 16-byte loads per row; a lane's VL values lie in one 32-block), the fragment k index
// permuted the same way for A and B. 8 simdgroups split K; 32 output columns per threadgroup (GU: 16 gate + 16 up rows).
// K % (4 VL) == 0, N % 32 (GU: % 16) == 0.
template <bool HD, bool GU, short VL>
[[kernel, max_total_threads_per_threadgroup(256)]] void lk_f16t_gemv_q80_nax(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* scl [[buffer(2)]],
    const device half* bia [[buffer(3)]], device half* D [[buffer(4)]], const device half* R [[buffer(5)]],
    const constant LkF16tGemmParams* p [[buffer(6)]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], uint3 tgp [[threadgroup_position_in_grid]]) {
  static_assert(VL == 16 || VL == 32, "VL: 16 or 32 int8 per lane and step");
  constexpr short WK = 8, BK = 4 * VL, TN = 2, OC = GU ? 16 : 32, NL = VL / 16;
  const short2 sc = lkt_coord(lane);
  const short fm = sc.y;
  const int kl = (VL / 4) * int(sc.x);  // sc.x = 0, 4, 8, 12: the lane's VL values within a 4 VL-k step
  const int M = p->M, N = p->N;
  const uint K = uint(p->K), G32 = K / 32;
  const int col0 = int(tgp.x) * OC;
  const device uchar* wq[TN][2];
  const device half* ws[TN][2];
  LKT_UNROLL
  for (short t = 0; t < TN; t++)
    LKT_UNROLL
    for (short r = 0; r < 2; r++) {
      const int n = GU ? (t == 0 ? col0 : N + col0) + fm + 8 * r : col0 + 16 * t + fm + 8 * r;
      wq[t][r] = q + size_t(n) * K + uint(kl);
      ws[t][r] = scl + size_t(n) * G32;
    }
  const bool xr[2] = {fm < M, fm + 8 < M};
  const device half* xp[2] = {A + size_t(min(int(fm), M - 1)) * p->lda + kl,
                              A + size_t(min(int(fm) + 8, M - 1)) * p->lda + kl};
  lkt_ffrag C[TN];
  LKT_UNROLL
  for (short t = 0; t < TN; t++) C[t] = 0.0f;
  LKT_NO_UNROLL
  for (uint k = uint(sg) * BK; k < K; k += WK * BK) {
    half4 xs[2][VL / 4];
    LKT_UNROLL
    for (short r = 0; r < 2; r++)
      LKT_UNROLL
      for (short i = 0; i < VL / 4; i++)
        xs[r][i] = xr[r] ? *reinterpret_cast<const device half4*>(xp[r] + k + 4 * i) : half4(0.0h);
    uint4 wv[TN][2][NL];
    half hs[TN][2];
    const uint g = (k + uint(kl)) / 32;
    LKT_UNROLL
    for (short t = 0; t < TN; t++)
      LKT_UNROLL
      for (short r = 0; r < 2; r++) {
        LKT_UNROLL
        for (short l = 0; l < NL; l++) wv[t][r][l] = *reinterpret_cast<const device uint4*>(wq[t][r] + k + 16 * l);
        hs[t][r] = ws[t][r][g];
      }
    LKT_UNROLL
    for (short f = 0; f < VL / 4; f++) {  // values 4f .. 4f + 3 of the lane's VL
      lkt_hfrag a;
      LKT_UNROLL
      for (short j = 0; j < 4; j++) {
        a[j] = xs[0][f][j];
        a[4 + j] = xs[1][f][j];
      }
      lkt_hfrag b[TN];
      LKT_UNROLL
      for (short t = 0; t < TN; t++)
        LKT_UNROLL
        for (short r = 0; r < 2; r++) {
          const uint w = wv[t][r][f >> 2][f & 3];
          half4 h;
          if (HD) {
            const uint u = w ^ 0x80808080u;
            const half2 e = as_type<half2>((u & 0x00ff00ffu) | 0x64006400u) - half2(1152.0h);
            const half2 o = as_type<half2>(((u >> 8) & 0x00ff00ffu) | 0x64006400u) - half2(1152.0h);
            h = half4(hs[t][r]) * half4(e.x, o.x, e.y, o.y);
          } else {
            h = half4(float(hs[t][r]) * float4(as_type<char4>(w)));
          }
          LKT_UNROLL
          for (short j = 0; j < 4; j++) b[t][4 * r + j] = h[j];
        }
      lkt_fmma<true, false>(C[0], C[1], a, b[0], b[1]);
    }
  }
  threadgroup float P[WK - 1][16][32];
  if (sg > 0)
    LKT_UNROLL
    for (short t = 0; t < TN; t++)
      LKT_UNROLL
      for (short i = 0; i < 8; i++) P[sg - 1][sc.y + (i >> 2) * 8][16 * t + sc.x + (i & 3)] = C[t][i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  LKT_UNROLL
  for (short i = 0; i < 8; i++) {
    const short r = sc.y + (i >> 2) * 8;
    if (r >= M) continue;
    float v[TN];
    LKT_UNROLL
    for (short t = 0; t < TN; t++) {
      v[t] = C[t][i];
      for (short w = 0; w < WK - 1; w++) v[t] += P[w][r][16 * t + sc.x + (i & 3)];
    }
    const short c = sc.x + (i & 3);
    if (GU) {
      D[size_t(r) * p->ldd + col0 + c] = half(lkt_silu_mul(v[0], v[1]));
    } else {
      LKT_UNROLL
      for (short t = 0; t < TN; t++) {
        const int col = col0 + 16 * t + c;
        float o = v[t];
        if (p->has_res) o += float(R[size_t(r) * p->ldr + col]);
        D[size_t(r) * p->ldd + col] = half(o);
      }
    }
  }
}
#define LKT_GEMV_Q80(sfx, VL)                                                                                        \
  template [[host_name("lk_f16t_gemv_q80_nax" sfx)]] [[kernel]] decltype(lk_f16t_gemv_q80_nax<false, false, VL>)      \
      lk_f16t_gemv_q80_nax<false, false, VL>;                                                                        \
  template [[host_name("lk_f16t_gemv_q80_nax" sfx "_hd")]] [[kernel]] decltype(lk_f16t_gemv_q80_nax<true, false, VL>) \
      lk_f16t_gemv_q80_nax<true, false, VL>;                                                                         \
  template [[host_name("lk_f16t_gemv_gu_q80_nax" sfx)]] [[kernel]] decltype(lk_f16t_gemv_q80_nax<false, true, VL>)    \
      lk_f16t_gemv_q80_nax<false, true, VL>;                                                                         \
  template [[host_name("lk_f16t_gemv_gu_q80_nax" sfx "_hd")]] [[kernel]] decltype(lk_f16t_gemv_q80_nax<true, true, VL>)\
      lk_f16t_gemv_q80_nax<true, true, VL>;
LKT_GEMV_Q80("", 16)
LKT_GEMV_Q80("_v32", 32)

// ---- few-row MX "GEMV" on tensor ops (Apple10+; the MX ports G / H, 2026-11-28): lk_f16t_gemv_q80_nax's structure
// on MX weights (BITS 88 = mxfp8 q u8 [N, K]; 84 = mxfp4 q u8 [N, K / 2]; E8M0 scales u8 [N, K / 32]; lk_mx.h).
// Each lane takes VL contiguous values of its two rows per 4 VL-k step (one 32-block: VL <= 32, kl % VL == 0), the
// fragment k index permuted the same way for A and B; the B fragment = exact f16(w) (half(float(raw) * scale), one
// rounding = dequant_mx*). 8 simdgroups split K; 32 output columns per threadgroup (GU: 16 gate + 16 up rows).
// K % (4 VL) == 0, N % 32 (GU: % 16) == 0.
template <uint BITS, bool GU, short VL>
[[kernel, max_total_threads_per_threadgroup(256)]] void lk_f16t_gemv_mx_nax(
    const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]], const device half* scl [[buffer(2)]],
    const device half* bia [[buffer(3)]], device half* D [[buffer(4)]], const device half* R [[buffer(5)]],
    const constant LkF16tGemmParams* p [[buffer(6)]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], uint3 tgp [[threadgroup_position_in_grid]]) {
  static_assert(VL == 16 || VL == 32, "VL: 16 or 32 values per lane and step");
  constexpr short WK = 8, BK = 4 * VL, TN = 2, OC = GU ? 16 : 32;
  constexpr short NW = BITS == 88 ? VL / 4 : VL / 8;  // 32-bit words per lane per row and step
  const short2 sc = lkt_coord(lane);
  const short fm = sc.y;
  const int kl = (VL / 4) * int(sc.x);
  const int M = p->M, N = p->N;
  const uint K = uint(p->K), G32 = K / 32, RB = BITS == 88 ? K : K / 2;  // row bytes
  const int col0 = int(tgp.x) * OC;
  const device uchar* su = reinterpret_cast<const device uchar*>(scl);
  const device uint* wq[TN][2];
  const device uchar* ws[TN][2];
  LKT_UNROLL
  for (short t = 0; t < TN; t++)
    LKT_UNROLL
    for (short r = 0; r < 2; r++) {
      const int n = GU ? (t == 0 ? col0 : N + col0) + fm + 8 * r : col0 + 16 * t + fm + 8 * r;
      wq[t][r] = reinterpret_cast<const device uint*>(q + size_t(n) * RB + uint(BITS == 88 ? kl : kl / 2));
      ws[t][r] = su + size_t(n) * G32;
    }
  const bool xr[2] = {fm < M, fm + 8 < M};
  const device half* xp[2] = {A + size_t(min(int(fm), M - 1)) * p->lda + kl,
                              A + size_t(min(int(fm) + 8, M - 1)) * p->lda + kl};
  lkt_ffrag C[TN];
  LKT_UNROLL
  for (short t = 0; t < TN; t++) C[t] = 0.0f;
  LKT_NO_UNROLL
  for (uint k = uint(sg) * BK; k < K; k += WK * BK) {
    half4 xs[2][VL / 4];
    LKT_UNROLL
    for (short r = 0; r < 2; r++)
      LKT_UNROLL
      for (short i = 0; i < VL / 4; i++)
        xs[r][i] = xr[r] ? *reinterpret_cast<const device half4*>(xp[r] + k + 4 * i) : half4(0.0h);
    uint wv[TN][2][NW];
    float hs[TN][2];
    const uint g = (k + uint(kl)) / 32, kw = (BITS == 88 ? k : k / 2) / 4;  // word offset of the step
    LKT_UNROLL
    for (short t = 0; t < TN; t++)
      LKT_UNROLL
      for (short r = 0; r < 2; r++) {
        LKT_UNROLL
        for (short l = 0; l < NW; l++) wv[t][r][l] = wq[t][r][kw + l];
        hs[t][r] = lk_mx_scale(ws[t][r][g], BITS);
      }
    LKT_UNROLL
    for (short f = 0; f < VL / 4; f++) {  // values 4f .. 4f + 3 of the lane's VL
      lkt_hfrag a;
      LKT_UNROLL
      for (short j = 0; j < 4; j++) {
        a[j] = xs[0][f][j];
        a[4 + j] = xs[1][f][j];
      }
      lkt_hfrag b[TN];
      LKT_UNROLL
      for (short t = 0; t < TN; t++)
        LKT_UNROLL
        for (short r = 0; r < 2; r++) {
          const half4 raw = BITS == 88 ? lk_mx8_raw4(wv[t][r][f])
                                       : lk_mx4_raw4((wv[t][r][f >> 1] >> (16 * (f & 1))) & 0xFFFFu);
          const half4 h = lk_mx_w4(raw, hs[t][r]);
          LKT_UNROLL
          for (short j = 0; j < 4; j++) b[t][4 * r + j] = h[j];
        }
      lkt_fmma<true, false>(C[0], C[1], a, b[0], b[1]);
    }
  }
  threadgroup float P[WK - 1][16][32];
  if (sg > 0)
    LKT_UNROLL
    for (short t = 0; t < TN; t++)
      LKT_UNROLL
      for (short i = 0; i < 8; i++) P[sg - 1][sc.y + (i >> 2) * 8][16 * t + sc.x + (i & 3)] = C[t][i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  LKT_UNROLL
  for (short i = 0; i < 8; i++) {
    const short r = sc.y + (i >> 2) * 8;
    if (r >= M) continue;
    float v[TN];
    LKT_UNROLL
    for (short t = 0; t < TN; t++) {
      v[t] = C[t][i];
      for (short w = 0; w < WK - 1; w++) v[t] += P[w][r][16 * t + sc.x + (i & 3)];
    }
    const short c = sc.x + (i & 3);
    if (GU) {
      D[size_t(r) * p->ldd + col0 + c] = half(lkt_silu_mul(v[0], v[1]));
    } else {
      LKT_UNROLL
      for (short t = 0; t < TN; t++) {
        const int col = col0 + 16 * t + c;
        float o = v[t];
        if (p->has_res) o += float(R[size_t(r) * p->ldr + col]);
        D[size_t(r) * p->ldd + col] = half(o);
      }
    }
  }
}
#define LKT_GEMV_MX(P, B, sfx, VL)                                                                                   \
  template [[host_name("lk_f16t_gemv_" P "_nax" sfx)]] [[kernel]] decltype(lk_f16t_gemv_mx_nax<B, false, VL>)        \
      lk_f16t_gemv_mx_nax<B, false, VL>;                                                                             \
  template [[host_name("lk_f16t_gemv_gu_" P "_nax" sfx)]] [[kernel]] decltype(lk_f16t_gemv_mx_nax<B, true, VL>)      \
      lk_f16t_gemv_mx_nax<B, true, VL>;
LKT_GEMV_MX("mx8", 88, "", 16)
LKT_GEMV_MX("mx8", 88, "_v32", 32)
LKT_GEMV_MX("mx4", 84, "", 16)
LKT_GEMV_MX("mx4", 84, "_v32", 32)


// ---- 64-key block-uniform prefill attention (2026-12-09, iPhone L1 2048 @ 6144 loser) --------------------------------
// lk_f16t_attn_blk_nax (blkpq + FS) with 64-key blocks: Q K^T of a whole block as ONE matmul2d(16, 64, HD) (Q in the
// op's left cooperative tensor, loaded once; K handed to MPP as a device view), so the row max / sum shuffles, the online
// rescale and the loop overhead run once per 64 keys instead of per 32 (at 2048 @ 6144 our per-key-block cost was ~5 %
// above MLX Swift's while the fixed cost was lower). Lossless: non-relaxed matmuls, P rounded to half for P V exactly as
// blkp (hand-fed 16 x 32 x 16 ops; the float-left reuse is not supported non-relaxed on the A20). Edge blocks (key end)
// hand-fed with guarded loads. FS: max on raw scores, scale folded into exp2, rescale skipped when no max moved.
template <int HD, int AL>
[[kernel]] void lk_f16t_attn_b64_nax(const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                                     const device half* vc [[buffer(2)]], const device long* pos [[buffer(3)]],
                                     device half* out [[buffer(4)]], constant LktGqaParams& p [[buffer(5)]],
                                     uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort nsg [[simdgroups_per_threadgroup]]) {
  constexpr int NC = HD / 16, KB = 64, NS = KB / 16;
  constexpr float kMin = -3.0e38f;
  const long pos0 = pos[0];
  const uint h = tg.y;
  if (h >= p.q_heads || pos0 < 0 || pos0 + long(p.t) > long(p.cap)) return;
  const uint bq = 16 * nsg, nqb = (p.t + bq - 1) / bq, q0 = (nqb - 1 - tg.x) * bq;
  const uint r0 = q0 + sg * 16;
  const int ldq = int(p.q_heads) * HD, ldk = int(p.kv_heads) * HD;
  const uint kvh = h / (p.q_heads / p.kv_heads), p0 = uint(pos0);
  const uint kend = p0 + min(p.t, q0 + bq);
  const uint kdiag = p0 + q0;
  const uint nkb = (kend + KB - 1) / KB, kb_mask = kdiag / KB;
  const short2 sc = lkt_coord(lane);
  const float qs = p.scale * M_LOG2E_F;
  const short qrows = r0 < p.t ? short(min(16u, p.t - r0)) : short(0);
  const bool qfull = qrows == 16;
  const device half* qb = q + size_t(r0) * ldq + h * HD;
  const device half* kp = kc + kvh * HD;
  const device half* vp = vc + kvh * HD;
  lkt_ffrag O[NC];
  LKT_UNROLL
  for (short c = 0; c < NC; c++) O[c] = lkt_ffrag(0.0f);
  float mx[2] = {kMin, kMin}, sm[2] = {0.0f, 0.0f};
  const long rowpos[2] = {pos0 + long(r0 + sc.y), pos0 + long(r0 + sc.y + 8)};
  using bq_ext = metal::dextents<int32_t, 2>;
  using bq_ten = metal::tensor<device half, bq_ext, metal::tensor_inline>;
  constexpr auto bq_desc = mpp::tensor_ops::matmul2d_descriptor(16, KB, HD, false, true, false,
                                                                 mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<bq_desc, execution_simdgroup> bq_op;
  auto bq_a = bq_op.template get_left_input_cooperative_tensor<half, half, float>();
  {
    bq_ten qv(const_cast<device half*>(qb), bq_ext(HD, max(1, int(qrows))), metal::array<int32_t, 2>{1, ldq});
    bq_a.load(qv);
  }
  auto sc_ = bq_op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(bq_a)>, bq_ten, float>();
  LKT_NO_UNROLL
  for (uint kb = 0; kb < nkb; kb++, kp += KB * ldk, vp += KB * ldk) {
    const uint k0 = kb * KB;
    const bool kfull = AL || k0 + KB <= kend;
    short kr[NS];
    LKT_UNROLL
    for (short b = 0; b < NS; b++) kr[b] = short(clamp(int(kend) - int(k0) - 16 * b, 0, 16));
    lkt_ffrag S[NS];
    if (kfull) {
      bq_ten kv(const_cast<device half*>(kp), bq_ext(HD, KB), metal::array<int32_t, 2>{1, ldk});
      bq_op.run(bq_a, kv, sc_);
      LKT_UNROLL
      for (short b = 0; b < NS; b++)
        LKT_UNROLL
        for (short i = 0; i < 8; i++) S[b][i] = sc_[8 * b + i];
    } else {
      LKT_UNROLL
      for (short b = 0; b < NS; b++) S[b] = lkt_ffrag(0.0f);
      LKT_NO_UNROLL
      for (short c = 0; c < NC; c++) {
        lkt_hfrag qf;
        if (qfull) lkt_fload(qf, qb + c * 16, ldq, sc);
        else lkt_fload_safe(qf, qb + c * 16, ldq, sc, qrows, short(16));
        LKT_UNROLL
        for (short b = 0; b < NS; b += 2) {
          lkt_hfrag b0, b1;
          lkt_fload_safe(b0, kp + (16 * b) * ldk + c * 16, ldk, sc, kr[b], short(16));
          lkt_fload_safe(b1, kp + (16 * b + 16) * ldk + c * 16, ldk, sc, kr[b + 1], short(16));
          lkt_fmma<true, false>(S[b], S[b + 1], qf, b0, b1);
        }
      }
    }
    if (kb >= kb_mask || !kfull) {
      LKT_UNROLL
      for (short b = 0; b < NS; b++)
        LKT_UNROLL
        for (short e = 0; e < 8; e++) {
          const long ka = long(k0 + 16 * b + sc.x + (e & 3));
          if (ka >= long(kend) || ka > rowpos[e >> 2]) S[b][e] = kMin;
        }
    }
    float fac[2];
    LKT_UNROLL
    for (short i = 0; i < 2; i++) {
      float m = mx[i];
      LKT_UNROLL
      for (short b = 0; b < NS; b++)
        LKT_UNROLL
        for (short j = 0; j < 4; j++) m = max(m, S[b][i * 4 + j]);
      m = max(m, simd_shuffle_xor(m, ushort(1)));
      m = max(m, simd_shuffle_xor(m, ushort(8)));
      const float mq = m * qs;
      float ls = 0.0f;
      LKT_UNROLL
      for (short b = 0; b < NS; b++)
        LKT_UNROLL
        for (short j = 0; j < 4; j++) {
          const float e = exp2(fma(S[b][i * 4 + j], qs, -mq));
          S[b][i * 4 + j] = e;
          ls += e;
        }
      fac[i] = mx[i] == m ? 1.0f : exp2((mx[i] - m) * qs);
      mx[i] = m;
      ls += simd_shuffle_xor(ls, ushort(1));
      ls += simd_shuffle_xor(ls, ushort(8));
      sm[i] = sm[i] * fac[i] + ls;
    }
    if (!simd_all(fac[0] == 1.0f && fac[1] == 1.0f))
      LKT_UNROLL
      for (short c = 0; c < NC; c++)
        LKT_UNROLL
        for (short e = 0; e < 8; e++) O[c][e] *= fac[e >> 2];
    simdgroup_barrier(mem_flags::mem_none);
    LKT_UNROLL
    for (short b = 0; b < NS; b++) {
      lkt_hfrag ph;
      LKT_UNROLL
      for (short e = 0; e < 8; e++) ph[e] = half(S[b][e]);
      LKT_UNROLL
      for (short c2 = 0; c2 < NC; c2 += 2) {
        lkt_hfrag v0, v1;
        const device half* vr = vp + (16 * b) * ldk + c2 * 16;
        if (kfull) {
          lkt_fload(v0, vr, ldk, sc);
          lkt_fload(v1, vr + 16, ldk, sc);
        } else {
          lkt_fload_safe(v0, vr, ldk, sc, kr[b], short(16));
          lkt_fload_safe(v1, vr + 16, ldk, sc, kr[b], short(16));
        }
        lkt_fmma<false, false>(O[c2], O[c2 + 1], ph, v0, v1);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_none);
  device half* ob = out + size_t(r0) * ldq + h * HD;
  LKT_UNROLL
  for (short i = 0; i < 2; i++) {
    const short row = sc.y + 8 * i;
    if (row >= qrows) continue;
    const float inv = 1.0f / sm[i];
    LKT_UNROLL
    for (short c = 0; c < NC; c++)
      LKT_UNROLL
      for (short j = 0; j < 4; j++) ob[row * ldq + c * 16 + sc.x + j] = half(O[c][i * 4 + j] * inv);
  }
}
template [[host_name("lk_f16t_attn_b64_nax_hd64")]] [[kernel]] decltype(lk_f16t_attn_b64_nax<64, 0>) lk_f16t_attn_b64_nax<64, 0>;
template [[host_name("lk_f16t_attn_b64_nax_a_hd64")]] [[kernel]] decltype(lk_f16t_attn_b64_nax<64, 1>) lk_f16t_attn_b64_nax<64, 1>;
