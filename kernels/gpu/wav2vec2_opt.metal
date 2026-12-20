// wav2vec2 optimized-graph kernels (docs/impl-notes/wav2vec2-port-plan.md "Fusion plan", W2V.10). Every activation f32,
// weights f32. The big GEMMs (conv1-6, projection, positional conv, encoder) run on the steel GEMM tiles
// (gemm_steel.metal) through kernels/gpu/wav2vec2_gpu.cpp; this file holds the feature extractor's first layer and the
// glue. Python ops: python/lokinfer/ops/f16_gpu.py ("wav2vec2" section).
#include <metal_stdlib>
using namespace metal;

#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// ---- conv0 + GroupNorm statistics: y[t, c] = sum_k w[c, k] x[5 t + k] (Ci = 1, K = 10, stride 5, no bias) for a
// 64-row chunk, plus the chunk's per-channel (mean, M2) (Welford in row order). One threadgroup (one thread per output
// channel, C <= 1024) per chunk; the chunk's samples sit in threadgroup memory.
constant constexpr uint kW2vC0Rows = 64;
struct LkW2vConv0Params {
  uint n, l0, c, k, stride;
};
kernel void lk_w2v_conv0_stats(const device float* x [[buffer(0)]], const device float* w [[buffer(1)]],
                               device float* y [[buffer(2)]], device float* stats [[buffer(3)]],
                               constant LkW2vConv0Params& p [[buffer(4)]], uint chunk [[threadgroup_position_in_grid]],
                               uint c [[thread_position_in_threadgroup]], uint nth [[threads_per_threadgroup]]) {
  threadgroup float xs[kW2vC0Rows * 8 + 16];  // (rows - 1) stride + k <= 64 x 5 + 10 (stride <= 8, k <= 16 checked)
  const uint t0 = chunk * kW2vC0Rows, rows = min(kW2vC0Rows, p.l0 - t0);
  const uint s0 = t0 * p.stride, ns = (rows - 1) * p.stride + p.k;
  for (uint i = c; i < ns; i += nth) xs[i] = x[s0 + i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (c >= p.c) return;
  float wr[16];
  for (uint k = 0; k < p.k; ++k) wr[k] = w[c * p.k + k];
  float mean = 0.0f, m2 = 0.0f;
  for (uint r = 0; r < rows; ++r) {
    float acc = 0.0f;
    for (uint k = 0; k < p.k; ++k) acc = fma(wr[k], xs[r * p.stride + k], acc);
    y[size_t(t0 + r) * p.c + c] = acc;
    const float d = acc - mean;
    mean += d / float(r + 1);
    m2 = fma(d, acc - mean, m2);
  }
  stats[(size_t(chunk) * p.c + c) * 2] = mean;
  stats[(size_t(chunk) * p.c + c) * 2 + 1] = m2;
}

// W2V.12: the same with K / stride compile-time (wav2vec2's conv0: K 10, stride 5). The generic kernel's runtime-indexed
// wr[k] compiled to a 16-way select chain per tap (36 icmpsel; 2.6 ms of the 20 s pass at 53 GB/s); here the taps
// unroll into registers. The Welford step keeps the exact divide: a reciprocal step (0.38 ms) moved real-speech logits
// past the test bounds (max abs 0.87 -> 1.22 on a 30 s recording), two-pass chunk stats failed one case too (0.68 ms).
template <uint K, uint S>
kernel void lk_w2v_conv0_stats_t(const device float* x [[buffer(0)]], const device float* w [[buffer(1)]],
                                 device float* y [[buffer(2)]], device float* stats [[buffer(3)]],
                                 constant LkW2vConv0Params& p [[buffer(4)]], uint chunk [[threadgroup_position_in_grid]],
                                 uint c [[thread_position_in_threadgroup]], uint nth [[threads_per_threadgroup]]) {
  threadgroup float xs[kW2vC0Rows * S + K];
  const uint t0 = chunk * kW2vC0Rows, rows = min(kW2vC0Rows, p.l0 - t0);
  const uint s0 = t0 * S, ns = (rows - 1) * S + K;
  for (uint i = c; i < ns; i += nth) xs[i] = x[s0 + i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (c >= p.c) return;
  float wr[K];
#pragma unroll
  for (uint k = 0; k < K; ++k) wr[k] = w[c * K + k];
  float mean = 0.0f, m2 = 0.0f;
  device float* yc = y + size_t(t0) * p.c + c;
  for (uint r = 0; r < rows; ++r) {
    float acc = 0.0f;
#pragma unroll
    for (uint k = 0; k < K; ++k) acc = fma(wr[k], xs[r * S + k], acc);
    yc[size_t(r) * p.c] = acc;
    const float d = acc - mean;
    mean += d / float(r + 1);  // exact divide (as the generic kernel): see above
    m2 = fma(d, acc - mean, m2);
  }
  stats[(size_t(chunk) * p.c + c) * 2] = mean;
  stats[(size_t(chunk) * p.c + c) * 2 + 1] = m2;
}
template [[host_name("lk_w2v_conv0_stats_k10s5")]] kernel void lk_w2v_conv0_stats_t<10, 5>(
    const device float*, const device float*, device float*, device float*, constant LkW2vConv0Params&, uint, uint, uint);

// ---- the processor's normalization over many threadgroups (W2V.12; the basic kernel is one 1024-thread threadgroup
// at ~11 GB/s): the same two-pass statistics (sum -> mean, then sum of squared deviations), with per-threadgroup
// partials in scratch[2 G]. Every threadgroup re-reduces the G <= 256 partials itself (no merge dispatch). Stage 0:
// partial sums; stage 1: mean, partial squared deviations; stage 2: mean / den, y = (x - mean) / den.
struct LkW2vNormMtParams {
  uint n, g;
  float eps;
};
inline float lk_w2vo_tgsum(float s, threadgroup float* sh, uint sg, uint lane) {
  s = simd_sum(s);
  if (lane == 0) sh[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  for (uint k = 0; k < 8; ++k) t += sh[k];  // 256 threads = 8 simdgroups
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}
template <uint STAGE>
kernel void lk_w2v_norm_mt(const device float* x [[buffer(0)]], device float* y [[buffer(1)]],
                           device float* part [[buffer(2)]], constant LkW2vNormMtParams& p [[buffer(3)]],
                           uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sh[8];
  const uint stride = p.g * 256;
  if (STAGE == 0) {
    float s = 0.0f;
    for (uint i = tg * 256 + lid; i < p.n; i += stride) s += x[i];
    s = lk_w2vo_tgsum(s, sh, sg, lane);
    if (lid == 0) part[tg] = s;
    return;
  }
  const float mean = lk_w2vo_tgsum(lid < p.g ? part[lid] : 0.0f, sh, sg, lane) / float(p.n);
  if (STAGE == 1) {
    float q = 0.0f;
    for (uint i = tg * 256 + lid; i < p.n; i += stride) {
      const float d = x[i] - mean;
      q = fma(d, d, q);
    }
    q = lk_w2vo_tgsum(q, sh, sg, lane);
    if (lid == 0) part[p.g + tg] = q;
    return;
  }
  const float var = lk_w2vo_tgsum(lid < p.g ? part[p.g + lid] : 0.0f, sh, sg, lane) / float(p.n);
  const float den = sqrt(var + p.eps);
  for (uint i = tg * 256 + lid; i < p.n; i += stride) y[i] = (x[i] - mean) / den;
}
#define LK_W2V_NORM_MT(S)                                                                                             \
  template [[host_name("lk_w2v_norm_mt" #S)]] kernel void lk_w2v_norm_mt<S>(                                         \
      const device float*, device float*, device float*, constant LkW2vNormMtParams&, uint, uint, uint, uint);
LK_W2V_NORM_MT(0)
LK_W2V_NORM_MT(1)
LK_W2V_NORM_MT(2)

// ---- merge the chunks' (mean, M2) per channel (Chan's pairwise update, chunks in order) -> affine[3, C] = (mean,
// g / sqrt(var + eps), b), population variance over the l0 rows. One thread per channel.
struct LkW2vGnMergeParams {
  uint l0, c, chunks;
  float eps;
};
kernel void lk_w2v_gn_merge(const device float* stats [[buffer(0)]], const device float* g [[buffer(1)]],
                            const device float* b [[buffer(2)]], device float* affine [[buffer(3)]],
                            constant LkW2vGnMergeParams& p [[buffer(4)]], uint c [[thread_position_in_grid]]) {
  if (c >= p.c) return;
  float n = 0.0f, mean = 0.0f, m2 = 0.0f;
  for (uint i = 0; i < p.chunks; ++i) {
    const float nb = float(min(kW2vC0Rows, p.l0 - i * kW2vC0Rows));
    const float mb = stats[(size_t(i) * p.c + c) * 2], m2b = stats[(size_t(i) * p.c + c) * 2 + 1];
    const float nn = n + nb, d = mb - mean;
    mean += d * (nb / nn);
    m2 += m2b + d * d * (n * nb / nn);
    n = nn;
  }
  affine[c] = mean;
  affine[p.c + c] = g[c] / sqrt(m2 / n + p.eps);
  affine[2 * p.c + c] = b[c];
}

// erfc(z), relative error < 1.2e-7 (Chebyshev fit): 1 + erf(z) = erfc(-z) keeps GELU's negative tail accurate.
inline float lk_w2vo_erfc(float z) {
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
inline float lk_w2vo_gelu(float v) { return 0.5f * v * lk_w2vo_erfc(-v * 0.70710678118654752f); }

// ---- GroupNorm apply + GELU: out[t, c] = gelu((y[t, c] - mean[c]) * s[c] + b[c]), 4 channels per thread (C % 4 == 0).
struct LkW2vGnGeluParams {
  uint rows, c;
};
kernel void lk_w2v_gn_gelu(const device float4* y [[buffer(0)]], const device float* affine [[buffer(1)]],
                           device float4* out [[buffer(2)]], constant LkW2vGnGeluParams& p [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
  const uint c4 = p.c / 4;
  if (i >= p.rows * c4) return;
  const uint c = (i % c4) * 4;
  const float4 m = float4(affine[c], affine[c + 1], affine[c + 2], affine[c + 3]);
  const float4 s = float4(affine[p.c + c], affine[p.c + c + 1], affine[p.c + c + 2], affine[p.c + c + 3]);
  const float4 bb = float4(affine[2 * p.c + c], affine[2 * p.c + c + 1], affine[2 * p.c + c + 2], affine[2 * p.c + c + 3]);
  const float4 v = (y[i] - m) * s + bb;
  out[i] = float4(lk_w2vo_gelu(v.x), lk_w2vo_gelu(v.y), lk_w2vo_gelu(v.z), lk_w2vo_gelu(v.w));
}

// ---- group-major zero-padded copy for the positional conv: xg[g, t', c'] = x[t' - pad, g cg + c'] for
// pad <= t' < pad + T, else 0. Each group then is a GEMM whose row t is the contiguous window xg[g, t : t + k, :].
struct LkW2vGroupPadParams {
  uint t, c, groups, pad;
};
kernel void lk_w2v_group_pad(const device float* x [[buffer(0)]], device float* xg [[buffer(1)]],
                             constant LkW2vGroupPadParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  const uint cg = p.c / p.groups, tp = p.t + 2 * p.pad;
  if (i >= p.groups * tp * cg) return;
  const uint cc = i % cg, tt = (i / cg) % tp, g = i / (cg * tp);
  xg[i] = (tt >= p.pad && tt < p.pad + p.t) ? x[size_t(tt - p.pad) * p.c + g * cg + cc] : 0.0f;
}

#include "lk_mma.h"

// ---- flash attention on simdgroup matrices (head_dim 64, full / non-causal) over the fused, biased qkv projection
// qkv f16[T, 3D] (q | k | v, written as f16 by the qkv GEMM) -> out f32[T, D]. Precision = what attention kernels
// do in general (FlashAttention, MLX SDPA, llama.cpp, whisper.cpp, lokinfer's LLM attention): f16 Q / K / V / P
// fragments, f32 accumulators (S = Q K^T, O += P V), f32 online softmax (user decision 2026-12-20; the f32-input
// kernel was ALU-bound at the reference's utilization on a 68-GPR occupancy cliff and lost 1-2 % at 30 s to the
// reference's fp16 attention).
// One threadgroup per (BQ = NS x 8 query block, head): NS simdgroups x 8 query rows; q (pre-scaled by log2(e) /
// sqrt(64): exp2 softmax) goes from device memory into registers as 8x8 half fragments; each BK-key K / V tile is
// staged in threadgroup memory (half) and shared by the NS simdgroups. KT 1 stores K transposed ([dim][key], row
// padding PK halves) so the K^T fragment is one half2 read. Every fragment / staging address is a per-lane base plus
// compile-time offsets (integer adds share the FP32 pipes), and the tail key tile is peeled (full tiles load
// unmasked). Fragments (lkm convention): lane l holds row fm = lkm::lane_coord(l).y, columns fn, fn + 1, so a row's 8
// values live on the 4 lanes that differ in bits 0 and 3 (shuffle-xor 1 and 8); the score fragments, rounded to
// half, are the P operand of P V. f32-input history (all deleted, docs/optimization-diaries/wav2vec2-mac-gpu.md):
// 16 query rows per simdgroup, 4 / 16 simdgroups, BK 16 / 48 / 64, lazy rescale, shared K / V buffer, direct device
// fragment reads, register-transposed K staging, late row-sum reduce, idle-simdgroup skip, paired 128-bit loads.
struct LkW2vFaParams {
  uint t, d;
  float qscale;
};
template <int NS, int BK, int KT, int PK, bool TAIL>
METAL_FUNC void lk_w2v_fah_tile(const device half* kvrow, uint ld3, uint dd, uint nvalid, threadgroup half* ks,
                                threadgroup half* vs, const threadgroup half* kp, const threadgroup half* vp, uint lr,
                                short fn, const thread half2 (&qf)[8], thread float2 (&of)[8], thread float& m,
                                thread float& l) {
  constexpr int HD = 64, LD = HD + 8, NJ = BK / 8, LDT = BK + PK;
  constexpr int RS = NS * 32 / 16, IT = BK / RS;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  LKM_UNROLL
  for (int it = 0; it < IT; ++it) {
    half4 kv = 0.0h, vv = 0.0h;
    if (!TAIL || lr + it * RS < nvalid) {  // rows past the last key stay 0 (garbage x 0 probability could be NaN)
      const device half* src = kvrow + size_t(it * RS) * ld3;
      kv = *(const device half4*)src;
      vv = *(const device half4*)(src + dd);
    }
    if (KT == 1) {
      ks[it * RS] = kv.x;
      ks[LDT + it * RS] = kv.y;
      ks[2 * LDT + it * RS] = kv.z;
      ks[3 * LDT + it * RS] = kv.w;
    } else {
      *(threadgroup half4*)(ks + it * RS * LD) = kv;
    }
    *(threadgroup half4*)(vs + it * RS * LD) = vv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float2 s[NJ];
  LKM_UNROLL
  for (int j = 0; j < NJ; ++j) {
    s[j] = float2(0.0f);
    LKM_UNROLL
    for (int d = 0; d < 8; ++d) {
      const half2 kt = KT == 1 ? *(const threadgroup half2*)(kp + d * 8 * LDT + j * 8)
                               : half2(kp[j * 8 * LD + d * 8], kp[j * 8 * LD + LD + d * 8]);
      lkm::frag_mma(s[j], qf[d], kt);
    }
  }
  float mx = m;
  LKM_UNROLL
  for (int j = 0; j < NJ; ++j) {
    if (TAIL) {
      if (uint(j * 8 + fn) >= nvalid) s[j].x = -INFINITY;
      if (uint(j * 8 + fn + 1) >= nvalid) s[j].y = -INFINITY;
    }
    mx = max(mx, max(s[j].x, s[j].y));
  }
  mx = max(mx, simd_shuffle_xor(mx, 1));
  mx = max(mx, simd_shuffle_xor(mx, 8));
  float rs = 0.0f;
  half2 ph[NJ];
  LKM_UNROLL
  for (int j = 0; j < NJ; ++j) {
    const float2 e = exp2(s[j] - mx);
    rs += e.x + e.y;
    ph[j] = half2(e);
  }
  rs += simd_shuffle_xor(rs, 1);
  rs += simd_shuffle_xor(rs, 8);
  const float corr = exp2(m - mx);
  l = l * corr + rs;
  m = mx;
  LKM_UNROLL
  for (int d = 0; d < 8; ++d) {
    of[d] *= corr;
    LKM_UNROLL
    for (int j = 0; j < NJ; ++j) {
      const half2 vf = *(const threadgroup half2*)(vp + j * 8 * LD + d * 8);
      lkm::frag_mma(of[d], ph[j], vf);
    }
  }
}
template <int NS, int BK, int KT, int PK>
kernel void lk_w2v_fah(const device half* qkv [[buffer(0)]], device float* out [[buffer(1)]],
                       constant LkW2vFaParams& p [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane_ [[thread_index_in_simdgroup]],
                       uint lid [[thread_index_in_threadgroup]]) {
  constexpr int HD = 64, LD = HD + 8, BQ = NS * 8, LDT = BK + PK;
  threadgroup half Ks[KT == 1 ? HD * LDT : BK * LD];
  threadgroup half Vs[BK * LD];
  const uint q0 = tg.x * BQ, ld3 = 3 * p.d, ho = tg.y * HD;
  const short2 lc = lkm::lane_coord(ushort(lane_));
  const short fn = lc.x, fm = lc.y;
  half2 qf[8];
  float2 of[8];
  {
    const uint row = min(q0 + sg * 8 + fm, p.t - 1);
    const device half* qr = qkv + size_t(row) * ld3 + ho + fn;
    LKM_UNROLL
    for (int d = 0; d < 8; ++d) {
      qf[d] = half2(float2(*(const device half2*)(qr + d * 8)) * p.qscale);
      of[d] = float2(0.0f);
    }
  }
  float m = -INFINITY, l = 0.0f;
  const uint lr = lid / 16, lcol = (lid % 16) * 4;
  threadgroup half* ks = KT == 1 ? Ks + lcol * LDT + lr : Ks + lr * LD + lcol;  // this thread's staging slots
  threadgroup half* vs = Vs + lr * LD + lcol;
  const threadgroup half* kp = KT == 1 ? Ks + fm * LDT + fn : Ks + fn * LD + fm;  // this lane's fragment bases
  const threadgroup half* vp = Vs + fm * LD + fn;
  const device half* kvrow = qkv + p.d + ho + lcol + size_t(lr) * ld3;  // K row lr of the first tile (V = + D)
  const size_t tstep = size_t(BK) * ld3;
  uint kb = 0;
  for (; kb + BK <= p.t; kb += BK, kvrow += tstep)
    lk_w2v_fah_tile<NS, BK, KT, PK, false>(kvrow, ld3, p.d, BK, ks, vs, kp, vp, lr, fn, qf, of, m, l);
  if (kb < p.t) lk_w2v_fah_tile<NS, BK, KT, PK, true>(kvrow, ld3, p.d, p.t - kb, ks, vs, kp, vp, lr, fn, qf, of, m, l);
  const uint row = q0 + sg * 8 + fm;
  if (row >= p.t) return;
  const float inv = 1.0f / l;
  device float* o = out + size_t(row) * p.d + ho + fn;
  LKM_UNROLL
  for (int d = 0; d < 8; ++d) *(device float2*)(o + d * 8) = of[d] * inv;
}
#define LK_W2V_FAH(NS, BK, KT, PK, NAME)                                                                            \
  template [[host_name(NAME)]] [[kernel]] void lk_w2v_fah<NS, BK, KT, PK>(                                        \
      const device half*, device float*, constant LkW2vFaParams&, uint2, uint, uint, uint);
// per-shape picks (race 16:01-16:05, mha 1 / 5 / 10 / 20 / 30 s): s8_k32_t1 below 384 frames, s4_k16_t1 above
// (0.808 / 0.941 / 0.962 at 10-30 s); raced and deleted: K not transposed, 4 / 2 simdgroups x 32 / 64 keys, 8 x 16 /
// 64 keys, K^T padding 4 (16:01: 30 s 1.006-1.017, 2 simdgroups / 64 keys at 90 GPRs 1.04-1.11).
LK_W2V_FAH(8, 32, 1, 8, "lk_w2v_fah_s8_k32_t1")
LK_W2V_FAH(4, 16, 1, 8, "lk_w2v_fah_s4_k16_t1")
// ---- epilogue functors (lkm BlockMMA::apply_epilogue)
struct LkW2vAdd {
  METAL_FUNC float apply(float a, float b) const { return a + b; }
};
struct LkW2vGelu {
  METAL_FUNC float apply(float v) const { return lk_w2vo_gelu(v); }
};


// ---- the W2V GEMM family (W2V.11). D[M, N] = epi(A f32 (row stride lda, K columns) @ B f16 [K, N]); epi = + bias,
// then exact GELU (act 1) or + residual R[M, N] (has_res). f32 A tiles and math, f16 B tiles: every tensor of the
// base-960h checkpoint is exactly representable in f16, so the weights are stored f16 losslessly (B traffic and
// threadgroup memory halve). History: the generic f32 steel kernel (64x64x16, 124 GPRs) lost 20-40 % to MLX fp16 at
// large M; an f32-B family on lkm::Gemm reached ~parity (deleted 13:35); f16 B won most mid shapes.
// Research 2026-12-20: MLX steel GEMM 64x64x16 2x2 (f32 and f16 alike, padded rows, swizzle); metal-flash-attention's
// f32 GEMM 48x48x24; mixed f32 x f16 Metal GEMMs (mlx-native dense_gemm, 32x32x16 2x2).
struct LkW2vGemmParams {
  int M, N, K, lda, ldb, ldd, ldr, tiles_n, tiles_m, swizzle_log, k_iters;
  uint has_bias, act, has_res;
};
// SH (shifted last row tile; needs M >= BM, N % BN == 0, K % BK == 0, D not aliasing R): the last row tile starts at
// M - BM (overlapping the previous one, which writes the same values), so every tile is full: no edge code in the
// kernel (fewer GPRs) and one dispatch (a separate edge dispatch lost: a second dependent K walk).
// TD = output type: float, or half for the qkv projection (attention reads f16 Q / K / V like every attention
// kernel: f16 inputs, f32 accumulation and softmax; user decision 2026-12-20).
// AH (W2V.12 experiment): the A tile staged as f16 (f32 activations rounded at the staging copy, as every f16
// framework feeds its GEMMs) -> half x half MMAs with f32 accumulators (lkm::HalfFrag): half the A threadgroup
// traffic and fragment registers. Same copy pattern as lkm::Loader (A: K along the columns), converting each run.
template <short BROWS, short BCOLS, short DLD, short TGP>
struct LkW2vLoadAH {
  static constant constexpr short VW = lkm::run_width(short(BROWS * BCOLS / TGP), BCOLS);
  static constant constexpr short TCOLS = BCOLS / VW;
  static constant constexpr short TROWS = TGP / TCOLS;
  static constant constexpr short PASSES = (BROWS + TROWS - 1) / TROWS;
  static constant constexpr bool EVEN = PASSES * TROWS == BROWS && TGP % TCOLS == 0;
  struct RunF { float v[VW]; };
  struct RunH { half v[VW]; };
  const int ld;
  const short bi, bj;
  threadgroup half* dst;
  const device float* src;
  METAL_FUNC LkW2vLoadAH(const device float* src_, const int ld_, threadgroup half* dst_, ushort sg, ushort lane)
      : ld(ld_), bi(short((sg * 32 + lane) / TCOLS)), bj(short(VW * ((sg * 32 + lane) % TCOLS))),
        dst(dst_ + bi * DLD + bj), src(src_ + size_t(bi) * ld_ + bj) {}
  METAL_FUNC void cvt(threadgroup half* d, const device float* s) const {
    const RunF f = *reinterpret_cast<const device RunF*>(s);
    RunH h;
    LKM_UNROLL
    for (short e = 0; e < VW; ++e) h.v[e] = half(f.v[e]);
    *reinterpret_cast<threadgroup RunH*>(d) = h;
  }
  METAL_FUNC bool row_in(short r) const { return EVEN || bi + r * TROWS < min(BROWS, short(TROWS * (r + 1))); }
  METAL_FUNC void load_unsafe() const {
    LKM_UNROLL
    for (short r = 0; r < PASSES; ++r)
      if (row_in(r)) cvt(dst + r * TROWS * DLD, src + size_t(r * TROWS) * ld);
  }
  METAL_FUNC void load_rows(short valid_rows) const {
    LKM_UNROLL
    for (short r = 0; r < PASSES; ++r) {
      if (!row_in(r)) continue;
      if (bi + r * TROWS < valid_rows) cvt(dst + r * TROWS * DLD, src + size_t(r * TROWS) * ld);
      else *reinterpret_cast<threadgroup RunH*>(dst + r * TROWS * DLD) = RunH{};
    }
  }
  METAL_FUNC void next() thread { src += BCOLS; }
};
template <bool AH, short BM, short BK, short LDA, short TGP>
struct LkW2vASel {
  using T = float;
  using frag = float;
  using loader = lkm::Loader<float, BM, BK, LDA, true, TGP>;
};
template <short BM, short BK, short LDA, short TGP>
struct LkW2vASel<true, BM, BK, LDA, TGP> {
  using T = half;
  using frag = lkm::HalfFrag;
  using loader = LkW2vLoadAH<BM, BK, LDA, TGP>;
};
template <int BM, int BN, int BK, int WM, int WN, bool SH = false, typename TD = float, bool AH = false>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void lk_w2v_gemm_h(
    const device float* A [[buffer(0)]], const device half* B [[buffer(1)]], const device float* bias [[buffer(2)]],
    device TD* D [[buffer(3)]], const device float* R [[buffer(4)]], const constant LkW2vGemmParams* p [[buffer(5)]],
    uint simd_lane_id [[thread_index_in_simdgroup]], uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short pa = AH ? 8 : 4, pb = 8;  // 16 bytes of padding per staged row
  constexpr short lda_tgp = BK + pa, ldb_tgp = BN + pb;
  constexpr short tgp = WM * WN * 32;
  using asel = LkW2vASel<AH, BM, BK, lda_tgp, tgp>;
  using loader_a_t = typename asel::loader;
  using loader_b_t = lkm::Loader<half, BK, BN, ldb_tgp, false, tgp>;
  using mma_t = lkm::BlockMMA<typename asel::T, TD, BM, BN, BK, WM, WN, false, false, lda_tgp, ldb_tgp, typename asel::frag>;
  threadgroup typename asel::T As[BM * lda_tgp];
  threadgroup half Bs[BK * ldb_tgp];
  const int swz = p->swizzle_log;
  const int tx = int(tid.x) >> swz, ty = (int(tid.y) << swz) + (int(tid.x) & ((1 << swz) - 1));
  if (tx >= p->tiles_n || ty >= p->tiles_m) return;
  const int c_row = SH ? min(ty * BM, p->M - BM) : ty * BM, c_col = tx * BN;
  A += size_t(c_row) * p->lda;
  B += c_col;
  D += size_t(c_row) * p->ldd + c_col;
  thread loader_a_t la(A, p->lda, As, simd_group_id, simd_lane_id);
  thread loader_b_t lb(B, p->ldb, Bs, simd_group_id, simd_lane_id);
  thread mma_t mma_op(simd_group_id, simd_lane_id);
  const short tgp_bm = SH ? BM : min(BM, p->M - c_row), tgp_bn = SH ? BN : min(BN, p->N - c_col);
  const bool full = SH || (tgp_bm == BM && tgp_bn == BN);
  // the runner guarantees K % BK == 0 (768 / 3072 / 512 / 1536 / 1024)
  if (full) {
    for (int k = 0; k < p->k_iters; ++k) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      la.load_unsafe();
      lb.load_unsafe();
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(As, Bs);
      la.next();
      lb.next();
    }
  } else {
    for (int k = 0; k < p->k_iters; ++k) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      la.load_rows(tgp_bm);
      lb.load_safe(short2(tgp_bn, BK));
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(As, Bs);
      la.next();
      lb.next();
    }
  }
  if (SH) {
    if (p->has_bias) mma_op.apply_epilogue(bias + c_col, 0, 1, LkW2vAdd());
    if (p->act == 1) mma_op.apply_epilogue(LkW2vGelu());
    if (p->has_res) mma_op.apply_epilogue(R + size_t(c_row) * p->ldr + c_col, p->ldr, 1, LkW2vAdd());
    mma_op.store_result(D, p->ldd);
    return;
  }
  const short2 dims(tgp_bn, tgp_bm);
  if (p->has_bias) mma_op.apply_epilogue_safe(bias + c_col, 0, 1, dims, LkW2vAdd());
  if (p->act == 1) mma_op.apply_epilogue(LkW2vGelu());
  if (p->has_res) mma_op.apply_epilogue_safe(R + size_t(c_row) * p->ldr + c_col, p->ldr, 1, dims, LkW2vAdd());
  if (full) mma_op.store_result(D, p->ldd);
  else mma_op.store_result_safe(D, p->ldd, dims);
}
#define LK_W2V_GEMM_HS(BM, BN, BK, WM, WN, SH, TD, NAME) LK_W2V_GEMM_HSA(BM, BN, BK, WM, WN, SH, TD, false, NAME)
#define LK_W2V_GEMM_HSA(BM, BN, BK, WM, WN, SH, TD, AH, NAME)                                                         \
  template [[host_name(NAME)]] [[kernel]] void lk_w2v_gemm_h<BM, BN, BK, WM, WN, SH, TD, AH>(                        \
      const device float*, const device half*, const device float*, device TD*, const device float*,                 \
      const constant LkW2vGemmParams*, uint, uint, uint3);
#define LK_W2V_GEMM_H(BM, BN, BK, WM, WN, NAME)                                                                       \
  LK_W2V_GEMM_HS(BM, BN, BK, WM, WN, false, float, NAME)                                                              \
  LK_W2V_GEMM_HS(BM, BN, BK, WM, WN, true, float, NAME "_sh")                                                         \
  LK_W2V_GEMM_HS(BM, BN, BK, WM, WN, false, half, NAME "_ho")                                                         \
  LK_W2V_GEMM_HS(BM, BN, BK, WM, WN, true, half, NAME "_ho_sh")                                                      \
  LK_W2V_GEMM_HSA(BM, BN, BK, WM, WN, false, float, true, NAME "_ah")                                                 \
  LK_W2V_GEMM_HSA(BM, BN, BK, WM, WN, true, float, true, NAME "_ah_sh")                                               \
  LK_W2V_GEMM_HSA(BM, BN, BK, WM, WN, false, half, true, NAME "_ho_ah")                                               \
  LK_W2V_GEMM_HSA(BM, BN, BK, WM, WN, true, half, true, NAME "_ho_ah_sh")
LK_W2V_GEMM_H(64, 64, 16, 2, 2, "lk_w2v_gemm_h_64x64x16_2x2")
LK_W2V_GEMM_H(32, 64, 16, 2, 2, "lk_w2v_gemm_h_32x64x16_2x2")
LK_W2V_GEMM_H(32, 32, 32, 2, 2, "lk_w2v_gemm_h_32x32x32_2x2")
LK_W2V_GEMM_H(16, 32, 32, 1, 2, "lk_w2v_gemm_h_16x32x32_1x2")
// W2V.12 experiment: K 32 per barrier pair on the large-M tile (32 MMAs per simdgroup between barriers, was 16)
LK_W2V_GEMM_H(32, 64, 32, 2, 2, "lk_w2v_gemm_h_32x64x32_2x2")

// ---- CTC head on simdgroup matrices: logits = h @ w + b (h f32[T, K], w f16[K, 32], b f16[32]) and the natural-log
// softmax over the 32 tokens. One threadgroup per 8 frames; its 4 simdgroups split K (K / 4 each, 8x8 MMAs straight
// from device memory: the 48 KB head weight stays in cache), partials summed through threadgroup memory; simdgroup 0
// adds the bias and does the log-softmax in the fragment layout (a row's 32 values = 4 fragments x 2 values on the 4
// lanes that differ in bits 0 and 3). The scalar head (one simdgroup per frame, a 768-long serial FMA chain per lane)
// was latency-bound: 2-8x slower than the reference.
struct LkW2vHeadMmaParams {
  uint t, k;
};
kernel void lk_w2v_ctc_head_mma(const device float* h [[buffer(0)]], const device half* w [[buffer(1)]],
                                const device half* b [[buffer(2)]], device float* logits [[buffer(3)]],
                                device float* logp [[buffer(4)]], constant LkW2vHeadMmaParams& p [[buffer(5)]],
                                uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane_ [[thread_index_in_simdgroup]]) {
  threadgroup float2 red[3][4][32];
  const short2 lc = lkm::lane_coord(ushort(lane_));
  const short fn = lc.x, fm = lc.y;
  const uint r = tg * 8 + fm, row = min(r, p.t - 1), kc = p.k / 4, k0 = sg * kc;
  const device float* hr = h + size_t(row) * p.k + fn;
  float2 c[4] = {float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f)};
  for (uint k = k0; k < k0 + kc; k += 8) {
    const float2 a = *(const device float2*)(hr + k);
    const device half* wr = w + size_t(k + fm) * 32 + fn;
    LKM_UNROLL
    for (int j = 0; j < 4; ++j) {
      const float2 bb = float2(*(const device half2*)(wr + j * 8));
      lkm::frag_mma(c[j], a, bb);
    }
  }
  if (sg > 0)
    LKM_UNROLL
    for (int j = 0; j < 4; ++j) red[sg - 1][j][lane_] = c[j];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg > 0) return;
  float mx = -INFINITY;
  LKM_UNROLL
  for (int j = 0; j < 4; ++j) {
    c[j] += red[0][j][lane_] + red[1][j][lane_] + red[2][j][lane_] + float2(*(const device half2*)(b + j * 8 + fn));
    mx = max(mx, max(c[j].x, c[j].y));
  }
  mx = max(mx, simd_shuffle_xor(mx, 1));
  mx = max(mx, simd_shuffle_xor(mx, 8));
  float se = 0.0f;
  LKM_UNROLL
  for (int j = 0; j < 4; ++j) se += exp(c[j].x - mx) + exp(c[j].y - mx);
  se += simd_shuffle_xor(se, 1);
  se += simd_shuffle_xor(se, 8);
  if (r >= p.t) return;
  const float lse = mx + log(se);
  device float* lo = logits + size_t(r) * 32 + fn;
  device float* lp = logp + size_t(r) * 32 + fn;
  LKM_UNROLL
  for (int j = 0; j < 4; ++j) {
    *(device float2*)(lo + j * 8) = c[j];
    *(device float2*)(lp + j * 8) = c[j] - lse;
  }
}

// ---- LayerNorm over rows of C = 128 V columns (wav2vec2: 768 -> V 6), one simdgroup per row, 4 rows per
// threadgroup: each lane keeps V float4 in registers, mean and the centered variance by simd_sum (two passes over
// registers, f32), no threadgroup memory or barriers. y = (x - mean) / sqrt(var + eps) * g + b.
struct LkW2vLnRowsParams {
  uint rows;
  float eps;
};
template <int V>
kernel void lk_w2v_ln_rows(const device float* x [[buffer(0)]], const device float* g [[buffer(1)]],
                           const device float* b [[buffer(2)]], device float* y [[buffer(3)]],
                           constant LkW2vLnRowsParams& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int C = 128 * V;
  const uint row = tg * 4 + sg;
  if (row >= p.rows) return;
  const device float4* xr = (const device float4*)(x + size_t(row) * C) + lane;
  float4 v[V];
  float s = 0.0f;
  LKM_UNROLL
  for (int i = 0; i < V; ++i) {
    v[i] = xr[i * 32];
    s += v[i].x + v[i].y + v[i].z + v[i].w;
  }
  const float mean = simd_sum(s) * (1.0f / C);
  float q = 0.0f;
  LKM_UNROLL
  for (int i = 0; i < V; ++i) {
    v[i] -= mean;
    q += dot(v[i], v[i]);
  }
  const float rstd = rsqrt(simd_sum(q) * (1.0f / C) + p.eps);
  device float4* yr = (device float4*)(y + size_t(row) * C) + lane;
  const device float4* gr = (const device float4*)g + lane;
  const device float4* br = (const device float4*)b + lane;
  LKM_UNROLL
  for (int i = 0; i < V; ++i) yr[i * 32] = v[i] * rstd * gr[i * 32] + br[i * 32];
}
template [[host_name("lk_w2v_ln_rows_768")]] [[kernel]] void lk_w2v_ln_rows<6>(const device float*, const device float*,
                                                                             const device float*, device float*,
                                                                             constant LkW2vLnRowsParams&, uint, uint,
                                                                             uint);
template [[host_name("lk_w2v_ln_rows_512")]] [[kernel]] void lk_w2v_ln_rows<4>(const device float*, const device float*,
                                                                             const device float*, device float*,
                                                                             constant LkW2vLnRowsParams&, uint, uint,
                                                                             uint);

// ---- the positional conv, split-K with f16 weights (W2V.11). The conv weight is weight-normed per kernel tap:
// w[., ., k] = s[k] v[., ., k] with v f16-exact (checkpoint) and s[k] = g[k] / ||v[., ., k]|| (f32, from float64), so
// B = v stays f16 and each tap's partial sum is scaled: a tap is cg = 48 K rows = 3 k-iterations of BK 16, summed in
// the MMA tile, then acc += s[k] tap. Split s of S covers taps [s 128 / S, (s + 1) 128 / S) and writes partials
// P[s, t, g cg + j] (no bias / activation); w2v_pos_reduce_ln sums them. Grid (1, row tiles, groups x S).
// Rows: the shifted last row tile when M >= BM (overlapping rows rewrite identical values), else guarded rows.
struct LkW2vPosParams {
  int M, lda, ldd, tiles_m, taps;  // taps per split
  uint a_stride, b_stride, p_stride, splits;
};
template <int BM, int BN, int BK, int WM, int WN>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void lk_w2v_pos_partial(
    const device float* A [[buffer(0)]], const device half* B [[buffer(1)]], const device float* scale [[buffer(2)]],
    device float* P [[buffer(3)]], const constant LkW2vPosParams* p [[buffer(4)]],
    uint simd_lane_id [[thread_index_in_simdgroup]], uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short pa = 4, pb = 8;
  constexpr short lda_tgp = BK + pa, ldb_tgp = BN + pb;
  constexpr short tgp = WM * WN * 32;
  constexpr int CG = BN, ITERS = CG / BK;  // k-iterations per tap (the tile spans one group's cg columns)
  using loader_a_t = lkm::Loader<float, BM, BK, lda_tgp, true, tgp>;
  using loader_b_t = lkm::Loader<half, BK, BN, ldb_tgp, false, tgp>;
  using mma_t = lkm::BlockMMA<float, float, BM, BN, BK, WM, WN, false, false, lda_tgp, ldb_tgp, float>;
  threadgroup float As[BM * lda_tgp];
  threadgroup half Bs[BK * ldb_tgp];
  const int ty = tid.y, gz = tid.z / p->splits, sp = tid.z % p->splits;
  if (ty >= p->tiles_m) return;
  const bool sh = p->M >= BM;
  const int c_row = sh ? min(ty * BM, p->M - BM) : 0;
  const int k0 = sp * p->taps * CG;
  A += size_t(gz) * p->a_stride + size_t(c_row) * p->lda + k0;
  B += size_t(gz) * p->b_stride + size_t(k0) * BN;
  P += size_t(sp) * p->p_stride + size_t(c_row) * p->ldd + gz * CG;
  thread loader_a_t la(A, p->lda, As, simd_group_id, simd_lane_id);
  thread loader_b_t lb(B, BN, Bs, simd_group_id, simd_lane_id);
  thread mma_t mma_op(simd_group_id, simd_lane_id);
  lkm::Tile<float, mma_t::TM, mma_t::TN> acc;
  acc.clear();
  const short tgp_bm = sh ? BM : short(p->M);
  for (int tap = 0; tap < p->taps; ++tap) {
    for (int it = 0; it < ITERS; ++it) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sh) la.load_unsafe();
      else la.load_rows(tgp_bm);
      lb.load_unsafe();
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(As, Bs);
      la.next();
      lb.next();
    }
    const float s = scale[sp * p->taps + tap];
    LKM_UNROLL
    for (short i = 0; i < mma_t::TM * mma_t::TN; ++i) acc.f[i] += s * mma_op.Ctile.f[i];
    mma_op.Ctile.clear();
  }
  LKM_UNROLL
  for (short i = 0; i < mma_t::TM * mma_t::TN; ++i) mma_op.Ctile.f[i] = acc.f[i];
  if (sh) mma_op.store_result(P, p->ldd);
  else mma_op.store_result_safe(P, p->ldd, short2(BN, tgp_bm));
}
template [[host_name("lk_w2v_pos_partial_32x48")]] [[kernel]] void lk_w2v_pos_partial<32, 48, 16, 2, 2>(
    const device float*, const device half*, const device float*, device float*, const constant LkW2vPosParams*,
    uint, uint, uint3);

// ---- h' = LayerNorm(h + gelu_erf(sum_s P[s] + bias)) over rows of 768, one simdgroup per row (4 rows per
// threadgroup), the split-K reduce + the positional conv's epilogue + the encoder's residual LayerNorm in one pass.
struct LkW2vPosLnParams {
  uint rows, splits, p_stride;
  float eps;
};
kernel void lk_w2v_pos_reduce_ln(const device float* P [[buffer(0)]], const device float* bias [[buffer(1)]],
                                 const device float* h [[buffer(2)]], const device float* g [[buffer(3)]],
                                 const device float* b [[buffer(4)]], device float* y [[buffer(5)]],
                                 constant LkW2vPosLnParams& p [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int V = 6, C = 768;
  const uint row = tg * 4 + sg;
  if (row >= p.rows) return;
  const LkW2vGelu gelu;
  float4 v[V];
  float s = 0.0f;
  LKM_UNROLL
  for (int i = 0; i < V; ++i) {
    const uint c = (i * 32 + lane) * 4;
    float4 a = *(const device float4*)(bias + c);
    for (uint sp = 0; sp < p.splits; ++sp) a += *(const device float4*)(P + sp * p.p_stride + size_t(row) * C + c);
    a = float4(gelu.apply(a.x), gelu.apply(a.y), gelu.apply(a.z), gelu.apply(a.w));
    v[i] = a + *(const device float4*)(h + size_t(row) * C + c);
    s += v[i].x + v[i].y + v[i].z + v[i].w;
  }
  const float mean = simd_sum(s) * (1.0f / C);
  float q = 0.0f;
  LKM_UNROLL
  for (int i = 0; i < V; ++i) {
    v[i] -= mean;
    q += dot(v[i], v[i]);
  }
  const float rstd = rsqrt(simd_sum(q) * (1.0f / C) + p.eps);
  LKM_UNROLL
  for (int i = 0; i < V; ++i) {
    const uint c = (i * 32 + lane) * 4;
    *(device float4*)(y + size_t(row) * C + c) =
        v[i] * rstd * *(const device float4*)(g + c) + *(const device float4*)(b + c);
  }
}
