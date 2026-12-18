// f16 basic GPU kernels (Qwen3-ASR phase 1, docs/impl-notes/qwen3-asr-port-plan.md Q2): half storage, float
// accumulators; the reference oracle for the fused f16 kernels. Dispatched by kernels/gpu/f16_gpu.cpp.
// The op contract (signatures, semantics) is docs/impl-notes/qwen3-asr-f16-kernels.md.
//
// Every kernel loads half, computes and accumulates in float, and rounds once to half at its output (the
// exceptions are written by the contract: rmsnorm rounds the normalized value before the weight multiply, and
// audio_cnn rounds each conv layer's output, like the reference). Simple on purpose (one thread per output element,
// one simdgroup per attention row / LM-head row, a 16x16 threadgroup-tiled GEMM): no simdgroup matrices here.
//
//   lk_f16_add, lk_f16_add_clamp, lk_f16_silu_mul, lk_f16_gelu_erf   elementwise
//   lk_f16_add_pos_prefix                                             + per-chunk positions, first `rows` rows
//   lk_f16_gemm                                                       x @ w (+ bias), 16x16 tiles
//   lk_f16_lm_head_last                                               x[T-1] . table rows -> float
//   lk_f16_layernorm, lk_f16_rmsnorm (also per head)                  one threadgroup per row
//   lk_f16_rope                                                       rotate_half RoPE at positions pos + i
//   lk_f16_embedding, lk_f16_scatter_audio                            row gathers
//   lk_argmax_f32                                                     torch.argmax of a float row (decode token on the GPU)
//   lk_f16_attention_window, lk_f16_attention_gqa                     streaming (online) softmax, per (row, head)
//   lk_f16_kv_write                                                   cache rows pos .. pos + T - 1
//   lk_f16_conv1_feat, lk_f16_conv3x3s2_gelu                          audio_cnn's convs (one chunk per dispatch)
#include <metal_stdlib>
using namespace metal;

// IEEE semantics in this file: precise exp / sin / cos / rsqrt, infinities kept (the online softmax starts at
// -INFINITY), no reassociation, and no contraction of a * b + c into fma (RoPE's angle must be the rounded f32
// product; fma is only used where written).
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// ---- helpers ------------------------------------------------------------------------------------------------------

// erfc(z), relative error < 1.2e-7 for every z (Numerical Recipes' erfcc Chebyshev fit), so 1 + erf(z) = erfc(-z)
// keeps its relative accuracy in GELU's negative tail (1 + erf computed directly would cancel).
inline float lk_erfc(float z) {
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

// GELU(erf): 0.5 x (1 + erf(x / sqrt 2)).
inline float lk_gelu_erf(float x) { return 0.5f * x * lk_erfc(-x * 0.70710678118654752f); }

// Sum over the threadgroup (every thread gets the same value, summed in the same order). `sh` holds one float per
// simdgroup; reusable right after the call.
inline float lk_tg_sum(float v, threadgroup float* sh, uint lid, uint nthreads) {
  v = simd_sum(v);
  if (lid % 32 == 0) sh[lid / 32] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float r = 0.0f;
  for (uint s = 0; s < (nthreads + 31) / 32; ++s) r += sh[s];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return r;
}

// ---- elementwise --------------------------------------------------------------------------------------------------

struct LkF16EltParams {
  uint n;
  float lim;
};

kernel void lk_f16_add(const device half* x [[buffer(0)]], const device half* y [[buffer(1)]],
                       device half* out [[buffer(2)]], constant LkF16EltParams& p [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
  if (i >= p.n) return;
  out[i] = half(float(x[i]) + float(y[i]));
}

// clamp(x + y, -lim, lim) in float, then rounded (lim = 64504 rounds to 64512, as torch's f16 clamp gives).
kernel void lk_f16_add_clamp(const device half* x [[buffer(0)]], const device half* y [[buffer(1)]],
                             device half* out [[buffer(2)]], constant LkF16EltParams& p [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
  if (i >= p.n) return;
  out[i] = half(clamp(float(x[i]) + float(y[i]), -p.lim, p.lim));
}

// g * sigmoid(g) * u.
kernel void lk_f16_silu_mul(const device half* g [[buffer(0)]], const device half* u [[buffer(1)]],
                            device half* out [[buffer(2)]], constant LkF16EltParams& p [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
  if (i >= p.n) return;
  const float gv = float(g[i]);
  out[i] = half(gv / (1.0f + exp(-gv)) * float(u[i]));
}

// The MPS GEMM's epilogue (f16.mps_gemm_epi, 2026-12-11): out[r, c] = act(out[r, c] + bias[c]) in place, 4 halves per
// thread (cols % 4 == 0); act: mode 0 none, 1 clamp(-lim, lim), 2 gelu_erf. Float math, one rounding to half.
struct LkF16BiasEpiParams {
  uint n4, cols4, mode;
  float lim;
};
kernel void lk_f16_bias_epi4(device half4* out [[buffer(0)]], const device half4* bias [[buffer(1)]],
                             constant LkF16BiasEpiParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= p.n4) return;
  float4 v = float4(out[i]) + float4(bias[i % p.cols4]);
  if (p.mode == 1) v = clamp(v, -p.lim, p.lim);
  else if (p.mode == 2) v = float4(lk_gelu_erf(v.x), lk_gelu_erf(v.y), lk_gelu_erf(v.z), lk_gelu_erf(v.w));
  out[i] = half4(v);
}

kernel void lk_f16_gelu_erf(const device half* x [[buffer(0)]], device half* out [[buffer(1)]],
                            constant LkF16EltParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= p.n) return;
  out[i] = half(lk_gelu_erf(float(x[i])));
}

// x [n, period, d] viewed as [n * period, d], pos [period, d]: out[r, c] = x[r, c] + pos[r % period, c] for the
// first `rows` rows. Grid (d, rows).
struct LkF16PosParams {
  uint rows, d, period, vec;
};
// vec = 8 (d % 8 == 0): 8 halves per thread as two half4 loads (2026-12-09 S10: one half per thread ran at ~106 GB/s,
// 2.5-3.2x MLX's vectorized binary add at 112-1200 chunks); same per-element arithmetic (float add, round to half).
kernel void lk_f16_add_pos_prefix(const device half* x [[buffer(0)]], const device half* pos [[buffer(1)]],
                                  device half* out [[buffer(2)]], constant LkF16PosParams& p [[buffer(3)]],
                                  uint2 gid [[thread_position_in_grid]]) {
  const uint r = gid.y;
  if (p.vec == 8) {
    const uint c = gid.x * 8;
    if (c >= p.d || r >= p.rows) return;
    const size_t i = size_t(r) * p.d + c, j = size_t(r % p.period) * p.d + c;
    const device half4* xv = (const device half4*)(x + i);
    const device half4* pv = (const device half4*)(pos + j);
    device half4* ov = (device half4*)(out + i);
    ov[0] = half4(float4(xv[0]) + float4(pv[0]));
    ov[1] = half4(float4(xv[1]) + float4(pv[1]));
    return;
  }
  const uint c = gid.x;
  if (c >= p.d || r >= p.rows) return;
  const size_t i = size_t(r) * p.d + c;
  out[i] = half(float(x[i]) + float(pos[size_t(r % p.period) * p.d + c]));
}

// ---- GEMM ---------------------------------------------------------------------------------------------------------

// a [m, k] @ b [k, n] (+ bias [n]) -> out [m, n]. One 16x16 threadgroup per 16x16 output tile, one thread per output
// element; K walked in 16-wide tiles staged (as float) in threadgroup memory; zero padding outside the matrices
// (adds exact zeros). Accumulation in k order, in float.
struct LkF16GemmParams {
  uint m, n, k, has_bias;
};
kernel void lk_f16_gemm(const device half* a [[buffer(0)]], const device half* b [[buffer(1)]],
                        const device half* bias [[buffer(2)]], device half* out [[buffer(3)]],
                        constant LkF16GemmParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint2 lid [[thread_position_in_threadgroup]]) {
  constexpr uint TS = 16;
  threadgroup float As[TS][TS];
  threadgroup float Bs[TS][TS + 1];
  const uint row = tg.y * TS + lid.y, col = tg.x * TS + lid.x;
  float acc = 0.0f;
  for (uint k0 = 0; k0 < p.k; k0 += TS) {
    const uint ka = k0 + lid.x, kb = k0 + lid.y;
    As[lid.y][lid.x] = (row < p.m && ka < p.k) ? float(a[size_t(row) * p.k + ka]) : 0.0f;
    Bs[lid.y][lid.x] = (kb < p.k && col < p.n) ? float(b[size_t(kb) * p.n + col]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < TS; ++kk) acc += As[lid.y][kk] * Bs[kk][lid.x];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (row >= p.m || col >= p.n) return;
  if (p.has_bias) acc += float(bias[col]);
  out[size_t(row) * p.n + col] = half(acc);
}

// out[v] = x[t - 1] . table[v] in float (the tied LM head, f32 logits). One simdgroup per vocabulary row (lanes
// stride over d, simd_sum), 8 rows per 256-thread threadgroup.
struct LkF16LmHeadParams {
  uint t, d, v;
};
kernel void lk_f16_lm_head_last(const device half* x [[buffer(0)]], const device half* table [[buffer(1)]],
                                device float* out [[buffer(2)]], constant LkF16LmHeadParams& p [[buffer(3)]],
                                uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  const uint v = tg * 8 + sg;
  if (v >= p.v) return;
  const device half* xr = x + size_t(p.t - 1) * p.d;
  const device half* tr = table + size_t(v) * p.d;
  float acc = 0.0f;
  for (uint c = lane; c < p.d; c += 32) acc += float(xr[c]) * float(tr[c]);
  acc = simd_sum(acc);
  if (lane == 0) out[v] = acc;
}

// ---- norms (one threadgroup per row; threads stride over the columns) ----------------------------------------------

struct LkF16NormParams {
  uint rows, cols;
  float eps;
};

// (x - mean) / sqrt(var + eps) * g + b, biased variance from the centered values (two passes), all float.
kernel void lk_f16_layernorm(const device half* x [[buffer(0)]], const device half* g [[buffer(1)]],
                             const device half* b [[buffer(2)]], device half* out [[buffer(3)]],
                             constant LkF16NormParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                             uint lid [[thread_position_in_threadgroup]],
                             uint nthreads [[threads_per_threadgroup]]) {
  threadgroup float sh[32];
  const device half* xr = x + size_t(row) * p.cols;
  float s = 0.0f;
  for (uint c = lid; c < p.cols; c += nthreads) s += float(xr[c]);
  const float mean = lk_tg_sum(s, sh, lid, nthreads) / float(p.cols);
  float q = 0.0f;
  for (uint c = lid; c < p.cols; c += nthreads) {
    const float d = float(xr[c]) - mean;
    q += d * d;
  }
  const float rstd = rsqrt(lk_tg_sum(q, sh, lid, nthreads) / float(p.cols) + p.eps);
  device half* orow = out + size_t(row) * p.cols;
  for (uint c = lid; c < p.cols; c += nthreads) orow[c] = half((float(xr[c]) - mean) * rstd * float(g[c]) + float(b[c]));
}

// layernorm with the row held in registers: x read once, 8-byte loads / stores (cols % 4 == 0, cols <= 16 * threads;
// the host picks it, else lk_f16_layernorm). Same two-pass float math (2026-11-10; the strided kernel ran at ~89 GB/s).
kernel void lk_f16_layernorm_v4(const device half* x [[buffer(0)]], const device half* g [[buffer(1)]],
                                const device half* b [[buffer(2)]], device half* out [[buffer(3)]],
                                constant LkF16NormParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                                uint lid [[thread_position_in_threadgroup]],
                                uint nthreads [[threads_per_threadgroup]]) {
  threadgroup float sh[32];
  const uint nv = p.cols / 4;
  const device half4* xr = reinterpret_cast<const device half4*>(x + size_t(row) * p.cols);
  float4 v[4];
  float s = 0.0f;
  for (uint i = 0; i < 4; ++i) {
    const uint c = lid + i * nthreads;
    v[i] = c < nv ? float4(xr[c]) : float4(0.0f);
    s += (v[i].x + v[i].y) + (v[i].z + v[i].w);
  }
  const float mean = lk_tg_sum(s, sh, lid, nthreads) / float(p.cols);
  float q = 0.0f;
  for (uint i = 0; i < 4; ++i)
    if (lid + i * nthreads < nv) {
      const float4 d = v[i] - mean;
      q += dot(d, d);
    }
  const float rstd = rsqrt(lk_tg_sum(q, sh, lid, nthreads) / float(p.cols) + p.eps);
  const device half4* g4 = reinterpret_cast<const device half4*>(g);
  const device half4* b4 = reinterpret_cast<const device half4*>(b);
  device half4* o4 = reinterpret_cast<device half4*>(out + size_t(row) * p.cols);
  for (uint i = 0; i < 4; ++i) {
    const uint c = lid + i * nthreads;
    if (c < nv) o4[c] = half4((v[i] - mean) * rstd * float4(g4[c]) + float4(b4[c]));
  }
}

// lk_f16_layernorm_v4 with ONE threadgroup reduction (2026-12-09, S10 L1: the encoder LayerNorm lost to MLX at <= 383
// rows, latency-bound at ~4 % occupancy): float2 (sum, sum of squares) of d = x - x[row, 0] (shifted-data variance:
// var = E[d^2] - E[d]^2 with the shift near the row's values keeps the cancellation small), gamma / beta loaded before
// the reduction so their latency overlaps it. 2 barriers instead of 4. f16.layernorm_1pass = 1.
kernel void lk_f16_layernorm_v4_1p(const device half* x [[buffer(0)]], const device half* g [[buffer(1)]],
                                   const device half* b [[buffer(2)]], device half* out [[buffer(3)]],
                                   constant LkF16NormParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                                   uint lid [[thread_position_in_threadgroup]],
                                   uint nthreads [[threads_per_threadgroup]]) {
  threadgroup float2 sh[32];
  const uint nv = p.cols / 4;
  const device half4* xr = reinterpret_cast<const device half4*>(x + size_t(row) * p.cols);
  const device half4* g4 = reinterpret_cast<const device half4*>(g);
  const device half4* b4 = reinterpret_cast<const device half4*>(b);
  const float shift = float(x[size_t(row) * p.cols]);
  float4 v[4], gv[4], bv[4];
  float2 acc = float2(0.0f);
  for (uint i = 0; i < 4; ++i) {
    const uint c = lid + i * nthreads;
    const bool in = c < nv;
    v[i] = in ? float4(xr[c]) : float4(0.0f);
    gv[i] = in ? float4(g4[c]) : float4(0.0f);
    bv[i] = in ? float4(b4[c]) : float4(0.0f);
    if (in) {
      const float4 d = v[i] - shift;
      acc += float2((d.x + d.y) + (d.z + d.w), dot(d, d));
    }
  }
  acc = simd_sum(acc);
  if (lid % 32 == 0) sh[lid / 32] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float2 t = float2(0.0f);
  for (uint s = 0; s < (nthreads + 31) / 32; ++s) t += sh[s];
  const float md = t.x / float(p.cols);
  const float mean = shift + md;
  const float rstd = rsqrt(max(t.y / float(p.cols) - md * md, 0.0f) + p.eps);
  device half4* o4 = reinterpret_cast<device half4*>(out + size_t(row) * p.cols);
  for (uint i = 0; i < 4; ++i) {
    const uint c = lid + i * nthreads;
    if (c < nv) o4[c] = half4((v[i] - mean) * rstd * gv[i] + bv[i]);
  }
}

// HF Qwen3RMSNorm over rows of `cols` (the whole row, or one 128-wide head for the QK-norm): h = half(x * rsqrt(mean(x^2)
// + eps)), out = half(g * h).
kernel void lk_f16_rmsnorm(const device half* x [[buffer(0)]], const device half* g [[buffer(1)]],
                           device half* out [[buffer(2)]], constant LkF16NormParams& p [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                           uint nthreads [[threads_per_threadgroup]]) {
  threadgroup float sh[32];
  const device half* xr = x + size_t(row) * p.cols;
  float s = 0.0f;
  for (uint c = lid; c < p.cols; c += nthreads) {
    const float v = float(xr[c]);
    s += v * v;
  }
  const float r = rsqrt(lk_tg_sum(s, sh, lid, nthreads) / float(p.cols) + p.eps);
  device half* orow = out + size_t(row) * p.cols;
  for (uint c = lid; c < p.cols; c += nthreads) orow[c] = half(float(g[c]) * float(half(float(xr[c]) * r)));
}

// lk_f16_rmsnorm's 1 / rms per row as float (same sum order: bit-equal rstd), for f16.rms_gemm_epi (2026-12-11)
kernel void lk_f16_rstd(const device half* x [[buffer(0)]], device float* out [[buffer(1)]],
                        constant LkF16NormParams& p [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                        uint lid [[thread_position_in_threadgroup]], uint nthreads [[threads_per_threadgroup]]) {
  threadgroup float sh[32];
  const device half* xr = x + size_t(row) * p.cols;
  float s = 0.0f;
  for (uint c = lid; c < p.cols; c += nthreads) {
    const float v = float(xr[c]);
    s += v * v;
  }
  const float r = rsqrt(lk_tg_sum(s, sh, lid, nthreads) / float(p.cols) + p.eps);
  if (lid == 0) out[row] = r;
}

// ---- RoPE ---------------------------------------------------------------------------------------------------------

// x [t, heads * 128] -> rotate_half RoPE per head at positions pos + i. inv_freq[j] = theta^(-2j/128) comes from the
// CPU (correctly rounded to float); angle = float(pos + i) * inv_freq[j] rounded once to float (the contract's f32
// angle, as the reference computes it); cos / sin of that float angle are evaluated accurately: Cody-Waite reduction
// by 2 pi (two-part constant, fma) to [-pi, pi], then precise cos / sin. Grid (heads * 64, t): thread (h, j) of row i
// writes elements j and j + 64 of head h.
struct LkF16RopeParams {
  uint t, heads;
  float two_pi_hi, two_pi_lo;  // 2 pi = hi + lo (float(2 pi), float(2 pi - hi))
  float inv_freq[64];
};
kernel void lk_f16_rope(const device half* x [[buffer(0)]], const device long* pos [[buffer(1)]],
                        device half* out [[buffer(2)]], constant LkF16RopeParams& p [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const uint h = gid.x / 64, j = gid.x % 64, i = gid.y;
  if (h >= p.heads || i >= p.t) return;
  const float position = float(pos[0] + long(i));  // exact below 2^24
  const float angle = position * p.inv_freq[j];
  const float k = rint(angle * 0.15915494309189535f);
  float r = fma(-k, p.two_pi_hi, angle);  // exact: |angle - k * hi| is small and a multiple of hi's ulp
  r = fma(-k, p.two_pi_lo, r);
  const float c = cos(r), s = sin(r);
  const size_t base = size_t(i) * p.heads * 128 + h * 128;
  const float x0 = float(x[base + j]), x1 = float(x[base + j + 64]);
  out[base + j] = half(x0 * c - x1 * s);
  out[base + j + 64] = half(x1 * c + x0 * s);
}

// lk_f16_rope with the inverse frequencies from a buffer (f32 [half]; Llama 3's llama3-scaled table) and head_dim =
// 2 * half (64 or 128). Same angle and cos / sin evaluation. Grid (heads * half, t).
struct LkF16RopeTabParams {
  uint t, heads, nf;  // nf = head_dim / 2
  float two_pi_hi, two_pi_lo;
};
kernel void lk_f16_rope_tab(const device half* x [[buffer(0)]], const device long* pos [[buffer(1)]],
                            const device float* inv_freq [[buffer(2)]], device half* out [[buffer(3)]],
                            constant LkF16RopeTabParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint h = gid.x / p.nf, j = gid.x % p.nf, i = gid.y;
  if (h >= p.heads || i >= p.t) return;
  const float position = float(pos[0] + long(i));  // exact below 2^24
  const float angle = position * inv_freq[j];
  const float k = rint(angle * 0.15915494309189535f);
  float r = fma(-k, p.two_pi_hi, angle);
  r = fma(-k, p.two_pi_lo, r);
  const float c = cos(r), s = sin(r);
  const uint hd = 2 * p.nf;
  const size_t base = size_t(i) * p.heads * hd + h * hd;
  const float x0 = float(x[base + j]), x1 = float(x[base + j + p.nf]);
  out[base + j] = half(x0 * c - x1 * s);
  out[base + j + p.nf] = half(x1 * c + x0 * s);
}

// MLX 8-bit affine dequantization (group 64): out[r, j] = half(fma(scale, q, bias)) in f32. Grid (k, n).
struct LkF16DequantQ8Params {
  uint n, k, transpose;
};
kernel void lk_f16_dequant_q8(const device uchar* q [[buffer(0)]], const device half* scales [[buffer(1)]],
                              const device half* biases [[buffer(2)]], device half* out [[buffer(3)]],
                              constant LkF16DequantQ8Params& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint j = gid.x, r = gid.y;
  if (j >= p.k || r >= p.n) return;
  const size_t gi = size_t(r) * (p.k / 64) + j / 64;
  const half v = half(fma(float(scales[gi]), float(q[size_t(r) * p.k + j]), float(biases[gi])));
  out[p.transpose ? size_t(j) * p.n + r : size_t(r) * p.k + j] = v;
}

// MLX 4-bit affine dequantization (group 64): value j = nibble j % 2 of byte j / 2 (low first), as lk_f16_dequant_q8.
// Grid (k, n); q is u8[N, K / 2].
kernel void lk_f16_dequant_q4(const device uchar* q [[buffer(0)]], const device half* scales [[buffer(1)]],
                              const device half* biases [[buffer(2)]], device half* out [[buffer(3)]],
                              constant LkF16DequantQ8Params& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint j = gid.x, r = gid.y;
  if (j >= p.k || r >= p.n) return;
  const size_t gi = size_t(r) * (p.k / 64) + j / 64;
  const uint v = (uint(q[size_t(r) * (p.k / 2) + j / 2]) >> (4 * (j % 2))) & 0xFu;
  const half o = half(fma(float(scales[gi]), float(v), float(biases[gi])));
  out[p.transpose ? size_t(j) * p.n + r : size_t(r) * p.k + j] = o;
}

// Q8_0 dequantization (llama.cpp GGUF, the GGUF ports): q int8 [N, K], scales f16[N, K / 32], w = half(d * q) (the
// product is exact in float: one rounding). biases unused. Grid (k, n).
// out [T, N1 + N2] = [a | b] for a f16[T, N1], b f16[T, N2] (the GGUF Q4_K_M port: q|k and v GEMMs of different
// weight formats joined for the attention op). Grid (N1 + N2, T).
struct LkF16ConcatParams {
  uint t, n1, n2, vec;  // vec: 8 halves (one 16-byte load / store) per thread; widths % 8 == 0, 16-byte aligned rows
};
kernel void lk_f16_concat_cols(const device half* a [[buffer(0)]], const device half* b [[buffer(1)]],
                               device half* out [[buffer(2)]], constant LkF16ConcatParams& p [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
  const uint i = gid.y, n = p.n1 + p.n2;
  if (p.vec) {  // 2026-12-11: scalar copy ran at 45 GB/s on the iPhone (72 x 3072); 16-byte copies
    const uint c = gid.x * 8;
    if (c >= n || i >= p.t) return;
    const device uint4* src = c < p.n1 ? (const device uint4*)(a + size_t(i) * p.n1 + c)
                                       : (const device uint4*)(b + size_t(i) * p.n2 + c - p.n1);
    *(device uint4*)(out + size_t(i) * n + c) = *src;
    return;
  }
  const uint c = gid.x;
  if (c >= n || i >= p.t) return;
  out[size_t(i) * n + c] = c < p.n1 ? a[size_t(i) * p.n1 + c] : b[size_t(i) * p.n2 + c - p.n1];
}

kernel void lk_f16_dequant_q80(const device char* q [[buffer(0)]], const device half* scales [[buffer(1)]],
                               const device half* biases [[buffer(2)]], device half* out [[buffer(3)]],
                               constant LkF16DequantQ8Params& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint j = gid.x, r = gid.y;
  if (j >= p.k || r >= p.n) return;
  const half v = half(float(scales[size_t(r) * (p.k / 32) + j / 32]) * float(q[size_t(r) * p.k + j]));
  out[p.transpose ? size_t(j) * p.n + r : size_t(r) * p.k + j] = v;
}

// Q4_0 (the Gemma 4 port; the q8 host's dequant slot, biases unused): q pair-order nibbles u8[N, K / 2], one f16 d per
// 32 values: half(d (q - 8)).
kernel void lk_f16_dequant_q40(const device uchar* q [[buffer(0)]], const device half* scales [[buffer(1)]],
                               const device half* biases [[buffer(2)]], device half* out [[buffer(3)]],
                               constant LkF16DequantQ8Params& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint j = gid.x, r = gid.y;
  if (j >= p.k || r >= p.n) return;
  const uint v = (uint(q[size_t(r) * (p.k / 2) + j / 2]) >> (4 * (j % 2))) & 0xFu;
  const half o = half(float(scales[size_t(r) * (p.k / 32) + j / 32]) * float(int(v) - 8));
  out[p.transpose ? size_t(j) * p.n + r : size_t(r) * p.k + j] = o;
}

// ---- gathers ------------------------------------------------------------------------------------------------------

// out[i] = table[ids[i]]. Ids are validated on the CPU before the dispatch (ctx.error); an out-of-range id still
// never reads outside the table here (its row is zero-filled). Grid (d, t).
struct LkF16EmbParams {
  uint t, d, v, vec;
};
// vec = 8 (d % 8 == 0): 8 halves per thread as two half4 copies, one id read per 8 elements (2026-12-09 S10: one half
// per thread lost 1.13-1.63 to MLX's gather at 1167-2048 prompt rows); same values (a copy)
kernel void lk_f16_embedding(const device long* ids [[buffer(0)]], const device half* table [[buffer(1)]],
                             device half* out [[buffer(2)]], constant LkF16EmbParams& p [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
  const uint i = gid.y;
  if (p.vec == 2 || p.vec == 4 || p.vec == 16) {  // f16.embedding_vec (2026-12-11; MLX gather_front: 2 halves / thread)
    const uint c = gid.x * p.vec;
    if (c >= p.d || i >= p.t) return;
    const long id = ids[i];
    const bool ok = id >= 0 && id < long(p.v);
    if (p.vec == 2) {
      device half2* o = (device half2*)(out + size_t(i) * p.d + c);
      o[0] = ok ? ((const device half2*)(table + size_t(ok ? id : 0) * p.d + c))[0] : half2(0.0h);
      return;
    }
    device half4* o = (device half4*)(out + size_t(i) * p.d + c);
    const device half4* src = (const device half4*)(table + size_t(ok ? id : 0) * p.d + c);
    for (uint j = 0; j < p.vec / 4; ++j) o[j] = ok ? src[j] : half4(0.0h);
    return;
  }
  if (p.vec == 8) {
    const uint c = gid.x * 8;
    if (c >= p.d || i >= p.t) return;
    const long id = ids[i];
    device half4* o = (device half4*)(out + size_t(i) * p.d + c);
    if (id >= 0 && id < long(p.v)) {
      const device half4* src = (const device half4*)(table + size_t(id) * p.d + c);
      o[0] = src[0];
      o[1] = src[1];
    } else {
      o[0] = half4(0.0h);
      o[1] = half4(0.0h);
    }
    return;
  }
  const uint c = gid.x;
  if (c >= p.d || i >= p.t) return;
  const long id = ids[i];
  out[size_t(i) * p.d + c] = (id >= 0 && id < long(p.v)) ? table[size_t(id) * p.d + c] : half(0.0h);
}

// out[0] = argmax(x[0 .. n)) with torch.argmax's rule: NaN is the maximum (the first NaN wins), and among equal values
// the first index wins. One threadgroup (1024 threads): strided scan per thread, then simdgroup and threadgroup
// reductions under the same order. Phase 3 P5: the decode loop's token stays on the GPU (pipelined greedy decode).
struct LkArgmaxParams {
  uint n;
};
static inline bool lk_argmax_better(float v, uint i, float bv, uint bi) {
  const bool vn = isnan(v), bn = isnan(bv);
  if (vn != bn) return vn;
  if (vn || v == bv) return i < bi;
  return v > bv;
}
kernel void lk_argmax_f32(const device float* x [[buffer(0)]], device long* out [[buffer(1)]],
                          constant LkArgmaxParams& p [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
                          uint tgs [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
  float bv = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  for (uint i = tid; i < p.n; i += tgs) {
    const float v = x[i];
    if (lk_argmax_better(v, i, bv, bi)) { bv = v; bi = i; }
  }
  for (ushort off = 16; off > 0; off >>= 1) {
    const float ov = simd_shuffle_down(bv, off);
    const uint oi = simd_shuffle_down(bi, off);
    if (lane + off < 32 && lk_argmax_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
  }
  threadgroup float sv[32];
  threadgroup uint si[32];
  if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    bv = lane < nsg ? sv[lane] : -INFINITY;
    bi = lane < nsg ? si[lane] : 0xFFFFFFFFu;
    for (ushort off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_down(bv, off);
      const uint oi = simd_shuffle_down(bi, off);
      if (lane + off < 32 && lk_argmax_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) out[0] = bi == 0xFFFFFFFFu ? 0 : long(bi);
  }
}

// out = x, except that the j-th row (in order) whose id is pad_id becomes audio[j]. One threadgroup per row: the
// threads count the pad ids before the row (j), then copy the row. A row beyond audio's rows (validated on the CPU)
// keeps x.
struct LkF16ScatterParams {
  uint t, d, a;
  long pad_id;
};
kernel void lk_f16_scatter_audio(const device half* x [[buffer(0)]], const device long* ids [[buffer(1)]],
                                 const device half* audio [[buffer(2)]], device half* out [[buffer(3)]],
                                 constant LkF16ScatterParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                                 uint lid [[thread_position_in_threadgroup]],
                                 uint nthreads [[threads_per_threadgroup]]) {
  threadgroup float sh[32];
  float n = 0.0f;  // exact (counts <= 2^24)
  for (uint r = lid; r < row; r += nthreads) n += ids[r] == p.pad_id ? 1.0f : 0.0f;
  const uint j = uint(lk_tg_sum(n, sh, lid, nthreads));
  const bool from_audio = ids[row] == p.pad_id && j < p.a;
  const device half* src = from_audio ? audio + size_t(j) * p.d : x + size_t(row) * p.d;
  device half* dst = out + size_t(row) * p.d;
  for (uint c = lid; c < p.d; c += nthreads) dst[c] = src[c];
}

// ---- attention (streaming softmax; one simdgroup per (query row, head), 4 rows per threadgroup) --------------------

// One query row of one head against key rows [j0, j1): lanes hold head dims lane, lane + 32, ... (head_dim / 32 <= 4
// of them), the score is a simd_sum, then the online softmax update (running max m, sum l, accumulator acc), all in
// float. Writes acc / l rounded to half.
inline void lk_f16_attend_row(const device half* qrow, const device half* kbase, const device half* vbase,
                              uint kv_stride, uint j0, uint j1, uint per, float scale, device half* orow, uint lane) {
  float q[4], acc[4];
  for (uint e = 0; e < 4; ++e) {
    q[e] = e < per ? float(qrow[lane + 32 * e]) * scale : 0.0f;
    acc[e] = 0.0f;
  }
  float m = -INFINITY, l = 0.0f;
  for (uint j = j0; j < j1; ++j) {
    const device half* kr = kbase + size_t(j) * kv_stride;
    const device half* vr = vbase + size_t(j) * kv_stride;
    float s = 0.0f;
    for (uint e = 0; e < 4; ++e)
      if (e < per) s += q[e] * float(kr[lane + 32 * e]);
    s = simd_sum(s);
    const float m_new = max(m, s);
    const float corr = exp(m - m_new), w = exp(s - m_new);
    l = l * corr + w;
    for (uint e = 0; e < 4; ++e)
      if (e < per) acc[e] = acc[e] * corr + w * float(vr[lane + 32 * e]);
    m = m_new;
  }
  for (uint e = 0; e < 4; ++e)
    if (e < per) orow[lane + 32 * e] = half(acc[e] / l);
}

struct LkF16AttnParams {
  uint t;         // query rows
  uint q_heads, kv_heads, head_dim;
  uint window;    // attention_window
  uint cap;       // attention_gqa: cache rows
  float scale;
  uint k0, k1;    // attention_gqa: this dispatch's key range [k0, k1) (key chunks, 2026-12-07)
  uint first, last;  // attention_gqa: first chunk (start the state) / last chunk (write out)
};

// Encoder self-attention, non-causal within windows: row i attends to rows [floor(i / w) * w, min(t, that + w)).
// q, k, v, out [t, q_heads * head_dim]. Grid: threadgroups (ceil(t / 4), q_heads) of 128 threads.
kernel void lk_f16_attention_window(const device half* q [[buffer(0)]], const device half* k [[buffer(1)]],
                                    const device half* v [[buffer(2)]], device half* out [[buffer(3)]],
                                    constant LkF16AttnParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint i = tg.x * 4 + sg, h = tg.y;
  if (i >= p.t || h >= p.q_heads) return;
  const uint d = p.q_heads * p.head_dim, ho = h * p.head_dim;
  const uint j0 = i / p.window * p.window, j1 = min(p.t, j0 + p.window);
  lk_f16_attend_row(q + size_t(i) * d + ho, k + ho, v + ho, d, j0, j1, p.head_dim / 32, p.scale,
                    out + size_t(i) * d + ho, lane);
}

// Causal GQA over the caches: query row i (position pos + i) of q-head h attends to cache rows 0 .. pos + i of kv-head
// h / (q_heads / kv_heads). q, out [t, q_heads * head_dim]; kc, vc [cap, kv_heads * head_dim]. pos + t <= cap is
// checked on the CPU (ctx.error); here an invalid pos writes nothing. Grid as lk_f16_attention_window.
// Key chunks (2026-12-07): one dispatch covers the keys [p.k0, p.k1) only; the online softmax state of each (row, head)
// (running max m, sum l, accumulator acc[head_dim], float) lives in st [t, q_heads, head_dim + 2] between dispatches.
// One dispatch over all ~15k keys kept each simdgroup in a serial key loop long enough for macOS to stop the command
// buffer ('GPU timeout', Qwen3-ASR basic prefill 1200s) even with short command buffers; MLX splits SDPA's keys for
// the same reason (ml-explore/mlx issue 3302, PR 3307).
kernel void lk_f16_attention_gqa(const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                                 const device half* vc [[buffer(2)]], const device long* pos [[buffer(3)]],
                                 device half* out [[buffer(4)]], device float* st [[buffer(5)]],
                                 constant LkF16AttnParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint i = tg.x * 4 + sg, h = tg.y;
  const long pos0 = pos[0];
  if (i >= p.t || h >= p.q_heads || pos0 < 0 || pos0 + long(p.t) > long(p.cap)) return;
  const uint dq = p.q_heads * p.head_dim, dkv = p.kv_heads * p.head_dim, per = p.head_dim / 32;
  const uint kvo = h / (p.q_heads / p.kv_heads) * p.head_dim;
  const device half* qrow = q + size_t(i) * dq + h * p.head_dim;
  device float* s = st + (size_t(i) * p.q_heads + h) * (p.head_dim + 2);
  float qv[4], acc[4], m, l;
  for (uint e = 0; e < 4; ++e) {
    qv[e] = e < per ? float(qrow[lane + 32 * e]) * p.scale : 0.0f;
    acc[e] = (!p.first && e < per) ? s[2 + lane + 32 * e] : 0.0f;
  }
  m = p.first ? -INFINITY : s[0];
  l = p.first ? 0.0f : s[1];
  const uint j1 = min(p.k1, uint(pos0) + i + 1);
  for (uint j = p.k0; j < j1; ++j) {
    const device half* kr = kc + kvo + size_t(j) * dkv;
    const device half* vr = vc + kvo + size_t(j) * dkv;
    float sc = 0.0f;
    for (uint e = 0; e < 4; ++e)
      if (e < per) sc += qv[e] * float(kr[lane + 32 * e]);
    sc = simd_sum(sc);
    const float m_new = max(m, sc);
    const float corr = exp(m - m_new), w = exp(sc - m_new);
    l = l * corr + w;
    for (uint e = 0; e < 4; ++e)
      if (e < per) acc[e] = acc[e] * corr + w * float(vr[lane + 32 * e]);
    m = m_new;
  }
  if (p.last) {
    device half* orow = out + size_t(i) * dq + h * p.head_dim;
    for (uint e = 0; e < 4; ++e)
      if (e < per) orow[lane + 32 * e] = half(acc[e] / l);
    return;
  }
  for (uint e = 0; e < 4; ++e)
    if (e < per) s[2 + lane + 32 * e] = acc[e];
  if (lane == 0) {
    s[0] = m;
    s[1] = l;
  }
}

// kc[pos + i] = k[i], vc[pos + i] = v[i]. Grid (d, t); rows outside the cache are skipped (the CPU flags them).
struct LkF16KvParams {
  uint t, d, cap;
};
kernel void lk_f16_kv_write(device half* kc [[buffer(0)]], device half* vc [[buffer(1)]],
                            const device half* k [[buffer(2)]], const device half* v [[buffer(3)]],
                            const device long* pos [[buffer(4)]], constant LkF16KvParams& p [[buffer(5)]],
                            uint2 gid [[thread_position_in_grid]]) {
  const uint e = gid.x, i = gid.y;
  const long r = pos[0] + long(i);
  if (e >= p.d || i >= p.t || r < 0 || r >= long(p.cap)) return;
  kc[size_t(r) * p.d + e] = k[size_t(i) * p.d + e];
  vc[size_t(r) * p.d + e] = v[size_t(i) * p.d + e];
}
// lk_f16_kv_write with 8 halves (one 16-byte load / store) per thread (f16.kv_write_v 8; D % 8 == 0, 16-byte aligned
// buffers: the host checks).
kernel void lk_f16_kv_write8(device half* kc [[buffer(0)]], device half* vc [[buffer(1)]],
                             const device half* k [[buffer(2)]], const device half* v [[buffer(3)]],
                             const device long* pos [[buffer(4)]], constant LkF16KvParams& p [[buffer(5)]],
                             uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x, i = gid.y;
  const long r = pos[0] + long(i);
  if (c >= p.d / 8 || i >= p.t || r < 0 || r >= long(p.cap)) return;
  const size_t d8 = p.d / 8;
  reinterpret_cast<device uint4*>(kc)[size_t(r) * d8 + c] = reinterpret_cast<const device uint4*>(k)[size_t(i) * d8 + c];
  reinterpret_cast<device uint4*>(vc)[size_t(r) * d8 + c] = reinterpret_cast<const device uint4*>(v)[size_t(i) * d8 + c];
}

// ---- audio_cnn: conv2d 3x3, stride 2, pad 1, + bias, GELU(erf), NHWC (H = time, W = freq), one chunk --------------

struct LkF16ConvParams {
  uint h_in, w_in, h_out, w_out, ci, co;
};

// First layer, straight from the features: x[t, f] = half(features[f, t]) (the chunk's [freq, time] f32 block,
// transposed and cast), Ci = 1. w [co, 3, 3, 1], out [h_out, w_out, co]. Grid (co, w_out, h_out).
kernel void lk_f16_conv1_feat(const device float* feat [[buffer(0)]], const device half* w [[buffer(1)]],
                              const device half* bias [[buffer(2)]], device half* out [[buffer(3)]],
                              constant LkF16ConvParams& p [[buffer(4)]], uint3 gid [[thread_position_in_grid]]) {
  const uint co = gid.x, ow = gid.y, oh = gid.z;
  if (co >= p.co || ow >= p.w_out || oh >= p.h_out) return;
  float acc = float(bias[co]);
  for (uint kt = 0; kt < 3; ++kt) {
    const int ih = int(oh * 2 + kt) - 1;
    if (ih < 0 || ih >= int(p.h_in)) continue;
    for (uint kf = 0; kf < 3; ++kf) {
      const int iw = int(ow * 2 + kf) - 1;
      if (iw < 0 || iw >= int(p.w_in)) continue;
      const float xv = float(half(feat[size_t(iw) * p.h_in + uint(ih)]));
      acc += xv * float(w[(co * 3 + kt) * 3 + kf]);
    }
  }
  out[(size_t(oh) * p.w_out + ow) * p.co + co] = half(lk_gelu_erf(acc));
}

// Later layers: in [h_in, w_in, ci] half, w [co, 3, 3, ci], out [h_out, w_out, co], as an implicit GEMM with the
// tiling of lk_f16_gemm: out[m, co] = sum_kk A[m, kk] * w[co, kk] for output position m = oh * w_out + ow and
// kk = (kt * 3 + kf) * ci + c (the weight's own flattening), A[m, kk] = in[2 oh + kt - 1, 2 ow + kf - 1, c] (0 in the
// padding). Grid: threadgroups (ceil(co / 16), ceil(h_out * w_out / 16)) of 16x16 threads.
kernel void lk_f16_conv3x3s2_gelu(const device half* in [[buffer(0)]], const device half* w [[buffer(1)]],
                                  const device half* bias [[buffer(2)]], device half* out [[buffer(3)]],
                                  constant LkF16ConvParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                  uint2 lid [[thread_position_in_threadgroup]]) {
  constexpr uint TS = 16;
  threadgroup float As[TS][TS];
  threadgroup float Bs[TS][TS + 1];
  const uint npos = p.h_out * p.w_out, k = 9 * p.ci;
  const uint m = tg.y * TS + lid.y, co = tg.x * TS + lid.x;
  const uint am = tg.y * TS + lid.y;  // A tile row loaded by this thread
  const int aoh = int(am / p.w_out), aow = int(am % p.w_out);
  const uint bco = tg.x * TS + lid.y;  // B tile column loaded by this thread (k along lid.x: coalesced weight rows)
  float acc = 0.0f;
  for (uint k0 = 0; k0 < k; k0 += TS) {
    const uint ka = k0 + lid.x;
    float av = 0.0f;
    if (am < npos && ka < k) {
      const uint tap = ka / p.ci, c = ka % p.ci;
      const int ih = 2 * aoh + int(tap / 3) - 1, iw = 2 * aow + int(tap % 3) - 1;
      if (ih >= 0 && ih < int(p.h_in) && iw >= 0 && iw < int(p.w_in))
        av = float(in[(size_t(ih) * p.w_in + uint(iw)) * p.ci + c]);
    }
    As[lid.y][lid.x] = av;
    Bs[lid.x][lid.y] = (bco < p.co && ka < k) ? float(w[size_t(bco) * k + ka]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < TS; ++kk) acc += As[lid.y][kk] * Bs[kk][lid.x];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (m >= npos || co >= p.co) return;
  out[size_t(m) * p.co + co] = half(lk_gelu_erf(acc + float(bias[co])));
}

// ---- measurement probes (prof-lokinfer `peaks` / `access-pattern`; docs/prof-lokinfer.md) ----------------------
// Read-only streaming kernels that measure the device's memory system, not model kernels. The loads feed an XOR
// accumulator whose result is stored only under an impossible condition, so nothing but the reads costs time
// (method: metal-perf's bandwidth / access-pattern probes, docs/impl-notes/research-metal-perf.md section 4).

struct LkProbeReadParams {
  uint count;  // uint4 elements
};
// Grid-stride reads of 16-byte elements, 4 independent loads in flight per iteration (one simdgroup load instruction
// covers 512 contiguous bytes).
kernel void lk_probe_read(const device uint4* src [[buffer(0)]], device uint* sink [[buffer(1)]],
                          constant LkProbeReadParams& p [[buffer(2)]], uint i [[thread_position_in_grid]],
                          uint grid [[threads_per_grid]]) {
  uint4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  uint k = i;
  for (; k + 3 * grid < p.count; k += 4 * grid) {
    a0 ^= src[k];
    a1 ^= src[k + grid];
    a2 ^= src[k + 2 * grid];
    a3 ^= src[k + 3 * grid];
  }
  for (; k < p.count; k += grid) a0 ^= src[k];
  const uint4 acc = a0 ^ a1 ^ a2 ^ a3;
  if (all(acc == uint4(0x12345678u))) sink[0] = acc.x;
}

struct LkProbeRowsParams {
  uint rows;       // a multiple of 32
  uint row_bytes;  // a multiple of 16 * step
  uint step;       // 16-byte loads per lane per step
  uint tiled;      // 0: row-wise order, 1: tiled order
};
// One simdgroup per threadgroup, 32 rows per simdgroup. Row-wise: lane l walks its own row (32 different rows per
// load instruction, like a per-row fragment loader). Tiled: the simdgroup's 32 rows are stored as consecutive
// [32 rows x step*16 B] blocks and the lanes read consecutive 16-byte chunks (512 contiguous bytes per instruction).
// Both read every byte once.
kernel void lk_probe_rows(const device uchar* base [[buffer(0)]], device uint* sink [[buffer(1)]],
                          constant LkProbeRowsParams& p [[buffer(2)]], uint sg [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  uint4 acc = 0;
  const uint sb = p.step * 16;
  const device uchar* tile = base + size_t(sg) * 32 * p.row_bytes;
  if (p.tiled == 0) {
    const device uchar* row = tile + size_t(lane) * p.row_bytes;
    for (uint k = 0; k < p.row_bytes; k += sb)
      for (uint j = 0; j < sb; j += 16) acc ^= *(const device uint4*)(row + k + j);
  } else {
    for (uint k = 0; k < p.row_bytes; k += sb) {
      const device uchar* block = tile + size_t(k) * 32;
      for (uint j = lane * 16; j < 32 * sb; j += 32 * 16) acc ^= *(const device uint4*)(block + j);
    }
  }
  if (all(acc == uint4(0x12345678u))) sink[0] = acc.x;
}
