// Qwen3.8 27B basic GPU kernels (the UD-Q5_K_M GGUF port, docs/impl-notes/qwen38-27b-port-plan.md Q38.7): one kernel
// per reference step, no fusion; half storage, float math, one rounding at each half output. Host side:
// kernels/gpu/qwen38_gpu.cpp; Python ops: python/lokinfer/ops/f16_gpu.py ("Qwen3.8" section).
#include <metal_stdlib>

#include "lk_kquant.h"
using namespace metal;

#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// ---- RMSNorm with an f32 gain (the GGUF's gains are 1 + bf16 in f32: not exact in f16): y = half(x * rsqrt(mean(x^2) +
// eps) * g) in float, one rounding. Over each W-wide group of a row (W = C: the layer norms; W = 256: q_norm / k_norm).
// One threadgroup per group. Grid (groups).
struct LkQ38NormParams {
  uint rows, cols;  // groups, W
  float eps;
};
kernel void lk_q38_rmsnorm(const device half* x [[buffer(0)]], const device float* g [[buffer(1)]],
                           device half* out [[buffer(2)]], constant LkQ38NormParams& p [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                           uint nthreads [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sh[32];
  const device half* xr = x + size_t(row) * p.cols;
  float s = 0.0f;
  for (uint c = lid; c < p.cols; c += nthreads) {
    const float v = float(xr[c]);
    s += v * v;
  }
  s = simd_sum(s);
  if (lane == 0) sh[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  for (uint k = 0; k < (nthreads + 31) / 32; ++k) t += sh[k];
  const float r = rsqrt(t / float(p.cols) + p.eps);
  device half* orow = out + size_t(row) * p.cols;
  for (uint c = lid; c < p.cols; c += nthreads) orow[c] = half(float(xr[c]) * r * g[c]);
}

// ---- dequantization of the fold's planar layouts (models/qwen38/model.py fold_checkpoint), w rounded once to half from
// its float value. Grid (k, n). transpose: out f16[K, N] (the GEMM's B), else f16[N, K].
// Q5_K: q u8[N, K / 2] (value 2i in the low nibble of byte i), h u8[N, K / 8] (bit b of byte j = the 5th bit of value
// 8 j + b), meta u8[N, K / 256 * 20] (planar Q4_K meta: f16 d, f16 dmin, (u8 sc, u8 m) x 8); w = d sc q - dmin m.
struct LkQ38DequantParams {
  uint n, k, transpose;
};
kernel void lk_q38_dequant_q5k(const device uchar* q [[buffer(0)]], const device uchar* h [[buffer(1)]],
                               const device uchar* meta [[buffer(2)]], device half* out [[buffer(3)]],
                               constant LkQ38DequantParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint j = gid.x, r = gid.y;
  if (j >= p.k || r >= p.n) return;
  const uint lo = (uint(q[size_t(r) * (p.k / 2) + j / 2]) >> (4 * (j % 2))) & 0xFu;
  const uint hi = (uint(h[size_t(r) * (p.k / 8) + j / 8]) >> (j % 8)) & 1u;
  const float2 so = lk_q4k_so(meta + size_t(r) * lk_q4k_meta_row(p.k), j);
  const half v = half(fma(so.x, float(lo | (hi << 4)), -so.y));
  out[p.transpose ? size_t(j) * p.n + r : size_t(r) * p.k + j] = v;
}

// IQ4 (IQ4_NL and IQ4_XS): q u8[N, K / 2] codebook indices (pair order), s f32[N, K / 32] the per-32 scale (IQ4_NL: d;
// IQ4_XS: d (ls - 32); exact in float); w = s kvalues_iq4nl[q] (exact in float: 11 + 5 + 7 bits).
constant float kLkIq4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
kernel void lk_q38_dequant_iq4(const device uchar* q [[buffer(0)]], const device float* s [[buffer(1)]],
                               device half* out [[buffer(2)]], constant LkQ38DequantParams& p [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
  const uint j = gid.x, r = gid.y;
  if (j >= p.k || r >= p.n) return;
  const uint v = (uint(q[size_t(r) * (p.k / 2) + j / 2]) >> (4 * (j % 2))) & 0xFu;
  const half w = half(s[size_t(r) * (p.k / 32) + j / 32] * kLkIq4[v]);
  out[p.transpose ? size_t(j) * p.n + r : size_t(r) * p.k + j] = w;
}

// ---- Gated DeltaNet causal conv (kernel 4) + SiLU over x f16[T, C] with the history state f16[3, C] (the last 3
// pre-conv rows of the sequence so far; pos == 0: zero history): y[t, c] = half(silu(sum_k w[c, k] x[t - 3 + k, c]))
// (tap 3 = the current row), then state = the last 3 rows of [history ; x]. One thread per channel (it owns the
// channel's state column: no race between the reads and the writes). Grid (C).
struct LkQ38ConvParams {
  uint t, c, fresh;  // fresh: pos == 0 (read on the host)
  uint ldx;          // x row stride (>= c: x = the first c columns of a wider packed projection; c otherwise)
};
kernel void lk_q38_gdn_conv(const device half* x [[buffer(0)]], const device float* w [[buffer(1)]],
                            device half* st [[buffer(2)]], device half* y [[buffer(3)]],
                            constant LkQ38ConvParams& p [[buffer(4)]],
                            uint c [[thread_position_in_grid]]) {
  if (c >= p.c) return;
  const bool fresh = p.fresh != 0;
  half h0 = fresh ? half(0) : st[c], h1 = fresh ? half(0) : st[p.c + c], h2 = fresh ? half(0) : st[2 * p.c + c];
  const float4 wc = *reinterpret_cast<const device float4*>(w + 4 * size_t(c));
  for (uint t = 0; t < p.t; ++t) {
    const half xt = x[size_t(t) * p.ldx + c];
    // explicit fma chain: the same bits in every conv kernel (lk_q38_gdn_conv, lk_q38_gdn_dec_a; contraction is per kernel)
    const float s = fma(wc.w, float(xt), fma(wc.z, float(h2), fma(wc.y, float(h1), wc.x * float(h0))));
    y[size_t(t) * p.c + c] = half(s / (1.0f + precise::exp(-s)));
    h0 = h1;
    h1 = h2;
    h2 = xt;
  }
  st[c] = h0;
  st[p.c + c] = h1;
  st[2 * p.c + c] = h2;
}

// ---- Gated DeltaNet recurrence (the GGUF's tiled head order: value head h reads key head h % HK). y f16[T, 2 HK DK +
// HV DV] = the conv output [q | k | v]; b, a f16[T, HV]; ssm_a, dt f32[HV]; state f32[HV * DV, DK] (row (h, j) = column
// j of the reference's S_h [DK, DV]: contiguous over k); out f32[T, HV * DV]. Per token: q, k L2-normed (x rsqrt(sum
// x^2 + 1e-6)), q / sqrt(DK); beta = sigmoid(b); decay = exp(softplus(a + dt) ssm_a); S *= decay; delta = beta (v - S^T
// k); S += k delta^T; o = S^T q. pos == 0: the state starts at zero. One simdgroup per state row (lane: 4 k values in
// registers), 4 rows per threadgroup. DK = DV = 128. Grid (DV / 4, HV) threadgroups of 128.
struct LkQ38RecParams {
  uint t, hk, hv, fresh;  // fresh: pos == 0 (read on the host)
};
kernel void lk_q38_gdn_rec(const device half* y [[buffer(0)]], const device half* b [[buffer(1)]],
                           const device half* a [[buffer(2)]], const device float* ssm_a [[buffer(3)]],
                           const device float* dt [[buffer(4)]], device float* st [[buffer(5)]],
                           device float* out [[buffer(6)]], constant LkQ38RecParams& p [[buffer(7)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint DK = 128, DV = 128;
  const uint h = tg.y, j = tg.x * 4 + sg, kh = h % p.hk;
  const uint width = 2 * p.hk * DK + p.hv * DV;
  device float4* srow = reinterpret_cast<device float4*>(st + (size_t(h) * DV + j) * DK) + lane;
  float4 s = p.fresh != 0 ? float4(0.0f) : *srow;
  const float ah = ssm_a[h], dth = dt[h];
  for (uint t = 0; t < p.t; ++t) {
    const device half* yt = y + size_t(t) * width;
    const float4 q = float4(*reinterpret_cast<const device half4*>(yt + kh * DK + 4 * lane));
    const float4 k = float4(*reinterpret_cast<const device half4*>(yt + p.hk * DK + kh * DK + 4 * lane));
    const float v = float(yt[2 * p.hk * DK + h * DV + j]);
    const float qs = rsqrt(simd_sum(dot(q, q)) + 1e-6f) * rsqrt(float(DK));
    const float ks = rsqrt(simd_sum(dot(k, k)) + 1e-6f);
    const float bt = float(b[size_t(t) * p.hv + h]), at = float(a[size_t(t) * p.hv + h]) + dth;
    const float beta = 1.0f / (1.0f + precise::exp(-bt));
    const float sp = at > 20.0f ? at : precise::log(1.0f + precise::exp(at));  // torch softplus (threshold 20)
    const float decay = precise::exp(sp * ah);
    const float4 kn = k * ks, qn = q * qs;
    s *= decay;
    const float delta = beta * (v - simd_sum(dot(s, kn)));
    s += kn * delta;
    const float o = simd_sum(dot(s, qn));
    if (lane == 0) out[size_t(t) * (p.hv * DV) + h * DV + j] = o;
  }
  *srow = s;
}

// ---- gated RMSNorm (Qwen3_5RMSNormGated): per 128-wide head of o f32[R, H * 128]: half(o rsqrt(mean(o^2) + eps) w
// silu(z)) (w f32[128] shared by the heads, z f16[R, H * 128]). One simdgroup per head-row (4 values per lane), 8 per
// threadgroup. Grid (groups / 8).
struct LkQ38GNormParams {
  uint groups;
  float eps;
};
kernel void lk_q38_gated_norm(const device float* o [[buffer(0)]], const device half* z [[buffer(1)]],
                              const device float* w [[buffer(2)]], device half* out [[buffer(3)]],
                              constant LkQ38GNormParams& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint gi = tg * 8 + sg;
  if (gi >= p.groups) return;
  const size_t base = size_t(gi) * 128 + 4 * lane;
  const float4 v = *reinterpret_cast<const device float4*>(o + base);
  const float r = rsqrt(simd_sum(dot(v, v)) / 128.0f + p.eps);
  const float4 zz = float4(*reinterpret_cast<const device half4*>(z + base));
  const float4 g = *reinterpret_cast<const device float4*>(w + 4 * lane);
  const float4 sz = zz / (1.0f + precise::exp(-zz));
  *reinterpret_cast<device half4*>(out + base) = half4(v * r * g * sz);
}

// ---- attention output gate: half(x * sigmoid(g)) over f16[R, C]. Grid (n).
struct LkQ38EltParams {
  uint n;
};
kernel void lk_q38_sigmoid_mul(const device half* x [[buffer(0)]], const device half* g [[buffer(1)]],
                               device half* out [[buffer(2)]], constant LkQ38EltParams& p [[buffer(3)]],
                               uint i [[thread_position_in_grid]]) {
  if (i >= p.n) return;
  out[i] = half(float(x[i]) / (1.0f + precise::exp(-float(g[i]))));
}
// lk_q38_sigmoid_mul with V half4 per thread (q38.sigmoid_mul_v 4 / 8; n % (4 V) == 0, 8-byte aligned buffers): the
// same per-element formula, bit-identical.
template <uint V>
[[kernel]] void lk_q38_sigmoid_mul_v(const device half4* x [[buffer(0)]], const device half4* g [[buffer(1)]],
                                     device half4* out [[buffer(2)]], constant LkQ38EltParams& p [[buffer(3)]],
                                     uint i [[thread_position_in_grid]]) {
  if (i >= p.n / (4 * V)) return;
  for (uint e = 0; e < V; ++e) {
    const uint j = i * V + e;
    out[j] = half4(float4(x[j]) / (1.0f + precise::exp(-float4(g[j]))));
  }
}
template [[host_name("lk_q38_sigmoid_mul4")]] [[kernel]] decltype(lk_q38_sigmoid_mul_v<1>) lk_q38_sigmoid_mul_v<1>;
template [[host_name("lk_q38_sigmoid_mul8")]] [[kernel]] decltype(lk_q38_sigmoid_mul_v<2>) lk_q38_sigmoid_mul_v<2>;
