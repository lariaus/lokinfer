// Gemma 4 basic GPU kernels (the 31B QAT Q4_0 GGUF port, docs/impl-notes/gemma4-31b-port-plan.md G4.7): one kernel per
// reference step, no fusion; half storage, float math, one rounding at the output. Host side: kernels/gpu/gemma4_gpu.cpp;
// Python ops: python/lokinfer/ops/f16_gpu.py ("Gemma 4" section).
#include <metal_stdlib>

#include "lk_mma.h"
using namespace metal;

#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// ---- Q4_0 dequantization (llama.cpp GGUF): q u8[N, K / 2] (value 2i in the low nibble of byte i, 2i + 1 in the high
// one: the fold's planar repack of the 18-byte blocks), scales f16[N, K / 32] = d; w = half(d * (q - 8)) (the product is
// exact in float: one rounding). Grid (k, n).
// lk_g4_rh: an f16 rounding the reference performs mid-expression. Under Metal's default fast math the compiler folds
// float(half(v)) back to v (even through a half add); this file's math_mode(safe) keeps it (2026-12-14). z: unused.
inline float lk_g4_rh(float v, uint z) { return float(half(v)); }
// VEC paths of the row kernels (2026-12-15, decode profile: postnorm_add_rms 30 us per 5376-wide row = 21 dependent
// strided steps per pass on 256 threads): up to 1024 threads, half4 chunks c4 = lid and lid + nthreads (cols <= 8192)
// held in registers across the passes. rmsnorm_g4 and the post-norm kernels share these helpers: same sum order.
inline float lk_g4_tgsum(float s, threadgroup float* sh, uint sg, uint lane, uint nthreads) {
  s = simd_sum(s);
  if (lane == 0) sh[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  for (uint k = 0; k < (nthreads + 31) / 32; ++k) t += sh[k];
  threadgroup_barrier(mem_flags::mem_threadgroup);  // sh reusable
  return t;
}
inline float lk_g4_ss2(float4 a, float4 b) { return dot(a, a) + dot(b, b); }

struct LkG4DequantParams {
  uint n, k, transpose;
};
kernel void lk_g4_dequant_q40(const device uchar* q [[buffer(0)]], const device half* scales [[buffer(1)]],
                              device half* out [[buffer(2)]], constant LkG4DequantParams& p [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
  const uint j = gid.x, r = gid.y;
  if (j >= p.k || r >= p.n) return;
  const uint v = (uint(q[size_t(r) * (p.k / 2) + j / 2]) >> (4 * (j % 2))) & 0xFu;
  const half o = half(float(scales[size_t(r) * (p.k / 32) + j / 32]) * float(int(v) - 8));
  out[p.transpose ? size_t(j) * p.n + r : size_t(r) * p.k + j] = o;
}

// ---- elementwise --------------------------------------------------------------------------------------------------

struct LkG4EltParams {
  uint n;
  float s;
};

// gelu_pytorch_tanh(g) * u: 0.5 g (1 + tanh(sqrt(2 / pi) (g + 0.044715 g^3))) u in float.
kernel void lk_g4_gelu_tanh_mul(const device half* g [[buffer(0)]], const device half* u [[buffer(1)]],
                                device half* out [[buffer(2)]], constant LkG4EltParams& p [[buffer(3)]],
                                uint i [[thread_position_in_grid]]) {
  if (i >= p.n) return;
  // 0.5 (1 + tanh(z)) = 1 / (1 + exp(-2 z)): no cancellation for large negative x (1 + tanh(z) -> 0 in float)
  const float x = float(g[i]);
  const float z = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  out[i] = half(x / (1.0f + precise::exp(-2.0f * z)) * float(u[i]));
}

// x * s (the embedding's sqrt(hidden), the layer scalars).
kernel void lk_g4_scale(const device half* x [[buffer(0)]], device half* out [[buffer(1)]],
                        constant LkG4EltParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= p.n) return;
  out[i] = half(float(x[i]) * p.s);
}

// cap * tanh(x / cap) on f32 logits.
kernel void lk_g4_softcap(const device float* x [[buffer(0)]], device float* out [[buffer(1)]],
                          constant LkG4EltParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= p.n) return;
  out[i] = p.s * precise::tanh(x[i] / p.s);
}

// ---- RMSNorm, Gemma 4's rounding: y = half(x * rsqrt(mean(x^2) + eps) * g) in float (ONE rounding; the Qwen / Llama
// rmsnorm_f16_gpu rounds x * r first). Over each W-wide group of a row (W = C: the norms; W = head_dim: q_norm / k_norm;
// v_norm passes g = ones). One threadgroup per group. Grid (groups).
struct LkG4NormParams {
  uint rows, cols;  // groups, W
  float eps;
  uint vec;  // 1: the VEC path (cols % 4 == 0, cols <= 8 * threads)
};
kernel void lk_g4_rmsnorm(const device half* x [[buffer(0)]], const device half* g [[buffer(1)]],
                          device half* out [[buffer(2)]], constant LkG4NormParams& p [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                          uint nthreads [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sh[32];
  const device half* xr = x + size_t(row) * p.cols;
  if (p.vec) {
    const uint n4 = p.cols / 4, c0 = lid, c1 = lid + nthreads;
    const device half4* x4 = reinterpret_cast<const device half4*>(xr);
    const device half4* g4 = reinterpret_cast<const device half4*>(g);
    device half4* o4 = reinterpret_cast<device half4*>(out + size_t(row) * p.cols);
    const float4 v0 = c0 < n4 ? float4(x4[c0]) : float4(0.0f), v1 = c1 < n4 ? float4(x4[c1]) : float4(0.0f);
    const float r = rsqrt(lk_g4_tgsum(lk_g4_ss2(v0, v1), sh, sg, lane, nthreads) / float(p.cols) + p.eps);
    if (c0 < n4) o4[c0] = half4(v0 * r * float4(g4[c0]));
    if (c1 < n4) o4[c1] = half4(v1 * r * float4(g4[c1]));
    return;
  }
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
  for (uint c = lid; c < p.cols; c += nthreads) orow[c] = half(float(xr[c]) * r * float(g[c]));
}

// ---- causal GQA over linear caches with an optional sliding window and an explicit scale (Gemma 4: scale 1, QK-norm;
// window 1024 on the sliding layers: keys max(0, q - window + 1) .. q; window 0 = none). Head dims multiples of 32 up to
// 512 (per = head_dim / 32 <= 16 values per lane). One simdgroup per (row, head), 4 rows per threadgroup. Key chunks with
// the online softmax state in st [t, q_heads, head_dim + 2] between dispatches (as lk_f16_attention_gqa).
struct LkG4AttnParams {
  uint t, q_heads, kv_heads, head_dim, window, cap;
  float scale;
  uint k0, k1, first, last;
};
kernel void lk_g4_attention(const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                            const device half* vc [[buffer(2)]], const device long* pos [[buffer(3)]],
                            device half* out [[buffer(4)]], device float* st [[buffer(5)]],
                            constant LkG4AttnParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint i = tg.x * 4 + sg, h = tg.y;
  const long pos0 = pos[0];
  if (i >= p.t || h >= p.q_heads || pos0 < 0 || pos0 + long(p.t) > long(p.cap)) return;
  const uint dq = p.q_heads * p.head_dim, dkv = p.kv_heads * p.head_dim, per = p.head_dim / 32;
  const uint kvo = h / (p.q_heads / p.kv_heads) * p.head_dim;
  const device half* qrow = q + size_t(i) * dq + h * p.head_dim;
  device float* s = st + (size_t(i) * p.q_heads + h) * (p.head_dim + 2);
  float qv[16], acc[16], m, l;
  for (uint e = 0; e < 16; ++e) {
    qv[e] = e < per ? float(qrow[lane + 32 * e]) * p.scale : 0.0f;
    acc[e] = (!p.first && e < per) ? s[2 + lane + 32 * e] : 0.0f;
  }
  m = p.first ? -INFINITY : s[0];
  l = p.first ? 0.0f : s[1];
  const long qp = pos0 + long(i);
  const long lo = p.window ? max(0L, qp - long(p.window) + 1) : 0L;
  const uint j0 = max(p.k0, uint(lo)), j1 = min(p.k1, uint(qp) + 1);
  for (uint j = j0; j < j1; ++j) {
    const device half* kr = kc + kvo + size_t(j) * dkv;
    const device half* vr = vc + kvo + size_t(j) * dkv;
    float sc = 0.0f;
    for (uint e = 0; e < 16; ++e)
      if (e < per) sc += qv[e] * float(kr[lane + 32 * e]);
    sc = simd_sum(sc);
    const float m_new = max(m, sc);
    const float corr = exp(m - m_new), w = exp(sc - m_new);
    l = l * corr + w;
    for (uint e = 0; e < 16; ++e)
      if (e < per) acc[e] = acc[e] * corr + w * float(vr[lane + 32 * e]);
    m = m_new;
  }
  if (p.last) {
    device half* orow = out + size_t(i) * dq + h * p.head_dim;
    for (uint e = 0; e < 16; ++e)
      if (e < per) orow[lane + 32 * e] = half(acc[e] / l);
    return;
  }
  for (uint e = 0; e < 16; ++e)
    if (e < per) s[2 + lane + 32 * e] = acc[e];
  if (lane == 0) {
    s[0] = m;
    s[1] = l;
  }
}

// ---- the Q4_0 embedding with Gemma's scale (the opt graph): out[t, j] = half(d (q - 8) * s) of row ids[t] (float
// math: d (q - 8) exact, one float rounding of the scaled value, one half rounding). An id outside [0, V) reads row 0.
struct LkG4EmbParams {
  uint t, d, v;
  float s;
};
kernel void lk_g4_embedding_q40(const device long* ids [[buffer(0)]], const device uchar* q [[buffer(1)]],
                                const device half* scales [[buffer(2)]], device half* out [[buffer(3)]],
                                constant LkG4EmbParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint j = gid.x, t = gid.y;
  if (j >= p.d || t >= p.t) return;
  const long id = ids[t];
  const size_t r = (id < 0 || id >= long(p.v)) ? 0 : size_t(id);
  const uint v = (uint(q[r * (p.d / 2) + j / 2]) >> (4 * (j % 2))) & 0xFu;
  out[size_t(t) * p.d + j] = half(float(scales[r * (p.d / 32) + j / 32]) * float(int(v) - 8) * p.s);
}

// ---- q / k / v norm + RoPE + KV write in one dispatch (the opt graph; vLLM's fused_qk_norm_rope + KV update idea,
// written for Gemma 4). qkv [t, q_heads * hd + kv_heads * hd (+ kv_heads * hd: v, has_v)]; global layers (has_v = 0):
// v = the raw k head (k_eq_v). Per head: q / k: y = half(x r g) (rmsnorm_g4's single rounding), out = half(y0 c - y1 s),
// half(y1 c + y0 s) over the pairs (j, j + hd / 2) with the angle of lk_f16_rope_tab (inv f32[hd / 2]); v: half(x r)
// (no gain), no RoPE. q -> out [t, q_heads * hd], k -> kc[pos + i], v -> vc[pos + i] (caches f16[cap, kv_heads * hd]).
// One 256-thread threadgroup per row: the row's hd / 2 cos / sin into threadgroup memory, simdgroup sg takes head
// slots sg, sg + 8, ... (q, then k, then v); lane l holds pairs l * NP .. l * NP + NP - 1 (NP = hd / 64).
struct LkG4QkrParams {
  uint t, q_heads, kv_heads, hd, has_v, cap;
  float eps, two_pi_hi, two_pi_lo;
  uint zero;  // lk_g4_rh
  uint ring;  // write sequence row j at cache row j % cap (pos + t > cap allowed; t <= cap)
};
kernel void lk_g4_qkv_norm_rope_kv(const device half* qkv [[buffer(0)]], const device half* qg [[buffer(1)]],
                                   const device half* kg [[buffer(2)]], const device float* inv [[buffer(3)]],
                                   const device long* pos [[buffer(4)]], device half* kc [[buffer(5)]],
                                   device half* vc [[buffer(6)]], device half* out [[buffer(7)]],
                                   constant LkG4QkrParams& p [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  // grid (rows, ceil(slots / 8)) (2026-12-15, decode profile: one 256-thread threadgroup per row ran the 40-64 head
  // slots 8 deep, ~24 us per call): simdgroup sg of threadgroup tg.y takes slot tg.y * 8 + sg
  const uint i = tg.x;
  threadgroup float cs[256], sn[256];
  const long pos0 = pos[0];
  if (pos0 < 0 || (!p.ring && pos0 + long(p.t) > long(p.cap))) return;  // checked on the CPU too
  const long row = pos0 + long(i);
  const size_t crow = p.ring ? size_t(row % long(p.cap)) : size_t(row);
  const uint hd = p.hd, nf = hd / 2, np = hd / 64;
  for (uint j = tid; j < nf; j += 256) {
    const float angle = float(row) * inv[j];
    const float k = rint(angle * 0.15915494309189535f);
    float rr = fma(-k, p.two_pi_hi, angle);
    rr = fma(-k, p.two_pi_lo, rr);
    cs[j] = cos(rr);
    sn[j] = sin(rr);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint width = (p.q_heads + (p.has_v ? 2 : 1) * p.kv_heads) * hd, kvd = p.kv_heads * hd;
  const uint slots = p.q_heads + 2 * p.kv_heads;
  const device half* xr = qkv + size_t(i) * width;
  for (uint slot = tg.y * 8 + sg; slot < slots; slot += 8 * 1024) {  // one pass
    const bool is_q = slot < p.q_heads, is_v = slot >= p.q_heads + p.kv_heads;
    const uint kh = is_q ? 0 : is_v ? slot - p.q_heads - p.kv_heads : slot - p.q_heads;
    // source head: q slot, k slot, v slot (has_v) or the k head (k_eq_v)
    const device half* src = is_q ? xr + slot * hd
                           : xr + p.q_heads * hd + ((is_v && p.has_v) ? kvd : 0) + kh * hd;
    float a[8], b[8];  // pairs (j, j + nf), j = lane * np + e
    float ss = 0.0f;
    for (uint e = 0; e < np; ++e) {
      const uint j = lane * np + e;
      a[e] = float(src[j]);
      b[e] = float(src[j + nf]);
      ss += a[e] * a[e] + b[e] * b[e];
    }
    const float r = rsqrt(simd_sum(ss) / float(hd) + p.eps);
    if (is_v) {
      device half* dst = vc + crow * kvd + kh * hd;
      for (uint e = 0; e < np; ++e) {
        const uint j = lane * np + e;
        dst[j] = half(a[e] * r);
        dst[j + nf] = half(b[e] * r);
      }
      continue;
    }
    const device half* g = is_q ? qg : kg;
    device half* dst = is_q ? out + size_t(i) * p.q_heads * hd + slot * hd : kc + crow * kvd + kh * hd;
    for (uint e = 0; e < np; ++e) {
      const uint j = lane * np + e;
      const float y0 = lk_g4_rh(a[e] * r * float(g[j]), p.zero), y1 = lk_g4_rh(b[e] * r * float(g[j + nf]), p.zero);
      dst[j] = half(y0 * cs[j] - y1 * sn[j]);
      dst[j + nf] = half(y1 * cs[j] + y0 * sn[j]);
    }
  }
}

// ---- post-norm + residual (+ layer scalar) in one dispatch (the opt graph; llama.cpp fuses RMS_NORM + MUL + ADD):
// out = half(res + half(x r g)), then (scale != 1) half(out * s): the roundings of rmsnorm_g4 + add + scale. One
// threadgroup per row (x, res, out f16[R, C]); out may alias res.
struct LkG4PostParams {
  uint rows, cols;
  float eps, s;
  uint has_s, zero, vec;
};
// NEXT (2026-12-14, L1 qg 1 loser: the rms-folded decode GEMV re-reads x and gamma in every threadgroup, as many bytes
// as its 4 weight rows): the post-norm kernel holds the whole new residual row, so it also writes the NEXT block's
// RMSNorm y = half(h * r' * g2) (the reference's rounding, rmsnorm_g4's sum order): the projections become plain GEMVs.
template <bool NEXT>
kernel void lk_g4_postnorm_add(const device half* x [[buffer(0)]], const device half* g [[buffer(1)]],
                               const device half* res [[buffer(2)]], device half* out [[buffer(3)]],
                               constant LkG4PostParams& p [[buffer(4)]], const device half* g2 [[buffer(5)]],
                               device half* y [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
                               uint lid [[thread_position_in_threadgroup]], uint nthreads [[threads_per_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sh[32];
  const device half* xr = x + size_t(row) * p.cols;
  if (p.vec) {
    const uint n4 = p.cols / 4, c0 = lid, c1 = lid + nthreads;
    const bool a0 = c0 < n4, a1 = c1 < n4;
    const device half4* x4 = reinterpret_cast<const device half4*>(xr);
    const device half4* r4 = reinterpret_cast<const device half4*>(res + size_t(row) * p.cols);
    const device half4* g4 = reinterpret_cast<const device half4*>(g);
    device half4* o4 = reinterpret_cast<device half4*>(out + size_t(row) * p.cols);
    const float4 v0 = a0 ? float4(x4[c0]) : float4(0.0f), v1 = a1 ? float4(x4[c1]) : float4(0.0f);
    const float r = rsqrt(lk_g4_tgsum(lk_g4_ss2(v0, v1), sh, sg, lane, nthreads) / float(p.cols) + p.eps);
    half4 h0 = half4(0.0h), h1 = half4(0.0h);
    if (a0) {
      h0 = half4(float4(r4[c0]) + float4(half4(v0 * r * float4(g4[c0]))));
      if (p.has_s) h0 = half4(float4(h0) * p.s);
      o4[c0] = h0;
    }
    if (a1) {
      h1 = half4(float4(r4[c1]) + float4(half4(v1 * r * float4(g4[c1]))));
      if (p.has_s) h1 = half4(float4(h1) * p.s);
      o4[c1] = h1;
    }
    if (!NEXT) return;
    const float r2 = rsqrt(lk_g4_tgsum(lk_g4_ss2(float4(h0), float4(h1)), sh, sg, lane, nthreads) / float(p.cols) + p.eps);
    const device half4* q4 = reinterpret_cast<const device half4*>(g2);
    device half4* y4 = reinterpret_cast<device half4*>(y + size_t(row) * p.cols);
    if (a0) y4[c0] = half4(float4(h0) * r2 * float4(q4[c0]));
    if (a1) y4[c1] = half4(float4(h1) * r2 * float4(q4[c1]));
    return;
  }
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
  const device half* rr = res + size_t(row) * p.cols;
  device half* orow = out + size_t(row) * p.cols;
  float s2 = 0.0f;
  for (uint c = lid; c < p.cols; c += nthreads) {
    half o = half(float(rr[c]) + lk_g4_rh(float(xr[c]) * r * float(g[c]), p.zero));
    if (p.has_s) o = half(lk_g4_rh(float(o), p.zero) * p.s);
    orow[c] = o;
    if (NEXT) s2 += float(o) * float(o);
  }
  if (!NEXT) return;
  s2 = simd_sum(s2);
  threadgroup_barrier(mem_flags::mem_threadgroup);  // every read of sh done
  if (lane == 0) sh[sg] = s2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t2 = 0.0f;
  for (uint k = 0; k < (nthreads + 31) / 32; ++k) t2 += sh[k];
  const float r2 = rsqrt(t2 / float(p.cols) + p.eps);
  device half* yrow = y + size_t(row) * p.cols;
  for (uint c = lid; c < p.cols; c += nthreads) yrow[c] = half(float(orow[c]) * r2 * float(g2[c]));
}
template [[host_name("lk_g4_postnorm_add")]] kernel decltype(lk_g4_postnorm_add<false>) lk_g4_postnorm_add<false>;
template [[host_name("lk_g4_postnorm_add_rms")]] kernel decltype(lk_g4_postnorm_add<true>) lk_g4_postnorm_add<true>;

// ---- decode / few-row attention for Gemma 4 (the opt graph): head dims 256 (sliding, G = 2) and 512 (global, G = 8),
// optional sliding window, optional ring cache (row j of the sequence at cache row j % cap: the sliding layers keep
// only window + chunk rows). Grid (kv_heads, splits, rows): threadgroup = one kv head x one key range of one query row;
// G * KS simdgroups, simdgroup sg = (g = sg % G: q head kv * G + g, ks = sg / G: keys jb + ks, jb + ks + KS, ...), UN
// keys per step; lanes hold HD / 32 contiguous dims; online softmax in the exp2 domain; the KS slices of a head merge
// in threadgroup memory, the split's partial (m, l, unnormalized acc[HD]) goes to part[row][hq][split] (HD + 4 floats);
// lk_g4_attn_combine merges the splits.
struct LkG4DecParams {
  uint t, q_heads, kv_heads, cap, window, ring, splits;
  float scale;
  uint r0;      // the block's first row (q / out / part are bound at the block)
  uint direct;  // splits == 1: write the normalized output to out (buffer 6), no combine dispatch
  // QKV (one decode row): lk_g4_qkv_norm_rope_kv's inputs (q = the raw qkv row, has_v, eps, 2 pi hi / lo, zero)
  uint has_v, zero;
  float eps, two_pi_hi, two_pi_lo;
};
// QKV: q / k RMSNorm (gamma) + RoPE, v RMSNorm, of one head on the lanes' contiguous dims (lane holds PER dims; the
// RoPE partner of dim d < HD / 2 is d + HD / 2 = the same slot of lane ^ 16): lk_g4_qkv_norm_rope_kv's roundings
// (sum of squares in another order). Returns the half result as float.
template <uint HD>
inline void lk_g4_dec_norm_rope(const device half* src, const device half* gam, const device float* inv, long row,
                                constant LkG4DecParams& p, uint lane, bool rope, thread float* outv) {
  constexpr uint PER = HD / 32, NF = HD / 2;
  float a[PER], ss = 0.0f;
  for (uint e = 0; e < PER; ++e) {
    a[e] = float(src[lane * PER + e]);
    ss += a[e] * a[e];
  }
  const float r = rsqrt(simd_sum(ss) / float(HD) + p.eps);
  if (!rope) {
    for (uint e = 0; e < PER; ++e) outv[e] = float(half(a[e] * r));
    return;
  }
  for (uint e = 0; e < PER; ++e) {
    const uint d = lane * PER + e, j = d % NF;
    const float y = lk_g4_rh(a[e] * r * float(gam[d]), p.zero);
    const float yp = simd_shuffle_xor(y, 16);
    const float angle = float(row) * inv[j];
    const float k = rint(angle * 0.15915494309189535f);
    float rr = fma(-k, p.two_pi_hi, angle);
    rr = fma(-k, p.two_pi_lo, rr);
    const float cs = cos(rr), sn = sin(rr);
    outv[e] = d < NF ? float(half(y * cs - yp * sn)) : float(half(y * cs + yp * sn));
  }
}
// GS (2026-12-14, research: MLX sdpa_vector_2pass_1_gqa loads each K / V row once for several heads): each simdgroup
// computes GS heads of the group from the same K / V registers (one vector simd_sum per key for all GS heads).
// QKV (2026-12-16, decode profile: lk_g4_qkv_norm_rope_kv = 60 dependent dispatches per token): one row; q = the raw
// qkv row; each simdgroup norms + ropes its own q heads, the threadgroup whose split holds the new key writes the
// new K / V cache row first (lk_g4_qkv_norm_rope_kv's work; device barrier before its key loop).
template <uint HD, uint G, uint KS, uint UN, uint GS = 1, bool QKV = false>
[[kernel]] void lk_g4_attn_decode(const device half* q [[buffer(0)]], device half* kc [[buffer(1)]],
                                  device half* vc [[buffer(2)]], const device long* pos [[buffer(3)]],
                                  device float* part [[buffer(4)]], constant LkG4DecParams& p [[buffer(5)]],
                                  device half* outd [[buffer(6)]], const device half* qg [[buffer(7)]],
                                  const device half* kg [[buffer(8)]], const device float* inv [[buffer(9)]],
                                  uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint PER = HD / 32, PS = HD + 4, NG = G / GS;
  using VG = metal::conditional_t<GS == 1, float, metal::conditional_t<GS == 2, float2, metal::conditional_t<GS == 3, float3, float4>>>;
  static_assert(GS >= 1 && GS <= 4 && G % GS == 0, "GS 1..4 dividing G");
  threadgroup float tm[KS][G], tl[KS][G];
  threadgroup float tacc[KS > 1 ? KS : 1][KS > 1 ? G : 1][HD];
  const uint kv = tg.x, s = tg.y, row = tg.z, gg = sg % NG, ks = sg / NG;
  const long qp = pos[0] + long(p.r0 + row);
  const long lo = p.window ? max(0L, qp - long(p.window) + 1) : 0L;
  const uint n = uint(qp + 1 - lo), chunk = (n + p.splits - 1) / p.splits;
  const uint jb = min(n, s * chunk), je = min(n, jb + chunk);
  const uint dkv = p.kv_heads * HD, kvo = kv * HD + lane * PER;
  // cache row of key j: base + j (ring: minus cap once past the end; n <= cap) -- no per-key 64-bit modulo (emulated
  // on Apple GPUs; the select evaluated it on linear caches too)
  const uint base = p.ring ? uint(lo % long(p.cap)) : uint(lo);
  const float qs = p.scale * M_LOG2E_F;
  float qv[GS][PER], acc[GS][PER], m[GS], l[GS];
  if (QKV) {
    const uint dq = p.q_heads * HD;
    if (s == (n - 1) / chunk) {  // this split holds the new key: write its K / V cache row (uniform per threadgroup)
      if (sg < 2) {
        const bool isv = sg == 1;
        float y[PER];
        lk_g4_dec_norm_rope<HD>(q + dq + ((isv && p.has_v) ? dkv : 0) + kv * HD, kg, inv, qp, p, lane, !isv, y);
        const uint cr = p.ring ? uint(qp % long(p.cap)) : uint(qp);
        device half* dst = (isv ? vc : kc) + size_t(cr) * dkv + kvo;
        for (uint e = 0; e < PER; ++e) dst[e] = half(y[e]);
      }
      threadgroup_barrier(mem_flags::mem_device);
    }
    for (uint h = 0; h < GS; ++h) {
      float y[PER];
      lk_g4_dec_norm_rope<HD>(q + (kv * G + gg * GS + h) * HD, qg, inv, qp, p, lane, true, y);
      for (uint e = 0; e < PER; ++e) {
        qv[h][e] = y[e] * qs;
        acc[h][e] = 0.0f;
      }
      m[h] = -INFINITY;
      l[h] = 0.0f;
    }
  } else
  for (uint h = 0; h < GS; ++h) {
    const device half* qr = q + (size_t(row) * p.q_heads + kv * G + gg * GS + h) * HD + lane * PER;
    for (uint e = 0; e < PER; ++e) {
      qv[h][e] = float(qr[e]) * qs;
      acc[h][e] = 0.0f;
    }
    m[h] = -INFINITY;
    l[h] = 0.0f;
  }
  for (uint j0 = jb + ks; j0 < je; j0 += UN * KS) {
    half4 kr[UN][PER / 4], vr[UN][PER / 4];
    _Pragma("clang loop unroll(full)")
    for (uint u = 0; u < UN; ++u) {
      const uint j = min(j0 + u * KS, je - 1);  // past the end: a valid row, masked below
      uint cr = base + j;
      if (p.ring && cr >= p.cap) cr -= p.cap;
      const device half4* kp = reinterpret_cast<const device half4*>(kc + cr * dkv + kvo);
      const device half4* vp = reinterpret_cast<const device half4*>(vc + cr * dkv + kvo);
      _Pragma("clang loop unroll(full)")
      for (uint e = 0; e < PER / 4; ++e) kr[u][e] = kp[e], vr[u][e] = vp[e];
    }
    float sc[GS][UN];
    _Pragma("clang loop unroll(full)")
    for (uint u = 0; u < UN; ++u) {
      VG d = VG(0.0f);
      _Pragma("clang loop unroll(full)")
      for (uint e = 0; e < PER / 4; ++e) {
        const float4 k4 = float4(kr[u][e]);
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < GS; ++h) {
          const float x = dot(k4, float4(qv[h][4 * e], qv[h][4 * e + 1], qv[h][4 * e + 2], qv[h][4 * e + 3]));
          if constexpr (GS == 1) d += x; else d[h] += x;
        }
      }
      d = simd_sum(d);
      const bool ok = j0 + u * KS < je;
      _Pragma("clang loop unroll(full)")
      for (uint h = 0; h < GS; ++h) {
        float dh;
        if constexpr (GS == 1) dh = d; else dh = d[h];
        sc[h][u] = ok ? dh : -INFINITY;
      }
    }
    _Pragma("clang loop unroll(full)")
    for (uint h = 0; h < GS; ++h) {
      float mx = m[h];
      _Pragma("clang loop unroll(full)")
      for (uint u = 0; u < UN; ++u) mx = max(mx, sc[h][u]);
      const float corr = exp2(m[h] - mx);
      l[h] *= corr;
      for (uint e = 0; e < PER; ++e) acc[h][e] *= corr;
      _Pragma("clang loop unroll(full)")
      for (uint u = 0; u < UN; ++u) {
        const float w = exp2(sc[h][u] - mx);
        l[h] += w;
        _Pragma("clang loop unroll(full)")
        for (uint e = 0; e < PER / 4; ++e) {
          const float4 v4 = float4(vr[u][e]);
          acc[h][4 * e] = fma(w, v4.x, acc[h][4 * e]);
          acc[h][4 * e + 1] = fma(w, v4.y, acc[h][4 * e + 1]);
          acc[h][4 * e + 2] = fma(w, v4.z, acc[h][4 * e + 2]);
          acc[h][4 * e + 3] = fma(w, v4.w, acc[h][4 * e + 3]);
        }
      }
      m[h] = mx;
    }
  }
  if (KS == 1) {
    for (uint h = 0; h < GS; ++h) {
      if (p.direct) {
        device half* od = outd + (size_t(row) * p.q_heads + kv * G + gg * GS + h) * HD + lane * PER;
        const float inv = 1.0f / l[h];
        for (uint e = 0; e < PER; ++e) od[e] = half(acc[h][e] * inv);
        continue;
      }
      device float* pp = part + ((size_t(row) * p.q_heads + kv * G + gg * GS + h) * p.splits + s) * PS;
      if (lane == 0) {
        pp[0] = m[h];
        pp[1] = l[h];
      }
      for (uint e = 0; e < PER; ++e) pp[4 + lane * PER + e] = acc[h][e];
    }
    return;
  }
  for (uint h = 0; h < GS; ++h) {
    const uint g = gg * GS + h;
    if (lane == 0) {
      tm[ks][g] = m[h];
      tl[ks][g] = l[h];
    }
    for (uint e = 0; e < PER; ++e) tacc[ks][g][lane * PER + e] = acc[h][e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (ks != 0) return;
  for (uint h = 0; h < GS; ++h) {
    const uint g = gg * GS + h;
    device float* pp = part + ((size_t(row) * p.q_heads + kv * G + g) * p.splits + s) * PS;
    float M = -INFINITY;
    for (uint k = 0; k < KS; ++k) M = max(M, tm[k][g]);
    float L = 0.0f, o[PER];
    for (uint e = 0; e < PER; ++e) o[e] = 0.0f;
    if (M != -INFINITY)
      for (uint k = 0; k < KS; ++k) {
        if (tm[k][g] == -INFINITY) continue;
        const float w = exp2(tm[k][g] - M);
        L += w * tl[k][g];
        for (uint e = 0; e < PER; ++e) o[e] = fma(w, tacc[k][g][lane * PER + e], o[e]);
      }
    if (p.direct) {
      device half* od = outd + (size_t(row) * p.q_heads + kv * G + g) * HD + lane * PER;
      const float inv = 1.0f / L;
      for (uint e = 0; e < PER; ++e) od[e] = half(o[e] * inv);
      continue;
    }
    if (lane == 0) {
      pp[0] = M;
      pp[1] = L;
    }
    for (uint e = 0; e < PER; ++e) pp[4 + lane * PER + e] = o[e];
  }
}
#define LK_G4_DEC(HD, G, KS, UN)                                                                                     \
  template [[host_name("lk_g4_attn_decode_hd" #HD "_g" #G "_ks" #KS "_u" #UN)]] [[kernel]]                          \
  decltype(lk_g4_attn_decode<HD, G, KS, UN>) lk_g4_attn_decode<HD, G, KS, UN>;                                       \
  template [[host_name("lk_g4_attn_decode_hd" #HD "_g" #G "_ks" #KS "_u" #UN "_qkv")]] [[kernel]]                   \
  decltype(lk_g4_attn_decode<HD, G, KS, UN, 1, true>) lk_g4_attn_decode<HD, G, KS, UN, 1, true>;
#define LK_G4_DEC_GS(HD, G, KS, UN, GS)                                                                              \
  template [[host_name("lk_g4_attn_decode_hd" #HD "_g" #G "_ks" #KS "_u" #UN "_gs" #GS)]] [[kernel]]                \
  decltype(lk_g4_attn_decode<HD, G, KS, UN, GS>) lk_g4_attn_decode<HD, G, KS, UN, GS>;                               \
  template [[host_name("lk_g4_attn_decode_hd" #HD "_g" #G "_ks" #KS "_u" #UN "_gs" #GS "_qkv")]] [[kernel]]         \
  decltype(lk_g4_attn_decode<HD, G, KS, UN, GS, true>) lk_g4_attn_decode<HD, G, KS, UN, GS, true>;
LK_G4_DEC(256, 2, 1, 4) LK_G4_DEC(256, 2, 2, 4) LK_G4_DEC(256, 2, 4, 4) LK_G4_DEC(256, 2, 2, 8) LK_G4_DEC(256, 2, 4, 8)
LK_G4_DEC(512, 8, 1, 4) LK_G4_DEC(512, 8, 1, 2) LK_G4_DEC(512, 8, 1, 8)
LK_G4_DEC_GS(256, 2, 1, 4, 2) LK_G4_DEC_GS(256, 2, 2, 4, 2) LK_G4_DEC_GS(256, 2, 4, 4, 2)
// Qwen3.8 27B (hd 256, G 6: 24 q heads over 4 kv heads)
LK_G4_DEC_GS(256, 6, 1, 4, 1) LK_G4_DEC_GS(256, 6, 1, 4, 2) LK_G4_DEC_GS(256, 6, 1, 4, 3) LK_G4_DEC_GS(256, 6, 2, 4, 2)
LK_G4_DEC_GS(256, 6, 2, 4, 3) LK_G4_DEC_GS(256, 6, 2, 4, 1) LK_G4_DEC_GS(256, 6, 4, 4, 3)
LK_G4_DEC_GS(512, 8, 1, 4, 2) LK_G4_DEC_GS(512, 8, 1, 2, 2) LK_G4_DEC_GS(512, 8, 1, 8, 2) LK_G4_DEC_GS(512, 8, 1, 2, 4)


// ---- Flash prefill attention (2026-12-14, G4.9-10; research: docs/impl-notes/gemma4-31b-port-plan.md "Prefill
// attention"). llama.cpp's flash_attn_ext and MLX's steel attention serve one q head per threadgroup (K / V tiles
// reloaded per GQA head); MLX has no fused D512 on M1-M4. Ours:
//  * one threadgroup = one kv head x R query rows x all G heads of the group: QR = G * R = 32 matrix rows (sliding
//    G 2 x 16 rows, global G 8 x 4 rows), each K / V tile serves all of them;
//  * D split in DS = HD / 128 slices: simdgroup (rf, ds) owns 8 matrix rows x 128 dims of Q (half, registers) and O
//    (float, registers); its partial S over 128 dims goes through threadgroup memory and the DS partials are summed
//    (every slice's simdgroup then holds the full S of its 8 rows);
//  * K and V tiles of BK keys share one padded buffer; only the window's keys are visited (sliding: <= R + 1023);
//    the mask only on blocks crossing the diagonal or the window's lower edge; out-of-range tile rows zero-filled;
//  * ring caches (cap a multiple of BK, blocks aligned to BK): sequence row j at cache row j % cap.
// Layout as lk_g4_attn_decode: q, out [t, q_heads * HD]; kc, vc [cap, kv_heads * HD]; query row i at position pos + i.
struct LkG4PfParams {
  uint t, q_heads, kv_heads, cap, window, ring;
  float scale;
  uint splits;  // SPL: key splits (grid z); partials as lk_g4_attn_decode's, merged by lk_g4_attn_combine
};
// ML (2026-12-18): K / V fragments read by hand from one per-lane tile pointer with compile-time offsets (lane
// (fr, fc) holds elements (fr, fc), (fr, fc + 1) of an 8 x 8 fragment) instead of simdgroup_load, whose per-load
// address math was ~40 % of the kernel's instructions (prof-lokinfer lines). KP (with ML): the K tile pair-interleaved
// (half2 = keys 2 p, 2 p + 1 at one dim, pair rows of HD + 8 words: conflict-free) so a K^T fragment is one 32-bit load
// SPL (2026-12-19, G26X.5 sliding 51@1180: 32 threadgroups on 38 cores): the key blocks split over grid z (FlashDecoding
// split-KV applied to few-row prefill); each split writes (m, l, unnormalized O) to part, lk_g4_attn_combine merges
template <uint HD, uint G, uint BK, bool ML = false, bool KP = false, bool SPL = false>
[[kernel, max_total_threads_per_threadgroup(32 * (32 / 8) * (HD / 128))]] void lk_g4_attn_pf(
    const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]], const device half* vc [[buffer(2)]],
    const device long* posp [[buffer(3)]], device half* out [[buffer(4)]], constant LkG4PfParams& p [[buffer(5)]],
    device float* part [[buffer(6)]], ushort tidx [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr short R = 32 / G, DS = HD / 128, NSG = 4 * DS, NT = 32 * NSG, LD = HD + 8, FD = 16, FK = BK / 8;
  constexpr short NS = BK * HD / 8 / NT;  // 16-byte tile slots per thread
  static_assert(BK * HD / 8 % NT == 0, "whole tile slots per thread");
  threadgroup half tile[BK * LD];
  threadgroup float sx[NSG * 8 * BK];
  const short rf = sg / DS, ds = sg % DS;
  const ushort lane = tidx % 32, qid = lane / 4;
  const short fr = (qid & 4) + (lane / 2) % 4, fc = (qid & 2) * 2 + (lane % 2) * 2;
  // G | 32: matrix row mr = head (mr / R) x query row (mr % R). Otherwise (Qwen3.8 G 6, 2026-12-17; the packed-GQA
  // row map of FlashAttention 3's PackGQA): the threadgroup's 32 matrix rows are the (query row, head) pairs
  // 32 tg.x .. 32 tg.x + 31 of the row-major T x G list, every lane used (5.33 query rows per threadgroup)
  constexpr bool PK = 32 % G != 0;
  const int pos = int(posp[0]), row0 = PK ? int(tg.x) * 32 / int(G) : int(tg.x) * R, kv = int(tg.y);
  const int mr = rf * 8 + fr;  // this lane's matrix row: head kv * G + gq, query row row0 + ri
  const int gq = PK ? (int(tg.x) * 32 + mr) % int(G) : mr / R;
  const int ri = PK ? (int(tg.x) * 32 + mr) / int(G) - row0 : mr % R;
  const int qrow = min(row0 + ri, int(p.t) - 1), myPos = pos + row0 + ri;
  const int qstride = int(p.q_heads) * HD, kvstride = int(p.kv_heads) * HD;
  const int dim0 = ds * 128;
  // ML / KP tile bases: each per-lane index computed as ONE ushort, so the compiler folds every fragment's constant
  // offset into the load's immediate (2026-12-18: a base summing two runtime terms, lane + simdgroup, got one iadd per
  // load instead: 290 iadd per 128 MMA in the bk 32 loop)
  const ushort kti = ushort(fc * LD + dim0 + fr), vti = ushort(fr * LD + dim0 + fc);
  const ushort kpi = ushort((fc / 2) * (HD + 8) + dim0 + fr);
  const threadgroup half* ktp = tile + kti;  // ML: this lane's K^T fragment element (fr, fc)
  const threadgroup half* vtp = tile + vti;  // ML: this lane's V fragment elements (fr, fc .. fc + 1)
  const threadgroup half2* kpp = (const threadgroup half2*)tile + kpi;  // KP: K^T pair
  simdgroup_half8x8 Q[FD];
  {
    const device half* qr = q + size_t(qrow) * qstride + (kv * G + gq) * HD + dim0 + fc;
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      const half2 v = *(const device half2*)(qr + 8 * d);
      thread auto& e = Q[d].thread_elements();
      e[0] = v.x;
      e[1] = v.y;
    }
  }
  simdgroup_float8x8 O[FD];
  _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) O[d] = make_filled_simdgroup_matrix<float, 8>(0.f);
  float mrow = -INFINITY, lrow = 0.f;
  const float sl2 = p.scale * M_LOG2E_F;
  const int rowsHere = PK ? min((int(tg.x) * 32 + 31) / int(G), int(p.t) - 1) - row0 + 1 : min(int(R), int(p.t) - row0);
  const int firstPos = pos + row0, lastPos = pos + row0 + rowsHere - 1;
  const int lo = p.window ? max(0, firstPos - int(p.window) + 1) : 0;
  const int kAll = lo / BK * BK;
  // SPL: this split's key blocks [b0, b1) of the nb blocks from kAll
  const int nb = (lastPos - kAll) / int(BK) + 1;
  const int kBeg = SPL ? kAll + int(tg.z) * nb / int(p.splits) * int(BK) : kAll;
  const int kStop = SPL ? min(lastPos, kAll + (int(tg.z) + 1) * nb / int(p.splits) * int(BK) - 1) : lastPos;
  // a block needs no mask when every key is <= every row's position and > every row's lower bound
  const int fullLo = p.window ? lastPos - int(p.window) + 1 : 0;  // keys >= this are above every row's lower bound

  // ML: the ring row of the block advanced incrementally (the per-block modulo was ~20 instructions, ring or not)
  int cbr = p.ring ? int(uint(kBeg) % p.cap) : kBeg;
  for (int k0 = kBeg; k0 <= kStop; k0 += BK) {
    // the block's first cache row (ring: cap % BK == 0 and k0 % BK == 0, so a block never wraps); one 32-bit modulo
    // per block instead of one per tile slot
    const int cb = ML ? cbr : p.ring ? int(uint(k0) % p.cap) : k0;
    if (ML) {
      cbr += int(BK);
      if (p.ring && cbr >= int(p.cap)) cbr -= int(p.cap);
    }
    // K tile
    _Pragma("clang loop unroll(full)") for (short i = 0; i < NS; i++) {
      const short slot = tidx + i * NT, r = slot / (HD / 8), c = (slot % (HD / 8)) * 8;
      const int j = k0 + r;
      uint4 v = uint4(0);
      if (KP) break;
      if (j >= lo && j <= lastPos) {  // outside the threadgroup's keys: zeros (a ring row there may be any row)
        const uint cr = uint(cb + r);
        v = *(const device uint4*)(kc + cr * kvstride + kv * HD + c);
      }
      *(threadgroup uint4*)(tile + r * LD + c) = v;
    }
    if (KP) {
      static_assert(!KP || (BK / 2) * (HD / 8) % NT == 0, "KP: whole key-pair slots per thread");
      _Pragma("clang loop unroll(full)") for (short i = 0; i < (BK / 2) * (HD / 8) / NT; i++) {
        const short slot = tidx + i * NT, pr = slot / (HD / 8), c = (slot % (HD / 8)) * 8;
        const int j = k0 + 2 * pr;
        uint4 a = uint4(0), b = uint4(0);
        if (j >= lo && j <= lastPos) a = *(const device uint4*)(kc + uint(cb + 2 * pr) * kvstride + kv * HD + c);
        if (j + 1 >= lo && j + 1 <= lastPos) b = *(const device uint4*)(kc + uint(cb + 2 * pr + 1) * kvstride + kv * HD + c);
        threadgroup uint4* dp = (threadgroup uint4*)((threadgroup uint*)tile + pr * (HD + 8) + c);
        dp[0] = uint4((a.x & 0xffffu) | (b.x << 16), (a.x >> 16) | (b.x & 0xffff0000u), (a.y & 0xffffu) | (b.y << 16),
                      (a.y >> 16) | (b.y & 0xffff0000u));
        dp[1] = uint4((a.z & 0xffffu) | (b.z << 16), (a.z >> 16) | (b.z & 0xffff0000u), (a.w & 0xffffu) | (b.w << 16),
                      (a.w >> 16) | (b.w & 0xffff0000u));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 S[FK], SB[ML ? FK : 1];
    _Pragma("clang loop unroll(full)") for (short jj = 0; jj < FK; jj++) S[jj] = make_filled_simdgroup_matrix<float, 8>(0.f);
    if (ML) _Pragma("clang loop unroll(full)") for (short jj = 0; jj < FK; jj++) SB[jj] = make_filled_simdgroup_matrix<float, 8>(0.f);
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      _Pragma("clang loop unroll(full)") for (short jj = 0; jj < FK; jj++) {
        simdgroup_half8x8 kf;  // (dim, key): K^T block
        if (KP) {  // K^T (fr, fc .. fc + 1) = the pair (keys jj 8 + fc, + 1) at dim d 8 + fr
          const half2 kv2 = kpp[(jj * 4) * (HD + 8) + d * 8];
          thread auto& e = kf.thread_elements();
          e[0] = kv2.x;
          e[1] = kv2.y;
        } else if (ML) {  // K^T (fr, fc) = K[key jj 8 + fc][dim d 8 + fr]
          thread auto& e = kf.thread_elements();
          e[0] = ktp[(jj * 8) * LD + d * 8];
          e[1] = ktp[(jj * 8 + 1) * LD + d * 8];
        } else {
          simdgroup_load(kf, tile + (jj * 8) * LD + dim0 + d * 8, LD, ulong2(0, 0), true);
        }
        if (ML && (d & 1)) simdgroup_multiply_accumulate(SB[jj], Q[d], kf, SB[jj]);
        else simdgroup_multiply_accumulate(S[jj], Q[d], kf, S[jj]);
      }
    }
    if (ML) {  // the even / odd dim chains (2 x FK independent MMA chains instead of FK chains of FD)
      _Pragma("clang loop unroll(full)") for (short jj = 0; jj < FK; jj++) {
        thread auto& a = S[jj].thread_elements();
        const thread auto& b = SB[jj].thread_elements();
        a[0] += b[0];
        a[1] += b[1];
      }
    }
    // partial S -> threadgroup memory; every slice of the row group sums the DS partials
    threadgroup float* sme = sx + sg * 8 * BK;
    _Pragma("clang loop unroll(full)") for (short jj = 0; jj < FK; jj++) simdgroup_store(S[jj], sme + jj * 8, BK);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // partials visible; every K read done
    // V tile into the same buffer (overlaps the softmax)
    _Pragma("clang loop unroll(full)") for (short i = 0; i < NS; i++) {
      const short slot = tidx + i * NT, r = slot / (HD / 8), c = (slot % (HD / 8)) * 8;
      const int j = k0 + r;
      uint4 v = uint4(0);
      if (j >= lo && j <= lastPos) {  // outside the threadgroup's keys: zeros (a ring row there may be any row)
        const uint cr = uint(cb + r);
        v = *(const device uint4*)(vc + cr * kvstride + kv * HD + c);
      }
      *(threadgroup uint4*)(tile + r * LD + c) = v;
    }
    const bool masked = k0 + int(BK) - 1 > firstPos || (p.window && k0 < fullLo);
    float bmax = -INFINITY;
    _Pragma("clang loop unroll(full)") for (short jj = 0; jj < FK; jj++) {
      float s0 = 0.f, s1 = 0.f;
      _Pragma("clang loop unroll(full)") for (short u = 0; u < DS; u++) {
        const float2 v = *(const threadgroup float2*)(sx + (rf * DS + u) * 8 * BK + fr * BK + jj * 8 + fc);
        s0 += v.x;
        s1 += v.y;
      }
      s0 *= sl2;
      s1 *= sl2;
      if (masked) {
        const int key = k0 + jj * 8 + fc;
        const int klo = p.window ? myPos - int(p.window) + 1 : 0;
        if (key > myPos || key < klo) s0 = -INFINITY;
        if (key + 1 > myPos || key + 1 < klo) s1 = -INFINITY;
      }
      thread auto& e = S[jj].thread_elements();
      e[0] = s0;
      e[1] = s1;
      bmax = max(bmax, max(s0, s1));
    }
    bmax = max(bmax, simd_shuffle_xor(bmax, 1));
    bmax = max(bmax, simd_shuffle_xor(bmax, 8));
    const float mnew = max(mrow, bmax);
    const float alpha = mnew == -INFINITY ? 1.f : fast::exp2(mrow - mnew);
    float bsum = 0.f;
    _Pragma("clang loop unroll(full)") for (short jj = 0; jj < FK; jj++) {
      thread auto& e = S[jj].thread_elements();
      const float p0 = mnew == -INFINITY ? 0.f : fast::exp2(float(e[0]) - mnew);
      const float p1 = mnew == -INFINITY ? 0.f : fast::exp2(float(e[1]) - mnew);
      e[0] = p0;
      e[1] = p1;
      bsum += p0 + p1;
    }
    bsum += simd_shuffle_xor(bsum, 1);
    bsum += simd_shuffle_xor(bsum, 8);
    lrow = lrow * alpha + bsum;
    mrow = mnew;
    // ML variants: no rescale when no row max of the simdgroup moved (alpha exactly 1 on every lane: same values)
    if (!ML || !simd_all(alpha == 1.f)) {
      _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
        thread auto& e = O[d].thread_elements();
        e[0] *= alpha;
        e[1] *= alpha;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // V tile ready; every partial-S read done
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      _Pragma("clang loop unroll(full)") for (short jj = 0; jj < FK; jj++) {
        simdgroup_half8x8 vh;
        if (ML) {
          const half2 hv = *(const threadgroup half2*)(vtp + (jj * 8) * LD + d * 8);
          thread auto& eh0 = vh.thread_elements();
          eh0[0] = hv.x;
          eh0[1] = hv.y;
        } else {
          simdgroup_load(vh, tile + (jj * 8) * LD + dim0 + d * 8, LD);
        }
        simdgroup_float8x8 vf;
        thread auto& e = vf.thread_elements();
        const thread auto& eh = vh.thread_elements();
        e[0] = float(eh[0]);
        e[1] = float(eh[1]);
        simdgroup_multiply_accumulate(O[d], S[jj], vf, O[d]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // V reads done before the next K tile
  }
  if (ri >= rowsHere) return;
  if (SPL) {
    constexpr uint PS = HD + 4;
    device float* pp = part + ((size_t(row0 + ri) * p.q_heads + kv * G + gq) * p.splits + tg.z) * PS;
    if (ds == 0 && fc == 0) {
      pp[0] = mrow;  // empty split: -inf (skipped by the combine)
      pp[1] = lrow;
    }
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      const thread auto& e = O[d].thread_elements();
      *(device float2*)(pp + 4 + dim0 + 8 * d + fc) = float2(e[0], e[1]);
    }
    return;
  }
  const float inv = 1.f / lrow;
  device half* orow = out + size_t(row0 + ri) * qstride + (kv * G + gq) * HD + dim0 + fc;
  _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
    const thread auto& e = O[d].thread_elements();
    *(device half2*)(orow + 8 * d) = half2(e[0] * inv, e[1] * inv);
  }
}
#define LK_G4_PF(HD, G, BK)                                                                                          \
  template [[host_name("lk_g4_attn_pf_hd" #HD "_g" #G "_bk" #BK)]] [[kernel]] decltype(lk_g4_attn_pf<HD, G, BK>)       \
      lk_g4_attn_pf<HD, G, BK>;
LK_G4_PF(256, 2, 32) LK_G4_PF(256, 2, 16) LK_G4_PF(512, 8, 16) LK_G4_PF(512, 8, 8)
LK_G4_PF(256, 6, 16) LK_G4_PF(256, 6, 32)
template [[host_name("lk_g4_attn_pf_hd256_g2_bk16_ml")]] [[kernel]] decltype(lk_g4_attn_pf<256, 2, 16, true>)
    lk_g4_attn_pf<256, 2, 16, true>;
template [[host_name("lk_g4_attn_pf_hd256_g2_bk16_kp")]] [[kernel]] decltype(lk_g4_attn_pf<256, 2, 16, true, true>)
    lk_g4_attn_pf<256, 2, 16, true, true>;
template [[host_name("lk_g4_attn_pf_hd256_g2_bk16_kp_spl")]] [[kernel]]
    decltype(lk_g4_attn_pf<256, 2, 16, true, true, true>) lk_g4_attn_pf<256, 2, 16, true, true, true>;
template [[host_name("lk_g4_attn_pf_hd256_g2_bk32_ml")]] [[kernel]] decltype(lk_g4_attn_pf<256, 2, 32, true>)
    lk_g4_attn_pf<256, 2, 32, true>;
template [[host_name("lk_g4_attn_pf_hd256_g2_bk32_kp")]] [[kernel]] decltype(lk_g4_attn_pf<256, 2, 32, true, true>)
    lk_g4_attn_pf<256, 2, 32, true, true>;
template [[host_name("lk_g4_attn_pf_hd256_g6_bk16_ml")]] [[kernel]] decltype(lk_g4_attn_pf<256, 6, 16, true>)
    lk_g4_attn_pf<256, 6, 16, true>;
template [[host_name("lk_g4_attn_pf_hd256_g6_bk16_kp")]] [[kernel]] decltype(lk_g4_attn_pf<256, 6, 16, true, true>)
    lk_g4_attn_pf<256, 6, 16, true, true>;
template [[host_name("lk_g4_attn_pf_hd256_g6_bk32_kp")]] [[kernel]] decltype(lk_g4_attn_pf<256, 6, 32, true, true>)
    lk_g4_attn_pf<256, 6, 32, true, true>;


// ---- MMA decode attention for the global layers (2026-12-17; research: CUTLASS's GQA decode example / MpFA pack a
// GQA group into the MMA M dimension; llama.cpp / MLX decode with vector kernels, one head per simdgroup): one query
// row, the G = 8 heads of a kv head = one 8 x 8 simdgroup matrix. Grid (kv_heads, splits, rows); DS = HD / 128
// simdgroups, simdgroup ds owns 128 dims of Q (half) and O (float). Per 8-key tile: S^T = K Q^T from row-major K
// blocks loaded straight from the cache (a simdgroup reads only its own dims: no staging), the DS partials summed
// through a double-buffered threadgroup buffer (stored transposed = S; one barrier per tile), online softmax on the
// matrix rows (exp2 domain), O += P V (V blocks straight from the cache). Key splits aligned to 8; partials in
// lk_g4_attn_decode's layout (lk_g4_attn_combine) or direct output at one split. Linear caches; the last tile backs up
// to je - 8 (keys already seen masked) so every row read is a written key (n >= 8: host).
// Rejected on the way (L1 g4agq, diary 2026-12-17): K / V tiles staged in threadgroup memory (bk 8 / 16), the
// transposed K^T load, 16 / 32-key tiles (spills), 2 / 4 S chains, V loaded before the S barrier.
template <uint HD, bool QKV = false>
[[kernel, max_total_threads_per_threadgroup(32 * (HD / 128))]] void lk_g4_attn_dec_mma(
    const device half* q [[buffer(0)]], device half* kc [[buffer(1)]], device half* vc [[buffer(2)]],
    const device long* pos [[buffer(3)]], device float* part [[buffer(4)]], constant LkG4DecParams& p [[buffer(5)]],
    device half* outd [[buffer(6)]], const device half* qg [[buffer(7)]], const device half* kg [[buffer(8)]],
    const device float* inv [[buffer(9)]], uint3 tg [[threadgroup_position_in_grid]],
    ushort tidx [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BK = 8, G = 8, DS = HD / 128, LD = HD + 8, FD = 16, FK = BK / 8, PER = HD / 32, PS = HD + 4;
  threadgroup float sx[2][DS * 8 * BK];
  threadgroup half qs[QKV ? G * LD : 1];
  const ushort lane = tidx % 32, qid = lane / 4;
  const ushort fr = (qid & 4) + (lane / 2) % 4, fc = (qid & 2) * 2 + (lane % 2) * 2;
  const uint kv = tg.x, s = tg.y, row = tg.z, dim0 = sg * 128;
  const long qp = pos[0] + long(p.r0 + row);
  const uint n = uint(qp + 1);
  const uint chunk = ((n + p.splits - 1) / p.splits + BK - 1) / BK * BK;
  const uint jb = min(n, s * chunk), je = min(n, jb + chunk);
  const uint dkv = p.kv_heads * HD;
  simdgroup_half8x8 Q[FD];
  if (QKV) {
    const uint dq = p.q_heads * HD;
    if (jb < je && s == (n - 1) / chunk) {  // this split holds the new key: write its K / V cache row first
      if (sg < 2) {
        const bool isv = sg == 1;
        float y[PER];
        lk_g4_dec_norm_rope<HD>(q + dq + ((isv && p.has_v) ? dkv : 0) + kv * HD, kg, inv, qp, p, lane, !isv, y);
        device half* dst = (isv ? vc : kc) + size_t(qp) * dkv + kv * HD + lane * PER;
        for (uint e = 0; e < PER; ++e) dst[e] = half(y[e]);
      }
      threadgroup_barrier(mem_flags::mem_device);
    }
    for (uint h = sg; h < G; h += DS) {
      float y[PER];
      lk_g4_dec_norm_rope<HD>(q + (kv * G + h) * HD, qg, inv, qp, p, lane, true, y);
      for (uint e = 0; e < PER; ++e) qs[h * LD + lane * PER + e] = half(y[e]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)") for (uint d = 0; d < FD; d++) {
      thread auto& e = Q[d].thread_elements();  // Q^T block: (dim fr, heads fc / fc + 1)
      e[0] = qs[fc * LD + dim0 + 8 * d + fr];
      e[1] = qs[(fc + 1) * LD + dim0 + 8 * d + fr];
    }
  } else {
    const device half* qb = q + (size_t(row) * p.q_heads + kv * G) * HD + dim0;
    _Pragma("clang loop unroll(full)") for (uint d = 0; d < FD; d++) {
      thread auto& e = Q[d].thread_elements();
      e[0] = qb[fc * HD + 8 * d + fr];
      e[1] = qb[(fc + 1) * HD + 8 * d + fr];
    }
  }
  simdgroup_float8x8 O[FD];
  _Pragma("clang loop unroll(full)") for (uint d = 0; d < FD; d++) O[d] = make_filled_simdgroup_matrix<float, 8>(0.f);
  float mrow = -INFINITY, lrow = 0.f;
  const float sl2 = p.scale * M_LOG2E_F;
  uint buf = 0;
  for (uint k0 = jb; k0 < je; k0 += BK) {
    const uint kb = k0 + BK <= je ? k0 : je - BK;  // tail: back up (keys < k0 masked)
    const device half* kp = kc + size_t(kb) * dkv + kv * HD + dim0;
    const device half* vp = vc + size_t(kb) * dkv + kv * HD + dim0;
    simdgroup_float8x8 S[FK];
    _Pragma("clang loop unroll(full)") for (uint jj = 0; jj < FK; jj++) S[jj] = make_filled_simdgroup_matrix<float, 8>(0.f);
    _Pragma("clang loop unroll(full)") for (uint d = 0; d < FD; d++) {
      _Pragma("clang loop unroll(full)") for (uint jj = 0; jj < FK; jj++) {
        simdgroup_half8x8 kf;  // (key, dim) block: S^T += K Q^T
        simdgroup_load(kf, kp + size_t(jj * 8) * dkv + d * 8, dkv);
        simdgroup_multiply_accumulate(S[jj], kf, Q[d], S[jj]);
      }
    }
    threadgroup float* sb = sx[buf];
    _Pragma("clang loop unroll(full)") for (uint jj = 0; jj < FK; jj++)
      simdgroup_store(S[jj], sb + sg * 8 * BK + jj * 8, BK, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // partials visible (the other buffer's reads finished a step ago)
    float bmax = -INFINITY;
    _Pragma("clang loop unroll(full)") for (uint jj = 0; jj < FK; jj++) {
      float s0 = 0.f, s1 = 0.f;
      _Pragma("clang loop unroll(full)") for (uint u = 0; u < DS; u++) {
        const float2 v = *(const threadgroup float2*)(sb + u * 8 * BK + fr * BK + jj * 8 + fc);
        s0 += v.x;
        s1 += v.y;
      }
      const uint key = kb + jj * 8 + fc;
      s0 = key >= k0 ? s0 * sl2 : -INFINITY;
      s1 = key + 1 >= k0 ? s1 * sl2 : -INFINITY;
      thread auto& e = S[jj].thread_elements();
      e[0] = s0;
      e[1] = s1;
      bmax = max(bmax, max(s0, s1));
    }
    buf ^= 1;
    bmax = max(bmax, simd_shuffle_xor(bmax, 1));
    bmax = max(bmax, simd_shuffle_xor(bmax, 8));
    const float mnew = max(mrow, bmax);  // the tile's last key is valid: finite
    const float alpha = fast::exp2(mrow - mnew);
    float bsum = 0.f;
    _Pragma("clang loop unroll(full)") for (uint jj = 0; jj < FK; jj++) {
      thread auto& e = S[jj].thread_elements();
      const float p0 = fast::exp2(float(e[0]) - mnew), p1 = fast::exp2(float(e[1]) - mnew);
      e[0] = p0;
      e[1] = p1;
      bsum += p0 + p1;
    }
    bsum += simd_shuffle_xor(bsum, 1);
    bsum += simd_shuffle_xor(bsum, 8);
    lrow = lrow * alpha + bsum;
    mrow = mnew;
    _Pragma("clang loop unroll(full)") for (uint d = 0; d < FD; d++) {
      thread auto& eo = O[d].thread_elements();
      eo[0] *= alpha;
      eo[1] *= alpha;
      _Pragma("clang loop unroll(full)") for (uint jj = 0; jj < FK; jj++) {
        simdgroup_half8x8 vh;
        simdgroup_load(vh, vp + size_t(jj * 8) * dkv + d * 8, dkv);
        simdgroup_float8x8 vf;
        thread auto& e = vf.thread_elements();
        const thread auto& eh = vh.thread_elements();
        e[0] = float(eh[0]);
        e[1] = float(eh[1]);
        simdgroup_multiply_accumulate(O[d], S[jj], vf, O[d]);
      }
    }
  }
  const uint hq = kv * G + fr;
  if (p.direct) {
    const float il = 1.f / lrow;
    device half* od = outd + (size_t(row) * p.q_heads + hq) * HD + dim0 + fc;
    _Pragma("clang loop unroll(full)") for (uint d = 0; d < FD; d++) {
      const thread auto& e = O[d].thread_elements();
      *(device half2*)(od + 8 * d) = half2(e[0] * il, e[1] * il);
    }
    return;
  }
  device float* pp = part + ((size_t(row) * p.q_heads + hq) * p.splits + s) * PS;
  if (sg == 0 && fc == 0) {
    pp[0] = mrow;  // empty split: -inf (skipped by the combine)
    pp[1] = lrow;
  }
  _Pragma("clang loop unroll(full)") for (uint d = 0; d < FD; d++) {
    const thread auto& e = O[d].thread_elements();
    *(device float2*)(pp + 4 + dim0 + 8 * d + fc) = float2(e[0], e[1]);
  }
}
template [[host_name("lk_g4_attn_dec_mma_hd512")]] [[kernel]] decltype(lk_g4_attn_dec_mma<512>) lk_g4_attn_dec_mma<512>;
template [[host_name("lk_g4_attn_dec_mma_hd512_qkv")]] [[kernel]] decltype(lk_g4_attn_dec_mma<512, true>)
    lk_g4_attn_dec_mma<512, true>;


// The splits of lk_g4_attn_decode merged: grid (q_heads, rows), 32 threads; lane holds HD / 32 dims.
template <uint HD>
[[kernel]] void lk_g4_attn_combine(const device float* part [[buffer(0)]], device half* out [[buffer(1)]],
                                   constant LkG4DecParams& p [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint PER = HD / 32, PS = HD + 4;
  const uint h = tg.x, row = tg.y;
  const device float* ph = part + (size_t(row) * p.q_heads + h) * p.splits * PS;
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
  device half* orow = out + (size_t(row) * p.q_heads + h) * HD + lane * PER;
  for (uint e = 0; e < PER; ++e) orow[e] = half(o[e] / L);
}
template [[host_name("lk_g4_attn_combine_hd256")]] [[kernel]] decltype(lk_g4_attn_combine<256>) lk_g4_attn_combine<256>;
template [[host_name("lk_g4_attn_combine_hd512")]] [[kernel]] decltype(lk_g4_attn_combine<512>) lk_g4_attn_combine<512>;

// lk_g4_attn_combine with one thread per float4 of dims (g4.dec_comb_vec, G26X.8; the split-KV merge laid out as
// FlashInfer's merge-states: threads across the head dim, vector loads): grid (q_heads, rows), HD / 4 threads. Same
// per-dim order over the splits as the scalar kernel (bit-identical); 16 x 32 threads -> 16 x 128 at hd 512.
template <uint HD>
[[kernel]] void lk_g4_attn_combine_v(const device float* part [[buffer(0)]], device half* out [[buffer(1)]],
                                     constant LkG4DecParams& p [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint PS = HD + 4;
  const uint h = tg.x, row = tg.y;
  const device float* ph = part + (size_t(row) * p.q_heads + h) * p.splits * PS;
  float M = -INFINITY;
  for (uint s = 0; s < p.splits; ++s) M = max(M, ph[s * PS]);
  float L = 0.0f;
  float4 o = 0.0f;
  for (uint s = 0; s < p.splits; ++s) {
    const float ms = ph[s * PS];
    if (ms == -INFINITY) continue;
    const float w = exp2(ms - M);
    L += w * ph[s * PS + 1];
    o = fma(float4(w), reinterpret_cast<const device float4*>(ph + s * PS + 4)[tid], o);
  }
  reinterpret_cast<device half4*>(out + (size_t(row) * p.q_heads + h) * HD)[tid] = half4(o / L);
}
template [[host_name("lk_g4_attn_combine_v_hd256")]] [[kernel]] decltype(lk_g4_attn_combine_v<256>)
    lk_g4_attn_combine_v<256>;
template [[host_name("lk_g4_attn_combine_v_hd512")]] [[kernel]] decltype(lk_g4_attn_combine_v<512>)
    lk_g4_attn_combine_v<512>;


// ---- Blocked global prefill attention (2026-12-15, L1: the flash kernel lost to MLX on the hd 512 / G 8 layers at
// 128..1024 rows, 1.07..1.96; research: MLX on M1-M4 runs D512 prefill as GEMM + mask + softmax + GEMM with the G heads
// that share a kv head stacked into M). Own kernels on the lk_mma.h core, one kv head = one GEMM pair with M = T * G
// rows (scratch row m = query row m / G, head kv * G + m % G):
//  1. scores, stored as E = exp(S - row max of the 64-key tile) in float (half scores and half P staging were 1.5-4x
//     over the f16 reference bound in tests/kernels/test_gemma4_gpu.py: float internals) + per (row, tile) max / sum,
//     causal mask in the epilogue, tiles past every row's last key skipped:
//     lk_g4_gqk_hm (default, g4.pf_bq_hm): one query head x 64 positions per tile on the stock lkm::Gemm 64x64x32 loop;
//     lk_g4_gqk / _pf16: 64-row tiles of 8 positions x 8 heads (used when one kv head does not fit a scratch chunk).
//  2. P V: P = E * corr (the row's tile stats merged in the A loader, no P pass), K loop up to the row block's last
//     key, O stored into the [t, q_heads * HD] output: lk_g4_gpv (64 x 64 tiles) / lk_g4_gpv8 (64 x 128, 256 threads,
//     from g4.pf_bq_long_keys keys).
// Scratch (one process-lifetime buffer, gemma4_gpu.cpp): Sd [Mp][nkp] float, st [Mp][nt] float2 per slot; Mp = M
// rounded up to 64, nkp = nt * 64.
struct LkG4BqParams {
  uint t, q_heads, kv_heads, pos, nk, nt, mp;
  float scale;
  uint h;   // the kv head of this dispatch
  uint mb;  // its first row: rows mb .. mb + 64 * grid.y - 1 (scratch row r = row - mb; chunks keep Sd in the SLC)
  uint window;  // sliding window (keys q - window + 1 .. q; 0 = none): hd 256 layers (2026-12-17, g4.pf_blocked256)
};
constant constexpr short kBqBM = 64, kBqBN = 64;

// BK1 16 / no prefetch: lk_g4_gqk; BK1 32 + the next K slice's loads issued before the MMA: lk_g4_gqk_pf32
// (2026-12-15 counters at 1024 rows @ 1024: ALU limiter 82 %, buffer read 22 %, occupancy 22 %: load latency exposed)
template <short BK1, bool PF, short BM1 = 64>
kernel void lk_g4_gqk(const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                      device float* sd [[buffer(2)]], device float2* st [[buffer(3)]],
                      constant LkG4BqParams& p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                      ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
  constexpr short HD = 512, G = 8;
  const int h = int(p.h), m0 = int(p.mb) + int(tg.y) * BM1, j0 = int(tg.x) * kBqBN;
  const int tl = min(int(p.t) - 1, (m0 + BM1 - 1) / G);
  const int maxPos = int(p.pos) + tl;  // the block's last visible key
  if (j0 > maxPos) return;             // no row of the block sees this tile (nobody reads it)
  constexpr short LD1 = BK1 + 8, CPR = BK1 / 8;              // uint4 chunks per tile row
  constexpr short NA = BM1 * CPR / 128, NB = kBqBN * CPR / 128;  // uint4 loads per thread
  threadgroup half As[BM1 * LD1], Bs[kBqBN * LD1];
  const int qstride = int(p.q_heads) * HD, kvstride = int(p.kv_heads) * HD;
  const device half* asrc[NA];
  const device half* bsrc[NB];
  bool aok[NA], bok[NB];
  short aoff[NA], boff[NB];
  for (short e = 0; e < NA; ++e) {
    const short idx = tid + 128 * e, r = idx / CPR, c = (idx % CPR) * 8;
    const int am = m0 + r, at = am / G;
    aok[e] = at < int(p.t);
    asrc[e] = q + size_t(min(at, int(p.t) - 1)) * qstride + (h * G + am % G) * HD + c;
    aoff[e] = r * LD1 + c;
  }
  for (short e = 0; e < NB; ++e) {
    const short idx = tid + 128 * e, r = idx / CPR, c = (idx % CPR) * 8;
    const int bj = j0 + r;
    bok[e] = bj < int(p.nk) && bj <= maxPos;
    bsrc[e] = kc + size_t(min(bj, int(p.nk) - 1)) * kvstride + h * HD + c;
    boff[e] = r * LD1 + c;
  }
  lkm::BlockMMA<half, half, BM1, kBqBN, BK1, 4, 1, false, true, LD1, LD1, lkm::HalfFrag> mma(sg, lane);
  uint4 ra[NA], rb[NB];
  auto load = [&](int k) {
    for (short e = 0; e < NA; ++e) ra[e] = aok[e] ? *(const device uint4*)(asrc[e] + k) : uint4(0);
    for (short e = 0; e < NB; ++e) rb[e] = bok[e] ? *(const device uint4*)(bsrc[e] + k) : uint4(0);
  };
  if (PF) load(0);
  for (int k = 0; k < HD; k += BK1) {
    if (!PF) load(k);
    for (short e = 0; e < NA; ++e) *(threadgroup uint4*)(As + aoff[e]) = ra[e];
    for (short e = 0; e < NB; ++e) *(threadgroup uint4*)(Bs + boff[e]) = rb[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (PF && k + BK1 < HD) load(k + BK1);
    mma.mma(As, Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // epilogue: rows sm + i * 32 (TM BM1 / 32), columns sn + 8 j (+1) (TN 8; WN 1: the simdgroup holds whole tile rows)
  constexpr short TM = BM1 / 32, TN = 8;
  const short2 lcxy = lkm::lane_coord(lane);
  for (short i = 0; i < TM; ++i) {
    const int m = m0 + 8 * sg + lcxy.y + i * 32;  // sm = 8 * sg + c.y (WN 1)
    if (m >= int(p.mp)) continue;                   // BM1 128: the last block past t * G rows
    const int myPos = int(p.pos) + m / G;
    float v[TN][2];
    float mx = -INFINITY;
    for (short j = 0; j < TN; ++j) {
      const thread auto& f = mma.Ctile.frag_at(i, j);
      const int key = j0 + lcxy.x + 8 * j;
      v[j][0] = key > myPos ? -INFINITY : float(f.x) * p.scale;
      v[j][1] = key + 1 > myPos ? -INFINITY : float(f.y) * p.scale;
      mx = max(mx, max(v[j][0], v[j][1]));
    }
    mx = max(mx, simd_shuffle_xor(mx, 1));
    mx = max(mx, simd_shuffle_xor(mx, 8));
    float sum = 0.f;
    device float* srow = sd + size_t(m - int(p.mb)) * (size_t(p.nt) * kBqBN) + j0 + lcxy.x;
    for (short j = 0; j < TN; ++j) {
      const float e0 = mx == -INFINITY ? 0.f : fast::exp(v[j][0] - mx), e1 = mx == -INFINITY ? 0.f : fast::exp(v[j][1] - mx);
      sum += e0 + e1;
      *(device float2*)(srow + 8 * j) = float2(e0, e1);  // exp(S - tile max): lk_g4_gpv only scales it
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 8);
    if (lcxy.x == 0) st[size_t(m - int(p.mb)) * p.nt + j0 / kBqBN] = float2(mx, sum);
  }
}
template [[host_name("lk_g4_gqk")]] kernel decltype(lk_g4_gqk<16, false>) lk_g4_gqk<16, false>;
template [[host_name("lk_g4_gqk_pf16")]] kernel decltype(lk_g4_gqk<16, true>) lk_g4_gqk<16, true>;

// Head-major blocked scores (2026-12-15, g4.pf_bq_hm; L1 g4ag 1024@1024: lk_g4_gqk ran ~8.4 TF/s, lokinfer's f16
// GEMM path (lkm::Gemm 64x64x32 2x2, float fragments, unchecked loaders) ~9.5 TF/s on the same shapes): a 64-row tile
// is ONE query head over 64 positions, a plain strided matrix (lda = q row stride) -> the stock lkm::Gemm loop; the
// rows are STORED in the folded order (t * G + g) lk_g4_gpv* read (its head-major twin ran 13 % slower). Causal skipping is unchanged (a tile's
// rows still span 64 positions of keys). Epilogue: mask + scale, the row max / sum over the 2 simdgroups that share a
// row (threadgroup exchange), exp(S - tile max) stored as float with the per-tile (max, sum).
// grid (nt, Tp / 64, G), 128 threads
template <short HD, short G, typename ET = float>
kernel void lk_g4_gqk_hm(const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                         device ET* sd [[buffer(2)]], device float2* st [[buffer(3)]],
                         constant LkG4BqParams& p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr short BM = 64, BN = 64, BK = 32;
  using gk = lkm::Gemm<half, half, BM, BN, BK, 2, 2, false, true, float>;
  const int T = int(p.t), g = int(tg.z), t0 = int(tg.y) * BM, j0 = int(tg.x) * BN;
  const int maxPos = int(p.pos) + min(T - 1, t0 + BM - 1);
  if (j0 > maxPos) return;
  // window: tiles below every row's lowest key are skipped (never written; lk_g4_gpv starts past them)
  if (p.window && j0 + BN - 1 < int(p.pos) + t0 - int(p.window) + 1) return;
  threadgroup half As[gk::tgp_mem_size_a];
  threadgroup half Bs[gk::tgp_mem_size_b];
  const int qstride = int(p.q_heads) * HD, kvstride = int(p.kv_heads) * HD;
  const int h = int(p.h);
  thread typename gk::mma_t mma(sg, lane);
  thread typename gk::loader_a_t la(q + size_t(min(t0, T - 1)) * qstride + (h * G + g) * HD, qstride, As, sg, lane);
  thread typename gk::loader_b_t lb(kc + size_t(j0) * kvstride + h * HD, kvstride, Bs, sg, lane);
  const short vr = short(min(int(BM), T - t0)), vc = short(min(int(BN), int(p.nk) - j0));
  if (vr == BM && vc == BN)
    gk::template gemm_loop<true, true, true>(As, Bs, HD / BK, la, lb, mma, BM, BN, 0);
  else
    gk::template gemm_loop<false, false, true>(As, Bs, HD / BK, la, lb, mma, vr, vc, 0);
  // epilogue: lane rows mma.sm + 16 i (i < 4), columns mma.sn + 16 j (+1) (j < 4); the other half of each row's
  // columns is in simdgroup sg ^ 1
  constexpr short TM = 4, TN = 4;
  threadgroup float* red = (threadgroup float*)As;  // [64 rows][2 halves] max, then sum (the K loop is done with As)
  const short2 lc = lkm::lane_coord(lane);
  float v[TM][TN][2], mx[TM];
  for (short i = 0; i < TM; ++i) {
    const int t = t0 + mma.sm + 16 * i, myPos = int(p.pos) + t;
    float m = -INFINITY;
    for (short j = 0; j < TN; ++j) {
      const thread auto& f = mma.Ctile.frag_at(i, j);
      const int key = j0 + mma.sn + 16 * j;
      const int klo = p.window ? myPos - int(p.window) + 1 : 0;
      v[i][j][0] = key > myPos || key < klo ? -INFINITY : float(f.x) * p.scale;
      v[i][j][1] = key + 1 > myPos || key + 1 < klo ? -INFINITY : float(f.y) * p.scale;
      m = max(m, max(v[i][j][0], v[i][j][1]));
    }
    m = max(m, simd_shuffle_xor(m, 1));
    mx[i] = max(m, simd_shuffle_xor(m, 8));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lc.x == 0)
    for (short i = 0; i < TM; ++i) red[(mma.sm + 16 * i) * 2 + (sg & 1)] = mx[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sm_[TM];
  for (short i = 0; i < TM; ++i) {
    const short r = mma.sm + 16 * i;
    mx[i] = max(red[r * 2], red[r * 2 + 1]);
    const int t = t0 + r;
    // stored in the folded row order (t * G + g) that lk_g4_gpv* read; rows past T (padding) are not stored
    device ET* srow = sd + (size_t(min(t, T - 1)) * G + g) * (size_t(p.nt) * kBqBN) + j0 + mma.sn;
    float sum = 0.f;
    for (short j = 0; j < TN; ++j) {
      const float e0 = mx[i] == -INFINITY ? 0.f : fast::exp(v[i][j][0] - mx[i]);
      const float e1 = mx[i] == -INFINITY ? 0.f : fast::exp(v[i][j][1] - mx[i]);
      sum += e0 + e1;
      if (t < T) *(device vec<ET, 2>*)(srow + 16 * j) = vec<ET, 2>(e0, e1);
    }
    sum += simd_shuffle_xor(sum, 1);
    sm_[i] = sum + simd_shuffle_xor(sum, 8);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lc.x == 0)
    for (short i = 0; i < TM; ++i) red[(mma.sm + 16 * i) * 2 + (sg & 1)] = sm_[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lc.x == 0 && (sg & 1) == 0)
    for (short i = 0; i < TM; ++i) {
      const short r = mma.sm + 16 * i;
      if (t0 + r < T) st[(size_t(t0 + r) * G + g) * p.nt + j0 / kBqBN] = float2(mx[i], red[r * 2] + red[r * 2 + 1]);
    }
}

template [[host_name("lk_g4_gqk_hm")]] kernel decltype(lk_g4_gqk_hm<512, 8>) lk_g4_gqk_hm<512, 8>;
template [[host_name("lk_g4_gqk_hm_hd256_g2")]] kernel decltype(lk_g4_gqk_hm<256, 2>) lk_g4_gqk_hm<256, 2>;
// E stored as half (exp(S - tile max) in [0, 1]) for the half-P P V lk_g4_gpv_h128_eh (g4.pf_bq_e16, G26X.5 2026-12-19:
// at 1024 @ 7168 the float scratch is 252 MB per kv head, read back by 4 column tiles)
template [[host_name("lk_g4_gqk_hm_eh")]] kernel decltype(lk_g4_gqk_hm<512, 8, half>) lk_g4_gqk_hm<512, 8, half>;

// grid (512 / BN, rows / 64), 128 threads (2 x 2 simdgroups; BN 64: 32 x 32 each, BN 128: 32 x 64 each)
template <short BN, bool PF = false, short BK2 = 16, bool FN = false, short HD = 512, short G = 8>
kernel void lk_g4_gpv(const device float* sd [[buffer(0)]], const device float2* st [[buffer(1)]],
                      const device half* vc [[buffer(2)]], device half* out [[buffer(3)]],
                      constant LkG4BqParams& p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                      ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
  constexpr short LDB = BN + 8, LDA2 = BK2 + 4, TPR = 128 / BK2, BPT = BN / TPR;  // B halves per thread
  const int h = int(p.h), m0 = int(p.mb) + int(tg.y) * kBqBM, n0 = int(tg.x) * BN;
  const int tl = min(int(p.t) - 1, (m0 + kBqBM - 1) / G);
  const int kEnd = int(p.pos) + tl + 1;  // keys 0 .. kEnd - 1 (Sd tiles up to (kEnd - 1) / 64 were written)
  // window: keys from the block's first row's lowest key, 64-aligned (lk_g4_gqk_hm wrote every tile from there: its
  // 64-position row block contains this block's 64 / G positions)
  const int kLo = p.window ? max(0, int(p.pos) + m0 / G - int(p.window) + 1) : 0;  // the block's lowest key
  const int kStart = kLo / kBqBN * kBqBN;
  // P and V staged as float (P in half lost ~2^-11 relative per weight: 1.5-4x the f16 reference bound)
  threadgroup float As[kBqBM * LDA2];
  threadgroup half Bs[BK2 * LDB];  // V as half (exact when widened per fragment): 14.8 KB = 2 threadgroups per core
  const int kvstride = int(p.kv_heads) * HD;
  const size_t nkp = size_t(p.nt) * kBqBN;
  // A (P) loader: row tid / 2, 16 keys at (tid % 2) * 16; B (V) loader: key row tid / 4, 16 dims at (tid % 4) * 16
  const short ar = tid / 2, ac = (tid % 2) * (BK2 / 2), br = tid / TPR, bc = (tid % TPR) * BPT;
  const device float* asrc = sd + size_t(m0 - int(p.mb) + ar) * nkp + ac;
  // this thread's A row is fixed (ar): merge its tiles' (max, sum) once; corr(tile) = exp(max_tile - max) / sum is
  // one exp per 16 keys (no lk_g4_gstat pass: 0.7 ms of 14.9 at 1024 rows @ 1024)
  const device float2* srow = st + size_t(m0 - int(p.mb) + ar) * p.nt;
  const int lastT = (kEnd - 1) / kBqBN;
  float rmax = -INFINITY;
  for (int i = kStart / kBqBN; i <= lastT; ++i) rmax = max(rmax, srow[i].x);
  float rsum = 0.f;
  for (int i = kStart / kBqBN; i <= lastT; ++i) rsum += srow[i].x == -INFINITY ? 0.f : srow[i].y * fast::exp(srow[i].x - rmax);
  const float rinv = rsum > 0.f ? 1.f / rsum : 0.f;
  // 2 x 2 simdgroups, each 32 x 32 of the 64 x 64 tile: fragments (i, j) at rows sm + 16 i, columns sn + 16 j
  constexpr short TM = 4, TN = BN / 16, TMS = 16, TNS = 16;
  const short2 lc2 = lkm::lane_coord(lane);
  const short sm = 8 * (sg / 2) + lc2.y, sn = 8 * (sg % 2) + lc2.x;
  lkm::Tile<float, TM, TN> C;
  C.clear();
  // PF: the next K slice's P / V loads are issued into registers before this slice's MMA
  float4 pa[BK2 / 8];
  uint4 pb[BPT / 8];
  auto loadA = [&](int k) {
    const int key0 = k + ac;
    const float2 tsv = key0 < kEnd ? srow[key0 / kBqBN] : float2(-INFINITY, 0.f);  // past the block's last key: none
    const float c = tsv.x == -INFINITY ? 0.f : fast::exp(tsv.x - rmax) * rinv;
    const device float4* src = (const device float4*)(asrc + k);
    for (short e = 0; e < BK2 / 8; ++e) pa[e] = key0 + 4 * e < kEnd ? src[e] * c : float4(0.f);
  };
  auto loadB = [&](int k) {
    const int key = k + br;
    // keys below the block's lowest key: P = 0 there, and their V rows may be stale ring rows (0 * NaN = NaN)
    const bool ok = key < kEnd && key >= kLo;
    const device uint4* src = (const device uint4*)(vc + size_t(min(key, int(p.nk) - 1)) * kvstride + h * HD + n0 + bc);
    for (short e = 0; e < BPT / 8; ++e) pb[e] = ok ? src[e] : uint4(0);
  };
  if (PF) loadA(kStart), loadB(kStart);
  for (int k = kStart; k < kEnd; k += BK2) {
    if (!PF) loadA(k), loadB(k);
    {
      threadgroup float4* d = (threadgroup float4*)(As + ar * LDA2 + ac);
      for (short e = 0; e < BK2 / 8; ++e) d[e] = pa[e];
      for (short e = 0; e < BPT / 8; ++e) *(threadgroup uint4*)(Bs + br * LDB + bc + 8 * e) = pb[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (PF && k + BK2 < kEnd) loadA(k + BK2), loadB(k + BK2);
    const threadgroup float* Ap = As + sm * LDA2 + lc2.x;  // A fragment: row c.y, k columns c.x, c.x + 1
    const threadgroup half* Bp = Bs + lc2.y * LDB + sn;      // B fragment: k row c.y, columns c.x, c.x + 1
    _Pragma("clang loop unroll(full)") for (short kk = 0; kk < BK2; kk += 8) {
      float2 af[TM], bf[TN];
      if (FN) LKM_MMA_HINT();  // FN: fence the fragment reads from the MMAs (lk_mma.h BlockMMA's schedule)
      _Pragma("clang loop unroll(full)") for (short i = 0; i < TM; ++i)
        af[i] = *(const threadgroup float2*)(Ap + i * TMS * LDA2 + kk);
      _Pragma("clang loop unroll(full)") for (short j = 0; j < TN; ++j)
        bf[j] = float2(*(const threadgroup half2*)(Bp + kk * LDB + j * TNS));
      if (FN) LKM_MMA_HINT();
      _Pragma("clang loop unroll(full)") for (short i = 0; i < TM; ++i)
        _Pragma("clang loop unroll(full)") for (short j = 0; j < TN; ++j)
          lkm::frag_mma(C.frag_at(i, (i & 1) ? short(TN - 1 - j) : j), af[i], bf[(i & 1) ? TN - 1 - j : j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // store rows m < t * G: out[t, (h * G + g) * HD + n]
  const int qstride = int(p.q_heads) * HD;
  for (short i = 0; i < TM; ++i) {
    const int m = m0 + sm + i * TMS;
    if (m >= int(p.t) * G) continue;
    device half* orow = out + size_t(m / G) * qstride + (h * G + m % G) * HD + n0 + sn;
    for (short j = 0; j < TN; ++j) {
      const thread auto& f = C.frag_at(i, j);
      *(device half2*)(orow + j * TNS) = half2(f.x, f.y);
    }
  }
}
template [[host_name("lk_g4_gpv")]] kernel decltype(lk_g4_gpv<64>) lk_g4_gpv<64>;
template [[host_name("lk_g4_gpv_hd256_g2")]] kernel decltype(lk_g4_gpv<64, false, 16, false, 256, 2>)
    lk_g4_gpv<64, false, 16, false, 256, 2>;

// lk_g4_gpv_h<BN, WN> (2026-12-19, G26X.5; 64 x 64 / 128 threads lost 7 %, removed; user-approved half P for the long-key global P V): P = E * scale rounded to
// HALF in the A loader, then the stock half lkm::Gemm 64 x BN x 32 loop (the score GEMM's, ~9.5 TF/s; the float-P
// loop runs ~7.3). Industry practice (FlashAttention-2 / 3, FlashInfer, TensorRT-LLM fmha, vLLM, llama.cpp CUDA and
// Metal tensor kernels): P rounded to the input type before P V, max / sums / O in float. Accuracy bar of this path:
// FlashAttention's, error vs float64 <= 2 x a plain fp16 implementation's (test_attention_g4_pf_blocked512_half).
// grid (512 / BN, rows / 64); threads 64 * WN
template <short BN, short WN, typename ET = float>
kernel void lk_g4_gpv_h(const device ET* sd [[buffer(0)]], const device float2* st [[buffer(1)]],
                        const device half* vc [[buffer(2)]], device half* out [[buffer(3)]],
                        constant LkG4BqParams& p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
  constexpr short HD = 512, G = 8, BM = 64, BK = 32, NT = 64 * WN, TPR = NT / BM, CPT = BK / TPR;
  using gk = lkm::Gemm<half, half, BM, BN, BK, 2, WN, false, false, float>;
  const int h = int(p.h), m0 = int(p.mb) + int(tg.y) * BM, n0 = int(tg.x) * BN;
  const int tl = min(int(p.t) - 1, (m0 + BM - 1) / G);
  const int kEnd = int(p.pos) + tl + 1;
  const int lastT = (kEnd - 1) / kBqBN;
  threadgroup half As[gk::tgp_mem_size_a];
  threadgroup half Bs[gk::tgp_mem_size_b];
  // A loader: row ar, CPT consecutive keys at ac; TPR threads per row (adjacent lanes)
  const short ar = tid / TPR, ac = (tid % TPR) * CPT;
  const device ET* asrc = sd + size_t(m0 - int(p.mb) + ar) * (size_t(p.nt) * kBqBN) + ac;
  const device float2* srow = st + size_t(m0 - int(p.mb) + ar) * p.nt;
  float rmax = -INFINITY;
  for (int i = tid % TPR; i <= lastT; i += TPR) rmax = max(rmax, srow[i].x);
  for (short o = 1; o < TPR; o <<= 1) rmax = max(rmax, simd_shuffle_xor(rmax, o));
  float rsum = 0.f;
  for (int i = tid % TPR; i <= lastT; i += TPR) rsum += srow[i].x == -INFINITY ? 0.f : srow[i].y * fast::exp(srow[i].x - rmax);
  for (short o = 1; o < TPR; o <<= 1) rsum += simd_shuffle_xor(rsum, o);
  const float rinv = rsum > 0.f ? 1.f / rsum : 0.f;
  threadgroup half* adst = As + ar * gk::lda_tgp + ac;
  const int kvstride = int(p.kv_heads) * HD;
  thread typename gk::mma_t mma(sg, lane);
  thread typename gk::loader_b_t lb(vc + h * HD + n0, kvstride, Bs, sg, lane);
  for (int k = 0; k < kEnd; k += BK) {
    const float2 tsv = srow[k / kBqBN];
    const float c = tsv.x == -INFINITY ? 0.f : fast::exp(tsv.x - rmax) * rinv;
    half4 pa[CPT / 4];
    _Pragma("clang loop unroll(full)") for (short v = 0; v < CPT / 4; ++v) {
      const int key = k + ac + 4 * v;
      float4 e = key + 3 < kEnd ? float4(*(const device vec<ET, 4>*)(asrc + k + 4 * v))
                                : float4(key < kEnd ? float(asrc[k + 4 * v]) : 0.f, key + 1 < kEnd ? float(asrc[k + 4 * v + 1]) : 0.f,
                                         key + 2 < kEnd ? float(asrc[k + 4 * v + 2]) : 0.f, 0.f);
      pa[v] = half4(e * c);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)") for (short v = 0; v < CPT / 4; ++v) *(threadgroup half4*)(adst + 4 * v) = pa[v];
    if (k + BK <= kEnd) lb.load_unsafe();
    else lb.load_rows(short(kEnd - k));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mma.mma(As, Bs);
    lb.next();
  }
  const int qstride = int(p.q_heads) * HD;
  constexpr short TM = gk::mma_t::TM, TN = gk::mma_t::TN;
  for (short i = 0; i < TM; ++i) {
    const int m = m0 + mma.sm + i * gk::mma_t::TM_stride;
    if (m >= int(p.t) * G) continue;
    device half* orow = out + size_t(m / G) * qstride + (h * G + m % G) * HD + n0 + mma.sn;
    for (short j = 0; j < TN; ++j) {
      const thread auto& f = mma.Ctile.frag_at(i, j);
      *(device half2*)(orow + j * gk::mma_t::TN_stride) = half2(f.x, f.y);
    }
  }
}
template [[host_name("lk_g4_gpv_h128")]] kernel decltype(lk_g4_gpv_h<128, 4>) lk_g4_gpv_h<128, 4>;
template [[host_name("lk_g4_gpv_h128_eh")]] kernel decltype(lk_g4_gpv_h<128, 4, half>) lk_g4_gpv_h<128, 4, half>;

// lk_g4_gpv8 (2026-12-15, L1 g4ag 1024@1024: P V at ~7.3 TFLOPS vs the score GEMM's ~8.4; research: MLX's P V is the
// same 64x64x16 2x2 tile with half P, ours stages P as float, twice the bytes): 64 x 128 output tiles, 256 threads
// (2 x 4 simdgroups of 32 x 32, the same registers per simdgroup as lk_g4_gpv) -> each float P tile staged once per
// 128 output columns instead of 64. grid (512 / 128, rows / 64)
kernel void lk_g4_gpv8(const device float* sd [[buffer(0)]], const device float2* st [[buffer(1)]],
                       const device half* vc [[buffer(2)]], device half* out [[buffer(3)]],
                       constant LkG4BqParams& p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                       ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
  constexpr short HD = 512, G = 8, BN = 128, LDB = BN + 8, BK2 = 16, LDA2 = BK2 + 4;
  const int h = int(p.h), m0 = int(p.mb) + int(tg.y) * kBqBM, n0 = int(tg.x) * BN;
  const int tl = min(int(p.t) - 1, (m0 + kBqBM - 1) / G);
  const int kEnd = int(p.pos) + tl + 1;
  // (2026-12-19: double-buffered A / B tiles, one barrier per 16 keys, lost 5-10 % at 1024 rows @ 1024-7168; P read
  // straight from the scratch into registers with BK 32 and only V staged lost 27 % at 1024 @ 5120; simdgroup barriers
  // around the MMA batch 9 %; the tile scale once per 64 keys: noise: diary)
  constexpr short SA = kBqBM * LDA2, SB = BK2 * LDB;
  threadgroup float As[SA];
  threadgroup half Bs[SB];
  const int kvstride = int(p.kv_heads) * HD;
  const size_t nkp = size_t(p.nt) * kBqBN;
  // A (P) loader: row tid / 4, 4 keys at (tid % 4) * 4; B (V) loader: key row tid / 16, 8 dims at (tid % 16) * 8
  const short ar = tid / 4, ac = (tid % 4) * 4, br = tid / 16, bc = (tid % 16) * 8;
  const device float* asrc = sd + size_t(m0 - int(p.mb) + ar) * nkp + ac;
  const device float2* srow = st + size_t(m0 - int(p.mb) + ar) * p.nt;
  const int lastT = (kEnd - 1) / kBqBN;
  float rmax = -INFINITY;
  for (int i = 0; i <= lastT; ++i) rmax = max(rmax, srow[i].x);
  float rsum = 0.f;
  for (int i = 0; i <= lastT; ++i) rsum += srow[i].x == -INFINITY ? 0.f : srow[i].y * fast::exp(srow[i].x - rmax);
  const float rinv = rsum > 0.f ? 1.f / rsum : 0.f;
  constexpr short TM = 4, TN = 4, TMS = 16, TNS = 32;
  const short2 lc2 = lkm::lane_coord(lane);
  const short sm = 8 * (sg / 4) + lc2.y, sn = 8 * (sg % 4) + lc2.x;
  lkm::Tile<float, TM, TN> C;
  C.clear();
  float4 pa;
  uint4 pb;
  auto load = [&](int k) {
    const int key0 = k + ac;
    const float2 tsv = key0 < kEnd ? srow[key0 / kBqBN] : float2(-INFINITY, 0.f);
    const float c = tsv.x == -INFINITY ? 0.f : fast::exp(tsv.x - rmax) * rinv;
    pa = key0 < kEnd ? *(const device float4*)(asrc + k) * c : float4(0.f);
    const int key = k + br;
    pb = key < kEnd ? *(const device uint4*)(vc + size_t(min(key, int(p.nk) - 1)) * kvstride + h * HD + n0 + bc) : uint4(0);
  };
  auto store = [&](short b) {
    *(threadgroup float4*)(As + b * SA + ar * LDA2 + ac) = pa;
    *(threadgroup uint4*)(Bs + b * SB + br * LDB + bc) = pb;
  };
  auto mma = [&](short b) {
    const threadgroup float* Ap = As + b * SA + sm * LDA2 + lc2.x;
    const threadgroup half* Bp = Bs + b * SB + lc2.y * LDB + sn;
    _Pragma("clang loop unroll(full)") for (short kk = 0; kk < BK2; kk += 8) {
      float2 af[TM], bf[TN];
      _Pragma("clang loop unroll(full)") for (short i = 0; i < TM; ++i)
        af[i] = *(const threadgroup float2*)(Ap + i * TMS * LDA2 + kk);
      _Pragma("clang loop unroll(full)") for (short j = 0; j < TN; ++j)
        bf[j] = float2(*(const threadgroup half2*)(Bp + kk * LDB + j * TNS));
      _Pragma("clang loop unroll(full)") for (short i = 0; i < TM; ++i)
        _Pragma("clang loop unroll(full)") for (short j = 0; j < TN; ++j)
          lkm::frag_mma(C.frag_at(i, (i & 1) ? short(TN - 1 - j) : j), af[i], bf[(i & 1) ? TN - 1 - j : j]);
    }
  };
  for (int k = 0; k < kEnd; k += BK2) {
    load(k);
    store(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mma(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const int qstride = int(p.q_heads) * HD;
  for (short i = 0; i < TM; ++i) {
    const int m = m0 + sm + i * TMS;
    if (m >= int(p.t) * G) continue;
    device half* orow = out + size_t(m / G) * qstride + (h * G + m % G) * HD + n0 + sn;
    for (short j = 0; j < TN; ++j) {
      const thread auto& f = C.frag_at(i, j);
      *(device half2*)(orow + j * TNS) = half2(f.x, f.y);
    }
  }
}
