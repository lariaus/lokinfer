// Gemma 4 basic GPU kernels (the 31B QAT Q4_0 GGUF port, docs/impl-notes/gemma4-31b-port-plan.md G4.7): one kernel per
// reference step, no fusion; half storage, float math, one rounding at the output. Host side: kernels/gpu/gemma4_gpu.cpp;
// Python ops: python/lokinfer/ops/f16_gpu.py ("Gemma 4" section).
#include <metal_stdlib>
using namespace metal;

#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// ---- Q4_0 dequantization (llama.cpp GGUF): q u8[N, K / 2] (value 2i in the low nibble of byte i, 2i + 1 in the high
// one: the fold's planar repack of the 18-byte blocks), scales f16[N, K / 32] = d; w = half(d * (q - 8)) (the product is
// exact in float: one rounding). Grid (k, n).
// lk_g4_rh: an f16 rounding the reference performs mid-expression. Under Metal's default fast math the compiler folds
// float(half(v)) back to v (even through a half add); this file's math_mode(safe) keeps it (2026-12-14). z: unused.
inline float lk_g4_rh(float v, uint z) { return float(half(v)); }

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
};
kernel void lk_g4_rmsnorm(const device half* x [[buffer(0)]], const device half* g [[buffer(1)]],
                          device half* out [[buffer(2)]], constant LkG4NormParams& p [[buffer(3)]],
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
                                   constant LkG4QkrParams& p [[buffer(8)]], uint i [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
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
  for (uint slot = sg; slot < slots; slot += 8) {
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
  uint has_s, zero;
};
kernel void lk_g4_postnorm_add(const device half* x [[buffer(0)]], const device half* g [[buffer(1)]],
                               const device half* res [[buffer(2)]], device half* out [[buffer(3)]],
                               constant LkG4PostParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                               uint lid [[thread_position_in_threadgroup]], uint nthreads [[threads_per_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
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
  const device half* rr = res + size_t(row) * p.cols;
  device half* orow = out + size_t(row) * p.cols;
  for (uint c = lid; c < p.cols; c += nthreads) {
    half o = half(float(rr[c]) + lk_g4_rh(float(xr[c]) * r * float(g[c]), p.zero));
    if (p.has_s) o = half(lk_g4_rh(float(o), p.zero) * p.s);
    orow[c] = o;
  }
}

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
  uint r0;  // the block's first row (q / out / part are bound at the block)
};
// GS (2026-12-14, research: MLX sdpa_vector_2pass_1_gqa loads each K / V row once for several heads): each simdgroup
// computes GS heads of the group from the same K / V registers (one vector simd_sum per key for all GS heads).
template <uint HD, uint G, uint KS, uint UN, uint GS = 1>
[[kernel]] void lk_g4_attn_decode(const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                                  const device half* vc [[buffer(2)]], const device long* pos [[buffer(3)]],
                                  device float* part [[buffer(4)]], constant LkG4DecParams& p [[buffer(5)]],
                                  uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint PER = HD / 32, PS = HD + 4, NG = G / GS;
  using VG = metal::conditional_t<GS == 1, float, metal::conditional_t<GS == 2, float2, float4>>;
  static_assert(GS == 1 || GS == 2 || GS == 4, "GS 1 / 2 / 4");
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
    if (lane == 0) {
      pp[0] = M;
      pp[1] = L;
    }
    for (uint e = 0; e < PER; ++e) pp[4 + lane * PER + e] = o[e];
  }
}
#define LK_G4_DEC(HD, G, KS, UN)                                                                                     \
  template [[host_name("lk_g4_attn_decode_hd" #HD "_g" #G "_ks" #KS "_u" #UN)]] [[kernel]]                          \
  decltype(lk_g4_attn_decode<HD, G, KS, UN>) lk_g4_attn_decode<HD, G, KS, UN>;
#define LK_G4_DEC_GS(HD, G, KS, UN, GS)                                                                              \
  template [[host_name("lk_g4_attn_decode_hd" #HD "_g" #G "_ks" #KS "_u" #UN "_gs" #GS)]] [[kernel]]                \
  decltype(lk_g4_attn_decode<HD, G, KS, UN, GS>) lk_g4_attn_decode<HD, G, KS, UN, GS>;
LK_G4_DEC(256, 2, 1, 4) LK_G4_DEC(256, 2, 2, 4) LK_G4_DEC(256, 2, 4, 4) LK_G4_DEC(256, 2, 2, 8) LK_G4_DEC(256, 2, 4, 8)
LK_G4_DEC(512, 8, 1, 4) LK_G4_DEC(512, 8, 1, 2) LK_G4_DEC(512, 8, 1, 8)
LK_G4_DEC_GS(256, 2, 1, 4, 2) LK_G4_DEC_GS(256, 2, 2, 4, 2) LK_G4_DEC_GS(256, 2, 4, 4, 2)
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
};
template <uint HD, uint G, uint BK>
[[kernel, max_total_threads_per_threadgroup(32 * (32 / 8) * (HD / 128))]] void lk_g4_attn_pf(
    const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]], const device half* vc [[buffer(2)]],
    const device long* posp [[buffer(3)]], device half* out [[buffer(4)]], constant LkG4PfParams& p [[buffer(5)]],
    ushort tidx [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  constexpr short R = 32 / G, DS = HD / 128, NSG = 4 * DS, NT = 32 * NSG, LD = HD + 8, FD = 16, FK = BK / 8;
  constexpr short NS = BK * HD / 8 / NT;  // 16-byte tile slots per thread
  static_assert(BK * HD / 8 % NT == 0, "whole tile slots per thread");
  threadgroup half tile[BK * LD];
  threadgroup float sx[NSG * 8 * BK];
  const short rf = sg / DS, ds = sg % DS;
  const ushort lane = tidx % 32, qid = lane / 4;
  const short fr = (qid & 4) + (lane / 2) % 4, fc = (qid & 2) * 2 + (lane % 2) * 2;
  const int pos = int(posp[0]), row0 = int(tg.x) * R, kv = int(tg.y);
  const int mr = rf * 8 + fr, gq = mr / R, ri = mr % R;  // this lane's matrix row: head kv * G + gq, query row row0 + ri
  const int qrow = min(row0 + ri, int(p.t) - 1), myPos = pos + row0 + ri;
  const int qstride = int(p.q_heads) * HD, kvstride = int(p.kv_heads) * HD;
  const int dim0 = ds * 128;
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
  const int rowsHere = min(int(R), int(p.t) - row0);
  const int firstPos = pos + row0, lastPos = pos + row0 + rowsHere - 1;
  const int lo = p.window ? max(0, firstPos - int(p.window) + 1) : 0;
  const int kBeg = lo / BK * BK;
  // a block needs no mask when every key is <= every row's position and > every row's lower bound
  const int fullLo = p.window ? lastPos - int(p.window) + 1 : 0;  // keys >= this are above every row's lower bound

  for (int k0 = kBeg; k0 <= lastPos; k0 += BK) {
    // the block's first cache row (ring: cap % BK == 0 and k0 % BK == 0, so a block never wraps); one 32-bit modulo
    // per block instead of one per tile slot
    const int cb = p.ring ? int(uint(k0) % p.cap) : k0;
    // K tile
    _Pragma("clang loop unroll(full)") for (short i = 0; i < NS; i++) {
      const short slot = tidx + i * NT, r = slot / (HD / 8), c = (slot % (HD / 8)) * 8;
      const int j = k0 + r;
      uint4 v = uint4(0);
      if (j >= lo && j <= lastPos) {  // outside the threadgroup's keys: zeros (a ring row there may be any row)
        const uint cr = uint(cb + r);
        v = *(const device uint4*)(kc + cr * kvstride + kv * HD + c);
      }
      *(threadgroup uint4*)(tile + r * LD + c) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 S[FK];
    _Pragma("clang loop unroll(full)") for (short jj = 0; jj < FK; jj++) S[jj] = make_filled_simdgroup_matrix<float, 8>(0.f);
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      _Pragma("clang loop unroll(full)") for (short jj = 0; jj < FK; jj++) {
        simdgroup_half8x8 kf;  // (dim, key): K^T block
        simdgroup_load(kf, tile + (jj * 8) * LD + dim0 + d * 8, LD, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(S[jj], Q[d], kf, S[jj]);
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
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      thread auto& e = O[d].thread_elements();
      e[0] *= alpha;
      e[1] *= alpha;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // V tile ready; every partial-S read done
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      _Pragma("clang loop unroll(full)") for (short jj = 0; jj < FK; jj++) {
        simdgroup_half8x8 vh;
        simdgroup_load(vh, tile + (jj * 8) * LD + dim0 + d * 8, LD);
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
LK_G4_PF(256, 2, 32) LK_G4_PF(256, 2, 16) LK_G4_PF(512, 8, 16)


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
