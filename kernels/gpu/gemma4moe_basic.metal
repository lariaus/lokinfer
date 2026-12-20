// Gemma 4 MoE basic GPU kernels (the 26B-A4B QAT Q4_0 GGUF port, docs/impl-notes/gemma4-26b-port-plan.md G26.7): the
// router (norm + f32 projection + top k + softmax), the expert-indexed Q4_0 GEMM and the weighted sum over the k
// selected experts. One kernel per reference step, no fusion; float math, one rounding at each f16 output.
// Host side: kernels/gpu/gemma4moe_gpu.cpp; Python ops: python/lokinfer/ops/f16_gpu.py ("Gemma 4 MoE" section).
#include <metal_stdlib>
using namespace metal;

#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// ---- router: x = h rsqrt(mean(h^2) + eps) scale root; logits = w x (f32); top k (descending, ties to the lowest
// index); wts = softmax over the k logits x pes[id]. One threadgroup (256 threads) per row; D <= 4096, E <= 1024.
struct LkMoeRouterParams {
  uint d, e, k;
  float eps, root;
};
kernel void lk_moe_router(const device half* h [[buffer(0)]], const device float* w [[buffer(1)]],
                          const device float* scale [[buffer(2)]], const device float* pes [[buffer(3)]],
                          device int* ids [[buffer(4)]], device float* wts [[buffer(5)]],
                          constant LkMoeRouterParams& p [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
                          uint lid [[thread_position_in_threadgroup]], uint nthreads [[threads_per_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float xs[4096];
  threadgroup bool chosen[1024];
  threadgroup float logit[1024];
  threadgroup float part[32];
  const device half* hr = h + size_t(row) * p.d;
  float ss = 0.f;
  for (uint c = lid; c < p.d; c += nthreads) {
    const float v = float(hr[c]);
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.f;
  for (uint i = 0; i < (nthreads + 31) / 32; ++i) tot += part[i];
  const float r = rsqrt(tot / float(p.d) + p.eps);
  for (uint c = lid; c < p.d; c += nthreads) xs[c] = float(hr[c]) * r * scale[c] * p.root;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint nsg = nthreads / 32;
  for (uint e = sg; e < p.e; e += nsg) {
    const device float* we = w + size_t(e) * p.d;
    float acc = 0.f;
    for (uint c = lane; c < p.d; c += 32) acc = fma(we[c], xs[c], acc);
    acc = simd_sum(acc);
    if (lane == 0) logit[e] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid != 0) return;
  // serial top k (basic): k passes, the largest unchosen logit (NaN counts as -inf), ties to the lowest index
  for (uint e = 0; e < p.e; ++e) chosen[e] = false;
  device int* ir = ids + size_t(row) * p.k;
  device float* wr = wts + size_t(row) * p.k;
  float top = -INFINITY;
  for (uint j = 0; j < p.k; ++j) {
    int best = -1;
    float bv = -INFINITY;
    for (uint e = 0; e < p.e; ++e) {
      const float v = isnan(logit[e]) ? -INFINITY : logit[e];
      if (!chosen[e] && (best < 0 || v > bv)) {
        bv = v;
        best = int(e);
      }
    }
    if (j == 0) top = bv;
    chosen[best] = true;
    ir[j] = best;
    wr[j] = bv;
  }
  float sum = 0.f;
  for (uint j = 0; j < p.k; ++j) {
    wr[j] = exp(wr[j] - top);
    sum += wr[j];
  }
  for (uint j = 0; j < p.k; ++j) wr[j] = wr[j] / sum * pes[ir[j]];
}

// ---- expert-indexed Q4_0 GEMM: out[t k + j, n] = x[r] . W_{ids[t, j]}[row0 + n], r = t (shared input, R = T) or
// t k + j (R = T k). Weights planar Q4_0 stacked by expert: q u8[E nt, K / 2], s f16[E nt, K / 32]. One simdgroup per
// output; lane b strides over the 32-value blocks. Grid (rows, T k) threadgroups of 32.
struct LkMoeGemmParams {
  uint k, nt, row0, rows, experts, kk, shared;
};
kernel void lk_moe_gemm_q40(const device half* x [[buffer(0)]], const device uchar* q [[buffer(1)]],
                            const device half* s [[buffer(2)]], const device int* ids [[buffer(3)]],
                            device half* out [[buffer(4)]], constant LkMoeGemmParams& p [[buffer(5)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x, slot = tg.y;
  const int e = ids[slot];
  if (e < 0 || uint(e) >= p.experts) {
    if (lane == 0) out[size_t(slot) * p.rows + n] = half(NAN);
    return;
  }
  const size_t wrow = size_t(e) * p.nt + p.row0 + n;
  const device uchar* qr = q + wrow * (p.k / 2);
  const device half* sr = s + wrow * (p.k / 32);
  const device half* xr = x + size_t(p.shared ? slot / p.kk : slot) * p.k;
  float acc = 0.f;
  for (uint b = lane; b < p.k / 32; b += 32) {
    float blk = 0.f;
    for (uint i = 0; i < 16; ++i) {
      const uint v = qr[b * 16 + i];
      blk = fma(float(int(v & 0xFu) - 8), float(xr[b * 32 + 2 * i]), blk);
      blk = fma(float(int(v >> 4) - 8), float(xr[b * 32 + 2 * i + 1]), blk);
    }
    acc = fma(float(sr[b]), blk, acc);
  }
  acc = simd_sum(acc);
  if (lane == 0) out[size_t(slot) * p.rows + n] = half(acc);
}

// ---- weighted sum over the k selected experts: out[t, n] = sum_j wts[t, j] y[t k + j, n] (f32, j order). Grid (N, T).
struct LkMoeWsumParams {
  uint n, kk;
};
kernel void lk_moe_wsum(const device half* y [[buffer(0)]], const device float* wts [[buffer(1)]],
                        device half* out [[buffer(2)]], constant LkMoeWsumParams& p [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x, t = gid.y;
  if (c >= p.n) return;
  float acc = 0.f;
  for (uint j = 0; j < p.kk; ++j) acc = fma(wts[t * p.kk + j], float(y[(size_t(t) * p.kk + j) * p.n + c]), acc);
  out[size_t(t) * p.n + c] = half(acc);
}

// ==== opt kernels (G26.10) ===========================================================================================

// ---- router logits, many threadgroups: logits[t, e] = (W_e . (h_t scale)) rsqrt(mean(h_t^2) + eps) root. One
// simdgroup per (expert, block of RB rows); 4 simdgroups (4 experts) per threadgroup; lanes stride K by float4 / half4
// and accumulate the dot and the sum of squares in one pass (h read once per expert, from cache). Grid (E / 4,
// ceil(T / RB)) threadgroups of 128. Requires D % 128 == 0 and E % 4 == 0.
struct LkMoeLogitsParams {
  uint t, d, e;
  float eps, root;
};
template <int RB>
kernel void lk_moe_router_logits(const device half* h [[buffer(0)]], const device float* w [[buffer(1)]],
                                 const device float* scale [[buffer(2)]], device float* logits [[buffer(3)]],
                                 constant LkMoeLogitsParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint e = tg.x * 4 + sg, t0 = tg.y * RB;
  const uint nr = min(uint(RB), p.t - t0);
  const device float4* w4 = (const device float4*)(w + size_t(e) * p.d);
  const device float4* s4 = (const device float4*)scale;
  float acc[RB], ss[RB];
  for (int r = 0; r < RB; ++r) acc[r] = ss[r] = 0.f;
  for (uint c = lane; c < p.d / 4; c += 32) {
    const float4 ws = w4[c] * s4[c];
    for (int r = 0; r < RB; ++r) {
      if (uint(r) < nr) {
        const float4 x = float4(((const device half4*)(h + size_t(t0 + r) * p.d))[c]);
        acc[r] = fma(ws.x, x.x, fma(ws.y, x.y, fma(ws.z, x.z, fma(ws.w, x.w, acc[r]))));
        ss[r] = fma(x.x, x.x, fma(x.y, x.y, fma(x.z, x.z, fma(x.w, x.w, ss[r]))));
      }
    }
  }
  for (int r = 0; r < RB; ++r) {
    if (uint(r) < nr) {
      const float a = simd_sum(acc[r]), q = simd_sum(ss[r]);
      if (lane == 0) logits[size_t(t0 + r) * p.e + e] = a * rsqrt(q / float(p.d) + p.eps) * p.root;
    }
  }
}
template [[host_name("lk_moe_router_logits_1")]] kernel void lk_moe_router_logits<1>(
    const device half*, const device float*, const device float*, device float*, constant LkMoeLogitsParams&, uint2,
    uint, uint);
template [[host_name("lk_moe_router_logits_8")]] kernel void lk_moe_router_logits<8>(
    const device half*, const device float*, const device float*, device float*, constant LkMoeLogitsParams&, uint2,
    uint, uint);

// ---- one-row router logits, K split (G26X.8, moe.router_ks): one threadgroup per expert, NS simdgroups each take a
// contiguous D / NS slice (lanes stride it by float4), partial dot + sum of squares reduced in threadgroup memory in
// simdgroup order (deterministic). Grid (E, 1) threadgroups of 32 NS. Requires D % (4 NS) == 0.
template <int NS>
kernel void lk_moe_router_logits_ks(const device half* h [[buffer(0)]], const device float* w [[buffer(1)]],
                                    const device float* scale [[buffer(2)]], device float* logits [[buffer(3)]],
                                    constant LkMoeLogitsParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 part[NS];
  const uint e = tg.x, n4 = p.d / 4, per = n4 / NS, c0 = sg * per;
  const device float4* w4 = (const device float4*)(w + size_t(e) * p.d);
  const device float4* s4 = (const device float4*)scale;
  const device half4* h4 = (const device half4*)h;
  float acc = 0.f, ss = 0.f;
  for (uint c = c0 + lane; c < c0 + per; c += 32) {
    const float4 ws = w4[c] * s4[c];
    const float4 x = float4(h4[c]);
    acc = fma(ws.x, x.x, fma(ws.y, x.y, fma(ws.z, x.z, fma(ws.w, x.w, acc))));
    ss = fma(x.x, x.x, fma(x.y, x.y, fma(x.z, x.z, fma(x.w, x.w, ss))));
  }
  acc = simd_sum(acc);
  ss = simd_sum(ss);
  if (lane == 0) part[sg] = float2(acc, ss);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane == 0) {
    float2 t = part[0];
    for (int i = 1; i < NS; ++i) t += part[i];
    logits[e] = t.x * rsqrt(t.y / float(p.d) + p.eps) * p.root;
  }
}
#define LK_MOE_RKS(NS)                                                                                                  \
  template [[host_name("lk_moe_router_logits_ks" #NS)]] kernel void lk_moe_router_logits_ks<NS>(                      \
      const device half*, const device float*, const device float*, device float*, constant LkMoeLogitsParams&,     \
      uint2, uint, uint);
LK_MOE_RKS(4)

// ---- one-row router with the top k in its last threadgroup (G26X.8, moe.router_fuse_topk): lk_moe_router_logits_ks
// writes logits[e]; the last threadgroup to arrive (a device-scope counter in the op's private zeroed memory, reset by
// that threadgroup; device-scope seq_cst fences on both sides, as lko_last_arrival) runs lk_moe_topk's selection on
// its first simdgroup: no top-k dispatch. Same logits, same rounds, ties and weight expression (bit-identical).
inline void lk_moe_topk1(const device float* lg, const device float* pes, device int* ids, device float* wts, uint e,
                         uint k, uint lane) {
  const uint per = e / 32;
  float v[8];
  for (uint j = 0; j < 8; ++j) {
    const float x = j < per ? lg[lane + 32 * j] : -INFINITY;
    v[j] = isnan(x) ? -INFINITY : x;
  }
  uint taken = 0;
  float myw = 0.f, top = 0.f;
  int myid = 0;
  for (uint r = 0; r < k; ++r) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (uint j = 0; j < per; ++j) {
      const int idx = int(lane + 32 * j);
      if (!(taken & (1u << j)) && (v[j] > bv || (v[j] == bv && idx < bi))) {
        bv = v[j];
        bi = idx;
      }
    }
    for (uint off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_xor(bv, off);
      const int oi = simd_shuffle_xor(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (uint(bi) % 32 == lane) taken |= 1u << (uint(bi) / 32);
    if (r == 0) top = bv;
    if (lane == r) {
      myid = bi;
      myw = bv;
    }
  }
  const float ex = lane < k ? exp(myw - top) : 0.f;
  const float sum = simd_sum(ex);
  if (lane < k) {
    ids[lane] = myid;
    wts[lane] = ex / sum * pes[myid];
  }
}
template <int NS>
kernel void lk_moe_router_logits_ks_topk(const device half* h [[buffer(0)]], const device float* w [[buffer(1)]],
                                         const device float* scale [[buffer(2)]], device float* logits [[buffer(3)]],
                                         constant LkMoeLogitsParams& p [[buffer(4)]],
                                         const device float* pes [[buffer(5)]], device int* ids [[buffer(6)]],
                                         device float* wts [[buffer(7)]], device atomic_uint* cnt [[buffer(8)]],
                                         constant uint& k [[buffer(9)]], uint2 tg [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 part[NS];
  threadgroup uint flag;
  const uint e = tg.x, n4 = p.d / 4, per = n4 / NS, c0 = sg * per;
  const device float4* w4 = (const device float4*)(w + size_t(e) * p.d);
  const device float4* s4 = (const device float4*)scale;
  const device half4* h4 = (const device half4*)h;
  float acc = 0.f, ss = 0.f;
  for (uint c = c0 + lane; c < c0 + per; c += 32) {
    const float4 ws = w4[c] * s4[c];
    const float4 x = float4(h4[c]);
    acc = fma(ws.x, x.x, fma(ws.y, x.y, fma(ws.z, x.z, fma(ws.w, x.w, acc))));
    ss = fma(x.x, x.x, fma(x.y, x.y, fma(x.z, x.z, fma(x.w, x.w, ss))));
  }
  acc = simd_sum(acc);
  ss = simd_sum(ss);
  if (lane == 0) part[sg] = float2(acc, ss);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane == 0) {
    float2 t = part[0];
    for (int i = 1; i < NS; ++i) t += part[i];
    logits[e] = t.x * rsqrt(t.y / float(p.d) + p.eps) * p.root;
  }
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    flag = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed) == p.e - 1 ? 1u : 0u;
    if (flag) atomic_store_explicit(cnt, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (flag == 0) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  if (sg == 0) lk_moe_topk1(logits, pes, ids, wts, p.e, k, lane);
}
template [[host_name("lk_moe_router_logits_ks4_topk")]] kernel void lk_moe_router_logits_ks_topk<4>(
    const device half*, const device float*, const device float*, device float*, constant LkMoeLogitsParams&,
    const device float*, device int*, device float*, device atomic_uint*, constant uint&, uint2, uint, uint, uint);

// ---- top k per row: one simdgroup per row (E <= 256: E / 32 logits per lane), k rounds of a butterfly argmax
// (value desc, then the lowest index), NaN as -inf; weights = softmax over the k logits x pes[id]. Grid (ceil(T / 4))
// threadgroups of 128 (4 rows each).
// RMS = true (lk_moe_topk_rms, after lk_moe_router_mma): the logits are raw dots; the row factor
// rsqrt(mean(h^2) + eps) root is computed here once per row (same expression order as lk_moe_router_logits).
struct LkMoeTopkParams {
  uint t, e, k;
};
struct LkMoeTopkRmsParams {
  uint d;
  float eps, root;
};
template <bool RMS>
kernel void lk_moe_topk(const device float* logits [[buffer(0)]], const device float* pes [[buffer(1)]],
                        device int* ids [[buffer(2)]], device float* wts [[buffer(3)]],
                        constant LkMoeTopkParams& p [[buffer(4)]], const device half* h [[buffer(5)]],
                        constant LkMoeTopkRmsParams& rp [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tg * 4 + sg;
  if (t >= p.t) return;
  const uint per = p.e / 32;  // host: E % 32 == 0, E <= 256
  float rs = 1.f;
  if (RMS) {
    float ss = 0.f;
    const device half4* h4 = (const device half4*)(h + size_t(t) * rp.d);
    for (uint c = lane; c < rp.d / 4; c += 32) {
      const float4 x = float4(h4[c]);
      ss = fma(x.x, x.x, fma(x.y, x.y, fma(x.z, x.z, fma(x.w, x.w, ss))));
    }
    rs = rsqrt(simd_sum(ss) / float(rp.d) + rp.eps);
  }
  float v[8];
  for (uint j = 0; j < 8; ++j) {
    float x = j < per ? logits[size_t(t) * p.e + lane + 32 * j] : -INFINITY;
    if (RMS) x = x * rs * rp.root;
    v[j] = isnan(x) ? -INFINITY : x;
  }
  uint taken = 0;  // bit j: lane's value j already chosen
  float myw = 0.f, top = 0.f;
  int myid = 0;
  for (uint r = 0; r < p.k; ++r) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (uint j = 0; j < per; ++j) {
      const int idx = int(lane + 32 * j);
      if (!(taken & (1u << j)) && (v[j] > bv || (v[j] == bv && idx < bi))) {
        bv = v[j];
        bi = idx;
      }
    }
    for (uint off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_xor(bv, off);
      const int oi = simd_shuffle_xor(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (uint(bi) % 32 == lane) taken |= 1u << (uint(bi) / 32);
    if (r == 0) top = bv;
    if (lane == r) {
      myid = bi;
      myw = bv;
    }
  }
  const float ex = lane < p.k ? exp(myw - top) : 0.f;
  const float sum = simd_sum(ex);
  if (lane < p.k) {
    ids[size_t(t) * p.k + lane] = myid;
    wts[size_t(t) * p.k + lane] = ex / sum * pes[myid];
  }
}
#define LK_MOE_TOPK(NAME, RMS)                                                                                  \
  template [[host_name(NAME)]] kernel void lk_moe_topk<RMS>(                                                     \
      const device float*, const device float*, device int*, device float*, constant LkMoeTopkParams&,           \
      const device half*, constant LkMoeTopkRmsParams&, uint, uint, uint);
LK_MOE_TOPK("lk_moe_topk", false)
LK_MOE_TOPK("lk_moe_topk_rms", true)

// ---- decode expert gate_up + GeGLU (G26.10): out[t k + j, n] = gelu_tanh(g) u, g = x . W_e[n], u = x . W_e[F + n],
// e = ids[t, j] (planar Q4_0 experts stacked by rows: q u8[E 2F, K / 2], s f16[E 2F, K / 32]). One simdgroup per NR
// outputs (2 NR weight rows); lane b takes whole 32-value blocks b, b + 32, ...; x read once per block for all rows
// (pre-scaled by 1, 1/16, 1/256, 1/4096 so the masked nibbles need no shift: power-of-two scaling, exact); the Q4_0
// zero point folded as d (dot(x, q) - 8 sum(x)). Grid (ceil(F / (4 NR)), T k) threadgroups of 128.
inline float lk_moe_q4_dot16(const float4 a, const float4 b, const float4 c, const float4 d, const ushort4 w) {
  const ushort4 m = ushort4(0x000f, 0x00f0, 0x0f00, 0xf000);
  return (dot(a, float4(ushort4(w.x) & m)) + dot(b, float4(ushort4(w.y) & m))) +
         (dot(c, float4(ushort4(w.z) & m)) + dot(d, float4(ushort4(w.w) & m)));
}
// Subnormal block decode (HX, G26.14; the sustained decode is issue-bound at the GPU clock): per uint of 8 nibbles
// (value 8 i + t at bits 4 t), one AND makes two exact f16 subnormals (q 2^-24 from bits 0-3 / 16 q 2^-24 from bits
// 4-7; Apple GPUs keep f16 subnormals through the half -> float operand conversion), x unscaled, two fma chains (lo in
// 2^-24 units: values 0 / 2 / 4 / 6 of the uint; hi in 2^-20 units: 1 / 3 / 5 / 7). lo starts at m8 2^-24 (Q4_0's
// zero point -8 sum(x)); the block value fma(lo, 16, hi) is in 2^-20 units (one 2^20 multiply after the reduction).
// ~13 instructions per 8 weights vs ~24 for the mask + float convert + prescaled-x dot.
inline void lk_moe_sn_acc8(const float4 xa, const float4 xb, const uint w, thread float& lo, thread float& hi) {
  const uint w8 = w >> 8;
  const half2 A = as_type<half2>(w & 0x000F000Fu), B = as_type<half2>(w & 0x00F000F0u);
  const half2 C = as_type<half2>(w8 & 0x000F000Fu), D = as_type<half2>(w8 & 0x00F000F0u);
  lo = fma(xa.x, float(A.x), lo), lo = fma(xa.z, float(C.x), lo), lo = fma(xb.x, float(A.y), lo), lo = fma(xb.z, float(C.y), lo);
  hi = fma(xa.y, float(B.x), hi), hi = fma(xa.w, float(D.x), hi), hi = fma(xb.y, float(B.y), hi), hi = fma(xb.w, float(D.y), hi);
}
// One 32-value block of one row: HX -> (dot(x, q) - 8 sum(x)) 2^-20 from unscaled x; else the same in true units from
// x pre-scaled by 1, 1/16, 1/256, 1/4096. m8 = -8 sum(x).
template <bool HX>
inline float lk_moe_blk(const thread float4* xp, const uint4 w, const float m8) {
  if (HX) {
    float lo = m8 * 0x1p-24f, hi = 0.0f;
    lk_moe_sn_acc8(xp[0], xp[1], w.x, lo, hi);
    lk_moe_sn_acc8(xp[2], xp[3], w.y, lo, hi);
    lk_moe_sn_acc8(xp[4], xp[5], w.z, lo, hi);
    lk_moe_sn_acc8(xp[6], xp[7], w.w, lo, hi);
    return fma(lo, 16.0f, hi);
  }
  return lk_moe_q4_dot16(xp[0], xp[1], xp[2], xp[3], as_type<ushort4>(w.xy)) +
         lk_moe_q4_dot16(xp[4], xp[5], xp[6], xp[7], as_type<ushort4>(w.zw)) + m8;
}
// GeGLU (Gemma): gelu_tanh(g) u = g / (1 + exp(-2 z)) u, z = sqrt(2 / pi) (g + 0.044715 g^3)
inline float lk_moe_gelu_mul(float g, float u) {
  const float z = 0.7978845608028654f * fma(0.044715f * g, g * g, g);
  return g / (1.0f + exp(-2.0f * z)) * u;
}
struct LkMoeGateUpParams {
  uint k, f, experts, kk, shared;
};
template <uint NR, bool HX>
kernel void lk_moe_gateup_geglu(const device half* x [[buffer(0)]], const device uchar* q [[buffer(1)]],
                                const device half* s [[buffer(2)]], const device int* ids [[buffer(3)]],
                                device half* out [[buffer(4)]], constant LkMoeGateUpParams& p [[buffer(5)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  const uint slot = tg.y, f = p.f, f0 = (tg.x * 4 + sg) * NR;
  if (f0 >= f) return;
  const int e = ids[slot];
  if (e < 0 || uint(e) >= p.experts) {
    if (lane < NR && f0 + lane < f) out[size_t(slot) * f + f0 + lane] = half(NAN);
    return;
  }
  const uint nb = p.k / 32;
  size_t rows[2 * NR];
  float acc[2 * NR];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) {
    const size_t g = size_t(e) * 2 * f + min(f0 + r, f - 1);  // clamped: duplicates past F computed, never stored
    rows[r] = g;
    rows[NR + r] = g + f;
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < 2 * NR; ++r) acc[r] = 0.0f;
  const device half* xr = x + size_t(p.shared ? slot / p.kk : slot) * p.k;
  const float4 pre = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
  for (uint b = lane; b < nb; b += 32) {
    const device half4* xv = reinterpret_cast<const device half4*>(xr + b * 32);
    float4 xp[8];
    float4 xsum = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 8; ++i) {
      const float4 xi = float4(xv[i]);
      xsum += xi;
      xp[i] = HX ? xi : xi * pre;
    }
    const float m8 = -8.0f * dot(xsum, float4(1.0f));
    uint4 w[2 * NR];
    half sc[2 * NR];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < 2 * NR; ++r) {
      w[r] = *reinterpret_cast<const device uint4*>(q + rows[r] * (p.k / 2) + b * 16);
      sc[r] = s[rows[r] * nb + b];
    }
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < 2 * NR; ++r) {
      const float d = lk_moe_blk<HX>(xp, w[r], m8);
      acc[r] = fma(float(sc[r]), d, acc[r]);
    }
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) {
    const float g = simd_sum(acc[r]) * (HX ? 0x1p20f : 1.0f), u = simd_sum(acc[NR + r]) * (HX ? 0x1p20f : 1.0f);
    if (lane == r && f0 + r < f) out[size_t(slot) * f + f0 + r] = half(lk_moe_gelu_mul(g, u));
  }
}
#define LK_MOE_GU(NR, HX, SFX)                                                                                              \
  template [[host_name("lk_moe_gateup_geglu_" #NR SFX)]] kernel void lk_moe_gateup_geglu<NR, HX>(                         \
      const device half*, const device uchar*, const device half*, const device int*, device half*,               \
      constant LkMoeGateUpParams&, uint2, uint, uint);
LK_MOE_GU(1, false, "")
LK_MOE_GU(1, true, "_hx")
LK_MOE_GU(2, false, "")
LK_MOE_GU(2, true, "_hx")
LK_MOE_GU(4, false, "")
LK_MOE_GU(4, true, "_hx")

// ---- decode expert down + weighted combine (G26.10): out[t, n] = sum_j wts[t, j] (e[t k + j] . Wd_{ids[t, j]}[n])
// (planar Q4_0 experts stacked by rows: q u8[E N, F / 2], s f16[E N, F / 32]). One simdgroup per NR output rows: the
// k experts' F / 32 blocks flattened (lane i takes blocks i, i + 32, ... of k F / 32), the block's x read once for the
// NR rows, the routing weight folded into the block's scale, one simd_sum per row; an invalid id -> NaN. Grid
// (ceil(N / (4 NR)), T) threadgroups of 128.
struct LkMoeDownParams {
  uint f, n, experts, kk;
};
template <uint NR, bool HX>
kernel void lk_moe_down_combine(const device half* e [[buffer(0)]], const device uchar* q [[buffer(1)]],
                                const device half* s [[buffer(2)]], const device int* ids [[buffer(3)]],
                                const device float* wts [[buffer(4)]], device half* out [[buffer(5)]],
                                constant LkMoeDownParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tg.y, n0 = (tg.x * 4 + sg) * NR, nb = p.f / 32, tot = p.kk * nb;
  if (n0 >= p.n) return;
  const float4 pre = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
  float acc[NR];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) acc[r] = 0.0f;
  bool bad = false;
  for (uint i = lane; i < tot; i += 32) {
    const uint j = i / nb, b = i - j * nb, slot = t * p.kk + j;
    const int ex = ids[slot];
    if (ex < 0 || uint(ex) >= p.experts) {
      bad = true;
      continue;
    }
    const device half4* xv = reinterpret_cast<const device half4*>(e + size_t(slot) * p.f + b * 32);
    float4 xp[8];
    float4 xsum = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint u = 0; u < 8; ++u) {
      const float4 xi = float4(xv[u]);
      xsum += xi;
      xp[u] = HX ? xi : xi * pre;
    }
    const float m8 = -8.0f * dot(xsum, float4(1.0f)), wj = wts[slot];
    const size_t row0 = size_t(ex) * p.n;
    uint4 w[NR];
    half sc[NR];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NR; ++r) {
      const size_t row = row0 + min(n0 + r, p.n - 1);
      w[r] = *reinterpret_cast<const device uint4*>(q + row * (p.f / 2) + b * 16);
      sc[r] = s[row * nb + b];
    }
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NR; ++r) {
      const float d = lk_moe_blk<HX>(xp, w[r], m8);
      acc[r] = fma(wj * float(sc[r]), d, acc[r]);
    }
  }
  bad = simd_any(bad);
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) {
    const float a = simd_sum(acc[r]) * (HX ? 0x1p20f : 1.0f);
    if (lane == r && n0 + r < p.n) out[size_t(t) * p.n + n0 + r] = bad ? half(NAN) : half(a);
  }
}
#define LK_MOE_DN(NR, HX, SFX)                                                                                              \
  template [[host_name("lk_moe_down_combine_" #NR SFX)]] kernel void lk_moe_down_combine<NR, HX>(                         \
      const device half*, const device uchar*, const device half*, const device int*, const device float*,        \
      device half*, constant LkMoeDownParams&, uint2, uint, uint);
LK_MOE_DN(1, false, "")
LK_MOE_DN(1, true, "_hx")
LK_MOE_DN(2, false, "")
LK_MOE_DN(2, true, "_hx")
LK_MOE_DN(4, false, "")
LK_MOE_DN(4, true, "_hx")

// ---- the MoE layer tail in one dispatch (G26.10): m1 = half(a r_a g1), m2 = half(b r_b g2), m = half(m1 + m2),
// h' = half(res + half(m r_m g)) (then half(h' s) when s != 1), y = half(h' r_h' gn): bit-identical to rmsnorm_g4 x 2 +
// add_f16 + postnorm_add_rms_g4 (the same VEC sum-of-squares order: chunks c = lid, lid + nthreads of half4, one
// simd_sum per simdgroup, simdgroup partials summed in order). One threadgroup per row; cols % 4 == 0, <= 8192.
struct LkMoePost3Params {
  uint cols;
  float eps, s;
  uint has_s;
};
inline float lk_moe_tgsum(float s, threadgroup float* sh, uint sg, uint lane, uint nthreads) {
  s = simd_sum(s);
  if (lane == 0) sh[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  for (uint k = 0; k < (nthreads + 31) / 32; ++k) t += sh[k];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}
inline float lk_moe_ss2(float4 a, float4 b) { return dot(a, a) + dot(b, b); }
// two independent sums in one reduction (each component in lk_moe_tgsum's order: bit-identical, one barrier pair less)
inline float2 lk_moe_tgsum2(float2 s, threadgroup float2* sh, uint sg, uint lane, uint nthreads) {
  s = simd_sum(s);
  if (lane == 0) sh[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float2 t = 0.0f;
  for (uint k = 0; k < (nthreads + 31) / 32; ++k) t += sh[k];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}
template <bool HOIST>
kernel void lk_moe_postnorm3_add_rms_t(const device half* a [[buffer(0)]], const device half* g1 [[buffer(1)]],
                                     const device half* b [[buffer(2)]], const device half* g2 [[buffer(3)]],
                                     const device half* g [[buffer(4)]], const device half* res [[buffer(5)]],
                                     const device half* gn [[buffer(6)]], device half* out [[buffer(7)]],
                                     device half* y [[buffer(8)]], constant LkMoePost3Params& p [[buffer(9)]],
                                     uint row [[threadgroup_position_in_grid]],
                                     uint lid [[thread_position_in_threadgroup]],
                                     uint nthreads [[threads_per_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sh[32];
  const uint n4 = p.cols / 4, c0 = lid, c1 = lid + nthreads;
  const bool a0 = c0 < n4, a1 = c1 < n4;
  const size_t off = size_t(row) * n4;
  const device half4* A = reinterpret_cast<const device half4*>(a) + off;
  const device half4* B = reinterpret_cast<const device half4*>(b) + off;
  const device half4* R = reinterpret_cast<const device half4*>(res) + off;
  const device half4* G1 = reinterpret_cast<const device half4*>(g1);
  const device half4* G2 = reinterpret_cast<const device half4*>(g2);
  const device half4* G = reinterpret_cast<const device half4*>(g);
  const device half4* GN = reinterpret_cast<const device half4*>(gn);
  const float4 z = float4(0.0f);
  const float4 a_0 = a0 ? float4(A[c0]) : z, a_1 = a1 ? float4(A[c1]) : z;
  const float4 b_0 = a0 ? float4(B[c0]) : z, b_1 = a1 ? float4(B[c1]) : z;
  // HOIST (G26X.8, moe.post_hoist): every operand loaded before the first barrier (the barriers keep the compiler from
  // hoisting the gamma / residual loads, one memory latency per phase) and the a / b sums in one reduction
  float4 g1_0 = z, g1_1 = z, g2_0 = z, g2_1 = z, g_0 = z, g_1 = z, r_0 = z, r_1 = z, gn_0 = z, gn_1 = z;
  if (HOIST) {
    if (a0) g1_0 = float4(G1[c0]), g2_0 = float4(G2[c0]), g_0 = float4(G[c0]), r_0 = float4(R[c0]), gn_0 = float4(GN[c0]);
    if (a1) g1_1 = float4(G1[c1]), g2_1 = float4(G2[c1]), g_1 = float4(G[c1]), r_1 = float4(R[c1]), gn_1 = float4(GN[c1]);
  }
  threadgroup float2 sh2[32];
  float ra, rb;
  if (HOIST) {
    const float2 ss = lk_moe_tgsum2(float2(lk_moe_ss2(a_0, a_1), lk_moe_ss2(b_0, b_1)), sh2, sg, lane, nthreads);
    ra = rsqrt(ss.x / float(p.cols) + p.eps);
    rb = rsqrt(ss.y / float(p.cols) + p.eps);
  } else {
    ra = rsqrt(lk_moe_tgsum(lk_moe_ss2(a_0, a_1), sh, sg, lane, nthreads) / float(p.cols) + p.eps);
    rb = rsqrt(lk_moe_tgsum(lk_moe_ss2(b_0, b_1), sh, sg, lane, nthreads) / float(p.cols) + p.eps);
  }
  float4 m0 = z, m1 = z;
  if (a0) m0 = float4(half4(float4(half4(a_0 * ra * (HOIST ? g1_0 : float4(G1[c0])))) + float4(half4(b_0 * rb * (HOIST ? g2_0 : float4(G2[c0]))))));
  if (a1) m1 = float4(half4(float4(half4(a_1 * ra * (HOIST ? g1_1 : float4(G1[c1])))) + float4(half4(b_1 * rb * (HOIST ? g2_1 : float4(G2[c1]))))));
  const float rm = rsqrt(lk_moe_tgsum(lk_moe_ss2(m0, m1), sh, sg, lane, nthreads) / float(p.cols) + p.eps);
  device half4* O = reinterpret_cast<device half4*>(out) + off;
  half4 h0 = half4(0.0h), h1 = half4(0.0h);
  if (a0) {
    h0 = half4((HOIST ? r_0 : float4(R[c0])) + float4(half4(m0 * rm * (HOIST ? g_0 : float4(G[c0])))));
    if (p.has_s) h0 = half4(float4(h0) * p.s);
    O[c0] = h0;
  }
  if (a1) {
    h1 = half4((HOIST ? r_1 : float4(R[c1])) + float4(half4(m1 * rm * (HOIST ? g_1 : float4(G[c1])))));
    if (p.has_s) h1 = half4(float4(h1) * p.s);
    O[c1] = h1;
  }
  const float rh = rsqrt(lk_moe_tgsum(lk_moe_ss2(float4(h0), float4(h1)), sh, sg, lane, nthreads) / float(p.cols) + p.eps);
  device half4* Y = reinterpret_cast<device half4*>(y) + off;
  if (a0) Y[c0] = half4(float4(h0) * rh * (HOIST ? gn_0 : float4(GN[c0])));
  if (a1) Y[c1] = half4(float4(h1) * rh * (HOIST ? gn_1 : float4(GN[c1])));
}

template [[host_name("lk_moe_postnorm3_add_rms")]] kernel void lk_moe_postnorm3_add_rms_t<false>(
    const device half*, const device half*, const device half*, const device half*, const device half*, const device half*,
    const device half*, device half*, device half*, constant LkMoePost3Params&, uint, uint, uint, uint, uint);
template [[host_name("lk_moe_postnorm3_add_rms_h")]] kernel void lk_moe_postnorm3_add_rms_t<true>(
    const device half*, const device half*, const device half*, const device half*, const device half*, const device half*,
    const device half*, device half*, device half*, constant LkMoePost3Params&, uint, uint, uint, uint, uint);

// ---- routing map for the grouped expert GEMMs (G26.10): per expert the count of routed slots (threadgroup atomics:
// a slot's rank inside its expert is arbitrary, but every row's result is independent of its tile neighbours, so the
// outputs are deterministic), the exclusive prefix sum (one thread, E <= 256), perm = the slots sorted by expert
// (perm[off[e] + rank] = slot), tiles = (expert, first sorted row, rows <= bm, 0) in expert order, ntiles[0] = count.
// Invalid ids are skipped. One threadgroup of 1024.
// big > 0 (G26X.8, moe.grouped_big): each expert's rows first fill whole big-row tiles (tiles[0 ..), ntiles[1] = their
// count), the remainder bm-row tiles (tiles[bcap ..), ntiles[0]); bcap = n / big >= any big-tile count.
struct LkMoeMapParams {
  uint n, e, bm, big, bcap, single;  // single: experts with <= single rows get no tile, their sorted rows go to list
};
kernel void lk_moe_map(const device int* ids [[buffer(0)]], device int* rank [[buffer(1)]],
                       device int* perm [[buffer(2)]], device int4* tiles [[buffer(3)]], device int* ntiles [[buffer(4)]],
                       constant LkMoeMapParams& p [[buffer(5)]], device int* list [[buffer(6)]],
                       uint lid [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
  threadgroup atomic_int cnt[256];
  threadgroup int off[257], toff[257], boff[257], soff[257];
  for (uint e = lid; e < p.e; e += nt) atomic_store_explicit(&cnt[e], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = lid; i < p.n; i += nt) {
    const int id = ids[i];
    rank[i] = id >= 0 && uint(id) < p.e ? atomic_fetch_add_explicit(&cnt[id], 1, memory_order_relaxed) : -1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    int o = 0, to = 0, bo = 0, so = 0;
    for (uint e = 0; e < p.e; ++e) {
      const int c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
      const bool sg1 = c <= int(p.single);
      const int nbig = p.big && !sg1 ? c / int(p.big) : 0;
      off[e] = o;
      toff[e] = to;
      boff[e] = bo;
      soff[e] = so;
      o += c;
      bo += nbig;
      if (sg1) so += c;
      else to += (c - nbig * int(p.big) + int(p.bm) - 1) / int(p.bm);
    }
    off[p.e] = o;
    ntiles[0] = to;
    if (p.big) ntiles[1] = bo;
    if (p.single) ntiles[2] = so;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = lid; e < p.e; e += nt) {
    const int c = off[e + 1] - off[e], bm = int(p.bm), big = int(p.big);
    if (c <= int(p.single)) {
      for (int j = 0; j < c; ++j) list[soff[e] + j] = off[e] + j;
      continue;
    }
    const int nbig = big ? c / big : 0, r0 = off[e] + nbig * big, rem = c - nbig * big;
    for (int j = 0; j < nbig; ++j) tiles[boff[e] + j] = int4(int(e), off[e] + j * big, big, 0);
    device int4* st = tiles + (big ? p.bcap : 0) + toff[e];
    for (int j = 0; j * bm < rem; ++j) st[j] = int4(int(e), r0 + j * bm, min(bm, rem - j * bm), 0);
  }
  for (uint i = lid; i < p.n; i += nt) {
    const int r = rank[i];
    if (r >= 0) perm[off[ids[i]] + r] = int(i);
  }
}

// ==== decode layer fusions (G26.14, T = 1 graph): the dense MLP rides in the experts' grids ==========================

// One simdgroup's NR (gate, up) pairs of a Q4_0 [gate ; up] matrix (rows g0 + r and g0 + f + r) on x (K values): lane
// b takes whole 32-value blocks b, b + 32, ...; returns the simd_sum'd GeGLU in lane r (else 0).
template <uint NR, bool HX>
inline float lk_moe_gu_pairs(const device half* xr, const device uchar* q, const device half* s, size_t g0, uint f,
                             uint f0, uint k, uint lane) {
  const uint nb = k / 32;
  size_t rows[2 * NR];
  float acc[2 * NR];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) {
    rows[r] = g0 + min(f0 + r, f - 1);
    rows[NR + r] = rows[r] + f;
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < 2 * NR; ++r) acc[r] = 0.0f;
  const float4 pre = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
  for (uint b = lane; b < nb; b += 32) {
    const device half4* xv = reinterpret_cast<const device half4*>(xr + b * 32);
    float4 xp[8];
    float4 xsum = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 8; ++i) {
      const float4 xi = float4(xv[i]);
      xsum += xi;
      xp[i] = HX ? xi : xi * pre;
    }
    const float m8 = -8.0f * dot(xsum, float4(1.0f));
    uint4 w[2 * NR];
    half sc[2 * NR];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < 2 * NR; ++r) {
      w[r] = *reinterpret_cast<const device uint4*>(q + rows[r] * (k / 2) + b * 16);
      sc[r] = s[rows[r] * nb + b];
    }
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < 2 * NR; ++r) {
      const float d = lk_moe_blk<HX>(xp, w[r], m8);
      acc[r] = fma(float(sc[r]), d, acc[r]);
    }
  }
  float res = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) {
    const float g = simd_sum(acc[r]) * (HX ? 0x1p20f : 1.0f), u = simd_sum(acc[NR + r]) * (HX ? 0x1p20f : 1.0f);
    if (lane == r) res = lk_moe_gelu_mul(g, u);
  }
  return res;
}

// ---- dense gate_up + expert gate_up, GeGLU, one grid: threadgroups [0, T k et) = experts (slot = i / et, et = ceil(F
// / 4 NR) tiles per slot), then [T k et, + T dt) = the dense MLP (token = j / dt, dt = ceil(Fd / 4 NR)).
struct LkMoeDenseGuParams {
  uint k, f, fd, experts, kk, et, dt, nslots;
};
template <uint NR, bool HX>
kernel void lk_moe_dense_gateup_geglu(const device half* xd [[buffer(0)]], const device half* xe [[buffer(1)]],
                                      const device uchar* qe [[buffer(2)]], const device half* se [[buffer(3)]],
                                      const device int* ids [[buffer(4)]], const device uchar* qd [[buffer(5)]],
                                      const device half* sd [[buffer(6)]], device half* od [[buffer(7)]],
                                      device half* oe [[buffer(8)]], constant LkMoeDenseGuParams& p [[buffer(9)]],
                                      uint tg [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
  const uint ne = p.nslots * p.et;
  if (tg < ne) {
    const uint slot = tg / p.et, f0 = ((tg % p.et) * 4 + sg) * NR;
    if (f0 >= p.f) return;
    const int e = ids[slot];
    if (e < 0 || uint(e) >= p.experts) {
      if (lane < NR && f0 + lane < p.f) oe[size_t(slot) * p.f + f0 + lane] = half(NAN);
      return;
    }
    const float v = lk_moe_gu_pairs<NR, HX>(xe + size_t(slot / p.kk) * p.k, qe, se, size_t(e) * 2 * p.f, p.f, f0, p.k, lane);
    if (lane < NR && f0 + lane < p.f) oe[size_t(slot) * p.f + f0 + lane] = half(v);
    return;
  }
  const uint j = tg - ne, t = j / p.dt, f0 = ((j % p.dt) * 4 + sg) * NR;
  if (f0 >= p.fd) return;
  const float v = lk_moe_gu_pairs<NR, HX>(xd + size_t(t) * p.k, qd, sd, 0, p.fd, f0, p.k, lane);
  if (lane < NR && f0 + lane < p.fd) od[size_t(t) * p.fd + f0 + lane] = half(v);
}
#define LK_MOE_DGU(NR, HX, SFX)                                                                                             \
  template [[host_name("lk_moe_dense_gateup_geglu_" #NR SFX)]] kernel void lk_moe_dense_gateup_geglu<NR, HX>(             \
      const device half*, const device half*, const device uchar*, const device half*, const device int*,          \
      const device uchar*, const device half*, device half*, device half*, constant LkMoeDenseGuParams&, uint,     \
      uint, uint);
LK_MOE_DGU(1, false, "")
LK_MOE_DGU(1, true, "_hx")
LK_MOE_DGU(2, false, "")
LK_MOE_DGU(2, true, "_hx")

// ---- prefill experts with <= moe.single_max rows (G26X.8): no MMA tile (an 8-row fragment for 1 row), a GEMV per
// listed sorted row instead, dispatched beside the tile kernels (disjoint rows). Each threadgroup walks the list
// (entries tg.y, tg.y + grid, ...). gate_up: e[idx] = GeGLU(x[slot / k] . Wgu_ex); down: y[slot] = e[idx] . Wd_ex.
struct LkMoeSingleParams {
  uint k, f, n, kk, grid;
};
template <uint NR, bool HX>
kernel void lk_moe_single_gu(const device half* x [[buffer(0)]], const device uchar* q [[buffer(1)]],
                             const device half* s [[buffer(2)]], const device int* ids [[buffer(3)]],
                             const device int* perm [[buffer(4)]], const device int* list [[buffer(5)]],
                             const device int* cnt [[buffer(6)]], device half* out [[buffer(7)]],
                             constant LkMoeSingleParams& p [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint f0 = (tg.x * 4 + sg) * NR;
  if (f0 >= p.f) return;
  const int nl = cnt[2];
  for (int i = int(tg.y); i < nl; i += int(p.grid)) {
    const int idx = list[i], slot = perm[idx], ex = ids[slot];
    const float v = lk_moe_gu_pairs<NR, HX>(x + size_t(slot / int(p.kk)) * p.k, q, s, size_t(ex) * 2 * p.f, p.f, f0,
                                            p.k, lane);
    if (lane < NR && f0 + lane < p.f) out[size_t(idx) * p.f + f0 + lane] = half(v);
  }
}
template <uint NR, bool HX>
kernel void lk_moe_single_dn(const device half* e [[buffer(0)]], const device uchar* q [[buffer(1)]],
                             const device half* s [[buffer(2)]], const device int* ids [[buffer(3)]],
                             const device int* perm [[buffer(4)]], const device int* list [[buffer(5)]],
                             const device int* cnt [[buffer(6)]], device half* y [[buffer(7)]],
                             constant LkMoeSingleParams& p [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint n0 = (tg.x * 4 + sg) * NR, nb = p.f / 32;
  if (n0 >= p.n) return;
  const float4 pre = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
  const int nl = cnt[2];
  for (int i = int(tg.y); i < nl; i += int(p.grid)) {
    const int idx = list[i], slot = perm[idx], ex = ids[slot];
    float acc[NR];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NR; ++r) acc[r] = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
      const device half4* xv = reinterpret_cast<const device half4*>(e + size_t(idx) * p.f + b * 32);
      float4 xp[8];
      float4 xsum = 0.0f;
      _Pragma("clang loop unroll(full)")
      for (uint u = 0; u < 8; ++u) {
        const float4 xi = float4(xv[u]);
        xsum += xi;
        xp[u] = HX ? xi : xi * pre;
      }
      const float m8 = -8.0f * dot(xsum, float4(1.0f));
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < NR; ++r) {
        const size_t row = size_t(ex) * p.n + min(n0 + r, p.n - 1);
        const uint4 w = *reinterpret_cast<const device uint4*>(q + row * (p.f / 2) + b * 16);
        acc[r] = fma(float(s[row * nb + b]), lk_moe_blk<HX>(xp, w, m8), acc[r]);
      }
    }
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NR; ++r) {
      const float a = simd_sum(acc[r]) * (HX ? 0x1p20f : 1.0f);
      if (lane == r && n0 + r < p.n) y[size_t(slot) * p.n + n0 + r] = half(a);
    }
  }
}
#define LK_MOE_SINGLE(NR, HX, SFX)                                                                                          \
  template [[host_name("lk_moe_single_gu_" #NR SFX)]] kernel void lk_moe_single_gu<NR, HX>(                               \
      const device half*, const device uchar*, const device half*, const device int*, const device int*,           \
      const device int*, const device int*, device half*, constant LkMoeSingleParams&, uint2, uint, uint);         \
  template [[host_name("lk_moe_single_dn_" #NR SFX)]] kernel void lk_moe_single_dn<NR, HX>(                               \
      const device half*, const device uchar*, const device half*, const device int*, const device int*,           \
      const device int*, const device int*, device half*, constant LkMoeSingleParams&, uint2, uint, uint);
LK_MOE_SINGLE(2, false, "")
LK_MOE_SINGLE(2, true, "_hx")

// ---- dense down + expert down / weighted combine, one grid: per simdgroup NR output rows n, the experts' k F / 32
// blocks (routing weight folded into the block scale) into acc_e and the dense row's Fd / 32 blocks into acc_d, both
// spread over the lanes; od = dense (rounded once), oe = experts combined (rounded once). Grid (ceil(N / 4 NR), T).
struct LkMoeDenseDnParams {
  uint f, fd, n, experts, kk;
};
template <uint NR, bool HX>
kernel void lk_moe_dense_down_combine(const device half* e [[buffer(0)]], const device uchar* q [[buffer(1)]],
                                      const device half* s [[buffer(2)]], const device int* ids [[buffer(3)]],
                                      const device float* wts [[buffer(4)]], const device half* md [[buffer(5)]],
                                      const device uchar* qd [[buffer(6)]], const device half* sd [[buffer(7)]],
                                      device half* oe [[buffer(8)]], device half* od [[buffer(9)]],
                                      constant LkMoeDenseDnParams& p [[buffer(10)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tg.y, n0 = (tg.x * 4 + sg) * NR, nb = p.f / 32, nbd = p.fd / 32, tot = p.kk * nb;
  if (n0 >= p.n) return;
  const float4 pre = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
  float acc[NR], accd[NR];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) acc[r] = accd[r] = 0.0f;
  bool bad = false;
  // experts then dense, one flattened block index per lane step (tot + nbd blocks)
  for (uint i = lane; i < tot + nbd; i += 32) {
    const bool dense = i >= tot;
    const device half* xb;
    size_t row0, rstride;
    float wj = 1.0f;
    uint b, kb;
    if (!dense) {
      const uint j = i / nb, slot = t * p.kk + j;
      b = i - j * nb;
      const int ex = ids[slot];
      if (ex < 0 || uint(ex) >= p.experts) {
        bad = true;
        continue;
      }
      xb = e + size_t(slot) * p.f + b * 32;
      row0 = size_t(ex) * p.n;
      wj = wts[slot];
      kb = nb;
    } else {
      b = i - tot;
      xb = md + size_t(t) * p.fd + b * 32;
      row0 = 0;
      kb = nbd;
    }
    rstride = kb * 16;  // bytes per row (K / 2)
    const device half4* xv = reinterpret_cast<const device half4*>(xb);
    float4 xp[8];
    float4 xsum = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint u = 0; u < 8; ++u) {
      const float4 xi = float4(xv[u]);
      xsum += xi;
      xp[u] = HX ? xi : xi * pre;
    }
    const float m8 = -8.0f * dot(xsum, float4(1.0f));
    const device uchar* qb = dense ? qd : q;
    const device half* sb = dense ? sd : s;
    uint4 w[NR];
    half sc[NR];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NR; ++r) {
      const size_t row = row0 + min(n0 + r, p.n - 1);
      w[r] = *reinterpret_cast<const device uint4*>(qb + row * rstride + b * 16);
      sc[r] = sb[row * kb + b];
    }
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NR; ++r) {
      const float d = lk_moe_blk<HX>(xp, w[r], m8);
      if (dense) accd[r] = fma(float(sc[r]), d, accd[r]);
      else acc[r] = fma(wj * float(sc[r]), d, acc[r]);
    }
  }
  bad = simd_any(bad);
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) {
    const float a = simd_sum(acc[r]) * (HX ? 0x1p20f : 1.0f), ad = simd_sum(accd[r]) * (HX ? 0x1p20f : 1.0f);
    if (lane == r && n0 + r < p.n) {
      oe[size_t(t) * p.n + n0 + r] = bad ? half(NAN) : half(a);
      od[size_t(t) * p.n + n0 + r] = half(ad);
    }
  }
}
#define LK_MOE_DDN(NR, HX, SFX)                                                                                             \
  template [[host_name("lk_moe_dense_down_combine_" #NR SFX)]] kernel void lk_moe_dense_down_combine<NR, HX>(             \
      const device half*, const device uchar*, const device half*, const device int*, const device float*,        \
      const device half*, const device uchar*, const device half*, device half*, device half*,                    \
      constant LkMoeDenseDnParams&, uint2, uint, uint);
LK_MOE_DDN(1, false, "")
LK_MOE_DDN(1, true, "_hx")
LK_MOE_DDN(2, false, "")
LK_MOE_DDN(2, true, "_hx")
LK_MOE_DDN(3, false, "")
LK_MOE_DDN(3, true, "_hx")

// ---- post-attention norm + residual + BOTH following norms (G26.14): h' = half(res + half(x r_x g)), y1 = half(h' r
// g1) (the dense MLP's ln2), y2 = half(h' r g2) (the experts' ln2b): bit-identical to postnorm_add_rms_g4 + rmsnorm_g4
// (rmsnorm_g4's VEC sum order on the rounded h'). One threadgroup per row, C / 4 rounded up to 32 threads (cols % 4 == 0,
// <= 8192).
struct LkMoePost2Params {
  uint cols;
  float eps;
};
kernel void lk_moe_postnorm_add_rms2(const device half* x [[buffer(0)]], const device half* g [[buffer(1)]],
                                     const device half* res [[buffer(2)]], const device half* g1 [[buffer(3)]],
                                     const device half* g2 [[buffer(4)]], device half* out [[buffer(5)]],
                                     device half* y1 [[buffer(6)]], device half* y2 [[buffer(7)]],
                                     constant LkMoePost2Params& p [[buffer(8)]], uint row [[threadgroup_position_in_grid]],
                                     uint lid [[thread_position_in_threadgroup]],
                                     uint nthreads [[threads_per_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sh[32];
  const uint n4 = p.cols / 4, c0 = lid, c1 = lid + nthreads;
  const bool a0 = c0 < n4, a1 = c1 < n4;
  const size_t off = size_t(row) * n4;
  const device half4* X = reinterpret_cast<const device half4*>(x) + off;
  const device half4* R = reinterpret_cast<const device half4*>(res) + off;
  const device half4* G = reinterpret_cast<const device half4*>(g);
  const float4 z = float4(0.0f);
  const float4 v0 = a0 ? float4(X[c0]) : z, v1 = a1 ? float4(X[c1]) : z;
  const float r = rsqrt(lk_moe_tgsum(lk_moe_ss2(v0, v1), sh, sg, lane, nthreads) / float(p.cols) + p.eps);
  device half4* O = reinterpret_cast<device half4*>(out) + off;
  half4 h0 = half4(0.0h), h1 = half4(0.0h);
  if (a0) O[c0] = h0 = half4(float4(R[c0]) + float4(half4(v0 * r * float4(G[c0]))));
  if (a1) O[c1] = h1 = half4(float4(R[c1]) + float4(half4(v1 * r * float4(G[c1]))));
  const float rh = rsqrt(lk_moe_tgsum(lk_moe_ss2(float4(h0), float4(h1)), sh, sg, lane, nthreads) / float(p.cols) + p.eps);
  const device half4* G1 = reinterpret_cast<const device half4*>(g1);
  const device half4* G2 = reinterpret_cast<const device half4*>(g2);
  device half4* Y1 = reinterpret_cast<device half4*>(y1) + off;
  device half4* Y2 = reinterpret_cast<device half4*>(y2) + off;
  if (a0) {
    Y1[c0] = half4(float4(h0) * rh * float4(G1[c0]));
    Y2[c0] = half4(float4(h0) * rh * float4(G2[c0]));
  }
  if (a1) {
    Y1[c1] = half4(float4(h1) * rh * float4(G1[c1]));
    Y2[c1] = half4(float4(h1) * rh * float4(G2[c1]));
  }
}

// ==== few-row grouped expert GEMMs (G26.14, small prefills: ~8 rows per expert at 128 tokens) ======================
// One threadgroup per (8 NT output columns, routing tile of <= 16 rows: lk_moe_map with BM 16); the expert's Q4_0
// weights go straight into 8x8 float simdgroup-MMA registers (no threadgroup staging): lane (fm, fn) of a fragment
// holds weight row fm and the 16 contiguous values 16 (fn / 2) .. + 15 of each 64-wide K chunk (8 bytes = 2 uints of
// sequential nibbles; MMA step s takes values s and 8 + s). Decode: value s of a uint is one exact f16 subnormal
// pattern (AND, A / C = q 2^-24, B / D = 16 q 2^-24), w = fma(pattern, d 2^24 (or d 2^20), -8 d) = d (q - 8) exactly.
// The x rows (B fragments) are 8 consecutive halves per lane per step. The NSG simdgroups split the K chunks; one
// threadgroup reduction of the partial 8 x 8 tiles at the end. GU: gate tiles + the matching up tiles (rows N + c),
// out[r0 + m, c] = GeGLU (sorted order); !GU: down, out[perm[r0 + m], c] (slot order, unweighted). The second 8-row
// block runs only when the tile has > 8 rows. Needs K % 64 == 0.
struct LkMoeFrParams {
  int K, N, kk, nsg;
};
inline short lk_moe_fm(ushort l) { return ((l / 4) & 4) + ((l / 2) % 4); }
inline short lk_moe_fn(ushort l) { return ((l / 4) & 2) * 2 + (l % 2) * 2; }
// value s (0..7) of a uint of 8 sequential nibbles as d (q - 8): patterns A (0, 4), B (1, 5), C (2, 6), D (3, 7)
inline float lk_moe_w4(const half2 A, const half2 B, const half2 C, const half2 D, uint s, float d24, float d20, float m8) {
  const half pa = (s & 4) ? A.y : A.x, pb = (s & 4) ? B.y : B.x, pc = (s & 4) ? C.y : C.x, pd = (s & 4) ? D.y : D.x;
  switch (s & 3) {
    case 0: return fma(float(pa), d24, m8);
    case 1: return fma(float(pb), d20, m8);
    case 2: return fma(float(pc), d24, m8);
    default: return fma(float(pd), d20, m8);
  }
}
template <uint NT, uint NSG, bool GU>
[[kernel]] void lk_moe_fr_q40(const device half* A [[buffer(0)]], const device uchar* q [[buffer(1)]],
                              const device half* sc [[buffer(2)]], const device int* perm [[buffer(3)]],
                              const device int4* tiles [[buffer(4)]], const device int* ntiles [[buffer(5)]],
                              device half* D [[buffer(6)]], constant LkMoeFrParams& p [[buffer(7)]],
                              uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint NW = GU ? 2 * NT : NT;
  threadgroup float red[NSG > 1 ? NSG * 2 * NW * 64 : 1];
  const int tile = int(tg.y);
  if (tile >= ntiles[0]) return;
  const int4 te = tiles[tile];
  const int e = te.x, r0 = te.y, rows = te.z, K = p.K, N = p.N;
  const bool two = rows > 8;
  const short fm = lk_moe_fm(lane), fn = lk_moe_fn(lane);
  const int c0 = int(tg.x) * int(8 * NT);
  const uint nb = uint(K) / 32;
  // weight row of fragment tile t (GU: t >= NT = the up rows): erow0 + rowoff(t); lane offset 8 (fn / 2) bytes
  const size_t erow0 = size_t(e) * (GU ? 2 * N : N) + size_t(min(c0 + fm, N - 1));
  const device uchar* wq0 = q + erow0 * (K / 2) + 8 * (fn / 2);
  const device half* ws0 = sc + erow0 * nb + (fn / 4);
  const device half* xp[2][2];
  _Pragma("clang loop unroll(full)")
  for (uint rt = 0; rt < 2; ++rt) {
    _Pragma("clang loop unroll(full)")
    for (uint c = 0; c < 2; ++c) {
      const int m = min(int(8 * rt) + fn + int(c), rows - 1);
      const int src = GU ? perm[r0 + m] / p.kk : r0 + m;
      xp[rt][c] = A + size_t(src) * K + 16 * (fm / 2) + 8 * (fm % 2);
    }
  }
  simdgroup_float8x8 mc[2][NW];
  _Pragma("clang loop unroll(full)")
  for (uint rt = 0; rt < 2; ++rt) {
    _Pragma("clang loop unroll(full)")
    for (uint t = 0; t < NW; ++t) mc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
  }
  const int nch = K / 64;
  for (int g = sg; g < nch; g += int(NSG)) {
    half4 xa[2][2], xb[2][2];  // [rt][half of the 8 values], x rows fn / fn + 1
    _Pragma("clang loop unroll(full)")
    for (uint rt = 0; rt < 2; ++rt) {
      if (rt == 1 && !two) break;
      xa[rt][0] = *(const device half4*)(xp[rt][0] + 64 * g);
      xa[rt][1] = *(const device half4*)(xp[rt][0] + 64 * g + 4);
      xb[rt][0] = *(const device half4*)(xp[rt][1] + 64 * g);
      xb[rt][1] = *(const device half4*)(xp[rt][1] + 64 * g + 4);
    }
    _Pragma("clang loop unroll(full)")
    for (uint t = 0; t < NW; ++t) {
      const size_t roff = size_t(GU && t >= NT ? N + 8 * (t - NT) : 8 * t);
      const uint2 u = *(const device uint2*)(wq0 + roff * (K / 2) + 32 * g);
      const float d = float(ws0[roff * nb + 2 * g]), d24 = d * 0x1p24f, d20 = d * 0x1p20f, m8 = -8.0f * d;
      const uint x8 = u.x >> 8, y8 = u.y >> 8;
      const half2 A0 = as_type<half2>(u.x & 0x000F000Fu), B0 = as_type<half2>(u.x & 0x00F000F0u);
      const half2 C0 = as_type<half2>(x8 & 0x000F000Fu), D0 = as_type<half2>(x8 & 0x00F000F0u);
      const half2 A1 = as_type<half2>(u.y & 0x000F000Fu), B1 = as_type<half2>(u.y & 0x00F000F0u);
      const half2 C1 = as_type<half2>(y8 & 0x000F000Fu), D1 = as_type<half2>(y8 & 0x00F000F0u);
      _Pragma("clang loop unroll(full)")
      for (uint s = 0; s < 8; ++s) {
        simdgroup_float8x8 ma, mb;
        ma.thread_elements()[0] = lk_moe_w4(A0, B0, C0, D0, s, d24, d20, m8);
        ma.thread_elements()[1] = lk_moe_w4(A1, B1, C1, D1, s, d24, d20, m8);
        mb.thread_elements()[0] = float(xa[0][s / 4][s % 4]);
        mb.thread_elements()[1] = float(xb[0][s / 4][s % 4]);
        simdgroup_multiply_accumulate(mc[0][t], ma, mb, mc[0][t]);
        if (two) {
          mb.thread_elements()[0] = float(xa[1][s / 4][s % 4]);
          mb.thread_elements()[1] = float(xb[1][s / 4][s % 4]);
          simdgroup_multiply_accumulate(mc[1][t], ma, mb, mc[1][t]);
        }
      }
    }
  }
  if (NSG > 1) {
    _Pragma("clang loop unroll(full)")
    for (uint rt = 0; rt < 2; ++rt) {
      _Pragma("clang loop unroll(full)")
      for (uint t = 0; t < NW; ++t) {
        red[((sg * 2 + rt) * NW + t) * 64 + 2 * lane + 0] = mc[rt][t].thread_elements()[0];
        red[((sg * 2 + rt) * NW + t) * 64 + 2 * lane + 1] = mc[rt][t].thread_elements()[1];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = sg * 32 + lane; idx < 2 * NT * 64; idx += NSG * 32) {
      const uint rt = idx / (NT * 64), t = (idx / 64) % NT, qd = idx % 64;
      const int col = c0 + int(8 * t) + lk_moe_fm(qd / 2), m = int(8 * rt) + lk_moe_fn(qd / 2) + int(qd % 2);
      if (col >= N || m >= rows) continue;
      float a = 0.0f, b = 0.0f;
      _Pragma("clang loop unroll(full)")
      for (uint s = 0; s < NSG; ++s) {
        a += red[((s * 2 + rt) * NW + t) * 64 + qd];
        if (GU) b += red[((s * 2 + rt) * NW + NT + t) * 64 + qd];
      }
      if (GU) D[size_t(r0 + m) * N + col] = half(lk_moe_gelu_mul(a, b));
      else D[size_t(perm[r0 + m]) * N + col] = half(a);
    }
  } else {
    // lane (fm, fn) holds C rows fm (column c0 + 8 t + fm), columns fn, fn + 1 (tile rows 8 rt + fn, + 1)
    const int col0 = c0 + fm;
    _Pragma("clang loop unroll(full)")
    for (uint rt = 0; rt < 2; ++rt) {
      _Pragma("clang loop unroll(full)")
      for (uint c = 0; c < 2; ++c) {
        const int m = int(8 * rt) + fn + int(c);
        if (m >= rows) continue;
        const size_t orow = GU ? size_t(r0 + m) : size_t(perm[r0 + m]);
        _Pragma("clang loop unroll(full)")
        for (uint t = 0; t < NT; ++t) {
          const int col = col0 + int(8 * t);
          if (col >= N) continue;
          const float a = mc[rt][t].thread_elements()[c];
          D[orow * N + col] = half(GU ? lk_moe_gelu_mul(a, mc[rt][NT + t].thread_elements()[c]) : a);
        }
      }
    }
  }
}
#define LK_MOE_FR(NT, NSG)                                                                                         \
  template [[host_name("lk_moe_fr_gu_q40_" #NT "x" #NSG)]] [[kernel]] void lk_moe_fr_q40<NT, NSG, true>(          \
      const device half*, const device uchar*, const device half*, const device int*, const device int4*,          \
      const device int*, device half*, constant LkMoeFrParams&, uint2, ushort, ushort);                            \
  template [[host_name("lk_moe_fr_dn_q40_" #NT "x" #NSG)]] [[kernel]] void lk_moe_fr_q40<NT, NSG, false>(         \
      const device half*, const device uchar*, const device half*, const device int*, const device int4*,          \
      const device int*, device half*, constant LkMoeFrParams&, uint2, ushort, ushort);
LK_MOE_FR(1, 1)
LK_MOE_FR(2, 1)
LK_MOE_FR(4, 1)
LK_MOE_FR(1, 2)
LK_MOE_FR(2, 2)
LK_MOE_FR(4, 2)
LK_MOE_FR(1, 4)
LK_MOE_FR(2, 4)


// ==== router logits as a tiled f32 MMA GEMM (G26.14, prefill) ======================================================
// raw[t, e] = sum_d h[t, d] (w[e, d] scale[d]) in float (h exact as float, w scale rounded once as in
// lk_moe_router_logits); the per-row factor rsqrt(mean(h^2) + eps) root is applied by lk_moe_topk_rms (computed once
// per row instead of once per expert). Threadgroup = 16 rows x 32 experts, 4 simdgroups (8 experts each, 2 row
// fragments), K staged 32 at a time: A [16][32] (h -> float), B [32 experts][32 k] (w scale), loaded transposed.
// The old kernel re-read the 1.4 MB f32 weights per 8 rows and recomputed sum(h^2) for every expert.
struct LkMoeRmmParams {
  uint t, d, e;
};
kernel void lk_moe_router_mma(const device half* h [[buffer(0)]], const device float* w [[buffer(1)]],
                              const device float* scale [[buffer(2)]], device float* raw [[buffer(3)]],
                              constant LkMoeRmmParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                              ushort tid [[thread_index_in_threadgroup]]) {
  constexpr int LA = 36, LB = 36;  // padded row strides (floats)
  threadgroup float As[16 * LA];
  threadgroup float Bs[32 * LB];
  const uint t0 = tg.y * 16, e0 = tg.x * 32;
  // loaders: A thread -> row tid / 8, k (tid % 8) 4 .. + 3; B thread -> expert tid / 4, k (tid % 4) 8 .. + 7
  const uint ar = tid / 8, ak = (tid % 8) * 4, be = tid / 4, bk = (tid % 4) * 8;
  const device half* ap = h + size_t(min(t0 + ar, p.t - 1)) * p.d + ak;  // clamped rows: computed, never stored
  const device float* bp = w + size_t(e0 + be) * p.d + bk;
  simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8>(0.0f), c1 = c0;
  for (uint k0 = 0; k0 < p.d; k0 += 32) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    *(threadgroup float4*)(As + ar * LA + ak) = float4(*(const device half4*)(ap + k0));
    const float4 s0 = *(const device float4*)(scale + k0 + bk), s1 = *(const device float4*)(scale + k0 + bk + 4);
    *(threadgroup float4*)(Bs + be * LB + bk) = *(const device float4*)(bp + k0) * s0;
    *(threadgroup float4*)(Bs + be * LB + bk + 4) = *(const device float4*)(bp + k0 + 4) * s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < 32; kk += 8) {
      simdgroup_float8x8 a0, a1, b;
      simdgroup_load(a0, As + kk, LA);
      simdgroup_load(a1, As + 8 * LA + kk, LA);
      simdgroup_load(b, Bs + (8 * sg) * LB + kk, LB, ulong2(0, 0), true);  // B[k][e] = Bs[e][k]
      simdgroup_multiply_accumulate(c0, a0, b, c0);
      simdgroup_multiply_accumulate(c1, a1, b, c1);
    }
  }
  // C fragment lane layout: row fm, columns fn, fn + 1
  const short fm = lk_moe_fm(lane), fn = lk_moe_fn(lane);
  const uint ec = e0 + 8 * sg + fn;
  for (uint i = 0; i < 2; ++i) {
    const uint row = t0 + 8 * i + fm;
    if (row >= p.t) continue;
    const thread simdgroup_float8x8& c = i ? c1 : c0;
    raw[size_t(row) * p.e + ec] = c.thread_elements()[0];
    raw[size_t(row) * p.e + ec + 1] = c.thread_elements()[1];
  }
}
