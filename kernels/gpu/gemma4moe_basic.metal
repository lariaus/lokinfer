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

// ---- top k per row: one simdgroup per row (E <= 256: E / 32 logits per lane), k rounds of a butterfly argmax
// (value desc, then the lowest index), NaN as -inf; weights = softmax over the k logits x pes[id]. Grid (ceil(T / 4))
// threadgroups of 128 (4 rows each).
struct LkMoeTopkParams {
  uint t, e, k;
};
kernel void lk_moe_topk(const device float* logits [[buffer(0)]], const device float* pes [[buffer(1)]],
                        device int* ids [[buffer(2)]], device float* wts [[buffer(3)]],
                        constant LkMoeTopkParams& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tg * 4 + sg;
  if (t >= p.t) return;
  const uint per = p.e / 32;  // host: E % 32 == 0, E <= 256
  float v[8];
  for (uint j = 0; j < 8; ++j) {
    const float x = j < per ? logits[size_t(t) * p.e + lane + 32 * j] : -INFINITY;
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
