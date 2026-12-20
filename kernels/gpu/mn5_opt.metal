// Mistral 5 Nano (NemoChonk-Nano-95B-A7B MXFP4 GGUF) optimized GPU kernels (docs/impl-notes/mn5-port-plan.md
// MN5.11-12). The basic kernels (mn5_basic.metal) stay as the correctness baseline. Dispatch: kernels/gpu/mn5_gpu.cpp;
// Python ops: python/lokinfer/ops/f16_gpu.py ("Mistral 5 Nano" section).
#include <metal_stdlib>
using namespace metal;

constant constexpr uint MN5O_D = 3072, MN5O_E = 512, MN5O_K = 10;

// ---- wide-residual read with two outputs ---------------------------------------------------------------------------
// y16[t] = half(rms(sum_s r[s] x_s[t]) * w) and y32[t] = the same row in f32 (the router input: its logits are
// compared across 512 experts, where f16 rounding of the input turns near-ties into flips). One threadgroup (256) / t.
struct LkMn5Read2Params {
  uint t;
  float eps;
};
kernel void lk_mn5_hc_read2(const device float* s [[buffer(0)]], const device float* r [[buffer(1)]],
                            const device float* w [[buffer(2)]], device half* y16 [[buffer(3)]],
                            device float* y32 [[buffer(4)]], constant LkMn5Read2Params& p [[buffer(5)]],
                            uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  const size_t plane = size_t(p.t) * MN5O_D;
  const device float4* x0 = reinterpret_cast<const device float4*>(s + size_t(row) * MN5O_D);
  const device float4* x1 = reinterpret_cast<const device float4*>(s + plane + size_t(row) * MN5O_D);
  const device float4* x2 = reinterpret_cast<const device float4*>(s + 2 * plane + size_t(row) * MN5O_D);
  const float r0 = r[0], r1 = r[1], r2 = r[2];
  constexpr uint N4 = MN5O_D / 4, PER = N4 / 256;  // 3 float4 per thread
  float4 v[PER];
  float acc = 0.0f;
  for (uint i = 0; i < PER; ++i) {
    const uint c = tid + i * 256;
    v[i] = r0 * x0[c] + r1 * x1[c] + r2 * x2[c];
    acc += dot(v[i], v[i]);
  }
  acc = simd_sum(acc);
  if (lane == 0) part[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint i = 0; i < 8; ++i) tot += part[i];
  const float inv = rsqrt(tot / float(MN5O_D) + p.eps);
  const device float4* w4 = reinterpret_cast<const device float4*>(w);
  device half4* o16 = reinterpret_cast<device half4*>(y16 + size_t(row) * MN5O_D);
  device float4* o32 = reinterpret_cast<device float4*>(y32 + size_t(row) * MN5O_D);
  for (uint i = 0; i < PER; ++i) {
    const uint c = tid + i * 256;
    const float4 o = v[i] * inv * w4[c];
    o16[c] = half4(o);
    o32[c] = o;
  }
}

// ---- router logits: l[t, e] = x[t] . W[e] (f32) --------------------------------------------------------------------
struct LkMn5LogitsParams {
  uint t;
};
// Few tokens (T <= 8): one simdgroup per expert row, 8 rows per threadgroup (64 threadgroups), every token of the call
// against the row while it streams in (float4 loads, coalesced across the lanes).
kernel void lk_mn5_router_logits_gemv(const device float* x [[buffer(0)]], const device float* W [[buffer(1)]],
                                      device float* l [[buffer(2)]], constant LkMn5LogitsParams& p [[buffer(3)]],
                                      uint tg [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint N4 = MN5O_D / 4;
  const uint e = tg * 8 + sg;
  const device float4* w4 = reinterpret_cast<const device float4*>(W + size_t(e) * MN5O_D);
  const device float4* x4 = reinterpret_cast<const device float4*>(x);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (uint c = lane; c < N4; c += 32) {
    const float4 wv = w4[c];
    for (uint t = 0; t < 8; ++t)
      if (t < p.t) acc[t] += dot(wv, x4[t * N4 + c]);
  }
  for (uint t = 0; t < 8; ++t) {
    if (t < p.t) {
      const float v = simd_sum(acc[t]);
      if (lane == 0) l[t * MN5O_E + e] = v;
    }
  }
}

// Many tokens: 32 tokens x 32 experts per threadgroup (4 simdgroups, 16 x 16 each = 2 x 2 float 8x8 MMA tiles), K in
// steps of 32 through threadgroup memory. Rows past T load as zeros; the store goes through threadgroup memory so
// partial tiles never write past T.
kernel void lk_mn5_router_logits_mma(const device float* x [[buffer(0)]], const device float* W [[buffer(1)]],
                                     device float* l [[buffer(2)]], constant LkMn5LogitsParams& p [[buffer(3)]],
                                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BM = 32, BN = 32, BK = 32, LD = BK + 4;
  threadgroup float As[BM * LD];
  threadgroup float Bs[BN * LD];
  const uint m0 = tg.y * BM, n0 = tg.x * BN;
  const uint sm = sg / 2, sn = sg % 2;
  simdgroup_float8x8 acc[2][2];
  for (uint i = 0; i < 2; ++i)
    for (uint j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  // loader: 128 threads, each 2 float4 of A and of B per K step (row = idx / 8, col4 = idx % 8)
  for (uint k0 = 0; k0 < MN5O_D; k0 += BK) {
    for (uint h = 0; h < 2; ++h) {
      const uint idx = tid + h * 128, row = idx / 8, c4 = idx % 8;
      const uint m = m0 + row;
      const float4 a = m < p.t ? *reinterpret_cast<const device float4*>(x + size_t(m) * MN5O_D + k0 + c4 * 4)
                               : float4(0.0f);
      const float4 b = *reinterpret_cast<const device float4*>(W + size_t(n0 + row) * MN5O_D + k0 + c4 * 4);
      for (uint q = 0; q < 4; ++q) {
        As[row * LD + c4 * 4 + q] = a[q];
        Bs[row * LD + c4 * 4 + q] = b[q];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 8) {
      simdgroup_float8x8 af[2], bf[2];
      for (uint i = 0; i < 2; ++i) simdgroup_load(af[i], As + (sm * 16 + i * 8) * LD + kk, LD);
      for (uint j = 0; j < 2; ++j) simdgroup_load(bf[j], Bs + (sn * 16 + j * 8) * LD + kk, LD, 0, true);
      for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // stage the 32 x 32 tile in As (LD stride) and write the rows < T
  for (uint i = 0; i < 2; ++i)
    for (uint j = 0; j < 2; ++j) simdgroup_store(acc[i][j], As + (sm * 16 + i * 8) * LD + sn * 16 + j * 8, LD);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < BM * BN; idx += 128) {
    const uint row = idx / BN, col = idx % BN;
    if (m0 + row < p.t) l[size_t(m0 + row) * MN5O_E + n0 + col] = As[row * LD + col];
  }
}

// ---- router top-k: one simdgroup per token ---------------------------------------------------------------------------
// p = sigmoid(l), the 10 best of p + bias (ties: lower id), weights = p / sum * scale. Lane j holds experts
// j, j + 32, ... (16 each); 10 rounds of a simd max. Same selection order and sum order as lk_mn5_router.
struct LkMn5TopkParams {
  uint t;
  float scale;
};
kernel void lk_mn5_router_topk(const device float* l [[buffer(0)]], const device float* bias [[buffer(1)]],
                               device int* ids [[buffer(2)]], device float* wts [[buffer(3)]],
                               constant LkMn5TopkParams& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tg * 4 + sg;
  if (t >= p.t) return;
  constexpr uint J = MN5O_E / 32;
  float v[J], pr[J];
  for (uint j = 0; j < J; ++j) {
    const uint e = lane + 32 * j;
    pr[j] = 1.0f / (1.0f + precise::exp(-l[size_t(t) * MN5O_E + e]));
    v[j] = pr[j] + bias[e];
  }
  int chosen[MN5O_K];
  float prob[MN5O_K];
  for (uint k = 0; k < MN5O_K; ++k) {
    float bv = v[0], bp = pr[0];
    uint bj = 0;
    for (uint j = 1; j < J; ++j) {
      if (v[j] > bv) {  // strict: the lower j (= lower id) wins a tie within the lane
        bv = v[j];
        bp = pr[j];
        bj = j;
      }
    }
    const float m = simd_max(bv);
    const uint cand = bv == m ? lane + 32 * bj : 0xffffffffu;
    const uint win = simd_min(cand);
    const uint owner = win % 32;
    prob[k] = simd_shuffle(bp, owner);
    chosen[k] = int(win);
    if (lane == owner) {
      for (uint j = 0; j < J; ++j)
        if (j == win / 32) v[j] = -INFINITY;
    }
  }
  if (lane == 0) {
    float sum = 0.0f;
    for (uint k = 0; k < MN5O_K; ++k) sum += prob[k];
    for (uint k = 0; k < MN5O_K; ++k) {
      ids[t * MN5O_K + k] = chosen[k];
      wts[t * MN5O_K + k] = prob[k] / sum * p.scale;
    }
  }
}
