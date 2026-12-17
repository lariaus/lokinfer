// Qwen3.8 27B optimized GPU kernels that have no counterpart in the shared quantized families (f16_fused.metal):
// the IQ4 (IQ4_NL / IQ4_XS) decode GEMV. Host side: kernels/gpu/qwen38_gpu.cpp; Python ops: python/lokinfer/ops/
// f16_gpu.py ("Qwen3.8" section). docs/impl-notes/qwen38-27b-port-plan.md, diary qwen38-27b-q5km-mac-gpu.md.
#include <metal_stdlib>
using namespace metal;

// ---- IQ4 GEMV (M = 1): out[n] = sum_k x[k] w[n, k] (+ res[n]), w = s[n, k / 32] kvalues_iq4nl[q[n, k]] -------------
// q u8[N, K / 2] codebook indices in pair order (byte j = values 2 j (low nibble), 2 j + 1), s f32[N, K / 32] (exact).
// Decode: a 256-entry threadgroup table of half2 (kv[b & 15], kv[b >> 4]) indexed by a whole byte: one table read per
// two weights, the f32 fma reads the halves for free (codebook values are small integers: exact in half). No integer
// -> float converts, no shifts: 8 byte reads + 8 table reads + 16 fma per row per lane step of 16 values.
// Lanes: each lane owns 16 consecutive values per step (half a 32-group: one scale), NSG simdgroups split K, NR rows
// per threadgroup; per-row partial sums reduced by simd_sum, then across simdgroups in threadgroup memory.
constant half kLkIq4h[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

struct LkIq4GemvParams {
  uint n, k, has_res;
};

template <uint NSG, uint NR>
[[kernel]] void lk_iq4_gemv(const device half* x [[buffer(0)]], const device uchar* q [[buffer(1)]],
                            const device float* s [[buffer(2)]], device half* out [[buffer(3)]],
                            const device half* res [[buffer(4)]], constant LkIq4GemvParams& p [[buffer(5)]],
                            uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half2 tab[256];
  threadgroup float red[NR * NSG];
  for (uint i = tid; i < 256; i += NSG * 32) tab[i] = half2(kLkIq4h[i & 15u], kLkIq4h[i >> 4]);
  const uint n = p.n, k = p.k, row0 = tg * NR;
  uint rows[NR];
  float acc[NR];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) {
    rows[r] = min(row0 + r, n - 1);  // clamped: duplicates past N are computed, never stored
    acc[r] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k0 = (uint(sg) * 32 + lane) * 16; k0 < k; k0 += NSG * 512) {
    const device half4* xv = reinterpret_cast<const device half4*>(x + k0);
    const half4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
    const float2 xp[8] = {float2(x0.xy), float2(x0.zw), float2(x1.xy), float2(x1.zw),
                          float2(x2.xy), float2(x2.zw), float2(x3.xy), float2(x3.zw)};
    uint2 w[NR];
    float sc[NR];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NR; ++r) {
      w[r] = *reinterpret_cast<const device uint2*>(q + size_t(rows[r]) * (k / 2) + k0 / 2);
      sc[r] = s[size_t(rows[r]) * (k / 32) + k0 / 32];
    }
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NR; ++r) {
      const uchar4 a = as_type<uchar4>(w[r].x), b = as_type<uchar4>(w[r].y);
      float2 d = xp[0] * float2(tab[a.x]);
      d = fma(xp[1], float2(tab[a.y]), d);
      d = fma(xp[2], float2(tab[a.z]), d);
      d = fma(xp[3], float2(tab[a.w]), d);
      d = fma(xp[4], float2(tab[b.x]), d);
      d = fma(xp[5], float2(tab[b.y]), d);
      d = fma(xp[6], float2(tab[b.z]), d);
      d = fma(xp[7], float2(tab[b.w]), d);
      acc[r] = fma(sc[r], d.x + d.y, acc[r]);
    }
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NR; ++r) {
    const float v = simd_sum(acc[r]);
    if (lane == 0) red[r * NSG + sg] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < NR) {
    const uint row = row0 + tid;
    if (row < n) {
      float v = 0.0f;
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < NSG; ++i) v += red[tid * NSG + i];
      if (p.has_res) v += float(res[row]);
      out[row] = half(v);
    }
  }
}

#define LK_IQ4_GEMV(NSG, NR)                                                                                          \
  template [[host_name("lk_iq4_gemv_" #NSG "x" #NR)]] [[kernel]] void lk_iq4_gemv<NSG, NR>(                           \
      const device half*, const device uchar*, const device float*, device half*, const device half*,               \
      constant LkIq4GemvParams&, uint, ushort, ushort, ushort);
LK_IQ4_GEMV(4, 4)
LK_IQ4_GEMV(4, 2)
LK_IQ4_GEMV(8, 2)
LK_IQ4_GEMV(8, 1)
LK_IQ4_GEMV(2, 4)
LK_IQ4_GEMV(4, 8)
