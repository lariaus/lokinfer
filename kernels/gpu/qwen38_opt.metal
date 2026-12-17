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

// ---- Gated DeltaNet recurrence, opt (2026-12-17). Tried first and deleted (diary 23:30-23:51): a threadgroup-staged
// kernel (C tokens of q / k / v / gates in threadgroup memory, 4 lanes per row): 1.7-2.3x MLX, ALU-bound (87 %) at
// 17 % F32 use; register pacing (simdgroup_barrier), half staging and tree sums each made it slower.
struct LkQ38RecOptParams {
  uint t, hk, hv, fresh;  // fresh: pos == 0 (read on the host)
};

// ---- Gated DeltaNet recurrence v3 (2026-12-17, after the staged kernel measured ALU-bound at 17 % F32 use with
// threadgroup loads at 7.7 %: no staging, no barriers). Two kernels:
//  lk_q38_gdn_prep: per token the q / k L2-norm scales (sc f32[T, 2 HK]: q heads (x 1 / sqrt(DK)) then k heads) and the
//    gates (g f32[T, 2 HV]: beta then decay), once per (token, head). Grid (T, 2 HK + 1) simdgroups: unit < 2 HK = one
//    head's sum of squares (4 values per lane), unit 2 HK = the HV gates (lanes over heads).
//  lk_q38_gdn_rec_v3: 4 lanes per state row, 8 rows per simdgroup, each lane 32 contiguous state floats; per token it
//    reads its 32 raw half q / k values from y (the conv output: the basic kernel's float(q) exactly), v, the scales and
//    gates; (decay s) . (ks k) = decay ks (s . k), s = decay s + k (ks delta), o = qs (s . q). Grid (DV / (8 NSG), HV).
struct LkQ38PrepParams {
  uint t, hk, hv;
};
[[kernel]] void lk_q38_gdn_prep(const device half* y [[buffer(0)]], const device half* b [[buffer(1)]],
                                const device half* a [[buffer(2)]], const device float* ssm_a [[buffer(3)]],
                                const device float* dt [[buffer(4)]], device float* sc [[buffer(5)]],
                                device float* g [[buffer(6)]], constant LkQ38PrepParams& p [[buffer(7)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint DK = 128, DV = 128;
  const uint t = tg.x, u = tg.y, width = 2 * p.hk * DK + p.hv * DV;
  if (u < 2 * p.hk) {
    const float4 v = float4(*reinterpret_cast<const device half4*>(y + size_t(t) * width + u * DK + 4 * lane));
    const float r = rsqrt(simd_sum(dot(v, v)) + 1e-6f);
    if (lane == 0) sc[size_t(t) * 2 * p.hk + u] = u < p.hk ? r * rsqrt(float(DK)) : r;
    return;
  }
  for (uint h = lane; h < p.hv; h += 32) {
    const float bt = float(b[size_t(t) * p.hv + h]), at = float(a[size_t(t) * p.hv + h]) + dt[h];
    g[size_t(t) * 2 * p.hv + h] = 1.0f / (1.0f + precise::exp(-bt));
    const float sp = at > 20.0f ? at : precise::log(1.0f + precise::exp(at));  // torch softplus (threshold 20)
    g[size_t(t) * 2 * p.hv + p.hv + h] = precise::exp(sp * ssm_a[h]);
  }
}
template <uint NSG>
[[kernel]] void lk_q38_gdn_rec_v3(const device half* y [[buffer(0)]], const device float* sc [[buffer(1)]],
                                  const device float* g [[buffer(2)]], device float* st [[buffer(3)]],
                                  device float* out [[buffer(4)]], constant LkQ38RecOptParams& p [[buffer(5)]],
                                  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint DK = 128, DV = 128;
  const uint h = tg.y, kh = h % p.hk, row = (tg.x * NSG + sg) * 8 + lane / 4, l4 = lane % 4;
  const uint width = 2 * p.hk * DK + p.hv * DV;
  device float4* srow = reinterpret_cast<device float4*>(st + (size_t(h) * DV + row) * DK) + 8 * l4;
  float4 s[8];
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < 8; ++i) s[i] = p.fresh != 0 ? float4(0.0f) : srow[i];
  const device half4* qp = reinterpret_cast<const device half4*>(y + kh * DK) + 8 * l4;
  const device half4* kp = reinterpret_cast<const device half4*>(y + (p.hk + kh) * DK) + 8 * l4;
  const device half* vp = y + 2 * p.hk * DK + h * DV + row;
  const device float* scq = sc + kh;
  const device float* gb = g + h;
  device float* op = out + h * DV + row;
  for (uint t = 0; t < p.t; ++t) {
    const float qs = scq[0], ks = scq[p.hk], beta = gb[0], dec = gb[p.hv], v = float(vp[0]);
    float4 k[8];
    float pp[8];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 8; ++i) {
      k[i] = float4(kp[i]);
      pp[i] = dot(s[i], k[i]);
    }
    float kvm = (((pp[0] + pp[1]) + (pp[2] + pp[3])) + ((pp[4] + pp[5]) + (pp[6] + pp[7]))) * (dec * ks);
    kvm += simd_shuffle_xor(kvm, 1);
    kvm += simd_shuffle_xor(kvm, 2);
    const float kd = ks * (beta * (v - kvm));
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 8; ++i) {
      s[i] = fma(s[i], float4(dec), k[i] * kd);
      pp[i] = dot(s[i], float4(qp[i]));
    }
    float o = (((pp[0] + pp[1]) + (pp[2] + pp[3])) + ((pp[4] + pp[5]) + (pp[6] + pp[7]))) * qs;
    o += simd_shuffle_xor(o, 1);
    o += simd_shuffle_xor(o, 2);
    if (l4 == 0) op[0] = o;
    qp += width / 4;
    kp += width / 4;
    vp += width;
    scq += 2 * p.hk;
    gb += 2 * p.hv;
    op += p.hv * DV;
  }
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < 8; ++i) srow[i] = s[i];
}
template [[host_name("lk_q38_gdn_rec_v3_1")]] [[kernel]] decltype(lk_q38_gdn_rec_v3<1>) lk_q38_gdn_rec_v3<1>;
template [[host_name("lk_q38_gdn_rec_v3_2")]] [[kernel]] decltype(lk_q38_gdn_rec_v3<2>) lk_q38_gdn_rec_v3<2>;
template [[host_name("lk_q38_gdn_rec_v3_4")]] [[kernel]] decltype(lk_q38_gdn_rec_v3<4>) lk_q38_gdn_rec_v3<4>;

// ---- Gated DeltaNet decode (T = 1) in two dispatches (2026-12-17: the 4-dispatch path cost 90 us per layer vs MLX 69,
// the kernels alone ~45 us):
//  lk_q38_gdn_dec_a: one threadgroup (128 threads) per (key head kh, channel group): the conv + SiLU of one group (q / k
//    of kh, or v of value head kh + m HK; each channel owned by one thread: the state shift needs no ordering), the q / k
//    norm scales of the half outputs (lk_q38_gdn_prep's values) or the value head's gates. (16 threadgroups walking 5
//    groups each: 30 us; 80 threadgroups: one load round.)
//  lk_q38_gdn_dec_b: one threadgroup (16 simdgroups = the 128 state rows) per value head: lk_q38_gdn_rec_v3's step,
//    then the head's gated RMSNorm (lk_q38_gated_norm) from threadgroup memory -> half out.
struct LkQ38DecParams {
  uint hk, hv, fresh;
  float eps;
};
[[kernel]] void lk_q38_gdn_dec_a(const device half* x [[buffer(0)]], const device float* w [[buffer(1)]],
                                 device half* cst [[buffer(2)]], const device half* b [[buffer(3)]],
                                 const device half* a [[buffer(4)]], const device float* ssm_a [[buffer(5)]],
                                 const device float* dt [[buffer(6)]], device half* y [[buffer(7)]],
                                 device float* sc [[buffer(8)]], device float* g [[buffer(9)]],
                                 constant LkQ38DecParams& p [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  // grid (HK, 2 + HV / HK): threadgroup (kh, m) = one 128-channel group: m 0 / 1 = q / k of key head kh (+ its norm
  // scale), m >= 2 = v of value head kh + (m - 2) HK (+ its gates); one channel per thread (one load round)
  constexpr uint DK = 128;
  threadgroup float red[4];
  const uint kh = tg.x, m = tg.y, C = (2 * p.hk + p.hv) * DK;
  const uint c = m < 2 ? (m * p.hk + kh) * DK + tid : (2 * p.hk + kh + (m - 2) * p.hk) * DK + tid;
  const bool fresh = p.fresh != 0;
  const half h0 = fresh ? half(0) : cst[c], h1 = fresh ? half(0) : cst[C + c], h2 = fresh ? half(0) : cst[2 * C + c];
  const half xt = x[c];
  const float4 wc = *reinterpret_cast<const device float4*>(w + 4 * size_t(c));
  // explicit fma chain: the same bits in every conv kernel (lk_q38_gdn_conv, lk_q38_gdn_dec_a; contraction is per kernel)
  const float s = fma(wc.w, float(xt), fma(wc.z, float(h2), fma(wc.y, float(h1), wc.x * float(h0))));
  const half yv = half(s / (1.0f + precise::exp(-s)));
  y[c] = yv;
  cst[c] = h1;
  cst[C + c] = h2;
  cst[2 * C + c] = xt;
  if (m < 2) {
    const float f = float(yv), ss = simd_sum(f * f);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      // lk_q38_gdn_prep's sums run over 4 values per lane then simd_sum: another order of the same float sum
      const float r = rsqrt(((red[0] + red[1]) + (red[2] + red[3])) + 1e-6f);
      sc[m * p.hk + kh] = m == 0 ? r * rsqrt(float(DK)) : r;
    }
  } else if (tid == 0) {
    const uint h = kh + (m - 2) * p.hk;
    const float bt = float(b[h]), at = float(a[h]) + dt[h];
    g[h] = 1.0f / (1.0f + precise::exp(-bt));
    const float sp = at > 20.0f ? at : precise::log(1.0f + precise::exp(at));  // torch softplus (threshold 20)
    g[p.hv + h] = precise::exp(sp * ssm_a[h]);
  }
}
[[kernel]] void lk_q38_gdn_dec_b(const device half* y [[buffer(0)]], const device float* sc [[buffer(1)]],
                                 const device float* g [[buffer(2)]], device float* st [[buffer(3)]],
                                 const device half* z [[buffer(4)]], const device float* nw [[buffer(5)]],
                                 device half* out [[buffer(6)]], constant LkQ38DecParams& p [[buffer(7)]],
                                 uint h [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint DK = 128, DV = 128;
  threadgroup float to[DV];
  const uint kh = h % p.hk, row = sg * 8 + lane / 4, l4 = lane % 4;
  device float4* srow = reinterpret_cast<device float4*>(st + (size_t(h) * DV + row) * DK) + 8 * l4;
  const device half4* qp = reinterpret_cast<const device half4*>(y + kh * DK) + 8 * l4;
  const device half4* kp = reinterpret_cast<const device half4*>(y + (p.hk + kh) * DK) + 8 * l4;
  const float qs = sc[kh], ks = sc[p.hk + kh], beta = g[h], dec = g[p.hv + h];
  const float v = float(y[2 * p.hk * DK + h * DV + row]);
  float4 s[8];
  float pp[8];
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < 8; ++i) {
    s[i] = p.fresh != 0 ? float4(0.0f) : srow[i];
    pp[i] = dot(s[i], float4(kp[i]));
  }
  float kvm = (((pp[0] + pp[1]) + (pp[2] + pp[3])) + ((pp[4] + pp[5]) + (pp[6] + pp[7]))) * (dec * ks);
  kvm += simd_shuffle_xor(kvm, 1);
  kvm += simd_shuffle_xor(kvm, 2);
  const float kd = ks * (beta * (v - kvm));
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < 8; ++i) {
    s[i] = fma(s[i], float4(dec), float4(kp[i]) * kd);  // k re-read (cache): fewer registers
    pp[i] = dot(s[i], float4(qp[i]));
    srow[i] = s[i];
  }
  float o = (((pp[0] + pp[1]) + (pp[2] + pp[3])) + ((pp[4] + pp[5]) + (pp[6] + pp[7]))) * qs;
  o += simd_shuffle_xor(o, 1);
  o += simd_shuffle_xor(o, 2);
  if (l4 == 0) to[row] = o;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  const float4 ov = *reinterpret_cast<const threadgroup float4*>(to + 4 * lane);
  const float r = rsqrt(simd_sum(dot(ov, ov)) / 128.0f + p.eps);
  const float4 zz = float4(*reinterpret_cast<const device half4*>(z + h * DV + 4 * lane));
  const float4 gw = *reinterpret_cast<const device float4*>(nw + 4 * lane);
  const float4 sz = zz / (1.0f + precise::exp(-zz));
  *reinterpret_cast<device half4*>(out + h * DV + 4 * lane) = half4(ov * r * gw * sz);
}
