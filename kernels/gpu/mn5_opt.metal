// Mistral 5 Nano (NemoChonk-Nano-95B-A7B MXFP4 GGUF) optimized GPU kernels (docs/impl-notes/mn5-port-plan.md
// MN5.11-12). The basic kernels (mn5_basic.metal) stay as the correctness baseline. Dispatch: kernels/gpu/mn5_gpu.cpp;
// Python ops: python/lokinfer/ops/f16_gpu.py ("Mistral 5 Nano" section).
#include <metal_stdlib>

#include "lk_mma.h"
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
  uint s;   // K slices (grid z): slice z sums K range [z D / s, (z + 1) D / s) into columns z * 512 + e
  uint ld;  // logits row stride (512 * the op's slice capacity)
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
      if (lane == 0) l[t * p.ld + e] = v;
    }
  }
}

// Many tokens: 32 tokens x 32 experts per threadgroup (8 simdgroups, 16 x 8 each = 2 x 1 float 8x8 MMA tiles: more
// simdgroups hid the load latency best), K in steps of 32 through threadgroup memory. Rows past T load as zeros; the
// store goes through threadgroup memory so partial tiles never write past T.
template <uint BM, uint BN, uint SM, uint SN, uint BK, typename TT = float>
kernel void lk_mn5_router_logits_mma(const device float* x [[buffer(0)]], const device float* W [[buffer(1)]],
                                     device float* l [[buffer(2)]], constant LkMn5LogitsParams& p [[buffer(3)]],
                                     uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint kb = tg.z * (MN5O_D / p.s), ke = kb + MN5O_D / p.s;
  // SM x SN simdgroups, each (BM / SM) x (BN / SN) = FM x FN float fragments; K in steps of BK through threadgroup
  constexpr uint LD = BK + 4, NTH = 32 * SM * SN, C4 = BK / 4, FM = BM / SM / 8, FN = BN / SN / 8, LO = BN + 4;
  constexpr bool F32 = is_same<TT, float>::value;  // half tiles: the f32 output staging needs its own buffer
  threadgroup float Os[F32 ? 1 : BM * LO];
  threadgroup TT As[BM * (LD > LO ? LD : LO)];
  threadgroup TT Bs[BN * LD];
  const uint m0 = tg.y * BM, n0 = tg.x * BN;
  const uint sm = sg / SN, sn = sg % SN;
  simdgroup_float8x8 acc[FM][FN];
  for (uint i = 0; i < FM; ++i)
    for (uint j = 0; j < FN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (uint k0 = kb; k0 < ke; k0 += BK) {  // loader: float4s (row = idx / C4, col4 = idx % C4)
    for (uint idx = tid; idx < BM * C4; idx += NTH) {
      const uint row = idx / C4, c4 = idx % C4, m = m0 + row;
      *reinterpret_cast<threadgroup vec<TT, 4>*>(As + row * LD + c4 * 4) = vec<TT, 4>(
          m < p.t ? *reinterpret_cast<const device float4*>(x + size_t(m) * MN5O_D + k0 + c4 * 4) : float4(0.0f));
    }
    for (uint idx = tid; idx < BN * C4; idx += NTH) {
      const uint row = idx / C4, c4 = idx % C4;
      *reinterpret_cast<threadgroup vec<TT, 4>*>(Bs + row * LD + c4 * 4) =
          vec<TT, 4>(*reinterpret_cast<const device float4*>(W + size_t(n0 + row) * MN5O_D + k0 + c4 * 4));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 8) {
      simdgroup_matrix<TT, 8, 8> af[FM], bf[FN];
      for (uint i = 0; i < FM; ++i) simdgroup_load(af[i], As + (sm * (BM / SM) + i * 8) * LD + kk, LD);
      for (uint j = 0; j < FN; ++j) simdgroup_load(bf[j], Bs + (sn * (BN / SN) + j * 8) * LD + kk, LD, 0, true);
      for (uint i = 0; i < FM; ++i)
        for (uint j = 0; j < FN; ++j) simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* O = F32 ? reinterpret_cast<threadgroup float*>(As) : Os;
  // write through threadgroup memory (As) so partial tiles never write past T
  for (uint i = 0; i < FM; ++i)
    for (uint j = 0; j < FN; ++j)
      simdgroup_store(acc[i][j], O + (sm * (BM / SM) + i * 8) * LO + sn * (BN / SN) + j * 8, LO);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < BM * BN; idx += NTH) {
    const uint row = idx / BN, col = idx % BN;
    if (m0 + row < p.t) l[size_t(m0 + row) * p.ld + tg.z * MN5O_E + n0 + col] = O[row * LO + col];
  }
}
#define LK_MN5_LOGITS(BM, BN, SM, SN, BK, TT)                                                                         \
  template [[host_name("lk_mn5_router_logits_mma_" #BM "_" #BN "_" #SM "_" #SN "_" #BK "_" #TT)]] kernel void       \
  lk_mn5_router_logits_mma<BM, BN, SM, SN, BK, TT>(const device float*, const device float*, device float*,              \
                                              constant LkMn5LogitsParams&, uint3, uint, uint);
// raced in one process 12-20 (logits us at T 512 / 1024): 32x32 2x4 BK32 358 / 662; 2x2 492 / 824 (the old
// kernel); 4x2 395 / 726; BK 16 / 64: 425 / 789, 527 / 883; 64x64 4x4 492 / 824; 64x32 4x4 434 / 790
// half tiles (f32 accumulate, the reference's own f32 x f32 tile precision) raced 12-20 in one process, router op us at
// T 512 / 1024: float 363.6 / 692.8, half 352.0 / 667.6; half 64x32 4x2 424 / 815, 64x64 4x2 518 / 1006, 32x64 2x4
// 451 / 868. Float 64x32 / 64x64 / 32x64 / 32x32 4x4 tiles also lost (413-490 / 762-1000).
LK_MN5_LOGITS(32, 32, 2, 4, 32, half)

// ---- router top-k: one simdgroup per token ---------------------------------------------------------------------------
// p = sigmoid(l), the 10 best of p + bias (ties: lower id), weights = p / sum * scale. Lane j holds experts
// j, j + 32, ... (16 each); 10 rounds of a simd max. Same selection order and sum order as lk_mn5_router.
struct LkMn5TopkParams {
  uint t;
  float scale;
  uint s;   // logits K slices to sum (router logits split K)
  uint ld;  // logits row stride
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
    float lv = 0.0f;
    for (uint z = 0; z < p.s; ++z) lv += l[size_t(t) * p.ld + z * MN5O_E + e];
    pr[j] = 1.0f / (1.0f + exp(-lv));  // fast exp: sigmoid rel err ~1e-7 (12-20: precise was a large share of top-k)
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

// ---- routed experts, few tokens (decode) ---------------------------------------------------------------------------
// MXFP4 in lokinfer's layout: q byte i = elements 2i (low nibble) and 2i + 1 (high), one E8M0 byte per 32 elements.
// LUT-free decode: the 3 magnitude bits of an E2M1 code shifted into an f16 (exponent bits 10-11, mantissa bit 9) give
// the E2M1 value times 2^-14 (subnormal 0.5 included); the sign goes to bit 15. The 2^14 is folded into the block scale.
// Expert slot (models/mn5/fold.py): up.q [4096, 384] | up.s [4096, 24] | down.q [768, 2048] | down.s [768, 128].
constant constexpr uint MN5O_LAT = 768, MN5O_FF = 4096;
constant constexpr uint MN5O_UPQ = MN5O_FF * MN5O_LAT / 2, MN5O_UPS = MN5O_FF * MN5O_LAT / 32;
constant constexpr uint MN5O_DNQ = MN5O_LAT * MN5O_FF / 2, MN5O_DNS = MN5O_LAT * MN5O_FF / 32;
constant constexpr ulong MN5O_SLOT = MN5O_UPQ + MN5O_UPS + MN5O_DNQ + MN5O_DNS;

inline float2 lk_mn5_fp4x2(uint w) {  // the codes at bits 0-3 and 16-19 -> 2^-14 * E2M1
  return float2(as_type<half2>(((w & 0x00070007u) << 9) | ((w & 0x00080008u) << 12)));
}
// clamped squared ReLU relu(16 tanh(v / 16))^2 with one exp: only v > 0 survives the clamp, where
// tanh(y) = (1 - e) / (1 + e), e = exp(-2 y) in (0, 1] (no overflow; the result is f16). precise::tanh was half of the
// up kernel's instructions (prof-lokinfer lines, 12-20: 701 -> 303; experts vs MLX 0.721 -> 0.714 at T 512).
inline float lk_mn5_relu2c(float v) {
  const float e = exp(-v / 8.0f);
  const float c = v > 0.0f ? 16.0f * (1.0f - e) / (1.0f + e) : 0.0f;
  return c * c;
}
inline float lk_mn5_e8m0(uchar e) { return as_type<float>(uint(e) << 23) * 16384.0f; }

// 16 elements (8 bytes) of one row against x[0..15] -> the dot without the block scale
template <typename X>
inline float lk_mn5_hb_dot(uint2 q, X x) {
  float acc = 0.0f;
  for (uint h = 0; h < 2; ++h) {
    const uint w = h == 0 ? q.x : q.y;
    const uint b = h * 8;
    acc += dot(lk_mn5_fp4x2(w), float2(x[b + 0], x[b + 4]));
    acc += dot(lk_mn5_fp4x2(w >> 4), float2(x[b + 1], x[b + 5]));
    acc += dot(lk_mn5_fp4x2(w >> 8), float2(x[b + 2], x[b + 6]));
    acc += dot(lk_mn5_fp4x2(w >> 12), float2(x[b + 3], x[b + 7]));
  }
  return acc;
}

// up + clamped relu^2: h[t, k, n] = half(relu2c(up_{slot[t, k]}[n] . z[t])). Grid (4096 / 16, T * 10), 256 threads:
// 2 rows per simdgroup = 96 half-blocks of 16 elements, 3 per lane.
kernel void lk_mn5_moe_up_dec(const device half* z [[buffer(0)]], const device uchar* pool [[buffer(1)]],
                              const device int* slots [[buffer(2)]], device half* h [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float xs[MN5O_LAT];
  const uint tk = tg.y, t = tk / MN5O_K;
  for (uint c = tid; c < MN5O_LAT; c += 256) xs[c] = float(z[size_t(t) * MN5O_LAT + c]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device uchar* slot = pool + ulong(slots[tk]) * MN5O_SLOT;
  const uint n0 = tg.x * 16 + sg * 2;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint i = 0; i < 3; ++i) {
    const uint hb = lane + 32 * i, r = hb / 48, hbi = hb % 48, n = n0 + r;
    const uint2 q = *reinterpret_cast<const device uint2*>(slot + size_t(n) * (MN5O_LAT / 2) + hbi * 8);
    const float sc = lk_mn5_e8m0(slot[MN5O_UPQ + size_t(n) * (MN5O_LAT / 32) + hbi / 2]);
    const float v = sc * lk_mn5_hb_dot(q, xs + hbi * 16);
    if (r == 0) acc0 += v; else acc1 += v;
  }
  acc0 = simd_sum(acc0);
  acc1 = simd_sum(acc1);
  if (lane < 2) {
    const float v = lane == 0 ? acc0 : acc1;
    h[size_t(tk) * MN5O_FF + n0 + lane] = half(lk_mn5_relu2c(v));
  }
}

// down + weighted sum over the 10 experts: y[t, j] = sum_k wts[t, k] down_{slot[t, k]}[j] . h[t, k]. Grid (768 / 8, T),
// 256 threads: one row per simdgroup, 256 half-blocks per expert row, 8 per lane.
kernel void lk_mn5_moe_down_dec(const device half* h [[buffer(0)]], const device uchar* pool [[buffer(1)]],
                                const device int* slots [[buffer(2)]], const device float* wts [[buffer(3)]],
                                device float* y [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tg.y, j = tg.x * 8 + sg;
  float acc = 0.0f;
  for (uint k = 0; k < MN5O_K; ++k) {
    const device uchar* slot = pool + ulong(slots[t * MN5O_K + k]) * MN5O_SLOT + MN5O_UPQ + MN5O_UPS;
    const device half* x = h + (size_t(t) * MN5O_K + k) * MN5O_FF;
    float part = 0.0f;
    for (uint i = 0; i < 8; ++i) {
      const uint hb = lane + 32 * i;
      const uint2 q = *reinterpret_cast<const device uint2*>(slot + size_t(j) * (MN5O_FF / 2) + hb * 8);
      const float sc = lk_mn5_e8m0(slot[MN5O_DNQ + size_t(j) * (MN5O_FF / 32) + hb / 2]);
      part += sc * lk_mn5_hb_dot(q, x + hb * 16);
    }
    acc += wts[t * MN5O_K + k] * part;
  }
  acc = simd_sum(acc);
  if (lane == 0) y[size_t(t) * MN5O_LAT + j] = acc;
}

// down partial per (t, k), unweighted: ys[t, k, j] = down_{slot[t, k]}[j] . h[t, k]; then lk_mn5_moe_combine sums
// wts[t, k] ys[t, k] in k order. Grid (768 / 8, T * 10), 256 threads, one row per simdgroup. The per-expert sums make
// a split of the experts over two dispatches exact (12-22, the reordered-experts plan); 10x the threadgroups of
// lk_mn5_moe_down_dec (96 at T = 1).
kernel void lk_mn5_moe_down_part_dec(const device half* h [[buffer(0)]], const device uchar* pool [[buffer(1)]],
                                     const device int* slots [[buffer(2)]], device float* ys [[buffer(3)]],
                                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  const uint tk = tg.y, j = tg.x * 8 + sg;
  const device uchar* slot = pool + ulong(slots[tk]) * MN5O_SLOT + MN5O_UPQ + MN5O_UPS;
  const device half* x = h + size_t(tk) * MN5O_FF;
  float part = 0.0f;
  for (uint i = 0; i < 8; ++i) {
    const uint hb = lane + 32 * i;
    const uint2 q = *reinterpret_cast<const device uint2*>(slot + size_t(j) * (MN5O_FF / 2) + hb * 8);
    const float sc = lk_mn5_e8m0(slot[MN5O_DNQ + size_t(j) * (MN5O_FF / 32) + hb / 2]);
    part += sc * lk_mn5_hb_dot(q, x + hb * 16);
  }
  part = simd_sum(part);
  if (lane == 0) ys[size_t(tk) * MN5O_LAT + j] = part;
}

// ---- routed experts, many tokens (prefill): rows grouped by expert ---------------------------------------------------
// map: the T * 10 routed rows -> per expert count (threadgroup atomics: a row's rank inside its expert is arbitrary,
// every row's result is independent of its tile neighbours, so outputs are deterministic), exclusive prefix sum,
// perm = rows sorted by expert, tiles = (expert, first sorted row, rows <= 16, the expert's pool slot), ntiles[0].
// One threadgroup of 1024.
struct LkMn5MapParams {
  uint n;
  int bm;  // rows per tile
};
kernel void lk_mn5_moe_map(const device int* ids [[buffer(0)]], const device int* slots [[buffer(1)]],
                           device int* rank [[buffer(2)]], device int* perm [[buffer(3)]], device int4* tiles [[buffer(4)]],
                           device int* ntiles [[buffer(5)]], constant LkMn5MapParams& p [[buffer(6)]],
                           uint lid [[thread_position_in_threadgroup]]) {
  constexpr uint NT = 1024;
  const int BM = p.bm;
  threadgroup atomic_int cnt[MN5O_E];
  threadgroup int off[MN5O_E + 1], toff[MN5O_E], eslot[MN5O_E];
  for (uint e = lid; e < MN5O_E; e += NT) atomic_store_explicit(&cnt[e], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = lid; i < p.n; i += NT) {
    const int id = ids[i];
    rank[i] = atomic_fetch_add_explicit(&cnt[id], 1, memory_order_relaxed);
    eslot[id] = slots[i];  // one slot per expert in a block: every writer stores the same value
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    int o = 0, to = 0;
    for (uint e = 0; e < MN5O_E; ++e) {
      const int c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
      off[e] = o;
      toff[e] = to;
      o += c;
      to += (c + BM - 1) / BM;
    }
    off[MN5O_E] = o;
    ntiles[0] = to;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = lid; e < MN5O_E; e += NT) {
    const int c = off[e + 1] - off[e];
    for (int j = 0; j * BM < c; ++j) tiles[toff[e] + j] = int4(int(e), off[e] + j * BM, min(BM, c - j * BM), eslot[e]);
  }
  for (uint i = lid; i < p.n; i += NT) perm[off[ids[i]] + rank[i]] = int(i);
}

// B tile loader for the steel MMA (lk_mma.h conventions): 64 rows (output columns) x 32 K of an MXFP4 matrix
// (q u8[N, K / 2], e u8[N, K / 32]) -> half [64][32 + 8]; 128 threads, 16 values (8 bytes, half a block) each.
// Exact: E2M1 x 2^(e - 127) is a normal half for the checkpoint's scales.
template <int BN, int NTH, int BK = 32>
struct LkMn5Mx4LoaderB {
  LKM_CONST int CPR = BK / 16;           // 16-value chunks (8 bytes, half a block) per row per K step
  LKM_CONST int NC = BN * CPR;           // chunks per K step
  LKM_CONST int NP = NC >= NTH ? NC / NTH : 1;  // chunks per thread (threads past NC idle)
  LKM_CONST int LDB = BK + 8;
  const device uchar* q;
  const device uchar* e;
  threadgroup half* dst;
  int k0;
  int K;
  float pre;  // power-of-two pre-scale so tiny E8M0 blocks stay representable in half (undone on the accumulator)
  METAL_FUNC LkMn5Mx4LoaderB(const device uchar* q_, const device uchar* e_, int row0, int K_, threadgroup half* Bs,
                             ushort sgi, ushort lane, float pre_) thread : k0(0), K(K_), pre(pre_) {
    const short tid = sgi * 32 + lane, ri = tid / CPR, cj = 16 * (tid % CPR);
    live = tid < NC;
    dst = Bs + ri * LDB + cj;
    q = q_ + size_t(row0 + ri) * (K / 2) + cj / 2;
    e = e_ + size_t(row0 + ri) * (K / 32) + cj / 32;
  }
  bool live;
  METAL_FUNC void load() thread {
    if (!live) return;
    LKM_UNROLL
    for (short j = 0; j < NP; ++j) {  // chunk tid + j * NTH = row ri + j * NTH / CPR
      const uint2 w = *reinterpret_cast<const device uint2*>(q + size_t(j * (NTH / CPR)) * (K / 2) + k0 / 2);
      const float s = lk_mn5_e8m0(e[size_t(j * (NTH / CPR)) * (K / 32) + k0 / 32]) * pre;
      threadgroup half* d = dst + j * (NTH / CPR) * LDB;
      LKM_UNROLL
      for (short h = 0; h < 2; ++h) {
        const uint v = h == 0 ? w.x : w.y;
        const float2 a = lk_mn5_fp4x2(v) * s, b = lk_mn5_fp4x2(v >> 4) * s;
        const float2 c = lk_mn5_fp4x2(v >> 8) * s, dd = lk_mn5_fp4x2(v >> 12) * s;
        *reinterpret_cast<threadgroup half4*>(d + h * 8) = half4(a.x, b.x, c.x, dd.x);
        *reinterpret_cast<threadgroup half4*>(d + h * 8 + 4) = half4(a.y, b.y, c.y, dd.y);
      }
    }
  }
  METAL_FUNC void next() thread { k0 += BK; }
  // split form (register prefetch): fetch() issues step k0's device loads into registers, store() dequantizes them
  uint2 wr[NP];
  uchar er[NP];
  METAL_FUNC void fetch() thread {
    if (!live) return;
    LKM_UNROLL
    for (short j = 0; j < NP; ++j) {
      wr[j] = *reinterpret_cast<const device uint2*>(q + size_t(j * (NTH / CPR)) * (K / 2) + k0 / 2);
      er[j] = e[size_t(j * (NTH / CPR)) * (K / 32) + k0 / 32];
    }
  }
  METAL_FUNC void store() thread {
    if (!live) return;
    LKM_UNROLL
    for (short j = 0; j < NP; ++j) {
      const float s = lk_mn5_e8m0(er[j]) * pre;
      threadgroup half* d = dst + j * (NTH / CPR) * LDB;
      LKM_UNROLL
      for (short h = 0; h < 2; ++h) {
        const uint v = h == 0 ? wr[j].x : wr[j].y;
        const float2 a = lk_mn5_fp4x2(v) * s, b = lk_mn5_fp4x2(v >> 4) * s;
        const float2 c = lk_mn5_fp4x2(v >> 8) * s, dd = lk_mn5_fp4x2(v >> 12) * s;
        *reinterpret_cast<threadgroup half4*>(d + h * 8) = half4(a.x, b.x, c.x, dd.x);
        *reinterpret_cast<threadgroup half4*>(d + h * 8 + 4) = half4(a.y, b.y, c.y, dd.y);
      }
    }
  }
};

// Grouped expert GEMM: one tile = up to BM routed rows of one expert x BN output columns (weight-stationary: the
// expert's rows are read once per tile). UP: A rows = z[perm[r] / 10] (K 768), out hs[r] = half(relu2c) in sorted
// order (f16[T * 10, 4096]); DOWN: A = hs (contiguous sorted rows, K 4096), out ys[perm[r]] f32 in row order
// (unweighted). WM x WN simdgroups; a simdgroup whose 8-row slab is all padding skips the MMA (8-row granularity:
// ~10 routed rows per expert at 512 rows padded to 16 before). Grid (N / BN, max tiles); tiles past ntiles exit;
// padded rows load zeros and are never stored.
// PF: register prefetch (step k + 1's device loads issued before step k's MMA)
template <bool UP, int BM, int BN, int WM, int WN, int BK = 32, bool PF = false>
[[kernel]] void lk_mn5_moe_grouped(
    const device half* A [[buffer(0)]], const device uchar* pool [[buffer(1)]], const device int* perm [[buffer(2)]],
    const device int4* tiles [[buffer(3)]], const device int* ntiles [[buffer(4)]], device half* H [[buffer(5)]],
    device float* Y [[buffer(6)]], uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr int NTH = WM * WN * 32, AC = BK / 4, AP = BM * AC >= NTH ? BM * AC / NTH : 1;  // A passes per thread
  constexpr int K = UP ? int(MN5O_LAT) : int(MN5O_FF), N = UP ? int(MN5O_FF) : int(MN5O_LAT);
  using gk = lkm::Gemm<half, half, BM, BN, BK, WM, WN, false, true, float>;
  constexpr int LDA = gk::lda_tgp;
  threadgroup half As[gk::tgp_mem_size_a];
  threadgroup half Bs[gk::tgp_mem_size_b];
  const int tile = int(tid.y);
  if (tile >= ntiles[0]) return;
  const int4 te = tiles[tile];
  const int r0 = te.y, rows = te.z, c0 = int(tid.x) * BN;
  const int t = int(sgi * 32 + lane), ar = t / AC, ac = (t % AC) * 4;  // A: BM rows x BK halves, 4 per thread per pass
  const device half* ap[AP];
  bool aok[AP];
  LKM_UNROLL
  for (int u = 0; u < AP; ++u) {
    const int r = ar + u * (NTH / AC);
    aok[u] = r < rows && r < BM;
    ap[u] = A + size_t(aok[u] ? (UP ? perm[r0 + r] / int(MN5O_K) : r0 + r) : 0) * K + ac;
  }
  const device uchar* base = pool + ulong(te.w) * MN5O_SLOT + (UP ? 0 : MN5O_UPQ + MN5O_UPS);
  thread LkMn5Mx4LoaderB<BN, NTH, BK> lb(base, base + (UP ? MN5O_UPQ : MN5O_DNQ), c0, K, Bs, sgi, lane, UP ? 65536.0f : 1.0f);
  thread typename gk::mma_t acc(sgi, lane);
  auto loadA = [&](int k0, threadgroup half* Ab) {
    LKM_UNROLL
    for (int u = 0; u < AP; ++u)
      if (ar + u * (NTH / AC) < BM)  // threads past the tile idle
        *reinterpret_cast<threadgroup half4*>(Ab + (ar + u * (NTH / AC)) * LDA + ac) =
            aok[u] ? *reinterpret_cast<const device half4*>(ap[u] + k0) : half4(0.0h);
  };
  const bool live = int(sgi / WN) * 8 < rows;  // simdgroups whose rows are all padding skip the MMA
  if (PF) {  // register prefetch: step k + 1's device loads are in flight during step k's MMA
    half4 ar_[AP];
    auto fetchA = [&](int k0) {
      LKM_UNROLL
      for (int u = 0; u < AP; ++u) ar_[u] = aok[u] ? *reinterpret_cast<const device half4*>(ap[u] + k0) : half4(0.0h);
    };
    fetchA(0);
    lb.fetch();
    for (int k0 = 0; k0 < K; k0 += BK) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      LKM_UNROLL
      for (int u = 0; u < AP; ++u)
        if (ar + u * (NTH / AC) < BM) *reinterpret_cast<threadgroup half4*>(As + (ar + u * (NTH / AC)) * LDA + ac) = ar_[u];
      lb.store();
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (k0 + BK < K) {
        lb.next();
        fetchA(k0 + BK);
        lb.fetch();
      }
      if (live) acc.mma(As, Bs);
    }
  } else {
    for (int k0 = 0; k0 < K; k0 += BK) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loadA(k0, As);
      lb.load();
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live) acc.mma(As, Bs);
      lb.next();
    }
  }
  LKM_UNROLL
  for (short i = 0; i < gk::mma_t::TM; ++i) {
    const int r = acc.sm + i * gk::mma_t::TM_stride;
    if (r >= rows) continue;
    LKM_UNROLL
    for (short j = 0; j < gk::mma_t::TN; ++j) {
      const float2 v = float2(acc.Ctile.frag_at(i, j)) * (UP ? 1.0f / 65536.0f : 1.0f);
      const int c = c0 + acc.sn + j * gk::mma_t::TN_stride;
      if (UP) {
        *reinterpret_cast<device half2*>(H + size_t(r0 + r) * N + c) = half2(lk_mn5_relu2c(v.x), lk_mn5_relu2c(v.y));
      } else {
        *reinterpret_cast<device float2*>(Y + size_t(perm[r0 + r]) * N + c) = float2(v.x, v.y);
      }
    }
  }
}
#define LK_MN5_GROUPED(BM, BN, WM, WN, BK)                                                                            \
  template [[host_name("lk_mn5_moe_grouped_up_" #BM "_" #BN "_" #WM "_" #WN "_" #BK)]] [[kernel]] void              \
  lk_mn5_moe_grouped<true, BM, BN, WM, WN, BK>(const device half*, const device uchar*, const device int*,                  \
                                       const device int4*, const device int*, device half*, device float*, uint,     \
                                       uint, uint3);                                                                 \
  template [[host_name("lk_mn5_moe_grouped_down_" #BM "_" #BN "_" #WM "_" #WN "_" #BK)]] [[kernel]] void            \
  lk_mn5_moe_grouped<false, BM, BN, WM, WN, BK>(const device half*, const device uchar*, const device int*,                 \
                                        const device int4*, const device int*, device half*, device float*, uint,    \
                                        uint, uint3);
#define LK_MN5_GROUPED_PF(BM, BN, WM, WN, BK)                                                                            \
  template [[host_name("lk_mn5_moe_grouped_up_" #BM "_" #BN "_" #WM "_" #WN "_" #BK "_pf")]] [[kernel]] void              \
  lk_mn5_moe_grouped<true, BM, BN, WM, WN, BK, true>(const device half*, const device uchar*, const device int*,                  \
                                       const device int4*, const device int*, device half*, device float*, uint,     \
                                       uint, uint3);                                                                 \
  template [[host_name("lk_mn5_moe_grouped_down_" #BM "_" #BN "_" #WM "_" #WN "_" #BK "_pf")]] [[kernel]] void            \
  lk_mn5_moe_grouped<false, BM, BN, WM, WN, BK, true>(const device half*, const device uchar*, const device int*,                 \
                                        const device int4*, const device int*, device half*, device float*, uint,    \
                                        uint, uint3);
// raced in one process 12-20 (up + down ms at T 512 / 1024; BM x BN, WM x WN simdgroups, BK): 16x64 2x4 BK64 14.7 /
// 25.4; 32x64 4x2 BK64 17.6 / 23.2; the old 16x64 2x2 BK32 without the padding-slab skip 16.4 / 28.6; 4-simdgroup
// and 128-column tiles, BK 32 on 8 simdgroups, 16-simdgroup tiles, 16 x 32 per simdgroup (llama.cpp's and MLX's
// shapes: 17-24 ms at 512), half fragments (no change), half-math dequant (+1.7 %, subnormal flush), a double-
// buffered K loop and a hand-written 8x8-blocked kernel all lost
// 12-20 22:10-23:15 (same method): register prefetch (PF) 1024 23.26 -> 22.74 (kept on the 32-row tile; 16-row lost);
// lost at 512 (vs 14.7): post-MMA block scaling 19.9, gated half math 15.0, role split (8 loading / 4 or 2 MMA
// simdgroups) 15.9 / 27.1, 16-byte stores (no change), BK 32 + PF 18.1, BK 128 19.6, simdgroup_load fragments from the
// padded tiles 19.5-24.6, the few-row register design (Gemma 4 MoE) 16.2, 8x8-blocked tiles + hardware loads 22.7,
// transposed roles (C^T = W X^T, paired fragment loads) 16.9 with half or float fragments
// 12-20 22:10-23:00 (same method): register prefetch (PF) 1024 23.26 -> 22.74 (kept on the 32-row tile; 16-row:
// 14.74 -> 15.23 lost); lost at 512: post-MMA block scaling (raw codes, 19.9), half math gated to exact scales (15.0),
// 8 loading / 4 or 2 MMA simdgroups (15.9 / 27.1), 16-byte tile stores (no change), BK 32 + PF (18.1), BK 128 (19.6)
LK_MN5_GROUPED(16, 64, 2, 4, 64)
LK_MN5_GROUPED_PF(32, 64, 4, 2, 64)

// gated RMSNorm per 64-group, vectorized (12-20, L1 gated_norm 1024 was 0.985): y = half(v rsqrt(mean_64(v^2) + eps) w),
// v = o silu(z). 16 lanes per group, 4 values each (one float4 + one half4 load), the sum of squares reduced by xor
// shuffles inside the 16-lane half of the simdgroup; 16 groups per 256-thread threadgroup.
struct LkMn5GNormVParams {
  uint groups;
  uint width;
  float eps;
  uint ldz, zoff;  // z row stride + column offset (z = the last C columns of a wider packed projection; C, 0 otherwise)
};
kernel void lk_mn5_gated_norm64_v(const device float4* o [[buffer(0)]], const device half4* z [[buffer(1)]],
                                  const device float4* w [[buffer(2)]], device half4* y [[buffer(3)]],
                                  constant LkMn5GNormVParams& p [[buffer(4)]], uint gid [[thread_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  const uint gi = gid / 16, l = gid % 16;
  const bool ok = gi < p.groups;
  const uint i4 = (ok ? gi : 0) * 16 + l;
  const uint e = i4 * 4, row = e / p.width;
  const float4 zz = float4(z[(row * p.ldz + p.zoff + (e - row * p.width)) / 4]);
  const float4 v = o[i4] * (zz / (1.0f + exp(-zz)));
  float ss = dot(v, v);
  ss += simd_shuffle_xor(ss, 8);
  ss += simd_shuffle_xor(ss, 4);
  ss += simd_shuffle_xor(ss, 2);
  ss += simd_shuffle_xor(ss, 1);
  const float inv = rsqrt(ss / 64.0f + p.eps);
  if (ok) y[i4] = half4(v * inv * w[(i4 * 4 % p.width) / 4]);
}

// combine: y[t, n] = sum_k wts[t, k] ys[t * 10 + k, n] (k in order, as the decode kernel). Grid (768 / 256, T) x 256.
kernel void lk_mn5_moe_combine(const device float* ys [[buffer(0)]], const device float* wts [[buffer(1)]],
                               device float* y [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  const uint t = tg.y, n = tg.x * 256 + tid;
  float acc = 0.0f;
  for (uint k = 0; k < MN5O_K; ++k) acc += wts[t * MN5O_K + k] * ys[(size_t(t) * MN5O_K + k) * MN5O_LAT + n];
  y[size_t(t) * MN5O_LAT + n] = acc;
}

// ---- sparse MQA attention (DSA) ------------------------------------------------------------------------------------
struct LkMn5DsaParams {
  uint topk, nsplit, ldq;  // selection width, splits (key blocks), q row stride (4096; 4736 = packed [q | k | v | ik])
};

// merges the nsplit partials of (token, head): grid (16, T), 512 threads. Split weights exp(m_s - M) first; simdgroup
// g sums splits g, g + 16, ... over the 256 dims (lane = 8 dims, coalesced float4 reads); the 16 sums are reduced
// through threadgroup memory.
kernel void lk_mn5_dsa_combine(const device float* part [[buffer(0)]], device half* o [[buffer(1)]],
                               constant LkMn5DsaParams& p [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
  constexpr int HD = 256, NH = 16, NS = 16;
  threadgroup float wS[256];
  threadgroup float red[NS * HD];
  threadgroup float denS[NS];
  const uint h = tg.x, t = tg.y, ns = p.nsplit;
  const device float* base = part + size_t(t) * ns * NH * (HD + 2) + h * (HD + 2);
  const size_t stride = NH * (HD + 2);
  float M = -INFINITY;
  for (uint s = tid; s < ns; s += 512) M = max(M, base[s * stride + HD]);
  M = simd_max(M);
  if (lane == 0) denS[sg] = M;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  M = denS[0];
  for (int i = 1; i < NS; ++i) M = max(M, denS[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float den = 0.0f;
  for (uint s = tid; s < ns; s += 512) {
    const float ms = base[s * stride + HD];
    const float w = ms == -INFINITY ? 0.0f : precise::exp(ms - M);
    wS[s] = w;
    den += w * base[s * stride + HD + 1];
  }
  den = simd_sum(den);
  if (lane == 0) denS[sg] = den;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float4 a0 = 0.0f, a1 = 0.0f;
  for (uint s = sg; s < ns; s += NS) {
    const device float4* r = reinterpret_cast<const device float4*>(base + s * stride + lane * 8);
    a0 += wS[s] * r[0];
    a1 += wS[s] * r[1];
  }
  *reinterpret_cast<threadgroup float4*>(red + sg * HD + lane * 8) = a0;
  *reinterpret_cast<threadgroup float4*>(red + sg * HD + lane * 8 + 4) = a1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < HD) {
    float num = 0.0f, dd = 0.0f;
    for (int i = 0; i < NS; ++i) {
      num += red[i * HD + tid];
      dd += denS[i];
    }
    o[size_t(t) * NH * HD + h * HD + tid] = half(num / dd);
  }
}

// decode form (T <= 8): one threadgroup per (32-key block, token), simdgroup h = head h, lane = key of the block.
// S: each lane dots its key row (device, contiguous) with q_h (threadgroup, the same address on every lane: broadcast);
// block softmax with simd_max / simd_sum; P V: lane = 8 output dims, the 32 keys' V rows read coalesced; unnormalized
// partials (acc, m, l) per (token, block, head) for lk_mn5_dsa_combine (nsplit = blocks).
kernel void lk_mn5_dsa_attn_dec(const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                                const device half* vc [[buffer(2)]], const device int* sel [[buffer(3)]],
                                device float* part [[buffer(4)]], constant LkMn5DsaParams& p [[buffer(5)]],
                                uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                ushort h [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr int HD = 256, NH = 16;
  threadgroup half4 Qs[NH * HD / 4];
  const uint t = tg.y, blk = tg.x;
  for (int i = tid; i < NH * HD / 4; i += 512)
    Qs[i] = *reinterpret_cast<const device half4*>(q + size_t(t) * p.ldq + i * 4) * half(0.0625h);
  const int k = int(blk) * 32 + lane;
  const int s = k < int(p.topk) ? sel[size_t(t) * p.topk + k] : -1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float d = -INFINITY;
  if (s >= 0) {
    const device half4* kr = reinterpret_cast<const device half4*>(kc + size_t(s) * HD);
    const threadgroup half4* qr = Qs + h * (HD / 4);
    float a0 = 0.0f, a1 = 0.0f;
    for (int c = 0; c < HD / 4; c += 2) {
      a0 += dot(float4(qr[c]), float4(kr[c]));
      a1 += dot(float4(qr[c + 1]), float4(kr[c + 1]));
    }
    d = a0 + a1;
  }
  const float m = simd_max(d);
  const float pw = (s >= 0) ? fast::exp(d - m) : 0.0f;
  const float l = simd_sum(pw);
  float4 acc0 = 0.0f, acc1 = 0.0f;
  for (int j = 0; j < 32; ++j) {
    const int sj = simd_shuffle(s, ushort(j));
    const float pj = simd_shuffle(pw, ushort(j));
    if (sj < 0) continue;
    const device half4* vr = reinterpret_cast<const device half4*>(vc + size_t(sj) * HD + lane * 8);
    acc0 += pj * float4(vr[0]);
    acc1 += pj * float4(vr[1]);
  }
  device float* pp = part + ((size_t(t) * p.nsplit + blk) * NH + h) * (HD + 2);
  *reinterpret_cast<device float4*>(pp + lane * 8) = acc0;
  *reinterpret_cast<device float4*>(pp + lane * 8 + 4) = acc1;
  if (lane == 0) {
    pp[HD] = m;
    pp[HD + 1] = l;
  }
}

// prefill form on MMA (T > 8): one threadgroup per token, NSG simdgroups (16: the more threads, the
// better the gather latency is hidden, up to 512); the 16 heads share every key (MQA), so each
// KB-key block of the token's selection is gathered once into threadgroup memory and used by all heads (the gather-
// then-attend layout of sparse MLA prefill kernels). Per block: S[16 x KB] = Q K^T (Q fragments straight from device:
// a threadgroup copy cost occupancy), online softmax by rows (lane = key) while V replaces K in the buffer, then
// O[16 x 256] += P V (simdgroup g: dims g * 256 / NSG, both head tiles).
template <int KB, int NSG>
kernel void lk_mn5_dsa_attn_mma(const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                                const device half* vc [[buffer(2)]], const device int* sel [[buffer(3)]],
                                device half* o [[buffer(4)]], constant LkMn5DsaParams& p [[buffer(5)]],
                                uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr int HD = 256, NH = 16, QS = HD + 8, PS = KB + 8, NT = NSG * 32, ST = 2 * (KB / 8), CT = 32 / NSG;
  threadgroup half KV[KB * QS];
  threadgroup float Ss[NH * KB];
  threadgroup half Ps[NH * PS];
  threadgroup float rowm[NH], rowl[NH], corrS[NH];
  const uint t = tg;
  const device half* qt = q + size_t(t) * p.ldq;
  if (tid < NH) {
    rowm[tid] = -INFINITY;
    rowl[tid] = 0.0f;
  }
  const device int* st = sel + size_t(t) * p.topk;
  const ushort qd = lane >> 2;
  const int er = (qd & 4) + ((lane >> 1) & 3), ec = (qd & 2) * 2 + (lane & 1) * 2;
  simdgroup_float8x8 acc[2][CT];
  for (int r = 0; r < 2; ++r)
    for (int c = 0; c < CT; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (uint b = 0; b < p.topk; b += KB) {
    for (int i = tid; i < KB * HD / 4; i += NT) {  // gather K rows (invalid keys read row 0, masked below)
      const int key = i / (HD / 4), c = i % (HD / 4);
      const uint k = b + key;
      const int s = k < p.topk ? max(st[k], 0) : 0;
      *reinterpret_cast<threadgroup half4*>(KV + key * QS + c * 4) =
          *reinterpret_cast<const device half4*>(kc + size_t(s) * HD + c * 4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int tt = sg; tt < ST; tt += NSG) {
      const int rt = tt / (KB / 8), kt = tt % (KB / 8);
      simdgroup_float8x8 sacc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_half8x8 qa, kb;
      for (int c = 0; c < HD / 8; ++c) {
        simdgroup_load(qa, qt + rt * 8 * HD + c * 8, HD);
        simdgroup_load(kb, KV + kt * 8 * QS + c * 8, QS, 0, true);
        simdgroup_multiply_accumulate(sacc, qa, kb, sacc);
      }
      simdgroup_store(sacc, Ss + rt * 8 * KB + kt * 8, KB);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < KB * HD / 4; i += NT) {  // V replaces K
      const int key = i / (HD / 4), c = i % (HD / 4);
      const uint k = b + key;
      const int s = k < p.topk ? max(st[k], 0) : 0;
      *reinterpret_cast<threadgroup half4*>(KV + key * QS + c * 4) =
          *reinterpret_cast<const device half4*>(vc + size_t(s) * HD + c * 4);
    }
    {
      const uint k = b + lane;
      const bool ok = lane < KB && k < p.topk && st[k] >= 0;
      for (int row = sg; row < NH; row += NSG) {
        const float d = ok ? Ss[row * KB + lane] * 0.0625f : -INFINITY;
        const float mo = rowm[row];
        const float mn = max(mo, simd_max(d));
        const float corr = mn == -INFINITY ? 1.0f : fast::exp(mo - mn);
        const float pw = ok ? fast::exp(d - mn) : 0.0f;
        const float ls = simd_sum(pw);
        if (lane < KB) Ps[row * PS + lane] = half(pw);
        if (lane == 0) {
          rowm[row] = mn;
          rowl[row] = rowl[row] * corr + ls;
          corrS[row] = corr;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < 2; ++r) {
      const float cr = corrS[r * 8 + er];
      for (int c = 0; c < CT; ++c) {
        thread auto& e = acc[r][c].thread_elements();
        e[0] *= cr;
        e[1] *= cr;
      }
    }
    for (int kk = 0; kk < KB / 8; ++kk) {
      simdgroup_half8x8 pa[2], vb;
      simdgroup_load(pa[0], Ps + kk * 8, PS);
      simdgroup_load(pa[1], Ps + 8 * PS + kk * 8, PS);
      for (int c = 0; c < CT; ++c) {
        simdgroup_load(vb, KV + kk * 8 * QS + sg * (HD / NSG) + c * 8, QS);
        simdgroup_multiply_accumulate(acc[0][c], pa[0], vb, acc[0][c]);
        simdgroup_multiply_accumulate(acc[1][c], pa[1], vb, acc[1][c]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int r = 0; r < 2; ++r) {
    const int h = r * 8 + er;
    const float l = rowl[h];
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    for (int c = 0; c < CT; ++c) {
      thread auto& e = acc[r][c].thread_elements();
      *reinterpret_cast<device half2*>(o + size_t(t) * NH * HD + h * HD + sg * (HD / NSG) + c * 8 + ec) =
          half2(half(e[0] * inv), half(e[1] * inv));
    }
  }
}

#define LK_DSA_MMA(KB, NSG)                                                                                          \
  template [[host_name("lk_mn5_dsa_attn_mma_" #KB "_" #NSG)]] kernel void lk_mn5_dsa_attn_mma<KB, NSG>(             \
      const device half*, const device half*, const device half*, const device int*, device half*,                    \
      constant LkMn5DsaParams&, uint, ushort, ushort, ushort);
LK_DSA_MMA(32, 16)  // raced 12-20 vs 32/8, 16/4, 16/8, 32/4, 16/16, 32/32 (5.2 ms vs 6.6-14.4 at 512 rows)

// ---- DSA lightning indexer ---------------------------------------------------------------------------------------
struct LkMn5IdxOptParams {
  uint pos, cap, topk;
  float wscale;
};
inline uint lk_mn5_okey(float v) {  // order-preserving uint of a float
  const uint u = as_type<uint>(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
inline float lk_mn5_oval(uint k) { return as_type<float>((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k); }
inline uint lk_mn5_bin(float v, float lo, float scale) { return min(uint((v - lo) * scale), 1023u); }
// scores on MMA: sc[t, s] = sum_h wscale w[t, h] relu(qi[t, h] . kc[s]). qi f16[T, 4 * 128] is the matrix
// [T * 4, 128], so one MMA row = (token, head) and S = qi kc^T; an 8 x 8 fragment row er = 4 * token-of-pair + head,
// the head (lane bits 1, 2) summed by two xor shuffles. Threadgroup: 8 tokens (32 rows, q staged with zero rows past
// T) x 64 keys (staged once for all rows), 8 simdgroups = 2 row halves x 4 key pairs (2 x 2 fragments each). Keys from
// pos + T on skipped. Grid (ceil(kmax / 64), ceil(T / 8)).
kernel void lk_mn5_idx_scores(const device half* qi [[buffer(0)]], const device float* w [[buffer(1)]],
                              const device half* kc [[buffer(2)]], device float* scores [[buffer(3)]],
                              constant LkMn5IdxOptParams& p [[buffer(4)]], constant uint2& nk [[buffer(5)]],
                              uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr int ID = 128, RS = ID + 8, KT = 64;
  threadgroup half Qs[32 * RS];
  threadgroup half Ks[KT * RS];
  const uint nrows = nk.x, kmax = nk.y;  // rows, keys scored (pos + T rounded up to 8, <= cap)
  const uint t0 = tg.y * 8, k0 = tg.x * KT;
  for (int i = tid; i < 32 * ID / 4; i += 256) {
    const int r = i / (ID / 4), c = i % (ID / 4);
    const uint t = t0 + r / 4;
    *reinterpret_cast<threadgroup half4*>(Qs + r * RS + c * 4) =
        t < nrows ? *reinterpret_cast<const device half4*>(qi + (size_t(t0) * 4 + r) * ID + c * 4) : half4(0.0h);
  }
  for (int i = tid; i < KT * ID / 4; i += 256) {
    const int r = i / (ID / 4), c = i % (ID / 4);
    const uint s = k0 + r;
    *reinterpret_cast<threadgroup half4*>(Ks + r * RS + c * 4) =
        s < kmax ? *reinterpret_cast<const device half4*>(kc + size_t(s) * ID + c * 4) : half4(0.0h);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int rh = sg >> 2, kp = sg & 3;  // rows 16 rh .. + 15, keys 16 kp .. + 15
  simdgroup_float8x8 acc[2][2];
  for (int r = 0; r < 2; ++r)
    for (int j = 0; j < 2; ++j) acc[r][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (int c = 0; c < ID / 8; ++c) {
    simdgroup_half8x8 qa[2], kb[2];
    for (int r = 0; r < 2; ++r) simdgroup_load(qa[r], Qs + (rh * 16 + r * 8) * RS + c * 8, RS);
    for (int j = 0; j < 2; ++j) simdgroup_load(kb[j], Ks + (kp * 16 + j * 8) * RS + c * 8, RS, 0, true);
    for (int r = 0; r < 2; ++r)
      for (int j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[r][j], qa[r], kb[j], acc[r][j]);
  }
  const ushort qd = lane >> 2;
  const int er = (qd & 4) + ((lane >> 1) & 3), ec = (qd & 2) * 2 + (lane & 1) * 2;
  for (int r = 0; r < 2; ++r) {
    const uint t = t0 + rh * 4 + r * 2 + (er >> 2);
    const float wh = t < nrows ? w[t * 4 + (er & 3)] * p.wscale : 0.0f;
    for (int j = 0; j < 2; ++j) {
      thread auto& e = acc[r][j].thread_elements();
      float2 v = wh * float2(max(float(e[0]), 0.0f), max(float(e[1]), 0.0f));
      v += simd_shuffle_xor(v, ushort(2));
      v += simd_shuffle_xor(v, ushort(4));
      const uint s = k0 + kp * 16 + j * 8 + ec;
      if ((er & 3) == 0 && t < nrows && s < kmax)
        *reinterpret_cast<device float2*>(scores + size_t(t) * p.cap + s) = v;
    }
  }
}

// scores for decode rows (T <= 4): simdgroup = key, lane = 4 dims (coalesced 256-byte row reads), the rows' q slices
// in registers, heads reduced by simd_sum; 8 simdgroups x 4 keys per threadgroup. Grid (ceil(kmax / 32)).
kernel void lk_mn5_idx_scores_dec(const device half* qi [[buffer(0)]], const device float* w [[buffer(1)]],
                                  const device half* kc [[buffer(2)]], device float* scores [[buffer(3)]],
                                  constant LkMn5IdxOptParams& p [[buffer(4)]], constant uint2& nk [[buffer(5)]],
                                  uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
  const uint nrows = nk.x, kmax = nk.y;
  float4 qv[16];
  for (uint t = 0; t < 4; ++t)
    for (int h = 0; h < 4; ++h)
      qv[t * 4 + h] = t < nrows ? float4(*reinterpret_cast<const device half4*>(qi + t * 512 + h * 128 + lane * 4))
                                : float4(0.0f);
  for (uint j = 0; j < 4; ++j) {
    const uint s = tg * 32 + j * 8 + sg;
    if (s >= kmax) return;
    const float4 kv = float4(*reinterpret_cast<const device half4*>(kc + size_t(s) * 128 + lane * 4));
#pragma unroll
    for (uint t = 0; t < 4; ++t) {  // constant trip count: qv stays in registers (a runtime index spilled it)
      if (t < nrows) {
        float tot = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) tot += max(simd_sum(dot(qv[t * 4 + h], kv)), 0.0f) * (w[t * 4 + h] * p.wscale);
        if (lane == 0 && s <= p.pos + t) scores[size_t(t) * p.cap + s] = tot;
      }
    }
  }
}

// exclusive prefix of v over the 1024 threads of a threadgroup (32 simdgroups); tot = threadgroup scratch [32]
inline uint lk_mn5_tg_excl(uint v, threadgroup uint* tot, ushort sg, ushort lane) {
  const uint ex = simd_prefix_exclusive_sum(v);
  if (lane == 31) tot[sg] = ex + v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const uint x = tot[lane];
    tot[lane] = simd_prefix_exclusive_sum(x);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return tot[sg] + ex;
}

// top-k of a row's scores: radix select of the topk-th largest (the keys in threadgroup memory
// when the row fits), bin pick and compaction offsets by simd scans; output in ascending key order (ties at the
// threshold: lower positions first). One threadgroup (1024) per row.
kernel void lk_mn5_idx_select(const device float* scores [[buffer(0)]], device int* sel [[buffer(1)]],
                              constant LkMn5IdxOptParams& p [[buffer(2)]], uint t [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint NT = 1024, NMAX = 6144;
  threadgroup uint Ks[NMAX];
  threadgroup uint hist[1024];
  threadgroup float lohi[64];
  threadgroup uint tot[32];
  threadgroup uint pick[2];
  const uint n = p.pos + t + 1;
  device int* out = sel + size_t(t) * p.topk;
  if (n <= p.topk) {
    for (uint i = tid; i < p.topk; i += NT) out[i] = i < n ? int(i) : -1;
    return;
  }
  const device float* sc = scores + size_t(t) * p.cap;
  const bool local = n <= NMAX;
  if (local) {
    for (uint s = tid; s < n; s += NT) Ks[s] = lk_mn5_okey(sc[s]);
  }
  // select: pass 0 bins the scores by value over [min, max] (1024 bins: the scores share their top float bits, so
  // radix digits of the raw bits piled every key on a few bins and the bin atomics serialized), then exact radix
  // passes on the raw bits among the threshold bin's keys only
  float lo = INFINITY, hi = -INFINITY;
  for (uint s = tid; s < n; s += NT) {
    const float v = local ? lk_mn5_oval(Ks[s]) : sc[s];
    lo = min(lo, v);
    hi = max(hi, v);
  }
  lo = simd_min(lo);
  hi = simd_max(hi);
  if (lane == 0) {
    lohi[sg] = lo;
    lohi[32 + sg] = hi;
  }
  hist[tid] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    lo = simd_min(lohi[lane]);
    hi = simd_max(lohi[32 + lane]);
    if (lane == 0) {
      lohi[0] = lo;
      lohi[1] = hi;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  lo = lohi[0];
  const float bscale = lohi[1] > lo ? 1023.0f / (lohi[1] - lo) : 0.0f;
  for (uint s = tid; s < n; s += NT) {
    const float v = local ? lk_mn5_oval(Ks[s]) : sc[s];
    atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[lk_mn5_bin(v, lo, bscale)], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {  // thread i = bin 1023 - i: suffix counts by a threadgroup scan
    const uint c = hist[1023 - tid];
    const uint inc = lk_mn5_tg_excl(c, tot, sg, lane) + c;
    if (inc >= p.topk && inc - c < p.topk) {
      pick[0] = 1023 - tid;
      pick[1] = p.topk - (inc - c);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint bsel = pick[0];
  uint prefix = 0, need = pick[1];
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256) hist[tid] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hi_mask = shift == 24 ? 0u : (0xFFFFFFFFu << uint(shift + 8));
    for (uint s = tid; s < n; s += NT) {
      const uint k = local ? Ks[s] : lk_mn5_okey(sc[s]);
      if (lk_mn5_bin(lk_mn5_oval(k), lo, bscale) == bsel && (k & hi_mask) == prefix)
        atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[(k >> shift) & 255], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256) {  // suffix counts over the 256 digits: 8 simdgroups, then their totals
      const uint c = hist[255 - tid];
      const uint inc = simd_prefix_inclusive_sum(c);
      if (lane == 31) tot[sg] = inc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256) {
      const uint c = hist[255 - tid];
      uint base = 0;
      for (ushort g = 0; g < sg; ++g) base += tot[g];
      const uint inc = base + simd_prefix_inclusive_sum(c);
      if (inc >= need && inc - c < need) {
        pick[0] = prefix | ((255 - tid) << shift);
        pick[1] = need - (inc - c);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = pick[0];
    need = pick[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint thr = prefix;
  const uint per = (n + NT - 1) / NT, s0 = tid * per, s1 = min(n, s0 + per);
  uint gt = 0, eq = 0;
  for (uint s = s0; s < s1; ++s) {
    const uint k = local ? Ks[s] : lk_mn5_okey(sc[s]);
    const uint bn = lk_mn5_bin(lk_mn5_oval(k), lo, bscale);
    gt += bn > bsel || (bn == bsel && k > thr);
    eq += bn == bsel && k == thr;
  }
  uint og = lk_mn5_tg_excl(gt, tot, sg, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint oe = lk_mn5_tg_excl(eq, tot, sg, lane);
  for (uint s = s0; s < s1; ++s) {
    const uint k = local ? Ks[s] : lk_mn5_okey(sc[s]);
    const uint bn = lk_mn5_bin(lk_mn5_oval(k), lo, bscale);
    if (bn > bsel || (bn == bsel && k > thr)) {
      out[og + min(oe, need)] = int(s);
      ++og;
    } else if (bn == bsel && k == thr) {
      if (oe < need) out[og + oe] = int(s);
      ++oe;
    }
  }
}

// ---- Gated DeltaProduct recurrence, batched form (MN5.13 gate, 2026-12-20) -----------------------------------------
// y f16[T, 16896] = the conv output [q (24 x 128) | k (3 x 24 x 128, step-major) | v (3 x 24 x 64)]; b f16[T, 72]
// (beta logits, step-major), a f16[T, 24] (decay logits); ssm_a (= -exp(A_log)), dt f32[24]; st f32[24 * 64, 128]
// (row (h, j) = value row j of head h), in place (fresh: from zero). Per token: S *= exp(softplus(a + dt) ssm_a);
// 3 x S += beta_r (v_r - S k_r) k_r^T (k_r L2-normed); o = S q / sqrt(128) (q L2-normed).
// The 3 rank-1 steps of a token only need s . x for x in {k0, k1, k2, q} of the state BEFORE the token: with s0 = g s,
// c_r = beta_r (v_r - s_r . kn_r) and s_{r+1} = s_r + c_r kn_r, s_r . kn_r = g (s . kn_r) + sum_{i<r} c_i (kn_i . kn_r)
// and o = s_3 . qn = g (s . qn) + sum_r c_r (kn_r . qn). Per row and token: 4 independent reductions (were 8, 3 of them
// in a dependent chain) and no exp / log; the row-independent scalars (norms, Gram terms kn_i . kn_j, kn_r . qn, beta,
// decay) come from a prepass, once per token and head (they were recomputed by all 64 rows of the head).
// prep: one simdgroup per (t, h); c f32[T, 24, 16] = {ik0, ik1, ik2, iq, G01, G02, G12, Kq0, Kq1, Kq2, b0, b1, b2, g}
struct LkMn5GdpPrepParams {
  uint t;
  uint ldb, lda, aoff;  // beta / alpha row strides, alpha column offset (packed [beta | alpha]: 96, 96, 72)
  uint boff;            // beta column offset (0; packed [qkv | beta | alpha | pad | gate] f16[T, 18560]: 16896)
};
struct LkMn5GdpRecParams {
  uint t;
  uint fresh;
};
kernel void lk_mn5_gdp_prep(const device half* y [[buffer(0)]], const device half* b [[buffer(1)]],
                            const device half* a [[buffer(2)]], const device float* ssm_a [[buffer(3)]],
                            const device float* dt [[buffer(4)]], device float* c [[buffer(5)]],
                            constant LkMn5GdpPrepParams& p [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint H = 24, DK = 128, R = 3, W = H * DK * (1 + R) + H * 64 * R;
  const uint i = tg * 8 + sg;  // (t, h)
  if (i >= p.t * H) return;
  const uint t = i / H, h = i % H;
  const device half* yt = y + size_t(t) * W;
  float4 k[R];
  for (uint r = 0; r < R; ++r) k[r] = float4(*reinterpret_cast<const device half4*>(yt + H * DK + (r * H + h) * DK + 4 * lane));
  const float4 q = float4(*reinterpret_cast<const device half4*>(yt + h * DK + 4 * lane));
  const float ik0 = rsqrt(simd_sum(dot(k[0], k[0])) + 1e-6f), ik1 = rsqrt(simd_sum(dot(k[1], k[1])) + 1e-6f);
  const float ik2 = rsqrt(simd_sum(dot(k[2], k[2])) + 1e-6f);
  const float iq = rsqrt(simd_sum(dot(q, q)) + 1e-6f) * rsqrt(float(DK));
  const float g01 = simd_sum(dot(k[0], k[1])) * ik0 * ik1, g02 = simd_sum(dot(k[0], k[2])) * ik0 * ik2;
  const float g12 = simd_sum(dot(k[1], k[2])) * ik1 * ik2;
  const float q0 = simd_sum(dot(k[0], q)) * ik0 * iq, q1 = simd_sum(dot(k[1], q)) * ik1 * iq;
  const float q2 = simd_sum(dot(k[2], q)) * ik2 * iq;
  if (lane < 16) {
    const float at = float(a[size_t(t) * p.lda + p.aoff + h]) + dt[h];
    const float sp = at > 20.0f ? at : precise::log(1.0f + precise::exp(at));
    const float bl = lane >= 10 && lane < 13 ? float(b[size_t(t) * p.ldb + p.boff + (lane - 10) * H + h]) : 0.0f;
    const float v[16] = {ik0, ik1, ik2, iq, g01, g02, g12, q0, q1, q2, 0, 0, 0, 0, 0, 0};
    float o = v[lane];
    if (lane >= 10 && lane < 13) o = 1.0f / (1.0f + precise::exp(-bl));
    if (lane == 13) o = precise::exp(sp * ssm_a[h]);
    c[size_t(i) * 16 + lane] = o;
  }
}
// rec: one simdgroup per state row (lane = 4 key dims), 4 rows per threadgroup; grid (64 / 4, 24)
kernel void lk_mn5_gdp_rec_b(const device half* y [[buffer(0)]], const device float* c [[buffer(1)]],
                             device float* st [[buffer(2)]], device float* out [[buffer(3)]],
                             constant LkMn5GdpRecParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint H = 24, DK = 128, DV = 64, R = 3, W = H * DK * (1 + R) + H * DV * R;
  const uint h = tg.y, j = tg.x * 4 + sg;
  device float4* srow = reinterpret_cast<device float4*>(st + (size_t(h) * DV + j) * DK) + lane;
  float4 s = p.fresh != 0 ? float4(0.0f) : *srow;
  for (uint t = 0; t < p.t; ++t) {
    const device half* yt = y + size_t(t) * W;
    const device float4* ct = reinterpret_cast<const device float4*>(c + (size_t(t) * H + h) * 16);
    const float4 c0 = ct[0], c1 = ct[1], c2 = ct[2], c3 = ct[3];  // ik0-2 iq | G01 G02 G12 Kq0 | Kq1 Kq2 b0 b1 | b2 g
    const float4 k0 = float4(*reinterpret_cast<const device half4*>(yt + H * DK + (0 * H + h) * DK + 4 * lane));
    const float4 k1 = float4(*reinterpret_cast<const device half4*>(yt + H * DK + (1 * H + h) * DK + 4 * lane));
    const float4 k2 = float4(*reinterpret_cast<const device half4*>(yt + H * DK + (2 * H + h) * DK + 4 * lane));
    const float4 q = float4(*reinterpret_cast<const device half4*>(yt + h * DK + 4 * lane));
    const device half* vt = yt + H * DK * (1 + R) + h * DV + j;
    const float v0 = float(vt[0]), v1 = float(vt[H * DV]), v2 = float(vt[2 * H * DV]);
    const float p0 = simd_sum(dot(s, k0)), p1 = simd_sum(dot(s, k1)), p2 = simd_sum(dot(s, k2)), pq = simd_sum(dot(s, q));
    const float g = c3.y;
    const float e0 = c2.z * (v0 - g * p0 * c0.x);
    const float e1 = c2.w * (v1 - (g * p1 * c0.y + e0 * c1.x));
    const float e2 = c3.x * (v2 - (g * p2 * c0.z + e0 * c1.y + e1 * c1.z));
    const float o = g * pq * c0.w + e0 * c1.w + e1 * c2.x + e2 * c2.y;
    s = g * s + (e0 * c0.x) * k0 + (e1 * c0.y) * k1 + (e2 * c0.z) * k2;
    if (lane == 0) out[size_t(t) * (H * DV) + h * DV + j] = o;
  }
  *srow = s;
}

// ---- fused DSA cache write (2026-12-21) -----------------------------------------------------------------------------
// kvi f16[T, 640] = [k 256 | v 256 | idx_k 128] (one packed projection): kc[pos + t] = k, vc[pos + t] = v,
// ikc[pos + t] = LayerNorm(idx_k) * w + b. One 128-thread threadgroup per token; the norm keeps lk_mn5_layernorm's
// reduction order (one value per thread, simd sums, partials in order).
struct LkMn5KviParams {
  uint pos;
  float eps;
  uint ld, off;  // kvi row stride + column offset (640, 0; packed [q 4096 | k | v | ik] rows: 4736, 4096)
};
kernel void lk_mn5_kvi_write(const device half* kvi [[buffer(0)]], const device float* w [[buffer(1)]],
                             const device float* bias [[buffer(2)]], device half* kc [[buffer(3)]],
                             device half* vc [[buffer(4)]], device half* ikc [[buffer(5)]],
                             constant LkMn5KviParams& p [[buffer(6)]], uint t [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4];
  const device half* r = kvi + size_t(t) * p.ld + p.off;
  const size_t row = size_t(p.pos) + t;
  reinterpret_cast<device half2*>(kc + row * 256)[tid] = reinterpret_cast<const device half2*>(r)[tid];
  reinterpret_cast<device half2*>(vc + row * 256)[tid] = reinterpret_cast<const device half2*>(r + 256)[tid];
  const float x = float(r[512 + tid]);
  float acc = simd_sum(x);
  if (lane == 0) part[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0.0f;
  for (uint i = 0; i < 4; ++i) s += part[i];
  const float mu = s / 128.0f;
  const float d = x - mu;
  acc = simd_sum(d * d);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) part[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint i = 0; i < 4; ++i) tot += part[i];
  const float inv = rsqrt(tot / 128.0f + p.eps);
  ikc[row * 128 + tid] = half((x - mu) * inv * w[tid] + bias[tid]);
}
