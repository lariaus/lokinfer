// Mistral 5 Nano (NemoChonk-Nano-95B-A7B MXFP4 GGUF) basic GPU kernels: the correctness baseline of the MN5 port
// (docs/impl-notes/mn5-port-plan.md, MN5.8). One plain kernel per reference step (models/mn5/reference_gguf.py), float
// accumulation everywhere; no tuning. Dispatch: kernels/gpu/mn5_gpu.cpp; Python ops: python/lokinfer/ops/f16_gpu.py
// ("Mistral 5 Nano" section).
#include <metal_stdlib>
using namespace metal;

constant constexpr uint MN5_D = 3072;

// ---- wide residual -----------------------------------------------------------------------------------------------
// streams f32[3, T, D] (stream-major). read: y[t] = half(rms(sum_s r[s] x_s[t]) * w), eps; one threadgroup (256) per t.
struct LkMn5ReadParams {
  uint t;
  float eps;
};
kernel void lk_mn5_hc_read(const device float* s [[buffer(0)]], const device float* r [[buffer(1)]],
                           const device float* w [[buffer(2)]], device half* y [[buffer(3)]],
                           constant LkMn5ReadParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  const size_t plane = size_t(p.t) * MN5_D;
  const device float* x = s + size_t(row) * MN5_D;
  const float r0 = r[0], r1 = r[1], r2 = r[2];
  float acc = 0.0f;
  for (uint c = tid; c < MN5_D; c += 256) {
    const float v = r0 * x[c] + r1 * x[plane + c] + r2 * x[2 * plane + c];
    acc += v * v;
  }
  acc = simd_sum(acc);
  if (lane == 0) part[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint i = 0; i < 8; ++i) tot += part[i];
  const float inv = rsqrt(tot / float(MN5_D) + p.eps);
  for (uint c = tid; c < MN5_D; c += 256) {
    const float v = r0 * x[c] + r1 * x[plane + c] + r2 * x[2 * plane + c];
    y[size_t(row) * MN5_D + c] = half(v * inv * w[c]);
  }
}

// write: out_s[t, c] = a[s] x_s[t, c] + w[s] u[t, c] (the diagonal mix; out may alias x); one thread per (t, c)
struct LkMn5WriteParams {
  uint n;  // T * D
};
kernel void lk_mn5_hc_write(const device float* s [[buffer(0)]], const device float* a [[buffer(1)]],
                            const device float* w [[buffer(2)]], const device half* u [[buffer(3)]],
                            device float* out [[buffer(4)]], constant LkMn5WriteParams& p [[buffer(5)]],
                            uint i [[thread_position_in_grid]]) {
  if (i >= p.n) return;
  const float up = float(u[i]);
  for (uint k = 0; k < 3; ++k) out[size_t(k) * p.n + i] = a[k] * s[size_t(k) * p.n + i] + w[k] * up;
}

// init: the 3 streams = the embedding rows
kernel void lk_mn5_hc_init(const device half* x [[buffer(0)]], device float* s [[buffer(1)]],
                           constant LkMn5WriteParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= p.n) return;
  const float v = float(x[i]);
  for (uint k = 0; k < 3; ++k) s[size_t(k) * p.n + i] = v;
}

// ---- Gated DeltaProduct recurrence --------------------------------------------------------------------------------
// y f16[T, 16896] = the conv output [q (24 x 128) | k (3 x 24 x 128, step-major) | v (3 x 24 x 64)]; b f16[T, 72]
// (beta logits, step-major), a f16[T, 24] (decay logits); ssm_a (= -exp(A_log)), dt f32[24]; st f32[24 * 64, 128]
// (row (h, j) = value row j of head h), in place (fresh: from zero). Per token: S *= exp(softplus(a + dt) ssm_a);
// 3 x S += beta_r (v_r - S k_r) k_r^T (k_r L2-normed); o = S q / sqrt(128) (q L2-normed). One simdgroup per state
// row (lane = 4 key dims); 4 rows per threadgroup. Grid (64 / 4, 24).
struct LkMn5GdpParams {
  uint t;
  uint fresh;
};
kernel void lk_mn5_gdp_rec(const device half* y [[buffer(0)]], const device half* b [[buffer(1)]],
                           const device half* a [[buffer(2)]], const device float* ssm_a [[buffer(3)]],
                           const device float* dt [[buffer(4)]], device float* st [[buffer(5)]],
                           device float* out [[buffer(6)]], constant LkMn5GdpParams& p [[buffer(7)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint H = 24, DK = 128, DV = 64, R = 3, W = H * DK * (1 + R) + H * DV * R;
  const uint h = tg.y, j = tg.x * 4 + sg;
  device float4* srow = reinterpret_cast<device float4*>(st + (size_t(h) * DV + j) * DK) + lane;
  float4 s = p.fresh != 0 ? float4(0.0f) : *srow;
  const float ah = ssm_a[h], dth = dt[h];
  for (uint t = 0; t < p.t; ++t) {
    const device half* yt = y + size_t(t) * W;
    const float at = float(a[size_t(t) * H + h]) + dth;
    const float sp = at > 20.0f ? at : precise::log(1.0f + precise::exp(at));
    s *= precise::exp(sp * ah);
    for (uint r = 0; r < R; ++r) {
      const float4 k = float4(*reinterpret_cast<const device half4*>(yt + H * DK + (r * H + h) * DK + 4 * lane));
      const float4 kn = k * rsqrt(simd_sum(dot(k, k)) + 1e-6f);
      const float v = float(yt[H * DK * (1 + R) + (r * H + h) * DV + j]);
      const float bt = float(b[size_t(t) * (R * H) + r * H + h]);
      const float beta = 1.0f / (1.0f + precise::exp(-bt));
      s += kn * (beta * (v - simd_sum(dot(s, kn))));
    }
    const float4 q = float4(*reinterpret_cast<const device half4*>(yt + h * DK + 4 * lane));
    const float4 qn = q * (rsqrt(simd_sum(dot(q, q)) + 1e-6f) * rsqrt(float(DK)));
    const float o = simd_sum(dot(s, qn));
    if (lane == 0) out[size_t(t) * (H * DV) + h * DV + j] = o;
  }
  *srow = s;
}

// gated RMSNorm per 64-wide group: y = half(rms(o * silu(z)) * w) over o f32[R, G * 64], z f16[R, G * 64], w f32[G * 64]
// (one simdgroup per group-row: 2 values per lane). Grid (rows * groups / 8), 8 simdgroups per threadgroup.
struct LkMn5GNormParams {
  uint groups;  // rows * groups per row
  uint width;   // G * 64
  float eps;
};
kernel void lk_mn5_gated_norm64(const device float* o [[buffer(0)]], const device half* z [[buffer(1)]],
                                const device float* w [[buffer(2)]], device half* y [[buffer(3)]],
                                constant LkMn5GNormParams& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint gi = tg * 8 + sg;
  if (gi >= p.groups) return;
  const size_t base = size_t(gi) * 64;
  const uint col = uint(base % p.width);
  float v[2];
  float ss = 0.0f;
  for (uint i = 0; i < 2; ++i) {
    const float zz = float(z[base + lane + 32 * i]);
    v[i] = o[base + lane + 32 * i] * (zz / (1.0f + precise::exp(-zz)));
    ss += v[i] * v[i];
  }
  const float inv = rsqrt(simd_sum(ss) / 64.0f + p.eps);
  for (uint i = 0; i < 2; ++i) y[base + lane + 32 * i] = half(v[i] * inv * w[col + lane + 32 * i]);
}

// clamped squared ReLU: relu(16 tanh(x / 16))^2, elementwise f16 -> f16
struct LkMn5NParams {
  uint n;
};
kernel void lk_mn5_relu2c(const device half* x [[buffer(0)]], device half* y [[buffer(1)]],
                          constant LkMn5NParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= p.n) return;
  const float c = max(16.0f * precise::tanh(float(x[i]) / 16.0f), 0.0f);
  y[i] = half(c * c);
}

// RMSNorm of f32 rows -> f16: y = half(x rsqrt(mean(x^2) + eps) w); one threadgroup (256) per row
struct LkMn5RmsParams {
  uint c;
  float eps;
};
kernel void lk_mn5_rmsnorm_f32(const device float* x [[buffer(0)]], const device float* w [[buffer(1)]],
                               device half* y [[buffer(2)]], constant LkMn5RmsParams& p [[buffer(3)]],
                               uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  const device float* xr = x + size_t(row) * p.c;
  float acc = 0.0f;
  for (uint c = tid; c < p.c; c += 256) acc += xr[c] * xr[c];
  acc = simd_sum(acc);
  if (lane == 0) part[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint i = 0; i < 8; ++i) tot += part[i];
  const float inv = rsqrt(tot / float(p.c) + p.eps);
  for (uint c = tid; c < p.c; c += 256) y[size_t(row) * p.c + c] = half(xr[c] * inv * w[c]);
}

// LayerNorm (weight + bias) of f16 rows -> f16; one threadgroup (256) per row
kernel void lk_mn5_layernorm(const device half* x [[buffer(0)]], const device float* w [[buffer(1)]],
                             const device float* bias [[buffer(2)]], device half* y [[buffer(3)]],
                             constant LkMn5RmsParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  threadgroup float stat[2];
  const device half* xr = x + size_t(row) * p.c;
  float acc = 0.0f;
  for (uint c = tid; c < p.c; c += 256) acc += float(xr[c]);
  acc = simd_sum(acc);
  if (lane == 0) part[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float t = 0.0f;
    for (uint i = 0; i < 8; ++i) t += part[i];
    stat[0] = t / float(p.c);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mu = stat[0];
  acc = 0.0f;
  for (uint c = tid; c < p.c; c += 256) {
    const float d = float(xr[c]) - mu;
    acc += d * d;
  }
  acc = simd_sum(acc);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) part[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint i = 0; i < 8; ++i) tot += part[i];
  const float inv = rsqrt(tot / float(p.c) + p.eps);
  for (uint c = tid; c < p.c; c += 256) y[size_t(row) * p.c + c] = half((float(xr[c]) - mu) * inv * w[c] + bias[c]);
}

// ---- MoE ------------------------------------------------------------------------------------------------------------
// router: logits = x[t] . W[e] (f32, W f32[512, D]); p = sigmoid; select the top 10 of p + bias (ties: lower id); weights
// = p / sum(selected p) * scale. ids i32[T, 10], wts f32[T, 10]. One threadgroup of 512 threads per token.
struct LkMn5RouterParams {
  float scale;
};
kernel void lk_mn5_router(const device half* x [[buffer(0)]], const device float* W [[buffer(1)]],
                          const device float* bias [[buffer(2)]], device int* ids [[buffer(3)]],
                          device float* wts [[buffer(4)]], constant LkMn5RouterParams& p [[buffer(5)]],
                          uint t [[threadgroup_position_in_grid]], uint e [[thread_index_in_threadgroup]]) {
  constexpr uint E = 512, K = 10;
  threadgroup float xs[MN5_D];
  threadgroup float sel[E];
  threadgroup float best_v[E];
  threadgroup uint best_i[E];
  threadgroup uint chosen[K];
  threadgroup float prob[K];
  for (uint c = e; c < MN5_D; c += E) xs[c] = float(x[size_t(t) * MN5_D + c]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device float* wr = W + size_t(e) * MN5_D;
  float acc = 0.0f;
  for (uint c = 0; c < MN5_D; ++c) acc += xs[c] * wr[c];
  const float pe = 1.0f / (1.0f + precise::exp(-acc));
  sel[e] = pe + bias[e];
  for (uint k = 0; k < K; ++k) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    best_v[e] = sel[e];
    best_i[e] = e;
    for (uint stride = E / 2; stride > 0; stride /= 2) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (e < stride) {
        const float v2 = best_v[e + stride];
        const uint i2 = best_i[e + stride];
        if (v2 > best_v[e] || (v2 == best_v[e] && i2 < best_i[e])) {
          best_v[e] = v2;
          best_i[e] = i2;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == best_i[0]) {
      chosen[k] = e;
      prob[k] = pe;
      sel[e] = -INFINITY;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (e == 0) {
    float sum = 0.0f;
    for (uint k = 0; k < K; ++k) sum += prob[k];
    for (uint k = 0; k < K; ++k) {
      ids[t * K + k] = int(chosen[k]);
      wts[t * K + k] = prob[k] / sum * p.scale;
    }
  }
}

// MXFP4 rows in lokinfer's layout (lk_mx.h): q u8 [N, K / 2] (element 2i low nibble, 2i + 1 high), e u8 [N, K / 32],
// w = E2M1 * 2^(e - 127). Expert slot (models/mn5/fold.py): up.q [4096, 384] | up.s [4096, 24] | down.q [768, 2048] |
// down.s [768, 128].
constant float kMn5E2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                               -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
constant constexpr uint MN5_LAT = 768, MN5_FF = 4096, MN5_K = 10;
constant constexpr uint MN5_UPQ = MN5_FF * MN5_LAT / 2, MN5_UPS = MN5_FF * MN5_LAT / 32;
constant constexpr uint MN5_DNQ = MN5_LAT * MN5_FF / 2, MN5_DNS = MN5_LAT * MN5_FF / 32;
constant constexpr ulong MN5_SLOT = MN5_UPQ + MN5_UPS + MN5_DNQ + MN5_DNS;

inline float lk_mn5_mx4_dot(const device uchar* q, const device uchar* e, const threadgroup float* x, uint k,
                            uint lane) {
  float acc = 0.0f;
  for (uint g = lane; g < k / 32; g += 32) {  // one 32-element block per lane step
    const float sc = as_type<float>(uint(e[g]) << 23);  // 2^(e - 127)
    float part = 0.0f;
    for (uint i = 0; i < 16; ++i) {
      const uchar byte = q[g * 16 + i];
      part += kMn5E2M1[byte & 15] * x[g * 32 + 2 * i] + kMn5E2M1[byte >> 4] * x[g * 32 + 2 * i + 1];
    }
    acc += part * sc;
  }
  return simd_sum(acc);
}

// up + clamped relu^2: h[t, k, n] = half(relu2c(up_{slot[t, k]}[n] . z[t])); z f16[T, 768]; grid (4096 / 8, T * 10),
// 8 simdgroups (one output row each) per threadgroup
kernel void lk_mn5_moe_up(const device half* z [[buffer(0)]], const device uchar* pool [[buffer(1)]],
                          const device int* slots [[buffer(2)]], device half* h [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float xs[MN5_LAT];
  const uint tk = tg.y, t = tk / MN5_K;
  for (uint c = tid; c < MN5_LAT; c += 256) xs[c] = float(z[size_t(t) * MN5_LAT + c]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device uchar* slot = pool + ulong(slots[tk]) * MN5_SLOT;
  const uint n = tg.x * 8 + sg;
  const float v = lk_mn5_mx4_dot(slot + size_t(n) * (MN5_LAT / 2), slot + MN5_UPQ + size_t(n) * (MN5_LAT / 32), xs,
                                 MN5_LAT, lane);
  if (lane == 0) {
    const float c = max(16.0f * precise::tanh(v / 16.0f), 0.0f);
    h[size_t(tk) * MN5_FF + n] = half(c * c);
  }
}

// down + weighted sum over the 10 experts: y[t, j] = sum_k wts[t, k] down_{slot[t, k]}[j] . h[t, k] (f32); grid
// (768 / 8, T), 8 simdgroups per threadgroup
kernel void lk_mn5_moe_down(const device half* h [[buffer(0)]], const device uchar* pool [[buffer(1)]],
                            const device int* slots [[buffer(2)]], const device float* wts [[buffer(3)]],
                            device float* y [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float hs[MN5_FF];
  const uint t = tg.y, j = tg.x * 8 + sg;
  float acc = 0.0f;
  for (uint k = 0; k < MN5_K; ++k) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < MN5_FF; c += 256) hs[c] = float(h[(size_t(t) * MN5_K + k) * MN5_FF + c]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uchar* slot = pool + ulong(slots[t * MN5_K + k]) * MN5_SLOT + MN5_UPQ + MN5_UPS;
    acc += wts[t * MN5_K + k] *
           lk_mn5_mx4_dot(slot + size_t(j) * (MN5_FF / 2), slot + MN5_DNQ + size_t(j) * (MN5_FF / 32), hs, MN5_FF, lane);
  }
  if (lane == 0) y[size_t(t) * MN5_LAT + j] = acc;
}

// ---- DSA --------------------------------------------------------------------------------------------------------------
// rows write: cache[pos + i, :] = x[i, :] (f16[T, W] -> f16[P, W]); one thread per element
struct LkMn5RowsParams {
  uint n;  // T * W
  uint w;
  uint pos;
};
kernel void lk_mn5_rows_write(const device half* x [[buffer(0)]], device half* cache [[buffer(1)]],
                              constant LkMn5RowsParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= p.n) return;
  cache[size_t(p.pos) * p.w + i] = x[i];
}

// lightning indexer + top-k: for query row t (position pos + t, keys 0 .. pos + t): score[s] = sum_h w[t, h]
// relu(qi[t, h] . kc[s]) (qi f16[T, 4 * 128], w = wscale x f32[T, 4], kc f16[P, 128]); sel[t, :] = the 2048 best keys
// (all keys when there are <= 2048; unused entries -1), in ascending key order. One threadgroup (1024) per row: scores
// in device scratch f32[T, P], radix select on the float bits (4 passes of 8 bits), then an ordered compaction.
struct LkMn5IdxParams {
  uint pos;
  uint cap;
  uint topk;
  float wscale;
};
inline uint lk_mn5_key(float v) {  // order-preserving uint of a float
  const uint u = as_type<uint>(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
kernel void lk_mn5_indexer_topk(const device half* qi [[buffer(0)]], const device float* w [[buffer(1)]],
                                const device half* kc [[buffer(2)]], device int* sel [[buffer(3)]],
                                device float* scores [[buffer(4)]], constant LkMn5IdxParams& p [[buffer(5)]],
                                uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint NT = 1024, IH = 4, ID = 128;
  threadgroup float q[IH * ID];
  threadgroup uint hist[256];
  threadgroup uint prefix_sh[2];
  threadgroup uint cg[NT];
  threadgroup uint ce[NT];
  const uint n = p.pos + t + 1;
  device int* out = sel + size_t(t) * p.topk;
  if (n <= p.topk) {
    for (uint i = tid; i < p.topk; i += NT) out[i] = i < n ? int(i) : -1;
    return;
  }
  for (uint i = tid; i < IH * ID; i += NT) q[i] = float(qi[size_t(t) * IH * ID + i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float* sc = scores + size_t(t) * p.cap;
  for (uint s = tid; s < n; s += NT) {
    float tot = 0.0f;
    for (uint hh = 0; hh < IH; ++hh) {
      float d = 0.0f;
      for (uint c = 0; c < ID; ++c) d += q[hh * ID + c] * float(kc[size_t(s) * ID + c]);
      tot += max(d, 0.0f) * (w[t * IH + hh] * p.wscale);
    }
    sc[s] = tot;
  }
  threadgroup_barrier(mem_flags::mem_device);
  // radix select of the topk-th largest key: prefix (bits decided so far), need = how many still to take
  uint prefix = 0, need = p.topk;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (uint i = tid; i < 256; i += NT) hist[i] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hi_mask = shift == 24 ? 0u : (0xFFFFFFFFu << uint(shift + 8));
    for (uint s = tid; s < n; s += NT) {
      const uint k = lk_mn5_key(sc[s]);
      if ((k & hi_mask) == prefix) atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[(k >> shift) & 255], 1u,
                                                             memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      uint acc = 0, b = 255;
      for (int d = 255; d >= 0; --d) {
        if (acc + hist[d] >= need) {
          b = uint(d);
          break;
        }
        acc += hist[d];
      }
      prefix_sh[0] = prefix | (b << shift);
      prefix_sh[1] = need - acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = prefix_sh[0];
    need = prefix_sh[1];
  }
  // keys > threshold all taken; keys == threshold: the first `need` in key order (lower position first)
  const uint thr = prefix;
  const uint per = (n + NT - 1) / NT, s0 = tid * per, s1 = min(n, s0 + per);
  uint gt = 0, eq = 0;
  for (uint s = s0; s < s1; ++s) {
    const uint k = lk_mn5_key(sc[s]);
    gt += k > thr;
    eq += k == thr;
  }
  cg[tid] = gt;
  ce[tid] = eq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {  // exclusive scans of the per-thread counts
    uint ag = 0, ae = 0;
    for (uint i = 0; i < NT; ++i) {
      const uint g2 = cg[i], e2 = ce[i];
      cg[i] = ag;
      ce[i] = ae;
      ag += g2;
      ae += e2;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint og = cg[tid], oe = ce[tid];
  // output order = ascending key position: the position of a selected key = #selected keys before it
  // (> thr ones always selected; == thr ones while oe < need): rank = og + min(oe, need)
  for (uint s = s0; s < s1; ++s) {
    const uint k = lk_mn5_key(sc[s]);
    if (k > thr) {
      out[og + min(oe, need)] = int(s);
      ++og;
    } else if (k == thr) {
      if (oe < need) out[og + oe] = int(s);
      ++oe;
    }
  }
}

// sparse MQA attention over selected keys: o[t, h] = softmax_s(q[t, h] . kc[s] / 16) vc[s] for s in sel[t, :] (-1 =
// unused), q f16[T, 16 * 256], kc / vc f16[P, 256]. One simdgroup per (t, h), 8 dims per lane, online softmax.
struct LkMn5AttnParams {
  uint topk;
};
kernel void lk_mn5_dsa_attn(const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                            const device half* vc [[buffer(2)]], const device int* sel [[buffer(3)]],
                            device half* o [[buffer(4)]], constant LkMn5AttnParams& p [[buffer(5)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint HD = 256, AH = 16;
  const uint t = tg.y, h = tg.x;
  float qv[8], acc[8];
  for (uint i = 0; i < 8; ++i) {
    qv[i] = float(q[size_t(t) * AH * HD + h * HD + lane * 8 + i]) * (1.0f / 16.0f);
    acc[i] = 0.0f;
  }
  float m = -INFINITY, l = 0.0f;
  const device int* st = sel + size_t(t) * p.topk;
  for (uint i = 0; i < p.topk; ++i) {
    const int s = st[i];
    if (s < 0) continue;
    float d = 0.0f;
    for (uint c = 0; c < 8; ++c) d += qv[c] * float(kc[size_t(s) * HD + lane * 8 + c]);
    d = simd_sum(d);
    const float mn = max(m, d);
    const float corr = precise::exp(m - mn), pw = precise::exp(d - mn);
    l = l * corr + pw;
    for (uint c = 0; c < 8; ++c) acc[c] = acc[c] * corr + pw * float(vc[size_t(s) * HD + lane * 8 + c]);
    m = mn;
  }
  for (uint c = 0; c < 8; ++c) o[size_t(t) * AH * HD + h * HD + lane * 8 + c] = half(acc[c] / l);
}

// x f16[T, K] @ W^T for f32 weights W[N, K] -> f32[T, N] (small projections kept exact: the BF16 indexer.proj); one
// simdgroup per output, 8 per threadgroup. Grid (ceil(T * N / 8)).
struct LkMn5GemvParams {
  uint t, n, k;
};
kernel void lk_mn5_gemm_f32w(const device half* x [[buffer(0)]], const device float* w [[buffer(1)]],
                             device float* y [[buffer(2)]], constant LkMn5GemvParams& p [[buffer(3)]],
                             uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  const uint o = tg * 8 + sg;
  if (o >= p.t * p.n) return;
  const uint t = o / p.n, n = o % p.n;
  float acc = 0.0f;
  for (uint c = lane; c < p.k; c += 32) acc += float(x[size_t(t) * p.k + c]) * w[size_t(n) * p.k + c];
  acc = simd_sum(acc);
  if (lane == 0) y[o] = acc;
}
