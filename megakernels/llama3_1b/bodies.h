// Task bodies of the Llama-3.2-1B decode megakernel (docs/megakernels/llama3-1b-iphone-plan.md "K3 design").
//
// Each body is the work of ONE 256-thread threadgroup (8 simdgroups) of the kernel lokinfer's decode graph runs on the
// iPhone, copied from kernels/gpu/f16_fused.metal / f16_basic.metal with the same arithmetic and the same reduction
// order, so a unit computes the same bits as the graph kernel's threadgroup (tests/megakernels/test_mk_llama3_1b.py
// checks it). Differences are only in where pointers come from: activations written by other threadgroups of the same
// persistent grid are read through `coherent(device)` pointers (MSL: device memory is only threadgroup-coherent by
// default). Includers must set `#pragma METAL fp math_mode(safe)` and `fp contract(off)` like the source files.
#pragma once
#include <metal_stdlib>
using namespace metal;

typedef device coherent(device) half chalf;
typedef device coherent(device) float cfloat;

constant constexpr uint MK_NSG = 8;  // simdgroups per unit (256 threads), the graph kernels' nsg

inline float mk_silu_mul(float g, float u) { return g / (1.0f + exp(-g)) * u; }  // lko_silu_mul

// ---- GEMV rows, one SIMDGROUP per output row (K4, 2026-12-13). The graph kernels give a row to a whole 256-thread
// threadgroup (K split over 8 simdgroups, partials joined through threadgroup memory + barriers): built for thousands of
// short threadgroups in flight. In a persistent grid (14-56 resident groups on the A20 Pro) that unit runs back to back
// with its full latency chain: ~55 us per row per group, 20-70x over the bandwidth floor (K4 measurements). Here a
// simdgroup replays the 8 slices of its row itself -- slice s = what simdgroup s of the graph kernel computed, same lane
// mapping, same per-thread accumulation, simd_sum per slice, slices added in index order from 0 -- so a row has the
// graph kernel's exact arithmetic (same bits) with no threadgroup barrier, and every simdgroup has its own rows.
// The activation vector is staged once per phase in threadgroup memory as halves (float(half) is exact).

constant constexpr uint MK_V = 16;  // halves per thread per K step (the graph kernels' V)

// All 256 threads: x (k halves, written by other threadgroups) -> xs. The caller barriers before reading xs.
METAL_FUNC void mk_stage(const chalf* x, threadgroup half* xs, uint k, uint tid) {
  for (uint i = tid * 4; i < k; i += 256 * 4)
    *reinterpret_cast<threadgroup half4*>(xs + i) = *reinterpret_cast<const device coherent(device) half4*>(x + i);
}

// All 256 threads, after the staging barrier: the rmsnorm scale with lk_f16o_rmsi_gemv_ks's prologue order (thread t =
// sg * 32 + lane sums its chunks, simd_sum, the 8 partials in index order).
METAL_FUNC float mk_rms_scale(threadgroup const half* xs, uint k, float eps, uint lane, uint sg, threadgroup float* red) {
  float ss = 0.0f;
  for (uint k0 = (sg * 32 + lane) * MK_V; k0 < k; k0 += MK_NSG * 32 * MK_V) {
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < MK_V / 4; ++i) {
      const float4 xv = float4(*reinterpret_cast<threadgroup const half4*>(xs + k0 + 4 * i));
      ss += dot(xv, xv);
    }
  }
  ss = simd_sum(ss);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < MK_NSG; ++i) t += red[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);  // red is reused
  return rsqrt(t / float(k) + eps);
}

// rmsnorm + GEMV row (lk_f16o_rmsi_gemv_ks<8, 1, SWIGLU>): out[row] = half(x . w[row] * rs), SWIGLU: half(silu(g * rs)
// * (u * rs)) with u from row n + row. One simdgroup; K <= 2048 (registers: one accumulator per slice).
// Output pointers are plain `device` (K6 v10): on the A20 a store through a coherent(device) pointer anywhere in the
// phase loop made every loop iteration of a dispatch cost more than the last (~0.63 us x n^2 per dispatch). Reads of
// other threadgroups' outputs stay coherent(device); the grid barriers publish the stores.
template <bool SWIGLU>
METAL_FUNC void mk_rmsi_row(threadgroup const half* xs, const device half* gam, const device half* w, device half* out,
                            uint k, uint n, float rs, uint row, uint lane) {
  constexpr uint NA = SWIGLU ? 2 : 1;
  const uint rows[2] = {row, n + row};
  float acc[MK_NSG][NA];
  _Pragma("clang loop unroll(full)")
  for (uint s = 0; s < MK_NSG; ++s) {
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NA; ++r) acc[s][r] = 0.0f;
    for (uint k0 = (s * 32 + lane) * MK_V; k0 < k; k0 += MK_NSG * 32 * MK_V) {
      float4 xg[MK_V / 4];
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < MK_V / 4; ++i)
        xg[i] = float4(*reinterpret_cast<threadgroup const half4*>(xs + k0 + 4 * i)) *
                float4(*reinterpret_cast<const device half4*>(gam + k0 + 4 * i));
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < NA; ++r) {
        const device half4* wr = reinterpret_cast<const device half4*>(w + size_t(rows[r]) * k + k0);
        float d = dot(xg[0], float4(wr[0])) + dot(xg[1], float4(wr[1]));
        _Pragma("clang loop unroll(full)")
        for (uint i = 2; i < MK_V / 4; i += 2) d += dot(xg[i], float4(wr[i])) + dot(xg[i + 1], float4(wr[i + 1]));
        acc[s][r] += d;
      }
    }
  }
  float a[NA];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < NA; ++r) a[r] = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint s = 0; s < MK_NSG; ++s) {
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < NA; ++r) a[r] += simd_sum(acc[s][r]);
  }
  if (lane == 0) out[row] = half(SWIGLU ? mk_silu_mul(a[0] * rs, a[NA - 1] * rs) : a[0] * rs);
}

// GEMV + residual row (lk_f16o_gemv_ks<8, 1, false>): out[row] = half(x . w[row] + res[row]); res staged in threadgroup
// memory too (K6: one coherent(device) load per row on the critical path cost ~10 us per row; out must not alias the
// staged buffer's source, hence the residual's ping-pong).
METAL_FUNC void mk_gemv_res_row(threadgroup const half* xs, const device half* w, device half* out,
                                threadgroup const half* res, uint k, uint row, uint lane) {
  float acc[MK_NSG];
  _Pragma("clang loop unroll(full)")
  for (uint s = 0; s < MK_NSG; ++s) {
    acc[s] = 0.0f;
    for (uint k0 = (s * 32 + lane) * MK_V; k0 < k; k0 += MK_NSG * 32 * MK_V) {
      const float4 x0 = float4(*reinterpret_cast<threadgroup const half4*>(xs + k0));
      const float4 x1 = float4(*reinterpret_cast<threadgroup const half4*>(xs + k0 + 4));
      const float4 x2 = float4(*reinterpret_cast<threadgroup const half4*>(xs + k0 + 8));
      const float4 x3 = float4(*reinterpret_cast<threadgroup const half4*>(xs + k0 + 12));
      const device half4* wr = reinterpret_cast<const device half4*>(w + size_t(row) * k + k0);
      acc[s] += (dot(x0, float4(wr[0])) + dot(x1, float4(wr[1]))) + (dot(x2, float4(wr[2])) + dot(x3, float4(wr[3])));
    }
  }
  float a = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint s = 0; s < MK_NSG; ++s) a += simd_sum(acc[s]);
  if (lane == 0) out[row] = half(a + float(res[row]));
}

// ---- decode attention + RoPE + KV write at head dim 64 (lk_f16o_attn_decode_qkr<G, false, 64, TR>,
// attention_rope_kv_opt): unit = (q-head group hx, key split s). Writes the output head rows directly when splits == 1,
// else the split's partial (max, sum, unnormalized acc) for mk_attn_combine.
struct MkAttnArgs {
  uint q_heads, kv_heads, cap, splits, chunk;
  float scale, two_pi_hi, two_pi_lo;
  bool direct;
};

struct MkAttnShared {  // threadgroup scratch of one attention unit (G <= 4)
  float tm[8][4];
  float tl[8][4];
  float tacc[8][4][64];
  float cs[64], sn[64];
  half tq[4][64];
};

template <uint HD, uint G>
METAL_FUNC void mk_decode_tr_loop(const device half* kc, const device half* vc, uint n, uint j_beg, uint j_end,
                                  uint dkv, uint kvo, uint lane, uint sg, uint nsg, thread float (&qv)[G][HD / 32],
                                  thread float (&acc)[G][HD / 32], thread float (&m)[G], thread float (&l)[G]) {
  constexpr uint PER = HD / 32, NK = 8;
  const bool b16 = (lane & 16u) != 0, b8 = (lane & 8u) != 0, b4 = (lane & 4u) != 0;
  const uint myu = (b16 ? 4u : 0u) + (b8 ? 2u : 0u) + (b4 ? 1u : 0u);
  float lp[G];
  for (uint g = 0; g < G; ++g) lp[g] = 0.0f;
  for (uint j0 = j_beg + sg * NK; j0 < j_end; j0 += NK * nsg) {
    half kr[NK][PER], vr[NK][PER];
    _Pragma("clang loop unroll(full)")
    for (uint u = 0; u < NK; ++u) {
      const uint off = min(j0 + u, n - 1) * dkv + kvo;
      const half2 k2 = *reinterpret_cast<const device half2*>(kc + off);
      const half2 v2 = *reinterpret_cast<const device half2*>(vc + off);
      for (uint e = 0; e < 2; ++e) kr[u][e] = k2[e], vr[u][e] = v2[e];
    }
    const bool valid = j0 + myu < j_end;
    _Pragma("clang loop unroll(full)")
    for (uint g = 0; g < G; ++g) {
      float d[NK];
      _Pragma("clang loop unroll(full)")
      for (uint u = 0; u < NK; ++u) {
        float t = 0.0f;
        for (uint e = 0; e < PER; ++e) t = fma(qv[g][e], float(kr[u][e]), t);
        d[u] = t;
      }
      float d4[4], d2[2];
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 4; ++i) {
        const float snd = b16 ? d[i] : d[i + 4], kp = b16 ? d[i + 4] : d[i];
        d4[i] = kp + simd_shuffle_xor(snd, ushort(16));
      }
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 2; ++i) {
        const float snd = b8 ? d4[i] : d4[i + 2], kp = b8 ? d4[i + 2] : d4[i];
        d2[i] = kp + simd_shuffle_xor(snd, ushort(8));
      }
      const float snd = b4 ? d2[0] : d2[1], kp = b4 ? d2[1] : d2[0];
      float sc = kp + simd_shuffle_xor(snd, ushort(4));
      sc += simd_shuffle_xor(sc, ushort(2));
      sc += simd_shuffle_xor(sc, ushort(1));
      sc = valid ? sc : -INFINITY;
      float bm = max(sc, simd_shuffle_xor(sc, ushort(4)));
      bm = max(bm, simd_shuffle_xor(bm, ushort(8)));
      bm = max(bm, simd_shuffle_xor(bm, ushort(16)));
      const float mx = max(m[g], bm);
      const float corr = exp2(m[g] - mx);
      const float w = exp2(sc - mx);
      lp[g] = fma(lp[g], corr, w);
      for (uint e = 0; e < PER; ++e) acc[g][e] *= corr;
      _Pragma("clang loop unroll(full)")
      for (uint u = 0; u < NK; ++u) {
        const float pu = simd_shuffle(w, ushort(((u >> 2) & 1u) * 16u + ((u >> 1) & 1u) * 8u + (u & 1u) * 4u));
        for (uint e = 0; e < PER; ++e) acc[g][e] = fma(pu, float(vr[u][e]), acc[g][e]);
      }
      m[g] = mx;
    }
  }
  for (uint g = 0; g < G; ++g) {
    float t = lp[g] + simd_shuffle_xor(lp[g], ushort(4));
    t += simd_shuffle_xor(t, ushort(8));
    l[g] = t + simd_shuffle_xor(t, ushort(16));
  }
}

template <uint G, bool TR>
METAL_FUNC void mk_attn_unit(const chalf* qkv, long pos0, device half* kc, device half* vc, device float* part,
                             const thread MkAttnArgs& p, const device float* invf, device half* dout, uint hx, uint s,
                             uint lane, uint sg, threadgroup MkAttnShared& sh) {
  constexpr uint HD = 64, PER = HD / 32, UN = 4, PS = HD + 4, H2 = HD / 2;
  const uint nsg = MK_NSG;
  const uint hq0 = hx * G;
  const uint n = uint(pos0) + 1, chunk = p.chunk ? p.chunk : (n + p.splits - 1) / p.splits;
  const uint j_beg = min(n, s * chunk), j_end = min(n, j_beg + chunk);
  const uint kvh = hq0 / (p.q_heads / p.kv_heads), dkv = p.kv_heads * HD, kvo = kvh * HD + lane * PER;
  const uint tid = sg * 32 + lane;
  if (tid < H2) {
    const float angle = float(pos0) * invf[tid];
    const float k = rint(angle * 0.15915494309189535f);
    float rr = fma(-k, p.two_pi_hi, angle);
    rr = fma(-k, p.two_pi_lo, rr);
    sh.cs[tid] = cos(rr);
    sh.sn[tid] = sin(rr);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool owns_pos = uint(pos0) >= j_beg && uint(pos0) < j_end;
  if (sg < G || (sg == G && owns_pos)) {
    const uint j = lane;
    const bool is_q = sg < G;
    const chalf* src = qkv + (is_q ? (hq0 + sg) * HD : (p.q_heads + kvh) * HD);
    const float x0 = float(src[j]), x1 = float(src[j + H2]), c = sh.cs[j], s1 = sh.sn[j];
    const half o0 = half(x0 * c - x1 * s1), o1 = half(x1 * c + x0 * s1);
    if (is_q) {
      sh.tq[sg][j] = o0, sh.tq[sg][j + H2] = o1;
    } else {
      device half* kd = kc + size_t(pos0) * dkv + kvh * HD;
      kd[j] = o0, kd[j + H2] = o1;
      const chalf* vs = qkv + (p.q_heads + p.kv_heads + kvh) * HD;
      device half* vd = vc + size_t(pos0) * dkv + kvh * HD;
      vd[j] = vs[j], vd[j + H2] = vs[j + H2];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  const float qs = p.scale * M_LOG2E_F;
  float qv[G][PER], acc[G][PER], m[G], l[G];
  for (uint g = 0; g < G; ++g) {
    for (uint e = 0; e < PER; ++e) {
      qv[g][e] = float(sh.tq[g][lane * PER + e]) * qs;
      acc[g][e] = 0.0f;
    }
    m[g] = -INFINITY;
    l[g] = 0.0f;
  }
  if (TR) {
    mk_decode_tr_loop<HD, G>(kc, vc, n, j_beg, j_end, dkv, kvo, lane, sg, nsg, qv, acc, m, l);
  } else {
    for (uint j0 = j_beg + sg; j0 < j_end; j0 += UN * nsg) {
      float kr[UN][PER], vr[UN][PER], sc[UN][G];
      _Pragma("clang loop unroll(full)")
      for (uint u = 0; u < UN; ++u) {
        const uint j = j0 + u * nsg;
        const bool ok = j < j_end;
        const device half* kp = kc + size_t(ok ? j : j_beg) * dkv + kvo;
        const device half* vp = vc + size_t(ok ? j : j_beg) * dkv + kvo;
        const float2 k2 = float2(*reinterpret_cast<const device half2*>(kp));
        const float2 v2 = float2(*reinterpret_cast<const device half2*>(vp));
        for (uint e = 0; e < PER; ++e) kr[u][e] = k2[e], vr[u][e] = v2[e];
      }
      _Pragma("clang loop unroll(full)")
      for (uint u = 0; u < UN; ++u) {
        const bool ok = j0 + u * nsg < j_end;
        for (uint g = 0; g < G; ++g) {
          float d = 0.0f;
          for (uint e = 0; e < PER; ++e) d = fma(qv[g][e], kr[u][e], d);
          d = simd_sum(d);
          sc[u][g] = ok ? d : -INFINITY;
        }
      }
      for (uint g = 0; g < G; ++g) {
        float mx = m[g];
        for (uint u = 0; u < UN; ++u) mx = max(mx, sc[u][g]);
        const float corr = exp2(m[g] - mx);
        l[g] *= corr;
        for (uint e = 0; e < PER; ++e) acc[g][e] *= corr;
        for (uint u = 0; u < UN; ++u) {
          const float w = exp2(sc[u][g] - mx);
          l[g] += w;
          for (uint e = 0; e < PER; ++e) acc[g][e] = fma(w, vr[u][e], acc[g][e]);
        }
        m[g] = mx;
      }
    }
  }
  for (uint g = 0; g < G; ++g) {
    if (lane == 0) {
      sh.tm[sg][g] = m[g];
      sh.tl[sg][g] = l[g];
    }
    for (uint e = 0; e < PER; ++e) sh.tacc[sg][g][lane * PER + e] = acc[g][e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < G) {
    const uint g = sg;
    float M = -INFINITY;
    for (uint k = 0; k < nsg; ++k) M = max(M, sh.tm[k][g]);
    float L = 0.0f, o[PER];
    for (uint e = 0; e < PER; ++e) o[e] = 0.0f;
    if (M != -INFINITY) {
      for (uint k = 0; k < nsg; ++k) {
        const float mk = sh.tm[k][g];
        if (mk == -INFINITY) continue;
        const float w = exp2(mk - M);
        L += w * sh.tl[k][g];
        for (uint e = 0; e < PER; ++e) o[e] = fma(w, sh.tacc[k][g][lane * PER + e], o[e]);
      }
    }
    if (p.direct) {
      for (uint e = 0; e < PER; ++e) dout[(hq0 + g) * HD + lane * PER + e] = half(o[e] / L);
    } else {
      device float* pp = part + (size_t(hq0 + g) * p.splits + s) * PS;
      if (lane == 0) {
        pp[0] = M;
        pp[1] = L;
      }
      for (uint e = 0; e < PER; ++e) pp[4 + lane * PER + e] = o[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);  // the shared arrays are reused by the next unit
}

// ---- split merge (lk_f16o_attn_combine<64>, one simdgroup per q head): unit = 8 q heads (one per simdgroup).
METAL_FUNC void mk_attn_combine_head(const cfloat* part, device half* out, uint splits, uint h, uint lane) {
  constexpr uint HD = 64, PER = HD / 32, PS = HD + 4;
  const cfloat* ph = part + size_t(h) * splits * PS;
  float M = -INFINITY;
  for (uint s = 0; s < splits; ++s) M = max(M, ph[s * PS]);
  float L = 0.0f, o[PER];
  for (uint e = 0; e < PER; ++e) o[e] = 0.0f;
  for (uint s = 0; s < splits; ++s) {
    const float ms = ph[s * PS];
    if (ms == -INFINITY) continue;
    const float w = exp2(ms - M);
    L += w * ph[s * PS + 1];
    for (uint e = 0; e < PER; ++e) o[e] = fma(w, ph[s * PS + 4 + lane * PER + e], o[e]);
  }
  for (uint e = 0; e < PER; ++e) out[h * HD + lane * PER + e] = half(o[e] / L);
}

// ---- final RMSNorm of one row (lk_f16_rmsnorm with 256 threads = normThreads(2048)): out = half(g * half(x * r)).
// OUT: device half* (the normed output) or threadgroup half* (K6 v12: every group's copy for the in-kernel head)
template <typename OUT>
METAL_FUNC void mk_rmsnorm_row(const chalf* x, const device half* g, OUT out, uint cols, float eps, uint lid,
                               threadgroup float* sh) {
  constexpr uint NT = 256;
  float s = 0.0f;
  for (uint c = lid; c < cols; c += NT) {
    const float v = float(x[c]);
    s += v * v;
  }
  s = simd_sum(s);  // lk_tg_sum
  if (lid % 32 == 0) sh[lid / 32] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint i = 0; i < (NT + 31) / 32; ++i) tot += sh[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float r = rsqrt(tot / float(cols) + eps);
  for (uint c = lid; c < cols; c += NT) out[c] = half(float(g[c]) * float(half(float(x[c]) * r)));
}
