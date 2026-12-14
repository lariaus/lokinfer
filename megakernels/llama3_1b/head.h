// Certified LM head of the Llama-3.2-1B decode megakernel (K6 v12): the graph's lm_head_argmax_cert_opt (kernels/gpu/
// f16_fused.metal lk_f16o_cert_screen / _select / _rescore_ks<4, 2> / _argmax) as phases of the persistent grid.
//   screen:  one simdgroup per head row (rows round robin over the grid, like the GEMV phases), lane = 64-value group:
//            the 6-bit coarse score c and the rigorous slack S of lk_f16o_cert_screen (same arithmetic), up[v] = c + S,
//            the simdgroup's max of c - S -> sgmax[w]
//   select:  T = max sgmax; rows with !(up < T) (NaN keeps a row) appended to a list by an atomic counter, at most
//            MK_HEAD_K; none or more = every row is rescored (fallback)
//   rescore: one simdgroup per listed row, lk_f16o_cert_rescore_ks<4, 2>'s exact per-row arithmetic (the 4 K slices of
//            its 4 simdgroups replayed in order, simd_sum each, summed from 0 in slice order) -> the graph's values
//   argmax:  one threadgroup, torch's rule (NaN is the maximum, ties -> the smallest row): a total order, so the token
//            does not depend on the list's order or on which rows survived beyond the ones that can win.
// The token equals the graph's: every row the graph's argmax can pick survives both screens (dense <= up, best >= T),
// and survivors get the same bits as the graph's rescore. D = 2048 only (the 1B).
#pragma once
#include "bodies.h"

constant constexpr uint MK_HEAD_D = 2048, MK_HEAD_GROUPS = MK_HEAD_D / 64, MK_HEAD_WORDS = MK_HEAD_GROUPS * 12;
constant constexpr uint MK_HEAD_K = 4096;     // survivor cap (the graph's 256 forces the all-rows fallback sooner)
constant constexpr uint MK_HEAD_VMAX = 131072;  // head scratch is sized for V <= this (the 1B: 128256)
// head scratch (32-bit words): up | vals | rows | idx | sgmax | counter
constant constexpr uint MK_HS_UP = 0, MK_HS_VALS = MK_HEAD_VMAX, MK_HS_ROWS = 2 * MK_HEAD_VMAX,
                        MK_HS_IDX = 3 * MK_HEAD_VMAX, MK_HS_SGMAX = MK_HS_IDX + MK_HEAD_K,
                        MK_HS_CNT = MK_HS_SGMAX + 1024, MK_HS_WORDS = MK_HS_CNT + 64;

// ||x|| inflated as lk_f16o_cert_screen does (lane-strided sum of squares over the half row, simd_sum). One simdgroup.
METAL_FUNC float mk_head_xnorm(threadgroup const half* x, uint lane) {
  float ss = 0.0f;
  for (uint c = lane; c < MK_HEAD_D; c += 32) {
    const float xv = float(x[c]);
    ss += xv * xv;
  }
  return sqrt(simd_sum(ss)) * (1.0f + 1.0f / 65536.0f);
}

// One screen row (lk_f16o_cert_screen's D = 2048 fast path, per row): returns c on every lane; lane 0's slack
// arithmetic is done by the caller through mk_head_slack.
METAL_FUNC float mk_head_screen_row(const device uint* codes, const device half* scales, uint v, thread const half4* xh,
                                    uint lane) {
  const device uint4* w4 = reinterpret_cast<const device uint4*>(codes + size_t(v) * MK_HEAD_WORDS + lane * 12);
  const uint4 a0 = w4[0], a1 = w4[1], a2 = w4[2];
  const uint wv[12] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w, a2.x, a2.y, a2.z, a2.w};
  float a = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint k = 0; k < 64; ++k) {
    const uint bit = 6 * k, wi = bit >> 5, off = bit & 31;
    uint u = wv[wi] >> off;
    if (off > 26) u |= wv[wi + 1] << (32 - off);
    a += float(int(u & 63u) - 32) * float(xh[k >> 2][k & 3]);
  }
  float acc = 0.0f;
  acc += a * float(scales[size_t(v) * MK_HEAD_GROUPS + lane]);
  return simd_sum(acc);
}

METAL_FUNC float mk_head_slack(float c, float xn, float wn, float en) {
  return (xn * en + 128.0f * 5.9604645e-8f * xn * (wn + en)) * (1.0f + 1.0f / 262144.0f) + fabs(c) * (1.0f / 1048576.0f);
}

// One rescored row: lk_f16o_cert_rescore_ks<4, 2>'s value for `row` (D = 2048: one K step per lane per slice).
METAL_FUNC float mk_head_rescore_row(threadgroup const half* x, const device half* table, uint row, uint lane) {
  float s[4];
  _Pragma("clang loop unroll(full)")
  for (uint sl = 0; sl < 4; ++sl) {
    const uint k0 = (sl * 32 + lane) * 16;
    float4 xv[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 4; ++i) xv[i] = float4(*reinterpret_cast<threadgroup const half4*>(x + k0 + 4 * i));
    const device half4* wr = reinterpret_cast<const device half4*>(table + size_t(row) * MK_HEAD_D + k0);
    float acc = 0.0f;
    acc += (dot(xv[0], float4(wr[0])) + dot(xv[1], float4(wr[1]))) + (dot(xv[2], float4(wr[2])) + dot(xv[3], float4(wr[3])));
    s[sl] = simd_sum(acc);
  }
  float a = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < 4; ++i) a += s[i];
  return a;
}

// torch.argmax's order over (value, row): NaN is the maximum, ties -> the smallest row (lk_cert_better)
METAL_FUNC bool mk_head_better(float v, uint r, float bv, uint br) {
  const bool vn = isnan(v), bn = isnan(bv);
  if (vn != bn) return vn;
  if (vn || v == bv) return r < br;
  return v > bv;
}
