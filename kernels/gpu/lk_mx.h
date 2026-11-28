// MX (OCP microscaling, MLX's mxfp8 / mxfp4 modes; the MX ports G / H, docs/impl-notes/llama3-mx-port-plan.md)
// element decoders shared by f16_fused.metal / f16_tensor.metal / f16_basic.metal (BITS 88 = mxfp8, 84 = mxfp4).
// Weights q u8 [N, K] (FP8 E4M3 codes) or u8 [N, K / 2] (FP4 E2M1 nibbles, byte i = element 2i low | 2i + 1 high);
// scales u8 [N, K / 32] E8M0 = 2^(e - 127); w = element * scale, no bias.
// The decoders build half bit patterns directly (MLX kernels/fp8.h / fp4.h): a "raw" half = the element times 2^-8
// (E4M3) / 2^-14 (E2M1), exact (subnormals included; the E4M3 NaN code 0x7F / 0xFF is never produced by the
// quantizer and is not special-cased). lk_mx_scale folds that power of two into the group scale: a float
// 2^(e - 127 + 8 | 14) = as_type<float>((e + 8 | 14) << 23), exact for every e the elements can use (e + 14 <= 254).
#pragma once
#include <metal_stdlib>
using namespace metal;

// 4 E4M3 codes (bytes b0..b3 of a little-endian word) -> half4(b0, b1, b2, b3) * 2^-8, exact
inline half4 lk_mx8_raw4(uint w) {
  const uint e = ((w & 0x007F007Fu) << 7) | ((w & 0x00800080u) << 8);  // b0, b2: exponent | mantissa, sign
  const uint o = ((w & 0x7F007F00u) >> 1) | (w & 0x80008000u);         // b1, b3
  const half2 he = as_type<half2>(e), ho = as_type<half2>(o);
  return half4(he.x, ho.x, he.y, ho.y);
}

// 4 E2M1 nibbles (bits 0..15 of v: n0 = bits 0-3 .. n3 = bits 12-15) -> half4(n0, n1, n2, n3) * 2^-14, exact
inline half4 lk_mx4_raw4(uint v) {
  const uint lo = ((v & 0x0007u) << 9) | ((v & 0x0008u) << 12) | ((v & 0x0700u) << 17) | ((v & 0x0800u) << 20);
  const uint hi = ((v & 0x0070u) << 5) | ((v & 0x0080u) << 8) | ((v & 0x7000u) << 13) | ((v & 0x8000u) << 16);
  const half2 a = as_type<half2>(lo), b = as_type<half2>(hi);  // (n0, n2), (n1, n3)
  return half4(a.x, b.x, a.y, b.y);
}

// 8 E2M1 nibbles of a word (element j at bits 4j) -> A = half4(n0..n3) * 2^-14, B = half4(n4..n7) * 2^-14, exact.
// Two elements per 32-bit op chain (Marlin-style masks on the (j, j + 4) pair: n_j lands in the low half, n_{j+4}
// in the high half after one shift): ~3 int ops per value vs ~5.5 for lk_mx4_raw4 (the GEMV hot path; G11)
inline void lk_mx4_raw8(uint v, thread half4& A, thread half4& B) {
  half2 p[4];
  _Pragma("clang loop unroll(full)")
  for (uint j = 0; j < 4; ++j) {
    const uint t = v >> (4 * j);
    p[j] = as_type<half2>(((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12));
  }
  A = half4(p[0].x, p[1].x, p[2].x, p[3].x);
  B = half4(p[0].y, p[1].y, p[2].y, p[3].y);
}

// the float multiplier of raw values for scale code e: 2^(e - 127) * 2^8 (mxfp8) / 2^14 (mxfp4), exact
inline float lk_mx_scale(uint e, uint bits) { return as_type<float>((e + (bits == 88 ? 8u : 14u)) << 23); }

// 4 consecutive exact weights f16(w) (one rounding: the float product raw * scale is exact, half() rounds once)
inline half4 lk_mx_w4(half4 raw, float s) { return half4(float4(raw) * s); }
