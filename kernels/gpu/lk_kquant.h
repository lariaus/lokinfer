// Q4_K / Q6_K scale helpers for the planar repack of llama.cpp's K-quants (the GGUF Q4_K_M port,
// docs/impl-notes/llama3-gguf-port-plan.md "Q4_K_M (F)"; models/llama3/gguf.py planar_q4_k / planar_q6_k).
// Q4_K meta: 20 bytes per 256 values {f16 d, f16 dmin, (u8 sc, u8 m) x 8: ggml's 6-bit scales / mins unpacked at fold
// time (F11 2026-11-28: the packed decode cost the 8B decode ~8 of 24.8 ms)}; row stride lk_q4k_meta_row(K) bytes;
// Q6_K meta: 20 bytes per 256 {i8 sc[16], f16 d, pad}. The products are exact in f32.
#pragma once
#include <metal_stdlib>
using namespace metal;

inline uint lk_q4k_meta_row(uint K) { return (K / 256) * 20; }
inline float2 lk_q4k_so(const device uchar* meta_row, uint k) {  // (s, o) of value k of the row
  const device uchar* mb = meta_row + (k / 256) * 20;
  const half2 dd = *reinterpret_cast<const device half2*>(mb);
  const uchar2 sm = *reinterpret_cast<const device uchar2*>(mb + 4 + 2 * ((k % 256) / 32));
  return float2(dd) * float2(sm);
}
inline float lk_q6k_s(const device uchar* meta_row, uint k) {  // s = d sc of value k of the row
  const device uchar* mb = meta_row + (k / 256) * 20;
  return float(*reinterpret_cast<const device half*>(mb + 16)) * float(as_type<char>(mb[(k % 256) / 16]));
}
