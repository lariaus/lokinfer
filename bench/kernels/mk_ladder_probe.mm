// Megakernel feature ladder (K6 v5 tooling, docs/optimization-diaries/llama3-1b-megakernel-iphone-gpu.md 2026-12-14).
// The K2 probe (persistent_probe.mm) streams the Llama-3.2-1B layer GEMVs at 111.3 GB/s inside one persistent grid;
// the megakernel's layers run ~4 % slower. This probe starts from the K2 chain and adds the megakernel's features one
// at a time, each as a compile-time macro set over ONE kernel source, so the step that costs shows up as a row:
//   NROW   rows per simdgroup (8 = K2 layout, 1 = megakernel: one row per simdgroup, round robin over the grid)
//   SWI    gate/up as SwiGLU pairs (row r and row FF + r in one simdgroup, output FF rows) instead of 16384 plain rows
//   SLICE  the megakernel's row arithmetic (8 slices of 32 lanes x 16 halves, one accumulator per slice) vs K2's
//          (lane reads 8 halves at stride 256, one accumulator)
//   STAGE  activation staged as halves in threadgroup memory (all 256 threads + threadgroup barrier) vs read in place
//   RMS    rmsnorm scale (sum of squares + threadgroup reduction) before the qkv and gate/up GEMVs, gamma multiply
//   EXTRA  extra grid barriers per layer (the megakernel's attention + combine phases), with tiny work between
//   G      persistent threadgroups (7 = one per core, 14 = the megakernel's two per core)
// Barrier: the megakernel's split counter barrier (threadgroup barrier, one thread: fence + relaxed add, spin, fence).
// Output: one JSON object per line prefixed "LOKINFER_LADDER ", then "LOKINFER_LADDER_DONE". LokiHost --run-mk-ladder.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace lk::bench {
void runMkLadderProbe(int runs, const std::string& only);
}

namespace {

const char* kLadderSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Op { uint w_off; uint n; uint k; uint flags; };  // flags: 1 rmsnorm, 2 swiglu pair, 4 extra phases after
constant uint ACT = 16384;
constant uint SPIN_LIMIT = 1u << 20;
#if XF
#define AT float
#define AT4 float4
#else
#define AT half
#define AT4 half4
#endif
#if STAGE
#define XS threadgroup const half
#define XS4 threadgroup const half4
#else
#define XS device coherent(device) const AT
#define XS4 device coherent(device) const AT4
#endif

kernel void fillw(device half* W [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
  uint h = gid * 2654435761u; h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
  W[gid] = half(float(h & 0xffffu) / 32768.0f - 1.0f);
}
)MSL";

const char* kLadderBody = R"MSL(
#define LDX(x, i) float4(*reinterpret_cast<XS4*>((x) + (i)))
#define LDW(w, i) float4(*reinterpret_cast<const device half4*>((w) + (i)))

// out = dot(x * gam?, w[row]) with the selected arithmetic; returns the full row sum (all lanes)
inline float row_dot(XS* x, const device half* gam, bool norm, const device half* w, uint k, uint lane) {
#if SLICE
  float tot = 0.0f;
  for (uint s = 0; s < 8; ++s) {
    float acc = 0.0f;
    for (uint k0 = (s * 32 + lane) * 16; k0 < k; k0 += 8 * 32 * 16) {
      float d = 0.0f;
      for (uint i = 0; i < 16; i += 4) {
        float4 xv = LDX(x, k0 + i);
        if (norm) xv *= LDW(gam, k0 + i);
        d += dot(xv, LDW(w, k0 + i));
      }
      acc += d;
    }
    tot += simd_sum(acc);
  }
  return tot;
#else
  float acc = 0.0f;
  for (uint kk = lane * 8; kk < k; kk += 256) {
    float4 x0 = LDX(x, kk), x1 = LDX(x, kk + 4);
    if (norm) { x0 *= LDW(gam, kk); x1 *= LDW(gam, kk + 4); }
    acc += dot(x0, LDW(w, kk)) + dot(x1, LDW(w, kk + 4));
  }
  return simd_sum(acc);
#endif
}

inline bool gbar(device atomic_uint* ctr, device atomic_uint* flag, uint target, uint tid, threadgroup uint* ab) {
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed);
    uint n = 0;
    bool to = false;
    while (atomic_load_explicit(ctr, memory_order_relaxed) < target)
      if (++n > SPIN_LIMIT) { to = true; break; }
    if (to) atomic_store_explicit(flag, 1u, memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    *ab = to ? 1u : atomic_load_explicit(flag, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return *ab == 0u;
}

#if K2COPY
// bisect control: the K2 probe's gemv_block + p_spin barrier verbatim (persistent_probe.mm), floats in place
inline void k2_gemv_block(device const half* W, device coherent(device) AT* x, device coherent(device) AT* y,
                          uint k, float scale, uint blk, uint sg, uint lane) {
  uint row0 = (blk * 8 + sg) * 8;
  float acc[8];
  for (uint r = 0; r < 8; ++r) acc[r] = 0.0f;
  for (uint kk = lane * 8; kk < k; kk += 256) {
    float4 x0 = float4(*(device coherent(device) const AT4*)(x + kk));
    float4 x1 = float4(*(device coherent(device) const AT4*)(x + kk + 4));
    for (uint r = 0; r < 8; ++r) {
      device const half* w = W + ulong(row0 + r) * k + kk;
      acc[r] += dot(float4(*(device const half4*)w), x0) + dot(float4(*(device const half4*)(w + 4)), x1);
    }
  }
  for (uint r = 0; r < 8; ++r) {
    float a = simd_sum(acc[r]);
#if K2MOD & 1
    if (lane == 0) y[(row0 + r) % ACT] = AT(a * scale);
#else
    if (lane == 0) y[row0 + r] = AT(a * scale);
#endif
  }
}
// one row per simdgroup, K2's lane map (8 floats per lane, stride 256), K2's function shape
inline void k2_row1(device const half* W, device coherent(device) AT* x, device coherent(device) AT* y,
                    uint k, float scale, uint row, uint lane) {
  float acc = 0.0f;
  for (uint kk = lane * 8; kk < k; kk += 256) {
    float4 x0 = float4(*(device coherent(device) const AT4*)(x + kk));
    float4 x1 = float4(*(device coherent(device) const AT4*)(x + kk + 4));
    device const half* w = W + ulong(row) * k + kk;
    acc += dot(float4(*(device const half4*)w), x0) + dot(float4(*(device const half4*)(w + 4)), x1);
  }
  acc = simd_sum(acc);
  if (lane == 0) y[row] = AT(acc * scale);
}
// one row per simdgroup with the megakernel's slice arithmetic (8 slices x 32 lanes x 16 values, simd_sum per slice)
inline void k2_slice_row(device const half* W, device coherent(device) AT* x, device coherent(device) AT* y,
                         uint k, float scale, uint row, uint lane) {
  float acc[8];
  for (uint s = 0; s < 8; ++s) {
    acc[s] = 0.0f;
    for (uint k0 = (s * 32 + lane) * 16; k0 < k; k0 += 8 * 32 * 16) {
      device const half* w = W + ulong(row) * k + k0;
      float d = 0.0f;
      for (uint i = 0; i < 16; i += 4)
        d += dot(float4(*(device coherent(device) const AT4*)(x + k0 + i)), float4(*(device const half4*)(w + i)));
      acc[s] += d;
    }
  }
  float a = 0.0f;
  for (uint s = 0; s < 8; ++s) a += simd_sum(acc[s]);
  if (lane == 0) y[row] = AT(a * scale);
}
// the full candidate in K2's function form: 8 weight rows per simdgroup, x in place, rmsnorm scale per simdgroup from
// x in place (no threadgroup barrier), gamma, SwiGLU as 4 gate + 4 up rows -> 4 outputs
inline float kf_rms(device coherent(device) AT* x, uint k, uint lane) {
  float ss = 0.0f;
  for (uint kk = lane * 8; kk < k; kk += 256) {
    float4 a = float4(*(device coherent(device) const AT4*)(x + kk));
    float4 b = float4(*(device coherent(device) const AT4*)(x + kk + 4));
    ss += dot(a, a) + dot(b, b);
  }
  return rsqrt(simd_sum(ss) / float(k) + 1e-5f);
}
inline void kf_block(device const half* W, device coherent(device) AT* x, device coherent(device) AT* y,
                     const device half* gam, uint k, float scale, uint row0, uint lane, uint nrows_out, bool norm,
                     bool swi, uint ff) {
  float acc[8];
  ulong rows[8];
  for (uint r = 0; r < 8; ++r) {
    acc[r] = 0.0f;
    rows[r] = swi ? (r < 4 ? row0 + r : ff + row0 + r - 4) : row0 + r;
  }
  for (uint kk = lane * 8; kk < k; kk += 256) {
    float4 x0 = float4(*(device coherent(device) const AT4*)(x + kk));
    float4 x1 = float4(*(device coherent(device) const AT4*)(x + kk + 4));
    if (norm) {
      x0 *= float4(*(const device half4*)(gam + kk));
      x1 *= float4(*(const device half4*)(gam + kk + 4));
    }
    for (uint r = 0; r < 8; ++r) {
      device const half* w = W + rows[r] * k + kk;
      acc[r] += dot(float4(*(device const half4*)w), x0) + dot(float4(*(device const half4*)(w + 4)), x1);
    }
  }
  for (uint r = 0; r < 8; ++r) acc[r] = simd_sum(acc[r]) * scale;
  if (lane == 0) {
    if (swi)
      for (uint r = 0; r < 4; ++r) y[row0 + r] = AT(acc[r] / (1.0f + exp(-acc[r])) * acc[r + 4]);
    else
      for (uint r = 0; r < 8; ++r) y[row0 + r] = AT(acc[r]);
  }
}
[[kernel, persistent, forward_progress_usage(simdgroup_parallel)]] void ladder(device const half* W [[buffer(0)]],
    device coherent(device) AT* act [[buffer(1)]], constant Op* ops [[buffer(2)]], constant uint& nops [[buffer(3)]],
    device atomic_uint* ctr [[buffer(4)]], device atomic_uint* flag [[buffer(5)]],
    device const half* gam [[buffer(6)]], device coherent(device) half* scratch [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint tg_abort;
  uint extra_done = 0;  // extra barriers passed (EXTRA)
  for (uint i = 0; i < nops; ++i) {
    Op o = ops[i];
    const uint n = (o.flags & 2u) ? o.n * 2 : o.n;
    device coherent(device) AT* x = act + (i & 1) * ACT;
    device coherent(device) AT* y = act + ((i + 1) & 1) * ACT;
    uint nblk = n / 64;
#if K2MOD & 8
    {  // F0's inline row loop
      const uint NW = G * 8, w0 = tg * 8 + sg;
      const float sc = sqrt(3.0f / float(o.k));
      const device half* wb = W + o.w_off;
#if K2MOD & 512
      {
        const bool norm = (o.flags & 1u) != 0u, swi = (o.flags & 2u) != 0u;
        const float rs = norm ? kf_rms(x, o.k, lane) : 1.0f;
        const uint step = swi ? 4u : 8u, nout = swi ? o.n : n;  // swi: 4 outputs (8 weight rows) per call
        for (uint u0 = w0 * step; u0 < nout; u0 += NW * step)
          kf_block(W + o.w_off, x, y, gam, o.k, sc * rs, u0, lane, nout, norm, swi, o.n);
      }
      if (false) {
        uint u0 = 0;
#elif K2MOD & 128
      for (uint u = w0; u < n; u += NW) k2_row1(W + o.w_off, x, y, o.k, sc, u, lane);  // one row / simdgroup
      if (false) {
        uint u0 = 0;
#elif K2MOD & 256
      for (uint u = w0; u < n; u += NW) k2_slice_row(W + o.w_off, x, y, o.k, sc, u, lane);  // slice rows
      if (false) {
        uint u0 = 0;
#elif K2MOD & 64
      for (uint u0 = w0 * 8; u0 < n; u0 += NW * 8)  // F0's loop, K2's function as the body (row0 = u0)
        k2_gemv_block(W + o.w_off, x, y, o.k, sc, (u0 / 8 - sg) / 8, sg, lane);
      if (false) {
        uint u0 = 0;
#elif K2MOD & 16
      for (uint b = tg; b < nblk; b += G) {  // K2's block loop (bound uniform per threadgroup), rows as K2
        const uint u0 = (b * 8 + sg) * 8;
#else
      for (uint u0 = w0 * 8; u0 < n; u0 += NW * 8) {
#endif
        float acc[8];
        for (uint r = 0; r < 8; ++r) acc[r] = 0.0f;
        for (uint kk = lane * 8; kk < o.k; kk += 256) {
          float4 x0 = float4(*(device coherent(device) const AT4*)(x + kk));
          float4 x1 = float4(*(device coherent(device) const AT4*)(x + kk + 4));
          for (uint r = 0; r < 8; ++r) {
#if K2MOD & 32
            device const half* w = W + o.w_off + ulong(u0 + r) * o.k + kk;  // K2's addressing
            acc[r] += dot(float4(*(device const half4*)w), x0) + dot(float4(*(device const half4*)(w + 4)), x1);
#else
            const device half* w = wb + size_t(u0 + r) * o.k;
            acc[r] += dot(float4(*(device const half4*)(w + kk)), x0) + dot(float4(*(device const half4*)(w + kk + 4)), x1);
#endif
          }
        }
        for (uint r = 0; r < 8; ++r) {
          const float a = simd_sum(acc[r]);
          if (lane == 0) y[u0 + r] = AT(a * sc);
        }
      }
    }
#else
    for (uint b = tg; b < nblk; b += G) k2_gemv_block(W + o.w_off, x, y, o.k, sqrt(3.0f / float(o.k)), b, sg, lane);
#endif
    if (i + 1 == nops) break;
#if K2MOD & 2
    if (!gbar(ctr, flag, (i + 1 + extra_done) * G, tid, &tg_abort)) return;
    continue;
#endif
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed);
      uint target = (i + 1 + extra_done) * G;
      uint nn = 0;
      bool ab = false;
      while (atomic_load_explicit(ctr, memory_order_relaxed) < target) {
        if (++nn > SPIN_LIMIT) { ab = true; break; }
      }
      if (ab) atomic_store_explicit(flag, 1u, memory_order_relaxed);
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      tg_abort = ab ? 1u : atomic_load_explicit(flag, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_abort) return;
#if EXTRA
    if (o.flags & 4u) {  // attention + combine phases: tiny work, more barriers (targets continue the count)
      for (uint e = 0; e < EXTRA; ++e) {
        if (tg < 4) scratch[tg * 256 + tid] = half(float(scratch[tg * 256 + tid]) * 0.5f + float(e));
        ++extra_done;
        if (!gbar(ctr, flag, (i + 1 + extra_done) * G, tid, &tg_abort)) return;
      }
    }
#endif
  }
}
#else
[[kernel, persistent, forward_progress_usage(simdgroup_parallel)]] void ladder(device const half* W [[buffer(0)]], device coherent(device) AT* act [[buffer(1)]],
                   constant Op* ops [[buffer(2)]], constant uint& nops [[buffer(3)]],
                   device atomic_uint* ctr [[buffer(4)]], device atomic_uint* flag [[buffer(5)]],
                   device const half* gam [[buffer(6)]], device coherent(device) half* scratch [[buffer(7)]],
                   uint tg [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                   uint tid [[thread_index_in_threadgroup]]) {
#if STAGE
  threadgroup half xs_tg[8192];
#endif
  threadgroup float red[8];
  threadgroup uint ab;
  const uint NW = G * 8, w0 = tg * 8 + sg;
  uint k = 0;
  for (uint i = 0; i < nops; ++i) {
    const Op o = ops[i];
    device coherent(device) AT* x = act + (i & 1) * ACT;
    device coherent(device) AT* y = act + ((i + 1) & 1) * ACT;
#if STAGE
    for (uint j = tid * 4; j < o.k; j += 1024)
      *reinterpret_cast<threadgroup half4*>(xs_tg + j) = half4(*reinterpret_cast<device coherent(device) AT4*>(x + j));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    XS* xp = xs_tg;
#else
    XS* xp = x;
#endif
    const bool norm = RMS && (o.flags & 1u);
    float rs = 1.0f;
#if RMS
    if (norm) {
      float ss = 0.0f;
      for (uint j = tid * 16; j < o.k; j += 256 * 16)
        for (uint q = 0; q < 16; q += 4) { float4 v = LDX(xp, j + q); ss += dot(v, v); }
      ss = simd_sum(ss);
      if (lane == 0) red[sg] = ss;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float t = 0.0f;
      for (uint q = 0; q < 8; ++q) t += red[q];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      rs = rsqrt(t / float(o.k) + 1e-5f);
    }
#endif
    const float sc = sqrt(3.0f / float(o.k));  // K2: keeps the activation variance
    const device half* wb = W + o.w_off;
    if (SWI && (o.flags & 2u)) {
      for (uint u = w0; u < o.n; u += NW) {
        const float g = row_dot(xp, gam, norm, wb + size_t(u) * o.k, o.k, lane) * rs * sc;
        const float v = row_dot(xp, gam, norm, wb + size_t(o.n + u) * o.k, o.k, lane) * rs * sc;
        if (lane == 0) y[u] = AT(g / (1.0f + exp(-g)) * v);
      }
    } else {
      const uint n = (o.flags & 2u) ? o.n * 2 : o.n;  // SWI off: gate|up as 2 FF plain rows (K2's shape)
      for (uint u0 = w0 * NROW; u0 < n; u0 += NW * NROW) {
#if NROW == 1
        const float a = row_dot(xp, gam, norm, wb + size_t(u0) * o.k, o.k, lane);
        if (lane == 0) y[u0 % ACT] = AT(a * rs * sc);
#else
        float acc[NROW];
        for (uint r = 0; r < NROW; ++r) acc[r] = 0.0f;
        for (uint kk = lane * 8; kk < o.k; kk += 256) {
          float4 x0 = LDX(xp, kk), x1 = LDX(xp, kk + 4);
          if (norm) { x0 *= LDW(gam, kk); x1 *= LDW(gam, kk + 4); }
          for (uint r = 0; r < NROW; ++r) {
            const device half* w = wb + size_t(u0 + r) * o.k;
            acc[r] += dot(x0, LDW(w, kk)) + dot(x1, LDW(w, kk + 4));
          }
        }
        for (uint r = 0; r < NROW; ++r) {
          const float a = simd_sum(acc[r]);
          if (lane == 0) y[(u0 + r) % ACT] = AT(a * rs * sc);
        }
#endif
      }
    }
    if (i + 1 == nops) break;
    if (!gbar(ctr, flag, ++k * G, tid, &ab)) return;
#if EXTRA
    if (o.flags & 4u) {  // the attention + combine phases: a few groups touch a little scratch, two more barriers
      for (uint e = 0; e < EXTRA; ++e) {
        if (tg < 4) scratch[tg * 256 + tid] = half(float(scratch[tg * 256 + tid]) * 0.5f + float(e));
        if (!gbar(ctr, flag, ++k * G, tid, &ab)) return;
      }
    }
#endif
  }
}
#endif  // K2COPY
)MSL";

void emitL(const std::string& s) {
  std::printf("LOKINFER_LADDER %s\n", s.c_str());
  std::fflush(stdout);
}

std::string escL(NSString* s) {
  std::string r = s ? s.UTF8String : "";
  std::string o;
  for (char c : r) {
    if (c == '"' || c == '\\') o += '\\';
    if (c == '\n') { o += "\\n"; continue; }
    o += c;
  }
  return o;
}

struct LOp { uint32_t w_off, n, k, flags; };

struct Variant {
  std::string name;
  int nrow, swi, slice, stage, rms, extra;
  int xf = 0;  // activations as floats (x read in place through coherent float4 loads, as K2)
  int k2copy = 0;
  int k2mod = 0;  // bisect bits toward F0: 1 % ACT store, 2 gbar helper, 8 inline row loop
};

double pctL(std::vector<double> v, double p) {
  if (v.empty()) return NAN;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, (size_t)std::lround(p * (v.size() - 1)))];
}

}  // namespace

void lk::bench::runMkLadderProbe(int runs, const std::string& only) {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    emitL(std::string("{\"what\": \"device\", \"gpu\": \"") + escL(dev.name) + "\", \"runs\": " + std::to_string(runs) + "}");

    // 8 Llama-3.2-1B layers: qkv 3072x2048 (norm), O 2048x2048, gate|up 2 x 8192 x 2048 (norm, pair), down 2048x8192
    const int layers = 8;
    std::vector<LOp> ops;
    uint64_t off = 0, bytes = 0;
    auto add = [&](uint32_t rows, uint32_t n, uint32_t k, uint32_t flags) {
      ops.push_back({(uint32_t)off, n, k, flags});
      off += (uint64_t)rows * k;
      off = (off + 255) & ~uint64_t(255);
      bytes += (uint64_t)rows * k * 2;
    };
    for (int l = 0; l < layers; ++l) {
      add(3072, 3072, 2048, 1 | 4);
      add(2048, 2048, 2048, 0);
      add(16384, 8192, 2048, 1 | 2);
      add(2048, 2048, 8192, 0);
    }
    const uint64_t poolHalves = off + 256;
    id<MTLBuffer> W = [dev newBufferWithLength:poolHalves * 2 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> act = [dev newBufferWithLength:2 * 16384 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> ctr = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> flag = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> gam = [dev newBufferWithLength:8192 * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> scratch = [dev newBufferWithLength:4096 * 2 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (!W) { emitL("{\"what\": \"abort\", \"reason\": \"weight alloc\"}"); std::printf("LOKINFER_LADDER_DONE\n"); return; }
    {
      __fp16* g = (__fp16*)gam.contents;
      for (int j = 0; j < 8192; ++j) g[j] = (__fp16)(1.0f + 0.25f * std::sin(0.1f * j));
      std::memset(scratch.contents, 0, 4096 * 2);
    }
    emitL("{\"what\": \"set\", \"layers\": " + std::to_string(layers) + ", \"ops\": " + std::to_string(ops.size()) +
          ", \"bytes\": " + std::to_string(bytes) + "}");

    auto compile = [&](const Variant& v, std::string* err) -> id<MTLLibrary> {
      MTLCompileOptions* co = [MTLCompileOptions new];
      co.languageVersion = MTLLanguageVersion4_1;
      co.preprocessorMacros = @{@"NROW": @(v.nrow), @"SWI": @(v.swi), @"SLICE": @(v.slice), @"STAGE": @(v.stage),
                                @"RMS": @(v.rms), @"EXTRA": @(v.extra), @"XF": @(v.xf), @"K2COPY": @(v.k2copy), @"K2MOD": @(v.k2mod)};
      std::string src = std::string(kLadderSrc) + kLadderBody;
      NSError* e = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:@(src.c_str()) options:co error:&e];
      if (err) *err = escL(e.localizedDescription);
      return lib;
    };

    {  // weights once
      std::string e;
      id<MTLLibrary> lib = compile({"fill", 1, 1, 1, 1, 1, 0}, &e);
      if (!lib) { emitL("{\"what\": \"abort\", \"error\": \"" + e + "\"}"); std::printf("LOKINFER_LADDER_DONE\n"); return; }
      NSError* pe = nil;
      id<MTLComputePipelineState> fill = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fillw"] error:&pe];
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:fill];
      [enc setBuffer:W offset:0 atIndex:0];
      [enc dispatchThreads:MTLSizeMake(poolHalves, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    }

    // the ladder: each row adds one megakernel feature to the previous one
    // Every variant stages x in threadgroup memory: in place (coherent(device) loads in the K loop) the K2 layout ran
    // 64.8 ms per 8 layers on the A20 Pro (15 GB/s) and one row per simdgroup hung the GPU (2026-12-14): coherent
    // loads are not cached, so x is re-read from the coherence point by every row group.
    std::vector<Variant> vars = {
        {"L0_k2_stage", 8, 0, 0, 1, 0, 0},   // K2 layout (8 rows / simdgroup, lane stride 256) + staging
        {"L1_row1", 1, 0, 0, 1, 0, 0},       // one row per simdgroup
        {"L2_swi", 1, 1, 0, 1, 0, 0},        // gate/up as SwiGLU pairs
        {"L3_slice", 1, 1, 1, 1, 0, 0},      // the megakernel's row arithmetic (8 slices, 16 halves / lane)
        {"L4_rms", 1, 1, 1, 1, 1, 0},        // rmsnorm
        {"L5_extra2", 1, 1, 1, 1, 1, 2},     // + attention / combine barriers = the megakernel's 6 phases
        {"X_row2", 2, 1, 0, 1, 1, 2},        // control: 2 rows / simdgroup, K2 lane map, all features
        {"X_row4", 4, 1, 0, 1, 1, 2},        // control: 4 rows / simdgroup
        // x as floats read in place (coherent float4 loads, no staging, no threadgroup barrier), as K2
        {"K2copy", 8, 0, 0, 0, 0, 0, 1, 1},  // bisect: K2's kernel text in this harness
        {"K2m1", 8, 0, 0, 0, 0, 0, 1, 1, 1},
        {"K2m2", 8, 0, 0, 0, 0, 0, 1, 1, 2},
        {"K2m8", 8, 0, 0, 0, 0, 0, 1, 1, 8},
        {"K2m11", 8, 0, 0, 0, 0, 0, 1, 1, 11},
        {"K2m24", 8, 0, 0, 0, 0, 0, 1, 1, 24},  // inline + K2's block loop
        {"K2m40", 8, 0, 0, 0, 0, 0, 1, 1, 40},  // inline + K2's addressing
        {"K2m56", 8, 0, 0, 0, 0, 0, 1, 1, 56},  // inline + both
        {"K2m72", 8, 0, 0, 0, 0, 0, 1, 1, 72},  // F0's row loop calling K2's function
        {"K2r1", 8, 0, 0, 0, 0, 0, 1, 1, 136},  // one row / simdgroup, K2 lane map, in place, function
        {"K2s1", 8, 0, 0, 0, 0, 0, 1, 1, 264},  // one row / simdgroup, slice arithmetic, in place, function
        {"KF", 8, 1, 0, 0, 1, 0, 1, 1, 512},    // candidate: 8 rows, in place, SwiGLU 4+4, rmsnorm per simdgroup
        {"KF_x2", 8, 1, 0, 0, 1, 2, 1, 1, 512}, // + 2 barriers / layer (6 phases)
        {"KFh", 8, 1, 0, 0, 1, 0, 0, 1, 512},   // KF with HALF activations in place (no float copies)
        {"KFh_x2", 8, 1, 0, 0, 1, 2, 0, 1, 512},
        {"K2h", 8, 0, 0, 0, 0, 0, 0, 1, 0},     // K2's function with half activations
        {"F0_k2", 8, 0, 0, 0, 0, 0, 1},      // = the K2 probe (8.72 ms expected)
        {"F_row4_all", 4, 1, 0, 0, 1, 2, 1}, // 4 rows / simdgroup, SwiGLU, rmsnorm, 6 phases
        {"F_row2_all", 2, 1, 0, 0, 1, 2, 1},
        {"F_slice_all", 1, 1, 1, 0, 1, 2, 1},// the megakernel's rows (1 / simdgroup, slices) with x in place
    };
    if (!only.empty()) {  // "--ladder-only=A,B": run just these variants (comma separated names)
      std::vector<Variant> keep;
      for (auto& v : vars)
        if (("," + only + ",").find("," + v.name + ",") != std::string::npos) keep.push_back(v);
      vars = keep;
    }
    struct Pipe { Variant v; id<MTLComputePipelineState> p; std::string err; long regsHint = 0; };
    std::vector<Pipe> pipes;
    for (auto& v : vars) {
      std::string e;
      id<MTLLibrary> lib = compile(v, &e);
      id<MTLComputePipelineState> p = nil;
      if (lib) {
        NSError* pe = nil;
        MTLComputePipelineDescriptor* d = [MTLComputePipelineDescriptor new];
        d.computeFunction = [lib newFunctionWithName:@"ladder"];
        d.optimizeForPersistentKernel = YES;  // the megakernel's pipeline setup (mk_pipeline.cpp)
        d.forwardProgressUsage = MTLForwardProgressUsageSIMDGroupParallel;
        p = [dev newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&pe];
        if (!p) e = escL(pe.localizedDescription);
      }
      const long rec = p ? (long)[p recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:MTLSizeMake(256, 1, 1)] : 0;
      emitL("{\"what\": \"pipeline\", \"variant\": \"" + v.name + "\", \"ok\": " + (p ? "true" : "false") +
            ", \"max_threads\": " + std::to_string(p ? (long)p.maxTotalThreadsPerThreadgroup : 0) +
            ", \"recommended_tgs_256\": " + std::to_string(rec) + ", \"error\": \"" + e + "\"}");
      pipes.push_back({v, p, e});
    }

    uint32_t nops = (uint32_t)ops.size();
    auto runOne = [&](Pipe& pp, NSUInteger G, int pass) -> int {
      std::vector<double> ms;
      int timeouts = 0, errors = 0, mism = 0;
      uint32_t ref = 0;
      std::string err;
      for (int r = -3; r < runs; ++r) {
        for (int j = 0; j < 16384; ++j) {
          const float v = std::sin(0.37f * j) + 0.5f * std::cos(0.011f * j);
          if (pp.v.xf) ((float*)act.contents)[j] = v;
          else ((__fp16*)act.contents)[j] = (__fp16)v;
        }
        std::memset((char*)act.contents + 16384 * (pp.v.xf ? 4 : 2), 0, 16384 * (pp.v.xf ? 4 : 2));
        std::memset(ctr.contents, 0, 16);
        std::memset(flag.contents, 0, 16);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pp.p];
        [enc setBuffer:W offset:0 atIndex:0];
        [enc setBuffer:act offset:0 atIndex:1];
        [enc setBytes:ops.data() length:ops.size() * sizeof(LOp) atIndex:2];
        [enc setBytes:&nops length:4 atIndex:3];
        [enc setBuffer:ctr offset:0 atIndex:4];
        [enc setBuffer:flag offset:0 atIndex:5];
        [enc setBuffer:gam offset:0 atIndex:6];
        [enc setBuffer:scratch offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
          errors++;
          if (err.empty()) err = escL(cb.error.localizedDescription);  // the first error (later ones are "ignored")
          if (errors >= 3) break;
          continue;
        }
        float s = 0.0f;
        for (int j = 0; j < 2048; ++j)
          s += pp.v.xf ? ((const float*)act.contents)[(nops & 1) * 16384 + j]
                       : (float)((const __fp16*)act.contents)[(nops & 1) * 16384 + j];
        uint32_t bits;
        std::memcpy(&bits, &s, 4);
        bool to = ((uint32_t*)flag.contents)[0] != 0;
        if (r == -3) ref = bits;
        if (r < 0) continue;
        if (to) timeouts++;
        else if (bits != ref) mism++;
        ms.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
      }
      double med = pctL(ms, 0.5);
      char buf[1024];
      std::snprintf(buf, sizeof buf,
                    "{\"what\": \"ladder\", \"variant\": \"%s\", \"pass\": %d, \"G\": %lu, \"runs\": %zu, "
                    "\"ms_med\": %.4f, \"ms_p10\": %.4f, \"ms_p90\": %.4f, \"ms_16_layers\": %.3f, \"GBps\": %.1f, "
                    "\"nondeterministic\": %d, \"timeouts\": %d, \"errors\": %d, \"error\": \"%s\"}",
                    pp.v.name.c_str(), pass, (unsigned long)G, ms.size(), med, pctL(ms, 0.1), pctL(ms, 0.9),
                    med * 16.0 / layers, (double)bytes / (med * 1e-3) / 1e9, mism, timeouts, errors, err.c_str());
      emitL(buf);
      return errors;
    };
    // two passes in opposite orders (thermal drift shows up as a pass difference)
    std::vector<NSUInteger> grids = {7, 14};
    if (const char* g = std::getenv("LK_LADDER_G")) grids = {(NSUInteger)std::atoi(g)};  // Mac control: 1 group
    for (int pass = 0; pass < 2; ++pass)
      for (NSUInteger G : grids)
        for (size_t vi = 0; vi < pipes.size(); ++vi) {
          Pipe& pp = pipes[pass == 0 ? vi : pipes.size() - 1 - vi];
          if (pp.p && runOne(pp, G, pass) > 0) {  // a GPU error poisons the process: later submissions are ignored
            std::printf("LOKINFER_LADDER_DONE\n");
            std::fflush(stdout);
            return;
          }
        }
    std::printf("LOKINFER_LADDER_DONE\n");
    std::fflush(stdout);
  }
}

#ifdef LK_LADDER_MAIN
int main(int argc, char** argv) {
  lk::bench::runMkLadderProbe(argc > 1 ? std::atoi(argv[1]) : 50, argc > 2 ? argv[2] : "");
  return 0;
}
#endif
