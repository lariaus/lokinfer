// Persistent-kernel / megakernel probe (docs/impl-notes/megakernels-apple-gpu-research.md, "On-device results").
// Self-contained ObjC++ (classic Metal API, MSL compiled at run time with language 4.1):
//   1. pipeline probe: [[persistent]] + forward_progress_usage(simdgroup_parallel) kernels using
//      atomic_wait_explicit_simdgroup / atomic_notify_all_simdgroup, descriptor optimizeForPersistentKernel = YES and
//      forwardProgressUsage = simdGroupParallel; recommendedPersistentThreadgroupsPerGrid at 32 / 128 / 256 / 1024.
//   2. dependent-GEMV chain microbench: (A) one dispatch per op (serial encoder), (B) one persistent grid with a
//      device-atomic barrier between ops (spin or atomic_wait; bounded, timeout flag), (B+P) B with the next op's
//      first weight block loaded (cache-warming loads) before the barrier. Per-op fixed cost from a fit over three
//      shape sizes, checksum vs (A) on every run, timeouts.
// Output: one JSON object per line, prefixed "LOKINFER_PROBE ", then "LOKINFER_PROBE_DONE".
// Used by LokiHost (`--run-probe`, on demand only) and by a Mac CLI built straight from this file (-DLK_PROBE_MAIN).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace lk::bench {
void runPersistentProbe(int runs, int coresGuess);
}

namespace {

const char* kSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Op { uint w_off; uint n; uint k; float scale; };
constant uint R = 8;          // rows per simdgroup (64 rows per 256-thread threadgroup)
constant uint ACT = 16384;    // floats per activation half
constant uint SPIN_LIMIT = 1u << 20;
constant uint WAIT_LIMIT = 1u << 20;

kernel void fillw(device half* W [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
  uint h = gid * 2654435761u; h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
  W[gid] = half(float(h & 0xffffu) / 32768.0f - 1.0f);
}

inline void gemv_block(device const half* W, device coherent(device) float* x, device coherent(device) float* y,
                       uint k, float scale, uint blk, uint sg, uint lane) {
  uint row0 = (blk * 8 + sg) * R;
  float acc[R];
  for (uint r = 0; r < R; ++r) acc[r] = 0.0f;
  for (uint kk = lane * 8; kk < k; kk += 256) {
    float4 x0 = *(device coherent(device) const float4*)(x + kk);
    float4 x1 = *(device coherent(device) const float4*)(x + kk + 4);
    for (uint r = 0; r < R; ++r) {
      device const half* w = W + ulong(row0 + r) * k + kk;
      acc[r] += dot(float4(*(device const half4*)w), x0) + dot(float4(*(device const half4*)(w + 4)), x1);
    }
  }
  for (uint r = 0; r < R; ++r) {
    float a = simd_sum(acc[r]);
    if (lane == 0) y[row0 + r] = a * scale;
  }
}

kernel void gemv_op(device const half* W [[buffer(0)]], device coherent(device) float* act [[buffer(1)]],
                    constant Op* ops [[buffer(2)]], constant uint& i [[buffer(3)]],
                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  Op o = ops[i];
  gemv_block(W + o.w_off, act + (i & 1) * ACT, act + ((i + 1) & 1) * ACT, o.k, o.scale, tg, sg, lane);
}

template <bool WAIT, bool PF>
inline void persist_body(device const half* W, device coherent(device) float* act, constant Op* ops, uint nops,
                         device atomic_uint* ctr, device atomic_uint* flag, device float* sink, uint G,
                         uint tg, uint sg, uint lane, uint tid, threadgroup uint* tg_abort) {
  for (uint i = 0; i < nops; ++i) {
    Op o = ops[i];
    device coherent(device) float* x = act + (i & 1) * ACT;
    device coherent(device) float* y = act + ((i + 1) & 1) * ACT;
    uint nblk = o.n / 64;
    for (uint b = tg; b < nblk; b += G) gemv_block(W + o.w_off, x, y, o.k, o.scale, b, sg, lane);
    if (i + 1 == nops) break;
    float pf = 0.0f;
    if (PF) {  // next op's first block for this threadgroup: one load per 128-byte line, issued before the barrier
      Op p = ops[i + 1];
      if (tg < p.n / 64) {
        uint row0 = (tg * 8 + sg) * R;
        device const half* w = W + p.w_off + ulong(row0) * p.k;
        uint tot = R * p.k;
        for (uint e = lane * 64; e < tot; e += 32 * 64) pf += float(w[e]);
      }
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (WAIT) {
      if (sg == 0) {
        if (lane == 0) {
          atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
          atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed);
        }
        simdgroup_barrier(mem_flags::mem_none);
        atomic_notify_all_simdgroup(ctr);
        uint target = (i + 1) * G;
        uint v = simd_broadcast_first(atomic_load_explicit(ctr, memory_order_relaxed));
        uint n = 0;
        bool ab = false;
        while (v < target) {
          atomic_wait_explicit_simdgroup(ctr, v, memory_order_relaxed);
          v = simd_broadcast_first(atomic_load_explicit(ctr, memory_order_relaxed));
          if (++n > WAIT_LIMIT) { ab = true; break; }
        }
        if (lane == 0) {
          if (ab) atomic_store_explicit(flag, 1u, memory_order_relaxed);
          atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
          *tg_abort = ab ? 1u : atomic_load_explicit(flag, memory_order_relaxed);
        }
      }
    } else if (tid == 0) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed);
      uint target = (i + 1) * G;
      uint n = 0;
      bool ab = false;
      while (atomic_load_explicit(ctr, memory_order_relaxed) < target) {
        if (++n > SPIN_LIMIT) { ab = true; break; }
      }
      if (ab) atomic_store_explicit(flag, 1u, memory_order_relaxed);
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      *tg_abort = ab ? 1u : atomic_load_explicit(flag, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (PF && pf == -12345.0f) sink[0] = pf;  // keeps the prefetch loads alive
    if (*tg_abort) return;
  }
}

#define LK_ARGS device const half* W [[buffer(0)]], device coherent(device) float* act [[buffer(1)]], \
  constant Op* ops [[buffer(2)]], constant uint& nops [[buffer(3)]], device atomic_uint* ctr [[buffer(4)]], \
  device atomic_uint* flag [[buffer(5)]], device float* sink [[buffer(6)]], \
  uint tg [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], \
  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
  uint tid [[thread_index_in_threadgroup]]
#define LK_CALL(W8, P8) threadgroup uint ab; persist_body<W8, P8>(W, act, ops, nops, ctr, flag, sink, G, tg, sg, lane, tid, &ab);

kernel void p_spin(LK_ARGS) { LK_CALL(false, false) }
kernel void p_spin_pf(LK_ARGS) { LK_CALL(false, true) }
[[kernel, persistent, forward_progress_usage(simdgroup_parallel)]] void fp_spin(LK_ARGS) { LK_CALL(false, false) }
[[kernel, persistent, forward_progress_usage(simdgroup_parallel)]] void fp_spin_pf(LK_ARGS) { LK_CALL(false, true) }
[[kernel, persistent, forward_progress_usage(simdgroup_parallel)]] void fp_wait(LK_ARGS) { LK_CALL(true, false) }
[[kernel, persistent, forward_progress_usage(simdgroup_parallel)]] void fp_wait_pf(LK_ARGS) { LK_CALL(true, true) }
)MSL";

struct Op {
  uint32_t w_off, n, k;
  float scale;
};

struct ShapeSet {
  std::string name;
  std::vector<Op> ops;
  double bytesPerOp = 0;
};

void emit(const std::string& s) {
  std::printf("LOKINFER_PROBE %s\n", s.c_str());
  std::fflush(stdout);
}

std::string esc(NSString* s) {
  std::string r = s ? s.UTF8String : "";
  std::string o;
  for (char c : r) {
    if (c == '"' || c == '\\') o += '\\';
    if (c == '\n') { o += "\\n"; continue; }
    o += c;
  }
  return o;
}

ShapeSet makeSet(const std::string& name, const std::vector<std::pair<uint32_t, uint32_t>>& cycle, int nops) {
  ShapeSet s;
  s.name = name;
  uint64_t off = 0, bytes = 0;
  for (int i = 0; i < nops; ++i) {
    auto [n, k] = cycle[i % cycle.size()];
    s.ops.push_back({(uint32_t)off, n, k, std::sqrt(3.0f / (float)k)});
    off += (uint64_t)n * k;
    off = (off + 255) & ~uint64_t(255);
    bytes += (uint64_t)n * k * 2;
  }
  s.bytesPerOp = (double)bytes / nops;
  return s;
}

uint64_t setHalves(const ShapeSet& s) {
  const Op& o = s.ops.back();
  return (uint64_t)o.w_off + (uint64_t)o.n * o.k + 256;
}

struct RunStats {
  std::vector<double> ms;
  int mismatches = 0, timeouts = 0, errors = 0;
  uint32_t checksumBits = 0;
  std::string error;
};

double pct(std::vector<double> v, double p) {
  if (v.empty()) return NAN;
  std::sort(v.begin(), v.end());
  size_t i = std::min(v.size() - 1, (size_t)std::lround(p * (v.size() - 1)));
  return v[i];
}

}  // namespace

void lk::bench::runPersistentProbe(int runs, int coresGuess) {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    std::string fam;
    for (int f = 1; f <= 12; ++f)
      if ([dev supportsFamily:(MTLGPUFamily)(MTLGPUFamilyApple1 + f - 1)]) fam += (fam.empty() ? "" : ",") + std::to_string(f);
    emit(std::string("{\"what\": \"device\", \"gpu\": \"") + esc(dev.name) + "\", \"apple_families\": [" + fam +
         "], \"runs\": " + std::to_string(runs) + ", \"cores_guess\": " + std::to_string(coresGuess) + "}");

    MTLCompileOptions* co = [MTLCompileOptions new];
    co.languageVersion = MTLLanguageVersion4_1;
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(kSrc) options:co error:&err];
    emit(std::string("{\"what\": \"library\", \"ok\": ") + (lib ? "true" : "false") + ", \"error\": \"" +
         esc(err.localizedDescription) + "\"}");
    if (!lib) { emit("{\"what\": \"abort\"}"); std::printf("LOKINFER_PROBE_DONE\n"); std::fflush(stdout); return; }

    // ---- 1. pipeline probe
    auto makePipe = [&](const char* fn, bool persistentDesc, bool fpParallel, std::string* outErr) -> id<MTLComputePipelineState> {
      MTLComputePipelineDescriptor* d = [MTLComputePipelineDescriptor new];
      d.computeFunction = [lib newFunctionWithName:@(fn)];
      if (persistentDesc) d.optimizeForPersistentKernel = YES;
      if (fpParallel) d.forwardProgressUsage = MTLForwardProgressUsageSIMDGroupParallel;
      NSError* e = nil;
      id<MTLComputePipelineState> p = [dev newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone
                                                                       reflection:nil error:&e];
      if (outErr) *outErr = esc(e.localizedDescription);
      return p;
    };
    struct PipeInfo { std::string name; id<MTLComputePipelineState> p; long rec256 = 0; };
    std::vector<PipeInfo> pipes;
    const char* names[] = {"p_spin", "p_spin_pf", "fp_spin", "fp_spin_pf", "fp_wait", "fp_wait_pf"};
    for (const char* n : names) {
      bool fp = n[0] == 'f';
      std::string e;
      id<MTLComputePipelineState> p = makePipe(n, fp, fp, &e);
      std::string rec;
      long r256 = 0;
      if (p && fp) {
        for (NSUInteger t : {32u, 128u, 256u, 1024u}) {
          if (t > p.maxTotalThreadsPerThreadgroup) continue;
          NSUInteger r = [p recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:MTLSizeMake(t, 1, 1)];
          if (t == 256) r256 = (long)r;
          rec += (rec.empty() ? "" : ", ") + std::string("\"") + std::to_string(t) + "\": " + std::to_string(r);
        }
      }
      emit(std::string("{\"what\": \"pipeline\", \"kernel\": \"") + n + "\", \"persistent_desc\": " +
           (fp ? "true" : "false") + ", \"ok\": " + (p ? "true" : "false") + ", \"error\": \"" + e +
           "\", \"max_threads\": " + std::to_string(p ? (long)p.maxTotalThreadsPerThreadgroup : 0) +
           ", \"forward_progress_usage\": " + std::to_string(p ? (long)p.forwardProgressUsage : -1) +
           ", \"recommended_persistent_tgs\": {" + rec + "}}");
      pipes.push_back({n, p, r256});
    }
    // A plain kernel with the persistent descriptor only (no attributes): what does the driver recommend?
    {
      std::string e;
      id<MTLComputePipelineState> p = makePipe("p_spin", true, false, &e);
      NSUInteger r = p ? [p recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:MTLSizeMake(256, 1, 1)] : 0;
      emit(std::string("{\"what\": \"pipeline\", \"kernel\": \"p_spin+optimizeForPersistentKernel\", \"ok\": ") +
           (p ? "true" : "false") + ", \"error\": \"" + e + "\", \"recommended_persistent_tgs_256\": " +
           std::to_string((long)r) + "}");
    }

    // ---- 2. chain microbench
    std::vector<ShapeSet> sets = {
        makeSet("tiny_256", {{256, 256}}, 100),
        makeSet("t_1024", {{1024, 1024}}, 100),
        makeSet("m_2048", {{2048, 2048}}, 100),
        // Llama 3.2 1B decode layer: qkv 2048->3072, o 2048->2048, gate|up 2048->16384, down 8192->2048 (8 layers)
        makeSet("llama1b_32", {{3072, 2048}, {2048, 2048}, {16384, 2048}, {2048, 8192}}, 32),
    };
    uint64_t poolHalves = 0;
    for (auto& s : sets) poolHalves = std::max(poolHalves, setHalves(s));
    id<MTLBuffer> W = [dev newBufferWithLength:poolHalves * 2 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> act = [dev newBufferWithLength:2 * 16384 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> ctr = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> flag = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> sink = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (!W) { emit("{\"what\": \"abort\", \"reason\": \"weight pool alloc failed\"}"); std::printf("LOKINFER_PROBE_DONE\n"); return; }
    {
      id<MTLComputePipelineState> fill = makePipe("fillw", false, false, nullptr);
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:fill];
      [enc setBuffer:W offset:0 atIndex:0];
      [enc dispatchThreads:MTLSizeMake(poolHalves, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    }
    emit("{\"what\": \"pool\", \"bytes\": " + std::to_string(poolHalves * 2) + "}");
    id<MTLComputePipelineState> gemv = makePipe("gemv_op", false, false, nullptr);

    auto resetState = [&]() {
      float* a = (float*)act.contents;
      for (int j = 0; j < 16384; ++j) a[j] = std::sin(0.37f * j) + 0.5f * std::cos(0.011f * j);
      std::memset(a + 16384, 0, 16384 * 4);
      std::memset(ctr.contents, 0, 16);
      std::memset(flag.contents, 0, 16);
    };
    auto checksum = [&](const ShapeSet& s) -> uint32_t {
      const float* y = (const float*)act.contents + (s.ops.size() & 1) * 16384;
      float sum = 0.0f;
      for (uint32_t j = 0; j < s.ops.back().n; ++j) sum += y[j];
      uint32_t bits;
      std::memcpy(&bits, &sum, 4);
      return bits;
    };

    std::vector<uint32_t> refBits(sets.size(), 0);
    auto runOne = [&](size_t si, const std::string& variant, id<MTLComputePipelineState> pp, NSUInteger G) -> RunStats {
      const ShapeSet& s = sets[si];
      RunStats st;
      uint32_t nops = (uint32_t)s.ops.size();
      for (int r = -3; r < runs; ++r) {
        resetState();
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!pp) {
          [enc setComputePipelineState:gemv];
          [enc setBuffer:W offset:0 atIndex:0];
          [enc setBuffer:act offset:0 atIndex:1];
          [enc setBytes:s.ops.data() length:s.ops.size() * sizeof(Op) atIndex:2];
          for (uint32_t i = 0; i < nops; ++i) {
            [enc setBytes:&i length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(s.ops[i].n / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        } else {
          [enc setComputePipelineState:pp];
          [enc setBuffer:W offset:0 atIndex:0];
          [enc setBuffer:act offset:0 atIndex:1];
          [enc setBytes:s.ops.data() length:s.ops.size() * sizeof(Op) atIndex:2];
          [enc setBytes:&nops length:4 atIndex:3];
          [enc setBuffer:ctr offset:0 atIndex:4];
          [enc setBuffer:flag offset:0 atIndex:5];
          [enc setBuffer:sink offset:0 atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
          st.errors++;
          st.error = esc(cb.error.localizedDescription);
          if (st.errors >= 3) break;
          continue;
        }
        bool to = ((uint32_t*)flag.contents)[0] != 0;
        uint32_t bits = checksum(s);
        if (!pp && refBits[si] == 0) refBits[si] = bits;
        if (r < 0) continue;
        if (to) st.timeouts++;
        else if (bits != refBits[si]) st.mismatches++;
        st.ms.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
      }
      double med = pct(st.ms, 0.5);
      char buf[1024];
      std::snprintf(buf, sizeof buf,
                    "{\"what\": \"chain\", \"set\": \"%s\", \"variant\": \"%s\", \"G\": %lu, \"nops\": %u, "
                    "\"bytes_per_op\": %.0f, \"runs\": %zu, \"ms_med\": %.4f, \"ms_p10\": %.4f, \"ms_p90\": %.4f, "
                    "\"us_per_op\": %.3f, \"GBps\": %.1f, \"mismatches\": %d, \"timeouts\": %d, \"errors\": %d, "
                    "\"error\": \"%s\"}",
                    s.name.c_str(), variant.c_str(), (unsigned long)G, nops, s.bytesPerOp, st.ms.size(), med,
                    pct(st.ms, 0.1), pct(st.ms, 0.9), med * 1e3 / nops, s.bytesPerOp * nops / (med * 1e-3) / 1e9,
                    st.mismatches, st.timeouts, st.errors, st.error.c_str());
      emit(buf);
      return st;
    };

    // Reference (A) first on every set, then the persistent variants.
    struct Var { std::string name; id<MTLComputePipelineState> p; };
    std::vector<Var> vars;
    for (auto& pi : pipes)
      if (pi.p) vars.push_back({pi.name, pi.p});
    long rec = 0;
    for (auto& pi : pipes)
      if (pi.name == "fp_wait" && pi.rec256 > 0) rec = pi.rec256;
    std::vector<NSUInteger> grids = {(NSUInteger)coresGuess, (NSUInteger)coresGuess * 2, (NSUInteger)coresGuess * 4};
    if (rec > 0 && std::find(grids.begin(), grids.end(), (NSUInteger)rec) == grids.end()) grids.push_back((NSUInteger)rec);
    for (size_t si = 0; si < sets.size(); ++si) runOne(si, "A_dispatch", nil, 0);
    for (NSUInteger G : grids)
      for (auto& v : vars)
        for (size_t si = 0; si < sets.size(); ++si) {
          RunStats st = runOne(si, v.name, v.p, G);
          if (st.errors >= 3) break;  // a hung variant: skip its bigger sets
        }
    for (size_t si = 0; si < sets.size(); ++si) runOne(si, "A_dispatch_again", nil, 0);
    std::printf("LOKINFER_PROBE_DONE\n");
    std::fflush(stdout);
  }
}

#ifdef LK_PROBE_MAIN
int main(int argc, char** argv) {
  int runs = argc > 1 ? std::atoi(argv[1]) : 200;
  int cores = argc > 2 ? std::atoi(argv[2]) : 30;
  lk::bench::runPersistentProbe(runs, cores);
  return 0;
}
#endif
