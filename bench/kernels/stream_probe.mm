// DRAM streaming-ceiling sweep (K7 step back, 2026-12-14; docs/megakernels/apple-gpus.md "The A20 Pro bandwidth
// ceiling"). Question: is ~111.6 GB/s (lk_probe_read and the K2 dependent GEMV chain) the A20 Pro's real read
// ceiling, or a property of the one access pattern both use? Read-only kernels over a 1 GiB hash-filled private
// buffer (beats any SLC), GPU time per command buffer, every config once per round with the order rotated each round
// (heat hits all configs alike), time-based warm-up first. Families:
//   gs  grid-stride (lk_probe_read's pattern): element T (uint2 / uint4 / 2 x uint4 per lane) x loads in flight U x
//       grid size (14 x 256 = the megakernel's grid, 112 x 256, 1 M threads).
//   ch  threadgroup-contiguous chunks: each threadgroup walks its own chunk (one chunk per group, or 1 MiB chunks
//       round-robin), lanes interleaved 16 B, U loads in flight.
//   row one simdgroup per row, lanes interleaved 16 B (the megakernel's GEMV pattern): 4 KiB rows (K = 2048) and
//       16 KiB rows (K = 8192), 112 / 224 simdgroups.
//   dsp the same bytes as one dispatch vs several dependent dispatches (serial encoder): 16 x 64 MiB and the 1B
//       layer's op sizes (qkv / o / gate+up / down) x 8 layers -> per-dispatch ramp + drain cost.
//   slc grid-stride re-reads of a 1-128 MiB working set (512 MiB read per run) -> SLC bandwidth and its size.
// Output: "LOKINFER_PROBE {json}" lines, then "LOKINFER_PROBE_DONE". LokiHost --run-stream-probe (on demand only);
// Mac CLI: clang++ -std=c++17 -fobjc-arc -O2 -DLK_STREAM_MAIN bench/kernels/stream_probe.mm -framework Metal
// -framework Foundation -o /tmp/stream_probe && /tmp/stream_probe [rounds] [mix].
// Mix mode (LokiHost --run-stream-mix): is the GPU alone saturating DRAM? CPU threads stream their own 768 MiB buffer
// (8 independent 64-bit xor chains per thread) alone, the GPU streams alone (best pattern, two command buffers in
// flight, 3 s wall windows), then both at once. If GPU + CPU together read no more than the GPU alone, the ~112 GB/s
// is the DRAM's deliverable ceiling; if the sum is higher, the GPU leaves bandwidth unused.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <pthread.h>
#include <thread>
#include <cstdlib>
#include <map>
#include <numeric>
#include <cstdio>
#include <string>
#include <vector>

namespace lk::bench {
void runStreamProbe(int rounds);
void runStreamMixProbe(int rounds);
}

namespace {

const char* kSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void fill(device uint* w [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
  uint h = gid * 2654435761u; h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
  w[gid] = h;
}

// Grid-stride: thread i reads V consecutive uint4 (or one T) at element i, i + grid, ... with U loads in flight.
template <typename T, uint U>
kernel void gs(device const T* src [[buffer(0)]], device uint* sink [[buffer(1)]], constant uint& n [[buffer(2)]],
               uint i [[thread_position_in_grid]], uint grid [[threads_per_grid]]) {
  T a[U];
  for (uint u = 0; u < U; ++u) a[u] = T(0);
  uint k = i;
  for (; k + (U - 1) * grid < n; k += U * grid)
    for (uint u = 0; u < U; ++u) a[u] ^= src[k + u * grid];
  for (; k < n; k += grid) a[0] ^= src[k];
  T acc = a[0];
  for (uint u = 1; u < U; ++u) acc ^= a[u];
  if (all(acc == T(0x12345678u))) sink[0] = 1;
}
// 32 B per lane: two adjacent uint4 per lane (1 KiB per simdgroup instruction pair).
template <uint U>
kernel void gs2(device const uint4* src [[buffer(0)]], device uint* sink [[buffer(1)]], constant uint& n [[buffer(2)]],
                uint i [[thread_position_in_grid]], uint grid [[threads_per_grid]]) {
  uint4 a[2 * U];
  for (uint u = 0; u < 2 * U; ++u) a[u] = 0;
  const uint m = n / 2;  // lane elements (pairs)
  uint k = i;
  for (; k + (U - 1) * grid < m; k += U * grid)
    for (uint u = 0; u < U; ++u) {
      a[2 * u] ^= src[2 * (k + u * grid)];
      a[2 * u + 1] ^= src[2 * (k + u * grid) + 1];
    }
  for (; k < m; k += grid) a[0] ^= src[2 * k] ^ src[2 * k + 1];
  uint4 acc = 0;
  for (uint u = 0; u < 2 * U; ++u) acc ^= a[u];
  if (all(acc == uint4(0x12345678u))) sink[0] = 1;
}
template [[host_name("gs_u2_1")]] kernel void gs<uint2, 1>(device const uint2*, device uint*, constant uint&, uint, uint);
template [[host_name("gs_u2_2")]] kernel void gs<uint2, 2>(device const uint2*, device uint*, constant uint&, uint, uint);
template [[host_name("gs_u2_4")]] kernel void gs<uint2, 4>(device const uint2*, device uint*, constant uint&, uint, uint);
template [[host_name("gs_u2_8")]] kernel void gs<uint2, 8>(device const uint2*, device uint*, constant uint&, uint, uint);
template [[host_name("gs_u4_1")]] kernel void gs<uint4, 1>(device const uint4*, device uint*, constant uint&, uint, uint);
template [[host_name("gs_u4_2")]] kernel void gs<uint4, 2>(device const uint4*, device uint*, constant uint&, uint, uint);
template [[host_name("gs_u4_4")]] kernel void gs<uint4, 4>(device const uint4*, device uint*, constant uint&, uint, uint);
template [[host_name("gs_u4_8")]] kernel void gs<uint4, 8>(device const uint4*, device uint*, constant uint&, uint, uint);
template [[host_name("gs_2u4_1")]] kernel void gs2<1>(device const uint4*, device uint*, constant uint&, uint, uint);
template [[host_name("gs_2u4_2")]] kernel void gs2<2>(device const uint4*, device uint*, constant uint&, uint, uint);
template [[host_name("gs_2u4_4")]] kernel void gs2<4>(device const uint4*, device uint*, constant uint&, uint, uint);
template [[host_name("gs_2u4_8")]] kernel void gs2<8>(device const uint4*, device uint*, constant uint&, uint, uint);

// Threadgroup chunks: group g walks chunks g, g + G, ... of C uint4 each; inside a chunk the group's threads stride by
// the group size with U loads in flight. p = (n, C, off): elements [off, off + n).
struct ChP { uint n, c, off; };
template <uint U>
kernel void ch(device const uint4* src [[buffer(0)]], device uint* sink [[buffer(1)]], constant ChP& p [[buffer(2)]],
               uint g [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]],
               uint t [[thread_position_in_threadgroup]], uint T [[threads_per_threadgroup]]) {
  uint4 a[U];
  for (uint u = 0; u < U; ++u) a[u] = 0;
  for (uint c = g * p.c; c < p.n; c += G * p.c) {
    const uint end = min(c + p.c, p.n);
    uint k = c + t;
    for (; k + (U - 1) * T < end; k += U * T)
      for (uint u = 0; u < U; ++u) a[u] ^= src[p.off + k + u * T];
    for (; k < end; k += T) a[0] ^= src[p.off + k];
  }
  uint4 acc = 0;
  for (uint u = 0; u < U; ++u) acc ^= a[u];
  if (all(acc == uint4(0x12345678u))) sink[0] = 1;
}
template [[host_name("ch_2")]] kernel void ch<2>(device const uint4*, device uint*, constant ChP&, uint, uint, uint, uint);
template [[host_name("ch_4")]] kernel void ch<4>(device const uint4*, device uint*, constant ChP&, uint, uint, uint, uint);
template [[host_name("ch_8")]] kernel void ch<8>(device const uint4*, device uint*, constant ChP&, uint, uint, uint, uint);

// One simdgroup per row (round-robin over rows), lanes interleaved 16 B: row r = L uint4, lane reads r[lane + 32 s].
// U = loads in flight per lane (L / 32 must be a multiple of U).
struct RowP { uint rows, l; };
template <uint U>
kernel void row(device const uint4* src [[buffer(0)]], device uint* sink [[buffer(1)]], constant RowP& p [[buffer(2)]],
                uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                uint g [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]],
                uint lane [[thread_index_in_simdgroup]]) {
  uint4 a[U];
  for (uint u = 0; u < U; ++u) a[u] = 0;
  for (uint r = g * nsg + sg; r < p.rows; r += G * nsg) {
    device const uint4* rp = src + size_t(r) * p.l + lane;
    for (uint s = 0; s < p.l / 32; s += U)
      for (uint u = 0; u < U; ++u) a[u] ^= rp[32 * (s + u)];
  }
  uint4 acc = 0;
  for (uint u = 0; u < U; ++u) acc ^= a[u];
  if (all(acc == uint4(0x12345678u))) sink[0] = 1;
}
template [[host_name("row_4")]] kernel void row<4>(device const uint4*, device uint*, constant RowP&, uint, uint, uint, uint, uint);
template [[host_name("row_8")]] kernel void row<8>(device const uint4*, device uint*, constant RowP&, uint, uint, uint, uint, uint);
)MSL";

void emit(const std::string& s) {
  std::printf("LOKINFER_PROBE %s\n", s.c_str());
  std::fflush(stdout);
}

struct Disp {
  std::string fn;
  uint32_t groups, threads;   // threadgroups, threads per group
  std::vector<uint32_t> args; // constant buffer(2) words
  uint64_t off_bytes = 0;     // buffer(0) offset
};

struct Config {
  std::string family, name;
  std::vector<Disp> disps;    // encoded back to back in one serial compute encoder
  double bytes = 0;
  std::vector<double> ms;
};

double med(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
double pct(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, (size_t)(p * (v.size() - 1) + 0.5))];
}

}  // namespace

void lk::bench::runStreamProbe(int rounds) {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError* err = nil;
    MTLCompileOptions* co = [MTLCompileOptions new];
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(kSrc) options:co error:&err];
    if (!lib) {
      emit(std::string("{\"what\": \"abort\", \"error\": \"") + (err ? err.localizedDescription.UTF8String : "") + "\"}");
      std::printf("LOKINFER_PROBE_DONE\n");
      std::fflush(stdout);
      return;
    }
    const uint64_t kBytes = 1ull << 30;  // 1 GiB stream
    const uint32_t n4 = (uint32_t)(kBytes / 16);
    id<MTLBuffer> buf = [dev newBufferWithLength:kBytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> sink = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (!buf) {
      emit("{\"what\": \"abort\", \"error\": \"1 GiB alloc failed\"}");
      std::printf("LOKINFER_PROBE_DONE\n");
      std::fflush(stdout);
      return;
    }
    std::map<std::string, id<MTLComputePipelineState>> pso;
    auto pipe = [&](const std::string& fn) -> id<MTLComputePipelineState> {
      auto it = pso.find(fn);
      if (it != pso.end()) return it->second;
      NSError* e = nil;
      id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(fn.c_str())] error:&e];
      pso[fn] = p;
      return p;
    };
    {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:pipe("fill")];
      [e setBuffer:buf offset:0 atIndex:0];
      [e dispatchThreads:MTLSizeMake(kBytes / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    }

    std::vector<Config> cfgs;
    // gs: element x in-flight x grid
    struct El { const char* tag; uint32_t bytes; };
    const El els[] = {{"u2", 8}, {"u4", 16}, {"2u4", 32}};
    const uint32_t grids[] = {14 * 256, 112 * 256, 4096 * 256};
    for (const El& el : els)
      for (uint32_t u : {1u, 2u, 4u, 8u})
        for (uint32_t gthreads : grids) {
          Config c;
          c.family = "gs";
          c.name = std::string("gs ") + el.tag + " U" + std::to_string(u) + " threads " + std::to_string(gthreads);
          uint32_t n = std::string(el.tag) == "2u4" ? n4 : (uint32_t)(kBytes / el.bytes);
          c.disps.push_back({std::string("gs_") + el.tag + "_" + std::to_string(u), gthreads / 256, 256, {n}});
          c.bytes = (double)kBytes;
          cfgs.push_back(c);
        }
    // ch: one chunk per group, and 1 MiB chunks round-robin
    for (uint32_t u : {2u, 4u, 8u})
      for (uint32_t G : {14u, 28u, 112u}) {
        Config c;
        c.family = "ch";
        c.name = "ch U" + std::to_string(u) + " G" + std::to_string(G) + " one chunk/group";
        c.disps.push_back({"ch_" + std::to_string(u), G, 256, {n4, (n4 + G - 1) / G, 0}});
        c.bytes = (double)kBytes;
        cfgs.push_back(c);
      }
    for (uint32_t G : {14u, 112u}) {
      Config c;
      c.family = "ch";
      c.name = "ch U4 G" + std::to_string(G) + " 1MiB round-robin";
      c.disps.push_back({"ch_4", G, 256, {n4, (1u << 20) / 16, 0}});
      c.bytes = (double)kBytes;
      cfgs.push_back(c);
    }
    // row: one simdgroup per row (the megakernel GEMV pattern)
    for (uint32_t rowBytes : {4096u, 16384u})
      for (uint32_t G : {14u, 28u})
        for (uint32_t u : {4u, 8u}) {
          Config c;
          c.family = "row";
          c.name = "row " + std::to_string(rowBytes / 1024) + "KiB U" + std::to_string(u) + " G" + std::to_string(G) + " (" +
                   std::to_string(G * 8) + " simdgroups)";
          c.disps.push_back({"row_" + std::to_string(u), G, 256, {(uint32_t)(kBytes / rowBytes), rowBytes / 16}});
          c.bytes = (double)kBytes;
          cfgs.push_back(c);
        }
    // dsp: dispatch splitting, chunked U4 G14 (the megakernel grid)
    {
      auto split = [&](const std::string& name, const std::vector<uint64_t>& sizes) {
        Config c;
        c.family = "dsp";
        c.name = name;
        uint64_t off = 0;
        for (uint64_t s : sizes) {
          uint32_t n = (uint32_t)(s / 16);
          c.disps.push_back({"ch_4", 14, 256, {n, (n + 13) / 14, (uint32_t)(off / 16)}});
          off += s;
          off = (off + 4095) & ~4095ull;
        }
        c.bytes = (double)std::accumulate(sizes.begin(), sizes.end(), 0ull);
        cfgs.push_back(c);
      };
      split("dsp 1 x 973 MiB", {8ull * (12582912 + 8388608 + 67108864 + 33554432)});
      split("dsp 16 x 64 MiB", std::vector<uint64_t>(16, 64ull << 20));
      std::vector<uint64_t> layers;
      for (int l = 0; l < 8; ++l)
        for (uint64_t s : {12582912ull, 8388608ull, 67108864ull, 33554432ull}) layers.push_back(s);
      split("dsp 32 ops (8 x qkv/o/gateup/down)", layers);
    }
    // slc: working-set re-reads, 512 MiB per run
    for (uint32_t mb : {1u, 2u, 4u, 8u, 16u, 24u, 32u, 48u, 64u, 128u}) {
      Config c;
      c.family = "slc";
      c.name = "slc ws " + std::to_string(mb) + " MiB";
      uint32_t n = mb * (1u << 20) / 16;
      for (uint32_t r = 0; r < 512 / mb; ++r) c.disps.push_back({"gs_u4_4", 112, 256, {n}});
      c.bytes = 512.0 * (1u << 20);
      cfgs.push_back(c);
    }

    auto runOnce = [&](Config& c) -> double {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      for (const Disp& d : c.disps) {
        [e setComputePipelineState:pipe(d.fn)];
        [e setBuffer:buf offset:d.off_bytes atIndex:0];
        [e setBuffer:sink offset:0 atIndex:1];
        [e setBytes:d.args.data() length:d.args.size() * 4 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(d.groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(d.threads, 1, 1)];
      }
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) return -1;
      return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
    };
    for (auto& c : cfgs)
      for (auto& d : c.disps)
        if (!pipe(d.fn)) {
          emit("{\"what\": \"abort\", \"error\": \"pipeline " + d.fn + "\"}");
          std::printf("LOKINFER_PROBE_DONE\n");
          std::fflush(stdout);
          return;
        }
    emit("{\"what\": \"start\", \"gpu\": \"" + std::string(dev.name.UTF8String) + "\", \"configs\": " +
         std::to_string(cfgs.size()) + ", \"rounds\": " + std::to_string(rounds) + "}");
    // time-based warm-up: 3 s of the reference config (lk_probe_read's pattern)
    {
      size_t ref = 0;
      for (size_t i = 0; i < cfgs.size(); ++i)
        if (cfgs[i].name == "gs u4 U4 threads 1048576") ref = i;
      NSDate* t0 = [NSDate date];
      while (-[t0 timeIntervalSinceNow] < 3.0) runOnce(cfgs[ref]);
    }
    int errors = 0;
    for (int r = 0; r < rounds; ++r) {
      const size_t N = cfgs.size();
      for (size_t j = 0; j < N; ++j) {
        Config& c = cfgs[(j + (size_t)r * 7) % N];
        double ms = runOnce(c);
        if (ms < 0) ++errors;
        else c.ms.push_back(ms);
      }
    }
    for (auto& c : cfgs) {
      double m = med(c.ms);
      char line[512];
      std::snprintf(line, sizeof line,
                    "{\"what\": \"cfg\", \"family\": \"%s\", \"name\": \"%s\", \"dispatches\": %zu, \"bytes\": %.0f, "
                    "\"ms_med\": %.4f, \"ms_p10\": %.4f, \"ms_p90\": %.4f, \"gbs_med\": %.2f, \"gbs_best\": %.2f, \"n\": %zu}",
                    c.family.c_str(), c.name.c_str(), c.disps.size(), c.bytes, m, pct(c.ms, 0.1), pct(c.ms, 0.9),
                    c.bytes / (m * 1e6), c.bytes / (pct(c.ms, 0.0) * 1e6), c.ms.size());
      emit(line);
    }
    emit("{\"what\": \"end\", \"errors\": " + std::to_string(errors) + "}");
    std::printf("LOKINFER_PROBE_DONE\n");
    std::fflush(stdout);
  }
}


namespace {
double nowS() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// One CPU reader: loops over its slice until stop, returns bytes read (whole 1 MiB blocks).
uint64_t cpuRead(const uint64_t* p, size_t words, const std::atomic<bool>& stop, uint64_t* sinkv) {
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0, bytes = 0;
  const size_t blk = (1u << 20) / 8;
  for (;;) {
    for (size_t b = 0; b + blk <= words; b += blk) {
      const uint64_t* q = p + b;
      for (size_t i = 0; i < blk; i += 8) {
        a0 ^= q[i]; a1 ^= q[i + 1]; a2 ^= q[i + 2]; a3 ^= q[i + 3];
        a4 ^= q[i + 4]; a5 ^= q[i + 5]; a6 ^= q[i + 6]; a7 ^= q[i + 7];
      }
      bytes += blk * 8;
      if (stop.load(std::memory_order_relaxed)) {
        *sinkv = a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7;
        return bytes;
      }
    }
  }
}
}  // namespace

void lk::bench::runStreamMixProbe(int rounds) {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(kSrc) options:[MTLCompileOptions new] error:&err];
    const uint64_t kBytes = 1ull << 30;
    id<MTLBuffer> buf = [dev newBufferWithLength:kBytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> sink = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    const size_t cpuBytes = 768ull << 20;
    uint64_t* cbuf = (uint64_t*)malloc(cpuBytes);
    if (!lib || !buf || !cbuf) {
      emit("{\"what\": \"abort\", \"error\": \"setup\"}");
      std::printf("LOKINFER_PROBE_DONE\n");
      std::fflush(stdout);
      return;
    }
    for (size_t i = 0; i < cpuBytes / 8; ++i) cbuf[i] = i * 0x9E3779B97F4A7C15ull;
    id<MTLComputePipelineState> fill = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fill"] error:&err];
    id<MTLComputePipelineState> rd = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gs_2u4_1"] error:&err];
    {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:fill];
      [e setBuffer:buf offset:0 atIndex:0];
      [e dispatchThreads:MTLSizeMake(kBytes / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    }
    const uint32_t n4 = (uint32_t)(kBytes / 16);
    auto gpuCb = [&]() {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:rd];
      [e setBuffer:buf offset:0 atIndex:0];
      [e setBuffer:sink offset:0 atIndex:1];
      [e setBytes:&n4 length:4 atIndex:2];
      [e dispatchThreadgroups:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [e endEncoding];
      [cb commit];
      return cb;
    };
    // One window: GPU (if gpu) with two command buffers in flight, `threads` CPU readers; 3 s.
    auto window = [&](bool gpu, int threads, double* gpuGBs, double* gpuTimeGBs, double* cpuGBs) {
      std::atomic<bool> stop{false};
      std::vector<uint64_t> got(threads, 0), sinks(threads, 0);
      std::vector<std::thread> th;
      const size_t words = cpuBytes / 8, per = threads ? words / threads : 0;
      const double t0 = nowS();
      for (int t = 0; t < threads; ++t)
        th.emplace_back([&, t] { got[t] = cpuRead(cbuf + t * per, per, stop, &sinks[t]); });
      uint64_t gb = 0;
      double gpuSec = 0, tEnd = t0;
      if (gpu) {
        std::vector<id<MTLCommandBuffer>> inflight;
        inflight.push_back(gpuCb());
        inflight.push_back(gpuCb());
        while (true) {
          id<MTLCommandBuffer> c = inflight.front();
          [c waitUntilCompleted];
          inflight.erase(inflight.begin());
          gb += kBytes;
          gpuSec += c.GPUEndTime - c.GPUStartTime;
          tEnd = nowS();
          if (tEnd - t0 >= 3.0) break;
          inflight.push_back(gpuCb());
        }
        for (auto c : inflight) [c waitUntilCompleted];
      } else {
        while (nowS() - t0 < 3.0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        tEnd = nowS();
      }
      stop.store(true);
      for (auto& x : th) x.join();
      const double t1 = nowS();
      uint64_t cb = 0;
      for (auto v : got) cb += v;
      *gpuGBs = gpu ? gb / ((tEnd - t0) * 1e9) : 0;
      *gpuTimeGBs = gpu ? gb / (gpuSec * 1e9) : 0;
      *cpuGBs = threads ? cb / ((t1 - t0) * 1e9) : 0;
    };
    struct Mix { bool gpu; int threads; std::vector<double> g, gt, c, sum; };
    std::vector<Mix> mixes = {{true, 0}, {false, 1}, {false, 2}, {false, 4}, {false, 6},
                              {true, 1}, {true, 2}, {true, 6}};
    emit("{\"what\": \"mix_start\", \"gpu\": \"" + std::string(dev.name.UTF8String) + "\", \"rounds\": " +
         std::to_string(rounds) + ", \"window_s\": 3}");
    double g, gt, c;
    window(true, 0, &g, &gt, &c);  // warm-up
    for (int r = 0; r < rounds; ++r)
      for (size_t j = 0; j < mixes.size(); ++j) {
        Mix& m = mixes[(j + r * 3) % mixes.size()];
        window(m.gpu, m.threads, &g, &gt, &c);
        m.g.push_back(g); m.gt.push_back(gt); m.c.push_back(c); m.sum.push_back(g + c);
      }
    for (auto& m : mixes) {
      char line[400];
      std::snprintf(line, sizeof line,
                    "{\"what\": \"mix\", \"gpu\": %s, \"cpu_threads\": %d, \"gpu_gbs\": %.2f, \"gpu_gbs_gputime\": %.2f, "
                    "\"cpu_gbs\": %.2f, \"total_gbs\": %.2f, \"total_best\": %.2f, \"n\": %zu}",
                    m.gpu ? "true" : "false", m.threads, med(m.g), med(m.gt), med(m.c), med(m.sum),
                    *std::max_element(m.sum.begin(), m.sum.end()), m.sum.size());
      emit(line);
    }
    free(cbuf);
    emit("{\"what\": \"end\"}");
    std::printf("LOKINFER_PROBE_DONE\n");
    std::fflush(stdout);
  }
}

#ifdef LK_STREAM_MAIN
int main(int argc, char** argv) {
  if (argc > 2) lk::bench::runStreamMixProbe(argc > 1 ? std::atoi(argv[1]) : 3);
  else lk::bench::runStreamProbe(argc > 1 ? std::atoi(argv[1]) : 10);
  return 0;
}
#endif
