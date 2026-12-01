// Launch / wake latency probe for the iPhone (LokiHost --launch-probe; 2026-12-01, L8.22): a classic MTLCommandQueue
// (what MLX uses) with one small kernel per command buffer: commit -> GPU start (pre), GPU end -> wait returns (post)
// for waitUntilCompleted and for a shared-event wait, and for a ~3 ms kernel. Compare with lokinfer's Metal 4 path
// (cb_times windows of a tiny op). Prints medians to stdout (the devicectl console).
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <algorithm>
#include <cstdio>
#include <vector>

namespace lk::bench {
static double med(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0 : v[v.size() / 2];
}
void runLaunchProbe() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSString* src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                     "kernel void k(device float* a [[buffer(0)]], constant uint& n [[buffer(1)]], uint i [[thread_position_in_grid]]) {"
                     " float x = a[i]; for (uint j = 0; j < n; j++) x = fma(x, 1.0001f, 0.5f); a[i] = x; }";
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k"] error:&err];
    id<MTLBuffer> buf = [dev newBufferWithLength:4 << 20 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    // lokinfer's own qkv GEMM pipeline (lk_f16t_gemm_nax_64x128_nt, the iPhone default tile) on this classic queue:
    // GPU time to compare with the Metal 4 runtime's command-buffer time for the same kernel (2026-12-01, L8.22: MLX's
    // process ran the same kernel ~6 % faster). Runs FIRST: after the FMA loops below (~7 s at full load) the phone
    // was power-limited and the GEMM read 2.79-2.81 vs 2.58 in a fresh process (a confounded comparison).
    {
      NSString* path = [[NSBundle mainBundle] pathForResource:@"lokinfer" ofType:@"metallib"];
      id<MTLLibrary> lk = path ? [dev newLibraryWithURL:[NSURL fileURLWithPath:path] error:&err] : nil;
      id<MTLFunction> fn = [lk newFunctionWithName:@"lk_f16t_gemm_nax_64x128_nt"];
      id<MTLComputePipelineState> g = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!g) {
        std::printf("LAUNCH_PROBE gemm: no pipeline\n");
        return;
      }
      struct P { int M, N, K, lda, ldb, ldd, ldr, tiles_n, tiles_m, swizzle_log, gemm_k_iterations; uint32_t hb, act, hr, hc; float lim; };
      const int M = 2048, N = 3072, K = 2048;
      P pr{M, N, K, K, K, N, N, N / 128, M / 64, 1, K / 512, 0, 0, 0, 0, 0.f};
      id<MTLBuffer> A = [dev newBufferWithLength:size_t(M) * K * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> B = [dev newBufferWithLength:size_t(N) * K * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> D = [dev newBufferWithLength:size_t(M) * N * 2 options:MTLResourceStorageModeShared];
      __fp16* pa = (__fp16*)A.contents;
      __fp16* pb = (__fp16*)B.contents;
      for (size_t i = 0; i < size_t(M) * K; i++) pa[i] = (__fp16)(float((i * 2654435761u) % 200) / 200.0f - 0.5f);
      for (size_t i = 0; i < size_t(N) * K; i++) pb[i] = (__fp16)(float((i * 40503u) % 200) / 6400.0f - 0.015f);
      std::vector<double> gpu;
      for (int i = 0; i < 400; i++) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:g];
        [e setBuffer:A offset:0 atIndex:0];
        [e setBuffer:B offset:0 atIndex:1];
        [e setBuffer:D offset:0 atIndex:2];
        [e setBuffer:D offset:0 atIndex:3];
        [e setBuffer:D offset:0 atIndex:4];
        [e setBytes:&pr length:sizeof pr atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(pr.tiles_n << 1, (pr.tiles_m + 1) >> 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (i >= 100) gpu.push_back(cb.GPUEndTime - cb.GPUStartTime);
      }
      std::printf("LAUNCH_PROBE classic queue, lokinfer qkv GEMM 2048x3072x2048 (nax 64x128): GPU median %.3f ms\n", med(gpu) * 1e3);
      std::fflush(stdout);
    }
    uint64_t val = 0;
    for (uint32_t iters : {1u, 2000u}) {
      for (int m = 0; m < 2; m++) {
        std::vector<double> pre, post, gpu;
        for (int i = 0; i < 600; i++) {
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setComputePipelineState:pso];
          [e setBuffer:buf offset:0 atIndex:0];
          [e setBytes:&iters length:4 atIndex:1];
          [e dispatchThreads:MTLSizeMake(iters > 1 ? (1 << 20) : 1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [e endEncoding];
          [cb encodeSignalEvent:ev value:++val];
          const double t0 = CACurrentMediaTime();
          [cb commit];
          if (m == 0)
            [cb waitUntilCompleted];
          else
            [ev waitUntilSignaledValue:val timeoutMS:1000];
          const double t1 = CACurrentMediaTime();
          [cb waitUntilCompleted];
          if (i >= 100) {
            pre.push_back(cb.GPUStartTime - t0);
            post.push_back(t1 - cb.GPUEndTime);
            gpu.push_back(cb.GPUEndTime - cb.GPUStartTime);
          }
        }
        std::printf("LAUNCH_PROBE classic queue, %s, kernel %.3f ms: pre %.3f ms, post %.3f ms\n",
                    m == 0 ? "waitUntilCompleted" : "event wait", med(gpu) * 1e3, med(pre) * 1e3, med(post) * 1e3);
        std::fflush(stdout);
      }
    }
  }
}
}  // namespace lk::bench
