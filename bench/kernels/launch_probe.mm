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
