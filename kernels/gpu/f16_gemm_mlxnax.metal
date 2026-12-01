// MLX's own NAX (Metal 4 tensor-op) GEMM, vendored unmodified (third_party/mlx_steel: steel/gemm/gemm_nax.h, nax.h,
// kernels/steel_gemm_fused_nax.h, MLX v0.32.4 as bundled by mlx-swift 0.33.0), instantiated for f16 x f16^T ("nt").
//
// Why (2026-12-01, L8.22 iPhone Level 1): lokinfer's tensor GEMM (f16_tensor.metal lk_f16t_gemm_nax) has the same
// structure as MLX's (32 x 32 per simdgroup, fragments loaded straight from device memory, matmul2d(16, 32, 16), BK 512
// barrier, swizzle 1) yet runs qkv 2048 x 3072 x 2048 at 2.86 ms vs MLX Swift 2.75 on the iPhone; tile, relaxed precision,
// aligned fast path and swizzle 0-3 all land at the same time. Running MLX's kernel inside lokinfer's runtime separates
// "kernel code" from "runtime / measurement": opt-in f16.tensor_mlx_gemm (kernels/gpu/f16_gpu.cpp encodeTensor).
#include <metal_stdlib>

#include "mlx/backend/metal/kernels/utils.h"

#include "mlx/backend/metal/kernels/steel/gemm/gemm_nax.h"
#include "mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_fused_nax.h"

// clang-format off
#define LK_MLX_GEMM_NAX(bm, bn, bk, wm, wn)                                                    \
  instantiate_kernel("lk_mlx_gemm_nax_nt_f16_bm" #bm "_bn" #bn "_bk" #bk "_wm" #wm "_wn" #wn, \
                     gemm, half, bm, bn, bk, wm, wn, false, true, float)

LK_MLX_GEMM_NAX(128, 128, 512, 4, 4);  // MLX's iPhone ('p') choice for large M / N (matmul.cpp defaults)
LK_MLX_GEMM_NAX(64, 128, 512, 2, 4);   // lokinfer's automatic tile for the same shapes
LK_MLX_GEMM_NAX(64, 64, 256, 2, 2);    // MLX's 'p' choice for K <= 4096 with small M / N
// clang-format on
