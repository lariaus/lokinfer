# Kernel: 8-bit (MLX affine int8) GEMV / GEMM / LM head (`lk_q8_*`, `lk_f16t_gemm*_q8*_nax`)

Current state (2026-11-17): weights q u8 [N, K] + f16 scale / bias per 64-group (`w = s * q + b`), the Llama 3 8-bit
port (docs/models/llama3-8bit.md, kernels/gpu/f16_fused.metal + f16_tensor.metal). Paths by rows:
- 1 row: `lk_q8_gemv_ks_8x1` (K split across 8 simdgroups, 16 bytes per lane per step, float
  `fma(s, sum(xq), fma(b, sum(x), acc))`): the 8B decode GEMVs at 362-372 GB/s on the M2 Max (96-99 % of the measured
  375 GB/s peak), qkv (rmsnorm dispatch + GEMV, N = 6144) 303 GB/s; iPhone 101-111 GB/s (~at bandwidth).
- 2-16 rows: `lk_q8_gemm_fr_<NT>x<RT>` (llama.cpp's few-row 8x8 MMA with int8 fragments).
- 17-1024 rows: Mac `lk_q8_gemm` steel + dequantizing B loader (64x64 tiles from 64 rows; ~7-7.7 TF/s in-model vs
  ~9.5 for f16 steel at the same M); Apple10+ `lk_f16t_gemm_q8_nax` (7.7 TF/s on the iPhone 3B).
- >1024 rows: `dequant_q8` into an f16 scratch + the f16 GEMM.
- gate|up SwiGLU 2-1024 rows: one float-output GEMM over the 2N rows + `lk_f16o_swiglu_rows`.
- LM head: dense `lk_q8_gemv_ks_8x1_f32`; certified (`lm_head_argmax_cert_q8_opt`, iPhone decode default).
Every M > 1 path forms `half(fma(s, q, b))` (the `dequant_q8` value), so one reference covers them all
(tests/kernels/test_q8_gpu.py, Mac + `--device=iphone`). Model numbers: llama3-q8-mac-gpu.md, llama3-q8-iphone-gpu.md.

## 2026-11-17 · first M = 1 GEMV (lk_q8_gemv_ks) · kept
- Idea: the f16 decode winner (`lk_f16o_gemv_ks`, llama.cpp's K-split structure) with int8 rows; MLX qmv_fast and
  llama.cpp kernel_mul_mv_q8_0 read 8-16 bytes per lane and accumulate in float. The affine bias costs one `sum(x)` per
  lane slice, shared by all rows of the threadgroup.
- Method: op tests vs float64 (exact dequant + a per-group float term in the bound); 8B decode in-model.
- Result: 8B decode C=128 / 1024 / 4096 / 16384 = 23.23 / 24.39 / 25.30 / 30.66 ms on the first build (MLX 23.8 /
  25.0 / 26.0 / 32.3). Shapes 8x1 / 4x1 / 4x2 / 8x2 / 2x4 / 4x4 (`f16.q8_gemv`): separate processes, 8x1 22.83 /
  24.16 / 25.45 vs 4x2 23.33 / 24.91 / 25.64 (Mac); iPhone all within 0.4 ms.
- Decision: 8x1. An in-process tune of 6 graphs ranked 4x2 first (-11 %) with every variant ~30 ms: not trustworthy
  for 8B decode (see the model diary).
- Refs: B10 / B11, docs/impl-notes/llama3-q8-port-plan.md B3 / B9.

## 2026-11-17 · M > 1 via dequant_q8 into an f16 scratch + steel · kept above 1024 rows only
- Result: 8B prefill 16 / 128 / 512 / 2048 = 154.9 / 287.4 / 1022.2 / 3832 ms: every call writes and re-reads every
  weight as f16 (8.5 GB int8 -> +32 GB traffic per pass), fatal at small M, cheapest at 2048 rows.
- Decision: `f16.q8_direct_max_rows = 1024` (above: this path). iPhone (`f16.q8_direct_max_rows=1` there, before the
  tensor kernel): 226.7 / 742.6 ms at 128 / 512: also dominated by the per-call dequant.

## 2026-11-17 · lk_q8_gemm: steel + a B loader dequantizing int8 tiles (MLX qmm_t's design) · kept (Mac)
- Idea: MLX quantized.h QuantizedBlockLoader (dequant to half into threadgroup memory per K tile; research agent read
  MLX main + llama.cpp kernels/mul_mm.metal); the lokinfer w12 direct GEMM had the same structure (LkoW12LoaderB).
- Method: op tests (120 then 335 variants); in-model prefill; `prof-lokinfer tune` grids at prefill 128.
- Result: prefill 16 / 128 / 512 / 2048 = 85.3 / 267.4 / 882.9 / 4055 (512 ahead of llama.cpp 1003.1; 2048 worse
  than the scratch path). Tiles (tune, interleaved, hot GPU): 64x64 from 64 rows -14 % vs from 256 (32x32 dequantizes
  each weight 4x at M = 128); BK 32 / 64 and the small tile 32x32 / 64x32 within noise.
- Decision: `f16.q8_big_min_rows = 64`, BK 32, direct up to 1024 rows. Retry bigger tiles only with fewer
  re-dequants per weight AND enough threadgroups (see below).

## 2026-11-17 · lk_q8_gemm_fr: few-row MMA for 2-16 rows (llama.cpp PR #29869) · kept
- Idea: llama.cpp's kernel_mul_mv_mma (merged 2026-10-05; research agent): 8x8 float fragments filled from registers,
  K split across simdgroups, one threadgroup reduction; lokinfer's f16 `lk_f16o_gemm_fr` already ported it. A lane's
  16 bytes per 64-chunk are exactly one group: one scale / bias per row and chunk.
- Result: 8B prefill 16 85.3 -> 39.9 ms (llama.cpp 52.6, MLX 81.1); iPhone 3B 42.4 ms (llama.cpp 56.7). Op tests 172.
- Decision: `f16.q8_few_max_rows = 16`.

## 2026-11-17 · next-tile prefetch in the steel B loader · reverted
- Idea: llama.cpp's mul_mm issues its device loads before the barrier; prefetch tile k + 1's bytes into registers
  before tile k's MMA.
- Result (tune, interleaved): prefill 128 +2.7 %, 512 +4.8 % (register pressure).
- Decision: removed. Retry only with a lighter register layout (llama.cpp loads just one 16-value block per thread).

## 2026-11-17 · exact half-precision dequant ((q | 0x6400) - 1024 + half fma) · opt-in, no gain
- Idea: MLX qmv_mma / llama.cpp convert bytes to half exactly with the 0x6400 trick; a half fma is 2x the throughput.
- Method: `f16.q8_half_dequant`; test_half_dequant_bit_exact (GEMM outputs bit-identical to the float path: the GPU
  half fma rounds once and `s q + b` fits).
- Result: +0.7 % at prefill 128, +0.8 % at 512: the dequant ALU is not the limiter.
- Decision: option, default off.

## 2026-11-17 · bigger tiles 128x64 (4x2 sg) / 128x32 (4x1) · reverted
- Idea: one dequant per weight per 128 rows (64x64: twice at M = 128).
- Result: +7.6 / +8.3 % at 128 rows (64-128 threadgroups per GEMM on 38 cores), 512 a tie.
- Decision: 64x64 stays (`f16.q8_tile_big` option kept).

## 2026-11-17 · split-K for the steel q8 GEMM (lk_q8_gemm_sk + lk_f16o_sk_reduce) · no gain
- Idea: research agent #2: metal-flash-attention aims at ~9 threadgroups per core on M1 / M2, MLX qmm_splitk at
  ~512 threadgroups (`split_k = max(1, 512 / tgs)`), philipturner/metal-benchmarks: ALU saturates at ~24 simdgroups
  per core; our 64x64 q / o / down at M = 128 = 128 threadgroups (3.4 per core).
- Result: `f16.q8_splitk` 256 / 384 / 512 vs off: +0.0 / +1.1 / +0.3 % at 128, +-0.2 % at 512.
- Decision: off (option kept): occupancy is not the limiter here.

## 2026-11-17 · split SwiGLU (one float-output GEMM over the 2N rows + swiglu_rows) · kept (Mac + iPhone)
- Idea: the fused gate|up kernel runs two K loops per tile (121 of 245 ms at Mac prefill 128); the f16 path's
  `f16.swiglu_split` (I4.48) splits it.
- Result: Mac prefill 128 -2.0 % (tune) -> bench 230.6 ms (llama.cpp 241.1: ahead for the first time). iPhone (tensor
  f32 variant `lk_f16t_gemm_q8_nax_*_f32`): the fused SwiGLU tensor kernel ran 245 ms at 5.67 TF/s vs 7.7 for the
  plain ones; prefill 128 / 512 122.8 / 438.2 -> 106.1 / 381.2 ms.
- Decision: `f16.q8_swiglu_split = 1024` (row chunks of the 36 MB float buffer above ~320 rows of the 8B).

## 2026-11-17 · lk_f16t_gemm_q8_nax: tensor ops with an int8 B loader (Apple10+) · kept (iPhone)
- Idea: the Mac kernel is steel-only, the iPhone's f16 GEMMs run on tensor ops: the w12 tensor kernel
  (lk_f16t_gemm_w12_nax) with int8 fragments (rows n, n + 8; one u32 of 4 bytes + the group's s / b), no corrections.
- Result: iPhone 3B prefill 128 / 512 / 2048 = 287.4 / 1099.6 / 1425.9 -> 123.2 / 437.8 / 1402.2 ms. Op tests on the
  phone 396 passed.
- Decision: `f16.q8_tensor_max_rows = 1024`.

## 2026-11-17 · shared-B-tile tensor kernel (lk_f16t_gemm_q8s_nax, the w12s structure) · reverted
- Idea: one dequant per 128 rows (the q8_nax kernel dequantizes per 32-row simdgroup block: 16x at 512 rows).
- Result: iPhone prefill 128 156.0 vs 122.8, 512 543.2 vs 438.2 ms.
- Decision: off (`f16.q8_tensor_shared_min_rows`); the int8 dequant is cheap, the sharing's barriers / threadgroup
  traffic / 512-thread groups are not.

## 2026-11-17 · rmsnorm folded into the q8 GEMV (lk_q8_rmsi_gemv_ks) · reverted
- Idea: the f16 `lk_f16o_rmsi_gemv_ks` (f16.rms_gemv_fused = 2, Qwen decode -4 %); qkv runs at 303 GB/s.
- Result: both ops: 8B decode C=1024 +14.5 % (tune); qkv only (`= 2`): 3 rounds 23.71 / 24.09 / 25.38 off vs
  24.42 / 24.80 / 25.22 on.
- Decision: off: the int8 GEMV is ALU-heavier than f16 (byte converts, the extra fma); the fold's per-element math
  costs more than the removed dispatch. Retry only with the rmsnorm sum of squares produced by the previous op.

## 2026-11-17 · certified 8-bit LM head (lm_head_argmax_cert_q8_opt) · kept (iPhone), Mac dense
- Idea: phase 3 P11's certified head (6-bit screen + exact rescore) on the int8 head. Study first (240 real decode
  states of the 3B goldens, the 128256 x 3072 tied head): screens from the int8 codes: 6-bit survivors median / p99 /
  max 3 / 35 / 54, 5-bit 12 / 401 / 686, 4-bit 1126 / 75763 / 86040 (useless); the winner always survived.
- Built: the f16 screen / select / argmax kernels + `lk_q8_cert_rescore_ks<8>` (the dense `lk_q8_gemv_ks_8x1_f32`
  per-row arithmetic over the survivors); tables `cert_tables_q8` (models/llama3/model.py) from the exact dequantized
  weights; the row-norm slot holds ||A_row|| with A = |s q| + |b|, so the screen's rounding term covers the q8
  kernel's cancelling `s sum(xq)` / `b sum(x)` products (b ~ -128 s).
- Result: kernel tests (random, the full head, duplicates of the best row, a flat head -> fallback) = the dense argmax
  on Mac and phone. iPhone 3B decode 31.7 / 32.7 / 36.1 / 40.35 -> 30.81 / 31.90 / 35.21 / 39.50 ms (2 rounds
  identical); Mac 8B +1.6 / +0.5 / +2.0 / -0.1 ms.
- Decision: the iPhone decode uses it (`token_io`); the Mac stays dense (the screen is ALU-bound, the dense head runs
  at bandwidth). Retry on the Mac only with a cheaper screen (e.g. an int8 screen with fewer bytes per row).
