# Optimization diary: Llama 3.1 8B 8-bit (MLX affine int8), Mac GPU (M2 Max, 32 GB)

The Llama 3 8-bit port (docs/impl-notes/llama3-q8-port-plan.md). Every experiment, wins and failures, newest last.

Current state (2026-11-17, port closed): the f16 opt graph with the 8-bit ops; decode on the K-split int8 GEMV
(~94 % of the decode bound: 23.3 ms vs 22.0 at C=1024), the dense LM head (the certified head is slower here), decode
attention with G = 2 (llama3 runtime_options.json mac-gpu); prefill: few-row MMA at 2-16 rows, the dequantizing steel
GEMM at 17-1024 rows (64x64 from 64 rows) with the split SwiGLU, dequant + f16 GEMM above. Recorded vs the fastest:
prefill 39.2 / 230.2 / 849.5 / 3928.6 ms (llama.cpp 52.6 / 241.1 / 1003.1, MLX 4528.3), decode (medians of 3
interleaved rounds) 22.85 / 23.76 / 24.68 / 30.77 vs MLX 23.95 / 24.81 / 26.01 / 31.82. Kernel-level experiments
(tiles, loaders, split-K, rmsnorm fold, certified head): kernel-q8-gemm-gemv.md; decode attention:
kernel-decode-attention.md. Open headroom: qkv GEMV (303 GB/s) and decode attention (~0.7 ms at C=1024).
Baselines (Mac, recorded 2026-11-17): llama.cpp Q8_0 prefill 16 / 128 / 512 / 2048 = 52.6 / 241.1 / 1003.1 /
4533.8 ms, decode C=128 / 1024 / 4096 / 16384 = 33.5 / 39.3 / 43.2 / 50.3 ms; MLX (mlx-lm, the same checkpoint)
81.1 / 254.1 / 1099.0 / 4528.3, decode 23.8 / 25.0 / 26.0 / 32.3 ms (MLX decode = ~336 GB/s on ~8 GB per token).

## 2026-11-17 · first opt graph: decode GEMV ahead from the start · kept
- lk_q8_gemv_ks (K split across 8 simdgroups, 16 bytes per lane per step = a quarter group, float
  `s * sum(x q) + b * sum(x)`), the f16 opt graph with 8-bit ops; M > 1 through dequant_q8 into an f16 scratch + the
  f16 steel GEMM. Decode 23.23 / 24.39 / 25.30 / 30.66 ms: ahead of MLX on all four. Prefill 16 / 128 / 512 / 2048 =
  154.9 / 287.4 / 1022.2 / 3832 ms: the scratch path writes and re-reads every weight as f16 (8 GB -> +32 GB of
  traffic per pass), fatal at small M.

## 2026-11-17 · lk_q8_gemm: dequant in the B loader (MLX qmm_t's design) · kept
- Steel GEMM whose B loader dequantizes 8-16 bytes per thread per K tile to half in threadgroup memory
  (`half(fma(s, q, b))` in float: the dequant_q8 value, so the M > 1 numerics are unchanged). Prefill 85.3 / 267.4 /
  882.9 / 4055 ms: 512 now ahead of llama.cpp, 2048 worse than the scratch path (compute-bound there: the scratch's
  traffic is amortized over 2048 rows, while the loader re-dequantizes each weight tile once per 64-row block) ->
  f16.q8_direct_max_rows = 1024.
- Research (agent, MLX quantized.h / quantized.cpp, llama.cpp kernels/mul_mv_mma.metal PR #29869, MLX issue #4621):
  M2 Max MLX itself loses its fused 32x32 qmm to dequant + GEMM at M >= 512 (#4621: 7.46 vs 6.52 ms at 512).

## 2026-11-17 · lk_q8_gemm_fr: few-row MMA for 2-16 rows (llama.cpp PR #29869) · kept
- The f16 few-row kernel (8x8 float fragments filled from registers, K split across simdgroups, one threadgroup
  reduction) with int8 rows: a lane's 16 bytes per 64-chunk = one group, one scale / bias per row per chunk.
  Prefill 16: 85.3 -> 39.9 ms (llama.cpp 52.6, MLX 81.1).

## 2026-11-17 · tile tuning at prefill 128 (prof-lokinfer tune, interleaved, hot GPU) · kept (64x64 from 64 rows)
- New prof targets llama3_8b_q8_{prefill,decode}. Grid big_min_rows {64, 256} x bk {32, 64} x small tile {32x32,
  64x32}: 64x64 tiles from 64 rows -14 % (each weight dequantized twice at M = 128 instead of 4x); bk and the small
  tile within noise. Default f16.q8_big_min_rows = 64. Bench: 244.8-250.3 ms vs llama.cpp 241.1.
- Note: sustained tune runs read ~10 % higher than the bench (hot GPU); rank within one tune only.

## 2026-11-17 · three loader ideas at M = 128 (prefetch, half dequant, 128-row tiles) · reverted
- **Prefetch** (f16.q8_prefetch: tile k + 1's bytes into registers before tile k's MMA, as llama.cpp's mul_mm issues
  its loads before the barrier): +2.7 % at 128, +4.8 % at 512. Removed.
- **Half dequant** (f16.q8_half_dequant: bytes -> half exactly via `(q | 0x6400) - 1024`, then one half fma):
  bit-identical to the float path (test_half_dequant_bit_exact: the GPU half fma rounds once), +0.7 / +0.8 % ->
  dequant ALU is not the limiter. Kept as an option, default off.
- **Bigger tiles** (f16.q8_tile_big 128x64 with 4x2 simdgroups, 128x32 with 4x1: each weight dequantized once at
  M = 128): +7.6 / +8.3 % at 128 (fewer threadgroups: 64-128 per GEMM on 38 cores), 512 a tie. 64x64 stays.
- The q8 GEMMs run at 7.0-7.7 TF/s vs the f16 GEMMs' ~9.5 at the same M (f16 8B prefill 128 = 202 ms). Back online
  for the limiter (llama.cpp mul_mm's 8x8-block threadgroup layout, split-K, occupancy).

## 2026-11-17 · split-K (occupancy is not the limiter) · no gain, opt-in
- Research agent #2 (metal-flash-attention GEMMKernelDescriptor: ~9 threadgroups per core on M1 / M2; MLX
  quantized.cpp qmm_splitk: `split_k = max(1, 512 / tgs)`; philipturner/metal-benchmarks: ALU saturates at ~24
  simdgroups per core): our 64x64 q8 GEMM launches 128 threadgroups for q / o / down at M = 128 (3.4 per core).
- f16.q8_splitk (new lk_q8_gemm_sk: grid z = K slice, float partials, the f16 lk_f16o_sk_reduce + residual):
  targets 256 / 384 / 512 vs off: +0.0 / +1.1 / +0.3 % at 128, +-0.2 % at 512. Kept as an option, off.

## 2026-11-17 · split SwiGLU: -2 % at 128, prefill 128 now ahead · kept
- The fused gate|up kernel (121 of 245 ms at M = 128) runs two K loops per tile and re-reads the activation tile.
  As the f16 path's f16.swiglu_split (I4.48): one float-output direct GEMM over the 2N [gate ; up] rows
  (lk_q8_gemm_*_f32) into the 36 MB split buffer, then lk_f16o_swiglu_rows (one rounding, as the fused kernel), in
  row chunks when 2N x M floats exceed the buffer. Tune -2.0 % at 128 -> f16.q8_swiglu_split default 1024 rows.
- Bench (30 s cool-down): prefill 128 / 512 / 2048 = 230.56 / 851.61 / 3813.22 ms: prefill 128 ahead of llama.cpp
  (241.1) for the first time.

## 2026-11-17 · decode: re-measure vs MLX, profile, rmsnorm folded into the GEMV · reverted (fold)
- Separate processes, alternating, 30 s cool-down (one model in memory at a time): round 1 lokinfer C=128 / 1024 /
  4096 = 22.53 / 23.41 / 24.54 vs MLX 23.86 / 25.52 / 26.01 ms; round 2 24.34 / 25.06 / 26.07 vs 24.60 / 24.50 /
  26.01 (the Mac busier in round 2). Means: lokinfer 23.44 / 24.24 / 25.31 vs MLX 24.23 / 25.01 / 26.01 (-3 %): ahead,
  thin. The recorded 24.63 at C=128 (10:40) was a slow-state reading.
- Profile decode C=1024: 23.3 ms e2e, speed of light 22.0 ms (94 %). gate|up GEMV 372 GB/s (99 % of the measured
  peak), o / down 362 GB/s, qkv (rmsnorm dispatch + GEMV, N = 6144) 303 GB/s (+0.55 ms over its bound), LM head
  393 GB/s, attention 1.0 ms (+0.67, the f16 port's kernel).
- f16.q8_rms_gemv_fused (lk_q8_rmsi_gemv_ks: the f16 rmsi design, x^2 and x * gamma in the GEMV's pass, no normalized
  row rounding; op tests vs the exact normalized row): +14.5 % at decode C=1024 (tune, interleaved): the int8 GEMV is
  already ALU-heavy (byte -> float converts, two fmas per group), the extra per-lane math costs more than the removed
  dispatch. Kept as an option, off.
- **GEMV shape (f16.q8_gemv), and a measurement lesson.** prof-lokinfer tune (6 variants in one process, decode
  C=1024) ranked 4x2 first by -11 %, with every variant at 29-33 ms (vs 23.3 ms for one graph). Separate processes,
  alternating, 2 rounds, 30 s cool-down: 8x1 22.83 / 24.16 / 25.45 vs 4x2 23.33 / 24.91 / 25.64 ms (C=128 / 1024 /
  4096): the default 8x1 stays. For the 8B decode, an in-process tune of several graphs is not trustworthy (all
  variants slowed ~30 %, the ranking inverted); confirm decode choices with separate processes (bench_llama3.py + the
  LOKINFER_* env override).

## 2026-11-17 · decode attention: full GQA (G = 4) and keys per step on the Mac · reverted (mac-gpu G = 2)
- From the iPhone 3B work (llama3-q8-iphone-gpu.md: G = 3 instead of 1 closed the long-context gap there). The 8B's
  4-head groups ran G = 2. Separate processes, 2 rounds, 30 s cool-down, decode C=1024 / 4096 / 16384 (means):
  G = 2 24.73 / 26.19 / 30.22, G = 4 24.97 / 26.22 / 31.55, G = 4 + 8 keys per step (f16.attn_decode_un = 8)
  25.13 / 27.02 / 33.74 ms. On the M2 Max reading each K / V row twice costs nothing measurable (the second read
  hits the cache) and a bigger G or UN costs registers / threadgroup memory: G = 2 and UN = 4 stay for 4-head groups.

## 2026-11-17 · qkv-only rmsnorm fold; decode noise · reverted
- f16.q8_rms_gemv_fused = 2 (fold only for rmsnorm_gemm_q8, the qkv GEMV at 303 GB/s; the SwiGLU op's 2N-row GEMV paid
  the fold in every threadgroup): 3 alternating rounds, decode C=128 / 1024 / 4096 means off 23.71 / 24.09 / 25.38 vs
  on 24.42 / 24.80 / 25.22 ms: not kept.
- Run-to-run spread of the Mac decode today: ~1 ms (C=128: 22.5-24.3 across runs, other processes active on the
  machine), larger than the margin to MLX (23.80). Settling it with interleaved lokinfer / MLX rounds (median).
- Certified head on the 8-bit Mac decode: +0.5..+2 ms (llama3-q8-iphone-gpu.md): the Mac stays on the dense head.

## 2026-11-17 · decode settled: 3 interleaved rounds vs MLX · recorded
- Method: lokinfer and MLX alternating in separate processes, 3 rounds, 30 s cool-down before each case, the median.
- Result: lokinfer C=128 / 1024 / 4096 / 16384 = 22.61, 24.50, 22.85 / 23.76, 23.25, 24.57 / 24.51, 25.80, 24.68 /
  30.77, 30.59, 30.80 -> medians 22.85 / 23.76 / 24.68 / 30.77; MLX 23.87, 24.47, 23.95 / 24.84, 24.81, 24.48 /
  26.01, 27.10, 26.00 / 31.84, 31.66, 31.82 -> 23.95 / 24.81 / 26.01 / 31.82: ahead 4.6 / 4.2 / 5.1 / 3.3 %.
- Decision: both medians recorded (perfdb notes say so); the earlier single-run 24.06 / 24.63 at C=128 were slow-state
  readings.
