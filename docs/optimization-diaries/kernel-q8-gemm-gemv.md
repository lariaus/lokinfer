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

## 2026-11-18 · 4-bit (BITS = 4) on every q8 kernel · kept
- Idea: MLX 4-bit (group 64, 4.5 bits / weight) is the 8-bit format with nibbles; the q8 kernels' structure (K-split
  GEMV, few-row MMA, steel with a dequantizing loader, tensor-op loader) carries over with a 4-bit unpack (the 4-bit
  port, docs/impl-notes/llama3-q4-port-plan.md C3: MLX qmv_fast / affine_qmv_mma / qmm_t bits 4, llama.cpp q4_0).
- Method: a BITS template parameter (lk_q8_gemv_ks, lk_q8_cert_rescore_ks, lk_q8_gemm / _sk via LkQLoaderSel ->
  LkQ4LoaderB, lk_q8_gemm_fr, lk_f16t_gemm_q8_nax) + lk_q4_embedding, instantiated as lk_q4_* / *_q4_nax*; host
  prepareQBits(bits); ops *_q4_opt. GEMV: each lane still 16 values per step = 8 bytes (one ushort4); MLX's no-shift
  dot: x pre-scaled by 1, 1/16, 1/256, 1/4096 against nibbles masked in place (exact in float: power-of-two scaling).
  Loaders: 8 nibbles per 32-bit word -> half(fma(s, q, b)) in float, or exactly via (v & 0x000f000f) | 0x64006400
  (f16.q8_half_dequant). Tensor loader: one ushort of 4 nibbles per lane row.
- Result: tests/kernels/test_q4_gpu.py 445 passed on the Mac and on the iPhone at the first run (every path / option
  vs float64, half dequant bit-exact vs float dequant, embedding bit-exact, certified head = dense argmax);
  tests/models/test_llama3_q4.py 8 passed.
- Decision: kept; performance per regime in the 4-bit model diaries (llama3-q4-*.md). Retry the structure (e.g. 32
  values / 16 B per lane in the GEMV) only if the profile shows the GEMV below bandwidth.

## 2026-11-18 · 4-bit tensor loader: exact half dequant · kept (iPhone llama3 settings)
- Idea: the 4-bit tensor-op GEMM (lk_f16t_gemm_q8_nax<.., 4>) spends its time dequantizing fragments (iPhone 3B
  prefill 512 = 382 ms, the same as the 8-bit port, while MLX Swift went 387 -> 350 from 8 to 4 bits). Build the half
  values straight from the nibbles ((v | 0x6400) - 1024 on 0x000f000f lanes) and one half4 fma instead of 4 shifts /
  masks, a float4 fma and a convert.
- Method: lkt_fload_q8<4, HD> (`_hd` pipelines, f16.q8_half_dequant = 1 selects them for 4-bit); iPhone op tests
  (incl. test_half_dequant_bit_exact_q4 on the tensor path: bit-identical); bench_llama3_iphone prefill 128 / 512, 2
  alternating rounds.
- Result: hd 98.66 / 374.30, 100.10 / 378.13 vs float 101.82 / 383.82, 101.97 / 385.64 ms (-2 %).
- Decision: kept, on for the iPhone (models/llama3/runtime_options.json iphone-gpu f16.q8_half_dequant = 1).

## 2026-11-18 · 4-bit tensor GEMM, 128 x 128 tiles (64 rows per simdgroup) · reverted
- Idea: each dequantized B fragment feeds TM = SM / 16 A fragments; 64 rows per simdgroup (TM = 4) halves the
  dequant per FLOP vs the 64 x 128 tile (TM = 2).
- Result (iPhone 3B, hd on): prefill 128 124.64 vs ~99 ms (one tile row: half the threadgroups); 512 / 2048 461.53 /
  1420.50 vs 378.52 / 1535.69 (the phone heating: 2048 not comparable), round 2 534.00 vs 380.18 -> far slower at
  512 (register pressure: 4 x 2 float accumulator fragments per simdgroup, 8 x 2 with SwiGLU).
- Decision: removed. Retry only with a shared, dequantize-once B tile that doesn't grow the accumulators (MLX's NAX
  staged loader: research pending).

## 2026-11-18 · 4-bit GEMV shapes on a microbench; 32 values per lane (v32); separate SwiGLU shape · kept (Mac llama3)
- Idea: more bytes in flight per lane: each lane reads 16 B per row per step (32 values, half a group) instead of 8
  (`VPL` template, `lk_q4_gemv_ks_<SG>x<R>v32`); the SwiGLU GEMV (2 x NR rows live) gets its own shape
  (f16.q4_gemv_swiglu) since its register pressure differs.
- Method: whole-model profiles could not rank shapes (the Mac's bimodal GPU state: the same config 15-25 ms); a GEMV
  microbench instead (scratch script: 16 ops per call, each with its own 4-bit weight so nothing stays in the 48 MB
  SLC, 6 interleaved rounds x 30 calls, p10; min / p10 / median within 2 %).
- Result (p10 ms; 8B shapes): SwiGLU 2 x 14336 x 4096: 4x4 3.653 (289 GB/s), 2x4 3.360, 4x2 3.371, 8x1 3.822,
  4x2v32 3.210-3.227 (328), 4x4v32 6.172 (spills), 2x4v32 5.725, 8x2v32 3.814. down 4096 x 14336: 4x4 1.723, 4x2v32
  1.702, 8x2v32 1.676, 4x4v32 1.686. o 4096 x 4096: 4x4 0.639, 4x2v32 0.598 (best), 8x4 0.694. qkv 6144 x 4096: 4x4
  0.837, 4x2v32 0.794 (best).
- Decision: models/llama3/runtime_options.json mac-gpu f16.q4_gemv = f16.q4_gemv_swiglu = 4x2v32 (~1 ms per 8B decode
  token); global defaults stay 4x4 (the iPhone measured 4x4 best among the 16-value shapes; v32 untested there).
  Short GEMVs (o: 250 GB/s) are the remaining gap; retry 8-row shapes only with fewer live registers.

## 2026-11-18 · 4-bit rmsnorm-folded GEMV (lk_q4_rmsi_gemv_ks) · opt-in (no gain)
- Idea: drop the 64 rmsnorm dispatches per 8B decode token (the qkv op ran 240 GB/s vs ~285 for its GEMV alone).
- Method: lk_q4_rmsi_gemv_ks<NSG, NR, SWIGLU, VPL> (sum of squares from the lanes' x reads, x * gamma into the
  nibble dot, rsqrt in the epilogue), f16.q8_rms_gemv_fused 0 / 1 (both ops) / 2 (qkv only); tests (exact normalized
  row reference) pass. In-model prof-lokinfer decode C=1024, 2 rounds, compared on p10 (the fast-mode floor; medians
  swing with the Mac's GPU state).
- Result (p10 ms): off 14.232 / 14.407, both 14.258 / 14.295, qkv only 14.238 / 14.268: no difference.
- Decision: kept opt-in (off), as the 8-bit fold. The rmsnorm dispatch is not a measurable cost at this size.

## 2026-11-18 · 7-simdgroup GEMVs for K = 14336 (exact passes) · no gain
- 7x2v32 (K = 14336 = 2 passes) vs 4x2v32 (3.5): down GEMV microbench 1.678 vs 1.705 ms (-1.6 %), 7x2 (16 values)
  1.662, 8x2v32 1.675: the idle half pass is not the limiter (the per-layer GEMVs plateau at ~315-340 GB/s, the
  128K-row LM head reaches 370). Not used.

## 2026-11-18 · 4-bit v32 GEMV: shared scale / bias loads via a simd shuffle · reverted
- Idea: the 2 lanes of a 64-group each loaded s and b (3 loads per row and step); split them and swap with
  simd_shuffle_xor (2 loads). Microbench p10 (v32 vs shuffled): SwiGLU 3.222 vs 3.184, down 1.706 vs 1.736, qkv 0.795
  vs 0.804 ms: +-1 %, mixed sign. Load-instruction count is not the GEMV limiter. Removed.

## 2026-11-18 · 4-bit rmsnorm fold, re-measured on the microbench · kept for qkv (Mac llama3)
- The in-model p10 A/B (entry above) could not resolve it; GEMV microbench (16 distinct weights, p10): qkv 6144 x 4096
  rmsnorm_gemm_q4_opt separate 0.990 / folded 0.939 ms (-5 %; plain GEMV 0.993); gate|up SwiGLU separate 3.226 /
  folded 3.258 (+1 %). New key f16.q4_rms_gemv_fused (the 8-bit one stays off); models/llama3/runtime_options.json
  mac-gpu = 2 (qkv only): ~ -0.1 ms per 8B decode token.

## 2026-11-18 · 4-bit GEMV with MLX qmv_fast's geometry (row split: each simdgroup its own rows, full K) · reverted
- Idea (research agent: MLX qmv_fast = 2 simdgroups x 4 rows over the full K, no threadgroup reduction; llama.cpp
  mul_mv_q4_0 the same): a row-split mode `RS` on lk_q8_gemv_ks<.., 4>.
- Result (microbench p10 ms; ours = 4x2v32, K split over 4 simdgroups): SwiGLU 3.208 vs best RS 3.295 (2x2v32r);
  down 1.721 vs 1.773; qkv 0.800 vs 0.831; o 0.596 vs 0.621: the K-split kernel is 3-10 % faster on every shape.
- Decision: removed. Research context (2026-11-18): no published M2 Max 8B 4-bit decode above ~70 tok/s (llama.cpp
  Q4_0 7B 66 tok/s, discussion #4167); lokinfer and MLX both ~69 tok/s at C=128.

## 2026-11-18 · 4-bit steel GEMM options at 128 rows (Mac) · defaults kept
- Microbench M = 128 (p10 ms; 16 ops per call): SwiGLU 2 x 14336 x 4096 default 58.85 vs big tile from 256 rows
  68.06, BK 64 69.14, 128x64 68.48, 128x32 68.79, split-K 512 68.79, dequant + f16 GEMM 68.17; down 4096 x 14336
  default 34.99, split-K 512 34.28 (-2 %), others 39.5-51.9; qkv default 15.39 = split-K 15.39, others 15.7-20.8.
  The 8-bit defaults (64x64 from 64 rows, BK 32, no split-K) are the 4-bit optimum too; split-K's -2 % on one op is
  ~0.5 % of the prefill: not set.

## 2026-11-18 · 4-bit tensor kernels: shared-B (q4s, reverted), gate-up paired SwiGLU (gu, kept), 64 x 64 tiles (kept)
- q4s (the q8s structure with a nibble loader, + float-output variant for the split SwiGLU): iPhone prefill 512 501 vs
  376 ms: sharing costs more than the 4x dequant it saves, at 4 bits too.
- gu (lk_f16t_gemm_gu_q8_nax<BITS, HD>, 8 / 4 bits): gate and up rows of the same output columns in one 64 x 128
  tile, one accumulator set per simdgroup, silu * mul via threadgroup memory: iPhone 4-bit prefill 512 -6.4 %, 128 -5 %.
  The 8-bit port has it too (f16.q8_swiglu_gu) but unmeasured, off.
- f16.q4_tensor_tile = 64x64 for the plain GEMMs at N % 128 == 0: -2 % (more threadgroups).
- 2026-11-18 · small-M 16-row tensor tiles (lk_f16t_gemm_q4_nax_16x64, gu 16-row): kept for the 4-bit iPhone 2-16 rows
  (prefill 16 -36 %); 16x32 / 32-column gu tiles no gain. Staged 4-bit kernels (q4st, MLX's loader structure): 1.3x
  (16 rows) / 2.2x (512 rows) slower: off.


## 2026-11-28 · MX formats (BITS 88 / 84, the MX ports)
- Added mxfp8 / mxfp4 to the q8 family with MLX's bit-trick decoders (lk_mx.h) and the power-of-two group scale folded
  into one float (`(e + 8 | 14) << 23`): GEMV (16 values per lane; mxfp4 v32 = one group per lane), Apple10 tensor
  loaders, embedding, head, dequant; Mac M > 1 through dequant + f16 GEMM.
- FP4 decode cost: the first per-nibble decoder (4 masks / shifts per 2 values, ~5.5 ops per value) replaced in the
  GEMV by a word decoder on (j, j + 4) pairs (one shift + 2 masks + 2 shifts + 1 or per 2 values, ~3 ops per value),
  after research on Marlin / gpt-oss decoders (MLX's fp_qmv is likely ALU-bound on the phone at mxfp4). Exact either
  way; speed measured with the model (G11).
- tests/kernels/test_mx_gpu.py: 511 passed on the Mac (iPhone tensor variants pending a phone run).
- Few-row MX tensor GEMV (lk_f16t_gemv[_gu]_mx*_nax[_v32], the Q8_0 port's lk_f16t_gemv_q80_nax with the exact MX
  decode): iPhone MXFP8 prefill 16 60.05 -> 33.43 ms (VL 16) / 32.73 (VL 32) vs MLX Swift main 33.1 (the 2-16-row
  path had been the 64-row tensor tiles). Added the MX rms-fused GEMV (f16.mx_rms_gemv_fused, off until measured)
  and the Mac few-row MMA (lk_mx*_gemm_fr_*). test_mx_gpu.py 691 passed (Mac).
- MX staged tensor GEMM (lk_f16t_gemm[_gu]_mx*st_nax_*: the 4-bit port's staged kernel with one MX block per loader
  chunk) for the MXFP4 prefill-512 gap (358.95 vs MLX Swift 352.04 ms); off by default until the iPhone A/B. Mac rms-fused
  MXFP4 decode tune: fused 1 6.74 vs 7.05 ms (-4.6 %). A missing MX rmsi pipeline now falls back instead of failing.
  test_mx_gpu.py 793 passed (Mac).

## 2026-12-04 · Occupancy regression after the MLX removal (8 / 4-bit 8B prefill +3.3 % / +2.6 %)
- Cooled, balanced A/B vs the pre-removal build (new old old new, scripts/mac_wait_cool.py before each run): 8-bit
  prefill 512 878 vs 850 ms, decode C=128 29.9 vs 29.4 ms; 4-bit prefill 874 vs 852 ms (decode noisy).
- Cause (prof-lokinfer metal regs): lk_q8_gemm_64x64x32_2x2 69 GPRs (704-thread class) vs 67 (768) before;
  lk_q4_gemm_64x64x32_2x2 70 vs 68. Bisected with a standalone metal -c of f16_fused.metal (14 s per variant):
  dropping the edge store / residual epilogue: still 69; dropping the A edge load (lkm::Loader::load_safe, per-column
  zero fill of a 16-wide run): 68; dropping the B loader's edge-row branch: 68. Splitting the K loop into a full-tile
  and an edge loop: 70 (worse: the allocator keeps both loops' state).
- Fix: lkm::Loader::load_rows (K % BK == 0 in these GEMMs, so only rows can be partial: one compare per pass, the run
  or zeros) used for every K tile, and the 4-bit B loader's edge rows made branchless (read the tile's row 0 with
  scale = bias = 0 -> exact zeros). The same branchless change on the 8-bit loader raised it to 69, so not applied
  there. Result: q8 68 / q4 68 / q8_hd 67 / q4_hd 66 GPRs, all 768 class again; swiglu variants 101 / 100 (512 class,
  unchanged). test_q8 / q4 / qk / dequant_q4: 1722 passed.
- Research (2026-12-04): Apple tech talk 111431 ("Scale compute workloads across Apple GPUs" / M3-M5 material): before
  Apple family 9 (M2 Max is family 8) a SIMD-group allocates registers equal to the program's MAXIMUM usage at any
  point, so occupancy is set by the worst point of the kernel (here: the edge-tile code), even if it rarely runs; family
  9+ dynamic caching allocates by live usage. Apple's Metal Performance Primitives guide: pick tiles by divisibility to
  avoid partial-tile cost. Next lever if needed: aligned / unaligned compile-time specializations (no edge code at all
  in the full-tile kernel, chosen host-side when M % BM == 0 and N % BN == 0), not tried yet.
  Sources: https://developer.apple.com/videos/play/tech-talks/111431/ ,
  https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf
- Research before the aligned specialization (2026-12-04): llama.cpp's Metal mul_mm family specializes its kernels
  through function constants (FC_MUL_MM + n indices, e.g. FC_mul_mm_id_map0_ne02), and its tensor-API mat-mat kernel
  needed a K-extent clamp for partial K tiles (#27450): the same split (shape-selected function-constant variants,
  edge handling only where the shape needs it). Implemented as function constant 40 (lk_q_al) on lk_q8_gemm, pipelines
  via GpuContext::pipelineBools, chosen when M % BM == 0 and N % BN == 0.
  Sources: https://app.semanticdiff.com/gh/ggml-org/llama.cpp/commit/a30273376ef669023334fc20ad02ae4ed8196a65 ,
  https://newreleases.io/project/github/ggml-org/llama.cpp/release/b11569
- Research before the quantized-decode diagnosis (+2.2 % at decode C=128 after the removal; 2026-12-04): BaseRT
  (arXiv 2607.00501) and metalSPARSE (arXiv 2611.14545): decode kernels are short, so launch / encoder overhead per
  token is a first-order term (metalSPARSE: ~13 encoders per layer -> 1 = 1.9-2.5 ms / token); check per-token GPU busy
  vs wall split first (host side: pipeline lookups, encoders), then per-op GPU time, old vs new build.
- Confirming A/B (cooled, balanced new / old / old / new vs pre-removal ebaca42, 2026-12-04): 8-bit prefill 512
  838.3 / 839.3 vs 848.3 / 850.0 ms (-1.2 %), 4-bit 850.8 / 849.8 vs 853.4 / 852.5 ms (-0.3 %): prefill regression
  fixed, now ahead of the pre-removal build. Decode C=128 still slower: 8-bit 30.11 / 30.17 vs 29.45 / 29.29 ms
  (+2.6 %), 4-bit 20.81 / 17.79 vs 16.45 / 16.47 ms; a single uncooled 4-bit decode run right after gave 13.16 ms ->
  the 4-bit decode number swings with the GPU clock state; next: decode under prof-lokinfer power (clock per run).
  Committed ae67ee2.
- Decode under prof-lokinfer power (warm, decode case alone, balanced new / old / old / new, 2026-12-04): 8-bit
  22.49 / 22.79 vs 22.58 / 22.59 ms at 1396-1398 MHz, 32.6-33.0 W both = TIE; 4-bit 13.53 / 13.72 vs 14.80 / 14.84 ms
  at 1380-1396 MHz = new 8 % FASTER, but at 36.8-37.1 vs 29.8-29.9 W busy GPU power (~505 vs ~441 mJ per token).
  The A/B's "decode +2.6 %" (29-30 ms) was measured right after the prefill-512 case in the same process: the GPU's
  post-prefill clock / power state, not a kernel regression. Lesson: decode A/Bs run the decode case on its own (warm),
  with the clock reported by prof-lokinfer power; never read a decode number taken after a heavy prefill in one process.
  Open (not a regression): why the 4-bit decode draws +24 % power.

## 2026-12-07 · 8-bit 8B forward pass vs MLX + llama.cpp after the MLX removal (Mac GPU) · 8 / 8 #1
- Why: the quantized models had not been compared with the other engines since the vendored kernels were removed and
  llama.cpp's harness was fixed (per-case --delay idle, median of samples_ns instead of the mean).
- Protocol: bench_llama3.py / bench_llama3_baselines.py --size 8b-q8 --record, LOKINFER_BENCH_COOL_S=8, mac_wait_cool
  before each engine, caffeinate, AC power (pmset checked), one engine at a time.

| Case | lokinfer ms | MLX ms | llama.cpp ms | Speedup vs best |
|---|---|---|---|---|
| prefill 16 | 39.0 | 47.3 | 52.5 | x1.21 |
| prefill 128 | 226.1 | 254.2 | 241.8 | x1.07 |
| prefill 512 | 839.2 | 1071.3 | 886.8 | x1.06 |
| prefill 2048 | 3583.9 | 4500.3 | 4391.8 | x1.23 |
| decode C=128 | 23.5 | 24.9 | 24.8 | x1.05 |
| decode C=1024 | 23.6 | 27.2 | 24.7 | x1.05 |
| decode C=4096 | 24.6 | 25.9 | 41.7 | x1.05 |
| decode C=16384 | 29.7 | 31.7 | 52.1 | x1.07 |

- Tips: llama.cpp is the stronger reference at short / mid prefill (its Q8_0 mul_mm) and short-context decode; MLX at
  long-context decode (llama.cpp's Q8_0 KV path loses 1.7x there). The thinnest cells (prefill 512 x1.06, decode x1.05)
  are where to look first if the 8-bit model is reopened. Decode at ~23.5 ms reads ~8.5 GB per token = ~360 GB/s: the
  measured DRAM ceiling, so decode can only win further by reading fewer bytes (not allowed: no lossy shortcuts).
