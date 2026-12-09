# S10 lead: prefill at M ≈ 250–450 rows (research 2026-12-08, before any kernel change)

Gap (S7 Mac record 20-54-37): clip-30s prefill 216 vs 175 ms (mlx-qwen3-asr), tts-dictation 151 vs 120 ms. This is
~5.2 vs ~6.5 TF/s. Attention is ~3 % of the FLOPs at 400 rows, so the gap is GEMM efficiency.

What MLX 0.32.5 runs (matmul.cpp, identical on main; ideas only, no code taken):
- M2 Max is very likely arch letter `c` (PR #4961 lists M2 Pro = g14s). Both s and c take the "medium device" branch:
  64x64 tiles, BK 16, 2x2 simdgroups, no swizzle, for every f16 shape.
- Split-K (32x32, 2 partitions, f32 reduce) when the 16x16 output cells are <= 1024 (c) / 2048 (s/d) and K >= max(M, N).
- mlx-qwen3-asr: 7 unfused GEMMs per layer, no mx.compile, one causal prefill, fused SDPA with an array mask.

Ranked ideas (to race at L1 vs mx.matmul on the 4 fused LM GEMMs at M = 250 / 400 first):
1. Re-test the 64x64 tile on the CURRENT own core (lk_mma) at 256–1535 rows: the 11-14 rejection was on the old
   MLX-derived core; the 12-07 encoder entry shows 64x64 winning once the grid fills. At M = 400, gate|up = 1344 and
   qkv = 448 threadgroups.
2. Pick the tile by threadgroup count vs resident capacity (Turner's rule; GPU core count: 30 per system_profiler,
   check), not by row bands.
3. Fused SwiGLU: interleave gate / up per tile, so A is staged once and the K loop runs once.
4. Check the rmsnorm-prologue cost per N tile (fold the sum of squares into the K loop).
5. 2-way split-K on 64x64 for o / down at ~250 rows.
6. (low) An 80-row tile for 400 rows.
Sources: MLX matmul.cpp v0.32.5, sdpa.cpp, PR #3087, PR #4961, mlx-qwen3-asr repo, Philip Turner GEMM notes,
llama.cpp ggml-metal-device.cpp.

Targeted pass before ideas 1-3 (2026-12-08 21:25):
- Fused gate|up + SwiGLU: DeepFusionKernel (arXiv 2602.11808) +9.7-13.2 % on A100 / H100, best config shape-dependent;
  tile-level epilogue fusion (arXiv 2607.02521) puts the materialized SwiGLU at up to 37 % of MLP time on small / mid
  models; PipeLink (arXiv 2610.37200) interleaves gate / up rows (64 + 64 per tile, as cuDNN's swiglu layout) at
  M = 4096-16384, parity with a hand-fused kernel. Expectation for us: low tens of % on the gate|up GEMM at best;
  race it after the tile choice (idea 1), not before.
- Tile vs occupancy: Apple's Metal Performance Primitives guide warns large threadgroup tiles lose on small shapes
  (occupancy, dimension quantization); a base-M2 write-up found 32x32 slower than 16x16 because of the 32 KB threadgroup
  memory; Philip Turner's metal-benchmarks / GEMM gists (M1 Max 32x32 / 48x48) say odd sizes degrade. No published
  M2 Max 64x64-at-small-M number: measure (idea 1 race at M = 250 / 400, every LM GEMM).

Own numbers re-read (21:32): isolated prefill 30 s on the Mac = 137-185 ms (diary: tag 137, rounds 141 / 147, noisy runs
185) vs 216 ms in the E2E record stage, and the encoder 47.5-49 vs 79.5 ms (s10-encoder.md). Both stages lose ~30+ ms
inside the E2E request, outside the GEMM efficiency question: measure kernel time vs stage wall in the worker FIRST,
before racing tiles; the GEMM races still run (L1 must win at every shape regardless).

## Research pass 2 (2026-12-09 10:01): mid-M f16 GEMM tiles and power on M2 Max (ideas only, no external code)

- MLX steel (matmul.cpp GEMM_TPARAM_MACRO, M2 Max = 's' "medium" class): always bm 64 / bn 64 / bk 16 / wm 2 / wn 2
  (128 threads, 32x32 per simdgroup), one threadgroup buffer (16 B row pad), 2 barriers per bk step, no double buffer.
  Split-K when ceil(M/16)*ceil(N/16) <= 2048, K/16 >= 8, K >= max(M, N): 32x32 tiles, 2 partitions (f32 partials +
  accumulate). mlx-qwen3-asr keeps q / k / v / gate / up / down separate. At M 150 / 250: down, q / o, k / v use split-K
  2x; gate / up 64x64. At M 400: 64x64 except k / v (split-K).
- llama.cpp kernel_mul_mm: > 8 rows and K >= 32; 64 weight rows x 32 tokens per threadgroup, NK 32, 4 simdgroups,
  6144 B shared, activations converted to half in threadgroup memory.
- metal-flash-attention GEMM (Apple7/8): 48x48x32 for all-f16 (2x2 simdgroups of 24x24, async loads); 32x32x32 when
  cores x 9 >= the number of 48x48 blocks (38 cores: 342); keeps the variant with the highest
  maxTotalThreadsPerThreadgroup (least register pressure).
- Power: Asahi t602x device tree, GPU states 1236 / 1338 / 1398 MHz at 843 / 887 / 918 mV (template values): our
  1396 -> 1237 sag is two states down; the top state costs ~+19 % energy per op (V^2 f). Firmware power filter
  avg-power-filter-tc-ms = 300: a 123 ms 38 W burst is still in the window when the next request lands.
  philipturner/metal-benchmarks: ~208 KB registers + ~60 KB threadgroup memory per core; "Apple vs. Oranges"
  (arXiv 2502.05317): MPS GEMM 0.2-0.46 TFLOPS/W, energy dominated by data movement.
- Our prefill at 250 rows: ~705 GFLOP in 123 ms = 5.7 TFLOPS (peak ~10.9 at 1398 MHz), ~4.7 J.

Experiments for the L1 race (M 150 / 250 / 400, every Qwen LM GEMM; score ms AND J AND the clock of a back-to-back
second call):
1. tile sweep per shape: 64x64x16, 64x32 NK 32, 48x48x32, 32x32x32, plus ours;
2. split-K 2x vs none for down, q / o, k / v at M 150 / 250;
3. register-pressure gate (maxTotalThreadsPerThreadgroup) vs J per FLOP;
4. power pacing: a prefill holding ~25-28 W average vs 38 W, scored as two calls 0-300 ms apart;
5. single vs double-buffered threadgroup memory, bk 16 vs 32 (fewer barriers / threadgroup round trips -> J).

Sources: github.com/ml-explore/mlx (mlx/backend/metal/matmul.cpp, steel/gemm/gemm.h), github.com/ggml-org/llama.cpp
(ggml/src/ggml-metal: ggml-metal-common.cpp, kernels/mul_mm.metal), github.com/philipturner/metal-flash-attention
(Sources/FlashAttention/GEMM), github.com/philipturner/metal-benchmarks, github.com/AsahiLinux/linux
(arch/arm64/boot/dts/apple/t602x-common.dtsi, t6021.dtsi), arxiv.org/abs/2502.05317.

## Research pass 3 (2026-12-09 11:49): back-to-back requests and GPU DVFS

- Apple GPU DVFS is more conservative than Adreno and degrades more under sustained load (iPad LLM study,
  arXiv 2410.03613); no public measurement of Apple GPU clocks across back-to-back prefill-heavy requests was found:
  our own counters stay the only evidence (diary 2026-12-09: 1398 -> 1236 MHz after a 38 W prefill).
- Prefill is the clock-sensitive phase, decode much less (arXiv 2603.23640; GreenLLM arXiv 2508.16449); mobile
  governors pick suboptimal clocks for LLM phases (arXiv 2507.02135).
- Consequence for the race: score each arm on (a) time, (b) energy, (c) the time of an identical second call issued
  right after (the burst effect). An arm that is slower alone but cooler can still win a burst; the E2E cells that
  lose are bursts of cold requests (dictation-growing, the reps of a timed block).

## Research pass 4 (2026-12-09 12:02): MLX steel tile rule at the traced shapes (mlx/backend/metal/matmul.cpp)

GEMM_TPARAM_MACRO keys on the last letter of the GPU architecture: 'g'/'p' -> 64x64x16 wm 1 wn 2 (nt: 64x32x32);
'd' -> 64x64x16 wm 1 wn 2 when batch x M x N >= 2^20 and 2 max(M, N) > K, else 64x32x32 (nt) / 64x64x16 (nn); every
other letter -> 64x64x16 wm 2 wn 2; M <= 32 -> 32x32x16. SIMD split-K only when ceil(M/16) x ceil(N/16) <= 2048 ('d' /
's', else 1024), K >= max(M, N), K/16 >= 8. At the traced sizes (encoder 383 x 3072 x 1024, LM qkv 401 x 4096 x 2048,
down 401 x 2048 x 6144) no split-K applies: MLX runs 64x64x16 (or 64x32x32 for down on 'd'). Our race arms
small_64x64x16 / small_64x32x32 cover both; so the MLX lead at these cells is not a tile choice we lack.
Correction (same pass): at M <= 256 the down GEMM (N 2048, K 6144) has ceil(M/16) x 128 <= 2048 tiles and K >= max(M, N),
so MLX does split it (partitions = clamp(next_pow2((K/16) / tiles), 2, 32) = 2): consistent with pass 2 (split-K 2x
at M <= 250). tts-dictation (247 rows) is in that range, clip-30s (401) is not. Our 'base' arm already splits K at
these sizes ('nosplitk' is the control).

## Research pass 5 (2026-12-09 12:17): can an app hold the Apple GPU clock?

- No public API: Apple (developer forums thread 702651, 2022) "no way to hint the GPU to ramp up"; the Metal debugger /
  Instruments "Performance State: Maximum" only applies while profiling. Feedback for a latency-sensitive hint was
  "under investigation" and still open in 2025 (thread 768160, real-time audio DSP on Metal: same symptom).
- Ramp-up: ~10 ms from the medium to the high state once a kernel runs (M1 Max measurement in 702651): kernels shorter
  than that never see peak clock. Community workaround: keep one SIMD group busy-spinning ("horrible but effective").
- Our case is the other direction: a power-limited sag after hot work (38 W prefill, ~300 ms filter), not a slow ramp.
  Levers left: less energy per prefill (fewer bytes / FLOPs, better reuse), or spreading the hot work. The queued
  idle-gap + burn measurement separates ramp-down (idle) from sag (burn) before choosing.

## Research pass 7 (2026-12-09 13:35): small-M prefill GEMMs (rows 44..70) for the L1 scorecard

Scorecard (ab_vs_mlx_gemm.py, REPS 8): qkv / gate|up tie MLX at 44..50 rows (1.01..1.08) while o / down win
(0.58..0.89). Both losers have N >= 4096: with 32-row tiles the [N, K] weight (16.8 / 50 MB) is read once per 32-row
block = twice at 50 rows; MLX's 64x64 tile reads it once. Published small-M designs all keep the weight read once and
reuse it across the activation rows:
- llama.cpp kernel_mul_mm: 64 weight rows x 32 activation rows per threadgroup, K chunk 32, simdgroup 8x8 (as quoted
  in a ported kernel's source: docs.rs ferrum-kernels q4_k_gemm.metal).
- BaseRT (arXiv 2607.00501): stock MLX's tiled GEMM costs ~5x the M = 1 time at M = 8 for the same weight traffic;
  reusing each weight block across the rows in registers brings it to 4.1-4.5x (+9..20 % on Qwen3 shapes).
- "Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon" (arXiv 2610.31479), metalSPARSE
  (arXiv 2611.14545): above ~8 rows a GEMM beats the GEMV tiers; small batches transpose the activations once.
Next try: our 64x32x32_2x2 steel_small tile (64 activation rows: weight read once up to 64 rows, 128 threadgroups at
N 4096) vs the default, raced against MLX at 44 / 50 / 70 rows.
