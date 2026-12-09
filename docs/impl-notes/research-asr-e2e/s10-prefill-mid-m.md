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
