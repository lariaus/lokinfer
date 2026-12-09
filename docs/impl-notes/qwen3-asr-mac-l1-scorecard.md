# Level 1 kernel scorecard -- Qwen3-ASR-1.7B f16, Mac GPU (M2 Max), lokinfer vs MLX

S10 of docs/impl-notes/qwen3-asr-e2e-plan.md, recorded 2026-12-09. lokinfer runs only its own kernels; MLX 0.32.5 (the
version mlx-qwen3-asr pins, the fastest Mac reference of the S7 record) runs as a separate library in the same Python
process, never inside lokinfer. Ratio = ours / MLX GPU time per call (< 1 = lokinfer faster).

Shapes = every E2E scenario's traced shapes (bench/e2e/asr_shapes.py -> perf/qwen3-asr-shapes.json, 15 scenarios, 811
distinct op shapes): LM prefill rows 44 / 50 / 70 / 90 / 96 / 122 / 146 / 148 / 149 / 174 / 200 / 225 / 226 / 247 / 401 /
1167 / 1279 / 1473 / 1872 / 2048; live tail prefills (44..1459 rows at KV positions prefix + 104 k); decode at the
per-request position ranges (50..19584); the encoder at M = 26..15597 rows (offline: every window of a request in one
call; live: 104-row windows).

## Method
- bench/external/ab_gpu_time.py (MODEL=qwen3-asr | qwen3-asr-enc): both engines interleaved in one process (alternating
  1 s blocks, 0.4 s idle gaps); our GPU time from command-buffer timestamps, MLX's from a Metal System Trace of the same
  process; self-check: our blocks in the trace / our timestamps = 1.000.
- Every row CHAIN = 16 dependent calls in one compiled graph / one MLX evaluation, as the layers run back to back in one
  command buffer. Single sub-0.5 ms calls with a sync after each keep the GPU at a low clock (time stops scaling with
  the work; encoder qkv 306 us at 104 rows vs 316 us at 383) and gave false losers (fc2 104: 1.31 single, 0.655 chained).
  Residual ops chain through the residual input, the others through a zero-cost view of the output (both engines).
- The reference side mirrors mlx-qwen3-asr's model code: LM = rms_norm + matmul (qkv), + SiLU * up (gate|up), matmul +
  residual (o, down); encoder = nn.Linear (addmm) with separate q / k / v, nn.gelu (erf) after fc1 / proj1, fc2 +
  residual + f16 clip; window attention = fused SDPA with the block-diagonal additive mask below 20 windows, one SDPA
  per window above (its segmented path); LayerNorm = mx.fast.layer_norm. Ours = the fused ops the model runs, with the
  model's mac-gpu runtime options (the encoder graph's "encoder:" scoped keys for encoder ops).
- Not used (biased): wall time per call (~0.1 ms host overhead), N independent calls per evaluation (MLX overlaps them),
  single calls on an idle GPU (clock).

## Current scorecard (generated: bench/l1/score.py RESULTS --md; 2026-12-09 21:28)
Method: bench/l1 sweep (one Metal System Trace per batch, blocks found by CPU windows, 6-14 ms jittered gaps, kernel /
kernel time from the same trace; overlapping-interval rows by our cb span). Decode cells of 10-20 us per call are being
re-measured with long samples (1 ms samples gave per-pair spread 0.8-1.8). The tables below this section are the earlier
hand-picked subset (290 cells), kept for history.

### Full sweep (bench/l1, every traced shape): 758 / 793 won

| op | won / cells | ratio range (ours / MLX) | losers (shape ratio) |
|---|---|---|---|
| addpos (encoder) | 15 / 15 | 0.596 .. 0.895 | - |
| certhead | 0 / 1 | 2.026 .. 2.026 | 1 2.026 |
| cnn (encoder) | 15 / 15 | 0.705 .. 0.827 | - |
| down | 88 / 88 | 0.524 .. 0.982 | - |
| emb | 84 / 87 | 0.454 .. 1.630 | 2048 1.630, 1872 1.217, 1167 1.130 |
| embdev | 1 / 1 | 0.269 .. 0.269 | - |
| fc1 (encoder) | 19 / 19 | 0.388 .. 0.987 | - |
| fc2 (encoder) | 18 / 19 | 0.405 .. 1.028 | 1455 1.028 |
| gateup | 88 / 88 | 0.729 .. 0.966 | - |
| lmattn | 71 / 95 | 0.317 .. 1.127 | 179@0 1.127, 424@0 1.091, 442@0 1.089, 181@0 1.087, 444@0 1.083, 174@0 1.077, 161@0 1.073, 165@0 1.065, 167@0 1.055, 162@0 1.053, 188@0 1.052, 448@0 1.045, 452@0 1.028, 476@0 1.026, 272@0 1.025, 478@0 1.025, 312@0 1.019, 295@0 1.018, 1167@0 1.013, 515@0 1.009, 508@0 1.007, 246@0 1.005, 303@0 1.005, 210@0 1.001 |
| o | 88 / 88 | 0.524 .. 0.991 | - |
| o (encoder) | 18 / 19 | 0.458 .. 1.012 | 15597 1.012 |
| proj1 (encoder) | 19 / 19 | 0.721 .. 0.972 | - |
| proj2 (encoder) | 18 / 19 | 0.350 .. 1.014 | 15597 1.014 |
| qkv | 86 / 88 | 0.666 .. 1.249 | 1 1.249, 1872 1.001 |
| qkv (encoder) | 19 / 19 | 0.527 .. 0.991 | - |
| qkvattn (encoder) | 18 / 19 | 0.479 .. 1.010 | 3902 1.010 |
| rms | 0 / 1 | 1.884 .. 1.884 | 1 1.884 |
| scatter | 93 / 93 | 0.392 .. 0.926 | - |

## Results
Filled per run below (raw logs: the scratch queue outputs quoted in the diary qwen3-asr-f16-mac-gpu.md).

### Encoder + projector GEMMs (chained GPU time, 2026-12-09 13:52-14:15, 6 blocks)
| rows | qkv (3 Linears) | o (+res) | fc1 + gelu | fc2 (+res, clip) | proj1 + gelu | proj2 |
|---|---|---|---|---|---|---|
| 26 | 0.558 | 0.463 | 0.403 | 0.778 | 0.588 | 0.373 |
| 52 | 0.487 | 0.414 | 0.652 | 0.661 | 0.592 | 0.474 |
| 104 | 0.564 | 0.589 | 0.863 | 0.646 | 0.755 | 0.645 |
| 131 | 0.642 | 0.736 | 0.774 | 0.821 | 0.754 | 0.645 |
| 383 | 0.783 | 0.841 | 0.915 | 0.935 | 0.818 | 0.891 |
| 1455 (old rule) | 1.025 | 0.954 | 1.012 | 0.958 | 0.980 | 1.007 |
| 1455 | 0.992 | 0.946 | 0.975 | 0.938 | 0.971 | 0.957 |
| 3902 | 0.506 | 0.961 | 0.994 | 0.942 | 0.966 | 0.988 |
At 1455 rows (clip-2min, offline) qkv / fc1 / proj2 lost on the 32x32 tile (encoder:f16.steel_big_min_rows 8192, tuned
on whole-encoder time at 300 / 1200 s). Raced 2026-12-09 15:30-16:10 (4 blocks per row): 64x64x32 from 1024 rows (qkv
1455 1.001, fc1 0.985 / 0.993), 64x64x16 (qkv 1.010), small tile 64x64x16 (qkv 1.015, fc1 1.007), small tile 64x32x32
(qkv 0.989, fc1 0.983). Rule set: encoder:f16.steel_big_min_rows 1024 + encoder:f16.steel_mid_max_rows 8192 (64x32x32
for 1024..8191 rows with N >= 1024; >= 8192 rows unchanged): rows 1455 / 3902 above. Row 15597 to add (unchanged
kernels).

### Encoder window attention (chained GPU time)
Independent repeats (first pass) showed 26 rows 2.94 / 52 rows 1.79: MLX runs its 16 tiny independent SDPAs
concurrently, ours serialize; in the layer the attention depends on the qkv projection. Dependent pair qkv -> window
attention (`ab_gpu_time.py qkvattn`), attention = pair minus the chained qkv row:
| rows | pair ours / MLX us | ratio | attention alone ours / MLX us |
|---|---|---|---|
| 26 | 53.1 / 167.6 | 0.317 | ~8 / ~87 |
| 52 | 69.7 / 155.3 | 0.449 | ~11 / ~35 |
| 104 | 131.9 / 225.4 | 0.585 | ~21 / ~29 |
| 131 | 161.6 / 245.7 | 0.658 | ~24 / ~32 |
Rows 383 / 1455 / 3902 (repeats, MLX dense mask / segmented): 0.371 / 0.095 / 0.332.

### Encoder LayerNorm (chained, dependent)
The model runs each LayerNorm inside the op that consumes it (layernorm_gemm_bias[_gelu]_opt: the LayerNorm dispatch +
the GEMM, as the LM's rmsnorm_gemm_nk_opt), so the scored row is LayerNorm + GEMM vs mx.fast.layer_norm + mlx-qwen3-asr's
Linears (ab_gpu_time.py LN=1, chained, 6 blocks, 2026-12-09 16:20-16:40):
| rows | 26 | 52 | 104 | 131 | 383 | 1455 | 3902 |
|---|---|---|---|---|---|---|---|
| ln1 + qkv | 0.508 | 0.429 | 0.510 | 0.602 | 0.674 | 0.990 | 0.533 |
| ln2 + fc1 + gelu | 0.422 | 0.635 | 0.856 | 0.746 | 0.882 | 0.944 | 0.959 |
| ln_post + proj1 + gelu | 0.593 | 0.613 | 0.714 | 0.657 | 0.807 | 0.917 | 0.917 |

The LayerNorm kernel alone still loses at <= 383 rows (one-pass kernel f16.layernorm_1pass: 26: 1.615, 104: 1.492,
383: 1.085, 1455: 0.566; two-pass: 1.906 / 1.660 / 1.328 / 0.417). Measured:
- latency, not bytes (prof-lokinfer run 26 GB/s = 7 % of SOL at 104 rows; counters: occupancy 4.5 %, every limiter
  < 7 %); 64 / 128 / 256 threads per row: no gain;
- one-pass reduction (2 barriers instead of 4, gamma / beta loaded up front): -10..-18 %, accuracy unchanged;
- about 2 us of the gap is per dependent dispatch: a chained trivial add costs us 5.6 vs MLX 3.6 us at 26 rows (3.0
  without our barrier). Raw Metal microbench (Low Power Mode off): every dependency form costs the same (classic
  concurrent + memoryBarrier, serial, MTL4 barrier: 5.9-7.8 us at 104 threadgroups); MLX's add loop runs the GPU at 488
  vs our 444 MHz. Open at the forward-pass level (S11);
- true fusion (lk_f16o_gemm_ln, f16.ln_gemm_fused = 1: statistics per threadgroup + the A tile normalized after its
  load) is slower than the two dispatches at every row (LN+qkv 0.649 / 0.837 / 1.058 / 1.643 at 26 / 104 / 383 / 1455
  rows): each column tile re-reads its rows for the statistics. Kept opt-in.

### LM prefill GEMMs (chained GPU time, 2026-12-09 14:56-, 6 blocks)
| rows | qkv (rms + GEMM) | o (+res) | gate\|up + SwiGLU | down (+res) |
|---|---|---|---|---|
| 44 | 0.660 | 0.528 | 0.838 | 0.844 |
| 50 | 0.663 | 0.551 | 0.840 | 0.847 |
| 70 | 0.667 | 0.750 | 0.733 | 0.760 |
| 90 | 0.664 | 0.690 | 0.735 | 0.693 |
| 96 | 0.663 | 0.697 | 0.729 | 0.735 |
| 122 | 0.865 | 0.807 | 0.936 | 0.801 |
| 146 | 0.809 | 0.810 | 0.753 | 0.832 |
| 148 | 0.757 | 0.821 | 0.755 | 0.834 |
| 149 | 0.755 | 0.819 | 0.756 | 0.831 |
| 174 | 0.875 | 0.865 | 0.886 | 0.883 |
| 200 | 0.747 | 0.887 | 0.850 | rerun (16:57 run disturbed) |
| 225 | 0.852 | 0.913 | 0.968 | rerun (16:57 run disturbed) |
| 226 | 0.850 | 0.898 | 0.972 | rerun (16:57 run disturbed) |
| 247 | 0.845 | 0.902 | 0.967 | rerun (16:57 run disturbed) |
| 401 | 0.881 | 0.706 | 0.914 | rerun (16:57 run disturbed) |
| 1167 | 0.966 | 0.926 | 0.973 | rerun (16:57 run disturbed) |
| 1279 | 0.991 | 0.947 | 0.994 | rerun (16:57 run disturbed) |
| 1473 | 0.992 | 0.927 | 0.983 | rerun (16:57 run disturbed) |
| 1872 | 0.994 | 0.969 | **1.017** | rerun (16:57 run disturbed) |
| 2048 | 0.944 | 0.928 | **1.008** | rerun (16:57 run disturbed) |

### LM attention op as the model runs it (attention_qkv_opt: QK-norm + RoPE + KV write + attention; chained)
MLX = mlx-qwen3-asr's decoder attention with mx.fast.rope (rms_norm q / k, rope theta 1e6, preallocated-cache slice
writes, SDPA). Calls depend through the cache.
| shape (rows @ cached keys) | ratio | note |
|---|---|---|
| 104 @ 0 | **1.252** | Qwen 16 / 8 heads miss f16.attn_own (gated on GQA 4): fix pending |
| 1 @ 64 / 256 / 1024 (decode, CHAIN 32) | 0.672 / 0.586 / 0.790 | |
| 1 @ 2048 .. 19583 (decode) | rerun | self-check failed (trace/ours-cb 0.82 .. 0.28; MLX implausibly slow too): intermittent contention, rerun with the quiet-pairs column |

### Decode / small ops (chained GPU time)
| op | rows | ratio | note |
|---|---|---|---|
| final RMSNorm (rmsnorm_f16_gpu) | 1 | **2.363** | 12.7 vs 5.4 us: fold into the cert head (pending) |
| embedding, ids on the GPU (embedding_dev_f16_gpu) | 1 | 0.272 | independent repeats |
| scatter_audio (chained) | 103 @ 52 audio | 0.979 | smoke row; full sweep requeued |
| cert head + argmax (random hidden) | 1 | (1.861) | not scored: random row = the screen's fallback case; real rows queued |
