# Optimization diary: Llama 3.1 8B 4-bit (MLX affine 4-bit), Mac GPU

The Llama 3 4-bit port's Mac model (docs/impl-notes/llama3-q4-port-plan.md). Every experiment, wins and failures,
newest last.

Current state (2026-11-18, port in progress): the 8-bit port's Mac graph with the `*_q4_opt` ops (the q8 kernels
with BITS = 4: steel + the 4-bit B loader at 17-1024 rows, few-row MMA at 2-16, K-split GEMV, dequant_q4 + the f16
GEMM above 1024 rows, split SwiGLU). Model tests pass (tests/models/test_llama3_q4.py). Numbers to come. Kernel
details: kernel-q8-gemm-gemv.md (the 4-bit entries).

## 2026-11-18 · baselines + first run · recorded (baselines)
- MLX (mlx-lm on the mlx-community 4-bit checkpoint): prefill 16 / 128 / 512 / 2048 = 84.90 / 313.41 / 1143.02 /
  4484.50 ms, decode C=128 / 1024 / 4096 / 16384 = 24.88 / 22.93 / 22.09 / 22.65 ms. llama.cpp Q4_0 (llama-quantize
  of the f16 GGUF; check = the f16 reference's first 8 words: OK): 42.48 / 280.59 / 1084.38 / 4658.84, decode 16.68 /
  18.82 / 19.43 / 25.27 ms. Fastest: llama.cpp everywhere except prefill 2048 / decode C=16384 (MLX).
- lokinfer first run (the 8-bit defaults, GEMV 8x1): prefill 45.89 / 302.89 / 1014.01 / 4219.16, decode 20.90 /
  23.06 / 23.54 / 32.31 ms. Profile C=1024: the 4-bit GEMVs at 110-171 GB/s (8x1 keeps 8 B per lane in flight).

## 2026-11-18 · 4-bit GEMV shape (f16.q4_gemv) · kept 4x4
- Idea: MLX qmv_fast / llama.cpp mul_mv_q4_0 read 8 B per lane per row but 4 rows per simdgroup (32 B in flight);
  our 8x1 had 8 B. Method: prof-lokinfer run per shape (one process each), decode C=1024, per-kernel GB/s (the Mac
  was noisy: user processes, load 3-7; e2e medians swung 15-25 ms, kernel GB/s ranked consistently).
- Result (swiglu / gemm_add / qkv GB/s): 8x1 171 / 161 / 110; 4x2 205 / 187 / 147; 8x2 220 / 228 / 155; 2x4 270 /
  252 / 191; 4x4 286-296 / 297-307 / 217-226; 8x4 226 / 247 / 134; 4x8 126 / 275 / 199; 2x8 134 / 272 / 214 (8 rows:
  the SwiGLU variant's 16 accumulators spill).
- Decision: new setting f16.q4_gemv, default 4x4 (8-bit keeps 8x1); the 4-bit LM head on the 4x4 shape too
  (lk_q4_gemv_ks_4x4_f32: 231 -> 368 GB/s). Retry 8-row shapes only with a SwiGLU kernel that keeps fewer live
  accumulators.

## 2026-11-18 · Mac noise: bimodal decode · open (measure interleaved)
- With 4x4: decode runs land in a fast mode (C=128 / 1024 / 4096 / 16384 ~ 15.0 / 16.2 / 17.4 / 21.9 ms, tight
  p10-p90) or a slow mode (~21 / 21.4 / 23 / 31 ms, every kernel ~1.5x slower: GPU shared with other apps, load 2-7).
  A 20 s step histogram at C=4096: 17-31 ms, median 23.4. Prefill (4x4 + defaults) 39.72 / 230.61 / 925.25 / 3813.47
  ms: ahead of the fastest on all four.
- f16.attn_decode_full_gqa at C=16384 (one profile each, noisy): G = 4 25.35 (slow mode) vs G = 2 21.94 ms (fast
  mode): no evidence against the 8-bit decision; mac-gpu keeps G = 2.
- Decision: final Mac numbers from interleaved lokinfer / baseline rounds (medians), as the 8-bit port.

## 2026-11-18 · interleaved rounds after the C11-C14 kernel work · decode level with MLX
- 3 rounds each (separate processes, 30 s cool-down): prefill 16 / 128 / 512 / 2048 = 35.86 (half-dequant few-row) /
  231.86 / 859.46 / 3912.97 ms vs llama.cpp 40.24 / 240.70 / 1000.45 / 4549.79, MLX 76.15 / 253.51 / 932.92 / 4368.55,
  Core AI 48.40 / 284.19 / 907.85 / 4196.27 -> ahead on all four (recorded).
- Decode, token-io (dense head + GPU argmax: MLX's decode step), medians: 14.54 / 15.22 / 16.61 / 21.46 vs MLX 14.43 /
  15.33 / 16.33 / 21.36 (recorded); after the attention split rule + one-split direct output: rounds 13.55-14.62 /
  15.24-15.31 / 16.51-16.80 / 20.55-21.67 vs MLX 14.44-14.52 / 14.94-15.07 / 16.20-16.58 / 21.35-21.82. The profile's
  fast-mode e2e is lower (C=128 p10 13.29), but single bench runs swing +-1 ms (lokinfer and MLX both slow down
  together when other apps use the GPU: 19.5-22.7 ms MLX at C=128 at 16:15).
- Tried for the jitter: a full spin-wait instead of 2 ms spin + blocking event wait (no difference in the noisy
  state; reverted).

## 2026-11-18 · final decode rounds (all C14 settings) · recorded, ahead on all 8 Mac cases
- Token-io decode, 3 interleaved rounds (lokinfer / llama.cpp / MLX, 30 s cool-down): lokinfer 14.05 / 14.41 /
  16.55 / 21.40 ms vs MLX 14.47 / 16.06 / 17.42 / 21.90 (llama.cpp 14.82 / 21.52 / 24.54 / 33.29): +3.0 / +11.5 /
  +5.3 / +2.3 % (MLX had slow rounds in this set; the previous set, before the split rule / qkv fold, was +-2 %).
- powermetrics during 22 s decode loops (C=1024): lokinfer 801-955 MHz, 15.8-19.1 W; MLX 783-865 MHz, 12.6-13.3 W
  (no thermal pressure, AC): the GPU governor clocks this memory-bound loop low for both engines.

## 2026-11-19 09:30-10:20 · re-baseline vs MLX main; the GPU clock gap · open (CORRECTED 10:50: no clock gap, see next entry)
- MLX main (14dc9c6) in <baselines>/.venv-mlx-main: prefill slower than the 0.32.4 release on the M2 Max (44.87 /
  254.61 / 918.73 / 4502.99 ms); decode, 3 interleaved rounds: lokinfer 13.86 / 15.20 / 16.40 / 21.32, MLX main
  14.54 / 15.10 / 16.28 / 21.46 -> behind by ~0.7 % at C=1024 / 4096 (Mac 6 / 8).
- prof-lokinfer --power + powermetrics during MLX's bench: MLX decodes with the GPU at ~1396 MHz (top state), we
  at ~840-980 MHz with the same synchronous loop: our kernels match MLX's step time on ~30 % less clock (and power:
  14-21 W), and our rounds swing with the clock (14.19-15.24 ms at C=1024; MLX 15.08-15.19).
- Not the cause (in-model A/B with --power): GEMV shapes 4x2v32 / 4x4 / 2x4 (841-963 MHz, same time), attention key
  splits 256 / 128 / 512 at C=4096 (no gain), CPU spin-wait off (gpu.wait_spin_ms=0: 866 vs 869 MHz), early commit
  (16 / 48: the clock drops to 772 / 692). MLX sets no priority / performance hints (source). Working hypothesis: the
  governor follows ALU activity, MLX's kernels carry more per byte.
- Kernel levers from the C=4096 profile: decode attention 202 GB/s (54 % of SOL, +1.2 ms over 32 layers), the qkv
  GEMV with the folded rmsnorm 238 GB/s (+0.7 ms) vs 312-318 for the other GEMVs.
- Paused: the Mac is in active desktop use (load 3.2; one run at 519 MHz); timings need an idle machine.

## 2026-11-19 10:30-10:50 · op-level comparison with MLX main; the "clock gap" was a measurement artifact · info
- Correction: lokinfer's decode does NOT run at a lower GPU clock than MLX. The ~840-980 MHz readings came from
  `prof-lokinfer overhead` (its command-buffer-time recording mode); in the token-io benchmark itself our GPU
  runs at 1398 MHz like MLX's (powermetrics during bench_llama3.py: median 1398 MHz, two runs). Comparing an
  overhead-mode run with MLX's bench was not like for like. The four "not the cause" A/Bs above were measured in
  that mode too: their clock columns say nothing about the benchmark.
- Op microbenches at the 8B decode shapes (16 distinct weights / 8 distinct caches per call, p10, both at 1398 MHz):
  gate+up 0.203 ms (MLX: 2 x 0.119 + a SiLU op), down 0.108 (MLX 0.112), o 0.038 (0.039), qkv with the rmsnorm
  0.059 (MLX q+k+v separately 0.075 + its rmsnorm), attention C=4096 0.078 with 768-key splits (MLX 0.085). Every
  kernel is as fast or faster than MLX main's.
- Bench runs at the same clock (C=1024): lokinfer 14.79 / 15.23, MLX main 15.80 / 15.79 ms. Our run-to-run spread
  (14.2-15.2) is not the clock; with the Mac in desktop use, more interleaved rounds decide (5 rounds running).
- 5 interleaved rounds (10:30-10:55, Mac in desktop use): decode C=1024 lokinfer 14.54 / 20.07 / 16.88 / 15.06 / 14.43
  (median 15.06) vs MLX main 16.67 / 16.47 / 15.18 / 15.63 / 15.58 (15.63); C=4096 16.53 / 21.20 / 17.04 / 15.82 / 15.86
  (16.53) vs 16.81 / 16.88 / 16.43 / 16.48 / 16.93 (16.81). Recorded: Mac 8 / 8 vs MLX main. Open: our rounds swing
  more under desktop load (14.4-20.1 vs 15.2-16.7 ms).


## 2026-12-07 · forward pass vs MLX + llama.cpp after the MLX removal · 8 / 8 #1
- Why: first re-race of the 4-bit model since the vendored kernels were removed and llama.cpp's harness was fixed.
- Single run per engine (bench_llama3*.py --record, LOKINFER_BENCH_COOL_S=8, mac_wait_cool before each engine, AC):
  prefill ahead; decode read 0.6-1.1 % BEHIND MLX on 3 cells. That single run timed lokinfer's generic step, not the
  token-in / token-out step that matches MLX's decode loop, and the gap sat inside the documented +-1 % spread, so it
  was re-measured with the protocol of the earlier 4-bit records: 3 rounds alternating lokinfer (--token-io) / MLX in
  separate processes, order flipped in round 2, cooled before each engine; medians recorded.

| Case | lokinfer ms | MLX ms | llama.cpp ms | Speedup vs best |
|---|---|---|---|---|
| prefill 16 | 35.7 | 45.0 | 40.3 | x1.13 |
| prefill 128 | 228.6 | 254.1 | 248.4 | x1.09 |
| prefill 512 | 848.9 | 971.5 | 885.3 | x1.04 |
| prefill 2048 | 3588.6 | 4435.9 | 4221.6 | x1.18 |
| decode C=128 | 13.71 | 14.30 | 14.72 | x1.04 |
| decode C=1024 | 14.53 | 14.98 | 15.18 | x1.03 |
| decode C=4096 | 15.99 | 16.27 | 24.67 | x1.02 |
| decode C=16384 | 21.19 | 21.34 | 35.37 | x1.01 |

- Rounds (lokinfer / MLX): C=128 13.82 13.69 13.71 / 14.27 14.34 14.30; C=1024 14.64 14.06 14.53 / 14.98 15.04 14.98;
  C=4096 15.99 15.96 16.32 / 16.27 16.23 16.37; C=16384 21.18 21.19 21.32 / 21.40 21.34 21.32. lokinfer won every
  round at C <= 1024; C=4096 / 16384 each had one round inside MLX's range.
- Tips: (1) never call a 1 % decode loss from one run, and never call it noise either: re-measure with alternating
  rounds and record the medians. (2) Compare like for like: MLX's decode loop is token in -> token out; time
  lokinfer's matching step (--token-io), not the generic prefill-capable graph. (3) Decode at ~14 ms reads ~4.6 GB
  per token = ~330 GB/s, near the measured 361 GB/s: the remaining lever is long-context attention (C=16384 x1.01).
- Open item answered (the +24 % GPU power of the 4-bit decode, kernel-q8-gemm-gemv.md 2026-12-04): most likely the
  nibble unpack + scale / bias arithmetic done per byte at the same ~bandwidth-bound rate as 8-bit (published Metal
  4-bit GEMVs fuse the unpack into the dot product the same way; the unpack / sign-conversion cost is documented for
  Arm CPUs, arXiv 2501.00032). Not a timing loss; a counter-based check would confirm it.
