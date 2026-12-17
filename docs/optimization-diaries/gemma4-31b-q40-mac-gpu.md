# Gemma 4 31B QAT Q4_0 (UD-Q4_K_XL GGUF), Mac GPU: forward pass

Current state (2026-12-15 00:35): opt graph correct (tests/models/test_gemma4.py opt 5 / 5); decode C=128 54.0 ms
(pilot; llama.cpp 77.0, MLX 91.2); prefill 128 ~925-1050 ms (llama.cpp 1040), 512 ~3940 (llama.cpp 4513), 2048
17-21 s (llama.cpp 19.6 s). Floors: decode ~45 ms (17.3 GB at ~380 GB/s); prefill 2048 ~11 s (120 TFLOP at the
M2 Max's ~10.7 TFLOPS f16). Plan: docs/impl-notes/gemma4-31b-port-plan.md.

## 2026-12-14 · decode attention: per-key 64-bit ring modulo · kept
- Idea (smoke race: sliding decode 1.57x slower than MLX): `cache_row = (lo + j) % cap` in `long` per key, and the
  `ring ? .. : ..` select evaluated it on the linear (global) caches too.
- Change: base slot once per thread + one conditional subtract. Screen: sliding 1@1100 50 -> 32 us.
- Race (ab_gpu_time g4as / g4ag, distinct caches): sliding 1@1100 0.848, global 1@3000 0.702 vs MLX.

## 2026-12-14 · decode attention split count / GS variants · default kept (128 keys per split)
- Idea (research: MLX 2-pass uses 64 / 128 key blocks on M2 Max vs our 8 / 24 splits): more splits.
- Screen (16-call chains, GPU time): more splits were slower at 1024 keys (16 keys/split 93 us vs 128 keys 50 us);
  GS 2 (2 heads per simdgroup, one K / V register load) ties at 1024 keys (49.9 vs 50.5 us), GS 4 at D512 4x slower
  (register spill). Settings g4.dec_split_keys / g4.dec_var stay for the per-shape L1 pass.

## 2026-12-14 · next-block RMSNorm in the post-norm kernel · kept
- Idea (L1 decode: qg 1 = 1.046 vs MLX): the rms-folded decode GEMV (lk_q4_rmsi_gemv, BITS 40) re-reads x and gamma
  in every 4-row threadgroup, as many bytes as its weights.
- Change: postnorm_add_rms_g4 writes h and y = rmsnorm_g4(h, g_next) (bit-exact); gemm_q40_opt /
  gemm_geglu_q40_opt (pre-normed) for every projection; the last layer's y = the final norm (model.next_norm).
- Result: decode C=128 79.9 -> 74.2 ms, prefill 128 982.8 -> 925.4 ms (pilots); model test 5 / 5 (logits rms
  2.24x / 3.13x torch f16's vs 1.53x / 2.86x: the norm now rounds to half as the reference instead of staying exact
  inside the GEMV).

## 2026-12-15 · gpu.early_commit 0 · kept (models/gemma4/runtime_options.json)
- Profile (decode C=128, profile level 1): 484 kernels, kernel sum 54.8 ms, GPU span 57.8 ms, call 74 ms.
- A B A B (separate processes): default 70.31 / 67.03 ms, early_commit 0 54.09 / 53.99 ms. Prefill 128 / 512: no
  consistent difference (thermal drift larger than the effect). Llama 3 8B made the same call on 2026-11-15.

## 2026-12-15 · row kernels VEC path, qkv_norm_rope grid, single-split direct decode output · built, not yet measured
- postnorm_add(_rms) / rmsnorm: 120 x 30 us per decode token (one 256-thread threadgroup, 21 dependent strided
  steps per pass over 5376 columns) -> up to 1024 threads, two half4 chunks per thread in registers (MLX rms_norm's
  single-pass form keeps N_READS = 4 per thread up to 4096 columns).
- qkv_norm_rope_kv: grid (rows, slot groups of 8) instead of one threadgroup running 40-64 slots 8 deep.
- attention_g4_dec: one split -> the decode kernel writes the normalized output (no combine dispatch).
- Result (profile decode C=128): postnorm_add_rms 3.6 -> 2.0 ms, qkv_norm 1.4 -> 0.8 ms per token. Tests 676 passed
  (the non-fused rms dispatch of runRmsGemmQ8 needed the same VEC path for bit 40: the test reference is rmsnorm_g4's
  output, so a different summation order fails 84 cells).

## 2026-12-15 · sliding prefill flash attention BK 16 instead of 32 · kept (g4.pf_bk256 = 16)
- Idea: at hd 256 a 32-key block holds 2 x 32 x 256 halves of K / V in threadgroup memory -> 1 threadgroup per core;
  BK 16 halves it (2 per core).
- Race (g4as vs MLX): 512@0 0.95 -> 0.847, 1024@0 0.92 -> 0.812, 1024@1024 0.90 -> 0.787; 16@0 0.249, 128@0 0.965.

## 2026-12-15 · device-direct flash prefill (K / V via simdgroup_load from the cache) · rejected (g4.pf_dev off)
- Idea (llama.cpp FA reads K / V from device memory, 8 query rows per threadgroup): skip the threadgroup stage.
- Result: ~3x slower at every prefill shape (each simdgroup re-reads the whole block; no reuse across query rows).
  Masked edge blocks needed per-lane V loads with rows outside [lo, lastPos] zeroed (the test fills unused ring rows
  with NaN; 0 * NaN = NaN).

## 2026-12-15 · global (hd 512, G 8) prefill as blocked GEMMs · kept for rows >= 512 (g4.pf_blocked512)
- Research: MLX runs D512 prefill (and D256 below 2048 rows) unfused on M1-M4: GEMM with G folded into M, mask,
  softmax, GEMM (steel 64x64x16 2x2 tiles). Flash at hd 512 keeps a 512-wide O accumulator per row -> few rows per
  threadgroup -> 1.07-1.96x MLX.
- Change: lk_g4_gqk (S = Q K^T tile, G folded into M, causal mask + scale + per-tile row max, stores E = exp(S - tmax)
  as float and (tmax, tsum) per tile) -> lk_g4_gpv (merges the row stats, P = E * corr staged as float, V half, float
  MMA) per kv head chunk, two scratch slots so qk(c + 1) overlaps pv(c).
- Precision: half S or half P fails the kernel tests (1.5-4x the bound: the bound assumes float internals + one final
  f16 rounding); float E + float P passes.
- Race (g4ag vs MLX): 16@0 2.26 (flash stays: 0.346), 128@0 1.36 (flash 1.071), 512@0 0.71, 1024@0 0.85,
  1024@1024 1.02-1.05 (flash 1.96). Tried and slower: 12 / 6 / 32 MB chunks (1.24 / 1.34 / 1.06), BN 128 (1.075),
  P built in registers (1.234), 3-4 slots (1.04-1.08).

## 2026-12-15 · decode attention minimum split count · kept (g4.dec_min_splits "1,8")
- Global decode at short contexts ran 1-2 splits over 4 kv heads (4-8 threadgroups on 30 cores). At least 8 splits
  for the global layers: g4ag 1@1024 0.613, 4096 0.753, 16384 0.643 (all wins).

## 2026-12-15 · Q4_0 GEMM at 128 rows (q 8192 x 5376 = 1.025 vs MLX) · 32x32x64 tile wins
- Research: MLX qmm_t uses BM = BN = BK = 32 2x2 simdgroups - the same structure as our 32 x 32 tile, hence parity.
- Tried and tied / lost: hd off 1.032, split-K 512 1.004, 32x32 (big_min 129) 0.997, 64x32 1.000, 128x64 1.034,
  128x32 1.117, register-prefetch K loop (lk_q40_kloop_pf, f16.q40_prefetch) 1.023, 64x64x64 1.153.
- 32x32x64 (half the K steps and barriers per output tile, 2x the loads in flight): 0.982.
- Rule (f16.q40_k64_tiles "200,384"): the 64x64 grid's threadgroup count picks it (Apple MPP guide / NVIDIA "wave
  quantization": tile choice by threadgroups vs cores). o 5376 x 8192 (168 tiles) and qkv 16384 (512) lost with it
  (0.989 -> 1.003, 0.958 -> 0.993), so only q (256) takes it. Guard race 02:12: q 128 0.982, oq 128 0.968, qkv 128 0.955.

## 2026-12-15 · global flash prefill bk 8 default · kept (g4.pf_bk512 = 8)
- An earlier bk 8 row had gone unread: 16@0 0.192, 128@0 0.958 vs bk 16 0.346 / 1.071 (12.3 KB threadgroup memory:
  2 threadgroups per core). Guard race: 16@0 0.194, 128@0 0.951.

## 2026-12-15 · blocked hd 512 path at 1024 rows @ 1024 (1.036 vs MLX) · score kernel prefetch kept, rest rejected
- Counters (prof-lokinfer counters 'attention_g4 global T=1024 pos=1024'): ALU limiter 82 %, F32 utilization 72 %,
  buffer read limiter 22 %, compute occupancy 22 %: compute bound. MLX runs the whole unmasked product (137 GFLOP) in
  ~14 ms; the causal blocked path does 103 GFLOP in ~14.5 ms: lower MMA issue efficiency, not bytes.
- P V reading E 2x instead of 8x (32 x 256 output tiles, lk_g4_gpv_w): 1.114 (the E re-reads hit the caches).
- Score kernel (lk_g4_gqk): next K slice loaded into registers before the MMA (pf16): 512@0 0.723, 1024@0 0.859,
  1024@1024 1.008 -> default. pf32 1.000 (noisier, 512 / 1024@0 worse), BK 32 1.057, 128-row tiles 1.089-1.101.
- P V: register prefetch 1.061, BK 32 1.084, prefetch + BK 32 1.082 (MLX itself moves 13.3-14.0 ms between runs).
- 02:3x Research pass (MLX v0.32.5 sdpa_full_self_attention_blocked for D512 on pre-M5: 256-query-row blocks, steel
  GEMMs 64x64x16 2x2 with half S / P; llama.cpp fa_common.metal 8 rows per threadgroup with float S / P / O; Philip
  Turner's metal-benchmarks: float and half simdgroup MMA have the same rate on M1 / M2).
- Measured instead of assumed: MLX's own half GEMMs at QK (8192 x 512 x 2048) / PV shapes, dependent chain: 9.7 TF/s;
  lokinfer's f16 GEMM path (lkm::Gemm 64x64x32 2x2): 9.46; lokinfer's f16_gemm_own core 8.46; my score kernel 8.4,
  P V 7.2. So the gap was the MMA loop, not bytes: float P staging (half-P speed probe 1.008 = same), the E reads
  (cache-resident probe -1 %), loader ALU (lean loader +7 %), V staging (device-direct V +20-40 %) all ruled out.
- P V 64 x 128 tiles, 256 threads (2 x 4 simdgroups of 32 x 32): P staged once per 128 columns: 1.044 -> 1.005-1.016;
  kept for >= 1536 keys only (512@0 0.751 vs 0.723) -> g4.pf_bq_bn_long t256 / g4.pf_bq_long_keys 1536.
  Rejected: 64 x 256 / 512 threads 1.212, 32 x 256 1.114, BK 32 1.017, prefetch 1.070, mixed float x half MMA +
  prefetch 1.070 (P V alone looked 14 % faster with QK ablated: the skipped QK left zeros in the scratch and Apple GPU
  clocks are data-dependent -> ablate only after the scratch holds real data).
- WIN: score GEMM per query head (lk_g4_gqk_hm): a 64-row tile = one head x 64 positions is a plain strided matrix, so
  the stock lkm::Gemm 64x64x32 2x2 loop runs it; row max / sum across the two simdgroups sharing a row through
  threadgroup memory; rows STORED in the folded order the P V kernel reads (a head-major P V twin was 13 % slower).
  QK 6.23 -> 5.76 ms; race 512@0 0.705, 1024@0 0.833, 1024@1024 0.978 (0.941..1.014).

## 2026-12-15 03:10 · L2 research (forward pass), before the first L2 record

Sources read (llama.cpp b13039 local checkout, MLX main): llama.cpp `src/models/gemma4.cpp`, `ggml-metal-fusion.cpp`
(fusion table), `ggml-metal-ops.cpp` (FA vec dispatch, one query head per threadgroup, `nwg` 32), PR #30728 (draft GQA
vec decode), #32947 (chunked commits: flat on a 27B dense model), #19555 (concurrency +0-4 %); MLX
`scaled_dot_product_attention.cpp` (sdpa_vector_2pass: one threadgroup per KV head, 128 / 256-key blocks on Max chips),
`quantized.cpp` (qmv_fast needs K % 512 == 0: K = 5376 projections fall to generic qmv), mlx#4521 (+0.4-2 % from
command-buffer limits on Gemma 4 31B), mlx-lm `gemma4_text.py` (only GeGLU + softcap compiled).
Takeaways for L2: launch / command-buffer tricks are worth 0-3 % on a 17 GB dense model; the forward pass is won by
the kernels (already L1 winners) plus fusing the small per-layer ops llama.cpp leaves separate (q/k norm + RoPE +
cache write, post-FFN norm + residual + out_scale). llama-bench defaults to `n_ubatch` 512 (our prefill chunk is 1024).
Idea parked for later (own, unverified): global layers store only V (k_eq_v: K = rope(V * k_norm_w)), halving the
long-context KV reads.

## 2026-12-15 03:16 · L1 scorecard: full re-race after the cleanup (03:01-03:16), 72 / 72 win

ours / MLX, GPU time, dependent chains (bench/external/ab_gpu_time.py, MODEL=gemma4, defaults). Lower = faster.
2048-row projection rows were also run (all win, 0.48-0.85) but prefill runs in 1024-row chunks.

| op | 1 | 16 | 128 | 512 | 1024 |
|---|---|---|---|---|---|
| q | 0.680 | 0.906 | 0.983 | 0.875 | 0.900 |
| qkv | 0.822 | 0.841 | 0.955 | 0.777 | 0.611 |
| qg | 0.806 | 0.866 | 0.962 | 0.894 | 0.895 |
| qkg | 0.465 | 0.533 | 0.569 | 0.524 | 0.500 |
| oq | 0.970 | 0.892 | 0.965 | 0.887 | 0.914 |
| og | 0.841 | 0.864 | 0.951 | 0.913 | 0.913 |
| gateup | 0.924 | 0.817 | 0.943 | 0.913 | 0.913 |
| mlp | 0.838 | 0.831 | 0.936 | 0.926 | 0.905 |
| head | 0.511 | 0.646 | 0.633 | 0.641 | 0.729 |

| attention | 1@128 | 1@1024 | 1@4096 | 1@16384 | 16@0 | 128@0 | 512@0 | 1024@0 | 1024@1024 |
|---|---|---|---|---|---|---|---|---|---|
| g4as | 0.741 | 0.718 | 0.856 | 0.803 | 0.250 | 0.928 | 0.855 | 0.809 | 0.803 |
| g4ag | 0.927 | 0.700 | 0.776 | 0.692 | 0.194 | 0.949 | 0.708 | 0.829 | 0.966 |

## 2026-12-15 03:36-03:45 · decode run-to-run variance = the GPU clock after a long prefill

- Symptom: decode C=4096, two cool runs (scripts/mac_wait_cool.py before each): 64.8 vs 78.2 ms.
- Per-call profile (20 back-to-back calls after the 4096-token prefill): wall 70 -> 95 ms within ~1 s, kernel sum
  58 -> 72 ms (the Q4_0 GEMVs), host gaps flat at ~3 ms per call: the GPU got slower, not the runtime.
- powermetrics (gpu_power, 250 ms): prefill at 1398 -> ~1250 MHz, then decode at 885-1040 MHz. A pure DRAM read
  (`prof-lokinfer peaks`, ~6 s) holds 1398 MHz / 364 GB/s, so the drop is not DVFS reacting to memory-bound code: it
  is the power / thermal state left by the long prefill (the same for every engine).
- Consequence: decode records start cool and are alternated (A B A B); a decode row taken right after the prefill
  2048 card ran hot (C=128 63.1 vs 51.7 ms cool). Sources: github.com/maderix/apple-gpu-dvfs (firmware picks the
  P-state from the power budget; M2 Max 30-core GFLOPS vs power cap), BaseRT arXiv 2607.00501 (no DVFS discussion).
- 03:51 per-call profiles after a cool-down: decode C=1024 wall 62.3 -> 75 ms over 20 calls (attention 4.3 ms of
  66 ms kernels), C=2048 67.6 -> 91 ms (attention 5.3 ms). The recorded C=1024 77.2 ms is the drift, not a C=1024
  defect. The Q4_0 GEMVs (gemm_q40_opt + geglu, 56-62 ms) grow with the falling clock: at the sustained clock they
  are issue-bound, not DRAM-bound, so fewer instructions per weight byte would speed up sustained decode.

## 2026-12-15 03:52-03:55 · rejected: dequant + f16 GEMM at 1024 rows (f16.q8_direct_max_rows 512)

Idea: MLX issue #3251 (M2 Ultra: dequantize to f16 + plain GEMM beats the fused quantized GEMM on prefill). Race
(ab_gpu_time, 1024 rows, ours / MLX): q 0.896, gateup 0.916, mlp 0.888, oq 0.909 vs the direct Q4_0 GEMM 0.900 /
0.913 / 0.905 / 0.914: within the noise -> kept direct. q 1024 runs 9.1 TF/s (90 GFLOP in 9.88 ms) against the f16
GEMM ceiling 9.5-9.7 TF/s: the prefill GEMMs are near the roof on this chip.

## 2026-12-15 03:56-04:08 · decode GEMV exponent nibble decode (f16.q40_gemv "4x4h")

- Why: at the sustained decode clock the Q4_0 GEMVs are issue-bound (gate|up counters: ALU util 57 %, buffer read
  limiter 86 %, occupancy 20 %); `prof-lokinfer lines`: the nibble decode (`ushort & mask` -> float -> dot) is 68 % of
  the kernel, ~3.3 instructions per weight.
- Research: llama.cpp mul_mv q4_0 (`block_q_n_dot_y`) and MLX qmv `qdot` both use the mask + int->float convert
  decode (philipturner/metal-benchmarks: conversions run on the quarter-rate integer/complex pipe, 4 cycles; bitwise
  ops share the FMA pipe at ~1 cycle; FFMA16 = FFMA32 rate on M1/M2). The exponent trick ((w & 0x000F000F) |
  0x64006400 = two exact halves 1024 + q per AND + OR, no convert) is in llama.cpp's few-row MMA kernel (PR #29869,
  2-16 rows only) and in mlx-serve / TensorFold 2-4-bit kernels; applegpu docs: a 32-bit fmadd reads 16-bit sources
  for free. No M = 1 Q4_0 kernel we found uses it.
- Ours: lk_q40_hx_dot8 (own code), x pre-scaled by (1, 1/16, 1, 1/16), the 1024 offsets removed once per step
  (1024 * sum of the scaled x). Native code: decode 3.3 -> 2.1 instructions per weight; lk_q40_gemv_ks_4x4 362 -> 320,
  _geglu 647 -> 553. Kernel tests 601 passed forced (4x4h, 8x1h / 4x2h).
- L1 race 04:04-04:09 (ab_gpu_time, decode, ours / MLX, default 4x4 then 4x4h back to back per cell): gateup 0.826 ->
  0.809, mlp 0.838 -> 0.819, q 0.681 -> 0.670, qkv 0.634 -> 0.628, qg 0.805 -> 0.798, qkg 0.465 -> 0.458, oq 0.755 ->
  0.745, og 0.836 -> 0.829: 8 / 8 faster (1-2.5 % in a chain at full clock) -> default 4x4h for Q4_0 (plain + GeGLU;
  the rms-folded GEMV keeps the mask decode, unused by the next-norm graph). Kernel tests 676 passed, model opt 5 / 5.
- L2 A B A B 04:13-04:20 (bench_gemma4.py, separate processes, mac_wait_cool before each block; old = --opts
  f16.q40_gemv / _geglu 4x4): decode C=128 new 50.0 / 49.9 vs old 50.7 / 51.0 ms (-1.7 %); C=1024 new 70.1 / 70.7 vs
  old 75.3 / 75.9 ms (-7 %). The gain grows with the sustained-clock share of the call, as the counters said.

## 2026-12-15 04:34-04:41 · rejected: 128x64 Q4_0 tile (f16.q8_tile_big) for the prefill GEMMs

Prefill 128 profile: 98 % Q4_0 GEMMs (gemm 536 ms + GeGLU 460 ms of 1.02 s, ~7.9 TF/s). Idea: one 128-row tile
dequantizes each weight tile once at M = 128. L1 race (ours / MLX, vs the 03:01 table): qkv 128 1.051 (0.955), oq 128
1.011 (0.965), og 128 1.037 (0.951), q 512 0.952 (0.875), gateup 512 0.941 (0.913); apparent gains only on gateup /
mlp / og at 1024 (0.89 / 0.87 / 0.88 vs 0.91 / 0.91 / 0.91). Same-session A B A B on gateup: 128 rows 7315 / 7452 us
default vs 7368 us 128x64, 1024 rows 61158 / 62655 vs 61943 us: no effect -> the cross-session "gains" were noise;
default 64x64 kept. Lesson: confirm a cross-session ratio change with a same-process / back-to-back A B A B.
- 04:50 rejected: the exponent decode in the tied LM head GEMV (f32 logits). test_lm_head_last_q40 1x1000x64: 72
  elements out of the f32 bound (worst err/tol 1.72): the 1024 * sum(x) cancellation costs ~6 bits, invisible in f16
  outputs, visible in f32 logits. Expected gain ~0.1 ms of 2.8 ms -> the head keeps the mask decode.
- Counters, prefill GeGLU GEMM M = 128 (lk_q40_gemm_64x64x32_2x2_f32 + geglu rows): ALU utilization 88 %, F32 82 %:
  ALU-bound on MMA + dequant (the loader already uses the exact half exponent dequant).

## 2026-12-15 05:15-05:17 · rejected: split-K for the 128-row Q4_0 GEMMs (wave fill of o / down)
- Idea: at M = 128 the o / down GEMMs (N 5376) run 168 64x64 tiles on 30 cores (~7.4 TF/s, the weakest prefill ops).
  Research: MLX qmm_splitk targets ~512 tiles (split_k = 512 / tiles, MLX issue #3584 reports it regressing at M = 96
  / 128 on newer chips); llama.cpp #27441 (skinny tiles + split-K, open).
- ARMS screen (one recording, ours us): og 128 default 5512 / f16.q8_splitk 336 5729 / 672 5782; mlp 128 10533 /
  11034 / 11546; q 128 1465 / 1498 / 1496. Split-K is slower everywhere (float partials + reduce, and the split-K
  kernel keeps the float dequant loader) -> default off kept; no new option.

## 2026-12-15 05:17-05:31 · split GeGLU: half dequant + aligned float-output Q4_0 GEMM (f16.q40_f32_hd) · kept (default)
- Measurement (bench_f16_fused_gpu.py, new cases, same process): Q4_0 vs f16 GEMM of the same shape [5376 x 43008]:
  128 rows 7.42 vs 6.96 ms, 1024 rows 54.06 vs 49.96 ms (own f16 core = the default f16 path): the Q4_0 loader costs
  7-8 % (the research agent's "~5 % of the ALU" estimate). The GeGLU GEMM at 1024 rows: 58.4 vs 54.0 ms plain.
- Cause: the split GeGLU (f16.q8_swiglu_split, the default up to 1024 rows: one float-output GEMM over [gate ; up] in
  192-row chunks + lk_f16o_geglu_rows) dispatched lk_q40_gemm_*_f32, which had the float convert dequant (quarter-rate
  int -> float conversions, metal-benchmarks) and the edge-checked kernel, while the plain GEMMs use the exact half
  dequant + the aligned function-constant variant. Split vs fused (q8_swiglu_split 0) re-checked: split still faster
  (128 rows 6943 vs 7489 us). Research: llama.cpp CUDA runs gate + up as one MMQ launch with the GLU in the write-back.
- Change: lk_q40_gemm_{32x32,64x64}x32_2x2_f32_hd + their aligned variants for the split (f16.q40_f32_hd, default 1).
  Tests: test_q40_gpu.py 601 passed; Gemma 4 model opt 5 / 5.
- L1 A B A B (ARMS, one recording; ratio vs MLX new / old): gateup 128 0.908, 0.908 / 0.934, 0.933; gateup 1024 0.916,
  0.865 / 0.928, 0.894 (ours 61.1, 60.8 vs 63.0, 62.6 ms); mlp 128 0.911, 0.921 / 0.936, 0.934; mlp 1024 0.904, 0.897
  / 0.915, 0.908. Guard: gateup 512 0.907 / 0.935, mlp 512 0.910 / 0.938, og 512 0.918 / 0.918, 16 rows (few-row
  kernels, untouched) within noise.
- L2 A B A B 05:32-05:43 (bench_gemma4.py, separate processes, mac_wait_cool before each block; old = --opts
  f16.q40_f32_hd 0): prefill 128 new 916.0 / 905.7 vs old 917.3 / 917.2 ms (-0.7 %); prefill 512 new 3825.2 / 3870.3
  vs old 3894.3 / 3939.8 ms (-1.8 %). Kept as the default.
- Next idea (parked, research 05:37): gate / up rows interleaved (even / odd output columns, arXiv 2607.02521; cuDNN
  interleave_gate_up) so the GLU runs in the GEMM's store with no float [M, 2N] round trip; needs the GEMV / few-row
  GeGLU kernels on the same layout.

## 2026-12-15 05:53-06:07 · fused GeGLU GEMM over a split gate | up B tile (lk_q40_gemm_gu_geglu, f16.q40_geglu_gu)
- Research: llama.cpp CUDA runs gate + up as one MMQ launch with the GLU in the write-back; fused GEMM + SwiGLU
  epilogues pair adjacent 32-column blocks (cuDNN GEMM + SwiGLU) or interleave even / odd columns (arXiv 2607.02521).
- Design (no weight layout change, decode GEMV untouched): a 64x64 tile whose B loader takes 32 gate rows and the
  matching 32 up rows (upper half offset by N - 32 rows). In lkm::BlockMMA with 2 x 2 simdgroups a lane's fragment j
  covers columns sn + 16 j, so fragments 0 / 1 (gate c) and 2 / 3 (up c + 32) are in the same lane: GLU in registers,
  a 64 x 32 half store. Same mainloop as the plain 64x64 GEMM; no float [M, 2N] buffer, no chunks, one dispatch.
- Tests: test_q40_gpu.py 682 passed (new variants: gu at 2 rows with / without few-row kernels, gu off); model opt 5 / 5.
- L1 A B A B (gateup, ratio vs MLX; the first run 05:55 was disturbed by paging: +3 GB swap, +3200 pageouts, times
  ~2x; re-run 06:02 with no pageouts): split / gu = 128 rows 0.895, 0.909 / 0.916, 0.904 (tie); 512 0.912, 0.906 /
  0.890, 0.892; 1024 0.913, 0.903 / 0.883, 0.887 (ours 75.8, 74.8 vs 73.3, 73.1 ms). -> f16.q40_geglu_gu = MIN rows,
  default 512 (128-row prefill keeps the split path).
- L2 A B A B 06:10-06:24 (bench_gemma4.py, mac_wait_cool before each block; old = --opts f16.q40_geglu_gu 0):
  prefill 512 new 3746.4 / 3741.0 vs old 3833.7 / 3834.5 ms (-2.4 %); prefill 2048 new 15943.6 / 15868.6 vs old
  16414.1 / 16288.7 ms (-2.6 %). Kept (default min rows 512).

## 2026-12-15 06:24-06:26 · rejected: 32x32x64 Q4_0 tile for the 168-tile grids (down / o at 128 rows)
- The k64 rule (f16.q40_k64_tiles "200,384") had excluded o (168 tiles, lost earlier) and so also down (same grid,
  K 21504, never measured alone). ARMS A B A B with "160,384" (ratio vs MLX): mlp 128 0.917, 0.874 / 0.920, 0.877
  (tie at best), og 128 0.950, 0.924 / 0.994, 0.993 (o loses again) -> default kept. Research: Apple MPP guide (tile
  size per shape, occupancy vs reuse); no M2 BK 32 vs 64 data online.

## 2026-12-15 06:32-06:34 · rejected: 32x32 tiles at 128 rows (f16.q8_big_min_rows 129) on og / mlp
- 4x the threadgroups for the 168-tile o / down grids. ARMS A B A B (ratio vs MLX): mlp 128 0.917, 0.879 / 1.003,
  0.979; og 128 0.953, 0.918 / 0.994, 0.978 -> the 64x64 tile stays. Three 128-row tile / split tries in a row without a
  win (split-K, 32x32x64, 32x32) -> back to online research before the next prefill-128 try.

## 2026-12-15 06:34-06:40 · decode C=1024 per-op profile; post-norm fusion into the GEMV not pursued
- g4prof2.py decode 1024 (10 profiled calls): 484 kernels / token, kernel sum 60-71 ms, gaps between dependent
  dispatches ~3 ms (~6 us each); last call: Q4_0 GEMVs 26.9 ms (180x) + GeGLU GEMVs 22.5 ms (60x), attention 4.6 ms,
  LM head 3.0 ms, postnorm_add_rms 2.3 ms (120x, ~19 us each), qkv_norm_rope 0.9 ms. Wall 62 -> 85 ms over 20 calls
  (the clock drift after the 1024-token prefill).
- Idea: run postnorm_add_rms in the producing GEMV's last-arriving threadgroup (remove 120 dispatches / token).
  Not pursued: the same last-arrival design for Qwen decode (kernel-w12-gemm-gemv.md 2026-11-11, I3.7: device fence +
  atomic cost what the dispatch saved; dependent-dispatch cost ~5-7 us, I4.35), and Apple's forum reports
  atomic_thread_fence alone not ordering device writes across threadgroups on M1 (coherent(device) needed).

## 2026-12-15 06:39-06:42 · rejected: 32 rows x 64 weight rows tile (llama.cpp mul_mm's shape) at 128 rows
- Research agent 06:35 (llama.cpp mul_mm 64 weight rows x 32 tokens = 336 threadgroups for N 5376; MFA: 48x48x32 on
  Apple7/8, ~9 threadgroups / core for 16-bit; our 168 threadgroups vs ~210 resident ~ the 78 % efficiency).
- ARMS A B A B (ratio vs MLX, default / 32x64): og 128 0.954, 0.942 / 1.040, 1.003; mlp 0.917, 0.879 / 0.927, 0.912;
  qkv 0.956, 0.939 / 1.012, 1.027; q (k64 tile, unaffected) tie. More threadgroups lost every time (split-K, 32x32,
  32x64, 32x32x64): at 128 rows the limit is not the wave tail but per-tile efficiency; the 64x64 tile stays.
  Option and instantiation removed (no dead option). Untried from the research: 48x48 tiles (MFA; needs a 96-thread
  or 12-weight-per-thread Q4_0 loader), simdgroup async copy of the raw Q4_0 blocks (MFA: helps Apple7/8).
- DVFS (research): M2 Max power states 444..1398 MHz (Asahi device tree), utilization controller boosts only above
  ~90 % busy, power filters ~0.3 s, die-temperature controller (release ~80 C). Check next time decode is slow:
  powermetrics "GPU SW requested state" vs actual frequency (requested low = utilization gaps; requested high, actual
  low = power / thermal limiter).
- 06:42 measured (powermetrics -i 250 during g4prof2.py decode 1024 = 1024-token prefill + 30 decode calls): while
  the job runs the requested state is P8 (1398 MHz) 100 % of every sample, the actual frequency 1398 during the
  prefill, then 1314-1358, 883, 653 MHz with P8 still requested -> a power / thermal LIMITER, not the utilization
  controller. Lever for decode after long prefills = less energy per token (the HX decode's -7 % at C=1024 fits);
  keep-warm submissions or fewer gaps would not help.

## 2026-12-15 06:43-06:51 · decode GEMV: the -8 zero point folded into the exponent decode's per-step offset · kept
- The DVFS measurement says decode after long prefills is limited by power / temperature -> fewer instructions per
  token. Per row the HX GEMV did (dots) - hoff, then fma(-8, xs, d); hoff now holds 1024 sum(h) + 8 xs (one op per
  row per step less; llama.cpp's q4_0 mul_mv folds sumy * -8 the same way). prof-lokinfer lines: lk_q40_gemv_ks_4x4h
  320 -> 317, _geglu 553 -> 546 instructions. L1 decode cells vs MLX (06:47, full clock, DRAM-bound): gateup 0.811,
  mlp 0.820, q 0.670, qkv 0.627, qg 0.799, qkg 0.456, oq 0.746, og 0.828 = the 04:09 values within noise (no
  regression; the saving only shows at the limited clock). Tests: q40 682, model opt 5 / 5.

## 2026-12-15 06:52-06:55 · prefill 2048 is power-limited too (powermetrics)
- Cool start (mac_wait_cool), powermetrics -i 250 during bench_gemma4.py prefill 2048 (15874.7 ms): P8 (1398 MHz)
  requested in every sample; actual 1398 for ~1.5 s, then 1220-1246 MHz for the rest, GPU power peaks 43-44 W ->
  the long prefill runs at ~89 % clock under the power limit: energy per FLOP sets prefill speed as well.
- Measured energy levers so far (Llama 8B diary 2026-12-01): half A / B fragments (lkm::HalfFrag / frag16): no change
  in time or power; half accumulation (acc16): -19..-21 % energy, -5 % time, but lossy (chunked KCH 2: error 4.8e-4 vs
  7e-5 f32) -> a fairness / accuracy decision that stays the user's (references accumulate in f32). Not enabled.

## 2026-12-15 07:00 · threadgroup swizzle for the Q4_0 GEMMs · not built (arithmetic rules it out)
- Idea (llama.cpp PR #27529, +5..22 % on M1 Max, not reproduced on M4 Max): order threadgroups so the row tiles
  sharing one weight tile run together. Arithmetic first: gate / up at 128 rows reads its 115 MB of Q4_0 weights
  twice in 7.4 ms = ~31 GB/s, under 10 % of the M2 Max's ~400 GB/s. At 1024 rows (16 row tiles) the worst case is
  1.8 GB in 54 ms = ~34 GB/s. DRAM is not the limit at any prefill shape, so there is nothing for a swizzle to save.
  This matches the f16 diaries (kernel-f16-gemv-gemm.md: swizzle 1 +5..9 % at 90-149 rows; Llama 8B steel swizzle
  rejected). The draft setting was removed before any build.

## 2026-12-15 07:05 · prefill 128 back to back heats the Mac: 924 -> ~1250 ms
- g4prof2.py prefill 128, 20 timed calls right after 5 warm-ups: 925, 924, 925, 924, 943, 968, 996, 1022, 1118,
  1038, 1040, 1177, 1255, 1257, 1199, 1378, 1223, 1213, 1206, 1195 ms. After ~10 s of continuous GEMMs, the same
  power limiter as in the prefill 2048 powermetrics run costs ~30 %. Recorded cards start cool (mac_wait_cool) and
  time a few calls, so they show the unthrottled ~906 ms. Energy per FLOP stays the lever for sustained use.

## 2026-12-15 07:03-07:10 · prefill 16 / 128 per-op profiles; host overhead checked · no lever outside the GEMMs
- Prefill 16 (g4prof2.py, hot): gemm 109 ms (180x) + GeGLU 91 ms (60x) of 207 ms (96 %); LM head 2.8, norms 3.6,
  attention 1.3, gaps 2.6 ms. Prefill 128: GEMMs 98 %. Unprofiled wall times showed occasional doubled calls
  (325 vs 157 ms). spike16.py (wall vs GPU span per call, 60 calls): span 141 ms cool -> 177 ms hot; wall over the span
  median ~2 ms, sometimes 10-12 ms, once 153 ms. A B A B with gpu.keep_alive_s 0 (process env, 40 calls per arm):
  over-span medians 2.1 / 2.5 / 2.1 / 2.1 ms, the rare 150+ ms stalls in both arms -> not the residency heartbeat;
  the median overhead (~2 ms of 141) is too small to chase. Research: Unreal forum residency stalls (30-120 s after
  allocations are released), Apple MPS tuning hints (up to 2.5 ms empty command-buffer round trip).

## 2026-12-15 07:10-07:24 · shift-free Q4 nibble decode (lk_q4_nib8) · kept in the few-row kernel only
- Research (agent, 07:04): 32-bit shifts run at quarter rate on Apple7/8 (philipturner/metal-benchmarks per-core-cycle
  table: 32 vs 128 for bitwise ops); llama.cpp's dequantize_q4_0 / mul_mv_mma.metal keep high nibbles in place.
- Ours: a nibble at bits 4-7 ORed with 64.0h's exponent (0x5400; ulp 1 / 16 in [64, 128)) is exactly 64 + q, so a
  word's 8 nibbles need one >> 8 instead of >> 4 / >> 8 / >> 12. Bit-identical. Tests q40 + q4 1798 passed.
- Race (ab_gpu_time, ratio vs MLX, alternating builds NEW / OLD / NEW / OLD, 07:15-07:22): few-row kernel (16
  rows): gateup 0.796, 0.796 / 0.817, 0.839; mlp 0.807, 0.807 / 0.830, 0.831 -> -2.6..-3 % (968 vs 994 us, 1489 vs
  1533 us). Tiled 64x64 loader: gateup 128 0.902, 0.886 / 0.884, 0.876 (maybe +1 %), mlp 128 0.892, 0.883 / 0.890,
  0.918, og 128 0.950, 0.951 / 0.954, 0.950, gateup 1024 0.841, 0.840 / 0.839, 0.876 (last OLD arm throttled):
  no gain there. Specialized: few-row kernel only (also the generic 4-bit few-row path; same bits); the loader keeps
  the 3-shift decode. Why the loader doesn't gain: its decode is a small share of a K step next to the MMAs, while
  in the few-row kernel the decode feeds the MMA directly per 8 values.
- L2 A B A B 07:36-07:45 (bench_gemma4.py prefill 16, mac_wait_cool + rebuild before each arm): new 132.77 / 132.69
  vs old 136.67 / 136.76 ms -> -2.9 %. Model opt tests 5 / 5 (--run-slow). Kept; the temporary build macro removed.

## 2026-12-15 07:46-07:58 · few-row kernel with simdgroup_half8x8 operands · rejected (identical time)
- Idea (llama.cpp mul_mv_mma.metal: simdgroup_half8x8 weights, float activations / accumulator): our few-row kernel
  converts every weight and activation half -> float to fill simdgroup_float8x8 operands. Builds LK_FR_MODE 0 (float
  A / B), 1 (half weights), 2 (half weights + activations), float accumulators, exact (tests 1798 passed in mode 2).
- Race 07:50-07:58 (ab_gpu_time, 16 rows, modes 0 / 1 / 2 / 0 / 1 / 2): gateup 968.5-968.8 us, mlp 1487.7-1489.2,
  og 799.7-800.1, q 220.8-221.1 in every mode -> the compiler already folds the conversions into the MMA operand
  reads (same code). Reverted; matches the Llama diary's HalfFrag result for the tiled GEMMs.
- 08:00 re-record (cool start, --record): prefill 16 132.72 ms vs llama.cpp 160.91 -> +21.2 % (was 136.7, +17.7 %).

## 2026-12-15 08:02-08:06 · prefill 128 tile / pipelining options: exhausted on this design; tooling note
- Prefill 128 = 98 % Q4_0 GEMMs at ~8.8 TF/s overall (7.9 TFLOP in 906 ms) against the f16 GEMM's ~9.5 TF/s on the
  same chip; the same-shape Q4_0 vs f16 gap (7-8 %) matches the dequant's share of a K step (~16 values per thread
  per step next to 64 8x8 MMAs per simdgroup).
- Raced and rejected at 128 rows so far: split-K, 32x32, 32x64, 64x32, 32x32x64 (except q), 128x64, 128x32 (q 1.117
  vs MLX), BK 64, register prefetch, swizzle (not bandwidth-bound), shift-free decode in the tiled loader; the f16
  diary's double-buffered K loop (2026-12-07) lost on this chip (register / occupancy cost). Left: half accumulation
  (lossy: user decision), a 48x48 tile (pads 128 rows to 144: 11 % wasted MMA).
- Tooling: `prof-lokinfer metal regs / lines` fail on every GEMM that declares function constants (f16 too; worked
  on 12-07): metal-tt now reports "cannot lower module with unresolved function constants". A pipelines script with
  "specialized_functions" + constant_values (metal-pipelines-script(5) in the Metal toolchain's man5) gets past
  that but then fails with "cannot find private metadata at offset ..." on the package metallib (no online hit).
  Parked. The runtime inspector (GpuContext pipeline report, `prof-lokinfer metal stats / info`) now specializes
  bool function constants to true instead of erroring; it reports the declared 128-thread cap, not the
  register-limited occupancy.

## 2026-12-15 08:06-08:10 · research: lossless energy-per-token levers under the limiter · none actionable
- Agent pass (Asahi drm/asahi hw/t602x.rs + hw/mod.rs power settings, Eclectic Light power-mode tests, AnandTech /
  Notebookcheck M1 / M2 Max power, Apple forum threads 768160 / 819927, arXiv 2502.05317, metal-benchmarks):
  the GPU firmware runs a GPU power cap, an average-power controller and a die-temperature ("fast die") controller
  (release ~80 C). Ours: prefill 2048 holds 1220-1246 MHz at ~43 W, while decode after a 1024-token prefill drops to
  653-883 MHz on a memory-bound load -> heat carried over from the prefill (temperature controller), not a fixed
  power cap.
- No evidence that CPU load lowers the GPU clock through a shared budget on Max chips (M4 Pro holds max GPU clock at
  50-52 W combined; M1 Max package 92 W); our GPU waits already block after a 2 ms spin. Low Power mode: lower
  throughput. High Power mode / fan curves: only a fan-curve change, no published gain, and a system setting the
  references would share -> out of scope. llama.cpp / MLX have no sustained-performance setting.
- Lossless levers left = fewer DRAM bytes / instructions per token, all already applied (weights read once per
  token, exponent decode, fused norms). Lossy ones (half accumulation, KV quantization) stay user decisions.
- 08:12 registers (prof-lokinfer metal regs on a scratch metallib with the function constants set true; recipe in
  docs/prof-lokinfer.md): lk_q40_gemm_64x64x32_2x2_hd / _f32_hd / lk_q40_gemm_gu_geglu 61 GPRs (832 threads),
  lk_q40_gemm_32x32x64_2x2_hd 48 (1024), lk_q4_gemm_fr_2x2_hd 66 (768); lk_f16o_gemm_64x64 65 (768). The Q4_0 GEMMs
  are not occupancy-limited relative to the f16 one: the same-shape gap is the dequant work, as the counters said.

## 2026-12-15 08:33-08:41 · few-row Q4_0 dequant as one float FMA (s (1024 + q) - 1032 s) · rejected (occupancy)
- Idea (research agent 07:04, item 1: fold the -1024 subtract and the scale into one FMA; llama.cpp scales after the
  MMA instead): in half the folded constant would round, in float it is exact (22-bit products), so w = s (q - 8)
  exactly, written straight into the float MMA operands (no half rounding). Native code 360 -> 330 instructions
  (2x2), 535 -> 499 (4x2), but registers 62 -> 76 GPRs (832 -> 640 threads) and 94 -> 128 + 7 spills (512 -> 384).
- Race 08:35-08:40 (16 rows, builds new / old / new / old): gateup 1348.7 vs 968.3 us, mlp 1886 vs 1488, og 968 vs
  800, q 306.7 vs 221.2 (4x2) -> 20-40 % SLOWER. The few-row kernel is occupancy-sensitive: float weight registers
  cost more than the saved instructions. Reverted. llama.cpp's scale-after-MMA layout (exact (q - 8) halves, one
  fma per block per accumulator) would need a different per-lane nibble layout (each 8x8 MMA here mixes the two
  32-value blocks of a 64-value step); not attempted.

## 2026-12-15 08:41-08:44 · 16-row guard race after the few-row decode + few-row vs tiled check
- Guard (ab_gpu_time, 16 rows, ours / MLX, vs the earlier l1 rows): qkv 0.820 (0.841-0.842), qg 0.845 (0.866), qkg
  0.507 (0.518-0.533), oq 0.868 (0.886-0.892), head 0.644 (0.646-0.717): all improved, no regression.
- ARMS default vs f16.q8_few_max_rows 8 (16 rows -> tiled 32x32 Q4_0 GEMM), A B A B: gateup 968 / 1120 vs 2089 /
  2397 us, og 800 / 942 vs 1859 / 2042, q 221 / 221 vs 521 / 521 -> the few-row kernel is 2.2-2.4x faster; kept.

## 2026-12-15 08:45-08:56 · few-row (NT, NSG) sweep at 16 rows · NT capped at 2 for Q4_0 (occupancy)
- Research: llama.cpp now picks its few-row MMA pipeline per shape (ggml-metal-ops.cpp get_pipeline_mul_mv_mma_auto);
  ours copied its older fixed rule (NT 4 halved while the reduction tile or the threadgroup count is too big).
- Sweep (temporary f16.q8_fr_cfg "NT,NSG", ARMS in one recording, ratio vs MLX; the clock drifted, so ratios only):
  gateup default (2,8) best (1,16 0.842, 4,4 1.259); og default (2,16) ties (4,4) / (4,8); mlp ties (2,8); q
  (4,8 = the 4x2 kernel) 0.884 / 0.898 vs (2,8) 0.822.
- Confirm A B A B: q (2,8) 0.819 / 0.826 vs 0.897 / 0.898 / 0.901 (-8 %); (2,8) on qkv 0.827 / 0.827 vs 0.830 /
  0.842, qg 0.854 / 0.850 vs 0.855 / 0.864, qkg 0.479 / 0.483 vs 0.513 / 0.515, oq 0.833 / 0.834 vs 0.849 / 0.873,
  head 0.700 / 0.701 vs 0.716 / 0.697: ties or wins everywhere. Cause: registers (prof-lokinfer metal regs):
  lk_q40_gemm_fr_4x2_hd 94 GPRs (512 threads) vs 2x2 62 (832).
- Rule (specialized): Q4_0 half dequant caps NT at 2 when RT = 2 (frNtMax2); other formats keep NT 4. Override
  removed. Tests q40 682 passed; model opt 5 / 5.
- L2 prefill 16 A B A B (08:58-09:06, mac_wait_cool per arm): new 133.10 / 132.66 ms vs old 133.63 / 132.75 ms
  (-0.2 %, inside the noise; those three ops are a small slice of the 16-row pass). Kept as an L1 win with no L2
  regression; no re-record (page stays 132.72 ms). Temporary env switch removed; q40 tests 692 passed.

## 2026-12-15 08:57 · user decision: no half-precision accumulation, no quantization (parked, may revisit)
- The user ruled out both lossy levers: f32 accumulators stay in every GEMM / GEMV, the KV cache stays f16, no extra
  weight quantization. Remaining work = lossless only. Both kept on file as parked ideas (user: may revisit in some months; long-term parking,
  not a pending item): docs/models/gemma4.md "Parked lossy levers".

## 2026-12-15 09:06-09:09 · prefill 128 research pass (agent, sources read): no untried lossless lever fits 128 rows
- Sources: MLX quantized.cpp (qmm_splitk ~512-tile target, PR #3120 / #4641 f32 partials; tile choice 32x32 pre-M3,
  64x64 only at M > 256 with >= 160 tiles, PR #4709), metal-flash-attention GEMMKernelDescriptor.swift (48x48 on
  Apple7/8, 32x32 when <= 6 tiles per core; async copy helps Apple7/8), llama.cpp ggml-metal-ops.cpp (concurrent
  encoder, token-tiles-first grid order; mul_mm 64x32 / 128 threads; open PR #30047 targets few-row batches only),
  Stream-K (arXiv 2301.03598).
- Mapped against this diary: split-K / stream-K (wave fill: split-K lost, the limit is per-tile efficiency, not the
  tail), per-shape smaller tiles (32x32 / 32x64 / 64x32 / 32x32x64 lost), dequant once per 128 rows (128x64 / 128x32
  lost on registers), async copy (our f16 async-copy GEMM lost +12-31 %; the Q4 tile would add a threadgroup round
  trip before the dequant), grid order (weights stream at ~31 GB/s, DRAM not the limit), concurrent q / k / v and
  gate / up (already one fused GEMM each). 48x48 pads 128 rows to 144 (11 % wasted MMA).
- State: prefill 128 = 8.8 TF/s overall, ~93 % of the f16 GEMM's ~9.5 TF/s on this chip; the remaining gap is the
  Q4_0 dequant's ALU share of a K step (7-8 %). Lossless ways left to cut it need either half the dequant work per
  weight (both 64-row tiles share it: the 128-row tiles lost on occupancy) or f16 weights (2x memory: impossible at
  17 GB on 32 GB). Page lead stays +14.8 % (906.1 vs llama.cpp 1040.0 ms).

## 2026-12-15 09:09-09:10 · last two candidates closed by existing evidence (no race)
- 48x48 Q4_0 tile at 512 / 2048 rows: the f16 48x48x32 2x2 tile (MFA's Apple7/8 block, f16_fused.metal) already lost
  to our 64x64 on this chip (Llama 8B diary: down 2048 -5 %, o -6 %, gate|up / qkv tie; 1024 rows down -10 %), and a
  Q4_0 tile pays the dequant once per BM rows: 48 instead of 64 = +33 % dequant per MMA. Not built.
- Lower-instruction decode GEMV: lk_q40_hx_dot8 already decodes 8 nibbles with one shift (A / C at 1024 + v,
  B / D at 1024 + 16 v under x pre-scaled by 1/16); the rest of the per-weight cost is the half -> float converts of
  the f32 dot, which only half products / accumulation would remove (parked lossy lever).
- Known lossless candidate list is empty -> new online research pass (agent) before anything else.

## 2026-12-15 09:10-09:18 · fresh research pass (agent) + decode GEMV disassembly: converts already folded
- Sources: philipturner/metal-benchmarks (32-bit shift / bitfield extract 4 cycles, AND / OR / FFMA16 1),
  dougallj applegpu ISA notes (32-bit fadd / fmul / fmadd take 16-bit register operands; 8-bit loads zero-extend),
  llama.cpp kernels/mul_mv.metal (block_q_n_dot_y: -8 zero point once per block via sumy) and kernels/mul_mv_mma.metal
  (PRs #29869 / #30065: few-row MMA, `q | 0x6400` integer fragments, scale applied after the MMA), MLX quantized.h
  (qdot: offset via the activation sum). Ideas already in our code or raced: offset fold once per step (ours),
  8 simdgroups sharing one dequantized tile (= our 128x64 4x2, lost), LUT decode (worse than 1.5 slots / weight).
- `prof-lokinfer lines lk_q40_gemv_ks_4x4h` (317 instructions, 44 GPRs, 1024 threads): no convert instructions, the
  fmul32 / fmadd32 read the half registers directly (`fmul32 r34, r15h, 0.0625`). K loop per 8 weights: 1 bfeil
  (the >> 8), 4 and, 4 iadd (the | 0x6400 as an add), 8 f32 fma = the floor of in-register nibble decode.
- Left: let the load unit do the shift (bytes loaded into 16-bit lanes, then one AND / OR per two nibbles): saves the
  4-cycle bfeil per 8 weights, only visible when decode runs issue-bound at the dropped clock. Trying it next.

## 2026-12-15 09:18-09:22 · decode GEMV with byte-lane loads (4x4hb): built, tested, racing
- Scratch kernels (scratchpad bytelane/t.metal, `prof-lokinfer metal --metallib`): `ushort4(uchar4)` from a uint load
  compiles to an i16 load + byte shuffles (43 vs 36 instructions per word, worse); `packed_uchar4` compiles to ONE
  `device_load 0, i8, xyzw, r0l_r0h_r1l_r1h` (bytes zero-extended into the four 16-bit halves), then AND / OR only:
  35 instructions, no bfeil.
- lk_q40_hb_dot8 + lk_q40_gemv_ks_4x4hb (+ _geglu), HX template flag bool -> int (2 = hb), f16.q40_gemv /
  f16.q40_gemv_geglu = "4x4hb"; the fused rms GEMV keeps its plain decode for h / hb (as before). Same x pre-scales
  and 1024 offsets, lanes paired (v0, v2) / (16 v1, 16 v3): lossless, same f32 dot.
- Native (prof-lokinfer metal regs): 4x4h 44 GPRs / 317 instrs / bfeil 12 / loads 13 -> 4x4hb 50 / 313 / 4 / 17
  (one more load per row, two fewer 4-cycle shifts); occupancy class unchanged (1024; geglu 640). Tests 42 passed.
- L1 ARMS (09:22-09:24, rows 1, both orders; first arm of each recording undisturbed, the second ran warm for BOTH
  variants, ratios vs MLX equal there): og h 275.5 / hb 277.1 us, oq 144.0 / 144.9, mlp 516.0 / 519.3 -> tie at full
  clock (bandwidth-bound, as expected). The lever targets the dropped clock: L2 decode C=4096 A B A B next (09:25).
- 09:31 paused by the user; resumed 2026-12-16 22:41.
- L2 decode C=4096 A B A B (22:42-22:53, mac_wait_cool before each arm): hb 74.08 / 74.25 ms vs h 74.38 / 73.66 ms
  (means 74.17 vs 74.02): tie. The shifts it removes are not on the decode critical path even at the dropped clock
  (the extra load per row offsets them). REJECTED: variant, option values and tests removed (no dead option); the
  scratch kernels (packed_uchar4 -> one i8 load into 16-bit halves) stay a documented trick for a future kernel.

## 2026-12-16 22:54-22:57 · sliding flash prefill BK 8 · rejected
- Idea: the global layers' win (bk 16 -> 8 at 128 rows 1.071 -> 0.958: half the threadgroup tile, more resident
  threadgroups) applied to the hd 256 kernel (LK_G4_PF(256, 2, 8), 6.3 KB tile). Research 22:42: llama.cpp FA
  (NQPSG 8, NCPSG 64, device K / V = our rejected pf_dev design); no published hd 256 small-query block data.
- Tests with bk 8: 36 passed. L1 ARMS (g4as, us, bk 16 / bk 8, both orders): 16@0 33.6 / 31.0 and 33.4 / 31.0 (-7 %),
  128@0 122.9 / 125.0 and 140.6 / 131.7 (noisy tie), 512@0 979.8 / 1030.4 and 997.7 / 1030.1 (+4 %), 1024@0 +4 %,
  1024@1024 7137 / 7580 and 7419 / 7957 (+6 %). At hd 256 the 16-key tile already fits 2 threadgroups per core and
  halving K / V reuse per barrier costs more than the extra occupancy brings. Only 16 rows win (~0.1 % of prefill
  16), so no per-row rule: variant removed.
- Gotcha: the Metal toolchain component was gone (Xcode / OS update between 12-15 and 12-16): "cannot execute tool
  'metal' due to missing Metal Toolchain" -> xcodebuild -downloadComponent MetalToolchain (27C47, ~1 min).

## 2026-12-16 22:58-23:20 · swizzled Q4_0 GEMM grid as an energy lever (f16.q8_swizzle) · rejected
- Idea: prefill 512 / 2048 run power-limited (43 W, 1220-1246 MHz). Without swizzle every 64-row tile streams the
  whole weight matrix from DRAM (16x per 1024-row chunk; the gate|up weights, 130 MB, exceed the 48 MB SLC). DRAM is
  not the bandwidth limit (07:00 arithmetic, ~34 GB/s), but the bytes cost power; swizzling M tiles of one weight column
  together reads them ~once. Research: llama.cpp PR #27529 (+5-22 % on M1 Max), no published M2 DRAM energy figure.
- Change: f16.q8_swizzle (0 default, auto = ceil log2 M tiles, N = fixed log) in encodeGemmQ8 and the Q4_0 GU GeGLU
  dispatch (both kernels already map swizzle_log). Q4_0 tests 682 passed with auto.
- L1 ARMS 1024 rows (23:01-23:06, both orders, ours / MLX): gateup 0.873 / 0.828 (def / auto), 0.848 / 0.827;
  mlp 0.970 / 0.757, 0.867 / 0.894; og 0.855 / 0.821, 0.900 / 0.925. The machine heated through the run (og default
  42.0 -> 60.0 ms between rounds, MLX too): inconclusive by design for a power-state lever, no clear regression.
  L2 prefill 2048 A B A B started 23:06.
- L2 prefill 2048 A B A B (23:06-23:20, mac_wait_cool before each arm): auto 16413.3 / 16067.4 ms vs default
  15671.7 / 15801.1 ms (+2.7 % slower). With all M tiles of a weight column co-resident, the activation tiles (A rows)
  are what gets re-streamed instead, and the per-core L1 / threadgroup reuse of the default N-fastest order is lost;
  the DRAM energy saved does not pay for it. Option and dispatch changes removed (no dead option).

## 2026-12-16 23:20-23:21 · prefill loader arithmetic re-checked; decode energy; recorded rows current
- Q4_0 loader per thread per K step (16 values): 2 loads, nibble AND / OR (+ shifts), 4 half2 subtracts, 2 half4
  fma(s, q, -8 s) (-8 s exact: single rounding of s (q - 8)). Folding the -1024 into the fma bias needs -1032 s,
  not exact in half (1032 = 2^10 + 2^3) -> lossy, rejected. Scaling after the MMA (BK 32 = one Q4_0 block) needs a
  second 32-element accumulator per lane (occupancy class drop) for 32 extra fma per step: research idea 5, rejected.
  The 7-8 % Q4_0 vs f16 gap (7.42 vs 6.96 ms at 128 rows) is this loader's floor.
- Decode after long prefills: power / thermal limited, and the energy per token is dominated by the 17 GB weight
  stream (hb's ALU saving tied) -> no lossless lever left there short of fewer bytes (parked lossy levers).
- Recorded rows vs tonight's same-code runs: prefill 2048 15664.4 vs 15671.7 / 15801.1 ms, decode C=4096 74.3 vs
  74.38 / 73.66 ms -> the page is current; nothing to re-record. Broad research pass (agent) running 23:21.

## 2026-12-16 23:21-23:25 · broad research pass (agent) mapped against the code; L1 scorecard refresh started
- 1 decode pipelining / no busy CPU wait (NeurIPS 2026 #170048): ours already sleeps on a predicted wait and spins at
  most ~2 ms (gpu.wait_predict, src/runtime/gpu.cpp). 2 concurrent dispatch with hazard tracking (llama.cpp PRs
  #15929 / #16216): ours already elides barriers on non-overlapping ranges (executable.cpp HazardTracker). 3 load-time
  repack for 16-byte loads (arXiv 2610.31479): our Q4_0 planes are already split (nibbles / scales). 4 CPU AMX
  co-execution for prefill (FusionML, arXiv 2607.22785): Accelerate on the hot path + the shared package power limit;
  not pursued. 5 SLC prefetch of the next layer's weights: tried and reverted on 2026-11-10 (kernel-decode-attention.md).
  Gemma 4 31B config: no per-layer embeddings, no shared-KV layers; final softcap kept (it changes the logits).
- Own idea re-checked (global k_eq_v layers: store V only, K = rope(g * V) in attention): ~1.8 ms at C=16384
  (~2.7 %), ~0.5 ms at 4096; K would be rounded twice (from the stored half V) -> a precision change: parked with the
  lossy levers rather than built.
- Decode C=128 = 50.6 ms vs the 47.4 ms weight-stream floor (17.3 GB at 365 GB/s): 94 % of bandwidth; the row kernels
  (postnorm_add_rms, 1024 threads for 5376 cols = llama.cpp's rms rule) are latency-bound dispatches.
- Since the 03:16 (12-15) scorecard several kernels changed with guard races only (few-row nibble decode + NT cap,
  decode GEMV zero-point fold): full L1 re-race started 23:25 (same l1_batch.sh method, 72 cells, ~15 min).

## 2026-12-16 23:25-23:36 · L1 scorecard refresh (72 cells): 71 / 72 win, new loser g4ag 1@128 (MLX got faster)
ours / MLX, GPU time, dependent chains (scratchpad l1_batch.sh = the 12-15 03:16 method). Lower = faster.

| op | 1 | 16 | 128 | 512 | 1024 |
|---|---|---|---|---|---|
| q | 0.668 | 0.803 | 0.982 | 0.894 | 0.845 |
| qkv | 0.628 | 0.812 | 0.955 | 0.764 | 0.560 |
| qg | 0.796 | 0.835 | 0.960 | 0.852 | 0.855 |
| qkg | 0.458 | 0.471 | 0.568 | 0.487 | 0.472 |
| oq | 0.744 | 0.834 | 0.967 | 0.917 | 0.914 |
| og | 0.831 | 0.834 | 0.941 | 0.908 | 0.887 |
| gateup | 0.809 | 0.794 | 0.906 | 0.896 | 0.880 |
| mlp | 0.821 | 0.806 | 0.920 | 0.904 | 0.860 |
| head | 0.531 | 0.742 | 0.710 | 0.714 | 0.735 |

| attention | 1@128 | 1@1024 | 1@4096 | 1@16384 | 16@0 | 128@0 | 512@0 | 1024@0 | 1024@1024 |
|---|---|---|---|---|---|---|---|---|---|
| g4as | 0.852 | 0.767 | 0.745 | 0.823 | 0.401 | 0.963 | 0.851 | 0.806 | 0.815 |
| g4ag | **1.012** | 0.720 | 0.753 | 0.688 | 0.194 | 0.955 | 0.712 | 0.821 | 0.962 |

- vs 12-15 03:16: 16-row and decode projections improved (few-row nibble decode + NT cap, decode zero-point fold:
  q 16 0.906 -> 0.803, oq 1 0.970 -> 0.744). Worse ratios checked in us: g4as 1@128 ours 39.0 vs 39.5, 16@0 33.9 vs
  34.3 (MLX faster this session: 45.8 vs 53.3, 84.4 vs 137.4); head rows ran ~3x slower on BOTH engines (machine
  state; ratios still 0.71-0.74). Loser: g4ag 1@128 ours 60.9 vs 61.3 us (unchanged), MLX 60.2 vs 66.1 -> 1.012.
- Next: global decode attention at 128 keys (8 splits of 16 keys + combine = latency-bound): race of the 7 hd 512
  decode variants + 4 splits (23:37).

## 2026-12-16 23:37-23:39 · g4ag decode variant race (hd 512), 1@128 + guard 1@1024

ARMS, ours us / ratio vs MLX: 1@128 default 33.6 (0.826, MLX 40.7 this run), var1 ks1_u2 32.1 (0.710), var2 u8
34.7, var3 u4_gs2 37.1, var4 u2_gs2 37.6, var5 u8_gs2 58.7, var6 u2_gs4 69.5, min_splits 4 36.3. 1@1024: default
63.7, var1 63.5, var2 87.8, var3 84.0, var4 76.1, var5 244.9, var6 328.7, min_splits 4 63.7. Default already won
here (MLX swings 33-45 us within one run); var1 marginally best at both -> confirmation A B / B A / A B with guards
1@4096, 1@16384 (23:39).

## 2026-12-16 23:39-23:44 · g4ag 1@128 loser cleared on re-measure; var1 / splits rejected

- A B / B A / A B, default vs var1 (ks1_u2), ours us: 1@128 34.1/33.3, 32.8/35.5, 36.0/37.8 (mixed); 1@1024
  63.6/62.8 x3 (var1 -1.2 %); 1@4096 208.8/218.0, 207.7/203.5, 201.1/204.8 (mixed); 1@16384 805/810, 769/756,
  760/773 (mixed). No consistent win at 128 -> var1 not adopted (1 % at 1024 only, not worth a per-context switch).
- Splits, ours us at 16 / 128 / 512 keys: default 30.6 / 34.9 / 41.5; min_splits 1 (no combine) 27.0 / 38.4 / 55.8;
  2: 34.1 / 39.9 / 55.9; 16: 32.9 / 35.7 / 42.4. Default (8 splits) stays.
- 1@128 ratio over 5 recordings tonight: 0.826, 0.836, 0.842..0.927, 0.917, 0.936-0.963 -> a win. The scorecard's
  60.9 us (vs 33-36 us here) was the hot machine state that also made head rows 3x slower. L1 back to 72 / 72.

## 2026-12-16 23:44-23:51 · research: dispatch gaps; post-norm with all loads hoisted · rejected
- Research agent (llama.cpp ggml-metal-fusion.cpp + PRs 14596 / 15929 / 19555 / 32947, MLX device.cpp + issue 3313,
  MTL4VisibilityOptions docs, bloomery issue 593 dispatch probe: M1 Pro 2.1 us / dependent dispatch, ICB 1.46 us + 121
  us fixed = no net gain; sinter issue 6: grid spin barriers unreliable on M1). Already in our runtime: intra-pass
  barriers with VisibilityOptionNone (gpu.cpp), range-based barrier elision; the decode graph is a strict chain
  (nothing to reorder into a shared barrier interval). Left: fewer dispatches (fusion).
- Profile decode C=128 (g4prof2, 10 calls): GEMVs 45.3 ms (16.5 GB at ~365 GB/s = DRAM peak), LM head 2.0 ms,
  postnorm_add_rms 1.7 ms (120x), attention 1.35 ms, qkv_norm_rope 0.66 ms, gaps 2.1-3.4 ms.
- Change tried: lk_g4_postnorm_add<NEXT, PRE=1> issuing res / gamma / next-gamma loads before the first reduction
  (one memory round trip instead of three); bit-exact (15 tests). L1 ARMS og 1 / oq 1: noise (machine drift 277 ->
  327 us); per-kernel profile 0 / 1 / 0 / 1: 1725 / 1751 / 1578 / 1659 us -> no gain (the compiler already overlaps
  the loads). Reverted, setting removed.
- Next: fold qkv_norm_rope into the decode attention kernel (-60 dependent dispatches per token).

## 2026-12-16 23:52 - 12-17 00:09 · decode q / k / v norms + RoPE + cache row folded into the attention kernel · kept
- Idea (research above: fusion = fewer dependent dispatches; profile: qkv_norm_rope 60 x ~11 us + a gap each).
- Change: lk_g4_attn_decode<..., QKV = true> (`_qkv` instantiations of every variant): q = the raw qkv row; each
  simdgroup RMSNorms + ropes its own q heads on its lanes' contiguous dims (RoPE partner = lane ^ 16 via
  simd_shuffle_xor, angles recomputed per lane with lk_g4_qkv_norm_rope_kv's 2 pi hi / lo reduction); the threadgroup
  whose split holds the new key writes the new K / V cache row first (simdgroups 0 / 1, then a device threadgroup
  barrier). New op attention_qkv_g4_dec_f16_gpu (q, kc, vc, pos, qkv, qg, kg, inv; one row = the fused kernel, more
  rows = attention_g4_dec on q) + qkv_norm_rope_kv_g4 skip_t1 (no dispatch at T = 1). model.fuse_qkv (default 1).
- Tests: new test_attention_qkv_g4_dec (10 cases: ring wrap, hd 512 k_eq_v, split boundaries, T = 3 / 20 fallback)
  vs the two-op path within 4 ulp, < 2 % elements differing; gemma4 kernels 85 passed; model opt 5 / 5.
- Profile decode C=128: attention_qkv 1.70 ms vs attention 1.35 + qkv_norm_rope 0.66 ms (the profiler still stamps
  the empty op: its gap figure is not usable here).
- L2 A B A B (mac_wait_cool each), fuse 1 / 0: decode C=128 49.59 / 49.95, 50.16 / 50.35 ms (-0.5 %, both pairs);
  C=1024 70.25 / 87.59, 77.47 / 73.27 (clock drift after the prefill dominates; inconclusive). Kept.
- Next: L1 cell for the fused op (ours fused vs MLX rms_norm q / k / v + rope + cache slice update + sdpa).

## 2026-12-17 00:09-00:12 · L1 cells for the fused decode attention (g4asq / g4agq) · 8 / 8 win
- bench/external/ab_gpu_time.py make_g4_attnq: ours attention_qkv_g4_dec (qkv_norm_rope skip_t1) from the raw qkv row;
  MLX = mlx-lm gemma4_text Attention (rms_norm q / k gains, v no gains, rope / ProportionalRoPE, KVCache /
  RotatingKVCache in-place slice update, sdpa); chain links joined by a concat on both sides.
- ours / MLX us (ratio): g4asq 1@128 30.1 / 58.2 (0.516), 1@1024 64.0 / 135.8 (0.471), 1@4096 64.4 / 135.6 (0.475),
  1@16384 64.7 / 135.9 (0.476); g4agq 1@128 32.4 / 40.5 (0.801), 1@1024 73.1 / 116.8 (0.626), 1@4096 203.7 / 415.5
  (0.490), 1@16384 837.4 / 1828.7 (0.458). L1 scorecard: 72 + 8 = 80 cells.

## 2026-12-17 00:12-00:18 · prefill 128 per-kernel profile; decode C=128 re-recorded
- Prefill 128 (hot, ~1.0 s): GEMMs 98.6 %. Per kernel (layer 0-2): qkv 3.0 ms (22.5 GF, 7.5 TF/s), o 1.44-1.56 ms
  (7.4), gateup 7.26-7.48 ms (8.2), down 4.0 ms (7.4). The N = 5376 GEMMs (o, down: 168 threadgroups) run ~9 % below
  gateup (1344 threadgroups); split-K / 32-row tiles already lost there (06:42 entry). The L1 oq 128 cell's implied o
  time (~3.1 ms) is a bench artifact, not the model's (1.5 ms).
- decode C=128 recorded (cool start, fused decode attention): 49.59 ms (was 50.61; llama.cpp 84.92 -> 0.584).

## 2026-12-17 00:19-00:29 · sliding decode attention: 208 keys per split once the window is full · kept
- Idea: every sliding layer at context >= 1023 reads exactly 1024 keys (8 splits of 128 = 128 threadgroups + a
  combine); fewer, longer splits may fit the 30 cores better.
- L1 g4asq 1@1024, keys per split (splits): 128 (8) 64.1, 160 (7) 60.7, 176 (6) 63.0, 208 (5) 58.8 / 59.0, 344 (3)
  59.4, 512 (2) 68.6 us. hd 256 variants at 208: default ks2_u4 58.8 best (ks1 61.7, ks4 66.6 / 67.8, gs2 61.2 /
  61.9). Guards with 208 everywhere: 1@128 tie (129 keys: one split either way), 1@256 31.2 -> 33.5 us (+7 %),
  1@384 34.4 -> 35.7 (+4 %), 1@512 / 768 tie -> specialized: g4.dec_full_split_keys (default 208) only when
  nAll >= window, else g4.dec_split_keys.
- Confirm (ARMS 128 / 208 x2): 1@1024 63.9 / 59.2, 64.1 / 58.8; 1@16384 64.8 / 59.5, 65.1 / 59.4 us (-8 %). Tests
  85 passed. Per token at C >= 1024: ~50 x 5 us = 0.25 ms (below the L2 decode C >= 1024 clock noise).

## 2026-12-17 00:30-00:48 · global decode attention: 15 splits (60 threadgroups = 2 per core) at every context · kept
- Sweep (L1 g4agq, keys per split): 1@1024 64 (17 splits) 76.6, 70 (15) 56.6, 76 57.4, 80 (13) 60.0, 88 61.7, 96 64.3,
  104 67.1, 112 67.4, 120 / 128 (9) 73.1-73.3, 192+ 76.7 us; 1@4096 274 (15) 169.9 / 173.7 vs 128 (33) 204-222, 137
  (30) 194.0, 365 184.0, 547 / 1093 244; 1@16384 1093 (15) 661.1 / 661.4 vs 128 (129) 850-862, 547 703.7, 274 766.3.
  15 splits x 4 kv heads = 60 threadgroups (8 simdgroups each) = 2 per core on the 30 cores: one full wave.
- Rule: splits = clamp(n / 16, 1, g4.dec_min_splits) with no key cap (g4.dec_split_keys "128,0"; 0 = no cap; default
  min splits "1,15"); 129 keys keep 8 splits (16+ keys each). Few rows (t > 1) keep the old rule (15 splits: 4@1024
  +1 %).
- Confirm (old / new x2): 1@128 34.2 / 34.5, 35.8 / 35.6 (tie); 1@256 35.3 / 36.4, 38.6 / 36.7 (tie); 1@1024 73.0 /
  56.7, 73.1 / 56.5 (-23 %); 1@16384 687.7 / 626.9, 817.2 / 648.9 (-9..-21 %); g4ag 4@1024 155.0 / 155.5, 156.1 /
  155.5 (tie after the few-row exception). Tests 85 passed.
- Per token: 10 global layers x ~17 / ~45 / ~150 us at C = 1024 / 4096 / 16384.

## 2026-12-17 00:49-01:11 · L2 decode C=16384, tonight's decode attention vs the 12-15 rule
- A B B A (mac_wait_cool each; old = min splits 1,8 + split keys 128,128 + full-window 128 + model.fuse_qkv 0): new
  84.96 / 81.74 ms, old 84.13 / 84.00 ms (-0.9 % mean). Kept (L1 -8..-23 % on the attention cells).
- All four far above the recorded 67.2 ms (12-15): profile decode 16384 (10 calls after the 16k prefill): kernel sum
  58.3 -> 86.2 ms call by call, GEMVs 63.6 ms in the last call vs 45 ms at full clock -> the post-prefill clock drop
  (diary 12-15 06:42), not code. Attention 14.9 ms in that call (sliding 50 x ~60 us + global 10 x ~650 us at full
  clock ~ 9.5 ms).

## 2026-12-17 01:12-01:30 · prefill 2048 profile; sliding flash prefill analysis + research; dequant GEMM at 2048 rows
- Prefill 2048 profile (hot, 10 calls): GEMMs 16.3 s of 17.7 s kernel sum (92 %), attention 1.04 s (6 %), norms
  0.12 s. Profiled span 20 s vs 15.7 s unprofiled: the profile's gaps are not usable here.
- Sliding flash prefill (lk_g4_attn_pf_hd256_g2_bk16): 104 GPRs (512 threads / core class, 2 threadgroups of 256),
  L1 now: 512@0 0.98 ms, 1024@0 3.61, 1024@1024 7.05, 2048@0 10.40 ms = 4.4-4.95 TF/s (MLX 0.58-0.85x ours).
  Prefill 2048: 50 x 10.4 ms = 0.52 s (3.3 %).
- Research agent (llama.cpp flash_attn_ext D 256: 8 rows / 64 keys / 4 simdgroups, Q and O in threadgroup memory,
  K / V straight from device; MLX steel attn D 256: 32 x 16 keys, D split + score exchange (= ours); MLX PR 3842 (M5:
  D split 1.94x); MFA: 128-key blocks, D chunks of 32 with O spilled to threadgroup memory; llama.cpp PR 16372 mask
  block skipping; MLX PRs 3552 / 4734 window block limits (already in ours)). Ranked: 64-128-key blocks (MFA-style O in
  threadgroup memory), else the blocked two-pass path for D 256. Own estimate: the blocked path's f32 scores at D 256
  (32 MB per kv head chunk at 2048 rows, written + read) cost about what the GEMM rate gains -> not pursued; a new
  64-key flash kernel = up to ~0.2 s at prefill 2048 (~1.5 %): parked behind cheaper levers.
- Dequant + f16 GEMM at 2048 rows (f16.q8_direct_max_rows 1024; rejected at 1024 rows on 12-15): L1 A B A B q 0.873
  / 0.857, 0.828 / 0.821; gateup 0.801 / 0.801, 0.803 / 0.794; mlp 0.816 / 0.811, 0.804 / 0.804 (direct / dequant,
  heat drift across arms) -> within ~1 %; L2 prefill 2048 A B A B running.
- L2 prefill 2048 (mac_wait_cool each; dequant + f16 GEMM / direct): 15847.8 / 16172.4, 16070.4 / 16084.2, then
  reversed 16049.6 (direct) / 16119.8 (dequant) ms: pairs -2.0 / -0.1 / +0.4 % -> noise, rejected again (01:51).
- g4ag 2048@0 18.47 ms vs MLX 19.16 (0.964; 137.5 GF = 7.45 TF/s, the blocked path); g4ag 512@0 1.48 ms (0.708).
- 01:52: L2 prefill 2048 A B A B with the 128x64 Q4_0 tile (f16.q8_tile_big; rejected at L1 <= 1024 rows at full clock
  on 12-15, never tried under the 2048-row power limit: half the weight-tile re-reads / dequants per FLOP).
- Result (02:07): 128x64 / default 15987.0 / 15891.3, 16123.5 / 16081.6 ms -> +0.6 / +0.3 % (noise or a loss): rejected
  (the setting stays: it is used by other models' tests).

## 2026-12-17 02:06-02:18 · Q4_0 GEMM with register weights (lk_q40_gemm_wr, f16.q40_wr) · rejected
- Research agent 01:58 (llama.cpp mul_mm.metal + PR 22711, MLX quantized.h qmm_t / affine_qmv_mma + PRs 5057 / 4826,
  MFA GEMMKernelDescriptor, metal-benchmarks, Turner's no-threadgroup-memory GEMM gist, llama.cpp discussion 4167):
  ours 7.5-8.2 TF/s is already above llama.cpp Q4_0 pp512 (~7.2 on the 30-core M2 Max) and MLX qmm; the reachable
  peak under the prefill power limit is ~9.5 TF/s. Ranked lever #1: decode the weights straight into the MMA operand
  (no threadgroup staging of W), #2 the half magic-number decode (already ours), #3 bigger register blocks (48x48).
- Design: D^T = W A^T. A lane's W fragment elements (row fm, columns fn / fn + 1) are k = 8 s + fn / + 1 = byte fn / 2
  of word s of the row's 64-value step -> one shift + mask + magic half2 per 2 weights, (h - 1032) * scale = the tiled
  loader's exact half(s (q - 8)). Only A is staged (64 columns + 8 pad), A^T fragments = transposed simdgroup_load;
  the 4 simdgroups split the weight rows (each weight decoded once per threadgroup); output stored transposed (2
  scalar halves per fragment). Variants FNxFM 2x8 (64 x 64 tile), 2x4 (32 x 64), 1x8 (64 x 32). Aligned shapes only.
  Tests: 48 new cases passed (test_q40_gpu.py test_gemm_q40 -k wr, a 192 x 1024 x 256 shape added).
- L1 race 1 (02:07-02:15, ARMS default / 2x8 / 2x4 / 1x8, ours / MLX): qkv 128 0.953 / 1.039 / 1.025 / 1.018, 1024
  0.577 / 0.614 / 0.638 / 0.663, 2048 0.606 / 0.609 / 0.606 / 0.614; oq 128 0.968 / 1.115 / 1.058 / 1.035, 1024 0.916 /
  1.007 / 1.027 / 1.020, 2048 0.870 / 0.869 / 0.869 / 0.865; og 128 0.946 / 1.066 / 1.046 / 1.038, 1024 0.906 / 0.976 /
  1.007 / 1.008, 2048 0.835 / 0.834 / 0.835 / 0.835 -> 6-15 % slower up to 1024 rows, a tie at 2048.
- prof-lokinfer metal regs: 2x8 91 GPRs (576 threads vs 832 for the 64x64 tiled kernel), 2x4 67 (768), 1x8 60 (832);
  the 2x8 loop: 128 threadgroup_load + 283 iadd per 128 MMAs (the transposed A^T simdgroup_load from [m][k] = 2
  scalar loads + address math per fragment), the decode in scalar fadd16 / fmul16 (not half2).
- Try 2: A staged k-major (half2 (m, m + 1) stores, plain simdgroup_load): 64 threadgroup_load, 218 iadd, 89 GPRs;
  race 2 (02:15-02:17, hotter machine): qkv 128 0.947 / 1.035 / 1.007 / 1.014, 1024 0.607 / 0.656 / 0.675 / 0.680; oq 128
  0.969 / 1.093 / 1.056 / 1.047, 1024 0.920 / 1.002 / 1.012 / 1.025 -> still 4-13 % slower. Rejected, code removed.
- Why (own reading): the tiled kernel already decodes each weight once per threadgroup and its B fragments come
  from threadgroup memory shared by 2 simdgroups; the register path decodes once per lane-fragment with ~5 scalar
  ops per weight pair, its 64-token A tile costs as many fragment loads as A + B did, and the bigger accumulator
  block costs occupancy. The research agent's +5-15 % estimate assumed W staging was the bottleneck; on this chip it
  is not (at 2048 rows both are at the power-limited MMA rate).

## 2026-12-17 02:18-02:23 · decode C=1024 / 4096 re-measured with the fused decode attention + split rules · recorded
- bench_gemma4.py, mac_wait_cool before each: decode C=1024 66.59 ms (recorded 12-15: 69.27, -3.9 %), C=4096
  73.89 ms (74.26, -0.5 %) -> both recorded (02:23). The gain shrinks with context: the post-prefill clock drop.

## 2026-12-17 02:19-02:50 · sliding (hd 256) prefill attention on the blocked score + P V path · kept (g4.pf_blocked256)
- Research agent 02:20 (MLX scaled_dot_product_attention.cpp: on M1-M4 D 256 with > 8 query rows runs UNFUSED
  except causal qL >= 2048 == kL; mlx-lm gemma passes an array mask once N > window -> unfused over all T x T;
  MLX PR 4734 window tile limits in the fused kernel; llama.cpp PR 16372 FA block marking, Gemma 3 pp 1.12x at 2048;
  pitfalls: same tile range in both passes, fully masked rows, both mask edges).
- Change: lk_g4_gqk_hm / lk_g4_gpv templated on (HD, G) (new hd256_g2 instantiations), LkG4BqParams.window: the
  score kernel masks keys < q - window + 1 and skips tiles below every row's lowest key; P V starts at the row
  block's lowest key (64-aligned) and zeroes V rows below it (stale ring rows: 0 * NaN = NaN in the NaN-filled ring
  test, caught by a new 1024@1024 ring case). Linear cache or a ring that does not wrap (pos + T <= cap).
- L1 g4as vs MLX (two orders, flash / blocked): 512@0 0.848 / 1.436, 1024@0 0.79-0.81 / 0.84-0.85, 1024@1024
  0.75-0.77 / 0.62, 2048@0 0.56 / 0.48. Specialized: g4.pf_blocked256 = 1024 rows AND pos + T > window (only the
  chunks whose keys outrun the window). Tests: test_gemma4_gpu.py 88 passed (default, forced 64 rows, off).
- Model opt tests 5 / 5. L2 prefill 2048 (mac_wait_cool each; new / old = g4.pf_blocked256 0): 17122.6 / 16000.7
  (the first run after the model tests), 15745.2 / 15875.2, reversed 16065.6 (old) / 15943.4 (new) -> -0.8 % in both
  clean pairs (L1 predicted ~0.07 s). Guard g4ag (the hd 512 kernels gained the window branch): 512@0 0.708,
  1024@1024 0.976, 2048@0 0.953 (0.908..0.984) = the earlier values within noise. Kept.

## 2026-12-17 02:52-02:55 · prefill 512 profile; Q4_0 GEMM K step 64 at 512 / 2048 rows · rejected
- g4prof2.py prefill 512 (10 profiled calls, 484 kernels): Q4_0 GEMMs 1987 ms (180x) + GeGLU GEMMs 1718 ms (60x) =
  97.5 % of the 3.80 s kernel sum; attention 71 ms, norms 24 ms, LM head 2 ms. ~8.3 TF/s: the GEMM is everything.
- f16.q8_bk 64 (only raced at 128 rows before), ARMS default / bk 64 vs MLX: qkv 512 0.795 / 0.912, 2048 0.624 /
  0.619; mlp 512 0.908 / 0.939, 2048 0.802 / 0.808 -> worse at 512, tie at 2048. Rejected (the setting stays: other
  models).

## 2026-12-17 02:55-03:05 · decode weight prefetch into the system cache (prefetch_g4_gpu) · rejected
- Idea: decode C=128 streams at 93-96 % of the measured DRAM peak (prof-lokinfer peaks 364-375 GB/s); the rest is
  the short dependent kernels (attention, post-norms) during which DRAM idles. Research: PRESERVE (arXiv 2501.08192,
  weights prefetched into L2 during collectives), arXiv 2504.06319 (KV staged in L2 during compute); the M2 Max SLC
  is ~48 MB (no published GPU-side SLC bandwidth).
- Change: a side-effect-only op (inout sink, no shared buffers -> the hazard tracker puts no barrier) touching one
  word per 128-byte line of the first KB of the NEXT GEMV's weights, dispatched right after the attention / each
  post-norm (model.dec_prefetch "O,GU,QKV" KB).
- L2 decode C=128 (bench_gemma4.py, back to back): off 49.54 / 50.27, 4-2-2 MB 49.88 / 50.21, 8-4-4 MB 49.73 / 50.18 ms
  -> no effect; 32-32-32 MB 54.68 vs off 49.74 (+4.9 ms: the op runs, the extra DRAM reads are not paid back by
  faster GEMV reads). On this chip a GEMV's weight stream does not get faster from SLC-resident lines at these
  sizes. Code removed.

## 2026-12-17 03:12-03:11 · blocked hd 256 P V on the 64 x 128 / 256-thread kernel (lk_g4_gpv8 templated) · rejected
- The global layers take lk_g4_gpv8 from 1536 keys; for hd 256 (2 x 128 output columns per kv head): g4as vs MLX,
  two orders, default / t256: 1024@1024 0.638 / 0.743-0.750, 2048@0 0.478-0.488 / 0.495-0.510 -> slower. Removed.
- Prefill 2048 cool start 03:05: 16170.6 ms (recorded 15664.4 on 12-15; not recorded: today's runs 15745-16171).

## 2026-12-17 03:12-03:17 · 128-row Q4_0 GEMM wave quantization (stream-K premise) · no lever
- Research agent: no stream-K on Metal; suggested a data-parallel + stream-K tail (last-arrival ticket reduction,
  coherent(device)), single-pass split-K for 168-tile shapes, concurrent kernels (llama.cpp PR 15929: pp 0.98-1.03x).
- Premise check (scratch probe: 12 chained gemm_q40_opt_f16_gpu, m=128 k=8192, 64x64 tile): 168..178 tiles flat
  1443-1483 us (8.3-8.7 us/tile), 336..352 tiles 2985-3112 us, 496..512 tiles 4192-4271 us (8.3-8.9 us/tile, linear).
  Only 180 tiles jumps (1822 us, +23 %): weights 23.6 MB vs 23.3 MB at 178 -> the probe's single weight set stops
  fitting the SLC, not a wave edge (in the model every GEMM streams fresh weights). No partial-wave tail to balance:
  stream-K / split-K / tile-count tricks have no headroom here. Closed.

## 2026-12-17 03:16-03:38 · decode C=1024 / 4096 gap; one early commit; post-norm prologue fold · no lever / rejected
- g4prof2 decode 128 / 1024 / 4096 (hot): kernel sums 50.4 / 53.0 / ~54 ms; attention 1.7 / 4.0 / 6.2 ms. The page's
  C=1024 / 4096 rows (66.6 / 73.9 vs 49.6) are the post-prefill clock (every framework is timed right after its cache
  fill: same protocol), not kernel work. Note: g4prof2.py built the model without the mac-gpu runtime options
  (early_commit 2 -> inflated gaps); g4prof3 (scratch) passes them: unprofiled decode 128 wall 49.8 ms ~ GPU span
  (+0.7 ms): no host-side lever.
- One early commit after 64 kernels (gpu.early_commit 64, commit_growth 0), bench_gemma4 A B A B: C=128 49.60 /
  63.11 / 49.58 / 61.92 ms, C=1024 70.68 / 74.34 / 71.57 / 74.94 -> rejected (a second command buffer costs ~13 ms
  here, as early_commit 2 did on 12-15).
- Post-norm folded into the next GEMV's prologue (each threadgroup recomputes rms(o), h, rms(h)): not built. The 4-row
  decode threadgroups (5376 for gate | up) would re-read o / res / two gains = ~230 MB of L2 per GEMV to save one
  13.6 us launch. The Vulkan backend's add + rms fusion (producer accumulates the sum of squares) still leaves a full
  pass over h per consumer threadgroup. Research: llama.cpp ggml-vulkan add+rms_norm fusion commit, mlxcel issue 905.

## 2026-12-17 03:30-03:58 · Q4_0 decode GEMV subnormal nibble decode ("4x4s") · kept (replaces the 12-15 exponent decode)
- Idea: (w & 0x000F000F) read as half2 is two f16 SUBNORMALS q 2^-24 (bits 4-7: 16 q 2^-24), exact; with x pre-scaled
  by 2^24 / 2^20 the dot needs no OR and no 1024-offset correction: per 8 weights 1 shift + 4 AND + 8 FMA instead of
  1 + 4 AND + 4 OR + 8 FMA (2.1 -> ~1.6 instructions per weight). Research: MSL spec 8.1 / 8.5 PERMIT flushing f16
  denormals (Apple forum thread 844598: no control); no published M2 answer -> scratch Swift/Metal test on the M2 Max:
  7 x 2^-24 -> 7, mixed dots 15 / 31 exact: subnormals survive the free half -> float operand conversion.
- L1 race (ab_gpu_time, rows 1, ARMS default / 4x4s, quiet-block ratios vs MLX): gateup 0.812 / 0.797, mlp 0.822 /
  0.824, qkv 0.627 / 0.627, oq 0.745 / 0.742, og 0.827 / 0.838 -> a tie at the cool clock (DRAM-bound), as expected.
- L2 (bench_gemma4, B A B A, mac_wait_cool before each process; decode C=1024 runs at the post-prefill clock where the
  GEMV is issue-bound): C=1024 69.23 / 69.89 (s) vs 71.41 / 71.77 ms (h) = -2.9 % in both pairs; C=128 49.41 / 50.14 vs
  49.84 / 49.78 (tie). Kept as the default; the exponent decode removed (option values 4x4s, docs). Tests: test_q40_gpu
  + test_gemma4_gpu 770 passed.

## 2026-12-17 03:58-04:22 · subnormal nibble decode in the prefill GEMM's Q4_0 tile loader (LkQ4LoaderB) · kept
- Same trick as the decode GEMV: (v & 0x000f000f) / (v & 0x00f000f0) as half2 = f16 subnormals q 2^-24 / 16 q 2^-24;
  w = half(fma(float4(s 2^24, s 2^20, ..), float4(nibbles), -8 s)): s q exact in f32, rounded once to half =
  bit-identical to the 1024-exponent decode. Per 8 weights 1 shift + 4 AND + 8 FMA vs 3 shifts + 4 AND + 4 OR +
  4 SUB + 8 FMA. Tests q40 + gemma4 770 passed.
- L1 (ab_gpu_time ratio vs MLX, builds NEW / OLD / NEW / OLD): gateup 128 0.891 / 0.907, 0.892 / 0.906 (-1.7 %);
  qkv 512 0.793 / 0.804 (clean pair; the second pair ran hot), mlp 512 0.895 / 0.908, mlp 2048 0.811 / 0.816,
  0.802 / 0.801 (tie), qkv 2048 noisy tie. No loser.
- L2 (bench_gemma4, NEW / OLD / NEW / OLD, mac_wait_cool): prefill 128 893.54 / 906.54 / 892.49 / 908.24 ms (-1.6 %),
  prefill 512 3762.42 / 3844.34 / 3816.96 / 3891.50 (-2.0 %). Kept. Recorded prefill 128 892.49 (page: 906.10).

## 2026-12-17 04:20-04:46 · subnormal nibble decode in the few-row kernel (2-16 rows) · kept
- The few-row loader's Q4_0 half path (lk_q4_nib8: AND + OR + SUB per half pair, then a half fma) -> the loader's
  subnormal decode (f32 fma with s 2^24 / s 2^20, -8 s, one rounding: bit-identical). lk_q4_nib8 stays for BITS 4.
- L1 (ab_gpu_time rows 16, ratio vs MLX, builds NEW / OLD / NEW / OLD; MLX flat): gateup 0.756 / 0.795 / 0.756 / 0.795
  (920 vs 968 us, -5.0 %), mlp 0.771 / 0.806 / 0.769 / 0.807 (-4.5 %), qkv 0.779 / 0.812 / 0.778 / 0.812 (-4.2 %), oq 0.795 /
  0.826 / 0.794 / 0.826 (-3.7 %).
- L2 prefill 16 (mac_wait_cool, NEW / OLD / NEW / OLD): 126.78 / 132.41 / 126.73 / 132.44 ms (-4.3 %). Recorded 126.73
  (page: 132.72). Tests q40 + q4 + gemma4 1886 passed.

## 2026-12-17 04:44-05:04 · LM head GEMV with the subnormal decode · rejected (tie)
- lk_q40_gemv_ks_4x4s_f32 for lm_head_last_q40 (was 4x4_f32, mask decode): L1 head 1 (builds NEW / OLD / NEW / OLD)
  2024 / 2043 / 2022 / 2024 us (DRAM-bound tie); L2 decode C=1024 (hot) 70.50 / 70.17 / 69.99 / 70.31 ms, C=128
  49.70 / 49.60 / 49.69 / 50.04 -> tie. Reverted (instantiation removed).
- Disassembly of lk_q40_gemv_ks_4x4s_geglu (prof-lokinfer metal regs): the compiler rematerializes x * kLkQ40Sn per
  row (fmul32 x_h, 2^20 then fmadd32 per weight; 75 GPRs). Next: "t" = x unscaled, two fma chains (2^-24 / 2^-20 lanes),
  fma(lo, 16, hi) per step, 2^20 once after the K loop: GeGLU 75 -> 70 GPRs, 476 -> 444 instructions; plain 279 -> 255.

## 2026-12-17 05:00-05:24 · decode GEMV: subnormal decode in two fma chains on unscaled x · kept
- Change: lk_q40_sn2_acc8: the 2^-24 lanes (values 0 / 2 / 4 / 6 of a word) and the 2^-20 lanes (1 / 3 / 5 / 7) in two
  fma chains over the lane's 16 values, x unscaled (half registers, free conversion), lo seeded with -8 sum(x) 2^-24,
  step value fma(lo, 16, hi), x 2^20 once after the K loop. GeGLU GEMV 75 -> 70 GPRs, 476 -> 444 instructions; plain
  49 -> 41 GPRs, 279 -> 255.
- L2 (bench_gemma4, B A B A runtime opts, mac_wait_cool): C=128 49.44 / 49.53 / 49.28 / 50.00 ms, C=1024 67.36 /
  69.98 / 66.88 / 69.45 (-3.7 %), C=4096 72.99 / 75.87 / 71.34 / 73.55 (-3.5 %). Kept as the only "s" GEMV path (the
  pre-scaled version removed). Recorded decode C=128 49.28 (page 49.59), C=4096 71.34 (page 73.89); C=1024 66.88 vs
  page 66.59: not recorded. Tests 1886 + model opt 5 / 5 passed.

## 2026-12-17 05:23-05:39 · cool re-records after the subnormal decode work
- bench_gemma4, one process per case, mac_wait_cool first: prefill 512 3756.43 (page 3747.88, not recorded), decode
  C=1024 66.61 (page 66.59, not recorded), decode C=16384 58.67 (page 67.21: recorded, -12.7 %), prefill 2048 15629.46
  (page 15664.4: recorded). Page geomean vs the best baseline 1.39x -> 1.44x.

## 2026-12-17 05:38-05:56 · LM head GEMV with the two-chain subnormal decode · kept
- Retry of the 04:44 tie with the non-rematerializing decode: lk_q40_gemv_ks_4x4s_f32 (HX) for lm_head_last_q40.
- L2 (bench_gemma4, builds NEW / OLD / NEW / OLD, mac_wait_cool): C=1024 64.20 / 66.06 / 66.16 / 66.99 ms, C=4096
  69.05 / 70.75 / 71.20 / 71.69 -> each NEW below its neighbouring OLD (-0.7..-2.8 %; the machine drifted warmer over
  the run). Kept. Recorded C=1024 64.20 (page 66.59), C=4096 69.05 (page 71.34). Tests q40 682 + model opt 5 / 5.

## 2026-12-17 05:55-06:06 · decode GEMV shapes with the two-chain decode · rejected
- bench_gemma4 decode C=1024 (runtime opts, mac_wait_cool): 4x4s 65.60, 4x2s (plain + GeGLU) 70.16, 8x1s 83.67 ms
  -> the default 4x4s stays; run stopped after one round (clear losers). The 4x2s / 8x1s instantiations stay: options.

## 2026-12-17 06:05-06:25 · decode GEMV: more rows per threadgroup (4x8s, 2x4s) · round 1
- New instantiations: lk_q40_gemv_ks_4x8s (70 GPRs; its GeGLU twin 111 GPRs, not used), 2x4s (41 / GeGLU 70) + the
  4x8 base for the rms-folded variant. llama.cpp's mul_mv q4_0: 4 rows per simdgroup, 2 simdgroups. Tests pass.
- L2 decode C=1024 (A B C A B C, mac_wait_cool): default 66.14 / 65.80, plain 4x8s 64.24 / 64.77 (-2.2 %), 2x4s plain +
  GeGLU 65.22 / 64.34 (-1.8 %). Round 2: 4x8s plain + 2x4s GeGLU, with C=128 as the guard.
- Round 2 (06:26-06:42, A default / B 4x8s plain / C 4x8s plain + 2x4s GeGLU): C=128 49.67 / 49.76 / 50.27, 49.95 /
  49.91 / 50.02; C=1024 66.23 / 64.79 / 65.18, 67.47 / 64.14 / 63.74. -> plain 4x8s = -3.6 % at C=1024, C=128 tie: new
  default (f16_gpu.cpp: Q4_0 r = 8; GeGLU stays 4x4s). 2x4s GeGLU: no extra gain, C=128 +0.5 %: instantiation removed.
  Tests 1886 + model opt 5 / 5 (06:46).
- Cool re-measure with 4x8s (06:45-06:53): C=1024 64.58 (page 64.20), C=4096 68.56 (recorded; page 69.05), C=16384
  76.86 (page 58.67). C=16384 guard A B A B (4x4s / 4x8s): 78.32 / 77.28 / 79.10 -> not the shape; the 05:31 58.67 run
  had a favourable post-fill clock (C=16384 swings 58-79 ms with the clock after the 16k-token fill).

## 2026-12-17 07:13-07:16 · hot decode C=1024 profile after the subnormal / 4x8s work
- g4prof3 (mac-gpu options; 10 profiled calls after the 1024-token fill): unprofiled walls 51.9 52.0 52.3 52.7 53.2
  53.4 54.7 57.8 68.1 102.6 ms (the clock governor drops within ~1 s of decode after the fill); last profiled call:
  plain GEMVs 27.3 ms (180x), GeGLU 22.6 (60x), attention 4.9 (60x), post-norms 2.6 (120x), LM head 2.3.
- Attention reads ~0.9 GB of KV per token (50 sliding layers x 1024 keys x 16 kv heads x 256 x 2 B x 2 + 10 global)
  = ~2.4 ms at the measured DRAM peak: at ~50 % of the bandwidth roofline (4.0 ms cool) -> next target.

## 2026-12-17 07:20 global decode attention: MMA kernel (8 heads = 8 matrix rows)

- Why: L1 g4agq 1@4096 153 us = ~110 GB/s (30 % of the KV roofline), 1@16384 531 us vs ~181 us roofline; ~1 ms /
  token at C=4096, ~3.5 ms at 16384 over the 10 global layers. The vector kernel (8 simdgroups = 8 heads, each
  reloading the same K / V rows, a 32-lane simd_sum per key and head) is issue-bound, not DRAM-bound.
- Research (07:20): llama.cpp decodes with flash_attn_ext_vec below ~20 query rows, MLX with sdpa_vector (both one
  head per simdgroup); CUTLASS's GQA decode example swaps operands so the small group of heads is the narrow MMA
  side; MpFA (Blackwell) packs each GQA group into the MMA M dimension. Gemma 4's global G = 8 is exactly one 8x8
  Apple simdgroup matrix: no padding waste.
- Built lk_g4_attn_dec_mma<512, BK> (+ _qkv): 4 simdgroups x 128 dims (Q half / O float in registers, as the flash
  prefill kernel), per BK-key tile K -> threadgroup memory, partial S summed over the 4 slices, online softmax on the
  matrix rows (shuffles xor 1 / 8), V tile, O += P V; key splits aligned to BK, the existing partials layout +
  combine. Settings g4.dec_mma (8 | 16, 0 = off) and g4.dec_mma_splits "S,K". 26 new tests green
  (tests/kernels/test_gemma4_gpu.py -k mma).
- L1 race 1 (g4agq, us; vector kernel / staged MMA bk 8 / bk 16): 1@256 37.3 / 39.0 / 43.5, 1@1024 56.5 / 55.1 /
  60.7, 1@4096 152.6 / 140.2 / 211.1, 1@16384 664.6 (531 recorded) / 471.4 / 698.7; 30 splits no better. Still
  ~120 GB/s: latency-bound (35 serial steps of load -> threadgroup store -> barrier -> MMA -> barrier at 4096 keys).
- lk_g4_attn_dec_mma2: no K / V staging (each simdgroup reads only its own 128 dims: simdgroup_load straight
  from the cache, transposed for K^T), partial S double-buffered = one barrier per tile, tail tile backs up to je - BK.
  Race 2: d8 38.0 / 52.8 / 138.9 / 467.7 us (vs vector 36.3 / 56.5 / 152.8 / 621.0); d16 / d32 1.7-3x slower
  (FK 2 / 4 S + K blocks: spills). Next: the 16-MMA dependent S chain split into 2 / 4 chains, more splits.
- Race 3: 2 / 4 independent S chains (d8c2 / d8c4) no gain (54.0 / 54.1 vs 52.8 at 1024; 140 / 145 vs 136 at
  4096): not MMA-latency bound. Splits per context (d8): 256 -> 60 (35.5 us), 1024 -> 15 (52.8), 4096 -> 30 (128),
  16384 -> 60 (442).
- d8n: S^T = K Q^T from row-major K blocks (lanes load 2 contiguous halves; the transposed K^T load gathered
  2 scattered halves), stored transposed into the partial-S buffer. Race 4: 256 36.1 (15 splits), 1024 50.8 (15),
  4096 123.5 (30), 16384 423.1 (60) us vs d8 38.0 / 52.7 / 124.8 / 469.9 (best splits). 81 GPRs (576 threads).
- d8nv: V blocks loaded into registers right after K (91 GPRs, same 576-thread class). Racing.
- Race 5: d8nv (V early) ties d8n (51.0 / 124.8 / 433.8 vs 51.1 / 123.1 / 447.8 us at matching splits): dropped.
- What is left (08:00): d8n's times fit 27 us + 23.4 ns / key (1024 -> 16384); 23.4 ns per key = 8 KB of K + V over
  the 4 kv heads = ~350 GB/s = the DRAM roofline. The marginal cost is now at the bandwidth limit; the remaining gap
  is the fixed ~27 us per call (norm + RoPE of 8 q heads + the new K / V row, the combine dispatch, dependent-dispatch
  gaps).
- Kept: lk_g4_attn_dec_mma<512> (+ _qkv) = d8n only (rejected variants removed); g4.dec_mma default 1,
  g4.dec_mma_splits "512,15,136,60" (from 512 keys; clamp(keys / 136, 15, 60) splits). L1 g4agq confirm (vector /
  MMA, us): 256 36.0 / 34.1 (both the vector kernel: noise), 512 40.2 / 39.0, 1024 56.6 / 50.9, 4096 152.5 / 122.4,
  16384 623.8 / 418.3. vs MLX now 0.43 / 0.29 / 0.22 at 1024 / 4096 / 16384. Tests: 101 green. L2 A/B running.
- L2 A B A B (08:02-08:28, B = g4.dec_mma 0): C=4096 B 68.00 / 67.89, A 66.23 / 67.83 ms (-1.3 %); C=16384 B 76.41 /
  77.42, A 74.07 / 73.89 (-3.8 %). Recorded decode C=4096 66.23 (was 68.56). Model opt tests 5/5.

## 2026-12-17 08:38-08:53 · last measurements, perf work closed (user: perf goals reached)

- Hot decode C=1024 profile (g4prof4, per op): attention_qkv_g4_dec 5.5 ms of ~58 ms kernels, gaps before the 60
  attention ops ~0.5 ms total: folding the combine into the last split (atomic ticket, coherent(device) fence; Apple
  forum threads 771118 / 756663) would gain <= ~1 %. Not built.
- Prefill 512 profile: Q4_0 GEMMs 3.78 of 3.89 s. Counters at 128 rows (gu-plain 5376 x 43008): Q4_0 GEMM F32 (MMA)
  utilization 86.6 %, ALU 89.5 %; plain f16 GEMM of the same shape 87.2 % / 94.4 %: the dequant is ~free, prefill is
  at the MMA roof. L1 per-shape throughput at 128 rows: gateup 8.9, down ~8.4, qkv 8.3, og 8.3, oq 8.0 TF/s.
- Decode GeGLU GEMV counters (cool): ALU limiter 89 %, F32 utilization 33 %, buffer read limiter 73 %, occupancy 21 %.
  `prof-lokinfer lines lk_q40_gemv_ks_4x4s_geglu`: 444 instructions; per K step (16 weights x 8 rows) fma 147, masks
  64, shifts 17, scale load + fma 25, x loads / sum 27 -> ~300 vs a ~208 floor. Idea recorded in docs/models/gemma4.md
  (v32 layout + two-chain decode), not built.
- 08:53: the user read the page and declared the perf goals reached ("no need to improve perf", "stabilize and finish
  the todo"). Perf work stopped; the motivator cron removed; full Mac test suite + final doc sweep.
- 09:23: full Mac test suite green (Catch2 95 passed / 2 skipped, lit 30, pytest 15938 passed / 4009 skipped in 26:43,
  EXIT 0). Port closed.
