# Qwen3-ASR-1.7B, f16, Mac GPU (M2 Max, 30 cores, Apple8)

Current state (2026-11-14): ahead of llama.cpp, MLX, Core AI, Core ML in every Mac GPU case; full dashboard re-record
2026-11-14 14:05-14:50 with today's defaults (entry below). Earlier (2026-11-13): default LM weights f16 [K, N] again (user, 2026-11-13: 12-bit made opt-in, numbers and how
to re-enable in docs/models/qwen3-asr.md "12-bit weights (opt-in)"). With 12-bit (opt-in): decode C = 480 ~9.2-9.4 ms,
~77 % of speed of light: each dependent dispatch pays ~5-7 us of drain + ramp (~200 per step, ~1.2 ms; I4.35;
the LM head reaches 374 GB/s). Prefill 30 s 154 ms (quiet) = 95 % GEMMs at ~7.7 of 10 TF/s, compute-bound. Encode 0.26 ms per
decode call (overlapped). Tuned settings: models/qwen3_asr/runtime_options.json "mac-gpu".
Kernel-level history: kernel-decode-attention.md, kernel-prefill-attention.md, kernel-w12-gemm-gemv.md; runtime:
runtime-gpu.md.

## 2026-11-11 · split SwiGLU at small row counts · kept (rule)
- Idea: llama.cpp's per-op profile showed its unfused gate / up / SwiGLU (11.9 ms) beating our fused SwiGLU GEMM
  (18.3 ms) on prefill 2 s: the fused GEMM has too few threadgroups at <= 50 rows.
- Method: `f16.swiglu_split` (plain GEMM over 2N rows, float scratch, elementwise SwiGLU); LM layer + in-model GPU busy.
- Result: 33 / 50 rows -6.4 / -5.6 %, prefill 2 s -4.2 %; >= 83 rows +-1 %.
- Decision: rule `rows<=50:split; *:fused`. Refs: I4.13.

## 2026-11-11 · direct 12-bit GEMM vs unpack + f16 GEMM path rule · kept (rule)
- Method: corrections after the K loop + BK 64; LM layer sweep, prefill 2 s overhead --ab.
- Result: direct wins up to ~50 rows (33 rows -9.2 %, 50 rows -6.6 %), unpack from 64 rows; prefill 2 s -10.5 %.
- Decision: `f16.w12_path rows<=50:direct; *:unpack`. Retry the threshold only in-model (see 2026-11-12 entry).

## 2026-11-12 · direct path up to 150 rows (with the register prefetch) · reverted
- Result: in-model prefill 5 / 10 s GPU busy +7.3 / +14.6 % although the one-layer workload said it would win.
- Decision: path rules are decided in-model only. Refs: I4.24, kernel-w12-gemm-gemv.md.

## 2026-11-13 · head-major KV layout (decode attention) · closed, no gain
- Result: within noise at C = 480 / 4096 / 15600. Details: kernel-decode-attention.md.

## 2026-11-13 · lossless KV compression (exponent coding) · bounded, not built
- Idea: GAAC / SplitZip get 1.3-1.4x on bf16 KV by coding the exponent.
- Method: real KV after prefill of s111 (1473 tokens), per-layer exponent histograms (scratch kvstats.py).
- Result: f16 exponent entropy K 3.03 / V 2.65 bits, mantissa 9.97 / 10; GAAC-style 1.11x; zlib byte planes
  1.13-1.16x -> <= ~4 % per decode step, only at C ~ 15600.
- Decision: parked; retry only with bf16 KV or much longer contexts. 8-bit KV (lossy) declined by the user.

## 2026-11-13 · whole-MLP kernel / prefill rope + KV write + attention fusion · bounded, not built
- Result: prefill 30 s is 95 % GEMMs; MLP intermediate round trip <= 0.5 %, qknorm_rope_kv 0.3 % of the call.
- Refs: I4.4, guide-details MLP / attention sections.

## 2026-11-13 · keep-alive heartbeat vs Kokoro / GPT-2 goals · no regression
- Result: GPT-2 decode P=512 keep-alive 180 vs 0: 2.027 / 2.034 vs 2.033 / 2.027 ms (recorded 2.06); Kokoro app59f
  49.05 (49.12); GPT-2 prefill T=128 4.66 (5.25).

## 2026-11-13 · f16 accumulators in the steel f16 GEMMs (`f16.gemm_acc16`) · opt-in, off
- Idea: metal-flash-attention keeps f16 accumulators for all-f16 GEMMs (~14 % faster on our shapes, I4.7).
- Method: `_a16` variants (AccumType half), alternating x2 per case, then the Qwen model tests forced on.
- Result: prefill 30 s -13 / -8 %, 300 s -12 / -9.5 %; transcripts 13 / 13 = golden, s300 argmax kept; encoder RMS
  error 15-40x torch f16's, s300 logits 10-40x; kernel K = 6144: 0.16 abs error on a 2.78 output.
- Decision: fails the accuracy contract -> off by default; user (2026-11-13): keep it off, available as an option.
- Refs: I4.30, kernels/gpu/f16_fused.metal LKO_GEMM_A16.

## 2026-11-13 · daytime dashboard re-record · kept, 3 rows to redo
- Result vs previous runs: most rows -3 to -15 %; prefill 5 / 10 / 30 s +5-13 % and some decode rows +-10 % (load
  ~3.5, other GPU users: prefill 30 s 186 ms vs 154 an hour earlier).
- Decision: re-run prefill 5 / 10 / 30 s on a quiet machine.

## 2026-11-13 · quiet re-record of prefill 5 / 10 / 30 s · done
- Result: 50.1 / 71.4 / 157.2 ms (previous 55.5 / 83.6 / 164.3; the 14:01 busy run had 60.2 / 88.1 / 185.9). A first
  30 s run at 14:52 gave 170.6 ms: re-ran once, 157.2 (min 154.7) recorded.

## 2026-11-13 · init time: residency at load (`gpu.resident_at_load`, default on) · kept
- Result: decode first call after load 293-314 -> 48-49 ms, load 58-62 -> 304-318 ms (sum unchanged): the 2.6 GB of
  weights are wired at load (per byte, ~240 ms). ~27 ms per-process first-call cost left (I4.39). Details: runtime-gpu.md.

## 2026-11-13 · graph-break audit (I4.36) · nothing to fix
- Encoder / prefill / decode final IR: one GPU segment each; the encoder's dim.read reads the audio-length input at the
  start (not a break).

## 2026-11-13 · memory: unpack scratch 0 rows at decode, exact arenas (I4.33) · kept
- Decode plan 48 -> 0.27 MiB (arena 80 -> 0.4 MB), prefill arena 88 -> 56 MB; times unchanged. Details: runtime-gpu.md.

## 2026-11-13 · multi-entry (encoder + generate sharing an arena) (I4.32) · bounded, phase 3
- Arenas: encoder 4.5 MB (30 s) / 48 MB (300 s), generate 56 MB -> sharing saves <= ~56 MB (~2 % of ~2.7 GB), no time.
- Decision: build with the phase-3 SpeechToText API (compile_multi `encode` + `generate`).

## 2026-11-13 · first call after load (I4.39) · explained, warm-up in phase 3
- Fresh process, 0.4 s after load: first call 66-73 ms = driver wiring ~1.06 GiB of driver-internal memory at submit
  (trace), GPU work 18 ms. A throwaway C = 1 call at load (48-53 ms) makes the first real call 12 ms. Details:
  runtime-gpu.md.

## 2026-11-13 · 12-bit weights made opt-in (user decision) · default back to f16 [K, N]
- User: "disable them for now and put them behind an option". build_generate's default is "kn" on every device;
  `lm_weights="w12"` or `LOKINFER_QWEN_W12=1` re-enables. What 12-bit gave: decode Mac −15 %, iPhone 33.3 -> 26.7 ms
  (−19.9 %); e2e Mac −6.5..−12.6 %, iPhone −17 / −20 %; prefill +5-20 % Mac / +26-56 % iPhone; LM 2.8 -> 2.0 GB.
  Details: docs/models/qwen3-asr.md "12-bit weights (opt-in)".

## 2026-11-13 · dashboard re-recorded with the f16 default (I4.47)
- Mac GPU fused rows (30): decode 12-14 ms (1200 s: 21.0), prefill 30 s 185 ms, e2e 5 / 30 / 300 s 312 / 1341 / 15270 ms,
  30 min 135.8 s. 12-bit opt-in rows kept here only for comparison (docs/models/qwen3-asr.md table).

## 2026-11-13 · beat llama.cpp f16 Metal on every case (I4.48, user goal) · decode / e2e won, short prefill in progress
- Method: interleaved rounds of bench_qwen3asr_baselines.py (llama.cpp Metal) and bench_qwen3asr.py (same protocol),
  median of rounds + best call; llama.cpp graph debug (GGML_METAL_GRAPH_DEBUG: 536 dispatches per decode step, 142
  concurrent, only rms+mul fused); per-kernel microbenchmarks vs llama's own kernels (kernel-f16-gemv-gemm.md).
- Changes (defaults now): LM weights [N, K] on the GPU, f16.gemv_nk = ks8x1 (mac-gpu), last-layer row pruning
  (llama's qwen3 graph does it: o / MLP of the last layer on the last row only; -2..-4 % prefill; KV / argmax identical).
- Result (3 rounds): decode 2 / 5 / 10 / 30 s -7.1 / -7.7 / -12.5 / -3.0 % (median), e2e 5 / 30 s -15.8 / -15.3 %,
  prefill 10 / 30 s -0.3 / -1.3 %, prefill 2 / 5 s +6.9 / -10.2 % (best call +3.8 / +5.3 %).
- Also found: the M2 Max GPU slows ~14 % after ~1.6 s of sustained load (raw Swift GEMM loop, no runtime), so case
  order / heat moves medians; compare interleaved rounds only.
- Next: split SwiGLU on the nk path (fixed, to measure), swizzle 0, then re-run the A/B.

## 2026-11-13 · cooled A/B vs llama.cpp (I4.48) · every measured case won
- Method: LOKINFER_BENCH_COOL_S=8 in both harnesses, 3 interleaved rounds, defaults (nk + ks8x1 + prune_last + nk
  split SwiGLU).
- Result: decode -12..-14 % (median), prefill 2-30 s -5..-10 %, e2e 5 / 30 s -21 %; best calls -4..-21 %.
- Next: encoder + 60-300 s cases (running), prefill attention threadgroup count at small T (f16.attn_prefill_nsg).

- 2026-11-14 · Mac check of gpu.early_commit 16 (I4.50): decode C = 357 / 764 / 1882 / 4860, 3 rounds: -0.4..+0.4 % (commit growth 4 already keeps the Mac GPU fed) -> Mac unchanged.

## 2026-11-14 · I4.56 re-tune: prefill steel tiles / split-K with f16 weights + cool-down · defaults confirmed
- Why: the tile / split-K choices dated from the w12 era or runs without the cool-down (sustained-load slowdown).
  Candidates included MLX's M2 Max (devc 'd') choice for f16 NT at large sizes, 64x64x16 with 1x2 / 2x2 simdgroups
  (mlx/backend/metal/matmul.cpp GEMM_TPARAM_MACRO).
- Method: bench/llama_compare/setting_ab.sh, one process per variant, 2 interleaved rounds, 8 s idle per size, prefill
  T = 50 / 90 / 149 / 401 / 2048 (random inputs), median / best call.
- Result vs base (32x32x32_2x2 small, 64x64x32_2x2 big, split-K target 1024): small 32x32x16 -1.1..+4.8 %, 32x64x16
  +1.4..+5.1 %, 64x32x32 +0.6..+6.4 %, 64x64x16_2x2 +5..+13 %; big 64x64x16 -0.2..+7 %; split-K off +1.1..+4.1 %,
  target 2048 -0.3..+3 %. T = 2048 medians drift (sustained load: best calls all 713 ms, tie).
- Decision: no change; every current default is best or within noise. Retry only after a kernel change to the steel
  GEMM (tiles were measured on the shipping kernel).

## 2026-11-14 · I4.60e Apple Core AI (closed-source, GPU) as a baseline · lokinfer ahead everywhere
- Method: Apple's coreai-models exporter (f16, no compression), Apple's llm-benchmark (sequential + pipelined
  engines), 3 trials, 8 s idle per size; correctness: greedy tokens = torch on 2 prompts; GPU-only checked in
  Instruments. Details: docs/impl-notes/research-core-ai.md section 6.
- Result: decode ours 9.85-11.60 ms vs Core AI 14.3-16.4 (sequential) / 11.4-14.5 (pipelined, 3 steps in flight);
  prefill ours -12..-42 % vs the better Core AI engine. Rows on results.html ("Core AI", "Core AI pipelined").
- Note for later: Core AI's pipelined engine gains 20-25 % over its own sequential steps by keeping 3 steps in flight
  with a device-side argmax: the phase-3 E2E pipelining idea (guide: out of scope for the forward-pass benchmark).

## 2026-11-14 · I4.55 / I4.56 decode: kernel-removal bounds + settings re-check (f16, cool-down) · defaults confirmed
- Method: setting_ab.sh decode C = 58 / 480 / 1882 / 4860 (the 2 / 30 / 111 / 300 s cases' final contexts), 2 rounds,
  one process per variant; bounds with LOKINFER_DEBUG_SKIP_KERNELS (timing-only, wrong results).
- Settings vs base (9.82 / 10.01 / 10.59 / 11.58 ms): commit growth off +2.5..+5.2 %, NE = 4 attention +0.2..+1.6 %,
  4-simdgroup attention + 64 keys / split +0.1..+1.7 % -> all defaults kept.
- Bounds: no attention combine dispatch -1.1 / -1.4 / -2.9 / -3.0 % (grows with the split count); no attention at
  all -3.2 / -4.5 / -10.1 / -18.0 %; no LM head -13.6..-15.6 % (622 MB of f16 weights per step at ~400 GB/s:
  a bandwidth floor, nothing to gain losslessly).
- Decision: the only removable dispatch worth > 1 % is the combine at C >= 1882 (<= 3 %); the earlier "last split
  merges" fusion measured 0 % (I2.12: fence + atomic cost what it saved). Retry only with a design that needs no
  device-wide fence (e.g. splits small enough to keep one threadgroup per head at C <= 2048).

## 2026-11-14 · I4.60c Apple Core ML (GPU) as a baseline · lokinfer ahead everywhere
- Stateful fp16 Core ML program of the LM (KV cache as states, fused SDPA), CPU_AND_GPU, Python predict.
- Decode 14.1-34.2 ms (ours 9.85-11.60), prefill 61.2..1638 ms (ours 26.7..1529): closest at prefill 111 / 300 s
  (ours -10.7 / -6.6 %). Rows "Core ML". Apple's whole closed GPU stack (MPS, MPSGraph, Core AI, Core ML) is now
  measured on the Mac: the only loss left is MPSGraph's raw GEMM at M = 2048 (kernel-f16-gemv-gemm.md).

## 2026-11-14 · I4.56 new Mac defaults: per-graph steel tile threshold + encoder CNN batch · kept
- Graph-scoped runtime options (models/qwen3_asr/model.py graph_options, "encoder:" keys) because the encoder and the
  LM prefill disagree: encoder GEMMs (>= 2048 rows) are faster on the 32x32 tile, the LM's 2048-row chunks on 64x64.
- mac-gpu: f16.steel_big_min_rows 1536 (LM), encoder:f16.steel_big_min_rows 1000000 (always 32x32),
  encoder:f16.cnn_batch 16.
- Confirmed with case_ab (bench_qwen3asr.py cases, one process per variant, 3 rounds, cooled) vs the old settings:
  enc 30 / 111 s -4.9 / -6.3 %, prefill 111 s -5.0 % (median and best call), prefill 300 s / e2e 30 / 111 s within
  +-0.5 %. A first try with the LM threshold at 2048 made prefill 300 s's 1872-row chunk use 32x32: best call -1.9 %
  but median +5 % under sustained load -> 1536.

## 2026-11-14 · I3.8 full Mac GPU re-record with today's defaults (per-graph tiles, cnn16) · recorded
- Method: bench_qwen3asr.py --device gpu --variant opt --record, LOKINFER_BENCH_COOL_S=8, caffeinate, bigmodel + macbench
  locks, 30 cases (load1 3.85 at the start).
- Result: enc 2 / 30 / 300 / 1200 s 8.24 / 47.65 / 447.05 / 2155.5 ms; prefill 2 / 30 / 111 / 300 s 26.69 / 136.91 / 500.79 /
  1528.75 ms; decode 2 / 300 / 1200 s 9.84 / 11.62 / 16.42 ms; e2e 5 / 30 / 111 / 300 s / 30 min 254.1 / 1006.5 / 5929 /
  15247 / 114412 ms. e2e 1200 s 96.2 s (prior 91.3 s) not golden at token 763 of 3969: known since 2026-11-05 (kn too),
  not a regression; s300's token-48 near-tie as documented.
