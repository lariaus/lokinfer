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

## 2026-11-15 · P3 / P4 (phase3-perf-ideas.md): the "encoder cliff" is the GPU clock, not a kernel · P3 closed, P4 sized
- Audit claim: encoder 30 s 49.5 ms -> 60 s 164.8 ms (3.3x for 2x the audio). SpeechToText per-stage timings, warm,
  interleaved s5 / s30 / s60 / s111 (median of 5): encoder 24.8 / 72.8 / 163.6 / 302.8 ms, prefill 63.8 / 206.3 /
  384.5 / 618.1 ms: ~linear from 30 s up (windowed attention, 104 rows), no cliff; but every stage ~1.5x the isolated
  graph numbers.
- Isolated encoder graph (Python, s30): 51.4 ms back to back, 51.6-53.3 ms after 2-500 ms of host sleep, 51.9 after
  80 short decode steps: not idle, not executable switching.
- SpeechToText s30 by what came before it (median of 5): back to back after an s30 call: encoder 49.0 / prefill 138.5
  / 10.17 ms per step / total 998.7; after a 3 s rest: 64.9 / 138.1 / 10.35 / 1029.8; right after an s111 call (~5 s of
  bandwidth-bound decode): **93.1 / 230.4** / 10.30 / 1146.3; s111 then 3 s rest: 63.5 / 138.7 / 10.44 / 1034.6.
- Reading (DVFS, consistent with the Asahi power tables: utilization-driven clock, research notes): a long decode
  leaves the GPU at a low clock for a while, so the next compute-bound work (encoder, prefill) runs up to 1.7x slower;
  after an idle second the first ~tens of ms are slow (encoder +15 ms). Decode itself (bandwidth-bound) barely moves.
- Consequences: (1) P3 closed: no kernel cliff. (2) The app's real pattern (user speaks = GPU idle, then transcribe)
  pays the idle ramp: ~15 ms at 30 s (1.5 %), ~11 ms of ~300 ms at 5 s (3-4 %): P4 (c) bounded pre-warm on an explicit
  prepare() is worth ~that, needs an API addition. (3) Multi-pass (split) audio pays the post-decode slow state on
  every later pass's encoder + prefill: ~+90 ms per pass at 30 s-scale passes. (4) Benchmarks: bench_e2e's timed
  repeats of long cases run each call right after the previous call's long decode, so their encoder + prefill are
  inflated vs real use; every engine shares that, but keep it in mind when reading stage splits.

## 2026-11-15 · P5 pipelined greedy decode (token stays on the GPU, one step queued ahead) · built, kept OPT-IN
- Research: the round-1 / round-2 decode notes (MLX async_eval + MAX_ACTIVE_TASKS = 10, Metal 4 commit:count:,
  transcribe.cpp / llama.cpp / WebGPU studies: nobody pipelines LLM-ASR decode; Core AI's pipelined loop gave 20-25 %
  on its own slower loop). phase3-perf-ideas.md P5.
- Built: argmax_f32_gpu (torch's rule: NaN max, first index on ties; one 1024-thread threadgroup), embedding_dev_f16_gpu
  (ids read by the GPU only), build_generate(token_io=True) = the decode-step graph (144 GPU kernels, no CPU work, no
  sync; exported as "decode.gpu", same weight blobs), Executable::runAsync / wait (commit without the final wait;
  GPU-memory inputs / outputs only), SpeechToText ring of 4 token + 4 position slots, one step queued ahead, no
  queue-ahead after a sentence-final token (EOS usually follows; a queued step can't be cancelled), a still-running
  step waited for at the next call / destruction. Tokens identical to the synchronous loop on every clip tried
  (test_pipelined_decode_same_tokens; A/B s2..s60).
- A/B (Mac M2 Max, one process per variant, warm, median of 7):
  - back to back (bench_e2e's pattern): s2 -0.8 %, s5 +13.3 %, s10 +11.2 %, s30 +6.4 %, s60 +5.0 % (worse). Decode
    per step -1..-3 % (s30 10.26 -> 10.18; early commit off in the pipelined call 10.02), but the NEXT call's encoder
    + prefill run ~1.8x slower (s30 49.1 / 138.3 -> 93.3 / 255.2 ms): the same slow GPU state as after a 111 s
    synchronous decode (P3 entry), reached here after 0.8 s of decode without host gaps.
  - 1 s idle before each call (the app's pattern): s5 267.7 -> 254.6 ms (-4.9 %), s30 1014.1 -> 996.2 (-1.8 %);
    0.2 s idle: s5 -1 %, s30 +3.7 % (the slow state outlasts 0.2 s).
  - variants: early commit off / 4 in-flight slots: decode -0.2..-2 %, the next-call slowdown unchanged; a host gap
    every 2 / 4 / 8 steps does not prevent it either.
- Decision (mine, best E2E): the pipelined loop is OPT-IN (LOKINFER_STT_PIPELINE=1; off: the decode graph is not even
  loaded). The decode gain on the Mac is small (the 0.4-0.7 ms per-step idle was already mostly hidden by early
  commit) and gaps in the decode keep the GPU in a faster state for the next compute-bound work. Retry: on the iPhone
  (2.4-3.4 ms idle per step, 7-10 %) when the phone is back; after P4 explains the clock behavior (powermetrics GPU
  frequency / residency per phase needs sudo).
- Lesson: a pipeline that removes GPU idle can lower the GPU clock for what follows; measure the whole call and the
  next one, not only the per-step time.
- Follow-up 2026-11-15 11:03-11:08 (Mac cool, thermal pressure nominal; powermetrics now usable without a password:
  /etc/sudoers.d/powermetrics, user): GPU clock probe (powermetrics gpu_power every 50 ms, s30 back to back x 6):
  decode runs at the maximum 1398 MHz, 100 % busy, in both modes; that run: sync 985-993 ms (encoder 48 / prefill
  137), pipelined 974-985 ms (48 / 137): -1.1 %, no slow next call. But the same A/B in other harness orders
  (pipe_ab s2..s60, 2 rounds) again gave pipelined +3..+15 % with the next call's encoder / prefill slow, and in one run
  the synchronous loop showed the slow state too (s30 encoder 65.6 / prefill 210). So the slow state is not caused by
  pipelining alone; it depends on the recent GPU history in a way not pinned down yet (powermetrics' timestamps are
  1 s granular: per-stage attribution needs sample-index alignment or os_signposts, P10 tools). P5 stays opt-in; the
  clock behavior is P4's open question.
- Explained 2026-11-15 11:20 (powermetrics gpu_power every 25 ms, samples aligned by cumulative elapsed time):
  s30 normal: encoder 48 ms / prefill 137 / decode 798 at 1398 MHz. Right after an s111 call (decode 4.3 s at ~1347
  MHz): s30 encoder 68 ms @ 1113 MHz, prefill 205 @ 1340, decode 799 @ 1204; the next s30: 60 @ 1036, 211 @ 1183,
  807 @ 1157; after 1 s idle: 55 / 137 at 1398 MHz, decode 797 @ 1041 MHz. = the GPU power budget: a few seconds of
  sustained load step the clock down for several seconds; compute-bound stages slow with it, decode (memory-bound)
  does not. The pipelined decode (no idle) spends the budget sooner -> its back-to-back regressions. Retry ideas:
  P12 (less decode power), a pre-warm only after idle.

## 2026-11-15 · P11 certified LM head on the Mac · built, neutral (kept: the iPhone gains)
- First screen kernel: 2.15 ms vs dense 1.83 (12 scalar code loads + 64 x loads per row per lane). Rewrite (x group in
  registers, 3 x 16-byte code loads, 8 rows per simdgroup): 1.25 vs 1.82 fresh, but 1.81 vs 1.79 after 6 s of
  sustained calls: the bit unpack is ALU-bound and the decode's GPU clock is lower (P4), the dense head is memory-bound.
  In-model interleaved A/B (both engines in one process, alternating calls): E2E -3.0 / +1.9 / -0.5 / +2.5 / -0.9 % at
  2 / 5 / 10 / 30 / 60 s, per step -2.1..+1.8 %: neutral. Lesson: compare kernels under the sustained decode clock,
  not only fresh. Retry: an 8-bit screen (P11b).
- 2026-11-15 P11b (8-bit char4 screen, codes 311 MB): microbench head + argmax, dense / 6-bit / 8-bit: fresh 1.83 /
  1.24 / 1.68 ms, after 6 s of sustained load 1.74 / 1.33 / 1.78 ms. 8-bit no better than dense (33 % more bytes than
  6-bit, the int8 -> float conversions cost about what the 6-bit unpack does): dropped, code removed. Note the 6-bit
  screen won under sustained load in this run (earlier run: neutral): the clock state varies between runs.

## 2026-12-07 · v0.0.3 full test step 4: "regression" vs v0.0.2 = machine state, not code
- Recorded rows (idle Mac, full bench) were x1.05-1.33 vs the v0.0.2 tag on every row.
- Full bench of the v0.0.2 TAG build today (same script, unrecorded): x1.05-1.42 vs its own tag values -> as slow.
- Same session, next right after: next / v0.0.2 geomean x0.999 over 30 rows (decode x0.77-1.09 noise; prefill x1.03-1.14).
- Interleaved ABBA, 4 rounds (medians, ms): prefill 10s 57.80 / 58.65 (x1.015), 30s 176.36 / 170.33 (x0.966), 60s
  330.50 / 326.92 (x0.989), enc 30s 59.87 / 60.88 (x1.017), enc 300s 584.49 / 606.23 (x1.037). Spread within one build
  is larger (prefill 30s 141-185 ms); round 1 of both builds sits at the tag value (141 / 147 vs 137) -> the Mac now
  slows under sustained load; no code regression to fix. Sources read first: metalSPARSE arXiv 2611.14545 (residency /
  working set), Apple residency-set docs, 'The Gap Is the Loop' (NeurIPS 2026, background bandwidth contention).

### 2026-12-07 (later): basic prefill 1200s GPU timeout, measured

- One basic GQA attention dispatch (16 q / 8 kv heads, hd 128, 14k keys): 38 ms at 64 rows, 104 ms at 256, 851 ms at
  2048. No single dispatch is near a watchdog limit once attention is split into 256-row blocks.
- Chunk by chunk (no budget, display on, user active): all 8 chunks passed, 7.6 -> 29.5 s each. Each chunk is ONE
  command buffer on the Mac (budget 0), so a 29 s buffer is what macOS times out now and then (MTL error 1 = timeout,
  not MLX #3267's "Impacting Interactivity" code 0xe). Lesson: a pass is not proof here; bound the command buffer.
- Next: the remaining basic cases with LOKINFER_GPU_WORK_BUDGET_GFLOP=100 (~0.3 s buffers at basic speed).
- Budget 100 GFLOP run: STILL 'GPU timeout' in prefill 1200s -> neither short dispatches (row blocks) nor short
  command buffers help. MLX hit the same on long-context SDPA (ml-explore/mlx issue 3302; draft fix PR 3307 = split the
  KEYS and merge partial softmaxes); the AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1 workaround from issue 3267 points at the
  GPU's context store on preemption, i.e. at how long each simdgroup runs, not at buffer length.
- Fix: the basic GQA attention now walks the keys in chunks of 2048, one dispatch per chunk, the online softmax state
  (m, l, acc) per (row, head) in a float scratch [T, Hq * (hd + 2)] (compiler-planned, scratch=1). Row blocks reverted.
  Basic tests 166 / 166. Speed: 2048 rows at 14k keys 851 -> 627 ms (36 / 91 ms at 64 / 256 rows).

### 2026-12-07 11:00: the Mac GPU rows vs v0.0.2 = sustained load, measured

- Full back-to-back fused bench (Mac otherwise quiet, display on): enc 2-30 s at the tag values, then drifting up:
  enc 60 / 111 s x1.16 / 1.19, prefill 2 / 10 / 60 s x1.28 / 1.34 / 1.39 (worse than the 05:37 rows).
- After 60 s idle, alone: prefill 10 s 58.6 ms (tag 56.4, x1.04), prefill 60 s 276 ms (tag 261, x1.06).
- So the gap is the GPU slowing under minutes of back-to-back load at thermal 'nominal', not lokinfer (same-session
  ABBA already gave parity). Protocol for the v0.0.3 rows: one case per process after 60 s idle (as the iPhone's
  cool-down protocol). The v0.0.2 values are each case's best ever recorded in that tag.

### 2026-12-07 13:30: encoder residual GEMMs regressed after the MLX removal; MMA scheduling hints fix most of it

- Same-session ABBA vs the v0.0.2 build: enc 2 s +4 %, e2e 5 s +4 %, decode 1200 s +6 % (real, not machine state).
- Serialized per-kernel profiles (prof-lokinfer --serialize; the unserialized tables overlap kernels, GPU busy 113 %):
  only the two residual GEMMs moved (fc2 + clamp 2.71 -> 3.08 ms x24, out_proj + res 0.83 -> 0.90 ms); GELU / bias
  GEMMs on the same lk_f16o_gemm_32x32 kernel at parity. The residual GEMMs are the N = 1024 ones: 32 threadgroups,
  128 (fc2) K steps each, so the per-step latency of the K loop is exposed; the 96-128-threadgroup GEMMs hide it.
- Tried, no or small effect: load-all-then-apply residual epilogue (-2 %, kept), unchecked epilogue on aligned tiles,
  f16.gemm_aligned 0/1, f16.gemm_own 0/1, f16.gemm_frag16 0/1 (all +-0.5 %), clamped A rows instead of load_safe in
  the K loop (-2 % alone, 0 % with the hints, removed), half2 fragment reads from threadgroup memory (0 %, removed).
- Win: simdgroup_barrier(mem_none) between the A fragment reads, the B fragment reads and the MMAs of each 8-wide K
  step (the scheduling fence MLX's steel MMA also has; own code): fc2 3.01 -> 2.81 ms, out_proj 0.876 -> 0.82 ms
  (v0.0.2 0.83), encoder 2 s serialized e2e 8.77 -> 8.48 ms (v0.0.2 8.33). GEMM-family tests 3333 passed.
- Left: fc2 still +3.5 % (2.81 vs 2.71). Next lever if needed: split-K for the few-threadgroup non-transposed GEMMs
  with bias / residual / clamp in the reduce (32 threadgroups on a 38-core GPU).

### 2026-12-07 13:45: split-K for the encoder's few-threadgroup epilogue GEMMs (f16.steel_splitk_epi)

- The fc2 / out_proj GEMMs at 2 s (M = 26, N = 1024) launch 32 threadgroups on a 38-core GPU. The split-K path existed
  only for [N, K] weights without bias. New: [K, N] weights (lk_f16o_gemm_sk_32x32x32_2x2) and bias / GELU / residual /
  clamp applied in the reduce (lk_f16o_sk_reduce_epi), opt-in f16.steel_splitk_epi.
- ABAB, 20 s idle, target 128 (S = 4 at 2 s): enc 2s 8.75 -> 6.67 ms (-24 %), enc 5s 13.68 -> 12.84 (-6 %);
  enc 10 / 30 s, prefill 2 / 10 s, decode 2 / 30 s, e2e 5 / 30 s within +-1 %. Default for the Mac encoder only
  (encoder:f16.steel_splitk 128 + _epi 1); the LM keeps f16.steel_splitk 1024 on [N, K] weights.

## 2026-12-07 15:00 - decode 1200s vs v0.0.2: knobs, profile, protocol

- Research first: llama.cpp Metal flash_attn_ext_vec (nwg 32, nsg up to 4, interleaved chunks), MLX sdpa_vector 2-pass
  (64 blocks on M2 Max; PR 4077 GQA bundling, PR 4596 4-key unroll), FlashInfer decode (16 B per lane, GQA group per
  KV read). Our kernel already bundles the 2 q heads per KV head (each K / V byte read once) and unrolls 4 keys.
- Split-KV knobs, decode 1200s (C = 19583), one round: base 19.34, kps 512 20.18, kps 1024 19.55, decode_tr 19.22,
  nsg 4 19.62, kps 512 + tr 20.23 ms. No lever (FAILED as a fix).
- Serialized per-kernel profile, decode C = 15600, v002 vs next: attention 5.815 vs 5.873 ms (86 % SOL), swiglu GEMV
  3.678 / 3.724, gemm_add 2.658 / 2.686, lm_head 1.562 / 1.598; e2e 15.70 vs 15.71 ms. The graph did not regress.
- Root cause of the recorded gap: the v0.0.2 rows used LOKINFER_BENCH_COOL_S=8 (8 s idle after the 19.6k-token
  untimed prefill that builds the cache); today's rows did not, so the timed decode ran on a GPU slowed by the
  prefill (bench docstring: M2 Max -15-40 % under sustained load, recovers after ~8 s). Lesson: compare a row only
  with the same protocol as the tag's notes.
- 2026-12-07 16:03 (v0.0.3 T4) decode 10s + enc 1200s, next / v002 ABBA x2 with the tag protocol (COOL_S=8):
  decode 10s next 9.99 / 9.93 / 9.85 / 9.99 vs v002 9.98 / 9.93 / 9.97 / 9.96 ms (parity, both ~x1.009 vs the tag 9.872);
  enc 1200s next 2160 / 2170 / 2190 / 2215 vs v002 2110 / 2159 / 2195 / 2204 ms (parity; both drift up over the run,
  intra-run min ~1780 vs median ~2200 = GPU clock throttling inside the 1200 s encoder). No code regression; enc 1200s
  per-kernel profile queued, then a re-record with more runs.
- 2026-12-07 16:10 enc 1200s serialized per-kernel profile (--iters 5), v002 / next / v002 / next: e2e 2247 / 2274 /
  2330 / 2286 ms. GEMMs within run noise (gelu 448-470, add_clamp 408-428, bias 327-348 ms, same TF/s on both),
  attention 39 ms both. The swing is audio_cnn_opt (one 0.55-0.84 s dispatch): 555 / 839 / 703 / 687 ms = 95 % ->
  63 % of its compute SOL as the GPU heats over back-to-back runs, same kernel on both builds. No code regression;
  the row needs a cool-GPU re-record (tag protocol) or a faster encoder.
- 2026-12-07 16:33 cool re-record (180 s idle, COOL_S=8): decode 10s 9.916 ms (x1.0045 vs the tag 9.872: CLEARED),
  enc 1200s 2184.5 (x1.0135: still > 1 %; min 1787, p10 1987, p90 2194 = the GPU slows within the 7 runs). Next: a
  real encoder speedup. The encoder runs every GEMM on the 32x32 tile (encoder:f16.steel_big_min_rows = 1000000, set
  before v0.0.2, no recorded reason), 7-7.7 TF/s at enc 1200s (M ~ 15.6k rows). Research (this afternoon's pass): MLX's
  steel default on M2 Max is 64x64x16 with 4x4 fragments per simdgroup; bigger tiles = fewer loads per MMA. A/B:
  encoder big tile from 1536 rows vs never, enc 30 / 300 / 1200 s, ABBA x2 cooled, queued after the 8B tests.
- 16:44 encoder 64x64 tile from 1536 rows (ABBA x2, COOL_S=8; arms in order base / big / big / base / base / big ...):
  enc 1200s base 2257 / 2218 / 2241 vs big 1991 / 2006 / 2178 ms (-3..-11 %); enc 300s base 567 (cold first) / 447 / 447
  vs big 507 / 456 / 456 (+2 %); enc 30s base 51.7 (cold) / 47.5 / 47.9 vs big 49.1 / 49.4 / 49.3 (+3 %). The big tile
  wins only on the largest GEMMs (enc 1200s, M ~ 15.6k rows) since the own GEMM core replaced the borrowed one (the
  32x32-everywhere rule dates from 2026-11-14 on the old core). Next: big tile from 8192 rows only, A/B on enc 300s / 1200s.
- 16:54 big tile from 8192 rows (ABBA, COOL_S=8): enc 1200s base 2248 / 2262 / 2306 vs 8192 2052 / 2054 / 2074 ms (-9 %),
  but enc 300s base 446.9 / 446.7 / 446.4 vs 8192 456.8 / 457.1 / 456.9 (+2.3 %, every arm) although its layer GEMMs
  have only ~3900 rows. Cause: the CNN front end's conv2 GEMM (f16.cnn_batch 16 chunks x 25 x 32 = 12800 rows, N = 480,
  K = 4320) crosses 8192 and takes the 64x64 tile; N = 480 is 7.5 64-wide tiles (6 % padding waste), and the conv cost
  scales with audio length just like the layers. Next: threshold 13000 (above conv2, below the 1200 s layers' ~15600);
  every recorded case up to 300 s then keeps exactly the base kernels. Online: Apple MPP guide and the NVIDIA GEMM guide
  both say large tiles pay only once the grid fills the GPU, and tile quantization on a non-multiple N costs extra.
- 17:01 threshold 13000 (ABBA, stopped after 2 arms): enc 300s 447.6 / 465.7 (noisy, min 446.4) = base, but enc 1200s
  2159 / 2185 vs base 2234 ms: misses the gate (tag 2155.5 x 1.01 = 2177); 8192 gave 2052-2079. Part of the 1200 s win
  sits in GEMMs of 8192-13000 rows. New rule instead: f16.steel_big_min_n (big tile only for N >= that), encoder 8192
  rows + N >= 1024 = every encoder layer GEMM (N 1024..4096) but not conv2 (N = 480). A/B running (minn_chain).
- 17:11 f16.steel_big_min_n A/B (ABBA x2, COOL_S=8, a video call running = every arm ~ +1-12 % slower, balanced by the
  order): enc 1200s base 2568 / 2592 / 2567 vs 8192 rows + N >= 1024: 2351 / 2357 / 2312 / 2320 ms (-9..-10 %); enc 300s
  base 451.8 / 450.7 vs 451.2 / 451.0 / 451.0 / 451.4 (same kernels, as designed). WIN -> mac-gpu
  encoder:f16.steel_big_min_rows 8192 + encoder:f16.steel_big_min_n 1024. Tests + re-record (waits for a quiet GPU).
- 18:20 quiet re-record (after a video call ended; 120 s idle per case, phone + mac locks, COOL_S=8): enc 1200s 2057 ms
  (x0.954 vs v0.0.2, FIXED), e2e 1200s 96.37 s (x1.002), e2e 30min 117.84 s (x1.030, runs 113.3-117.8 s: OPEN; 15:56
  record before the encoder rule: 114.1 s). Same-session A/B e2e 30min with / without the encoder rule (ABBA) running.
- 19:49 e2e 30min A/B arm 1 (encoder rule on): 111.87 s (runs 111.6-111.9, x0.978 vs v0.0.2) vs the 117.84 s
  record; run stopped by the user after arm 1, resumed now (old, old, new) + a quiet re-record.
- 20:14 e2e 30min A/B done: rule on 111.87 / 112.03 s, rule off 112.15 / 111.90 s -> the encoder rule is neutral at
  30 min (both ~112 s = x0.978 vs v0.0.2). The 117.84 s record was a slow machine state, not code. Quiet re-record running.

## 2026-12-08 · S3: SpeechToText through the generic text pipeline (lk::text) · kept (neutral)
- Idea: one generation loop for text and audio models (docs/impl-notes/qwen3-asr-e2e-plan.md S3); SpeechToText's GPU
  passes become lk::text requests (chat template, media placeholder, same encoder / generate / decode graphs).
- Method: bench/speech/bench_e2e.py (warm, 7 / 7 / 1 calls, median) in alternating processes, LOKINFER_STT_LEGACY=1
  (the old loop) vs default; two rounds (ABBA, then BABA with s300 first). KV capacity checked separately: lk::text
  at ctx 6656 vs 25600 on s300, 3 runs each, twice.
- Result: s2 109.7 / 110.5 vs 109.8 / 109.9 ms; s30 min 935 / 954 / 961 vs 937 / 942 / 945 ms; s300 13.70 / 14.00 vs
  13.74 / 13.89 s (avg +0.2 %). A first-round s300 of 16.39 s did not reproduce (the warm-up call is always the
  fastest: 12.8-13.2 s, then 13.7-14.0 s: power state). KV capacity: 13.97 s at both 6656 and 25600 (no effect;
  attention kernels are bounded by pos).
- Decision: kept (no regression). Same tokens on every golden clip (2 s - 20 min).
- Refs: tests/python/test_text_audio.py, src/speech/speech_to_text.cpp runPassText, docs/text-pipeline.md.

## 2026-12-08 · S7 first E2E audio rows: lokinfer vs transformers (MPS f16) · measurement only
- Idea: get the first E2E audio rows on the bench harness (cold request to EOS, encoder cache off, forced English)
  before adding the faster engines (llama.cpp mtmd, transcribe.cpp, MLX ports).
- Method: `bench.e2e.run --model qwen3-asr-1.7b --device mac-gpu --engines lokinfer,transformers --quick`
  (1 round, smoke only), ids gate against the S1 / S5 goldens (both engines pass).
- Result (lokinfer / transformers): clip-2s TTFT 36.6 / 93.8 ms, TPOT 8.39 / 12.34 ms, final 113 / 227 ms;
  clip-10s TTFT 79.6 / 157.8, final 278 / 467 ms (RTFx 36.3 / 21.6); ctx-short final 314 / 507; auto-lang 309 / 509.
- Decision: harness works; transformers is the slow baseline (expected). Real competitors next (engines.md ranking).
- Refs: perf/e2e-raw/2026-12-08T18-59-17_qwen3-asr-1.7b_mac-gpu.jsonl, bench/e2e/workers/transformers_asr_worker.py.

## 2026-12-08 · S7 llama.cpp mtmd (b13039) E2E rows · measurement only
- Method: in-process libmtmd worker (bench/e2e/workers/llamacpp/worker.cpp), F16 GGUF + F16 mmproj, flash attention,
  ids gates pass (output ids equal to the reference on all 5 scenarios). Quick run, 1 round, a build ran alongside
  (correctness smoke, not a ranking).
- Result (llama.cpp / lokinfer, ms): clip-2s TTFT 65.0 / 37.1, TPOT 10.5 / 8.5, final 161 / 115; clip-10s TTFT 138 /
  80, final 389 / 285; ctx-short 159 / 112, final 410 / 316; tts-dictation TTFT 217 / 123, final 974 / 726.
  llama.cpp stages (ctx-short): mel + encoder 118 ms (one encode + prefill per 8 s window), prefill 27 ms; lokinfer:
  front end 1.2, encoder 21.9, prefill 88.5 ms (prefill = the whole prompt incl. 130 audio rows + context).
- Decision: lokinfer's encoder is 5x faster; its prefill row (88 ms for ~225 tokens incl. context) is the stage to
  look at in L1 / L2 (llama.cpp's text-only prefill is 27 ms there, but its audio rows are prefilled inside "encoder").

## 2026-12-08 · S7 transcribe.cpp + mlx-qwen3-asr E2E rows · measurement only
- Method: quick gate run (1 round, builds ran alongside: smoke, not a ranking), both pass ids gates on 5 scenarios.
- Result TTFT / TPOT / final (ms): transcribe.cpp clip-2s 83.6 / 13.2 / 189, clip-10s 150 / 12.4 / 411, ctx-short
  199 / 12.6 / 464, tts-dictation 266 / 12.7 / 1052; mlx-qwen3-asr clip-2s 50.6 / 13.7 / 160, clip-10s 109 / 13.9 /
  400, ctx-short 134 / 13.7 / 422, tts-dictation 148 / 14.6 / 1053. lokinfer: 37.1 / 8.5 / 115, 80 / 9.3 / 285,
  112 / 9.3 / 316, 123 / 9.6 / 726.
- Decision: no competitor reaches lokinfer's TPOT (9 ms vs 10.5-14.6); the closest TTFT is mlx-qwen3-asr (GPU mel +
  windowed encoder) at 1.36x on clip-2s, 1.20x on tts-dictation: TTFT on longer clips is where the margin is thinnest.

### 2026-12-08 20:45 S7 mlx-audio (Python) baseline
- mlx-audio 0.6.4 gates pass on 4 / 5 scenarios; ctx-short rejected (prompt template differs: "{ctx}\n"). Decode is MLX's best TPOT so far (9.9-11.2 ms) but still behind lokinfer (8.5 ms); its TTFT (97-206 ms) is 2-2.6x ours. Lesson: the strongest decode competitor on Mac is mlx-audio, the strongest TTFT competitor is mlx-qwen3-asr: both targets for S12.

### 2026-12-08 21:15 S7 CrispASR baseline
- CrispASR (ggml, F16) passes the gates but is the slowest engine: TPOT 17-27 ms vs lokinfer 8.5 ms. Its per-step cost grows with the output because every step returns the full 152k-vocab F32 logits to the host (argmax + softmax on the CPU). Lesson for us: keep argmax on the GPU (we do); nothing to adopt.

### 2026-12-08 21:45 S7 long clips + memory
- Two engines with full-attention encoders (transcribe.cpp, CrispASR default) produce different transcripts from clip-30s on (first diff at token 48, margin 0.21): full attention over > 8 s is not the reference model. Fast-looking long-clip numbers from such engines are for a different computation; only gate-passing rows go on the page.
- Memory (orchestrator-sampled phys_footprint): lokinfer 132 MB at clip-30s vs CrispASR 5.1 GB, transcribe.cpp 0.63 GB. lokinfer's weights are file-mapped (clean pages, resident only), so the resident column is the comparable one for weights; footprint is the iOS jetsam number.

### 2026-12-08 22:45 S7 record lead: long-context decode
- llama.cpp clip-20min TPOT 20.5-23.7 ms vs ours 23.1 ms (round 1); TTFT we lead (14.9 vs 22.3 s). Our TPOT 8.5 ms at C ~ 60 -> 15.4 ms at C ~ 4.9k -> 23 ms at C ~ 19k. Attention alone (kernel-decode-attention.md: 204 us / layer at C = 15600) explains ~ 5.7 ms of the ~ 14.5 ms growth: the rest is O(context) work outside that kernel. Next (S10/S11, quiet Mac): prof-lokinfer on a decode step at C = 19k.

### 2026-12-08 21:13 S7 record vs mlx-qwen3-asr: TTFT gap is mid-size prefill
- Session 20-54-37 (2 x 3, quiet Mac apart from one editable-install rebuild at a round-2 load): lokinfer leads TPOT on 11 / 11 (clip-2s 8.20 vs 12.99 ms) and time-to-final on 11 / 11, but TTFT only on 6 / 11. Losses: clip-30s 301.8 vs 248.2 ms, tts-dictation 216.2 vs 173.1, clip-2min 853.6 vs 840.2. Ties: ctx-long 556.8 vs 554.2, ctx-short 164.6 vs 165.9.
- Stage split: prefill is most of the gap (clip-30s 216 vs 175 ms for ~400 rows; tts-dictation 151 vs 120 ms for ~250 rows; at 1150 rows (ctx-long) we are level at 542 vs 538 ms). The encoder is second (clip-30s 79.5 vs 67.4 ms over 4 windows). Our prefill runs ~0.5 ms / row flat from 150 to 400 rows. A 1.4 TFLOP prefill at the f16 rate is ~0.1 s, so the mid-M GEMMs are underused: profile clip-30s's prefill and encoder in S10 before touching any kernel.
- Lesson: the bench imports the editable install, so C++ edits during a record chain recompile inside it. No C++ edits until the chain ends.

### 2026-12-08 21:31 S7 record vs mlx-audio: ahead everywhere, clip-30s TTFT thin
- Session 21-13-16: lokinfer #1 on final 9 / 9 and TTFT 9 / 9 of the comparable cards, TPOT 8 / 9 + a tie at clip-5min
  (12.86 vs 12.87 ms). ctx-short / ctx-long rejected by the prompt-ids gate (mlx-audio renders its own context prompt).
- Thin: clip-30s TTFT 308 vs 314 ms (+-9): the same mid-size prefill + 4-window encoder as the mlx-qwen3-asr gap
  (S10 leads), so the S10 work covers both.
- Run-to-run: our clip-30s TTFT 302 (20-54-37) vs 308 ms here, clip-20min 13.1 vs 12.9 s: stable within the spread.

### 2026-12-08 21:48 S7 record vs mlx-audio-swift: #1 on every card
- Session 2026-12-08T21-30-41: lokinfer #1 on TTFT, TPOT and final, 11 / 11 each. Thinnest: clip-30s TTFT 311 vs 329 ms (+-5);
  clip-20min final 82.2 vs 97.1 s, TPOT 17.6 vs 20.9 ms. Our clip-30s TTFT across the three sessions: 302 / 308 / 312 ms.

### 2026-12-08 22:07 S7 record vs transformers (MPS f16): #1 on every card
- Session 2026-12-08T21-47-48: lokinfer #1 on TTFT, TPOT and final, 11 / 11 each. Closest: clip-2min TTFT 829 vs 1014 ms;
  clip-20min final 81.5 vs 149.7 s (TPOT 17.5 vs 33.8 ms). Our clip-30s TTFT this session: 288 ms (+-32).

### 2026-12-08 22:14 S7 record vs transcribe.cpp: #1 on every card; a state effect on TTFT
- Session 2026-12-08T22-07-14 (7 scenarios <= 17.6 s): lokinfer #1 on TTFT, TPOT and final, 7 / 7 each (clip-2s TTFT 39.6 vs 59.5 ms).
- Same requests, different sessions: tts-dictation TTFT 127 ms here vs 194-216 ms in the sessions that also run
  clip-2min / 5min / 20min; ctx-short 115 vs 134-141 ms. Nothing changed in lokinfer between them, so ~70 ms of the
  tts-dictation TTFT is machine / GPU state left by the long clips (heat, clocks), the S10 per-request-cost lead.
  The mlx-qwen3-asr comparison (where we lost tts-dictation 216 vs 173) was in a long-clip session: S10 measures this
  first (idle-gap / overhead / --power), before any kernel change.

### 2026-12-08 22:35 S7 record vs CrispASR: #1 on every comparable card
- Session 2026-12-08T22-14-24: lokinfer #1 on TTFT, TPOT and final, 9 / 9 each (ctx-long rejected: CrispASR's prompt differs at
  token 10 with a context; no clip-20min). CrispASR TPOT grows 16.8 -> 228 ms with the clip (host logits copy +
  argmax per step), clip-5min final 218.7 vs our 13.4 s.

### 2026-12-08 22:52 S7 re-record vs llama.cpp: #1 on 11 / 11 cards
- Session 2026-12-08T22-34-56: lokinfer #1 on TTFT, TPOT and final on all 11 scenarios. Tightest margin is long-context decode
  (clip-20min TPOT 17.6 vs 19.8 ms, -11 %); TTFT 1.5-1.9x everywhere. tts-dictation TTFT spread is ours
  (178 +- 57 ms, rounds 206 / 149): the per-request GPU-state cost tracked in S10.

### 2026-12-09 02:22 S8 streaming lever A/B (run.py live, 1x)
- Window reuse is the lever: live-2min update p50 551 -> 276 ms, finalize 1018 -> 405 ms; incremental mel and
  pipeline_depth 1 neutral. Max update 821 ms = the mel-clamp-raise update: S10 lead.

## 2026-12-09 09:38: S10 TTFT vs mlx-qwen3-asr is a power-budget effect
- Record losses (clip-30s 271.5 vs 248.2, tts-dictation 177.6 vs 173.1 ms) are round medians over noisy calls: ours
  222-309 ms on identical input, mlx 241-249 (its rep 0 = shape compile, hidden by the median).
- prof-lokinfer power, 10 back-to-back clip-30s: ours 188-195 ms for calls 1-6 then 228-274; mlx steady 238-249.
  Busy GPU: ours 26.5 W / 1356 MHz, mlx 13.3 W / 1381 MHz.
- Per stage (tts-dictation x 25): prefill-only 123 ms steady at 37 W / 1396 MHz; full requests (decode-dominated)
  22 W, clock 1396 -> 1237 MHz, request 700 -> 770 ms. Decode J / token ~ mlx's (0.20 vs 0.18): faster, not wasteful.
- Conclusion: a prefill that follows our fast decode runs at a sagged clock. Lever = prefill energy per request (GEMMs
  at M 250-400, encoder windows); score kernel candidates in J as well as ms.

## 2026-12-09 09:52-10:01: prefill tile screen + mid-M research
- Runtime-option screen (prefill-only, 25 calls under prof-lokinfer power): base 126 ms / 38.8 W; steel_big_min_rows=256
  124 / 38.3; + swiglu_il 64x64x32_2x2 125 / 37.4; il only 122 / 38.1. Noise-level: no option fixes the TTFT losers.
- Research (s10-prefill-mid-m.md pass 2): MLX uses split-K 2x with 32x32 tiles for down / q / o / k / v at M <= 250 and
  64x64x16 elsewhere; the firmware averages GPU power over ~300 ms, so a hot 38 W prefill lowers the clock of a request
  that follows within that window (1398 -> 1236 MHz = two DVFS states). Next: L1 race scored in ms, J and the clock of a
  back-to-back second call.
- 2026-12-09 10:12 dictation-growing record (9 cold requests back to back per rep): lokinfer rep 0 of each round
  38 / 48 / 52 / 65 / 79 / 91 / 104 / 118 / 124 ms (2 .. 17.6 s), reps 1-2 drift to 47-50 / 65-71 / ... / 204-221 ms
  (+70 % on the late steps), every round, both sessions; mlx-qwen3-asr steady (107 ± 1 ms median step). The cost
  accumulates over a burst of requests: the GPU power filter (~300 ms) + our 38 W prefill. Strongest evidence so far
  that the S10 lever is energy per prefill, not peak speed. Recorded row = the last pair's (116.9 ms) vs mlx 107.0:
  a TTFT loser on the page until the race lands.
- 2026-12-09 11:17 correction: pairs 2-4 (10:02-10:28) ran during the user's Zoom call (zoom.us ~47 % CPU +
  WindowServer ~41 %): lokinfer rows 116.9-124.3 ms. On the quiet Mac (11:04 pair) lokinfer = 79.0 ± 0.8 ms median step,
  TPOT 9.13. The burst drift is still there without Zoom (reps 1-2: 17.6 s step 162-204 vs 124 ms in rep 0), smaller;
  the card's median step (the 10 s step) hides it. So the energy lever stands; the large drift of pairs 2-4 was mostly
  the call. The 4 pairs measured during the call are re-recorded quietly.
- 2026-12-09 11:25 quiet re-record lokinfer vs mlx-qwen3-asr (dictation-growing, 2 x 3): round medians lokinfer 90.7 / 78.6 ms,
  mlx-qwen3-asr 106.2 / 131.6 (it drifts too on a quiet Mac). Both cells exceed the 10 % spread rule ('?'); our slowest round
  still beats its fastest. The drift stays the S10 energy-per-prefill lead.
- 2026-12-09 12:08 stage split of the 2 Mac TTFT losers (recorded medians, e2e-results.json stages_ms): front end ours
  faster (2.7 vs 4.4 / 1.7 vs 2.7 ms); encoder tie at clip-30s (68.7 vs 67.4), ours faster at tts-dictation (47.7 vs
  55.4); LM PREFILL loses: clip-30s 184.6 vs 175.1 ms (+5 %), tts-dictation 133.5 vs 119.8 (+11 %). Our prefill at
  401 rows is 123 ms steady (diary 09:38) but 184.6 in-request: ~50 % of the in-request prefill is the clock sag after
  the hot encoder / previous requests, not GEMM work. The M 247 race agrees: no tile beats base on time (qkv, o, gu
  all within noise or slower; per-cycle base is best). Next: measure the in-request clock across encoder -> prefill
  (prof-lokinfer power trace of one request after an idle gap and inside a burst) before any kernel change.
- 2026-12-09 12:14 race M 247 (qkv / o / gu / down x 8 arms): no tile beats base on time. qkv: base best per cycle
  (raw ms favours arms that drew a higher clock: compare ms x MHz too); o: every arm within 1 %; gu: base 1.679 ms,
  MLX's 64x64x16 +19 %, cooler 64x64x32 -1.3 % mJ but +8 % ms; down: nosplitk 0.845 vs base 0.869 ms (-2.7 %, same
  clock). Pitfall found: on down (K 6144 >= the split-K threshold) the f16.steel_small tile is ignored, so the 4 tile
  arms measured base's kernel (all 0.869 ms): a tile race must turn split-K off to test tiles on large-K GEMMs (arms
  nsk_* added; follow-up queued).
- 2026-12-09 12:28 race M 247 / 401 complete (perf/s10-prefill-gemm-race.json, 64 cells): no tile arm beats base on time
  anywhere (gu: base wins by 6-21 %). Noise floor: on gu nosplitk runs the same kernel as base (no split) and read +3.5 %,
  so +-3.5 % is noise. One gain beyond it: o at M 401 nosplitk -6.6 % (-5.5 % per cycle) = 0.034 ms x 28 layers ~ 0.9 ms
  per prefill, vs a ~23 ms TTFT gap at clip-30s: GEMM tuning cannot close the 2 losing cells. Split-K threshold race
  (1024 vs 512 vs off, o / down, M 50..401) queued to pick up the small gain; the main lever is the in-request clock.
- 2026-12-09 12:41 nsk follow-up (o / down at M 247 / 401, split-K off + each tile; perf/s10-prefill-gemm-race-nsk.json):
  the default 32x32x32 without split-K is the fastest arm everywhere, but only -1.4..-2.5 % vs base (re-measured o @ 401:
  -2.5 %, the first race's -6.6 % was partly noise): inside the +-3.5 % noise. Bigger tiles save 4-7 % energy at
  M 247 but cost 6-16 % time; MLX's 64x64x16 is 12-16 % slower on our kernels. Conclusion: the prefill GEMMs are not
  the lever for the 2 TTFT cells; split-K threshold race cancelled (< 0.5 ms / prefill at stake). Next: in-request
  clock (idle-gap + burn running).
- 2026-12-09 12:53 ROOT CAUSE of the 2 Mac TTFT losers: a sustained-load GPU power cap. clip-30s cold requests back to
  back in one process (scratch burst_stages.py): requests 1-3 prefill 139 ms / encoder 48 ms, then from request 4 on
  prefill ~255-270 ms and encoder ~90-110 ms (~2x) and it stays there until a pause; with 1 s (or 3 s) between requests
  every prefill is 139 ms. powermetrics: burst avg 1065 MHz / 18.8 W GPU, paused 1396 MHz / 27.3 W busy. The slowdown
  (~2x) exceeds the clock ratio (1.31x): the capped state also slows memory / fabric. Not the CPU spin-wait
  (LOKINFER_GPU_WAIT_SPIN_MS=0: same). Harness check (run.py, 1 engine, clip-30s, 1 x 9, quiet, under power):
  lokinfer TTFT 193.5 / TPOT 9.44 ms vs mlx-qwen3-asr 242.3 / 13.68 -> we WIN this cell alone; busy GPU power ours
  25.1 W vs mlx 13.6 W, energy per request ~24 J vs ~18 J. The recorded loss (271.5 vs 248.2) is the cap triggered by
  the record's long scenario sequence; mlx never reaches it. Lever: energy per request (J), not speed: find the
  power-hungry phases (decode at 9.4 ms / token keeps the GPU ~99 % busy at 25 W) and cut joules without losing time.
- 2026-12-09 12:56 energy per phase (prof-lokinfer run --power, steady, clip-30s shapes): encoder 41.7 W x 47.7 ms = 2.0 J;
  prefill 43.9 W x 137.8 ms = 6.1 J; decode C=480 22.6 W x 10.44 ms = 0.236 J / token x ~80 = 18.9 J (~70 % of the
  request). Harness (busy samples): ours 25.1 W x 9.44 ms = 0.237 J / token, mlx-qwen3-asr 13.6 W x 13.68 ms = 0.186 J
  / token (-21 % J at +45 % time). Same weight bytes per token (memory-bound), so the extra ~50 mJ / token is GPU work
  beyond the reads (ALU, extra passes, cert / argmax kernels?) or extra traffic: next, decode energy per kernel
  (per-kernel time x power by variant) to find the joules that buy no time. Published context: MLX and llama.cpp
  decode at ~24.5 W package power on an M4 Max, ~0.24 J / token (markaicode M4 Max benchmark), i.e. like us.
- 2026-12-09 12:59 the cap's mechanics (scratch burst_stages.py variants + prof-lokinfer run --power): encoder + prefill
  only (1 output token, 37 W busy): ~4-5 s before a mild +14 %; 20-token decode: +20-30 % after ~3 s; 80-token decode
  (the real clip-30s request): 2x after ~3 s. Decode alone for 12 s: 1052 MHz / 16.9 W (vs 1398 MHz / 22.6 W short) at
  only +5 % time (memory-bound). Reading: a sustained GPU power limit (~17-19 W) is enforced once ~3 s of energy above it
  have accumulated; memory-bound decode barely notices (-25 % W, +5 % time) but compute-bound prefill / encoder (44 W at
  full clock) must drop far lower and run ~2x slower = the TTFT loss. mlx-qwen3-asr averages 13.6 W and never reaches
  it. Levers to evaluate: (1) less prefill / encoder energy (they are the victims and the hottest phases), (2) less
  decode energy per token (decode fills the budget: 70 % of the joules). No clock API (research pass 5); no protocol
  pauses (rule). Next: mlx-qwen3-asr's own per-phase power for a like-for-like J comparison.
- 2026-12-09 13:26 back to the Llama 3 method for the 2 TTFT cells (time per kernel at every E2E shape vs the fastest
  reference; power stays a diagnostic). Tools: ab_vs_mlx_gemm.py now loads Qwen's runtime options (drop keys with a
  graph scope like "encoder:", they belong to another graph and the LM compile rejects them) and has an encoder mode
  that mirrors mlx-qwen3-asr exactly (3 separate q / k / v Linears = addmm, nn.gelu erf, fc2 + residual + clip).
  Tip: read the reference's model code before writing its side of a race. mlx-qwen3-asr runs the encoder DENSE (all
  windows in one call, block mask) below 20 windows and per-window segments above, while ours batches every window of
  an offline request into one call (clip-30s: M = 383) and only live requests run 104-row windows; so the reference
  shapes differ from ours: race at OUR traced M but know which MLX path the E2E really takes. First LM rows: 247: qkv
  0.81, o 0.81, gateup 1.04 / 0.98 / 1.03 (tie), down 0.88; 401: 0.94 / 0.94 / 0.92 / 0.90. Rows <= 226 need REPS = 8
  (one call ~0.3 ms, host overhead ~0.1 ms flattens the ratio toward 1: o 44 read 1.14 at REPS 1).
- 2026-12-09 13:40 MEASUREMENT CORRECTION: the 13:26 REPS races were the wrong tool. llama3-8b-mac-l1-scorecard.md's
  method section already says it: wall time per call carries ~0.1 ms of host overhead and N independent calls per
  evaluation let MLX overlap kernels; use ab_gpu_time.py (both engines interleaved in one process, our command-buffer
  GPU time vs MLX's Metal System Trace intervals; self-check trace / ours = 1.000). qkv at 50 rows: wall REPS 8 1.079,
  GPU time 0.848. Lesson: before racing, open the previous model's scorecard doc and reuse its tool, do not reach for
  the first race script found. ab_gpu_time.py now takes MODEL=qwen3-asr (LM, 16 / 8 heads) and MODEL=qwen3-asr-enc
  (encoder + projector, the encoder graph's scoped options, mlx-qwen3-asr's Linears).
- 2026-12-09 13:40 first real loser: encoder fc2 (gemm_bias_add_clamp, K 4096 -> N 1024) at 104 rows (the live
  window) 1.31x MLX by GPU time (314 vs 240 us). Not split-K settings (target 1024 / 512, LM options: 1.29..1.34; the
  dispatch counter shows split-K does run: 2 dispatches), not MLX's 64x64x16 tile (1.51), not the weight layout
  ([N, K] probe 1.31). MLX v0.32.5 source (matmul.cpp, read by an agent): AddMM on a non-NAX Max takes split-K when
  16x16 tiles <= 2048, K / 16 >= 8 and K >= max(M, N), with a 32x32x16 2x2 tile and partitions min(max(2,
  next_pow2((K / 16) / (32x32 tiles))), 32) = 2 here. Ours with S = 2 (target 256): 1.19. New option
  f16.steel_splitk_rule own | mlx16 | mlx32 (MLX routing + partitions, BK 16 / 32 split kernels) to race next.
- 2026-12-09 13:52 SECOND MEASUREMENT CORRECTION (the fc2 "loser" was the clock): single calls of 0.1-0.3 ms with a
  sync after each never lift the GPU off its low DVFS state; encoder qkv took 306 us at 104 rows and 316 us at 383
  rows (3.7x the work), per-pair spread 0.74..1.41. Chained (CHAIN = 16 dependent calls in one graph / one evaluation,
  as the 24 encoder layers run in one command buffer): fc2 104 0.655, qkv 104 0.535, LM qkv 50 0.658, down 50 0.855,
  per-pair spread < 2 %. The split-K rule experiment (MLX's non-NAX routing + partitions, BK 16 / 32 split kernels:
  f16.steel_splitk_rule) gave nothing chained (fc2 104: 0.646 / 0.637 / 0.638; 26: 0.771 / 0.753 / 0.764) and was
  reverted. Rule for every race: if the row time does not scale with the work (or pairs spread > 10 %), it is the
  clock: chain. ab_gpu_time.py: CHAIN now works at M > 1 for the LM GEMMs (o / down through the residual, qkv / gate|up
  through a zero-cost view of the output) and for every encoder case; new cases wattn (window attention, mlx-qwen3-asr's
  dense-mask / segmented paths) and ln (LayerNorm).
- 2026-12-09 14:30 encoder window attention: the independent-repeat rows lost at 26 / 52 rows (2.94 / 1.79) because
  MLX runs 16 independent tiny SDPAs concurrently; as a DEPENDENT qkv -> attention pair (ab_gpu_time.py qkvattn; the
  layer's real dependency) we win every row (26: 0.317 .. 131: 0.658), attention alone ~8 vs ~87 us at 26 rows.
  Tip: when a kernel's output cannot feed its own input, chain it with the op that feeds it and subtract that op's
  chained row.
- 2026-12-09 15:05 encoder LayerNorm loses at <= 383 rows (26: 2.07, 104: 1.61, 383: 1.3-1.4) and wins above (0.52-0.61).
  Tools used: prof-lokinfer run --dispatch-times (16 us per kernel at 104 rows, 26 GB/s = 7 % SOL), prof-lokinfer
  counters on a new kernel-bench case 'layernorm enc M=104 [1024]' (compute occupancy 4.5 % while busy, every limiter
  < 7 %): a serial latency chain (load -> 2 threadgroup reductions with 4 barriers -> gamma / beta load -> store), not
  throughput. MLX v0.32.5's layer_norm (read via an agent): same two-reduction design at 128 threads x 8 elements;
  thread-count arms on ours (64 / 128 / 256 threads per row) gave nothing (reverted). Try: one reduction (float2 of
  shifted sum / sum of squares) + gamma / beta loaded up front = 2 barriers + one memory round trip fewer
  (f16.layernorm_1pass). Larger lever recorded: LayerNorm fused into the next GEMM (PyTorch "towards free
  normalization": Lazy Pre-Norm accumulates the square sum in the K loop, RMSNorm only; LayerNorm needs the mean term).
  Dispatch probe (chained adds) was confounded by memory planning (our chained outputs are fresh buffers, MLX donates):
  research-metal-runtime.md 2.4 already measured our MTL4 barrier cheaper than MLX's.
- 2026-12-09 15:40 one-pass LayerNorm (f16.layernorm_1pass = 1, lk_f16_layernorm_v4_1p: one float2 reduction of the
  row-shifted sum / sum of squares, gamma / beta loaded before it, 2 barriers instead of 4). Accuracy equals the
  two-pass kernel (max |err| vs float64 0.0078 at 104 / 383 rows, 0.0156 at 1455 rows and at row offset 3000). Chained
  vs MLX (CHAIN 16): 26 rows 1.906 -> 1.615, 104: 1.660 -> 1.492, 383: 1.328 -> 1.085, 1455: 0.417 -> 0.566 (MLX
  noisier there). Faster at every row, still losing at <= 383 rows. The chained add probe at 26 rows (106 KB, so not
  the memory confound of 1455 rows) still costs us ~5.6 vs ~3.4 us per op. Our add matches MLX's below 65536 elements
  (one element per thread; MLX binary.cpp get_work_per_thread). The only difference is threadgroups of 256 vs 1024.
  So ~2 us per dependent dispatch is in the runtime or the launch shape, not the LayerNorm math. Next: probe that
  (threadgroup size; our barrier vs the research-metal-runtime 2.4 microbench, which ran 1-threadgroup kernels in
  Low Power Mode), then LayerNorm -> GEMM fusion if still losing.
- 2026-12-09 15:58 dispatch probe (chained adds, ab_gpu_time.py add, CHAIN 16, temporary env arms in runElt,
  reverted): default ours 5.6 / 6.8 us vs MLX 3.6 / 4.3 at 26 / 104 rows; threadgroups of 1024 instead of 256: no
  change (5.8 / 6.8); NO barrier between the dependent dispatches: 3.0 / 4.1 = MLX's time WITH its barriers. So our
  dependency barrier (MTL4 barrierAfterEncoderStages Dispatch -> Dispatch, visibility None) costs ~2.5 us per
  dependent dispatch at full power, more than MLX's Metal 3 concurrent encoder + memoryBarrier(buffers). The
  research-metal-runtime 2.4 table (MTL4 2.05 vs classic 3.89 us) was Low Power Mode with 1-threadgroup kernels; Low
  Power Mode is off now. No published comparison (Apple docs for barrier(afterEncoderStages:...), WWDC25 254: nothing
  quantified). Next: bench/research-style microbench (scratch bench_barrier.cpp: 1 / 104 / 416 / 1664 threadgroups,
  classic concurrent + memoryBarrier(buffers / resource), classic serial, MTL4 None / Device, independent) at full
  power, then decide the runtime's barrier form. Encoder tiles: f16.steel_big_min_rows 1024 + f16.steel_mid_max_rows
  8192 (64x32x32 mid tile) wins qkv 1455 / 3902 0.992 / 0.506, fc1 0.975 / 0.994 (the other ops running).
- 2026-12-09 16:20 barrier microbench at full power (Low Power Mode off; scratch bench_barrier.cpp, in-place half
  adds, 40 command buffers x 200 dependent dispatches): every dependency form costs the same. At 104 threadgroups: classic
  concurrent + memoryBarrier(buffers) 6.4-7.8 us, classic serial 5.9-6.9, MTL4 barrierAfterEncoderStages (None / Device)
  5.9-6.9; params read from a fresh params-ring line per dispatch +0.0. Independent: 0.5-0.9 us. At 1 threadgroup:
  all 1.55-1.60. So the barrier API is not the gap: our runtime's 5.6 us per chained add sits inside the raw-Metal
  range, and MLX's 3.6 us is below it. prof-lokinfer power on each engine's add loop (26 rows, 8 s): GPU 488 MHz (MLX)
  vs 444 MHz (ours) at 100 % active: tiny dependent chains keep the GPU at its lowest clocks for both, and MLX gets
  +10 %. Our wall time per call is lower (235 vs 255 us). Open (forward-pass level, S11): why MLX's dependent dispatches
  are cheaper than raw Metal in the trace (clock? its trace intervals?). For LayerNorm: fuse it into the next GEMM, no
  standalone dispatch left. Encoder tile rule set: encoder:f16.steel_big_min_rows 1024 + encoder:f16.steel_mid_max_rows
  8192 (all 6 encoder GEMMs win at 1455 / 3902 rows: o 0.946 / 0.961, fc2 0.938 / 0.942, proj1 0.971 / 0.966, proj2
  0.957 / 0.988, qkv 0.992 / 0.506, fc1 0.975 / 0.994).
- 2026-12-09 16:55 fused LayerNorm -> GEMM (lk_f16o_gemm_ln: per-threadgroup row statistics over the whole K, then the
  staged A tile normalized in threadgroup memory right after its load; ops layernorm_gemm_bias[_gelu]_opt; ideas:
  CUTLASS example 37 gemm_layernorm_gemm_fusion, PyTorch "towards free normalization"). Correct (72 kernel tests incl.
  slow), one dispatch, but SLOWER than the two dispatches at every encoder row vs MLX layer_norm + Linears (chained):
  LN+qkv 26 / 104 / 383 / 1455 rows 0.649 / 0.837 / 1.058 / 1.643 (two dispatches ~0.62 / ~0.60 / ~0.79 / ~0.98), LN+fc1
  104 / 1455: 1.288 / 1.558, LN+proj1 104+: 1.09-1.52. Why: every column tile re-reads its BM rows for the statistics
  (N / BN = 96-128 times: ~290 MB of cache reads at 1455 rows), and the per-K-step gamma / beta loads + transform slow
  the loop (no aligned / double-buffered variant either). Kept opt-in (f16.ln_gemm_fused = 1); the op's default = the
  standalone LayerNorm + the GEMM inside one op (as rmsnorm_gemm_nk_opt does for the LM), so the encoder graph
  calls one op per LayerNorm + GEMM pair. Lesson: prologue fusion of a full-row reduction pays only when the GEMM has
  few column tiles (decode-like GEMV, where rms_gemv already fuses it) or when the statistics come from the producer
  (CUTLASS 37 computes them in the previous GEMM's epilogue).

## 2026-12-09 16:53 S10 LM gate|up (rms + GEMM + SwiGLU) chained GPU time, 20 traced rows
- Wins 44..1473 (0.729 .. 0.994), loses 1872 1.017 / 2048 1.008: exactly the rows on the 64x64 tile (LM
  f16.steel_big_min_rows 1536). MLX = rms_norm + one 64x64x16 steel GEMM over [gate ; up] + elementwise SwiGLU.
- Arms queued (q8, after the remaining races): swiglu_il 64x64x32 / 32x64x32 (interleaved [gate ; up], cuDNN's
  GEMM+SwiGLU pairs 32-column blocks the same way), one-loop SwiGLU, steel_big 128x64x32 / 128x64x16, half fragments,
  32x32 (steel_big_min_rows 4096).
- Race tool gap found: the queued LM attention races timed attention_gqa_opt alone, while the model runs
  attention_qkv_opt (QK-norm + RoPE + KV write [+ the decode kernel's fused prologue at T = 1]). New case lmattn = that
  op vs mlx-qwen3-asr's sequence (rms_norm q / k, mx.fast.rope theta 1e6, preallocated cache slice writes, SDPA);
  the attention-only runs are cut. Also new: rms (decode final norm), embdev (decode embedding, ids on the GPU).

## 2026-12-09 17:01 S10 LM down (+res) chained GPU time
- 44..174 rows win (0.693 .. 0.883). From ~16:57 (row 200 on) the run was disturbed for BOTH engines: our down 200
  took 2306 us by trace vs 586 at 174, MLX 1686 vs 664; at 1167+ our command buffers ran 5-7x their own trace time
  (trace/ours-cb 0.15-0.20) and MLX's down 1872 (20.7 ms) exceeded its own gate|up at the same rows (10.9 ms, 2x the
  FLOPs). Not a kernel result: rows 200..2048 rerun queued (q11). Lesson: always read trace/ours-cb and the MLX number's
  plausibility before scoring a row.
- 17:05: the cnn smoke row shows it again (ours cb 17.8 ms vs 228 us by trace, trace/ours-cb 0.013; MLX 411 us);
  ioreg at that moment: renderer 12 % / tiler 11 % graphics load next to our compute. Rule kept: every row whose
  trace/ours-cb < 0.98 is rerun, never scored.

## 2026-12-09 17:12 S10 heads + conv stem first rows
- certhead 1 (random Gaussian hidden): ours 3296 vs MLX 1771 us (1.861, trace/cb 1.000). Not representative: the case's
  own doc calls a random row the screen's worst case (|x| ~45, flat top -> the 6-bit bound keeps > the cap -> screen +
  all-rows fallback). Real rows: the S1 captures' final-normed LM states (lm_norm, last prefill row = token 0's input):
  argmax == the reference token on all 8 clips, top-2 gaps 7.6 / 7.7 / 9.9 / 12.6 / 14.8 / 15.8 / 16.7 / 18.1, |x|
  158..178. Raced next on s5 / s10 (hardest) and s30 (details doc rule 27: size screening from hard REAL inputs).
- cnn: ours command buffers 17.8 ms against 0.23 ms of kernels by trace (2 chunks, two runs; MLX 0.41 ms): a gap
  inside our call, not GPU contention. Next: prof-lokinfer run qwen3asr_enc (per-kernel timestamps vs host windows).
- 17:18: an ORPHANED xctrace (Metal System Trace) was still recording, attached to the dead pid of the cnn run that
  crashed at 17:18 (a second system-wide GPU trace next to the live one): head 44 / 401 / 2048 (trace/cb 0.48 / 0.22 /
  0.19) ran under it -> rerun. Killed; ab_gpu_time.py now refuses to start next to another recording and stops its own
  in a finally block. Does not explain the cnn smoke (17:09, after the 17:08 pkill) or down 200+ (16:57): those reruns
  stay queued.

## 2026-12-09 17:14 S10 full LM attention op + decode norm, first rows
- lmattn 104@0 (attention_qkv_opt vs rms_norm q / k + mx.fast.rope + cache writes + SDPA): 130.8 vs 104.5 us = 1.252,
  clean. Cause found in code: f16.attn_own (lokinfer's own prefill attention; Llama 0.69 at 128@0) is gated on
  q_heads == 4 * kv_heads; Qwen's LM is 16 / 8 -> it runs the older flash path. The rep2* kernels index kvh =
  qh / (q_heads / kv_heads) (GQA-generic); only the g4 variants (kvh = tid.y) need ratio 4. Fix = per-variant gate.
- rms 1 (decode final norm, chained 32): 12.7 vs 5.4 us = 2.363. Fix = fold the norm into the cert head's screen
  (it already reduces x^2 per simdgroup) and hand the normed row to the rescore: the dispatch disappears.

## 2026-12-09 17:35 S10 decode attention (full op, CHAIN 32) + the contention pattern
- 1@64 / 256 / 1024 win (0.672 / 0.586 / 0.790, clean). 1@2048 .. 19583: self-check failed (trace/ours-cb 0.82 ..
  0.28) and MLX is implausible (316 us at 4096 keys = ~7x the 16 MB cache read): the GPU was disturbed. Not paging (850
  page-ins / 10 s, no swap-ins), AC power, Low Power Mode off, one xctrace. The per-pair ranges show it is
  intermittent (4096: 0.601 .. 2.028 inside one run) -> ab_gpu_time.py now also prints a QUIET ratio (pairs whose own
  block passes trace/cb >= 0.98 and both engines within 5 % of their fastest block: prof-lokinfer's kernel-table rule);
  disturbed rows rerun at the end of the queue (q15).

## 2026-12-09 17:40 loser-first (user: "3 flips after hours, is that a joke"): prefill sweep on the old attention cut
- Old-kernel full-op rows before the cut (baseline for the fix): 44@0 1.209, 50@0 1.099, 70@0 1.411, 90@0 0.892,
  96@0 1.249 (+ 104@0 1.252): the prefill attention loses at most offline shapes. Fixes applied 17:37 (attention
  per-variant gate, fused-norm cert head), build + tests, then the GQA-2 own-attention arms on the same shapes.
- 17:50 arm attn_own=rep2hlv (GQA-2 own kernels now reachable): 44@0 0.805, 104@0 0.659 (both clean, trace/cb 1.000:
  2 losers flipped). Big rows: trace/cb 0.53..0.78 (memory 70 % free, swap = old residue: not paging) -> fair = our
  trace vs MLX trace: 247@0 1.054, 401@0 0.865, 1167@0 1.053, 2048@0 0.514, 131@1465 1.068. Next arms rep2mh / rep3 /
  rep4 / rep2sf / g2_sg8 / g1_sg4 decide the per-shape rule.
- 17:55 ab_gpu_time.py prints trace/trace (our trace intervals / MLX trace intervals): MLX is always timed by its trace
  intervals, ours by cb GPU start..end, which also counts preemption by another process on long buffers (hypothesis:
  only big rows fail the self-check, memory not under pressure; to verify: a kept trace of a big row, WindowServer
  intervals inside our blocks). Used for rows whose self-check fails; not a substitute for a clean rerun at the gate.
- 17:58 arm rep2mh (Llama's big-row choice): by trace/trace 44 0.734, 104 0.805, 247 0.914, 401 0.972, 1167 0.983,
  2048 0.485, 131@1465 1.036; quiet pairs 247 0.850, 401 0.909, 1167 0.933, 131@1465 0.990. Leading candidate for
  rows > 104; 131@1465 (live tail, long cache) marginal. rep3 / rep4 / rep2sf / g2_sg8 / g1_sg4 next.
- 18:02 arm rep3: 44 0.733, 104 0.574 (clean); big rows trace/trace 247 0.906, 401 0.982, 1167 1.376, 2048 0.497,
  131@1465 1.031. MLX's own trace time at 1167@0 moved 3213 -> 3102 -> 2291 us between arms: contention inflates kernel
  durations too, so big rows need a clean rerun of the chosen rule (not counted until then).
- 18:06 arm rep4: loses everywhere (44 1.333, 104 1.479, 247 1.990 clean, 131@1465 2.320): out.
- 18:10 arm rep2sf: trace export empty on 6 / 7 rows (0 blocks; 44@0 one absurd pair) -> rerun rep2sf after the arms; 9 stale instruments*.ktrace (Dec 6-9, 2.9 GB) removed.
- 18:25 ROOT CAUSE of the empty traces (rep2sf, g2_sg8, g1_sg4 arms 18:05-18:12): xctrace's attach latency grew from
  < 4 s to 18.8 s; ab_gpu_time.py slept a fixed 4 s, so every block ran before the recording started and the trace held
  only Chrome / Slack / WindowServer intervals (the pid filter left 0 blocks). Fix: wait for xctrace's "Ctrl-C to stop"
  line (+1 s), print the attach time, print the export's stderr when it holds no rows. Lost arms requeued (q7c).
- 18:33 arm rep2sf (rerun, traces OK): 44 0.817, 104 0.930, 247 0.913, 401 1.059, 1167 1.095, 2048 0.510, 131@1465 1.098 (trace/trace): behind rep2mh above 247. Contention heavier (trace/cb 0.33 at 131@1465); the traces show Chrome's GPU helper (Aperitif) active: user activity, left alone.

## 2026-12-09 ~19:00 S10 rebuilt for throughput (user: "2 hours, 122 -> 122"; "think how to go 10x faster")
- Root causes: one xctrace per row (attach up to 25 s + a save at ~1.5-2x the recording, whatever the instruments:
  GPU-only instrument 20 s vs full template 22 s for an 8 s recording); 1 s blocks; variants explored before scoring;
  results read / judged / transcribed / recounted by hand; a 290-cell hand-picked subset of the traced shapes.
- New: bench/l1/qwen_cells.py = every traced mac-gpu op shape (perf/qwen3-asr-shapes.json) -> its race: 793 cells.
  ab_gpu_time.py: ONE recording per invocation (blocks found by their CPU windows, jittered gaps, offset fitted to the
  trace), 0.3 s blocks / 0.15 s gaps, >= 3 calls per block, one recording at a time (flock) so parallel race processes
  overlap the save / export / setup, orphan xctrace killed, automatic retry of rows failing the self-check, one JSON line
  per row. bench/l1/run_cells.py runs every cell not yet clean (3 processes); bench/l1/score.py prints wins / 793.
- Qwen mac-gpu f16.attn_own = "keys<=128:rep3; *:rep2mh" set (runtime_options.json).
- With VS Code closed (terminal only): xctrace attach 3.5 s; 247@0 rep2mh clean 0.811 on short blocks.
- 19:10 sweep tuning: (1) two live xctrace processes corrupt each other's documents ("Document Missing Template
  Error" / "Unexpected internal error"): the flock covers record + save + export, runner = 1 process; (2) save time scales
  with the number of GPU intervals, not seconds (addpos batch: 150 k dispatches -> 107 s save): MAX_CALLS 10 per block
  (16-call chains = 160 dependent dispatches per sample); (3) short capped blocks made the CPU-window fit ambiguous (an
  MLX block empty): score = non-empty windows, then busy time inside minus 4 x inside the gaps; empty block -> retry.
  16-row batch: 124 s (blocks 63, save 52, export 8): ~7.8 s / cell -> ~1.7 h for 793; warm-up 0.5 s, gaps 0.1 s now.
- f16.swiglu_il = 64x64x32_2x2 set for Qwen mac-gpu (research agent: Qwen still ran the two-loop fused gate|up kernel,
  A read twice; MLX's choice for M 2048 N 12288 K 2048 on M2 Max = 64x64x16 2x2, swizzle 0, separate silu*mul pass).
  Next ideas from the same pass: L2 rasterization (f16.steel_swizzle_mb), a 48-row tile at 1872 (= 39 x 48), coalesced
  epilogue stores (sources: mlx matmul.cpp GEMM_TPARAM_MACRO, metal-flash-attention GEMMKernelDescriptor.cpp, llama.cpp
  mul_mm.metal).
- First sweep losers: lmattn 127 / 132 / 150 / 165 @0 (1.115 / 1.366 / 1.090 / 1.117: the rep3 / rep2mh boundary band),
  decode 1@64 / 1@256 (1.023 / 1.251; were 0.672 / 0.586 on 1 s blocks): arms queued.
- 19:17 METHOD (read the playbook again: "time must scale with the work, per-pair spread < ~5 %"): the 20 / 50 ms window
  padding reached the next block once gaps were short (self-check 1.25): results so far discarded (results_padbug.jsonl).
  Idle gaps (0.1-0.4 s) let the GPU clock drop between blocks: per-call time depended on block length (10 vs 150 calls:
  ours 104@0 52 vs 95 us). Gaps are now 6-14 ms of jitter (blocks are found by CPU windows; the GPU stays loaded, both
  engines alternate at one steady clock: 104@0 32.7 / 37.0 us, quiet 4-5 / 6 on mid rows), 0.2 s blocks, <= 60 calls,
  1 ms window padding. Score = kernel time / kernel time from the same trace; our cb idle on big rows (401@0: 553 us of
  kernels in a 1856 us buffer with nothing else running) is recorded per row (self_check, cb_ratio) as an S11 item.
- 19:35 prefill attention band (161-515 rows, rep2mh 1.00-1.13 = MLX steel replica ties MLX). Research pass (our parity
  plan + Llama diary, MLX sdpa.cpp:553-559 BQ32/BK16/WM4 on M1/M2, metal-flash-attention, llama.cpp flash_attn_ext /
  PR #16372 masked-block skip = 1.00 at pp512): a g2_sg8 threadgroup still serves 64 query rows per K/V tile load (as
  g4_sg8); the existing g2_sg8 / g1_sg4 builds are the untuned base template (no lazy rescale, longest-first (7.6 % at
  Llama 512@0), float fragments, hardware V loads, aligned twin; kv head by runtime division: 317 / 1107 instructions in
  Llama). Staged (patch2/g2_packed.py): g2_sg8 / g2_sg4 _lzflfhv (+ _a) instantiations, kvh = tid.y when G == 2 on a
  ratio-2 model, host gN_ prefix for the tuned names. Dead ends per the notes: BK 32, Q in registers, 2 q heads per
  simdgroup, V from device, transposed K in the packed kernel.
- encoder window attention 3902 rows 1.010 (self-check 0.29): marginal loser, after the band.
- 19:46 sweep: emb rows shared one 622 MB table per process (per-row tables held 19 GB per batch, swap 10 -> 14 GB; that batch killed, rows retried); tiny ops (emb / scatter / addpos / embdev / rms) capped at 20 calls per block (save time = dispatch count).
- 20:59 scatter's self-check reads 1.1-1.39 (our tiny kernels' trace intervals overlap: they sum above our command buffers' span): such rows are scored ours-by-cb / MLX-by-trace (true time for us, conservative); score.py rescored the rows already written. gate|up 88 / 88 incl. 1872 / 2048 (swiglu_il flipped the two old losers). 617 / 793.
- 21:12 FULL SWEEP DONE: 746 / 793 (every traced mac-gpu shape; ~2 h incl. the method fixes, ~1 h of measuring). Per op:
  down / o / gate|up / scatter / cnn / fc1 / proj1 / qkv(enc) all won; losers: LM attention 26, addpos 10, emb at
  1167 / 1872 / 2048 rows (1.13 / 1.22 / 1.63: the long-prompt gathers), encoder fc2 1455 / o + proj2 15597 / window
  attention 3902 (<= 1.03), LM qkv 1 row (1.25) + 1872 (1.001), cert head (random row = screen fallback), standalone final
  norm (the graph now runs it fused into the cert head). Staged fixes applied 21:12, tests + reruns + arms chained.
- 21:20 loser-fixing method (user: "take a step back, efficient way, use the docs and tools"):
  (1) diff Llama's tuned mac-gpu options against Qwen's: every Llama-only / different key is a free candidate (that is
  how f16.swiglu_il flipped gate|up): attn_keys_per_split (keys<=256:256 -> decode 1@256 one split -> direct write),
  attn_decode_tr 2048, gemv_nk ks4x4v8 (Qwen ks8x1: decode qkv 1.25), cert_k 32768 / lm_head_ks 8x1 (cert head),
  steel_big_min_rows 256 (Qwen 1536: LM qkv 1872);
  (2) ab_gpu_time.py ARMS='[{...},...]': every row x every option set compiled up front, raced in ONE recording (a group's
  whole option space for one trace, results tagged with their arm);
  (3) one recording per loser group (scratchpad groups.sh: decode attention, prefill attention incl. the tuned g2 packed
  kernels, decode GEMVs, cert head on real rows + fused norm, LM qkv mid / big rows, encoder big rows);
  (4) kernel fixes staged while the GPU races, applied between recordings: patch2 (addpos vectorized, decode direct
  write, g2 packed) applied 21:12, 931 kernel tests passed; emb vectorized (one id read per 8 halves; both embedding
  ops) staged after the groups.
- 21:16 addpos vectorized (8 halves / thread): 15 / 15 won (10 flipped). 750 / 793.
- 21:17 decode attention direct write (one split, no combine dispatch): 1@64 1.509 -> 0.985, 1@256 1.323 -> 0.995 (thin; Llama's key split / transpose-reduce arms next); all 8 decode positions won. 758 / 793, 35 losers.
- 21:24 CAUTION: the group-1 recording's default arm read decode 1@64 1.649 / 1@256 1.307 minutes after the rerun read 0.985 / 0.995 (same settings). Per-pair spread 0.79..1.79 and MLX's own 1@64 time 11 -> 26 us within the recording: 10-20 us ops with <= 60 calls per block = ~1 ms samples, far outside the playbook's < ~5 % spread rule. The two decode flips are NOT confirmed; tiny decode cells (decode attention <= 1024 keys, 1-row GEMVs, cert head, fused norm) rerun with uncapped calls, 0.25 s blocks, 10 blocks (tiny_rerun.sh, after the emb patch). Group-1 arm results discarded.
- 21:28 scorecard doc section now generated by bench/l1/score.py --md (per op: won / cells, ratio range, losers); the old hand-picked tables kept below it for history. Plan after Mac L1 (user): iPhone L1 -> S11 -> S12, no stop between levels.
- 21:31 LONG-RECORDING DRIFT: in the 84-item G2 recording (6 arms x 14 rows, arm-major) later items read ~2x slower for BOTH engines (104@0 MLX 53 -> 110 us) and our self-check fell 1.00 -> 0.27: a recording drifts as it grows (xctrace per-buffer overhead likely; also explains 'big rows fail the self-check'). ab_gpu_time.py: ARMS row-major (a row's arms adjacent) + CHUNK = 16 items per recording. G2 discarded, requeued after the tiny rerun (g2_rerun.sh, then the enc 300s profile).
- 21:36 cert head on REAL normed rows (s10 / s30 / s300; rms 3.5-3.8 = normed) still loses: kernel / kernel 1.24-1.37 default, 1.07-1.13 with Llama's cert_k 32768 / lm_head_ks 8x1. Ours ~3.2 ms per head (~70 GB/s over the 233 MB 6-bit screen) vs MLX's dense 622 MB at ~2.5 ms: the screen is far below bandwidth. Per-dispatch profile queued (prof-lokinfer run certhead.lkm --inputs certhead.npz --dispatch-times, real row s10).
- 21:38 lead: f16.cert_dense (2026-12-03: on the M2 Max the screen + fallback cost more than the dense head, Llama 8B 4.73 vs 2.71 ms; Llama's mac-gpu sets model.qk_cert_head 0). Qwen mac still runs the screen: cert_dense arm queued (real rows, long samples) + the 1-row final norm (the fused norm path needs no cert_dense).
- 21:42 our cb vs kernel time on big LM GEMMs was ~1.7-2.3x all along (sweep qkv 200: cb 3249 vs trace ~1424 us; MLX's own time unchanged 1926 -> 1904): the sweep scored kernel / kernel, which hides it. Either xctrace's per-encoder overhead lands in our cb (MLX is timed by intervals only) or our command buffers really idle (then L2 / E2E pay ~2x: the old Mac TTFT loser root cause?). The no-trace check (ab_gpu_time.py NO_TRACE=1: our cb time with no recording) moved to right after group 6; queue: G6 -> notrace -> emb patch -> tiny rerun -> prefill attention rerun + enc profile -> cert profile -> cert_dense arm.
- 21:45 G5 (LM qkv mid / big rows, kernel / kernel): steel_big_min_rows 256 / 1024 no gain (401: 0.874 default vs 0.993; 1167: 0.958 vs 1.007; 1872: 1.003 vs 1.001; 2048: 0.971 both): default kept; qkv 1872 stays a ~1.00 tie -> needs a kernel-side lever (48-row tile at 1872 = 39 x 48, research agent idea 3).
- 21:48 G6 (encoder big rows): no tile option beats the default (fc2 1455 0.932 default today vs 1.028 in the sweep; 15597: 0.971 default, 1.097 with 128x64x32): marginal cells are ties with +-5 % run spread -> score.py takes several result files and scores a cell by the median of its clean default-option rows; final verification pass re-runs the marginal cells.
- 21:50 queued: BK16 tile (64x64x16_2x2, MLX's M2 Max choice) and 48x48x32_2x2 (1872 = 39 x 48) arms on LM qkv 1473-2048 + encoder o / proj2 / fc2 1455 / 15597 (existing kernels, no build).
- 21:52 NO-TRACE CHECK: our command buffers idle WITHOUT any recording too: lmattn 401@0 cb 1303 us (min 913) vs ~537 us of kernels in the trace; 104@0 70 vs ~45 us. Not xctrace overhead: real GPU idle inside our cb (~40-60 %) that the forward pass / E2E pay (the S11 item; the old Mac TTFT loser root cause candidate). Next: per-call kernel gaps from a kept trace, ours vs MLX (gaps.sh: busy vs span and the median gap between consecutive kernels within a call).
- 21:55 CORRECTION to 21:52: the no-trace numbers are implausible as real costs (gate|up 2048 rows: 81.7 ms cb per call ~8x its traced kernels; 1 row: 1058 us ~5x; the recorded E2E decode is ~0.57 ms per layer for ALL ops): without a recording the race harness itself is in a pathological state (power / residency / per-call allocation in the harness?). Not evidence of model idle. Resolved at L2 with prof-lokinfer on the real model graph (S11 item kept, marked unresolved). L1 kernel / kernel scoring unaffected.
- 21:57 GAP ANALYSIS (kept trace, one row): lmattn 401@0 alone in a recording: cb 445.6 = kernels 445.6 us (self-check 1.000, quiet 4 / 6), ratio 0.966 (win); kernels back to back within a call (span = busy, median gap 2 us). So the cb idle is not inside our kernel sequence: it grows with what the process keeps alive (multi-row batches / arm sets each hold their own weights; no-trace runs held several rows): a per-command-buffer cost scaling with live allocations (residency?), amortized over 16 calls in the race. S11 lead: profile per-cb overhead vs live weights in the real decode (commits per token).
- 22:01 decode qkv GEMV research (agent; MLX gemv.h + matmul.cpp gemv_axbpy: bm 8, tm 4 / tn 4, 32 rows per threadgroup, 128 threadgroups, no barrier): our ks8x1 at K = 2048 leaves simdgroups 4-7 without work (one 8 x 32 x 16 step > K) and recomputes the norm + a barrier in 4096 threadgroups. Arms queued: f16.gemv_nk_rms ks4x4v8 / ks8x4 / ks4x8 / ks2x8 (settings only). Next if needed: gamma folded into W offline; an MLX-like 4-rows-per-simdgroup layout with a barrier-free norm.
- 22:08 emb vectorized: 87 / 87 (1167 0.333, 1872 0.865, 2048 0.461). Committed 7a1155c (vectorized addpos / emb, GQA-2 attention gate + g2 instantiations, decode direct write, fused norm + cert head, Qwen options). 761 / 793 (759 confirmed).
- 22:14 LONG-SAMPLE tiny rerun (kernel / kernel): decode attention 1@64 0.525, 1@256 0.649, 1@1024 0.779 (wins; wide per-pair spread, median scoring); decode GEMVs: f16.gemv_nk ks4x4v8 (Llama) beats ks8x1 on all four (qkv 0.903 -> 0.624, gate|up 0.953 -> 0.815, o 1.044 -> 0.870, down 0.948 -> 0.828): set for Qwen mac-gpu. Cert head still loses on a real row (1.22; 1.04-1.05 with cert_k / lm_head_ks): cert_dense arm next.
- 22:16 cert head plan B queued: dense head (cert_dense = 1) x lm_head_ks 4x2 / 8x1 / 4x4 / 8x2 on a real row (the fused norm path needs no cert_dense: if dense wins, the final norm returns as a separate op or folds into the dense head).
- 22:25 PREFILL ATTENTION ARMS (row-major, kernel / kernel; this process held 56 modules so both engines ran slower in absolute terms, comparison per row fair): the tuned ratio-2 packed kernels win 150-1167 rows (g2_sg4: 161 0.868, 174 0.844, 200 0.887, 452 0.902, 515 0.899; g2_sg8: 246 0.904, 312 0.896, 401 0.906, 1167 0.926), rep2mh best at 104 (0.882) and 2048 (0.491). Rule set: keys<=128:rep2mh; <=230:g2_sg4; <=420:g2_sg8; <=1536:g2_sg4; *:rep2mh. Full prefill attention rerun under it queued (attn_rerun.sh; old-rule rows removed).
- 22:27 slip: prof-lokinfer run defaults to mac-cpu (the enc 300s profile ran on the CPU, 4 min); requeued with -d mac-gpu at the chain end. Always pass -d.
- 22:35 encoder window attention 3902 (qkv + attention pair 1.010, self-check 0.29) research: our lk_f16o_attn_window = one threadgroup per (window, head), 13 simdgroups x 8 rows, 32-key tiles (last tile 8 / 32 valid: 23 % wasted MMA, 8 barriers); attention is ~11 % of the pair at 3902 rows (395 us), so attention-only fixes move 1.01 -> ~0.97 at best. Ideas: single-pass window (K for all 104 keys once, exact softmax, 3 barriers; MFA-style traversal measured 257 vs 395 us in research-apple-kernel-libs.md), RB = 2 (template parameter exists), lighter inner loop. First: median verification (row may be noise). mlx-qwen3-asr at >= 20 windows runs the whole encoder layer per window (encoder.py:542-577); our race replicates only the per-window SDPA + concatenate.
- 22:39 PREFILL ATTENTION RERUN under the tiered rule: lmattn 95 / 95 (8 cells at 0.97-0.99 for the median pass). 784 / 793, 9 losers: LM o / qkv 1 row (scored before gemv_nk ks4x4v8: rerun), LM qkv 1872 (tie), encoder fc2 1455 / o + proj2 15597 (ties), window attention 3902, cert head, final norm.
- 22:43 cert head profile (prof-lokinfer run, real row s10, mac-gpu): GPU busy 3.155 ms per head at 275 GB/s (73 % of the 375 GB/s peak) vs MLX's dense ~2.5 ms: the screen + rescore costs more than a dense pass on the M2 Max (as Llama 8B). cert_dense arm decides.
- 22:46 staged (patch2/dense_rms.py, applied at the chain end): lk_f16o_lm_head_ks_rms_<NSG>x<NR>: the dense K-split head with the final RMSNorm folded in (each simdgroup computes the sum of squares in lk_f16o_cert_screen_rms's order -> same r, y = half(g * half(x * r)) exactly as the screen, no barrier, NSG * 512 >= D); runCertImpl lets f16.cert_dense serve the fused rmsnorm + head op (it errored before: cert_dense alone would have broken the decode graph); new test: fused + cert_dense == rmsnorm + dense head argmax for every shape.
- 22:52 qkv big-row arms (kernel / kernel): swizzle_mb 8 no change (1872: 1.010 -> 1.006; 1473 / 2048 ~0.98 both); 128x64x32_4x2 worse (1872 1.128, 2048 1.051). BK16 + 48x48 arms next.
- 23:00 BK16 arms: encoder 15597 rows: fc2 0.985 -> 0.974, o 1.005 -> 0.993, proj2 1.025 -> 1.013 (1455 unchanged): set encoder:f16.steel_big = 64x64x16_2x2 (only >= 8192 rows). LM qkv BK16 pending.
- 23:03 LM qkv BK16 worse (1872 1.009 -> 1.042, 2048 0.980 -> 1.004): LM keeps its tile. 48x48 racing.
- 23:06 48x48x32 worse everywhere (qkv 1872 1.091, 2048 1.157; encoder o 15597 1.19). LM qkv 1872 stays a consistent ~1 % tie (1.009 / 1.011 default across runs; 1473 / 2048 0.98): no tile option fixes it -> kernel-side candidates if the verify median stays > 1: coalesced epilogue stores, double-buffered K loads in the shared steel GEMM (race on the full GEMM row set: no winner may regress).
- 23:16 qkv 1872 research (agent): at 1872 every threadgroup runs the unaligned steel build (lk_gemm_al only when M % BM == 0; generic build reserves 69 GPRs -> 704 threads / core vs 62 / 832), though shift_m makes every tile full; 1473 runs the 32x32 tile (below steel_big_min_rows 1536), 2048 the aligned twin (0.98). A (kernel): aligned twin whenever shift_m makes tiles full (store_result_slice when skip > 0). B (config): steel_big_min_rows 1900 (only 1872 in [1536, 1900)): arm queued on qkv / o / down / gate|up at 1872.
- 23:20 reserve fix A staged (patch2/shift_al.py): the aligned steel twin also when shift_m makes every M tile full (host condition m % bm == 0 || (shiftM && m >= bm); aligned branch stores a slice when skip > 0). Applied only if the config arm (steel_big_min_rows 1900) does not flip qkv 1872; would need the GEMM test set + the full LM / encoder GEMM rerun (shared kernel).
- 23:21 inline-norm GEMV shapes (long samples, kernel / kernel, default now = gemv_nk ks4x4v8): qkv 1 row 0.826 default / ks4x8 0.787 / ks8x4 0.869; gate|up 0.867 default / ks4x8 0.902 / ks8x4 1.025: default kept (no f16.gemv_nk_rms override); both decode GEMVs win.
- 23:22 dense-head shapes on the plain cert op (real row s30, kernel / kernel): cert 1.150; cert_dense + lm_head_ks 4x2
  1.060, 8x1 1.021, 4x4 1.006, 8x2 0.989. Fused norm + dense v1 (lk_f16o_lm_head_ks_rms, applied 23:19, 16 tests passed):
  correct but 2.4-8.5x (470-1605 us): every simdgroup of ~38k threadgroups re-summed the 2048-wide row for parity. v2
  staged (patch2/dense_rms2.py): lk_f16o_rms_row (one simdgroup, screen_rms's order + rounding) writes y once into the
  scratch, the existing dense head reads it (MLX's rms_norm + matmul shape); race 8x2 / 4x4 / 8x1 on real rows.
- enc 300s GPU profile (prof-lokinfer run -d mac-gpu): e2e 5.3 s per call with 144 ms GPU busy (2.7 % utilized),
  27 us encode per kernel: profiler-harness (input upload / host features?) or a real S11 problem -> S11 first item.
- 23:31 steel_big_min_rows 1900 (LM): 1872 rows on the 32x32 tile: qkv 1.010 -> 0.971, o 0.985 -> 0.926, down 0.983 -> 0.923, gate|up unchanged 0.972 (kernel / kernel): set; reserve fix A (aligned twin under shift_m) not needed now.
- 23:41 dense head decision (3 real rows, kernel / kernel): dense 8x2 0.986 / 0.980 / 1.069 (median 0.986) vs cert screen 1.005 / 1.108 / 1.030: set f16.cert_dense 1 + lm_head_ks 8x2 (dense cost is row independent: the spread is run noise, true ratio ~1.0; verify median decides; next lever if needed: an MLX-like 4-rows-per-thread vocab GEMV). Transcript tests (gpu s2 / s10 / edge cases + slow s30 / s60) pass through the dense path. Verify pass opened.
- 23:42 verify rep 0: decode attention 1@64 0.599, 1@256 0.414; LM o 1 row 0.691, 1872 0.91; cert head (dense 8x2, s30) 1.027 (a real ~3 % loss). Cause as the decode GEMVs: at D = 2048 the 16-half step leaves 8x2 half its simdgroups idle, 4x4 one step per lane. Staged patch2/head_v8.py: lk_f16o_lm_head_ks V = 8 variants (4x4v8, 4x2v8, 8x2v8, 4x8v8, 2x8v8; the decode GEMVs' winning layout), lm_head_ks parsers take a 'v8' suffix, parity test extended; queued after the re-trace with a real-row race.
- 23:54 score.py: a cell present in the last results file is scored from it only (the verify pass runs under current options; older rows of cells whose options changed must not enter the median). Verify rep 0: 790 / 793: left = standalone final norm (op gone from the graph: re-trace), cert head 1.027 (v8 staged), encoder proj2 15597 1.012 (reps 1-2 pending).
- 2026-12-10 00:35 VERIFY PASS DONE (31 cells x 3, current options, 4 rows per process): 789 / 793. Wins confirmed: encoder window attention 3902 (0.992 / 0.993 / 0.990), encoder o 15597 (0.989 / 0.987 / 0.990, BK16), LM qkv 1872 (0.970), decode attention, decode GEMVs. Left: encoder proj2 15597 (1.012 x3: mid-tile arm queued), 272@0 (1.003 / 1.023 / 0.989: tier arm queued), cert head (1.015-1.027: v8 head queued), standalone final norm (op gone from the graph: re-trace running).
- 2026-12-10 00:39 RE-TRACE FINDING: the E2E worker loads the EXPORTED package (models/qwen3_asr/export.py: graph skeletons + every target's tuned runtime options as .lkm metadata), exported before today's graph changes: the partial trace still showed rmsnorm_f16_gpu + lm_head_argmax_cert_opt and LayerNorm apart from the GEMMs, and none of today's option changes reach E2E until a re-export. Stale re-trace stopped; re-export (gpu, cpu) then re-trace on the new package running; qwen_cells maps the current op names (layernorm_gemm_bias[_gelu]_opt, rmsnorm_lm_head_argmax_cert_opt).
- 2026-12-10 01:16 package re-exported (models.qwen3_asr.export: today's graph + options) and E2E shapes re-traced on it (15 scenarios ran, 792 distinct op shapes; old standalone LayerNorm / gemm_bias_gelu / plain cert head gone; the prefill still runs rmsnorm_f16_gpu (1 row) + lm_head_last_opt once per request: 1-row norm fast path (lk_f16o_rms_row) staged). Cells: 794 (certhead = the prefill head, rmshead = decode's fused norm + head). head v8: 18 tests passed, 1 failed (4x8v8: the cert prepare demanded a rescore twin unused on the dense path) -> rescore optional under cert_dense staged; retry queued.
- 2026-12-10 01:21 encoder proj2 15597 arms (kernel / kernel): default 1.013, steel_mid_max_rows 16384 1.029, swizzle 1.027: no option helps. 15597 = 243 x 64 + 45 -> the unaligned steel build (the 1872 finding): fix A (aligned twin under shift_m, staged 23:20) queued after the head v8 retry, with the GEMM tests + transcripts and a full rerun of every LM / encoder GEMM cell (gemmA.jsonl, scored last).
- 2026-12-10 01:29 encoder 15597 arms done: o 0.985 / fc2 0.974 default best (mid tile / swizzle no gain); proj2 waits for fix A. 272@0 tier arms running.
- 2026-12-10 01:33 272@0 tier arms (3 runs, medians, kernel / kernel): current rule (g2_sg8 at 246-420 keys) 246 0.884 / 272 0.990 / 288 0.981; g2_sg4 0.988 / 0.992 / 1.046; rep2mh 0.985 / 1.028 / 0.940. Rule kept (wins all three; no single-row tier overfitting). 272 re-verified in the final pass.
- 2026-12-10 01:34 1-row rmsnorm on lk_f16o_rms_row (one simdgroup) got SLOWER: 40 us vs MLX 8.6 (was 16 on the tree kernel): 64 serial lane-strided 2-byte loads per lane = latency bound. Staged patch2/rms_row2.py: 256 threads, half4 loads, simd_sum + one barrier, same rounding (also speeds the decode head's norm row); queued after the head v8 retry, before fix A (rms2.sh -> shift_al.sh).
- 2026-12-10 01:38 head v8 retry (19 cert tests passed incl. 4x8v8): rmshead run 1: 8x2 1.059, 4x4v8 0.908, 8x2v8 1.090, 4x8v8 0.916, 2x8v8 1.078; run 2: 1.014 / 1.094 / 1.021 / 1.043 / 1.050; certhead: 0.999 / 1.144 / 0.955 / 1.063 / 1.024: the vocab head moves +-10 % between runs (MLX's own 154-204 us) -> 6-repeat race of 8x2 / 4x4v8 / 4x8v8 on both head cells queued after fix A (head6.sh).
- 2026-12-10 01:43 256-thread lk_f16o_rms_row (12 + 19 tests, transcripts pass): 1-row norm 40 -> 10.6 us (MLX 8.5: 1.256 still); rmshead 0.968 this run. Staged patch2/rms_row3.py: x and gamma held in registers across the barrier (one 8-half chunk per thread at D 2048), queued at the chain end (rms3.sh, 3 runs).
- 2026-12-10 01:46 CORRECTION: the 2 GEMM test failures under fix A (test_rmsnorm_gemm_opt[1-...]) came from MY 1-row fast path inside rmsnorm_f16_gpu (its new sum order broke the bit-exact contract: the fused ops' tests hold rmsnorm_f16_gpu as their exact reference), not from fix A (they failed with fix A reverted too). Fast path removed from the basic op; new op rmsnorm_row_opt_f16_gpu (lk_f16o_rms_row, now register-resident: x and gamma held across the barrier) used by the prefill head's pruned last row on the GPU opt f16 path; test_f16_rms_row_gpu.py (within 1 f16 ulp of rmsnorm_f16_gpu + float64 reference). Fix A re-applied. chain2.sh: tests gate -> rms row x3 -> head shapes x6 -> GEMM cells under fix A.
- 2026-12-10 01:51 1-row norm op: 9.4 / 9.3 us vs MLX 8.0 (1.16-1.17, self-check 1.000): the remaining gap is the per-dependent-dispatch overhead (known ~2 us). Fix = remove the dispatch: staged patch2/fold_norm.py: lk_f16o_lm_head_ks_rmsf<NSG, NR, V> (D 2048 = NSG * 32 * PER: the threadgroup's lanes load the row once for their dots; sum of squares from those registers + one threadgroup barrier; y = half(g * half(x * r)) in registers), used by (a) the decode dense head (cert_dense on the fused op: one dispatch instead of rms_row + head) and (b) a new prefill op rmsnorm_lm_head_last_opt_f16_gpu (model.py: the pruned GPU opt f16 prefill head); tests test_f16_rms_lm_head_gpu.py (same token, logits close) + the cert parity tests. Queued after chain2 (fold.sh, test-gated).
- 2026-12-10 01:55 staged patch2/head_rows.py: lk_f16o_lm_head_rows<RPS, RMS> = MLX gemv's layout for the vocab head (RPS rows per simdgroup across all of K, 8 halves per lane per step, 16-byte coalesced loads, no barrier, no threadgroup memory; RMS: each simdgroup reduces the row's sum of squares with simd_sum, no barrier), opt-in f16.lm_head_rows = 2 / 4 / 8, wired into the fused prefill head and the decode dense path; test added. Queued after fold.sh (rows.sh: test gate, x4 race vs current / 4x4v8 folded). The head is ~3 ms of a ~16 ms decode token: also an S12 lever.
- 2026-12-10 02:03 head shapes x6 (medians, kernel / kernel): decode head (rms_row + dense, vs MLX rms_norm + matmul + argmax): 8x2 0.947, 4x4v8 0.895, 4x8v8 0.925; plain head (prefill, vs MLX matmul + argmax): 1.030 / 1.044 / 1.011 -> the vocab GEMV alone still trails MLX by ~2-4 % (rows layout next); the prefill gets the folded norm + head op (fold.sh) then a re-export. Shape decision after the fold / rows races.

### 2026-12-10 02:46 S10 certhead: stop racing the logits path, remove it
- The prefill's head (lm_head_last_opt + logits copy + host argmax) loses on both devices (Mac 1.06, iPhone 1.42)
  while the decode's certified fused head wins (Mac 0.895, iPhone 0.54). lk::text only needs the logits for sampling
  or top logprobs; a greedy request needs token 0 alone. Staged: a `prefill_tok` graph (prefill inputs, certified
  fused head, i64 token out) used for the final chunk of greedy requests (llama.cpp's backend greedy sampler and
  mlx-native's argmax do the same: an 8-byte readback). The plain head and the 1-row norm leave the E2E graph.
- 03:10 tooling: a race batch hung 10 min after xctrace attached (both processes asleep, no timeout anywhere). Every
  long-running race needs a wall-clock timeout that also kills its xctrace: run_cells BATCH_TIMEOUT_S (900 s).
- 03:58 fold result: folding the final norm into the dense head's single dispatch saves one dependent dispatch but
  makes EVERY threadgroup (~38k at NR 4) reduce the row's sum of squares behind a barrier: trace/trace 0.98-1.12 vs
  0.895 for the two-dispatch decode (lk_f16o_rms_row + dense). Lesson: a fold pays only when its per-threadgroup
  cost is below the saved dispatch (~1.5-2 us) divided by the threadgroup waves. Kept as opt-in f16.lm_head_rmsf.

### 2026-12-10 06:00 S10 Mac L1 complete: 792 / 792
- The last losers fell to graph changes, not kernels: the plain prefill head and its 1-row norm left the E2E (token-out
  prefill: the decode's certified fused head + an 8-byte readback, also on non-final chunks); fix A flipped
  proj2(enc) 15597 (0.979 x3). Tightest wins left: o(enc) 0.989, fc1(enc) 0.987, lmattn 0.986 (S12 margin watch).

### 2026-12-10 06:34 S11 start: cb idle is not residency-set size
- bench/kernels/cb_residency.py (prof-lokinfer overhead's measure(), one rmsnorm call at 1 / 1455 rows, 0..4000 extra
  64 KB allocations up and back down): GPU start latency 83-95 / 101-103 us and busy time flat; 0 residency commits per
  call. Rejected; the idle must come from inside the command buffer (dependent-dispatch gaps) -> measure on the forward
  pass (prof-lokinfer overhead / run).
- S11 measurement lesson: for ~35 min the whole Mac ran 4-7x slower (both engines, fresh processes, GPU idle 0 %
  between runs, no thermal / power / backup signal). A forward-pass sweep needs a canary per round (a cell with a
  known stable time: enc:s10) and must drop rounds that miss it, or the ratios silently swing either way.
- Correction (same day): the "machine-wide slowdown" was THERMAL THROTTLING: com.apple.system.thermalpressurelevel = 2
  (heavy) while pmset -g therm reported nothing; GPU 444 MHz / 2.4 W in prof-lokinfer power. The 28-cell rounds heated
  the Mac. I had skipped the documented forward-pass protocol (mac_wait_cool before every block). Read the thermal
  pressure level (mac_soc_temp.thermal_state), not pmset, and cool before every engine block.
- Process lesson (S11, 2026-12-10): ~2 h lost relaunching L2 runs (cool-down schemes, quiet-machine waiters, mid-run
  fixes). Estimate the wall time, launch one run, let it finish, analyse afterwards; record machine state per row
  (thermal, other processes' CPU) instead of waiting on it.

### 2026-12-10 14:53 S12 E2E Mac record: 10 cards ahead, machine sick again on the long cards
- Recorded today (one card per session, 10 s cool floor + pressure 0): clip-2s 1.46x, clip-5s 1.56x, clip-10s 1.41x,
  clip-30s 1.32x, auto-lang 1.52x, tts-dictation 1.39x, dictation-growing 1.53x, ctx-short 1.42x, ctx-long 1.27x,
  clip-2min 1.06x (TTFT vs best reference; TPOT 1.08-1.25x).
- clip-2min record 779-810 ms vs pilot 678-743 ms on the same build: encoder, prefill and decode all ~8-10 % slower ->
  GPU clock state, not code.
- clip-5min round 2 throttled (4256 vs 2086 ms) -> recorded 0.89x; clip-20min round 1 ran 11x slow (TTFT 139 s) and
  was stopped before writing. Health check: GPU 444 MHz at 24 % active, prefill:s10 226 vs 55 ms. The unhealthy state
  (11 d uptime, swap 14.4 / 15 GB) returned after ~3 h of records; a reboot fixes it.
- Harness: a > 300 s card ran 2 full warm-up decodes per round (`while n_warm < 3`) -> 4 x 20-min transcriptions per
  round, heating the Mac before the timed run. Long-card warm-up now decodes 64 tokens with the full prefill.

### 2026-12-10 15:38 S11 cb-idle item closed
- S11 cb-idle item CLOSED 15:38 (bench/kernels/cb_idle_fwd.py, real LM graphs, pressure 0 at start, GPU slow-clocked): big rows have NO hidden idle -- prefill:s111 (T=1473) span / kernel sum 1.00 (1 gap > 100 us, <= 1.0 ms), decode:s111 1.03-1.04; small s10 calls span / sum 1.42-1.61 with 3-26 gaps of 0.1-4.8 ms while the host queued the next kernel 0.2-0.9 us earlier = OS GPU duty-cycling (throttled clocks: prefill:s10 kernels 142 ms vs ~50 healthy), not the runtime. No-timestamp busy / kernel sum: 1.17 (s10 prefill), 1.13 (s10 decode). No runtime fix needed.
