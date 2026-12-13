# Qwen3-ASR-1.7B, f16, iPhone GPU (iPhone 18 Pro Max, Apple10, 112 GB/s, 9.0 TF/s measured)

Current state (2026-11-14): ahead of every baseline in every iPhone GPU case (llama.cpp, MLX Swift, Core AI, Core ML);
prefill 300 s 1494.8 ms vs Core AI 1512 (attention: full-block loads + 8 simdgroups; LM GEMMs >= 1024 rows on MPS).
Earlier (2026-11-13): default LM weights f16 [K, N] again (user: 12-bit opt-in; docs/models/qwen3-asr.md
"12-bit weights (opt-in)"). With 12-bit (opt-in): decode C = 480 25.3 ms = 96 % of speed of light (GPU busy 99 %, every 12-bit GEMV at
104-111 GB/s): done. Prefill 30 s 184 ms, GPU busy 99.9 %, GEMMs ~6.5 / 9.0 TF/s (72 %); the 12-bit unpack is ~38-41 ms
of a prefill call above 112 rows. Settings: models/qwen3_asr/runtime_options.json "iphone-gpu".
The phone is a scarce resource (user's): only when granted; /tmp/lokinfer-phone-disabled when taken back.

## 2026-11-09 · 12-bit weights as the GPU default · kept
- Result: decode -20 %, e2e 5 / 30 s -17 / -20 % (Mac -6.5 / -10 %); prefill pays the unpack (~38 ms per call).

## 2026-11-10 · 12-bit tensor-op GEMM (`_nax`, Apple10) for 33-112 rows · kept (rule)
- Result vs unpack + f16: T = 50 / 90 -34.6 / -9.3 %, T = 149 / 401 +11 / +43 % (each 64-row tile re-unpacks B).
- Decision: `f16.w12_path rows<=16:direct; rows<=112:tensor; *:unpack`.

## 2026-11-11 · MLX staged qmm port for > 112 rows · reverted
- Result: correct on device but 1.7-3.1x slower than unpack + f16.

## 2026-11-11 · w12u (next layer's unpack overlapped) · reverted
- Result: +9-10 % at 10 s, +2 % at 30 s.

## 2026-11-11 · decode attention 512 keys per split above C = 4096 · kept (rule)
- Result: -3.4 % at C = 6000; auto within 0.6 % up to 4096.

## 2026-11-12/13 · re-tests after shared changes · pass
- 233 passed (w12 / fused kernels + Qwen GPU model tests) with keep-alive (11-12) and with I4.6 .lkm v4 (11-13).

## 2026-11-13 · where the phone stands (profiles) · info
- Decode 96 % SOL: no decode work left on the iPhone. Prefill lever = GEMM / unpack, not dispatch (encode 0.58 us
  per kernel on decode).

## 2026-11-13 · `gpu.resident_at_load` on iOS · tests pass
- Deploy + w12 / fused / Qwen GPU tests: 233 passed. First-call timing on the phone not measured yet.

## 2026-11-13 · arena / scratch changes (I4.33) on iOS · tests pass
- Deploy + w12 / fused / Qwen / Kokoro GPU tests: 260 passed.

## 2026-11-13 · first call after load + warm-up call (I4.40) · no first-call cost on the phone
- Method: fresh LokiHost process per run (terminate, watchdog relaunch), decode C = 480 with a device KV tensor,
  load, 0.4 s idle, 3 calls 0.4 s apart, then back-to-back; alternating none / warm x2 (scratch init/phone_first_call.py).
- Result: first call 51.9 / 33.8 ms; later calls after 0.4 s idle 33-34 ms; back-to-back 25.9 ms. With a C = 1
  throwaway call at load (37.9 ms): the first real call 40.7 / 40.7 ms (its own 55 MB KV tensor's first use).
- Decision: the Mac's ~1 GiB driver wiring on first use (runtime-gpu.md I4.39) doesn't show here; no warm-up on iOS.
  What does show: +30 % on any call after 0.4 s idle (GPU clock ramp); decode runs back-to-back, so it costs once per
  utterance, not per token.

## 2026-11-13 · 12-bit weights made opt-in (user decision) · default back to f16 [K, N]
- User: "disable them for now and put them behind an option". build_generate's default is "kn" on every device;
  `lm_weights="w12"` or `LOKINFER_QWEN_W12=1` re-enables. What 12-bit gave: decode Mac −15 %, iPhone 33.3 -> 26.7 ms
  (−19.9 %); e2e Mac −6.5..−12.6 %, iPhone −17 / −20 %; prefill +5-20 % Mac / +26-56 % iPhone; LM 2.8 -> 2.0 GB.
  Details: docs/models/qwen3-asr.md "12-bit weights (opt-in)".

## 2026-11-13 · dashboard re-recorded with the f16 default (I4.47)
- iPhone GPU rows (25, thermal nominal throughout, transcripts golden): decode 33.2-38.8 ms, prefill 30 s 152 ms
  (no unpack: faster than 12-bit's ~184), e2e 5 / 30 / 300 s 809 / 3156 / 50576 ms.

## 2026-11-13 · row-stride padding on the iPhone (I4.43) · no gain
- Real prefill f16 GEMM, 4 Qwen shapes x M 401 / 2048, both tiles: pad 8 +0-1.2 %, pad 32 / 64 -0.7..+3.5 %. No API.

## 2026-11-13 · I4.50 decode stack A/B on the phone (ks8x1 + one-pass rms + K-split LM head + NE = 4) · kept
- Method: bench/llama_compare/iphone_setting_ab.py (one bench process per variant and round, thermal nominal per
  case), decode 2 / 30 / 111 / 300 s.
- Result: -1.2 / -0.6 / -1.0 / -0.8 % all together; ks8x1 alone +4.1 % at 111 s (the attention layout carried it).
- Decision: iphone-gpu defaults (runtime_options.json `_why_` entries). NOTE (2026-11-14): the 30 s case turned out to be
  bimodal per process (below), so the 30 s column of this A/B is within noise.

## 2026-11-13 · I4.50 on-device greedy loop (server message Greedy, feature "greedy") · kept
- Found: the e2e bench ran one RPC per decode step; the GPU idled between steps, +4 ms per token vs llama.cpp / MLX,
  which loop on the device.
- Change: `Greedy = 22` runs prefill-free decode steps back to back on the phone, CPU argmax of the f32 logits there.
- Result: e2e 5 / 30 s 724.7 / 2823 ms (golden), ahead of MLX Swift 749.8 / 2940.7 and llama.cpp 775 / 3025.

## 2026-11-13 · I4.50 MLX thin GEMM port (lk_f16t_gemm_thin_nt, f16.gemm_thin_max_rows) · kept at <= 128 rows
- Source: MLX steel_gemm_thin_nax (Apple10 tensor API, 32 x 32 block per threadgroup, K split 4, B straight from
  device memory). MLX Swift was ahead of us on prefill 2 / 30 / 60 s.
- Result (in-model A/B, prefill): thin <= 64 rows 2 s -10.1 %, with the SwiGLU split re-tuned -19.1 %; thin <= 160
  5 s -14.5 % but 10 s +12.8 % (wide M loses to the steel tiles) -> f16.gemm_thin_max_rows = 128 + swiglu_split
  "rows<=128:split" on iphone-gpu.
- After: prefill 2 / 5 / 10 / 30 / 60 s 35.15 / 48.14 / 66.24 / 145.56 / 263.58 ms vs MLX Swift 35.88 / 51.9 /
  71.2 / 145.68 / 272.92: all ahead, 30 s by only 0.1 %.

## 2026-11-14 · I4.50 decode 30 s anomaly · bench-protocol effect, under investigation
- Found: the bench's decode 30 s (step at C = 764, cache cap 1024) is bimodal per process: steady ~34.0 or ~35.7 ms
  over all 30 calls (LOKINFER_BENCH_DIST=1 prints per-call times); decode 10 s stays 32.2-32.3 in the same process.
  prof-lokinfer at C = 764 gives 32.9 ms (attention 1.2 ms), also with a filled cache of cap 1024 (the profiler's
  decode cache now has the bench's 1024 rounding and non-zero rows: the all-zero cache was not the cause).
- Tried: attention keys-per-split 64 / 128 / 256 in the bench: inside the bimodal noise.
- Probes (one process, scratch scripts, 8 s idle per variant): no prefill / prefill + idle / no encoder: all slow;
  KV capacity 1024..4096: slow, 6656: fast (looked like a size effect, but was not, see below); pre-touching the
  cache's pages and reserving 768 MB of address space per device tensor: no change. Per-kernel GPU times identical
  slow vs fast (sum ~32.1 ms); per-op CPU encode uniformly ~2x slower in the slow state.
- Cause (CB_TIMES per call): 2 command buffers per call = the early commit (gpu.early_commit 2: a ~10 us first
  buffer) then the rest; the GPU idles between them 2.4-3.4 ms in the slow state (0.6 ms in the fast one) while the
  CPU encodes ~200 dispatches. Same model, both caps, interleaved: early commit 34.6-35.3 ms, gpu.early_commit=0
  (one command buffer) 32.62-32.66, gpu.replay=1 (ICB) 32.47-32.52, steady in every round.
- In-model A/B (iphone_setting_ab.py, 2 rounds, cooled 8 s), base (early 2) / early 0 / replay 1: decode 2 / 30 /
  111 / 300 s 32.17 / 34.14 / 37.16 / 37.34 -> early 0 -0.8 / -4.3 / -8.0 / -0.4 %, prefill 2 / 30 s -0.5 / -2.3 %,
  e2e 5 s -1.2 %. Replay -0.9 / -6.7 / -8.5 / -0.6 % on decode but WRONG in the greedy loop (transcript diverges at
  token 2: the attention's host code reads pos -> recorded value; replay bug I4.51) -> rejected.
- Second A/B, early 0 / 16 / 64 (llama.cpp commits its first max(64, 10 % of nodes) nodes, ggml-metal-context.m:485):
  16 best everywhere: decode 31.70 / 32.23 / 33.79 / 36.84 ms (-0.9 / -1.3 / -1.8 / -1.0 % vs 0), prefill 2 s -0.9 %,
  e2e 5 s 700.0 ms; 64 between. The GPU starts on ~2 layers' work while the CPU encodes the rest.
- Decision: iphone-gpu gpu.early_commit = 16. Decode now ahead of llama.cpp's iPhone rows at 2 / 30 / 111 / 300 s
  (32.53 / 32.98 / 34.07 / 37.18), long-context margins thin (~0.8 %).
- Lesson: per-call times that are steady within a process but differ between processes, with identical per-kernel
  GPU times, point at command-buffer gaps; CB_TIMES (gaps between a call's command buffers) found it in one probe.

## 2026-11-14 · I4.50 NE = 4 vs fused prologue after the gap fix · NE = 4 off
- A/B (2 rounds): ne4 0 (fused QK-norm / RoPE / KV-write prologue) vs 1: decode 30 / 111 / 300 s -0.4 / -0.3 / -0.2 %;
  more key splits (kps 160 -> 31 at C = 4860) +0.7 % at 300 s. -> iphone-gpu f16.attn_decode_ne4 = 0.
- Rows recorded 01:15-01:25 (cooled, golden): all 25 iPhone GPU cases ahead of llama.cpp / MLX Swift
  (docs/models/qwen3-asr.md). Decode 2 s 31.68 ms vs the ~30.7 ms bandwidth floor.

## 2026-11-14 · I4.52 one-pass rms GEMV with 2 rows per threadgroup · no gain
- Why: prof-lokinfer at C = 4860 put the qkv rms GEMV at 87 % of peak (the other GEMVs 98-99 %).
- A/B f16.gemv_nk_rms = ks8x2 / ks4x2 vs ks8x1: decode 2 / 30 / 300 s -0.2..+0.3 % (noise). Kept 8x1; the 87 % is not
  recoverable time here (likely the qkv GEMV's share of ramp-up / the following attention's barrier).

## 2026-11-14 · I4.52 decode attention threadgroup size · no gain
- f16.attn_decode_nsg = 4 (MLX-like) with auto / 152 / 64 keys per split: -0.1..+0.7 % at decode 30 / 111 / 300 s.
  Details: kernel-decode-attention.md.

## 2026-11-14 · I4.53 encode thread QoS (gpu.encode_qos) · no effect, closed
- Idea: the 2x-slow CPU encode of some processes (I4.50) might be the server thread landing on efficiency cores (its
  QoS is never set).
- Method: iphone_setting_ab.py, 2 rounds, cooled; base / user-interactive / utility / early commit 2 + user-interactive.
- Result: decode 2 / 30 / 111 / 300 s, prefill 30 s, enc 30 s: user-interactive -0.6..+0.1 %, utility -0.6..+0.0 %
  (the thread's QoS doesn't move anything); early commit 2 with user-interactive still shows the gap (decode 30 s
  +12.1 %, 111 s +8.0 %).
- Decision: setting kept (default keep), nothing changed; early_commit 16 remains the fix. Retry only if CB_TIMES
  shows encode-bound gaps again with the 16-kernel first segment.

## 2026-11-14 · I4.60a / d MPS's NDArray matmul in-model on the iPhone (f16.mps_gemm_min_rows) · small win >= 1024 rows
- Method: the new opt-in path (qkv / o / down [N, K] GEMMs, residual via MPS's third source) checked first (nk GEMM
  tests on the phone: 148 passed with the MPS and tensor split-K variants), then iphone_setting_ab.py, 2 rounds, cooled.
- Result vs our tensor-op GEMMs: MPS from 2 / 400 rows: prefill 30 s (401 rows) +3.9 / +4.3 %, 111 s -0.9 / -1.0 %,
  300 s -1.8 / -1.6 %; from 1024 rows: 5 / 30 s +0.1 / +0.2 % (unused), 111 s -0.9 %, 300 s -1.4 %.
- So on the phone Apple's MPS kernel is slightly faster than ours above ~1000 rows and slower at 401. Decision pending
  the split-K A/B (I4.57), which targets the same large-row down projection.

## 2026-11-14 · I4.57 tensor-op split-K for the down projection (MLX's split-K NAX rule) · no gain, off
- Idea: MLX switches to steel_gemm_splitk_nax when K >= 3 max(M, N); Qwen's down (K 6144, N 2048) meets it at every
  prefill size, and we had no split-K on the tensor path.
- Built: lk_f16t_gemm_sk_nax_*_nt (threadgroup z = K slice, float partial planes) + lk_f16o_sk_reduce (+ residual),
  setting f16.tensor_splitk = 2 / 4 (shared partials buffer raised to 36 MB); nk tests on the phone: passed.
- A/B (2 rounds, cooled): S = 2: prefill 5 / 30 s +0.0 / +0.1 %, 111 / 300 s +1.2 / +1.4 %; S = 4: +0.0 / +0.7 / +0.0 /
  +0.2 % (at 111 / 300 s four planes don't fit the buffer: falls back). The float partials' write + read costs more
  than the extra threadgroups gain: our 128x128 grid already fills the GPU.
- Decision: off (setting kept). Retry only if a profile shows the down GEMM under-occupied at some row count.
- Same run: MPS >= 1024 rows (gpu.native_apple_kernels + f16.mps_gemm_min_rows): 111 / 300 s -1.1 / -0.9 % (with S = 2
  ignored there): consistent with the earlier MPS A/B. Not made a default yet (policy: beat it first, I4.60d).

## 2026-11-14 · I4.60e Core AI on the iPhone (Apple's closed stack) · ahead except prefill 300 s (verification pending)
- Harness: <baselines>/qwen3asr-coreai iOS app (Swift, Core AI public API: `prefill` over T - 1 tokens + `main` on the
  last one; decode = one `main` step at context C), the 3.2 GB f16 .aimodel specialized on the phone (111 s first load;
  the AOT iOS bundle is 9 GB), GPU-preferred + expectFrequentReshapes, 8 s idle per case, median of 5 (decode 30).
- Result (ms, Core AI vs lokinfer's recorded rows): decode 2 / 30 / 111 / 300 s 36.9 / 37.2 / 38.9 / 42.0 vs 31.7 / 32.1 /
  33.7 / 36.8 (ours -12..-14 %); prefill 2 / 30 / 111 s 161 / 270 / 602 vs 34.7 / 142.5 / 499 (ours ahead); **prefill
  300 s 1512 vs 1570: Core AI 3.7 % ahead** (per token it gets better with chunk size: 0.39 ms/token at 3920 vs 0.41
  at 1473; ours 0.40 vs 0.34).
- Verified: GPU only (device trace with the Core AI + Neural Engine + Metal instruments: 0 ane-hw-intervals rows, 3872
  GPU intervals); output: the same exported model gives torch's greedy tokens on the Mac. Rows recorded ("Core AI",
  iPhone GPU). Core ML on the phone crashed at its first prediction (no crash log; I4.60g).
- Our gap at prefill 300 s is long-context attention (profile of the 2048-row chunk: GEMMs 9.4-9.5 TF/s = the measured
  peak; attention ~4.3 TF/s, 15.8 % of the chunk; the 1872-row second chunk has ~2.7x the attention work). Fixes in
  progress (I4.60f): kernel-prefill-attention.md.

## 2026-11-14 · deploy / test-harness device selection fixed (lost ~25 min)
- "Device locked" deploy failures were an idle CoreDevice tunnel (xcodebuild then doesn't list the phone) plus DDI
  errors from the user's other paired iPhone (same name, really locked); pytest also connected to that other phone
  once it showed as connected. ios_deploy.sh / ios_test.sh / conftest.py / two benches now take the UDID from
  lokinfer.local.json first; ios_deploy.sh wakes the tunnel (devicectl device info details) and retries the build.

## 2026-11-14 · I4.60f tensor-op GEMM swizzle (MLX's swizzle_log 2 on its 's' / 'c' classes) · no gain
- Why: try to beat MPS's GEMM at >= 1024 rows with our own kernel before turning MPS on (policy). MLX's current
  matmul.cpp (NAX path) uses swizzle_log 2 on its 's' / 'c' device classes, ours is fixed at 1.
- Built: f16.tensor_swizzle (forced swizzle_log once the grid has > 3 row blocks; -1 = 1).
- A/B (iphone_setting_ab.py, 2 rounds, cooled; base / 2 / 0 / 3): prefill 111 s +0.3 / +0.3 / +0.1 %, 300 s +1.9 / +2.5 /
  -0.1 % (round 2 at 300 s noisy: 1503 -> 1528 base). Base round 1 at 300 s: 1503 ms (Core AI 1512).
- Decision: keep 1 (setting kept, default unchanged). Tile order is not where MPS's edge is.

## 2026-11-14 · I4.60f 128x128 tensor tile at >= 1473 rows vs MPS (A/B) · tile worse, MPS -1.5 / -2.1 %
- Why: last own-kernel lever on the large-row GEMMs before the policy allows MPS (the forced-tile test of 2026-11-07
  predates today's kernels).
- A/B (2 rounds, cooled; f16.tensor_tile = 128x128 forced, every GEMM in prefill 111 / 300 s has >= 1473 rows):
  128x128 +10.5 / +8.1 %; MPS >= 1024 rows -1.5 / -2.1 % (prefill 111 s 473.4 vs 480.5 ms, 300 s 1491.1 vs 1522.8).
- Tried and failed vs MPS's GEMM on the phone (policy evidence): tensor split-K 2 / 4 (I4.57), swizzle 0 / 2 / 3, 128x128
  tile; MPS ahead in 4 separate A/Bs. -> MPS for >= 1024-row GEMMs on iphone-gpu (encoder A/B pending before default).

## 2026-11-14 · I4.60f MPS default for the LM's >= 1024-row GEMMs, rows recorded · kept; Core AI beaten
- Method: encoder A/B first (enc 30 / 111 / 300 s with MPS +0.1 / +0.3 / +0.3 % -> encoder off), then bench_qwen3asr_iphone
  --record on the changed cases.
- Result: prefill 111 / 300 s 474.46 / 1494.84 ms (were 480.61 / 1512.50; Core AI 601.7 / 1511.9); e2e 111 / 300 s golden
  (14.90 / 37.23 s, thermal fair / serious: the faster older rows kept). 30 GPU Qwen model tests on the phone passed.
- perfdb fix found here: a "serious" run had replaced a faster "fair" row (only nominal rows were protected); thermal
  states are now ranked.

## 2026-11-14 · I4.60g Core ML on the iPhone · root-caused, recorded (behind us everywhere)
- Crash was not memory: the app console showed iOS MPSGraph rejecting the RoPE multiply (`operands don't have
  broadcast-compatible shapes`, then `shape for TensorData is not static`): cos / sin from `arange(q_len)` gave a second
  dynamic dim. Positions from the ids tensor fixed it (1-layer check unchanged); KV cap 5120, one MLState per case.
- Result: prefill 2 / 30 / 111 / 300 s 58.6 / 180.1 / 567.2 / 1680.6 ms, decode 2 / 300 s 46.4 / 103.0 ms (ours 34.7 / 141.5
  / 474.5 / 1494.8, 31.7 / 36.8).

## 2026-11-15 · P11 certified LM head (6-bit screen + exact rescore) · kept, default
- phase3-perf-ideas.md P11 (study: 6-bit screen keeps <= 24 of 151,936 rows on 697 real decode states, the winner
  always kept). Device-timed (run2, warm-up 20, 60 iters, 3 rounds + sustained 150-iteration blocks): dense head +
  GPU argmax 5.83-5.94 ms, certified 2.63-2.64 ms, the same token; thermal nominal. STT E2E (iPhone backend switched to
  the shipped decode.gpu graph): 55 / 55 identical to Python.

## 2026-11-15 · P5 / P11 in the real model on the phone (new on-device loop GREEDY_TOK) · P11 -11 %, P5 +0.5 %
- LokiHost's remote server got GREEDY_TOK (the decode loop of a token-in / token-out graph on the device; depth 0 =
  each step waited for, 1 = one step queued ahead). ms per decode step, old loop (generate graph + logits + CPU argmax,
  GREEDY) / decode graph (certified head) depth 0 / depth 1: s5 32.42 / 29.08 / 28.89, s30 33.40 / 29.54 / 29.44,
  s111 34.74 / 30.85 / 30.64. Tokens identical. P11 = -10.3..-11.6 % per step in-model; queuing ahead (P5) only
  -0.2..-0.7 % more (the step gap is already mostly hidden by early commit): P5 stays opt-in.

## 2026-12-07 · v0.0.3 T3: prefill 2 / 5 s regression x1.7 after the MLX removal · root-caused, fix found (applying)
- Symptom: re-record vs perf/tags/v0.0.2.json: prefill 2 / 5 s 57.3 / 79.0 ms vs 34.7 / 45.1 (10 / 30 s unchanged).
- Cause: iphone-gpu still had `f16.swiglu_split rows<=128:split`, tuned (I4.50) for the MLX-derived thin GEMM that the
  MLX removal deleted; on our own kernels the split path is the slow one (Llama 1B L1 race 2026-12-07: 128-row gate|up
  chain 15.33 -> 6.11 ms fused). Qwen also lacked Llama's own few-row GEMM keys.
- Search online first: MLX issue 3661 (skinny-M fp16 GEMM gap), MLX PR 3863 (qmm BM = 16 for small M), tessl split-K
  thin dispatch rule (K >= 2048, min(M, N) <= 128), Apple Metal performance primitives guide, BaseRT paper.
- Method: bench/llama_compare/iphone_setting_ab.py, process-level interleaved A/B, 2 rounds, phone cooled per case.
- Results (ms, prefill 2 / 5 / 10 / 30 s; v0.0.2 34.7 / 45.1 / 63.0 / 141.5):
  - base 57.3 / 79.2 / 62.7 / 141.5
  - fused SwiGLU only 39.7 / 48.5 / 62.8 / 142.0; + tensor_tile_swiglu 64x64 39.6 / 47.6 / 61.8 / 138.0
  - + Llama's few-row keys (thin 2-64, small tile <= 256, split-K >= 129, k64 65-128, few <= 16) 35.2 / 45.9 / 72.1 / 137.9
  - same with small tile <= 128 rows 35.2 / 45.9 / 62.0 / 137.8 (A/B3 round 1)  <- winner
  - same without split-K 35.2 / 46.0 / 78.4 / 137.9
- Lesson: per-model runtime options tuned against a kernel must be re-tuned when that kernel goes; the 149-row case
  (10 s) is slow on the one-simdgroup small tile, so its row cap matters per model.
- Tool fix: iphone_setting_ab.py dropped stderr (a variant came back "no result" with no reason): now kept + exit code.

### 2026-12-07: encoder 2 s +5 % vs v0.0.2 -> f16.tensor_small_min_rows

- A/B6 had shown the encoder at 2 s is faster WITHOUT the small one-simdgroup tile (-3.5 %) while 5 s needs it
  (+7.9 % without). The 2 s GEMMs are all <= 64 rows, 5 s has > 64-row ones -> new option f16.tensor_small_min_rows: the
  small tile runs only for min <= m <= max rows (row bands per GEMM size, as llama.cpp's Metal matmul dispatch picks
  kernels by batch size).
- A/B8 (iphone_setting_ab.py, 3 rounds, process-level): encoder:f16.tensor_small_min_rows=65 enc 2 / 5 / 10 / 30 s
  10.07 -> 9.25 (-8.1 %) / -0.2 / +0.1 / +0.1 %. Made the iphone-gpu default; recorded enc 2 s 9.285 ms (v0.0.2 9.292).

### 2026-12-07 14:45: prefill 2 s / 5 s still +2.9 / +3.2 % vs v0.0.2 (gate: > 1 % = regression)

- Re-measured 3 rounds (iphone_setting_ab.py, cooled): prefill 2s 35.68 ms (v0.0.2 34.66), 5s 46.50 (45.06).
- A/B of the GEMM paths added since v0.0.2 (2 rounds each): tensor_thin=0 -> 2s 43.1 (thin needed); tensor_small_max_rows=0
  -> 5s 48.7 (small tile needed); old split SwiGLU -> 54.4 / 77.8 (fused needed); tensor_splitk=1 -> no change;
  tensor_small_k64=0 -> 5s 45.77 / 45.79 (-1.9 %), 2s unchanged. k64 off fixes about half of 5s; 2s unexplained.
- Next: per-kernel profiles of the v0.0.2 build vs next on the phone (prefill 2s / 5s), k64 scope A/B (encoder 5 / 10 s).

## 2026-12-07 16:37 · v0.0.3 gate: prefill 2s / 5s x1.018 / x1.022 vs v0.0.2 · in progress
- Serialized per-kernel profiles (prof-lokinfer, iPhone GPU), v002 / next: prefill 2s e2e 34.69 / 35.60 ms, 5s 45.20 /
  46.19. Prefill 2s per kernel: rmsnorm_gemm_swiglu 13.51 / 14.12 ms (95 / 91 % mem SOL), gemm_add 10.05 / 10.21,
  rmsnorm_gemm (qkv) 4.67 / 4.84, lm_head 5.68 / 5.58, attention 0.53 / 0.51. Cause: v0.0.3 replaced the MLX-derived
  thin GEMM (rule: own code only) by our own lk_f16t_gemm_thin (2-64 rows) / small 32x32 tile (65-128 rows).
- Research basis (the thin GEMM's own sources, 12-08..12-10): MLX matmul.cpp case 2 (thin for M <= 64, row blocks
  first), the 48-row lesson: shift the last row block to a full tile (A in the cooperative tensor instead of a device
  view every K step). At 50 rows the 2nd block has 18 rows -> edge path. A/B (process-level, 2 rounds): base / shift /
  shift + SwiGLU K split 4 / thin up to 128 rows + shift, on prefill 2 / 5 / 10 s.
- A/B result (2 rounds, medians): base 35.66 / 46.37 / 61.86 ms; shift 35.28 (-1.1 %) / +0.1 / +0.2 %; shift + SwiGLU
  K split 4 +2.1 / +0.4 / +0.3 %; thin up to 128 rows + shift 35.30 (-1.0 %) / 41.59 (-10.3 %) / +0.4 %. WIN for 5 s:
  the 90-row GEMMs on the thin kernel instead of the 32x32 small tile. Adopted for the LM (f16.tensor_thin 2-128,
  shift 1), encoder pinned to its old 2-64 / no shift (encoder: scoped keys). Prefill 2s still ~x1.018 -> needs a
  kernel change; research pass running (MLX gemm_thin_nax / llama.cpp small-batch / Metal 4 tensor-op GEMM shapes).
- Recorded with the new default: prefill 2s 35.25 ms (x1.017), 5s 41.53 (x0.922); enc 2s / 5s 9.31 / 13.12 (unchanged).
- Research pass (agent; MLX matmul.cpp case 2 + steel_gemm_thin_nax.h + PRs 4640 / 4654, Apple MPP Programming Guide
  2.3.x, llama.cpp mul_mm_tensor.metal, metalBLAS flipt.h): our thin kernel = MLX's design except K split: MLX ks = 4
  (128 threads) at M < 2048, ours 2 (T3 tuning). Ranked levers: K split 4; BK 128 (Apple guide: "BK == 128 is a good
  starting point" on M5); one threadgroup over all rows; software prefetch only if under-occupied. A/B: plain ks 4,
  SwiGLU ks 1, both (2 rounds).
- K-split A/B (2 rounds): base 35.26 / 41.48 ms; plain ks 4 +0.8 / +8.3 %; SwiGLU ks 1 +2.4 / -1.2 %; both +3.0 / +7.0 %.
  FAILED (MLX's ks 4 does not transfer: our 2 is right on the A20). Next (code, opt-in): thin BK 128 (Apple MPP guide)
  and RB 2 (both 32-row blocks of a 64-row band in one threadgroup, reading each weight chunk together) - deploy + A/B
  queued after the Mac encoder A/B.
- Thin BK 128 / RB 2 (round 1, stopped early): base 35.36 / 41.58 ms; BK 128 45.03 / 57.63 (+27 / +39 %); RB 2 35.82 /
  45.08 (+1.3 / +8 %). FAILED both (BK 128: the 32x32x128 op on the A20 is far slower than two 64-deep ones; RB 2:
  half the threadgroups, the second block's reads gain nothing). 3 tries without a win on 2s -> compared with what
  v0.0.2 ran (own reading of our old dispatch, ideas only): at <= 128 rows the SwiGLU was SPLIT: one thin GEMM over the
  2N [gate ; up] rows (ks 4, float output) + lk_f16o_swiglu_rows, i.e. 2x the column blocks with one accumulator each.
  Try 4: our thin kernel with float output (OF) for the split path (f16.swiglu_split rows rule; lossless: float
  intermediate). Deploy + A/B (split up to 64 / 128 rows) queued after the Mac encoder A/B.
- 17:01 Try 4 result (iphone_setting_ab.py, 2 rounds, cooled): prefill 2s base 35.34 | split64 35.00 (-1.0 %) | split128
  35.00 (-0.9 %); prefill 5s base 41.63 | split64 41.68 (+0.1 %) | split128 40.35 (-3.1 %). WIN: iphone-gpu
  f16.swiglu_split = "rows<=128:split; *:fused" (2s vs tag 34.66: x1.010, at the edge; record pending). New kernel-test
  variant (thin 2-128 + shift + split128) + shapes 128x1024x3072 / 97x1024x1000; iPhone kernel test running.
- 17:22 prefill 2s confirm (3 processes): 35.00 / 35.02 / 35.03 ms = x1.010-1.011, still open. Try 5: K split of the
  split's float thin GEMM (f16.tensor_thin_f32_ks; v0.0.2's split ran ks 4, ours inherited ks 2). A/B 2 rounds: prefill 2s
  base 35.08 | ks4 34.94 (-0.4 %) | ks1 35.53 (+1.3 %); 5s base 40.07 | ks4 41.91 (+4.6 %) | ks1 39.34 (-1.8 %). Fewer
  output tiles (T = 50) want more K split, more tiles (T = 90) want none (the usual split-K rule: MLX / CUTLASS pick it
  from the tile count) -> the option takes a rows rule; "rows<=64:4; *:1" build + tests + A/B running.
- 17:41 K-split rule A/B (2 rounds): prefill 2s 35.07 -> 34.95 (-0.4 %), 5s 40.19 -> 39.36 (-2.1 %) -> iphone-gpu
  f16.tensor_thin_f32_ks = "rows<=64:4; *:1". Profile prefill 2s (next): e2e 34.72 vs v0.0.2 34.69; SwiGLU 13.66 (v002
  13.51), gemm_add 9.91 (10.05, now faster), rmsnorm + qkv GEMM 5.00 (4.67, 87 vs 93 % SOL) = the last gap. v0.0.2 had
  the same rms + GEMM structure; its qkv ran the removed MLX-derived thin GEMM. Try 6: plain thin K split per N
  (f16.tensor_thin_ks_n, qkv N = 4096): qkv ks 4 2s +0.2 % / 5s +3.0 %, ks 1 +1.0 / +0.3 % -> FAILED (base 2s 34.92 =
  x1.008). Try 7: qkv off the thin GEMM ("n<=2048:2; *:off" -> regular tensor GEMM) building.
- 17:44 Try 7 (qkv off the thin GEMM, regular tensor GEMM): 2s +2.5 %, 5s +4.5 % -> FAILED; the thin GEMM stays for every
  N. Both opt-in options stay (tested, documented): f16.tensor_thin_ks_n (per-N K split or off). RECORDED with the
  defaults (split SwiGLU <= 128 rows + K-split rule): prefill 2s 34.87 ms (x1.006 vs v0.0.2 34.66; 8 runs today
  34.87-34.96), 5s 39.36 (x0.874). No iPhone row flagged at the 1 % gate.

## 2026-12-08 · S7 first E2E audio rows on the iPhone: lokinfer vs mlx-audio-swift · measurement only
- Method: bench/e2e/iphone_baselines.py --quick (1 round x 2 repeats, cool-down per block), lokinfer through LokiHost
  (GENERATE with the PCM blob), mlx-audio-swift in its harness app (--asr-e2e: the library's generateSingleChunk
  steps, asyncEval decode). Prompt ids + output-id gates pass for both on 5 scenarios.
- Result TTFT / TPOT (ms), lokinfer vs mlx-audio-swift: clip-2s 69.6 / 25.0 vs 121.0 / 29.6; clip-10s 90.1 / 27.3 vs
  213.0 / 32.3; ctx-short 117.1 / 27.4 vs 230.3 / 32.4; auto-lang 89.2 / 27.6 vs 217.0 / 32.6; tts-dictation 133.0 /
  28.4 vs 270.0 / 33.6 (finals 1920 vs 2385 ms).
- Decision: TTFT 1.7-2.4x ahead, TPOT only 1.18x ahead: decode is where the iPhone margin is thin (L1 / L2 later).
  clip-2s TTFT (70 ms) is high relative to clip-10s (90 ms): look at the fixed cost of a short request in L2.

### 2026-12-08 21:15 S7 mlx-audio-swift long clips on the phone
- MLX's default buffer cache (up to the memory limit) made mlx-audio-swift peak at 7.9 GB on clip-2min (4 GB weights) and the phone SIGKILLed it without a jetsam report. Cache limit 512 MB (upstream's own iOS example value) gives 5.2 GB at the same speed. (Our pipeline load: GPU +4.1 GB, S4; our long-clip peak still to be measured.) Lesson: on the phone memory is a real E2E constraint; record peak footprint per engine in S7's memory column.

### 2026-12-08 22:30 S7 first iPhone record (vs mlx-audio-swift)
- lokinfer #1 on all 10 scenarios. TTFT lead is largest on mid clips (clip-10s 84.8 vs 211.8 ms, 2.5x) and smallest on ctx-long (501 vs 733 ms, 1.46x: text prefill dominates there). TPOT lead 1.16-1.22x, shrinking with context: 25.0 ms (clip-2s) -> 33.3 ms (clip-5min), mlx 29.8 -> 40.8. Both engines' TPOT grows ~33 % from 50 to 4k tokens of context: decode attention at long KV is the next iPhone lever (S10 L1 at the clip-5min shape).

### 2026-12-08 23:49 S7 record vs llama.cpp (iPhone): #1 on 10 / 10 cards
- Session 2026-12-08T23-10-42 (2 x 3): lokinfer #1 on TTFT, TPOT and final, 10 / 10 each. TTFT 2-3.7x (clip-2min 659 vs
  2043 ms), TPOT 15-30 % lower. Caveat: the phone reached thermal serious after round 1's llama.cpp block (llama.cpp
  r2 TPOT ~38 vs r1 ~32 ms); round-1-only numbers keep the same order (clip-2s TPOT 25 vs 29 ms).
- Incident: LokiHost got SIGTERM during the 300 s cool-down and its watchdog stopped; the bench sat 14 min in a 180 s
  TCP connect to a stale tunnel address. Fixed: 20 s handshake timeout + host redeploy on connect failure.

### 2026-12-09 00:37 S7 record vs transcribe.cpp (iPhone): #1 on 7 / 7 cards
- Session 2026-12-09T00-21-00 (2 x 3, weights sha256 checked): lokinfer #1 on TTFT, TPOT and final, 7 / 7 each.
  transcribe.cpp's decode is flat ~32.6-33.9 ms (ours 24.9-28.4); closest TTFT clip-5s 94 vs 105 ms.
- Tooling: the transcribe.cpp app sent no weights hash and the bench skipped assertion 6 silently (now a rejection);
  cold --console launches failed CoreDeviceError 10002 three blocks in a row (plain-launch kick + retry added).

### 2026-12-09 02:22 S8 streaming lever A/B (STT_STREAM, 1x)
- Window reuse (window cache + KV prefix reuse + tail-only prefill) is the lever: live-2min update p50 760 -> 511 ms,
  finalize 1282 -> 686 ms. Incremental mel and pipeline_depth 1 are neutral. Max update 1036 ms = the mel-clamp-raise
  update (all windows re-encoded): S10 lead.

### 2026-12-10 02:30 S10 iPhone L1: sweep tooling (prep while the Mac L1 finishes)
- Cells: the Mac E2E trace minus clip-20min (the only mac-gpu-only scenario); op shapes are device independent (same
  graph, iPhone options only pick kernels) -> 777 cells, 775 with a race case (bench/l1/iphone_cells.py).
- Found: the old `qattn` case raced plain GQA attention, but the E2E runs attention_qkv_opt (QK-norm + RoPE + cache
  write + attention). New `qlmattn` mirrors the Mac lmattn race (MLX side = mlx-qwen3-asr's decoder attention).
- New small-op cases both sides (KernelBench.swift + iphone_kernel_race.py): qemb / qembdev / qscatter / qaddpos / qcnn /
  qrms. The 622 MB embedding table stays resident on the phone across cases (not re-sent per case).
- Runner bench/l1/run_iphone.py: per chunk one MLX app launch + one lokinfer run back to back, order alternating
  (on-device timings drift across sessions), resumable, --score. Smoke: embdev 1 = 0.33.
- Gotcha: the installed LokiHost lacked the new rmsnorm_row_opt kernel ("unknown kernel") -> redeploy before a sweep
  whenever kernels were added since the last deploy.
- Gotcha (02:35): `until ! pgrep -f "scripts/x.sh"` inside a shell whose own command line contains that string never
  ends (pgrep matches the waiter itself). Wait on a log line or a recorded pid.
- 02:50 sweep chunk 0: race-tool bugs found on the phone (compile checks pass, remote run fails): mutable inputs (KV
  caches) must be device tensors; a graph ending in a view cannot return it as a remote output (return the op's own
  output). First losers: small-M encoder GEMMs (o(enc) 32 1.67, proj1(enc) 32 1.18), down 90 1.06. Single-pass noise:
  rms 1 0.79 vs 1.11 -> score from >= 2 passes.
- 03:12 thermal gating (sweep restarted): a 40-case chunk took the phone to "serious" on BOTH sides mid-chunk, and
  only our side waited for "nominal" first (iphone_wait_nominal inside ios_run_app's LokiHost restart) -> a bias in
  our favour plus throttling noise. Now every side starts cool, chunks of 10, each row records [ours, mlx] thermal and
  counts only when both are nominal / fair. Lesson: on the phone, gate every timed row on its recorded thermal state.
- 03:26 sweep throughput: a 10-case chunk took 400 s, 300 of them in ios_run_app's LokiHost restart waiting for
  "nominal" on a charging phone (it sat at "fair"). Since each row is gated on its own recorded thermal state, the
  waits accept "fair" (LOKINFER_WAIT_ACCEPT) and chunks are 25 cases (~1 min of app swap per chunk).

### 2026-12-10 06:02 S10 iPhone L1 is the focus (Mac L1 done 792 / 792)
- Interim 89 / 142 measured won; losers = encoder GEMMs incl. LN-fused at many M, window + short prefill attention,
  LM GEMMs. Read MLX's GEMM routing (matmul.cpp): thin NAX ks 4 at M <= 64, NAX split-K when K >= 3 max(M, N), regular
  NAX tiles BK 256 on 's' / 'c' devices. Ours: thin ks 2 on the encoder, BK 512 everywhere -> A/Bs queued (thin, attn
  simdgroups, encoder tiles, split-K) + BK 256 twins written (f16.tensor_bk), phone-tested after a deploy.

### 2026-12-11 09:14-10:00 S10 iPhone L1: fast loop, LM GEMM tile, iPhone counters
- Method change (user: "you work too slow", 2.6 cells/h overnight): no full sweeps; option A/Bs with iphone_tune.py
  (rotated arms vs stored MLX rows: 20-60 s per run) -> rules -> race ONLY the losers (`LK_ONLY=<file>` in
  bench/l1/run_iphone.py, 30 cells in 3-7 min). Phone queue kept full (chained scripts waiting on log lines).
- Window attention 103 rows: two-phase short-window kernel (all 4 key blocks' scores first, one max, then PV;
  LKT_WIN_V 272 / 304 / 312) x0.934 -> still 1.13 vs MLX. Kept as option, not flipped.
- LM prefill attention <= 130 rows: 2 simdgroups (`f16.attn_tensor_sg_short 130:2`) x0.944-0.981 at 96-125 rows
  (8 rotated rounds). Flips 88 / 120 / 122.
- LM GEMMs (88-500 rows; 107 of 128 losers): 64x64 NAX tiles beat the picker's 64x128 by 2-4 % everywhere
  (128x128 = MLX's phone config is x1.03-1.25 for ours), MPS mixed (down 226 x0.92, 122 / 442 x1.07-1.10).
  New `f16.tensor_v4` (half4 fragment loads in the K loop + half4 full-tile epilogue with bias / residual; ours stored
  8 scalars per fragment behind 4 runtime flags): with 64x64 qkv x0.948-0.968, o x0.953; down (K 3072) x1.01-1.03 ->
  `f16.tensor_v4_max_k 2048`. Loser re-race part 01: 10 / 32 flipped (qkv 123-181, o 174, gateup 174).
- Still losing after the rules: down 118-127 (1.14-1.29: rows <= 128 take the thin path; MLX takes split-K NAX for
  K >= 3 max(M, N) -> tune queued), encoder o / proj1 at 26-32 rows (1.20-1.33, a flat ~0.45 ms per 8 calls = ~40
  GB/s: launch-bound -> split-K tune queued), fc2 383 1.14.
- Gotcha: iphone_tune's "est vs MLX" uses stored MLX rows; between sessions the phone's state moved it by up to
  +-40 % (encoder qkv 1455 est 1.05 -> 1.46). Trust only arm ratios inside one run; confirm flips with a race.
- Gotcha: a new runtime setting needs its entry in src/runtime/options.cpp or every test fails at compile
  ("unknown runtime setting") -- 192 phone failures in 8 s, not a kernel bug.
- iPhone GPU counters now work from the CLI (`prof-lokinfer trace -t limiters`, see docs/profiling.md): first reading
  on the qkv 150 GEMM: buffer read limiter 64 %, ALU limiter 52 %, compute occupancy 13.6 %.

### 2026-12-11 11:15 -- 12-min phone stall: MLX app left under LokiHost's bundle id

- Symptom: after the user handed the phone back, `iphone_wait_nominal.py` looped (launch "succeeded", port 47800
  refused). A `devicectl device capture screenshot` (no GUI needed) showed "MLX Swift Llama 3 baseline" in front:
  a baseline run killed at the 10:00 pause never reached `ios_run_app.py`'s finally, so MlxLlama3.app stayed installed
  under the shared bundle id `lariaus.lokinfer.testhost`.
- Fix: reinstall `build/ios-xcode/Release-iphoneos/LokiHost.app` -> nominal in 5 s. `iphone_wait_nominal.py` now
  reinstalls LokiHost after every failed launch attempt, so this heals itself.
- Tip: phone stuck? `xcrun devicectl device capture screenshot --device <udid> --destination x.png` shows what runs.
- Applied meanwhile (phone idle): BK 256 split-K twins (`f16.tensor_splitk_bk` = 256, MLX's split-K NAX K step for
  K <= 4096); Mac splitk tests 256 passed; deploy 14 + phone test + LM down tune (g9) queued.

### 2026-12-11 12:35 -- rules exhausted on LM qkv / o mid + down; split-K grid change from MLX's source

- Batched loser race (j1): 28 / 68 flipped by the new rules (thin_rows / thin_rows_bigk, encoder split-K 64 rows); L1 ~695 / 777.
- Rule options exhausted: swizzle 0 / 1 / 2, tile 64x128, v4 off flat (+-3 %) on qkv 146-200 and o 324-444; down 148-478:
  split-K off / 4 / BK 256 flat, tile 64x128 3-6 % (not enough for 1.10-1.15x).
- Research: MLX's split-K NAX (matmul.cpp in the phone app's mlx-swift checkout, steel_gemm_splitk_axpby_nax) dispatches
  a 1D grid, partition-major, "to prevent driver/HW from using its own heuristic to exploit 2D locality"; partitions 2048
  + 1024 for K 3072; Dtile.store of whole fragments. Ours: 2D grid (z = partition), scalar partial stores. Newer MLX
  (issue ml-explore/mlx#3797) gates NAX split-K at M.N >= 2048^2, K >= 10240 -- not the phone build's rule.
  Apple MPP guide (tech talk 111432): sweep tiles per shape, watch occupancy and edge quantization.
- -> deploy 16: f16.tensor_splitk_grid1d (1D partition-major grid + float4 partial stores), tune on down queued.
- kcompare: counters came back empty (0 rows) from both generated and hand templates in the k1 run although the hand
  template recorded 31 at 09:47; the templates are equivalent (diffed) -> runtime cause; repro queued (k2).

## 2026-12-11 13:51 LM down: tile combos lose, 4-way split-K helps

- g15 tune (1D grid on, est vs our baseline): 64x128 / 128x128 tiles are worse on every down cell (+3 to +19 %).
- 4 splits instead of 2: 312 rows 0.946, 244 0.978, 478 0.982, 444 flat. Set `f16.tensor_splitk *:4`.
- The encoder keeps `*:2` through a new `encoder:` override: 4 splits cost 4 % on fc2 383.
- In the LM, only down takes split-K above 128 rows (o has K = 2 * N exactly, which fails the K > 2 * max gate).
- The re-race of the 80 losers (r10) runs with this rule.

## 2026-12-11 14:05 kcompare down 312: counters still missing

- Both traces recorded only one counter, "RT Unit Active", always 0. The comparison table came out empty and no verdict rule fired.
- The plistlib template has the same counter and shader-profiler fields as the hand-saved one that recorded the 31 limiter
  counters at 12:35, so the template is probably not the cause.
- Differences that remain: kcompare attaches to LokiHost (`--attach`) and runs the binary in `tools/prof-lokinfer-rs/target`;
  the working run used the `tools/prof-lokinfer` wrapper.
- k4 (queued after r10) reruns the working command with the generated template, to isolate which one it is.
- The MLX side's 3-minute run left the phone at "serious" heat; I stopped the wait for "nominal" after 8 minutes, since the
  races check heat themselves.

## 2026-12-11 14:25 LM qkv / o (K 2048, N 4096 / 2048) still lose 1.03-1.16 after r10

- MLX on the phone: `MLXFast.rmsNorm` + `matmul` = a separate rms kernel + `steel_gemm_fused_nax` 128x128, bk 512, wm 4
  wn 4, swizzle_log `tm <= 3 ? 0 : 1` (default arch branch of `steel_matmul_regular_axpby_nax`). Ours has the same
  structure: `lk_f16_rmsnorm` into a workspace, then the tensor GEMM (64x64 rule). Tile / swizzle / v4 tunes were flat.
- Read online: "Lazy Pre-Norm" (PyTorch, "Towards free normalization") and FlashNorm (arXiv 2407.09577). Gamma folds into
  W; rstd scales the output rows in the epilogue. Here that saves only the M x K workspace write + read (~2 % at 226 rows), so it is not
  enough on its own.
- Next: kcompare qkv 226 (k5, after k4 shows whether the counters work through the wrapper) to see which limiter
  separates us from MLX before changing the kernel.

## 2026-12-11 14:30 iPhone counters never worked: correction

- k4 reran the "working" 12:35 command with the generated template: 0 counter rows. The 12:35 log says "Trace file
  already exists". Its data came from the 09:39 trace, whose toc says device = macOS. So no iPhone trace
  has ever recorded the limiter counters; every one gets only "RT Unit Active" = 0.
- Likely cause: the template stores the counter profile per GPU device id (`counterdeviceinternal` = the Mac GPU). The
  fix needs one template saved in Instruments with the iPhone selected (GUI step). prof-lokinfer.md item 7 is corrected.
- So no kcompare for now; the phone runs g16 instead: a wide tune of the LM qkv / o losers over the options not tried on them yet
  (MPP matmul2d 64x64 / 128x128, BK 256, the specialized full-tile kernel, the volatile barrier, naxr).

## 2026-12-11 14:50 iPhone counters: root cause found

- Each GPU numbers its counter sets differently. On the A20, profile 1 = one ray-tracing counter and 3 = "Performance Limiters".
  Our `+Metal GPU Counters` instrument added a second, dead instance.
- Even with profile 3 alone, Instruments 27.2 records one counter id on the A20 (`RT Unit Active`). The A20 limiter counters
  are not exposed through xctrace on this Xcode.
- The route that should work: a GPU capture replayed with `gpudebug -d <iphone>` + `profile run` (per-dispatch cost +
  counters). It needs Xcode running WITH the iPhone visible to its device browser: with Xcode opened hidden, `gpudebug
  --list-devices` still shows the Mac only.
- Tool fixed: template v4 = profile 3 without the extra instrument; kcompare errors on a counter-less trace. Docs:
  prof-lokinfer.md items 6-7.

## 2026-12-11 15:50 -- re-races exhausted, back to kernels (755 / 775)

- r15 re-race of the 20 losers: +0. Every remaining loser is a real gap, not heat noise.
- Option tunes on the encoder GEMM losers (g18: mpp, bk256, fast, vb, naxr, 64x128; g19: split-K 2 / 4 up to 4096 rows):
  nothing flips 1455 fc2 / qkv / proj2 (best 1.007-1.07 vs MLX) or 383 fc2 (1.085-1.10). 1455 fc2 split-K 2 = 1.025.
- MLX source read (matmul.cpp + steel/gemm/gemm_nax.h + nax.h): the phone ('p' arch) takes the default NAX tile 128x128,
  BK 512, 4x4 simdgroups, swizzle 1 above 3 row blocks; the K loop loads A / B straight into registers each 32-deep step,
  one `threadgroup_barrier(mem_none)` per BK, no prefetch, matmul2d(16, 32, 16) per simdgroup. Ours is the same loop,
  yet our 128x128 loses to our 64x64 on the phone while MLX's 128x128 beats our 64x64 -> look at the launch (grid order /
  swizzle) next (g21).
- New kernel `lk_f16_rmsnorm_v4` (f16.rmsnorm_v4): MLX's rms shape (half4 reads, cols / 4 threads) for the workspace
  rmsnorm of the LM qkv / gate-up GEMMs. Not bit-equal to lk_f16_rmsnorm: the x^2 sum order changes rstd by a float
  ulp, which flips some half roundings of the normalized row (1-2 output ulps on 0.3-10 % of outputs); test bound +2 half
  ulps of h per element. Tune on the 9 LM qkv losers = g20.

## 2026-12-11 16:20 -- the 0.58 was a measurement fault; the count was inflated

- Worst cell qkv 387 (1.72, the "min 0.58"): an isolation tune ran it at 6.48 ms (MLX 6.2, same kernels as 384 / 386),
  while 388 ran 11.3 -> 8.0 ms in the same session. A transient GPU slowdown (+70 %, decaying over ~1 min) hits random
  cases; 387's bad row was also taken with the phone "serious".
- The scratch L1 counter accepted rows where one side ran "serious"; bench/l1/run_iphone.py's score never did. With the
  same rule: 731 / 775 won (not 755), min 0.56 (gateup 134 1.80).
- Race tool fix: transient guard. A losing pair whose side ran > 15 % above that side's best time in the earlier races
  is marked "suspect" and re-raced once at the end of the run; suspect rows score only when the cell has no clean row.
- rms_gemm_epi (FlashNorm-style rmsnorm deferred to the GEMM's output rows): phone-correct (192 passed) but x1.03-1.09
  slower on 8 / 9 LM qkv shapes; faster only at 1167 rows (x0.94). The gamma multiply on every A fragment load costs
  more than the workspace write / read it saves at these sizes (matches PyTorch's "gain disappears as K / N grow").

## 2026-12-11 17:10 compile-time specialization for any M (tensor_fastm)

- The specialized full-tile GEMM (tensor_fast: nested K loop, one barrier per BK, no edge checks) beat the general
  kernel by 3-8 % but only ran when M % BM == 0. lk_f16t_gemm_naxm keeps that loop for every full row tile and runs
  the guarded loop only in the last (edge) row tile -- MLX's align_M = false variant (gemm_nax.h).
- Tune on 10 LM qkv losers: 64x128 tile at 387-515 rows x0.93-0.95; below 230 rows no gain (x0.98-1.05). Rule
  f16.tensor_fastm_rows 380+ on 64x128. Race: our qkv times dropped on all 18 cells 382-515 (e.g. 515 8.29 -> 7.50 ms,
  442 7.13 -> 6.95); 5 cells flipped, 4 near-ties flipped the other way because MLX ran faster than in its earlier rows.
- Next: the same kernel with the epilogues (bias / residual / GELU / clamp) and [K, N] weights, for the encoder
  (fc2 383 = the worst cell: MLX's x @ W^T with bias in the GEMM vs our [K, N] general kernel + split-K 2) and LM o.

## 2026-12-11 evening: edge tiles, per-shape gates (756 -> 765 / 775)

- Shifted edge tile (rows [M - 32, M), unguarded loop) + idle simdgroups that own no rows keep only the barriers (MLX
  gemm_nax.h `has_output`): the shift alone lost on thin edges (8-30 rows); with the idle skip it wins there too: LM qkv
  146-200 x0.89-0.95, LM o < 400 (epilogue GEMM) x0.90-0.94, LM down split-K x0.94-0.98, encoder 383 / 1455 x0.91-0.99,
  rms+GEMM (qkv 1024+) x0.94-0.97.
- Guard race caught 8 shapes slower under the broad shift rules (qkv 414-508, down 385-444, x1.03-1.10) -> per-shape row
  gates (f16.tensor_fastm_shift_rows / f16.tensor_sk_shift_rows / f16.rms_gemm_shift / f16.tensor_fastm_tile_rows):
  those rows keep the old code. Rule: specialize per shape, never regress.
- Dead: embedding vec / group shape (noise), thin off at down 88 / 90 (noise), rms+GEMM 128x128 (x1.02), in-K-loop rstd
  (FlashNorm-style sum of squares per loaded fragment: x1.05-1.09 slower, deleted).

## 2026-12-12 -- L1 closed, L2 38 / 38

L1 closed by the user at 765 / 775 won (min 0.94 / avg 1.33 / geomean 1.29 / max 3.57): "good enough". The two
unraced MPS-off rules (LM 1024+ rows) were reverted so the shipped options match the recorded scorecard; they stay a
lead (g58 tune: down x0.91-0.94, o x0.93-0.99, qkv 1459 unfused x0.95).

L2 (forward passes, 38 shapes = the Mac list minus clip-20min) vs the fastest reference per shape: 38 / 38 won, min
1.004 / avg 1.19 / geomean 1.16 / max 2.11. Encoder 1.44-2.11x (MLX Swift), prefill 1.03-1.21x, live tails
1.02-1.15x, decode 1.004-1.04x vs llama.cpp Metal / MLX Swift (weight-read bound: every engine is close). Thinnest:
decode at short context (s2 @51 1.004x), prefill s2 1.03x, the 44-row tail 1.02x. Rows: perf/l2/qwen3asr-iphone-l2.jsonl.

## 2026-12-12 -- L3 re-recorded: 11 / 11 #1

The E2E page rows dated from 12-08 / 09, before the 12-10 / 12-11 L1 kernel rules, so the cards were re-recorded with
today's build. Session 2026-12-12T19-37-40: lokinfer, llamacpp, mlx-audio-swift, and transcribecpp, 2 rounds x 2
repeats, 47 min, 44 rows. lokinfer is #1 on 11 / 11 cards for both TTFT (1.56 - 2.88x) and TPOT (1.15 - 1.20x).

Short cards got faster than the old rows:

| card | TTFT now | TTFT 12-08 / 09 |
|---|---|---|
| clip-2s | 43 ms | 68 ms |
| clip-5s | 51 ms | 94 ms |
| clip-30s | 175 ms | 192 ms |

The long and context cards came out slower than their old rows: ctx-long 485 vs 407 ms, clip-5min 2333 vs 2014, and
ctx-short 128 vs 112. The phone ran warm through the whole session: thermal state fair / serious, with 300 s
cool-downs. This was not investigated (the user accepted L3).

Two lessons:
- The tuned iPhone runtime options ride in the exported package's .skel metadata. A kernel rule changed after the
  last export does not reach the E2E run until the package is re-exported. bench/e2e/iphone_baselines.py now
  re-exports Qwen before the lokinfer runs.
- Core AI specializes its .aimodel on the phone (3.2 GB -> ~9 GB of scratch) and fills the disk without an error.
  docs/big-models.md has the cleanup.

All scorecards: docs/impl-notes/qwen3-asr-iphone-l1-scorecard.md (L1 + L2 + L3).
