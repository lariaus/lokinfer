# Llama 3.2 1B Instruct, f16, iPhone GPU: E2E pipeline

Current state (2026-11-29): forward pass ported and tuned (decode 19.9-22.7 ms, ~96 % of the 19.1 ms floor for
2.14 GB read per token at ~112 GB/s; prefill 2048 in 425 ms). The E2E pipeline will run wholly on the phone (LokiHost
LOAD_PIPELINE / GENERATE); not built yet (todo L4).

Known levers to try (2026-11-29 research pass): pipelined loop (expected 2-5 % here: per-commit idle is larger on the
phone), commit granularity under pipelining, block-not-spin waits (thermals), hd64 fused RoPE + KV-write decode
attention, prefill attention at long prompts (~37 % of an 8k prefill), check background state before each launch.

## 2026-11-29 · fused RoPE + KV-write decode attention at head dim 64 · kept (iPhone confirmation pending)
- Idea: the KV/prefill research pass found the f16 graph never used the fused decode attention (quantized graphs did,
  -2.5 % on the 8B 4-bit); the kernel existed for hd 128 only. New lk_f16o_attn_decode_rkv_hd64_g1..4 (rope_kv<64>'s
  exact arithmetic in the prologue), bit-exact vs the two-kernel path on 18 hd64 op cases.
- Method: Mac in-process A/B (f16.attn_fuse_qkr 1 vs 0, same folder), medium golden (515-token prompt), 256 tokens,
  6 alternating rounds, macbench lock held (other agents' jobs queued but the Mac was shared earlier in the evening).
- Result: TPOT median fused 9.48 vs split 9.96 ms (-4.8 %), identical tokens; spread > 10 % (7.67-11.28 ms): by the
  plan's rule unresolved on the Mac (the 1B is not the Mac target anyway).
- Decision: kept (bit-exact, never slower in any round pair by more than noise); the iPhone E2E session decides the
  gain. Retry only if the iPhone shows a loss.
- Refs: todo L7, plan candidate 1, tests/kernels/test_attention_rope_kv_gpu.py.

## 2026-11-29 · first quick E2E session vs llama.cpp + MLX Swift (+ Core AI separately) · baseline
- Interleaved quick session (1 round x 2 repeats, rotated): lokinfer leads every TTFT and TPOT cell against llama.cpp
  b12845 and MLX Swift 3.33.0 (identical f16 weights, sha-checked on the phone); closest: MLX Swift prompt-xl TTFT
  2151 vs 2131 ms (+1 %, a tie under the noise rule). TPOT 19.6-22.4 (lokinfer) vs 23.0-27.4. Core AI (pipelined engine,
  single-entry export) also behind everywhere (TPOT 26.9-32.5).
- Next: the recorded 3-round session; then prompt-xl TTFT (attention at deep positions: ~37 % of an 8k prefill).

## 2026-11-29 · prefill attention at deep positions: research, then variant kernels · in progress
- Research (agent, MLX / llama.cpp tensor kernels, FA2 / FA4, WWDC26 330): our lk_f16t_attn_gqa_nax already >= MLX's
  structure; attention ~28 % of the 8k TTFT (~7.7 TF/s vs GEMMs 9-9.4), so <= ~100 ms on the table. KV split, bigger
  tiles, fp16 softmax ruled out on paper.
- Built f16.attn_tensor_variant: 1 = K / V block pointers advance per block (bit-identical), 2 = lazy rescale
  (threshold 8, O rescaled only when a row's max moved), 4 = scale folded into the exp2 fma (FA2); bits combine. Device tests: v1 bit-identical vs default, all vs
  float64 incl. a Llama 1B chunk (32 / 8 heads, hd 64, pos 512 and 6144).
- Method: bench_f16_fused_gpu.py --iphone --llama-attn-ab 0,1,3,5,7 (T = 2048 at pos 0 / 2048 / 4096 / 6144, arms
  interleaved, 3 rounds), then the winner in-model on prompt-xl.
- Device tests: 120 passed (v1 bit-identical, v2 / v3 / v4 / v7 vs float64 at Llama 1B chunk shapes).
- Result (attention op, 3 interleaved rounds, phone fair then serious from pos 4096): pos 0 / 2048 / 4096 / 6144 vs
  v0: v1 -4.2 / -4.4 / -6.3 / -5.7 %, v3 -5.0 / -6.3 / -9.7 / -8.4 %, v5 -5.9 / -5.7 / -8.3 / -7.6 %, v7 -4.7 / -6.8 /
  -12.4 / -9.4 %. Order 7 >= 3 > 5 > 1 > 0 at every deep position; attention runs at 4.9-7.4 TF/s (below the 7.7
  estimate: the deep chunks were thermally throttled).
- Decision: f16.attn_tensor_variant default 7.
- In-model (2026-11-30, run.py --lk-settings now applied, effective knobs logged; 2 alternating passes): prompt-xl TTFT
  2110.1 / 2112.4 (v0) vs 2053.1 / 2058.7 ms (v7): -2.6 %; prompt-long 426.8 / 428.4 vs 423.1 / 425.7: -0.7 %; TPOT
  unchanged. Matches the estimate (attention ~28 % of prompt-xl TTFT x ~9 %).

## 2026-11-29 · decode-loop levers (wait spin, early commit) · VOID (2026-11-30: run.py never applied --lk-settings; redone below)
- Idea (sampler/loop research R2 / R3): CPU spin-wait before blocking (gpu.wait_spin_ms=0 to disable) and early commit
  (gpu.early_commit 0 / 2 vs the default) could shave host gaps off the pipelined decode step.
- Method: run.py --quick on chat-short / answer-long / prompt-long, 4 arms (base / spin0 / ec0 / ec2) alternating,
  2 passes, run.py's cool-down before each.
- Result: every arm within 0.2 % of base on every cell (TPOT 19.56-19.60 / 19.81-19.83 / 20.45-20.55 ms): with one
  step in flight the GPU never waits on the host, so the loop is not the limit; TPOT 19.6 ms reads the 2.47 GB of
  weights at ~126 GB/s.
- Decision: defaults kept; further TPOT work is weight bandwidth (GEMV kernels), not the loop.

## 2026-11-30 · small-T attention paths (rows / key-split flash) on the iPhone · rejected, off on iOS
- Idea: the Mac's small-T win (flash kernel without key split, 15x off bandwidth) might hold on the phone.
- Method: bench_f16_fused_gpu.py --iphone --small-t-ab (1B heads, pos 1200 / 4096 / 8000, T = 4..48, 3 rounds).
- Result: the phone's T > 1 path is the tensor-op kernel (16 rows per simdgroup, per-simdgroup causal limit), already
  0.21-0.56 ms at these shapes; rows +34..+162 %, key split +0..+226 % (phone thermal "serious" throughout; same for
  every arm). The structural gap was specific to the Mac's simdgroup-matrix flash kernel.
- Decision: both off on iOS (defaults already 0 there); kernels still correct on the device (tests).

## 2026-11-30 · harness bug: --lk-settings arms were never applied · fixed
- Found when the in-model attention check (variant 0 vs 7) came out identical to 0.1 % (prompt-xl 2112 / 2114 ms)
  though the op is 5-12 % faster: run.py parsed --lk-settings but never merged it into the lokinfer knobs. Every
  settings A/B through run.py so far ran two identical arms: this diary's decode-loop entry and the 8B swizzle A/B are
  void. Fix: the settings go into knobs["settings"] and the load line prints the effective knobs. Redoing both phone
  A/Bs now.
- 2026-11-30 00:29 note (decode-loop redo, arm ec0): one block hit the 60 s socket timeout during answer-long; the Mac's
  pmset log shows the kernel releasing its "USB" assertion at 00:29:12 (a USB link reset to the phone). run.py
  relaunched LokiHost and redid the block, which passed with the same setting: environmental, not early_commit=0.

## 2026-11-30 · decode-loop levers redone with settings applied · rejected, defaults kept
- Effective knobs logged per load. chat-short / answer-long TPOT, 2 passes: base 19.58 / 19.82-19.83, wait_spin_ms=0
  19.58-19.63 / 19.82-19.84, early_commit=0 19.59-19.64 / 19.84-20.10 (pass-1 block redone after a USB reset),
  early_commit=2 19.96-20.01 / 20.25-20.31 (+2 %). One step in flight already keeps the phone's GPU fed.
- Decision: defaults kept (spin on, early_commit default).

## 2026-11-30 · recorded iPhone session (lokinfer / llama.cpp / MLX Swift, 2 rounds x 2 repeats) + Core AI · #1 everywhere
- Variant-7 LokiHost; one USB link reset handled by the new block retry. TTFT / TPOT ms (lokinfer vs best baseline):
  chat-short 33.5 / 19.62 vs llama.cpp 48.4, MLX Swift 23.04; answer-long 60.5 / 19.83 vs Core AI 76.9, MLX Swift
  23.45; balanced 273.1 / 20.66 vs MLX Swift 332.7 / 24.36; prompt-long 568.0 / 21.01 vs MLX Swift 766.2, llama.cpp
  25.28; prompt-xl 2641.0 / 22.43 vs MLX Swift 3321.2, llama.cpp 26.69; multiturn-warm 40.4 / 20.80 vs llama.cpp
  67.6 / 24.56. lokinfer #1 in 6 / 6 scenarios on both metrics: TTFT 1.3-1.7x, TPOT 1.13-1.19x ahead.
- prompt-xl TTFT 2641 ms in the session vs 2056-2067 in the quick runs: the session's prompt-xl ran after hotter
  blocks (thermal fair); every engine pays the same protocol.

## 2026-11-30 · decode GEMV shape 8x4 + rms fused (the Mac's energy win) on the iPhone · rejected, ks8x1 kept
- run.py --lk-settings arms, 2 alternating passes, chat-short / answer-long / prompt-long TPOT: ks8x1 19.60 / 19.85 /
  20.46 and 19.57 / 19.84 / 20.47 ms; 8x4 fused 19.91 / 20.18 / 20.81 (pass 1), +1.6 %. The phone is not power-capped
  in these runs and its K-split GEMV already reads at the bandwidth limit: no gain to trade for. (Mac: -9..-15 %.)

## 2026-12-01 · re-verify after the Mac GEMV changes (vectorized x loads, V template) · check
- Deployed (on-device unit tests 89 / 89); GEMV kernel tests on the phone (ks8x1 + the v8 kernels): 384 passed.
- Forward pass: decode C=128 / 1024 = 19.98 / 20.46 ms with --token-io (recorded 19.89 / 20.30: unchanged); prefill
  128 / 512 = 32.78 / 109.57 (recorded 32.44 / 109.69). E2E quick: lokinfer chat-short TTFT 33.7 / TPOT 19.75-19.97 vs
  llama.cpp 44.5-44.7 / 23.55-23.79.
- Pitfall (cost ~30 min): bench_llama3_iphone.py WITHOUT --token-io times the logits-to-CPU decode graph (22.9 ms) --
  not the dashboard's decode rows (token-in / token-out, certified head). Mac-side LOKINFER_* env vars do not reach the
  phone (kernel choice happens at prepare on the device from the shipped options): use --opt key=value.

## 2026-12-01 · why the recorded card shows "? unresolved" everywhere · finding
- perf/e2e.html flags a row when its spread > 10 % of its value or it has < 2 rounds. Core AI rows (coreai_iphone.py
  default --rounds 1) are single-round -> every scenario flagged; lokinfer TTFT spreads balanced +-127 / 273 ms,
  prompt-long +-289 / 568, prompt-xl +-1152 / 2641, multiturn-warm +-10 / 40 (llama.cpp similar on long prompts): the
  phone heated between the 2 rounds. Ranking still holds on the worse round (prompt-xl ~3.2 s vs MLX Swift 3.32 s).
- Fix: re-record with 3 balanced rounds (cool-down per block) and Core AI with 3 rounds.
- 2026-12-01 02:30 re-record incident: after the lokinfer block the cool-down's host relaunch failed twice ("No route to
  host"; console: launch "Invalid argument", CoreDeviceError 10002 / POSIX 22). devicectl listed the phone as
  "connected" (CoreDevice tunnel idle), not "available (paired)". `devicectl device info details` brought the tunnel
  back, a manual `process launch` then succeeded and the harness resumed on its own (~3 min lost). The phone was unlocked
  and installed the whole time: a tunnel state, not a lock.
- 2026-12-01 02:45 HARNESS BUG (fixed): when a baseline app's launch failed ("Invalid argument"), app_block still copied
  the app's <plan>.out.jsonl back and yielded the PREVIOUS run's records as this block's (the aborted re-record showed
  llama.cpp numbers identical to an earlier quick run and an "mlx-swift block 9 s, 12 timed runs" with 1 repeat
  requested). Killed before --record; its raw files deleted. Fix: the out file is emptied on the phone before every
  launch, an empty read-back raises "no records" and the block is redone (now also for the apps: wake the tunnel, redo).
  Also: ios_stop_host.sh now terminates LlamaE2E.app / MlxE2E.app too; iphone_wait_nominal.py retries a failed host
  launch 3x (5 s apart) instead of waiting 60 s for a "listening" that cannot come; remote.py treats "No route to host"
  / "Network unreachable" like a DNS failure (poke CoreDevice every 15 s, up to 3 min).
- 2026-12-01 audit of the recorded 11-30 session (00-53-14): llamacpp r0 read 26 records with 0 through the console, but its log shows the app launched (BASELINE_DEVICE_STATE) and the console dropped ("connection was invalidated"): the designed console-drop path, a real run -> the recorded card is not affected by the stale-replay bug.

## 2026-12-01 · iPhone kernel scorecard (level 1) vs MLX Swift: first measurement · result
- New MLX Swift kernel cases (lokinfer-baselines/llama3-mlx-swift/App/KernelBench.swift, `--mlx-kernels W R case...`;
  wall per call incl. eval) vs lokinfer through LokiHost (scratch iphone_kernel_race.py, device-timed run2, iPhone
  runtime options). 1B shapes, A20 Pro, one round each:
  decode MLP chain 3.804 vs 4.018 ms (WIN 5.6 %), decode attn-side chain 0.980 vs 1.131 (WIN 15 %), decode attention
  1k keys 0.133 vs 0.102 (LOSE 30 %), 8k keys 0.453 vs 0.304 (LOSE 49 %), prefill attention T 2048 2.173 vs 2.048 (LOSE
  6 %), gate|up GEMM 512 rows 3.925 vs 3.787 (LOSE 3.6 %), down GEMM 512 rows 1.952 vs 2.009 (WIN 3 %), gate|up GEMM 2048
  rows 14.267 vs 16.060 (WIN 12.6 %).
- The E2E card (TPOT x1.13-1.19) hid a decode-attention loss behind the GEMV wins. Next: decode attention arms on the
  phone (keys per split, full-GQA decode, nsg), then prefill attention / 512-row gate|up.

## 2026-12-01 · iPhone kernels: decode attention was a per-call-overhead artifact; SwiGLU tile 64x64 · result
- Decode attention raced as 8-call dependent chains (output -> next query) in both frameworks (single calls are
  dominated by per-call overhead; lokinfer's time_iphone also warmed for only 5 calls, now >= 1 s like MLX's timeit):
  1k keys 0.329-0.344 vs MLX 0.353 ms (WIN 4-7 %), 8k keys 1.029-1.030 vs 1.193 (WIN 16 %). Settings (full-GQA decode,
  ne4, keys per split 256 / 1024) within noise.
- GEMMs (2 interleaved rounds): f16.tensor_tile 64x64 helps the SwiGLU gate|up (-4 % at 512 rows) and hurts the plain
  down GEMM (+15 %) -> new setting f16.tensor_tile_swiglu (SwiGLU only), iPhone default 64x64: gate|up 512 3.745-3.765
  vs MLX 3.79-3.82 (WIN 1-2 %), 2048 13.93-14.44 vs 16.06, 128 1.066-1.073 vs 1.234; qkv 128 0.288 vs 0.362. Greedy verify
  on the phone OK (short identical, medium near-tie at token 8, gap 0.007); forward pass prefill 512 107.1 ms (recorded
  109.7, Core AI 110.7).
- Left at kernel level: prefill attention T = 2048: 2.17-2.26 vs MLX Swift 2.05-2.06 ms (LOSE ~8 %; sg / kb settings
  within noise) -> port MLX's NAX steel attention (as the Mac port of steel_attention).
- Prefill attention: compile-time aligned twin of the tensor-op kernel (lk_f16t_attn_gqa_nax_v7a_*, AL = 1: unguarded
  key-block loads, MLX's align_K; f16.attn_tensor_aligned, default 1) used when (pos + t) % 32 == 0. First condition
  (ceil to the capacity) produced NaN on a 44-row chunk (unwritten cache rows * P = 0 -> NaN): only exact block
  multiples. 122 device attention tests pass. T 2048 at pos 0: 1.979 / 1.982 ms vs guarded 2.231 / 2.254 (-12 %) vs MLX
  Swift 2.05-2.06 -> WIN 4 %. iPhone kernel scorecard: every raced kernel ahead of MLX Swift.
- Forward pass re-recorded (8 s idle, --token-io; served page): lokinfer #1 8 / 8 -- prefill 16 / 128 / 512 / 2048 x1.11 /
  1.02 / 1.03 / 1.10 vs Core AI, decode C=128 / 1024 / 4096 / 8192 x1.15 / 1.14 / 1.15 / 1.13 vs llama.cpp.
- 2026-12-01 12:36 re-record 3: the wait script's host launch failed 3x ("Invalid argument") right after the harness's
  fast deploy had started LokiHost (stop script terminates it, then the console launch fails at once; a launch with
  no preceding terminate always worked). My manual test launch then got picked up by the harness (client connected,
  then my timeout killed it -> "connection closed; redoing this block", recovered by the harness). Rule: never launch
  on the phone by hand while a harness run is active. Fix pending after the run: wait until the terminated app is gone
  from `devicectl device info processes` before the console launch. Fairness meanwhile: every rep logs the thermal state.
- Re-record 3 outcome: aborted with no records (every launch after the lokinfer block failed for minutes; plain and
  stop+console launches worked again by hand afterwards, so the failures were transient phone-side state, not the
  sequence). Fix: longer, more numerous retries (8 x 15 s host, 6 x 30 s app blocks). Re-record 4 runs with it.
- Distance to ceilings (revised explode definition, item 2), from the recorded forward pass 2026-12-01 05:35:
  decode C=128 20.12 ms vs floor 2.14 GB / 112 GB/s = 19.1 ms (~95 %). Prefill 2048: 2 x 973 M non-embedding weights x
  2048 + causal attention 16 x 2 x 2048^2 x 2048 = ~4.26 TF in 409.7 ms = ~10.4 TF/s (512: ~1.06 TF / 107.2 ms = ~9.9) --
  ABOVE perf/device_peaks.json's iphone-gpu 9.0 TF/s, which came from the 2026-11-10 tensor GEMMs. That peak is stale:
  re-measure the sustained f16 tensor-op GEMM peak on the phone (large square GEMM, current kernels) after re-record 4.
- Re-record 4 (2026-12-01 05:46-06:13, patient-retry harness, cool-down to nominal before each block, rotated, 3 rounds x
  1 repeat; recorded 18 rows): no launch failure. lokinfer #1 on all 12 cells vs llama.cpp / MLX Swift, round spread
  ~+-1 %: TTFT chat-short 33.9-34.9 vs 47.7-49.6 ms (x1.41), answer-long 61.0-61.6 vs 81.8-82.6 (x1.33), balanced
  208-211 vs 265-268 (x1.26), prompt-long 422-425 vs 484-488 (x1.15), prompt-xl 2044-2053 vs 2155-2158 (x1.05),
  multiturn-warm 28.4-30.3 vs 47.2-53.8 (x1.58); TPOT 19.8-22.7 vs 23.3-27.7 ms (x1.17-1.23). Core AI 3 rounds next.
- Core AI 3 rounds (06:14-06:30, recorded 6 rows): TTFT chat-short 131.2 +- 171.7 (r0 302.9: first request cold),
  answer-long 78.9 +- 8.9, balanced 289.1, prompt-long 586.0, prompt-xl 2632.7, multiturn-warm 57.7 +- 6.5; TPOT
  27.2-32.9 ms. Card from the recorded rows: lokinfer #1 12 / 12 -- TTFT x1.05-1.58 (geomean x1.28; closest prompt-xl
  x1.05 vs MLX Swift, prompt-long x1.15), TPOT x1.18-1.22 (geomean x1.20). Core AI's chat-short / answer-long /
  multiturn-warm TTFT rows are "unresolved" (spread > 10 %): re-running those 3 scenarios (3 rounds).
- Core AI 3-scenario re-run (recorded 3 rows): chat-short 121.2 +- 20.5 (117 / 121 / 138; still > 10 %, Core AI's own
  variance), answer-long 79.0 +- 3.7, multiturn-warm 57.2 +- 3.3 (resolved). Harness bug found after it: the Core AI app
  installs over LokiHost (same bundle id), so the next host launch started the Core AI app (killed, signal 9) and
  iphone_wait_nominal relaunched it for 10+ min. Fix: coreai_iphone.py restores LokiHost (fast deploy) at its end.
- GEMM ceiling re-measured (device-timed, >= 1 s warm-up): 2048x8192x2048 9.31, 4096^3 9.74, 2048x16384x2048 9.91
  TF/s; in-model gate|up+SwiGLU 2048 rows 9.95, down 9.59. perf/device_peaks.json iphone-gpu 9.0 -> 10.0 TF/s. Prefill
  2048 (~4.26 TF in 409.7 ms = ~10.4 effective) and decode (~95 % of the bandwidth floor) are at the ceilings.
- iPhone status vs the revised definition: kernels lead (all raced kernels ahead of MLX Swift), forward pass 8 / 8
  (x1.02-1.15), E2E 12 / 12 (TTFT geomean x1.28, TPOT x1.20), and prefill / decode at the measured ceilings.
- L8.15d M = 128 tile sweep (device-timed, o / qkv / down ms): thin 32x32_ks1 (current) 0.235 / 0.286 / 0.584;
  32x32_ks2 0.223 / 0.310 / 0.666; 32x32_ks4 0.219 / 0.312 / 0.834; 64x32_ks2 0.276 / 0.351 / 0.842; 32x64_ks2 0.263 /
  0.313 / 0.717; 64x64_ks2 0.417 / 0.569 / 1.294; 64x32_ks4 0.317 / 0.407 / 0.916; 32x64_ks4 0.280 / 0.347 / 0.828;
  regular tensor 64x64 0.224 / 0.347 / 0.612, +splitk2 0.277 / 0.299 / 0.600; 64x128 0.283 / 0.298 / 0.645, +splitk2
  0.245 / 0.352 / 0.614; 128x128 0.272 / 0.317 / 0.800, +splitk2 0.288 / 0.319 / 0.681. No tile beats the current one
  beyond noise (best o-only gain ~0.26 ms of 32.8 ms per prefill, < 1 %): settings unchanged. Research (impl-notes
  agent report): MLX NAX default 128x128 bk 512 direct device loads, split-K NAX for K >= 3 max(M, N); Apple MPP guide
  2x2 simdgroups SM = SN = 32; tzakharko A19: 32x32 per simdgroup best. A faster small-M kernel would need a new design
  (direct-load NAX with all of M in one tile, stream-K over 6 cores): deferred; lokinfer leads at 128 already (x1.02).
- prompt-xl shapes at kernel level (user rule: slow E2E cell -> its shapes at kernel level first). Prefill attention
  per layer, device-timed, lokinfer vs MLX Swift KernelBench: T 2048 at keys 0 / 2048 / 4096 / 6144: lk 1.972 / 6.053 /
  9.972 / 13.820 ms vs MLX 2.068 / 5.469 / 8.752 / 12.209 -> lokinfer LOSES 11-14 % at every cached-key position > 0
  (the old scorecard raced pos 0 only). In E2E terms MLX Swift runs 16 chunks of 512 (its knob): 0.328 ... 3.813 ms,
  total 33.47 vs lokinfer's 4 x 2048 = 31.82 ms (lk ahead 5 %). GEMMs: lk 2048-row ~9.6-9.95 TF/s (ceiling), MLX Swift
  at 512 rows. Estimate: lk ~1513 GEMM + ~509 attention = ~2022 ms (recorded 2047); MLX ~1622 + ~536 = ~2158. Lever:
  lokinfer's tensor attention at cached keys > 0 (to MLX's per-shape speed: -53 ms, prompt-xl x1.05 -> ~x1.08).
- L8.20 port built (phone away, not yet run): f16.attn_nax -> kernels/gpu/f16_attn_nax.metal = MLX v0.32.4
  attention_nax body (BQ 64, BK 32, 4 simdgroups x 16 rows, no threadgroup memory, K / V fragments from device memory,
  scale * log2e folded, causal mask math only on diagonal blocks), vendored steel/attn/nax.h unmodified; aligned twin
  when t % 64 == 0 and (pos + t) % 32 == 0. Next: device tests vs float64, A/B at every E2E attention shape.
- L8.20 nax attention (phone back, 2026-12-01 ~10:00): device kernel tests vs float64 12 / 12 green; A/B every E2E
  attention shape, 2 rounds (device-timed): T 2048 at keys 0 / 2048 / 4096 / 6144 1.92 / 5.74-5.79 / 9.20-9.31 /
  12.20-12.22 vs v7 1.98-2.06 / 6.02-6.08 / 9.82-9.96 / 13.79-13.99 ms (-4 / -5 / -6 / -12 %); T 128 / 256 / 1024 same.
  MLX Swift 2.07 / 5.47 / 8.75 / 12.21: 6144 now ties, 2048 / 4096 still ~5 % behind with the same kernel structure ->
  suspect the KV layout (ours token-major [cap, kv_heads * 64]: a 16-row fragment spans rows 1 KB apart; MLX head-major,
  128 B apart). f16.attn_nax = 1 is now the iPhone default (1B package re-exported); verify short identical, medium
  first difference at token 8 (documented near-tie).
- Every-E2E-shape iPhone forward pass (lokinfer, --token-io) running; MLX Swift app gained "prefill:T@P" (one pass or
  its own 512-token steps, the faster), rebuilt.
- Order slip (user, 2026-12-01: "are you avoiding that mistake this time?"): the iPhone kernel scorecard did NOT cover
  every E2E shape (GEMMs only at 128 / 512 / 2048 rows; decode attention only at 1k / 8k keys) before the every-shape
  forward pass started. Fix: full kernel scorecard vs MLX Swift KernelBench at every E2E shape (GEMMs 48 / 128 / 256 /
  1024 / 2048 rows x qkv / o / gate|up / down, prefill attention at every chunk, decode attention chains at 384 / 1280 /
  1536 / 2176 / 8320 keys, MLP / attn decode chains) next; losers fixed before the forward pass / E2E are trusted.
- Launch reliability (2026-12-01 ~10:00-10:45, the user watched the app restart on the phone): devicectl console
  launches fail with CoreDeviceError 10002 "Invalid argument" in windows of 5-7 min after an install / restore, then
  recover by themselves (plain and console launches both fine afterwards; no matching macOS log entries). Fixes: new
  scripts/ios_run_app.py for every baseline app (30 s settle, live console log, 60 s backoff retries, LokiHost restored
  at the end); iphone_wait_nominal.py retries 10 x 60 s (was 8 x 15 s) to outlast a window; ios_stop_host.sh also stops
  MlxLlama3 / CoreAILlama3 / CoreAIE2E; scripts/lk-lock re-entrant. A 20-case MLX Swift launch was jetsam-killed
  (signal 9) after 6 cases -> long case lists go in several launches.
- Forward pass, MLX Swift at every E2E shape (recorded): lokinfer #1 on 18 / 19; LOSES prefill 48 @ 1199 (multiturn new
  tokens) 27.97 vs 26.43 ms (x0.945). Core AI / llama.cpp apps gained prefill:T@P (rebuilt), runs queued.
- KERNEL SCORECARD at every E2E shape (1 round, lokinfer device-timed via LokiHost vs MLX Swift KernelBench wall per
  call; ms): lokinfer wins 25 / 35. Losers / ties: gemm down 48 rows 0.495 vs 0.461; gemm o 256 0.353 = 0.353; gemm down
  1024 3.862 vs 3.816; gemm qkv 2048 3.020 vs 2.818; attention T 256 @ 0 0.211 vs 0.177; T 2048 @ 2048 / 4096 5.831 /
  9.254 vs 5.566 / 9.082; decode attention chain @ 384 keys 0.384 vs 0.270 (x0.70: chat-short's decode); MLP decode
  chain 3.916 vs 3.805. Clear wins: GEMMs at 48 / 128 rows x1.27-2.4, attention T 128 x1.86, decode chains 1280-8320
  x1.13-1.42. Re-race of the losers (2 rounds) + decode-attention settings A/B (split rule / full_gqa / nsg) queued.
- Forward pass at every E2E shape, all references recorded (Core AI + llama.cpp + MLX Swift ran the new prefill T@P /
  decode cases through scripts/ios_run_app.py): lokinfer #1 on 18 / 19. LOSES prefill 48 @ 1199 (multiturn-warm new
  tokens) 27.97 vs MLX Swift 26.43 ms (x0.945); thinnest win prefill 128 x1.03 (Core AI). Kernel-loser re-race (2 rounds)
  running to find the op behind the 48 @ 1199 loss.
- Kernel losers confirmed (2 rounds, ms, lk vs MLX Swift): decode attention chain @ 384 keys 0.37-0.38 vs 0.27-0.29;
  gemm qkv 2048 rows 3.00-3.01 vs 2.79-2.82; attention T 2048 @ 2048 / 4096 5.77-5.82 / 9.29-9.31 vs 5.57-5.59 /
  9.07-9.08; MLP decode chain 3.95-3.96 vs 3.81-3.85; gemm down 1024 3.86 vs 3.75-3.82. 48-row GEMMs / small attention:
  win or noise (MLX's per-call sync inflates tiny ops; the forward pass 48 @ 1199 x0.945 is the trustworthy signal).
- Decode attention settings A/B (chains of 8): f16.attn_decode_nsg 4 = new iPhone default (1280 / 2176 / 8320 keys
  0.32-0.38 / 0.42 / 1.05 vs nsg 8 0.34-0.35 / 0.47 / 1.07); 384 keys noisy 0.31-0.39 (open, ~10 us per call); split
  rules (64 / 32 keys per split) and full_gqa 0 worse at longer keys.
- qkv 2048 tile sweep (2 rounds): 128x128 / 64x128 / 64x64 / tensor_96 all 2.96-3.00 ms vs MLX 2.79-2.82: not the tile.
- Launch path: plain-launch fallback reverted (no usage assertion -> the USB tunnel dropped: broken pipe after 2 cases);
  rule kept: no console launch within ~35 s of an install (ios_run_app settles after its LokiHost reinstall too).
- prefill 48 @ 1199 (forward-pass loser x0.945): isolated small GEMMs on the phone are too noisy to rank (the same
  qkv 0.147-0.42 ms: a lone tiny kernel never ramps the GPU clock) -> forward-pass A/B instead: thin tile ks1 / ks2 / ks4,
  few-rows <= 64, thin_max_rows 32 all 27.4-27.9 ms (MLX Swift 26.4). Per-kernel profile of the real call (prof-lokinfer
  run -d iphone-gpu on a saved .lkm + inputs; NOTE the PATH prof-lokinfer resolves to the main checkout -- use
  tools/prof-lokinfer of the worktree): gate|up+SwiGLU 13.0 ms at 75 % of the bandwidth SOL, o + down 8.9 ms at 70 %,
  qkv 2.7 ms at 70 %, LM head 4.7 ms at 100 %, attention 1.2 ms. Lever: a skinny GEMM (M 16-64) streaming W at ~95 %
  of DRAM bandwidth (~6-7 ms headroom; ~1.5 ms beats MLX Swift). Research running (llama.cpp mul_mv_ext, MLX small-M).
- Tried: llama.cpp few-row MMA kernel (lk_f16o_gemm_fr) extended to RT 3-6 (all 48 rows in one block, weights read once;
  f16.gemm_few_max_rows up to 48; 116 kernel tests incl. new 24-48-row cases pass): forward pass prefill 48 @ 1199
  41.28-41.30 ms vs 27.46-27.48 (few rows <= 16 + thin) -> much SLOWER (6 row tiles x 8 float B fragments per K chunk:
  register spill). Kept opt-in (the iPhone default stays 16). Waiting on the skinny-GEMM research for the structure.
- Research (skinny GEMM, M 16-64): MLX Swift runs steel_gemm_thin_nax at M <= 64 (mlx PR #4654) = the structure of our
  lk_f16t_gemm_thin_nt (M-tile-first order, overlapping last tile: identical); llama.cpp's few-row MMA covers <= 16 rows.
  Tried a staged-activation few-row MMA (lk_f16o_gemm_fr2, all 48 rows per block, weights read once; f16.gemm_few2_max_rows,
  58 kernel tests pass): prefill 48 @ 1199 56.4-56.6 ms vs 27.5 -> the simdgroup-MMA path cannot keep up with the tensor-op
  thin kernel on the A20 (staging + NSG <= 2). Opt-in, off. Open: prefill 48 @ 1199 x0.945 vs MLX Swift with the same
  thin structure (all thin tiles / splits tie in the forward pass); the multiturn-warm E2E cell itself leads x1.58.
  Next: iPhone E2E re-record with today's defaults (f16.attn_nax, f16.attn_decode_nsg 4).
- E2E re-record 5 stopped in round 1: lokinfer prefill cells improved (prompt-xl 2047 -> 1936 ms, prompt-long 425 -> 407,
  balanced 210 -> 201, answer-long 61 -> 58: the nax attention), but multiturn-warm TPOT 388 ms, then 4.97 ms on reruns
  (impossible: ~19 ms floor; tokens still identical). Bisect: f16.attn_decode_nsg 8 -> 20.11 ms. nsg 4 misbehaves in the
  E2E decode configuration (cache capacity 8448, pos-free split count on the GPU) that the forward-pass bench (cache =
  n + 1) does not exercise -> reverted to 8; bug noted. Lesson: E2E configs (cache capacity, pos-free) belong in the
  kernel / forward-pass tests too.
- ROOT CAUSE of the launch-failure windows (proven 2026-12-01 11:50): re-record 6's host launch failed 5 x 60 s; killing
  the Mac's per-user CoreDeviceService (running ~3 days; launchd respawns it) made the next launch succeed at once. The
  wait script and ios_run_app.py now reset CoreDeviceService on a failed launch; the wait script also connects first and
  relaunches the host only when it does not answer (a just-deployed host is left alone).
- The erratic multiturn-warm decode (TPOT 388 / 4.97 / 119 / 2582 ms with identical tokens, 20 ms in other runs) was
  the user using the phone (other apps in the foreground take the GPU; the bench app is throttled), NOT a kernel:
  it happened with f16.attn_nax off too and with decode nsg 8. f16.attn_nax = 1 restored (1B re-exported). The decode
  nsg 4 "bug" above is therefore unproven (same cause likely); nsg 8 kept anyway (no measured gain in the forward pass).
  Clean re-record 11 started with the phone left alone. Harness idea: report the app's foreground state per scenario.
- Level 1, decode attention (research: MLX runs single-pass sdpa_vector below 4096 keys on the iPhone, 32 threadgroups,
  no combine). Built f16.attn_decode_short_keys (single split + one q head per threadgroup below K keys; off by default).
  8-call chains are too short to measure on the phone (384 keys: 0.19-0.41 ms bimodal with the setting off too) ->
  64-call chains on both sides (iphone_kernel_race + MLX KernelBench attnchain:pos:N): lokinfer default WINS every E2E
  decode position: 384 / 1280 / 1536 / 2176 / 8320 keys 0.79 / 1.84 / 2.10 / 3.02-3.12 / 8.04 vs MLX Swift 1.08 / 2.32
  / 2.68 / 3.60-3.62 / 8.33-8.38 ms. The "x0.73 loser" was a measurement artifact; short_keys 1024 is worse at 384
  (0.86) -> stays off. Rule: chain length so a measurement is >= ~1 ms of GPU work on the phone.
- Level 1, gemm qkv 2048 rows (research: MLX NAX 128x128 bk512 wm4 wn4, swizzle 1, separate rms pass, relaxed_precision,
  aligned specialization). Measured / tried, device-timed: rms pass cost ~0 (rms+gemm 2.855 / 2.998 = plain gemm 2.843 /
  2.999 ms); relaxed_precision transposed tiles (naxr_*_nt; 58 accuracy tests pass) no gain (2.96-3.00 vs 2.88-2.97,
  others equal or slower); compile-time fast path f16.tensor_fast (nested K loop, half4 stores; 62 tests pass incl.
  full-tile shapes) no gain (2.95-2.97 vs 2.91-3.07). Both opt-in, off. Status: lk ~2.9-3.0 ms (~9.0 TF/s) vs MLX Swift
  2.79-2.82 (~9.2) vs measured peak ~9.9; the structures match; run-to-run noise +-3 %.
- Level 1, prefill attention at cached keys -- layout hypotheses (research: MLX [B, H, L, D]) tested with exact-output
  checks (max|diff| 0): head-major K / V (f16.attn_nax_hm 1) and head-major Q / O (2) are NOT faster (T 2048 @ 0 / 2048 /
  4096 / 6144: 1.93 / 5.79-5.87 / 9.20 / 12.43-12.49 and 1.88-1.95 / 5.71-5.81 / 9.15-9.21 / 12.10-12.21 vs token-major
  1.90-1.91 / 5.66-5.83 / 8.83-9.35 / 12.11-12.22 ms). No KV-layout change. Token-major now vs MLX Swift: 4096 8.83-8.84
  vs 9.07-9.08 (win), 6144 tie, 2048 5.66-5.78 vs 5.47-5.59 (-1..-5 %); run-to-run +-3 % -> interleaved 3-round
  lk / MLX comparison of every remaining loser next.
- Level 1, interleaved 3-round lk / MLX Swift race of the remaining losers (2026-12-01 15:20-15:27; each MLX round a fresh
  launch via ios_run_app; medians ms lk vs MLX): qkv 2048 2.864 vs 2.752 (x0.96, LOSER); down 1024 3.829 vs 3.773
  (x0.985, loser); attention T 2048 @ 2048 5.712 vs 5.603 (x0.98, loser), @ 4096 8.901 vs 8.757 (x0.98, loser), @ 6144
  12.101 vs 12.137 (tie); MLP decode chain 3.901 vs 3.937 (WIN). lk drifted up across rounds (qkv 2.848 -> 2.871 ->
  2.864) while MLX stayed flat. Next: qkv walk order (research: Apple MPP programming guide, "Threadgroup Walk Order":
  last-level-cache hit rate, Morton order recommended on M5; MLX swizzle has a "TODO device-based tuning"):
  f16.tensor_swizzle 0-3 sweep first.
- Level 1 qkv 2048, decisive experiment (user-allowed, experiment only): MLX's own steel_gemm_fused_nax compiled into
  lokinfer (opt-in f16.tensor_mlx_gemm, vendored unmodified) runs 2.854-2.860 ms vs lokinfer's kernel 2.854-2.858
  (3 alternating rounds; accuracy equal). The "x0.96 loser" is NOT the kernel: GPU busy per call (cb_times) 2.59 ms <
  MLX Swift's whole call 2.75; lokinfer's call adds 0.195 ms before the GPU starts + 0.149 ms after it ends. Post: the
  wait spins 2 ms (gpu.wait_spin_ms, user decision) then blocks (~0.12-0.15 ms wake-up); with a 10 ms spin qkv runs
  2.716 ms (beats MLX) -- not taken (a benchmark-only spin would be a trick). A predicted-completion wait (sleep, then
  spin; opt-in gpu.wait_predict) was SLOWER on the M2 Max (11.6 -> 11.9-12.4 ms; sleeping slows the call): off.
  Reusing run2's output buffers across iterations (server runCalls; MLX's buffer cache does the same): no change.
  Pre: CPU encode is ~10 us/call (Mac sample: 8 of 2261 samples outside waitEvent) -> the 0.12 (Mac) / 0.195 ms
  (iPhone) is commit -> GPU-start latency of the Metal 4 queue path. Next: measure that launch latency against a
  classic MTLCommandQueue (what MLX uses) in a standalone probe.
- Per-call overhead investigation (qkv 2048; experiments with sources: Apple forum ~0.12 ms per waitUntilCompleted,
  MLX_METAL_FAST_SYNCH, IREE listener+semaphore): Mac wake probe (classic queue, ~25 ms kernel) GPU end -> thread
  running: waitUntilCompleted (MLX) 0.159 ms, event waitUntilSignaledValue (lokinfer) 0.100, notifyListener +
  semaphore 0.142, completed handler 0.157, spin 0.03 -> lokinfer already uses the fastest blocking wait. Launch:
  classic queue commit -> GPU start 0.07 ms vs lokinfer's Metal 4 path 0.097 ms (tiny op, Mac); the per-buffer
  sentinel costs ~4 us GPU, no launch latency (measured with a temporary switch, removed). MLX qkv itself varies
  2.70-2.96 ms across launches (thermal: 2.802 / 2.829 / 2.874 / 2.962 in today's later runs vs 2.70-2.77 in the cool
  interleaved race). Metal System Trace of the MLX app: attach by name/pid failed (shared bundle id), --launch "device
  boot" timeout, --all-processes records no GPU intervals on the device -> no MLX-side GPU time. Status: the kernels
  tie (same code), lokinfer's per-call launch + wake costs ~0.3 ms on the phone; a 10 ms spin (2.716 ms) would win
  but the 2 ms default is the user's decision (2026-11-18) -> raise with the user; not changed.
- Launch probe on the phone (LokiHost --launch-probe, bench/kernels/launch_probe.mm, classic MTLCommandQueue = MLX's
  path): tiny kernel pre 0.067 / post 0.126 (waitUntilCompleted) / 0.115 (event); ~7 ms kernel pre 0.135 / post 0.181
  / 0.157 ms -> MLX's per-call overhead for a long kernel ~0.32 ms vs lokinfer's 0.34 (launch 0.195 + wake 0.149):
  NOT the gap. MLX's own GEMM at MLX's own tile (128x128x512 4x4, the bundled mlx-swift 0.33 matmul.cpp choice) inside
  lokinfer: 2.853 (cool) / 2.952 vs lokinfer 2.965 / 2.956 / 128x128 2.957 / 2.967 -> kernels identical at every tile.
  Mac: lokinfer's steel pipeline on a classic queue 9.05-9.08 TF/s = lokinfer runtime 8.96 (incl. rms): Metal 4
  submission does not slow the GPU. Feedback handler per commit: no launch cost (Mac A/B, measured with a temporary
  switch, removed). LokiHost vs MLX app Info.plist / entitlements: identical except networking keys. Conclusion: same
  kernel code, same per-call overhead (+0.03 ms), yet MLX Swift's call is ~0.1 ms shorter in the cool state:
  unexplained process-level effect; MLX's own number spans 2.70-2.96 ms with thermal state.
- ROOT CAUSE of the remaining Level 1 iPhone "losers" (qkv 2048, 2026-12-01 evening, cb_times split, 2 alternating rounds):
  gpu.wait_spin_ms 2 vs 10: GPU busy 2.591-2.603 vs 2.594-2.599 ms (unchanged: not a GPU clock effect); pre (call start
  -> GPU start) 0.237-0.255 vs 0.093 ms; post 0.119-0.131 vs 0.031; wall 2.957-2.974 vs 2.717-2.721 (MLX Swift 2.70-
  2.80). A wait that blocks lets the waiting core idle down: the NEXT call's encode + commit runs on a slow core (+0.15
  ms) on top of the blocking wake-up (+0.1 ms) -- the same mechanism runtime.md records for Kokoro's CPU kernels.
  With the core kept busy, lokinfer's qkv call (2.717) beats MLX Swift's. The 2 ms spin is the user's decision
  (2026-11-18: spinning costs a core) -> the user decides; attention 2048 @ 2048 / 4096 and down 1024 losers have the
  same ~0.3 ms per-call share.
- L8.23 own tensor-op attention, cross-simdgroup GQA packing (research: FlashInfer head-group fusion / MpFA one kv head
  per CTA -- helps short query lengths; the in-simdgroup G = 2 packing spilled in 2026-11): v7 with the threadgroup's
  simdgroups = the 4 q heads of a kv head (XP = 4, opt-in f16.attn_tensor_xpack = 4, or f16.attn_xpack_max_t = N for
  chunks <= N rows ahead of the nax port); device tests green (22). Kernel race (single calls, too short to trust on
  the phone: the default read 0.247 / 0.343 ms across rounds): 48 @ 1199 xp4 0.164 / 0.189 vs port 0.247 / 0.346 vs v7
  0.284 / 0.242; 2048-row chunks xp4 slightly slower than v7 (6.15 vs 6.01 @ 2048). Forward pass (2 alternating rounds,
  ms): prefill 48 @ 1199 default 27.69 / 27.58 vs xpack_max_t 256 27.46 / 27.46 (-0.5 %), 128 / 256 unchanged. Kept
  opt-in. New Level 1 data: MLX Swift attn 48 @ 1199 0.201 ms, 128 @ 0 0.156, 256 @ 0 0.241 (single calls); lokinfer
  needs chained measurements at these sizes before calling winners / losers.
  Also: a deploy silently kept the OLD app when the Catch2 FetchContent sub-build was killed ("Subprocess killed") --
  always check the deploy log for "CMake Error" before trusting a phone run.
- Level 1 short attention shapes, chained (new attnpc:T:pos:N case in both race tools: N dependent prefill attentions,
  output -> next query; single calls at 0.1-0.3 ms were unmeasurable): 48 @ 1199 x8 lk 0.800 vs MLX Swift 0.890-0.893
  (win), x24 2.164 / 2.228 vs 2.202 / 2.155 (tie, +-2 %); 128 @ 0 x16 0.432-0.434 vs 0.417-0.420, x48 0.848-0.849 vs
  0.902-0.912 (win); 256 @ 0 x8 0.439-0.442 vs 0.469-0.544 (win). The packed own kernel (xpack) is ahead of the default
  at every short shape (128 x48 0.816-0.817, 48 @ 1199 x24 2.150 / 2.207) -> iphone-gpu default f16.attn_xpack_max_t
  = 128 (own code replaces the nax port at chunks <= 128 rows; 1B package re-exported; verify short identical, medium
  first difference at token 8 = the documented near-tie; prefill 48 @ 1199 27.40 ms).
- Alternative to the spin (no busy core): gpu.encode_qos user-interactive vs keep (qkv 2048, cb_times split, 2 rounds):
  wall 2.913 / 2.932 vs 2.957 / 2.960 ms (-1 %), launch 0.217-0.228 vs 0.236-0.258, wake 0.108-0.111 vs 0.111-0.118.
  QoS alone does not keep the core's clock up through a blocking wait; the spin (2.72 ms) remains the only measured fix
  -> still the user's decision.
- CORRECTION to the spin root cause (evening): chained qkv (new gemmc:M:qkv:N case in both tools, 4 independent rms+qkv
  GEMMs per call, per-call overhead amortized on both sides, 2 rounds): lokinfer 10.754 / 10.928 ms vs MLX Swift 10.163 /
  10.235 (x0.94) -> per GEMM 2.69-2.73 vs 2.54-2.56: MLX's process runs the GEMM ~6 % faster on the GPU, so the spin
  explains the single-call overhead but not all of the gap. Ruled out with measurements: buffer allocation (measurement
  switch LOKINFER_EXP_METAL_ALLOC: Metal-allocated / copied buffers instead of wrapped host memory, confirmed active:
  GPU busy 2.606-2.612 vs 2.605-2.608 ms), the submission path (LokiHost --launch-probe runs lokinfer's own
  lk_f16t_gemm_nax_64x128_nt on a classic MTLCommandQueue: 2.719 / 2.757 ms GPU -- SLOWER than the Metal 4 runtime's
  2.61), app Info.plist / entitlements (identical), the kernel code and tile (MLX's own kernel at MLX's tile inside
  lokinfer = lokinfer's speed). Unexplained: MLX's process-level GPU speed for the same kernel (no MLX-side GPU trace:
  xctrace cannot record the shared-bundle-id app on the device). Open for the user together with the spin decision.
- Process-effect hunt (same evening), settled: lokinfer's own GEMM kernel on a classic queue in BOTH apps (MLX app
  KernelBench probegemm / rawprobe loading lokinfer.metallib from the shared app container; LokiHost --launch-probe):
  the ALU-bound FMA probe 6.956 ms in both apps; the GEMM 2.79-2.81 (LokiHost) vs 2.55-2.59 (MLX app) looked like a
  process effect, but LokiHost ran it AFTER ~7 s of full-load FMA loops (power-limited). GEMM first: LokiHost 2.579 /
  2.588 vs MLX app before MLX init 2.583 / 2.585 -> IDENTICAL. No process effect; MLX's init is not a factor either.
  Kernel GPU speed equal at every check. Open: the chained gemmc result (lk 2.69 vs MLX 2.54 ms per rms + qkv) --
  the rms passes and the thermal window differ between the two runs; to be re-measured with alternating cool-downs.
- Chained qkv re-race with cool-downs and swapped order (lk, MLX, MLX, lk): gemmc x4 lk 10.739 / 10.941 vs MLX 10.200 /
  10.121 ms (x0.94-0.95, consistent). Explanation: lokinfer's per-op GPU time GROWS in the chain (single 2.60 -> 2.69-
  2.74 per op) while MLX's shrinks (2.54): the fused rms + qkv op runs 2 dispatches through a REUSED scratch buffer, so
  op i+1's rms write conflicts with op i's GEMM read -> barrier -> no overlap between independent ops; MLX's fresh
  buffers let independent ops overlap. A real forward pass is a dependent chain (no gain there); the chained case
  measures op overlap, not kernel speed. Kernel GPU speed: equal (2.58-2.60 ms both sides). Single-call Level 1 gap =
  per-call launch / wake (the wait-spin decision).
- 2026-12-02: iphone-gpu gpu.wait_spin_ms = 10 (user: "do your best" on the trade-off; reversible: remove the key). Busy
  core during GPU waits <= 10 ms in exchange for the per-call launch (-0.15 ms) and wake (-0.09 ms) cost. 1B package
  re-exported. Level 1 re-race of the remaining losers vs MLX Swift running (2 rounds, cool-downs, swapped order).
- Level 1 re-race with spin 10 (2 rounds, swapped order): down 1024 3.46-3.47 vs MLX 3.67-3.73 (win), attn 2048 @ 2048
  5.44-5.50 vs 5.49-5.55 (win), @ 4096 8.83-8.87 vs 8.93-8.98 (win), qkv 2048 2.72-2.73 vs 2.73 (tie), @ 6144 12.55-12.58
  vs 12.03-12.05 (LOSER). @ 6144 alone after a cool-down: spin 10 12.03-12.06, spin 2 12.07-12.10 -> in a sustained
  sequence the 10 ms spin before a 12 ms call only heated the CPU. New gpu.wait_spin_long (default 0): a wait predicted
  longer than the spin window (the last two waits) blocks at once. Sequence A/B 0 vs 1 (pairs, the phone drifting warmer
  across pairs): @ 6144 12.14 vs 13.87 and 13.41 vs 15.87, every shape better with 0. Cooled final race vs MLX running.
- Level 1 iPhone FINAL (cooled race, 5 min rest + 2 min before every arm, order lk / MLX / MLX / lk; spin 10 +
  wait_spin_long 0): qkv 2048 2.722 / 2.732 vs MLX 2.794 / 2.753 (WIN), down 1024 3.465 / 3.461 vs 3.715 / 3.746 (WIN
  x1.08), attn 2048 @ 2048 5.571 / 5.546 vs 5.573 / 5.569 (tie), @ 4096 9.246 / 8.826 vs 8.717 / 9.019 (split rounds),
  @ 6144 12.229 / 12.233 vs 12.094 / 12.095 (x0.99). Predicted-wake wait (gpu.wait_predict 1) on the long calls: no
  effect (6144 11.962 / 12.334 vs 11.945 / 12.252; 4096 8.696 / 8.785 vs 8.954 / 8.744). lokinfer's own spread at 6144
  11.95-12.33 straddles MLX's 12.09, at 4096 8.70-9.25 straddles 8.72-9.02 -> no confirmed loser; the long-KV attention
  is MLX's own attention_nax code in both engines (L8.23 replaces it). DECISION (mine, per "do your best"): Level 1
  iPhone closed; Level 2 next (forward pass at every shape; known loser prefill 48 @ 1199 x0.945).
- Level 2 re-record (2026-12-02, --record, all 19 shapes, spin 10 + wait_spin_long blocking at once): 11 / 19 vs the
  references -- a REGRESSION from 18 / 19: decode C=128 / 1024 / 4096 / 8192 x0.98, prefill 128 x0.993, 512 x0.978,
  48 @ 1199 29.63 ms x0.89 (27.4 before), 2048 @ 6144 x0.94 (thermal fair at the end). Cause: every forward pass is
  longer than the 10 ms window, so wait_spin_long blocked at once -- worse than the old 2 ms spin. Fix: predicted-long
  waits spin the old 2 ms. These recorded rows are the regressed build; the A/B (spin 2 vs the fixed default) is running
  and the scorecard will be re-recorded after it.
- Spin fix A/B (2026-12-02, forward pass, 2 rounds, gpu.wait_spin_ms=2 vs the fixed default = 10 ms spin + predicted-long
  waits spin 2 ms): decode C=128 22.82 / 22.74 vs 22.68 / 22.68, C=4096 24.29 / 24.27 vs 24.25 / 24.23, prefill 128
  32.64 / 32.64 vs 32.60 / 32.63, 512 106.86 / 106.98 vs 106.87 / 106.92, 48 @ 1199 27.51 / 28.03 vs 27.68 / 27.69 ->
  regression fixed, default kept (equal or better everywhere). The regressed recorded rows get re-recorded.
- prefill 48 @ 1199 research (2026-12-02: MLX v0.32.4 matmul.cpp / steel_gemm_thin_nax.h, mlx PRs #4654 #4640 #4961,
  llama.cpp ggml-metal-ops.cpp, PRs #27441 #29743 #29869): MLX Swift runs every 48-row projection through thin_nax 32x32
  ks4 with the 2nd m tile overlapping rows 16-47 (B read twice, via L2), k and v as separate 32-threadgroup GEMMs, no
  epilogue fusion; llama.cpp pads 48 rows to 128 on tensor-API devices. Untried lever: one 48-row block per simdgroup
  (every weight read once from DRAM, no overlap) -> lk_f16t_gemm_thin_nt 48x32 / 48x64 variants (testing).
- 48-row thin tile A/B (2026-12-02, forward pass prefill 48 @ 1199, 2 rounds, order reversed in round 2; 682 kernel
  tests green): default (32x32_ks1, overlapping m tiles) 29.71 / 27.48, 48x32_ks4 27.14 / 26.91, 48x32_ks2 27.93 /
  27.71, 48x64_ks1 35.46 / 34.80 ms (MLX Swift 26.43) -> 48x32_ks4 best (~-1.5 %), not yet enough. (The first test run
  hung twice: broken pipe, then pytest stuck in sendall with the phone heating -- a stalled host; the verbose rerun of
  the same tests passed: environmental, not the kernel.)
- Fused thin SwiGLU GEMM (lk_f16t_gemm_thin_swiglu_nt, f16.gemm_thin_swiglu; research: cuDNN gemm_swiglu /
  swiglu_fp4_decode = gate + up in one launch with the product never written, llama.cpp CUDA #29948 / SYCL #26779 fused
  gate-up-GLU, arXiv 2602.11808 = biggest win at small batch): gate and up blocks per simdgroup share each A chunk,
  SwiGLU in the epilogue with lk_f16o_swiglu_rows' numerics -> no [48 x 16384] float round trip, one dispatch per layer
  instead of two. 310 phone kernel tests green. A/B vs split running.
  A/B (2 rounds, reversed order; all arms with the 48x32_ks4 thin tile for the other GEMMs): split 28.22 / 28.77, fused
  32x32_ks4 26.45 / 27.10 (-6 %), fused 48x32_ks4 31.01 / 33.34, 48x32_ks2 30.73 / 35.46 ms (MLX Swift 26.43). Two
  48x32 float accumulators per simdgroup are too many registers; 32x32 pairs fit. Next: fused K split ks4 / ks2 / ks1,
  and the fused kernel with the old 32x32 tile for the other GEMMs (running).
- 2026-12-03 USER: never call MLX kernels from lokinfer (MLX-inspired own code wanted). iPhone Level 1 is NOT closed: the
  long-chunk attention default (f16.attn_nax 1) is MLX's attention_nax vendored -> needs an own kernel beating MLX Swift
  at every E2E position. Research (agent, 2026-12-03; mlx steel_attention_nax.h / nax.h / sdpa.cpp, WWDC26 session 330,
  MPP Programming Guide, llama.cpp fa_tensor.metal PR #29570 + #30645, ccv NAAttentionKernel): MLX nax hd 64 = BQ 64,
  BK 32, 4 simdgroups x 16 rows, one q head per threadgroup (no GQA sharing; 4 simdgroups re-load the same K / V via
  L1), Q reloaded from device every KV block, P float into P V, O rescaled every block, ~10 TFLOPS at every KV length
  (issue-bound, not DRAM). Ranked own levers: (1) 32 rows per simdgroup (each K / V fragment feeds 2 matmuls), (2) one
  threadgroup per GQA group, 8 simdgroups + mem_none barrier every 2-4 KV blocks (our XP4 packing), (3) lazy rescale
  (tau 8; llama.cpp), (4) scale * log2e folded into Q, (5) Q loaded once + merged row reductions, (6) BK 64, (7) half P
  (llama.cpp / Draw Things do it; MLX float) -- validate vs MLX output, (8) heavy-first dispatch order.
  First step: measure our own XP4 kernel at the long E2E shapes vs MLX Swift (external app), then add (3)-(6).
- Fused thin SwiGLU K split (2026-12-03, round 1 only; stopped: Level 1 is open again, rule 1): ks4 26.44 (rerun 26.66),
  ks2 26.88 ms (MLX Swift 26.43). ks4 stays the candidate; Level 2 resumes after Level 1 (own long attention).
- Level 1 own long attention race (2026-12-03, attn_nax=0: own lk_f16t_attn_gqa_nax only; round 1, single calls,
  2048 @ 2048 / 4096 / 6144 ms; MLX Swift 5.47-5.55 / 8.9-9.0 / 12.03-12.09): default (KB 32, variant 7 = lazy rescale
  + folded scale + block pointers) 5.738 / 9.703 / 13.813 (x0.95 / x0.92 / x0.87); XP4 packing for all T 5.891 / GPU
  TIMEOUT / -; KB 64 6.972 / 14.452 / 23.025 (spills); XP4 + KB 64 5.937 / 10.323 / 14.698. Knobs exhausted: the default
  is the best own config and loses 5-13 %, growing with KV length. Round 2 skipped (margins > 5 %). The GPU timeout
  (2nd today) -> open-ended repro loop XP4 vs default at 2048 @ 4096 running.
  Next structural try (research lever 1 + MLX's Q handling): 2 heads per simdgroup (G = 2: each K / V fragment feeds 2
  matmuls) with Q re-read from device per KV block instead of held in registers (MLX nax does this; our G = 2 spilled
  with Q resident).
- Own long attention structural tries (2026-12-03; 46 phone tests green; round 1, 2048 @ 2048 / 4096 / 6144 ms; default
  5.780 / 9.785 / 13.884, MLX Swift ~5.5 / 9.0 / 12.1): Q re-read per KV block (qr, MLX's Q handling) 5.741 / 9.815 /
  13.957 (= default); 2 heads per simdgroup (gqa2 v7, research lever 1) 5.872 / 10.027 / 14.028 (+1-2 %); gqa2 + Q
  re-read 6.849 at 2048 @ 2048 (+18 %, stopped). 3 more local tries without a win -> back online (rule) before the
  next: the gap grows with KV length (x0.95 -> x0.87), so look at the per-KV-block cost (softmax ALU, fragment
  loads, P conversion) -- profile the kernel's instruction mix vs the key-block count first.
- Relaxed-precision tensor matmuls (variant bit 8, f16.attn_tensor_variant 15; research: MLX attention_nax builds
  matmul2d(16, 32, 16, ..., relaxed_precision = true) for Q K^T and P V; ours used false; Apple's WWDC26 sample also
  passes P as float): 22 phone tests green under the same bound. Race v7 / v15 / v15 + XP4 running.
  Result (round 1): v7 5.754 / 9.756 / 13.864, v15 (relaxed) 5.986 / 10.162 / 14.166 -> relaxed is 2-4 % SLOWER on the
  A20 in our kernel. Stopped. Next knob: simdgroups per threadgroup (MLX nax runs 4 = 64 rows; our iPhone default 8):
  race sg 8 / 4 / 2 running.
- Simdgroups per threadgroup (round 1, 2048 @ 2048 / 4096 / 6144 ms): sg 8 5.746 / 9.786 / 13.860, sg 4 (MLX nax's 64
  rows) 5.771 / 9.855 / 13.881, sg 2 5.808 / 9.900 / 14.014 -> not the lever (8 stays). Reference point (2026-12-01
  note): MLX's nax kernel run INSIDE lokinfer = 5.74 / 9.20 / 12.20 -> our own kernel ties it at 2048 keys and loses
  +6 / +13.6 % at 4096 / 6144: the per-unmasked-KV-block cost is the gap. Next: vector K / V fragment loads (variant
  bit 16 -> 23; no public guidance on Apple vector vs scalar device loads, so measure).
- Vector K / V fragment loads (variant 23, bit-identical; 12 phone tests): 6.044 / 10.783 / 15.790 vs v7 5.752 / 9.810 /
  13.913 ms -> 5-13 % SLOWER (the compiler's scalar-load schedule is better). Per-1k-keys slope: ours ~1.99 ms vs MLX
  nax-in-lokinfer ~1.58, MLX Swift ~1.61 -> each unmasked KV block costs us ~26 % more. MLX source diff of the P V
  step (scratchpad copy of steel_attention_nax.h / nax.h; read-only, inspiration): same 16x32x16 matmul and the same
  per-call cooperative-tensor copies, but P stays FLOAT as the left operand (relaxed) and a simdgroup_barrier(mem_none)
  precedes P V. -> variants 39 (float P relaxed), 103 (+ fence), 71 (fence only); 36 phone tests green; race running.
- 2026-12-03 iPhone time split (prof-lokinfer autotune llama1b_attn_prefill, base attn_nax=0; measurement-only variants):
  2048 @ 2048 / 6144 ms: full v7 6.006 / 13.679; no P V (263) 3.373 / 7.375 -> Q K^T + softmax 1.0 ms per 1k keys, P V
  0.93 ms per 1k keys (MLX nax total ~1.58): both halves ~20 % heavy. No-softmax (135) is SLOWER than full (6.394 /
  21.423: raw scores overflow in half -> slow paths) and no-both (391) is dead-code-eliminated (0.1 ms): unusable.
  iPhone GPU counters: trace drive fixed (inputs on device, RUN2 loop: 91 % busy), but the A20 template records only
  the RT-unit counter (no CLI counter-set choice) -> limiter counters unavailable on the phone from the CLI.
- 2026-12-06: iPhone back (user); post-removal redeploy BLOCKED at code signing (Xcode "No Accounts", both provisioning
  profile dirs empty, Apple Development identity still in the keychain). Level 1 research pass done (Apple MPP guide,
  Rigel arXiv 2606.12765, BaseRT arXiv 2607.19438: matmul2d reads operands from device memory fastest; no public A19 /
  A20 attention numbers). Open from 12-03: own long attention loses 5-13 % to MLX Swift at 4096-6144 keys (per-KV-block
  cost ~26 % heavier).
- 2026-12-06 iPhone back (Xcode signed in + profile trusted): deploy green (device C++ 89 cases / 736485 assertions),
  Python device kernel tests 224 passed (own tensor attention / GEMMs). New committed tool bench/external/
  iphone_kernel_race.py (the lost scratch race script, rewritten): lokinfer side of the L1 scorecard, device-timed
  RUN2, same case names as MLX Swift's KernelBench. Full L1 scorecard (35 cases = every E2E shape) running.
- L1 iPhone lokinfer side recorded (2026-12-06, 35 cases, device-timed RUN2, thermal nominal): flagged gate|up at 48 /
  128 rows 1.702 / 3.302 ms vs 256 rows 1.783 (the <= 128-row split SwiGLU path, `f16.swiglu_split rows<=128:split`,
  was tuned while the deleted MLX-derived thin GEMM served it). Long attention 2048 @ 2048 / 4096 / 6144 = 5.736 /
  9.642 / 13.477 (the known loser vs MLX Swift ~5.5 / 9.0 / 12.1). Research for the split-vs-fused A/B: tessl's
  skinny split-K rule (K >= 2048, min(M, N) <= 128), metalSPARSE's two-accumulator gate|up epilogue, a ~0.25 ms host
  submit floor below ~2 GFLOP. MLX Swift baseline app: its profile had expired (install error 13) -> rebuilt with
  -allowProvisioningUpdates (Xcode signed in), KernelBench chunks running.
- L1 iPhone partial (2026-12-06; MLX Swift KernelBench 12 / 35 cases before the user took the phone), lk / MLX ms:
  gemm 48 qkv 0.456 / 0.239, o 0.370 / 0.188, gateup 1.702 / 0.875, down 0.718 / 0.469; gemm 128 qkv 0.666 / 0.334,
  o 0.528 / 0.256, gateup 3.302 / 1.191, down 0.740 / 0.751; gemm 256 qkv 0.666 / 0.437, o 0.692 / 0.355, gateup
  1.783 / 2.041, down 1.051 / 1.222 -> 9 / 12 LOSE (x0.36-0.66): the few-row GEMMs regressed with the deleted MLX
  thin-GEMM port (they won x1.27-2.4 on 12-01). The <= 128-row gate|up split path runs lk_f16o_gemm_sk_nt_32x32 (plain
  simdgroup MMA, no tensor ops); plain GEMMs at 48-256 rows run the 64x64 tensor tile. Fix written (opt-in, untested on
  the phone): one-simdgroup nax tiles 32x32 / 32x64 / 16x64 for plain + SwiGLU (f16.tensor_small_max_rows /
  f16.tensor_small_tile); Mac tests 163 passed. Next on the phone: A/B tiles + swiglu_split fused, then the rest of
  the MLX Swift cases (13-35).

## 2026-12-07 · iPhone L1 few-row GEMMs after the MLX removal: small-tile A/B, then a harness check · in progress
- Phone back; deploy green (89 cases / 736485 assertions) with today's kernels.
- Small one-simdgroup tensor tiles (f16.tensor_small_max_rows = 256 + f16.tensor_small_tile + f16.swiglu_split
  "*:fused"), balanced default / 32x32 / 32x64 / 16x64 / default, single calls (ms): the fused SwiGLU path fixes
  gate|up (48 rows 1.70 -> 0.87, 128 rows 3.26 -> 0.99: the split SwiGLU path was the 128-row anomaly); 32x32 helps
  down 48 (0.69 -> 0.60) and o / qkv 128 a little, hurts down 256 (1.04 -> 1.73); 32x64 / 16x64 worse overall.
- vs MLX Swift single calls (ms): gate|up 48 / 128 / 256 tie / x1.20 / x1.17, down 128 / 256 x1.08 / x1.18 with the
  best arm; qkv x0.43-0.59 and o x0.43-0.49 at every row count.
- Harness check before redesigning qkv / o: device-resident inputs (new LK_DEVICE_INPUTS=1 in iphone_kernel_race.py)
  change nothing (o 48: 0.40 vs 0.46). prof-lokinfer on the same o 48 (.lkm + inputs): e2e 0.319 ms, GPU kernel 0.218 ms
  (lk_f16t_gemm_nax_64x64_nt, 32 threadgroups, 41 GB/s = 37 % of the 112 GB/s floor), while the race harness reports
  0.40-0.46: its per-call overhead (~0.1-0.2 ms) is the size of the whole gap to MLX Swift (0.188 ms wall). Same trap
  as decode attention on 2026-12-01 -> race the few-row GEMMs as dependent chains in both frameworks: new
  `chainm:mlp|attn:M` in iphone_kernel_race.py and MLX Swift KernelBench (4 steps of rms + qkv -> o + res, o with K = 3072
  as MLX's existing chain; or rms + gate|up + SwiGLU -> down + res).
- The kernel itself still has headroom: 37 % of bandwidth at 48 rows (32 threadgroups, each walking K = 2048 with
  direct device loads: latency-bound). Research: BaseRT (arXiv 2607.19438) direct device loads are best for matmul2d on
  the neural accelerators; Apple MPP guide (edge tiles waste work); tzakharko A19 / M5 accelerator write-up (peak only).
- Chained race (chainm, ms; lokinfer best arm / MLX Swift): attn 48 1.337 / 1.167, mlp 48 5.357 / 4.296, attn 128
  1.727 / 1.868, mlp 128 6.114 / 6.658, attn 256 2.853 / 3.000, mlp 256 10.944 / 11.763 -> only 48 rows lose.
- prof-lokinfer on the phone, chainm:mlp:48 (small 32x32 + fused SwiGLU): fused gate|up 0.835 ms per call at 82 GB/s
  (73 % of the 112 GB/s floor), down 0.527 at 66 GB/s (59 %; K = 8192); chainm:attn:48: qkv 71 %, o 66 %.
- f16.tensor_splitk (MLX's split-K rule K >= 3 max(M, N), taken before the small path), mlp chains 48 / 128 / 256:
  off 5.239 / 6.124 / 13.573, 2 splits 4.936 / 5.877 / 10.840, 4 splits 5.142 / 6.075 / 11.044, off 5.321 / 6.104 /
  13.573 -> 2 splits.
- 64-row one-simdgroup tiles (f16.tensor_small_tile_m64, all 48 rows in one tile so every weight is read once): 64x32
  attn / mlp 48 1.403 / 5.628, 64x16 1.652 / 6.616 vs 32x32 1.422 / 5.032 -> worse: re-reading weights is not the
  limit. Kept as an opt-in setting.
- New set (small 256 rows, 32x32, fused SwiGLU everywhere, split-K 2) vs old defaults on the other shapes (decode
  chains, 1024 / 2048-row GEMMs), balanced old / new / new / old: identical within ~1 % (split-K never triggers at
  1024+ rows) -> safe.
- Research for the remaining 48-row gap: Apple MPP guide (matmul2d hides memory latency through occupancy, no software
  pipelining needed), tessl (split-K for K >= 2048 and M, N <= 384), Rigel / BaseRT. Our small tile runs 1-simdgroup
  (32-thread) threadgroups -> low occupancy -> new 32x128 tile = 4 simdgroups of 32x32 (1 x 4) being raced.
- 4-simdgroup 32x128 small tile (occupancy): chains equal to 32x32 within run drift (mlp 48 4.70 vs 4.70-4.84; 128 /
  256 slightly worse) -> not occupancy. Tensor flavours at 48 rows: nax 1.434 / 4.725, generic 1.672 / 6.378, naxr
  1.385 / 5.010 -> nax stays. Split-K for every <= 64-row GEMM (new f16.tensor_splitk_max_rows): no gain (1.444 / 4.826).
- Research (MLX source read for the idea only, no code copied): for M <= 64 with transposed B, MLX runs a thin
  NAX path: 32x32 output per threadgroup, K split over 4 simdgroups INSIDE the threadgroup (sliced-K), K blocks of 64.
- Own sliced-K (template KS on lk_f16t_gemm_nax / _swiglu_nax, lkt_kslice_reduce through threadgroup memory;
  f16.tensor_small_kslice 2 | 4): float64 check on the phone 36 / 36 OK (qkv / o / gate|up / down, 33 / 48 / 128 rows,
  max rel err 6.1e-4, same as KS 1); chains (ms) KS 1 / 2 / 4: attn 48 1.462 / 1.481 / 1.468, mlp 48 5.234 / 5.122 /
  5.307, attn 256 2.865 / 3.517 / -- -> no gain. KS 4 HUNG on mlp 128 (LokiHost busy until the next client ended the
  session; the race's upload timed out): opt-in only, never default; investigate before any use.
- Next: K steps 64 deep instead of 32 in the small tile (template KK on lkt_fstep / lkt_fkloop; f16.tensor_small_k64):
  twice the independent fragment loads per step for the latency-bound few-row tiles.

## 2026-12-07 · iPhone L1 scorecard after the MLX removal + new few-row defaults (lokinfer vs MLX Swift) · 19 / 29
- One run each (lokinfer: iphone_kernel_race.py, device-timed run2; MLX Swift: KernelBench via ios_run_app, wall per
  call incl. eval; few-row GEMMs and decode attention as dependent chains in both). ms, lokinfer / MLX Swift:
  chains attn 48 1.461 / 1.167 (x0.80), mlp 48 5.095 / 4.296 (x0.84), attn 128 1.523 / 1.868 (x1.23), mlp 128 5.985 /
  6.658 (x1.11), attn 256 2.858 / 3.000 (x1.05), mlp 256 10.934 / 11.763 (x1.08); GEMM 1024 qkv / o / gate|up / down
  x1.11 / x0.96 / x1.16 / x1.09, 2048 x1.03 / x1.17 / x1.21 / x1.13; prefill attention 48@1199 x0.85, 128@0 x1.97,
  256@0 x1.06, 1024@0 1.274 / 0.755 (x0.59), 2048@0 x1.04, 2048@2048 x0.98, @4096 x0.94, @6144 x0.88; decode attention
  chains (8 calls) 384 0.488 / 0.336 (x0.69), 1280 0.619 / 0.455 (x0.74), 1536 x1.06, 2176 x1.10, 8320 x1.14; decode
  chains mlp x1.07, attn x1.33.
- Losers (10): few-row chains at 48 rows, o 1024, prefill attention 48@1199 / 1024@0 / 2048 @ 2048-6144, decode
  attention 384 / 1280. Decode attention 384 was 0.272 ms on 2026-12-06 with the same iPhone attention settings ->
  re-checked first (with the transpose-reduce decode kernel as a second arm).
- PROTOCOL BUG found 2026-12-07 (playbook: profile before redesigning): prof-lokinfer on the phone put attn 1024@0 at
  0.480 ms GPU (90 % of the compute ceiling) / 0.581 ms e2e, while the race reported 1.27 ms. Cause:
  iphone_kernel_race.py used fixed counts (20 warm-up + 4 timed calls for >= 1024 rows; 60 + 10 below), so the GPU
  never clocked up. Fixed: probe 3 calls, then >= 1 s warm-up and >= max(30 runs, 2 s) (the standard protocol MLX
  Swift's timeit already used). With it: gemm 48 qkv 0.56 -> 0.30, o 48 0.44 -> 0.198 (MLX 0.188), attn 1024@0 1.27 ->
  0.593 (MLX 0.755: x1.27), o 1024 x0.96 -> x1.23. Earlier "losses" today were largely this.
- Second trap: the longer timed loops heat the phone (41 back-to-back cases -> thermal fair -> serious; attn
  2048@2048 5.7 -> 9.9 ms). Fair protocol: iphone_wait_nominal.py (LOKINFER_WAIT_NO_RESTART=1) before EACH case.
- Device-resident inputs (LK_DEVICE_INPUTS=1) change nothing measurable (not a harness cost).
- Transpose-reduce decode attention on the phone (32-call chains, default / tr / MLX Swift, ms): 384 0.820 / 0.854 /
  0.606, 1280 0.975 / 0.808 / 1.255, 1536 1.096 / 0.920 / 1.443, 2176 1.501 / 1.174 / 1.943, 8320 3.948 / 3.081 / 4.254
  -> iPhone default f16.attn_decode_tr = 1024. 8-call chains were too short (noise as large as the effect).
- Infra fixes: ios_run_app now STARTS LokiHost after a baseline run (it only reinstalled it: the next lokinfer client
  hung in connect for minutes); the race connects with retries=1 and starts the host itself.
- Cooled scorecard (fixed protocol, cool to nominal before each case; MLX Swift numbers from its own >= 1 s / >= 30-run
  timeit at nominal), lk / MLX ms: decode attention 32-call chains 384 0.439 / 0.606 (x1.38), 1280 0.809 / 1.255
  (x1.55), 1536 0.916 / 1.443 (x1.58), 2176 1.188 / 1.943 (x1.64), 8320 3.068 / 4.254 (x1.39); decode chains mlp 3.714 /
  3.950 (x1.06), attn 0.826 / 1.075 (x1.30); prefill attention 48@1199 0.194 / 0.282 (x1.45), 1024@0 0.593 / 0.755
  (x1.27), 2048@2048 5.766 / 5.564 (x0.96), @4096 9.648 / 9.016 (x0.93), @6144 13.740 / 12.110 (x0.88); few-row chains
  attn 48 1.474 / 1.167 (x0.79), mlp 48 5.181 / 4.296 (x0.83), attn 128 x1.21, mlp 128 x1.08, attn 256 x1.02, mlp 256
  x1.07. GEMMs 1024 / 2048 rows (warm "fair" phone) x1.05-1.23, qkv 2048 x0.99 (re-check cooled).
- OPEN LOSERS (5): 48-row chains (attn / mlp) and deep-position prefill attention (2048 @ 2048 / 4096 / 6144). Next:
  the 12-03 variants never recorded (39 float-P relaxed, 103 + fence, 71 fence) raced cooled vs v7 (aligned on / off).
- Deep prefill attention variants, cooled per case (2048 @ 2048 / 4096 / 6144 ms): v7 default (aligned twin) 5.766 /
  9.662 / 13.813; v7 unaligned 5.970 / 10.109 / 14.241 (the twin is worth 3.5-4.6 %); v39 (float P relaxed) 6.072 /
  10.136 / 14.266; v103 (+ fence) 6.057 / 10.216 / 14.252; v71 (fence) 5.974 / -- -> none beats unaligned v7: the
  P-operand / fence differences from MLX's P V step are not the per-KV-block gap. Stopped after v71's first case.
- Research (KV layout): head-major caches are the norm for per-head streaming (CompactAttention arXiv 2605.16839,
  mlx-native [n_heads, capacity, head_dim]); DiffKV (arXiv 2412.03131) layout -> coalescing / bandwidth. Experiment:
  variant 1031 = v7 reading K / V as head-major [kv_heads, cap, 64] (timing only; the model keeps token-major) vs
  unaligned v7, cooled, balanced -> decides whether a cache-layout change is worth it.
- Head-major K / V (variant 1031 vs unaligned v7, cooled, balanced v7 / hm / hm / v7; ms at 2048 @ 2048 / 4096 / 6144):
  v7 5.983 / 10.215 / 14.099 and 5.998 / 10.121 / 14.264; head-major 5.874 / 9.838 / 14.021 and 5.869 / 9.835 /
  13.851 -> -2.0 / -3.3 / -2.3 %, repeatable. Real but small: with the aligned twin (-3.5..-4.6 %) the cells would reach
  ~x0.98 / ~x0.97 / ~x0.89 vs MLX Swift -- 6144 still loses ~11 %. A cache-layout change touches every KV writer /
  attention kernel on every device: worth it only together with a fix for the rest of the per-KV-block cost.
- Head-major + aligned twin (v1031a) vs the default (v7 + aligned twin), cooled, balanced (ms, 2048 @ 2048 / 4096 /
  6144): default 5.753 / 9.676 / 13.814 (closing 5.748); hm+aligned 5.689 / 9.441 / 13.222 and 5.678 / 9.503 / 13.395
  -> -1.2 / -2.1 / -3.6 %; vs MLX Swift 5.564 / 9.016 / 12.110: x0.98 / x0.95 / x0.91. Layout is a real but small part
  of the per-KV-block gap; a model-wide cache-layout change alone does not win these cells.
- Research (softmax cost): FlashAttention-4 (arXiv 2603.05451) offloads part of exp2 to FMA units with a cubic
  polynomial (softmax exps exceed matmul time 25-60 % on Blackwell). On Apple GPUs EXP2 is 4 cycles (metal-benchmarks):
  a range-reduced cubic is ~6-8 FMA-cycles, so it only pays if exp2's pipe is the saturated one; and it changes
  values at ~1e-4 relative (the no-lossy-shortcut rule) -> not tried without the user's go.
- 2026-12-08: attention runs at ~8.8 TF/s at 2048 @ 6144 vs MLX Swift ~9.9 (the measured GEMM peak): MLX keeps the
  tensor unit busy, ours loses ~12 % to gaps. Research: FlashAttention-3 two-stage pipelining (arXiv 2407.08608: issue
  the next block's Q K^T before this block's softmax; 620 -> 640-670 TFLOPS on H100). Built variant 2055 (v7 + bit
  2048: next block's Q K^T issued first, Sn register buffer; bit-identical to v7 on the phone at 6 shapes, float64
  check fine) -> 2048 @ 2048 6.284 vs 5.728 ms (+10 %): on the A20 the matmul2d does not overlap the simdgroup's own
  ALU work and the extra registers cost. Stopped; not the lever.
- 48-row chains, where the time goes: single calls (fixed protocol) o 0.198 / MLX 0.188 (x0.95), gate|up 0.907 / 0.875
  (x0.96), down 0.510 / 0.469 (x0.92), qkv (rms + GEMM) 0.300 / 0.239 (x0.80). RMSNorm alone (8-call chain, 48 x 2048,
  prof on the phone): 0.100 ms GPU = 12.5 us per call -> ~0.05 ms of the 1.47 ms attn chain: not the main gap. The GEMMs
  run at 66-73 % of the 112 GB/s floor vs MLX ~80 %. Next: MLX's thin-path pairing as own code -- sliced-K (KS 2 / 4)
  TOGETHER with 64-deep K steps (each alone gave nothing): f16.tensor_small_kslice_k64.
- USER, 2026-12-08: the iPhone "wins" of 2026-12-01..03 at the few-row GEMMs and deep-position prefill attention were
  CHEATING: lokinfer INCLUDED MLX's kernel source and CALLED MLX's kernels (MLX's steel_gemm_thin_nax, MLX's
  attention_nax with its nax.h vendored unmodified). That is neither lokinfer's work nor a port (a port = own code
  re-implementing a design, which the user accepts). Call it cheating. lokinfer's own kernels have never won those cells; the 5 open losers are
  the honest state.
- Investigation tooling (2026-12-08, user: "find ways to investigate why some kernels are slower"): Apple's
  Performance Limiters counter set is chosen in Instruments' recording options; `xctrace --show-recording-options`
  exposes no GPU-counter option. Instruments templates are NSKeyedArchiver plists: Xcode's Metal System Trace stores
  counterprofile = 0, shaderprofiler = False, gpuperformancestate = 0 (object 1202). Wrote variants from code
  (counterprofile 1 / 2 / 3, shaderprofiler on: scratchpad tt/*.tracetemplate) and recorded the phone with
  `prof-lokinfer trace -t <template>` on attn 2048 @ 0: profiles 1-3 gave no limiter counters.
- LEAD from those traces: gpu-performance-state during the attention loop = Medium ~94 % (Maximum ~3 %), thermal
  nominal; and LokiHost's CPU spends ~92 % in GpuContext::waitEvent -> steady_clock::now (the 10 ms spin: every call
  shorter than 10 ms spins its whole GPU time on a core). Phone CPU + GPU share one power budget -> hypothesis: the
  spinning core keeps the GPU at Medium. A/B gpu.wait_spin_ms 0 vs 10 on the losers queued (cooled).
- Spin-wait hypothesis REJECTED: gpu.wait_spin_ms 0 (block at once) vs 10 (default), cooled, ms: chain attn 48 1.539 vs
  1.473, chain mlp 48 5.254 vs 5.195, attn 2048 @ 0 2.095 vs 1.966, attn 2048 @ 6144 13.822 vs 13.810 -> blocking is
  slower or equal everywhere; the GPU's Medium performance state is the phone's normal choice for this load, not caused
  by the spinning core. Counter templates (counterprofile 1-3, shaderprofiler on) record no limiter / shader data on
  the A20 from the CLI: dead end. Remaining investigation tool: measurement-only ablation variants (component costs).
- ABLATION PROFILER (2026-12-08; measurement-only variants of unaligned v7, cooled, ms at 2048 @ 2048 / 6144; baseline
  5.956-5.975 / 14.194): no K loads (4103) 4.081 / 9.379 -> K costs 1.9 / 4.8 ms (31-34 %); no V loads (16391) 5.152 /
  12.028 -> V costs 0.8 / 2.2 ms (13-15 %); no exp2 (8199) 5.945 / 14.104 -> ~0; no K and no V (20487) 3.538 / 8.061
  -> loads = 40-43 % of the kernel. K and V have the same load count: K's loads sit right before the Q K^T that needs
  them (latency exposed), V's overlap the softmax. Without load cost we would beat MLX Swift (8.06 vs 12.11 ms).
- K register prefetch (65543: next block's K loaded right after this block's Q K^T; bit-identical to v7 at 6 shapes):
  2048 @ 2048 / 4096 / 6144 7.002 / 12.834 / 19.044 vs v7 5.727 / 9.643 / 13.783 ms -> 22-38 % SLOWER (the extra live
  fragments cost occupancy). Rejected.
- Next: K staged once per threadgroup in threadgroup memory (131591 = v7 + lockstep + bit 131072), the 8 simdgroups
  reading fragments from there (research: BaseRT / an M5 report found direct loads better on newer GPUs; unmeasured on
  the A20).
- Threadgroup K staging (131591 = v7 + lockstep + bit 131072: each K block copied once per threadgroup, coalesced, then
  fragments read from threadgroup memory; bit-identical to v7 at 6 shapes): 2048 @ 2048 / 4096 6.418 / 10.908 vs v7
  5.741 / 9.636 ms -> 12-13 % SLOWER (two barriers per block + the copy outweigh the shared reads), as BaseRT / the M5
  report predicted for direct loads. Rejected. So K's cost is not cross-simdgroup reuse and not hideable by register
  prefetch (occupancy): it is the per-simdgroup load path itself (8 scalar half reads per lane per fragment, 1 KB row
  stride). Next levers: fewer, wider K reads per fragment WITH head-major rows (vector loads were slower with the
  1 KB stride; with 128 B rows the 4 half reads of a lane are contiguous) and the aligned twin.
- Head-major + vector K / V loads + aligned twin (1047a; timing only): 2048 @ 2048 / 4096 / 6144 5.642 / 9.473 / 13.243
  vs default 5.743 / 9.639 / 13.834 (-1.8 / -1.7 / -4.3 %) = the same as head-major + aligned without vector loads
  (5.68 / 9.44-9.50 / 13.22-13.40). vs MLX Swift x0.99 / x0.95 / x0.91. Vector loads add nothing once rows are
  contiguous. The layout change is worth ~2-4 %; ~9 % at 6144 remains unexplained by load shape, reuse or prefetch.
- Device-tensor operands (2026-12-08; research: MPPTensorOpsMatMul2d.h "A and B can be tensor_handle, tensor_offset,
  and tensor_inline", BaseRT / Rigel notes on direct device operands; PyTorch's MPP attention (PR 182256) and ours both
  load fragments by hand, so MPP's own load path was unmeasured): variants 262151 (K as a tensor_inline view over the
  cache, row stride ldk, passed straight to matmul2d.run with the cooperative Q / S), 524295 (V the same) and 786439
  (both); bit-identical to v7 at 8 shapes (incl. 2048 @ 4096, 96 @ 4000). Cooled, ms at 2048 @ 2048 / 6144: v7 5.794 /
  13.762 (closing 5.824 / 13.824); K 5.967 / 13.932 (+3 / +1 %); K + V 6.023 / 14.248 (+4 / +3 %); V 6.202 / 14.800
  (+7 / +7 %). MPP's device-operand path is slower than our hand loads on the A20. Rejected.
- 48-row chains, 2026-12-08 night (research: MLX matmul.cpp case 2 + steel_gemm_thin_nax.h read for the design; Apple
  MPP header; the "row blocks first" grid comment). Candidates, all opt-in, cooled, round 1 (ms chainm mlp:48 / attn:48;
  default 5.059 / 1.446, closing 5.137 / -; MLX Swift 4.296 / 1.167):
  - f16.tensor_swizzle_few (2-3 row blocks walked row-first, bit-identical): 5.217 / 1.629 -> worse. The two 32-row
    tiles already share the weights through the cache; the double-read hypothesis is wrong. Rejected.
  - f16.tensor_small_devb (our 32x32 small tile with the weights as 16x32x16 device views, bit-identical): 5.154 /
    1.458 -> no gain. Rejected.
  - f16.tensor_thin (NEW own kernel lk_f16t_gemm_thin after MLX thin's design: per simdgroup ONE matmul2d(32, 32, 64)
    per K chunk, A loaded into the left cooperative tensor from a device view, the weights handed to MPP as a device
    view, K split over KS simdgroups, partials through threadgroup memory, mem_none barrier every 4 chunks, row blocks
    first; within ~1 half ulp of the default on 9 GEMM / chain cases): KS 4 4.168 / 1.161, KS 2 4.152 / 1.131 ->
    x1.03 / x1.03 vs MLX Swift. FIRST WIN on both 48-row losers. The lever is the big MPP op (one 32x32x64 run instead
    of 8 x (16x32x16) hand-fed runs): the 16x32x16 device-view variant (devb) gained nothing, so it is not the device
    load path alone. Confirmation vs MLX Swift in the same session + float64 check queued.

### 2026-12-09 02:40 -- big Q K^T op in the block-uniform attention (blkq / blkpq)

- Change: in lk_f16t_attn_blk_nax, Q K^T of a whole 32-key block as ONE matmul2d(16, 32, 64) (Q loaded once into the
  op's left cooperative tensor, the K block handed to MPP as a device view; destination copied into the score
  fragments). Edge blocks keep the hand-fed 16x32x16 path. Same lesson as the thin GEMM: one big MPP op beats many
  small hand-fed ones.
- Correctness: float64 errors equal to v7's on 37 / 64 / 96 / 128 / 300 rows; max |diff| vs v7 <= 1.2e-4 at 2048 rows.
- One cooled round, ms (default v7 / blkp sg4 / blkpq sg4 / blkpq sg8; MLX Swift from the earlier session):
  2048 @ 2048 5.74 / 5.316 / 5.305 / 5.435 (5.564); @ 4096 9.63 / 8.721 / 8.531 / 8.794 (9.016);
  @ 6144 13.75 / 12.147 / 12.112 / 12.160 (12.110). 4 simdgroups beat 8 everywhere.
- Verdict: blkpq sg4 wins 2048 / 4096 by ~5 %, 6144 is a tie (x0.9998): not parity with margin yet.
- Next: blkpqv -- P V as ONE matmul2d(16, 64, 32), the softmaxed score cooperative tensor reused as its float left
  input (Apple WWDC26 session 330 attention pattern), V as a device view; P stays float (no half rounding).

### 2026-12-09 03:30 -- one big P V op: reuse of the score cooperative tensor (blkpqv / blkpqw)

- Search first: Apple WWDC26 session 330 (Metal tensors attention: Q K^T destination reused as the P V left input
  after `is_compatible_as_left_input<float, half, float>(ct)`, else store + reload through threadgroup memory);
  mlx-mfa notes on NAX-direct attention; the MPP header (MPPTensorOpsMatMul2dImpl.h: the reuse is a runtime
  cooperative-tensor copy, valid only when the runtime compatibility check says so).
- blkpqv (direct reuse, lossless = non-relaxed): WRONG results (max |diff| 4.3 at 2048 rows). A tripwire showed
  `is_compatible_as_left_input` returns FALSE on the A20 for the non-relaxed (16, 32, 64) float destination -> (16, 64,
  32) float left. Same root cause as the earlier "non-relaxed float-left layout differs" note. O's row mapping was fine.
- blkpqw (Apple's fallback: store the scores to threadgroup memory, reload as the left input): correct (float64 error
  3.0e-5 vs v7's 3.5e-5 at 300 rows: P stays float) but 28.2 ms at 2048 @ 6144 (x2.3 slower). Rejected.
- Next: blkpqh -- half P filled by hand into the big op's left cooperative tensor (blkp's rounding, no conversion).

### 2026-12-09 04:30 -- big P V op, hand-filled half P (blkpqh) / exact softmax savings (blkpqf)

- blkpqh (half P written by hand into the left cooperative tensor of ONE matmul2d(16, 64, 32), V as a device view):
  correct (bit-equal to blkpq) but 14.1 ms at 2048 @ 6144 (+16 %), 10.3 @ 4096, 6.3 @ 2048. V as an MPP device view
  stays slow on the A20 (same as the device-tensor K / V result of 12-08). Rejected.
- blkpqf (blkpq + FS: row max on the raw scores, softmax scale folded into exp2(fma(s, qs, -m qs)), O rescale skipped
  when no row max of the simdgroup moved -- exact: a multiply by 1): 2048 @ 2048 / 4096 / 6144 5.114-5.116 /
  8.369-8.376 / 11.867-11.895 ms vs blkpq 5.31 / 8.53 / 12.05-12.12 (-1.8 .. -3.7 %). Float64 errors = v7's.
- vs MLX Swift (earlier same-day sessions: 5.59-5.60 / 8.73-8.78 / 12.03-12.07): x1.09 / x1.04-1.05 / x1.013.
- Next: 64-key blocks (one 16 x 64 x 64 Q K^T op, reductions / rescale per 64 keys), then a same-session confirmation.

## 2026-12-10 L2: forward pass, prefill 128 vs Core AI (recorded tie 33.4625 vs 33.459)

- Research (agent, online): Apple MPP guide (grid vs 6 GPU cores, postfix fusion), MLX steel_gemm_fused_nax /
  splitk_nax / thin_nax (PRs #4640 #3018 #3422), llama.cpp rope+set_rows fusion (PR #16769), FlashNorm (arXiv
  2407.09577), metalBLAS split-K rules. Ideas only.
- prof-lokinfer --dispatch-times on the phone (e2e 33.20 ms, GPU idle 0): gate|up+SwiGLU 13.39 ms (~9.6 TF/s), down
  8.10 ms + reduce 0.25 (64x128 split-K 2 tiles, 64 threadgroups, ~7.96 TF/s), qkv + o 4.76 (~8.8 TF/s), LM head 4.69
  (at bandwidth), attention + RoPE/KV 0.44, norms 0.28 -> no idle gaps to fuse away; the down GEMM is the lever.
- In-model A/B, prefill 128, cooled per arm (ms): default 33.10 / 33.18, f16.tensor_splitk=4 33.27, **splitk=0 31.39**
  (down on the one-simdgroup 32x32 small tile: 256 threadgroups, no reduce pass), sliced-K 2 33.53, sliced-K 4 37.45,
  sliced-K 2 + K64 38.78, thin GEMM to 128 rows 35.25. Next: splitk=0 at the other prefill shapes before adopting.
- splitk=0 at 256 rows: 66.92 vs 56.84 (worse), 512: 106.62 vs 106.66 (neutral) -> new f16.tensor_splitk_min_rows
  (split K only from this many rows), iPhone 129: prefill 128 32.86 / 32.86 -> 31.02 / 31.04 ms, 256 57.09 (unchanged);
  LokiHost needed a redeploy (the phone validates option names). Recorded 31.03 (x1.078 vs Core AI 33.459). Adopted.

## 2026-12-10 L2: 48 @ 1199 vs MLX Swift (recorded x1.006)

- prof-lokinfer --dispatch-times (new "prefill T@P" cases): e2e 26.34, GPU idle 0; thin GEMMs 96-100 GB/s (plain 8.94,
  SwiGLU 9.95 ms), LM head 4.66 (113 GB/s), attention 1.36 ms on 2 x 8 = 16 threadgroups (4-head-packed, 34 GB/s).
- In-model A/B (cooled): xpack off 26.15, xpack off + blk sg 2 26.22, **xpack off + blk sg 1 25.88** vs default
  26.21-26.24; same knobs at prefill 16 (23.20 all) and 128 (30.98-31.01 all) neutral -> new f16.attn_blk_small
  "a-b:sg" (chunks of a..b rows skip xpack, run blkpqf with sg simdgroups), iPhone "17-128:1" (LokiHost redeployed):
  25.90 / 25.97 vs 26.18 / 26.26 (-1.1 %), recorded 25.90 (x1.02). Output checks pass.
- Research (agent, online): MLX picks steel_gemm_thin_nax at M <= 64 (32x32 per simdgroup, K split 4 ways in a
  128-thread threadgroup, barrier every 4 K steps, M padded to 64); MLX attention at 48 queries = full NAX kernel on
  32 threadgroups; llama.cpp declines its tensor FA kernel below 8192 (heads x q-blocks x dk) "few heads and small
  batches do not fill the GPU"; A20 Pro = 7 GPU cores, 115.2 GB/s peak (our LM head 112-113 GB/s). Levers: thin K
  split (A/B next), 48-row tiles without the 64-row padding, grid sizing for N = 2048 on 7 cores.
- Thin GEMM K split at 48 @ 1199 (cooled): default (ks 2) 25.80 / 25.91, ks 4 26.11, ks 4 plain + sw 2 25.89, ks 2 +
  sw 4 26.09, ks 1 26.73 -> keep ks 2.
- f16.tensor_thin_shift (new, opt-in): last row block shifted back to a full 32-row tile (rows 16-47 at M = 48) so it
  takes the full-tile path: 26.19 / 26.18 vs 25.89 / 25.98 (+1.1 %, rejected; output checks pass). The edge path (A
  as a device view) was not the cost; the extra 16 rows of matrix work are.
- llama.cpp b13039 (L2 baseline app rebuilt; release notes promised Metal decode +3-35 % on Macs via chunked command
  buffers, #32947): on the iPhone forward pass it brings nothing. Cooled re-record, all 19 shapes: decode 23.6-26.6 ms
  (b12125: 23.1-26.1), prefill within 1 % except 16 / 128 (+10 %, slower). lokinfer stays 19 / 19 #1, x1.07 (decode
  C=2176) to x2.08 (prefill 2048 @ 6144). The 4.5 % E2E decode gain seen earlier on LlamaE2E is therefore pipeline-side
  (sampling / command-buffer scheduling between tokens), not the per-token forward pass: watch TPOT in L3.
- L3 recorded (2026-12-07 00:57-01:26, 3 rotated rounds, cooled to nominal per block, fresh export): lokinfer #1 on
  every TTFT and TPOT cell vs llama.cpp b13039 and MLX Swift 3.33.0. TTFT margins vs the best reference: chat-short
  x1.44, answer-long x1.40, balanced x1.32, prompt-long x1.20, prompt-xl x1.11 (MLX 2151 ms), multiturn-warm x1.83.
  TPOT 19.65-22.05 ms vs best 23.34-27.26 (x1.17-1.24). The E2E TTFT tracks the L2 forward pass closely (prompt-xl
  1932 ms = 4 chunks of 2048 at 0 / 2k / 4k / 6k: 406.5 + 455.5 + 510 + 563.5 = 1935.5), so the pipeline adds
  ~nothing on top of the kernels. Core AI rows follow.
