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
