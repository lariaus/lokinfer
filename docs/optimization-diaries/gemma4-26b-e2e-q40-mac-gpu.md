# Gemma 4 26B-A4B QAT Q4_0, Mac GPU: E2E pipeline

Goal (user, 2026-12-19): working correctly E2E with every test passing; little optimization ("ok to be slower than the
references for now"). Forward pass: docs/models/gemma4-26b.md (its optimization is paused by the user).

## 2026-12-19 · first E2E run
- Nothing new in C++: the 31B's kv_groups / ring reuse and the shared exporter (models/text_export.py). model.py gained
  token_io / no_head on the opt graphs (the T = 1 graph becomes the decode graph).
- First greedy run identical to the 65-token reference: TTFT 90 ms for 23 tokens, decode 116 tok/s (TPOT 8.6 ms).
- Goldens pitfall: the 26B's reference run (torch f16 greedy, the sequence every reference row is teacher-forced on)
  leaves the f64 argmax at router near-ties (long: 17, 22). greedy_*.json now stores that sequence as gen_ids and the
  f64 argmax apart; before, the KL gate compared rows on the wrong context (0.96 instead of 9.4e-4).

## 2026-12-19 · recorded session (lokinfer + llama.cpp, same GGUF, 2 rounds)
- MLX not recorded (decision 15:43): the goal accepts being slower than references, so its ranking changes no decision
  now; 3 engines need 3 rounds (~35 min). A 1-scenario MLX smoke run gave TPOT 41 ms on chat-short (vs lokinfer 8.6
  ms standalone): suspicious, unverified, not quoted as a result.
- Result (session 2026-12-19T15-44-35, 736 s, recorded): lokinfer #1 on 6 / 6 vs llama.cpp b13039. TTFT ratio
  (ours / llama.cpp) 0.67-0.89 (chat-short 172 / 211 ms, prompt-xl 9.5 / 14.3 s, multi-turn warm 109 / 153 ms), TPOT
  0.69-0.73 (9.4-10.8 vs 13.3-15.4 ms).

## G26X.7 L3 (2026-12-19 23:10-)

- 23:10-23:26 recorded session 2026-12-19T23-10-50 (lokinfer + llama.cpp b13039, 2 rounds x 2 repeats, 92 s cool-down
  per block): lokinfer #1 on 12 / 12 cells. TTFT ours / llama.cpp: chat-short 188.6 / 213.2 (0.885), answer-long 346.0
  / 367.9 (0.940), balanced 1087.9 / 1297.4 (0.839), prompt-long 2201.6 / 2716.3 (0.811), prompt-xl 9491.6 / 13707.8
  (0.692), multiturn-warm 108.4 / 138.3 (0.784); TPOT 9.17-10.49 vs 13.02-14.37 ms (0.70-0.74).
- Short-prompt TTFT read worse than the 15:44 record (chat-short 172 -> 189). Not the code: an in-process A B B A of
  the forward pass with today's GEMM defaults vs the 15:44 values: prefill 128 146.3 vs 149.2 ms (today faster); a
  quick E2E run right after: chat-short 157.9, answer-long 265 / 344 per rep. Cause = the GPU clock state after
  decode: the record's rep 1 of chat-short follows rep 0's 256 decode steps: 171 / 201 and 172 / 210 ms (llama.cpp
  210 / 220, 201 / 222). In process (scratch script): prefill 128 after prefills 147 ms, after 1 s idle 154, right
  after 256 decode steps 147 -> 177 -> 231 -> 235 over 4 repeats; a Metal trace shows the GPU busy time itself rising
  (176-226 ms, no idle inside the call) for the next ~2 prefills. Our decode keeps the GPU 91 % busy (8.74 ms busy +
  0.88 ms gap per step in forward_logits). With powermetrics sampling at 50 ms the penalty disappeared (146.7 after
  decode): the measurement perturbs the governor. Reading: the governor lowers the clock during the memory-bound
  decode and ramps slowly at the next compute-bound prefill; llama.cpp pays ~10-20 ms, we pay ~30-40. No Metal API sets
  the performance state; parked as a platform effect (both engines go through the same sequence in the protocol).
- 23:38-23:48 MLX rows (engine-only record, merged per row key; session 2026-12-19T23-38-13): TTFT 250 / 428 / 1388 /
  2732 / 11335 ms, TPOT 14.1-16.3 ms; multiturn-warm REJECTED (mlx-lm's worker reused 0 of the 1180 cached tokens: no
  prefix reuse for this model's cache). Page docs/results/e2e-results.md: "lokinfer #1 in 6 / 6 scenarios", overall
  TTFT 1.22x and TPOT 1.37x faster than the best (llama.cpp). Post-decode penalty A B B A (today's options vs the 15:44
  set, in process): the same growing penalty in both arms (after decode 157 / 181 / 188 / 209 ms medians), today's
  prefill after prefills 148 vs 151.5 ms: the session state, not a code regression.

## G26X.8 L3 (2026-12-20 03:00-)

- 03:02 the record run's TTFTs matched 12-19's to the ms (balanced 1088.9 vs 1087.9): the E2E package
  (~/.cache/lokinfer/models/gemma-4-26b-a4b-it-qat-q4_0, exported 12-19 15:34) baked 6 of today's 23 runtime options
  (strings of the .skel files). Every G26X.5-8 option (P V half-P / e16 scratch, expert tile bucketing + full tiles,
  decode splits, router K-split, dense tile rules) never reached E2E, the G26X.7 L3 record included. The port doc
  already said "re-export after every tuning change"; now enforced: bench/e2e/package.py re-exports before every
  lokinfer run (bench/e2e/run.py on the Mac, iphone_baselines.py on the phone). Proof (--quick, lokinfer only):
  balanced TTFT 1089 -> 1000.5 ms, prompt-xl 9496 -> 8579 ms (-9.7 %).
- 03:07-03:22 recorded session 2026-12-20T03-07-45 (fresh package: all 23 options; lokinfer + llama.cpp b13039, 2 x 2):
  #1 on 12 / 12 cells. TTFT ours / llama.cpp: chat-short 186.6 / 208.5 (0.895), answer-long 345.1 / 367.2 (0.940),
  balanced 1025.8 / 1307.0 (0.785, was 0.839), prompt-long 2080.5 / 2750.5 (0.756, was 0.811), prompt-xl 8788.8 /
  13789.5 (0.637, was 0.692), multiturn-warm 108.2 / 140.3 (0.771); TPOT 9.04-10.78 vs 12.60-14.77 ms (0.71-0.78).
  Page docs/results/e2e-results.md: "lokinfer #1 in 6 / 6 scenarios", overall TTFT 1.26x (was 1.22x), TPOT 1.37x
  faster than the best (MLX rows from 12-19 23:38 kept). Thinnest: answer-long TTFT 0.940, chat-short 0.895 (short
  prefills after decode: the post-decode clock state, G26X.7).
- 05:34-05:48 recorded session 2026-12-20T05-34-03 (after moe.single_max 3; package re-exported by the harness;
  lokinfer + llama.cpp b13039, 2 x 2): #1 12 / 12 vs llama.cpp. TTFT ours / llama.cpp: chat-short 175.9 / 210.8
  (0.834, was 0.895), answer-long 332.8 / 366.7 (0.908, was 0.940), balanced 1015.0 / 1303.4 (0.779), prompt-long
  2042.6 / 2721.7 (0.750), prompt-xl 8698.7 / 13703.3 (0.635), multiturn-warm 94.1 / 138.4 (0.680, was 0.771). TPOT
  8.94-10.17 vs 12.69-14.63 ms. Page: "lokinfer #1 in 6 / 6", overall TTFT 1.32x (was 1.26x), TPOT 1.40x (was 1.37x)
  vs the best (llama.cpp).

- 06:12 the 05:34 record is void: its moe.single_max 3 default fails test_greedy_golden[medium] once the package is
  re-exported (the E2E slow tests had been reading a stale package; they now re-export once per process). Default
  back to 0; decode GEMV 4x4s kept (bit-identical). L2 decode round at the shipped defaults 3 / 3 won (C=128 0.777,
  C=1023 0.750, C=8319 0.768). 06:19 L3 re-record launched with the shipped defaults.
- 06:19-06:34 recorded session 2026-12-20T06-19-13 at the shipped defaults (q40_gemv 4x4s, moe.single_max 0;
  package re-exported; lokinfer + llama.cpp b13039, 2 x 2), replacing the void 05:34 session: #1 12 / 12 vs
  llama.cpp. TTFT ours / llama.cpp: chat-short 188.2 / 207.9 (0.905), answer-long 354.7 / 367.2 (0.966), balanced
  1042.6 / 1306.8 (0.798), prompt-long 2110.8 / 2736.5 (0.771), prompt-xl 8838.8 / 13808.6 (0.640), multiturn-warm
  110.0 / 139.6 (0.788). TPOT 9.01-10.31 vs 12.49-14.68 ms (0.70-0.73). Page: "lokinfer #1 in 6 / 6", overall TTFT
  1.24x, TPOT 1.39x vs the best (llama.cpp). Thinnest: answer-long TTFT 0.966, chat-short 0.905.
