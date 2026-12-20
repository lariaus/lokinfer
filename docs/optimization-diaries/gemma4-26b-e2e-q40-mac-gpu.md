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
- 07:06-07:21 session 2026-12-20T07-06-35 (moe.single_max 1): lokinfer chat-short 170.9 (was 188.2), answer-long
  335.2 (354.7), multiturn-warm 96.6 (110.0) ms TTFT, TPOT 8.65-10.16 ms. llama.cpp's second process was disturbed
  (round 1 chat-short 220.5 / balanced 1313.2 ms as in earlier sessions; round 2 233.6 / 1689.4, +1.1-1.3x): the
  medians flatter us, so the session was re-recorded (07:22). Against llama.cpp round 1 only: 0.775 / 0.909 / 0.774 /
  0.742 / 0.627 / 0.693.
- 07:21-07:35 session 2026-12-20T07-21-42 (same code): llama.cpp's round-2 process slow again (chat-short 214.2 ->
  267.3, balanced 1312.1 -> 1836.1, prompt-xl 13806 -> 15761 ms; its round 1 = the 06:19 session's values), so its
  medians are inflated and the page's overall TTFT names MLX as the best (1.32x). Not our code: the 06:19 session had
  no such step. Ours vs llama.cpp's clean round 1 (session medians): chat-short 174.5 / 214.2 (0.815), answer-long
  336.5 / 374.8 (0.898), balanced 1065.1 / 1312.1 (0.812), prompt-long 2097.6 / 2740.8 (0.765), prompt-xl 8692.4 /
  13806.3 (0.630), multiturn-warm 97.7 / 138.7 (0.704). To re-record on a settled machine with the next change.
- 07:37-08:05 a stray CPU job of my own (a transcript search moved to the background on its timeout, 100 % of one
  core) ran under the 07:46-08:05 races and an 08:00 llama.cpp-only probe (both llama.cpp processes slow: balanced
  1448 / 1438 ms); killed 08:07. It does not explain the 07:06 / 07:21 sessions (started later).
- 08:08-08:22 recorded session 2026-12-20T08-08-20 on the clean machine (single_max 1): #1 12 / 12 vs llama.cpp. TTFT
  ours / llama.cpp: chat-short 177.5 / 207.3 (0.856), answer-long 337.7 / 374.5 (0.902), balanced 1020.8 / 1398.2
  (0.730), prompt-long 2059.0 / 2882.5 (0.714), prompt-xl 8790.1 / 14176.6 (0.620), multiturn-warm 97.7 / 152.8
  (0.639); TPOT 8.81-10.39 vs 12.60-14.79 ms. llama.cpp's round-2 process again slower on balanced (1322 -> 1474)
  and warm (139 -> 167), smaller than before. Page: "lokinfer #1 in 6 / 6", overall TTFT 1.33x vs the best per
  scenario (MLX on prompt-xl / prompt-long), TPOT ~1.4x.
- 08:25-08:35 where answer-long's TTFT goes (scratch stage timer: tokenize / prefill / first token / emit per
  request, ctx 8448, pipeline depth 1): tokenize ~1 ms, first token + emit < 0.1 ms; the 256-token prefill is 253 ms
  on the first request and 360-383 ms from the 3rd-5th on. Same with 16 output tokens per request (253 -> 380 ms in
  ~3.5 s of load), so it is not the decode's clock state: sustained compute load lowers the GPU clock (prof-lokinfer
  power: 25.3 W, 1128 MHz average over 8 short requests; 16-17 W, ~1.0 GHz in decode-heavy runs; M2 Max max ~1.4 GHz;
  die 55-58 C, no thermal warning). TPOT moves only +9 % (memory-bound). Consequences: back-to-back E2E TTFT is set by
  the sustained clock, i.e. by energy per prefill as much as by cold-clock time, and llama.cpp pays the same. Kernel
  races at a fresh clock can mis-rank variants that trade ALU work for bandwidth: race prefill candidates after a
  sustained warm-up (LOKINFER_BENCH_WARM_S) and compare energy (W x time) too.
- 09:28-09:43 recorded session 2026-12-20T09-28-15 after the decode end-of-layer norm hoist + vectorized attention
  merge (both bit-identical; lokinfer + llama.cpp b13039, 2 x 2): #1 12 / 12 vs llama.cpp, 6 / 6 vs the best per
  scenario. TTFT ours / best: chat-short 183.9 / 207.8 llama.cpp (0.885), answer-long 343.3 / 371.2 (0.925),
  balanced 1005.7 / 1388.3 MLX (0.724), prompt-long 2102.4 / 2731.7 MLX (0.770), prompt-xl 8867.2 / 11335.4 MLX
  (0.782), multiturn-warm 100.4 / 147.6 llama.cpp (0.680); TPOT 8.88-10.47 vs 12.58-14.92 ms (0.70-0.74). Geomean vs
  the best: TTFT 1.27x, TPOT 1.40x. Same as the 08:08 session within its spread (the decode changes are ~1 % of a
  step; chat-short's round-1 first request 191.5 ms is the cold one).

## Close (2026-12-20 10:20)

The user closed G26X ("perf is good enough"). Final recorded session 2026-12-20T09-28-15: #1 6 / 6 vs the best
engine per scenario. TTFT 1.27x, TPOT 1.40x (geomean). The largest remaining gaps are TTFT chat-short (0.885) and
answer-long (0.925) vs llama.cpp. Both are prefill at the sustained clock (~1.1 GHz under load).
