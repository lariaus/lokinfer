# Llama 3.1 8B Instruct, f16, Mac GPU: E2E pipeline

Current state (2026-11-29): forward pass ported and tuned (decode 40.3 ms at C = 128, at the bandwidth floor of
38.3-41.3 ms for 14.35-15.01 GB read per token at 364-375 GB/s; prefill 553-658 tok/s). The E2E pipeline is being
built (todo L, plan docs/impl-notes/llama3-e2e-plan.md); no E2E measurement yet.

Known levers to try (from the 2026-11-29 research pass; details doc "Generation Loop" §8.3, forward-pass and KV
sections): pipelined loop (expected < 1 % here), fused RoPE + KV-write decode attention in the f16 graph, no LM head on
non-final prefill chunks, no KV zero-fill, small-T key-split attention for warm turns, commit granularity under
pipelining, block-not-spin waits.

## 2026-11-29 · no LM head on non-final prefill chunks · kept (bit-identical by construction)
- Idea (KV/prefill research pass): every 2048-token chunk computed and copied back last-row logits that were thrown
  away; prompt-xl (4 chunks) paid 3 extra head passes (8B: ~1 GB read each). New graph variant model.no_head (output =
  the last hidden row, no final norm / head), exported as prefill_kv.gpu, used by the pipeline for non-final chunks.
- Result: 1B E2E tests incl. the 8169-token golden identical (16 passed); timing in the next recorded session.
- Note: Core AI cannot run the 8B f16 on the 32 GB Mac (specialized package ~31-43 GB): the card's baselines are
  llama.cpp and MLX.

## 2026-11-29 · small-T "extend" attention on a long cache · kept (Mac default)
- Idea (plan candidate 8; MLX sdpa_vector_2pass for qL <= 8, llama.cpp vec kernel with nwg = 32 splits for ne01 < 20,
  read in ggml-metal-ops.cpp): our T > 1 flash kernel never splits the keys.
- Microbench (attention op alone, 30 runs per arm, arms alternating, 3 rounds): 8B pos 8000 T = 2..32 flash ~1.85 ms
  per layer (KV at ~18 GB/s) vs T = 1 0.22 ms. Built f16.attn_small_t_rows (T rows of the key-split decode) and
  f16.attn_split_flash_max_t (key-split flash + row-aware combine; partials scratch q_heads x 256 x (HD + 4)).
- Result: rows -84 / -74 / -58 % at T = 2 / 4 / 8 (pos 8000), loses from T = 16-32; key split -48 / -44 / -39 / -20 %
  at T = 8 / 16 / 32 / 48 (pos 8000), loses on caches < ~32 T + 1024 keys. 1B in-model warm turn at pos 4000: TTFT
  -12..-33 %; 8B in-model warm turn at pos 4000 (one process per arm, 2 pairs): TTFT 56.9 / 59.7 / 64.9 / 89.5 /
  154.7 vs 85.9 / 86.9 / 89.7 / 127.1 / 191.9 ms at T = 4 / 8 / 16 / 32 / 48 (-34 / -31 / -28 / -30 / -19 %); pair 2
  (Mac hotter) -37 / -33 / -23 / -14 / -6 %. Tests: 171 attention cases (both modes vs float64), 510 attention tests with the new defaults, 1B E2E
  green after re-export.
- Decision: Mac defaults rows for T <= 8, key split for T <= 64 when keys >= 32 T + 1024; iPhone off until its A/B
  (queued). multiturn-warm (T = 48 at pos 1202) is below the gate: unchanged; the win is deeper conversations and
  speculative verification later.
- Side finding: 8B warm-turn TPOT ~6 % above cold at equal context in every round (cold follows a 3 s prefill, warm a
  0.35 s one): the decode GPU clock (DVFS) effect already seen in C20, not the warm path.

## 2026-11-29 · steel GEMM swizzle (f16.steel_swizzle_mb=40) · VOID (2026-11-30: run.py never applied --lk-settings: both arms were identical; redo)
- 3 alternating 8B quick pairs: noise swamped it (TPOT 45-59 ms across pairs though decode does not use the GEMM;
  balanced TTFT 1955-3144 ms): builds and kernel tests of mine ran between / during the pairs, and the Mac was hot.
  Prompt-long TTFT on / off: 5155 / 5000, 5163 / 3967, 4736 / 5125. Retest on a quiet, cool Mac only (build lock held).

## 2026-11-30 · first recorded 8B session (lokinfer / llama.cpp / MLX, 2 rounds x 2 repeats) · baseline, TPOT problem found
- Hot Mac (every engine slower than the forward-pass benches: llama.cpp TPOT ~74 vs 48.5), Safari with the dashboard
  open. Recorded medians (TTFT / TPOT ms, ± spread): lokinfer chat-short 467 / 60.6 ± 19.3, answer-long 1033 /
  61.3 ± 16.1, balanced 3381 / 65.6 ± 13.9, prompt-long 5950 / 56.4 ± 13.5, prompt-xl 21545 / 64.9, multiturn-warm
  175 / 64.3; MLX 627 / 61.7 ± 1.2, 1474 / 65.0, 3663 / 63.9, 6138 / 53.4, 22982 / 63.3, 279 / 61.0; llama.cpp
  492 / 74.4, 1181 / 77.0, 3574 / 75.9, 6350 / 70.5, 26334 / 76.5, 198 / 74.0.
- TTFT: lokinfer first everywhere. TPOT: ahead of llama.cpp everywhere, behind MLX on balanced / prompt-long /
  prompt-xl / multiturn-warm (+2.6..+5.6 %), and lokinfer's spread is 10x MLX's (round 1 ~51-63 ms, round 2 ~63-70).
- Reading: the decode GPU clock (C20 measured lokinfer at 840-980 MHz vs MLX 1396); a hot Mac amplifies it. Next:
  L8.8 (clock measurement under prof-lokinfer power running; then pipeline depth 2 / encode QoS / keepalive).

## 2026-11-30 · decode clocks under prof-lokinfer power (8B, 128-token prompt, 512 tokens) · finding
- lokinfer: TPOT 68.9-71.6 ms; GPU 481 MHz at 94 % active, GPU 7.70 W, CPU 2.24 W (P-cores 2616 MHz).
- MLX (mlx_lm benchmark -p 128 -g 512): 14.9 tok/s (~67 ms); GPU 505 MHz at 95 %, GPU 5.05 W, CPU 1.22 W (2034 MHz).
- Both engines at ~500 MHz (M2 Max max ~1398): the Mac is throttled tonight (five "Dark Wake Thermal Emergency"
  sleeps 20:00-21:45; lowpowermode 0, AC). The forward-pass bench's 40.3 ms decode was at full clocks: tonight's Mac
  E2E numbers are throttled for every engine.
- Pair 2 (hotter): lokinfer TPOT 73.4-78.9 ms at 471 MHz, GPU 7.16 W, CPU 1.35 W. MLX pair 2: 14.31 tok/s (~69.9 ms) at
  494 MHz, GPU 4.71 W, CPU 1.29 W. At equal clocks MLX reads the same 16 GB per token with ~35-50 % less GPU power and
  is 5-8 % faster: lokinfer's decode costs more energy per token (extra ALU or traffic in the GEMVs / head / norms),
  which a thermal cap turns into clock. Next: per-kernel GPU counters of one decode step (prof-lokinfer counters)
  vs MLX's kernels, energy per token as the metric. Lid open, built-in display on, AC:
  the heat is hours of continuous GPU load on the MacBook Pro, not a closed lid.
- TTFT of the first trial 228-255 ms, the next ones (each right after a 512-token decode) 646-776 ms: after a long
  memory-bound decode the GPU stays clocked down into the next prefill (compute-bound, so it pays the low clock 3x).
- Under a thermal / power cap the watts per token decide the clock: lokinfer spends +52 % GPU W and +84 % CPU W at
  the same clock. Levers: CPU spin-wait off on the Mac (gpu.wait_spin_ms=0), then GPU energy per token (GEMV kernel
  ALU / extra passes), measured under power, not only by time.

## 2026-11-30 · CPU spin-wait off on the Mac decode (gpu.wait_spin_ms=0) under prof-lokinfer power · rejected
- 2 alternating pairs, 8B, 512-token decode x 3 trials, throttled Mac (~450-465 MHz): TPOT medians base 67.2 / 63.0 vs
  spin0 64.0 / 66.5 ms (no consistent sign); CPU W 1.76 / 1.14 vs 1.20 / 1.22; GPU W 7.70 / 7.94 vs 8.09 / 7.55.
- The spin is not the extra energy: lokinfer's GPU W (7.5-8.1) vs MLX's (4.7-5.1) at the same clock is. Decode-energy
  research (agent) running; default kept.

## 2026-11-30 · decode energy per token: research (agent) · plan
- Report: docs/impl-notes/llama3-mac-decode-energy-research.md. GPU J / token ~0.54 (lokinfer) vs 0.33-0.34 (MLX),
  +60 %; lokinfer also gets ~4.8 % less clock, which alone covers the 5-8 % TPOT gap.
- Ranked causes: (1) the K-split GEMV (ks8x1: 32 B of one row per lane, then simd_sum + threadgroup write + barrier +
  8-way sum per row; ~16 M simd_sums / token vs MLX's 4 rows per simdgroup with x in registers); (2) x re-read from L2
  once per output row (~15 GB / token); (3) RMSNorm recomputed in every qkv / gate|up threadgroup (~5 GFLOP / token);
  (4) the certified LM head's D = 4096 slow path (6-bit unpack); (5) CPU activity (spin, re-encoding, heartbeat).
- E1 queued (no code): GPU W x TPOT for f16.gemv_nk ks8x1 (default) / 8x4 + rms fused / 8x4 + separate rms / ks4x4.
  Metric: J per token at equal clock, then throttled TPOT.

## 2026-11-30 · steel GEMM swizzle redone (settings applied, effective knobs logged) · rejected on the throttled Mac, opt-in
- 3 alternating pairs, 8B quick (chat-short / balanced / prompt-long), Mac throttled (~450-500 MHz): prompt-long TTFT
  on 5570 / 5379 / 5446 vs off 5740 / 5272 / 5566 ms (mixed); balanced on 3638 / 3173 / 3246 vs off 3196 / 3144 / 3179
  (on slightly worse). No gain at this clock; the DRAM-re-read argument is strongest at full clock (power-capped
  prefill), so a cool-Mac retest is the only open question. f16.steel_swizzle_mb stays opt-in.

## 2026-11-30 · E1: decode GEMV shape vs GPU energy (prof-lokinfer power, 8B, 512 tokens x 3) · promising, cool-Mac check running
- Forward pass then reverse pass (throttled Mac, 449-463 MHz in every arm): base ks8x1 8.07 / 7.63 W, TPOT 63.3-65.0 /
  64.2-70.1 ms; 8x4 + rms fused (f16.gemv_nk=8x4, rms_gemv_fused=1, gemv_nk_rms=8x4) 5.67 / 5.51 W, 56.6-61.2 /
  58.4-60.5 ms; 8x4 + separate rms 5.37 / 5.57 W, 60.2-63.5 / 58.5-61.6 ms. (ks4x4 with the rms-fused path does not
  exist: load error, arm dropped.)
- -30 % GPU W and ~-9 % TPOT at equal clock: the research's hypothesis 1 (K-split GEMV fixed cost per row) confirmed;
  at this clock it would put lokinfer ahead of MLX's ~67-70 ms.
- 8B E2E tests 6 passed with the 8x4 fused shape (env overrides; proven applied: an invalid shape via the same env
  fails the load). ks8x1 was picked for full-clock time: a cool-Mac A/B (10 min idle, short alternating runs) decides
  the default.
- Warm-Mac short pairs (128 tokens x 2, 3 pairs; the intended 10 min idle did not happen: `caffeinate -t N true`
  returns at once): base TPOT 53.6-59.6 ms at 494-610 MHz, 9.0-10.9 W; 8x4 fused 46.0-52.3 ms at 622-736 MHz,
  7.1-8.3 W. Lower energy per token lets the GPU hold a higher clock: -15 % TPOT. True cool-Mac rerun (sleep 600)
  running.
- Cool-Mac pairs (10 min idle, 60 s gaps, 128 tokens x 2, 3 pairs): base ks8x1 TPOT 38.8-43.7 ms at 1076-1137 MHz,
  19.4-19.9 W; 8x4 fused 42.1-44.6 ms at 1327-1398 MHz, 14.7-15.7 W. At full clock ks8x1 is ~5-8 % faster; 8x4 still
  -23 % GPU W. A real trade-off: cool ks8x1 wins, sustained / hot 8x4 wins (-9..-15 %) and beats MLX in both regimes.
  Next: a shape sweep (ks8x1 / ks8x2 / ks4x2 / 8x2 / 8x4 / 16x4) cool then hot, looking for one shape that wins both.

## 2026-11-30 · decode GEMV shape sweep, cool then hot (prof-lokinfer power, 8B) · ks8x2 candidate, confirm hot
- Cool (5 min idle, 60 s gaps, 128 tokens x 2): ks8x1 38.9 / 41.7 ms 19.8 W 1126 MHz; ks8x2 39.2 / 39.2 ms 18.7 W
  1282 MHz; ks4x2 40.2 / 39.9 ms 18.5 W; 8x2 42.2 / 41.7 ms 16.7 W 1390 MHz; 8x4 42.8 / 42.2 ms 15.6 W 1398 MHz; 16x4
  44.2 / 43.7 ms 15.1 W.
- Hot (back to back, 512 x 2; order-confounded, the Mac heated during the pass): ks8x1 42.4 / 45.3 (first, 773 MHz),
  ks8x2 43.3 / 44.9 (631 MHz), ks4x2 47.8 / 57.0, 8x2 56.2 / 54.3, 8x4 53.0 / 55.5, 16x4 55.7 / 60.1; re-run at the end
  (fully hot): 8x4 63.5 / 61.4 at 457 MHz 5.48 W, ks8x1 71.1 / 76.7 at 468 MHz 7.38 W.
- Reading: ks8x2 ties the best cool time with -6 % W and looked good early in the hot pass; it needs a fully-hot
  interleaved check against 8x4 / 16x4 / ks8x1 before becoming the Mac default. Queued after the megakernel probe
  (keeps the build lock free for it).
- 2026-11-30 interleaved "hot" check (mostly ran after the Mac woke from a 12 h battery sleep 02:26-14:40, so it is a
  warm-to-cool pass, clocks 1030-1370 MHz): ks8x1 50.0 / 53.5 then 44.7 / 48.0 ms; ks8x2 59.3 / 56.8 (interrupted by
  the sleep) then 41.3 / 41.6; 8x4 45.5 / 43.9 and 44.0 / 44.1; 16x4 45.3 / 45.3 and 45.5 / 45.5.
- Decision: Mac Llama 3 f16 f16.gemv_nk = ks8x2 (models/llama3/runtime_options.json): ties ks8x1 cool at -6 % W, beats
  it warm by 7-15 %; 8x4 / 16x4 only win when heavily throttled and lose cool. Re-export + tests running; recorded
  8B session to be redone with it.
- Note: the Mac ran on battery from ~02:26 (USB-C unplugged) and slept 12 h: caffeinate -dimsu does not hold system
  sleep on battery (-s is AC-only).

## 2026-11-30 · re-recorded 8B session with the ks8x2 GEMV (lokinfer / llama.cpp / MLX, 2 x 2) · TPOT fixed, TTFT now the problem
- TTFT / TPOT ms (lokinfer vs MLX): chat-short 359 / 43.6 vs 422 / 44.7; answer-long 817 / 47.4 vs 745 / 45.0
  (llama.cpp TTFT 639); balanced 2599 / 48.4 vs 2058 / 45.5; prompt-long 4564 / 41.7 vs 4266 / 45.9; prompt-xl 17959 /
  46.2 vs 17500 / 49.0; multiturn-warm 151 / 44.6 vs 244 / 45.2. TPOT now ahead of MLX on 4 / 6 (was 2 / 6).
- lokinfer's TTFT spread is huge (± 391-1506 ms on the long prompts; MLX ± 0-30): round 1 (cool, lokinfer first) led
  or tied MLX on every TTFT; round 2 (lokinfer last, hot) lost badly. Prefill energy per FLOP / heat sensitivity is now
  the gap (research docs/impl-notes/llama3-mac-long-prefill-research.md). Next: prefill power trace vs MLX + tile
  threshold / big-tile A/Bs (running), then the ranked levers.

## 2026-11-30 · prefill power trace + tile threshold A/B (cool Mac, 5 min idle, 30 s gaps, 3 trials) · interim
- balanced (1024 tokens), 1394-1398 MHz everywhere: base (64x64 tiles from 1536 rows) 1561-1590 ms at 45.2 W (~70 J);
  steel_big_min_rows=1024 1602-1621 ms (+2.6 %) at 40.5 W (~65 J, -8 %); =512 the same; MLX 616 tok/s = ~1662 ms at
  41.5 W (~69 J). Cool, lokinfer is 6 % ahead of MLX at 1k: the E2E session's loss is heat.
- prompt-long (2048): base 3250-3274 ms at 41.6 W, 1396 MHz (~136 J); mr1024 the same; mr512 3276-3482 ms at 40.1 W;
  MLX 3262-3691 ms (628 -> 555 tok/s across trials, clock 1315 MHz) at 38.6 W (~135 J): a tie at 2k, equal energy.
- steel_big=128x64x32_4x2 cannot run the Llama graph (no lk_f16o_gemm_swiglu_128x64x32_4x2): needs the SwiGLU variant.
- Next: hot A/B of base vs mr1024 (lower energy may hold the clock), the one-loop SwiGLU A/B (queued).

## 2026-11-30 · one-loop SwiGLU GEMM (f16.swiglu_one_loop, K1) · small, kept opt-in
- Kernel lk_f16o_gemm_swiglu1_* (A staged once per K step for gate + up); 2052 GEMM tests + 23 Llama E2E tests green
  with it forced on.
- Power A/B (pairs at equal clock ~1394 MHz): balanced 1531-1552 vs base 1561-1583 ms (-2 %) at ~45 W both;
  prompt-long 3287-3371 vs 3250-3427 ms (neutral / +1 %). Energy unchanged: the second A pass came from cache, as
  the old comment said. Opt-in, default off.
- Side observation: the first base arm, right after the tests (warm Mac), ran at 1178 MHz / 33.8 W: 1668-2006 ms
  (+25 %). Next: hot back-to-back lokinfer vs MLX prefill (does MLX degrade less when hot?).

## 2026-11-30 · hot prefill, lokinfer vs MLX back to back (decode heat-up, no gaps, 3 cycles) · tie
- Medians (ms) balanced / prompt-long: cycle 1 lokinfer 1962 / 3815 vs MLX 1811 / 3694; cycle 2 1704 / 3713 vs
  1696 / 3805; cycle 3 1574 / 3627 vs 1679 / 3890. Clocks 1133-1357 (lokinfer) vs 1177-1344 MHz (MLX), similar W.
- Both degrade the same when hot; cool, lokinfer +6 % at 1k and tied at 2k. The recorded session's TTFT losses
  (balanced 2599 vs 2058) came from the order (lokinfer last in round 2, right after its own long decode blocks)
  and its large spread, not from a worse hot prefill.
- State: Mac 8B TTFT ahead on short prompts, tied on 1-2k prefill; TPOT ahead 4 / 6. To get a real lead on long
  prompts the remaining levers are the research's S2 (128x64 tiles incl. a SwiGLU variant), K4 (long-key attention,
  4 q heads per threadgroup sharing K / V) for 8k, S5 (chunk 4096 / whole prompt).

## 2026-11-30 · 128x64 big prefill tiles (+ their SwiGLU twins, S2) · rejected
- Added lk_f16o_gemm_swiglu_128x64x{32,16}_4x2[_nt] so f16.steel_big = 128x64 runs on the Llama graph; 96 GEMM tests
  (forced from 64 rows) + 8B E2E 6 passed.
- Cool A/B, pairs in both orders, prompt-long (2048 rows; balanced 1024 never reaches the 1536-row big-tile threshold,
  all arms identical there): base 3249-3341 ms at 41.6 W (~136 J); 128x64x32 3371-3400 ms (+3.7 %) at 39.3 W (~133 J,
  -2 %); 128x64x16 3715-3743 ms (+14 %) at 37 W (~137 J). No lead; 64x64 stays.
- Setting levers for 1-2k prefill exhausted (threshold, 128x64 tiles, swizzle, one-loop SwiGLU): lokinfer ties MLX
  there. Remaining: chunk size at 8k (S5), long-key attention (K4), a different GEMM design (K3).

## 2026-11-30 · prefill chunk size at 8k (S5) · rejected, 2048 stays
- prompt-xl, alternating, under power (~1250-1300 MHz, ~35-36 W): chunk 2048 15669 / 16842 ms; 4096 15634 / 16703 and
  15976 / 17114; 8192 (whole prompt) 15911 / 17069 and 16060 / 17238 (+1-2 %). No gain from fewer, larger chunks.
- lokinfer prompt-xl 15.6-17.2 s here vs MLX 16.8-17.5 s in the session: about equal. Next: attention settings at 8k
  (flash2 everywhere, gqa pair, 8 simdgroups).

## 2026-11-30 · attention settings at 8k (S4) · rejected
- prompt-xl under power, alternating: base 15727 / 16697 ms; f16.attn_flash2 = bk16_q0_f0 everywhere 15679 / 16703
  (= base: base already uses flash2 above 2048 keys); f16.attn_gqa_pair = 1 16413 / 17459 (+4.5 %);
  f16.attn_prefill_nsg = 8 cannot run with the flash2 kernel (max 128 threads per threadgroup, register use).
- All setting levers for 1-8k prefill are exhausted; next is measured kernel work (attention share at 8k first).

## 2026-11-30 · prefill attention share at 8k (microbench, attention op alone, chunk shapes) · measured
- T = 2048 at pos 0 / 2048 / 4096 / 6144 (32 q / 8 kv heads, hd 128): 7.59 / 17.59 / 27.94 / 41.25 ms per layer
  (4.53 / 5.86 / 6.15 / 5.83 TF/s): 3.02 s of attention per prompt-xl prefill = ~19 % of ~16 s. GEMMs run at ~8 TF/s
  (peak 10.74 at 1398 MHz); attention at GEMM efficiency saves ~0.8 s (-5 %), at MFA's ~85 % ALU ~1.0 s (-6 %).
- Verdict on the Mac 8B: 1-2k prefill is at the GEMM roof (~86 % of peak, power-limited, tied with MLX); the one
  measurable lever left is long-key attention (K4: all 4 q heads of a kv head per threadgroup sharing K / V, MFA-style),
  worth ~5-6 % on prompts >= 4k only.

## 2026-11-30 · L reopened: kernel race (scorecard 1) + why the recorded TTFT degrades · findings
- L reopened (user): the recorded Mac card was TTFT 2 / 6, TPOT 4 / 6. Goal = "explode" = clear wins at kernel,
  forward-pass and E2E level on every shape / scenario (docs/how-to-port-transformer-model-details.md "Principles").
- Kernel race, sustained 8 s per op under the power cap, prof-lokinfer power: lokinfer ahead on all 8 prefill GEMMs:
  M=2048 gate|up 69.4 vs 73.9 ms, qkv 12.57 vs 13.31, down 32.0 vs 33.4, o 8.61 vs 9.19; M=1024 gate|up 30.5 vs 32.0,
  qkv 6.72 vs 6.96, down 15.9 vs 17.8, o 4.43 vs 4.83 (+3..+11 %). Not "explode" yet: 80-89 % of the sustained peak.
- In-session TTFT collapse (L8.11): not weight eviction (page-ins 0-195 MB per prefill). The 1k prefill takes 1567-1591
  ms fresh or after 5 s idle, 1978-2000 ms right after a 512-token decode, 1820-1860 after a 128-token warm prefill:
  the SoC's short-term power budget is drained by the decode, the next prefill runs on less power. MLX: 2045-2447 ms
  after a decode (ran second). So decode energy per token decides the next turn's TTFT: decode GEMV energy and prefill
  energy per FLOP are the levers at every level.

## 2026-11-30 · the recorded TTFT losses are half harness position bias · finding + harness fix
- Raw log of the recorded session (perf/e2e-raw/2026-11-30T14-45-32_*): order r0 = lokinfer, llama.cpp, MLX; r1 =
  llama.cpp, MLX, lokinfer (2 rounds x 3 engines: never balanced). lokinfer r0 (cool, first): answer-long 620 (llama.cpp
  628-652, MLX 731-782), balanced 2119-2162 (MLX 2022-2094), prompt-long 3727-3895 (MLX 3875-4803), xl 16820 (MLX
  16764-18271). lokinfer r1 (last, after ~50 min of the others): answer-long 976-1048, balanced 2887-3229, prompt-long
  5185-5449, xl 19015-19181. MLX's late slot degraded too (prompt-long 3880 -> 4650), llama.cpp's barely.
- Fix, same for every engine: Mac die-temperature cool-down before every engine block (scripts/mac_wait_cool.py,
  IOKit HID die sensors via scripts/mac_soc_temp.py; powermetrics' thermal pressure stays "Nominal" while hot) and
  --record refuses rounds that are not a multiple of the engine count.
- Not a free pass: even matched (r0), lokinfer's balanced TTFT trails MLX by ~4 % and xl is a tie; and lokinfer loses
  more speed when hot than llama.cpp does -> energy per FLOP of the prefill is the next lever.

## 2026-11-30 · L8.11 root cause: the decode winds down the GPU power controller · finding
- Not temperature: 1k prefill right after a 512-token decode 1942-1998 ms at 62-71 C die; after 5 s idle 1579-1586 ms
  at 64-67 C (same heat, full speed). Die temps: scripts/mac_soc_temp.py.
- Metal System Trace (gpu-performance-state-intervals): fresh prefill Maximum 92 %; decode Minimum 53 / Maximum 32 /
  Medium 15 %; prefill right after the decode Minimum 60 / Medium 40 %, NEVER Maximum, while the GPU is 99.4 % busy with
  no gap > 0.1 ms ("induced ... due to active device conditions"); after 5 s idle Maximum 90 % again. The M2 Max GPU
  firmware runs a PI power controller over averaged power (Asahi t6021.dtsi: 34 ms + 300 ms filters, boost states):
  the decode's power winds it down and the next prefill inherits the low state.
- MLX, same protocol: idle 1953, back-to-back 1682, after decode 2013-2026, after 5 s idle 2014 ms: lokinfer is 7-19 %
  ahead from a clean state but only 2-3 % ahead right after a decode, which is what every E2E rep measures.
- Decode energy (512 tokens, prof-lokinfer power, EOS disabled in both): lokinfer 43.8 ms/token at 14.0 GPU W (879-975
  MHz) = 0.61 J/token; MLX 46.4-46.9 ms/token at 10.8-11.1 W (1024-1187 MHz) = 0.51 J/token. lokinfer burns ~20 % more
  GPU energy per token at a LOWER clock -> more on-chip work per token. Suspect: ks8x2 re-reads x every 2 rows (4 with
  SwiGLU); MLX gemv (bm 8, sm 1, sn 32, tm 4, tn 4) reuses each x load over 4 rows with 8 B loads, no K split
  (mlx/backend/metal/matmul.cpp gemv dispatch; kernels/gemv.h). Next: ks8x4 / ks4x4 / ks4x8 A/B on J/token + ms/token.
- Pitfall: an MLX decode loop without `tok.eos_token_ids = set()` stopped early and "measured" 33 ms/token
  (485 GB/s > the 400 GB/s peak): sanity-check any decode number against weight bytes / bandwidth.

## 2026-11-30 · decode GEMV kernel scorecard + the governor's idle reset · measurements
- Decode GEMV race (M = 1, 8 distinct weight copies per call so nothing stays in the SLC, 8 s sustained, prof-lokinfer
  power, both at ~1390 MHz): qkv+rms lk 1.398 vs MLX 1.302 ms (LOSE 7 %), o 0.889 vs 0.942 (win 6 %), gate|up+SwiGLU
  5.549 vs 5.418 (LOSE 2 %), down 2.815 vs 2.863 (win 2 %), lm_head 6.025 vs 5.958 (LOSE 1 %). lokinfer draws 9-29 %
  more GPU W on every shape at the same clock.
- Why (hypothesis, partly confirmed): ks8x2 at K = 4096 gives every lane exactly ONE K iteration (8 simdgroups x 512),
  ~786 k threads for qkv each paying setup + simd_sum + threadgroup write + barrier for 16 halves x 2 rows; MLX's gemv
  (bm 8, sm 1, sn 32, tm 4, tn 4) launches ~16x fewer threads that loop over K, no threadgroup reduction. Arms (mJ per
  8 GEMVs, qkv / o / down): ks8x2 21.6 / 14.9 / 48.2, ks2x4 18.3 / 12.7 / 44.2, ks4x8 18.2 / 12.3 / 42.0, MLX 16.6 /
  11.4 / 38.6 -> fewer, longer threads close half the energy gap at +1-4 % time. New instantiations: ks8x4, ks4x8 (+ rmsi
  8x4 / 4x4 / 4x8); tests added (192 pass).
- In the model (512-token decode, then 1k prefill, x3, two rounds): ks4x8 TPOT 42.4-44.7 vs ks8x2 42.6-46.4 ms (-1-2 %
  sustained), post-decode TTFT unchanged (2024-2108 vs 1988-2070): a 5 % decode-energy cut does not release the state.
- Governor sweep (1k prefill after a decode of N tokens + G s idle): N=16 / 64, G=0: 1589-1610 ms (full speed);
  N=512: G=0 1896-1957, 0.05 s 1906-1938, 0.2 s 1818-1838, 0.5 s 1652-1658, 1-2 s 1597-1617. Decode draws ~14 W vs the
  prefill's ~36 W, so this is a utilization governor parked low by a long memory-bound phase (resets after ~0.5-1 s of
  idle), not a power cap. Injected idle cannot pay (it counts in TTFT); MLX is in the same state (2013-2026 ms after its
  decode). The battle is the prefill's speed in that state: lokinfer ~2-3 % ahead of MLX there today.
- Next: fair re-record (cool-down per engine block, 3 balanced rounds x 1 repeat, ~33 min) for the true scorecard, then
  attack the closest cells; GEMV qkv / gate|up / lm_head kernel losses (MLX-like looped GEMV, no K split at K = 4096).

## 2026-11-30 · fair re-record (session 2026-11-30T18-57-17, 2412 s) + GEMV x loads vectorized · result
- Protocol: Mac die-temp cool-down before every engine block (25-102 s, to ~51-52 C), 3 balanced rounds x 1 repeat.
  Round spreads collapsed (lokinfer chat-short +-3 ms, balanced +-23 ms; before +-0.4-1.5 s).
- Recorded card (lokinfer vs best ref): TTFT chat-short x1.090, answer-long x0.989 (llama.cpp 630 vs 637: LOSE),
  balanced x1.041, prompt-long x1.047, prompt-xl x0.991 (MLX 17327 vs 17478: LOSE), multiturn-warm x1.056 -> 4 / 6;
  TPOT 6 / 6 (x1.026-1.055). NOT done: two TTFT losses and every margin is thin.
- GEMV x loads vectorized (lko_x4v: one half4 load instead of 4 scalar loads; bit-identical, 1440 tests): GPU energy
  per 8 cold GEMVs qkv 21.6 -> 18.8 mJ, o 14.9 -> 12.5, down 48.2 -> 43.1 (-11..-16 %), time +-2 % (MLX 16.6 / 11.4 /
  38.6). Not in the recorded session (built after it).
- Forward pass (bench_llama3.py, the dashboard protocol): prefill 128 = 202-206 ms now (recorded row of 11-29: 309;
  llama.cpp 222 -> WIN x1.10); prefill 512 = 903-951 ms by steel_small tile (base 937-951, 64x64x32 903-943, 64x32x32
  909, 64x64x16 950-995, 32x64x16 1030-1060) vs MLX 857 recorded -> still LOSE ~5-10 %.

## 2026-11-30 · forward-pass re-record (all engines, cool-down before each) + half-dot GEMV (negative) · result
- Re-recorded perf/results.json (bench_llama3_baselines.py llama.cpp / MLX, bench_llama3.py; scripts/mac_wait_cool.py
  before each engine): llama.cpp prefill 16 / 128 / 512 / 2048 = 54.5 / 223.3 / 979.5 / 4338.9, decode C=128 / 1024 /
  4096 / 16384 = 50.8 / 57.6 / 61.9 / 71.3; MLX 104.6 / 299.5 / 1012.2 / 4092.1, decode 47.2 / 46.7 / 47.9 / 55.1;
  lokinfer 45.3 / 239.3 / 959.6 / 3844.0, decode 47.4 / 48.5 / 50.8 / 59.4 -> prefill 16 / 512 / 2048 WIN (x1.20 /
  1.02 / 1.06), prefill 128 LOSE (x0.93), decode LOSE 4 / 4 (x0.93-0.996).
- Case order matters (every engine runs prefill 16, 128, 512, 2048, then decode): lokinfer decode isolated + cool =
  40.8 / 41.6 ms (C=128 / 1024), after the prefill cases 47.4 / 48.5; prefill 128 first = 202 ms, right after
  prefill 16's 2 s of memory-bound calls 239-247. lokinfer loses more than MLX in a hot / parked-governor state ->
  hypothesis: more instructions (or energy) per weight byte, ALU-limited at a low clock.
- Half-precision dot products in the K-split GEMV (dot(half4, half4), float accumulation per 16): o 0.860 ms 14.5 W vs
  float 0.864 ms 14.5 W, down 2.740-2.743 vs 2.736 ms -> no effect: the half->float conversions are not the cost.
  Reverted (no dead code kept).
- ks4x8 vs ks8x2 on the full forward-pass sequence (cool-down before each arm, 2 rounds, x loads vectorized in both):
  decode C=128 / 1024 / 4096 / 16384 ks4x8 43.8 / 44.8 / 47.3 / 56.6 and 46.1 / 46.0 / 49.8 / 57.7; ks8x2 46.8 / 47.3 /
  49.0 / 59.0 and 46.5 / 45.7 / 47.9 / 58.6 -> a tie within the +-3 % round noise: no default change. Shape tuning will
  not give a clear decode win in the hot state; GPU counters (lk vs MLX, same GEMV) next.

## 2026-11-30 · why lokinfer's GEMV burns more: GPU counters + native code; the v8 K step · finding + kernel
- GPU counters (Metal GPU Counters, o GEMV, 8 cold copies, same bandwidth: Buffer Read Limiter 87 vs 84 %): lokinfer
  ks8x2 vs MLX gemv: Buffer Load Utilization 17.9 vs 7.3 %, Compute Occupancy 40 vs 57 %, ALU Utilization 10.2 vs 8.6
  %, F16 Utilization 12.2 vs 8.7 %.
- Native code (applegpu disassembly via lokinfer.prof.metal.native_regs): ks8x2 35 GPRs, 131 instructions, loads are
  16-byte (i32 xyzw, wider than MLX's 8-byte i16 xyzw) BUT at K = 4096 each thread runs ONE K step (8 simdgroups x 32
  lanes x 16 halves): ~4 instructions per MAC (setup, address math, simd_sum, threadgroup reduction) vs MLX's loop of 32
  steps per thread at ~1 per MAC with 24 GPRs. ks4x8 95 GPRs, rmsi 2x4 SwiGLU 106 GPRs: the 16-half step keeps 16
  floats of x + 8 registers per row live.
- Fix: template V = halves per lane per K step; V = 8 (`_v8` kernels, setting suffix `v8`): ks8x2v8 22 GPRs, rmsi 8x2 28,
  rmsi 8x2 SwiGLU 39 (vs 35 / 46 / 66). 192 tests pass. GEMV race (mJ per 8 cold GEMVs, qkv / o / gate|up / down):
  ks8x2 20.4 / 14.1 / 87.4 / 47.5; ks4x4v8 17.5 / 12.0 / 78.4 / 40.9 (-13..-15 %, +1-3 % time); MLX 16.6 / 11.4 / 75.5
  / 38.6. Hot forward-pass sequence A/B (ks8x2 vs ks4x4v8) running.

## 2026-11-30 · prefill attention: MLX's steel_attention ported, ~15 % per prompt-xl layer · win
- Attention race (bench scratch attn_race.py: GPU-resident, 8B heads 32 / 8 / 128, causal, sustained; interleaved with
  MLX): the model's flash2 rule 6.07 / 17.1 / 29.9 / 44.2 ms (T = 2048 at pos 0 / 2048 / 4096 / 6144) and 1.57 (T =
  1024) vs MLX 5.03 / 14.2-15.6 / 23.5-26.5 / 33.3-37.5 / 1.48: MLX 7-30 % ahead (the I4.58 "closed by bound" verdict
  was wrong). Not the layout: with one KV head (contiguous rows) MLX still led by ~8 % at long keys.
- Port: kernels/gpu/f16_attn_steel.metal = MLX v0.32.4 steel_attention's body (WN 1, causal, no mask / sinks / lse)
  on the vendored, unmodified steel/attn headers (third_party/mlx_steel, same tag as steel/gemm); own file since
  attn/mma.h and gemm/mma.h define the same names. MLX's function constants -> runtime values + compile-time aligned
  `_a` kernels. Setting f16.attn_steel (off | bk16_h0 | bk16_h1 | bk32_h1 | rule on keys).
- Arms: runtime align 5.29 / 15.6 / 26.0-26.2 / 36.9-40.2; compile-time aligned (_a) 4.84 / 14.3 / 25.3-26.4 /
  37.7-38.1 / 1.29 -> beats MLX at pos 0 (-4 %) and T = 1024 (-13 %), ties 2048 / 4096, +3-4 % at 6144. 64-row query
  blocks (8 simdgroups): no gain (removed). Heavy-first order: helps T = 1024, hurts pos 6144.
- Prompt-xl attention per layer: 97.3 -> ~82 ms (MLX 81.3): ~0.5 s off the 8k TTFT. Mac Llama default bk16_h0;
  60 kernel tests, slow 8B golden 10 / 10, 1B model tests pass. Fair E2E re-record running.

## 2026-11-30 late · aborted session 2 + bisect: the Mac was slower, not the code · finding
- Session 2 (new defaults ks4x4v8 + steel attention) round 1 looked like a regression (lokinfer prompt-long TTFT 4643
  vs 3812, TPOT 54.3 vs 46.3) -> stopped before recording (the page kept session 18-57-17).
- Bisect: in-process (Session API) new / steel off / ks8x2 arms identical (prompt-long 3437-3449 ms, TPOT 41.9);
  harness quick runs: vectorized vs scalar x loads identical (4112-4146 vs 4118-4122), the session-1 configuration
  (ks8x2 + steel off) the same (4150). MLX in the same conditions 4320 / 2163 / 402 vs lokinfer 4094-4171 / 2023-2059
  / 284-294 (prompt-long / balanced / chat-short): lokinfer still ahead by the session-1 margins.
- Cause: the machine, not the code: ~9-10 % background GPU activity with no bench running (a busy Chrome renderer +
  WindowServer; the user's apps, left alone), chat-short TTFT varying 284-385 ms between identical runs. Fine A/Bs
  are not resolvable tonight; only interleaved / balanced comparisons are.
- Also null tonight (within noise): gpu.early_commit 16 vs 0; steel_small 64x64x32 / 64x32x32 vs 32x32 on
  chat-short -> answer-long.

## 2026-12-01 · the E2E package froze the old defaults · finding + fix
- Session 3 (recorded 2026-11-30 late, page now shows it): TTFT 4 / 6 (lose answer-long x0.996 vs llama.cpp, prompt-xl
  18684 vs MLX 18117), TPOT 6 / 6 (x1.02-1.04) -- but it ran the OLD package: ~/.cache/lokinfer/models/llama-3.1-8b-
  instruct (exported 2026-11-30 14:42) bakes runtime options into its skeletons; ks4x4v8 + f16.attn_steel never ran in
  sessions 2-3 or the in-process bisect. Proof: a one-off dispatch log printed "flash, steel=0" in all 32 layers;
  after `python -m models.llama3.export_text 8b` (52 s) "steel t=2048 pos=0 aligned=1".
- Fresh package, in-process prompt-xl TTFT (cool-down before each arm, 2 runs each, interleaved): steel 16213 / 16524,
  16328 / 16920 vs off 17046 / 17552, 16962 / 17491 -> -0.6..-0.8 s (-4 %). Session 4 recording.

## 2026-12-01 · session 4 recorded (fresh package: ks4x4v8 + steel attention in-model) · result
- TTFT lokinfer vs best: chat-short 268 vs 320 (x1.20), answer-long 636 vs 625 llama.cpp (LOSE x0.98), balanced
  2060 vs 2178 (x1.06), prompt-long 4055 vs 4205 (x1.04), prompt-xl 18011 vs 18252 MLX (x1.013), multiturn-warm 141 vs
  152 (x1.08) -> 5 / 6. TPOT 6 / 6 (x1.04-1.06). Not done: answer-long, thin prompt-xl, and lokinfer's round 1 ran
  slow again (prompt-long 4807, prompt-xl 20023, TPOT +15 %) while MLX stays within +-1 %: lokinfer's spread is a
  weakness of its own (prompt-xl +-2086 ms). Committed 25375a6.

## 2026-12-01 · answer-long (256-token prompt after a 256-token decode): the post-decode penalty · null results
- In-process: fresh 416-439 ms vs right after a 256-token decode 612-672 ms (+~200 ms, +48 %). llama.cpp: pp256 546.9
  tok/s = ~468 ms fresh vs 625 in the session (+~157 ms, +33 %): lokinfer is 9 % ahead fresh, level when parked.
- Decode clocks (prof-lokinfer power): llama.cpp tg 910 MHz 14.8 W 50.4 ms/token; lokinfer ks4x4v8 1124 MHz 13.05 W
  42.35 ms/token -> not "llama.cpp keeps the GPU less parked".
- Null (interleaved, 3 rounds x 4): steel_small 64x32x32 vs 32x32 after-decode 621-672 vs 612-654; 64x64x32 /
  64x64x16 worse fresh; gpu.encode_qos user-interactive vs keep 628-652 vs 619-652.
- Open: why lokinfer's small prefill loses more in the low performance state (instruction mix vs llama.cpp mul_mm at
  low clock?) -> GPU counters of the post-decode prefill, lokinfer vs llama.cpp.

## 2026-12-01 · attention _sl (separate V buffer + lazy rescale): ahead of MLX on every prefill shape · win
- Race (interleaved, 2 rounds, cool-down per arm; ms, T = 1024 pos 0 / T = 2048 at pos 0, 2048, 4096, 6144): MLX 1.47
  / 4.95 / 13.8 / 22.8-24.3 / 33.2-35.2; bk16_h0 1.27 / 4.74 / 13.8 / 23.1-25.6 / 35.0-36.0; _s 1.23 / 4.57 / 13.2-13.3
  / 23.3-25.0 / 34.0-34.6; _l 1.25 / 4.65 / 13.4 / 22.8-23.6 / 34.2-34.8; _sl 1.23 / 4.55 / 13.03 / 21.8-23.2 /
  33.2-33.7. Mac default bk16_h0_sl; package re-exported; slow 8B golden 10 / 10; 105 kernel tests.
- Housekeeping: the earlier Mac x-load A/B left the source on the scalar TEMP line (in commit 25375a6, the session-4
  build and package); restored. A scratch file named bisect.py shadowed the stdlib module and crashed a race run.

## 2026-12-01 · session 5 + the slow first lokinfer block · result + open
- Session 5 (recorded): TTFT 3 / 6 (lose answer-long 646 vs 626, prompt-long 4009 vs 3990, prompt-xl 17496 vs 17297),
  TPOT 6 / 6. Per round, lokinfer's round 0 is slow in sessions 4 AND 5 (prompt-long 4807 / 4555, TPOT 55.5 / 55.8,
  starting ~2 min into the block) while rounds 1-2 beat MLX on every long cell (prompt-long 3828 / 4009 vs 3979-4207,
  prompt-xl 16922 / 17496 vs 17191-17870). Fix that and the card flips.
- Paging check (vm_stat every 5 s, quick harness run, purge unavailable without sudo): one ~10 GB page-in at model load,
  then 0-106 MB per 5 s, 0 page-outs, and a good run (prompt-long 3893): no eviction in the normal case; the slow
  round itself not yet caught -> run the sampler from the session start next time.

## 2026-12-01 · kernels first (user): decode GEMV structure arms all equal · null
- Current scorecard (8 cold copies, ~1395 MHz both): qkv 1.383 vs MLX 1.348 (lose 2.6 %), o 0.877 vs 0.965 (win), gate|up
  5.407 vs 5.240 (lose 3.2 %), down 2.676 vs 2.817 (win), lm_head 6.002 vs 5.923 (lose 1.3 %).
- Not the folded rmsnorm: qkv / gate|up with rms_gemv_fused 2 / 1 / 0 and ks 4x4v8 / 8x4v8 / 2x4v8 within 1 %.
- Not the rows-per-threadgroup layout: new nk SGxR v8 kernels (MLX's 32-row threadgroups, no K split, 8 halves per
  lane) qkv 1.358-1.377, gate|up 5.52-5.56 vs ks4x4v8 1.366 / 5.544. Cross-run drift ~3 % = the gap: interleaved races
  next. MTLCompilerService peaked at 7 % CPU on the first process after a rebuild (cold-compile hypothesis weak).

## 2026-12-01 · kernel scorecard redone with dependent chains · result + methodology lesson
- The independent-GEMV microbench (8 GEMVs per call, no dependencies) was biased: MLX encodes into CONCURRENT encoders
  (device.cpp computeCommandEncoder(DispatchTypeConcurrent), barriers only on data dependencies) so its 8 GEMVs
  overlapped; lokinfer's serial encoder ran them back to back. Every lokinfer GEMV structure (ks4x4v8, nk 8x4 / 8x8 at
  V 8 and V 4 = MLX's exact layout + load width) measured the same ~1.40 ms vs MLX 1.31 there.
- Dependent chains (as in a real decode; chain_race.py, 4 steps, cold weights, Llama runtime options, interleaved):
  MLP chain (rms + gate|up + SwiGLU, down + residual) 4.166-4.177 vs MLX 4.167-4.177 ms = TIE at ~338 GB/s (both at the
  practical bandwidth ceiling: 1.41 GB per call); attn-side chain (rms + qkv, 6144 -> 4096 + residual) 1.325-1.326 vs
  1.404-1.407 = WIN 6 %.
- Decode attention (T = 1; MLX wall per eval includes ~0.2 ms CPU overhead): keys 256 / 1024 / 2048 / 4096 / 8191 /
  16383 = lokinfer 0.056 / 0.10 / 0.13 / 0.19 / 0.23 / 0.24 ms vs MLX 0.21 / 0.30-0.32 / 0.34-0.35 / 0.41-0.44 / 0.57 /
  0.74-0.82 -> large win at every length.
- Mac kernel scorecard now: prefill GEMMs win (8 / 8, 3-11 %), prefill attention win (all shapes, _sl), decode attention
  win (all lengths), decode GEMVs win (attn side) / TIE (MLP, bandwidth-bound). The MLP tie can only move with fewer
  bytes per token (lossless weight packing, e.g. the w12 format: a policy question for the user).
- 2026-12-01 user decision: Llama scorecards stay on plain f16 weights (no w12 lossless packing), same bytes as the references; the decode MLP GEMVs must win on kernel quality alone.
- MLP chain across GEMV structures (dependent, Llama options, 2 rounds): ks4x4v8 4.197 / 4.215, ks8x4v8 4.197 / 4.213, nk 8x4v8 4.205 / 4.203, nk 8x8v8 4.201 / 4.215, nk 8x4v4 4.214 / 4.205, ks8x2 4.233 / 4.204 ms: all within 0.5 % at ~338 GB/s vs a 357 GB/s pure-read ceiling (MLX row sum): the decode MLP GEMVs are bandwidth-bound for every engine; with plain f16 (user decision) that cell stays a tie.

## 2026-12-01 · forward pass re-recorded with the 8 s per-case idle: 8 / 8 · result
- Protocol (benchmarking.md, docs/models/llama3.md): LOKINFER_BENCH_COOL_S=8 for every engine, die-temp cool-down
  between engines. llama.cpp / MLX / lokinfer: prefill 16 53.6 / 103.7 / 45.4 (x1.18); prefill 128 221.7 / 242.5 /
  204.8 (x1.08); prefill 512 1013 / 882.8 / 839.7 (x1.05); prefill 2048 4362 / 3958 / 3773 (x1.05); decode C=128 49.8 /
  45.9 / 42.8 (x1.07); C=1024 55.4 / 46.9 / 42.4 (x1.11); C=4096 62.7 / 48.1 / 44.6 (x1.08); C=16384 68.0 / 53.3 / 48.5
  (x1.10) -> lokinfer #1 8 / 8 on perf/results.json (quoted from the served page). The rows recorded earlier today
  without the idle "lost" prefill 128 and decode 4096 / 16384 by case order.
- MLP decode GEMV tie (gate|up / down, bandwidth ceiling) accepted (user, 2026-12-01, under the proven-ceiling rule):
  ~338 GB/s for every engine vs ~357 GB/s pure read, six kernel structures within 0.5 %; fusion bound: the gate|up ->
  down intermediate is 28 KB (cached), the trace shows 0.04 % idle between GPU execution intervals (in-call median gap
  0.54 us); kernel-boundary drains inside an encoder are at most a few us x 2 per layer of ~1 ms (<= 0.6 %).

## 2026-12-01 · round-0 slowdown: compile + paging ruled out · open
- Session 6 round 0 (lokinfer first block): chat-short 276 / 42.9, answer-long 584 / 43.7, balanced 2125 / 48.0,
  prompt-long 4406 / 52.7, prompt-xl 18818 / 50.5, multiturn-warm 144 / 45.6 (TTFT / TPOT): slow from ~2 min in, back
  by the block's end; later rounds' TPOT ~45-46.5 on balanced / prompt-long.
- MTLCompilerService CPU 0 % throughout (5 s samples): not a cold shader cache. run.py's per-request page-ins 0.8-8.4 MB
  in every round-0 request: not paging. The Photos daemons are paused once at session start (before any block).
- Next: GPU MHz / W time series (powermetrics, timestamped) from the first block of the next session.
- LEAD (session 6, powermetrics thermal sampler): right after lokinfer's round-0 block macOS reported thermal pressure
  "Heavy" (-> Moderate -> Nominal over ~1 min) while run.py's cool-down only watched the die (51-52 C). A hot chassis
  lets the first heavy block escalate into throttling after ~2 min. Staged fix (applied after session 6, all engines):
  mac_wait_cool also waits for NSProcessInfo.thermalState == 0 (no sudo), cap 600 s.
- Refined (session 6 pressure timeline): Heavy pressure is reached in EVERY engine's block (lokinfer 03:53, llama.cpp
  03:56, MLX 04:01; likely prompt-xl), so it is not lokinfer-specific. What is specific to round 0: its cool-down lasted
  20 s (the die read 50.9 C at once after my earlier runs) vs 91-102 s before every later block, so the first block
  starts with a warmer chassis and escalates sooner (balanced / prompt-long). Staged fix: a 90 s idle floor before every
  block + die target + thermal state nominal (scripts/mac_wait_cool.py), equal start state for every engine.

## 2026-12-01 · session 6 recorded: Mac 8B #1 on all 12 cells (first time) · result
- Served page (session 2026-12-01T03-49-16): TTFT 6 / 6 (chat-short 271 vs 301, answer-long 601 vs 624, balanced
  2039 vs 2112, prompt-long 3928 vs 4117, prompt-xl 17183 vs 17763, multiturn-warm 138 vs 147: x1.034-1.108), TPOT
  6 / 6 (x1.039-1.063). Not "explode" yet: margins 3-11 %, lokinfer's round 0 still slow (spreads prompt-long +-556,
  prompt-xl +-1643). Next session on the equalized cool-down (90 s floor + die + thermal state nominal).
- CONFIRMED (session 7, equalized cool-down: 92 s, die 48.1 C, thermal state 0): lokinfer's FIRST block is normal --
  chat-short 261 / 43.9, answer-long 628 / 44.2, balanced 2037 / 45.9, prompt-long 3901 / 47.0, prompt-xl 17253 / 51.4,
  multiturn-warm 146 / 46.8 (session 6 round 0: balanced 2125 / 48.0, prompt-long 4406 / 52.7). The slow round 0 was
  the short (20 s) idle before the session's first block, not lokinfer.

## 2026-12-01 · session 7 recorded (equalized cool-down; MLX gained too) · result
- Served page now session 7: TTFT chat-short 261 vs 306 (x1.17), answer-long 578 vs 640 (x1.11), balanced 2036 vs
  MLX 2014 (LOSE x0.99), prompt-long 3901 vs 3916 (x1.004), prompt-xl 17253 vs 17632 (x1.02), multiturn-warm 140 vs 152
  (x1.08) -> 5 / 6; TPOT 6 / 6 but balanced x1.003 (tie). With every block on an equal thermal start, the long-prompt
  TTFT cells are TIES with MLX: the E2E prefill (each starting in the parked post-decode clock state) is where the Mac
  still needs work; the forward pass (cool, 8 s idle) leads by 5 %, the E2E prefill does not.

## 2026-12-01 · post-decode prefill: OS activity hint + command-buffer queue depth · experiments
- Research (impl-notes/llama3-mac-long-prefill-research.md, "GPU performance-state governor"): firmware utilization PI
  loop with a ~1.6 s slow filter; no public API; others got clocks up with a saturated queue.
- NSProcessInfo beginActivity(UserInitiated | LatencyCritical) held all run: NO effect (post-decode 1k TTFT none
  1929-2961 vs latency 2049-3058 ms; back-to-back arms drifted with heat -> A/Bs now cool down before every arm).
- Next arm set: gpu.work_budget_gflop 100 / 30 (several command buffers queued instead of one big tail buffer),
  gpu.inflight 4.
- Command-buffer queue depth (cool-down before every arm, 512-token decode then 1k prefill, x3): base post-decode
  1919-1947 ms (fresh 1573); gpu.work_budget_gflop 100: 1968-2006; 30: 1949-2120; 100 + gpu.inflight 4: 1997-2076.
  NO gain (slightly worse: more commits = more gaps). The "saturated queue" lever does not apply: the prefill already
  keeps the GPU 99.4 % busy; the clock is set by the firmware's slow utilization filter, not by queue depth.
- ROOT CAUSE of the post-decode TTFT tie (powermetrics gpu_power 50 ms, 512-token decode then 1k prefill, cool-down
  before each engine): lokinfer fresh 1562 ms @ 1368 MHz 45.9 W; post-decode 1909-2103 ms @ 1032-1131 MHz 27-33 W.
  MLX fresh 1971 ms @ 1212 MHz 35.6 W; post-decode 1961-2095 ms @ 1106-1174 MHz 29-31 W. Cycles per prefill (ms x MHz):
  lokinfer 2.14-2.17 M vs MLX 2.27-2.39 M (lokinfer ~7 % fewer cycles), but lokinfer draws ~10 % more W per MHz, and the
  post-decode state is POWER-limited at ~30 W: energy per prefill lk 57-62 J vs MLX 60-62 J -> equal time. Under a
  power cap, J per prefill decides TTFT. Lever: prefill GEMM / attention energy per FLOP (device + threadgroup traffic,
  register pressure), not cycles. Decode clocks drift down across reps (1018 -> 711 MHz lk, 1102 -> 808 MLX).
- Steel swizzle (f16.steel_swizzle_mb 40, the cool-Mac retest S3 asked for), post-decode 1k prefill + power, cool-down
  per arm, 2 rounds: off 1839 / 1877 / 1896 and 1868 / 1910 / 1958 ms (32-34 W); sw40 2059 / 1941 / 1984 (round 1, a
  glitched power sample) and 1873 / 1913 / 1958 (31-33 W). Same time, same J: the M-fastest order does not cut energy
  here (the weights already stream ~once from the SLC-assisted N-fastest order, or DRAM energy sits outside GPU W).
  Stays opt-in; research lever 1 closed. Next levers: f16 register fragments / f16 partial accumulation (2-3), BK 32.
- Built f16.gemm_frag16 (research lever 2): kernels/gpu/lk_steel_mix.h = copies of MLX v0.32.4 steel BlockMMA +
  GEMMKernel (without run()) changed only where marked "lokinfer:" (half A / B MMATile fragments, mixed half x half +
  float MMA), selected by AT = LkMixAcc in lk_f16o_gemm / lk_f16o_gemm_swiglu (default 64x64 / 32x32 tiles, _mix
  pipelines). Metal has no derived structs, hence the copies; third_party stays unmodified. 160 GEMM / SwiGLU kernel
  tests pass with LOKINFER_F16_GEMM_FRAG16=1. A/B (8 s sustained per op, power, cool-down per arm) running.
- frag16 A/B (8 s sustained, prof-lokinfer power, cool-down per arm): qkv 2048 off 11.054 ms @ 1398 MHz 41.8 W vs on
  11.110 @ 1396 MHz 42.1 W; down 2048 off 29.131 @ 1331 MHz 38.1 W vs on 29.058 @ 1334 MHz 38.1 W -> no change in time
  or power: half vs float A / B register fragments cost the same here (the steel loop is bound elsewhere; the
  conversion on threadgroup load is not a measurable energy cost). gate|up round 1 was contaminated (the base arm ran
  next to an iPhone job: 13 W CPU, 1187 MHz) -> clean gate|up-only pairs running.
- frag16 gate|up clean: off 53.979 ms (8.91 TF/s) = on 53.695 (round 1); round 1's "71.7 ms off" was the contaminated
  arm. Verdict: no change on any prefill GEMM -> f16.gemm_frag16 stays opt-in (kept for future GPUs), lever 2 closed.
  Remaining energy levers: f16 partial accumulation within K chunks (lever 3; plain f16 accumulation already exists
  as f16.gemm_acc16 and is lossy), attention energy (skip fully-masked blocks, exp2 / scale folding).
- ENERGY LEVER FOUND (accumulation width), 8 s sustained, power, cool-down per arm: f16.gemm_acc16 gate|up 2048 53.34
  ms @ 1398 MHz 42.2 W (2.25 J/call) -> 50.53 ms @ 1398 MHz 35.3 W (1.78 J, -21 %); down 27.80 ms @ 1364 MHz 39.5 W
  (1.10 J) -> 25.63 ms @ 1392 MHz 34.5 W (0.885 J, -19 %). Accumulator width, not fragment width, dominates GEMM energy
  here. But it is LOSSY: error vs f64 (down 512 x 14336 -> 4096): f32 accumulation mean 7.0e-5 (= f16 output rounding),
  chunked half accumulation (new f16.gemm_acc_chunk: half over KCH x 32 K, then into float) KCH 2 4.8e-4, 4 6.7e-4,
  16 1.3e-3; full acc16 6.1e-3 (max 0.1). Chunk arms' energy A/B queued; fairness ("lossless knobs" on the E2E page,
  MLX accumulates in f32) is the user's call.
- Post-decode kernel scorecard (new condition, user's question; race_{lk,mlx}.py PRE=20: 20 s of the engine's own
  M = 1 GEMV chain over 16 distinct 117 MB weights, then the op for 2 s, every call counted; cool-down per arm):
  gate|up 2048 lokinfer 64.98 ms (fresh 53.3) vs MLX 54.76 -> lokinfer LOSES 19 % in the state E2E runs in. Caveat:
  each engine's own GEMV warm-up (lokinfer's decode draws more W: 13-17 vs MLX 9-11 W) -> split the GEMM effect from
  the warm-up effect next (swap warm-ups / measure warm-up power).
- Post-decode scorecard, all four (2048 rows): gate|up lk 64.98 vs MLX 54.76 ms (-19 %), qkv 13.67 vs 11.62 (-18 %),
  down 34.11 vs 28.68 (-16 %), o 8.92 vs 8.01 (-11 %); lokinfer fresh -> post-decode +22-24 %. Worse than E2E (tie):
  lokinfer's warm-up was compiled with the default f16.gemv_nk 4x2 (not Llama's ks4x4v8), likely a hungrier decode.
  Re-run with the Llama GEMV warm-up + warm-up power per engine queued.
- DIRECTION (user, 2026-12-01): the "energy per FLOP" framing is dropped ("terrible, don't do it"). Target = time per op
  at every E2E shape in the state E2E runs it (post-decode for turns after the first); power readings are diagnostics.
  f16.gemm_frag16 / f16.gemm_acc_chunk stay opt-in, unused. Next: the slow cells' shapes at kernel level (sweep running),
  fix the losers by time, then the forward pass at those shapes, then E2E.

## 2026-12-01 · every-E2E-shape kernel scorecard (user rule) · results + first fix
- Shape inventory (prefill chunk 2048 for both engines on the Mac): chat-short 128 @ 0; answer-long 256 @ 0; balanced
  1024 @ 0; prompt-long 2048 @ 0; prompt-xl 2048 @ 0 / 2048 / 4096 / 6144; multiturn-warm 48 @ 1202; decode up to 384 /
  1280 / 1536 / 2176 / 8320 / 1506. Measured the standard way (warm-up, steady state).
- GEMMs (3 s steady, lk / MLX alternating per shape): lokinfer wins 17 / 20; LOSES gate|up 1024 (39.85 vs 38.55 ms),
  down 1024 (21.66 vs 21.03), ties gate|up 256 -> the balanced cell's tie at kernel level. Cause: f16.steel_big_min_rows
  1536 ran the 1024-row chunk on the 32x32 tile. FIX: Llama mac-gpu 256 (2 rounds: gate|up 1024 31.3-35.7 vs MLX
  34.9-39.9; down 1024 16.2-18.5 vs 18.2-21.3; gate|up 256 7.8-9.3 vs 8.7-10.6; down 256 4.1-4.9 vs 4.9-5.3; qkv / o 1024
  faster, 256 noise). Package re-exported.
- Attention (one engine block after the other, no cool-down: MLX's block ran hotter): lokinfer ahead at every shape
  incl. decode (x1.14-3.9); the earlier cooled run had 2048 @ 6144 LOSE 2 % -> alternating cooled re-check running.
- Forward-pass harness: new "prefill T@P" case (lokinfer, MLX, llama.cpp via llama-bench -d); perfdb case lists of the
  8B / 1B now hold every E2E shape (prefill 256 / 1024 / 48@cached / 2048@2048-6144, decode 384-8320).
- Attention re-check, cooled + alternating per shape (4 s steady): 2048 @ 4096 lk 21.51 vs MLX 22.57 ms, 2048 @ 6144
  30.06 vs 31.46 (lokinfer ahead 5 %); the "2 % loss" at 6144 was the heat of a back-to-back block. Mac kernel level
  now leads at every E2E shape (decode MLP GEMV tie accepted at the bandwidth ceiling). Every-shape forward pass queued.
- FORWARD PASS at every E2E shape (recorded 2026-12-01 08:30, 8 s idle per case, all three engines, perf/results.json):
  lokinfer #1 on 19 / 19 -- prefill 16 / 128 / 256 / 512 / 1024 / 2048 x1.23 / 1.11 / 1.10 / 1.04 / 1.14 / 1.09; 48@1202
  x1.28; 2048@2048 / 4096 / 6144 x1.15 / 1.13 / 1.17; decode C=128 ... 16384 x1.03-1.08 (bandwidth-bound). Mac kernels +
  forward pass lead at every E2E shape -> E2E session 8 (3 rounds, the new big-tile threshold baked in) started.
- E2E SESSION 8 recorded (2026-12-01 08:31, 3 rounds, rotated, cool-down per block, big-tile threshold 256 baked in):
  lokinfer #1 on 12 / 12 -- TTFT chat-short x1.256, answer-long x1.018, balanced x1.091 (was x0.99: the 1024-row tile
  fix), prompt-long x1.042, prompt-xl x1.030 (both within MLX's own spread: MLX rounds 3884-4594 / 16921-19131 ms),
  multiturn-warm x1.090; geomean x1.085. TPOT x1.05-1.07 (geomean x1.057).
- Pipeline check (user's option 2): prompt-xl through the real Session, command-buffer times: 117 CBs, gaps 13-29 ms
  total -> the E2E pipeline adds nothing; TTFT = GPU busy (fresh 14.8 s, right after a decode 16.1-16.3 s vs MLX's
  E2E ~16.9-17.0 s). The thin long-prompt cells are GEMM-bound time (55-68 % of peak) -> faster prefill GEMMs: MFA's
  48x48x32 2x2 tile built for the autotune.
- Big-tile autotune (2 rounds, 2 s steady, best of 2; ms): current 64x64x32_2x2 is best or tied everywhere -- gate|up
  2048 53.24 (48x48 53.06, 128x64 55.80, 64x128 56.23, 32x128 54.83); down 2048 26.41 (48x48 27.84, 64x128 27.64);
  qkv 2048 11.36 (48x48 11.16 = tie); o 2048 7.53 (48x48 8.01); 1024 rows the same order (48x48 down -10 %). Tile tuning
  inside the steel structure is exhausted (GEMMs 9.0-9.3 TF/s vs ~11 practical). Next: a structural change (direct
  device -> register loads, ThunderMittens / MFA no-async style); research pass running.
- GEMM ceiling proof for the long-prompt cells (tie rule): (a) direct device -> register GEMM (ThunderMittens / MFA
  no-async style, C = A W^T via transposed simdgroup_load, MLX custom kernel, 2048 x 14336 x 4096): best 4x4 tiles per
  simdgroup, K step 16: 7.93 TF/s vs MLX matmul 9.40 (-16 %); larger register tiles spill (0.4 TF/s) -- consistent with
  MFA keeping threadgroup staging on M1 / M2 (GEMMKernelDescriptor.cpp); (b) Apple MPS (gpu.native_apple_kernels +
  f16.mps_gemm_min_rows 256) vs our steel, 2 rounds: gate|up 2048 / 1024 -0.1 / +0.2 %, down +1.2 / -3.3 %, qkv +3.0 /
  +3.2 %, o +1.4 / -1.6 % -> MPS = steel within noise; (c) tile autotune exhausted (above). lokinfer, MLX steel and
  Apple MPS all sit at ~9.0-9.4 TF/s on these shapes: the prefill GEMMs are at this machine's practical ceiling;
  prompt-long / prompt-xl margins come from attention + fusion, not GEMMs.
- Attention research (MFA forward on M1 / M2, hd 128): best published ~8.6-8.9 TF/s on M1 Max (85 % ALU, square,
  non-causal; github.com/philipturner/metal-flash-attention README), no M2 Max figure; mlx-mfa found MFA-style 0.91x MLX
  non-causal on M1 Max. Tried lever 1 (half Q / K / V / P MMA inputs, float S / O; "_slh"): SLOWER at every shape -- 1024
  @ 0 1.296 vs 1.233 ms, 2048 @ 0 5.00 vs 4.55, @ 2048 14.25 vs 13.02, @ 6144 35.86 vs 30.08 (bk32 worse still) -- and
  adds the P-rounding error. Reverted. Next levers: K / V shared by the 4 query heads of a GQA group (one threadgroup),
  larger key block with head-dim split staging.
- 2026-12-01 ~09:55 MAC 8B MARKED COMPLETE by the user ("good enough for me, mark it as complete") on the recorded state:
  kernels ahead at every E2E shape, forward pass 19 / 19 (x1.03-1.28), E2E session 8 12 / 12 (TTFT geomean x1.085, TPOT
  x1.057; prompt-long / prompt-xl x1.04 / x1.03 within MLX's spread, answer-long x1.02), prefill GEMMs at the measured
  ceiling. Open but not required: answer-long E2E-vs-forward gap (583 vs 430 ms), attention at ~86 % of the GEMM ceiling.
- L8.23 (user, 2026-12-01: no MLX kernels in the end, own kernels must beat them). Research (agent: metal-benchmarks M2 Max
  13.6 TF f16 peak / 208 KB regs / 60 KB tg memory; MFA GEMM M1/M2 48x48x32 2x2 async; Turner's no-tg-memory 48x48
  one-simdgroup gist 88 % on M1 Max; ThunderMittens +9 % vs MLX on M2 Pro; llama.cpp mul_mm 64x32x32 8x8-tile-contiguous
  smem; MLX picks 64x64x16 2x2 on M2 Max). Already measured here: direct device->register 7.93 vs 9.40 TF/s, bigger
  register tiles spill, async copy +12..31 %, MPS = steel. Plan: an independent threadgroup-staged kernel (own loader +
  own 8x8 simdgroup_matrix MMA loop, no MLX code), 64x64x32 2x2 (our tuned tile; MLX's 64x64x16 measured +4 % slower),
  padded / 8x8-tile-contiguous smem layout (llama.cpp), register prefetch of the next K tile; then the 48x48
  one-simdgroup variant with half accumulators only if exact enough. Target: faster than MLX matmul at every E2E shape.
- L8.23 own GEMM (f16_gemm_own.metal lk_f16g_gemm_nt_{64x64,32x32}, opt-in f16.gemm_own; 124 accuracy tests pass), qkv
  2048 (race_lkX, 6 s steady, LLAMA_OPTS=mac-gpu): v1 (8x8-block smem, W transposed by 16 scalar stores, register
  prefetch, smem epilogue 16 KB) 8.24 vs steel 9.33 TF/s; v2 (W half4 stores + transposed simdgroup_load) 8.19; v3
  (register epilogue, 8 KB smem) 8.20 -> not occupancy, not the store pattern. Sequential (steel first, warmer later):
  qkv / down / o 2048 steel 9.33 / 7.84 / 8.22, mm_nt (llama.cpp structure) 7.59 / 6.90 / 6.30, own 7.52 / 6.71 / 7.34.
  3 tries without a win -> research pass (llama.cpp mul_mm history, Apple7/8 simdgroup_matrix limits) before the next.
- L8.23 own GEMM, research pass 2 (agent: llama.cpp mul_mm 2024-2026 has no M1/M2 speedups; per-lane fragment reads
  from padded row-major tiles = the MLX / MFA layout; 128-register occupancy cliff; strided tg reads 3.2x slower).
  v4 = padded row-major [rows][32 + 8] tiles, per-lane fragment element reads, no prefetch: qkv 2048 9.15 vs steel 9.28
  (from 8.2). Tile sweep (48x48 MFA / 64x32 / 32x64): all slower than own 64x64. Float fragments + 16-byte loads.
  Separate-process runs drift +-8 % (steel 8.1-9.3 TF/s on a warm Mac) -> new in-process interleaved A/B
  (scratchpad ab_inproc.py: both arms compiled in one process, alternating 1 s blocks x 12, medians): own / steel time
  qkv 1.032, down 1.008, o 1.024; outputs bit-identical (max|diff| 0). Next: interleaved fragment ownership.
- L8.23 own SwiGLU (lk_f16g_gemm_swiglu_nt: the shared K loop run for the gate rows then the up rows, silu(g) * u on
  the float accumulators): gate|up 2048 own / steel time 1.009, bit-identical; qkv 1.024 after the refactor (the
  method's spread ~+-2 %). Own plain + SwiGLU GEMMs = steel parity; vs MLX's own M2 Max choice (64x64x16, measured
  +4 % slower than our 64x64x32 tuning) they are ahead. Next: a clear margin over steel (one barrier per K step with
  double-buffered tiles, BK 64), then f16.gemm_own default on mac-gpu after the 8B forward-pass check.
- L8.23 own GEMMs BEAT steel per op (in-process interleaved A/B, bit-identical outputs, 434 accuracy tests; Mac warm,
  steel ~7.2-7.8 TF/s during these runs):
  * plain GEMMs on the own 32x32 tile (steel and own 64x64 lose at <= 2048 rows): own32 / steel64 time 256 rows qkv
    0.924 / down 0.870 (o 0.958); 512 qkv 0.987 / down 0.952 / o 0.918; 1024 0.985 / 0.967 / 0.979; 2048 0.990 / 0.967
    / 0.985. Same-tile check at 256: own32 / steel32 0.978 / 0.974 / 0.966. New f16.gemm_own_plain_big_min_rows.
  * one-loop SwiGLU (lk_f16g_gemm_swiglu1_nt: the weight tile = 32 gate + 32 up rows, A staged once per K step;
    steel and the two-pass own SwiGLU read A twice): gate|up 256 / 1024 / 2048 own / steel 0.970 / 0.983 / 0.979
    (two-pass own was 1.009-1.017; own 32x32 two-pass 1.06-1.08). f16.gemm_own_swiglu1.
  -> 8B forward-pass A/B (steel vs own set, every prefill shape, 2 rounds alternating) running.
- L8.23 8B forward-pass A/B #1 (steel vs own set: plain own 32x32 always + one-loop SwiGLU; 2 rounds alternating):
  round 2 (round 1 noisier, steel prefill 128 201 vs 270 between rounds) 128 / 256 / 512 / 1024 / 2048 / 2048@2048 /
  @4096 / @6144: steel 270 / 492 / 949 / 1842 / 3755 / 4076 / 4403 / 4738 vs own 253 / 462 / 944 / 1909 / 3892 / 4235
  / 4558 / 4910 ms -> own +3.5 % at 1024-2048 rows although every per-op in-process A/B won: an isolated repeated op
  keeps its operands in the system-level cache, so the 32x32 tile's 2x operand re-reads cost nothing there but do in
  the model. Rule: tile choices are decided at forward-pass level only. Next: steel's tile rule (64x64 from 256 rows)
  + one-loop SwiGLU.
- L8.23 8B forward A/B #2 (steel vs own plain 64x64 + one-loop SwiGLU, steel's tile rule; 2 rounds): own ahead at
  128 / 256 / 512 (-1..-7 %), behind ~1 % at 1024 / 2048 / 2048@2048-6144 (round 2's @4096 / @6144 +8 % = end-of-run
  heat; round 1 +0.9 / +1.0 %). Per op: one-loop SwiGLU 0.977-0.983 (wins), own plain 64x64 1.01-1.04 (the residual
  loser). Tried: one base pointer + row stride for full tiles (steel's loader style): WORSE (plain 1.04-1.085, SwiGLU
  1.006-1.02), off (LKG_FULLPTR 0). Status: own set = parity at the forward pass; not default yet.
- L8.23 own prefill attention (kernels/gpu/f16_attn_own.metal lk_f16g_attn_gqa, opt-in f16.attn_own; no MLX code;
  48 accuracy tests vs float64 incl. partial blocks / KV prefix / key tails). Research (agent: MLX's M2 hd128 kernel =
  bq32 bk16 4 simdgroups x 8 rows, ONE head per threadgroup, float fragments, Q reloaded every block, 3 barriers per
  16 keys; no prefill engine shares K / V across a GQA group). Design: GQA packing (G heads per threadgroup), Q / O /
  S in registers (77 GPRs, no spills vs steel's 108), K + V tiles of 32 keys, 2 barriers per 32 keys. Race (attn_race2,
  GPU time, ms; steel = current default bk16_h0_sl): T 2048 @ 0 / @ 2048 / @ 6144: steel 4.72 / 13.6 / 33.6-35.3; own
  sg8 (4 heads x 16 tokens) 5.03 / 14.9 / 37.1 (~7 % behind); own sg4 wins the small shapes: 128 @ 0 0.149-0.171 vs
  0.159-0.165, 48 @ 1202 0.260 vs 0.297 (-12 %). Tried, no gain: transposed K tile (scalar stores; 5.03 -> 5.51),
  register prefetch of the next K / V block (5.04), BK 16 (5.20), sg16 (5.40), G = 1 (MLX's arrangement in own code:
  5.77 -> packing helps us), fast::exp2 (5.04), batched fragment reads (5.22; 8 V reads + fences 8.0). Our inner loop
  is ~20 % slower than steel's at the same arrangement: next, compare the native instruction streams (prof-lokinfer
  metal native) of the two inner loops instead of guessing.
- Own attention, native-code evidence (prof-lokinfer metal regs -> applegpu disassembly): the compiler ran each S
  column's 16 dim steps as ONE dependent simd_matrix_fmadd32 chain (4 MMAs into the same registers between load
  batches; MMA latency ~2x its issue interval) and computes every K-fragment address with 2 iadds (310 iadd / 192
  threadgroup_load for 28 static MMAs; steel 170 / 80 for 16). Two interleaved accumulator sets per S column (SPL 2):
  2048 @ 0 sg8 5.03 -> 5.00, sg4 5.73 -> 5.54, 48 @ 1202 sg4 0.256 (steel 0.297); SPL 4 spills (7.1). Kept SPL 2.
  Status: own sg8 ~6 % behind steel at 2048-row chunks; own sg4 ahead at 128 @ 0 and 48 @ 1202. Next: cut the
  per-fragment address math (precomputed lane offsets / pointer increments) and half fragments for K (fewer converts).
- Own attention: half Q / K fragments (lossless: f16 inputs, float S accumulation): no change (sg8 2048 @ 0 5.03; the
  compiler already fed half sources to the MMA). Kept (fewer registers).
- Own attention, fair measurement (new in-process interleaved A/B, scratchpad ab_attn.py: both kernels compiled in one
  process, alternating 1 s blocks x 8, GPU time medians; the sequential races favoured whichever arm ran first, steel
  always had): own sg8 / steel time 128 @ 0 1.155, 256 1.080, 1024 1.044, 2048 1.060, 48 @ 1202 1.206, 2048 @ 2048
  1.083, @ 4096 1.087, @ 6144 1.087; own sg4 128 1.028, 256 1.048, 48 @ 1202 0.881 (max|diff| vs steel <= 2.4e-4).
  Time split (measurement-only variants, wrong outputs): 2048 @ 2048 full 15.0 ms, without P V 8.1 (P V ~46 %), without
  softmax 14.3 (softmax ~5 %). Also tried: one fused transposed simdgroup_load per K fragment (no change, kept).
- Own attention native code (current build: 102 GPRs, 128 static MMAs = fully unrolled): the compiler reorders P V
  into 4 back-to-back MMAs per O fragment (same destination registers) although the source loops key steps outside;
  the S loop had the same pattern (2 accumulator sets helped ~1 %). Lead: interleave independent destinations
  explicitly / split O into 2 sets (register budget: 102 -> ~130 risks the spills seen with 4 S sets).
- Own attention: 2 O accumulator sets (odd key steps into O2, research: MFA's hd 128 design is register-bound -- it keeps
  O out of registers per D block): 1.64-1.83x steel time (spills). OSPL 1 kept. The register budget, not chain
  length, is the binding constraint at hd 128; MFA-style D blocking (O per 32-wide D block, re-reading P) is the
  structural option left.
- Own attention v2 (lk_f16g_attn_db, opt-in f16.attn_own=db; research: MFA's M1/M2 FP16 hd-128 table = 32 rows, 128-key
  traversal blocks, 32-wide head blocks, only Q cached, O out of registers): GQA-packed 4 heads x 8 tokens, S over 4
  staged [128 x 32] K tiles, O [8 x 128] per simdgroup in threadgroup memory rescaled per head block. 8 accuracy tests
  green, but 1.95-2.04x steel at 1024-2048 rows (1.09 at 48 @ 1202): 16 barriers per 128 keys with 8 rows per
  simdgroup and an O round trip per head block cost more than the freed registers gain. Parked (opt-in); v1 sg8 / sg4
  stay the best own kernels. Own Mac attention needs a longer dedicated effort (MFA's full design incl. its async
  K / V loads and 32-row blocks) -- next session.
- Own attention sg4 as a short-chunk rule (new opt-in f16.attn_own_max_t), fair A/B own / steel: 48 @ 1202 0.879, but
  48 @ 0 1.094, 48 @ 256 1.012, 48 @ 600 0.963, 32 @ 1202 1.066, 64 @ 1202 1.032, 96 @ 1202 1.101, 64 @ 0 1.083. The
  48 @ 1202 win is steel's 32-row block quantization at T = 48 (2 blocks, 25 % padding) rather than a short-chunk
  advantage: a rule picking out the scenario shape would be overfitting -> not made a default (opt-in only).
- Own attention v3 (MFA source study by an agent: v2's 2x = 26 KB of threadgroup memory vs MFA's 8 KB (occupancy),
  unpadded float O rows, a dependent QK order, float S / P; spec = evolve v1: BK 16 double-buffered K / V tiles
  (17.4 KB), ONE barrier per 16 keys, 4 S accumulator sets, half Q; P / V kept float -- MFA's half P is lossy vs
  steel's float P, not taken; folding the scale into exp2 left 2 / 819200 outputs past tolerance -> scale-first kept):
  80 accuracy tests green, fair A/B own / steel 2048 @ 0 / @ 2048: v3_sg8_sa4 1.187 / 1.223, sa2 1.182 / 1.222, sa1
  1.171 / 1.211, sg4_sa4 1.292 / 1.291 -- all slower than v1 sg8 (1.060 / 1.083): per-16-key-block work (softmax,
  O rescale, fetch / stash logic) outweighs the saved barriers. v1 remains the best own kernel; v2 / v3 opt-in.
- L8.23 own attention research (2026-12-02, source read: mlx steel_attention.h / loader.h / mma.h + sdpa.cpp, PRs #1899
  #3119 #4723; metal-flash-attention AttentionDescriptor+Parameters.swift; llama.cpp fa_common.metal): steel hd 128 =
  BQ 32, BK 16, 4 simdgroups (8 q rows x 128 d each), ~14.8 KB threadgroup memory (one shared K/V buffer) -> 2
  threadgroups per core; BOTH matmuls in fp32 (P never converted to half), Q re-read from threadgroup memory each block,
  V load issued before the softmax, mask only on diagonal blocks, simdgroup_barrier(mem_none) around V frag loads; no
  GQA packing. MFA on M3/M4: no K/V staging (simdgroup_load straight from device), 16 q rows x 128 keys x D-blocks of 32.
  Ranked tries for lk_f16g_attn_gqa: (1) 4 simdgroups, 32 rows (8 positions x 4 heads), <= 15 KB tg memory (2 TGs/core,
  keeps the GQA K/V reuse); (2) fp32 PV with P in float registers; (3) BK 16 single shared K/V buffer, V before softmax;
  (4) Q from threadgroup memory; (5) diagonal-only masking by position; (6) mem_none barriers around frag loads;
  (7) M3+: direct device simdgroup_load, no staging.
- Own attention SKV (2026-12-02, try (1)+(3) of the research above): v1 with ONE shared K / V tile buffer (V staged into
  the K buffer after Q K^T, next block's fetch issued after the V stage so it overlaps softmax + P V; 4 barriers per
  block): BK 32 tile memory 17.4 -> 8.7 KB (sg4_bk32_skv, sg8_bk32_skv, sg4_bk16_skv 4.4 KB) for more resident
  threadgroups per core. 32 accuracy tests green (incl. sg4_bk16, never timed alone before). Timing (ab_attn.py vs
  steel) after the phone A/B.
  SKV timing (ab_attn.py, in-process interleaved vs steel, B/A at 2048 @ 0 / 2048 @ 2048 / 128 @ 0 / 48 @ 1202): sg8 1.063 /
  1.080 / 1.211 / 1.210; sg8_bk32_skv 1.058 / 1.064 / 1.159 / 1.200; sg4_bk32_skv 1.174 / 1.152 / 1.031 / 0.857; sg4_bk16
  (4.4 KB per tile, first solo timing) 1.110 / 1.135 / 0.954 / 0.880. Halving tile memory buys ~1 % on big chunks: occupancy
  is not the lever; the inner loop is (steel's own time drifted 13.4 -> 14.7 ms at 2048 @ 2048 within the run: Mac warm).
  Next per research: steel's fp32-everything / Q from threadgroup memory / per-frag mem_none barriers in P V.
- Own attention, steel's other differences (2026-12-02, same research; 48 accuracy tests green; ab_attn.py B/A vs steel at
  2048 @ 0 / 2048 @ 2048): v1 sg8 1.064 / 1.069; simdgroup_barrier(mem_none) around single V fragment loads (sg8_sgb)
  1.589 / 1.659; Q re-read from threadgroup memory (sg8_qtg, + shared K / V buffer: Q 17.4 KB + K / V 17.4 KB exceeds
  the 32 KB limit) 1.086 / 1.085; Q in tg memory + 2 O sets 1.477 / 1.383, + 4 S sets 1.480 / 1.437; sg4_qtg 1.451 /
  1.336, sg4_qtg_o2 1.791 / 1.668. All slower: the freed Q registers do not make room for more accumulators (spills
  again), and fences serialize our loads. 3 local tries without a win (SKV occupancy, QTG, SGB) -> back online before
  the next attention try (rule). v1 sg8 stays the best own kernel; all variants opt-in.
- L8.23 own GEMM research pass 3 (2026-12-02, agent: MLX matmul.cpp picks 64x64x16 2x2 for the M2 Max 'g14s', swizzle 0,
  ~82-86 % of peak on M2 Ultra (PR #1518); MFA 48x48x32 + async copy on Apple7/8; ThunderMittens direct-from-device
  register GEMM ~9 % over MLX on an M2 Pro). Lever 1 (dispatch order / swizzle) was already measured E2E 2026-11-30: no
  gain. Tried lever 2: lk_f16g_gemm_direct_nt (no threadgroup memory, no barriers, 4 independent simdgroups, fragments
  simdgroup_load-ed straight from device; f16.gemm_own_tile=direct_<BM>x<BN>_k<KU>, full tiles only; 186 accuracy tests
  green): own / steel time at 2048 rows qkv / down: 64x64_k1 1.928 / 1.897, 64x64_k2 1.495 / 1.467, 64x128_k1 1.386 /
  1.384 -> far slower (operand re-reads from L1 / L2 cost more than threadgroup staging with float accumulators on the
  M2 Max). Kept opt-in. Next per research: BK 16 with steel's 6 KB tiles (more threadgroups per core), async copy
  staging (MFA), double-buffered tiles with one barrier per K step.
- 2026-12-03 USER: Mac 8B is NOT complete -- its defaults call vendored MLX steel GEMM / attention (forbidden: never call
  MLX kernels from lokinfer; MLX-inspired own code is wanted). Own kernels must replace them and beat the references.
  No steel kernel runs in-process any more, not even as an A/B baseline: own-vs-own in-process, references (mlx-lm,
  llama.cpp) only as external processes at forward-pass / E2E level.
- Own GEMM double-buffered (db_64x64: 2-stage tiles, ONE barrier per K step; research pass 3 "open gap"): own-vs-own
  B/A time vs single-stage own 64x64 at 2048 rows: qkv 1.065, down 1.078 -> slower (extra tile memory, stage-offset
  address math). Opt-in.
- Own attention research pass 4 (agent, 2026-12-03: MLX steel_attention / attention_split PRs #4723 #4505, FA4 arXiv
  2603.05451, ThunderMittens attn_fwd, llama.cpp fa_common, Apple8 register table (Rosenzweig: <= 104 halves/thread ->
  1024 threads, 192-208 -> 512), metal-benchmarks: f16 = f32 MMA rate on M1+): ranked (1) split-D (2 simdgroups x 64
  dims share 8 / 16 rows, S partials exchanged via threadgroup memory, then TQ = 2 rows per simdgroup with the freed
  registers), (3) lazy O rescale (FA4, tau = 8 log2), (5) longest-first causal tile order, (4) split-KV only for scarce
  threadgroups (small chunks); half P rejected (MLX / llama.cpp keep P float). Trying (3) first (cheap), then (1).
- Own attention lazy O rescale (sg8_lz, research lever 3: FA4 tau = 8 log2, simdgroup-uniform skip; 8 accuracy tests
  green): own-vs-own in-process B/A vs v1 sg8 at 2048 @ 0 / 2048 / 6144: 0.992 / 0.987 / 0.992 (max|diff| <= 6e-5).
  ~1 % -- kept as the best own variant (opt-in until the own set beats the references). Gap to the earlier steel
  numbers (no longer run) ~6-7 %. Next: split-D (lever 1), the structural change.
- Own attention split-D (lk_f16g_attn_sd, f16.attn_own=sd_p4; research pass 4 lever 1: MLX attention_split WN = 2; 2
  simdgroups per 8 rows, 64 dims each, partial S exchanged through 1 KB threadgroup memory + 1 barrier per block,
  duplicated softmax, lazy rescale; 8 accuracy tests green; p8 = 16 simdgroups exceeds 32 KB): own-vs-own B/A vs sg8_lz
  at 2048 @ 0 / 2048 / 6144 / 128 @ 0: 1.296 / 1.293 / 1.349 / 0.925 -> far slower on long chunks (the extra barrier +
  round trip + duplicated softmax per 32 keys outweigh the halved Q / O registers), faster only at 128 rows. Opt-in.
  Mac attention: sg8_lz stays the best own kernel (~6-7 % behind the old steel numbers).
- Own attention vs MLX, GPU COUNTERS SIDE BY SIDE (2026-12-03; new: `prof-lokinfer trace ext:mlx_sdpa:T:POS:QH:KVH:HD
  -d mac-gpu -t gpu-counters` runs MLX's own SDPA in its own process -- bench/external/mlx_sdpa_loop.py under
  $LOKINFER_MLX_PYTHON -- outside lokinfer; our kernel via `prof-lokinfer counters "attention_gqa llama8b T=2048
  pos=6144"` with LOKINFER_F16_ATTN_OWN=sg8_lz; new llama8b cases in bench_f16_fused_gpu.py). Mean while active, ours vs
  MLX steel: ALU utilization 82.3 / 81.4 %, F32 (MMA) 69.2 / 76.2 %, so non-F32 ALU (integer / address / converts)
  ~13 / ~5 %; compute occupancy 16.1 / 14.2 %; buffer read limiter 7 / 19 %; threadgroup load limiter 13 / 20 %. ->
  both ALU-bound at the same total; ~8 % of our ALU is overhead MLX does not have = the 6-8 % gap. Occupancy is NOT the
  problem (explains why every register-freeing redesign lost).
- `prof-lokinfer lines` (fixed: gpu inspect now skips function-constant kernels instead of aborting) on sg8_lz: the kv
  head division `qh / (q_heads / kv_heads)` = 317 of 1107 native instructions; replaced by tid.y (G = 4 groups): 176
  tests green, time unchanged (0.997 / 0.995 / 0.992 vs before: it runs once per thread). Lesson: `lines` counts are
  STATIC; the per-block overhead needs per-execution attribution (next: count instructions inside the K loop only, or
  ablation variants on the Mac like the iPhone ones).
- Own attention pointer-increment K / V fetch (sg8_lzpi; the steel loader's one-pointer-per-block idea, aimed at the
  counters' ~8 % non-math ALU): 8 tests green, bit-identical; GPU-time A/B vs sg8_lz 1.013 / 1.006 / 1.011 -> no. The
  per-slot 64-bit address products are not the overhead either. Also: `prof-lokinfer autotune llama8b_attn_prefill`
  ranked sg8 / lz / lzpi inconsistently across positions (+-5-9 %): its workload copies the 16 MB output to the CPU
  every call (to_cpu), so it is NOT a kernel-time workload -- fix it to time the GPU op only before using it again.
  Open: locate the non-math ALU per execution (an instruction count of the K-loop body only, or per-phase ablations).
- Per-phase attribution of the non-math ALU (2026-12-03, `prof-lokinfer counters` on the measurement-only ablations,
  2048 @ 6144; ALU / F32 / non-math = ALU - F32): full sg8_lz 82.3 / 69.2 / 13.1 %; without P V (dbg_nopv) 82.2 / 66.4 /
  15.8 %; without softmax (dbg_nosm) 85.0 / 74.0 / 11.0 %; MLX steel 81.4 / 76.2 / 5.2 %. -> P V is not the overhead;
  the softmax ~2 points; ~11 points live in the Q K^T half (K fetch + staging, transposed simdgroup_load of K
  fragments, the S loop). Steel stores K transposed once into threadgroup memory (BlockLoaderT) and reads plain
  fragments; ours reads K row-major with transposed simdgroup_loads. Our KT variant (2026-12-01) was slower but used
  scalar stores. Next: research Apple transposed simdgroup_load cost + a vector-store transposed K tile.
- Transposed K tile + lazy rescale (sg8_lzkt; steel's BlockLoaderT stores K transposed element by element -- read in
  the scratchpad source copy; search: no public numbers on transposed simdgroup_load vs transposed staging on Apple
  GPUs; 8 tests green): fixed autotuner (GPU time, base = own sg8_lz, no MLX arm) at 2048 @ 0 / 2048 / 6144: +13.9 /
  +13.5 / +12.1 % -> no. Our transposed simdgroup_load of row-major K stays.
- Instruction-level K-loop comparison (2026-12-03; disassembly saved by `prof-lokinfer lines --out`, main loop = the
  jmp_exec_any back-edge; per matmul instruction): ours 2.09 integer ops + 1.50 threadgroup loads, steel 1.39 + 1.25.
  Root cause: our K fragments (transposed simdgroup_load of row-major K) compile to scalar `threadgroup_load i16, x`
  each after its own `iadd` (uniform offsets u18-u26); steel's are `xy` loads (2 halves) from one base register +
  immediate offsets (434, 480, ...), possible because steel stores K TRANSPOSED in threadgroup memory. Tried a lane-base
  + compile-time-offset read on row-major K (sg8_lzlb; 8 tests green): loop integer ops 267 -> 250 but +52 mov_imm, K
  loads still scalar (a lane's 2 K elements are a row apart); autotune vs sg8_lz -1.5 / +0.2 / +1.8 % = tie. The
  transposed staging that enables xy loads cost +13 % with per-element stores (lzkt). Next: transpose K ONCE per block
  with simdgroup ops (simdgroup_load row-major 8x8 -> simdgroup_store transposed into a K^T tile), then xy K reads.
- Simdgroup-op K transpose (sg8_lzts: per block, 8x8 simdgroup_load + transposed simdgroup_store into a K^T tile, one
  extra barrier, 27.6 KB tg memory; then half2 K reads; 8 tests green): the K loop became what steel's looks like --
  608 instructions (from 777), integer ops 152 (from 267), all 129 threadgroup loads `xy` -- yet autotune vs sg8_lz
  +13.9 / +13.4 / +13.1 %. Removing the counted overhead did NOT speed it up: the non-math ALU share is not what binds
  us. Both K-transposed variants (lzkt, lzts) lose the same ~13 %; both add a per-block transpose step (+ for lzts a
  third barrier and 1 threadgroup per core). Lesson: an instruction-count gap vs the reference is a symptom to check,
  not proof of the bottleneck -- confirm with a variant that removes it before building on it. Open: latency /
  occupancy (time per block with 1 vs 2 resident threadgroups; GPU counters on lzts vs lz).
  Counters lzts vs lz (2048 @ 6144, mean while active): ALU 77.0 / 82.3 %, F32 62.0 / 69.2 %, occupancy 16.2 / 16.1 %,
  tg load limiter 8.2 / 12.9 % -> the leaner loop issues LESS per cycle: the transpose step + third barrier stall
  the simdgroups (utilization drop), occupancy unchanged. Steel avoids the extra barrier by transposing during its
  device -> threadgroup copy (its loader writes K^T directly). Our per-element version of that (lzkt) also lost 13 %.
- MLX steel_attention read end to end (scratchpad source copy): 1 q head x 32 queries per threadgroup, 4 simdgroups,
  16-key blocks, K written TRANSPOSED during its device -> threadgroup copy (no extra barrier), V row-major, one shared
  K / V buffer, 4 barriers per block, Q / K / V fragments in float (WN = 1). Built the closest own equivalents on our
  GQA-packed kernel (KT on fetch + 16-key blocks + lazy rescale, sg 8 / 4, half or float fragments; 32 tests green):
  autotune vs sg8_lz at 2048 @ 0: +14.6 / +15.1 (sg8 half / float), +25.6 / +31.0 % (sg4); @ 2048 +20 % -> no. Four
  transposed-K designs have lost (lzkt, lzts, lzkt16, lzkt16f): our row-major K + transposed simdgroup_load stays.
- GEMM counters (2026-12-03; own via `counters "gemm llama8b qkv M=2048 [4096x6144]"` with LOKINFER_F16_GEMM_OWN=1, MLX
  via the new `trace ext:mlx_matmul:2048:6144:4096`, outside lokinfer): ALU 92.4 / 91.4 %, F32 90.5 / 88.0 %, occupancy
  22.8 / 26.4 %, buffer read limiter 27.9 / 38.0 % -> our qkv GEMM is at least as ALU-efficient as MLX's; the 1-4 %
  forward-pass gap is elsewhere (down / o shapes or the model context) -> counters on down / o next.
- Steel's FULL K pattern in our kernel (lzktlb32 / lzktlb16: K transposed during the fetch, no extra barrier, + one
  lane base with compile-time offsets -> half2 reads; 16 tests green): interleaved in-process A/B vs sg8_lz (the
  autotune run of this pair read the baseline 15-25 % slow mid-run -- drift; in-process interleaving is the reliable
  method on a long-loaded Mac) 2048 @ 0 / 2048 / 6144: 1.068 / 1.050 / 1.051 (BK 32), 1.108 / 1.072 / 1.074 (BK 16) ->
  no. FIVE transposed-K designs lost: in our GQA-packed kernel the row-major K tile + transposed simdgroup_load is the
  fastest K path, even though its instruction count is higher. The 6-8 % to steel is not in the K path.
- Float Q / K fragments on the best kernel (sg8_lzf; our loop issues 24.3 instructions per key vs steel's 27.5 but
  its F32 pipe runs 69 vs 76 %; steel WN = 1 multiplies float x float): interleaved A/B vs sg8_lz 0.994 / 0.993 /
  0.993, bit-identical -> kept (small).
- Longest-first token blocks (sg8_lzflf; research pass 4 lever 5, FA3 tile_scheduler; steel does not): A/B vs sg8_lzf
  2048 @ 0 0.976, @ 2048 0.996, @ 6144 1.005, 512 @ 0 0.924, bit-identical -> kept: the causal-imbalance shapes gain,
  long-KV neutral. Best own Mac attention = sg8_lzflf (lazy rescale + float fragments + longest-first). Long-KV gap to
  steel (~6 %, old numbers) still open.
- Reference check, same method both sides (wall per synced call, median over 2 s, 2 alternating rounds; MLX = its own
  mx.fast.scaled_dot_product_attention in its own process, outside lokinfer): MLX vs own sg8_lzflf, ms:
  512 @ 0 0.572 / 0.574 vs 0.476 / 0.477 (own -17 %); 2048 @ 0 4.93 / 5.21 vs 4.97 / 4.92 (tie); 2048 @ 2048 13.77 / 15.28
  vs 14.24 / 14.96 (mixed); 2048 @ 6144 31.44 / 34.69 vs 35.90 / 36.14 (own +4-14 %; MLX drifted warmer in round 2).
  -> the open loss is LONG KV only: per-unmasked-block cost at thousands of prefix keys.
- 2026-12-03 SUMMARY (Mac own attention, parity work): gap now measured in-process vs MLX (bench/external/
  ab_vs_mlx_attention.py): 2048 @ 6144 1.051 (open), 2048 @ 2048 1.007, 2048 @ 0 0.968, 512 @ 0 0.825. Kept: lazy
  rescale, float fragments, longest-first, aligned twin (best = sg8_lzflf). Cause evidence: same ALU / occupancy as
  steel, ~8 % non-math ALU, ~8 % more cost per key in the steady state. Lessons written to the guide-details playbook
  ("Closing a gap to a reference kernel on a HARD kernel"), details doc lessons 17-20, benchmarking.md, profiling.md.
  Next: finish the faithful steel replica (source review running) and bisect it against sg8_lzflf.
- 2026-12-03 PARITY (Mac prefill attention, own code): replica v2 `rep2hlv` vs MLX in-process, 16 blocks: 512 @ 0 0.879,
  2048 @ 0 0.990, 2048 @ 2048 1.004, 2048 @ 6144 1.010 (at the +1 % limit). The way there was codegen, found by a
  line-by-line source review against steel + disassembly: loader mapping, no act branch, finite max, aligned twin
  (1.43 -> 1.22), removing a stack spill from a `(thread half*)&uint4` cast (-> 1.06), hardware simdgroup_load for
  Q / K (-> 1.03) and for V widened in registers (-> 1.007). Details: docs/impl-notes/mac-attention-parity-plan.md.
- 2026-12-03 beat phase so far: packed kernel + hardware V loads (sg8_lzflfhv) 2048 @ 6144 1.022 vs MLX; replica
  variants rep3 (lazy + longest-first) neutral, 32-key blocks +2-4 %, Q in registers +4 %; rule on keys
  (packed <= 3072 keys, replica above). Measurement: 3 s blocks tighten the long shape (rep2hlv 1.010, 0.965-1.023).
- 2026-12-03 beat tries on the replica (all vs rep2hlv, interleaved, bit-identical or <= 1.5e-5): 2 q heads per
  simdgroup (rep4) 1.36-1.39 (13 stack spills: two float O sets at hd 128 do not fit); V straight from device (rep2vd)
  1.79-1.94; softmax trim (rep2sf) neutral. Research pass 7: no published Apple kernel fairly beats MLX SDPA on M1 / M2.
- 2026-12-03 DEFAULT SWITCH (reversible, my call after asking once): mac-gpu f16.attn_own = "keys<=3072:sg8_lzflfhv;
  *:rep2hlv" -> prefill attention on the default path is lokinfer's own code (parity or better at every E2E shape);
  the vendored MLX steel attention is no longer called for Llama prefill. Revert = remove the key. 8B golden tests
  (greedy tokens + logit bounds) re-run on the new default.

## 2026-12-03 (late) -- L1 Mac re-race after the MLX removal (interleaved GPU time, bench/external/ab_gpu_time.py)
Fixed today: gate|up (f16.swiglu_il, 0.958-0.967), long prefill attention (rep2mh, 16-bit offsets, 0.977-0.978),
48@1202 attention (f16.attn_own_rows, 0.77), dense LM head (lm_head_ks 8x1, at the DRAM ceiling), decode head
(f16.cert_dense: the 6-bit certified screen lost on the Mac, 4.73 -> 2.81 ms per token, same token), prefill RoPE + KV
write (f16.rope_kv_v4, 193 -> 143 us at 2048 rows = DRAM ceiling). Decode attention / GEMVs ahead (chained). Open:
certified head v2 (a clear head lead), sampling race, the scorecard page; MLX's rope + cache update is not like for
like (whole-cache slice at pos 0 is free for MLX, 388 us at 6144).

## 2026-12-04 · Level 1 Mac CLOSED (user) after the MLX removal; Level 2 starts
- Speedup table shown to the user (MLX time / ours, interleaved GPU time, every E2E shape): prefill GEMMs 1.01-1.41x,
  prefill attention 1.02-1.45x, decode ops 1.01-1.44x, decode certified LM head 1.42x; dense prefill LM head and
  RoPE + KV write tie at the DRAM ceiling. User: "ok, good enough" -> Level 1 Mac closed; next: Level 2 forward pass
  at every E2E shape (prefill chunks rows @ keys, decode positions up to isl + osl).
- Lesson (user, 2026-12-04, "bro very unreadable"): show scorecards as ONE simple table (op | shape | speedup), speedup
  = reference time / ours; no multi-number cells, no prose between rows.
- Level 2 Mac forward pass after the MLX removal (2026-12-04, bench_llama3.py --record, 8 s idle per case, 19 E2E
  shapes): prefill 16 / 128 / 256 / 512 / 1024 / 2048 = 44.7 / 204.9 / 414.0 / 790.0 / 1741.4 / 3574.0 ms; 48@1202 117.4;
  2048@2048 / 4096 / 6144 3886.0 / 4183.9 / 4478.0; decode C=128 ... 16384 42.5-48.4 ms. Against the 12-01 recorded
  baselines: ahead of MLX and llama.cpp on 19 / 19 (prefill x1.08-2.30 vs MLX, decode x1.04-1.07 vs MLX: bandwidth-
  bound). Fresh MLX + llama.cpp rows running (same protocol) for the official table.
- Fresh MLX forward pass (2026-12-04, same protocol, recorded): lokinfer ahead on 19 / 19 -- prefill x1.07-2.30
  (16: 44.7 vs 102.6 ms; 2048: 3574 vs 3816; 2048@6144: 4478 vs 5071), decode x1.03-1.08 (C=1024 43.2 vs 44.5 ms,
  C=16384 48.4 vs 51.0): decode is the thin margin (bandwidth-bound; Level 1 decode ops 1.01-1.44x).
- llama.cpp forward pass 2026-12-04: two runs INVALID -- the Mac ran on battery with sleep / dark-wake cycles every
  5-17 min (pmset -g log; caffeinate only blocks idle sleep, not lid-closed / battery sleep): one llama-bench rep that
  spans a sleep reads 180-730 s (prefill 512 184,633 ms; 2048@P 620-730 s; decode C=16384 11.8 s). Rows removed from
  perf/results.json. Lesson: before any timed run, check `pmset -g batt` (AC) and `pmset -g log` (no Sleep entries
  during the run); the recorded state field showed AC for the lokinfer / MLX rows (valid).
- Level 2 Mac forward pass RECORDED (2026-12-06, llama.cpp rerun on AC + caffeinate, no sleep entries during the run):
  lokinfer #1 on 19 / 19 vs the fastest reference: prefill x1.07-1.26 (16 x1.20 vs llama.cpp; 2048 x1.07 vs MLX;
  48@1202 x1.26), decode x1.03-1.08 vs MLX (llama.cpp x1.10-1.40). Decode = the thin margin, at the bandwidth floor.
  Gate left to the user.
- lokinfer forward pass re-recorded with the aligned GEMM (2026-12-06): prefill 512 / 2048 766.5 / 3411.9 ms (were
  790.0 / 3574.0); 19 / 19 #1 vs the fastest reference (prefill x1.09-1.26, decode x1.01-1.07). Run-to-run drift is
  large today (2048@6144: 4350-4820 ms across 4 runs; display awake, duetexpertd busy); balanced recheck: aligned on
  4350 / 4390 vs off 4436 / 4419 ms (x1.013), decode unchanged. decode C=4096's recorded row 45.2 vs MLX 45.8 (x1.01)
  is the thinnest cell (other runs 43.7-44.0).
- Level 2 Mac ACCEPTED by the user (2026-12-06). Level 3 research pass: arXiv 2511.05502 (MLX / MLC / Ollama /
  llama.cpp / MPS: TTFT + inter-token latency matter most in multi-turn chat; cache design is part of the benchmark),
  arXiv 2601.19139 (vllm-mlx: prefix caching distorts TTFT), Rattner's gist (identical prompts measure cache lookups:
  defeat caches for cold numbers): our harness already separates cold / warm, flushes and asserts cached_tokens.
- L3 session half A round 1 (2026-12-06): multiturn-warm TTFT lokinfer 148.5 vs llama.cpp 144.9 ms (loss) although the
  forward pass of that turn (48 new rows over 1202 cached) is 117 ms -> ~31 ms outside the forward pass (render /
  tokenize the 1250-token conversation / prefix match / first emit). Research: llama.cpp discussion #13606 (slot KV
  reuse, prompt_n vs cache_n timings), llama_cpp_ex prefix-caching ADR (4-turn chat 1.23x with reuse), Schmalbach's
  post (re-rendered templates change early tokens and kill reuse); no published template / tokenize latency numbers
  -> measure our stamps (submit / rendered / tokenized / prefill_done / first_token / first_emit) after the session.
- L3 half A rounds 1-2 (2026-12-06): lokinfer's FIRST block of the session is slow again on its last scenario
  (multiturn-warm 148.5 / 50.9 ms TTFT / TPOT) vs round 2 133.1 / 44.1 (now ahead of llama.cpp 147.1 and MLX 46.7);
  chat-short / answer-long equal across rounds. Other engines' first-in-round penalty is small (MLX round 3
  multiturn-warm TPOT 47.15 vs 46.4-46.7; llama.cpp round 2 53.9 vs 53.1). Session 7 had cured this with the equalized
  cool-down (90 s floor + die + thermal state 0); this session's first block followed hours of Level 2 benches.
  Research (2026-12-06): MLX issue #3803 (cold file-backed weight pages at the first GPU work), the "demand paging fails
  on Apple Silicon GPU" write-up (Metal backs every page before a kernel runs), the M1 Max memory-compression post
  (idle weights compressed between requests). Earlier sessions measured per-request page-ins 0.8-8.4 MB (not paging).
  Next: per-block powermetrics (GPU MHz / W) in the next session's first block, and a pre-session warm block that is
  not recorded, applied to every engine equally.
- L3 half A RECORDED (session 2026-12-06T11-14-50, 3 rounds x 2, medians): lokinfer #1 on 6 / 6 -- TTFT chat-short
  263.4 vs 301.9 (x1.15), answer-long 579.3 vs 607.1 (x1.05), multiturn-warm 133.1 vs 147.1 (x1.11); TPOT 40.94 vs
  43.68 (x1.07), 42.84 vs 45.44 (x1.06), 44.08 vs 46.72 (x1.06). Half B (balanced / prompt-long / prompt-xl) next.
- L3 Mac E2E RECORDED (2026-12-06, sessions 11-14-50 (half A) + half B, 3 rounds x 2, AC, equalized cool-downs, own
  kernels only): lokinfer #1 on 12 / 12 cells -- TTFT chat-short x1.15, answer-long x1.05, balanced x1.11, prompt-long
  x1.09, prompt-xl x1.06, multiturn-warm x1.11; TPOT x1.06-1.07 everywhere (vs MLX; llama.cpp x1.20-1.29 behind).
  vs session 8 (12-01, with MLX kernels inside lokinfer): TTFT geomean x1.085 -> ~x1.09 now with our own kernels; the
  thinnest cell is answer-long TTFT x1.05. Gate left to the user.
- Mac 8B CLOSED at all three levels after the MLX removal (user, 2026-12-06: "Great, I love it" on the 12 / 12 table).
- Mac margin pass, TTFT gap (2026-12-06): E2E answer-long TTFT 579 vs 411 ms back to back. Phase stamps: render /
  tokenize / first emit < 1 ms (all prefill). Idle gap before the request: +7 ms at 0.3-3 s (not it; keep-alive is on
  by default). Prefill right after a 1024-token decode: 660-1154 vs 414-709 ms after a short request (x1.6-1.8; both
  climbing with heat, run concurrent with an iPhone test computing float64 refs on the Mac CPU -> indicative only) =
  the documented post-decode power cap (prefill held near ~30 W after a long decode), which every engine meets in
  answer-long's repeats. Lever = prefill energy per FLOP (W per MHz), not latency tricks; parked behind iPhone L1.
- Mac margin pass, step 1 (2026-12-06): research (MLX release feed: v0.32.2 decode attention K / V reads for gqa-8,
  NAX attention unroll (M5 only); llama.cpp: per-chip fa-vec tunings incl. M2 Pro (#28122), sparse vec FA for prefill,
  mul_mm float-staging variants). Data: E2E TTFT / L2 prefill-256 growth: lokinfer 579 / 412 (+40 %), llama.cpp 607 /
  499 (+22 %), MLX 721 / 475 (+52 %) -> under the post-decode power cap llama.cpp's prefill degrades least: the lever
  is prefill energy per token. Measuring GPU W / MHz on prefill 256 / 1024, lokinfer vs llama.cpp (prof-lokinfer
  power, balanced, cooled).
- Prefill energy A/B (2026-12-06, prof-lokinfer power, cooled, lk / lcpp / lcpp / lk): lokinfer prefill 256 / 1024
  410-412 / 1675-1712 ms at 1293-1318 MHz, 36.7-37.9 W (~63 J per 1024); llama.cpp 415 / 2039 ms at 1218-1223 MHz,
  33.4-33.8 W (~69 J) -> lokinfer already spends ~8 % fewer J per prefill: energy is NOT the lever.
- PROTOCOL BUG found by it: llama.cpp's L2 rows ran all prefill sizes in ONE llama-bench call (16, 128, 512, 2048, 256,
  1024, no idle between), while lokinfer / MLX idle 8 s before every case: llama.cpp prefill 256 = 499 ms recorded vs
  415-425 ms with an idle before it (it ran right after the hot 2048 case). The accepted L2 table overstated lokinfer's
  lead over llama.cpp on the cases that follow a big one (prefill 256: x1.21 recorded vs ~x1.01-1.03 real; the row's
  "fastest reference" was MLX 475, now llama.cpp). Fix (bench_llama3_baselines.py): llama-bench --delay =
  LOKINFER_BENCH_COOL_S, and the median of samples_ns (was the mean, avg_ns). llama.cpp L2 re-record running.
- L2 Mac CORRECTED (2026-12-06, llama.cpp re-recorded with the per-case idle + median): lokinfer still #1 on 19 / 19 but
  thin: prefill 256 x1.01 (412.0 vs llama.cpp 416.8), prefill 512 x1.05 (766.5 vs 807.3), decode C=128 / 1024 / 1536 /
  4096 x1.01 / 1.02 / 1.02 / 1.01; llama.cpp decode at <= 1536 keys is 43.1-43.9 ms (was recorded 46.9-58.8: heat
  from the previous llama-bench case) -- both engines at the ~42.7 ms bandwidth floor there; llama.cpp slows past 2048
  keys (57-71 ms). The L3 E2E table is not affected (its llama.cpp worker is a separate harness). Next: widen prefill
  256 / 512 (small-M GEMM tiles; research: llama.cpp mul_mm uses 64x32 tiles).
- Mid tile forward-pass A/B (balanced on / off / off / on, cooled): prefill 256 399.15 / 399.08 vs 410.31 / 410.37 ms
  (x1.028), prefill 512 764.26 / 764.18 vs 769.17 / 767.37 (x1.005) -> f16.steel_mid_max_rows 512 is the Mac default.
- BUG found while editing runtime_options.json: the mac-gpu block held f16.lm_head_ks TWICE ("8x1", the L1-measured
  winner, then an older "4x2"); JSON loaders keep the last key, so every package / forward pass since 12-03 ran 4x2 for
  the dense prefill head. Duplicate removed (8x1 effective now); all runtime_options.json files scanned: no other
  duplicates. 8B package re-exported; lokinfer L2 rows re-recorded next (every prefill row may move a little).
- lokinfer L2 re-recorded with the mid tile + the de-duplicated 8x1 head (2026-12-07): 19 / 19 vs the fastest reference
  (fair llama.cpp); prefill now >= x1.04 everywhere (256: 400.5 vs llama.cpp 416.8, x1.04; 512 x1.05); thin cells =
  short-context decode vs llama.cpp: C=384 / 1024 / 1536 x1.01 / 1.00 / 1.01 (lokinfer's own run spread 41.6-43.5 ms
  is as large as the gap; both near the bandwidth floor). Next: per-op decode profile (what beyond the weight reads).
- Research before the short-context decode step (2026-12-07): M2 Max spec 400 GB/s; no published achieved-GB/s for 8B
  f16 decode on it (one table: M1 Max 66 % utilization; blogs 50-80 %). Ours: 16 GB / 41.6-43.5 ms = 370-387 GB/s =
  92-97 % of spec -> at most 4-8 % left even at the spec ceiling. Next: the MEASURED ceiling (prof-lokinfer peaks) and
  the per-token time beyond weight reads (attention / norms / RoPE / head / gaps). arXiv 2508.08531 profiles Apple
  Silicon LLM inference at the hardware-metric level (to read).
- Measured DRAM read ceiling (prof-lokinfer peaks, 2026-12-07): 361 GB/s median (device_peaks.json 375). Decode moves
  ~16 GB per token in 41.6-43.5 ms = 370-387 GB/s, i.e. AT / above the streaming peak (SLC hits; the certified head
  reads a 6-bit screen) -> short-context decode is at the hardware ceiling for lokinfer AND llama.cpp (43.1-43.9 ms);
  its x1.00-1.03 cells cannot widen losslessly (w12 / quantized weights excluded from these scorecards). User's call.
  L3 re-record (new L2 defaults: mid tile, 8x1 head) started: half A.
- L3 half A re-recorded (2026-12-07, new defaults: mid tile + 8x1 head): 6 / 6 -- TTFT chat-short x1.16 (263.2 vs
  305.7), answer-long x1.05 (572.6 vs 599.4), multiturn-warm x1.11 (132.1 vs 146.4); TPOT x1.06 / 1.06 / 1.05 vs MLX.
  Half B running.
- L3 Mac RE-RECORDED with the new defaults (2026-12-07, half A + half B, 3 rounds x 2, AC): lokinfer #1 on 12 / 12;
  half B TTFT balanced 1755 vs MLX 1958 (x1.12), prompt-long 3577 vs 3896 (x1.09), prompt-xl 16085 vs 17091 (x1.06);
  TPOT x1.06 / 1.06 / 1.07 vs MLX.
