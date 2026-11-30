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
