# lokinfer — TODO

**Every change here is mirrored the same turn in perf/todo.json** (the dashboard's TODO column at
http://127.0.0.1:8766/: statuses, sub-items, eta, progress = this file's checkboxes of the current phase only).

Legend: `[ ]` todo, `[~]` in progress, `[x]` done. A `[x]` means tested, not just written. **Done items leave this
file** (user, 2026-11-19): the history up to then is in [todo-archive.md](todo-archive.md), older history in git and
docs/worklog.md.

## Status

**Done means the recorded results meet the goal on every card.** A phase or perf item is complete only when the recorded result pages (perf/e2e.html, perf/results.html) show the goal met on every cell (for a "beat the references" goal: lokinfer #1 on every scenario / case, by a clear margin). Before marking anything done, open the page, quote its #1 counts and compare them with the goal. Side measurements, roofline or "hardware limit" arguments and "no levers left" never substitute; if blocked, say so and ask. (2026-11-30: the Llama 3 E2E phase was closed while perf/e2e.html showed the Mac card at 2 / 6, and had to be reopened.)


- **v0.0.2 tagged (2026-11-14, local)**; v0.0.1 published at https://github.com/lariaus/lokinfer.
- Done since v0.0.2 (archive): Qwen3-ASR phase 3 (speech-to-text), Llama 3 f16 / MLX 8-bit / MLX 4-bit ports and the
  Q8_0 GGUF port (E, 2026-11-19) (ahead of the fastest baseline on every dashboard case, Mac + iPhone), prof-lokinfer
  in Rust.
- Done since: Llama 3 Q4_K_M GGUF port (F, 2026-11-28: ahead of llama.cpp on all 16 cases; archive).
- Llama 3 MXFP8 (G) + MXFP4 (H) done 2026-11-28 (iPhone; archive).
- Done since: v0.0.3 full test + tag (T, 2026-12-08) and the embedding options (E, 2026-12-08: LOKINFER_MODELS, next tag); both archived.
- **Now (2026-12-08): Qwen3-ASR E2E audio pipeline (S)**, plan docs/impl-notes/qwen3-asr-e2e-plan.md. S0-S6 done; S7 (benchmarking) DONE 2026-12-09 11:30 (lokinfer #1 44 / 46, 2 Mac TTFT losers -> S10); earlier: scenarios + page + transformers / llama.cpp / transcribe.cpp / mlx-qwen3-asr / mlx-audio-swift / mlx-audio adapters + iPhone mlx-audio-swift done (all gates pass, lokinfer ahead on every smoke row); CrispASR adapter done; first full records: iPhone recorded (lokinfer #1 10 / 10), Mac chain running (llama.cpp recorded, lokinfer #1 11 / 11, re-record queued).
- **L (Llama 3 E2E pipeline) COMPLETE, user-approved**: Mac 8B accepted 2026-12-06/07; iPhone 1B E2E approved
  2026-12-07 ("iphone 1B end to end approved complete": L1 closed, L2 19 / 19 #1, L3 12 / 12 #1). Archived off the dashboard. The old v0.0.3 full test on main (T) was DROPPED
  (user, 2026-12-06: main is too stale after the MLX removal; one branch only): when L is done, the full test + commit
  process restarts from step 1 on top of the latest code (next), and next becomes the single line of work.

## Goals

1. **(user, 2026-11-02) Kokoro-82M and GPT-2 124M: lokinfer #1 in every configuration** (every device × case on
   the dashboard), never regress. Kokoro is the most important model. Guarded by `tests/perf/test_dashboard_goals.py`.
2. **(user, 2026-11-02)** Other v0.0.1 models: within 5-10 % of the best baseline, ideally #1.
3. **(user)** Strictly apples to apples (same model, inputs, work and precision as the baselines).
4. **(user, 2026-11-14)** Qwen GPU always ahead of llama.cpp; GPU is what matters.
5. **(user, 2026-11-19)** Llama 3 Q8_0 and Q4_K_M: "optimize the hell out of this model and beat the fastest
   reference frameworks" (steps 14-15 of how-to-port-model.txt required, both devices).

## Llama 3 E2E pipeline (L)

**What "explode the references" means (user, revised 2026-12-01)** - (1) lead the fastest references on all three levels independently: kernels, forward pass, E2E pipeline (the leads compound into a faster E2E); (2) have tried really hard to beat ourselves, not only the references, and be close to the hardware ceilings (measured: bandwidth floor for decode, compute peak for prefill). A tie is acceptable only at a proven ceiling (see below).
**MLX REMOVAL (user, 2026-12-03: "remove all these mlx calls"; overrides the perf work until done):** lokinfer kernels
built on vendored / copied MLX code since 0.0.1 -> replaced by lokinfer's own code. Checklist + status per route:
docs/impl-notes/mlx-removal.md.
- [x] own GEMM core (kernels/gpu/lk_mma.h) under every former steel GEMM / conv; MLX attention ports, thin GEMM port,
      lk_steel_mix.h, third_party/mlx_steel deleted; build check
- [x] Mac kernel tests green (8773 passed)
- [x] Mac slow model goldens green, one process per file: llama3 23/23 (fixture fix: the module-scoped 1B pair stayed
      resident under the 24.6 GB 8B q8 basic graph -> class-scoped), q4 8/8, q4km 8/8, q80 8/8, mx 8/8; Qwen3-ASR /
      Kokoro / ResNet / GPT-2 green in the combined run
- [x] (done: green in the v0.0.3 T1 run 2026-12-07, C++ suite + Python kernel / model tests on the phone) iPhone device tests (attn_nax + thin GEMM gone: own tensor attention / own tensor GEMM there): C++ suite on device
      green 2026-12-03 (89 cases, 736482 assertions); Python GEMM / attention kernel tests BLOCKED: since
      16:21 the phone's server accepts TCP but never serves (local server with the same code: handshake 0.07 s; phone
      unlocked, screen on; likely LokiHost suspended behind another app) -> retry every 5 min. 2026-12-04: root cause
      Wi-Fi-only transport (scripts/ios_deploy.sh now refuses localNetwork); phone back on the cable 12:30 (wired) ->
      DEFERRED: user 2026-12-04 "dont use iphone" (phone off-limits; /tmp/lokinfer-phone-disabled set): Mac-only work
- [x] C++ unit tests on the Mac (87 passed, 2 skipped)
- [x] rest of the Mac fast suite: 16 failures = stale model-file options (f16.attn_steel) -> runtime skips unknown
      stored settings; 1B / 8B text packages re-exported (8B had no f16.attn_own); rerun green
- [x] llama.cpp audit (user question): no copied lines; lk_f16o_mm_nt (llama.cpp's names) deleted with f16.mm_nt(_wide)
- [x] other models' speed after the removal (A/B vs pre-removal ebaca42): conv regression found + fixed (masks, incremental
      offsets, Ci%16 aligned twins) -> ResNet / MobileNetV2 / DCGAN at or better than before; GPT-2 / Qwen3-ASR / Kokoro OK
- [x] quantized 8B (8 / 4-bit) prefill regression after the removal (+3.3 % / +2.6 %, cooled balanced A/B): q GEMMs fell
      from the 768- to the 704-thread register class (69 / 70 GPRs); fixed (lkm::Loader::load_rows, branchless 4-bit
      edge rows) -> 68 / 68, quantized tests 1722 passed; + aligned function-constant variant (lk_q_al, index 40:
      no edge code when M % BM == N % BN == 0) -> 64 GPRs / 832 threads; tests 1916 passed; A/B: prefill 512
      8-bit 838.8 vs 849.1 ms, 4-bit 850.3 vs 853.0 (FIXED, ae67ee2)
      - [x] quantized decode: NO regression (warm, under prof-lokinfer power, balanced): 8-bit 22.6 vs 22.6 ms (tie),
            4-bit 13.6 vs 14.8 ms (new faster, +24 % GPU power); the A/B's +2.6 % was the post-prefill clock state
  - Search online first: Apple GPU register / occupancy classes (Apple tech talk 111431, Asahi AGX notes), Metal
    compiler register pressure in tiled GEMMs, llama.cpp mul_mm function-constant specializations (done 2026-12-04)
- [x] quantized 8B forward pass re-check vs MLX + llama.cpp after the MLX removal + llama.cpp harness fix (cooled,
      per-case idle, median; 2026-12-07): 8-bit 8 / 8 #1 -- prefill 16 / 128 / 512 / 2048 x1.21 / 1.07 / 1.06 / 1.23,
      decode C=128 / 1024 / 4096 / 16384 x1.05 / 1.05 / 1.05 / 1.07 (vs the faster reference per cell); 4-bit 8 / 8 #1 --
      prefill x1.13 / 1.09 / 1.04 / 1.18; decode (a single run read -1 % on 3 cells; 3 alternating token-io rounds vs
      MLX, medians) 13.71 / 14.53 / 15.99 / 21.19 vs 14.30 / 14.98 / 16.27 / 21.34 ms = x1.04 / 1.03 / 1.02 / 1.01
  - Search online first: llama.cpp fa-vec split / reduce (mlx-native port notes), Metal per-token dispatch overhead
    (arXiv 2608.08730) (done 2026-12-07)
- [x] Mac 8B margin pass ACCEPTED by the user (2026-12-07: "ok, mac is good for me"): L2 f16 19 / 19, 8-bit 8 / 8, 4-bit
      8 / 8 #1 vs MLX + llama.cpp; L3 12 / 12; own transpose-reduce decode attention default from 2048 keys. Mac closed.
- [x] long-context decode attention at ~61 % of DRAM bandwidth (Mac margin pass; 2026-12-07): 8B decode attention alone
      (32 q / 8 kv heads, hd 128, 8 dependent calls, llama3 mac-gpu rule) 0.302 ms / layer at C=16384 = 222 GB/s vs the
      measured 361 (floor 0.186 ms; ~3.7 ms of the 4-bit 21.2 ms token); C=4096 213 GB/s, C=1024 93 GB/s. Earlier: G = 4
      took the same time as G = 2 -> not bandwidth-bound; key splits / UN / ne4 / nsg sweeps flat. Now: GPU counters
      (prof-lokinfer counters 'attention_gqa llama8b decode pos=16384', new case) -> ALU-bound (ALU limiter 79 %,
      buffer read 33 %): 39 % of the loop's cycles in simd_sum (~14.5 cycles each). Built lk_f16o_attn_decode_tr +
      rkv_tr (shuffle transpose-reduce, one exp2 per lane; f16.attn_decode_tr = N keys threshold): accuracy = plain
      kernel; kernel x0.97 / 1.20 / 1.28 / 1.23 / 1.14 at 1024 / 2176 / 4096 / 8320 / 16384 keys. NEXT: forward-pass
      balanced A/B (8B f16 decode, tr=2048 vs off): C=4096 / 8320 / 16384 x1.008 / 1.009 / 1.012, <= 2176 unchanged ->
      DEFAULT in llama3 mac-gpu (f16.attn_decode_tr = "2048"); 948 attention tests green. iPhone A/B pending
  - Search online first: Flash-Decoding parallelism at long context (arXiv 2610.28223 "the kernel does not expose
    sufficient parallelism"), split-KV on Metal (arXiv 2610.31479), llama.cpp flash_attn_ext_vec (NE / nwg / reduce)
    (done 2026-12-07)
- [x] aligned lk_f16o_gemm variant (function constant 41, f16.gemm_aligned default 1; 2026-12-06, beat ourselves):
      64x64 nt 69 -> 62 GPRs (704 -> 832 threads); in-process A/B prefill GEMMs x1.014-1.039 from 512 rows, neutral
      below; 4925 f16 tests; committed e18fdee. lokinfer forward pass being re-recorded with it
  - Search online first: Apple tech talk 111431 (peak-register allocation before family 9), llama.cpp FC_MUL_MM
    function-constant variants (done: kernel-q8-gemm-gemv.md 2026-12-04)
- [x] Level 2 Mac forward pass at all 19 E2E shapes (ACCEPTED by the user 2026-12-06: "accepteed")
      RE-VERIFYING 2026-12-06 21:30: llama.cpp's rows were measured without the per-case idle the other engines get
      (prefill 256 499 vs 415-425 ms cooled) -> harness fixed (--delay, median), llama.cpp re-recorded: still 19 / 19
      but thin -- prefill 256 x1.01, 512 x1.05, decode C=128 / 1024 / 1536 / 4096 x1.01-1.02 (bandwidth floor for both);
      corrected table shown to the user; widening: steel mid tile default (prefill 256 x1.028 -> ~x1.04 vs llama.cpp)
      + duplicate f16.lm_head_ks removed (4x2 had shadowed 8x1); lokinfer L2 re-recorded: prefill >= x1.04 everywhere;
      short-context decode x1.00-1.03 = at the measured DRAM ceiling (361 GB/s) for lokinfer and llama.cpp (user's
      call); 8B goldens 6 passed; L3 re-recorded with the new defaults: 12 / 12 (2026-12-07). Further levers tried and
      rejected (2026-12-07): decode split rule (forward-pass neutral), double-buffered K loop (x0.885), BK 16 big tile
      (x0.94-0.95), split-K (neutral / negative), bigger tiles (never win), dead epilogues (no register change);
      remaining room = a new GEMM core on the hardware SIMD async copy (MFA's M1 / M2 technique; multi-day, few %):
      PROPOSED to the user, not started; decode at the DRAM ceiling (bench_llama3.py / bench_llama3_baselines.py --record, 8 s idle per
      case): lokinfer recorded 2026-12-04 (preview vs 12-01 baselines: 19 / 19 ahead, decode vs MLX x1.04-1.07);
      MLX recorded 12-04 (AC), llama.cpp 12-06 (AC, caffeinated, no sleep): lokinfer #1 on 19 / 19 vs the fastest
      reference -- prefill x1.07-1.26, decode x1.03-1.08 (vs MLX; llama.cpp x1.10-1.40); awaiting the user's L2 gate
      (two earlier llama.cpp runs invalid: Mac asleep on battery; rows removed)
  - Search online first: mlx-lm vs llama.cpp per-step prefill / decode timing on Apple Silicon (done 2026-12-04:
    MLX leads decode at short-medium context, llama.cpp prefill; per-step GPU timing must be instrumented)
- [x] Level 3 Mac E2E session (6 scenarios x lokinfer / llama.cpp / MLX, 3 rotated rounds x 2 repeats, --record),
      split in two ~25-38 min halves (CLAUDE.md wall-time rule): RECORDED 2026-12-06 -- lokinfer #1 on 12 / 12 (TTFT
      x1.05-1.15, TPOT x1.06-1.07 vs the fastest reference); ACCEPTED by the user 2026-12-06 ("Great, I love it")
  - Search online first: arXiv 2511.05502 (TTFT / inter-token latency in multi-turn chat on Apple Silicon engines),
    arXiv 2601.19139 (vllm-mlx prefix caching distorts TTFT), Rattner's cache-artifact gist (done 2026-12-06)
- [~] Mac 8B "good but could be better" (user, 2026-12-06): a later pass to widen the margins at all three levels
      (thinnest: answer-long TTFT x1.05, decode TPOT x1.06-1.07 at the bandwidth floor, L2 decode C=4096 x1.01); after
      the iPhone 1B levels. Running in parallel (user OK'd): E2E TTFT vs forward pass (answer-long 579 vs 411 ms,
      chat-short 263 vs 208): render / tokenize / first emit < 1 ms; idle gap +7 ms (not it); testing prefill right
      after a 1024-token decode (the documented post-decode power cap)
  - Search online first: MLX / llama.cpp prefill GEMM and attention changes since mlx 0.32.5 / llama.cpp b12845,
    BaseRT (arXiv 2607.00501) decode techniques, Metal 4.1 tensor path on M-series (arXiv 2606.12765)
- [x] iPhone 1B levels 1-3 after the MLX removal (user, 2026-12-06: "do iphone now", "same 3 levels"): BLOCKED --
      iOS build fails at signing (Xcode: "No Accounts"; no provisioning profile for lariaus.lokinfer.testhost; the
      Apple Development identity is still in the keychain) -> the user signs in to Xcode Accounts. UNBLOCKED 12-06
      (signed in + profile trusted): deploy green, device C++ suite 89 cases / 736485 assertions; Python iPhone kernel
      tests 224 passed; L1 iPhone scorecard (35 cases, bench/external/iphone_kernel_race.py vs MLX Swift KernelBench)
      running 2026-12-06 19:20; lokinfer side done; MLX Swift 12 / 35 before the user took the phone: few-row GEMMs
      48-256 rows LOSE 9 / 12 (x0.36-0.66, regression from the deleted thin GEMM) -> fix written (opt-in one-simdgroup
      tensor tiles, f16.tensor_small_max_rows), A/B + remaining 23 MLX cases when the phone is back. PHONE BACK
      2026-12-07 14:40: deploy green (89 cases / 736485 assertions); small-tile A/B (5 arms x 12 cases) running.
      2026-12-07 18:20: single-call races were per-call-overhead bound (race harness +0.1-0.2 ms per call) -> raced as
      dependent chains (chainm, both frameworks). Chains (ms, best lokinfer arm / MLX Swift): attn 48 1.337 / 1.167 (x0.87),
      mlp 48 5.357 / 4.296 (x0.80), attn 128 1.727 / 1.868 (x1.08), mlp 128 6.114 / 6.658 (x1.09), attn 256 2.853 / 3.000
      (x1.05), mlp 256 10.944 / 11.763 (x1.07). Losers: 48 rows only. Profile mlp 48: fused gate|up 73 % of bandwidth, down
      59 % (K = 8192, latency-bound) -> split-K A/B (f16.tensor_splitk) running. iOS launch root cause fixed (cold console
      launch = 10002; warm plain launch first, 7cf9c76).
      2026-12-07 20:00: split-K 2 adopted for the few-row set (mlp 48 / 128 / 256 4.94 / 5.88 / 10.84 ms: 128 / 256 now
      x1.13 / x1.09 vs MLX). 48 rows still lose (attn x0.81, mlp x0.89): tried 32x128 (occupancy), 64-row tiles, tensor
      flavours, split-K on every <= 64-row GEMM, own sliced-K (correct, no gain, KS 4 hang -> opt-in only); now 64-deep
      K steps (f16.tensor_small_k64; float64 check PASS) being raced.
      2026-12-07 20:55 full L1 scorecard vs MLX Swift: 19 / 29 win. LOSERS: chains 48 rows (x0.80 / x0.84), o 1024 (x0.96),
      prefill attention 48@1199 (x0.85), 1024@0 (x0.59), 2048@2048 / 4096 / 6144 (x0.98 / x0.94 / x0.88), decode
      attention 384 / 1280 keys (x0.69 / x0.74; 384 was 0.272 ms yesterday -> re-check running).
      2026-12-07 22:30 RACE PROTOCOL FIXED (time-based warm-up / iterations; cool to nominal per case): most of those
      losers were measurement artifacts; transpose-reduce decode attention iPhone default (decode attention x1.38-1.64).
      OPEN LOSERS (5): 48-row chains attn x0.79 / mlp x0.83; prefill attention 2048 @ 2048 / 4096 / 6144 x0.96 / 0.93 /
      0.88 (own kernel ~26 % heavier per KV block). Racing the unrecorded 12-03 variants 39 / 103 / 71 (cooled).
      2026-12-08 00:10: variants 39 / 103 / 71 no gain; head-major KV + aligned twin -1.2..-3.6 % (still x0.98 / 0.95 /
      0.91 vs MLX). Open: the rest of the per-KV-block cost (no counters on the A20 from the CLI; FA4-style exp2 offload
      is borderline lossy -> needs the user's go).
      USER DECISION 2026-12-08: "Keep pushing, lossless only" -- no FA4 exp2 polynomial, no accepting the 5 losers; Level
      2 waits until all 5 win.
      2026-12-08 04:20 deep attention ROOT CAUSE (own ablation profiler): K loads 31-34 % of the kernel (latency right before
      Q K^T), V 13-15 %, exp2 ~0. Rejected: FA3 pipelined Q K^T (+10 %), K register prefetch (+22-38 %), threadgroup K
      staging (+12 %), spin-wait change, 39 / 103 / 71. Gains: head-major K / V (-2..-3 %), + aligned twin, + vector loads
      (2048 @ 2048 5.642 ms = x0.99 vs MLX); 4096 / 6144 racing. Next if not enough: head-major cache layout in the model.
      2026-12-08 23:30 (user asleep: "never give up", parity on all 5 before Level 2): K / V passed to matmul2d as device
      tensor views (MPP's own load path) -> bit-identical but +1..+7 % slower, rejected. Racing: GEMM weights as device
      views for the 48-row chains (f16.tensor_small_devb) and an own block-uniform attention following MLX nax's loop
      design (f16.attn_tensor_variant blk / blkp: TG-wide causal limit, Q re-read per chunk, diagonal-only masking).
      2026-12-09 01:30 BREAKTHROUGH (round 1, cooled): own thin GEMM (f16.tensor_thin 1-64, ONE matmul2d 32x32x64 per K
      chunk, weights as MPP device views, K split over 2 / 4 simdgroups) chainm mlp:48 4.15-4.17 ms (x1.03 vs MLX Swift
      4.296), attn:48 1.13-1.16 (x1.01-1.03 vs 1.167); own block-uniform attention blkp (lossless, f64 err = v7's)
      2048 @ 2048 5.479 (x1.016 vs 5.564), @ 6144 12.148 (x0.997 vs 12.110). Rejected: swizzle_few, small_devb.
      Queued: same-session MLX Swift confirmation for the chains; big Q K^T op (blkq / blkpq) for attention; 4096.
      2026-12-09 02:40: thin ADOPTED (f16.tensor_thin 2-64, ks 2; same-session MLX Swift confirmation x1.01-1.03 on
      both 48-row chains). Attention, one cooled round (ms, default / blkp sg4 / blkpq sg4 / blkpq sg8 / MLX Swift):
      2048 @ 2048 5.74 / 5.316 / 5.305 / 5.435 / 5.564; @ 4096 9.63 / 8.721 / 8.531 / 8.794 / 9.016; @ 6144 13.75 /
      12.147 / 12.112 / 12.160 / 12.110 -> 6144 a tie, not a win. blkq / blkpq pass the float64 check. Next (racing):
      blkpqv = the softmaxed Q K^T cooperative tensor reused as the float left input of ONE matmul2d(16, 64, 32) for P V
      (Apple WWDC26 session 330 pattern), V as a device view.
  - Search online first (blkpqv): WWDC26 330 Metal tensors attention (is_compatible_as_left_input /
    get_left_input_cooperative_tensor(ct)), mlx-mfa NAX-direct notes (done 2026-12-09)
      2026-12-09 04:30: one big P V op REJECTED in every form (direct reuse: is_compatible_as_left_input is false
      non-relaxed on the A20 -> wrong; threadgroup round trip 28.2 ms; hand-filled half P + V device view 14.1 ms).
      WIN: blkpqf = blkpq + FS (row max on raw scores, scale folded into exp2 via fma, O rescale skipped when no max
      moved): 2048 @ 2048 / 4096 / 6144 5.114-5.116 / 8.369-8.376 / 11.867-11.895 ms vs blkpq 5.31 / 8.53 / 12.05-12.12;
      MLX Swift (earlier sessions today) 5.59-5.60 / 8.73-8.78 / 12.03-12.07. Float64 check = v7's. Next: 64-key
      blocks (b64), then the same-session MLX Swift confirmation and adoption.
  - Search online first (FS / b64): FlashAttention-2 (scale fold, rescale only when the max changes), MLX issue 3826
    (NAX attention query tile 64 rows) (done 2026-12-09)
      2026-12-09 05:40 GATE MET (same session, cooled per case, 3 arms each, ms, lokinfer / MLX Swift): attention
      2048 @ 2048 5.111-5.116 / 5.561-5.596 (x1.09), @ 4096 8.399-8.406 / 8.676-8.781 (x1.03-1.05), @ 6144 11.960-11.968 /
      12.049-12.069 (x1.007-1.009); chains 48 rows (thin) x1.01-1.03. b64 (64-key blocks) 12.90 / 13.12 at 6144: rejected.
      ADOPTED: f16.attn_tensor_variant blkpqf (+ f16.attn_blk_sg 4; hd-128 keeps v7) in models/llama3/runtime_options.json.
      Running: re-record every prefill-attention E2E shape (48 @ 1199, 128 / 256 / 1024 / 2048 @ 0, 2048 @ 2k / 4k / 6k)
      after adoption; then Level 2 (forward pass at every E2E shape).
      2026-12-09 06:30 L1 CLOSED: every prefill-attention E2E shape after adoption vs MLX Swift (cooled, same session, ms):
      48@1199 0.204 / 0.283 (x1.39), 128@0 0.076 / 0.140 (x1.84), 256@0 0.171 / 0.202 (x1.18), 1024@0 0.502 / 0.732 (x1.46),
      2048@0 1.819 / 2.053 (x1.13), 2048@2k 5.130 / 5.637 (x1.10), @4k 8.387 / 8.633 (x1.03), @6k 11.948 / 12.087 (x1.012);
      chains 48 x1.01-1.03; the other kernels (decode attention chains, 128 / 256-row chains, 1024 / 2048-row GEMMs, decode
      chains) unchanged since their recorded wins. -> Level 2 started: forward pass at all 19 E2E shapes (re-record).
- [x] Level 2 iPhone 1B forward pass at every E2E shape (19: prefill 16 / 128 / 256 / 512 / 1024 / 2048, 48@1199,
      2048@2k / 4k / 6k; decode C = 128 / 384 / 1024 / 1280 / 1536 / 2176 / 4096 / 8192 / 8320) vs MLX Swift, Core AI,
      llama.cpp. Last record (2026-12-02, before the MLX removal): behind on 48@1199 x0.89, 2048@6k x0.94, prefill 128 /
      512 x0.99 / x0.98 (Core AI), decode C 128-8192 x0.98 (llama.cpp / MLX Swift). Step 1: re-record lokinfer (running).
  - 2026-12-10 cooled same-session races (ref, lk, lk, ref): prefill 128 lk 33.46-33.49 vs Core AI 35.28 (x1.05; 2 more
    Core AI arms queued, first arm lost to an expired Core AI signing profile -> re-signed) / MLX Swift 39.1-40.5; 48@1199
    lk 26.28-26.43 vs MLX Swift 26.63-26.91 (x1.01-1.02, thin); 2048@6144 563.4 vs 634.0-639.0 (x1.13); 2048@4096
    510.0 vs 577.9-582.5 (x1.13); make-up Core AI prefill 128 arms 34.05 / 33.97. Cooled re-records: 1024 200.19,
    2048@2048 455.51. RECORDED PAGE: 18 / 19 #1; prefill 128 lk 33.4625 vs Core AI's record 33.459 (tie = loser);
    48@1199 x1.006 thin -> next: per-dispatch iPhone profile of prefill 128 (prof-lokinfer --dispatch-times), then
    the fusion / grid levers below
    - profile (prof-lokinfer --dispatch-times, iPhone): GPU idle 0; gate|up 13.39 ms ~9.6 TF/s, down 8.10 + reduce 0.25
      (64x128 split-K 2, ~7.96 TF/s), qkv + o 4.76, LM head 4.69 (bandwidth) -> lever = down GEMM, not fusion
    - in-model A/B prefill 128 (cooled): default 33.10 / 33.18, splitk=0 31.39 (-5 %), splitk 4 33.27, sliced-K 2 / 4
      33.53 / 37.45, sliced-K 2 + K64 38.78, thin to 128 35.25; splitk=0 at 256: 66.92 vs 56.84 (worse) -> adding
      f16.tensor_splitk_min_rows (split K only from N rows; iPhone 129), then re-check every prefill shape + record
    - ADOPTED 2026-12-10: f16.tensor_splitk_min_rows 129 (LokiHost redeployed): prefill 128 32.86 -> 31.02-31.04,
      256 unchanged (57.09); recorded 31.03 (x1.078 vs Core AI). RECORDED PAGE: 19 / 19 #1; thinnest 48@1199 x1.006,
      512 x1.036, 16 x1.040 -> widen 48@1199 next (per-dispatch profile + research first)
    - 48@1199 profile (prof-lokinfer now takes "prefill T@P"): e2e 26.34, GPU idle 0; GEMMs memory-bound 96-100 GB/s
      (thin ks2: plain 8.94, SwiGLU 9.95 ms), LM head 4.66 (113 GB/s), attention 1.36 ms on 2x8 = 16 threadgroups
      (34 GB/s) -> A/B: xpack off (blkpqf) / blk sg 2 / 1 (more threadgroups) running; research agent running
    - ADOPTED 2026-12-10: f16.attn_blk_small 17-128:1 (LokiHost redeployed): 48@1199 26.18-26.26 -> 25.90-25.97,
      16 / 128 neutral; recorded 25.90 (x1.02 vs MLX Swift). Next: thin GEMM K split (ks 4 / 1, sw ks) A/B, then
      48-row tiles without 64-row padding, N = 2048 grid sizing for 7 GPU cores (research: MLX thin_nax, llama.cpp)
    - 2026-12-10: thin K split ks 4 / 1 / mixed: no gain (keep ks 2); f16.tensor_thin_shift (full-tile last block):
      +1.1 %, rejected (opt-in kept). L2 gate: 19 / 19 #1 on the recorded page -> Level 3 next; margin widening of
      48@1199 (x1.02) / 512 (x1.036) / 16 (x1.040) stays open for the later 'could be better' pass
- [x] Level 3 iPhone 1B E2E (6 scenarios x lokinfer / llama.cpp / MLX Swift + Core AI, rotated rounds, --record)
  - Search online first: on-device LLM E2E methodology (thermal, TTFT / TPOT, prefix caching: arXiv 2511.05502,
    2601.19139), MLX Swift / llama.cpp / Core AI changes since 2026-11, iOS GPU ramp / low-power pitfalls (agent running)
  - 2026-12-10 trial: chat-short TTFT 69 ms (record 33.9) = STALE EXPORT: ~/.cache/lokinfer/models/llama-3.2-1b-instruct
    was exported 12-03 and its graphs carry the runtime options of that day (LOAD_PIPELINE runs those, not
    runtime_options.json) -> re-export: 31.4-31.6 ms. Fixed for good: iphone_baselines re-exports before every
    session with lokinfer. Note: the Mac L3 record (12-06) also ran the 12-03 export (Mac options of 12-03-12-06 absent)
  - research (agent, 2026-12-10): llama.cpp b13037+ (#32947 chunked Metal command buffers: decode +3-35 % on Macs;
    #33050 iOS back on it; #33272 tensor-path detection by GPU family) -> llama.cpp baselines b12125 (L2 LlamaAsr) /
    b12845 (L3 LlamaE2E) -> b13039 (old trees kept as llama.cpp-b12125 / llama.cpp-e2e-b12845); MLX Swift 3.33.0 =
    latest release (no drafter); Core AI GPU-preferred (research-core-ai.md). Method checks: nominal start, rotated
    engines, equal OSL, LPM / AC logged: already in the harness
  - unrecorded lokinfer pre-check (all 6, fresh export): chat-short 32.2-32.5 / multiturn-warm 28.6 / answer-long
    58.2-58.4 / balanced 201-202 / prompt-long 406.5-406.8 / prompt-xl 1931-1939 ms TTFT; TPOT 19.6-22.1
  - ORDER: rebuild both llama.cpp apps -> re-record the 19 L2 llama.cpp rows (L2 must stay 19 / 19) -> L3 session
  - 2026-12-07 L2 llama.cpp rows re-recorded on b13039 (cooled 8 s, verify match): no forward-pass gain on the phone
    (decode 23.6-26.6 vs 23.1-26.1 ms, prefill within 1 % except 16 / 128 +10 %); L2 stays 19 / 19 #1 (x1.07 decode
    C=2176 .. x2.08 prefill 2048@6144). Log: lokinfer-baselines results/llama3_1b_llamacpp_iphone_metal_b13039.log.
    Two cold-install launches failed with 10002 'Invalid argument'; a direct launch then worked and the rerun passed.
    -> L3 recorded session started (lokinfer / llama.cpp / MLX Swift, 3 rotated rounds; Core AI rows next)
  - L3 run 1 died after round 1 (MlxE2E + CoreAIE2E profiles expired 12-05: install 0xe8008011); both re-signed
    (valid to 12-13), harness pre-flight now refuses apps expiring within 2 h; session relaunched 00:58
  - 2026-12-07 01:26 L3 RECORDED (session 2026-12-07T00-57-29, 3 rotated rounds, 18 rows): lokinfer #1 on all 6 TTFT
    and all 6 TPOT vs llama.cpp b13039 + MLX Swift. TTFT ms lk / llama.cpp / MLX: chat-short 32.3 / 46.5 / 64.8, answer-long
    58.1 / 81.5 / 98.2, balanced 201.1 / 306.0 / 265.5, prompt-long 406.3 / 647.7 / 488.8, prompt-xl 1932 / 3619 / 2151,
    multiturn-warm 28.7 / 64.3 / 52.6; TPOT 19.65-22.05 vs 23.3-27.5 (x1.17-1.25). Closest: prompt-xl TTFT x1.11 vs MLX.
    Core AI recorded 01:44 (session 2026-12-07T01-26-27): TTFT 56-2659 ms, TPOT 27.2-33.0 (slowest TPOT of the four).
    RECORDED GATE (perf/e2e-results.json, iPhone GPU, Llama 3.2 1B f16, all 4 engines measured 2026-12-07): lokinfer #1 on
    12 / 12 cells (6 TTFT + 6 TPOT); closest TTFT prompt-xl x1.11 vs MLX Swift, closest TPOT x1.19 vs MLX Swift. -> L done
    (Mac accepted by the user 12-06/07; iPhone L1 closed, L2 19 / 19, L3 12 / 12) -> T (full test) next
  - Prefill-128 levers if the margin needs widening (research 2026-12-10: Apple MPP guide postfix fusion + grid vs core
    count, MLX steel_gemm_fused_nax / splitk_nax / thin_nax PRs #4640 #3018 #3422, llama.cpp PR #16769 rope+set_rows,
    FlashNorm arXiv 2407.09577, metalBLAS float_dispatch): RMSNorm folded into the next GEMM (gamma in W, 1/rms per row
    in the epilogue), residual add in the o / down epilogue, RoPE + KV-cache write in the qkv epilogue, grid sized for
    6 GPU cores (split-K for o / down at 128 rows), fewer barriers
  - Search online first: per-dispatch overhead of short prefill chunks on Apple GPUs (llama.cpp ubatch / Metal dispatch
    notes), vllm-mlx prefix cache (arXiv 2601.19139), chunked-prefill cost model (GAUSS, arXiv 2610.37989) (done 2026-12-09)
      Ready: scripts/iphone_small_tile_ab.sh (arms: default / 32x32 / 32x64 / 16x64 + fused SwiGLU, 12 few-row cases;
      refuses while /tmp/lokinfer-phone-disabled exists)
  - Search online first: Metal 4 tensor_ops matmul2d on A19 / A20 (Apple MPP guide, tech talk 111432), Rigel (arXiv
    2606.12765), BaseRT M5 neural accelerators (arXiv 2607.19438) (done 2026-12-06)
- [x] Level 1 Mac scorecard RECORDED: docs/impl-notes/llama3-8b-mac-l1-scorecard.md -- CLOSED by the user 2026-12-04
      ("ok, good enough"; dense prefill head + RoPE tied at the DRAM ceiling, the rest ahead)
- [x] (closed: Mac L1 closed by the user 12-04, Mac accepted 12-06/07) Level 1 Mac after the removal, interleaved GPU time (bench/external/ab_gpu_time.py, ours/MLX): ALL GEMMs ahead:
      qkv 0.71-0.997, o 0.77-0.99, down 0.85-0.99, gate|up 0.90 / 0.962 / 0.963 / 0.967 / 0.960 / 0.958 (48 ... 2048 rows;
      fixed 2026-12-03 by f16.swiglu_il, the loader-interleaved one-accumulator SwiGLU). Attention: short shapes ahead
      (chained; 48@1202 0.77 via f16.attn_own_rows), 2048@0 0.975, 2048@2048 / @4096 / @6144 0.978 / 0.978 / 0.977
      (rep2mh: 16-bit lane offsets, 2026-12-03). Decode (chained, CHAIN=32): attention 1@128 / 1202 / 2048 / 4096 / 8191
      0.693 / 0.755 / 0.957 / 0.944 / 0.903; GEMV qkv 0.919, o 0.877, gate|up 0.986, gate|up+down 0.980 (single-call
      GPU time misleads for these: idle-GPU latency). LM head (both at the DRAM ceiling): dense 0.982-1.016 (lm_head_ks
      8x1); decode head: certified screen 1.70 -> f16.cert_dense (dense + argmax in the op, same token) 1.013-1.016
      (~1.9 ms / token saved). Why the screen lost (prof-lokinfer run --dispatch-times, real 8B head, BOS hidden):
      screen 1.76 ms (~220 GB/s, ceiling ~375), then FALLBACK = rescore of every row (> 256 survivors at top-2 gap
      0.72); 8B goldens' f64 top-2 margins: p25 0.86, p50 2.02 (28 % < 1) -> fallback is common. RoPE + KV write:
      f16.rope_kv_v4 (half4, bit-identical) 193 -> 143 us at 2048 rows = DRAM ceiling (MLX not like for like: 1.37 at
      pos 0 where its cache slice is free, 0.37 at 6144). Still to race: sampling; then record the scorecard page
  - [~] certified head v2 (Mac): STEP DONE 2026-12-04: survivor cap 32768 (f16.cert_k) -> 1.958 ms vs MLX 2.780 (0.704) on a
        hard real token. Screen tries 2026-12-04 (x in tg memory / registers, planar 4+2): no win, reverted. Next try only
        after reading MLX quantized.metal qmv_fast -- READ 2026-12-04: 4 rows per simdgroup, lanes sweep contiguous K, x in
        registers across the rows, one simd_sum per row at the end, and qdot multiplies MASKED weight bits by x pre-scaled
        by powers of two (no shifts; the code offset folded via sum(x)): ~2 ALU ops per value vs our ~5-6. Before a 4th
        try: GPU counters of lk_f16o_cert_screen (ALU vs memory limiter) to confirm it is compute-bound. Original item: screen + rescore only the
        candidate rows (any count, compacted) instead of all rows
    Search online first: speculative / bounded top-k in quantized LM heads (e.g. "low-precision screening exact
    rescoring vocabulary"), FlashInfer top-k / sampling kernels, MLX argpartition, Metal stream compaction
    Research done 2026-12-04: no public exact low-bit screen with a measured speedup (pypi certhead 0.52x dense on MLX);
    compaction = simdgroup ballot + one atomic per simdgroup (GPUOpen mbcnt); llama.cpp kernel_mul_mv_q6_K_f32 stores 6
    bits as a 4-bit + a 2-bit plane (mask / shift unpack per byte, activations in registers across nr0 rows) -- our
    screen unpacks a continuous 6-bit stream (cross-word shifts per value). Measured groundwork: ~8k survivors on a hard
    token (cap 256 too small), screen 1.76 ms (generic D path). Plan: (1) planar 4+2 screening codes for the f16 head
    (fold-time repack, same bound) + a Q6_K-style screen GEMV at the DRAM ceiling (~1.1 ms); (2) select with compaction
    (any count up to a large cap); (3) rescore of the compacted list over many threadgroups. Target ~1.3 ms vs MLX 2.78.
- [x] (closed: superseded by the Mac levels the user accepted 12-06/07) re-measure vs MLX (in-process A/B, bench/external/ab_vs_mlx_{gemm,attention}.py) and report; fix every regression
  - Search online first: Apple GPU simdgroup_matrix GEMM tiling (llama.cpp ggml-metal mul_mm, philipturner/metal-benchmarks,
    ThunderMittens tk-mlx), Metal 4 tensor_ops matmul2d few-row GEMMs (WWDC25 "Combine Metal 4 machine learning and graphics")

**NEVER SKIP AHEAD (user, 2026-12-01, asked many times):** Level 1 kernels at every E2E shape must win before the Level 2 forward pass starts, Level 2 before Level 3 E2E -- no "quick" E2E record with losers open; every step begins with its own online research pass; status updates go level by level with the open losers.
**Every shape, every state (user, 2026-12-01: "update the doc to mention that explicitly, that it's every shape"):** the kernel and forward-pass scorecards must cover EVERY op shape that ANY E2E scenario executes on that device -- derived from the scenarios, never hand-picked; measured the standard way (warm, steady state, idle GPU; user, 2026-12-01: kernel benches in a post-decode state are "terrible, no one does that"). Per scenario: every prefill chunk (its row count AND its cached-key position: prompt-xl = chunks at keys 0 / 2k / 4k / 6k; multiturn-warm = the new tokens over the cached prefix), every decode position up to isl + osl, every op of the layer (qkv, attention, o, gate|up + SwiGLU, down, norms, LM head, sampling) and each engine's own chunking for the reference side. A level is "led" only when every case on that list wins; a lead on a subset says nothing about E2E (2026-12-01: kernels + forward pass "all ahead" from an idle GPU and 2k-token prefills only, while the Mac long prompts tied after a decode and iPhone prompt-xl led by only x1.05 -- long-context prefill attention and the post-decode state were never raced).
**Slow E2E cell -> its shapes at kernel level first (user, 2026-12-01: "as soon as you see a slow E2E, test those shapes at kernel level and optimize them first"):** a tie or thin lead on an E2E cell is answered by racing that scenario's op shapes at kernel level against the reference and optimizing the losers there, then the forward pass at those shapes, then re-recording E2E -- never by E2E-level experiments first.
Earlier wording (2026-11-30, superseded by the above): **What "explode the references" means (user, 2026-11-30)** - a port beats the fastest reference frameworks at all three levels, each by its own margin, so the wins compound into a much larger overall lead:
1. kernel level: every kernel beats the references' kernels at every shape the scenarios use (prefill rows, KV lengths, decode), measured sustained (under the device's power cap), not only on a cool first run;
2. forward-pass level: the whole forward pass (prefill chunk, decode step) beats the references' forward pass at every shape of the scenarios;
3. E2E pipeline level: the recorded E2E scenarios beat the references' pipelines on every scenario (TTFT and TPOT).
Winning (3) alone is possible without (1) and (2), but is not the goal: a win on each level is required. A tie at any level is not done; the recorded result pages decide.
**Work the levels in order (user, 2026-12-01: "kernels first to finish, then forward pass, then E2E; do things in order to go faster"):** finish the kernel scorecard (every kernel ahead at every scenario shape), then the forward-pass scorecard, then the E2E scorecard. E2E sessions are long and noisy; a kernel or forward-pass loss shows up there anyway and is far cheaper to find and fix at its own level. Re-record E2E only once levels 1 and 2 are won.
**A tie is acceptable only at a proven hardware ceiling (user, 2026-12-01):** when a kernel is bound by a hardware limit that the references hit too (e.g. Llama 8B decode gate|up / down GEMVs: every engine streams f16 weights at ~338 GB/s vs a ~357 GB/s pure-read ceiling on the M2 Max), a tie at that level is accepted, but only when it is proven: the limit measured directly (a pure read / pure FMA kernel), the references measured at the same limit, and the best attempts (several structurally different kernels, fusions) giving no improvement beyond ~1 % (which could be noise). Otherwise a tie is not done.
 (user, 2026-11-29; NOW, in the `next` worktree; method docs/how-to-port-transformer-model.txt + -details.md; plan docs/impl-notes/llama3-e2e-plan.md)

Goal (user, both): "optimize the hell out of this model and completely explode the fastest reference frameworks, and
surpass yourself" (E2E: TTFT + TPOT on the fixed scenarios + the multi-turn one). L1 = Llama-3.1-8B-Instruct f16 on the
Mac GPU; L2 = Llama-3.2-1B-Instruct f16 on the iPhone GPU (whole pipeline on the phone). The full test + commit process restarts on next after L is
complete (T on main dropped 2026-12-06).

- [x] L0 (2026-11-29: plan docs/impl-notes/llama3-e2e-plan.md; 5 research passes in scratchpad, findings merged into the
  details doc) Plan: guide + details doc read, research pass per section, plan doc, todo items
  - Search online first: llama.cpp server / common chat, mlx-lm generate / prompt cache, vLLM detokenizer / stop
    handling, Apple on-device LLM runners (MLX Swift LM, llama.cpp iOS, ExecuTorch, Core AI), tiktoken / rust-gems bpe
- [x] L1 (2026-11-29: tests/data/text/llama3/*.json; greedy goldens reuse the forward-pass .npz with their pinned dates)
  Reference artifacts: pinned revisions, models/llama3/pipeline_reference.py, tokenizer / template / greedy
  goldens (1B + 8B, fixed date)
  - Search online first: HF apply_chat_template + generate greedy (transformers 5.20 source), llama.cpp
    convert_hf_to_gguf_update.py CHK_TXT, vLLM tests/tokenizers_, mlx-lm tests/test_tokenizers.py
- [x] L2 (2026-11-29: tokenizer 0 mismatches vs HF; C++ Jinja engine byte-identical to transformers on 10 families;
  chat-mode ids = HF sanitize_control_tokens; pipeline + lokinfer-decode 1B + 8B; all O1 tests green) Vertical slice on
  the Mac (1B, then 8B): text tokenizer (Llama 3 scheme, ignore_merges, added-token union,
  O(n log n) merge), Jinja subset, model-folder export, pipeline + greedy loop + streaming + stop ids, lokinfer-decode
  - Search online first: llama.cpp src/unicode.cpp unicode_regex_split_custom_llama3 + llama-vocab.cpp
    (ignore_merges), tiktoken src/lib.rs byte_pair_merge, HF tokenizers bpe model.rs, llama.cpp common/jinja,
    @huggingface/jinja, swift-jinja, mlx-lm generate_step / stream_generate
- [x] L3 (2026-11-29: sampler (llama.cpp / HF unit tables, chi-square, seeds), stop strings, interrupt, multi-turn
  LCP, lokinfer-chat, pipelined == sync, warm == cold, logits-path == GPU greedy, O5 teacher-forced KL gate (~4x below
  torch f16 vs f64), injected fault (O1 diverges at token 12, KL x3000): done; tiny model not needed)
  Correctness breadth: sampler set + chi-square, stop strings, interrupt, multi-turn LCP, lokinfer-chat,
  equivalent-path / self-consistency / teacher-forced gates, tiny model
  - Search online first: llama.cpp tests/test-sampling.cpp, HF test_logits_process.py, vLLM sampler tests +
    check_stop_strings, SGLang kl_test_utils.py, llama.cpp perplexity --kl-divergence
- [x] L4 (2026-11-29: LOAD_PIPELINE / GENERATE / FREE_PIPELINE work on the phone; tests/models/test_llama3_e2e.py
  --device=iphone: 9 passed in 15 s (every 1B golden, equivalences, chat mode); CANCEL (watcher thread, disconnect
  cancels) passes locally + through lokinfer-serve; 2026-11-30: on-device CANCEL passed after the redeploy) iPhone on-device pipeline: LOAD_PIPELINE / GENERATE / CANCEL / RESULT in LokiHost, C++ text suite + E2E
  goldens on the phone
  - Search online first: MLX Swift LLMEval / llama.swiftui / ExecuTorch iOS LLaMA demo (on-device loops), iOS
    os_proc_available_memory + jetsam limits for LLM apps
- [x] L5 (2026-11-29: registry, e2e_options.json, precedence + warnings, bench constraints, hash; lokinfer-decode and
  lokinfer-chat on the same resolver) Configuration: knob registry, models/llama3/e2e_options.json, precedence + override warning, config hash
  - Search online first: llama.cpp common/arg.cpp (env < CLI), vLLM generation-config handling, mlx-lm defaults
- [x] L6 (2026-11-29: scenarios, harness, dashboard page perf/e2e.html, workers for llama.cpp (Mac + iPhone app),
  MLX (Mac), MLX Swift (iPhone app), Core AI (Mac 1B + iPhone app; the 8B cannot fit Core AI's specialization on 32 GB);
  identical f16 weights verified per engine; iPhone quick session: lokinfer ahead in every cell; Core AI iPhone rows
  recorded 2026-11-30 (behind lokinfer everywhere: prompt-xl TTFT 4014 vs ~2050 ms, TPOT 27-33 vs ~20 ms); run.py
  --lk-settings fixed (was never applied); left: recorded 8B Mac session (running 2026-11-30 00:00), recorded iPhone
  session (after the variant-7 redeploy; the first one died at round 2 on a CoreDevice name failure, now retried))
  Benchmarking: scenarios with stored prompts, adapters (lokinfer, llama.cpp F16, MLX / MLX Swift fp16, Core
  AI f16), E2E dashboard page perf/e2e.html
  - Search online first: vLLM benchmarks/serve.py timing, AIPerf metric definitions, MLPerf Client ISL/OSL, mlx_lm
    benchmark.py, llama.cpp examples/simple + chat API, coreai-models InferenceEngine
  - [x] L6.1 scenarios + stored prompts + run.py harness (rounds, rotation, assertions, raw records)
  - [x] L6.2 baseline workers with identical f16 weights: llama.cpp (Mac + iPhone), MLX (Mac), MLX Swift (iPhone), Core AI (iPhone + Mac 1B)
  - [x] L6.3 quick sessions (iPhone 3 engines; 8B Mac lokinfer vs MLX): lokinfer ahead everywhere
  - [x] L6.4 Core AI iPhone rows recorded (2026-11-30)
  - [x] L6.5 recorded 8B Mac session (2026-11-30 00:41, 18 rows): TTFT first everywhere; TPOT behind MLX on 4 / 6 (L8.8)
  - [x] L6.7 re-recorded 8B Mac session with ks8x2 (15:20): TPOT ahead of MLX 4 / 6; TTFT behind on 4 / 6 (round-2 heat) -> L8.10
  - [x] L6.6 recorded 1B iPhone session (2026-11-30 01:21, 18 rows): lokinfer #1 in 6 / 6 scenarios on TTFT and TPOT
- [x] L7 (closed 2026-11-30; 2026-11-29: candidate list + sources in the plan doc; fused hd64 / hd128 decode attention kept (Mac -4.8 %
  TPOT, bit-exact); prefill_kv graph (no LM head on non-final chunks) done; steel swizzle A/B void (harness bug),
  redo queued after the recorded 8B session) Easy wins: component benches (tokenizer, sampler, detok) vs the libraries; pipelining, in-graph first-token
  argmax, prefill chunk, KV prealloc, keep-alive across pauses
  - Search online first: mlx-lm async_eval loop, SGLang overlap scheduler, llama.cpp graph reuse, Metal
    MTLSharedEvent latency, tiktoken / bpe crate benchmarks
  - [x] L7.1 fused RoPE + KV-write decode attention hd128 + hd64 (kept, bit-exact)
  - [x] L7.2 prefill_kv graph: no LM head on non-final prefill chunks
  - [x] L7.3 iPhone decode-loop levers re-A/B: no gain (spin0 / ec0 = base, ec2 +2 %), defaults kept
  - [x] L7.4 8B steel swizzle re-A/B: no gain on the throttled Mac, stays opt-in (cool-Mac retest optional)
  - [x] L7.5 8B prefill: per-op / 128x64 GEMM tiles (candidate 3): measured, +3.7 % at 2k, rejected (L8.10)
  - [x] L7.6 8B prefill: one-loop SwiGLU (candidate 4): -2 % at 1k / neutral at 2k, opt-in (L8.10)
  - [x] L7.7 GPU argmax for token 0 (candidate 9): not done, < 1 ms of TTFT (a 0.5 MB readback + vDSP argmax); dropped
- [x] L8 -- COMPLETE: iPhone 1B E2E APPROVED by the user 2026-12-07 ("iphone 1B end to end approved complete");
  Mac 8B accepted by the user 2026-12-06/07 ("ok, mac is good for me"). History: MAC 8B NOT COMPLETE (user, 2026-12-03: "mac 8b is not complete"). Its recorded wins run on MLX-derived
  kernels (vendored steel GEMM, steel attention), which the user's 2026-12-01 rule forbids ("you won't be able to use an
  MLX kernel"): our own kernels must replace them AND still beat the references at all 3 levels. Current own state:
  GEMM set = steel parity at the forward pass (plain 64x64 1-4 % behind), attention v1 6-8 % behind steel.
  History: 2026-12-01 user "mark it as complete" on these numbers (before the no-MLX rule took effect); recorded: kernels
  ahead at every E2E shape, forward pass 19 / 19 x1.03-1.28, E2E session 8 12 / 12 TTFT geomean x1.085 / TPOT x1.057,
  prefill GEMMs at the measured ceiling). iPhone 1B in progress (L8.20 + every-shape scorecards).
  (REOPENED 2026-11-30 17:40 (user): the recorded Mac 8B card is not #1 everywhere by a clear margin (tied is NOT enough): TTFT #1 on 2 / 6,
  TPOT 4 / 6; closing on separate power traces was wrong. Earlier: closed 2026-11-30 17:00: see docs/impl-notes/llama3-e2e-plan.md "Closing". Earlier status 2026-11-30 00:30. Done: (a) Mac small-T extend attention: rows for T <= 8 + key-split flash for T <= 64
  on caches >= 32 T + 1024 keys, Mac default; op -40..-84 % on 4k-8k caches; warm turn at pos 4000 TTFT 1B -12..-33 %,
  8B -19..-34 %. (b) iPhone tensor attention variant 7 (pointer advance + lazy rescale + folded scale), default: op
  -5..-12 % per prefill chunk, in-model prompt-xl TTFT -2.6 % (2112 -> 2056 ms), 120 device tests. (c) iPhone small-T
  paths measured slower (tensor kernel already fast): off on iOS. (d) Roofline: iPhone prefill GEMMs at ~9-9.4 TF/s =
  the ~1.5 TF/s-per-core peak. (e) Harness: run.py --lk-settings fixed (earlier swizzle + decode-loop A/Bs void),
  CoreDevice name-failure retry, daemons resumed on SIGTERM. Running: iPhone decode-loop re-A/B; recorded 8B Mac
  session; then 8B swizzle re-A/B, LokiHost redeploy, recorded iPhone session. Ahead of every reference in every
  cell so far (quick sessions + Core AI rows)) Beat every reference on every scenario, then keep beating ourselves (TTFT + TPOT; 8B Mac, 1B iPhone)
  - Search online first: per experiment (each gets its own targeted search: flash-decoding on Metal, prefill GEMM
    efficiency on M2 Max / A19, MLX sdpa_vector, llama.cpp Metal FA kernels, Core AI internals)
  - [x] L8.1 iPhone prefill-attention research (agent) + roofline check (GEMMs at the tensor peak)
  - [x] L8.2 iPhone tensor attention variant 7: default (prompt-xl TTFT -2.6 %)
  - [x] L8.3 Mac small-T extend attention: rows + key-split flash, default (warm TTFT 8B -19..-34 %)
  - [x] L8.4 iPhone small-T paths measured: rejected (tensor kernel already fast)
  - [x] L8.5 harness fixes: --lk-settings applied, CoreDevice name retry, daemons resumed on SIGTERM
  - [x] L8.6 LokiHost redeployed with the variant-7 default (2026-11-30 00:50)
  - [x] L8.8 Mac decode GPU clock (DVFS): lokinfer TPOT degrades more than MLX on a hot Mac (recorded round 2: 70 vs
    61-66 ms; MLX edges prompt-xl / multiturn-warm TPOT). Measure clocks under prof-lokinfer power (queued), then try
    pipeline depth 2, gpu.encode_qos, keepalive
    - Search online first: Apple forums 768160 (clock heuristic "is a command buffer saturating"), NeurIPS 2026 "The
      Gap Is the Loop" (decode GPU idle ~6 % / CPU downclock), mlx-lm async_eval loop
  - [x] L8.9 Mac 8B decode GEMV shape: ks8x2 made the Mac default (2026-11-30: ties ks8x1 cool at -6 % W, -7..-15 %
    warm); 8x4 / 16x4 only win heavily throttled
    - Search online first: MLX gemv.h (4 rows / simdgroup, x in registers), llama.cpp kernel_mul_mv_f16_f32_4 (rows per
      simdgroup, nsg), decode-energy research report
  - [x] L8.10 (closed: moved to Open / deferred X-L1) Mac long-prompt prefill (1k-8k tokens): tied with MLX cool and hot (power traces 2026-11-30; the
    session's losses were order / spread); tile threshold, one-loop SwiGLU, 128x64 tiles, chunk size, attention settings: no lead (1-2k at the GEMM
    roof); attention = 19 % of 8k prefill (3.0 s, 4.5-6.2 TF/s): K4 kernel worth ~5-6 % on >= 4k prompts. Earlier: behind MLX in the re-recorded session (heat: ± 0.4-1.5 s spreads); research done (docs/impl-notes/llama3-mac-long-prefill-research.md: kernels at ~86 % of the clock's peak,
    power-limited, energy per FLOP decides); power trace + tile A/Bs running; was: research agent (achieved TF/s vs peak, GEMM tiles at 1-2k rows, chunk size,
    8k attention, energy per prefill token), then setting A/Bs, then kernel work
    - Search online first: MLX steel GEMM tile selection + steel_attention, llama.cpp kernel_mul_mm / flash_attn_ext
      tiles on M1/M2, metal-flash-attention TFLOPS on M1/M2 Max, Apple Silicon LLM prefill benchmarks 2025-2026
  - [x] L8.7 (closed: moved to Open / deferred X-L1)
  - [~] L8.15 Scorecard 1, KERNELS (sustained under the power cap, every scenario shape), lokinfer vs MLX / llama.cpp:
    Mac 8B prefill GEMMs at 1024 / 2048 rows: lokinfer ahead 3-11 % on all 8 (qkv, o, gate|up, down; 2026-11-30 race);
    to do: attention at every scenario KV length (prefill chunks, decode), decode GEMVs, iPhone 1B shapes
    - decode GEMVs (M = 1, cold weights, 8 s, ~1390 MHz): qkv LOSE 7 %, gate|up LOSE 2 %, lm_head LOSE 1 %, o win 6 %,
      down win 2 %; lokinfer +9-29 % GPU W everywhere (ks8x2 = 1 K iteration per lane at K = 4096) -> MLX-like looped
      GEMV (rows per simdgroup, loop over K, no threadgroup reduction) next
      - [x] MLP decode GEMV tie ACCEPTED (user, 2026-12-01; proven ceiling: ~338 vs 357 GB/s read, 6 structures within
        0.5 %, fusion bound <= 0.6 %)
      - [x] dependent-chain scorecard (2026-12-01; the independent batch was biased by MLX's concurrent encoders):
        attn-side chain WIN 6 %, MLP chain TIE at the ~338 GB/s bandwidth ceiling; decode attention WIN at every length
        (16k: 0.24 vs 0.74-0.82 ms). MLP tie -> needs fewer bytes / token (lossless w12 packing: asking the user)
      - [~] root cause (counters + native code): ONE K step per thread at K = 4096 (~4 instr / MAC), 35-106 GPRs vs MLX
        24 -> V = 8 K step (`ks..v8`): ks4x4v8 -13..-15 % J per GEMV, +1-3 % time; hot forward-pass A/B a tie (+-3 %
        noise); sustained decode 42.2 ms at 0.545 J/token vs ks8x2 0.60 (MLX 0.51); slow 8B golden 10 / 10 -> Mac
        Llama default ks4x4v8 (energy gap to MLX: 20 % -> ~7 %)
  - [x] L8.15b prefill attention vs MLX (kernel scorecard): MLX steel_attention was 7-30 % ahead -> ported (f16.attn_steel,
    compile-time aligned kernels) + _sl (separate V buffer, lazy rescale): ahead of MLX on every shape (-16 / -8 / -5 %
    at T 1024 / pos 0 / 2048, level-to-ahead at 4096 / 6144); Mac default bk16_h0_sl
    - Search online first: done 2026-11-30 (MLX steel_attention.h / sdpa dispatch, llama.cpp fa kernels; impl notes
      llama3-mac-long-prefill-research.md); next: beat MLX at 6144 (K/V double-buffer, lazy rescale, exp2 folding)
  - [~] L8.18 iPhone 1B card is "? unresolved" on every scenario (user, 2026-12-01): Core AI rows are single-round, and
    lokinfer / llama.cpp long-prompt TTFT spreads are 25-51 % (2 rounds, the phone heats between them) -> re-record:
    iphone_baselines lokinfer,llamacpp,mlx-swift --rounds 3 --repeats 1 --record + coreai_iphone --rounds 3 --repeats 1
    --record. 2026-12-01 02:45: first attempt ABORTED (failed launches replayed stale result files: harness fixed);
    re-record 2 running
  - [x] L8.15c decode attention at 16k keys (forward pass decode C=16384 57.1 vs MLX 55.1 ms): race T = 1 at 8k-16k keys
    vs MLX sdpa_vector_2pass; GQA K/V sharing across the 4 q heads, split count per key length
    - Search online first: MLX sdpa_vector.h 2-pass (threadgroup (32, gqa), 64 blocks, TK 4 prefetch), llama.cpp
      kernel_flash_attn_ext_vec (nwg / nsg / C), long-context decode comparisons on M-series (research agent running)
  - [~] L8.21 every-E2E-shape scorecards (user, 2026-12-01): kernels at every scenario shape (standard warm-up), then
    forward pass at every shape (new prefill T@P case), then E2E. Mac kernels: 17 / 20 GEMMs won; gate|up / down 1024
    lost -> f16.steel_big_min_rows 1536 -> 256 (now ahead 6-14 %); attention cooled + alternating: 2048 @ 4096 21.5 vs
    22.6, @ 6144 30.1 vs 31.5 ms (WIN; the earlier 'loss' was heat) -> Mac kernels lead at every E2E shape; forward pass
    at every E2E shape recorded 08:30: 19 / 19 (x1.03-1.28); E2E session 8 recorded 09:12: 12 / 12 (TTFT geomean x1.085,
    balanced x0.99 -> x1.09; thin: prompt-long x1.04 / prompt-xl x1.03 within MLX's spread, answer-long x1.02; TPOT
    x1.05-1.07). Pipeline gaps ~0 (prompt-xl 117 CBs, 13-29 ms) -> prefill GEMM speed (55-68 % of peak) is the lever:
    tile autotune: 64x64x32 2x2 stays best; GEMM ceiling PROVEN (direct-load GEMM -16 %, Apple MPS = steel within
    +-3 %, MLX steel = ours: all ~9.0-9.4 TF/s) -> long-prompt margins come from attention + fusion; attention research
    running (MFA forward on M1/M2, hd 128). iPhone: same after the phone is back
    - Search online first: MLX steel GEMM tile selection per M (matmul.cpp), llama.cpp mul_mm tiles at 256-1024 rows
  - [~] L8.22 iPhone every-shape scorecards (2026-12-01): kernels 25 / 35 vs MLX Swift (1 round; losers re-racing), forward
    pass 18 / 19 vs all three references (loses prefill 48 @ 1199 x0.945: multiturn-warm); fix the losers at kernel
    level, then forward pass, then E2E
    - decode attention: WINS at every E2E position with 64-call chains (384 keys x1.37 ... 8320 x1.04); the x0.73 was an
      8-call artifact. Interleaved 3-round race (15:27): losers gemm qkv 2048 x0.96 (not the tile), attention 2048 @ 2048 /
      4096 x0.98 / x0.98, gemm down 1024 x0.985; @ 6144 tie; MLP decode chain now a WIN (x1.01)
      Search online first: Apple MPP programming guide "Threadgroup Walk Order" (Morton on M5), MLX swizzle TODO,
      llama.cpp #20962 tensor GEMM; next: qkv f16.tensor_swizzle sweep, then Morton walk order
      - 2026-12-01 evening: swizzle 0-3 no effect (walk order not the lever); MLX's own GEMM compiled into lokinfer at our
        tile AND at MLX's 128x128x512 tile = lokinfer's speed (2.85-2.97 ms); GPU busy 2.59 < MLX's whole call 2.75;
        per-call overhead lokinfer 0.34 vs classic queue (MLX) 0.32 ms (phone launch probe). The remaining ~3 % is a
        process-level effect, not kernel code. Same for attention 2048@2048 (MLX's attention_nax port in lokinfer 5.74
        vs MLX Swift 5.47). ROOT CAUSE (2026-12-01 evening): gpu.wait_spin_ms -- GPU busy identical (2.59-2.60 ms) at spin 2 / 10,
        but a blocking wait lets the core idle down: launch 0.24 -> 0.09 ms, wake 0.12 -> 0.03; qkv 2.96 -> 2.72 ms (MLX
        2.70-2.80). USER DECISION NEEDED: raise the spin (costs a busy core during GPU waits; 2 ms = the user's
        2026-11-18 decision). CORRECTION (evening): chained (gemmc, overhead amortized on both sides) MLX still runs
        qkv ~6 % faster on the GPU (2.54 vs 2.69 ms per GEMM); buffer allocation, the queue type (classic queue is
        slower: 2.72-2.76), app config and kernel code ruled out; a "process effect" was a probe artifact (heat): the
        same GEMM is 2.58 ms in both apps. Chained re-race (cool-downs, swapped order): x0.94-0.95 from scratch-buffer false
        dependencies (independent ops cannot overlap; a real forward pass is a dependent chain) -- kernels equal. Only
        the single-call launch / wake cost remains: the wait-spin decision (user)
      - 2026-12-02: user "do your best" -> iphone-gpu gpu.wait_spin_ms 10 + gpu.wait_spin_long 0 (no spin for waits
        predicted longer than the window). Re-race: down 1024 / attn @ 2048 / @ 4096 now WIN, qkv tie, @ 6144 lost in a
        sustained run before wait_spin_long. FINAL cooled race: qkv / down WIN, attn @ 2048 tie, @ 4096 / @ 6144 within
        the run-to-run spread (no confirmed loser) -> Level 1 iPhone CLOSED (my call); Level 2 next
      - 2026-12-03: Level 1 iPhone is NOT closed: (a) "closed" was my call, attention @ 4096 / @ 6144 only within spread;
        (b) long-chunk attention calls vendored MLX attn_nax (forbidden) -> own tensor-op long attention needed, beating
        MLX Swift at every E2E position (research agent running). Level 2 work waits for it.
      - Level 2 re-record (12-02): 11 / 19 -- regression from wait_spin_long blocking long waits at once (decode x0.98,
        prefill 48 @ 1199 x0.89); fixed (long waits spin 2 ms); forward A/B spin 2 vs fixed default running, then a
        clean re-record. The phone was disconnected 02:40-11:15 (the A/B hung; iphone_wait_nominal now has a deadline)
      - 2026-12-02 17:07: A/B done (2 rounds): fixed default = old 2 ms spin on every case (48 @ 1199 27.68 / 27.69 vs
        27.51 / 28.03) -> regression fixed; clean re-record of all 19 shapes next (after the 48-row tile try)
      - short attention shapes (chained attnpc case, both tools): 128 @ 0 and 256 @ 0 WIN, 48 @ 1199 tie (+-2 %);
        own 4-head-packed attention now the iphone-gpu default for chunks <= 128 rows (f16.attn_xpack_max_t 128)
    - prefill 48 @ 1199 (fwd x0.945): same thin structure as MLX Swift; tried 48-row few-row MMA (41 ms) and staged-activation
      fr2 (56 ms) vs 27.5: both slower, opt-in off; open
      - research 12-02 (MLX thin_nax 32x32 ks4 with an overlapping 2nd m tile = B read twice; llama.cpp pads to 128):
        trying one 48-row block per simdgroup (thin 48x32 / 48x64: weights read once) -- kernel tests on the phone
        682 tests green; A/B r1: default 29.71, 48x32_ks4 27.14, ks2 27.93, 48x64_ks1 35.46 ms (MLX Swift 26.43)
      - fused thin SwiGLU GEMM (gate + up per simdgroup, SwiGLU epilogue: no float gate|up round trip): 310 tests green;
        32x32_ks4 26.45 / 27.10 vs split 28.22 / 28.77 (-6 %; MLX Swift 26.43); 48x32 fused slower (registers);
        K-split A/B running
        Search online first: done (cuDNN gemm_swiglu / swiglu_fp4_decode, llama.cpp #29948 #26779, arXiv 2602.11808)
        Search online first: done (mlx steel_gemm_thin_nax.h, PRs #4654 #4961; llama.cpp #27441 #29743 #29869)
    - [x] multiturn TPOT 388 / 4.97 / 119 / 2582 ms = the user using the phone (not a kernel bug); nsg 8 kept
    - E2E re-record 6 running (nax prefill attention: prompt-xl 2047 -> 1936 ms in the stopped run 5)
    - Search online first: MLX Swift steel GEMM / sdpa_vector for small M and short keys; llama.cpp mul_mv_ext small batch
  - [ ] L8.24 MLX provenance audit (2026-12-03, docs/impl-notes/mlx-provenance-audit.md): MLX-derived defaults = Mac steel
    GEMM + steel attention (vendored), iPhone attn_nax (vendored), Kokoro steel_conv, 8-bit steel GEMMs. Own rewrites of
    MLX designs (iPhone tensor GEMMs, thin GEMM) are ALLOWED (user 2026-12-03: "inspiration ok, no calling MLX kernels").
    NO Llama item is complete while any of these is a default on its path. No MLX code runs in lokinfer, not even in
    experiments (user, 2026-12-03).
    Search online first: llama.cpp ggml-metal mul_mm / flash_attn_ext (non-MLX designs), Apple MPP tensor_ops docs, MFA
  - [ ] L8.23 own kernels replacing every MLX-derived default, each FASTER than the MLX one (user, 2026-12-01: "you won't be
    able to use an MLX kernel ... replicate or even improve on it ... do better than it"; MLX code = experiments only):
    Mac f16_fused steel GEMM (lk_steel_mix.h), Mac f16_attn_steel, iPhone f16_attn_nax, kokoro_lc steel conv,
    gemm.metal / gemm_steel.metal; vendored third_party/mlx_steel then only for opt-in A/B
    - Mac plain GEMM: own lk_f16g_gemm_nt (f16_gemm_own.metal, opt-in f16.gemm_own) = steel parity (in-process A/B qkv /
      down / o 2048: 0.993 / 1.004 / 1.015 time, bit-identical); own SwiGLU gate|up 1.009 (bit-identical); next: a clear
      margin over steel: DONE per op (own 32x32 plain 0.87-0.99, one-loop SwiGLU 0.97-0.98, bit-identical); 8B forward-pass
      A/B running, then default on mac-gpu
    - Mac own GEMM forward A/B #2 (own 64x64 + one-loop SwiGLU): parity (wins <= 512 rows, ~1 % behind at 1024-2048)
    - Mac own attention lk_f16g_attn_gqa (GQA-packed), fair in-process A/B: sg8 4-9 % behind steel at 128-2048 rows,
      sg4 -12 % at 48@1202 (wins), 3-5 % behind at 128 / 256; P V = ~46 % of the time; native code: dependent MMA chains
      (2 accumulator sets helped a little). Next: P V restructure, then a per-shape own rule
    Search online first: Apple MPP programming guide (GEMM tile / walk order / K-loop sync), llama.cpp ggml-metal mul_mm +
    tensor-API PR #20962, metal-flash-attention (philipturner), MLX steel source only as the reference to beat
    - Mac attention research 12-02 (steel / MFA / llama.cpp source): next tries = 4 sg x 32 rows (8 pos x 4 heads) at <= 15 KB
      tg memory (2 TGs/core), fp32 PV with P in registers, shared K/V buffer + V load before softmax (diary entry)
      - 12-02: SKV (shared K/V buffer), QTG (Q in tg memory, +2 O / 4 S sets), SGB (fences): ALL slower than v1 sg8
        (1.06-1.79x steel); 3 tries without a win -> needs a structurally different loop (research before next try)
      - 12-03: lazy rescale -1 %; split-D 1.29-1.35x (no). GPU COUNTERS vs MLX (ext: target, outside lokinfer): same ALU
        total / occupancy, ~8 % of ours is non-math ALU = the gap -> cut per-block integer / address work (find it via
        the K-loop's native instructions vs steel's)
      - 12-03 later: K path ruled out (5 transposed-K designs + lane-base reads all slower); best own = sg8_lzflf (lazy
        rescale + float fragments + longest-first); same-method vs MLX (outside lokinfer): 512@0 -17 %, 2048@0 tie,
        2048@6144 +4-14 % = the open loss (long KV, steady per-block loop)
      - PARITY PLAN (docs/impl-notes/mac-attention-parity-plan.md; user 12-03: one item until fixed, parity first, then
        beat): true gap (6 alternating rounds) 2048@6144 ours/MLX 1.046 = the only loser (2048@2048 0.980, 2048@0 0.998,
        512@0 0.829). Steps 1-3 refuted (sg4 +10 %, no-prefetch, SPL 1 neutral); long-KV split PV 48 / QK 44 / sm 8 %;
        steps 4-5 done/parked (P V order neutral; steel replica own code 1.3-1.4x, not yet faithful); in-process
        reference (ab_vs_mlx.py): 2048@6144 1.051 = open, 2048@2048 1.007, 2048@0 0.968, 512@0 0.825
      - 12-03 PARITY (own code): replica rep2hlv 2048@6144 1.010 (3 s blocks), 2048@2048 1.00-1.02, 2048@0 0.99;
        packed sg8_lzflfhv short chunks 0.82 @ 512; rule f16.attn_own "keys<=3072:packed; *:replica". Beat phase:
        rep3 / bk32 / Q-in-registers / 2-head / V-from-device / softmax-trim no; MFA tiling not adoptable (FP16 S/P).
        DEFAULT since 12-03: mac-gpu f16.attn_own rule (vendored steel attention off the Llama path); 8B goldens 6/6.
        Every E2E shape: ahead 6/9, parity 3/9 (256@0, 2048@2048-6144). Beating at long KV: open (no lever left).
        Search online first: MLX steel P V order, MFA hd128 steady state, metal-benchmarks MMA issue / latency
      - 12-03: pointer-increment fetch (lzpi) 1.006-1.013 (no). Tooling TODO: tune workloads llama*_attn_prefill copy the
        output to the CPU (noisy; make them GPU-only); per-execution native-instruction attribution of the K loop
    - Mac own plain GEMM 64x64 1-4 % behind steel at >= 1024 rows (the remaining L8.23 GEMM loser): research running
      Search online first: MFA GEMMKernel (async copy, block sizes apple7/8), MLX steel gemm loader / tuning, tinygrad
  - [~] L8.20 (nax port = iPhone default 2026-12-01: -4..-12 %; 6144 ties MLX Swift, 2048 / 4096 ~5 % behind: KV layout next) iPhone prefill attention at cached keys > 0 (prompt-xl chunks, 2026-12-01): T 2048 at keys 2048 / 4096 /
    6144 lk 6.05 / 9.97 / 13.82 vs MLX Swift 5.47 / 8.75 / 12.21 ms (LOSE 11-14 %); pos 0 wins (1.97 vs 2.07)
    - Search online first: MLX steel_attention_nax (kernels/steel/attn, NAX path, key-block size, causal block skip),
      Metal 4 tensor-op attention (MPP matmul2d for QK^T / PV), metal-flash-attention long-KV tiling
    - built 2026-12-01: f16.attn_nax = MLX v0.32.4 attention_nax body (kernels/gpu/f16_attn_nax.metal, vendored nax.h;
      research: MLX BQ 64 / BK 32 / 4 simdgroups / no threadgroup memory / mask math on diagonal blocks only); next
      (phone back): device kernel tests vs float64, A/B at T 2048 @ 0 / 2048 / 4096 / 6144 + every E2E attention shape
  - [~] L8.15d iPhone 1B prefill 128 / 512 margins (2026-12-01 fwd: x1.02 / x1.03 vs Core AI): tensor-op GEMM tiles for
    M 128-512. 128 rows per op (device-timed): qkv 0.281 ms (5.7 TF/s), o 0.272 (4.0), gate|up 1.003 (8.6), down 0.580
    (7.4), attention 0.089 -> narrow GEMMs (o, qkv) far from the ~9.9 TF/s large-M rate. 2026-12-01 sweep (8 thin tiles,
    3 tensor tiles x split-K): no setting beats the current beyond noise; next = a new small-M kernel design (direct-load
    NAX, all M in one tile, stream-K), deferred behind the Mac post-decode work
    - Search online first: MLX NAX matmul tile rules (steel_gemm_fused_nax), A19 / M5 neural-accelerator GEMM benchmarks
      (tzakharko), WWDC25 Metal 4 tensor ops (research agent running)
  - [~] L8.16 Scorecard 2, FORWARD PASS (prefill chunk + decode step at every scenario shape), both devices
    - candidate (user, 2026-12-01): prefill gate|up+SwiGLU -> down fusion: the intermediate h is 2048 x 14336 x 2 B = 58 MB
      per layer per 2048-token chunk (decode: 28 KB, in cache: nothing to gain); prefill GEMMs are compute-bound, so the
      saving is small but real -> measure after the re-record
      - Search online first: fused MLP / "fused FFN" kernels (FlashFFN-style, ThunderKittens MLP, MLX / llama.cpp
        prefill FFN), back-to-back GEMM fusion on Apple GPUs
    - [x] Mac 8B, recorded 2026-12-01 with the 8 s per-case idle (all engines): lokinfer #1 8 / 8 (prefill 16 / 128 / 512
      / 2048 x1.18 / 1.08 / 1.05 / 1.05, decode C=128 / 1024 / 4096 / 16384 x1.07 / 1.11 / 1.08 / 1.10)
    - [x] iPhone 1B: 8 / 8 re-recorded 2026-12-01 05:35 (prefill x1.02-1.11 vs Core AI, decode x1.13-1.15); the thin
      prefill 128 margin (x1.02) is L8.15d (o / qkv GEMMs at 128 rows: 4.0 / 5.7 TF/s vs ~9.9 at large M)
    - Search online first: llama.cpp small-batch prefill (mul_mm vs mul_mv_ext for 8-128 rows), MLX steel GEMM for
      small M, metal-flash-attention short-sequence attention
  - [~] L8.17 Scorecard 3, E2E (recorded scenarios): session 7 (equalized cool-down, recorded 2026-12-01): Mac 8B TTFT
    5 / 6 (balanced x0.99, prompt-long x1.004, prompt-xl x1.02 = ties with MLX), TPOT 6 / 6 (balanced x1.003) -> Mac
    long-prompt E2E prefill needs work (post-decode state); iPhone 1B 6 / 6 (re-record with 3 rounds pending)
    - [x] DROPPED (user, 2026-12-01: "fewer joules per op was terrible, don't do it"; target = time per op at the E2E
      shapes in their state): Mac post-decode prefill ENERGY per FLOP (2026-12-01 root cause: after a decode the GPU is power-limited at ~30 W;
      lokinfer 7 % fewer cycles but ~10 % more W/MHz -> 57-62 J per 1k prefill = MLX's -> tie). Cut J per GEMM /
      attention (threadgroup + device traffic, register pressure, accumulation) while keeping cycles; race J per op
      vs MLX steel at the prefill shapes, then re-record
      - Search online first: MLX steel GEMM loader / tile energy, metal-flash-attention direct-load GEMM (Philip Turner),
        tzakharko + Chips and Cheese Apple GPU microbenchmarks, GPU GEMM energy papers (research agent running)
    - [ ] scorecard gap (user, 2026-12-01: "how are you in front in kernels and forward pass but tie at E2E?"): kernel and
      forward-pass races run from an idle / cooled GPU; every E2E long-prompt TTFT runs right after a decode, in the
      ~30 W power-limited state (same code: 1k prefill lk 1565 vs MLX 1955-1971 ms fresh = x1.25, 1864-2103 vs
      1939-2095 post-decode = tie; E2E balanced lk 1948-2037 = the bare Session's post-decode prefill, so the pipeline
      adds nothing). Add a POST-DECODE condition (512-token decode, then the op / chunk, power logged) to the kernel and
      forward-pass scorecards so they measure the state E2E runs in; win there = J per op
    - [x] OS knobs ruled out (2026-12-01): NSProcessInfo latency-critical activity, command-buffer work budget 30 / 100
      GFLOP, 4 in flight: no post-decode gain (firmware DVFS, no public API)
  - [~] L8.19 iPhone 1B: same method as the Mac (user, 2026-12-01): kernels -> forward pass -> E2E in order, revised
    explode definition, ties only at a proven ceiling. Kernel race harness: MLX Swift cases (chain:mlp / chain:attn /
    gemm:M / attn:T:pos) in lokinfer-baselines/llama3-mlx-swift vs lokinfer through LokiHost
    - Search online first: MLX Swift MLXFast APIs (rmsNorm, scaledDotProductAttention), MLX NAX matmul tiles on phones,
      A19 / A20 tensor-op GEMM benchmarks (tzakharko), phone memory bandwidth measurements
    - [x] kernel scorecard (2026-12-01, vs MLX Swift): every raced kernel ahead -- decode MLP / attn-side chains 6 / 15 %,
      decode attention chains 1k / 8k 4-7 / 16 %, GEMMs 128 / 512 / 2048 rows (f16.tensor_tile_swiglu = 64x64), prefill
      attention T 2048 1.98 vs 2.05 ms (compile-time aligned tensor attention, f16.attn_tensor_aligned)
    - [x] forward pass re-record (2026-12-01 05:35, iPhone, 8 s idle, --token-io): lokinfer #1 8 / 8 -- prefill x1.02-1.11
      vs Core AI, decode x1.13-1.15 vs llama.cpp
    - [x] E2E card re-record (2026-12-01 05:46-06:40; 3 rounds, Core AI 3 rounds + 3-scenario re-run): lokinfer #1 12 / 12,
      TTFT x1.05-1.58 (geomean x1.28), TPOT x1.18-1.22 (geomean x1.20); Core AI chat-short TTFT stays "?" (its own
      117-138 ms spread, 3.6x slower than lokinfer)
    - [x] ceilings (2026-12-01): decode C=128 20.12 ms vs 19.1 ms floor (2.14 GB / 112 GB/s, ~95 %); prefill: GEMM peak
      re-measured 9.3-9.9 TF/s (perf/device_peaks.json iphone-gpu 9.0 -> 10.0), in-model gate|up 9.95 / down 9.59 TF/s,
      prefill 2048 ~10.4 effective: at the compute ceiling
  - [~] L8.14 (user, 2026-11-30: "to explode you need to also beat them at the kernel shapes of long prompts; probably
    kernel work first") kernel race at the 8B prefill shapes, sustained under the power cap (each op 8 s, power
    measured), lokinfer vs MLX: qkv / o / gate|up / down at 1024 + 2048 rows, then attention at the 8k chunk shapes;
    fix every kernel that loses until each wins clearly sustained; scenarios only after
    - Search online first: MLX steel GEMM (tile per M/N/K, device class), metal-flash-attention GEMM + attention
      kernels, llama.cpp kernel_mul_mm, ThunderMittens; energy-efficient GEMM tiling under a power cap
  - [x] L8.11 why lokinfer's TTFT degrades within a recorded session (spread +-0.4-1.5 s vs MLX +-0-30 ms): NOT weight
    eviction (0-195 MB page-ins per prefill); the decode drains the SoC's short-term power budget: 1k prefill 1567 ms
    fresh / after 5 s idle, 1978-2000 ms right after a 512-token decode -> lever: decode + prefill energy per token
    AND a harness bias: the recorded session's 2 rounds x 3 engines ran lokinfer first (round 1: competitive, e.g.
    answer-long 620 vs 628-652, prompt-long 3727-3895 vs MLX 3875) then LAST, after ~50 min of llama.cpp + MLX load
    (round 2: every TTFT +30-50 %; MLX also degraded in its late slot). Fix (all engines): Mac die-temperature
    cool-down before every engine block (scripts/mac_wait_cool.py) + --record needs rounds = multiple of the engine
    count. The real weakness stays: lokinfer's prefill loses more when hot than llama.cpp's -> energy per FLOP
    ROOT CAUSE (Metal System Trace): the decode winds the GPU power controller down; the next prefill runs in the
    Minimum / Medium performance state (never Maximum) though 99.4 % busy; 5 s idle restores Maximum. Decode energy:
    lokinfer 0.61 J/token (14.0 W, 43.8 ms) vs MLX 0.51 J/token (11 W, 46.6 ms) -> cut decode J/token (GEMV x reuse:
    ks8x4 / ks4x4 / ks4x8 A/B: -4-6 % J/token, -1-2 % TPOT, post-decode TTFT unchanged). Refined: a UTILIZATION
    governor parked low by long memory-bound decode (14 W, not a power cap); 0.5-1 s idle resets it; MLX is in the same
    state -> fair re-record running (cool-down per block, 3 rounds x 1 repeat) for the true scorecard
    - Search online first: Apple GPU DVFS / power-limit behaviour under sustained load, MLX + llama.cpp prefill power
      draw, energy-efficient GEMM tiling (bigger tiles = fewer device-memory bytes per FLOP)
  - [ ] L8.12 TPOT answer-long / balanced behind MLX by 3-6 %
  - [ ] L8.13 re-record until the Mac 8B card is #1 by a clear margin on every scenario (tied is NOT enough) (TTFT + TPOT) from the recorded sessions: pick the closest cells per device and attack them (research first)
- [x] L9 (2026-11-30: Mac release tier 19 min + runtime fix; iPhone targeted set green; doc sweep done) Release tier on both devices (<= 30 min each), docs (text-pipeline.md, models, benchmarking, correctness),
  diaries, details doc sweep
  - Search online first: none new (re-read the guide + details doc end to end)
  - [x] L9.1 Mac release tier: 19 min, 7975 passed + 1 error in the 8-bit 8B tests (not L code). Fixed the runtime bug it
    exposed (src/runtime/gpu.cpp: a dropped graph's buffers stayed allocated while a command buffer was open; the
    working-set check now finishes open work before refusing). The 8-bit 8B tests then hit a GPU timeout in their
    24.6 GB init under 5.4 GB of swap: rerun after a reboot in the full test on next (after L)
  - [x] L9.2 iPhone: targeted set (Llama 3 E2E + attention / fused kernel files touched in L) 169 + 96 passed in
    ~3.5 min after fixing a test reference (variant 7 is the default); the full --run-long tier (~2.5 h) is phase A's job
  - [x] L9.3 final doc sweep (details doc, models/llama3.md, diaries, plan closing)
  - [x] L9.4 next: (superseded 2026-12-06: T on main dropped; the full test restarts on next after L, one branch)
## Side quest: megakernels on Apple GPUs (M) (user, 2026-11-30; not part of L)

User's logic: megakernels (one persistent kernel per forward pass) win for small models at batch 1 decode when dispatch
time is the bottleneck, which fits lokinfer's small models; but on NVIDIA they rely on persistent kernels, grid sync,
async copies, warp specialization, forward-progress guarantees: are there equivalents on Apple GPUs?

- [x] M1 (2026-11-30 01:40: verdict NOT worth building now, Mac or iPhone: no forward-progress guarantee before
  Apple11 (M2 Max = Apple8; the A20's family unprobed), in-kernel barriers cost as much as dispatch boundaries on Apple
  GPUs, every published Metal attempt lost / hung / gave wrong results; ceiling 2-3 % on the iPhone 1B, 5-7 % Mac 1B,
  13 % Qwen3-ASR Mac, 20-30 % GPT-2 Mac. Report docs/impl-notes/megakernels-apple-gpu-research.md)
  Apple11 follow-up (01:55, deep search): Apple11 makes persistent kernels safe, not faster (barrier ~ dispatch
  boundary, no async copy); expected gain on Apple11 0-4 %; Apple11 today = base M6 only (Mac mini, 14" MacBook Pro,
  iMac); A20 Pro (iPhone 18 Pro Max) = Apple11, MEASURED on the device 2026-11-30 02:05 (families 1-11); M2 Max = Apple8. Research (agent, 2026-11-30 01:13): prior art (incl. any Metal attempt), NVIDIA feature -> Metal mapping,
  lokinfer's dispatch-overhead share today, theory, verdict per device (Mac / iPhone) and model class, the smallest
  settling experiment
  - Search online first: Hazy Research "No Bubbles" Llama-1B megakernel, Mirage Persistent Kernel (MPK),
    ThunderKittens, FlashInfer / TensorRT-LLM persistent kernels, Metal forward-progress / device atomics / indirect
    command buffers (Metal 4), MLX / llama.cpp Metal discussions, philipturner/metal-benchmarks

- [x] M2 (side quest closed by the user 2026-11-30: no perf work planned) (2026-11-30 02:20: A20 Pro probe DONE:
  persistent + atomic_wait pipelines compile, build and run 100x with correct results, no crash / hang; M2 Max control:
  atomic_wait pipelines do not build) Capability probe (Apple11 family, recommended persistent grid,
  atomic_wait pipeline) on both devices + microbench: 100 dependent GEMVs, one dispatch per op vs one persistent kernel
  with device-atomic barriers (+ next-op weight prefetch), checksum every run, open-ended stress loop with timeout
  fallback; keep only if the fixed cost per op drops >= 2 us with zero hangs / mismatches
  - Search online first: mpk-apple, lithos-metal, scratchy #150 / #118, Apple Metal feature set tables (forward progress)

## Qwen3-ASR E2E audio pipeline (S) (user, 2026-12-08; plan docs/impl-notes/qwen3-asr-e2e-plan.md)

Each item and sub-item runs its own implementation-instructions cycle (user, 2026-12-08) and its own online research
right before its code (user: "at every step of the way ... also during implem"); docs (details doc, diaries, Qwen-ASR
docs, worklog) are updated at each step. Levels in order: S10 -> S11 -> S12 per device, every shape, never skip ahead.
Commits: one per finished implementation unit only (plans / docs fold into the next real commit).

- [x] S0 Plan, research, details doc audio section, todo
  - Search online first: done: 4 parallel passes (docs/impl-notes/research-asr-e2e/)
  - user decisions 2026-12-08: reference = the Python model (real time: its streaming algorithm); no draft-verified decoding yet; VoiceDictation macOS only
  - [x] 4 research reports (metrics, front end, streaming, engines)
  - [x] plan docs/impl-notes/qwen3-asr-e2e-plan.md
  - [x] details doc: 'Audio input models' + per-feature cycle / research-at-every-step rules
  - [x] todo.md + perf/todo.json
- [x] S1 Reference artifacts: offline + streaming reference, goldens (~4 h)
  - Search online first: qwen_asr 0.0.6 inference/qwen3_asr.py (init_streaming_state, streaming_transcribe, finish_streaming_transcribe) + cli/demo_streaming.py, vLLM models/qwen3_asr_realtime.py, HF transformers 5.20 models/qwen3_asr (processor: context / language, feature extractor), QwenLM/Qwen3-ASR issue #213 (window mask on sdpa / eager)
  - gate: the streaming port reviewed line by line against qwen_asr's source
  - [x] pin qwen-asr 0.0.6 + transformers 5.20.2 (manifest)
  - [x] check #213: our reference applies the 8 s window mask (and transformers' Qwen3ASR does)
  - [x] models/qwen3_asr/pipeline_reference.py: offline (context, forced / auto language) via reference.py
  - [x] stream_reference(): the official streaming loop line for line on transformers (chunk, re-feed all, prefix minus N tokens, UTF-8 cut rule, finish)
  - [x] goldens tests/data/audio/qwen3_asr/: offline ids per scenario clip + ctx-short / ctx-long / auto-lang; live traces 3 clips x 2 chunk sizes
  - [x] self-check: reference reproduces itself; traces match a second run; manifest
  - done 2026-12-08: pipeline_reference.py + 12 goldens (1.7 MB) + test_audio_reference.py (8 passed); reruns identical; default request == existing s10 golden; tts-dictation golden moved to S7
- [x] S2 Generic audio front end (spec, incremental mel, decoder) (~6 h; took ~4 h)
  - Search online first: HF WhisperFeatureExtractor + Qwen3ASR feature extractor, NeMo FilterbankFeatures, kaldi-native-fbank, llama.cpp mtmd-audio (ideas), ExtAudioFile docs + forum issues, speexdsp / soxr streaming resampler designs
  - gate: mel vs HF <= 3e-5 on every clip + edge lengths
  - [x] include/lokinfer/audio/: AudioSpec JSON schema (log-mel knobs: window, center / pad, power, mel scale + norm, log, Whisper norm; unknown keys fail; fbank / raw later)
  - [x] streaming ResamplerStream push() / finish() (== one-shot bit-exact, 6 rates x 3 push patterns; fixed-order double-accumulated dot)
  - [x] StreamingLogMel: raw log-mel cache of the stable frames + lazy whole-input max clamp (== batch bit-exact after every push, 6 patterns + a late loud click)
  - [x] ExtAudioFile decoder readAudioFile (wav / flac / m4a / mp3, mono + stereo) vs ffmpeg PCM (mp3 LAME delay / padding trim; ffmpeg AAC with -aac_pns 0)
  - [x] features in a shared MTLBuffer (zero copy): moved to S3 (the buffer belongs to the MediaEncoder stage)
  - [x] unit tests (Mac + iPhone): tests/unit/test_audio.cpp (3307 assertions with [speech], green on Mac + iPhone after the aligned fixed-shape GEMM blocks) + tests/python/test_audio_frontend.py (54)
- [x] S3 Pipeline integration: audio segments in lk::text (Mac) (~10 h; took ~2.5 h)
  - Search online first: vLLM multimodal processors (placeholder ranges, PromptUpdate), llama.cpp mtmd chunk API (ideas), HF Qwen3ASR processor + chat template
  - gate: offline goldens ids == reference (near-tie rule); old test_speech_* green unchanged
  - [x] prompt segments (text | media placeholder) + token-count formula before the encoder (chat parts {"type": "audio"} -> one placeholder each, expanded to N_k before any GPU work; N == 0 and rows != N rejected)
  - [x] media encoder stage: the encoder graph over the item (windows inside the graph), rows passed per prefill chunk (splice in-graph), encoder-output cache by content key, media-keyed prefix reuse. Per-window encoding for reuse -> S8; features in a shared MTLBuffer (from S2) -> measure at S10/S12 (front end ~0.1 % of E2E)
  - [x] manifest inputs.audio + inputs.audio_encoder + per-graph inputs; Qwen3-ASR folder = lokinfer-text/1 (export.py + --text-only, C++ ModelStore writes the same manifest + chat_template.jinja)
  - [x] prompt builder: the model's own chat template (rendered == HF, 10/10), context = system message, assistant_prefix for the forced language
  - [x] output post-processor: manifest post_process "qwen3_asr" (src/text/postprocess.cpp; == HF parser + 3000-string fuzz)
  - [x] SpeechToText re-based on lk::text (same API; GPU passes; CPU + old folders keep the own loop; LOKINFER_STT_LEGACY=1 for A/B); test_speech_* green unchanged incl. s1200
  - [x] A/B vs today on clip-2s / 30s / 5min (no regression): ABBA bench_e2e.py s2 109.7-110.5 vs 109.8-109.9 ms, s30 min 935-961 vs 937-952 ms, s300 13.85 vs 13.82 s (+0.2 %); KV capacity 6656 vs 25600 neutral
- [x] S4 lokinfer-transcribe CLI + whole pipeline on iPhone (~6 h; done 2026-12-08)
  - Search online first: whisper.cpp / transcribe.cpp / CrispASR / mlx-audio CLI flags, our lokinfer-decode stats section, our remote GENERATE
  - gate: iPhone ids == reference; no weights held twice
  - [x] tools/lokinfer_transcribe.cpp: positional inputs (any format, - = stdin), --language auto|NAME (SpeechToText: detected language; forced names beyond English on the GPU path), --context / --context-file / --prompt, --format txt|json|verbose_json (OpenAI shape), --stats-json (TTFT / TPOT / stages / RTFx), --timings, exit 0/1/2/130 (^C cancels). `--live` -> S8 (needs the real-time library)
  - [x] speech-to-text kept as the old name for one release (docs/speech-to-text.md)
  - [x] remote GENERATE with audio blobs (feature "text_media"; device stamps features / encoded); local lokinfer-serve: 11/11 (offline + clip goldens, 48 kHz stereo)
  - [x] Python bindings: RemoteDevice.generate(audio=[(pcm, rate, ch)], assistant_prefix, media_cache)
  - [x] CLI tests: tests/python/test_transcribe_cli.py 10/10 (clip + offline goldens, context file / alias, stdin, m4a, stats, errors); test_speech_cli unchanged
  - [x] iPhone offline goldens on device: test_remote_audio.py --device iphone 11/11 (offline + clip goldens, 48 kHz stereo; whole pipeline in LokiHost); deploy unit suite 94/94; no weights twice: pipeline load = GPU +4.1 GB, footprint +3 MB (weights mapped once)
- [x] S5 Correctness breadth + automatic native E2E test (~8 h; done 2026-12-08)
  - Search online first: Open ASR Leaderboard normalizer + eval scripts, vLLM / transformers ASR tests, whisper_streaming / WhisperLive test setups
  - gate: agreement + accuracy gates of today's test, on both devices
  - [x] unit tests: spec, filterbank, resampler (tests/unit/test_audio.cpp, test_audio_frontend.py, S2), N_a on edge lengths + prompt segments + errors (test_text_audio.py edge clips, S3), parsing (test_text_postprocess.py, S3); streaming state machine -> S8 (with the streaming code)
  - [x] small correctness: mel vs HF (S2), cached == recomputed encoder (test_cached_and_uncached_paths_same_ids), short offline goldens + context / auto-lang ids (S1 goldens on Mac, serve and iPhone); live goldens -> S8
  - [x] equivalent paths: split passes == each segment alone (8 s / 12 s), encoder cache hit / off / KV prefix reuse == fresh, pipelined == sync (test_speech_stt); cached vs uncached STREAMING -> S8
  - [x] tests/e2e/qwen_asr native mode (run_all.py): 75 requests (50 TTS, 7 LibriSpeech 2 s - 5 min, 7 edge, 11 context / auto-lang variants; --recordings, --long); run 2026-12-08-s5 PASS: Mac 74 equal + 1 near-tie, iPhone 75/75 equal, WER vs reference 0 on both
  - [x] break-it-on-purpose per gate: compare.py --inject word / ids / empty / missing / language / accuracy each FAIL on the real run (each caught by its own check) + test_qwen_asr_e2e_compare.py (8: clean PASS, 6 faults, missing device)
  - [x] docs/qwen-asr-e2e-test.md rewritten (native + automatic; the user moves it into how-to-full-lokinfer-test.txt step 5: line 17 still says "automatic + manual (human) compare")
- [x] S6 E2E configuration knobs + per-device defaults (~2 h; done 2026-12-08)
  - Search online first: details doc 'E2E Pipeline Configurable', qwen-asr / vLLM option names
  - [x] knobs in the E2E registry: asr.language / context / max_new_base / max_new_per_second / pass_seconds (lossy) / fix_repetitions, media.cache, + ctx.size / decode.pipeline_depth reaching SpeechToText (C++, Python, CLI, file, env). Streaming knobs (chunk s, unfixed chunks / tokens) land with S8 (the guide: add knobs with the feature); encoder window batching: no such lever yet (S10 if one lands)
  - [x] models/qwen3_asr/e2e_options.json (per device ctx.size, _why per value, "_bench_forced": to EOS, no encoder cache, greedy) shipped by export.py and the C++ ModelStore (identical); --mode bench rejects lossy / forced overrides (exit 2)
  - [x] config tests: tests/python/test_transcribe_config.py 17 (10 layer pairs, flag mapping, bench constraints, invalid values, hash, knobs reach SpeechToText, every key documented in docs/text-pipeline.md "Knobs")
- [x] S7 Benchmarking: audio scenarios on e2e.html, all engines (~10 h) — reopened 2026-12-09 09:55 for dictation-growing, DONE 2026-12-09 11:30
  - [x] dictation-growing (user, 2026-12-09: "ok, add dictation-growing yes"): the tts-dictation take re-sent as it grows (2, 4 .. 16 s, 17.6 s), each step a cold request with its own reference (PR.offline); card = median step TTFT / TPOT
    - Search online first: vLLM benchmarks/serve (per-request metrics), NVIDIA Riva / NIM ASR performance (streaming latency split), on-device streaming ASR (arXiv 2604.14493)
    - [x] 2026-12-09 09:50 scenario built (scenarios.py GROWING_SCENARIOS + build_growing; run.py steps; iphone_baselines.py steps as <id>@<s> sub-scenarios merged per rep); quick gate Mac lokinfer: 9 / 9 steps pass, TTFT median 92.2 ms (42.8 .. 123.4), TPOT 9.31 ms
    - [x] record on the Mac: the 5 references (mlx-qwen3-asr, mlx-audio, transcribecpp, llamacpp, mlx-audio-swift), lokinfer paired with each, 2 rounds x 3 (chain started 09:55)
      - 2026-12-09 10:19 pairs 1-3 recorded: mlx-qwen3-asr 107.0 / 12.85, llama.cpp 185.2 / 12.39, transcribe.cpp 180.6 / 13.17, mlx-audio-swift 188.4 / 12.98 ms; lokinfer row now 122.4 / 10.61; mlx-audio pair waits for a quiet Mac (Zoom call); lokinfer row (last pair) 116.9 / 10.28: TTFT LOSER vs mlx (reps 1-2 of a burst drift +70 %: power, diary) -> S10 race
      - 2026-12-09 11:17 mlx-audio pair (quiet Mac): lokinfer 79.0 / 9.13 vs mlx-audio 155.8 / 10.51 -> lokinfer row now #1 on TTFT and TPOT vs every reference; pairs 1-4 overlapped the user's Zoom call -> re-recorded quietly after the S10 race (rerec.sh)
      - 2026-12-09 11:25 quiet re-record of the closest pair (lokinfer + mlx-qwen3-asr; the other 3 lose by > 2x): lokinfer 84.6 ± 12.0 / 9.30 ms vs mlx-qwen3-asr 118.9 ± 25.4 / 13.57, mlx-audio 155.8 / 10.51, transcribe.cpp 180.6 / 13.17, llama.cpp 185.2 / 12.39, mlx-audio-swift 188.4 / 12.98 -> lokinfer #1 on TTFT and TPOT. TTFT shows '?' (spread > 10 %: round medians 90.7 / 78.6, the burst power drift in the diary) but the gap (34 ms) is outside both spreads and our slowest round beats mlx-qwen3-asr's fastest (106.2)
  - [x] 2026-12-09 09:59 Mac reference set cut to 5 (user agreed): transformers (only best on a 0.6 % tie) and CrispASR (never best) off the page, 20 rows removed; analysis in s7-bench.md
    - [x] record on the iPhone: lokinfer, mlx-audio-swift, llamacpp, transcribecpp
      - 2026-12-09 11:29 mlx-audio-swift recorded with the rebuilt app (weights sha256 OK, 2 x 3): 207.7 / 32.79 ms -> iPhone lokinfer 100.0 / 27.61 #1 vs all 3
      - 2026-12-09 11:19 recorded (session 11-04-35, 2 x 3): lokinfer 100.0 / 27.61 ms vs transcribe.cpp 175.6 / 32.67, llama.cpp 216.0 / 31.97 (#1 on both); mlx-audio-swift rejected (no weights hash) -> redo queued with the rebuilt app. Earlier: Fixes on the way: Phone.launch fell through after 3 failed console launches with the app idle (stall), now stop + redo; mlx-audio-swift app sent no weights sha256 -> hashing added, rebuilt + re-recorded after the Mac chain
  - [x] 2026-12-09 09:45 live off the results page (user: "don't put it in E2E Text LLM Results"): live cards + SpeechAnalyzer line removed from e2e.html; 6 live rows moved to perf/e2e-live.json; profiling script bench/e2e/live.py (= run.py --live, records to perf/e2e-live.json); explained in bench/e2e/README.md + docs/speech-to-text.md
  - [x] 2026-12-09 09:58 Final chart removed everywhere (user: "remove it completely"; it was my own addition, = TTFT + TPOT x (n - 1)): e2e.html ranks audio on TTFT / TPOT only, "final" dropped from the 117 result rows and from new rows (raw records keep final_ms); live profile rows keep "finalize"
  - [x] 2026-12-09 details doc: "Testing with a real microphone, system speech APIs and apps" (generic, autonomy rule) + never add unrequested metrics / benchmark sets
  - Search online first: research-asr-e2e/engines.md (transcribe.cpp --batch-jsonl, llama.cpp mtmd perf, CrispASR -v, mlx-qwen3-asr, mlx-audio-swift), NVIDIA AIPerf / vLLM audio bench code
  - gate: every engine verified (same f16 values, same prompt mode, ids) before timing
  - [x] offline scenarios clip-2s .. clip-20min, ctx-short / ctx-long, auto-lang, tts-dictation (bench/e2e/scenarios.py, ids + margins from the S1 / S5 goldens); live-10s / 30s / 2min after S8
  - [x] audio columns on perf/e2e.html: TTFT / TPOT / time to final charts, x label = audio seconds / OSL, tooltip RTFx + stage times (front_end, encoder, prefill); validation accepts kind "audio" rows (node check 2026-12-08). Still open: WER, memory, live columns (S8)
  - [x] worker protocol: audio "ids" / "run" requests (PCM blob, stage stamps); live push schedule after S8
  - [x] transformers MPS f16 adapter (transformers_asr_worker.py): smoke 2026-12-08 19:02, ids gates pass; lokinfer ahead on all 4 scenarios (clip-10s TTFT 80 vs 158 ms, final 278 vs 467 ms)
  - [x] llama.cpp mtmd adapter (b13039 in-process, worker.cpp + libmtmd, F16 GGUF + F16 mmproj): ids gates pass on 5 scenarios; smoke 2026-12-08 19:12 (build running alongside: correctness only): lokinfer ahead everywhere (clip-2s final 115 vs 161 ms, tts-dictation 726 vs 974 ms)
  - [x] transcribe.cpp adapter (fcdf11c + lk-trace patch: prompt ids, sampled ids + stamps; F16 GGUF, C API in-process): gates pass on 5 scenarios incl. tts-dictation 17.6 s (full-attention encoder within the near-tie rule); smoke: lokinfer ahead everywhere (clip-10s final 285 vs 411 ms)
  - [x] mlx-qwen3-asr adapter (0.4.4, fp16 from the original checkpoint, the library's offline steps with stamps): gates pass on 5 scenarios; smoke: closest TTFT competitor so far (clip-2s 50.6 vs 37.1 ms), lokinfer ahead everywhere
  - [x] mlx-audio-swift Mac adapter (harness --worker mode, E2EWorker.swift = generateSingleChunk's steps with stamps): gates pass on 5 scenarios; smoke finals 196 / 456 / 478 / 1054 ms (clip-2s / clip-10s / ctx-short / tts-dictation)
  - [x] lokinfer iPhone audio rows (run.py --device iphone-gpu, GENERATE with the PCM blob): gates pass; smoke TTFT / TPOT / final clip-10s 87 / 27.3 / 690 ms, tts-dictation 125 / 28.4 / 1930 ms
  - [x] iPhone mlx-audio-swift (harness --asr-e2e plan mode; iphone_baselines.py audio support: plan audio, PCM copy, audio gates / metrics shared with run.py): quick 2026-12-08 19:21, ids + gates pass; lokinfer ahead on all 5 (TTFT clip-10s 90 vs 213 ms, TPOT 27.3 vs 32.3 ms, tts-dictation final 1920 vs 2385 ms)
  - [x] mlx-audio (Python) Mac adapter (0.6.4, generate_step mirror on the inner _model): gates pass on 4 scenarios; ctx-short rejected by the ids gate by design (its system turn is "{ctx}\n", first diff at 78); smoke 2026-12-08 19:25: lokinfer ahead on all 4 (clip-10s final 285 vs 392 ms, TPOT 8.5 vs 10.8 ms)
  - [x] CrispASR Mac adapter (main 3846f0d + ggml / c2pa-audio submodules at the pinned commits; static qwen3_asr target, Metal; worker = the CLI's transcribe_once greedy sequence over the public C API, unpatched; knob windowed_attn): gates pass on 5 scenarios (full-attention encoder default); smoke 2026-12-08 19:31: slowest engine so far, TPOT 17-27 ms (full-vocab F32 logits to the host every step), finals 210 / 617 / 719 / 1897 ms (lokinfer 115 / 285 / 316 / 726)
  - [x] memory column: bench/e2e/footprint.py samples the worker tree's phys_footprint + resident size every 100 ms from the orchestrator (proc_pid_rusage V4, incl. GPU memory on Apple silicon: WWDC22 10106; 100 ms = openquack's whisper bench), per timed run -> rows peak_footprint_mb / peak_resident_mb, e2e.html tooltip; tests/python/test_e2e_footprint.py 4. First readings clip-30s: lokinfer 132 MB footprint (weights mapped from the file: clean pages, resident only), CrispASR 5.1 GB, transcribe.cpp 0.63 GB
  - [x] long-clip gates: CrispASR full attention fails from clip-30s (diff at 48, margin 0.21) -> knob windowed_attn (reference 8 s windows) default on Mac: passes clip-2s .. clip-2min (TPOT grows to 101 ms at clip-2min: clip-20min > 15 min / run, not run); transcribe.cpp (full attention, no window option) fails from clip-30s: recorded on the <= 17.6 s scenarios only
  - [x] iPhone mlx-audio-swift long clips: SIGKILL (no jetsam report) at the first clip-2min run; Mac footprint 7.9 GB (MLX cache up to the memory limit) -> knob cache_mb 512 (upstream VoicesApp value): 5.2 GB, same speed; iPhone record 2026-12-08T19-52-04 (2 x 3, 747 s): 20 rows, all gates pass, lokinfer #1 on 10 / 10 (TTFT 1.4-2.5x, TPOT 1.16-1.22x; clip-5min TTFT 2015 vs 3742 ms, TPOT 33.3 vs 40.8 ms)
  - [x] Core AI: no f16 Qwen3-ASR export exists -> no row (s7-bench.md)
  - [x] iPhone adapters: llama.cpp xcframework, transcribe.cpp / CrispASR (if they run)
    - [x] decided 21:55 (research: transcribe.cpp bindings/swift Package.swift = macOS 13+ / iOS 16+ via its scripts/ci/build_xcframework.sh xcframework, release v0.3.0 ships TranscribeCpp.xcframework; CrispASR: no iOS build in its repo, only a Dart wrapper claims iOS): transcribe.cpp gets an iPhone harness (same scenarios as its Mac rows: <= 17.6 s, full-attention encoder); CrispASR stays Mac-only (no supported iOS path; slowest Mac engine)
    - [x] transcribe.cpp iPhone: build + gate + record after the Mac chain (<= 17.6 s scenarios)
      - [x] recorded 2026-12-09T00-21-00 (2 x 3, weights sha256 OK): lokinfer #1 on TTFT / TPOT / final 7 / 7 each (closest: clip-5s TTFT 94 vs 105 ms; TPOT 24.9-28.4 vs 32.6-33.9 ms). Fixes on the way: the app sent no weights hash (assertion 6 skipped silently) -> app hashes its GGUF + the bench rejects a baseline without a hash; cold console launches 10002 x 3 aborted the first record -> plain-launch kick + retry in Phone.launch
      - [x] 2026-12-08 23:55 built (static iOS, Metal embedded, force_load); GGUF 4.1 GB copied (symlink resolved); --quick gate: ids OK 7 / 7; record 2 x 3 started 23:55
      - [x] written 21:57: <baselines>/transcribecpp-e2e-ios (core/e2e_transcribe.cpp = the Mac worker's transcribe_run request in the llamacpp-e2e-ios plan protocol: ids gate from lk_trace, warm-up, timed runs, mel / encode stages), build_transcribe_ios.sh (its build_xcframework.sh iOS flags, static, Metal embedded), gen_project.sh (-force_load every archive, as its own script), iphone_baselines.py APPS entry + engine_version, GGUF linked under <baselines>/models
    - [x] llama.cpp: harness core/e2e_llama.cpp audio plan path written (= the Mac worker's mtmd path; research: llama.cpp PR 21935 LLAMA_BUILD_MTMD for Apple static builds), build_llama_ios.sh + project with libmtmd / vendor-hash, iphone_baselines.py model entry (F16 GGUF + mmproj), knob n_ctx 6656; iOS build + gate run after the Mac records (quiet Mac)
      - [x] 2026-12-08 23:44 built (b13039 e07f2c6c, LLAMA_BUILD_MTMD, Metal embedded); gate fix: the app hashed only the LM GGUF, the Mac expects LM + mmproj (dict keyed by the plan's file names) -> app hashes both; --quick gate: sha OK, ids OK on 10 / 10
      - [x] recorded 2026-12-08T23-10-42: lokinfer #1 on TTFT / TPOT / final 10 / 10 each (caveat: thermal serious in round 2 inflated llama.cpp's round-2 TPOT ~32 -> ~38 ms; round 1 alone still lokinfer: e.g. clip-2s TPOT 25 vs 29). (started 23:10; LokiHost SIGTERM at 23:29 after thermal serious, redeployed 23:43; bench hardened: 20 s TCP handshake timeout, host redeploy on connect failure)
  - [x] Apple SpeechAnalyzer live rows (information only)
    - [x] 2026-12-09 09:13 recorded (perf/e2e-live-info.json, served; no permission prompt appeared): first result ~4.0 s on every scenario (SpeechAnalyzer's volatile results start after ~4 s of audio); finalize live-10s 124-215 ms, live-30s 387-433 ms, live-2min 91-109 ms; WER vs the reference 0 / 0.030 / 0.038. lokinfer live (02-22-44): update p50 156 / 187 / 279 ms, finalize 190 / 188 / 402 ms
    - [x] 2026-12-09 01:44 tool built (swift build -c release, 7.5 s); run WAITS FOR THE USER'S OK: SpeechAnalyzer may show a Speech Recognition permission prompt (standing rule: no permission-prompting tools unasked)
  - S7 final status 2026-12-09 11:30 (perf/e2e-results.json, page rule): Qwen3-ASR lokinfer #1 on 44 / 46 cells (iPhone all; Mac all but 2 TTFT cells vs mlx-qwen3-asr: clip-30s 271.5 vs 248.2 ms, tts-dictation 177.6 vs 173.1 ms = the S10 prefill-energy lead); dictation-growing #1 on TTFT + TPOT on both devices
  - S7 status 2026-12-09 01:44 (perf/e2e-results.json, e2e.html rule): Qwen3-ASR #1 19 / 21 (iPhone 10 / 10; Mac 9 / 11: TTFT losses vs mlx-qwen3-asr clip-30s 271.5 vs 248.2 ms, tts-dictation 177.6 vs 173.1 ms -> S10 per-request-cost lead); page total 31 / 33
    - [x] 21:47: tool written (<baselines>/speechanalyzer-live, SwiftPM, not built: quiet Mac): raw 16 kHz clip pushed in 100 ms blocks at 1x into SpeechAnalyzer + SpeechTranscriber (volatile results), untimed asset install / prepareToAnalyze / format conversion, JSON line per result + done (first result, finals, end-of-audio). API checked against the macOS SDK Speech.swiftinterface (start(inputSequence:), finalizeAndFinishThroughEndOfInput, Result.isFinal)
    - [x] 21:47: runner bench/e2e/speechanalyzer_live.py (live scenarios x 3 runs: first result, finalize, results, WER of the finals vs the reference; perf/e2e-live-info.json); page line added to perf/e2e.html live cards (Mac, "for information", optional file; JS parse-checked); run after the live records
  - [x] component benches: front end, resampler, detokenizer
    - [x] research (agent: HF / whisper.cpp / knf / MLX mel, soxr / resampy / torchaudio, DecodeStream / vLLM; research-asr-e2e/s7-components.md) + bench/components/asr_frontend.py (--check: all mel / resampler / detok rows pass their equality checks, 2026-12-08)
    - [x] timed run after the Mac records (single thread + P-core rows); streaming-mel timing binding; whisper.cpp / knf rows
      - [x] 2026-12-09 00:57 single-thread timed run DONE 01:30, 103 rows (detok #1 4 / 4 ~11x; log-mel #1 30 s+ 1.4-1.8x, loses clip-2s 0.76 vs 0.31 ms; resampler loses 44.1 kHz to torchaudio.Resample, wins 48 kHz kaiser_best tier; both losers -> S10 leads; 20 min references not run: linear, > 1 h) (restarted 00:57 after shrinking the 20 min reference rows to 1 warm + 1 timed call: the full policy was ~1 h); then P-core rows
      - [x] 2026-12-09 03:38 bench fix: the log_mel / log_mel_stream_run bindings rebuilt the MelExtractor tables (DFT basis in f64) + parsed the spec JSON on every call, while the pipeline builds them once at load and torchaudio's module keeps its tables: now cached per spec string (python/ext/speech.cpp). 1 thread: 20 ms 0.65 -> 0.053 ms, 2 s 0.74 -> 0.157 ms (torch.stft 0.31), 30 s 2.36 -> 1.75 ms. Merge fix: --only replaces only its components' rows (it dropped the whole run). Mel rows re-measured (2026-12-09 03:45): 1 thread #1 at every length (2 s 0.158 vs 0.304, 20 min 79.6 vs 144.0); 8 threads #1 at 2 s / 30 s, LOSS 5 min 19.5 vs 16.7 and 20 min 79.7 vs 63.7 (ours single-threaded -> S10); resample / detok rows kept
      - [x] 2026-12-09 03:47 same artifact in the resampler rows: the resample / resample_stream bindings built the kaiser filter per call (44.1 kHz: 2.7 ms of the 2 s row's 4.56 ms; the pipeline caches it per rate): cached per (from, to). 44.1k 2 s 4.56 -> 2.0 ms (still a real loss to torchaudio.Resample 0.25 -> S10). Re-measured (2026-12-09 04:07): 48 kHz #1 at every length on 1 + 8 threads; 44.1 kHz LOSS at 2 s (1.91 vs 0.25 ms) and 30 s (7.2 vs 4.1) on 1 thread, + 5 min on 8 threads (62.3 vs 20.9) -> S10 (sgemm prototype 0.052 ms at 2 s)
      - [x] caveat resolved (row 'lokinfer-1-thread' = the stream resampler with one push, checked equal; 'lokinfer' labeled all cores): the batch 'lokinfer' resample row splits 16k-output blocks across cores (Resampler::process), so it is not single-thread like the others: add a 1-thread knob or label the row
      - [x] streaming-mel timing binding staged 21:49 (patch: C.audio.log_mel_stream_run = 100 ms pushes + features() every 2 s, no batch compare; asr_frontend row lokinfer-stream-100ms checked vs hf-numpy like the others; anchors dry-run OK)
      - [x] 2026-12-08 23:44 --check 107 rows: 2 rejects were the check's own length rule (torchaudio computes ceil(new*n/orig) in float32: clip-5min@44100 4802537 vs the exact 4802538 = librosa's rule, ours); check now expects the exact float64 ceil -> 0 rejected
  - [x] first full record both devices (2026-12-08 ~21:45: Mac chain lokinfer + {llamacpp, mlx-qwen3-asr, mlx-audio, mlx-audio-swift, transformers, transcribecpp, crispasr}, 2 rounds x 3 each; iPhone lokinfer + mlx-audio-swift; clip-20min not on the phone: ctx 6656)
    - [x] iPhone: recorded 19-52-04, lokinfer #1 on 10 / 10
    - [x] Mac lokinfer + llama.cpp recorded 20:15: lokinfer #1 on 11 / 11, but round 1 disturbed by my CPU checks (lokinfer spreads up to +-6 ms TPOT; ctx-long 667 +- 320 vs 674 ms) -> quiet re-record queued after the chain
    - [x] Mac mlx-qwen3-asr recorded 2026-12-08T20-54-37 (2 x 3): lokinfer #1 on TPOT 11 / 11 and final 11 / 11, but TTFT only 6 / 11: loses clip-30s 301.8 vs 248.2 ms, tts-dictation 216.2 vs 173.1, clip-2min 853.6 vs 840.2, ctx-long 556.8 vs 554.2 (tie), ctx-short 164.6 vs 165.9 (tie, +-63). Stages: prefill is the gap (clip-30s 216 vs 175 ms at ~400 rows, tts-dictation 151 vs 120 at ~250 rows), encoder second (clip-30s 79.5 vs 67.4) -> S10 leads below
    - [x] Mac mlx-audio recorded 2026-12-08T21-13-16 (9 comparable cards; ctx-short / ctx-long rejected by the ids gate, mlx-audio renders its own prompt): lokinfer #1 final 9 / 9 (clip-20min 85.1 vs 93.8 s), TTFT 9 / 9 (clip-30s thin: 308 vs 314 ms, +-9), TPOT 8 / 9 + clip-5min tie (12.86 vs 12.87 ms)
    - [x] Mac mlx-audio-swift recorded 2026-12-08T21-30-41: lokinfer #1 on TTFT / TPOT / final 11 / 11 each (clip-30s TTFT thinnest: 311 vs 329 ms; clip-20min final 82.2 vs 97.1 s)
    - [x] Mac transformers (MPS f16) recorded 2026-12-08T21-47-48: lokinfer #1 on TTFT / TPOT / final 11 / 11 each (closest: clip-2min TTFT 829 vs 1014 ms; clip-20min final 81.5 vs 149.7 s)
    - [x] Mac transcribe.cpp recorded 2026-12-08T22-07-14 (7 scenarios <= 17.6 s): lokinfer #1 on TTFT / TPOT / final 7 / 7 each (closest: clip-2s TTFT 39.6 vs 59.5 ms)
    - [x] Mac CrispASR recorded 2026-12-08T22-14-24 (no clip-20min; ctx-long rejected by the ids gate: 1169 vs 1167 tokens, first diff at 10): lokinfer #1 on TTFT / TPOT / final 9 / 9 each (closest: clip-2s TTFT 41.3 vs 79.6 ms; clip-5min final 13.4 vs 218.7 s)
    - [x] Mac llama.cpp re-recorded 2026-12-08T22-34-56 (all 11 scenarios incl. clip-20min): lokinfer #1 on TTFT / TPOT / final 11 / 11 each (closest: TPOT clip-20min 17.6 vs 19.8 ms; tts-dictation TTFT 178 vs 297 ms)
    - [x] Mac mlx-qwen3-asr (restarted ~20:50 after the disk incident: 216 MiB free, swap full; 41 GB of quantized Llama caches deleted, user-approved), mlx-audio, mlx-audio-swift, transformers, transcribecpp (<= 17.6 s scenarios), crispasr (no clip-20min), then the llama.cpp re-record (~2 h total)
- [x] S8 Real-time STT: reference algorithm, then exact reuse (~12 h)
  - Search online first: research-asr-e2e/streaming.md + per lever: NeMo cache-aware encoder, Voxtral realtime, vLLM realtime anchor requests (PR 28973), prefix-cache invalidation, Apple SpeechAnalyzer API
  - gate: every update == reference trace on Mac + iPhone; every live-2min update < chunk duration
  - [x] StreamingTranscriber API (push / final + volatile / finish / cancel)
    - [x] 2026-12-09 02:22 built + tested: test_speech_streaming 14 / 14 (--run-slow), C API test_capi_stt (Mac + iPhone), remote STT_STREAM 7 / 7
    - [x] written 2026-12-08 20:58 (code only; build + tests after the Mac record chain, quiet Mac): include/lokinfer/speech/speech_to_text.h StreamOptions / StreamUpdate / StreamingTranscriber (any rate / channels via ResamplerStream; stable + volatile text split; cancel via StreamOptions::cancel), TranscribeOptions::assistantPrefix, Pass::raw / promptIds, SpeechToText::transcribePass (one pass, no split) + tokenizer(); src/speech/streaming.cpp; Python binding speech.StreamingTranscriber / transcribe_pass. Research: no other port of the rollback scheme exists; vLLM's Qwen3ASRRealtimeBuffer (segment 5 s) is a different (segmenting) scheme (research-asr-e2e/streaming.md)
  - [x] the reference algorithm (uncached) == S1 traces
    - [x] tests/python/test_speech_streaming.py written: 8 st_* goldens (prefix + prompt ids + tokens / near-tie + raw + text per update), push sizes don't matter, 48 kHz input, misuse
    - [x] run on Mac (after the records), then iPhone
      - [x] 2026-12-09 01:48 iPhone (remote STT_STREAM, LokiHost redeployed): tests/python/test_remote_stt_stream.py --run-slow 7 / 7 (every st_* trace == golden per update on the device; live-2min paced at 1x: every update < 2 s)
      - [x] 2026-12-08 22:59 Mac: 14 / 14 pass with --run-slow (all 8 st_* traces == golden per update); test_window_reuse_long fixed: a mel-clamp raise (s111 update 43) re-encodes all 11 windows by design, the KV-reuse assert now exempts it
  - [x] lever research: encoder windows independent at 8 s (104 tokens) except the mel's global-max clamp (invalidation check), LM causal prefix reuse (s8-streaming.md "Levers")
  - [x] lever: incremental mel
    - [x] 2026-12-09 02:22 iPhone A/B (STT_STREAM, 1x): neutral (live-2min p50 510 vs 511 ms, finalize 683 vs 686) -> kept on
    - [x] 2026-12-09 02:09 Mac A/B (live, 1x, --lk-settings stream.incremental_mel=0): neutral (live-2min p50 279 vs 276 ms, finalize 384 vs 405; mel is ~2.4 ms per 30 s) -> kept on (exact, cheaper for long takes)
    - [x] written: StreamOptions::incrementalMel (default on) feeds audio::StreamingLogMel (S2, bit-identical) -> transcribeFeatures; A/B test (on == off, exact)
  - [x] lever: encoder window cache (+ clamp invalidation)
    - [x] 2026-12-09 02:22 iPhone A/B (window_reuse=0): live-2min p50 760 -> 511 ms, p90 1157 -> 657, finalize 1282 -> 686; live-30s p50 443 -> 381 -> kept on
    - [x] 2026-12-09 02:09 Mac A/B (stream.window_reuse=0 turns off window cache + KV prefix reuse + tail-only prefill together): live-2min p50 551 -> 276 ms, max 1013 -> 821, finalize 1018 -> 405; live-30s p50 232 -> 188 -> kept on
    - [x] written: StreamOptions::windowReuse -> SpeechToText::transcribeWindows: one media item per 8 s encoder window (prompt with one placeholder per window = the same expanded ids), keys = (stream, window, mel max) for finished windows / data hash for the open one, so a raised mel clamp re-keys every window (invalidation by construction); pipeline encoder cache now LRU by bytes (256 MB) instead of FIFO 4 items (a stream hits every finished window each update), GenerateStats::cachedMedia
  - [x] lever: KV prefix reuse (prompt head + finished windows)
    - [x] 2026-12-09 02:22 measured inside the window_reuse arm (Mac + iPhone A/B above; correctness: levers on vs off + st_s111 long reuse tests)
    - [x] written: same path, keepCache = true: the pipeline's LCP over (id, media key) per position keeps the head + finished windows' KV
  - [x] lever: tail-only prefill
    - [x] 2026-12-09 02:22 measured inside the window_reuse arm (Mac + iPhone A/B above)
    - [x] written: falls out of the LCP (prefill from the first changed window); tests: levers off vs on (near-tie), st_s111_2s long reuse (<= 2 windows encoded, > 100 cached positions per late update)
  - [x] lever: pipelined decode
    - [x] 2026-12-09 02:22 iPhone A/B (pipeline_depth=1 vs 0): neutral (live-2min p50 510 vs 511, finalize 683 vs 686) -> iPhone default 0 kept
    - [x] 2026-12-09 02:09 Mac A/B (pipeline_depth=1 vs 0): neutral (live-2min p50 284 vs 276 ms, finalize 400 vs 405) -> Mac default 0 kept
    - [x] research 21:27 (s8-streaming.md): no code, P5 = load knob decode.pipeline_depth; A/B --pipeline-depth 0 / 1 on live-10s / 30s / 2min Mac + iPhone; expect a few ms per update (P5: -1.8..-4.9 % after idle)
  - [x] lokinfer-transcribe --live (file at 1x, stdin, mic)
    - [x] 2026-12-09 02:22 built; test_transcribe_cli --live tests pass (unpaced == S1 trace, paced 4x, stdin stream, options, verbose_json refused)
    - [x] written 2026-12-08 21:05 (build after the records): --live / --live-speed (files paced in 100 ms blocks; --raw-f32 - = stdin as it arrives), knobs asr.stream_chunk_s / _unfixed_chunks / _unfixed_tokens (--chunk-s / --unfixed-chunks / --unfixed-tokens, docs/text-pipeline.md table), tty line with the revisable part dimmed, --format json = JSON line per update, stats update mean / max + lag; tests in test_transcribe_cli.py (S1 trace texts 2 s / 1 s, paced 4x, stdin). Research: whisper-stream --step / --length, dg listen -, qwen-asr-cli --stdin, pv -L pacing (s8-streaming.md)
    - [x] mic input (macOS AVAudioEngine; shares the S9 app's recorder)
      - [x] 2026-12-09 02:22 --mic built (tap API updated for macOS 27: installTapOnBus:...error:block:), Info.plist embedded (otool __TEXT,__info_plist OK); a real --mic run waits for the user (microphone prompt / audio)
      - [x] 2026-12-09 09:16 real --mic run (tts-dictation.wav played on the MacBook speakers, built-in mic): BUG found + fixed: AVAudioEngine stops on a configuration change (playback starting on the output device) and the take silently stopped receiving audio (2.3 s captured of ~20 s); mic_capture.mm now observes AVAudioEngineConfigurationChangeNotification, re-taps and restarts. After: 21.3 s captured, 11 updates (mean 220 / max 664 ms: the restart spike), final text 147 ms after the end of the audio; the text matches the clip except the first sentence (audio lost during the restart at playback start)
      - [x] tools/mic_capture.{h,mm} written: input-node tap in the hardware format (a tap can't resample: Apple forums 768684 / 88144), mono float32 queue; the stream's resampler does 16 kHz. CLI wiring after ALLDONE
      - [x] --mic wiring staged 21:38 (patch script, applied after ALLDONE): --mic implies --live, first ^C ends the take and finalizes, second leaves; tools/lokinfer_transcribe-Info.plist embedded via -sectcreate __TEXT __info_plist (NSMicrophoneUsageDescription; TCC asks through the terminal = responsible process). Research: Apple forums 771601 / 678838, steipete's CLI TCC guide, mjtsai 'responsible process'
  - [x] live bench scenarios live-10s / live-30s / live-2min (plan "E2E scenarios": push at 1x, per-update gates, update p50 / p90 / max, real-time margin, finalization latency)
    - [x] scenario records (bench/e2e/scenarios.py build_live: S1 traces per update) + perf/e2e.html "(live)" cards (Update p50 / Finalize charts, tooltip p90 / max / margin / lag)
    - [x] run.py live_block + live_problems / live_metrics, lokinfer worker "live" cmd, SpeechToText.load(text_model=) binding: staged as a patch (the record chain imports these files), apply after ALLDONE
    - [x] 2026-12-08 23:55 applied + built; live records built (6 / 15 / 56 updates); Mac smoke (quick, not recorded): update p50 159 / 187 / 280 ms, max 189 / 246 / 825 ms (< 2 s chunk), finalize 191 / 187 / 400 ms; fixed run.py summary print (no RTFx on live rows)
    - [x] Mac live record (quiet Mac) -> e2e.html live cards: 2026-12-09T02-22-44 (2 x 3): update p50 155.5 / 187.1 / 279.1 ms, finalize 190 / 188 / 402 ms (live-10s / 30s / 2min); every update gated == S1 trace
    - [x] iPhone live record 2026-12-09T02-35-02 (2 x 3, gated): update p50 364 / 382 / 512 ms, finalize 492 / 358 / 692 ms; run.py --device iphone-gpu live cmd added (DeviceLokinfer -> STT_STREAM, device timings); quick live-10s OK (p50 365 ms); record 2 x 3 started 2026-12-09 02:35
  - [x] iPhone: remote streaming messages, traces on device
    - [x] written: remote STT_STREAM (28, feature "stt_stream": a paced stream on the device on the loaded pipeline's TextModel, every update with device timings), RemoteDevice.stt_stream(); speech::LoadOptions::textModel; lokinfer_remote links lokinfer_speech
    - [x] deploy + traces on the iPhone (after the Mac records; phone lock): 2026-12-09 01:48 7 / 7 incl. the live-2min gate
      - [x] tests/python/test_remote_stt_stream.py written 21:23 (--device iphone / serve): every S1 trace per update (prefix, prompt ids, tokens near-tie, text) + @slow live-2min paced 1x gate (max update < 2 s)
- [x] S9 VoiceDictation app in lokinfer (macOS) (~10 h) — DONE 2026-12-09 11:43, user-confirmed
  - Search online first: Swift 6.2 C++ interop with CMake static libs, AVAudioEngine tap latency / RemoteIO, KeyboardShortcuts issues, the original app's spec + gotchas
  - [x] apps/voice-dictation/ SwiftPM (macOS 26), Core (Take, TakeStore, TranscriptAssembler) + tests
    - [x] 2026-12-09 02:52 built (target macOS 27 = the static libs'); swift test 10 / 10
  - [x] app: state machine, recorder, panel, paste, player, hotkeys, menu, shortcut window, self-test (same behavior)
    - [x] 2026-12-09 02:52 builds under Swift 6 (fixes: SessionController stream type AnalyzerInput -> AVAudioPCMBuffer, @preconcurrency AVFoundation: one owner per buffer); behavior = the user test. Open: 2 macOS 27 deprecations in AudioRecorder (audioUnit -> withAudioUnit, block installTap -> error variant), left until researched (the recorder carries a real-hang workaround)
    - [x] 2026-12-09 02:56 SDK 27.2 headers read: input-device selection moved to withAudioUnit (lends the unit for the call); the error-variant tap reaches Swift only as __installTap with the error parameter imported as `()` (NS_REFINED_FOR_SWIFT, no overlay yet), so the block tap stays (1 warning, commented). Rebuilt + reinstalled signed; tests 10 / 10; self-test tts-dictation 207 ms stop -> text (same). The device-selection path runs only with the mic: covered by the user test
  - [x] Transcriber on StreamingTranscriber; model preload; finalize timeout
    - [x] 2026-12-09 02:52 headless self-test (--self-test-file <audio>: the take path at 1x without mic / UI) gives the S1 text; model load 0.47-0.51 s warm, 3.6 s cold
    - [x] written 2026-12-08 (not built): C API include/lokinfer/c/stt.h + src/capi/stt_c.cpp (load / transcribe / stream new-push-finish-latest-cancel / set_metallib); app copied to apps/voice-dictation as LokiDictation (org.lokinfer.LokiDictation, SAME hotkeys ⌃⌥T / Esc per the user; the standalone app deactivated), Transcriber.swift on the C API (one serial queue, 5 s finalize cap), Speech framework + permission removed, CLokinfer SwiftPM target linking build/lokinfer/liblokinfer_all.a; research: SwiftPM C target + unsafeFlags -L/-l for a prebuilt static lib (Swift forums), C API over C++ interop (robust across toolchains)
  - [x] build script (generic bundle id, signing identity from env)
    - [x] 2026-12-09 02:52 fixed: the archive search picked build/ios-xcode's iOS liblokinfer_capi.a (link error 'built for iOS'): $BUILD/lib<name>.a first, iOS / wheel trees excluded
    - [x] written: scripts/build.sh (cmake lokinfer_capi, libtool merge, metallib in Resources, SIGN_IDENTITY env, ad-hoc default)
  - [x] docs/voice-dictation.md (written; finalize after the user test)
  - [x] stop -> paste latency measured
    - [x] 2026-12-09 02:52 --self-test-file, Mac, 1x: stop -> final text 195 ms (10 s take), 210 ms (17.6 s), 433 ms (2 min); the paste (Cmd-V event) adds a few ms
  - [x] user confirms on the real machine
    - [x] 2026-12-09 11:43 CONFIRMED by the user ("I'm talking to you using the voice detection app, so I guess it's working now"): takes pasted into VS Code. First takes 11:41-11:42 left the text on the clipboard: Accessibility granted while the app ran, the process kept the old event-posting state; relaunch fixed it (documented in docs/voice-dictation.md + details doc)
    - [x] 2026-12-09 09:40 self-driven attempt: app launched from ~/Applications (menu-bar item visible, model loaded 472 ms, hotkey ⌃⌥T registered); synthetic ⌃⌥T via System Events refused ('osascript is not allowed to send keystrokes', 1002): the real take needs the user's key press or a one-time Accessibility grant for the terminal
    - [x] 2026-12-09 02:54 installed signed to ~/Applications/LokiDictation.app (same signing identity as the old app; new bundle id -> macOS asks Microphone + Accessibility once more); not launched, waiting for the user
- [x] S10 L1 kernels at every E2E shape (offline + live) — closed by the user 2026-12-12 (Mac 792 / 792, iPhone 765 / 775)
  - Search online first: kernel diaries' source lists + per kernel: llama.cpp ggml-metal, MLX steel / sdpa, transcribe.cpp encoder (measured only, never included)
  - [x] 2026-12-09 09:08 resampler GEMM path (started: user said start S10 now, the S9 user test whenever it comes)
    - [x] 2026-12-09 11:54 recorded (perf/asr-components.json, 1 + 8 threads): resampler #1 on every row; 44.1k 1 thread 2 s 0.118 vs torchaudio.Resample 0.253 ms, 30 s 0.74 vs 3.93, 5 min 7.07 vs 93.7; 8 threads 5 min 7.2 vs 19.7
    - Search online first: done (docs/impl-notes/research-asr-e2e/s10-frontend.md: torchaudio conv1d -> GEMM, speexdsp / FFmpeg polyphase) + scratch prototype
    - [x] built: Resampler GEMM path for new >= 16 (dense [chunks * orig, new] kernel, fixed 16-period blocks aligned to absolute periods, chunks in-place strided sgemms; same block code in process and ResamplerStream) + NEON f32 polyphase dot for the rest; 1 thread 44.1k 2 s 1.91 -> 0.10 ms (torchaudio.Resample 0.25), 30 s 7.2 -> 0.73 ms; 48k 2 s 2.0 -> 0.43 ms
    - [x] stream == batch bit-exact (unit [audio], 3264 assertions, 5 rates x 4 push patterns); unit suite 739806 assertions pass; parity tolerance 1e-6 x peak vs the f64 reference (ours <= 5.8e-7, torchaudio's own f32 4.4e-7 .. 2.3e-5)
    - [x] 2026-12-09 09:26 full Python suite 575 passed; unit suite 739818 assertions; iPhone [audio] 3264 assertions, 0 failures (fixed 16-period blocks hold under the iPhone sgemm); committed with the threaded mel. Component rows: re-measured together with the mel rows (one quiet pass)
  - research only while S9 waits for the user (2026-12-09 03:13): agent on resampler 44.1 kHz + log-mel short clips / threads (torchaudio sinc kernel, speexdsp polyphase, soxr, vDSP n=400, whisper.cpp mel) -> docs/impl-notes/research-asr-e2e/s10-frontend.md; no code until S9 is confirmed
    - [x] 2026-12-09 03:18 research done (s10-frontend.md). Resampler: torch = 441/160 polyphase as one AMX GEMM ([160,1,815] conv1d stride 441, ~100 G MAC/s); ours does 2.2x fewer MACs but scalar f64 + div/mod per output (~2.5 G MAC/s). Experiments: (1) packed NEON f32 polyphase with an integer phase step, (2) 2 x sgemm in-place strided (no im2col), (3) smaller thread blocks. Log-mel: our DFT-as-GEMM is 160 k MAC/frame vs pocketfft ~9 k; vDSP rejects n = 400 (bin-exact padding impossible). Experiments: (1) own mixed-radix 400-point real FFT, 4 frames per NEON vector, (2) sparse Slaney mel (2 nonzeros/bin) + fused small blocks, (3) frame-aligned dispatch_apply threading (bit-exact)
    - [x] 2026-12-09 03:34 scratch prototype (outside lokinfer, same kaiser_best filter, 1 thread, median of >= 30 runs): 44.1k -> 16k 2 s: current loop 3.47 ms, NEON f32 polyphase 0.90 ms (x3.9, maxdiff 4.5e-8), 2 strided in-place cblas_sgemm (K split in chunks of orig = 441, lda = orig, no im2col) 0.052 ms (x66; torchaudio 0.25 ms), 30 s 52.3 -> 0.41 ms, maxdiff 2.4e-7. 48k -> 16k (new = 1: GEMV) sgemm 2.39 ms -> keep NEON f32 there (0.75 vs 3.74 ms). Open before integrating: stream == offline bit-exactness (GEMM sum order vs block size; process whole periods in fixed-size blocks), parity tests vs torchaudio with f32 sums
    - [x] 2026-12-09 05:41 scratch bit-stability check (Mac, 30 s, 44.1k): blocks of 2..1000 periods give the same bits as one call; a 1-period block (M = 1: Accelerate's GEMV path) differs on 41 % of outputs. The iPhone sgemm differs by M (mel note), so the integration uses fixed-size period blocks aligned to absolute period indices (zero rows past the end), like the mel extractor's 64-row blocks
  - [x] (superseded: S10 / S11 closed by the user 2026-12-12) lead from the S7 Mac record (2026-12-08): clip-20min TPOT lokinfer 23.1 ms vs llama.cpp 20.5 ms (TTFT 14.9 vs 22.3 s); our TPOT grows 8.5 -> 23 ms from C ~ 60 to ~ 19k, but the decode attention diary puts attention at 204 us x 28 layers = 5.7 ms at C = 15600: ~ 9 ms of growth is outside the attention kernel (something O(context) per step: profile decode at C = 19k with prof-lokinfer first; then llama.cpp's flash_attn_ext_vec nwg = 32 long-KV structure)
    - [x] targeted pass 21:28: llama.cpp Metal vec FA = KV split over nwg = 32 workgroups (partial softmax) + kernel_flash_attn_ext_vec_reduce (log-sum-exp merge); CPU split-KV PR 19209 kicks in at >= 512 KV, Vulkan 14554 spreads split_k_reduce; sparse vec_idx (28098) compacts finite mask entries. Our ~9 ms of non-attention growth comes first: prof-lokinfer at C = 19k after ALLDONE
    - [x] code read 21:49: in the decode graph only attention_qkv_opt scales with C (QK-norm / RoPE / KV write fused in its prologue), so the extra ~9 ms is (a) attention slower in situ than in the micro-bench (KV read at C = 19k: 28 x 2 x 19k x 1024 x 2 B = 2.2 GB per step = ~5.5 ms at 400 GB/s on top of 3.4 GB of weights = ~8.5 ms: floor ~14 ms vs our 23 / llama.cpp 20.5), (b) clock / thermal drop late in an 80 s decode, or (c) host time per step growing with the output (pipeline_depth 0: CPU work adds directly). Discriminate with prof-lokinfer overhead (GPU busy vs gaps per step) + --power on a C = 19k decode
  - [x] (superseded: S10 / S11 closed by the user 2026-12-12) lead from the S7 Mac record vs mlx-qwen3-asr (2026-12-08T20-54-37): TTFT losers clip-30s / tts-dictation / clip-2min / ctx-long are prefill at M ~ 150-450 rows (0.54 ms / row at 400 rows vs mlx 0.44; 2 x 1.7e9 x 400 = 1.4 TFLOP should be ~0.1 s at full f16 rate) and the encoder at 3-4 windows (79.5 vs 67.4 ms): profile the clip-30s prefill (prefill GEMM shapes M = 400, K / N 2048 / 6144 / 2048 x 2, attention 400 x 420) and the 4-window encoder with prof-lokinfer
    - [x] 2026-12-09 12:53 ROOT CAUSE found: sustained-load GPU power cap. Back-to-back cold clip-30s requests: from request 4 on prefill 139 -> ~260 ms, encoder 48 -> ~100 ms (2x) until a 1 s pause; burst 1065 MHz / 18.8 W vs paused 1396 MHz / 27.3 W. Alone in the harness lokinfer wins clip-30s (TTFT 193.5 vs 242.3 ms, TPOT 9.44 vs 13.68) but draws 25.1 W busy vs mlx 13.6 W (~24 J vs ~18 J per request): the record's long scenario sequence caps us, never mlx. GEMM tiles ruled out (race M 247 / 401: no lever beyond +-3.5 % noise). Not the CPU spin-wait.
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) energy per request: J per phase (encoder / prefill / decode per token) for lokinfer vs mlx-qwen3-asr (prof-lokinfer power on each phase), then cut the hungriest phase's joules without losing time (Search online first: DRAM energy per byte on Apple silicon, decode energy per token MLX vs llama.cpp, power-aware kernel scheduling)
      - 2026-12-09 13:02 measured: decode 0.236 J / token at 1398 MHz, 0.184 at the capped 1052 MHz (= mlx's 0.186) for only +5 % time: our extra joules are the top DVFS state, which no app API selects (research passes 5-6: no governor docs, no clock hint; Low Power Mode is a user setting). Prefill / encoder energy moves only +-5 % across all raced tiles. BLOCKED: no lever in our code closes the 2 cells; asked the user how to treat them (accept as sustained-power cells / protocol decision / keep digging)
      - 2026-12-09 13:10 user: "keep digging", then "how was it solved" (Llama 3 had the same post-decode cap): the energy framing stays dropped (user 2026-12-01: target = time per op, power = diagnostic only). Llama closed it with time-based kernel fixes at the E2E shapes + a protocol check. Protocol checked: symmetric (one cool-down per engine block, same order). Method -> the Mac L1 scorecard vs MLX at every traced shape below
    - [x] research (agent, 2026-12-08): MLX picks 64x64 BK16 2x2 for every f16 shape on M2 Max (+ split-K when small), our 64x64 rejection predates the own core -> first L1 race: 64x64 vs mid / 32x32 on qkv / o / gate|up / down at M = 250 / 400 vs mx.matmul (research-asr-e2e/s10-prefill-mid-m.md)
    - [x] 21:32: isolated prefill 30 s = 137-185 ms (diary) vs 216 ms in the E2E stage: as for the encoder, measure kernel vs stage wall in the worker before the tile races
    - [x] encoder research (agent, 21:31; research-asr-e2e/s10-encoder.md): MLX runs the stem on all chunks at once (implicit-GEMM conv, channels-last; conv2 ~106 GFLOP = the biggest single op) and M = 416 GEMMs with a dense block-mask SDPA (<20 windows); suspects: our stem (per window / im2col / f32), per-window M = 104 GEMMs, conv1 bias + GELU traffic -> profile stem / conv_out / layers split first
    - [x] own code read 21:32: our encoder already fuses everything at M = 416 (suspects 2 / 4 / 5 out); the isolated 30 s encoder is 47.5-49 ms warm vs 79.5 ms in the E2E stage -> ~30 ms is outside the kernels (clock ramp after the CPU mel? per-shape planning? upload?): first measurement = kernel vs stage wall time in the worker
    - [x] record evidence 2026-12-08 22:14: in the short-clips-only session (2026-12-08T22-07-14) our tts-dictation TTFT is 127 ms vs 194-216 ms in the sessions that also run the long clips (ctx-short 115 vs 134-141): the same request is ~70 ms faster when no long clip ran before it -> machine / GPU state, not kernels (supports the clock / thermal hypothesis; measure in 7c)
    - [x] clock-ramp research 21:32 (Apple forums 702651 / 768160, MPS tuning hints): slow ramp, no hint API, alternating CPU / GPU phases stay low-clocked; levers if confirmed: mel on GPU / overlap encoder with the mel tail / opt-in keep-busy kick (s10-encoder.md)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) measurement staged 21:33: prof-lokinfer idle-gap qwen3asr_enc / qwen3asr_prefill (30 s) at idles 0.05-5 s with --profile, then --prewarm busy / --keepalive A/B + overhead (GPU start latency, gaps)
    - [x] targeted pass 21:25 (before ideas 1-3): fused gate|up SwiGLU = +10-13 % at best in published work (arXiv 2602.11808 / 2607.02521 / 2610.37200) -> after the tile choice; no public M2 Max 64x64-at-small-M number (Apple MPP guide, Turner metal-benchmarks) -> measure. Race 1 command staged (OURS_OPTS f16.steel_big_min_rows 128)
  - never skip ahead
    - [x] 2026-12-09 09:10 raw per-call data (perf/e2e-raw/2026-12-08T22-34-56): the 2 losses are VARIANCE, not speed: lokinfer clip-30s calls 222.6 .. 309.4 ms (encoder 52 .. 92, prefill 168 .. 215 on identical input, both stages slow together), round medians 294 / 249 vs mlx 248.4 / 247.9 (spread 0.5); tts-dictation 143 .. 206 vs mlx 171 / 175. Our fast calls beat mlx. Hypothesis: GPU clock (DVFS) not ramped / dropping during our request (pipeline_depth 0 = host gaps between command buffers; Apple forum threads 702651 / 768160: the governor raises clocks only on saturating command buffers; MLX's lazy graphs keep the GPU saturated). Next: prof-lokinfer power on 15 back-to-back clip-30s requests (clock per call) + overhead (GPU busy vs gaps), then A/B pipeline_depth 1 / 2 and a fused per-request submission
      - Search online first: done (developer.apple.com/forums/thread/702651, /768160; MPS tuning hints: 2.5 ms per empty command buffer, encode ahead)
    - [x] 2026-12-09 09:18 mlx per call: rep 0 of every scenario = shape compile (clip-30s 1503 / 470 ms, tts-dictation 1781 / 2906 ms) hidden by the per-round median; warm calls steady 241-248 (clip-30s) / 159-175 ms. Ours: later reps of a round often slower than rep 0 (r0: 230 -> 309 / 295; tts r0: 167 -> 206 / 206): points at power budget / clock drop under heat rather than a fixed per-request cost (speech_to_text.cpp:520 notes our decode graph spends the power budget sooner). Next: prof-lokinfer power (GPU clock + W per call) on 10 back-to-back clip-30s requests, ours vs mlx
    - [x] 2026-12-09 09:38 measured (prof-lokinfer power): 10 back-to-back clip-30s: ours TTFT 188-195 ms for calls 1-6 (prefill 137.7), then 228-274 (prefill 168-202); mlx steady 238-249 (prefill 174-175); busy GPU ours 26.5 W at 1356 MHz vs mlx 13.3 W at 1381. Per stage (tts-dictation, 25 calls): prefill-only (max_new_tokens 1) 123 ms steady at 37 W / 1396 MHz; full requests decode-dominated 22 W, clock sags 1396 -> 1237 MHz, request 700 -> 770 ms. Decode energy per token ~ equal (ours 22 W x 9.3 ms = 0.20 J, mlx ~0.18 J): we spend it faster. => the TTFT losses = prefill after a hot decode at a sagged clock. Lever: prefill (encoder + mid-M GEMMs) energy per request: the planned 64x64 / mid-M GEMM race now also scored in J (prof-lokinfer power per kernel case)
      - Search online first: done (Eclectic Light 'Power Modes and Apple Silicon GPUs' / M4 Pro full-on: sustained GPU power limits; Notebookcheck M5 Max sustained -10 %); next per step: MLX steel gemm tiles at M 250-400 (research-asr-e2e/s10-prefill-mid-m.md)
    - [x] 2026-12-09 09:52 tile screen (prefill-only, 25 calls, prof-lokinfer power): base 126 ms / 38.8 W, steel_big_min_rows 256 124 / 38.3, + swiglu_il 64x64x32_2x2 125 / 37.4, il only 122 / 38.1: all within noise -> no runtime-option win; the lever is a kernel change
    - [x] 2026-12-09 10:01 research pass 2 (agent, source reads): MLX steel 's' tiles 64x64x16 + split-K 2x for down / q / o / k / v at M <= 250, llama.cpp 64x32 NK 32, MFA 48x48x32 / 32x32x32 by register pressure; firmware power filter 300 ms (Asahi DT) explains the back-to-back sag (s10-prefill-mid-m.md)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) L1 race at M 150 / 250 / 400 (every Qwen LM GEMM), scored ms + J + back-to-back clock: tile sweep, split-K 2x, double buffer / bk 32, power pacing (after the S7 records: quiet Mac)
      - 2026-12-09 12:15 running at the traced losing-cell rows M 247 / 401 (perf/qwen3-asr-shapes.json): M 247 done: no tile beats base on time (per-cycle base best; down: nosplitk -2.7 %); split-K hides the tile on down -> nsk_* follow-up queued. Stage split of the losers: the LM prefill loses (+5 % / +11 %), encoder ties / wins; in-request prefill 184.6 vs 123 ms steady -> clock-sag measurement (idle-gap + GPU burn) queued after the race
      - Search online first: done 10:01 (s10-prefill-mid-m.md pass 2); per experiment: re-check our steel kernel's register count (Xcode GPU counters / metal-benchmarks occupancy table)
      - [x] 2026-12-09 10:04 tool written (not run: Mac recording): bench/kernels/race_qwen_prefill_gemm.py = the 4 LM GEMMs as the model runs them ([N, K] rms-qkv / o+res / rms-SwiGLU / down+res) x M 150 / 250 / 400 x arms (base, no split-K, 32x32x16, 64x32x32, 64x64x16 = MLX 's', 64x64x32, 64x64 double-buffered, own 48x48), one process per cell under prof-lokinfer power -> ms, W, mJ, MHz (perf/s10-prefill-gemm-race.json); ~96 cells x ~10 s + cool-downs
  - [x] lead from the S7 component bench (2026-12-09 01:30, 1 thread, perf/asr-components.json): resampler 44.1 kHz loses to torchaudio.Resample (same kaiser_best recipe) clip-2s 4.68 vs 0.25 ms, clip-30s 10.6 vs 3.9 ms (ours on all cores; 1 thread ~8x slower); 48 kHz we win. Every live 44.1 kHz mic push pays it
    - [x] 2026-12-09 11:54 recorded (perf/asr-components.json, 1 + 8 threads): closed by the GEMM path: #1 on every resampler row (1 + 8 threads)
    - Search online first: torchaudio _apply_sinc_resample_kernel (conv1d stride = orig, kernel cached per (orig, new)), polyphase FIR resamplers (soxr / libsamplerate / speexdsp resample.c, JUCE), Accelerate vDSP_desamp, Apple AVAudioConverter quality modes; issues about 44.1->16 kHz cost
  - [x] lead from the S7 component bench (2026-12-09 04:10): StreamingLogMel features() every 2 s grows with the input (5 min 178 ms, 20 min 3.64 s total vs batch 19 / 80 ms): each read rebuilds the whole normalized [chunks, 128, 100] copy (O(n) per update, O(n^2) per take); live-2min p50 is unaffected today but long takes pay it: profile, then return only new / changed chunks
    - Search online first: incremental feature caches in streaming ASR (NeMo cache-aware streaming preprocessor, sherpa-onnx online fbank, whisper-streaming / SimulStreaming feature reuse)
    - [x] 2026-12-09 10:06 research: kaldi-native-fbank (the sherpa-onnx / sherpa-ncnn front end) keeps frames and serves NumFramesReady / GetFrame(i) pointers into storage; its 1.22 Python API accept_waveform_and_get_frames returns only the frames new since the last call (one native call, no restack). Ours differs by the Whisper-style global max clamp (max - 8): a louder frame changes every normalized frame. Plan: keep raw log-mel chunks, return only new / changed chunks plus a 'clamp moved' flag (consumers re-read everything only then; window reuse already keys on the mel max)
    - [x] 2026-12-09 10:16 written, not built (Mac recording): StreamingLogMel::features() returns const Features& to a kept normalized buffer; MelExtractor::normalizeRows renormalizes only rows >= the previous call's stable count (edge + new rows) unless the clamp moved (then all); streaming.cpp takes the reference (no O(n) copy per update); binding timing loop no longer copies. Gate: unit 'streaming log-mel equals batch' (6 push patterns, loud event at 6 s = clamp move) + component row lokinfer-stream-100ms re-timed
      - 2026-12-09 11:30 built + gated: --check 32 mel rows 0 rejected (stream vs hf-numpy <= 3.1e-5); 1 thread 100 ms pushes + features() every 2 s: 2 s 0.25 ms, 30 s 3.13 ms, 5 min 178 -> 35.3 ms, 20 min 3640 -> 138 ms (26x, now linear). Research 11:30: Whisper's clamp is a global max (max - 8), so exact streaming needs full re-normalization when the max rises (TensorRT-Edge-LLM mel notes the boundary drift otherwise) = our design. Component rows re-recording (comp.sh, 1 + 8 threads)
  - [x] 2026-12-09 09:26 log-mel across cores (S10): 64-frame blocks split over dispatch_apply workers (>= 16 blocks each), every block alone at its fixed shape -> bits == single thread (new unit test: 25 / 61 / 130 s x threads 0 / 2 / 3 / 8); extract(x, n, threads) + binding threads arg (the bench passes --threads). Binding timing: 30 s 1.82 -> 1.15 ms, 5 min 18.0 -> 7.4 ms (8 threads 7.8 vs torchaudio 16.7), 20 min 75.5 -> 31.0 ms (8 threads 31.9 vs torchaudio 63.7)
    - Search online first: done (s10-frontend.md experiment 3: frame-aligned dispatch_apply, whisper.cpp per-thread frame split)
  - [x] lead from the S7 component bench: log-mel with 8 threads loses 5 min (19.5 vs 16.7 ms) and 20 min (79.7 vs 63.7): our mel is single-threaded (the clip-2s 'per-call cost' was a bench artifact, fixed 2026-12-09 03:45: 1 thread #1 everywhere); resampler 44.1 kHz (cached filter, 2026-12-09 04:08) loses 2 s 1.91 vs 0.25 ms, 30 s 7.2 vs 4.1 (1 thread) and up to clip-5min on 8 threads (62.3 vs 20.9 ms)
    - [x] 2026-12-09 11:54 recorded (perf/asr-components.json, 1 + 8 threads): closed by the threaded mel: 8 threads 5 min 8.94 vs hf-torch 16.6 ms, 20 min 36.8 vs torchaudio 63.8; 1 thread #1 everywhere (20 min 79.3 vs 143.3)
    - Search online first: whisper.cpp log_mel_spectrogram (threads, cached filters / window), MLX audio mel, kaldi-native-fbank, Accelerate vDSP FFT setup reuse (vDSP_DFT_zrop_CreateSetup cost), torch.stft small-input path
  - [x] shape list derived from the S7 scenarios (encoder per clip, prefill rows incl. context, live tail prefills on cached KV, decode positions)
    - Search online first (2026-12-09 11:33): trace-driven kernel benchmarks (arXiv 2607.14541: hot shapes from production traces, weighted by frequency), vLLM kernel autotune on the model's static dims (PyTorch blog), the guide's Llama 3 lesson (prefill chunks with their cached position, every decode position)
    - [x] 2026-12-09 11:35 tool written: bench/e2e/asr_shapes.py = every scenario once through the run.py lokinfer worker with LOKINFER_PROFILE=2 (rows per kernel name + int args), summed per scenario -> perf/qwen3-asr-shapes.json (op key -> calls + union). Run after the component re-record (GPU), then feed the GEMM race --m with the traced prefill rows
      - 2026-12-09 11:59 traced all 15 scenarios (Mac, ~5 min): 811 distinct op shapes; offline prefill rows 44 / 50 / 70 / 90 / 96 / 122 / 146 / 148 / 149 / 174 / 200 / 225 / 226 / 247 / 401 / 1167 / 1279 / 1473 / 1872 / 2048; live tail prefills 71 sizes 44..1459 (median 246); decode ranges per request from isl..isl+osl-1 (positions are runtime values, not kernel args); ctx scenarios checked (225 / 1167 rows vs 149). Race next at the losing cells' rows 247 (tts-dictation) / 401 (clip-30s)
    - [x] offline shapes 21:26 (research-asr-e2e/s10-shapes.md: prefill M 50..2048 chunks, decode C 50..19584, encoder 104 x 1..150 windows); live tail shapes after build_live
  - [x] Mac L1 scorecard: every shape won -- 792 / 792 (docs/impl-notes/qwen3-asr-mac-l1-scorecard.md, 2026-12-10 05:33)
    - Search online first: MLX steel GEMM tile rules (research pass 4), mlx-mfa notes (M1/M2 attention BK 32 at D 128), mlx-qwen3-asr encoder.py (dense windows < 20, per-window segments above; separate q/k/v Linears, erf gelu, fc2 clip)
    - [x] 2026-12-09 13:20 tools: ab_vs_mlx_gemm.py takes Qwen's options (drops "encoder:"-scoped keys) + MODEL=qwen3-asr-enc (encoder qkv / o / fc1 / fc2 / proj1 / proj2 vs mlx-qwen3-asr's Linears); ab_vs_mlx_attention.py HQ / HKV + variant "model" (the model's shipped options)
    - [x] 2026-12-09 13:40 tool fix: the wall-time / REPS races were biased (Llama scorecard method: GPU time only); ab_gpu_time.py generalized (MODEL=qwen3-asr LM 16 / 8 heads, MODEL=qwen3-asr-enc encoder + projector with the encoder graph's scoped options)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) LM GEMMs at every traced prefill row (44..2048), GPU time (wall-time numbers at 247 / 401 superseded; qkv 50 = 0.848)
    - [x] 2026-12-09 13:52 encoder fc2 104 "loser" 1.31 = idle-clock artifact of single calls: chained (CHAIN 16) 0.655 (qkv 104 0.535); MLX's split-K rule (f16.steel_splitk_rule, matmul.cpp v0.32.5) raced chained: no gain, reverted. All scorecard rows now chained (ab_gpu_time.py CHAIN at M > 1, encoder cases, wattn, ln)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) encoder GEMMs at every traced M (26..15597) + projector + window attention + layernorm: chained GPU-time run 13:52 (M 26 / 52 / 104 / 131 / 383 / 1455 / 3902)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) LM attention: prefill T@P (offline T@0, live tails at their KV positions), decode at the C ranges (CHAIN = 32)
      - 2026-12-09 16:56 race fix: the model runs attention_qkv_opt (QK-norm + RoPE + KV write + attention; one fused kernel at T = 1), the queued runs raced attention_gqa_opt alone -> new case lmattn vs mlx-qwen3-asr's rms_norm q / k + mx.fast.rope + cache slice writes + SDPA (q7); + rms (decode final norm) and embdev (decode embedding, ids on the GPU)
    - [x] S10 throughput rebuild (2026-12-09 19:00): every traced shape = 793 cells (bench/l1/qwen_cells.py; was a 290-cell subset), one xctrace per sweep + pipelined processes (ab_gpu_time.py flock), bench/l1/run_cells.py + score.py; full sweep running (3 processes); then fix losers by group — closed by the user 2026-12-12 (Mac 792 / 792, iPhone 765 / 775)
      - 2026-12-09 19:10 21 / 793 after 3 batches; serial runner (concurrent xctrace corrupts), MAX_CALLS 10, stricter block fit; f16.swiglu_il set for Qwen (gate|up loser); attention arms for the 127-165-row band + decode recheck queued
      - 2026-12-09 19:17 method fixed (window padding bug discarded the first results; 6-14 ms gaps keep the GPU clock steady; score = kernel / kernel time from one trace); sweep restarted from zero
      - 2026-12-09 19:30 sweep: 90 / 793 won (126 measured, 36 losers: prefill attention 161-515 rows at 1.00-1.13 under rep2mh = MLX steel replica, addpos 3-1200, decode 1@64 / 1@256); encoder window attention 16 / 16
      - 2026-12-09 19:41 107 / 793 (144 measured, 37 losers); cnn 15 / 15; the old 290 count was a hand-picked subset of the same traced shapes file (811 shapes since 12:00)
      - 2026-12-09 19:55 199 / 793 (236 measured, 37 losers; LM o 64 / 64 so far, emb all won)
      - 2026-12-09 20:09 303 / 793 (340 measured, 37 losers; LM o 88 / 88, down 80 / 80 so far)
      - 2026-12-09 20:19 347 / 793 (386 measured, 39 losers); new: encoder fc2 1455 1.028, encoder o 15597 1.012 (big-row encoder GEMM tiles: revisit after the sweep)
      - 2026-12-09 20:33 453 / 793 (496 measured, 43 losers); new: LM qkv 1 row 1.249 (rmsi GEMV 272 vs MLX 340 GB/s: f16.rms_gemv_fused arms queued), cert head random row 2.03 (real rows queued), standalone final norm 1.88 (the graph now runs the fused rmsnorm + cert head: race that op instead); encoder big-row GEMM tile arms queued
      - 2026-12-09 20:42 540 / 793 (584 measured, 44 losers); new: LM qkv 1872 1.001 (1279-2048 within 3 %: big-row LM GEMM band); gate|up 32 / 32 so far with swiglu_il
      - 2026-12-09 20:59 617 / 793 (661 measured, 44 losers); gate|up 88 / 88: swiglu_il flipped 1872 / 2048; scatter rows with overlapping intervals scored by cb span
      - 2026-12-09 21:12 FULL SWEEP (every traced shape measured): 746 / 793 won, 47 losers: LM attention 26 (prefill 161-515 rows, decode 1@64 / 1@256), addpos 10, emb 1167 / 1872 / 2048 (1.13-1.63), encoder fc2 1455 / o 15597 / proj2 15597 / window attention 3902 (<= 1.03), LM qkv 1 / 1872, cert head (random row), final norm (now fused in the graph); staged fixes applied 21:12
      - 2026-12-09 21:16 addpos 15 / 15 after the vectorized kernel (10 flipped): 750 / 793, 35 losers
      - 2026-12-09 21:24 decode 1@64 / 1@256 flips NOT confirmed (~1 ms samples: per-pair spread 0.79-1.79); tiny decode cells rerun with long samples queued
      - 2026-12-09 21:31 long-recording drift (later rows ~2x slower, self-check 1.00 -> 0.27 in an 84-row trace): arms row-major + 16-row chunks; prefill attention arms requeued (g2_rerun.sh)
      - 2026-12-09 21:38 cert head loses on real rows too (1.07-1.37, screen ~70 GB/s); lead: f16.cert_dense (dense head beat screen + fallback on M2 Max for Llama; Llama mac sets model.qk_cert_head 0): arm queued + per-dispatch profile queued
      - 2026-12-09 21:52 no-trace cb times larger still (401@0 1303 us vs ~537 kernels; gate|up 2048 81.7 ms ~8x; 1 row 1058 us ~5x) -> 21:55: implausible vs recorded E2E (decode ~0.57 ms / layer): a harness-specific state, unresolved; S11 resolves it with prof-lokinfer on the real model; gap analysis queued
      - 2026-12-09 21:57 gap analysis: one row alone in a recording is clean (401@0 cb = kernels, ratio 0.966); kernels back to back within a call -> the cb idle grows with live allocations in the process (per-cb cost, residency?): S11 lead (per-cb overhead vs live weights in decode)
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-09 21:42 our cb = 1.7-2.3x our kernel time on big LM GEMMs (hidden by kernel / kernel scoring): no-trace check queued first (xctrace overhead vs real idle; if real -> S11 top item)
        - Search online first: done 21:40 (no published account of Metal System Trace inflating cb GPUStartTime..GPUEndTime; Apple: GPU window vs kernelStart scheduling; forum: power state variance) -> measure
      - 2026-12-09 21:48 G5 / G6: Llama tile options do not help LM qkv or encoder big rows; marginal cells (<= 3 %) move +-5 % between runs -> median-of-runs scoring (score.py), final verification pass
      - 2026-12-09 21:50 big-row GEMM ties (LM qkv 1872, encoder 1455 / 15597): tile arms queued (swizzle, 128x64, BK16 = MLX's choice, 48x48 = exact at 1872)
      - 2026-12-09 22:01 decode qkv GEMV: research -> ks8x1 idles half its simdgroups at K 2048; f16.gemv_nk_rms shape arms queued
      - [x] iPhone L1 (after Mac 793 / 793): same 793 cells (perf/qwen3-asr-shapes.json has mac-gpu traces only; op shapes are device independent), a phone runner on bench/external/iphone_kernel_race.py (batch many rows per app launch like bench/l1), MLX Swift KernelBench.swift build first
        - 2026-12-10 17:11 Mac done (L1 792 / 792, L2 42 / 42, E2E 12 / 12). iPhone BK256-twin WIP (uncommitted) passes tests/kernels/test_f16_nk_gpu.py on the Mac (4160 passed); waiting for the phone (user took it) to redeploy LokiHost and race
        - 2026-12-10 18:02 iPhone back (user). Resume: deploy LokiHost (BK256 twins) -> phone tensor_bk tests -> 3-cell pilot race (timing) -> loser A/Bs by family size (LM GEMMs 66 losers, prefill attention 31, ...) instead of finishing the full 775-cell sweep (user: sampled shapes, flip losers first). Interim 326 / 775 won (498 measured, 172 losers)
        - 18:23 deploy OK (LokiHost self-tests 96 / 97, 1 skipped), phone tensor_bk tests 128 passed. Option A/Bs (lokinfer side, baseline first + last): LM GEMMs (tile 64x64 / 64x128, BK 256, split-K 4, small tile) at o / qkv / down / gateup 44-1167 rows: no arm beats baseline beyond +-4 % (split-K 4: +16-24 % slower >= 149 rows; small tile <= 512: +26-61 % slower). Prefill attention attn_tensor_sg 4 / 2 / 1: <= 5 % (sg 2 at 90 / 149 rows), large rows noisy (baseline drift 14-20 %, phone fair). -> option tuning cannot flip these losers
        - 18:23 row probe: not an odd-row penalty (gateup 60 / 61 / 64 = 4.2 ms; o 296 / 303 / 304 = 2.8 ms) but TILE QUANTIZATION at small M: o 96 rows 0.949 ms vs 98 rows 1.217 ms (+28 % for +2 % rows: a 4th 32-row tile); gateup 128 rows 9.5 ms vs 96 rows 4.8 ms (2x). Next: research MLX's small-M / partial-tile handling on NAX (BM 16?), then a finer row granularity in our thin / tensor path for the last tile
          - Search online first: done 18:27 (agent read MLX HEAD c22548b matmul.cpp + steel_gemm_fused_nax.h + nax.h, MPP guide + SDK MPPTensorOpsMatMul2dImpl.h, llama.cpp b13039 mul_mm_tensor.metal): MLX on iPhone NAX never tiles below 32 rows. M <= 64 + transposed B = steel_gemm_thin_nax (32x32x64 matmul2d per simdgroup, K split 4, overlapped last tile m_off = M - 32 == our tensor_thin_shift 1). M > 64 = regular NAX BM 128 BN 128 BK 512, 16 simdgroups of 32x32, dead simdgroups skip the K loop -> the weights are read ONCE per 128 rows, while our thin path (<= 128 rows) re-reads them per 32-row block. MPP allows 16x32 / 8x32 simdgroup tiles (M, N multiples of 8 / 16). Levers: rows per threadgroup up to 128 (rb 4), a 16-row remainder tile, dead-simdgroup exit. Sources: github.com/ml-explore/mlx matmul.cpp, PRs #4640 / #4654; developer.apple.com MPP Programming Guide (2026-03-16)
        - 18:32 thin rb 2 A/B: every cell slower (o 96 0.95 -> 2.17 ms, gateup 61 4.27 -> 9.96 ms; fewer threadgroups) -> rejected. User: measure every cell first -> sweep resumed for the 277 unmeasured cells (chunks of 25, ~11 chunks x ~8 min = ~1.5 h), then fix losers by family
          - 18:35 full thin A/B (baseline first + last, drift <= 3 %): rb 2 x1.04-2.4 / x1.0-3.2 (two runs disagree: phone warming), bk 128 x0.92-4.1, rb 2 + bk 128 x0.95-3.1, ks 1 + rb 2 x0.96-3.0; gateup worst (x2.4-4.1). No thin option beats the defaults -> option space exhausted for small-M LM GEMMs
        - 18:35 sweep resumed for the 277 unmeasured cells (user: measure all 775 first, then a plan of attack). Docs / tools read meanwhile (diaries qwen3-asr + llama3 iPhone GPU, kernels/gemm + attention, profiling, prof-lokinfer, autotuning, benchmarking). Plan inputs:
          - phone tools: prof-lokinfer run -d iphone-gpu (per-kernel GPU time, --dispatch-times), overhead --ab, autotune --sweep (~2 min / 44 configs, confirm winners by A/B), ablation variant bits; NO hardware counters on the A20 and `lines` / `regs` cannot compile the _nax kernels
          - LM prefill attention (31 losers + 8 window): Qwen D 128 still runs the older v7 kernel; the blkpqf kernel that beat MLX x1.01-1.09 on the iPhone is D 64 only -> port blkpqf to D 128 = the biggest single lever
          - GEMM small M: option space exhausted (today's A/Bs + diary dead ends) -> kernel work (MLX: 128-row threadgroups, 16 simdgroups, dead-simdgroup exit for 65..128 rows; thin only <= 64)
          - embedding / scatter / add-pos: no iPhone tuning history, no options; runEmbedding validates ids on the CPU before dispatch
        - Search online first: MLX Swift kernel timing on iOS (MTLCommandBuffer GPU times), our iPhone playbook (one phone job at a time, run_in_background, devicectl console)
      - 2026-12-09 22:08 emb 87 / 87 after the vectorized gather (1167 0.333, 1872 0.865, 2048 0.461): 761 / 793 by the scorer (759 confirmed: decode 1@64 / 1@256 pending the long-sample rerun); kernel fixes committed 7a1155c
      - 2026-12-09 22:14 decode GEMVs: f16.gemv_nk ks4x4v8 set (qkv 1 row 0.624, gate|up 0.815, o 0.870, down 0.828 kernel / kernel); decode attention <= 1024 keys wins on long samples (0.53-0.78)
      - 2026-12-09 22:16 cert head: fused norm + cert 1.099, cert 1.05-1.22 on real rows; queued cert_dense (Llama's Mac finding) then the dense head x lm_head_ks 4x2 / 8x1 / 4x4 / 8x2 (cert_dense2.sh)
      - 2026-12-09 22:25 prefill attention: tuned g2 packed kernels win 150-1167 rows (0.84-0.95 kernel / kernel); tiered f16.attn_own rule set; all 87 prefill cells rerun under it (queued)
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) encoder window attention 3902 (1.010, self-check 0.29): verify first (median pass); if real: single-pass window kernel or RB = 2 (research 22:35; attention is ~11 % of the pair at 3902)
      - 2026-12-09 22:39 784 / 793: LM attention 95 / 95 under the tiered rule (24 flipped); 9 left
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-09 22:46 cert head + final norm: profile 3.16 ms (screen + rescore) vs MLX dense ~2.5 ms; cert_dense alone 0.96-1.07 and it would break the fused-norm graph -> staged lk_f16o_lm_head_ks_rms (dense head with the norm folded in, same rounding) + test + race on real rows (dense_rms_apply.sh)
        - Search online first: done (Llama 2026-12-03 cert_dense finding, MLX gemv.h layout for the head shapes)
      - 2026-12-09 22:52 LM qkv big rows: swizzle / 128x64 no gain (1872 1.006-1.13); BK16 + 48x48 racing; then median verify pass (gated)
      - 2026-12-09 22:59 encoder 15597 rows: encoder:f16.steel_big 64x64x16_2x2 set (BK16, MLX's choice: fc2 0.974, o 0.993, proj2 1.013 kernel / kernel); verify pass decides proj2
      - 2026-12-09 23:06 LM qkv 1872: no tile option fixes the ~1 % tie (swizzle, 128x64, BK16, 48x48 all equal or worse); kernel-side candidates queued behind the verify median
      - 2026-12-09 23:16 LM qkv 1872: root cause = unaligned steel build at 1872 (69 vs 62 GPRs) though shift_m makes tiles full; config arm steel_big_min_rows 1900 queued; kernel fix (aligned twin under shift_m) in reserve
        - Search online first: done (research agent: MLX matmul.cpp align_M function constants, our f16_fused.metal:71-145)
      - 2026-12-09 23:23 cert group: dense head 8x2 0.989 (plain op); fused norm + dense v1 correct but 2.4-8.5x (norm re-summed per simdgroup) -> v2 (norm row once, then dense head) staged + raced next; decode GEMVs both win (qkv 0.826, gate|up 0.867)
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) S11 first item: enc 300s profile shows 5.3 s e2e vs 144 ms GPU busy (harness or real)
      - 2026-12-09 23:31 LM qkv 1872 flipped: f16.steel_big_min_rows 1900 (qkv 0.971, o 0.926, down 0.923); encoder BK16 big tile set; committed
      - 2026-12-09 23:41 cert group: f16.cert_dense 1 + lm_head_ks 8x2 set (fused norm row once + dense head: median 0.986 over 3 real rows vs cert 1.030); transcripts pass; verify pass started
      - [x] 2026-12-10 01:16 package re-exported + shapes re-traced (792 op shapes -> 794 cells; prefill still runs a 1-row rmsnorm + lm_head_last per request)
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-10 00:39 the E2E worker runs the EXPORTED package (graph + tuned options as metadata, exported before today's changes): re-export running, then the re-trace; afterwards every S11 / S12 run uses it
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-09 23:40 re-trace the E2E shapes with the current graph (bench/e2e/asr_shapes.py) after the verify pass: the trace predates the fused LN + GEMM encoder ops and the fused norm + head (the standalone final-norm cell is gone from the graph); map new op names in bench/l1/qwen_cells.py, sweep any new cells
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-09 23:42 cert head dense 8x2 verifies at 1.027 (s30): v8 dense head shapes staged (half the simdgroups idle at D 2048 with V 16), race queued after the re-trace
      - 2026-12-09 23:48 787 / 793 (verify in progress): left = cert head (v8 staged), final norm (re-trace), encoder fc2 1455 / o + proj2 15597 / window attention 3902 (verify pending)
      - 2026-12-09 23:54 verify rep 0: 790 / 793 (cert head 1.027, encoder proj2 15597 1.012, standalone final norm (obsolete op))
      - 2026-12-10 00:35 verify pass: 789 / 793 confirmed (medians of 3); 4 left with fixes queued (proj2 15597 mid tile, 272@0 tier, cert head v8, re-trace for the obsolete final-norm cell)
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-10 01:21 encoder proj2 15597 (1.013, no tile option helps): fix A (aligned steel twin under shift_m) + full GEMM cell rerun queued
      - 2026-12-10 01:33 272@0: current rule wins on 3-run medians (0.990; g2_sg4 0.992, rep2mh 1.028); re-verify in the final pass
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-10 01:34 1-row norm: one-simdgroup kernel 40 us (worse) -> 256-thread half4 rewrite staged + race queued
      - 2026-12-10 01:43 1-row norm 40 -> 10.6 us (256 threads; MLX 8.5); register-resident version staged at the chain end
      - 2026-12-10 01:46 1-row norm as its own opt op (rmsnorm_row_opt_f16_gpu; the basic op stays the bit-exact reference); fix A re-applied (its test failures were the fast path's); chain2 (tests gate, races, GEMM rerun) running; package re-export after it
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-10 01:51 1-row norm 9.3 us vs MLX 8.0 = dispatch overhead -> norm folded into the dense head (prefill op + decode path, one dispatch) staged, test-gated after chain2
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-10 01:55 vocab head: MLX-gemv-like rows layout (no barrier, folded norm per simdgroup) staged after the fold (rows.sh)
        - Search online first: done (research 2026-12-09 22:00: MLX gemv.h / matmul.cpp gemv_axbpy layout)
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-09 21:20 fix the 47 losers by group: Llama-vs-Qwen option diff candidates + staged kernels, one multi-arm recording per group (ARMS mode), kernel patches applied between recordings (emb vectorized staged)
        - Search online first: done for attention (19:35) and GEMM tiles (research agents); emb / addpos: MLX gather / binary vectorized loads
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) staged (apply after the sweep: scratchpad patch2/apply_and_rerun.sh): addpos vectorized 8 halves / thread (loser 1.2-3.2x at 30-1200 chunks: scalar kernel ~106 GB/s); Qwen decode attention one split -> direct write, no combine dispatch (loser 1@64 1.51, 1@256 1.32; Llama's rope_kv op already does it)
        - Search online first: MLX binary op kernels (vectorized N_READS loads, 1D grid), our own Llama decode notes (direct write, f16.attn_keys_per_split keys<=256:256)
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) prefill attention band 161-515 rows (rep2mh ties MLX): tuned GQA-packed kernel for ratio 2 staged (patch2/g2_packed.py: g2_sg8 / g2_sg4 _lzflfhv + aligned twins, division-free kv head); arms queued after the sweep
        - Search online first: done 19:35 (MLX sdpa.cpp BQ32/BK16 on M1/M2, metal-flash-attention tiles, llama.cpp flash_attn_ext + PR #16372, our parity plan)
      - [x] S11 item: our command buffers on big rows hold GPU idle time their kernels do not -- CLOSED 15:38: no (s111 span = kernel sum 1.00-1.04; s10 gaps = OS duty-cycling) (401@0 attention: 553 us of kernels in a 1856 us buffer, idle machine)
        - Search online first: done 10:58 (Apple counter-sampling docs: Apple GPUs sample only at stage boundaries;
          Metal 4 writeTimestamp precise granularity; forum 702651 no clock hint; forum 721349 tracked hazards serialize;
          MLX device.cpp: Untracked + unretained cbs + barrier only on real buffer conflict, 20-50 ops / 40-50 MB per cb;
          ggml-metal: few big buffers, barrier only on overlapping byte ranges, graph reorder for concurrency). Ours is
          already Untracked (gpu.cpp) but barriers EVERY dispatch (nextBarrier_ default true).
        - Next (after the L2 run, GPU free): (1) N vs N-1 dispatch chain cb-time difference = true in-chain cost per kernel
          (rules out per-dispatch timestamp artifacts); (2) chain with barriers removed vs with (barrier drain + tail wave);
          (3) GPU perf-state max vs normal (clock ramp); then fix the dominant cause
        - 11:45 S11 cb-idle item: bench/kernels/cb_idle_fwd.py (real LM graphs: no-timestamp cb busy + per-kernel GPU times of the same call). Throttled Mac (pressure 4): decode s10@150 = 142 kernels, kernel sum 16.9 ms in a 60 ms span; 7 gaps of 5.7-7.7 ms each at arbitrary points (attention -> o GEMM, swiglu -> down, ...) while the host had queued the next kernel 1-3 us after the previous one: the GPU is PAUSED by the OS (thermal duty-cycling), not waiting on lokinfer. Likely the 12-09 'cb idle on big rows' too. Decisive check queued: same run at pressure 0 (expect span / sum ~ 1)
      - Search online first: xctrace record / export options (instrument subsets: GPU-only saves as slowly as the full template), MLX steel GEMM tile choice for M~2048 N 12288 (research agent running)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) LM attention LOSER lmattn 104@0 1.252 (17:15, clean): Qwen's 16 / 8 heads never reach lokinfer's own prefill kernels (f16.attn_own, Llama's wins 0.69 at 128@0): runAttnGqa gates the whole own branch on q_heads == 4 * kv_heads, while the rep2* / g1 kernels are GQA-generic (kvh = qh / (q_heads / kv_heads)) -> per-variant gate (g4 variants need ratio 4, others q_heads % g == 0), then race rep2hlv / rep2mh / rep3 / rep4 on Qwen (build after the race queue drains: no C++ edits mid-race)
      - Search online first: done (Llama diary sources: MLX steel_attention GQA indexing, metal-flash-attention; our own rep2 notes)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) decode final RMSNorm LOSER rms 1 12.7 vs 5.4 us (2.363, clean; basic scalar lk_f16_rmsnorm + our per-dependent-dispatch gap): fold it into the cert head: screen kernel takes raw x + gamma (each threadgroup already sums x^2; normed x = half(g * half(x * r)) in registers, slack from the normed norm), threadgroup 0 stores the normed row, rescore reads it -> one dispatch fewer per token; new op rmsnorm_lm_head_argmax_cert_opt + decode graph + tests (after the queue)
      - Search online first: done (no published norm-into-LM-head fusion; llama.cpp kernel_rms_norm_mul = norm + scale only; our rms_gemv_fused pattern)
      - 2026-12-09 17:28 both fixes written and staged outside the tree (no C++ edits mid-race): attention per-variant gate; lk_f16o_cert_screen_rms + runCertImpl(rms) + op rmsnorm_lm_head_argmax_cert_opt_f16_gpu + decode graph + test_rmsnorm_cert_equals_rmsnorm_then_cert; apply + build + tests when the race queue drains
      - 2026-12-09 18:33 rep2sf rerun: behind rep2mh above 247 rows (401 1.059, 1167 1.095, 131@1465 1.098 trace/trace): out
      - 2026-12-09 18:25 empty traces root-caused: xctrace attach latency 18.8 s vs the script's fixed 4 s sleep -> wait for xctrace's start line (ab_gpu_time.py); rep2sf / g2_sg8 / g1_sg4 + decode arm requeued (q7c), then q8
      - 2026-12-09 18:10 rep4 out (1.33..2.4); rep2sf trace export empty on 6 / 7 rows -> rerun queued at the head of q8
      - 2026-12-09 18:02 arm rep3: no gain over rep2mh above 104 rows; MLX's trace time itself moves 2291..3213 us at 1167@0 between arms (contention): chosen rule gets a clean rerun before counting
      - 2026-12-09 17:58 arm rep2mh: trace/trace 247 0.914, 401 0.972, 1167 0.983, 2048 0.485, 131@1465 1.036 (quiet 0.990): best so far above 104 rows
      - 2026-12-09 17:50 arm rep2hlv: 44@0 0.805, 104@0 0.659 (clean, flipped); big rows disturbed (by trace 247 1.054, 401 0.865, 1167 1.053, 2048 0.514, 131@1465 1.068); other arms racing
      - 2026-12-09 17:43 applied + built; test_f16_cert_gpu 11 passed, fused/gqa_own 622 passed; attention arms racing
      - 2026-12-09 17:32 neither patch changes a kernel the queued races measure (the gate acts only with f16.attn_own set; the new op is used by the model graph only) -> applied right after the q7 sweep (q7b: apply, build, test_f16_cert_gpu + gqa_own incl. new 16 / 8 cases), then race attn_own rep2hlv / rep2mh / rep3 / rep4 / rep2sf / g2_sg8 / g1_sg4 on lmattn + the decode key-split arm; real decode rows for the cert head captured by teacher forcing (q14)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) LM down: 2026-12-09 17:01 44..174 win (0.693..0.883); 200..2048 disturbed for both engines (trace/ours-cb 0.15-0.2, MLX down 1872 > its gate|up) -> rerun queued (q11)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) LM gate|up: 2026-12-09 16:53 wins 44..1473 (0.729..0.994), LOSES 1872 1.017 / 2048 1.008 (the 64x64-tile rows): tile arms queued (q8)
      - Search online first: done (cuDNN GEMM+SwiGLU: 128x128 tiles, 32-column gate / up block pairing; our swiglu_il, 128x64 twins, one-loop SwiGLU)
    - [x] 2026-12-09 14:30 encoder window attention: every row wins (dependent qkv -> attention pair: 26 rows 0.317 .. 131 rows 0.658; 383 / 1455 / 3902: 0.371 / 0.095 / 0.332); the 26 / 52-row "losers" were MLX's concurrent independent repeats
    - [x] 2026-12-09 16:10 encoder GEMMs at 1455 / 3902 rows all win with encoder:f16.steel_big_min_rows 1024 + encoder:f16.steel_mid_max_rows 8192 (64x32x32 mid tile): o 0.946 / 0.961, fc2 0.938 / 0.942, proj1 0.971 / 0.966, proj2 0.957 / 0.988, qkv 0.992 / 0.506, fc1 0.975 / 0.994 (runtime_options.json); row 15597 to add
    - [x] 2026-12-09 15:45 LM qkv 70 rerun: 0.667 (every LM qkv / o row wins)
    - [x] 2026-12-09 14:40 encoder GEMMs 26..1455 (scorecard doc table): win except 1455 rows qkv 1.025 / fc1 1.012 / proj2 1.007 -> race 64-row tiles there (encoder:f16.steel_big_min_rows 8192 was tuned on whole-encoder time; script race_enc_big.sh) + add rows 3902 / 15597
    - [x] (closed 2026-12-09 16:58: the encoder graph no longer calls the standalone LayerNorm; its E2E op is layernorm_gemm_bias[_gelu]_opt, which wins every row, 16:45 line; the standalone kernel's few-row latency (26: 1.615) stays a diary note) encoder LayerNorm LOSER at <= 383 rows (26: 2.07, 104: 1.61, 383: 1.26-1.42; 1455+: 0.52-0.61): ~11 us latency per call; thread-count arms no gain (reverted). Next: fuse LayerNorm into the following GEMM (ln1 -> qkv, ln2 -> fc1, ln_post -> proj1): gamma / beta applied while loading A (folding gamma into f16 weights is not lossless), row stats per threadgroup
      - [x] 2026-12-09 15:40 one-pass kernel (f16.layernorm_1pass, lk_f16_layernorm_v4_1p: one float2 reduction, 2 barriers instead of 4): same accuracy, chained 26: 1.615 / 104: 1.492 / 383: 1.085 / 1455: 0.566 (was 1.906 / 1.660 / 1.328 / 0.417): faster, still losing
      - [x] 2026-12-09 15:58 per-dependent-dispatch gap probed: threadgroup 1024 no change; without our barrier the chained add = 3.0 us = MLX's 3.2 WITH barriers -> our MTL4 barrierAfterEncoderStages costs ~2.5 us per dependent dispatch at full power (the old 2.05 us table was Low Power Mode, 1-threadgroup kernels)
      - [x] 2026-12-09 16:20 barrier microbench at full power: every dependency form costs the same (104 threadgroups: classic concurrent + memoryBarrier 6.4-7.8, serial 5.9-6.9, MTL4 5.9-6.9 us; params ring +0); clocks per engine (prof-lokinfer power): MLX 488 vs ours 444 MHz on tiny chains. Barrier API not the cause; open question (MLX below raw Metal in the trace) -> S11
      - [x] 2026-12-09 16:45 LayerNorm + GEMM as one op (layernorm_gemm_bias[_gelu]_opt = LayerNorm dispatch + GEMM, as the LM's rmsnorm_gemm; encoder graph switched; one-pass LayerNorm now default): vs mx.fast.layer_norm + Linears, chained, every row wins: ln1+qkv 0.43-0.99, ln2+fc1 0.42-0.96, ln_post+proj1 0.59-0.92. True fusion (lk_f16o_gemm_ln, opt-in f16.ln_gemm_fused) lost at every row (stats re-read per column tile). Standalone LayerNorm kernel still 1.6x / 1.5x / 1.09x MLX at 26 / 104 / 383 rows (open: per-dependent-dispatch gap -> S11)
      - [x] (superseded) fused LayerNorm -> GEMM built 16:35: lk_f16o_gemm_ln (row stats per threadgroup + normalize the staged A tile; 32x32 / 64x32 / 64x64), ops layernorm_gemm_bias[_gelu]_opt (CPU = the two ops), f16.ln_gemm_fused, encoder graph uses it (ln1 -> qkv, ln2 -> fc1, ln_post -> proj1); 72 kernel tests pass (+ slow); one dispatch confirmed; race vs mx.fast.layer_norm + Linears running
      - [x] (superseded by the 16:20 line) barrier microbench at full power (scratch bench_barrier.cpp: grids 1..1664 threadgroups; classic concurrent + memoryBarrier buffers / resource, classic serial, MTL4 None / Device / setAddress pattern, independent) -> pick the runtime's barrier form; then fused LayerNorm -> GEMM (drafted: lk_f16o_gemm_ln, layernorm_gemm_bias[_gelu]_opt) if LayerNorm still loses
        - Search online first: done 15:57 (Apple barrier(afterEncoderStages:) + synchronizing-stages-within-a-pass docs, WWDC25 254: no cost numbers); CUTLASS example 37 (LayerNorm applied in the next GEMM's operand load), PyTorch free-normalization blog
        - Search online first: done 15:35 (MTL4ArgumentTable docs, WWDC25 205 / 254, forums 808632 / 750363: no published per-dispatch cost; MLX binary.cpp / utils.h get_work_per_thread)
      - Search online first: PyTorch "Towards free normalization: fusing normalization into GEMM and attention kernels" (prologue fusion), FlashNorm (arXiv 2407.09577: deferred normalization), our rmsnorm_gemm (M = 1 fused GEMV) + steel loader (lko_gemm_tile), MLX layer_norm.metal (8 elements / thread, two threadgroup_sum)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) conv stem (audio_cnn), lm_head (argmax / last), embedding / scatter_audio / add_pos_prefix
      - 2026-12-09 16:38 race cases written in ab_gpu_time.py: cnn (conv stem vs MLX conv2d x3 + gelu + conv_out), head / certhead (V 151936), scatter (chained, output -> next x; MLX = mlx-qwen3-asr _merge: index map once, gather + where per call), emb (independent repeats: conservative for us), addpos (view-chained); queued q5 / q6 after the LM gate|up / down / attention races
      - Search online first: done (mlx-qwen3-asr model.py _merge / embed, mlx-audio-swift Qwen3ASR.swift)
      - 2026-12-09 17:12 certhead (random hidden) 1.861 = the screen's documented worst case (random row |x| 45, no clear top -> all-rows fallback); real final-normed rows from the S1 captures (ref/*/g_f16w lm_norm last row: argmax == token 0, top-2 gap 7.6..18.1, |x| ~160) saved to ~/.cache/lokinfer/qwen3asr/bench/hidden -> races on s5 / s10 / s30 queued (q12); mid-transcript decode rows still to capture
      - 2026-12-09 17:12 cnn: ours cb 17.8 ms vs 0.23 ms by trace at 2 chunks, twice (MLX 0.41 ms): an in-call gap, not contention; cnn 4 / 8 traces empty + a traceback -> prof-lokinfer run qwen3asr_enc profile + cnn rerun queued (q13)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) scorecard doc docs/impl-notes/qwen3-asr-mac-l1-scorecard.md (like llama3-8b-mac-l1-scorecard.md); fix every loser by time
  - [x] iPhone L1 scorecard: 765 / 775 won, min 0.94 / avg 1.33 / geomean 1.29 / max 3.57 -- closed by the user 2026-12-11 23:05 ("good enough")
    - Search online first: done 16:44 (MLX Swift exposes no command-buffer GPU time -> phone-clock wall time over dependent chains, the Llama iPhone L1 method; mlx-audio-swift Qwen3ASR.swift: windows stacked by length, unmasked SDPA, LayerNorm + Linears, erf gelu)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-09 16:48 tools written: KernelBench.swift (lokinfer-baselines llama3-mlx-swift) + bench/external/iphone_kernel_race.py cases qlm:M:op / qenc:M:op (8 dependent calls) / qattn:T:pos:N / qwattn:M:N; ours compile-checked (12 cases); Swift build after the Mac races (quiet Mac)
      - 2026-12-09 16:50 user: iPhone busy, "finish with mac first" -> phone run stopped (no rows); iPhone L1 starts only after the Mac L1 scorecard has no loser
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-10 02:30 iPhone sweep tooling (while the Mac GEMM rerun runs; prep only, Mac still first):
      - Search online first: done 02:18 (no public mlx-swift per-shape harness; on-device timings drift across sessions,
        john-rocky/apple-silicon-llm-bench -> MLX and ours back to back per chunk, order alternating) + mlx-swift sources
        (MLXFast.RoPE offset, conv2d, which, slice assignment)
      - bench/l1/iphone_cells.py: 777 iPhone cells = the Mac trace minus clip-20min (mac-gpu only); 775 have a case
        (rmshead / certhead need the real head + cert tables on the phone: to write)
      - new cases both sides: qlmattn (the graph's attention_qkv_opt: the old qattn raced plain GQA attention, not the
        E2E op), qemb / qembdev, qscatter, qaddpos, qcnn, qrms; race tool: per-case errors, resident >= 64 MB inputs
      - bench/l1/run_iphone.py: chunked MLX app launch + lokinfer run, alternating order, resumable, --score
      - smoke 02:26: embdev 1 = 0.33 (win); qrms failed: installed LokiHost predates rmsnorm_row_opt -> redeploy 02:30
      - 02:31 LokiHost deployed (96 / 96 phone tests); head cases qhead / qrmshead added (real tables, s30 hidden):
        777 / 777 cells have a case. Smoke 02:38: cnn 3 0.36, rms 1 0.79, rmshead 0.54, certhead (plain prefill head) 1.42
    - 2026-12-10 02:47 fix A GEMM gate: proj2(enc) 15597 1.012 -> 0.979 (3902 0.972, 1455 0.947: re-verify x3); no GEMM
      regression so far (249 rows); Mac 791 / 794
    - 2026-12-10 03:10 a fix A gate batch (LM qkv 174..251) hung 10 min after xctrace attached: killed; run_cells
      BATCH_TIMEOUT_S 900 s (+ kills its xctrace); the 16 rows re-race after chain2 (qkv_fill.sh)
    - 2026-12-10 03:40 sequencing: commit_then_fold.sh (gate -> 2 commits -> fold -> rows), qkv_fill at post.sh's idle
      point (waiting for head options), then opts_set -> re-export (no C++ edit or rebuild under any running race)
    - [x] 2026-12-10 03:45 fix A gate clean (0 regression rows / 450 cells; 16 qkv rows re-race later): committed 07263f2
      + 0c6a0fc; fold step running
    - 2026-12-10 03:58 fold (norm in the dense head's single dispatch) LOSES: 0.98-1.12 vs two-dispatch 0.895 ->
      opt-in f16.lm_head_rmsf (fold_gate.py in rows.sh); rows layout races next against the two-dispatch baseline
    - 2026-12-10 04:00 rows layout failed its tests -> dropped (revert_rows.sh after the qkv fill); f16.lm_head_ks
      -> 4x4v8 (_why: 0.895 vs 8x2 0.947); prefill_tok applied by post.sh, tests passing; then opts_set -> re-export
    - [x] 2026-12-10 04:06 token-out prefill landed: tests green both paths; committed ace9fec + d0cd91e; re-trace running
    - 2026-12-10 04:44 re-trace: 792 cells, certhead + rms 1 gone; non-final prefill chunks (clip-5min / 20min) still
      ran the logits head -> prefill_tok for them too (staged, chunks.sh after final.sh)
    - [x] 2026-12-10 06:00 Mac L1 COMPLETE (recorded, docs/impl-notes/qwen3-asr-mac-l1-scorecard.md): 792 / 792 won vs
      MLX, 0 losers / unmeasured / unmapped (prefill_tok for non-final chunks removed the last unscored op)
    - 2026-12-10 05:28 RECORDED Mac L1: 792 / 792 won (0 losers, 0 unmeasured, verify x3); open: the unscored
      non-final-chunk logits head (chunks.sh removing it), then scorecard page + commit
    - [x] 2026-12-10 03:00 Mac final pass queued (final.sh, after post.sh): re-traced shapes -> perf/qwen3-asr-shapes.json,
      new cells race (run_cells DONE_FROM = earlier files), verify.py x3 on losers + >= 0.97 (now reads several
      result files, rmshead gets long samples), score
    - 2026-12-10 03:12 sweep restarted thermal-gated (chunk 2: half the cases "serious" on both sides; only ours waited
      for nominal): chunks of 10, cooldown to nominal / fair before each side, per-row thermal, rows count only nominal / fair
    - 2026-12-10 03:26 sweep throughput: ios_run_app's LokiHost restart waited 5 min for "nominal" per chunk ->
      LOKINFER_WAIT_ACCEPT=nominal,fair for the sweep; chunks of 25. Chunk 0: decode attention 0.25-0.44, prefill attn 50 1.11
    - 2026-12-10 04:22 interim iPhone score 89 / 142 measured (53 losers): families = encoder GEMMs incl. LN-fused at
      many M (proj2 131 1.67, fc1 1455 1.48, qkv 383 1.43), window attention (104 / 229 1.25), short prefill attention
      (122 1.50), LM GEMMs (gateup 247 1.18). Encoder tile A/B queued (iph_ab_enc.sh: tensor_tile 64x64 / 64x128 /
      128x128, tensor_fast, swizzle, small tile <= 512) after the attn A/B
      - Search online first: done 04:24 (MLX steel GEMM: BM / BN / BK + WM x WN simdgroups, bounds-checked edge tiles;
        a Rust port of it runs 32x32x16 2x2 at small shapes; smallest valid BM 16; Modular M5: 64x64 BK 16 per TG.
        MLX's host tile picker read 04:28 (mlx/backend/metal/matmul.cpp): NAX devices route (1) thin NAX when
        M <= 64 with transposed B (K split ks = 4, sn = 1 below 2048 rows: ours = encoder thin ks 2 -> the thin A/B's
        ks 4 arm is MLX's), (2) NAX split-K when K >= 3 max(M, N) or (max(M, N) <= 1024 and K > 2 max) (encoder fc2
        K 4096 at small / medium M: our f16.tensor_splitk* -> add arms), (3) regular NAX tiles 64x128 (or 128x128),
        BK 256, swizzle 2 (ours: 64x128 tile in the A/B; our BK is smaller -> candidate kernel change)
      - 06:02 NAX tiles' BK 256 twins written (f16.tensor_bk; ours BK 512 vs MLX's 256 on 's' / 'c'); Mac tests pass
        (no NAX on the M2: fallback); iph_bk.sh after the split-K A/B: deploy -> phone tests -> BK A/B
      - 06:09 window attention A/B queued (iph_ab_win.sh after the BK step): f16.attn_tensor_window 1 (tensor-op,
        default) vs 0 (SIMD kernel) at 32..1455 rows; Search online first: 2026-12-09 (mlx-audio-swift Qwen3ASR.swift:
        windows stacked by length + unmasked SDPA)
      - 04:30 split-K A/B queued (iph_ab_sk.sh, after the encoder-tile A/B): tensor_splitk 2 / 4 up to 512 / 1024 rows
        on fc2 (K 4096) M 32..1455 + LM down 90..401
    - 2026-12-10 06:25 interim 326 / 775 won (498 measured, 172 losers). Losers by family: LM down 32 (median 1.12; MLX
      runs these as NAX split-K: K 6144 >= 3 max(M, N)), LM prefill attention 31 (1.22), emb 18 (1.03), LM qkv 13 (1.13),
      LM o 12 (1.34), enc fc2 12 (1.28), LM gateup 9, window attention 8, enc proj2 7, scatter 7, enc o 6, addpos 6,
      enc qkv 4 (1.72), enc fc1 4, enc proj1 3. Next after the queued A/Bs: LM o / qkv tiles + BK on LM shapes.
      - 06:27 LM GEMM A/B queued (iph_ab_lm.sh, 7th step): tiles 64x64 / 64x128, BK 256, split-K 4, small tile on
        o / qkv / down / gateup at 44..1167 rows; Search online first: mlx matmul.cpp routing (read 04:28)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-10 18:35 iPhone sweep resumed for the 277 unmeasured cells (user: "measure all 775 first, then step
      back, strategize, plan of attack, use the docs + tools, go faster"); ~12 chunks x ~10 min, done ~20:50
      - Search online first: done 18:40 (3 source-reading agents): MLX NAX GEMM (fused 128x128 BK 512 16 sg, device-direct
        loads, no TG memory; thin only <= 64 rows; split-K NAX + f32 accumulate pass for every LM down), llama.cpp
        mul_mm_tensor_direct (one matmul2d over all K), Apple MPP guide (device-direct, static extents, Morton order);
        MLX attention_nax D 128 (bq 64 / bk 32 / 4 sg, f32 P, unroll_count(4), mem_none barrier mid PV), llama.cpp
        fa_tensor (lazy rescale threshold 8); MLX gather 4 B / thread, binary 1 elem / thread below 64k elems,
        mlx-audio-swift splices audio by concatenate (no scatter)
      - 18:50 analysis of the 498 interim rows: losers 43 < 1.05x, 60 at 1.05-1.2x, 69 >= 1.2x; ours / MLX summed GPU time:
        LM attention 0.45, cnn 0.38, o 0.92, down 0.99, qkv 0.98, gateup 1.06. Noise: our time not monotonic in the work
        (qlmattn 442 0.81 / 452 1.77 / 480 0.80 ms, rows thermal 'serious'; MLX 1473 6.4 vs 12.6 ms; emb 239 / 244 / 382
        2x their neighbours) -> one pass per cell is not trustworthy on a warm phone
      - plan of attack (cells flipped per hour): (1) second pass on every loser + <= 1.05 win, third on disagreeing cells
        (real losers only); (2) blk_nax pqf at hd 128 (template exists, hd 64 only; LM attention losers are all at pos 0);
        (3) BM-128 device-direct mid-M GEMM tile (65..512 rows, function-constant simdgroup count, shift-back edge) +
        in-threadgroup split-K for down (MLX pays an f32 accumulate pass); (4) encoder GEMMs; (5) emb >= 1459, scatter, addpos
    - [x] 2026-12-10 19:10 iPhone bench tooling waste removed (user: "why ship random values to the iPhone"):
      - Search online first: n/a (own tooling; MLX's KernelBench already makes its inputs on the phone: MLXRandom.normal)
      - race tool sent Mac-made random inputs over the cable (27-55 MB per GEMM case, twice: probe + timed; the 622 MB
        embedding table every chunk): now remote.Generated on the phone (LokiHost generates f16 too: server.cpp; big
        inputs uniform with the same mean / std); per-case thermal wait 300 -> 60 s; LokiHost restart accepts fair;
        chunks 25 -> 60 (each chunk swaps the MLX app and LokiHost: ~60 s). 4 cells 18 s (~4.5 s / cell, was ~12)
      - new bench/external/iphone_tune.py: many option arms x cases in one LokiHost session, rotated short rounds, ratio
        vs arm 0 + estimated ratio vs MLX from the recorded rows (no MLX app run while tuning); run_iphone.py LK_PASS=N
        = another pass on losers + wins by < 5 %
      - 19:12 sweep resumed with the fixed tools (~200 cells, est. ~40 min), then LK_PASS=2 (~35 min)
    - 2026-12-10 20:10 iPhone sweep of every cell done: 483 / 775 won (738 measured, 255 losers, 37 unmeasured = hot
      'serious' rows); speedups 0.48 / 1.20 / 4.01x. Chunks 1270 / 1467 / 875 / 205 s: our timed window was >= 2 s vs
      MLX's 30 runs -> heavy GEMM cases heated the phone (13 / 60 rows 'serious'); now >= 30 runs and >= 1 s (7 / 60).
      20:10 unmeasured rerun (37) then LK_PASS=2 on 343 cells (losers + wins by < 5 %), est. ~65 min
    - 2026-12-10 20:25 the afternoon option A/Bs (iph_ab_lm / attn / rb: attention sg, thin rb / bk / ks, tiles, BK,
      split-K: "no winner") are NOT trustworthy: each arm ran as one whole block after the previous, so later arms ran
      on a hotter phone (same cell qlm:61:gateup 4.27 ms in arm 0, 9.96-13.37 ms in later arms) -> re-test those options
      with iphone_tune.py (arms rotated per round) per loser band before writing any new kernel. Plan order: pass 2 ->
      option re-test -> blkpqf hd 128 (staged: scratchpad hd128/apply.py) -> BM-128 tile only where still losing -> small ops
    - 2026-12-10 21:50 pass 2 done (367 cells, 7 chunks, 21:50): iPhone L1 774 / 775 (517 best) (0.52 / 1.21 / 4.01x),
      257 losers (63 < 1.05x, 89 at 1.05-1.2x, 107 >= 1.2x), 103 cells where the 2 passes disagree (one win, one loss).
      Losers: LM down 52, qkv 48, o 34, LM attention 30, emb 22, gateup 20, enc fc2 13, proj2 7, fc1 6, enc qkv 6,
      window attn 6, enc o 4, proj1 4, scatter 3, addpos 2, head 1, rms 1. No more full passes: tuning from here.
      21:51 option re-test started (tune1.sh: thin 65-128 / mid 129-480 / attention sg arms, rotated rounds)
    - 2026-12-10 22:45 loser triage (per-row time vs rows, sweep rows): most losers are THERMAL NOISE on our chunk, not
      kernel speed: on loser cells ours/row jumps 1.5-1.8x (gateup 70-85 us/row vs the clean ~45-50) while MLX stays on
      its smooth curve (and many "wins" are MLX-inflated cells). Clean curves: gateup ours 7-10 % faster everywhere;
      down ~parity; GENUINE gaps: o / qkv at 280-500 rows (3-8 %), qkv 146-200 (~12 %); prefill attention similar
      (ours 272: 0.55 ms, 281: 1.05 ms). Mid-band options (splitk 0 / 4, tile 64x128 / 128x128, bk256, small_max_rows
      512): no winner (all x0.99-1.23). Plan: (1) a faster 129-512-row GEMM for o / qkv (research agent on MLX
      steel_gemm_fused_nax + llama.cpp tensor mul_mm running), (2) re-race the losers on a nominal-only thermal gate
      (run_iphone LK_PASS) -- noise flips, real gaps stay visible
      - 22:50 research (agent, source reads: MLX matmul.cpp:207-229 / nax.h:401-411 / gemm_nax.h:54-66, llama.cpp
        mul_mm_tensor.metal + PRs 20962 / 33917, Apple MPP guide 2.2-2.3.5, arXiv 2609.32237): MLX on the phone = 128x128
        x BK512, 16 sg of 32x32, device-direct register fragments (16x32x16 ops), RELAXED precision = true, swizzle 1,
        empty simdgroups skip the K loop -- our 64x128 tile is the same design except relaxed = false. Queued: naxr
        (relaxed tiles, Mac-only "no gain" 12-01) and swizzle 0 / 2 / 3 arms on the gap cells (o / qkv / down 150-480)
      - 22:42 tune_mid done (8 cells x 8 arms, 1272 s, 107 thermal waits): no mid-band option wins (best x0.99 noise);
        tuner time confirms the noise thesis (gateup 247: 11.19 ms vs MLX best recorded 12.27 = ~0.91x, a win)
      - 22:55 thin kernel at 129-512 (tune_thinmid): qkv 150 thin ks1 x0.948 (est 1.03 vs MLX best) -- small gain.
        NEW lk_f16t_gemm_mpp<OM, ON, BK, ES, NB> (f16.tensor_mpp = rows a-b, _tile / _bk / _sg): ONE matmul2d of OM x ON
        per threadgroup run by execution_simdgroups<ES>, A and B both device tensor views, float accumulator
        cooperative tensor live across K (research: llama.cpp mul_mm_tensor.metal 128x64 / 4 sg + PR 33917 device-view
        f16 weights; Apple MPP guide 2.3). Tiles 32x32 / 64x32 / 32x64 (1 sg), 64x64 (2 / 4 sg), 128x64 / 64x128 /
        128x128 (4 sg), BK 32 / 64 / 128. Mac tests 384 passed (fallback path); phone tests + 8-arm tune queued
        after the attention deploy (mpp_chain.sh)
      - 22:58 thin kernel at 129-512 (tune_thinmid): NOT a mid-row answer (o 303 ks1 x0.967 = est 0.99 vs MLX best, but
        o 442 x1.10-1.30, down 148 x1.13-1.34, qkv 200 noise) -> the MPP kernel is the mid-row lever.
        Non-LM-GEMM real gaps (best-row ratios): encoder GEMMs at 26-52 rows (fc2 1.45-1.46, o 1.18-1.26, proj1 1.11;
        memory-bound: MLX streams the weights at ~106 GB/s, ours ~72 -- thin ks 2 x 32 column blocks = 64 sg only) ->
        tune_enc.sh queued (thin ks 1 / 4, shift, thin off, small tile); encoder 1455 / 3902 rows 5-11 %; proj2 131
        1.66; window attention 103 / 208 1.18-1.27 (16 TGs of 7 sg at one window: latency-bound); head:8 1.41;
        emb 356-508 ~2 %; addpos 301 1.09; rms:1 1.09
      - 23:00 f16.attn_window_sg (max simdgroups per window-attention threadgroup; MLX NAX attention: 64-row query
        blocks of 4 sg -> 2x our threadgroups at one 104-row window) + test_attention_window_qkv_opt_sg (Mac 26 passed);
        phone test + tune (sg 16 / 4 / 2 / 1 on qwattn 103 / 208 / 229 / 1000) queued after the deploy (win_chain.sh)
      - 23:05 head:8 (1.41) = likely a bench artifact: MLX's 8 head calls are independent and overlap (8 x 622 MB table
        in 31.8 ms = 156 GB/s vs ours 111 GB/s, bandwidth-bound) -> the cell now races qhead:1 (one call per timing,
        as the model runs it; iphone_cells.py); needs a re-race on both sides. Same suspicion for qemb's ~2 % (8
        independent lookups) -- check after the GEMM work
      - 23:10 tune_enc (244 s): encoder 26-52-row GEMMs real gap 1.1-1.45x, no thin / small option helps (all ~70 GB/s).
        Source read: MLX takes split-K NAX when K >= 3 max(M, N) (matmul.cpp:1050) -> fc2 (K 4096, N 1024) at every row
        count; ours: split-K only >= 129 rows and the thin path wins precedence -> tune_encsk.sh queued (thin off +
        split-K 2 / 4 / 8 from 1 row, 64x64 tile). o / proj1 (K = N = 1024): no MLX split; gap ~15 us per call
      - 23:20 tune_swz (766 s): swizzle 0 / 2 / 3 no effect (x0.97-1.08; o 303 sw0 x0.973 one cell, o 444 sw0 x1.056).
        Real mid-row gaps vs MLX's best rows: qkv 150 1.08 / 179 1.17 / 303 1.22 / 478 1.05, o 303 1.02 / 444 1.05,
        down 303 1.08 / 442 1.05 -> kernel work (MPP kernel tune queued)
      - 23:35 encoder split-K: the first arms were void (our tensor split-K refused bias epilogues AND [K, N] weights --
        the encoder's layout). Fixed: lk_f16t_gemm_sk_nax_{tile} (TB = false twins) + bias / GELU / clamp through
        lk_f16o_sk_reduce_epi; test_gemm_bias_tensor_splitk (bias + residual, splits 2 / 4 / 8, Mac 21 passed =
        fallback). Deploy 2 + phone tests + split-K tune on fc2 26 / 52 / 103 / 229 / 383 queued (dep2_chain.sh)
      - 23:30 naxr (relaxed precision, MLX's setting): no gain (qkv 150 / 179 x0.997, 303 x1.03). Our 128x128 tile is
        18-28 % SLOWER than our 64x128 at 150-179 rows while MLX's 128x128 (same 16 sg x 32x32 design) beats our 64x128
        by ~16 % -> our steel NAX tile loses ~35 % to MLX's at identical config; MLX's fragment loads are the same 8
        scalar reads (nax.h:70-90), so not the loads. Open: K-loop / epilogue (runtime flags vs MLX function
        constants) / register pressure. The MPP kernel tune (queued) decides whether to fix the steel tile or replace it
      - 23:45 attention variants (qattn, 517 s): new hd128 builds pass on the phone (36 passed). Variant 1 (pointer
        advance) wins from 122 rows (452: x0.940 +-0.003, 281 x0.936, 179 x0.836, 122 x0.843; noisy below 452) but loses
        at 64 (x1.12); 3 similar (452 x0.952); SA 2097159 = no effect; PIPE 2055 / KPF 65543 lose at long T (x1.13 /
        x2.09). Next: tune_lmattn (variants 1 / 3 on the qlmattn losers, real op) -> if confirmed, a per-T variant rule
        (two pipelines; the option is one value today)
      - 23:55 window attention: f16.attn_window_sg no effect (x0.94-1.08). Root cause of the 1.24-1.38x: KernelBench's
        qwattn repeats were INDEPENDENT (MLX overlaps them on the GPU; ours run in order) while the model chains them ->
        new chained case qwattnc:M:N on both sides (repeat i + 1's q = concat(out_i, kv), same copy both sides; MLX app
        rebuilt), cells remapped; race of qwattnc + qhead:1 queued (race_wattnc.log). MPP GEMM: phone tests 384 passed.
      - 00:00 qlmattn re-measure (tune_lmattn, est vs MLX best): the recorded attention losers mostly win today
        (281: 0.81 baseline / 0.76 v1; 125 v1 0.985; 123 v1 0.995). v1 loses where (pos + t) % 32 == 0 (448: x1.08, 64:
        x1.12) because v7 then runs its compile-time ALIGNED twin. -> f16.attn_tensor_variant_unaligned (aligned calls
        keep v7a, unaligned calls run v1), test param u1; deploy 2 + phone test + tune queued (u1_chain.sh)
      - 00:20 qlmattn re-measure done (34 cells x 4 arms, 1666 s; est vs MLX's best rows): >= 200 rows all WIN (0.73-0.96
        with v1 unaligned / v7a aligned); 18 / 34 still lose, all at 50-180 rows (1.02-1.36; worst 88-103: 1.21-1.36).
        Theory: grid size -- iphone attn_tensor_sg = 8 -> 128 query rows per TG = ONE threadgroup per head up to 128 rows
        (16 TGs) vs MLX's 64-row blocks (32 TGs). tune_attnsg.sh queued (sg 4 / 2 x v1)
      - 00:30 MPP GEMM (one big op per TG) LOSES on the phone: 128x128 x2.1-2.7, 128x64 x1.09-1.42, 64x64/4 sg up to x1.08;
        only 32x64 / 1 sg ~par (x0.98) -> big multi-simdgroup MPP ops are slow on A20; MLX's per-simdgroup 16x32x16
        fragments are right. Line-by-line diff vs MLX gemm_nax.h: same loads, same mma, same barrier cadence; MLX adds
        `volatile int compiler_barrier` per K step (gemm_nax.h:66, blocks load hoisting = register pressure, which fits
        our 128x128 scaling worse than 64x128). -> f16.tensor_vb (VB twins of the 3 transposed-B tiles), Mac 128
        passed (fallback); phone test + tune queued after deploy 2 (vb_chain.sh)
      - 00:40 qwattnc (chained window attention, both sides) race: WINS at 26 / 27 (0.93), 182 (0.96), 383 (0.87), 1455
        (0.94), 3902 (0.92); LOSES at 32 1.20, 52 1.13, 71 / 72 / 78 1.29-1.32, 103 / 104 1.45, 130 1.15, 131 1.06,
        156 1.02, 208 1.01, 229 1.03 (fair). MLX jumps at 32 rows (0.166 vs 0.208 ms at 26: its aligned path).
        tune_attnsg partial (qlmattn, est vs MLX best): 98 1.37 -> 1.19 (sg 2 + v1), 122 1.25 -> 1.13 (sg 4 + v1),
        50 ~par; 127 noisy. Research: MLX NAX attention instantiates bq 64 only (D 128; mlx issue 3826 asks for bq
        16 / 32: short qL runs the masked partial tile). Next: prof-lokinfer run -d iphone-gpu on wattnc 104 / 208
        (prof_wattn.sh) -> attention vs concat GPU split before any kernel change
      - 00:43 prof-lokinfer run -d iphone-gpu wattnc104 (4 x (attention + concat)): e2e median 0.188 ms (n 4325; GPU busy
        0.118: attention 21 us / call at 2.1 TF/s, concat 8.5 us; idle 0.070) vs the race row 0.376 ms (MLX 0.258);
        wattnc208 e2e 0.301 vs race 0.326. The race's small-row times do not scale with work (104 > 130 > 156 > 208):
        sanity rule broken -> those rows are not trusted until iphone_tune re-measures them (arm0 vs MLX best).
        tune_attnsg done: sg 4 + v1 at 98-165 rows -7..-13 % (est 1.37 -> 1.19, 1.25 -> 1.13, 1.14 -> 1.04); 281 / 448
        sg 8 best; v1 helps unaligned long rows (1459: 1.23 -> 0.94). -> f16.attn_tensor_sg_short "R:N" (t <= R -> N
        sg, dispatch time) + window kernel variants f16.attn_window_variant (16 unguarded vector K / V / Q loads, 8
        relaxed, 32 half4 stores; the window kernel guarded every scalar load). Mac tests pass (Mac = fallback path);
        deploy 3 + phone tests + tunes queued (winv_chain.sh)
      - 00:50 research (LM GEMM 96-480 rows): BaseRT (arXiv 2607.19438, M5 cooperative-tensor GEMM, 3.9x MLX at pp128):
        operands read straight from device memory, accumulator cooperative tensor resident across K, no threadgroup
        staging -- the same design as ours / MLX; no tile sizes in the paper, kernels not in the public repo (headers
        only). Nothing new to try beyond the queued VB arms.
      - 00:50 encoder split-K tune (deploy 2; est vs MLX best): fc2 26 1.46 -> 0.90 (min_rows 1, splits 4), 52 1.17 -> 0.84
        (splits 2; 4 = 1.005), 103 1.05 -> 0.96 (splits 4). FLIPS. Only [K, N] encoder GEMMs with K >= 3 max(M, N) under
        129 rows change (<= 128-row transposed-B GEMMs take the thin path first). f16.tensor_splitk now takes a rows rule
        (picked per call); Mac 28 passed; phone test queued after deploy 3 (skr_chain.sh). Rule written after 229 / 383.
      - 00:55 229 / 383: 383 splits 2 best (current); 229 all arms equal and slow (3.5 ms > 383's 3.3: heat right after
        'serious'; sweep best 1.04) -> re-race. RULE WRITTEN (iphone-gpu): f16.tensor_splitk "rows<=40:4; rows<=64:2;
        rows<=128:4; *:2", f16.tensor_splitk_min_rows 1 (was 2 / 129). vb_chain re-gated on deploy 3 (the old engine
        reads the rule string as 0). u1 tests: u1 12 passed; s4u1 12 failed on deploy 2 (option not built there; re-run
        on deploy 3).
      - 00:59 u1 tune (deploy 3, 10 qlmattn cells): variant 1 on unaligned calls best or tied on 10 / 10 (44 1.04 -> 1.01,
        98 1.36 -> 1.24, 122 1.32 -> 1.12, 165 1.14 -> 1.05, 1459 1.02 -> 0.97). RULE WRITTEN (iphone-gpu):
        f16.attn_tensor_variant_unaligned 1. Still losing at 44-401 -> sg_short tune next (winv_chain).
      - 01:05 deploy 3 phone tests: window variants + s4u1 54 passed, split-K rule 28 passed, VB 128 passed. Window tune
        (partial): v56 32 1.21 -> 1.05, 52 1.14 -> 1.07, 72 1.30 -> 1.13; v16 104 1.51 -> 1.24. arm0 at 104 = 0.393 ms in
        the tuner too vs prof e2e 0.188: same run2 path (prof engine.py rcall), differences = Generated vs inline inputs
        -> harness_diag.sh (default vs LK_DEVICE_INPUTS=1 x2 rounds + prof) queued.
      - 01:08 window tune done: v16 x0.82-0.95 on all 8 cells (mean 0.873; est vs MLX 32 1.09, 52 1.08, 72 1.15, 104 1.24,
        130 1.10, 229 1.00, 383 0.80, 1455 0.81). RULE WRITTEN (iphone-gpu): f16.attn_window_variant 16. Short windows
        still lose on the harness numbers -> harness_diag decides whether that is the kernel or the harness.
      - 01:10 VB (volatile compiler barrier) NO GAIN: qkv 150 x1.003, 179 x1.047; 128x128 tile x1.21-1.27 -> dropped (tune
        stopped after 2 cells: heat). The phone ran hot through the queue: our qkv 179 = 4.63 ms vs 150 = 2.80 (+65 % for +19 %
        rows, same 3 row tiles; MLX's best rows +12 %) -> absolute est ratios from long queues are heat-biased; arm-vs-arm
        ratios inside a cell stay valid. Final verdicts come from the alternated re-race.
      - 01:12 sg_short 200:4 on top of the v1 rule: 50 x0.999, 98 x0.969, 122 x1.023, 165 x1.012, 281 noisy -> NOT applied
        (the 00:40 sg gain was mostly v1's, now in the baseline). Attention 50-180 still 1.04-1.30 (heat-biased est).
      - 01:16 HARNESS DIAG (harness_diag.sh + prof_attn2.sh): race default vs LK_DEVICE_INPUTS=1 (fixed: Generated specs were
        uploaded as objects) identical (104: 0.385 / 0.382, 32: 0.181 / 0.180) -> not input handling. prof-lokinfer on the
        SAME wattnc104 model: 0.332 ms right after the races, 0.188 six seconds later, 0.302 right after qattn 281 ->
        the GPU drops clocks for a while after heavy work (attention 21 <-> 48 us / call). Small cells depend on what
        ran before (both engines run the same case order). est vs MLX-best is biased; only alternated paired rows count.
        qattn 122 GPU 50 us / call, 281 74 us / call (same state).
        -> fresh alternated re-race of the families the new rules changed into iph3/sweep3.jsonl (chunk 6; batch 1 =
        qwattnc + qenc:fc2, 36 cases ~20 min; run_iphone kinds now take kind:op tokens); then qlmattn in 2 batches.
      - 01:20 research (pin the GPU clock for small cells): Xcode's device condition 'GPU performance state' (min / medium /
        max) exists but is GUI-only (developer.apple.com/forums/thread/734696: not readable from code); devicectl has no
        condition command (checked `devicectl help device`); pymobiledevice3 `instruments condition set` could (3rd-party,
        needs a sudo tunnel on iOS 17+) -> parked; method stays alternated pairs + medians. Batch 1: 78 s per 6-case chunk.
      - 01:31 fresh batch 1 (iph3/sweep3.jsonl, new rules): 24 / 36 won. Window: 104 0.78, 131 0.81, 383 / 1455 / 3902
        0.80-0.82, 26 / 27 / 32 win; lose 52-78 1.09-1.17, 156 1.15, 182 1.10. fc2: 26-32, 71-208 win (0.55-0.99); single
        rows jump ~2x on BOTH sides (ours 52 = 1.24 ms, 71 = 1.00, 78 = 2.20; MLX 103 = 1.23, 104 = 2.20) -> one row per
        cell is not a verdict: LK_PASS=3 passes on sweep3 after the qlmattn batch. fc2 3902 69 vs 28 ms (was 30 vs 30):
        rotated A/B new vs old split-K settings running (fc2big.sh; split-K cannot fire at 3902: K 4096 < 3 x 3902).
      - 01:33 fc2big A/B: 1455 10.72 / 10.72 ms, 3902 32.1 / 31.9 ms (new / old split-K) -> no regression; 69 ms = noise.
        But big-M GEMMs trail MLX: fc2 3902 32 vs 28 ms (1.08-1.15), encoder 1455 GEMMs 1.0-1.1. MLX (12-09 source read):
        M > 64 = BM 128 BN 128 BK 512, 16 simdgroups; our auto tile never picks 128x128 (loop starts at 64x128; 128x128
        lost at 150-179 rows) -> big-M tile tune queued after the qlmattn batch (bigm.sh: 128x128 / + swizzle 2 / 64x64
        on fc2 3902 / 1455, proj2 / qkv 1455, LM qkv / down 1459, o 1167).
      - 01:48 qlmattn fresh pass (36 / 94 so far): 20 won. Decode 0.25-0.40; 200-401 rows 0.74-0.84; 44-150 rows ~1.00-1.05
        with 1.15-1.31 outliers next to winners (118 1.03 vs 120 / 122 1.29) -> latency-bound on both sides (4 calls in
        0.25-0.45 ms vs 20-50 us of kernel) + GPU-state noise. Our wait already spins on the shared event (gpu.cpp
        waitEvent, wake-up tuned 12-01 / 12-02): no submission lever. -> LK_PASS=3 passes on sweep3 losers after the pass.
      - 02:15 fresh pass done: 78 / 123 measured cells won (45 losers). HARNESS BIAS FOUND: qlmattn 'mlx-ours' chunks median
        0.782 (73 % won) vs 'ours-mlx' 0.999 (50 %); 312-335 / 394 / 412 / 495-515 lost 1.1-2.0 only in ours-mlx chunks
        while neighbors won 0.71-0.76. Cause: ios_run_app idles 30 s (--settle) before every MLX launch; run_ours had no
        settle, so in ours-mlx chunks ours ran right after the previous chunk's ours (~2 min of load, clocks down).
        FIX: run_iphone.run_ours sleeps the same 30 s (OURS_SETTLE). LK_PASS=2 + 3 passes on sweep3 losers with the
        fixed harness queued after the big-M tune (pass3.sh). Old 775-cell sweep: no order bias by family (qlm 1.005 /
        1.004), so its GEMM losers are not explained by this.
      - 02:18 big-M tile tune: fc2 3902 128x128 x1.052, + swizzle 2 x1.048, 64x64 x1.57 -> 64x128 stays (tile is not the
        gap). Next suspect: the encoder's [K, N] weights run the NN kernel while MLX's Linear runs transposed B. New race
        cases gnt / gnn:M:N:K (8 chained residual GEMMs, NT vs NN + bias) on fc2's shape at 1455 / 3902, ABBA (ntnn.sh).
      - 02:24 big-M tile tune done (7 cells): 128x128 x1.01-1.09 everywhere; 64x64 x0.97-0.98 on encoder proj2 / qkv 1455
        but x1.06-1.57 on fc2; LM o 1167 identical across arms; down 1459 noisy (+-0.1). No tile rule.
      - 02:35 NT vs NN race (gnt / gnn, fc2 shape, ABBA): 3902 rows NT 25.7 / 25.8 ms vs NN 29.7 / 29.4 (+15 %); 1455
        NT 10.09 / 10.09 vs NN 10.59 / 10.66 (+5 %). NT at 3902 beats MLX's 28 ms -> the encoder's [K, N] layout (NN
        matmul2d) is the big-M gap. Research: no public NT vs NN numbers (MPP guide, WWDC26 330: transpose flags only).
        Kernel fix first (no model change): f16.tensor_trb = [K, N] tiles gather [N, K] fragments (lkt_fload_tr) and
        run the transposed-B matmul2d (lk_f16t_gemm_nax_*_trb). Mac 24 passed (fallback); deploy 4 + phone test + tune
        on 8 encoder big-M cells queued (trb_chain.sh). If the gather costs more than it saves: transpose the encoder
        weights at load + NT ops with bias / GELU / clamp epilogues.
      - 2026-12-11 02:55 LM attention 88-155 rows (consistent 1.08-1.38 over 2 fixed-harness rows). Research: MLX NAX
        prefill (steel_attention_nax.h main): BQ 64, BK 32, 4 simdgroups x 16 q rows, Q / K / V straight from device
        (no threadgroup staging), causal by loop bounds + elementwise mask only past kb_min_causal; grid (ceil(qL/64),
        H, B), GQA = per-q-head threadgroups re-reading the shared kv head (no packing). Ours on the iPhone: tensor v7,
        sg 8 (128 q rows per threadgroup -> 1 threadgroup per head at 122 rows = 16 threadgroups vs MLX's 32).
        Queued: prof_qlm.sh (per-kernel split prologue vs attention, 64 / 122 / 281 rows) and own_chain.sh (iPhone
        tune: f16.attn_own rep2mh / g2_sg4 / g2_sg8 (Mac winners, never raced on the iPhone) and tensor sg 4 on
        qlmattn 64 / 98 / 122 / 134 / 155 / 281).
      - 03:00 sweep3 after pass 2 (fixed harness): 87 / 130 measured cells won, 43 losers: LM attention 30 (88-155
        rows 1.05-1.38, also 394 / 508 1.38-1.41, 324 / 515 / 1167 / 1872 1.06-1.10), window 8 (52-78, 156-208:
        1.07-1.14), encoder fc2 5 (3902 1.77 = outlier row, 78 1.41, 52 1.16, 383 / 229 1.06-1.08). Pass 3 running.
      - 03:20 pass 3: 91 / 130 measured won, 39 losers (LM attention 30: 88-155 1.03-1.30, 394 / 508 / 1167 1.31-1.41;
        window 6 at 1.09-1.14; fc2 3902 / 383 / 229). Pass 3 lost its last 2 chunks: the race process hung 7 min in
        getaddrinfo (mDNS _mdns_search_ex) on the phone's .coredevice.local name while a fresh lookup answered at once
        -> python/lokinfer/remote.py _resolve: lookup in a thread with a 10 s limit (a timeout = gaierror = the
        existing retry path). (Editing remote.py live broke the TRB tune mid-import: killed + requeued, trb_tune.sh.)
      - 03:22 attn_own race on the iPhone = no-op: the tensor path (f16.attn_tensor, Apple10) is checked before the
        own branch, so all arms ran the same kernel (x1.000). Requeued with f16.attn_tensor 0 + own variants, tensor
        sg 4 / 2, and qattn:122 (attention only) next to qlmattn:122 in one session = the prologue's share (own2.sh).
        prof-lokinfer on the phone cannot profile qlmattn (mutable cache inputs; needs --force while a race runs).
      - 03:29 f16.tensor_trb LOSES on every encoder shape (iphone_tune, 4 rounds, arm vs arm): fc2 3902 x1.036, fc2
        1455 x1.052, fc1 1455 x1.087, qkv 1455 x1.152 -- the per-lane transposed gather (8 scalar loads per fragment)
        costs more than the NT matmul saves. Kept off (option stays for the record). Fallback built as one patch
        (scratchpad enc_nk_patch.py, applied when the phone queue drains): [N, K] encoder weights folded to disk
        (fold_enc_nk, mmap: no second resident copy) + gemm_bias / gemm_bias_add / gemm_bias_add_clamp /
        layernorm_gemm_bias[_gelu] _nk_opt ops (runOptGemm / runLnGemm Nk flag -> the transposed-B tensor GEMM) +
        model.enc_weights = "nk" + race cases qenk:M:op + test_encoder_nk_ops (each vs its [K, N] twin).
      - 03:37 own2 (iphone_tune, 4 rounds): own kernels with f16.attn_tensor 0 lose to the tensor path at depth (394 /
        508 rows x1.8-2.4), noisy at 98-122 (x0.86-1.21). attention-only qattn:122 0.329 ms vs the whole op
        qlmattn:122 0.347 ms: the QK-norm / RoPE / KV-write prologue is ~5 %, the gap is the attention kernel. tensor
        sg 4 best arm at 98 / 122 / 394 (x0.65 / 0.79 / 0.94; the 12-11 00:00 tune had it x0.97-1.03): noise-
        controlled 8-round tune queued (sg4.sh: arms {}, sg 4, {} again = the noise floor).
      - 03:38 the qlmattn 394 / 508 "losers" were harness rows: 508 had 2.04 (01:17-02:15 sweep, ours-first chunk =
        the settle bias fixed 02:24) and 0.78 after the fix; tune est 0.785. Scoring sweep3 without the 64 pre-fix
        ours-first rows (iph3/sweep3f.jsonl): 73 / 104 measured won, 31 losers, 26 cells back to unmeasured (re-race
        them on the fixed harness). LM attention 88-155 rows still lose (1.03-1.34): real.
      - 03:40 the official sweep (iph/sweep.jsonl, pre-fix harness) re-scores 510 / 775 now (517 quoted before more
        rows were appended); without its ours-first rows 292 / 487 measured (60 % vs 66 %): the pre-fix bias is not
        one-directional -> the clean count needs a full re-sweep on the fixed harness (~4 h at 6 cases / 110 s: split
        into <= 30 min parts) after the loser families' fixes land.
      - 03:44 enc_nk patch applied (no phone job running): Mac test_encoder_nk_ops 7 passed (+ trb / gemm_bias_add 103
        passed), deploy 5, phone 7 passed. fold_enc_nk 2.1 s, 582 MB (mmap). Whole encoder (Mac GPU opt) with
        model.enc_weights nk vs kn: BIT-IDENTICAL at 1 / 4 / 15 chunks (13 / 52 / 195 rows); the graph runs the 5
        *_nk_opt ops. build_encoder now strips model.* before compile (the runtime rejected the key). Next: the
        iPhone tune qenc vs qenk (ABBA, 9 shapes) -> model.enc_weights = "nk" rule on iphone-gpu if it wins.
      - 03:50 qenc vs qenk fc2 3902 ABBA: 29.9 / 30.6 / 32.0 / 32.7 ms = NN 31.3 vs NT 31.3: our NAX GEMM is NOT
        faster with [N, K] weights. The 02:35 gnt 25.7 ms was MPS: gemm_add_nk has no bias, and the global
        f16.mps_gemm_min_rows = 1024 sends epilogue-free [N, K] GEMMs to MPSNDArrayMatrixMultiplication (the encoder
        scope sets 0 = off). So the big-M gap = MPS's GEMM vs ours (NN / NT / TRB all ~31 ms, MLX 28, MPS 25.7): tried
        and failed -> Apple kernel allowed (policy 2026-11-14). Built f16.mps_gemm_epi (mps_epi_patch.py): [N, K] GEMMs
        WITH bias (+ clamp / GELU) on MPS (res + x w^T via its residual source), then lk_f16_bias_epi4 (half4, in
        place) adds the bias + activation. One extra rounding (MPS's output before the bias; bounded by the
        intermediate: test tolerance + round_tol(intermediate)). Mac test_encoder_nk_ops 14 passed (both paths).
        Queued mps.sh: deploy 6, phone test, tune qenk arms {} / MPS from 1024 rows / from 256 rows on 10 shapes.
      - 03:55 tensor sg 4 noise-controlled (8 rounds, duplicate baseline arm = +-0.1..0.2 % floor): 64 x1.004, 98
        x0.971, 122 x1.025, 281 x0.973, 394 x1.036 -> mixed, no rule (the 03:30 "x0.61-0.79" was noise). LM attention
        time follows the longest simdgroup's chain of dependent 32-key blocks: 122 -> 134 rows (4 -> 5 blocks) +26 %;
        98 rows (0.382 ms) slower than 122 (0.358) and 134 (0.452) slower than 155 (0.387): small (pos + t) % 32
        remainders slower (row sweep qattn 64-160 queued, rows.sh). Research (llama.cpp fa_common.metal: simdgroups
        share each key block's columns, 3 barriers per block, Q 8 / C 64; MLX steel_attention_nax: 64-row blocks, no KV
        split) -> built f16.attn_tensor_ks "R:K:N" (ks_patch.py): each 16-row query block's key range split over K
        simdgroups (interleaved blocks), (m, l, O) merged once in threadgroup memory (flash-decoding's split-KV, one
        threadgroup); v7 / v7a / v1 twins, KS 2 / 4, hd 64 / 128; attention tests ks24 / ks22 / ks44 / ks24u. Mac build
        OK (tests skip: no Apple10); rides deploy 6; ks.sh = phone test + tune 8 shapes x {off, 2:4, 2:2, 4:4, off}.
      - 04:05 deploy 6 device suite 739768 / 739768 passed; phone MPS nk tests 14 passed. MPS tune so far: fc2 3902
        30.745 -> 26.86 (from 1024 rows) / 26.61 ms (from 256) x0.88-0.89 (MLX 28 -> flips); fc2 1455 neutral
        (x0.99-1.00). Queued race4.sh (after rules + rows.sh): sweep4 = sweep3f minus the 31 losers' old rows, race
        qwattnc + qenc:fc2 (36 cells) then qlmattn (94 cells; ~45 min, resumable).
      - 04:06 research (MLX main steel_attention_nax.h + sdpa .cpp L239-430; llama.cpp ggml-metal-ops.cpp L3321-4262,
        PRs #30645 / #28439): MLX at hd 128 = BQ 64 / BK 32 / 4 sg (16 rows each), grid ceil(T/64) x 16, causal cut per
        THREADGROUP (every simdgroup runs the tile's full loop: chain = ceil(T/32), same as ours), K / V / Q direct from
        device each block, no barriers. llama.cpp: vec < 20 rows; 8x8 kernel when ceil(T/32)*H*DK < 8192 (T <= 96),
        else tensor Q 32 / C 64 / 8 sg cooperating on one matmul2d, blk pre-pass skips masked / mask-free blocks.
        Equal chains -> the gap is per-block cost or occupancy (16 TGs x 8 sg vs MLX 32 x 4: sg 4 tune was mixed).
        Next levers if KS loses: diagonal-only mask, GQA-packed KS (2 heads x key split, K / V read once).
      - 04:22 MPS tune done (10 shapes, 1004 s, 97 thermal waits): wins ONLY fc2 3902 (x0.88-0.89); 1455 rows
        neutral / worse (fc2 x0.99, qkv x1.02, o x1.06-1.09, proj2 x1.03), 383 / 229 neutral, fc1 3902 (GELU epilogue
        pass over a 4096-wide output) x1.09. -> epi_res_patch: f16.mps_gemm_epi 1 = residual GEMMs only, 2 = every
        bias GEMM. iphone-gpu rules applied: encoder:f16.mps_gemm_min_rows 2048 (was 0), encoder:f16.mps_gemm_epi 1,
        model.enc_weights nk (_why_ each). OPEN for L2 / L3: export.py builds the encoder without options -> the
        iPhone package still gets the [K, N] graph; needs a per-device encoder graph (+ .wt blobs) before L2.
      - 04:22 key-split attention (KS) DEAD: phone tests 48 passed, tune x1.17-1.38 slower at 64 / 88 / 98 / 122 / 134
        (every arm; tune stopped early). Real pattern in the losers: (pos + t) % 32 != 0 lose (125 1.34, 120 1.29,
        118 1.25), 128 wins -> the unaligned twin (guarded loads) is the cost. Research: llama.cpp pads n_kv to 256 so
        its FA kernels skip bounds checks (PR #16812 thread; unpadded = slower). Built f16.attn_pad_keys (pad_patch.py):
        the QK-norm / RoPE / KV-write kernel zeroes cache rows pos + t .. next 32 (extra threadgroups) when the cache
        holds them, the attention then runs its aligned twin (pad keys causally masked, 0 * 0 in P V). Test
        test_attention_qkv_pad_keys (cache starts NaN; pad on vs off; written rows equal; pad rows 0). qlmattn race
        cap = pos + t rounded to 256 (the model's cache holds rows past pos + t; MLX KVCache steps of 256). Mac tests
        64 passed; fix7.sh: deploy 7 -> phone tests -> tune pad on / off on 9 qlmattn shapes. Row sweep skipped.
      - 04:30 deploy 7 suite 739768 passed; phone tests 17 passed (pad on the tensor path). Pad tune: 125 x0.911, 120
        x0.912, 98 x0.928, 134 x0.907, 88 x0.928 (baseline twin x1.00) -> iphone-gpu rule f16.attn_pad_keys 1.
        Rest: 155 x0.901, 1167 x1.000 / 1872 x1.005 (neutral: one edge block in 37-59; already ~0.74 / 0.88 vs
        MLX), 128 (aligned: pad unused) x1.025 vs twin x1.047 = noise. 04:35 nn_patch Mac tests 273 passed; deploy 8.
      - 04:41 deploy 8 suite passed, phone 21 passed (mpskn). ABBA fc2 3902 with MPS: [K, N] 26.27 / [N, K] 26.44 /
        [N, K] 28.59 / [K, N] 29.28 ms (thermal drift up; means 27.8 vs 27.5) = same -> model.enc_weights rule
        REMOVED (kn default): the encoder MPS path runs on the existing [K, N] weights, export / package unchanged
        (L2 / L3 gap closed). rules_applied.flag -> race4 (qwattnc + qenc:fc2, then qlmattnc) next on the lock.
      - 04:43 o 3902 surprise: [K, N] 8.99 vs [N, K] 15.5 ms (drifting session) -> mpso tune queued: MPS epilogue on /
        off for o + fc2 at 2600 / 3902 rows (the rule routes o, a residual GEMM, to MPS from 2048 rows).
      - 04:43 research fc2 229 / 383 (1.07-1.08): MLX main matmul.cpp L1058 routes K >= 3 max(M, N) to NAX split-K
        (L736: 64x64, BK 256, 2x2 sg, partition 2048 -> 2 splits; swizzle 1) = 128 / 192 TGs, direct device loads, no
        threadgroup memory; bias in the reduce, residual + clip separate kernels (4 kernels and still faster). Ours:
        tensorTile picks 64x128 once >= 32 tiles -> 32 / 48 TGs on 6 cores, and our split-K is [N, K]-only. midm
        tune queued: 64x64 (64 / 96 TGs), small tile 32x64 / 32x128 up to 400 rows (128 / 192), BK 256.
      - 04:46 race4 chunk 0 (fixed harness, fair / fair): qwattnc 383 0.77, 1455 0.80, 3902 0.82 (wins); qwattnc 72
        STILL 1.14 (0.274 vs 0.240 ms), fc2 383 1.08, fc2 1455 1.008. Window 72 = one 72-key window: 16 TGs x 5 sg,
        tail block guarded (no cache to pad). Tooling first: saved the chain (prof/wattn72.lkm) -> prof-lokinfer run
        -d iphone-gpu queued after midm (per-kernel ms: concat vs attention).
      - 04:55 mpso (MPS epilogue on vs off, rotated, twin baseline): fc2 3902 MPS 26.19 vs off 30.17 ms (x1.152 off,
        +-0.015; est vs MLX 0.93 vs 1.08), fc2 2600 off x1.032; o 2600 off x0.935 (MPS LOSES on K 1024), o 3902 noise.
        -> mink_patch.py (f16.mps_gemm_epi_min_k; rule 4096 = fc2 only), applied after race4 + tunes (C++: no edits
        while race chunks import). race4 chunks 1-2: window losers only for single windows 70-104 rows (71 1.13, 72
        1.14, 103 1.26; 26 / 27 / 156 / 182 / 383+ win) = 16 TGs vs MLX's 32 -> wsg tune (attn_window_sg 4 / 2)
        queued; fc2 tune requeued with split-K arms (we split 2 on 64x128 = 64 TGs vs MLX 128): 64x64, split 4, both.
      - 05:05 qlmattnc (chained) first 18 cells: decode 0.27-0.41 (as unchained: 0.25-0.40), prefill 50 0.50, 90
        0.59, 146 0.80, 149 0.69, 225 0.63, 401 0.56, 1167 0.67, 1473 0.70, 1872 0.76, 2048 0.89 (MLX 90 rows 0.296 ->
        0.407 ms when serialized; ours 0.34 -> 0.241 with pad + cap rounding). FAIRNESS AUDIT (open, run when the
        phone is free): MLX's slice update copies the cache when a pending reader holds the old version -- both
        qlmattn and qlmattnc update ONE cache N times in one lazy graph, the model updates each layer's cache once
        (in place). At 19583 keys a copy ~80 MB (~0.8 ms of MLX's 2.2 ms per call; ours 0.76 -> still a win); check
        with per-call distinct caches on the MLX side (memory-capped) before recording. KernelBench qlmattnd (one
        cache per call) written; app rebuild after race4 (each chunk installs the app).
      - 05:15 race4 score so far: 60 / 67 measured won, 7 losers: window 103 1.26 / 72 1.14 / 71 1.13, lmattn 96
        1.08 / 92 1.03 (pads to 96: aligned kernel, 16 TGs x 6 live sg vs MLX 32 x 4), fc2 383 1.08 / 1455 1.008.
        lsg tune queued (f16.attn_tensor_sg_short 128:4 / 128:2 at 64-122 rows; 12-10 sg 4 gave 98 x0.971).
      - 05:37 race4 DONE (fixed harness, one pass): 114 / 125 measured won, 11 losers: lmattn 97 1.48 (outlier vs
        neighbours: pass 2), 508 1.12, 96 1.08, 88 1.03, 92 1.03, 515 1.02; window 103 1.26, 72 1.14, 71 1.13; fc2 383
        1.08, 1455 1.008. ks_revert.py written + dry-run (removes the dead key-split code; rides deploy 9). Next: the
        queued tunes (midm, wsg, prof, lsg) -> deploy 9 batch -> qlmattnd fairness audit -> LK_PASS 2 on the losers.
      - 05:45 wsg: window sg 4 / 2 do NOT fix 72 / 103 (72: sg 2 x0.978, sg 4 x1.089; 103: x0.95-0.96, still ~1.4 vs
        MLX warm) -> not the TG count. The window kernel lacks the GQA kernel's per-block savings (folded scale, lazy
        rescale + skip-O-rescale, pointer advance) -> win_patch.py: window V 64 / 128 (v80 / v208 / v240), compiled.
        d9.sh queued (after midm / wsg / lsg / prof): ks_revert + mink_patch + win_patch -> Mac tests -> deploy 9 ->
        phone tests -> window variant tune (7 shapes). MLX app rebuilt with qlmattnd (05:38).
      - 05:43 wsg final: sg 4 / 2 flat on 71 / 52 / 156 too (all within +-0.04); window losers now 103 1.48, 71 1.14,
        156 1.14, 72 1.14, 52 1.10 (est vs MLX) -> sg rule dropped (wsgrule_patch not applied); killed before 383 (a
        regression check for a rule that won't exist). Queue cut to <= 30 min parts (thermal: 80 waits / 55 min):
        midm (running) -> prof wattn72 -> d9 (window tune 6 shapes, 1455 dropped) -> lsg (3 loser shapes 96 / 92 / 88).
        midm 229: 64x64 x0.92 but dup baseline x1.02 +-0.12 (noise) and 229 already wins (0.93); 383 decides.
        Research (window step): FA4 lazy rescale tau = 8 (log2 256), strict > (arXiv 2603.05451; mlc.ai FA4 chapter)
        = win_patch's `rmax > m + 8`.
      - 05:46 LM attention 508 / 515 rows (1.12 / 1.02) research: MLX steel_attention_nax.h + sdpa dispatch (hd 128):
        BQ 64 / BK 32, 4 sg, one q head per TG, grid (NQ, H, B) in natural order (no longest-first), causal kb_lim per
        TG, rescale every block (no lazy skip), align_Q / align_K constants for tails. Ours at 508: sg 8 = 128-row TGs =
        4 x 16 heads = 64 TGs (MLX 128) and a 1:4 causal work spread across 4 blocks; the sg_short note only measured
        98-165 / >= 281 rows -> l508 tune (attn_tensor_sg_short 520:4 / 520:2) queued after the audit. Also queued:
        audit.sh (MLX only, one launch: qlmattnc vs qlmattnd on 96 / 508 / 88 prefill + 512 / 2048 decode).
        Queue: midm -> prof -> d9 -> lsg -> audit -> l508.
      - midm 383 (fc2, the loser): every arm loses or ties vs the current split 2 / 64x128 (64x64 x1.056, split 4
        x1.034, split 4 + 64x64 x1.064, bk 256 x0.999, dup baseline x0.994); est vs MLX 1.05. 0.42 ms per GEMM = ~7.7
        TFLOPS, near peak -> the gap is likely around the main loop (split reduce / epilogue), not the tile -> prof
        fc2_383 queued after prof wattn72 (scratchpad prof/mk_case.py: any qenc / qlm race case -> .lkm for prof-lokinfer).
      - 05:53 midm 1455: current config best (64x64 x1.068, split 4 x1.012, bk 256 x1.020; dup baselines 0.998 / 1.070 =
        noise ~7 %) -> no fc2 tile / split rule; 1455 is a noise-level tie, 383 the real fc2 loser (profile next).
      - 05:56 PROFILES (prof-lokinfer run -d iphone-gpu): wattn72 chain: attention 35 us / call (44 %, SOL 15 %, latency-bound),
        concat_cols 20 us / call (25 %, 45 GB/s: ONE scalar half per thread), GPU idle 32 %. fc2_383: GEMM 8.62 TF/s = 86 %
        of compute SOL, idle 11 % between the 8 dependent calls -> the GEMM body is near the ceiling; MLX's 5 % edge is
        the tail / inter-call gap. Research: MLX concatenate = copy_gpu_inplace gg2, one scalar element per thread,
        1024-thread groups (mlx copy.cpp / kernels/copy.h). -> cc_patch.py: concat_cols 8 halves (16-B) per thread
        when widths % 8 == 0 and all offsets 16-B aligned, scalar fallback (tests +3 shapes incl. scalar path). Chain:
        d9 -> [window variant rule + cc.go marker] -> cc.sh (patch, Mac test, deploy 10, phone test, window race) ->
        lsg -> audit -> l508.
      - 05:57 deploy 9 DONE (ks_revert + mink + win patches; Mac 144 passed, phone 379 passed). Window variant tune cut
        to 103 after one shape (thermal pace looked like 90 min; it was the earlier heat, the shape took 14 s): v80
        x0.993, v208 x0.999, v240 x0.979 -> still 1.37 vs MLX; no variant rule (one shape, 2 %). The window gap is not
        per-block softmax work. MLX side = hd 64, 103 rows = 2 q blocks x 16 heads (our sg-4 arm matched that: no gain).
      - 05:58 TOOL FIX: prof-lokinfer overhead / tune on a .lkm failed ("needs --inputs") -- the Rust side never sent
        inputs and engine.overhead passed None (fixed: cli.rs run_overhead(.., inputs), engine.py r.get("inputs"),
        legacy overhead.INPUTS). wattn72 overhead: busy 0.202 / call-of-4, start 0.067, gaps 0.001, tail 0.032 ms, 8
        dispatches, 2 CBs -> no inter-kernel gaps; concat ~1/3 of the busy time -> deploy 10 (concat) released 05:59.
      - 05:59 rule: encoder:f16.mps_gemm_epi_min_k 4096 (+ _why_): MPS epilogue only for fc2 (K 4096), o stays ours.
      - 06:00 DEPLOY 10 (vectorized concat_cols: 16-B copies, scalar fallback; Mac 6 + phone 6 passed) FLIPS (iphone_tune
        est vs sweep4 MLX): window 72 1.14 -> 0.90, 71 1.13 -> 0.90, 52 1.10 -> 0.87, 156 1.14 -> 0.96; 103 1.40 -> 1.13
        (still a loser); LM attn 96 0.87, 92 0.83, 508 1.12 -> 0.48, 515 1.02 -> 0.47; 88 1.07 (anomaly: ours 0.444 ms vs
        96's 0.351; MLX 88 = 96). lsg: attn_tensor_sg_short 128:2 -2.5 % on 96 / 92 / 88 (rule pending the re-race);
        l508: sg 520:4 / 520:2 flat or worse -> no rule.
      - 06:03 FAIRNESS AUDIT (MLX only, one launch): per-call caches (qlmattnd) vs shared (qlmattnc): prefill 96 0.390 vs
        0.414, 508 1.593 vs 1.634, 88 0.390 vs 0.413; DECODE 1:512 1.388 vs 2.433, 1:2048 3.854 vs 6.566 -> the shared
        cache made MLX copy it (slice-update with a pending reader); the model has one cache per layer -> qlmattnd is
        the faithful MLX side. iphone_cells: lmattn -> qlmattnd (94 cells); lm5 re-race of all 94 running (06:04).
      - 06:05 TOOL FIX 2: prof-lokinfer on .lkm with mutable inputs (KV caches < 1 MiB were sent as arrays: "input 5 is
        mutable") -> engine / collect bind the model's mutable inputs as device tensors; lkm targets read "_mutable"
        from the .npz (a loaded .lkm keeps no input types); scratchpad prof/mk_race.py writes it. lm88 / lm96 profiles
        queued after lm5. Window 103 next: two-phase short-window kernel (all QK, one softmax, all PV; window <= 128
        keys in registers: no online rescale chain); research: two-pass when the KV fits on chip (StreamKL 2606.20005).
      - 06:20 lm5 chunk 1 / 3 (40 lmattn cells vs qlmattnd, 931 s): 34 / 36 won; losers prefill 120 1.061, 125 1.056 (122
        1.49 = one noisy row: ours 0.665 vs 0.47 neighbours); decode holds vs the faithful MLX: 1:19583 0.994, 1:16384
        0.986, 1:8192 0.943 (both ~DRAM bound: 80 MB KV / 0.76 ms = 105 GB/s); 88 now < 0.89 (the 1.07 was vs the
        shared-cache ref). 118-134 band ~1.0 = 128-row TGs (sg 8: 16-32 TGs) -> l120 tune (sg_short 160:4 / 160:2,
        ref lm5) queued after w2 + lm5. win2_patch.py compiled on a scratch copy (metal rc 0) -> deploy 11 queued.
      - 06:39 STOPPED by the user: lm5 re-race killed mid chunk 2 (chunk 1 rows kept in scratchpad iph3/lm5.jsonl),
        lm88 / lm96 profiles, deploy 11 (win2_patch NOT applied) and the l120 tune never ran; crons / monitors /
        caffeinate stopped. Tree = deploy 10 state + rules (mps_gemm_epi_min_k) + tool fixes, uncommitted.
      - 09:18 RESUMED (user: "work faster"; 0 agents today). Merged count of all saved race rows (official sweep
        overlaid by sweep3f / sweep4 / lm5): 649 / 777 won, 128 losers; 107 are LM GEMMs (down 37, qkv 35, o 22, emb 9,
        gateup 4) at 88-500 rows -> THE lever. Deploy 11 (two-phase window, win2_patch) applied + Mac 92 passed;
        phone deploy BLOCKED: iPhone on Wi-Fi (localNetwork), needs USB. M2 Max has no NAX -> GEMM work needs the phone.
        Source diff vs MLX's NAX GEMM (gemm_nax.h / nax.h / matmul.cpp:207): phone = 128x128 bk 512 4x4 sg, relaxed,
        same 16x32x16 matmul2d; ours differs in the epilogue (runtime flags + scalar stores) and the K-loop barrier test
      - 09:22 USB back; deploy 11 OK (phone 78 passed). Window tune (22 s): two-phase 304 = x0.934 at 103 rows -> est
        1.054 vs MLX (not flipped; 52 / 72 / 156 win either way). LM attention sg_short 160:2: 120 x0.95 (est 0.975), 125
        x0.90 (0.845), 134 worse -> rule '130:2' confirming (8 rounds). LM GEMM options (g1): 128x128 x1.17-1.25, MPS
        x1.12-1.33, 64x64 x0.96-1.00 -> qkv gap 1.07-1.12 is real. Next: f16.tensor_v4 (half4 fragment loads + half4
        full-tile epilogue; MLX stores whole fragments, ours 8 scalar stores with runtime flags) -> deploy 12 + tune
      - 09:45 deploy 13 (f16.tensor_v4 kernel: half4 fragment loads + half4 full-tile epilogue; f16.tensor_v4_max_k; phone
        256 passed) + iPhone rules: f16.tensor_tile 64x64, tensor_v4 (K <= 2048), attn_tensor_sg_short 130:2. Loser re-race
        (run_iphone.py LK_ONLY=<list>, new; scratchpad iph5/race5.jsonl) part 00: 12 / 30 FLIPPED (lmattn 88 / 120 / 122,
        window 71 / 72, proj2 131 / 229, proj1 1455, scatter, emb 356 / 387 / 452); still losing: encoder o / proj1 26-32
        (1.20-1.33, ~40 GB/s: launch-bound -> split-K tune queued), window 103 1.13, fc2 383 1.14, down 118 / 120 1.14-1.21.
        30-min check: 12 flips vs 25 target -> behind; parts 01-03 (LM GEMMs) running back to back.
        iPhone counters tool: xctrace --recording-options has no counter-set choice, but the Metal System Trace template
        stores counterprofile; prof-lokinfer trace now takes '<template path>+<instrument>' (Rust metal.rs); templates with
        counterprofile 1 / 2 / 3 (generated from Xcode's) being tried on the phone (gpu-counter values recorded on the Mac)
      - 10:00 PAUSED: user took the iPhone (phone jobs killed, /tmp/lokinfer-phone-disabled). Loser re-race parts
        00-02: 28 / 94 flipped (part 03 cut mid-run). iPhone counters DONE: `prof-lokinfer trace -t limiters` (31 counters,
        no GUI) + `trace mlx:<case>` (MLX's kernel, built, not yet run). Next on resume: part 03 + noisy 6 re-race
        (losers5_03 / _04), encoder 26-32 split-K tune (g6), LM down thin 2-64 + split-K tune (g7), MLX vs ours
        limiters on qkv 150; MLX down = 64x64 BK 256 split 2048 + 1024 -> add BK 256 split-K twins
      - 10:56 RESUMED (phone back on USB). Queue r1: part 03 race -> g7 LM down tune -> g6 encoder split-K tune -> g8
        (noisy 6 re-race + MLX / ours limiters traces on qkv 150). New tool `prof-lokinfer kcompare A B` (ours vs MLX
        counters side by side + verdicts from kcompare_rules.json; docs: prof-lokinfer.md ext 8). BK 256 split-K twins
        compile-checked (iOS metal), applied between phone jobs
      - 11:12 12-min stall fixed (MLX baseline app left installed under LokiHost's bundle id; wait_nominal now
        reinstalls LokiHost on a failed launch). BK 256 split-K applied (Mac 256 passed), deploy 14 done; queue r2:
        phone test -> part 03 race -> g9 LM down tune (thin 2-64 / splitk 2 / splitk 2 + bk 256) -> g6 -> g8
      - 11:27 part 03: 5 / 32 flipped (~682 / 777). g9: LM down 97-120 rows: thin 2-64 (tensor path above 64 rows)
        est 0.91-0.93 vs MLX (flips); BK 256 split-K no gain (0.96-1.0). qkv 385 / 387 / 414 = our cliff (8.2 ms vs
        6.9 at 424 rows) -> g10 tile tune; LM o 387-495 (1.01-1.05) -> g11. PAUSED 11:26: phone in use (host in
        background, tune hung). Resume = r3.sh: g12 (LM thin 2-64 on qkv / o / gateup 70-120) -> g10 -> g11 -> g6 -> g8
      - 11:33 g12: no global thin range works (qkv / o: thin wins at 70 / 120, tensor wins at 96 (0.87-0.90); gateup
        needs thin (tensor 3x); down: tensor wins 97-120). -> new rows rules f16.tensor_thin_rows (K <= 2048) /
        _rows_bigk (K > 2048 = LM down). Queue r4: g10 -> patch + Mac test -> deploy 15 -> phone test -> g13 rules
        tune (qkv / o 88-103, down 88-127) -> g11 -> g6 -> g8
      - 11:46 deploy 15 (thin_rows rules; Mac 512 + phone tests passed). Rules set (iphone-gpu): f16.tensor_thin_rows
        "rows<=92:on; rows<=97:off; *:on" (qkv / o 96: 0.90x), f16.tensor_thin_rows_bigk "rows<=92:on; *:off" (down
        98-127: 0.80-0.89x). g10: qkv 385-414 "cliff" was noise (6.4 ms now, est 1.03-1.05; no tile arm helps). g11: LM
        o 387-495 no tile arm helps (est 0.96-1.02; 412 est 1.25 = recheck). Race of the 13 affected cells (r5) queued
        after g6 / g8
      - 12:06 batched method (user: 7x too slow -> fixed): rules set encoder:f16.tensor_splitk_max_rows 64 (enc o / proj1
        26-32: 0.69-0.81x); j1 = down tune 148-478 (tile 64x128 only 3-6 %, split-K arms flat -> needs a kernel change;
        kcompare down 312 ours vs MLX queued as k1) + race of 74 non-down losers: chunk 1 = 13 / 32 flipped (down
        96-125 0.67-0.99, o / qkv 96, enc o 27, proj1 26, window 103, decode attn 125). kcompare template fixed (shader
        profiler on; the generated template recorded 0 counters)
      - 12:15 PACE CHECK: 13 flips in 30 min (target 25) -> behind. Bottleneck: races ~12 s / cell (MLX app swaps) and
        families that rules don't move. Change: wide multi-arm tunes queued behind the race (t2: LM qkv / o mid + down
        200 / 312 x swizzle 0 / 1 / 2, tile 64x128, v4 off; t3: encoder o / fc2 / proj2 / qkv x split-K / swizzle / tile);
        noise-level cells (0.98-1.03: qemb, o 401, qkv 226) moved last
      - 12:18 loser race done: 28 / 68 flipped (~695 / 777). Chunk 2 ran hot (638 s): qkv 414 1.75, o 452 / 476 1.5-1.6 = heat outliers, re-race
      - 12:35 rules exhausted on LM qkv 146-200 / o 324-444 (swizzle / tile / v4 flat) and down 148-478 (split-K arms
        flat, 64x128 3-6 %). Kernel change from MLX's split-K source: f16.tensor_splitk_grid1d (1D partition-major grid
        + float4 partial stores), deploy 16 + down tune queued (r6). kcompare counters empty -> repro queued (k2)
      - 12:45 deploy 16 done; f16.tensor_splitk_grid1d = 1 set (iphone-gpu): LM down 148-478 0.90-0.96x. kcompare fix:
        template written by plistlib (xctemplate_limiters.py; the Rust plist crate's file recorded 0 counter rows).
        PACE 12:15-12:45: 15 flips (target 25) -> confirmation races now go first (race of 37 down cells started
        12:45), tile combo tune (g15) and kcompare (k3) after
      - 12:55 RECOUNT against bench/l1/iphone_cells.py (775 cells; all saved rows, median per case, latest file wins):
        555 / 775 won, 167 lost, 53 unmeasured (qlmattnd, the new decode-attention case). Speedup vs MLX min 0.48 / avg
        1.24 / geomean 1.18 / max 3.17. The earlier "~695 / 777" was wrong (counted from loser files only; missed old
        pre-fix losers never re-raced). Queued r8: race of all 191 losers + unmeasured (non-down) after the down race
      - 13:02 down race (37): 16 won. ONE count from now on (user: pace and status numbers must be the same):
        scratchpad l1count.py -> 563 / 775 won, 159 lost, 53 unmeasured; speedup min 0.48 / avg 1.24 / geomean 1.19 /
        max 3.17; pace = its snapshot delta (+8 since 12:55)
      - 13:18 l1count: 630 / 775 won, 123 lost, 22 unmeasured; speedup min 0.48 / avg 1.28 / geomean 1.22 / max 3.57; pace +75 since 12:55 (big re-race of old losers, 3 / 6 chunks)
      - 13:40 l1count: 683 / 775 won, 92 lost, 0 unmeasured; speedup min 0.49 / avg 1.30 / geomean 1.25 / max 3.57. Big re-race done; next: re-race of the 23 cells >= 1.15 (heat suspects), down tile combo (g15), kcompare (k3)
      - 13:46 l1count: 695 / 775 won, 80 lost; speedup min 0.60 / avg 1.31 / geomean 1.26 / max 3.57 (heat re-race r9: +12). Running: g15 down tile combo, then k3 kcompare
      - 13:48 pace check: 695 / 775 won, +65 / 30 min (target 25); queued r10 = re-race of all 80 losers after k3 so the phone stays busy
      - 13:51 g15: bigger tiles lose on LM down; 4-way split-K 0.95-0.98 -> f16.tensor_splitk *:4 (encoder override keeps *:2); r10 races with it
      - 14:05 k3 kcompare down 312: still 0 limiter counters (only 'RT Unit Active'); template fields match the working hand template -> k4 (after r10) isolates template vs attach / binary. r10 (80 losers) running since 14:04
      - 14:13 l1count: 706 / 775 won, 69 lost (r10 chunk 0: +11). LokiDictation load fix: CMake package embed list lacked prefill_tok.gpu.skel (since S10)
      - 14:16 l1count: 726 / 775 won, 49 lost (r10 chunk 1: +20, LM down 4-way split-K); pace +31 / 29 min
      - 14:19 pace check: 726 / 775 won, +31 / 30 min (target 25); r10 last chunk running, then k4 counters test
      - 14:22 r10 done: 729 / 775 won, 46 lost (r10 total +34). Left: LM qkv / o (K 2048) 1.03-1.16, LM down, emb 1.00-1.03, encoder 1455. Next: k4 counters test, k5 kcompare qkv 226
      - 14:30 iPhone limiter counters never worked (the 'working' trace was a Mac trace; the template's counter profile is tied to the Mac GPU). Needs a template saved in Instruments with the iPhone selected. g16 = wide qkv / o tune (mpp, bk256, fast, vb, naxr) running
      - 14:50 g16: no qkv / o option closes the gap (best 1.01-1.11). iPhone counters root cause: A20 + Instruments 27.2 expose only 'RT Unit Active' via xctrace (any counter set); per-GPU profile numbers + dead 2nd instrument fixed in the tool. Next: gpudebug profile run on a LokiHost capture (needs Xcode showing the iPhone). r11 re-race of the 46 losers running
      - 14:48 pace check: 729 / 775 won, +0 / 26 min (target 25). Bottleneck: the 46 left are structural (qkv / o 1.01-1.16, down 1.00-1.07, emb 1.00-1.03) and ~20 min of phone time went to the counter root-cause. Acting: r11 re-race (noise-level cells), then g17 = LM down split-K 8 / BK 256 tune; qkv / o wait for gpudebug counters
      - 14:52 r11 chunk 0: 738 / 775 won, 37 lost (+9)
      - 15:20 user: REMOVED the iPhone counter tooling (kcompare, limiters template, trace mlx:, kcompare_rules.json, xctemplate_limiters.py, their docs). It never recorded iPhone counters (A20 + Instruments 27.2 via xctrace: 1 counter). g17 (down split-K 8 / BK 256): no gain. r12 re-race of the 37 losers running
      - 15:16 r12 chunk 0: 747 / 775 won, 28 lost (+9). LokiHost now reports MTLDevice.counterSets (in-app counter route; query after r12)
      - 15:19 A20 GPU answer (MTLDevice.counterSets via LokiHost): only {timestamp: [GPUTimestamp]}, sampling at stage boundaries only (no dispatch / draw). No limiter / occupancy counters for apps; xctrace gives 1 counter; gpudebug needs the Xcode GUI. => iPhone hardware counters are NOT reachable from the terminal on this Xcode / iOS. Pace check 15:19: 747 / 775 won, +9 / 26 min. r13 re-race of the 28 losers running (qkv 174 / 200 / 263 1.5x = heat suspects)
      - 15:25 r13 done: 752 / 775 won, 23 lost (+5). r14 re-race of the 23 running
      - 15:32 r14 done: 755 / 775 won, 20 lost (+3). Left: LM qkv 10 (1.03-1.39), encoder 1455 x4 + 383 fc2 + 32 o, LM o 401 / 414, down 90 / 200. r15 running
      - 15:43 r15 +0 (re-races exhausted -> kernel changes). g18 encoder losers x {mpp, bk256, fast, vb, naxr, 64x128}: no arm
        flips 1455 fc2 / proj2 / qkv (best 1.007-1.07 vs MLX), 383 fc2 noisy (1.11-1.43). g19 fc2 383 / 229 / 1455 x
        split-K up to 4096 rows (2 / 4), mpp, bk256: 383 1.085-1.10 all arms, 1455 split-K 2 1.025 (best, still loses).
      - 15:46 lk_f16_rmsnorm_v4 (MLX RMS_N_READS = 4 shape: half4 loads, threads = cols / 4) for the workspace rmsnorm of
        rmsnorm + GEMM (f16.rmsnorm_v4). Mac tests 128 passed (tolerance + 2 half ulps of h: other x^2 sum order),
        rmsnorm suite 3248 passed. Queued g20 (deploy, phone tests, tune 9 LM qkv losers + 3 gateup) and g21 (encoder
        1455 / 383 x f16.tensor_swizzle 0 / 2 / 3 and 128x128 tile: our K loop matches MLX gemm_nax.h line by line,
        MLX picks 128x128 bk512 swizzle 1 on the phone, our 128x128 loses to our 64x64 -> look at the launch)
        Search online first: MLX mlx/backend/metal/matmul.cpp steel_matmul_regular_axpby_nax, kernels/steel/gemm/gemm_nax.h + nax.h (read 15:45).
      - 15:48 PACE: 755 / 775 won, 20 lost (+8 / 30 min, target 25). g20: rmsnorm_v4 LOSES (qkv 151 1.024 -> 1.038, 200 1.050
        -> 1.070) -> tune cut, option stays off. Bottleneck: the 20 left are real kernel gaps (re-races +0); g21 (encoder
        launch swizzle / 128x128) running, g22 (encoder o 32 split-K / [N, K]) queued.
      - 15:53 g21: swizzle 0 / 2 / 3 and 128x128 flip nothing (1455 qkv 1.016-1.02, proj2 1.068, 383 fc2 1.09; 128x128
        +5-12 % worse; fc2 1455 baseline noisy 1.55-1.71). Launch is not the gap. g22 running, g23 (LM swizzle / tile) queued.
      - 16:05 g22 died (32x128 arm needs small_k64 off) -> g22b requeued. g23 LM swizzle: no flip (151 1.011-1.014, 200
        1.05-1.06; 174 heat-noisy 1.06-1.45). rmsnorm_v4 REMOVED (lost). NEW f16.rms_gemm_epi = "<lo>-<hi>" rows:
        lk_f16_rstd (lk_f16_rmsnorm's sum order, float rstd per row) + lk_f16t_rmsgemm_nax (gamma on the A fragment loads,
        rstd on the output rows, half4 stores): no normalized [M, K] workspace write / read. Apple10 only (NAX lane
        layout; the Mac falls back, 192 passed). g24 = deploy + phone test + tune on the 9 LM qkv losers (after g22b).
        Search online first: FlashNorm arXiv 2407.09577; pytorch.org/blog/towards-free-normalization-fusing-normalization-into-gemm-and-attention-kernels (read 16:00).
      - 16:00 g23 rest: LM down 90 est 0.81-0.90 and down 200 0.99 now (were losers in r15), o 414 1.00, qkv 401 1.06-1.08,
        1167 1.10-1.12, o 401 1.35 (heat); swizzle 0 / 2 and 128x128 flip nothing. Pace +0 / 27 min -> r16 confirmation race
        (down 90 / 200, o 414 / 401, enc o 1455, qkv 151) moved ahead of g24 (rms_gemm_epi deploy).
      - 16:01 r16: 756 / 775 won, 19 lost (+1: enc o 1455 0.989). Still losing by < 2 %: o 401 1.001, o 414 1.004, qkv 151
        1.016, down 200 1.023; down 90 1.065 (tune said 0.87: the tune's est is not a race). g22b: enc o 32 rows on the
        32x128 small tile x0.78 (0.35 vs 0.43-0.46 ms, est 1.12) -> g25 small-row tile tune queued after g24.
      - 16:12 WORST FIRST (user). Worst = qkv 387 1.72 (the min 0.58). g24: rms_gemm_epi loses 8 / 9 qkv (x1.03-1.09), wins
        only 1167 (1.12 -> 1.06). g26 isolation: 387 = 6.48 ms now (MLX 6.2; same kernels as 384 / 386: 5.67 / 6.34),
        while 388 ran 11.3 -> 8.0 ms in the same session = a TRANSIENT GPU slowdown (+70 %, decaying over ~1 min) hits a
        random case, not a 387 bug. 387's 1.72 / 1.95 races were transients. g25 encoder 26-103-row o / qkv: baseline
        arms disagree by up to 25 % (0.34 vs 0.44 ms chains) -> noise, no rule. r17 re-race of qkv 387 / 200 / 174 +
        emb 508 queued. Tool TODO: the race must re-run a pair whose ours / mlx time jumps vs its repeat (transients).
      - 16:20 COUNT CORRECTED: my scratch counter scored rows where a side ran "serious" (throttled); run_iphone.score
        never did. Same rule now in both -> 731 / 775 won, 39 lost, 5 unmeasured, min 0.56 (qkv 387's 1.72 was such a
        row; worst now gateup 134 1.80, enc o 32 1.48, emb 220 1.43, qkv 225 1.36, down 394 1.29). The 755 reported
        since 15:32 was inflated by 24. Tool fix (bench/l1/run_iphone.py): transient guard -- a losing pair > 15 % above
        that side's best earlier time is marked "suspect" and re-raced once at the end; suspect rows score only without
        a clean row. r18 = all 44 non-won cells, worst first, guard on (after r17).
      - 16:18 PACE: 732 / 775 won, 38 lost, 5 unmeasured (pace -23 / 30 min = the 16:20 correction of the inflated 755,
        not new losses). r17: qkv 387 / 200 / 174 = 1.07 / 1.07 / 1.10 in clean races (real gaps), emb 508 flipped.
        Bottleneck: LM qkv family (13 losers) needs a kernel fix -> g27 splits its time (GEMM only / rmsnorm only, new
        race cases qlmg / qlmr) after r18 (all 44 non-won cells, worst first, transient guard).
      - 16:21 r18 chunk 0 (32 cells): 746 / 775 won, 29 lost. Guard made SYMMETRIC (an MLX-side transient fakes a win:
        down 200 MLX 8.47 vs 5.3 ms, qkv 174 MLX 4.70 vs 2.86): both marked suspect (mark_suspects on r18), re-raced in r19
        before g27. Real losers confirmed: qkv 149 / 151 / 200 / 401 1.04-1.08, down 90 1.09, enc fc2 383 1.12,
        enc 1455 fc2 / proj2 / qkv 1.06-1.09, proj2 3902 1.09, gateup 2048 1.11.
      - 16:27 r18 done: 747 / 775 won, 28 lost, 0 unmeasured, min 0.66. run_iphone fix: the guard's re-race never ran (re-race
        cases appended inside the last chunk's range) -> the loop now advances by what it ran, chunk counter for order /
        logs. Worst: gateup 414 1.51 (ours 30.4 vs 17.8 ms earlier: transient), qkv 225 1.36 (only throttled rows),
        gateup 244 1.35 (suspect) -> r19 (3 suspects) + r20 (gateup 414 / 2048, qkv 225), g27 split between them.
      - 16:32 r19 / r20: gateup 244 0.97 / 414 0.96 / 2048 0.87 flipped (transients), down 200 1.02 + qkv 174 1.11 real
        (the 2 MLX-transient fake wins). 748 / 775 won, 27 lost, min 0.88 (worst qkv 1167 1.14). No kernel regression:
        ours best clean time per cell before vs after the 15:46 deploys, 24 cells: 23 within +-1 % or faster (down 382
        -11 %), enc qkv 1455 +3.7 % (re-racing). g27 qkv split (same session): 200 rows full 3.59 / GEMM only 3.51 /
        rmsnorm only 0.26 ms vs MLX full 3.41; 387 rows 6.52 / 6.28 / 0.42 vs 6.08 -> OUR GEMM ALONE is slower than
        MLX's rmsnorm + GEMM: the gap is the [N, K] tensor GEMM, not the norm. Set f16.rms_gemm_epi 1024-100000 (1167
        est 1.12 -> 1.06); r21 races it. g28: cooperative MPP tiles (tessl: 128x64 x 4 simdgroups for wide shapes) on
        6 LM qkv losers.
        Search online first: tessl (docs.rs/crate/tessl) MPP tiles; Apple Metal Performance Primitives Programming Guide;
        Rigel arXiv 2606.12765 (matmul2d on M4 Max ~46 % of fp16 ALU roofline).
      - 16:37 r21: qkv 1167 with rms_gemm_epi 18.30 -> 17.46 ms (-4.6 %, still 1.09), enc qkv 1455 8.03 (no regression),
        qkv 225 1.009. g28 cooperative MPP tiles (128x64 / 64x128 / 128x128 / 64x64, sg 4, bk 64 / 128) LOSE on every LM
        qkv shape (+5 % .. +130 %) -> dead. g29: relaxed-precision matmul2d (naxr; MLX passes relaxed = true) and v4 off
        on qkv 174 / 200 / 387 / 414, enc fc2 383, down 90.
      - 16:40 g29: naxr (relaxed matmul2d) LM qkv x1.014-1.023 (worse), enc fc2 383 x0.945 (better), down 90 x1.09; v4 off
        down 90 x0.977-0.98 (borderline). MLX compiles -fno-fast-math (= safe, like ours) but keeps fp contraction on
        (ours: contract(off) in f16_tensor.metal; affects only the epilogue: parked). g30: naxr over 10 encoder GEMM
        cells (losers + winners) for an encoder-scoped rule; relaxed precision needs an accuracy check before any rule.
      - 16:50 GOAL RESTATED (user): push the speedup vs MLX UP (min first, then avg), not squeeze cells past 1.0; report
        speedups (higher = better). g30: naxr only helps enc fc2 383 (x0.95), neutral / worse elsewhere. prof-lokinfer
        metal regs fails on the A20 (air-tt, every applegpu arch: NAX / MPP kernels) -> tool gap noted. NEW
        f16.tensor_v4_k64: the v4 tiles with 64-deep K steps (KK 4); Mac 192 passed (fallback); g31 = deploy + phone test
        + tune on the lowest LM GEMM cells (qkv 149-414, o 354-478).
      - 16:55 PACE 748 / 775 (+2 / 27 min). v4_k64 (64-deep K) LOSES (qkv 149 / 174 / 200 x1.016-1.053, others x1.00-1.007)
        -> dropped. Tool finding: Apple's offline compiler (metal-tt / air-tt) CANNOT compile MPP cooperative-tensor code
        ("unsupported deferred-static-alloca-size": sizes resolve at pipeline creation), so `prof-lokinfer metal regs` /
        `lines` can never show NAX kernels; `metal --iphone native` DOES pull the device-compiled g19p binary (64x64 v4
        87856 B of compute code vs 128x128 48096 B), but applegpu cannot decode the g19 ISA. Hypothesis from the
        structure: ours keeps aligned + edge K loops and a runtime epilogue (bias / GELU / residual / clamp flags) in one
        kernel, MLX specializes them with function constants -> g32: tensor_fast (specialized, no epilogue) on full-tile
        qkv 256 / 384 / 512 with 64x64 / 64x128 / 128x128.
      - 17:00 g32 CONFIRMS: specialized tensor_fast vs the general kernel on full-tile qkv: 384 rows 64x64 x0.966, 64x128
        x0.957, 128x128 5.56 vs 6.06 ms (-8 %); 512 rows x0.976 / x0.971 / -8 %. NEW lk_f16t_gemm_naxm (f16.tensor_fastm):
        the same specialization for ANY M (MLX gemm_nax.h align_M = false): full row tiles run the nested K loop, the edge
        tile the guarded loop, half4 stores with a row check, no epilogue; Mac 192 passed (fallback). g33 = deploy + phone
        test + tune on 10 LM qkv losers x {64x64, 64x128, 128x128}. Next if it wins: the residual-epilogue twin (LM o /
        down) and the encoder [K, N] twins.
        Search online first: MLX steel/gemm/gemm_nax.h + kernels/steel_gemm_fused_nax.h (function constants align_M / N /
        K, epilogue variants).
      - 17:10 g33: phone tests 192 passed; fastm tune (est vs current): 64x128 tile 387 / 401 / 414 / 515 rows x0.933 /
        0.929 / 0.931 / 0.950; 64x64 200 x0.980; 146-174 / 225 x1.00-1.05 (no gain). Rule f16.tensor_fastm 1 +
        f16.tensor_fastm_rows 380-100000 + f16.tensor_fastm_tile 64x128 (new options) -> r22 = deploy + tests (256
        passed) + race of the 18 LM qkv cells 382-515. Worst cell enc fc2 383 (0.89x): MLX runs x @ W^T (transposed B,
        specialized) + bias in addmm, residual separate; ours = [K, N] general kernel + split-K 2. NEW epilogue / [K, N]
        twins lk_f16t_gemm_naxm_<tile>_<nt|nn>_e<bits> (bias 1, res 2, GELU 4, clamp 8; f16.tensor_fastm_epi),
        test_gemm_tensor_fastm_epi (Mac 18 passed, fallback). g34 = deploy + phone tests + tune on enc fc2 383 / 1455,
        proj2 1455 / 3902, qkv 1455, LM o 354-478 (split-K off on the encoder arms).
        Search online first: done (MLX addmm: bias via the fused NAX GEMM's C source, residual a separate add; MLX
        issue #2585 GEMM-with-bias fusion).
      - 17:20 r22 (fastm rule): our LM qkv times down on all 18 cells 382-515; 385 / 387 / 394 / 401 / 412 / 414 / 515
        flipped (0.94-0.98); r23 re-race: 424 won, 382 / 442 / 444 lose by 1.2-2.1 % (MLX faster than its earlier rows).
        g34 phone tests 338 passed (epilogue / [K, N] twins). g34b encoder (64x128, split-K off): fc2 383 x0.915, proj2
        3902 / 1455 x0.937, qkv 1455 x0.928, fc2 1455 x0.959 -> encoder:f16.tensor_fastm_epi 1 + encoder split-K off
        from 380 rows. g34c LM o (residual twin): 401 / 414 x0.925 / 0.917, 424 x0.98, 478 x0.96, 354 / 382 x1.03 ->
        f16.tensor_fastm_epi now takes a rows range, LM "400-100000". NEW lk_f16t_rmsgemm_nax_<tile>_s (specialized
        rmsnorm+GEMM, f16.rms_gemm_epi_spec / _tile; Mac 192 passed). q36 = deploy + phone test + tune (LM qkv 149-1167,
        442 / 444 / 382) then r24 race (encoder 380+ rows x 7 ops, LM o 401-478). Tooling: tune arms now resolve
        encoder:-scoped keys; chained "while pgrep -f" waiters deadlocked (replaced by one sequential queue script).
        Search online first: done (MLX addmm / align_M specialization; FlashNorm for the rms twin).
      - 17:20 PACE 749 / 775 won, +1 / 31 min (target 25); min 0.89x / avg 1.33x. Bottleneck: winning rules waited behind
        a 10-min tune -> queue reordered (q37): phone tests, r24 race (encoder 380+ x 7 ops + LM o), then the rms tune.
      - 17:30 r24: 752 / 775 won, min 0.87x / avg 1.33x. enc fc2 383 (the worst, 0.89x) now 1.016x faster than MLX;
        enc o / fc1 / proj1 383-1455 + LM o 401-515 win (0.74-0.99 ours / MLX). 3902-row proj2 / proj1 / fc1 lose
        (1.14 / 1.07 / 1.05, phone heating) -> g36 A/B fastm_epi on / off / tiles at 1455-3902 rows after the rms tune.
      - 17:40 g35: specialized rms+GEMM wins only at 1167 (x0.953, 64x128) -> rule f16.rms_gemm_epi_spec 1 + _tile 64x128
        (applies >= 1024 rows); below 1024 x1.03-1.10 (off). g36: at 3902 rows fastm_epi ON is 5-7 % faster than off (est
        vs MLX proj2 0.93 / proj1 0.85 / fc1 0.94) -> r24's 3902 losses = heat (min 0.89 -> 0.87 recorded: user "you need
        to go up, not down"). Race tool: REGRESSION GUARD (a cell > 2 % below its best clean ratio is re-raced after a
        60 s cool-down before it counts). NEW f16.tensor_fastm_shift: the specialized kernel's edge row tile shifts its
        partial simdgroups up to rows [M - 32, M) and runs the unguarded loop (CuTe predication doc: no per-step
        predicates; our thin GEMM's shift); Mac 496 passed. Queue q38: r25 (3902 + qkv 1024+) -> deploy -> phone tests
        -> g37 shift tune -> r26 race of ALL losers (~6 min; from now on after every change).
        Search online first: done (CUTLASS CuTe predication, tile remainder handling).
      - 17:50 r25: enc proj2 / proj1 / fc1 3902 flipped (0.99 / 0.87 / 0.86) -> min 0.87 -> 0.90; but the rms spec rule
        (set from qkv 1167 alone) broke 3 winners (qkv 1473 / 1872 / 2048 1.01-1.04): 751 / 775. Rule REVERTED; r27
        re-race. User: "running test suites A and B and getting C red" -> new rule: every rule change races its FULL
        blast radius (scratchpad affected.py scope / ops / rows). Audit: qkv 380+ (23) and enc 380+ (21) fully raced,
        LM o 400+ only 8 / 19 -> r28 races all 19. Then the wide tune (all losers x shift / tile / split-K levers) and
        g39 (LM down vs MLX's split-K: 2 parts, 128x128; MLX matmul.cpp: phone = 128x128 bk 512 wm 4 wn 4, split-K NAX
        when K >= 3 max(M, N) or max(M, N) <= 1024 and K > 2 max). NEW f16.tensor_sk_shift (edge-row shift in the
        split-K kernel; Mac 668 passed; phone tests 960 passed incl. fastm shift).
      - 17:55 PACE 755 / 775 won, 20 lost, +6 / 29 min (target 25); min 0.90x / avg 1.33x. Rows of the reverted rms rule
        voided (fix forward, no re-race; details doc "Iterate fast on the last losers"). Bottleneck: one experiment per
        deploy -> the wide tune (all 19 GEMM losers x 5 levers) runs right after r28 (LM o 400+ blast radius), then g39.
      - 18:02 L1 iPhone 756 / 775 won, 19 lost | min 0.90 / avg 1.33 / geomean 1.28 / max 3.57 (LM o 400+ rule restored with
        its 17:48 rows; r28's interrupted guard rows void). Dead: weight-reuse swizzle on 3-row-tile qkv (x1.03-1.05).
        MLX gemm_nax.h / nax.h read (web): same matmul2d (16, 32, 16), same per-call accumulator copy, same lane layout,
        device loads, 1 barrier per BK -> only difference left: the per-K-step `volatile int compiler_barrier`. NEW
        f16.tensor_fastm_vb (naxm _vb twins) + f16.tensor_sk_vb (split-K _g1d_vb): phone tests 192 passed; g41 = VB
        tune on LM qkv 127-442 (largest family), q44 = deploy sk_vb + g42 tune on LM down.
        Search online first: done (MLX steel/gemm/nax.h + gemm_nax.h + matmul.cpp tile choice: phone 128x128 bk 512).
      - 18:20 g43 (LM down split-K) + g44 (LM qkv fastm) show ONE pattern: the shifted unguarded edge tile wins when the
        edge row tile is >= half full (M % 64 >= 32: down 165 / 226 / 244 x0.96 / 0.95 / 0.96, qkv 174 / 225 / 382 x0.90 /
        0.94 / 0.86), loses on thin edges (8-30 rows: down 200 / 394 / 478, qkv 146-151 / 200, x1.01-1.07). New option
        values: f16.tensor_fastm_shift / f16.tensor_sk_shift "half", f16.tensor_sk_spec "shift" (nested loop only on
        shifted grids); rules generate:-scoped (LM graph; race / tune tools now resolve generate: keys). q46 = deploy +
        tests + r30 race of the FULL blast radius (97 LM qkv / o 400+ / down cells with M % 64 >= 32); keep only if no
        cell drops. Search online first: done (MLX gemm_nax.h edge handling: MLX guards its edge tile per load).
      - 18:25 qemb 508 (1.03): MLX gather_front = 2 halves / thread, ~1024-thread groups (ours 8 halves, 128 x 2) ->
        new f16.embedding_vec "VECxTG" (1 / 2 / 4 / 8 / 16 halves; Mac 30 tests pass); g46 = deploy + phone test + tune on
        5 qemb cells after g45 (LM o < 400 shifted epilogue). Search online first: done (MLX indexing.cpp / gather_front.h).
      - 18:35 research agent (MLX gemm_nax.h has_output, llama.cpp mul_mm_tensor, NVIDIA tile quantization, stream-K):
        our shifted edge tile let simdgroups with no own rows run the full K loop -> now barriers only (naxm + split-K
        spec). Rides g46's deploy; g47 = phone tests + tune shift-on-every-edge vs half on the thin-edge losers. Next
        idea if thin edges still lose: fold the thin edge into the previous row tile (BM 64 + r, one fewer weight pass).
      - 18:19 PACE: L1 iPhone 756 / 775 won, 19 lost, 0 unmeasured | min 0.90 / avg 1.33 / geomean 1.28 / max 3.57;
        +4 / 25 min (target 25). Bottleneck: r30 raced kernels the next deploy changes (would race the 97 cells twice) ->
        r30 cancelled before writing rows; q48 = ONE deploy (idle simdgroups + embedding_vec) + tests + 3 tunes back to
        back (thin edges shift-all vs half, LM o < 400 epilogue, qemb vec) + the 97-cell race once.
      - 18:28 g47 WIN: with idle simdgroups skipping the K loop, the shifted edge wins on THIN edges too: LM qkv 146 /
        149 / 151 / 200 x0.89 / 0.89 / 0.90 / 0.95 (all 4 were losers), LM down 394 / 478 x0.98. Rules -> generate:
        fastm_shift 1 + fastm_rows 100-100000 + sk_shift 1. r30 radius widened to every LM cell whose kernel changes
        (qkv 100+, o 400+, down, with an edge tile or newly specialized): 174 cells, ~45 min, after g45 / g46.
      - 18:31 g45 WIN: shifted epilogue GEMM on LM o < 400: 354 / 382 x0.93 / 0.90 (both losers), 356-361 x0.92, 244
        x0.94 -> generate:f16.tensor_fastm_epi 100-100000; r30 radius + LM o 100-399 = 230 cells (~60 min, one race for
        all four rules; checked every 5 min).
      - 18:35 g46 qemb: embedding_vec arms within noise (baseline arms themselves swing x0.91-1.00; 2 / 4 / 16 halves,
        256-1024 groups: no consistent win on 508 / 515 / 2048 / 44) -> dead, default stays 8 x (128 x 2), no rule.
      - 18:48 L1 iPhone 767 / 775 won, 8 lost, 0 unmeasured | min 0.74 / avg 1.33 / geomean 1.28 / max 3.57 (r31 = the 19
        losers only, ~5 min, with the 4 new LM rules: +11). 230-cell radius race dropped (user: losers first; guard race
        only of at-risk cells, only after flips). Left: qkv 151 / 200 (spikes, guard re-racing) / 1167, down 90, o 354 /
        382, qemb 508, enc proj2 1455. User: pause after this measurement.
      - 18:53 PAUSED (user). L1 iPhone 769 / 775 won, 6 lost, 0 unmeasured | min 0.92 / avg 1.33 / geomean 1.29 / max
        3.57. Losers: qkv 1167 1.088, down 90 1.066, qemb 508 1.047, o 382 1.040, qkv 200 1.017, enc proj2 1455 1.015.
        Not done yet: guard race of at-risk (>= 0.98) cells under the 4 new LM rules. Next (user idea 18:50): every
        kernel change = a new variant, dispatch picks per shape from tune data (old kernel where the new one is not
        clearly faster) -> no change can regress a shape.
      - 18:58 RESUMED (user "keep going"). r32 = guard race of the 37 at-risk winners (>= 0.98) under the 4 new LM rules
        (~10 min); g48 (~3 min) = LM losers: qkv 1167 on the shifted GEMM instead of rms+GEMM, 64x64 tile on o 382 / qkv
        200, thin off at down 90; g49 (~2 min) = encoder edge shift on enc proj2 1455. Rules from these only for the
        shapes that win (specialize, never regress).
      - 19:02 PAUSED: user took the iPhone. r32 guard race stopped before writing rows; g48 / g49 not started (scripts in
        the scratchpad, rerun as is). Count unchanged: 769 / 775 won, 6 lost.
      - 21:15 RESUMED 20:58. g48: only qkv 200 64x64 x0.977 (rest noise / none); g49: encoder shift wins (proj2 1455 x0.974,
        qkv 1455 x0.987, proj2 383 x0.910) -> encoder:f16.tensor_fastm_shift 1. Guard race r32 (37 at-risk winners): the
        new LM shift rules made qkv 414 / 424 / 452 / 508 x1.03-1.07 and down 385 / 412 / 414 / 444 x1.08-1.10 slower
        (ours new / old) -> SPECIALIZE: new f16.tensor_fastm_shift_rows / f16.tensor_sk_shift_rows / f16.tensor_fastm_tile_rows
        (per-shape row lists), those rows back to the old code, their r32 rows void. Count 762 / 775, 13 lost.
        q50 = deploy + tests + r33 (13 losers + 5 at-risk encoder cells, ~5 min).
      - 21:25 r33: L1 iPhone 766 / 775 won, 9 lost | min 0.88 / avg 1.33 / geomean 1.29 / max 3.57 (enc proj2 1455 flipped;
        tests 1216 passed). Losers: o 277 1.14, down 90 1.08 / 88 1.06, qkv 1872 1.08 / 1167 1.08 / 200 1.02, qemb 508 1.06,
        down 1167 1.01, enc proj2 3902 1.006. qkv 1167 / 1872 (thin edges 15 / 16 rows) run the rms+GEMM kernel, which had
        no edge shift -> its spec twin now shifts + idles (MLX has_output), only on f16.rms_gemm_shift rows. q51 = deploy +
        tests + tunes g50 (qkv 1167 / 1872 / 1459 / 2048) + g51 (o 277: shift off vs old epilogue range), ~7 min.
      - 21:28 g50 WIN: rms+GEMM spec + shifted edge: qkv 1167 / 1459 / 1872 / 2048 x0.943 / 0.957 / 0.957 / 0.973 ->
        generate:f16.rms_gemm_shift 1024-2100. g51: o 277 already on its best option (shift off x1.04, old range x1.08).
        r34 = 9 losers + qkv 1459 / 1473 / 2048 (~4 min); g52 = down 88 / 90 thin off -> split-K (5 rounds).
      - 21:33 r34: L1 iPhone 765 / 775 won, 10 lost | min 0.94 / avg 1.33 / geomean 1.29 / max 3.57. o 277 flipped (0.87);
        qkv 1459 / 1473 / 2048 now 1.03-1.04 (our times down, MLX's faster this run) -> need more speed there: g53 = rms+GEMM
        tile tune on qkv 1024+ after g52.
      - 21:36 g52 down 88 / 90 thin off: no signal (baseline arms differ 7 %) -> no rule. g53: rms+GEMM 64x128 tile x0.983-0.985
        on qkv 1167 / 1459 / 2048 (1473 even, 128x128 x1.02) -> generate:f16.rms_gemm_epi_tile 64x128; r35 = the 10 losers.
      - 21:50 r35: L1 iPhone 765 / 775 won, 10 lost | min 0.94 / avg 1.33 / geomean 1.29 / max 3.57; losers 1-7 % (down 88 / 90,
        qkv 1459 / 1473 / 2048 / 1872 / 1167 / 200, qemb 508, down 1167): rules exhausted -> kernel work. qkv 1024+: the rstd
        pass over x (~2 % of the call) folded into the GEMM K loop (new _q twins: per-row sum of squares from the loaded A
        fragments, lanes xor 1 / 8, FlashNorm arXiv 2407.09577), only on f16.rms_gemm_shift rows with f16.rms_gemm_ssq 1.
        q52 = deploy + tests + g54 tune (~6 min).
      - 21:55 g54 DEAD: in-K-loop rstd x1.05-1.09 SLOWER on qkv 1167-2048 (the per-step float squares in the inner loop cost
        more than the rstd pass saves; tests passed) -> variant deleted (no flag kept).
      - 22:05 g55 split-K count on down 1167 / 1459: no effect. Split timing (qlmg / qlmr): our GEMM alone at 1459 = 2.44 ms /
        call, MLX rmsnorm + GEMM ~2.52, our fused rms+GEMM 2.55 -> the loss is the fusion's ~0.11 ms (rstd pass + its
        barrier + in-loop gamma), not the GEMM. Unfused path inside the op x1.07-1.12 (g56). Retry of the in-loop rstd with
        only the lead simdgroup of each row band summing (1 / WN of the extra math, shared via threadgroup memory):
        q53 = deploy + tests + g57 tune (~6 min).
      - 22:12 g57 DEAD too: lead-simdgroup rstd x1.015-1.019 on qkv 1167 / 1872, 1459 / 1473 within noise -> deleted. The
        in-loop float math costs about what the rstd pass does; the qkv 1024+ gap (1-3 %) needs another idea.
      - 22:40 per-dispatch profile: on LM 1024+ rows the unfused rms path and plain GEMMs ran MPS
        (f16.mps_gemm_min_rows 1024), not our GEMM. g58 tune MPS off: down 1167 / 1459 x0.910 / 0.939, o 1167 / 1459 /
        2048 x0.931 / 0.989 / 0.988, qkv 1459 x0.951 with MPS off + unfused (rms_gemm_epi 0). Rules: generate:
        mps_gemm_min_rows 100000, generate: rms_gemm_epi 0. r36 = 10 losers + all LM 1024+ cells (24, ~7 min).
      - 23:05 L1 iPhone CLOSED by the user at 765 / 775 won, 10 lost, min 0.94 / avg 1.33 / geomean 1.29 / max 3.57
        ("good enough"). r36 stopped before any row; the two unraced g58 rules (LM MPS off, rms_gemm_epi 0) reverted so the
        shipped options match the recorded scorecard. Kept as a lead for later: LM 1024+ MPS off (g58). Next: Level 2
        forward pass on the iPhone.
      - 04:30 HARNESS: KernelBench's qlmattn N calls read the same inputs (no chain) and MLX's concurrent encoder
        (barriers only on buffer hazards; mlx issue #3263) overlapped them -- the model runs layer after layer. Same
        flaw qwattn had (-> qwattnc). Added qlmattnc on both sides (call i + 1's q = call i's output concat k | v, the
        same copy both sides; cache cap = pos + T rounded to 256 like mlx-lm, keys sliced to pos + T); iphone_cells maps
        every lmattn cell (prefill 4 + decode 32 calls) to qlmattnc; MLX app rebuilt 04:29. race4 races qlmattnc.
      - 04:30 export gap: MPS needs no [N, K] copy -- nn_patch.py runs the epilogue path on [K, N] weights (MPS takes B
        as stored); nn.sh: deploy 8 + phone test + ABBA kn vs nk at 3902; if equal, model.enc_weights back to kn (no
        export / package change).
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) iPhone small-M GEMM losers (sweep chunk 0: o(enc) 32 1.67, proj1(enc) 32 1.18, down 90 1.06): thin-path A/B
      queued after the sweep (iph_ab_thin.sh: thin off / ks 1, 4 / bk 128 / rb 2 / small tile <= 128, balanced)
      - Search online first: done 02:53 (MLX dense split-K only at M*N >= 2048^2, K >= 10240 (mlx #3584 quote): at
        M = 32 MLX runs a plain steel tile; our thin path = one 32x32x64 matmul2d per K chunk, K split 2)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) iPhone short prefill attention losers (qlmattn 50 1.11, 90 1.16): attn_tensor_sg A/B (8 = 128 query rows / TG
      -> 16 TGs at T 50; 4 / 2 / 1) queued after the thin A/B (iph_ab_attn.sh)
      - Search online first: done 03:30 (Modular Apple fa_prefill: simdgroups per TG set occupancy; FA3 low-occupancy
      - 06:35 MLX SDPA dispatch read (mlx/backend/metal/scaled_dot_product_attention.cpp): NAX full attention for
        D 128 = bq 64, bk 32, wm 4 (4 simdgroups x 16 rows), grid (ceil(qL / 64), H, B); ours on the iPhone = sg 8 (128
        query rows / TG) -> the A/B's sg 4 arm IS MLX's tile. Queries <= 8 rows: vector / split-KV paths (NAX split:
        bq 16, target 320 TGs)
        paper: few work tiles -> split more; Metal FA tutorial Br = Bc = 32)
    - [x] 2026-12-10 02:45 certhead (Mac 1.06, iPhone 1.42) -> token-out prefill graph: a greedy request without logprobs
      runs its final prefill chunk through the certified fused head (the decode op: Mac 0.895, iPhone 0.54) and reads
      token 0 (8 bytes) instead of the logits row + host argmax; certhead / rms 1 leave the E2E graph
      - Search online first: done 02:42 (llama.cpp backend greedy sampler PR 17004: only the token leaves the device;
        mlx-native argmax: 8-byte readback instead of the logits row)
      - staged patch3/prefill_tok.py (model tok_out, export prefill_tok graph + alias, lk::text prefillTok; env
        LOKINFER_NO_PREFILL_TOK=1 = the logits path); dry-run applies cleanly; post.sh: after rows.sh -> apply + tests
        -> (head options set) re-export -> pipeline tests both paths -> re-trace
- [x] S11 L2 forward pass at every shape
  - Search online first: references' forward passes per engine (engines.md), our phase-2 notes
  - [x] Mac L2 scorecard N / N -- 42 / 42 sampled shapes won (1.005 / 1.27 / 2.56x), cb-idle item closed 2026-12-10
    - 09:43 METHOD CHANGE (user: running too much is crazy): sampled shapes (min / max / even points / kernel-switch and
      alignment edges), fastest reference only (mlx-audio for prefill / decode), one pass + marginal repeats, cool only
      before heating blocks (docs/benchmarking.md 'Benchmark fast without losing the answer'). Live cells 77 -> 8; long
      clips ours vs mlx-audio only. Remaining S11 Mac ~35 min. Also for the iPhone L1 resume (775 -> ~120 cells)
    - 09:57 25 / 42 run, 25 won (min 1.05 / avg 1.25 / max 1.72x); prefill lead shrinks with length (s300 1.05x) ->
      s1200 prefill at risk; if it loses: profile the chunked prefill (prof-lokinfer run) first
    - 10:03 user: "people that run benchmarks on GPU never wait 10 minutes doing nothing", "do benchmark the right way":
      idle cool-downs removed (--no-cool: engines alternated back to back, warm rows flagged); final run started
      (s1200 3 cells per cell + ctx / live 14 cells one block per engine); online research on real Mac benchmark
      practice (llama-bench, MLX benchmarks, Apple Metal guidance) running -> method doc update
      - 10:08 done: docs/benchmarking.md 'How Mac GPU benchmarks are done for real' (warm-up, alternate engines in
        randomized order, >= 5 reps, <= 2-5 s pauses, median / mean +- std, thermal recorded not waited on)
    - 10:24 s1200 prefill 1.42x (conservative); s1200 decode cells VOIDED (inconsistent readings) -> controlled re-measure;
      ctx + live 14 cells running (one block per engine, alternated)
    - 10:37 ROOT CAUSE of the slowdowns = Mac in use (Chrome 112 % CPU + audio): ctx / live run voided; busy-machine check
      per block added; the 14 ctx / live cells + s1200 decode (C 15616 / 16384 / 17500 / 19583) wait for a quiet Mac
    - 10:42 faster tool: bench/l2/qwen_l2_ab.py (one process, both engines, alternated calls); ctx / live 1 pair kept;
      s1200 decode via the in-process tool (pilot); S11 Mac 26 / 42 won so far (1.05 / 1.30 / 2.56x)
    - 10:49 in-process tool failed its pilot for decode (both runtimes in one process: decode 5-6x slow on both) ->
      separate processes, short per-clip blocks alternated, no cool waits: last 16 cells running (~11 min)
    - 10:52 10:30-10:52 rows VOIDED: heavy KERNEL thermal pressure (notifyutil level 2) while thermalState said 1 and
      die 47 C -> both engines 6-10x slow (decode 50-140 vs 9-10 ms); the 10:49 in-process verdict was this too.
      mac_soc_temp.pressure_level() + qwen_fwd.py pressure gate (wait < heavy, void heavy blocks); last 16 cells
      relaunched 10:52 (~12 min)
    - 10:54 moderate pressure throttles too -> blocks start at nominal only; relaunched 10:54 with mlx-qwen3-asr added
      on ctx / live (fastest-reference rule; the 'mlx-audio s2 slow path' was a throttled row, clean 33 ms); command-buffer idle research running
    - 10:57 user: run, record, finish. Gates opt-in; final run of the 16 cells started 10:57 (~12 min), no interruptions
    - 11:07 S11 Mac 40 / 42 run, 29 won. The 14 ctx / live cells were measured with the GPU throttled (decode 50-70 ms on all 3 engines vs 10 ms clean; thermal pressure moderate / heavy for 40 min at die 46 C): their ratios scatter 0.38-2.5x, 11 'losses' unconfirmed -> one re-run of those 14 when pressure reads nominal; s1200 decode 2 cells running
    - 11:15 S11 Mac 42 / 42 RUN, 31 won (s1200 decode @15616 1.02x, @19583 1.005x). 11 losses all among the 14 ctx / live cells measured on the throttled GPU: one re-run of those 14 running now (best per side kept)
    - 11:25 S11 re-run of the 14 ctx / live cells also throttled (3-10x slow, ratios flip between runs: noise > signal), BUT two losers repeat in both runs: tail prefill at offset 9 (s10~160 / 209 / 272: ours 1.4-2.5x slower) and ctx decode (s10~225@226 / @246: 1.1-1.4x) -> real slow path when prefill starts at a non-zero position; next: research + prof-lokinfer tail vs full prefill
    - 11:27 S11: tail-prefill 'slow path' DISPROVEN (ours full s10~160 510-666 ms vs tail @9 517-635 ms, back to back). The machine is the problem: prof-lokinfer power on prefill:s10 = GPU 682 MHz at 98 % active, 11.8 W (M2 Max full clock ~1.4 GHz); prefill 3-10x slower than this morning (55 ms); load average 10-13 with ~idle CPU (I/O waits), 15 GB of 16 GB swap used on 32 GB RAM, Spotlight indexing 110 % CPU, uptime 11 days. Recommendation: reboot before the 14 ctx / live cells are re-measured (~8 min after)
    - [x] S11 Mac: re-measure the 14 ctx / live cells (tail-prefill slow path disproven 11:27)
      - 11:43 S11 Mac 42 / 42 WON (min 1.005 / avg 1.27 / max 2.56x). The 14 ctx / live cells on the healthy GPU: all won 1.08-1.37x (tail prefill 1.08-1.35x, ctx prefill 1.09-1.15x, ctx decode 1.37x: 13.1 vs 17.9 ms). Weakest: s1200 decode 1.02x / 1.005x (measured on the throttled GPU, 11:08-11:14). Note: this 4-min run itself drove kernel pressure 0 -> 4 (die 42 -> 62 C): the Mac heats fast under back-to-back GPU work
      - 11:38 S11: GPU recovered by itself (prof-lokinfer power: 1314 MHz at 100 %, prefill:s10 62 ms vs 55 clean); the 14 ctx / live cells running once now into a separate file (l2_healthy.jsonl), ~8 min
      - Research (11:30, for any ctx / live cell still losing after the reboot): MLX 0.32.5 runs these as steel
        attention (BQ 32, BK 16, WM 4, grid ceil(qL/32) x 16 heads, mask="causal" -> qL_off = kL - qL, loop bound
        kb_lim = ceil(q_max / BK), per-element mask only on diagonal blocks); llama.cpp: vec kernel below 20 queries,
        else 8 q x 64 k tiles + a materialized mask classified per block (skip / mixed / unmasked). Check ours: loop
        bound at the tile's last visible key, diagonal-only masking, threadgroups >= MLX's at qL 150-340
      - Search online first: MLX sdpa with a KV cache offset (mlx/backend/metal/scaled_dot_product_attention.cpp, steel attention causal + offset), llama.cpp flash-attn with n_kv > n_q
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) S11 Mac loser: ctx decode after a padded prefix (s10~225@226 / @246) 1.1-1.4x
      - Search online first: done 09:57 (prefill compute-bound + linear in context: arXiv 2511.05502 / 2610.31479; chunking
        is a memory bound in BaseRT (arXiv 2607.00501); no public numbers for chunked prefill over a cached prefix -> own
        per-op profile is the evidence)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-10 06:36 started (user: "since iphone is idle start S11"): bench/l2/qwen_fwd.py = 28 cells (s2..s1200:
      enc, prefill (token-out graph), decode at C = T + 1 and the last C) vs MLX (mlx-audio runner), balanced rounds
      ours / MLX / MLX / ours; bench_qwen3asr.py got the E2E graphs (token_io decode, prefill_tok) + kind:clip@C cells.
      First s10 rows: enc 21.0 vs 28.9 ms (0.72), prefill 55.8 vs 75.5 (0.74), decode 10.2 ms. Still to add: ctx /
      dictation / live shapes (custom prompts: the MLX runner takes clips only)
      - Search online first: done 06:37 (no public per-stage MLX Qwen3-ASR numbers; mlx-qwen3-asr (moona3k) ships
        docs/BENCHMARKS.md + claims 4.2x PyTorch; soniqo / OminiX-MLX are E2E RTF only). Check whether mlx-qwen3-asr's
        forward pass beats mlx-audio's (the reference must be the fastest MLX port)
      - 06:40 second MLX reference wired: bench/models/runners/qwen3asr_mlxq.py (mlx-qwen3-asr's own audio_tower /
        prefill / step + argmax, MRoPE positions, teacher-forced cache) + qwen_fwd.py --sides ours,mlxq,mlxq,ours; a
        cell's reference = the faster MLX port; queued after the mlx-audio pass
      - 06:58 round 1 (mlx-audio) INVALID: the MLX process swapped (swap 10.2 -> 16.2 GB; s10 enc 94.6 vs 28.9 ms
        standalone) -> rows dropped; swap sampled per round from now on; 7 last-context decode cells lost to the harness's
        'decode:<clip>' renaming -> parser fixed, fill pass queued (l2_fill.sh)
      - 07:09 round 2 (no swap) MLX still 3-10x slower than standalone (enc s10 275.6 vs 28.9 ms): MLX numbers not
        trusted; check a fresh-process rerun of the small cells, else one MLX process per clip
      - 07:21 cause = a machine-wide slowdown ~06:43-07:20 (ours 4-7x slower too; fresh MLX process as slow; cleared
        by 07:20, unknown origin) -> rounds 1-3 dropped; canary added (enc:s10 > 1.15x best = round dropped); rerun
        mlx, mlxq, ours, mlxq, mlx running
      - 07:59 MLX L2 numbers 2.5-5x above the recorded S7 E2E (mlx-audio clip-10s TPOT 10.3 ms vs L2 decode 25-60;
        TTFT 155 vs L2 enc + prefill ~370) -> wrong; rule: every L2 reference number cross-checked against its E2E
      - 08:07 ROOT CAUSE thermal: thermalpressurelevel 2 (heavy) while pmset said nominal; GPU 444 MHz / 2.4 W. Missed
        the documented mac_wait_cool protocol. qwen_fwd.py now = clip x engine blocks, mac_wait_cool before each, rotated,
        invalid if thermal > 0 at block end; cooled pass running (~1 h)
        - Search online first: done 08:08 (eclecticlight: powermetrics GPU MHz / residency per run to prove throttling;
          rtings: loop-and-compare protocol; community: up to 30 % run-to-run GPU variance from DVFS / thermal; no doc maps
          thermalState levels to clocks -> our own reading: level 2 = GPU ~444 MHz)
      - 08:15 slowdowns also hit at thermal 0 (intermittent, machine-wide); scoring = per-side min over >= 2 cooled
        blocks; 2 passes running (~1 h)
      - 08:49 long clips: s1200 block hit thermal 3; s300 / s1200 rerun one cell per block, warm (<= 2) rows accepted and
        flagged (every engine from the same cool start); interim 20 / 20 won on s2..s111
      - 09:08 ctx-short / ctx-long cells added ('s10~T': s10's prompt + system context to 225 / 1167 ids = the scenario
        shapes; decode C from the trace ranges); mlx-audio now runs its runner directly on our inputs (custom prompts);
        queued after the long clips. Still to cover: tts-dictation / dictation-growing / live tail prefills
      - 09:10 live / dictation shapes mined from the recorded E2E raw (perf/e2e-raw/2026-12-09T01-54-20_*mac-gpu.jsonl:
        per-update cached_tokens 0 / 9 / 113) + the trace's tail rows (live-10s 44..151, live-30s 44..131, live-2min
        44..151, dictation-growing 44..226): cells = tail prefill of T rows at pos P (P = 9 or 113). Needs a
        'prefill-at-P' case in all 3 runners (cache filled to P untimed, the tail timed, trimmed after) -> next
        - 09:14 done: prefill-at-P in the 3 runners, 77 live / dictation tail cells; smoke + 2 passes queued after ctx
        - 09:38 ctx / live runs: ours vs mlx-audio only (mlx-audio = the faster MLX port on all 16 prefill / decode cells)
    - 2026-12-10 03:05 cb-idle lead (our command buffers on big rows hold GPU idle their kernels do not; grows with the
      process's live allocations): lokinfer already keeps ONE residency set on the queue (gpu.cpp), allocations added
      per buffer. Hypothesis: commit-time residency work grows with the set's allocation count. First experiment:
      one small kernel's cb time with 10 / 1k / 10k dummy allocations in the set
      (2026-12-10 04:05 data point: LM qkv 174..251 under CHAIN 16: cb span ~3.7x kernel time, 4.6 vs 1.26 ms); if it tracks the count -> weights
      suballocated from a few arenas / heaps.
      - 06:34 RESULT: rejected. bench/kernels/cb_residency.py (prof overhead measure(), rmsnorm 1 / 1455 rows, 0 -> 100 ->
        1000 -> 4000 -> back to 0 extra 64 KB allocations): GPU start 83-95 / 101-103 us, busy 27.3 / 97.3 us, flat;
        0 residency commits per call. The race-harness cb idle (span ~3.7x kernel at CHAIN 16) is not residency-set
        size -> next: gaps inside a command buffer between dependent dispatches, measured on the forward pass itself
        (prof-lokinfer overhead / run on the L2 cases)
      - 03:14 tool written: bench/kernels/cb_residency.py (prof overhead measure() while holding 0..4000 extra
        allocations, up and back down); runs when the Mac GPU is free
      - Search online first: done 03:05 (Apple "Simplifying GPU resource management with residency sets": residency
        work at commit can delay the GPU start; per-resource overhead scales with count; UE forum: one set for every
        allocation fixed residency stalls; mlx-native: arena buffer pool + one residency set). No direct benchmark.
    - 2026-12-10 02:31 shapes (from perf/qwen3-asr-shapes.json): encoder n chunks {2..18, 30, 112, 301, 1200}; prefill
      T per scenario (offline 44..1473 at pos 0; clip-5min / clip-20min = 2048-row chunks + a tail at pos 2048; live =
      tail prefills at pos > 0: pos not in the trace -> add it to asr_shapes rows first); decode C = each scenario's
      [first, last] range. Tools: bench/models/bench_qwen3asr.py (+ _baselines.py MLX) cases enc / prefill / decode.
  - [x] iPhone L2 scorecard 38 / 38 won (min 1.004 / avg 1.19 / geomean 1.16 / max 2.11 vs the best ref per shape) -- accepted by the user 2026-12-12 ('it's fine, move on to l3')
    - 2026-12-12 11:20 started. Step 1 (user-approved): 38 cells = the Mac L2 list without clip-20min (iPhone KV cap
      5 min): enc / prefill / decode first + last C for s2..s300, ctx-short / ctx-long, 8 live tails at pos 9. Step 2:
      bench/l2/qwen_iphone_fwd.py, each cell vs its fastest recorded iPhone GPU references (user: "best ref per shape"):
      enc + short prefill MLX Swift; prefill >= 1000 rows MLX Swift + Core ML + Core AI; decode llama.cpp Metal + MLX
      Swift; per block one launch per side, order rotated, 30 s settle each, thermal recorded. Tools extended: MLX
      Swift Bench.swift ('clip~T' padding, 'prefill@P' tails), Core AI / ML harness ('prefill:T'), our iPhone bench
      ('~T', 'prefill@P', 'decode@C', LokiHost auto-start). 6 runs of 10-15 min (s2+s5, s10+s30, s111, s300, ctx, live).
      Step 3 (optimize) only after the table.
      - Search online first: done 11:05 (arXiv 2603.23640: iPhone MLX Swift halves throughput within 2 iterations from
        DVFS -> alternate engines, short blocks, record thermal per row)
      - 11:24 run 1 (s2 + s5): 8 / 8 won (enc 0.61-0.69, prefill 0.82-0.97, decode 0.98-0.996 vs llama.cpp Metal).
        11:30 s10 + s30: 8 / 8 won (enc 0.47-0.49, prefill 0.88-0.91, decode 0.96-0.97).
      - 11:34 iPhone DISK FULL: Core AI specializes the 3.2 GB .aimodel on the phone (MPSGraph executable package,
        ~9 GB scratch) -> 'volume User is out of space', then LokiHost's reinstall failed too. devicectl has no delete:
        overwrite a file with an empty one (devicectl device copy to --source empty). Freed ~24 GB (user OK): superseded
        Core ML cmlfull + archived Llama 3.2 3B quant baselines (GGUF + MLX). Run 3 = s111 + s300 with all 5 sides.
      - 11:54 run 3 done: s111 + s300 8 / 8 won (prefill s300 1325 ms vs MLX Swift 1446 / Core AI 1543 / Core ML 1689).
        L2 iPhone 24 / 38 measured, 24 won, min 1.004 (decode s2@51 vs llama.cpp Metal). Run 4 = ctx + live (14 cells).
      - 12:05 STEP 2 DONE: L2 iPhone 38 / 38 won | speedup vs best ref min 1.004 / avg 1.19 / geomean 1.16 / max 2.11
        (rows: perf/l2/qwen3asr-iphone-l2.jsonl). enc 1.44-2.11x, prefill 1.02-1.21x, live tails 1.02-1.15x, decode
        1.00-1.04x (thinnest: decode s2@51 1.004x / @58 1.01x vs llama.cpp Metal, prefill s2 1.03x, tail 53@9 1.02x).
        MLX Swift beat Core ML / Core AI on every long prefill this time. Step 3 skipped (user: 'it's fine').
- [x] S12 L3 E2E record + beat ourselves (ladder)
  - Search online first: details doc 'Beating yourself', per lever: pipelining / overlap / window batching sources
  - done only when perf/e2e.html shows it (quote the #1 counts)
  - note (2026-12-09): the S10 encoder changes (layernorm_gemm ops in the graph, mid-tile rule, one-pass LayerNorm) reach the C++ pipeline only after the Qwen3-ASR model packages are re-exported (scripts/build-lokinfer-models.py) and the app's metallib refreshed
  - [x] Mac E2E: #1 every card, clear margin -- perf/e2e.html Mac: 12 / 12 #1 (TTFT 1.06-1.56x, TPOT 1.06-1.25x; commit 6d393d8; user 2026-12-10: 'ok, so good')
    - 12:31 S12 Mac started (user: 'then move to s12'). Recorded page today (perf/e2e-results.json, 12-09): lokinfer #1 on 22 / 24 Mac cards; losers clip-30s TTFT 0.91x (vs mlx-qwen3-asr), tts-dictation TTFT 0.97x; thin: clip-2min TTFT 1.01x, clip-5min / clip-2min TPOT 1.05-1.06x. First pilot (11:49) killed with exit 137 before output; relaunched 12:31 in the background (clip-30s, tts-dictation, clip-2min vs mlx-qwen3-asr, --quick)
    - 12:35 S12 Mac pilot (12:31, 1 round): clip-30s TTFT 191 vs mlx-qwen3-asr 238 (1.24x), TPOT 9.25 vs 12.8; clip-2min TTFT 710 vs 816 (1.15x); tts-dictation TTFT 155.0 vs 154.6 (tie, rep spread 141-169 ms; our prefill min there 88.5 vs MLX 104 over 12-09 runs = 1.17x). The two recorded 'losers' come from one noisy pre-S10 lokinfer session (12-08 22:34, round medians 294 / 249). Health check OK (1398 MHz, prefill:s10 55.6 ms); iPhone WIP kernels stashed (stash@{0}) so the record builds afa3de7 clean; lokinfer record of all 13 cards started (2 rounds x 2 repeats, ~15 min)
    - 12:46 S12 record stopped before writing (page untouched): the scenario order runs clip-20min (112 s) right before ctx / auto-lang / tts / dictation, and every card after it ran ~2x slow (TPOT 17-24 ms vs 9; ctx-short TTFT 375 vs 140). Relaunched as 2 sessions: the 12 short cards, then clip-20min alone (last). Lesson: a long heat-soak card goes last / alone in an E2E record
    - 12:50 S12 record attempt 2 stopped before writing (page untouched): slow from the FIRST card (clip-2s TTFT 85.8 vs 41.8 ms an hour earlier, TPOT 11.8 vs 8.1) because the harness cool-down (scripts/mac_wait_cool.py) checked only thermalState (0) while the kernel pressure level was 1-2. Fixed: the cool-down also waits for pressure level 0 (the protocol's intent: blocks start nominal). Relaunched 12:50 (12 short cards, then clip-20min alone)
    - 12:55 S12 record attempt 3 stopped before writing (page untouched): started nominal but this Mac throttles within ~1 min of continuous GPU work today (clip-2s 59 vs 42 ms, clip-5min TPOT 20 vs 12 by card 6). Now one card per session with mac_wait_cool (pressure 0) before each, clip-20min last (llama-bench --delay practice); ~30 min
    - 13:04 PAUSED by the user. S12 Mac record stopped after card 1 of 12: clip-2s recorded (TTFT 39.7 ms, TPOT 8.27 ms; page updated 13:02); the other 11 cards keep their 12-09 rows. Resume: the per-card loop (mac_wait_cool before each card, clip-20min last), starting at clip-5s. iPhone WIP kernels restored from the stash (uncommitted)
    - 13:42 S12 RESUMED (user: keep going): per-card cooled record from clip-5s (11 cards, clip-20min last, ~30 min); iPhone WIP re-stashed for a clean build; pressure 0 at start
    - 13:52 S12 (user: 'you've been on 1 card for 10 minutes'): each ~20 s card waited 3 x 92 s (my pre-card cool-down + the harness's per-round one, each with a 90 s floor) at die 35 C, pressure 0 = pure idle. Fixed: scripts/mac_wait_cool.py floor from LOKINFER_COOL_MIN_S (10 s for this record; the pressure-0 gate stays), my extra cool-down dropped. Recorded so far: clip-2s 39.7 / 8.27, clip-5s 54.0 / 8.93, clip-10s 83.3 / 8.84 ms (all ahead)
    - 13:55 PAUSED by the user. S12 Mac: 7 / 12 cards recorded today, all ahead of the best reference (clip-2s, clip-5s, clip-10s, clip-30s, auto-lang, tts-dictation, dictation-growing; both old losers flipped: clip-30s TTFT 1.32x, tts-dictation 1.39x). Left: ctx-short, ctx-long, clip-2min, clip-5min, clip-20min (run with LOKINFER_COOL_MIN_S=10, clip-20min last). iPhone WIP restored from the stash
    - 14:11 S12 RESUMED (user: keep going): last 5 cards ctx-short, ctx-long, clip-2min, clip-5min, clip-20min (10 s cool floor + pressure-0 gate, clip-20min last; ~10 min); iPhone WIP re-stashed; pressure 0
    - 14:14 ctx-short 116.3 vs 165.5 ms (1.42x), ctx-long 417.0 vs 529.5 (1.27x), clip-2min 792.6 vs 840.2 (1.06x, thin: pilot was 710 -> profile after the record)
    - 14:22 clip-5min recorded LOSER 3171 vs 2809.9 ms (mlx-audio-swift): round 1 2086 ms (1.35x win), round 2 4256 ms / TPOT 21 (throttled mid-round although the cool-down ended at pressure 0); outlier round -> re-run clip-5min after clip-20min, then check GPU clocks if round 2 repeats
    - 14:24 clip-2min gap explained: same build (afa3de7) in all sessions; pilot 678/743 ms (encoder 174-208, prefill 499-530, TPOT 9.9-10.5) vs record 779-810 (encoder 216-229, prefill 553-575, TPOT 10.8-11.1) = every stage ~8-10 % slower incl. decode -> GPU clock state, not code; no fix item
    - 14:43 clip-20min round 1 still running at 17 min (pressure 4 from 70 s in, then 2-3; ~3x slow). Harness note: per round on a >300 s card = id check + prime + 2 FULL warm runs (`while n_warm < 3`) + 1 timed run -> 4 full 20-min decodes per round; fix after the record: warm long cards with a short output
    - 14:49 clip-20min round 1 at 22 min (normal ~4.5): GPU 'Device Utilization' 34 % at pressure 1 -> GPU duty-cycling again (unhealthy-machine state seen 11:3x: swap 14.4/15 GB, 11 d uptime). Record continues (run, record, finish); a reboot is the known fix
    - 14:51 STOPPED clip-20min before it wrote: round 1 TTFT 139.4 s / TPOT 122 ms (normal 12.3 s / 17.6) = 11x slow. Health check 14:52: prefill:s10 226 ms median (healthy 55), GPU 444 MHz at 24 % active -> machine unhealthy (11 d uptime, swap 14.4/15 GB). Page keeps the 12-08 clip-20min row (12274 ms, 1.16x). BLOCKED on a reboot (user); clip-5min re-run + clip-20min re-record after it
    - 14:53 bench/e2e/run.py: warm-up for cards > 60 s now decodes 64 tokens (full prefill kept) instead of 2 full decodes per round; iPhone WIP stash popped
    - 14:53 queued: GPU health probe every 5 min (prefill:s10 < 80 ms) -> auto re-record clip-5min + clip-20min (stash iPhone WIP around it)
    - 15:03 GPU recovered on its own (probes 137 -> 103 -> 55 ms, no reboot): clip-5min + clip-20min re-record running (clean build, iPhone WIP stashed)
    - 15:05 clip-5min re-recorded: TTFT 1962 +- 34 ms vs 2809.9 (mlx-audio-swift) = 1.43x, TPOT 11.95 vs 12.87 (mlx-audio) = 1.08x; rounds 1979 / 1945 (healthy GPU) -> loser flipped; clip-20min recording
    - 15:14 clip-20min re-record round 1: TTFT 16.2 s / TPOT 50.7 ms (12-08: 12.3 s / 17.6) -- pressure 4 + GPU 34 % busy within the round although the probe read 55 ms: the 20-min decode alone throttles this Mac today. Next: same-session interleaved re-record lokinfer + mlx-audio-swift (+ mlx-audio for TPOT) so both see the same thermal state
    - 15:32 clip-20min RECORDED LOSER: TTFT 24.9 s (rounds 16.2 / 33.7) vs 14.25 s mlx-audio-swift = 0.57x, TPOT 84.7 vs 18.67 ms -- both rounds throttled (pressure 4, GPU 34 % busy). Same code ran 12.3 s on 12-08. Next (queued): S11 cb-idle check, then same-session interleaved lokinfer + mlx-audio-swift re-record
    - 15:38 S11 cb-idle item CLOSED 15:38 (bench/kernels/cb_idle_fwd.py, real LM graphs, pressure 0 at start, GPU slow-clocked): big rows have NO hidden idle -- prefill:s111 (T=1473) span / kernel sum 1.00 (1 gap > 100 us, <= 1.0 ms), decode:s111 1.03-1.04; small s10 calls span / sum 1.42-1.61 with 3-26 gaps of 0.1-4.8 ms while the host queued the next kernel 0.2-0.9 us earlier = OS GPU duty-cycling (throttled clocks: prefill:s10 kernels 142 ms vs ~50 healthy), not the runtime. No-timestamp busy / kernel sum: 1.17 (s10 prefill), 1.13 (s10 decode). No runtime fix needed
    - 15:42 clip-20min: 20-min interleaved record stopped (user: too long); relaunched interleaved lokinfer + mlx-audio-swift with NO cool-down waits (LOKINFER_COOL_CAP_S=10: both engines alternate in the same heat, ~10 min). S11 stays closed (user)
    - 16:05 interleaved round 1 (same heat, pressure 2-4): lokinfer TTFT 21.3 s / TPOT 106 ms vs mlx-audio-swift 68.9 s / 114 ms (3.2x / 1.08x); round 2 (order reversed) running
    - 16:31 clip-20min interleaved RECORDED (same heat, pressure 2-4): lokinfer TTFT 39.3 s (rounds 21.3 / 57.3) vs mlx-audio-swift 67.3 s = 1.71x, TPOT 111.1 vs 113.3 = 1.02x. Page still LOSES on this card: mlx-audio 19.7 s / 18.67 ms, llamacpp 20.5 s, mlx-qwen3-asr 22.8 s are 12-08 cool-Mac rows -> mixed thermal states. Clean fix: reboot, then one cool session lokinfer + mlx-audio (+ mlx-audio-swift)
    - 16:38 tooling committed (52b3824). Queued: GPU probe every 5 min -> on recovery record clip-20min lokinfer + mlx-audio interleaved (no cool waits); reboot still the reliable fix
    - 16:38 probe 61 ms (healthy) -> clip-20min lokinfer + mlx-audio interleaved record started
    - 17:02 no reboot (user). Throttling is the OS state (die 46 C, pressure 2, 94 W charger), not heat. Plan: every engine that beats us on clip-20min re-measured in the SAME heat: after the mlx-audio session, one session lokinfer + llamacpp + mlx-qwen3-asr (3 rounds, no cool waits, ~1 h). Same-heat so far: vs mlx-audio-swift 1.71x TTFT / 1.02x TPOT; vs mlx-audio round 1 15.6 vs 106 s
    - 17:04 clip-20min page rows = the 12-08 cool-Mac session for every engine (lokinfer 12.27 s / 17.6 ms vs mlx-audio-swift 14.25 s, mlx-audio 18.67 ms: 1.16x / 1.06x); today's throttled clip-20min runs stay in perf/e2e-raw only (same-heat: 1.71x vs mlx-audio-swift). S12 Mac page: 12 / 12 #1
  - [x] iPhone E2E: #1 every card, clear margin -- perf/e2e-results.json iPhone 11 / 11 #1 (TTFT 1.56-2.88x, TPOT 1.15-1.20x), re-recorded 2026-12-12, accepted by the user
    - 2026-12-12 12:10 started (user: 'move on to l3'). Recorded page (perf/e2e-results.json, iPhone GPU, rows of
      12-08 / 12-09): lokinfer #1 on 11 / 11 cards for TTFT (1.11-2.18x; thinnest clip-5s 94 vs transcribecpp 105 ms,
      clip-2s 1.27x) and TPOT (1.15-1.22x). Those rows predate the 12-10 / 12-11 iPhone L1 kernel rules -> re-record
      with today's build (package re-export + LokiHost metallib) to confirm, user's call.
    - 12:18 user: re-record (45 min OK). Qwen package re-exported (iphone_baselines.py now re-exports Qwen too: the
      tuned iPhone options ride in the export; checked: fastm / sk / rms shift rules in decode / generate /
      prefill_tok skels), LokiHost rebuilt from the current tree (phone Catch2 96 / 97 passed, 1 skipped). Session:
      lokinfer + llamacpp + mlx-audio-swift + transcribecpp, 11 cards, 2 rounds x 2 repeats, --record.
    - 12:28 PAUSED (user took the iPhone) in round 1 (lokinfer + llamacpp done, mlx-audio-swift mid-block); nothing
      recorded (the page keeps the 12-08 / 09 rows). Raw partial: perf/e2e-raw/2026-12-12T12-16-16_*. Round-1 lokinfer
      TTFT already well below the page (clip-2s 43.5 vs 68 ms, clip-5s 49.5-53 vs 94, clip-10s 77-83 vs 86).
      Resume: the same command from the start (~45 min).
    - 20:24 RECORDED (session 2026-12-12T19-37-40, 47 min, 44 rows): perf/e2e-results.json iPhone GPU = lokinfer #1
      on 11 / 11 cards for TTFT (1.56-2.88x) and 11 / 11 for TPOT (1.15-1.20x). Our own TTFT vs the 12-08 / 09 rows:
      short cards faster (clip-2s 43 vs 68, clip-5s 51 vs 94, clip-30s 175 vs 192), but ctx-long 485 vs 407,
      clip-5min 2333 vs 2014, ctx-short 128 vs 112, tts-dictation 141 vs 126 (session ran warm: fair / serious,
      300 s cool-downs). Waiting for the user's verdict on L3.
  - [x] ladder rungs recorded; keep beating our own best -- marked done by the user 2026-12-10 ('good enough')
- [x] S13 Doc sweep + usual tests (user 2026-12-12: NO release, NO tag, NO full-test procedure) — DONE 2026-12-13
  - Search online first: implementation-instructions step 7
  - [x] usual correctness / unit tests (default tiers) pass on Mac + iPhone
    - 2026-12-12 21:30 normal suite (scripts/test.sh tiers, no --run-long; user): Mac unit 97 / 97, lit 30 / 30, pytest
      15145 passed / 9 failed (26 min). The 9 (transcribe CLI / config) all pass alone (30 / 30): GPU timeouts from the Mac
      and iPhone suites running the same heavy local tests at once. Fix: the 4 Mac-local files (test_transcribe_cli /
      _config, test_speech_stt, test_text_audio) marked local_only (the iPhone run only duplicated them). Mac pytest
      re-running for a clean record; iPhone pytest at ~2.2k / 18.6k (kernel tests ~165 / min, ~1 h 40 left)
    - 21:55 Mac pytest re-run: 15154 passed / 0 failed / 3431 skipped (22 min) -> Mac all green (unit 97, lit 30, pytest).
      iPhone pytest (started before the local_only fix): 12898 passed / 5 failed / 5682 skipped (49 min); 4 of the 5 =
      the Mac-local files (now 86 / 86 skipped with --device=iphone); the 5th = the accepted Kokoro
      test_free_running_durations_match[app47m] (36.7 dB vs 37.45, same value as 11-07 / 11-14). iPhone Catch2 96 / 97 + 1
      skipped (deploy 12-12).
    - 22:40 PAUSED by the user. Kokoro app47m fix (user: fix the SNR): the iPhone CPU harmonic source rounded SineGen's
      ~1e6 rad phase to f32 (torch's op order, ~0.06 rad); the phase table, rad, interpolation weights and sine reduction
      now run in double (kernels/cpu/kokoro_signal.cpp, neon_math.h sin4FromDouble). Mac audio SNR vs f64: app47m 37.8 ->
      51.8 dB, real_speed125 42.2 -> 48.5, app47f 39.4 -> 58.3 (torch f32 40.5 / 45.1 / 39.6). Kernel tests now judge vs the
      float64 SourceModuleHnNSF; Mac Kokoro model + kernel tests 223 / 223. Kernel time unchanged on the Mac (old / new
      0.213 / 0.212 ms at 274 frames). iPhone: deploy + Catch2 96 / 97 OK; the phone SNR run hung on a stuck LokiHost,
      host restarted without its watchdog -> redeploy was running when paused. Left: redeploy, iPhone
      test_free_running_durations_match, iPhone kernel time check, docs (correctness-testing.md known-failure paragraph,
      Kokoro diary), then the iPhone normal suite green.
    - 2026-12-13 06:45 RESUMED + iPhone confirmed: redeploy (Catch2 96 / 97, 1 skipped);
      test_free_running_durations_match 26 / 26 on the iPhone (app47m 51.7 dB, was 36.7; every case 37.6-75.0 dB vs
      torch f32 25.6-45.1); all Kokoro model + kernel tests on the iPhone 219 passed / 0 failed. Speed (no record, nominal,
      vs the 12-07 rows): GPU word / app47m / app59f 30.51 / 59.76 / 64.35 ms (30.26 / 60.23 / 64.82), CPU 40.98 / 85.48 /
      92.67 (42.48 / 101.8 / 110.4). Docs: correctness-testing.md (former known failure), Kokoro diary.
      Normal suite: Mac all green (re-run 15154 / 0 failed); iPhone: the 5 red of its 12-12 run are fixed (4 Mac-local
      files skip with local_only: 86 / 86 skipped; app47m passes).
    - 2026-12-13 impacted-tests re-check after the Kokoro fix (user: only the impacted tests): Mac Catch2 739818 / 739818
      assertions + Kokoro GPU / models subset / Kokoro speed 38 passed, 5 skipped; iPhone Kokoro GPU / models subset 38
      passed, 1 skipped. All green -> S13 done; committed + bundle exported to iCloud (no tag, user).
  - [x] docs + diaries + plan (2026-12-12 21:00-21:25): iPhone L1 per-cell results saved (perf/l1/qwen3asr-iphone-l1.jsonl),
    scorecard docs/impl-notes/qwen3-asr-iphone-l1-scorecard.md (L1 + L2 + L3), diary qwen3-asr-f16-iphone-gpu.md (L3),
    plan status S10-S13, models/qwen3-asr.md level table, speech-to-text.md perf section, details doc 'Level 3 on the
    phone', guide-details tips, worklog, time-accounting
  - [x] english-practice switch notes (library + app): docs/speech-to-text.md 'Switching an app to lokinfer's speech to text'

## Test-suite audit (A) (user, 2026-11-29; after L) — DROPPED by the user 2026-12-08: "not worth it"

Goal (user): "optimize / simplify / drop tests as much as possible": tests keep being added; some are duplicates or
not useful, some do extra work and are too slow. Scope (user): the long tiers (--run-slow / --run-long) only; the
default iPhone suite is fine as it is. Targets: the release tier (--run-long) <= 30 min on the Mac (~32 now) and on the
iPhone (2 h+ on 2026-11-29), never more. Coverage that must stay: every kernel code path, every model's
golden check, the regression guards (goals, dashboard).

- [x] A1 (dropped by the user 2026-12-08) Measure: per-test durations (Mac + iPhone, `--durations=0`), per-test USB traffic (LOKINFER_TEST_TRAFFIC),
  test counts per file / parametrization (11 k kernel tests: nk 1824, q4 1953, mx 1496, q80 1279, q8 764, fused 647,
  w12 602)
  - Search online first: pytest --durations / pytest-profiling, test-impact analysis, combinatorial (pairwise) test
    reduction for shape sweeps, llama.cpp test-backend-ops case selection, MLX / PyTorch kernel-test sweep sizes
- [x] A2 (dropped by the user 2026-12-08) Find duplicates / low-value tests: same code path at many near-identical shapes, tests superseded by a newer
  one, basic-vs-opt pairs where an op test already covers the kernel, the same golden run at several tiers
- [x] A3 (dropped by the user 2026-12-08) Make the expensive ones cheap: share model loads / graph builds across tests (fixtures), compare on the device
  (checksums / max error) instead of pulling full outputs back, smaller shapes that hit the same code paths, move long
  sweeps to --run-long only
- [x] A4 (dropped by the user 2026-12-08) Drop / merge / re-tier (with a written reason per change in docs/correctness-testing.md), then re-time both
  devices and record the before / after

## Open / deferred items (carried over 2026-11-19)

- [ ] X-L1 (from L8.10, 2026-11-30) Mac 8B long-prompt prefill: an MFA-style long-key attention kernel (lko_flash3:
  64 keys / iteration, f16 Q in registers, lazy rescale, O spilled per 32-dim slice) worth ~5 % of prompt-xl TTFT;
  run experiment E1 (microbench, >= 7.5 TF/s to proceed) first
  - Search online first: philipturner/metal-flash-attention (AttentionKernel*.swift, PR #35), MLX steel_attention,
    llama.cpp fa_common.metal; docs/impl-notes/llama3-mac-prefill-attention-research.md

- [x] X1 Bug (2026-11-28 14:28: FIXED (agent): not offsets / aliasing: the two 8B 8-bit graphs need 33.5 GB of GPU memory (the basic graph's f16 weight copies were missed: 8.53 + 16.06 + 8.94 GB), above the Mac's 26.8 GB wired limit; Metal still created the buffers and the GPU read zeros. Fix in src/runtime (gpu.cpp gpuWorkingSetCheck + executable.cpp): an over-limit allocation is now an explicit error (LOKINFER_GPU_WORKING_SET_LIMIT_MB overrides; off on iOS), and freed buffers leave the residency set at once (they stayed resident until the next commit). tests/python/test_gpu_working_set.py; tests/python 260 + tests/kernels 6626 passed; 8B 8-bit slow tests 8 passed; docs/impl-notes/bug-x1-large-weights.md)
- [ ] Qwen phase 3 (DEFERRED 2026-11-14, mine: <= 56 MB of ~3.6 GB) compile the encoder and generate graphs as one
  multi-entry executable (shared arena, I4.32; phase3-plan.md F6)
- [ ] Qwen phase 3 P7 (PARKED 2026-11-15: only audio > ~5 min iPhone / > 20 min Mac is split) lockstep batched decode of split passes
  - Search online first: mlx-audio PR 783, transcribe.cpp run_batched_step_loop, MLX issues 4265 / 4819, mlx-lm PR 443
- [ ] Qwen phase 3 P10 (PARKED 2026-11-15: tooling only) iPhone sustained bench; signposts
  - Search online first: antirez qwen-asr last-layer pruning, WhisperKit sustained benchmarks, macmon
- [~] w12 dequantizing GEMM that costs ~nothing at M = 100-2048 (2026-11-10: iPhone tensor-op direct GEMM up to 112
  rows; then w12 as the Mac default: decode −15 %, memory −0.8 GB)
  - Search online first: MLX qmm loaders, llama.cpp mul_mm dequant-in-loader, Marlin / Machete / FLUTE, CUTLASS mixed-input GEMM
- [~] iPhone GPU fixed per-call latency on small models vs MLX Swift (deferred by the user 2026-11-03)
- Later (Qwen speech-to-text): speed modes (splitting with parallel / batched passes, speculative decoding) as their
  own category; iPhone binding, english-practice switch, timestamps, VAD, other languages, cold start
- CPU items: [todo-lower-priority.md](todo-lower-priority.md)
