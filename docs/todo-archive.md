# lokinfer — TODO archive (done items)

Moved out of docs/todo.md on 2026-11-19 (user: clear the done tasks from the todo file). This is docs/todo.md as it
was then, unchanged below this line; the open items it held were carried over to docs/todo.md.

---

## Full test + v0.0.3 tag on next (T) (user, 2026-12-06: restart from scratch on top of the latest code; one branch)

Method: docs/how-to-full-lokinfer-test.txt, vs v0.0.2. Starts after L (Mac 8B + iPhone 1B levels 1-3) is complete. The
old run on main was dropped (too stale after the MLX removal; archived in docs/todo-archive.md).
- [x] T1 Step 1: all tests, Mac + iPhone, release tier (--run-long), on next
  - 2026-12-07 01:39 started: Mac unit 87 passed / 2 skipped, lit 30 / 30; iPhone C++ on device 89 cases / 736485
    assertions all passed; Mac pytest release tier (39 min, whole suite: --ignore does not drop testpaths): 10834
    passed / 1 failed / 11 errors, all 12 = 8B Q8 / Q8_0 'GPU timeout' while the iPhone suite ran alongside (Mac
    free memory 9 %); alone, opt passed but basic init still timed out after the opt fixture (paging). FIX: own_process
    ported from main's uncommitted conftest, one fresh process PER GROUP (class / module functions): mixed run 27 passed +
    4 groups 16 / 16 passed, exit 0. iPhone pytest release tier next (Mac idle, no parallel 8B)
  - 2026-12-07 iPhone pytest release tier, run 1: segfault at ~3 % = TestF16_8B sent the 8B (16 GB) to the phone (GPU
    watchdog, then a crash). FIX: every 8B test local_only (f16 / Q8 / Q8_0 / Q4 / Q4_K_M; the phone holds the 1B, as
    test_llama3_e2e already did); own_process no longer execs on --collect-only. Kokoro app47m 36.7 dB = the known,
    accepted phone failure (user 2026-11-07, same value). Run 2 (chunks tests/python+kernels, then tests/models) running
  - 2026-12-07 runs 3 / 4: phone storage filled with test blobs ('cannot store blob', 147 failures) -> conftest removes
    each module's test blobs. Run 4: kernels green (1731 passed); models 251 passed / 23 failed / 1 error. Fresh-host
    reruns pass MobileNetV2 gpu-1-224-224 and Qwen-ASR gpu s111 / s300 (in the long run the host was jetsam-killed
    at s111 -> 16 Qwen GPU failures are host-death fallout). Real: Llama 1B basic long / xlong 'GPU timeout' and
    Llama 3B mxfp8 / mxfp4 basic all-zero tokens: the tests compiled with the MAC runtime options (1000 GFLOP per
    command buffer, no early commit) on the iPhone -> FIX: conftest sets LOKINFER_TEST_GPU_TARGET (iphone-gpu on
    --device=iphone), the Llama tests use it. Rerun 2 (iPhone target): opt 8 / 8, basic short / medium pass, still
    basic long / xlong 'GPU timeout' and MX basic 'init: GPU timeout'. Causes: the basic GEMM / GQA attention did not
    report their work, so the iPhone's 200 GFLOP-per-command-buffer budget never split a 2048-row basic prefill (~5
    TFLOP) -> they now call addWork; the MX basic graph dequantizes the whole 3B to f16 at init (~6.4 GB > the phone's
    ~6.1 GB) -> test_basic_matches_goldens local_only (Mac passes). Deployed (iPhone C++ 89 / 89): basic long +
    xlong now PASS on the phone; rerun 3 continues (logit bounds, then Qwen-ASR + MobileNetV2 on one host).
  - 2026-12-07 05:45 DONE. iPhone record: run 4 kernels 1731 passed (exit 0); models: everything outside the failures
    below passed; rerun 3 (fresh deploy, one host): Llama 1B basic 7 / 7 (long / xlong were GPU timeouts), Qwen-ASR +
    MobileNetV2 122 passed / 10 skipped (exit 0; run 4's 16 Qwen GPU failures = the jetsam-killed host, MobileNet 224
    passes); rerun 2: Llama 1B opt 8 / 8. Remaining phone failure: Kokoro app47m 36.7 dB (known, accepted by the user
    2026-11-07). MX basic Mac-only (passes on the Mac). Not ported: main's kv_on_device (the port broke decode on
    --device=serve: wrong tokens from step 1; it only saves test traffic) -> reverted. Open, low: one LokiHost jetsam
    kill after ~30 min of model tests (not reproduced in rerun 3); lokinfer-serve MX basic 'init: GPU timeout' on the
    Mac (in-process passes; serve keeps weights as file-backed blobs). Open: host memory growth over
    a long session (jetsam at Qwen s111); lokinfer-serve MX basic init timeout on the Mac (in-process passes)
- [x] T2 Step 2: models + baselines automatic compare (no listening wait)
  - 2026-12-07 Mac halves done alongside the iPhone pytest: Kokoro run 2026-12-07 (inputs byte-identical to 2026-11-29 -> Python refs
    reused; mac_gpu OK), Qwen-ASR run 2026-12-07 (prepare + python + python_b + mac_gpu OK, same 5 recordings). iPhone halves
    + compare.py / page.py after the iPhone pytest (one phone job at a time)
  - 2026-12-07 05:50 DONE: Kokoro PASS (225 / 225 durations identical; median similarity vs Python Mac 0.99700 / iPhone
    0.99702, baseline Py-vs-Py 0.99710; Mac<->iPhone median 0.99998; iPhone 35.6 s for 1842 s of audio); Qwen-ASR PASS
    (Mac + iPhone 55 / 55 identical to Python, WER 0). Pages: e2e-runs/kokoro/2026-12-07, e2e-runs/qwen_asr/2026-12-07
- [x] T3 Step 3: key models' perf vs v0.0.2 (perf/tags/v0.0.2.json), fix regressions (closed 2026-12-07 20:23 with T4: iPhone enc 2s x0.999, all rows <= x1.009)
  - 2026-12-07 06:10 re-record with the Mac idle + iPhone rows. Kokoro Mac GPU x0.95-1.03 (s28f +3.5 %); Kokoro
    iPhone GPU at or below v0.0.2 except real117 / s9f / s9m / s20f / s28f / rand510, measured with the phone at 'fair'
    or during a Mac build -> cooled recheck. Qwen Mac GPU: the full bench showed decode / prefill / enc +10-40 % with
    the Mac idle, but an interleaved A/B of the v0.0.2 TAG build vs next (separate worktree, same bench script) is at
    parity: decode 10 / 60 / 300 s ABBA 4 rounds within 1 % (both ~ the tag values 9.9 / 10.3 / 11.6 ms), prefill
    2 / 30 s with next first 27.1 / 137.9 vs 26.6 / 136.9, enc 30 / 111 s +0.7 % -> no code regression; the full
    bench's decode after its encoder / prefill cases runs ~10.2 -> 12-14 ms in the same process (harness effect, open).
    Qwen iPhone GPU: REAL regression prefill 2 / 5 s x1.66 / x1.76 (57.3 / 78.9 ms vs 34.7 / 45.1): v0.0.2 ran
    M <= 128 on the MLX-derived thin GEMM (f16.gemm_thin_max_rows, removed with every MLX kernel); Qwen's iphone-gpu
    has none of Llama 1B's own few-row settings. Search online first: MLX issue 3661 (skinny-M fp16 GEMM gap), MLX PR
    3863 (qmm BM=16), tessl split-K thin dispatch (K >= 2048, min(M, N) <= 128). A/B running: base vs Llama's few-row
    set (tensor_thin / small / splitk / few) vs + fused SwiGLU (bench/llama_compare/iphone_setting_ab.py, 2 rounds).
    A/B results (medians of 2 rounds, ms, prefill 2 / 5 / 10 / 30 s): base 57.3 / 79.2 / 62.7 / 141.5; Llama few-row
    keys 54.3 / 77.8 / 72.1 / 141.2; + fused SwiGLU 35.2 / 45.9 / 72.1 / 137.9; fused SwiGLU alone 39.7 / 48.5 / 62.8 /
    142.0; fused + f16.tensor_tile_swiglu 64x64 39.6 / 47.6 / 61.8 / 138.0. Cause #1: Qwen iphone-gpu still had
    f16.swiglu_split rows<=128:split (tuned for the removed MLX thin GEMM; Llama's 2026-12-07 L1 race found split is
    now the slow path). The few-row keys cost +15 % at 10 s (149 rows: small tile <= 256 or split-K >= 129) -> A/B3:
    small tile capped at 128 rows vs no split-K (all with fused + 64x64). Tool fix: iphone_setting_ab.py now keeps
    stderr / exit code (a variant run returned no result with no reason; rerun alone was fine).
    A/B3 round 1 (all with fused + 64x64 + few-row keys): small tile <= 256 rows 35.2 / 45.8 / 71.9 / 137.4; small tile
    <= 128 rows 35.2 / 45.9 / 62.0 / 137.8; no split-K 35.2 / 46.0 / 78.4 / 137.9 -> the 149-row case is slow on the
    one-simdgroup small tile (split-K helps it); winner = small128 (10 / 30 s now ahead of v0.0.2, 2 / 5 s within
    1.5-1.8 %). Round 2 running, then apply + tests + cooled re-record.
    2026-12-07 07:50 APPLIED to models/qwen3_asr/runtime_options.json iphone-gpu (A/B3 final, 2 rounds: small128 35.22 /
    45.98 / 62.02 / 137.91 vs 256-row cap 72.03 at 10 s, no split-K 78.30). Kokoro Mac s28f recheck 255.92 ms (v0.0.2
    261.92): no regression. Harness gap fixed: tests/e2e/qwen_asr/run_backend.py ios_gpu built its graphs WITHOUT the
    iphone-gpu runtime options (the exported model folder ships them), so no tuned-option change was ever checked end
    to end; now it applies them. Queued: Qwen iPhone cooled re-record (running) -> Qwen E2E ios_gpu --redo + compare ->
    Kokoro iPhone cases one session each (cool-down first).
    2026-12-07 08:35 Qwen iPhone GPU re-recorded (cooled, new defaults), vs v0.0.2: decode 2-300 s x0.992-0.995, e2e
    5-300 s x0.984-0.994 (transcripts = golden), prefill 10 / 30 / 60 / 111 / 300 s x0.988 / 0.980 / 0.976 / 0.970 /
    0.991, enc 5-300 s x0.917-0.998; left: prefill 2 / 5 s +1.8 / +2.2 % (35.29 / 46.04 vs 34.66 / 45.06), enc 2 s
    +5.2 % (9.78 vs 9.29) -> A/B4: the few-row keys switched off for the encoder graph only (encoder: scope), 3 rounds.
    Qwen E2E ios_gpu with the shipped options: PASS, 55 / 55 identical to Python, WER 0 (docs/qwen-asr-e2e-test.md).
    Kokoro iPhone GPU recheck, one session per case after a cool-down to nominal (ms, vs v0.0.2): real117 150.67 / 150.32,
    s9f 138.08 / 137.89, s9m 133.13 / 132.52, s20f 328.56 / 328.38, s28f 439.28 / 435.99 (+0.75 %): all at parity; the
    morning's s9f 149 / s9m 196 were warm-phone runs (perfdb kept the cooler rows); rand510 456.35 / 455.50. T3e DONE.
    A/B4 (3 rounds, enc 2 / 5 / 10 s, prefill 2 s): few-row keys off for the encoder graph only: enc 2 s 9.71 -> 9.18
    (-5.5 %, v0.0.2 9.29), enc 5 s 13.06 -> 14.03 (+7.4 %), 10 s / prefill 2 s unchanged -> one key helps 5 s (~65 rows),
    another costs 2 s (~26 rows). A/B5 round 1: thin off 9.73, few off 9.62 (neither) -> stopped; A/B6: encoder small
    tile off / split-K off / k64 off.
    A/B6 (2 rounds): small tile off enc 2 / 5 / 10 s 9.25 / 14.06 / 20.82 vs base 9.59 / 13.04 / 20.79; split-K off and
    k64 off no effect -> the one-simdgroup small tile costs the 2 s encoder GEMMs (<= 64 rows: cap 64 keeps the cost,
    9.75) and wins at 5 s (> 64 rows: cap 64 loses it, 14.04). Fix PENDING (after the stale sweep: the benches rebuild
    from source, LokiHost needs a redeploy): new f16.tensor_small_min_rows (small = min <= m <= max; default 0 = no
    change), encoder:f16.tensor_small_min_rows = 65 on iphone-gpu, then A/B + Qwen tests.
    Search online first (done 2026-12-07): llama.cpp Metal gates kernels by batch-size RANGES (mul_mv_ext for batch
    2-8, mul_mm above ne11_mm_min, mul_mv_id below 32; ggml-metal-ops.cpp, PR #20250 / #22711); metalBLAS dispatch
    routes by dimension band + per-shape autotune; MLX issue 3661 (llama.cpp's multi-row weight sweep stays flat to
    B = 4-8). -> a [min, max] row band for the small tile is the standard shape of this rule.
  - Step 3 as the full-test doc defines it (re-read 2026-12-07): re-run EVERY stale lokinfer row of results.html, all
    devices (references not re-run). Stale = measured before the MLX removal (2026-12-03): M6 models (ResNet-18,
    MobileNetV2, DCGAN G / D, GPT-2) + MNIST on Mac CPU / GPU + iPhone CPU / GPU, Kokoro Mac CPU (32) + iPhone CPU (16),
    Qwen Mac CPU (50) / Mac GPU (27 old) / iPhone CPU (45) / iPhone GPU (14 old) / STT Mac (11), Llama 8B Q4_K_M + Q8_0
    Mac GPU (16), Llama 3.2 3B 4bit / 8bit / MXFP4 / MXFP8 / Q4_K_M / Q8_0 iPhone GPU (48). Batches <= ~30 min, Mac and
    iPhone in parallel: Mac batch 1 (M6 + MNIST + Kokoro CPU) running.
    Progress 2026-12-07 10:10: Mac M6 / MNIST / Kokoro CPU / 8B Q8_0 + Q4_K_M re-recorded, Qwen Mac CPU running; iPhone
    M6 + MNIST + Kokoro CPU done but the phone reached 'serious' (12 / 16 Kokoro CPU rows replaced; app71f / app71m /
    s6m / s9f kept their older faster rows). bench_llama3_iphone.py has NO cool-down of its own -> iPhone chain restarted
    with scripts/iphone_wait_nominal.py before every 3B variant, Qwen CPU and each leftover Kokoro case.
    The 3B bench still heated the phone within a variant (fair after ~3 cases -> perfdb kept the older nominal rows):
    new bench_llama3_iphone.py --cool-each (idle until 'nominal', <= 300 s, before every case). Its setup takes the
    macbench lock (by design, released before the device loop), so it waits while a Mac bench step runs; iPhone chain
    reordered: Kokoro CPU leftovers (no Mac lock) first, then 3B x6 --cool-each, then Qwen iPhone CPU.
    Progress 2026-12-07 11:15: Kokoro CPU leftovers re-recorded cooled; Qwen Mac CPU opt + basic done; 3B Q8 done
    (--cool-each verified). Qwen Mac GPU basic FAILED (TypeError: float operand): 2026-11-18 Llama port moved
    @kernel_op('rope_f16_gpu') onto the public wrapper -> fixed + regression test (02f284c), re-run queued after STT.
  - 2026-12-07 Mac GPU (iPhone pytest running alongside): Kokoro 16 cases x0.94-1.04 vs v0.0.2 (real117 / s28f +3 % to
    recheck idle). Qwen3-ASR fused REGRESSED x1.01-1.43 (enc 30s x1.40, prefill 2s x1.43, decode x1.15-1.39, e2e 30s x1.17);
    mlx-removal.md says prefill 30s was not slower right after cdac24a -> a later change (Llama-driven defaults, or the
    runtime dropping stale options of the saved Qwen model). Next: interleaved A/B main vs next (prefill / decode / enc),
    then prof-lokinfer per op. One intermittent 'GPU timeout' in e2e 111s (alone: passed, 6145 ms vs 5929)
  - Qwen A/B main (pre-MLX-removal) vs next, interleaved, 3 rounds (prefill 2s / 30s, decode 60s, enc 30s): next <= main in
    every pair, round 3 next 27.2 / 157.0 / 10.22 / 54.0 ms (v0.0.2 26.7 / 136.9 / 10.3 / 47.6). NO code regression: the T3
    numbers were taken with the iPhone pytest on the Mac and drifted round to round -> re-record Qwen + Kokoro Mac GPU with
    the Mac idle (after T1). e2e 30min recorded 143.7 s (v0.0.2 114.4) under the same load
  - iPhone pytest run 3: 147 q80 failures = 'cannot store blob' (phone storage full: 63 GB of blobs, the put_tensor port kept
    every test input) -> 822 run blobs removed (8.95 GB), conftest removes each module's test blobs at module end (88a32ef,
    verified: count unchanged after a q80 run, 14 / 14 pass). Run 4: q80 onward + models + rerun of q4 lm_head_argmax_cert /
    test_attention_gqa_opt (25600/20000/64 failed in run 3, cause unknown, maybe the same storage problem)
  - Run 4: kernel chunk EXIT 0 (q4 lm_head_argmax_cert + gqa 25600/20000/64 now pass: the storage problem). Models chunk:
    Kokoro app47m (known, accepted) + Llama 1B BASIC variant greedy long / xlong + logit_bounds long FAILED (traceback at the
    chunk end; opt variant running)
- [x] T4 Step 4: key models vs the latest tag, re-run what the fixes touch (DONE 2026-12-07 20:23: every Kokoro + Qwen-ASR Mac / iPhone GPU row <= x1.009 vs v0.0.2)
  - Important models (full-test doc): Kokoro + Qwen-ASR Mac / iPhone GPU (Llama 3 not in v0.0.2 -> skipped). Preview
    2026-12-07: Kokoro all within 3 %; Qwen iPhone GPU only enc 2 s +5 % (fix queued: f16.tensor_small_min_rows);
    Qwen Mac GPU fused EVERY row +5-33 % in the full bench (idle Mac), while interleaved per-case A/Bs tag vs next were
    at parity -> running the full bench of the v0.0.2 tag build then next back to back, unrecorded, to split
    environment vs in-process harness effect.
    Search online first (done): metalSPARSE arXiv 2611.14545 (residency cost ~ buffer count; working set > 2/3 RAM
    pages), Apple residency-set docs (per-command-buffer residency cost), 'The Gap Is the Loop' NeurIPS 2026
    (bandwidth contention slows decode).
    Result 1 (v0.0.2 tag build, full bench today, unrecorded): x1.05-1.42 vs its own tag values (enc 10s 28.9 vs 21.6,
    decode 60s 13.3 vs 10.3, e2e 30min 140.4 s vs 114.4) = as slow as next's recorded rows -> NOT a code regression;
    a full-bench condition (sustained back-to-back GPU load; bench_qwen3asr_baselines.timeit notes the M2 Max GPU
    slows 15-40 % under sustained load).
    Result 2 (same session, next full bench right after the v0.0.2 one): next / v0.0.2 geomean x0.999 over 30 rows;
    decode x0.77-1.09 (noise), e2e x0.95-1.05, enc x0.94-1.10, prefill 2-300 s all slower x1.03-1.14 (60 s x1.14)
    -> ABBA A/B (4 rounds): prefill 10 / 30 / 60 s x1.015 / 0.966 / 0.989, enc 30 / 300 s x1.017 / 1.037 (within-build
    spread up to 30 %, round 1 of both at the tag values) -> Qwen Mac GPU = PARITY with v0.0.2; the gap to the tag
    numbers is the machine under sustained load (diary qwen3-asr-f16-mac-gpu 2026-12-07). Kokoro OK.
    iPhone enc 2 s FIXED 2026-12-07 10:40: A/B8 (3 rounds, process-level) encoder f16.tensor_small_min_rows=65 enc 2 / 5 /
    10 / 30 s -8.1 / -0.2 / +0.1 / +0.1 % -> iphone-gpu default; recorded enc 2 s 9.285 (v0.0.2 9.292), e2e 5 s 702.5
    (703.7, golden). MXFP4 iPhone timeout: not reproduced, re-recorded. vs_tag: no iPhone / Kokoro row flagged; Qwen
    Mac GPU fused rows (recorded 05:37 under load) flagged x1.06-1.33; a quiet back-to-back re-record drifted to
    x1.3-1.4 while cooled single cases are x1.04-1.06 -> iPhone correctness re-run: kernels 8720 passed / 0 failed, models 196 / 319 (only Kokoro
    app47m, accepted), PAUSED 11:34 (user took the phone; resume: scratchpad t1ios_resume.sh, 123 tests left). Mac cooled re-record: enc / prefill / decode within ~1-3 % of
    v0.0.2; outliers enc 2s +6.7 %, e2e 5s / 30s +4-5 %, decode 1200s x1.26 -> same-session ABBA vs v0.0.2 next; then Mac: one case per process
    after 60 s idle (run alongside the iPhone suite it was contaminated: enc 5s 49.6 ms + memory-guard skips), then the
    Mac correctness re-run, then T5.
  - 2026-12-07 16:23 status at the 1 % gate (user): 6 rows flagged after the cooled re-record. Mac decode 10s x1.014 /
    enc 1200s x1.027: next = v002 in a cooled ABBA and per kernel (enc spread = audio_cnn throttling on both builds)
    -> cool re-record queued (still > 1 % = code fix). Kokoro app47m x1.025 / app59f x1.021: FIX committed 1cbb070,
    Winograd GEMM without threadgroup memory (wino.mm_bd=2 Mac default, bit-identical, -1.6 % then -7 % in same-build
    ABBAs; tests 81 + 27 passed) -> re-record running. iPhone prefill 2s / 5s x1.018 / x1.022: v002-vs-next per-kernel
    iPhone profiles queued after the Mac re-records. Failed tries (diaries): MMA fences, transform RT 2, B per group,
    TextEncoder during ALBERT. 16:28 Kokoro re-recorded: app47m 41.66 (x0.921), app59f 43.71 (x0.915); vs_tag: 4 flags left (Mac decode 10s, enc 1200s; iPhone prefill 2s, 5s). 16:44: decode 10s cleared by the cool re-record (x1.0045); iPhone prefill 5s FIXED (LM thin GEMM 2-128 + shift, d9c097f; recorded x0.922); 8B q4 / q4km tests pass per file (step 1 done). Open: Mac enc 1200s x1.013 (encoder big tile from 8192 rows A/B queued), iPhone prefill 2s x1.017 (thin BK 128 / RB 2 variants A/B queued; K split 4 failed).
  - 2026-12-07 17:03: iPhone prefill 2s: split SwiGLU (one float-output thin tensor GEMM over [gate ; up] + swiglu_rows) up to 128 rows -> iphone-gpu default (A/B 2 rounds: 2s -0.9 %, 5s -3.1 %; iPhone kernel test 14 / 14, Mac 798 passed); recorded 2s 34.995 (x1.010, at the edge -> split K-width try next), 5s 40.08 (x0.890). BK 128 / RB 2 failed. Mac enc 1200s: big tile from 8192 rows -9 % at 1200s but +2.3 % at 300s (conv2 GEMM, 12800 rows, N = 480); 13000 rows misses the gate (2159 / 2185); new rule f16.steel_big_min_n (8192 rows + N >= 1024) A/B running
  - 2026-12-07 17:14: Mac enc 1200s FIX: f16.steel_big_min_n (big tile for >= 8192 rows AND N >= 1024; not the N = 480 conv2) -> enc 1200s -9..-10 % ABBA x2, enc 300s unchanged; mac-gpu encoder default; Qwen Mac tests + quiet re-record running. iPhone prefill 2s 3 processes 35.00 / 35.02 / 35.03 (x1.010-1.011) = still open -> split GEMM K-split width (f16.tensor_thin_f32_ks 1 / 4 vs 2) A/B next
  - 2026-12-07 17:44: iPhone CLEAN: prefill 2s 34.87 (x1.006, 8 runs 34.87-34.96), 5s 39.36 (x0.874) with split SwiGLU + K-split rule (rows<=64:4; *:1); per-N thin K split / qkv off failed. Open: Mac enc 1200s + e2e 1200s were recorded during a video call (x1.04 / x1.21; quiet A/B: enc 1200s -9..-10 % with the new rule) -> quiet re-record of enc 1200s, e2e 1200s, e2e 30min queued (waits for the call to end)
  - 2026-12-07 18:20: quiet Mac re-record: enc 1200s 2057 (x0.954) FIXED, e2e 1200s x1.002; e2e 30min 117.84 s x1.030 = the ONLY open row (runs 113.3-117.8 s; 114.1 s at 15:56 before the encoder rule) -> same-session A/B encoder rule on / off running. Also: main working tree cleaned (old state on wip/main-2026-11-30, main = next), v002 / prerem worktrees removed (user OK)
  - 2026-12-07 20:23: T4 DONE. e2e 30min A/B (ABBA, quiet): encoder rule on 111.87 / 112.03 s, off 112.15 / 111.90 s = neutral; the 117.84 s record was a slow machine state. Quiet re-record 113.00 s (x0.988). vs_tag: 0 rows over 1 % (Kokoro + Qwen-ASR, Mac + iPhone GPU; max x1.009 Mac prefill 2s / 5s, 3 runs+ each). Next: T5
  - 2026-12-07 step-3 sweep FAILURE: iPhone 3B MXFP4 prefill 512 'GPU timeout: a kernel ran too long' (2026-11-28: 314 ms;
    prefill 16 / 128 fine today, the 5 other 3B formats incl. MXFP8 fine at 512). Suspect: the staged MX4 GEMM
    (lk_f16t_gemm[_gu]_mx4st_nax, f16.mx_staged rows 17-1024) at > 128 rows, or the MX4 path vs changes since 11-28.
    Repro queued after the iPhone chain: prefill 512 / 2048 alone, then f16.mx_staged_max_rows=128.
    Repro on a FRESH host (iphone_wait_nominal restarts LokiHost): prefill 512 312.68 ms / 2048 1301.98 ms, nominal,
    PASS (11-28: 314.24 / 1361.14) -> not the staged MX4 kernel; the failing host had loaded 3B q8 / q4 / q8_0 /
    q4_k_m / mxfp8 before. Hypothesis: host memory growth -> weights re-read from flash mid command buffer (MLX issue
    3803: page-in pushed a command buffer past the watchdog). Probe queued: same host, 3B q8 -> q4 -> mxfp4 prefill
    512 with dev.memory() (footprint / available / pageins / weights_resident) between them.
    Probe (MB): fresh footprint 13 / gpu 2 / available 6131; after 3B q8 59 / 153 / 6085; after q4 60 / 153 / 6084;
    after mxfp4 60 / 153 / 6084 (no growth per model, pressure normal) and MXFP4 prefill 512 PASSED there (313.80 ms,
    after q8 379.04 / q4 311.44). Capped staged rows (128): 512 356.51 ms (slower: keep 1024). Not reproduced in 3
    tries -> full cooled MXFP4 re-record (--record --cool-each) running; if it recurs, replay the sweep's exact
    order (q8_0 / q4_k_m GGUF + mxfp8 before).
    RESOLVED: the cooled re-record (09:14) passed all 8 rows (prefill 512 313.81 ms, 2048 1303.07 ms); not reproduced in 4 tries.
  - 2026-12-07 Mac Qwen GPU BASIC prefill 1200s: 'GPU timeout' too (11-06: 127 s, passed). macOS work budget default
    0 (no split; iOS 200 GFLOP) -> a 2048-row basic chunk lands in a few command buffers of tens of seconds; since
    T1 the basic GEMM / GQA attention report work, so a budget now splits them. Test: LOKINFER_GPU_WORK_BUDGET_GFLOP=200.
    Results: budget 200 alone FAILS; LOKINFER_DEBUG_SKIP_KERNELS=lk_f16_attention_gqa PASSES (59.7 s / call) -> the
    basic attention. MLX issue 3267: macOS GPU watchdog ('Impacting Interactivity') kills long GPU work while the
    display is on. Row blocks of 256 (one dispatch each, row0 param) alone: FAILS; + budget 100 GFLOP: running.
- [x] T5 Commit + tag v0.0.3 on next (next becomes the single line of work) + bundle zip to iCloud my-apps/lokinfer/ (2026-12-07 20:30: tagged; bundle in iCloud, the user pushes)
  - 2026-12-07 20:28: build output in history (tools/prof-lokinfer-rs/target/, unpushed) removed from every commit since v0.0.2; docs/git-hygiene.md + .gitignore + tests/python/test_repo_hygiene.py so it cannot recur
  - Search online first: pytest-xdist / remote-device test sharding, llama.cpp test-backend-ops on device, MLX test
    layout (for the release-tier runtime)


## Embedding options (E) (english-practice request, 2026-12-08; ships in the next tag)

- [x] E1 `LOKINFER_MODELS` (default all; kernel lists in models/kernels.cmake, kokoro = 8 files): Kokoro-only metallib
  1.09 MB vs 16.4 MB (macOS / iOS, Debug / Release, debug info off); a missing kernel fails naming LOKINFER_MODELS
  (marker kernels lk_build_model_<name> in the metallib); `LOKINFER_BUILD_TEXT / _SPEECH / _REMOTE` options; the
  runtime needs lokinfer_ir + one compiler object (planOffsets), documented in the README; Makefiles .air directory
  fixed; Python honors LOKINFER_METALLIB. Test: tests/python/test_models_subset.py (Kokoro audio byte-identical to
  the all-models build, clear error). Not yet run on the iPhone with the Kokoro-only metallib.




**Every change here is mirrored the same turn in perf/todo.json** (the dashboard's TODO column at
http://127.0.0.1:8766/: statuses, sub-items, eta, progress = this file's checkboxes of the current phase only).

Legend: `[ ]` todo, `[~]` in progress, `[x]` done. A `[x]` means tested, not just written. Finished work is
summarized; the full item-by-item history of v0.0.1 is in git (tag `v0.0.1`, `docs/todo.md`).

## Llama 3 Q4_K_M GGUF port (user, 2026-11-19; after E; method: docs/how-to-port-model.txt; each item through docs/implementation-instructions.txt)

Models: Mac `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` file `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` (rev `bf5b95e`),
iPhone `bartowski/Llama-3.2-3B-Instruct-GGUF` file `Llama-3.2-3B-Instruct-Q4_K_M.gguf` (rev `5ab33fa`). Forward
pass only. Q4_K_M is a per-tensor mix: Q4_K (256-weight super-blocks: f16 d / dmin, 8 sub-blocks of 32 with 6-bit
scales / mins, 4.5 bits / weight) for most tensors, Q6_K (6.5625 bits / weight) for some attn_v / ffn_down layers and
the output layer. Plan + status: `impl-notes/llama3-gguf-port-plan.md`.

- [x] F0 (2026-11-19 12:20: plan doc section "Q4_K_M (F)") Todo list + the plan doc section
- [x] F1 (2026-11-19 12:20: research report: type maps of both files (irregular Q6_K layers: a file-order counter), exact formulas (w exact in f32, not f16; d often subnormal), llama.cpp Metal kernels (d / 16.h in its prefill dequant), layout options -> planar repack with the same bytes) Study the formats: block_q4_K / block_q6_K layouts and their scale packing, the exact per-tensor type map of
  both files, the bytes per decode step
  - Search online first: ggml-common.h block_q4_K / block_q6_K, ggml-quants.c dequantize_row_q4_K / q6_K (get_scale_min_k4), llama-quant.cpp Q4_K_M rules (use_more_bits)
- [x] F2 (2026-11-19 12:30: gguf.py q4_k_parts / q6_k_parts / dequant = gguf-py bit for bit (4 tensors); reference_gguf sizes 8b-q4_k_m / 3b-q4_k_m; 3B f16 greedy text = llama.cpp's (Metal)) Reference: Q4_K / Q6_K dequant in the GGUF reader, checked against gguf-py and llama.cpp's greedy tokens
  - Search online first: gguf-py quants.py Q4_K / Q6_K
- [x] F3 (2026-11-19 12:20: plan doc Design: planar Q4_K (nibbles + 16-byte meta) / Q6_K (nibbles + 2-bit plane + 20-byte meta), new GEMV / few-row / loader families with f32 per-sub-block scales, per-matrix format dispatch, split qkv when v differs) Study for the port: per-format GEMV / few-row / GEMM loaders, the mixed layers, a fold-time repack or not
  - Search online first: llama.cpp ggml-metal.metal kernel_mul_mv_q4_K_f32 / q6_K, dequantize_q4_K / q6_K in mul_mm, llama.cpp Q4_K Metal perf PRs and issues, MLX has no K-quants (note), KleidiAI / ARM repack of Q4_K
- [x] F4 (2026-11-19 13:30: DEFAULT_META Llama-3.1-8B-Instruct-Q4_K_M / Llama-3.2-3B-Instruct-Q4_K_M, the Q8_0 cases) Important shapes (same cases) + DEFAULT_META entries
- [x] F5 (2026-11-19 14:01: 8B done too; 13:35: 3B done (f16 tokens = the f64 argmax except one medium near-tie, gap 0.0024); 8B running; the reference caches unpacked values + per-sub-block scales on the device (numpy unpack per forward: 10x slower)) Golden data (--format q4_k_m), 8B + 3B
- [x] F6 (2026-11-28: closed: llama.cpp is the only K-quant baseline; Mac + iPhone rows recorded; 2026-11-19 14:24: Mac llama.cpp 8B recorded: prefill 52.1 / 274.4 / 1312.9 / 5678.3, decode 29.84 / 31.56 / 30.71 / 36.05 ms; 2026-11-19 16:24: iPhone llama.cpp 3B recorded: prefill 57.1 / 124.6 / 465.8 / 1986.6, decode 20.37 / 21.20 / 24.16 / 28.46 (its greedy tokens = the goldens up to the token-62 near-tie, gap 0.0017: valid); iPhone lokinfer 3B first run recorded: prefill 41.7 / 143.9 / 562.2 / 1409.4, decode 20.13 / 21.23 / 24.54 / 28.72) Baselines: llama.cpp on these files (Mac + iPhone; the only framework that runs K-quants); MLX / MLX Swift
  4-bit (4.5 bits / weight, another quantization) as cross-format reference rows
  - Search online first: llama.cpp b-latest Metal Q4_K speed, Ollama / LM Studio (llama.cpp inside: not separate baselines)
- [x] F7 (2026-11-19 13:55: planar repack (gguf.planar_q4_k / planar_q6_k, = the raw dequant exactly), dequant_q4k / q6k GPU ops, concat_cols_f16_gpu, fold_checkpoint_gguf with per-matrix formats (formats.json; q|k + v split in 14 of the 3B's layers), basic graph: 3B Mac medium identical, short = a near-tie at token 62; dequant_q4k / q6k CPU ops (exact, tests)) Basic implementation: dequant_q4_k / dequant_q6_k ops (CPU + GPU), basic graph; op tests
- [x] F8 (2026-11-19 14:20: tests/models/test_llama3_q4km.py 8/8 (8B basic + opt = the goldens); 13:50: 3B Mac opt short / medium identical, basic medium identical + short near-tie at 62 (gap 0.0017); tests/models/test_llama3_q4km.py (8B) waits for the 8B goldens) E2E model test vs the goldens
- [x] F9 (2026-11-19 13:30: per-matrix *_q4k_opt / *_q6k_opt ops; fused qkv when q / k / v share a format, else q|k + v GEMMs joined by concat_cols_f16_gpu; gate|up Q4_K; down per layer; Q6_K / Q4_K head + argmax) Fusion plan (per-tensor format dispatch in the opt ops)
- [x] F10 (2026-11-19 16:24: iPhone tensor paths tested in the deployed-app runs (3B opt = the goldens); 13:50: BITS 41 / 61 on the q8 GEMV (exact f32 per-sub-block scales from the meta planes), embedding, head, *_qk_opt ops (per-matrix fmt); M > 1 through dequant + f16 GEMM for now; tests/kernels/test_qk_gpu.py 49 passed (Mac); 3B opt graph = the goldens (short / medium identical); 13:50: few-row MMA, steel loader LkQkLoaderB (+ split-K, f32 split SwiGLU), tensor loaders (plain / gu / 16-row) for both formats: test_qk_gpu.py 207 passed (Mac); 3B Mac opt still = the goldens; iPhone tests running) Fused kernels implemented + tested (Q4_K + Q6_K: GEMV, few-row, GEMM loaders, head)
  - Search online first: llama.cpp kernel_mul_mv_q4_K_f32 / q6_K, mul_mv_ext q4_K
- [x] F11 (2026-11-28 15:28: closed: Q4_K meta unpack (fold v2), v32 Q4_K GEMV (Mac), masked Q6_K high bits, fused decode qkv, certified q6h head (3B); Mac decode 24.8 -> 16.6 ms, iPhone prefill all ahead; 15:11: iPhone protocol fixed (user: 7x slower than the Mac): lokinfer-only runs vs the recorded nominal llama.cpp rows, scripts/iphone_wait_nominal.py gate, LOKINFER_DEPLOY_FAST=1 deploy (seconds); waiting for nominal to record the final decode rows; 14:57: the interleave heated the phone to serious (throttled numbers): in-heat comparison already ahead at 1024 / 4096 / 8192; final 3-round interleave with 3 min pauses queued after a 15 min rest (~45 min); 14:55: certified q6h head (agent): iPhone -1.3 ms vs the q6h dense head, ~-0.5 ms vs this morning (C=1024 / 4096 20.32-20.38 / 23.63-23.67) -> on for the iPhone; on the Mac both the certified and the q6h dense head were slower -> q6h only for the 3B (CERT_HEAD_SIZES), 8B fold v4 back to q6k: Mac decode 16.63 ms; 8B tests 8/8, kernel tests 253; final interleave running; 14:37: fused qkv iPhone A/B: -0.2 to -0.6 ms at C=1024 / 4096 -> on for iphone-gpu (explicit option); phone at thermal serious, resting before absolute runs; 14:36: tunes: head / Q6_K GEMV shapes and attention splits at 1024 / 4096 / 8192 all within noise (current settings stay); iPhone decode recorded (medians): 7 / 8 best on the dashboard, C=4096 near (24.14 vs 24.10); certified 5 + 1-bit Q6_K head being implemented by an agent (~-0.4 ms); fused-qkv iPhone A/B running; 14:32: iPhone 3-round medians: lokinfer 19.63 / 20.85 / 24.14 / 28.33 vs llama.cpp 20.36 / 21.14 / ~24.1 / ~28.3: ahead at 128 / 1024, tied at 4096 / 8192 -> decode attention fixed cost (~0.6 ms / token; research done: split sweep, cos/sin once per token, combine into o_proj, lighter merge); tune batch running; 14:30: iPhone launch bug root-caused (detached chains; ios_stop_host.sh); interleave round 1 nominal: lokinfer 19.59 / 20.68 / 24.04 / 28.35 vs llama.cpp 20.27 / 21.09 / 24.09 / 28.31 (C=8192 -0.04 ms: attention research agent running); 14:03: iPhone interleave round 1: lokinfer (fused qkv) 19.84 / 20.86 at C=128 / 1024 vs llama.cpp 24.67 / 21.62 (round 2: 20.54 / 21.33), then the phone dropped off (Mac swap 14.5 GB from the X1 repro); llama.cpp app re-signed (valid to 12-05); dashboard main page = the Q4_K_M models, iPhone llama.cpp rows + today's lokinfer prefill rows recorded; 13:43: certified Q6_K head analysis (agent, offline on the goldens): 4-bit top-plane screen rejected (median 220 / 1802 candidates, tail = the vocab: net loss), 5-bit works (median 5 / 11, max 191 / 352, argmax always among them) but saves only ~15 % of the head bytes (~1.3-2.4 % of decode): parked (F-opt below); f16.qk_head_gemv (head shape: 3x4 / 6x2 / 3x2 / 2x4 / 8x2 added, K = 3072 splits evenly over 3 / 6 simdgroups) + Q6_K 3x4 / 6x2 / 3x2 GEMVs: tests pass, iPhone A/B queued; Mac A/B of the fused qkv: no gain on the Mac (fused kernel 184-199 GB/s, qkv total 2.5 vs 2.4 ms), iPhone decides; 13:40: rmsnorm_gemv_qkv_qk_opt (lk_qkv_rmsi_gemv: decode rmsnorm + q|k Q4_K + v Q4_K / Q6_K in one dispatch, no concat; model.qk_qkv_fused, default on) + test_rmsnorm_gemv_qkv 27 passed + 8B model tests 8/8; iPhone decode (thermal fair, before the fused qkv) 19.77 / 20.84 / 24.20 / 28.40 ms vs llama.cpp 20.37 / 21.20 / 24.16 / 28.46; the llama.cpp app's provisioning profile expired (the Nov 19 CoreDevice 10002 too): rebuild; research (agent): certified Q6_K head on re-split planes (top-4 + low-2 bits, no extra memory) ~-0.8 ms, Q6_K GEMV shape for K = 3072 (3x4 / 6x2), attention split A/B; iPhone benches now hold the macbench lock only during setup (parallel iPhone + Mac timing); 13:26: masked Q6_K high-bit dot: Mac decode 17.12 -> 16.64 ms; iPhone with fold v2: prefill 16 / 128 / 512 / 2048 = 41.7 / 108.8 / 409.3 / 1487 (all 4 ahead of llama.cpp now); iPhone decode tune: 4x4 stays (v32 variants 11-25 % slower); iPhone decode profile C=1024: 83 % SOL (Q4_K GEMVs 99 %, Q6_K head 90 %, qkv 79 %, ~2 ms idle); decode comparisons wait for a cool phone (thermal fair all afternoon); 13:20: Q4_K scale decode = ~8 of 24.8 ms (timing hack) -> fold v2: Q4_K meta {d, dmin, (sc, m) x 8} unpacked (+2.8 % bytes, lossless): Mac 8B decode C=128 24.80 -> 17.12 ms (-31 %, SwiGLU GEMV 366 GB/s = 98 % SOL), mac-gpu f16.q4k_gemv=4x2v32; next: Q6_K GEMVs (266-286 GB/s, ~5 ms), iPhone prefill loader; 13:10: profile Mac 8B decode C=128: 24.8 ms vs SOL 13.4 (54 %); swiglu Q4_K GEMV 12.2 ms at 193 GB/s = half the time; added lk_q4k_gemv_ks_*v32 (32 values = one sub-block per lane, one scale decode: llama.cpp mul_mv_q4_K's layout), tests pass, in-model A/B running. iPhone: prefill 128 / 512 behind llama.cpp (K-quant tensor loader decodes each weight twice + a scale per 4 values: research 2026-11-19); A/B dequant + f16 GEMM path next) First kernel optimization pass
  - Search online first: llama.cpp mul_mv.metal kernel_mul_mv_q4_K_f32 (read 2026-11-28), mul_mm.metal tensor path + dequantize_q4_K, MLX quantized_nax.h QuantizedBlockLoaderStaged (PRs 4682 / 4781)
- [x] F12 (2026-11-28: fused decode qkv (iPhone on / Mac off), certified q6h head (iPhone on, 8B keeps q6k), per-device runtime options) First model optimization pass
  - Search online first: llama.cpp ggml-metal concurrency (PR 15929), graph reorder (PR 19555), fusions (PR 14596); certified head bounds (models/llama3/model.py cert_tables_q8)
- [x] F13 (2026-11-28: Mac 8B 8 / 8 recorded (decode 16.62 / 17.43 / 19.09 / 23.79 vs llama.cpp 29.84-36.05); iPhone 3B prefill + decode recorded, llama.cpp iPhone rows recorded; main page = the Q4_K_M models) Benchmarks on the dashboard
- [x] F14 (2026-11-28: Mac Q4_K GEMVs 356-366 GB/s (95-98 %), Q6_K head 350; iPhone Q4_K GEMVs 99 % of 112 GB/s; shape / split tunes all within noise) Kernel optimization to the best
  - Search online first: per kernel: llama.cpp Q4_K / Q6_K Metal kernels and their PR history
- [x] F15 (2026-11-28 16:02: ALL 16 BEST (dashboard): iPhone decode 19.18 / 20.26 / 23.63 / 27.91 vs llama.cpp 20.36 / 21.14 / 24.10 / 28.33 (nominal, 80-call medians), prefill 41.7 / 108.8 / 409.3 / 1409 vs 57.1 / 124.6 / 465.8 / 1987; Mac 8 / 8 (decode ~45 % faster); the late iPhone gains = the certified head (~-0.5 ms) + fused qkv; the earlier 'ties' were measurement noise (20-run bench, heat, CoreDevice tunnel cancellations); recorded at nominal: iPhone decode 19.44 / 20.78 / 23.79 best, C=8192 28.52 (median of 3) vs 28.33 near (within noise); remaining lever: the attention fixed cost at long C; 15:28: Mac 8 / 8; iPhone 7 / 8 recorded at nominal (C=4096 near: 24.14 vs 24.10, before the certified head); in the same heat after the certified head lokinfer leads at 1024 / 4096 / 8192 (21.97 / 25.72 / 30.39 vs 23.08 / 26.26 / 30.78 fair): the nominal re-record is gated on the phone's thermal state) Model optimization until lokinfer beats the fastest baseline on every case
- [x] F17 (2026-11-28 16:02: commit 176ab60 (repo-local identity, private-info scan clean), bundle verified, my-apps/lokinfer/lokinfer-bundle.zip; the user pushes from another device) After every todo task is done: git add + commit (repo-local identity, private-info scan), git bundle zipped to iCloud my-apps/lokinfer/ exactly like before; no push from this Mac
- [x] F16 (16:02: llama3-q4_k_m.md (tables, kernels, head), README, both diaries, plan doc, benchmarking.md (thermal gate, tunnel rule), iphone-baselines.md, how-to-port + guide details, time accounting, dashboard main page) Final doc sweep: docs/models/llama3-q4_k_m.md, diaries, details docs, dashboard main page

- [ ] F-opt Certified Q6_K head on a 5-bit + 1-bit plane split (one copy, lossless): -15 % head bytes (~-0.4 ms iPhone); LK_CERT_K 512 for the 8B (max 352 candidates); script scratchpad q6k_cert.py (2026-11-28 analysis)
  - Search online first: certified / two-stage softmax argmax screening, llama.cpp sampling shortcuts

## Llama 3 Q8_0 GGUF port (user, 2026-11-19; method: docs/how-to-port-model.txt; each item through docs/implementation-instructions.txt)

Models: Mac `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` file `Meta-Llama-3.1-8B-Instruct-Q8_0.gguf` (rev `bf5b95e`),
iPhone `bartowski/Llama-3.2-3B-Instruct-GGUF` file `Llama-3.2-3B-Instruct-Q8_0.gguf` (rev `5ab33fa`). Forward pass
only. Q8_0 = blocks of 32 weights, one f16 scale `d` + 32 int8 (34 bytes, 8.5 bits / weight), `w = d * q`, no bias.
Builds on the MLX 8-bit port (same graph, `*_q8_opt` op family, certified head). Plan + status:
`impl-notes/llama3-gguf-port-plan.md`.

- [x] E0 (2026-11-19 10:45: this section, the dashboard item, impl-notes/llama3-gguf-port-plan.md) Todo list (this section + the dashboard TODO) and the plan doc
- [x] E1 (2026-11-19 10:55: plan doc E1: Q8_0 everywhere + F32 norms + rope_freqs; 3B tied (no output.weight); Q/K rows permuted (row-only: exact un-permute at fold); both files byte-identical to our existing llama.cpp Q8_0 baseline GGUFs; 9 tiny 3B norm gains not f16-exact (documented)) Study the format: GGUF container (header, KV metadata, tensor infos, alignment), Q8_0 block layout, which
  tensors are Q8_0 / F32 (norms) / tied head in the 3B; Q/K weight row permutation done by convert_hf_to_gguf (RoPE
  layout) and what it means for our rope; whether bartowski's Q8_0 tensors equal our existing llama.cpp Q8_0 baseline files
  - Search online first: ggml docs/gguf.md, gguf-py gguf/gguf_reader.py + quants.py (dequantize Q8_0), ggml-common.h block_q8_0, convert_hf_to_gguf.py LlamaModel.permute, llama.cpp src/llama-quant.cpp llama_tensor_get_type
- [x] E2 (2026-11-19 10:50: models/llama3/gguf.py reader + reference_gguf.py; 3B f16 MPS greedy text = llama.cpp's on the same file, 48 tokens) Reference: GGUF reader (numpy, no copies: mmap), Q8_0 dequant, undo the Q/K permutation, the shared
  torch R.forward / R.greedy in f64 and f16; checked against llama.cpp's own greedy tokens on the same file
  - Search online first: gguf-py dequantize, llama.cpp llama-cli / llama-simple greedy (temp 0) reproducibility, transformers GGUF loading (integrations/ggml.py: reverse permute)
- [x] E3 (2026-11-19 11:05: research report (llama.cpp b12125 = upstream for these kernels; Q8_0 decode N_R0 2 x N_SG 4, few-row MMA, mul_mm 64x32, tensor matmul2d only on A19/A20/M5 = on our iPhone; no QKV / gate-up fusion; MLX keeps Q8_0 as affine g32 bias -128 d; Magnitude = the only non-llama.cpp GGUF engine) -> plan doc design: BITS 80 on the q8 kernels, planar repack) Study for the port: what the MLX 8-bit port gives vs new (no bias, group 32, interleaved 34-byte blocks or a
  fold-time planar repack, signed int8 straight into MMA fragments)
  - Search online first: llama.cpp ggml-metal.metal kernel_mul_mv_q8_0_f32 / mul_mv_ext / kernel_mul_mm dequantize_q8_0, MLX gguf_quants.cpp (Q8_0 -> affine group 32), llama.cpp ARM repack (ggml-cpu/repack.cpp) for planar layouts
- [x] E4 (2026-11-19 10:55: perfdb DEFAULT_META Llama-3.1-8B-Instruct-Q8_0 / Llama-3.2-3B-Instruct-Q8_0) Important shapes: the MLX 8-bit port's cases (8B Mac prefill 16-2048, decode C to 16384; 3B iPhone prefill
  16-2048, decode C to 8192); perfdb DEFAULT_META entries
  - Search online first: bench/perfdb.py DEFAULT_META (8-bit entries), llama-bench pp / tg defaults
- [x] E5 (2026-11-19 11:10: q8_0_3b_* + q8_0_8b_* (8B 15 min): torch f16 tokens = the f64 argmax at every position (3B medium: 1 near-tie flip, gap 0.0037; 8B min gap 0.0028)) Golden data: goldens.py --format q8_0 (float64 on the exact dequantized weights + torch f16), 8B + 3B
  - Search online first: docs/correctness-testing.md "Model-level 8-bit rules", models/llama3/goldens.py
- [x] E6 (2026-11-19 11:40: llama.cpp rows carried over (byte-identical files, same build); gguf_q80_to_mlx.py checkpoints (mlx-lm text = llama.cpp's); Mac MLX 0.32.4 + MLX main recorded; iPhone MLX Swift main recorded (prefill 38.37 / 100.92 / 354.52 / 1387.84, decode 34.42 / 35.51 / 38.75, C=8192 killed); Mac MLX rows to re-check (a research agent's 8B scan overlapped the first run); 12:01 Mac MLX main decode re-measured in 3 interleaved rounds: 25.63 / 26.07 / 27.81 / 33.11) Baselines on these exact files: llama.cpp (native; Mac + iPhone), MLX / MLX Swift on the same weights
  (GGUF Q8_0 = MLX affine group 32, bias 0: exact) if its loader keeps them quantized; Core AI has no GGUF path
  - Search online first: mlx gguf loading (mx.load .gguf, gguf_quants.cpp), mlx-lm / mlx-swift-lm GGUF support, llama.cpp latest Metal changes for q8_0 (PRs since b12125)
- [x] E7 (2026-11-19 11:20: dequant_q80 op CPU + GPU (tests pass), model.py sizes 8b-q8_0 / 3b-q8_0 (GGUF map, fold_checkpoint_gguf: planar repack + Q/K un-permute, qb "q80"); fold 3B 3.5 GB / 8B 8.3 GB; 8B basic graph = the goldens) Basic implementation: dequant_q8_0 op (CPU + GPU, exact f16), the basic graph through it; op tests
  - Search online first: lokinfer dequant_q8 op + tests, ggml dequantize_row_q8_0
- [x] E8 (2026-11-19 11:30: Mac tests/models/test_llama3_q80.py 8 passed (basic + opt greedy = the goldens, logit bounds, certified-head token-io); iPhone 3B bench verify short identical, medium = the goldens\' near-tie at token 1) E2E model test vs the goldens (Mac 8B basic + opt; iPhone 3B through bench_llama3_iphone verify)
  - Search online first: tests/models/test_llama3_q4.py
- [x] E9 (2026-11-19: plan doc Design: the MLX 8-bit opt graph op for op with *_q80_opt, RoPE + KV write in the attention prologue (the 4-bit port's attention_rope_kv_opt), certified Q8_0 head) Fusion plan: the 8-bit opt graph op for op with Q8_0 ops (same fold), certified Q8_0 head
  - Search online first: docs/impl-notes/llama3-q8-port-plan.md B9, llama.cpp mul_mv_q8_0 fusion (rms_norm + mul_mv PRs)
- [x] E10 (2026-11-19 11:10: BITS 80 on every q8 kernel (GEMV, rms GEMV, few-row, steel loaders + split-K, tensor plain / gu / small / shared, embedding, cert rescore), *_q80_opt ops, f16.q80_* settings; tests/kernels/test_q80_gpu.py 627 passed on the Mac and the iPhone at the first run) Fused kernels implemented + tested (GEMV, few-row, steel loader, iPhone tensor loader, staged / gate-up
  kernels, embedding, head)
  - Search online first: tests/kernels/test_q8_gpu.py, docs/optimization-diaries/kernel-q8-gemm-gemv.md
- [x] E11 (2026-11-19 11:40: iPhone: lk_f16t_gemv_q80_nax (few-row tensor GEMV, 32 int8 per lane) prefill 16 42.11 -> 33.08 (MLX Swift main 38.37); gate-up paired SwiGLU, half dequant, 64x64 tiles: 128 98.2 -> 92.0, 512 355.6 -> 337.5 (runtime_options.json iphone-gpu); Mac: dense head (certified slower at C=4096: 27.53 vs 25.72), iPhone: certified head (31.79 vs 32.59), model.q80_cert_head per device) First kernel optimization pass
  - Search online first: docs/model-inference-optimization-guide.txt, prof-lokinfer, llama.cpp q8_0 Metal tile shapes (N_R0_Q8_0, N_SG_Q8_0)
- [x] E12 (2026-11-19 12:05: runtime_options.json iphone-gpu f16.q80_* + model.q80_cert_head (model-level keys "model.*", skipped by the runtime validation); iPhone decode GEMV shapes: 8x1 kept (4x2 / 4x4 / 2x4 / 8x2 no better)) First model optimization pass (runtime options per device)
  - Search online first: models/llama3/runtime_options.json, docs/autotuning.md
- [x] E13 (2026-11-19 12:05: all 16 cases recorded for lokinfer + every baseline; perf/pages.json main page -> the Q8_0 models; perfdb now syncs DEFAULT_META into results.json meta on every save (every Llama model since the f16 port had been missing its meta)) Benchmarks on the dashboard (both devices, with the baselines)
  - Search online first: bench/perfdb.py DEFAULT_META
- [x] E14 (2026-11-19 12:08: prof-lokinfer on the iPhone: decode GEMVs 110-117 GB/s (= the 112 GB/s peak), prefill GEMMs 8.6-8.8 TF/s (95-97 % of 9.0); Mac decode 345 GB/s (95 % of 363.6); attention the only kernel off its ceiling (~0.4 ms of 31.8)) Kernel optimization to the best
  - Search online first: per kernel: llama.cpp q8_0 Metal kernels, MLX qmv / qmm group 32, MLX main quantized_nax.h
- [x] E15 (2026-11-19 12:05: ahead of the fastest baseline on all 16: Mac prefill 37.22 / 231.29 / 845.04 / 4092.29 vs llama.cpp 52.63 / 241.14 / 1003.11 / 4533.83, decode 23.62 / 23.19 / 25.72 / 30.24 vs MLX main 25.63 / 26.07 / 27.81 / 33.11; iPhone prefill 33.14 / 91.92 / 337.47 / 1351.92 vs MLX Swift main 38.37 / 100.92 / 354.52 / 1387.84, decode 30.69 / 31.78 / 35.11 / 39.38 vs llama.cpp 32.48 / 33.33 / 36.59 / 40.81) Model optimization until lokinfer beats the fastest baseline on every case
  - Search online first: docs/impl-notes/beating-llama-cpp.md, the Llama 8-bit / 4-bit diaries
- [x] E16 (2026-11-19 14:20: regressions passed (iPhone 2354, Mac), docs final: llama3-q8_0.md, diaries, gemm.md, README, details docs, dashboard; 12:10: regression tests running (q8 / q4 / q80 kernels Mac + iPhone, 8B Q8_0 model tests)) Final doc sweep: docs/models/llama3-q8_0.md, diaries (model + kernel), details docs, dashboard main page

## Status

- **v0.0.2 tagged (2026-11-14, local)**: Qwen3-ASR phases 1 + 2, after the full test (docs/how-to-full-lokinfer-test.txt);
  snapshot perf/tags/v0.0.2.json (the dashboard compares with it).
- **v0.0.1 complete (2026-11-03)**, published at https://github.com/lariaus/lokinfer (tag `v0.0.1`, which includes the
  dependency-build fix: dev targets skipped when lokinfer is a dependency, Metal `-O0/-O3` chosen at configure time).
- **Qwen3-ASR-1.7B phase 1 complete (2026-11-07)** — plan `impl-notes/qwen3-asr-port-plan.md` (v3), research
  `impl-notes/research-qwen3-asr.md`, milestones Q0–Q8 below. lokinfer vs the best baseline (geomean over the
  dashboard cases): Mac CPU 2.39×, Mac GPU 1.07×, iPhone CPU 2.02×, iPhone GPU 1.14× (docs/models/qwen3-asr.md).
- **Qwen3-ASR phase 2 — GPU forward-pass performance: complete (2026-11-09 to 2026-11-14)**, section below; ahead of every measured GPU baseline (llama.cpp, MLX, MLX Swift, Core AI, Core ML) in every Qwen GPU case on the Mac and the iPhone. Speech-to-text
  in lokinfer becomes phase 3.

## Goals

1. **(user, 2026-11-02) Kokoro-82M and GPT-2 124M: lokinfer #1 in every configuration** (every device × case on
   the dashboard), never regress. Kokoro is the most important model. Guarded by `tests/perf/test_dashboard_goals.py`;
   any change touching their kernels / runtime is checked on the affected cases before landing.
2. **(user, 2026-11-02)** Other v0.0.1 models (ResNet-18, MobileNetV2, DCGAN G/D, MNIST): within 5-10 % of the best
   baseline, ideally #1.
3. **(user)** Strictly apples to apples (same model, inputs, work and precision as the baselines). f32 for every model
   except Qwen3-ASR-1.7B, which is **f16 on all four devices** (user, 2026-11-05), for lokinfer and every baseline.
4. **(user, 2026-11-05) Qwen3-ASR-1.7B phase 1: not to beat anything** — golden reference data, a basic and a
   slightly optimized lokinfer version, baselines on all four devices, on the dashboard as the first model, to measure
   the gap. Not a goal model for the "#1 everywhere" guard.

## Done in v0.0.1 (summary)

- Core stack: MLIR-like IR, verifier at load and after every pass, compiler pipeline (dce, bufferize, plan-memory,
  hoist-init), runtime (CPU thread pool, Metal 4 GPU context with in-flight segments, thread-safe), Python + C++ APIs,
  save / load (`.lkm`), remote executor (LokiHost on the iPhone), profiling tools (prof-lokinfer, kbench), perf
  dashboard with locks and perfdb.
- Models (f32, Mac CPU / Mac GPU / iPhone CPU / iPhone GPU): Kokoro-82M (fused CPU, Winograd / SME2; GPU end to end),
  GPT-2 124M (prefill, decode, chunked generation), ResNet-18, MobileNetV2, DCGAN G / D, MNIST MLP. Kokoro and GPT-2
  #1 in every dashboard configuration (113 / 120 configurations overall).
- Kokoro end-to-end quality validated against english-practice's Python path on 225 texts (Mac GPU and iOS GPU:
  difference test PASS, the user's listening approval); `tests/e2e/kokoro/`.
- Public release scrub: machine-local values in the git-ignored `lokinfer.local.json` (`docs/benchmarking.md` "Local
  configuration").

## Deferred (user, 2026-11-03)

- CPU items moved to [todo-lower-priority.md](todo-lower-priority.md) (L2, iPhone CPU small convnets) on 2026-11-14.
- [~] iPhone GPU fixed per-call latency on small models vs MLX Swift (deferred by the user 2026-11-03; GPU, so it stays
  here).

## iPhone unavailable (user, 2026-11-06 18:05: "I'm taking back the iphone") — `/tmp/lokinfer-phone-disabled`; remove it only when the user says
Left for the phone (2026-11-06): **all done the same night** (21:39–23:02, docs/worklog.md): every lokinfer row
re-measured from "nominal" with `--cool-to`, llama.cpp CPU e2e 300 s (221 s), the iPhone kernel bench rows, the
Kokoro / other baseline data pushed back (kokoro.pte, kokoro-v1_0.safetensors, cases/*.kkc, other/*), and (23:11) the
iPhone CPU kernel timing table. The `kSmeMinM` A/B was done 2026-11-07 (16 -> 5).

### Earlier (user, 2026-11-05 16:00)
Needs iPhone validation once it's back (focused runs, not sweeps): Q5 fused-kernel tests on the phone
(`test_f16_fused_{cpu,gpu}.py --device=iphone`, after `scripts/ios_deploy.sh`); then Q4 model tests on the optimized
variant on the phone (device tensors for the KV cache); the llama.cpp iPhone timings (Q6); re-push of the old iPhone
baseline data.

## Qwen3-ASR-1.7B — phase 1: measure the gap (plan: `impl-notes/qwen3-asr-port-plan.md`, draft v3)

### Q0 — Precision gate and reproduction (no kernel code)
- [x] (2026-11-05: `manual_generate` == HF `generate()` token for token on CPU f32 and MPS f16, chunked prefill
  (chunks of 37) == unchunked; `split_long` is a copy of qwen-asr 0.0.6's 100 ms-window rule) `models/qwen3_asr/reference.py`: pinned HF revision; `prepare(audio)` = the caller contract (chunked features
  `[n, 128, 100]`, `n_audio`, prompt ids) checked against the processor; `manual_generate` (chunked prefill ≤ 2048 +
  T=1 loop) asserted equal to `generate()` on CPU f32 and MPS f16; `split_long` (qwen-asr's rule, 30 min case)
- [x] (2026-11-05: test-clean sha256 pinned; s2 2.45 s, s5 5.53, s10 10.09, s30 29.48, s60 59.01, s111 111.95, s300
  300.16 (one speaker each, all different below 300 s); test-clean has only ~8 min per speaker, so s1200 (1199.80 s,
  3 speakers) and s1800 (1800.88 s, 4 speakers) chain speakers back to back) `models/qwen3_asr/clips.py` + committed `clips.json`: LibriSpeech test-clean (sha256, cache), clips 2 / 5 / 10 /
  30 / 60 / 111 / 300 s + 1200 s + 30 min (Mac) from consecutive utterances of one speaker — first confirm a speaker
  with ≥ 30 min exists (else test-other / dev-clean); edge clips 0.3 s, 1.00 s, 8.00 s, 8.08 s, silence, noise, tone
- [x] (2026-11-05, **passed**, `docs/models/qwen3-asr.md`: f16 logit error ≈ 1e-3 (bf16 ≈ 1e-2), no non-finite
  value, max activation 14,896 (4.4× under 65504), transcripts = G-true on 13 / 14 clips, the 14th a comma at a
  0.004 near-tie) Precision gate (`bench/research/qwen3asr/precision_gate.py`): f64 G-true + G-f16w, f32, f16 MPS, bf16 MPS, f16
  CPU if supported — per-stage error, max |activation| per layer, transcripts, NaN / inf. Exit: f16 transcripts =
  G-true, max activation < 32768, no NaN; else stop and report to the user
- [x] App-path reference timings (MPS f16) per clip: `docs/models/qwen3-asr.md` (indicative, Mac busy)

### Q1 — Golden reference data
- [x] (verified 2026-11-06: `~/.cache/lokinfer/qwen3asr/ref/` holds g_true / g_f16w / torch_f16 / inputs .npz for all
  15 cases s2..s1200 + 7 edge clips, capture2.log CAPTURE_RC=0) (code written: `reference.capture` + `python -m models.qwen3_asr.reference`; one teacher-forced forward per
  case and variant, tokens = the gate-verified f32 transcript) Capture per case into `~/.cache/lokinfer/qwen3asr/ref/`: G-f16w stages (convs, conv_out + pos, layers 0 / 11 /
  23, ln_post, projector; LM layers 0 / 13 / 27, final norm, last-row logits), G-true greedy tokens + teacher-forced
  logits at every generated position, torch f16 (MPS) values of the same stages (the calibration); ≤ 300 s in f64,
  1200 s vs an f32 reference

### Q2 — f16 basic kernels (the oracle), CPU and GPU
- [x] Op contract `docs/impl-notes/qwen3-asr-f16-kernels.md` (same signature on both devices; `audio_cnn` = the conv
  front end chunk by chunk; `add_pos_prefix` keeps the first N_a rows; one `attention_gqa` for prefill and decode)
  and the scaffold (files wired into CMake / registry / ops, builds)
- [x] CPU ops `python/lokinfer/ops/f16.py`, GPU ops `ops/f16_gpu.py`; `tests/kernels/test_f16_basic_{cpu,gpu}.py` vs f64 torch (real + odd
  shapes, chunk / window boundaries, f16-rounding tolerances stated per kernel) (verified 2026-11-06: all four files
  exist; 97 CPU / 145 GPU tests green per the two items below)
- [x] (2026-11-05: the 18 contract ops as `<name>_f16_cpu`, ops `lk.ops.f16.<name>`; `tests/kernels/test_f16_basic_cpu.py` 97 passed on the Mac and 97 on the iPhone (`--device=iphone`), whole `tests/kernels` 877 passed on the Mac; casts / GEMV not separate ops per the contract: `audio_cnn` takes f32 features, `lm_head_last` returns f32, `gemm` covers M = 1) CPU `kernels/cpu/f16_basic.cpp`: casts, conv2d 3×3 s2 + bias + GELU(erf) (per chunk, NHWC), GEMM (+bias),
  GEMV, LM-head last row → f32, GELU(erf), LayerNorm, RMSNorm, per-head RMSNorm, RoPE (takes `pos`), add /
  add-clamp, SiLU·mul, per-chunk positions, embedding, audio scatter (j-th pad ← row j), windowed attention,
  causal GQA attention over the cache, KV write, GQA decode attention — attention always streaming (no `[T, P]`
  score matrix)
- [x] GPU `kernels/gpu/f16_basic.metal` + `f16_gpu.cpp`: the same list (all 18 contract ops as `<name>_f16_gpu`, ops in
  `ops/f16_gpu.py`; `tests/kernels/test_f16_basic_gpu.py` 145 tests green on the Mac GPU and the iPhone GPU,
  2026-11-05; tolerances = f16 rounding + a stated, measured float32 term per op). RoPE: float angle
  `float(pos + i) * float(inv_freq)` like HF's own f32 rotary path (also inside the f64 golden), cos / sin of it
  accurate (Cody-Waite). Speed (Mac, indicative): 16x16-tiled GEMM ~0.9 TFLOP/s, audio_cnn ~8.5 ms per chunk
- [x] Kernel tests green on Mac CPU / GPU and on the iPhone (`pytest --device=iphone`) (verified 2026-11-06:
  test_f16_basic_cpu 97/97 Mac + iPhone, test_f16_basic_gpu 145 Mac GPU + iPhone GPU, recorded above)

- [x] **Compiler bug (found by the Q2 CPU agent, fixed 2026-11-05)**: returning a persistent buffer from exec made
  bufferize replace the state by a fresh output alloc each call, so that cache lost its contents every call (the
  "first 16 bytes zeroed" = row 0 of a 4-wide f32 cache). Now a compile error ("persistent buffers can't be graph
  outputs: return a copy"); lit `tests/lit/bufferize/persistent_return_rejected.lkir`; lit 24/24, Python API +
  f16 CPU kernel tests 211 passed

### Q3 — Basic graphs
- [x] `fold_weights` (2026-11-05): layouts verified against HF — a torch emulation of the `audio_cnn` +
  `add_pos_prefix` contract with the folded weights matches HF's encoder layer-0 input to 3.8e-5 (s10, e_window1,
  e_short)
- [x] (2026-11-05) Folded f16 weights straight from the safetensors, one tensor at a time (`fold_checkpoint`,
  14 s, 708 tensors, 2.038 B params, 4.08 GB in `~/.cache/lokinfer/qwen3asr/weights_f16/`), memory-mapped by
  `load_weights` (file-backed: no copy for CPU graphs)
- [x] (2026-11-05: basic + opt graphs, CPU and GPU; caller-owned mutable KV cache; `debug_layers` per-layer outputs)
  `models/qwen3_asr/model.py`:
  `build_encoder` (features f32[n, 128, 100] + n_audio i64[1] → audio f16[N_a, 2048]; `dim.read`; CNN chunk loop),
  `build_generate` (ids + audio + pos → last-row logits f32; persistent f16 KV caches, `cap` 6,656 default / 25,600
  Mac; T ≤ 2048 per call), `transcribe` (the contract's loop), `save_models`; CPU and GPU graphs run every case on
  the Mac, save / load round trip
- [x] Remote executor split transport (user, 2026-11-06: "the original weights should be stored on the iPhone, without
  losing perf"): HELLO feature `split_models`, message LOAD_MODEL_SPLIT (16). The client splits a .lkm into its
  skeleton (header + metadata) and one blob per constant (sha256 each, `_C.lkm_constant_ranges`); only missing blobs
  go up; the server maps each constant's blob file (`readModelSplit`: page-aligned, zero-copy, as readModelFile).
  A weight on the device is never sent again, whatever graph uses it (Qwen's CPU and GPU graphs share theirs; a
  graph / kernel change re-sends only the skeleton). Also fixed: a whole-model upload could never exceed the 2 GiB
  frame limit, and macOS rejects single socket sends >= 2 GiB (EINVAL): sends now go in 1 GiB pieces.
  tests/python/test_remote.py::test_split_model_weights_cached (Mac serve + iPhone). Qwen3-ASR on the iPhone:
  default tier 20/20 (CPU + GPU), 6 min incl. the first upload
- [x] ios_deploy.sh watchdog killed a healthy LokiHost mid-test (2026-11-06, iPhone slow tier: broken pipe): the
  `devicectl --console` connection dropped (CoreDevice "The connection was invalidated") while the app kept
  running, and the watchdog relaunched it with --terminate-existing. It now relaunches only once
  `devicectl device info processes` no longer lists LokiHost
- [x] iPhone GPU timeout on long prefills (Qwen3-ASR 111 s, T = 1473: "GPU timeout", then LokiHost kept failing):
  no single kernel was long (max 15.7 ms); ~76 dispatches per command buffer (params ring) = ~0.6 s of GPU work.
  GPU work budget per command buffer (docs/runtime.md). Forcing tiny budgets on the Mac exposed a real runtime race:
  the hazard tracker trusted a fresh segment that already held the previous kernel's later dispatches (mid-kernel
  commit); the first kernel of a segment now always gets a barrier. Mac: Qwen GPU slow tier with a 10 GFLOP budget
  28/28, full suites green, GPT-2 decode unchanged (2.06 ms)
- [x] iPhone GPU prefill is ~3.4x MLX Swift's (30 s: 497 vs ~145 ms): MLX uses the A-series GPU's f16 matrix units,
  our steel GEMMs didn't. **Done 2026-11-07 (gpu-gemm agent)**: Metal 4 tensor-op (`matmul2d`) f16 GEMMs for M > 1
  (`kernels/gpu/f16_tensor.metal`, docs/kernels/gemm.md "f16 tensor-op GEMM"), all fused epilogues kept, on by default
  on Apple10+ GPUs (`kTensorGemmDefault`, flavour "_nax" = MLX's fragment layout, 64x128 tiles); the M2 Max keeps
  steel (tensor ops are slower there). Validated on the phone: kernel tests --run-slow (layout-agnostic 193 passed,
  "_nax" GEMM family 138 passed), Qwen model tests --run-slow CPU + GPU 56 passed with each flavour, + GPU 28 passed
  with the final tile rule; transcripts golden. Recorded (iPhone GPU, from nominal): prefill 30 s 489 → 151.6 ms,
  300 s 5,267 → 1,955 (MLX 146 / 1,993), enc 30 s 161 → 59.4 (MLX 98.2), e2e 30 s 3,341 → 2,933 (MLX 2,941);
  docs/models/qwen3-asr.md "On the iPhone".
  - Left: prefill 2 s (40.2 vs MLX 35.9 ms) and 30 / 60 s (+4 %); e2e 111 s / 300 s are decode-bound (llama.cpp Metal
    ahead there). Ideas: split-K for small-M / large-K (MLX uses it for K >= 3 max(M, N)), a fused-epilogue cost check
    on fc1 (GELU: 5.5 vs 8 TF/s), 128x128 vs 64x128 per shape on the encoder (enc o M = 3900 [1024x1024] 1.24 vs
    3.15 ms in one noisy kernel-bench run).
- [x] Remote executor leaked every client's models and device tensors (one Session for the app's lifetime): on the
  phone a test run + a bench session accumulated Qwen executables (activation arenas of hundreds of MB each) and the
  GPU started timing out even on tiny calls. They are now freed when the client disconnects (ids are never reused;
  the blob store stays)
- [x] GPU memory kept after a model was freed (2026-11-06): `gpu_allocated` stayed 4.3 GB on the phone with 0 models
  after a GPU session, because residency-set removals were only committed at the next encode. `GpuContext::trim()`
  now commits them (server: on disconnect and FREE_TENSOR); Mac repro: 3.57 GB -> 11 MB after the disconnect
- [x] Remote executor `clear_blobs` message (server.cpp, remote.py): old blobs (whole models, superseded weights)
  can be removed from the phone (2026-11-06: BLOBS message, see "Iteration speed") (2026-11-06: not implemented, no `clear_blobs` in the code)

- [x] **Mutable inputs (user, 2026-11-05; plan decision 12)**: the KV cache is a caller-owned mutable input
  `kv f16[28, 2, P, 1024]` (P = the caller's capacity: `kv_cache(cap, device)`; iPhone max 6,656 = one 5 min pass,
  Mac 25,600 = one 20 min pass), not model-owned state. IR `%x: buffer<...> mutable` (`Region::mutableArgs`; text +
  `.lkm` v2, v1 still read); Python `lk.MutableType`; verifier: an `inout` operand must be a mutable input or
  persistent state (traced back through init for hoisted state), neither may be returned; runtime / Python refuse
  any binding that would copy (strided, read-only, wrong dtype, unwrappable GPU memory) and overlapping inputs.
  Found while doing it: **`inout` on an ordinary tensor input silently mutated the caller's array** (now a verify
  error) and strided buffer inputs were silently copied (writes lost). lit 27/27 (3 new), C++ unit tests pass;
  `build_generate` / `transcribe` / the Q4 tests use it
- [x] Remote executor device tensors (alloc / write / read / free, RUN2 binds them in place; mutable args never run
  on a copy; transparent `--device=iphone` path for tests) — agent, 2026-11-05. Built: protocol messages 12-15 +
  RUN2 input kind 3 + HELLO feature "device_tensors" (server.h, server.cpp), MEMORY reports live device tensors,
  `RemoteDevice.alloc_tensor / write_tensor / read_tensor / free_tensor` + `DeviceTensor`, conftest transparent
  path; fuzz cases + budget / churn test (C++ `[remote]` 6/6), tests/python/test_remote.py 13/13 (f32 rows, f16 CPU
  and GPU caches accumulating across RUN2 calls, mutable-inline refusals, transparent path) on Mac serve (12 + 1
  Mac-only skip with `--device=serve`) and on the iPhone 18 Pro Max (`--device=iphone`: 12 passed, 1 Mac-only skip;
  on-device Catch2 71/71 incl. the new fuzz cases)

- [x] **GPU errors were silent after the first commit** (found 2026-11-05 on Qwen3-ASR long passes: zeros returned
  as success): the reused `MTL4::CommitOptions` delivered feedback once. Fixed with fresh options per commit + the
  sentinel (docs/runtime.md, "GPU failures"); latency +0.01 ms/call. Unit 71/71, Python/kernels/GPT-2/Kokoro/e2e
  1311 passed. Also fixed: test_remote's `import conftest` resolved to tests/models/conftest.py in a mixed run.
  iPhone: redeploy + device suite deferred (phone disconnected)

### Q4 — Model correctness on 4 devices (optimized variant only — user, 2026-11-05)
Basic kernels are proven by their op tests (Q2); the model E2E tests run on `variant="opt"` only (they skip until Q5).
- [x] First full run on the basic graphs (stopped when the rule was set): transcripts 13/13 CPU + 13/13 GPU, encoder +
  prefill 15/15 CPU incl. the 20 min pass, 14/15 GPU; failing: long teacher-forced s300 / s1200 (CPU), s300 (GPU),
  GPU e_window1 encoder — the per-position "2× torch f16" bound may be too tight; re-check on opt with details
  (verified 2026-11-06: re-checked on opt — failures were the references' RoPE rounding (item below), all tiers pass
  Mac CPU + GPU, iPhone default 20/20 + slow 28/28 CPU + GPU)
- [x] (verified 2026-11-06: golden data captured, test file uses it — DEFAULT / SLOW / long cases incl. edge clips +
  isfinite checks; passes on all 4 devices) (written 2026-11-05, waits for the golden data) `tests/models/test_qwen3_asr.py`: stages vs G-f16w within 2× torch f16's error; transcripts = G-true by the
  full greedy loop on clips ≤ 111 s; 300 s / 1200 s teacher-forced (logits at 16 sampled positions); edge clips (no
  NaN / inf, transcript = G-true); `.lkm` weights f16 on disk
- [x] Test tiers (user, 2026-11-05: the full Qwen3-ASR model tests take ~1-1.5 h on the basic CPU kernels):
  `--run-slow` / `--run-long` in tests/conftest.py; default tier ~1-2 min per device; docs/correctness-testing.md
- [x] Correctness rules reworked (2026-11-06, docs/correctness-testing.md "Model-level f16 rules"): RMS ≤ 2x + max
  ≤ 4x torch f16 on the encoder output and every prompt row's lm_norm; logits checked by argmax (near-tie rule),
  per-row RMS ≤ 4x, pooled RMS ≤ 2x. The old "max ≤ 2x" failed equally precise CPU variants by rounding luck; fault
  injection (bf16-level weight noise, RoPE θ +1 %) shows the new rules catch real errors. All tiers pass on the Mac
  (60/60, CPU + GPU); iPhone default tier 20/20
- [x] (verified 2026-11-06: iPhone default 20/20 + slow 28/28 on CPU and GPU; 300 s peaks below, all < 5.5 GB; the
  memory numbers are only here, not yet in docs/models/qwen3-asr.md) iPhone CPU + GPU via `--device=iphone`; memory high-water on the 300 s case recorded, must be < 5.5 GB (else
  lower the iPhone `cap`). CPU e2e 300 s measured 2026-11-06 (fresh LokiHost, one bench session): resident peak
  4.69 GB (incl. the mmapped weights), phys_footprint peak 0.86 GB -> within budget. GPU e2e 300 s (fresh LokiHost): resident peak 0.28 GB, footprint
  peak 0.26 GB (Metal's no-copy weight wraps are not in either); gpu_allocated after: 0.38 GB with 0 models (the
  storage pool's bounded cache)

- [x] Long-context checks: the "2× torch f16" failures were the REFERENCES' fault, not lokinfer's (user asked to
  investigate before changing the rule): `.to(float16)` rounded RoPE's inv_freq in G-f16w and in the torch f16
  calibration (angles off by up to 3 rad at 17k); lokinfer is closer to f32 than torch at every layer
  (docs/models/qwen3-asr.md "Long-context accuracy"). Fixed `load_model` (buffers exact); recapturing G-f16w + torch
  f16, then rerun the long checks with the unchanged 2× rule. **Done 2026-11-05**: recaptured; all tiers (default +
  slow + long) on the optimized variant pass, Mac CPU 30/30 (8.5 min) and Mac GPU 30/30 (58 s), incl. the 20 min pass
  and both teacher-forced long checks, with the 2× rule unchanged. Q4 Mac done; iPhone deferred (disconnected)

### Q5 — Slightly optimized version (basic + obvious fusions)
- [x] Op contract `docs/impl-notes/qwen3-asr-f16-opt-kernels.md` (fused GEMM epilogues: bias+GELU, SwiGLU, residual
  add, bias+add+clamp; QK-norm + RoPE + KV write; packed-QKV window attention; flash GQA; fast LM-head GEMV), scaffold
  (`kernels/cpu/f16_fused.cpp`, `kernels/gpu/f16_fused.metal`), graph `variant="opt"` written (`_encoder_opt`,
  `_lm_layer_opt`; enabled by adding "opt" to `M.VARIANTS` once the kernels pass), concatenated weights folded to disk
  (`fold_opt`: 2.03 GB, memory-mapped, 3 s) — CPU and GPU kernel agents running
- [x] (closed 2026-11-07: the last two dropped by decision, see below) Concatenated QKV / gate-up weights; fused add + RMSNorm, QK-norm + RoPE + KV write, SwiGLU epilogue, bias +
  GELU(erf) epilogues, positions folded into `conv_out`; `tests/kernels/test_f16_fused.py` vs the basic kernels and
  f64 torch (2026-11-06: concat weights, epilogues, QK-norm+RoPE+KV, tests `test_f16_fused_{cpu,gpu}.py` done; still
  missing: positions not folded into `conv_out` (basic `add_pos_prefix` reused), no fused add + RMSNorm (rmsnorm+GEMM
  fused instead) — tick if those are dropped by decision). **Dropped, 2026-11-07** (user: "finish phase 1"): the
  per-kernel profiles show both are moot — the residual add lives in the GEMM epilogue (`gemm_add`) and the RMSNorm
  in the next GEMM (`rmsnorm_gemm*`), so no standalone add / RMSNorm is left in the layers (the final norm: 0.0–0.1 %
  of a call); `add_pos_prefix` is 0.013–0.017 ms, 0.0 % of the encoder on every device.
- [x] GEMM / GEMV per device: GPU MPS f16 GEMM + `gemv4`-style f16 GEMV; Mac CPU NEON FMLAL tiles + K-split GEMV;
  iPhone CPU SME2 FMOPA f16 path in `sme2_gemm` + the same GEMV (verified 2026-11-06: steel f16 GEMM kept after MPS
  A/B + f16 GEMV in f16_fused.metal, FMLAL tiles + K-split GEMV in f16_fused.cpp, FMOPA f16 in f16_sme2.cpp; iPhone
  CPU validation / `kSmeMinM` A/B tracked in the CPU opt kernels item)
- [x] Attention: half flash attention with f32 online softmax (encoder windows, LM prefill GQA hd 128), key-split
  GQA decode (any `cap`); CPU per-head NEON; encoder conv2d as im2col + f16 GEMM (verified 2026-11-06: GPU simdgroup
  flash + key-split decode + im2col conv (qwen3-asr.md "Q5 GPU kernels"); CPU flash core with online f32 softmax +
  FMLAL blocks in f16_fused.cpp, `audio_cnn_opt` im2col)
- [x] GPU opt kernels (agent, 2026-11-05): all 12 contract ops `<name>_opt_f16_gpu` in kernels/gpu/f16_fused.metal +
  f16_gpu.cpp (steel f16 GEMM 64x64x32 with fused epilogues / SwiGLU, f16 GEMV for M = 1, simdgroup flash attention
  with half K / V fragments + float softmax, key-split GQA decode, qknorm+RoPE+KV write, im2col conv); MPS vs steel
  measured (steel kept). tests/kernels/test_f16_fused_gpu.py 152/152 on the Mac and on the iPhone (default + slow).
  Speedups in docs/models/qwen3-asr.md "Q5 GPU kernels" (bench/kernels/bench_f16_fused_gpu.py): Mac complete;
  **needs iPhone validation**: the iPhone bench rows past the encoder o_proj (fc1, fc2, lm_head, qknorm, attention,
  audio_cnn) — the phone was taken mid-run (2026-11-06 22:20: done, docs/models/qwen3-asr.md "Q5 GPU kernels"; the iPhone bench
  skips the longest cases: decode pos 20000, prefill pos 13570, window S=15600) (2026-11-06: tests done on iPhone; those iPhone bench rows are still "-"
  in qwen3-asr.md)
- [x] `variant="opt"` passes Q4's model tests on 4 devices; speedup vs basic recorded per case kind (2026-11-06: Mac,
  docs/models/qwen3-asr.md "Fused vs basic"; basic rows for every case ≤ 300 s on the dashboard) (2026-11-06: tests
  pass on 4 devices; missing: model-level basic vs opt speedup per case kind — only per-kernel speedups recorded, no
  `lokinfer basic` rows)
- [x] Side measurement: Mac CPU `BFMMLA` (bf16) vs `FMLAL` (f16) tile throughput, recorded (no change now):
  FMLAL 4x16 tile 793 GFLOP/s on 8 P cores vs BFMMLA 396 (docs/models/qwen3-asr.md "Q5 CPU kernels")
- [x] CPU opt kernels (`kernels/cpu/f16_fused.cpp` + `f16_sme2.cpp`, `tests/kernels/test_f16_fused_cpu.py`, all 12 ops
  of the opt contract): Mac default + slow tiers green, speedups vs basic recorded (Mac); **needs iPhone validation**
  (phone taken 2026-11-05): default tier passed once on the phone, but the slow tier, the iPhone timing table, the
  SME2-vs-NEON A/B for `kSmeMinM` and one unreproduced phone hang (`test_audio_cnn_opt[3]`, first run) are open
  (2026-11-06: no evidence yet of test_f16_fused_cpu slow tier on iPhone; qwen3-asr.md still lists all four as open)
  2026-11-06 17:10: **slow tier on the iPhone: 106 passed, 2 skipped (2:46)**, the audio_cnn cases included, no hang.
  2026-11-06 23:11: the iPhone (and a fresh Mac) kernel timing table, `bench_f16_fused_gpu.py --cpu [--iphone]`
  (qwen3-asr.md "Q5 CPU kernels"). 2026-11-07: `kSmeMinM` SME2-vs-NEON A/B done on the iPhone (one deploy per
  setting): SME2 wins 1.6-4x at every M from 5 to 128 -> kSmeMinM 16 -> 5 (qwen3-asr.md "Q5 CPU kernels")

### Q6 — Baselines (all f16, each verified before timing)
Setup + verification done 2026-11-05 (docs/baselines.md § 8, impl-notes/iphone-baselines.md Qwen3-ASR section).
Verified = greedy transcript of s10 and s30 equal to the f32 CPU reference (`R.manual_generate`). Dashboard timings
are Q7 (shared harness); only indicative timings so far.
- [x] torch eager CPU, torch.compile CPU, torch MPS, torch.compile MPS: `bench/models/bench_qwen3asr_baselines.py`
  (enc / prefill / decode@C / e2e; `--verify`); all four verified token for token. torch CPU f16 = PyTorch's generic
  path, labelled. Open: "n/a: OOM" check of the 1200 s prefill (Q7)
- [x] MLX Python (Mac GPU): `runners/qwen3asr_mlx.py`, mlx 0.32.4 + mlx-audio 0.6.4 in `<baselines>/.venv-mlx`
  (`mlx_python` set), f16 weights `<baselines>/models/qwen3-asr-mlx-f16` (sinusoid table cast too); verified
  token for token
- [x] llama.cpp b12125 (`7d516e25`, patched converter for the `-hf` layout + M-RoPE sections, BLAS off): f16 GGUF +
  mmproj; Mac CPU / Metal verified (mtmd-cli + harness Mac CLI); iPhone CPU / Metal harness `<baselines>/llamacpp-ios/`
  (xcframework with `armv8.6-a+fp16`, BLAS off) verified on the phone. Notes: llama.cpp feeds up to 12 extra padded
  audio tokens (s10 161 vs 149); its activations / norms are f32 (only weights + KV are f16)
- [x] (2026-11-06: all long cases on the dashboard, CPU e2e 300 s 221 s) llama.cpp iPhone indicative / 5 min (`s300`, `n_ctx` ≥ 6,446) runs: the 2026-11-05 attempt was SIGKILLed by
  another session's `ios_deploy.sh` watchdog (`--terminate-existing`; `ios_deploy.sh` does not take the phone lock)
  (2026-11-06: 2-30 s iPhone llama.cpp rows are on the dashboard; s300 still not run)
- [x] MLX Swift (iPhone GPU): mlx-audio-swift @ `927d4e30` (patched: f16 sinusoid table, public submodules),
  mlx-swift 0.33.0, harness `<baselines>/qwen3asr-mlx-swift/` (enc / prefill / decode / e2e separately,
  `MLX_MEMLIMIT_MB=5500 MLX_CACHE_MB=1024`), f16 weights converted on the Mac; verified token for token on the iPhone
  and the Mac CLI; indicative iPhone numbers in iphone-baselines.md
- [x] (verified 2026-11-06: perf/results.json has 14 rows each for llama.cpp Mac CPU / Mac GPU, torch MPS,
  torch.compile CPU) Mac timings left for Q7 (indicative table in baselines.md § 8.3): llama.cpp Mac CPU / Metal (harness CLI
  `<baselines>/llamacpp-ios/llamacpp_asr_mac`, `llama-bench -p T` / `-n 1 -d C-1`, CPU with `-dev none`), torch MPS
  decode / e2e (crop fix landed after its run), torch.compile CPU (its run overlapped another model job). All model
  jobs under `/tmp/lokinfer-bigmodel.lock`
- [x] (verified 2026-11-06: ref_s60 / s111 / s300 / s1200 / s1800p1-2 .json in ~/.cache/lokinfer/qwen3asr/baselines/)
  References for s60 / s111 / s300 (and the f32-reference 1200 s) for the long cases: `prep_qwen3asr.py` /
  `bench_qwen3asr_baselines.ref()` compute them on first use (bounded-memory `R.load_model(torch.float32)`)

- [x] (2026-11-05) Fixed: `scripts/ios_deploy.sh` now takes `/tmp/lokinfer-phone.lock` itself (a deploy relaunches
  LokiHost and kills any app on the phone; one did kill the llama.cpp timing runs) unless `LOKINFER_PHONE_LOCK_HELD=1`
- [x] (2026-11-06 23:00, pushed) Re-push the old iPhone baseline data (Kokoro, `other/` models) before re-running those iPhone baselines: the
  Qwen3-ASR harness install reset the shared app's `Documents/baselines/` (iphone-baselines.md has the push commands);
  the phone now holds ≈ 8.2 GB of Qwen3-ASR baseline model files (2026-11-06: no evidence of the re-push)
- [x] Big-model jobs (anything holding the 4 GB weights) run under `/tmp/lokinfer-bigmodel.lock`, one at a time
  (2026-11-05, after a 15 GB swap episode; docs/benchmarking.md)

### Q7 — lokinfer benchmarks and the dashboard
- [x] (closed 2026-11-07 with the exceptions below, documented in qwen3-asr.md "Fused vs basic") `bench/models/bench_qwen3asr.py`: `lokinfer basic` (all enc / prefill / decode cases, e2e ≤ 300 s) and
  `lokinfer` (every case incl. e2e 1200 s and 30 min on the Mac) on 4 devices; ≥ 30 runs / ≥ 2 s, ≥ 3 runs when a
  run exceeds 10 s. 2026-11-06: `lokinfer fused` done (30 cases Mac CPU / GPU, 25 iPhone CPU / GPU); `lokinfer basic`
  on the Mac for every case ≤ 300 s, CPU enc / prefill / decode 1200 s (prefill 405 s per call vs 48 s fused), GPU
  enc 1200 s. Not timed: GPU decode / prefill 1200 s (basic's GPU attention is not key-split: one dispatch over
  ~15,600 keys hits the macOS GPU timeout; a basic-kernel limit, not fixed: basic is the oracle). iPhone basic (night
  2026-11-06): every case ≤ 30 s on CPU and GPU; longer clips not timed (single-dispatch attention vs the iOS GPU time
  limit)
- [x] perfdb + `perf/results.json` meta: Qwen3-ASR-1.7B first, "f16 on every device"; `perf/index.html`: shown first,
  one column, counted in the top totals (user) (verified 2026-11-06: meta.models lists Qwen first with the f16
  description (bench/perfdb.py); index.html orders by meta, one-col for many-case models, totals over all entries)
- [x] Gap summary + per-kernel profile (30 s case, each device) in `docs/models/qwen3-asr.md` (2026-11-06: "Per-kernel
  profile, 30 s clip", all 4 devices) (2026-11-06: gap tables
  for Mac + iPhone done; missing: the per-kernel profile of the 30 s case per device)
- [x] Kokoro / GPT-2 goal guard still green (`tests/perf/test_dashboard_goals.py`) (verified 2026-11-06: passes)

### Perf (Mac, after the Q7 measurements; user, 2026-11-05: "improve more perf")
- [x] CPU large-M GEMMs on the AMX (Accelerate): `gemmOpt` converts x and W column panels f16 -> f32 (exact) on the
  pool, one multithreaded `cblas_sgemm` per panel, same f32 epilogue (Mac only; SME2 iPhones keep FMOPA). Kernel:
  1.8-2.9x (gate|up T = 2048 139 -> 47.5 ms, LM down T = 401 14.5 -> 6.5). Model, Mac CPU: enc 30 s 732 -> 420 ms,
  prefill 30 s 1772 -> 879, prefill 300 s 19.9 -> 9.5 s, e2e 30 s 5.0 -> 4.1 s (decode-bound). f16 fused CPU
  tests 98/98, Qwen CPU default tier 10/10
- [x] GPU decode GEMV: `kOptGemvGroups` 32 -> 128 (M2 Max). In-model A/B (decode C = 480): 12.74 -> 12.25 (64) ->
  12.14 ms (128); 256: 13.02. N = 2048 GEMVs had 32 threadgroups for 38 GPU cores. The kernel bench reuses its
  weights from the SLC and showed no difference: judge GEMV changes in-model (prof-lokinfer qwen3asr_decode)
- [x] CPU decode GEMV: 1 K-split task per pool thread on the Mac (was 3): o 90 -> 100 GB/s, qkv 103 -> 115, down
  102 -> 107, swiglu 102 -> 105 (microbench, distinct weights > SLC). decode 30 s 35.0 -> 33.3 ms (llama.cpp CPU
  31.7), e2e 30 s 5.0 -> 3.93 s. Tried without gain: 16 weight rows per pass (partial traffic halved), a packed
  [K/8][N][8] linear-stream layout (standalone test 97 vs 95 GB/s). CPU streaming ceiling here ~124 GB/s
- [x] CPU encoder: vectorized GELU epilogue (`erfc4` / `geluErf4` in neon_math.h, Numerical Recipes' erfcc with an
  exact-square split: rel 6.0e-7; 5.7e-7 vs the f32-argument erfc the basic kernels use; tests/unit neon_math) and a
  batched AMX audio CNN on the Mac (conv weights f32 once per call, im2col straight to f32, 4 chunks per sgemm,
  conv_out over all chunks). enc 30 s 400 -> 320 (GELU) -> 281 ms; audio_cnn 160 -> 92.5, fc1 GEMMs 121 -> 70
- [x] CPU large-M GEMMs on BNNS (`BNNSMatMul` f16 x f16 -> f32 on the AMX, f32 accumulation; deprecated API, still
  in the macOS 27 SDK; the convert + sgemm path stays as fallback): no f32 weight copy, 2.3-2.5 TF/s (qkv T = 401
  4.91 -> 2.76 ms, gate|up 14.7 -> 8.28, down 6.49 -> 3.98). prefill 30 s 866 -> 552 ms, enc 30 s 281 -> 238.
  Audio CNN on BNNS too (conv1, K = 9, on the NEON tiles: 86 vs 105 ms; 2 chunks per GEMM, A/B 1/2/4/8 = 83 /
  82 / 86 / 152 ms); conv_out always on BNNS so a chunk's output is the same bit for bit whatever the chunk count
  (test_audio_cnn_opt's exact check caught the M-dependent engine choice). enc 30 s now ~214 ms (from 400)
- [x] CPU GEMV: two column blocks for very wide W (gate|up, 24,576 columns): 103 -> 108 GB/s (4 blocks: 101). Long-
  context CPU decode attention (C = 15,600: 28.9 ms of a 62 ms step, ~62 GB/s): more key splits did not help (2/4/8/16
  tasks per thread 28.9-32.1 ms): per-key compute + memory not overlapped; open
- [x] CPU prefill attention on the AMX (Mac, T >= 64): per (kv head, 64 query rows), key tiles of 256, QKᵀ and PV as
  sgemms (8 concurrent small sgemms: 2.2 TF/s vs ~0.6 for the NEON flash path), online f32 softmax unchanged. prefill
  20 min 83.4 -> 48.3 s, 300 s 8.4 -> 6.5, 111 s 2.2 -> 1.96. All attention tests (incl. slow) pass
- [x] CPU long-context decode attention (Mac, >= 1024 keys): tasks split the keys only and feed every kv head per
  64-key tile (whole 2 KB cache rows read in order instead of 256 B head slices 2 KB apart): attention at C = 15,600
  28.9 -> 22.2 ms; decode 20 min 70.7 -> 63.8 ms, 300 s 42.2 -> 39.9. (A fused in-register V conversion: no gain.)
- [x] CPU timing noise: on 8 pool threads over 8 P cores, any other busy process (the editor's renderer) delays every
  barrier; CPU medians drift 10-15 % above p10 at times. Measured 2026-11-07 (qwen3-asr.md "CPU decode GEMV
  streaming"): 7 pool threads -10 % always (rejected); 2 K-split tasks per thread +1-2 % quiet, -7-9 % with 8 busy
  user-interactive threads (decode 30 s 40.7 -> 37.9 ms); 1-4 busy threads cost nothing (they go to the E-cores).
  Kept 1 task per thread; rule instead: record CPU rows only at a 1-min load average < 2 (+ build lock)
- [x] CPU decode vs llama.cpp CPU (8 threads too): 33.3-34.0 vs 29.8-31.7 ms. llama.cpp's f16 dot products accumulate
  partly in f16 (fewer instructions per weight); ours must accumulate in f32 (contract). 2026-11-07: not the
  accumulation but the access pattern: the M = 1 GEMV now reads 2 W rows × 64 columns per step (2 streams per core,
  16 f32 accumulators; was 8 rows × 8 columns): 104 -> 115.5 GB/s of the 124 GB/s P-core ceiling, bit-identical
  outputs; LM head 4 -> 2 rows per pass (5.6 -> 4.9 ms). In-model A/B: decode 2 s ~33.9 -> ~31.3, 30 s ~36.7 ->
  ~31.1 ms; dashboard (quiet, load 1.9) 29.9 / 30.4 ms (llama.cpp 29.8 / 31.7). Left: llama.cpp's [N, K] dot layout reads ~1-2 % faster still (needs [N, K]
  weights in every prefill path)
- Night of 2026-11-05: the dashboard's short cases (2-30 s, both devices) re-recorded with every change above, display
  asleep (the aerial wallpaper's GPU use made earlier GPU timings noisy: prefill 10 s read 64-86 ms). With the display
  off the Mac also idle-sleeps (`sleep 1`): runs paused for up to ~14 min mid-sweep (perf_counter stops, wall clock
  does not); overnight work now runs under `caffeinate -i -s`. `/tmp/lokinfer-macbench.lock` vanished once while
  held (nothing in the repo deletes it; another session?): lk-lock recreates it, but two holders could then overlap
- [x] **iPhone memory: `fc-thrashing` jetsams** (2026-11-06; addressed 2026-11-07): with the phone short of RAM (free ~0.27 GB, compressor
  ~5.6 GB of other apps), iOS evicts the 4 GB of mmapped weights and re-reads them from flash every decode step
  (~3 s/step instead of 0.1 s), then kills processes (JetsamEvent reason LokiHost, kills `fc-thrashing`). Seen on CPU
  e2e 300 s. Every observed case followed a GPU session whose 4.3 GB of GPU allocations stayed (fixed above, the
  residency trim). 2026-11-07 (memory agent; docs/models/qwen3-asr.md "Memory under pressure"):
  - [x] KV cache sized to the pass: already everywhere (bench: min(MAX_CAP, prompt + max_new rounded up to 1024);
    tests: per case; `transcribe`: prompt + max_new)
  - [x] reproduced on purpose: `bench/models/pressure_qwen3asr_iphone.py` (decode steps timed while a balloon of
    random device tensors fills RAM). CPU graph unpinned: 2.8-10.6 GB of page-ins per 20 steps from the first 0.5 GB
    of balloon, max step 2.1-2.7 s. GPU graph: no page-ins up to 3.5 GB (its weights are resident Metal buffers,
    wired while GPU work runs, not charged to the footprint)
  - [x] pressure reported to the client: MEMORY + `available` (os_proc_available_memory), `pressure` (dispatch
    memory-pressure source), `pressure_events`, `pageins`, `weights_resident` (mincore), system free / file / compressor
    / wired; `RemoteDevice.memory_check()`; the iPhone Qwen bench warns and never records a case under pressure or
    with more page-ins than the weights' size; the test harness warns at connect
  - [x] PIN_MODEL (feature "pin_model"): mlock works on iOS (3.44 GB wired, 0 page-ins under the balloon) but the
    wired pages count in phys_footprint (+3.2 GB against the ~6 GB app limit), so it trades thrashing for jetsam
    risk. Mode "gpu" (a residency set of its own + requestResidency): wired without footprint on the Mac, but on
    the iPhone (2026-11-07 18:47) charged like mlock (+3.2 GB) while stopping the page-ins as well: on iOS any pin
    costs the weights' size in the app budget (CPU e2e 300 s then peaks ~4.3 GB of ~6: fits)
  - [x] (phone) `pressure_qwen3asr_iphone.py --device cpu --pin none gpu` and test_remote.py --device=iphone on
    the final build (2026-11-07 18:47-18:49)
  - [x] (phone, 21:18) A/B `bench_qwen3asr_iphone.py --device cpu --quick --pin none / gpu`, alternating: no cost
    (gpu as fast or faster in each pair); the bench now pins its CPU graphs by default (`--pin auto`); the test
    harness doesn't (headroom). The 46 s e2e 30 s of 19:13 re-checked: 5.1-5.4 s, an artifact of the phone dropping
  - [x] (phone, 21:22-21:40) iPhone per-case table (`measure_qwen3asr_memory.py`, qwen3-asr.md "Memory per case"):
    CPU footprint ≤ 0.64 GB (e2e 300 s, golden), GPU ≤ 0.17 GB; resident up to 4.47 GB (CPU, mapped weights)
  - [x] (phone, 21:50-21:55) Qwen model tests `--device=iphone --run-slow` 56 passed + 4 skipped, test_remote.py
    `--device=iphone` 17 passed + 3 skipped, on the final build. Left: only the 1-row items below (WRITE_TENSOR
    payload) and, if ever wanted, pinning in the test harness / an app-level "pin when the budget allows" policy
  - [x] per-case memory (Mac, `measure_qwen3asr_memory.py --where mac`; qwen3-asr.md "Memory per case"): CPU
    footprint = written KV + 0.1-0.25 GB of arenas / scratch (e2e 300 s peak 0.84 GB, iPhone 0.86); GPU ≤ 0.18 GB.
    The 2048-row prefill arenas add ≤ 0.2 GB: not shrunk (≤ 4 % of the working set, prefill speed risk); the
    weights' eviction is the problem
  - [x] WRITE_TENSOR / PUT_BLOB stream payloads > 16 MiB straight into the tensor / blob file (2026-11-10; test)
- [x] iPhone CPU: re-measure kGemvTasksPerThread (was 3) + LM-head rows + kSmeMinM (2026-11-07, one deploy per
  setting, alternating, cool phone; qwen3-asr.md "CPU decode GEMV streaming" / "Q5 CPU kernels"): decode step C = 480
  tpt 1 / 2 / 3 = 48.7 / 40.8-42.5 / 49.4-50.1 ms -> 2; LM head 2 vs 4 rows 6.8 vs 7.0 ms -> 2; SME2 from M 5 (wins
  1.6-4x over the NEON tiles at every M 5-128; was 16). New kernels + final setting validated on the phone (fused CPU
  kernels + Qwen CPU model tests, slow tiers)
- [x] iPhone: re-measure the GPU tile / GEMV-group rules (2026-11-10: w12 GEMV shapes + LM head shape within noise on
  the iPhone, tensor tiles re-measured 2026-11-07; the CPU half of this item is done above)
- [x] GPU decode: rmsnorm folded into the next GEMV: new ops `rmsnorm_gemm_opt` / `rmsnorm_gemm_swiglu_opt` (CPU +
  GPU; contract doc updated). M = 1 on the GPU: one dispatch (`lk_f16o_rms_gemv`, each threadgroup normalizes the row
  with lk_f16_rmsnorm's exact sum order); else rmsnorm into a workspace output + the GEMM. Bit-identical to the
  composition (tests/kernels/test_f16_rms_gemm.py, 36 cases). Back-to-back A/B decode C = 480: 12.64 / 12.67 ->
  11.92 / 12.07 ms
- [x] GPU decode: down / qkv / o GEMVs at ~300 GB/s vs swiglu 335 and lm_head 376 (2026-11-10, w12 era: shapes,
  vector x loads, two-step loads, SLC prefetch, 1 row per simdgroup all measured in-model: none better; iPhone at the bus)
- [x] GPU prefill at short T: 64x64 steel tiles only from M >= 1024 (`kOptMin64Rows`, Mac): prefill 10 s 77.5 ->
  62.6 ms (llama.cpp Metal 68), 30 s 162 -> 145 (167), enc 30 s 56.7 -> 55.5, enc 300 s ~611 -> 540; a 2048-row
  chunk keeps 64x64 (736 vs 826 ms with 32x32). Threshold re-checked at M = 789 (prefill 60 s) with alternating runs
  (GPU timings drift ~10 % with heat between separate runs: only alternate A/B counts): 32x32 278-294 ms vs 64x64
  291-335, so 1024 stays
- [x] bench_qwen3asr.py: the KV cache is reused while big enough (it was reallocated + zeroed, 2.9 GB, whenever the
  capacity bucket changed: e2e 30 min's two passes alternate buckets)
- [x] Note: prof-lokinfer's GPU profile shows ~0.9 ms of gaps at segment boundaries that unprofiled calls don't have
  (e2e 12.74 vs kernel sum 12.5 ms): a profiling artifact (2026-11-10: prof-lokinfer overhead measures unprofiled calls
  from commit feedback instead; the iPhone mid-op budget-commit stamp loss fixed)

### Iteration speed for large models (user, 2026-11-06: "being able to iterate / bench / profile quickly over large models is important"; playbook: docs/big-models.md)
- [x] Cost of `RemoteDevice.load(CompiledModel)` when every blob is cached (Qwen3-ASR generate, measured 2026-11-06):
  build 1.5 s + .lkm write 1.1 s + sha256 1.4 s (now 8 threads: 0.2 s) + 226 HAS_BLOB round trips (now one BLOBS
  query, 2026-11-06). Split straight from the in-memory model (2026-11-06: `_lokinfer.lkm_split` = C++ `lkmSplit`:
  the skeleton + zero-copy views of the constants; no .lkm written, no 3.4 GB in-memory copy; byte-identical to the
  file's split, tests/python/test_remote.py::test_lkm_split_matches_saved_file). Left: the graph build itself (1.5 s)
- [x] prof-lokinfer on the iPhone with mutable inputs: allocate them as device tensors and profile through RUN2
  (today: a hand-written set_profile / run2 / take_profile script) (2026-11-06: collect.py's iPhone path holds every
  input >= 1 MB as a device tensor, zeroed ones never sent, and times / profiles through RUN2)
- [x] tests/conftest.py transparent remote path: keep a device-resident copy per mutable host array (re-upload only
  when the host array changed: checksum), and build the result objects without re-running the graph on the Mac
  (2026-11-06: `_mirror` per argument slot / dtype / shape, blake2b of the last synced contents, LRU <= 1 GiB; the
  local run happens once per model, to learn the outputs' devices; read-back of mutable inputs stays)
- [x] (2026-11-06) Debug builds compiled shaders at -O0, where lk_f16o_gemm_swiglu_64x64 fails pipeline creation
  ("exceeds available stack space"): build/lokinfer-serve and `--device=serve` could not run Qwen3-ASR on the GPU.
  cmake/LokiMetal.cmake: always -O3 (cache var LOKI_METAL_OPT for a one-off -O0)
- [x] (2026-11-06) One LokiHost crash failed every later test of the session (108 tests on the dead connection):
  `RemoteDevice.reconnect()` + the harness reconnects before the next test (tests/conftest.py)
- [x] (2026-11-07) `--device=iphone` sessions piled up every test's models until iOS killed LokiHost: FREE_MODEL
  message (18, "free_model"); the harness frees each test's models by id (`LOKINFER_TEST_MEMLOG=1` prints the
  executor's memory after every test)
- [x] (2026-11-06) Test fixtures leaked `lokinfer-serve` processes when a call or shutdown failed (7 piled up; the
  next runs timed out on gpu_inspect): the fixtures now kill the server in `finally`
- [x] `--quick` mode for bench_qwen3asr*.py (1 warm-up + 5 runs, never recorded) for A/B during development; the full
  decision-11 protocol only when recording (2026-11-06: `--quick` on bench_qwen3asr.py and bench_qwen3asr_iphone.py,
  3 runs for calls > 10 s, iPhone e2e one pass; refuses `--record`. Mac GPU decode 2 s + enc 5 s + e2e 5 s in 8.5 s)
- [x] Remote `clear_blobs` + blob storage report (the phone accumulates superseded weights and whole-model blobs)
  (2026-11-06: message BLOBS (17), feature "blobs": `dev.blobs()`, `dev.clear_blobs(keep=...)`,
  `dev.remove_blobs(shas)`; tests/python/test_remote.py; the phone held 1,390 blobs / 4.79 GB). Mode 3 (feature
  "blobs_query", `dev.stored_blobs(shas)`): which blobs are stored in one round trip; the split upload uses it instead
  of one HAS_BLOB per constant
- [x] iPhone benches: thermal gating per device (cool to "nominal"/"fair" before each device's sweep; today the CPU
  sweep ran at "serious" after an hour of tests) (2026-11-06: per case, not per device: `bench_qwen3asr_iphone.py
  --cool-to nominal|fair --cool-max-wait S` (default nominal, 600 s), the wait is printed and the state recorded)

### Qwen3-ASR phase 2 — GPU forward-pass performance (user's guide: `docs/model-inference-optimization-guide.txt`; started 2026-11-09)
Scope (user): GPU only (Mac first, iPhone when granted), forward-pass benchmark loops only (no E2E pipeline work, no
full-block megakernels), outputs unchanged up to f16 rounding. Every section is a hypothesis: bound its gain from the
profile first, implement, A/B, then keep or drop with a written verdict and numbers. Drop rule: an item whose
measured upper bound is < 2 % of its stage is closed with the bound written down. Process: per item research
(online + other frameworks) → short plan note → implement → review → tiered tests → A/B → docs; worklog entries
with real timestamps. Kokoro / GPT-2 guard (Goal 1) checked on the affected cases before any shared runtime /
kernel change lands.

Starting point (Mac GPU, 2026-11-06 profile, docs/models/qwen3-asr.md): enc 30 s 54.7 ms (audio_cnn 41 %, GEMMs 55 %
at 6.6–8.2 TF/s), prefill 30 s 144 ms (GEMMs ≥ 90 % at ~8 TF/s), decode 12.1 ms (GEMVs ~80 % at 270–330 GB/s, LM head
14 %, attention 5 %).

Order (first pass; then review → new items → next pass):
- [x] P0 Dev-speed protocol: test / bench tiers per change size (S: op tests of the touched kernel + `--quick` 1–3
  cases; M: + Qwen default tier; L: + slow tier + Kokoro/GPT-2 guard cases; XL: everything, once before commit);
  iPhone batched into granted windows, never waited on idle; written in docs/benchmarking.md (2026-11-09: "Iteration
  protocol" S / M / L / XL table + rules)
- [x] P1 Profiling: speed-of-light report — per kernel FLOPs + bytes from shapes, roofline % of the device peak
  (measured peak BW / TF/s per device), compute- vs memory-bound tag, "headroom ms" = time − SOL time, sorted; e2e
  vs kernel-sum gap (runtime overhead); per-dispatch GPU timestamps; GPU counters per kernel joined into the same
  report; research Apple's own guidance (WWDC Metal debugging / GPU counters, AGX occupancy, register pressure)
  - [x] (2026-11-09) speed of light per kernel (compulsory bytes, FLOPs incl. attention / audio_cnn, measured peaks
    in perf/device_peaks.json, % SOL, headroom, bound), GPU idle = e2e − busy, quiet-call filter (a noisy call had
    inflated prefill rows 28 %), console + run.json + report.html; tests/tools 55 passed (docs/profiling.md)
  - [x] (2026-11-09) per-dispatch GPU times: profile level 2 writes a counter-heap timestamp after every dispatch;
    `prof-lokinfer run --dispatch-times`; the Metal dispatches table gets total_ms per function (Mac; tests/tools)
  - [x] per-kernel GPU counters ("ncu mode"): `prof-lokinfer counters` (I2.5, 2026-11-09)
  - [x] iPhone peaks measured (in-model, 2026-11-10: 112 GB/s, 9.0 TF/s)
- [x] P2 Runtime options: one `RuntimeOptions` struct for every runtime knob now in env vars (replay, in-flight,
  early commit, work budget, GEMM flavour / tile, ...), Python + C++ API + per-model/device JSON config, used by the
  benches (2026-11-09: `settings` map, env > setting > default, validated keys; compile / load / set_options /
  RemoteDevice.load (feature `runtime_options`); models/qwen3_asr/runtime_options.json read by both Qwen benches and
  prof targets; tests: C++ [options], tests/python/test_runtime_options.py (incl. remote), docs/runtime.md. CPU knobs
  stay env-only. The phone's LokiHost needs a redeploy for remote options)
- [x] P3 Runtime overhead audit (encode time, single thread): measure CPU encode µs per dispatch / per call for each
  Qwen stage; cache per-kernel work (arg tables, pipelines, params) across calls; then encode strategies (commit
  every N, multi-thread encoding into several command buffers) — only if P3's measurement shows encode on the
  critical path
  - [x] (2026-11-09) `prof-lokinfer overhead` (command-buffer GPU times from commit feedback: full-speed calls;
    start / busy / gaps / tail, residency commits, alternating --ab variants). Decode C=480 idle 0.7–1.1 ms per call
    (5–8 %): encode itself 0.43 ms, overlapped; gaps after the 2-kernel early commit -> `gpu.commit_growth` 4,
    default on macOS (GPT-2 decode −3 to −7 %, Qwen decode −2.8 %, GPT-2 prefill −3 %, Kokoro −2 %); small inputs
    copied instead of wrapped (1 -> 0 residency commits per decode call)
  - [x] (2026-11-10: start 0.12 + tail 0.08 ms of a 9.8 ms decode call = 2 %; hiding it needs the next step enqueued
    before reading the token = phase 3's device-side argmax pipelining) start latency: commit -> GPU start ~0.2 ms on Qwen decode vs ~0.08 on MNIST (not the residency set, not
    DVFS); only pipelined decode (phase 3) hides it fully
  - [x] iPhone: commit growth A/B: no effect (33.58 vs 33.56 ms), stays off on iOS (I2.8)
  - [x] (verdict) multi-threaded encoding: not needed for Qwen (encode 0.43 ms of a 12 ms GPU-bound call, overlapped);
    revisit only for a CPU-bound model
- [x] P4 Replay (ICB) deep-dive on decode (≈200 dispatches): re-measure, research others' ICB results (MLX, llama.cpp,
  Apple forums), per-command GPU cost, barriers vs ICB ranges; verdict with numbers (2026-11-09, `prof-lokinfer overhead`, alternating: Qwen decode C=480 replay 15.66 ms vs the
  same single command buffer without it 15.42 vs the default (commit growth) 14.64; replay's GPU busy +7 % (14.99 vs
  13.98 ms) for −0.8 ms of idle; GPT-2 decode 2.31 / 2.33 / 2.23; MNIST B=1 0.211 / 0.191 / 0.188. Same root cause as
  2026-11-02 (each indirect command costs ~1 µs more GPU time); research found no published counter-evidence. Stays
  opt-in; commit growth is the better answer to the same CPU-encode problem)
- [x] P5 Concurrent dispatch audit: barriers per Qwen call, which are false (byte ranges overlap but data doesn't),
  op reordering to overlap independent small kernels (e.g. q/k norm, KV write, decode attention combine)
  - [x] (2026-11-09) barriers per call (gpu_counts, overhead tool): decode 195 / 200 dispatches, prefill 223 / 228,
    enc 179 / 184, GPT-2 decode 82 / 86: every dispatch but each command buffer's first waits on the previous one —
    the chain is strictly serial, nothing to overlap as the graph stands (~1 µs drain per dependent dispatch, ~0.2 ms
    per decode step: fewer kernels is the lever, P11)
  - [x] (2026-11-10: built + measured, no gain: +0.6 to +3.2 % in-model although SLC-warm GEMVs are 20-60 % faster in
    isolation; removed) DRAM-idle overlap: prefetch the next GEMV's weights into the 48 MB SLC concurrently with the low-bandwidth
    attention / qknorm kernels (~21 µs per layer at ~94 GB/s); bound ~0.4 ms per decode step. Needs a quiet GPU
- [x] P6 Graph breaks / init hoisting / copies audit of the 3 Qwen graphs (syncs, dim.read, ops that belong in init,
  copies of inputs / outputs / KV) (2026-11-09, decode final IR: init = the external weights only, no kernel left in
  exec that belongs in init; exec = one gpu_only mem.plan, a no-op cpu_to_gpu sync of the audio rows, the logits
  output + one gpu_to_cpu sync at the end; no dim.read, no CPU kernel: one GPU segment, no graph break, no copies
  (inputs wrapped, KV mutable in place). Small waste: each rmsnorm+GEMM's unused [T, K] workspace is planned in the
  arena (4 KB per op at T = 1) — P12 scratch buffers)
- [x] P7 Decode GEMV bandwidth (the biggest lever): bytes moved vs ideal per GEMV, weight packing (interleaved /
  tiled layouts for coalesced 16-B loads, done at init), whole-MLP fusion for decode (rmsnorm + gate/up + SwiGLU +
  down), LM head; target ≥ 90 % of measured peak BW
  - [x] (2026-11-09) [N, K] weights (HF layout) + new GEMV kernels + transposed SwiGLU GEMMs: built, 165 kernel tests,
    logits match; microbench +5–15 % GB/s per shape, but in-model decode only −2.6 % (separate rmsnorm) and prefill
    +2 %: not the default (`lm_weights="nk"` opt-in). Lesson: the rmsnorm-prologue GEMVs need few, big threadgroups;
    a microbench without the prologue missed it
  - [x] GEMV shape per op (in-model A/B on Mac + iPhone 2026-11-09 / 10: defaults best), LM head (w12, 99 % SOL);
    whole-MLP decode fusion bounded by the dispatch-removal results (0 % twice): not built
- [x] P8 Prefill / encoder GEMM efficiency: steel 7–8 TF/s vs MPS 8.75 vs peak; tiles per shape, autotuning infra
  (per shape / device, results stored in the config), weight packing for GEMM, MLP fusion for prefill (dual-GEMM is
  already there: gate|up + SwiGLU), shader compile options / function constants
  - [x] (2026-11-09) tuning infra: steel tile variants (f16.steel_small / f16.steel_big, 8 tiles x 4 kernels, 64 tests)
    + `prof-lokinfer tune` (grid of settings, alternating in one process, ranked, prints the runtime_options entry)
  - [x] (2026-11-09) tile sweep (8 tiles, prefill 30 s) then head-to-head (8 rounds) on prefill 10 / 30 s and enc
    10 / 30 s: the default 32x32x32 wins everywhere (32x64x32 +0.6 to +5.1 %; MLX's 64x64x16 +6 %). No change; the
    steel GEMMs are at 7–8 TF/s of ~10 achievable: the remaining gap is in the MMA loop itself (MPS 8.2–8.75)
  - [x] (2026-11-09) MPS f16 vs our steel on the prefill 30 s shapes (M = 401): ours is faster on every shape (incl.
    the fused rmsnorm / epilogues): gate|up 7.51 vs MPS 6.83 / 7.14 (nn / nt) TF/s, down 7.33 vs 6.46 / 6.69, qkv 7.43
    vs 6.69 / 6.81, o 7.12 vs 6.44 / 6.66; encoder qkv 383 x 1024 x 4096 MPS 6.92 / 7.14. MPS is not a path; prefill
    GEMMs are near the practical limit for M ≈ 400 (the 10 TF/s "achievable" peak overstates their headroom)
  - [x] audio_cnn's conv GEMMs: implicit GEMM bounded at ~0.5 % of the encoder after the im2col change (I2.3);
    batch / tile tunes measured (f16.cnn_batch, steel tiles): defaults best
- [x] P9 audio_cnn (41 % of the encoder): SOL analysis, im2col avoidance (implicit GEMM), conv fusion
  - [x] (2026-11-09) per-dispatch GPU times (`prof-lokinfer run --dispatch-times`, profile level 2) split it: conv2 +
    conv3 GEMMs 15.4 ms (8 TF/s), conv1 3.8 ms for 0.8 GFLOP (one output channel per thread, 9 broadcast reads,
    2-byte writes), im2col 2.0 ms. New lk_f16o_conv1x8 (8 channels per thread, vector writes): conv1 1.25 ms; enc 30 s
    55.4 -> 52.8 ms (−4.7 %); audio_cnn tests 15 passed
  - [x] (2026-11-10) implicit-GEMM conv bounded (im2col 1.18 ms now, net ~0.3 ms); conv1 1.77 ms of enc 30 s: without
    GELU 1.08-1.21 ms (precise erf GELU ~0.6 ms; a cheaper GELU would change numerics kept precise on purpose), the
    rest ~4x the 0.25 ms write bound; total upside <= ~1 ms (2 % of the encoder): not pursued
- [x] P10 (2026-11-10 verdict) the [layer][K/V][pos][kv_heads x HD] layout already streams 256 B per key per kv head
  (decode attention at 289 GB/s = 77 % at C = 15600; more keys in flight / more splits measured worse); paged / blocked
  layouts serve multi-sequence batching (not this single-stream use); the remaining lever is fewer KV bytes (8-bit KV:
  lossy, needs a precision decision) and the qknorm fusion is bounded at <= 1.5 % (I2.4). KV cache layout + attention fusion (qknorm + RoPE + KV write + attention): research paged / blocked
  layouts (vLLM, FlashInfer, MLX, llama.cpp), decide by measurement (attention is 2–5 % today: long contexts first)
  - [x] (2026-11-09) decode key-split size (f16.attn_keys_per_split 32 / 64 / 128 / 256 at C = 480 / 4096 / 15600):
    differences within ±3 % noise and not consistent between runs; default 256 kept. MLX's sdpa_vector design (2-pass
    split, duplication-free GQA) = ours
- [x] P11 (2026-11-10: audit docs/impl-notes/phase2-fusion-and-io-audit.md; its candidates tested in-model: I2.4 bound, I2.11, im2col / layernorm kept, P5 removed) Fuse more kernels: list adjacent-kernel pairs from the IR (output / input / horizontal fusion), compare with
  llama.cpp Metal / MLX kernel lists for the same model
- [x] P12 Compiler features: scratch buffers visible to the planner (audio_cnn, decode attention partials), multi
  entry-point graphs (one init, shared weights, shared arena planning), buffer padding / alignment requirements per
  op — each with unit + E2E tests, kept if they help (memory or speed)
  - [x] (2026-11-09) scratch buffers: `kernel_op(scratch=k)`, structural `{scratch = k}`, verifier rule, lit tests;
    first users rmsnorm_gemm[_swiglu]_nk_opt (docs/compiler.md "Scratch buffers")
  - [x] (2026-11-10: decode attention partials -> scratch result done, timings unchanged, 7.6 MB of private buffers
    gone; audio_cnn stays private by decision: the arena is grow-only like the private buffer (no memory saved) and a
    compile-time size must assume the larger per-device batch (8, macOS) -> +44 MB on the iPhone (batch 4)) convert audio_cnn_opt / decode attention partials (no speed / memory gain for Qwen: cleanliness, removes the
    hidden commit + wait on growth)
  - [x] multi entry-point graphs (one init, shared weights, shared arena planning): built 2026-11-09 (I2.6)
  - [x] buffer padding / alignment requirements per op (measured, I2.7: not needed for current models)
- [x] P13 Memory planning audit: hand-computed minimum vs planned / measured per stage, fragmentation, fixes
  (2026-11-09, Mac GPU profiles: decode plan 0.02 MiB; prefill 30 s 9.4 MiB planned vs a 7.83 MiB lower bound (peak of
  live activations: h, qkv, att, mlp [T, 6144], workspaces at T = 401) = 83 % efficient, arena 15 MiB after the pool's
  size-class rounding; encoder 30 s 5.25 MiB planned at 100 %, arena 14 MiB. Activations are < 1 % of the 2.8 GB of
  LM weights; the biggest non-weight allocation is audio_cnn's private 86 MB scratch (8 chunks x 10.7 MB). Nothing worth
  fixing in the planner for Qwen; candidates: audio_cnn scratch to the planner (P12) or a smaller CNN batch)
- [x] P14 (2026-11-10: audit docs/impl-notes/phase2-fusion-and-io-audit.md; findings #1-#5 each A/B'd: im2col v8 + layernorm v4 kept, w12 x vector loads neutral, decode attention UN = 8 and prefill pairs worse, rmsnorm reverted) Kernel I/O static specs: scalar vs vector loads, index math (div / mod) in the fused kernels (AIR dump)
- [x] P15 (2026-11-11: closed with I2.2) Lossless weight compression for decode (bandwidth-bound): entropy of f16 weights, decode cost in the GEMV;
  expected negative for f16 (5-bit exponent), bounded experiment
  - [x] (2026-11-09) analysis: Qwen's f16 LM weights are bf16-origin: exponent <= 15 (4 bits) everywhere, low 3
    mantissa bits zero except 0.12 % (subnormals) -> 12-bit planes (hi byte + lo nibble; 3-op unpack) exact for 99.88 %,
    lossless with an exact correction list (~3 per row). Microbench bit-exact; under GPU contention already -12 to -20 %
    on qkv / gate|up / down (o slower: look at it). My "expected negative" was wrong for bf16-origin checkpoints
  - [x] (2026-11-09) production path: w12 GEMVs (decode −15.5 %), 12-bit steel GEMM, unpack kernel, "w12u" one-layer-
    ahead unpack; prefill +5–20 % without an f16 copy -> opt-in, not the default (user: no weight duplication).
    docs/kernels/gemm.md "12-bit weights"
  - [~] (2026-11-10: iPhone tensor-op direct GEMM up to 112 rows; the standalone unpack is bandwidth-bound (iPhone 4.9 GB
    in 41 ms ~ the bus), so a cheaper unpack ALU would not speed it) a dequantizing GEMM that costs ~nothing at M = 100–2048 (cheaper unpack: 2 weights per 32-bit op; unpack
    amortized over 64+ rows of A; look at MLX's qmm loaders) -> then w12 as the default (decode −15 %, memory −0.8 GB)
    - Search online first: dequantizing GEMMs at M = 100-2048 on Apple GPUs: MLX qmm / quantized.metal (loaders that dequantize per tile), llama.cpp mul_mm.metal dequant-in-loader for Q8/Q4, Marlin / Machete / FLUTE / LUT-GEMM papers and source (Nvidia mixed-input GEMMs), CUTLASS mixed-input GEMM docs, posts on Metal simdgroup / tensor-op GEMMs, issues on MLX quantized prefill speed
  - [x] iPhone (105 GB/s: likely a larger decode win; prefill would need the tensor-op path): decode −20 %, e2e −17 to −20 %, default (I2.8)
- [x] P16 Double buffering: verdict note (in-flight segments already cover independent iterations; decode needs
  device-side argmax = phase 3 E2E) (2026-11-09: measured what it would hide: a synchronous decode call's GPU start
  latency 0.15–0.35 ms + tail 0.1 ms (prof-lokinfer overhead). For N independent forward passes the two in-flight
  command buffers already overlap encode and GPU work; for autoregressive decode step N+1 needs token N, so hiding the
  start / tail needs the argmax on the device and the next step enqueued before the read-back: phase 3 (E2E), not a
  forward-pass optimization. Benchmarks keep timing synchronous calls, like the baselines)
- [x] P17 iPhone pass when granted: port / re-tune the Mac winners (GEMV tiles, configs), record rows
  - [x] w12 on the iPhone (default since 2026-11-09 evening; e2e −17 to −20 %, see I2.8). Tensor-op GEMM fed from
    12-bit tiles built 2026-11-10 (I2.17): used up to 112 rows; the unpack (41 ms of prefill 30 s) remains above
  - [x] commit growth A/B on iOS: no effect, stays off (2026-11-09). `overhead` through the remote executor built
    (2026-11-10, CB_TIMES): iPhone decode idle 0.53 ms of 25.3 (2 %)
  - [x] [N, K] weights: tensor-op transposed SwiGLU tested on the phone (2026-11-10, 33 passed); iPhone peaks measured
- [x] P18 Review pass: everything above, new items, next iteration (first review 2026-11-09 ~14:45, Mac GPU, after
  iteration 1: decode C=480 ~11.5 ms (commit growth), prefill 30 s ~168 ms, enc 30 s 52.8 (conv1x8), prefill 300 s
  (one 2048-row chunk) 740 ms. Speed-of-light map now: prefill / encoder GEMMs 7.1–7.9 TF/s and faster than MPS (near
  the practical limit); decode GEMVs 74–86 % of 375 GB/s; LM head 98 %; attention prefill 4.9 TF/s = 13 % of a 2048-row
  chunk. Iteration 2 below, ranked by measured bound)

#### Iteration 2 (review 2026-11-09)
- [x] I2.1 Prefill attention (flash, causal; closed 2026-11-11 by I3.6: lko_flash2 past 2048 keys on the Mac): 4.9 TF/s vs GEMMs 7.9; 13 % of prefill 300 s (bound ~50 ms of 740),
  3 % of prefill 30 s. Read MLX's steel attention / FlashAttention-2 tricks (causal block skipping, larger K tiles,
  exp2, fewer rescales), A/B on T = 2048 pos 0 and T = 401
  - [x] (2026-11-09, kernel bench, per layer, baseline T = 2048 pos 0 / T = 401 pos 3517 / T = 2048 pos 13570 =
    3.74 / 2.67 / 46.6 ms): Q as half fragments (scale on S) 3.76–3.80 / 2.68–2.71 / 46.8 (no gain: the MMA operand
    type isn't the limit); 16 query rows per simdgroup (RB = 2) 5.8 / 5.8 / 74.5 (register spills); MLX-style phased
    K / V in one buffer with 64-key tiles 4.8 / 3.6 / 70 (more S fragments + 2 extra barriers per tile). Kept: the
    32-key, 8-row kernel (lko_flash is now templated on RB for later tries; the phased variant was reverted). At long contexts this is
    big: one 2048-row chunk at pos 13570 spends ~1.3 s of attention vs ~0.65 s of GEMMs
  - [x] (2026-11-09) counters (`prof-lokinfer counters "attention_gqa prefill T=2048 pos=0"`): ALU limiter 74 %, F32
    utilization 56 % (GEMM: 85 %), compute occupancy 12 % (GEMM: 36 %): register-bound occupancy (16 float Q + 16 float
    O fragments per simdgroup at HD = 128) leaves latency unhidden
  - [x] (2026-11-09) MLX's head-dim split (`lk_f16o_attn_gqa_split_hd128`, setting f16.attn_hd_split = 1; 8 simdgroups
    = 4 blocks x 2 halves, partial S exchanged through threadgroup memory): correct (attention tests pass with it on)
    but slower on the M2 Max: pos 13570 50.1 vs 45.6 ms, T = 401 2.72 vs 2.64 (the S exchange + extra barrier cost
    more than the occupancy gains). Kept opt-in (default off) for an iPhone A/B (different register budget)
  - [x] (2026-11-10) K transposed on load: neutral (reverted). q-head pairs sharing K / V tiles: +1.3 % (off). Mac
    ideas exhausted for now; at long contexts attention still dominates prefill (pos 13570: ~1.3 s vs ~0.65 s of GEMMs
    per chunk): next would be a Mac flash kernel with 16-row fragments / larger K tiles modeled on the iPhone's
    tensor-op kernel structure (simdgroup_matrix instead of matmul2d) — tried 2026-11-10 in its simplest form (K / V
    fragments straight from device memory, no staging): prefill 300 s ~2x slower; staging is essential on the M2
- [x] I2.2 (closed 2026-11-11 by the f16.w12_path sweeps: per row count the best of direct / tensor / shared / unpack is known; shared never wins) Dequantizing GEMM for w12 (unlocks decode −15 %, LM weights −0.8 GB)
  - [x] (2026-11-09) diagnosis (gate|up GEMM, M = 401, ms; f16 [N, K] 2.62): direct w12 4.07; without the in-loader
    corrections 3.34 (BK 64: 3.17); without the unpack ALU too ~3.0. Standalone B-tile loader microbench (scratchpad
    w12i/loader.mm): loading 12-bit tiles is FASTER than f16 in isolation (split planes 1.18–1.24 ms, interleaved
    1.18–1.21, f16 1.68–1.73: fewer bytes), so the layout is not the problem; inside the GEMM the corrections cost
    ~0.7 ms, the unpack ~0.3, the rest ~0.4 (register pressure suspected). Even corrections-free it stays behind
    unpack + f16 GEMM (2.82)
  - (2026-11-09) the custom loop alone costs +5.7 % vs steel (I2.3), so most of the w12 GEMM's gap is the 12-bit loader
    inside the GEMM (corrections + unpack + registers), not the loop
  - [x] (2026-11-10) in-model: the unpack is 10.3 ms of prefill 10 s (all of w12's prefill cost); the direct GEMM wins
    only at T ~ 50 in one regime and loses in another (+2.7 %), loses at T >= 90: threshold stays 32. (2026-11-11)
    corrections after the K loop: direct −10..−15 % everywhere, wins up to ~50 rows (Mac tuned rule rows<=50, prefill
    2 s −10.5 % GPU busy); still behind unpack + f16 at 64+ rows (+3..+25 %). Closed (2026-11-11): 2-weights-per-op
    unpack (no gain, reverted), 64x32 direct tiles (`f16.w12_tile_small`, +14..+34 % at 64-401 rows): every direct
    variant measured; above ~64 rows unpack + f16 is the structural best on the Mac
- [x] I2.3 Implicit-GEMM convs in audio_cnn (im2col 1.9 ms of enc 30 s, −3.6 %) (2026-11-09, bounded, not built: a
  custom K loop around steel's loaders + MMA (the structure an implicit conv needs) measured 2.44 vs steel's own 2.30
  ms on [401 x 2048] @ [12288 x 2048]^T (+5.7 %: per-iteration aligned/safe branches, no swizzle); on the 15.4 ms of
  conv GEMMs that costs ~1 ms against the 1.9 ms of im2col saved: net ~1 % of the encoder. Revisit with a loop that
  matches steel's templated gemm_loop)
- [x] I2.9 w12 decode GEMVs (2026-11-09): step = 2.73 GB in 10.4 ms = 263 GB/s (gate|up 292, o / down 280, qkv +
  rms 236, LM head 358). Tile shapes in-model: 4x2 stays (8x2 +2 %, 4x4 +9 %). Two steps per iteration with loads
  first: microbench −21 % / −37 % on qkv / o, but in-model +6 % (all) / +1 % (non-SwiGLU only): reverted. Remaining
  idea: qkv's separate rms dispatch (fused rms off: it made decode slower when measured, P-section)
- [x] I2.10 Tied embedding / LM head in w12 (2026-11-09 ~21:10; the head was 23 % of a decode step's bytes): fold
  embed.w12.*, ops embedding_w12_opt / lm_head_last_w12_opt (tests: bit-exact gather, f32-dot bound, Mac 106 + iPhone
  36 w12 tests, Qwen GPU model tests 56 passed). iPhone decode −6.3 %, e2e −4.2 / −4.3 % (5 / 30 s); Mac head 1.70 ->
  1.26 ms, e2e 5 s −3 %. Default with w12; A/B `--lm-weights w12-f16head`
- [x] I2.11 Decode dispatch overhead (2026-11-09 ~21:30): per-dispatch GPU times work again (profile level 2 asked
  for > 4096 timestamps, Metal's counter-heap maximum: the whole profile came back without GPU times; clamped).
  Decode C = 480 (serialized level 2): 57 rmsnorm dispatches 0.57 ms, attention decode 0.46 + combine 0.58 ms. Fused
  rmsnorm in the w12 GEMVs, two barrier-free designs (per-simdgroup pre-pass: +3.7 %; dot(g x, w) scaled by r after
  the loop: +2.8 %): the redundant x / g reads per simdgroup cost more than the separate dispatch. Separate rmsnorm
  stays default; the opt-in fused kernel is now the scale-after version. Open: the combine dispatch (always
  dispatched, even for one split)
- [x] iPhone intermittent GPU watchdog timeout deep into long device test sessions (fixed 2026-11-10 14:45): the Qwen
  test fixture never freed its RUN2-loaded generate graph -> w12 + kn graphs resident together (~7.5 GB, critical
  pressure); freed at teardown, peak 4.4 GB, 56 passed
- [x] iPhone GPU e2e 111 / 300 s rows re-recorded (2026-11-10: 13.67 / 38.57 s)
- [x] (closed 2026-11-11: not seen again) Watch: tests/tools/test_prof_runtime.py's lokinfer-serve fixture errored once in a full run (3 setup errors,
  2026-11-10 18:26), not reproduced in 4 reruns nor in 3 full tiers since (2026-11-11); if it repeats, capture the
  RemoteError text (free_port race?)
- [x] iPhone prefill attention on tensor ops (2026-11-10, lk_f16t_attn_gqa_nax, default on Apple10+): prefill 300 s
  −8.1 %, 30 s −1.8 % (first version). [x] (2026-11-11) tuned: f16.attn_tensor_sg 2 / 4 / 8 x
  attn_tensor_kb 32 / 64 on prefill 300 s and 30 s: the defaults (4, 32) best (64-key blocks +8.5 % at 300 s)
- [x] prof-lokinfer on iPhone prefill: gemm_add_w12 showed 34 TF/s: the work-budget commit dropped the op's end stamp
  (fixed 2026-11-10 in GpuContext::addWork; test)
- [x] P1 iPhone peaks measured in-model (perf/device_peaks.json: 112 GB/s, 9.0 TF/s)
#### Iteration 3 (review 2026-11-10 ~18:30)
SOL now: Mac enc 30 s 73 %, prefill 30 s 75 %, decode C = 480 77 %; iPhone enc 82 %, prefill 73 %, decode 96 % (the
bus). Remaining headroom: Mac decode qkv path (65 % SOL, 0.5 ms) + decode attention (latency, 0.43 ms), Mac / iPhone
audio_cnn (~5 ms each), iPhone prefill unpack above 112 rows (41 ms of prefill 30 s), Mac long-context attention.
- [x] I3.4 Autotuning infrastructure (2026-11-11, user request; docs/autotuning.md): tune rules (per-shape settings),
  lokinfer.tune (strategies + pruning + budget + rule synthesis + results log), prof-lokinfer autotune. First use:
  f16.w12_path sweeps on Mac + iPhone (iPhone rule written to the tuned settings; shared-tile kernel never wins)
- [x] I3.5 Re-tune existing hand-picked settings with the tuner where shapes vary (2026-11-11: decode split size Mac
  no change / iPhone `keys<=4096:0; *:512` (−0.9 % at 6000); iPhone tensor tile per prefill length: no change; w12 path
  rules); CNN batch per clip length (explicit sweeps): Mac 8 / iPhone 4 stay; Mac steel tiles: skipped by expected
  value (8-tile sweep + head-to-heads 2026-11-09 found the default best on every Qwen shape); GEMV shapes per op: done
  (I3.3); 7 decode settings (Mac, thorough local search + explicit confirm at C = 480 / 4000): defaults win (the
  search's walk chased noise -> tuner fixed: move only on a clear win, one final alternating confirm run); LM-layer
  GEMM path / steel tile at 44..401 rows incl. 5 new small-M tiles: default wins
- [x] I3.6 MLX-derived prefill attention variants (2026-11-11, `lko_flash2`, f16.attn_flash2, a rule on keys): 16-key
  tiles −4 to −11 % on attention alone at long context; whole model at <= 2048 keys within +-1 %; prefill 1200 s
  (alternating processes, 4 pairs) −0.3 / −4.7 / −4.8 / −3.8 % -> Mac tuned setting `keys<=2048:off; *:bk16_q0_f0`
  (long-tier model tests pass with it). I2.1's long-context part addressed this way
#### Iteration 4 (guide audit 2026-11-11: docs/impl-notes/phase2-guide-audit.md)

Standing rules (not todo items; in CLAUDE.md): re-read the whole guide before every step; close an item only when the
guide's method for it was followed. Process items:
- [x] I4.0c (iteration 4 audit 2026-11-13: every guide section now has a filled section in docs/model-inference-optimization-guide-details.txt with what was measured; gaps found and done today: lossless KV (I4.25), encode-time table (I4.26), profiler FLOPs bug (I4.27), device standing (I4.28), MFA / MLX reference (I4.7, I4.29), SME2 bound (I4.9); open = user decisions only: I4.30 f16 accumulators, I4.0e / I3.9 discussions, I3.10 snapshot (git), I3.8 night re-record) End of every iteration: audit against the whole guide (like phase2-guide-audit.md), not against this list;
  turn every gap into a new item
  - Search online first: n/a (process rule)
- [x] I4.0d (2026-11-13: every verdict-closed item now has a measurement: P4 / I4.16 replay, P5 + SLC prefetch, P8 / I4.3 / I4.3b shader options, P10 + head-major A/B (I4.25), P11 / I2.4 / I4.4 bounds, MLP bounds; nothing reopened) Re-check every phase-2 item closed on a verdict only (P4 replay, P5 concurrent dispatch, P8 shader
  options, P10 KV layouts, P11 fusion, I2.4 qknorm fusion, MLP fusion...): reopen those whose guide method was not
  followed
  - Search online first: for each reopened item, the sources named by its guide section
- [x] I4.0e (closed 2026-11-13, user: "decide yourself"; every ranked recommendation of the 3 reports was tried or
  settled: dequant report #2 register prefetch = I4.24 lost in-model, #3 MLX staged port on the iPhone 1.7-3.1x slower,
  #4 w12u on the iPhone +2-10 %, #6 stop rule followed (no persistent f16 copy: +0.8 GB for <= 8 %), #1 single-plane
  layout + #5 shift-light unpack = the deferred "merge the 12-bit planes" item; small-M report #0 measured (I4.11 /
  I4.13) -> split SwiGLU built; iPhone CPU report #2 = I4.8 (sgemm rule, BNNS 3x slower), #1 pre-pack killed by the
  I4.9 no-zip bound, #3 E-cluster SME and #4 KleidiAI not pursued (CPU = lowest priority; MpGEMM measured KleidiAI
  below Accelerate on M4)) Discuss the 3 research reports on the llama.cpp lead (dequantizing GEMMs, small-M GEMMs on Apple GPUs,
  iPhone CPU f16 GEMMs) before applying anything
  - Search online first: done by the 3 agents (docs/impl-notes/research-dequant-gemm-prefill.md,
    research-small-m-gemm-apple.md, research-iphone-cpu-f16-gemm.md)

- [x] I4.8 iPhone CPU prefill GEMMs (research: docs/impl-notes/research-iphone-cpu-f16-gemm.md; per-step search:
  Accelerate sgemm on SME ~1.8 TF/s per core, scalable.uni-jena.de; MpGEMM arXiv 2512.21473): new setting
  f16.cpu_gemm (sme / amx / sgemm, or a rule on rows; Accelerate path now compiled on iOS). iPhone CPU, whole model:
  sme wins prefill 2 / 5 s (sgemm +58 / +18 %), sgemm wins 10 / 30 s (−10.5 / −23.6 %: 488 / 1139 ms vs llama.cpp
  482 / 1218); BNNS on iOS 3x slower. iphone-cpu tuned setting `rows<=120:sme; *:sgemm`. Mac CPU model tests (forced
  sgemm) 28 passed. Left: re-record the iPhone CPU prefill rows; why our SME2 kernel loses at >= 149 rows (the
  report's in-loop zips) is item I4.9
- [x] I4.10 Split-K for small steel grids (research: MLX matmul.cpp split-K rule + steel_gemm_splitk, MLX #3017 / #3584,
  AMD low-latency GEMM post): lk_f16o_gemm_sk_nt + lk_f16o_sk_reduce, setting f16.steel_splitk (target threadgroups;
  w12 tests 60 passed incl. a split shape). Mac prefill 5 / 10 / 30 s GPU busy: target 512 −2.1 / −1.1 / −1.2 % in
  the sweep, then 0.0 / +1.1 % in a 12-round confirm -> no gain, stays off (opt-in)
- [x] I4.11 llama.cpp's real per-op times on our model (test-backend-ops perf on test-export-graph-ops of the Qwen3-ASR
  GGUF at T = 50 / 149): per layer 1105 / 2230 us (4.0 / 6.7 TF/s) vs ours 1640 / 2960 (layer workload); but
  test-backend-ops repeats one op (its weights stay in the 48 MB SLC), so per-op numbers are optimistic. Port of
  kernel_mul_mm's structure (lk_f16o_mm_nt, f16.mm_nt = llama; 64x32 tile, blocked transposed weights in TG
  memory, half x half MMA, clamped rows; w12 tests 30 passed): +3.8 / +0.7 % vs our steel at 50 / 149 rows (after
  unrolling its register-array loops; +9.6 % before) -> the kernel structure is not the gap; opt-in. Next
  hypothesis: llama.cpp's concurrent dispatch (separate Q / K / V and gate / up GEMMs overlapping) -> I4.12
- [x] I4.13 Where llama.cpp's prefill 2 s lead really is (2026-11-11): its own toggles (GGML_METAL_CONCURRENCY_DISABLE /
  FUSION_DISABLE, ggml-metal-context.m) on its prefill 2 s: 33.7 -> 37.8-38.1 ms without concurrency (+12 %), 35.1-35.6
  without fusion (+5 %): its concurrency overlaps its separate Q / K / V and gate / up GEMMs (ours are fused already).
  Our per-kernel profile at T = 50 vs its per-op times x 28: qkv + o + down 19.3 vs 19.3 ms (equal); gate|up SwiGLU
  18.3 vs 11.9 ms (its plain GEMMs + SWIGLU op) -> f16.swiglu_split (one plain direct GEMM over the 2N rows with float
  output + lk_f16o_swiglu_rows, same single rounding; w12 tests 566 passed, Qwen GPU model tests 56 passed): LM
  layer 33 / 50 rows −6.4 / −5.6 %, prefill 2 s GPU busy 41.5 -> 39.7 ms (−4.2 %). On the unpack path too (the
  split-K kernel with one split = a float-output steel GEMM, into the shared buffer; tests 150 passed): 83 / 149 rows
  +1.0 / −0.7 % (enough threadgroups there) -> mac-gpu `rows<=50:split; *:fused`. iPhone direct path (<= 16 rows): −2.1 / −1.9 % at 8 / 16 rows, on-device
  bit-identical -> iphone-gpu `rows<=16:split; *:fused`
- [x] I4.12 (answered by I4.13: llama.cpp's concurrency overlaps its unfused GEMMs; ours are fused) Concurrent dispatch for small-M prefill: how llama.cpp's Metal backend overlaps independent ops, and
  whether splitting / overlapping our GEMMs at M <= 150 fills the GPU better
  - Search online first: ggml-metal concurrency (n_cb, MTLDispatchTypeConcurrent, ggml_metal_graph_optimize /
    mem-range checks), llama.cpp PRs on Metal concurrency, Apple docs on concurrent compute encoders
- [x] I4.14 MLX's staged quantized-matmul structure for iPhone 12-bit prefill (research: MLX quantized_nax.h
  qmm_t_nax_staged_impl; docs/impl-notes/research-dequant-gemm-prefill.md #3): lk_f16t_gemm_w12st_nax (128 threads, 4 x
  16 rows, BN 64, BK 64, next-step weights + A prefetched into registers before the MMAs, double-buffered padded tile,
  half4 tile reads, one barrier per step; f16.w12_path choice "staged"); on-device outputs within one f16 rounding.
  iPhone LM layer sweep 64..2048 rows: staged +64 to +215 % vs the best (unpack above 112 rows, tensor up to 112) ->
  not used (16-row-per-simdgroup fragments are the slow part on this GPU, as the 2026-11-10 tile notes found); the
  sweep re-derived today's iPhone rule `rows<=112:tensor; *:unpack`
- [x] I4.15 w12u on the iPhone (research report #4: the next layer's unpack overlapping this layer's GEMM, plausible
  on the tensor units): bench_qwen3asr_iphone --quick, 2 alternating passes: prefill 10 s 101.4 -> 110.8-111.8 ms
  (+9-10 %), 30 s 183.5 -> 186.7-187.1 (+2 %) -> no. The iPhone 12-bit prefill above 112 rows stays unpack + f16
  (staged kernel and overlap both lose; the unpack is at the bus limit)
- [x] I4.1 (2026-11-11) research pass for every phase-2 section: docs/impl-notes/research-attention-kv-fusion.md,
  research-runtime-replay-concurrency.md, research-packing-compression-profiling.md (+ research-dequant-gemm-prefill.md,
  research-small-m-gemm-apple.md, research-iphone-cpu-f16-gemm.md). Closed with evidence: whole-MLP fusion (nobody
  ships it; launch gaps measured 0 %), prefill RoPE/QKV fusion (vLLM/SGLang keep it off), paged KV for speed (<= 1 %),
  concurrency reordering for decode (our graph is a dependency chain; llama.cpp's gain overlaps unfused ops), runtime
  entropy coding of weights (decoders reach 27-76 % of bandwidth at batch 1). New items below (I4.16-I4.23)
- [x] I4.16 Replay redone with cubecl's fix (copy a never-run ICB into a private ICB before every replay: Apple's driver
  slows an ICB replayed unchanged, 10 -> 23 ms over 20 replays on an M2 Pro); microbench first (50 replays: current /
  copy-in / private / direct), then the P4 A/B on Mac + iPhone
  - Done 2026-11-11: `gpu.replay=2` (GpuReplay keeps the shared master ICB, every submit blit-copies it into a
    private ICB and executes the copy; `GpuContext::executeIndirect(icb, n, exec)`). Outputs bit-identical. Qwen decode
    C=480, 160 calls per mode, two alternating passes, median ms per call window (2-10 / 10-20 / 20-40 / 40-80 /
    80-160): replay=0 9.55 9.42 9.34 9.36 9.40 and 9.36 9.35 9.38 9.40 9.29; replay=1 9.73 9.73 10.12 10.66 10.27 and
    9.58 9.58 9.69 9.59 9.73; replay=2 10.03 10.62 10.85 10.16 10.01 and 9.48 9.55 9.54 9.62 9.60. Degradation over
    calls is real for replay=1 in one pass but not reproducible; the copy removes it in pass 2 only; neither beats the
    direct path (same root cause as P4: ~1 us more GPU time per indirect command). Verdict: replay stays opt-in (0 / 1
    / 2), default 0; iPhone A/B skipped (the Mac margin is 2-15 % the wrong way and P4's iPhone result was also a loss)
  - Search online first: cubecl Metal ICB replay issue/PR, Apple ICB docs + MTLResidencySet, WWDC "Modern rendering with
    Metal" ICB sections, game-engine ICB reports on M-series
- [x] I4.17 Faster decode attention at long context: K/V through threadgroup memory with 16-byte double-buffered loads,
  per-device tuning (MLX tracker: 1.5x vs direct-to-register on M1; register-pressure bound on M1/M2)
  - Search online first: MLX sdpa_vector issues (2-pass, staging), llama.cpp kernel_flash_attn_ext_vec, FlashDecoding /
    FlashInfer decode kernels
  - Done 2026-11-12, no change (docs/impl-notes/research-decode-attention.md): research (MLX sdpa_vector / PRs 4077,
    4294, 4685 / issue 3837; llama.cpp fa_vec + PRs 25750, 30728; FlashInfer; FlashDecoding) -> ours already has the
    4-key load batching, tile softmax, contiguous splits and duplication-free GQA. Mac (30-core M2 Max) in-model per
    kernel: keys / split 32-2048 and 11 / 19 splits all slower than auto (16 splits); UN 2 / 8 slower than 4;
    combine fusion already measured 0 % (I2.12). Disassembly (metal-tt + applegpu): hd128_g2 59 registers, 0 spills,
    so the staging evidence (issue 3837: a spilling kernel) does not apply -> staging not built. iPhone GPU: attention
    at 103-108 GB/s at C >= 4096 = its GEMVs' bandwidth (nothing left). Mac room: ~40 us / layer at C = 15600 only
    (307 vs 375 GB/s)
- [x] I4.18 (deferred, numbers below) 11-bit weight format ("base exponent + 3-bit offset", ZipServ ASPLOS '26; entropy 10.55 bit vs w12's 12):
  numpy coverage on the 196 LM matrices (1409 M weights), best window of W consecutive exponents per matrix: W = 7:
  97.0 % (61 escapes / 2048-weight row: corrections ~245 B vs the 256 B a bit saves -> nothing), W = 8: 98.46 % (32
  escapes / row: net ~0.5 bit / weight = −4 % LM bytes, but 10x today's corrections per row), W = 9 / 10: 99.19 / 99.55 %
  (needs 4 bits). Net for decode: maybe −2..−3 % on the bus-bound iPhone for a new format on both devices (days) ->
  deferred; revisit only if decode bytes become the top iPhone item
  - Search online first: ZipServ paper + code, NyoomFloat12, DFloat11, ZipNN exponent statistics
- [x] I4.19 Profiling tools: register-count band in `metal stats` (published M1 table: maxTotalThreadsPerThreadgroup ->
  registers), native disassembly via dougallj's applegpu on the extracted applegpu_g14 slice; iPhone occupancy /
  register-pressure counters via xctrace
  - Search online first: dougallj/applegpu, philipturner metal-benchmarks register table, Apple tech talk 10580, xctrace
    Metal counters, gputrace replay tools
  - Done 2026-11-12: `prof-lokinfer metal regs [FUNC ...]` (metal-tt -> applegpu disassembly: GPRs, half registers,
    spill ops, instructions, register-limited vs actual max threads; docs/profiling.md). All 385 kernels in 2.5 min:
    343 disassembled (41 = Apple10-only tensor kernels), 10 spill (steel 64x64x16_1x2 tiles 91-200 spill ops at 124
    GPRs: explains their tile-sweep loss; Kokoro wino m4a7n3 39-48); the register band matches every pipeline without
    an explicit attribute. iPhone counters via xctrace: already in `trace -t gpu-counters`
- [x] I4.20 maxTotalThreadsPerThreadgroup as an autotune dimension (occupancy / register budget hint; the w12 GEMVs set
  none)
  - Search online first: WWDC23 / tech talk 10580 on register budget, MLX kernel attributes
  - Done 2026-11-12, no change: every attribute in our kernels already equals the launch size (MLX's pattern); without
    one the compiler takes the registers it needs (decode attention 59 GPRs, 0 spills); the spilling kernels are at
    124 of 128 GPRs with 64-128-thread attributes (no budget left to give); Apple10 allocates registers dynamically
- [x] I4.21 Signed-index / vector-load audit of the w12 loaders and x loads in the AIR (Apple: uint indexing can block
  vectorized loads)
  - Search online first: Apple "Metal shader performance" docs on index types, AIR load widths
  - Done 2026-11-12: Apple (WWDC16 session 606): a device-memory offset must fit a signed int for the hardware address
    path; uint / 64-bit offsets make the compiler compute addresses in ALU. Changed: w12 GEMV inner loop (weights + x
    loads) and the lko_flash K / V tile loads to int offsets (all sizes < 2^31). w12 GEMVs: −2-3 % instructions in
    all 48 variants, decode C=480 3 / 3 pairs faster (−0.1 to −1.4 % e2e); prefill 300 s attention −5.2 / −2.3 %
    (2 pairs). Decode attention (already 8-byte vector loads): 59 -> 56 GPRs, time in noise -> reverted. AIR vector
    widths: every hot loop already loads half4 / uint4 / uint2 (air-stats + disassembly: device_load counts = vectors)
- [x] I4.22 Idle / residency for the app: add the direct-path pipelines' resources to the residency set, bench with idle
  gaps, keep-warm during sessions (llama.cpp re-requests residency every 5 ms)
  - Search online first: llama.cpp ggml-metal residency thread, Apple GPU power-state / idle latency reports
  - Done 2026-11-12 (Mac; iPhone tests pending): llama.cpp's keep-alive (ggml-metal-device.m: a heartbeat thread
    re-requests residency every 5 ms for 180 s after the last graph; PR 17766: macOS unwires idle residency sets after
    ~1 s, M2 Ultra decode 192 -> 300-1377 ms; PR 24074: 5 ms only for faster exit). Ours measured first: Qwen decode
    C=480 after a 0.2 / 2 / 5 s pause: first call 11-14 / 44-97 / 81-108 ms (warm 9.3), the next calls normal.
    Built `gpu.keep_alive_s` (process, default 180; heartbeat skips a beat while the context mutex is held; MTLResidencySet
    documents no thread safety) + requestResidency at context creation: after 5 s 96 -> 40-48 ms, 2 s ~unchanged
    (44-51), 0.2 s unchanged. The rest (~35 ms once per idle gap) is the GPU waking: only an app-side warm-up submit
    would hide it (E2E, out of this guide's scope -> phase 3 note)
- [x] I4.24 Mac direct 12-bit GEMM (simdgroup_matrix, <= 50 rows today): MLX's staged schedule - the next K step's raw
  hi / lo words fetched into registers before this step's MMAs, unpacked into the other half of a double-buffered
  threadgroup tile after them, one barrier per step. Our Mac direct kernel's gap to f16 is loads, not unpack ALU
  (M = 401: 4.07 vs 3.77 ms with a plain bit copy vs f16 2.60); a win would move the direct / unpack crossover above
  50 rows (prize up to ~8 % of prefill GEMM time). The iPhone tensor-op version (I4.14) lost on 16-row fragments
  - Search online first: MLX quantized_nax.h QuantizedBlockLoaderStaged / qmm_t_nax_staged_impl, MLX quantized.h
    QuantizedBlockLoader, llama.cpp kernel_mul_mm (dequant into threadgroup), CUTLASS mixed-input pipelining (sm80
    multistage) for the schedule
  - Done 2026-11-12/13, no gain, removed: register prefetch (fetch() of step k + 1's raw words before step k's MMAs,
    store() unpack after the barrier; +3-7 GPRs, 0 spills). LM-layer workload: direct / unpack ratio at 50-200 rows
    0.63-1.05 (was 0.85-1.14), but in-model it does not hold: prefill 5 / 10 s with the direct path up to 150 rows
    GPU busy +7.3 / +14.6 % (overhead --ab), and prefill 2 s (the <= 50-row direct path) prefetch on vs off, 3
    alternating pairs: 45.7 / 41.8 / 38.7 vs 42.7 / 40.6 / 37.7 ms (+3-7 %). The layer workload (one layer, weights
    cache-warm) overstates direct-path wins: decide w12 path rules in-model only
- [x] I4.25 Lossless KV options (user 2026-11-13: lossless only), 2026-11-13: head-major layout (address-only
  prototype in lk_f16o_attn_decode, A B A): within noise at C = 480 / 4096 / 15600 -> not built; f16 exponent
  coding ceiling measured on real KV (s111): exponent entropy K 3.03 / V 2.65 bits, mantissa 9.97 / 10, GAAC-style
  1.11x, zlib byte planes 1.13-1.16x -> <= ~4 % per step at C = 15600 only, parked; paged KV not applicable; KV-write
  fusion bounded <= 1.5 % (I2.4). Write-up: guide-details "Use more optimal KV Cache"
  - Search online first: GAAC (arXiv 2610.38210), SplitZip (2605.01708), DFloat11, ZipServ, LEXI, mlx-lm cache.py
    layout, llama.cpp KV layout (done)
- [x] I4.26 Encode-time audit across models (guide section 1, 2026-11-13): profiler summary encode_ms /
  encode_us_per_kernel (printed by `prof-lokinfer run`); Mac GPU: Qwen 1.3-1.5 us per kernel (decode 0.26 ms per
  call), GPT-2 3.1, Kokoro 2.8 (MPS GEMMs 8-11 us each), ResNet-18 1.1; CPU sample of a decode loop: time in GPU waits,
  encode code not hot; <= 2 % of every call and overlapped -> no rewrite
  - Search online first: Metal per-dispatch encode cost reports (MLX / llama.cpp dispatch overhead), Apple "Metal
    best practices" encoder reuse (done: nothing beyond what we do)
- [x] I4.27 Profiler FLOPs of rmsnorm_gemm*_ss ops took the wrong input (showed 0 TF/s and "mem-bound" in every Qwen
  prefill profile since the _ss ops; SOL % / headroom of those ops were wrong): fixed + test (2026-11-13)
  - Search online first: n/a (tooling bug)
- [x] I4.28 Device standing check (2026-11-13): iPhone decode C = 480 96 % SOL (done), prefill 30 s GEMMs ~72 % of
  peak; Mac decode: ~5-7 us per dependent dispatch (I4.35 microbench; first estimate ~17 us was wrong) x ~200 = most of the remaining gap, no Metal PDL equivalent (documented,
  not pursued: flag-wait emulation = megakernel territory)
  - Search online first: CUDA programmatic dependent launch, Metal concurrent dispatch / barrier semantics (done)
- [x] Watch (2026-11-13: FIXED, 30 / 30 runs pass vs 3 failures in 21 before; cause found: the ORACLE (basic kernel, 256-row chunks, ~138 ms each) hits "GPU timeout" in 2 / 15 and 1 / 6 runs, not the optimized kernel; oracle chunks 64 rows (~47 ms): 15 / 15 + 15 / 15 pass): tests/kernels/test_f16_fused_gpu.py::test_attention_gqa_opt[22048-20000-2048-16-8-128] failed once in
  the 2026-11-13 full tier (8.4 min, busy GPU), passed 2 / 2 alone right after; kernel unchanged since the morning. If
  it fails again, capture the error message (tolerance vs non-finite) before anything else
  - Search online first: n/a (test flake triage)
- [x] Optimization diaries (user 2026-11-13): docs/optimization-diaries/ (README = concept; 7 diaries seeded from
  today's and earlier recorded experiments); rule in CLAUDE.md + memory
  - Search online first: n/a (process)
- [x] Merge the two 12-bit planes (2026-11-13, research-dequant-gemm-prefill.md #1): test-only merged plane (32-weight
  groups: 32 hi + 16 lo bytes, same vector loads, one stream) in the Mac direct GEMM loader, standalone Swift timing
  of the real kernels (scratch mg/mgbench.swift, alternating x8): 36 shape / tile cases (qkv, gate|up, down; 16-401
  rows; 32x32x64 / 64x32x64) 0 to +1.5 % (two -1.4 / -2.1 % noise points) -> no gain, reverted; the direct GEMM's
  load limit is not the two streams. Retry only with a different loader (fewer instructions per weight, #5)
  - Search online first: Marlin / Machete pre-shuffled layouts, MLX single-plane 4-bit loaders (#3584) (done)
- [x] I4.32 (2026-11-13: bounded: encoder + generate sharing an arena saves <= ~56 MB (~2 %), no time -> do it in phase 3 with the SpeechToText API) Multi entry-point graphs: revisit (guide-details "Support optimized multi graph" is thin): find a model /
  split where several entries save memory or time (prefill / decode graphs with a shared arena, encoder + LM in one
  executable), measure, improve; then complete the section (design, blockers, numbers)
  - Search online first: MLX / llama.cpp / ExecuTorch multi-method programs (ExecuTorch `method` API), TensorRT
    multiple optimization profiles, ONNX Runtime multiple sessions sharing initializers
- [x] I4.33 (2026-11-13: w12 unpack scratch 0 rows at M = 1 (Qwen decode plan 48 -> 0.27 MiB); arena slack only from the second regrowth (arenas Qwen prefill 88 -> 56, Kokoro 126 -> 86, ResNet 18 -> 11 MB, same speed); profiler per-pool arena accounting fixed; no kernel-internal allocations left) Scratch buffers: revisit (thin section): audit every kernel for remaining internal allocations / private
  buffers (audio_cnn 86 MB, Kokoro, GPT-2), try moving them to the planner where memory or time can be saved, measure;
  complete the section
  - Search online first: TensorRT / cuDNN workspace APIs, PyTorch inductor workspace handling, MLX / llama.cpp scratch
    (ggml graph allocator) designs
- [x] I4.34 (2026-11-13: real prefill GEMM with padded lda / ldb / ldd 8 / 32 / 64 halves, 16 cases: never faster, 16 B +0.5-4 %, 64-128 B neutral / up to +2.3 % -> no padding API; iPhone not measured) Buffer padding / alignment: revisit (thin section): research other frameworks' padded-stride APIs, test
  padded row strides on our GEMM / attention inputs (bank / cache-line effects) in-model, build the API if any case
  wins; complete the section
  - Search online first: CUTLASS / cuBLASLt leading-dimension alignment rules, MLX array strides + steel aligned
    paths, llama.cpp tensor padding (GGML_PAD), Apple Metal buffer alignment guidance
- [x] I4.35 (2026-11-13: microbench: dependent-dispatch cost ~5-7 us (bare GEMV 4.1 us + bytes / 392 GB/s serial, ~0 concurrent); the in-model excess is the ops' extra dispatches, already attacked by I3.7 / I2.12 (lost); no Metal overlap for dependent dispatches -> closed) Small fused "megakernel" pieces only (guide: no full-block megakernels): look for 2-3-kernel fusions on
  the decode chain where a persistent / fused kernel could hide the ~17 us per-GEMV fixed cost; measure; complete the
  section
  - Search online first: Hazy Research no-bubbles megakernel, Mirage persistent kernels, FlashInfer persistent
    decode, Apple-GPU forward-progress guarantees for in-kernel waits
- [x] I4.36 (2026-11-13: only Kokoro has breaks; its 8.2 ms GPU idle is one 7.8 ms gap = the CPU duration LSTMs (6.6 ms), already direction-parallel -> bounded, no change; diaries kokoro-f32-mac-gpu.md, qwen mac) Graph breaks / dynamic shapes: revisit (thin section): audit Kokoro, GPT-2 and the other models' graphs
  for breaks / data-dependent shapes, fix what is fixable, measure; complete the section
  - Search online first: torch.compile graph-break docs / dynamic shapes (symbolic shapes), TVM Relax dynamic shape,
    MLX shapeless compile
- [x] I4.37 (2026-11-13: load 45-68 ms but first call +90-280 ms = the residency commit of the weights (per byte:
  ~240 ms / 2.6 GB, buffer count irrelevant) -> `gpu.resident_at_load` (default on): Qwen first call 300 -> 48 ms, load
  60 -> 310; GPT-2 / Kokoro first call 118 -> 51 / 141 -> 92. Left: ~27 ms once per process on Qwen's first call
  (pipeline JIT vs first-use allocations: unresolved -> I4.39); diary runtime-gpu.md) Init time: revisit (thin section): measure load / first-call / init per model and device, move remaining
  work to init or offline, measure; complete the section
  - Search online first: MLX / llama.cpp model load optimizations (mmap, lazy init), Metal pipeline caching
    (MTLBinaryArchive), ONNX Runtime session-creation optimizations
- [x] I4.51 (DONE 2026-11-14 via I4.54: f16.attn_decode_pos_free; replay = 2 still wrong, not needed) (2026-11-14, found in I4.50) gpu.replay records host-side values read from inputs: a GPU kernel whose
  encode reads an input tensor's data (attention_qkv_opt / attention_gqa_opt read pos -> splits, chunk) replays the
  recorded value; Qwen3-ASR e2e under gpu.replay=1 gave a wrong transcript (10 vs 21 tokens). Fix: mark such ops
  (kernel flag "reads input data on the host") and make the model ineligible, or key the recording on those values.
  - Search online first: Metal indirect command buffer docs (what can change between executions), MLX / llama.cpp
    graph-capture rules for data-dependent launch params (CUDA graphs: kernel node param updates)
- [x] I4.50 (DONE 2026-11-14 01:27: all 25 iPhone GPU cases on results.html ahead of llama.cpp and MLX Swift, rows recorded, docs/models/qwen3-asr.md "vs llama.cpp and MLX Swift on the iPhone GPU"; 2026-11-13, user: "now do the same thing but on the iphone", "beat them all" incl. MLX; f16 like-for-like)
  Qwen3-ASR iPhone GPU fastest in EVERY results case (results.html, all implementations). Start: 14 of 25 losing (decode
  all, e2e all to llama.cpp / MLX Swift, prefill 2 / 30 / 60 s to MLX Swift). Done so far: decode stack ks8x1 + one-pass
  rms + K-split LM head + NE = 4 attention made iphone-gpu defaults (decode -0.6..-1.2 %); on-device greedy loop
  (server message Greedy, feature "greedy"; the bench's e2e uses it): e2e 5 / 30 s 724.7 / 2823 ms, golden, now ahead of
  MLX Swift 749.8 / 2940.7 and llama.cpp; MLX source study (agent): its edge is gemm_thin_nax for M <= 64 -> ported as
  lk_f16t_gemm_thin_nt (f16.gemm_thin_max_rows, off by default; A/B pending); decode attention split sweep pending
  (long-context decode vs llama.cpp 34.07 ms at 111 s). Tools: bench/llama_compare/iphone_setting_ab.py, iPhone bench
  --set / LOKINFER_BENCH_COOL_S.
  2026-11-14: thin GEMM on (<= 128 rows + SwiGLU split re-tune: prefill 2 s -19 %); decode 30 s anomaly = a 2.4-3.4 ms
  GPU idle gap after the 2-kernel early commit (CB_TIMES) -> iphone-gpu gpu.early_commit = 16 (decode -2..-10 %,
  prefill 30 s -2.3 %); NE = 4 back off (fused prologue -0.2..-0.4 %); gpu.replay wrong for this model (I4.51).
  Decode 2 / 30 / 111 / 300 s 31.70 / 32.14 / 33.72 / 36.80 ms (A/B) vs llama.cpp 32.30 / 32.78 / 34.07 / 37.18.
  Recorded 01:15-01:25 (cooled, golden): 0 of 25 losing; thinnest decode 111 / 300 s (~1 %), prefill 30 s (2.2 %).
- [x] I4.52 (CLOSED 2026-11-14: superseded by I4.53-I4.60; the remaining iPhone margin work is I4.60f) (2026-11-14, user: "if you finish just try to optimize even more") Widen the thin iPhone GPU margins: decode
  attention at long context (90 % of peak at C = 4860, 5.8 ms), the qkv one-pass rms GEMV (87 % of peak: try 2 rows per
  threadgroup, f16.gemv_nk_rms = ks8x2), prefill 30 s.
  - Search online first: llama.cpp flash_attn_ext_vec (nwg / nsg choice for long KV on Apple10), MLX sdpa_vector_2pass
    (blocks per head at long context), Apple GPU bandwidth tuning posts (bytes in flight per core)
  - 2026-11-14 01:28–01:40 tried, no gain: rms GEMV ks8x2 / ks4x2 (-0.2..+0.3 %), decode attention nsg 4 with key
    splits auto / 152 / 64 (-0.1..+0.7 %). Next: prefill 30 s (MLX split-K on the tensor path for down at T >= 401).
- I4.61 (Mac CPU decode vs llama.cpp) moved to [todo-lower-priority.md](todo-lower-priority.md) (L1) on 2026-11-14.
- Order for I4.53-I4.60 (2026-11-14, user: "reorder ... more likely to work / get us there faster"; Mac first, cheap
  and high-information first, baselines before the kernel work they can redirect):
  1. I4.56 re-tune Mac settings (machine time only, runs in the background of 2-3; gives a clean base to compare with)
  2. I4.53 iPhone encode QoS (already coded: one deploy + A/B)
  3. I4.60a MPS / MPSGraph kernel microbench, Mac then iPhone (existing harness; says which shapes Apple wins)
  4. I4.60e Core AI GPU Qwen, Mac then iPhone (the closed-source baseline most likely to beat us: per-step overhead)
  5. I4.54 replay done properly (iPhone decode; same per-step-overhead theme as 4)
  6. I4.55 Mac decode dispatch count
  7. I4.60b Qwen directly in MPSGraph
  8. I4.57 iPhone prefill GEMM at large M (continues I4.52)
  9. I4.58 Mac prefill attention vs MLX
  10. I4.59 compile-time shapes
  11. I4.60c Core ML GPU (older stack, superseded by Core AI: last)
  I4.60d (analyze + beat back) follows every baseline step that finds a loss, before moving on.
- [x] I4.53 (DONE 2026-11-14: QoS has no effect on the iPhone (-0.6..+0.1 %); closed, setting kept) (2026-11-14, user: "do that ... go ahead": revisit list) iPhone encode thread priority + encode cost: the
  server's encoding thread has no QoS set; the 2x-slow-encode processes (I4.50) were never explained. Set
  USER_INTERACTIVE on the thread that encodes, measure CPU encode per kernel on the phone, CB_TIMES gaps on every case
  (prefill, encoder too), A/B early_commit again.
  - Search online first: Apple "Tuning your code's performance for Apple silicon" (QoS -> P/E cores), Network.framework
    / dispatch queue QoS inheritance, llama.cpp / MLX encode thread priority, WWDC "Optimize for Apple silicon" P/E cores
  - 2026-11-14 07:34: `gpu.encode_qos` setting built + Python test (7 passed); a Mac Python main thread is already
    user-interactive (0x21), so it only matters on the phone: the A/B waits for iPhone access (phone taken 07:34).
- [x] I4.54 (DONE 2026-11-14: f16.attn_decode_pos_free makes replay correct; replay still slower: Mac +2.7..4.7 %, iPhone
  +0.6..1.3 % -> off) (2026-11-14, revisit) Replay done properly (guide "Experiment more with Apple replay"; builds on I4.51): size
  decode attention splits without reading pos on the host (from capacity or on the GPU), make replay correct, then
  A/B replay 1 / 2 vs early_commit 16 on the iPhone and Mac (decode + prefill), transcript checked in the same run.
  - Search online first: Metal ICB docs (what may change between executions), cubecl PR 1962 (driver ICB slowdown)
    on iOS 27, CUDA graphs kernel-node param updates / llama.cpp CUDA graph rules for data-dependent params
- [x] I4.55 (DONE 2026-11-14: bounded by deletion, only the combine dispatch is worth > 1 % (<= 3 %), parked) (2026-11-14, revisit) Mac decode dispatch count: ~200 dependent dispatches x ~5-7 us (I4.35), old fusion
  bounds used ~1 us. Count kernels per layer now (f16), bound each removal timing-only (rmsnorm left before GEMVs,
  residual into next norm, attention combine), build what bounds >= 1 %.
  - Search online first: llama.cpp ggml-metal fusion list (rms_norm+mul+add, mul_mv fusions), MLX fused decode
    kernels, SGLang / vLLM decode fusion passes (allreduce+rmsnorm, add+rmsnorm), FlashInfer fused add-rmsnorm
  - 2026-11-14 bounds (LOKINFER_DEBUG_SKIP_KERNELS): combine dispatch -1.1..-3.0 % (C 58..4860), LM head -14 %
    (bandwidth floor), attention -3..-18 %. Only the combine is removable (<= 3 %, earlier fusion attempt 0 %): parked.
- [x] I4.56 (DONE 2026-11-14: per-graph steel tile threshold + encoder CNN batch 16: encoder -2.8..-6.7 %, prefill 111 s
  -5 %; all other Mac defaults confirmed) (2026-11-14, revisit) Re-tune every Mac Qwen setting with f16 weights + the cool-down (old verdicts were
  w12-era, no cool-down): GEMV shapes, kps, split thresholds, steel tiles / split-K, attention rules, via autotune.
  - Search online first: MLX / llama.cpp GEMM tile choice for M2 Max (steel bm/bn/bk per shape, mul_mm),
    autotuning noise handling (Triton autotune / CLTune / Kernel Tuner thermal notes)
  - 2026-11-14: prefill tiles / split-K (7 variants), f16.steel_big 32x32 in-model, decode NE4 / nsg4 / commit growth 0:
    every default confirmed (diaries: qwen3-asr-f16-mac-gpu.md, kernel-f16-gemv-gemm.md). Encoder settings not yet re-run.
- [x] I4.57 (DONE 2026-11-14: tensor split-K built + tested, no gain (+0..+1.4 %), off) (2026-11-14, revisit) iPhone prefill GEMM at large row counts: port MLX's full NAX tensor GEMM structure
  (steel_gemm_fused_nax, split-K for down at T >= 401) beyond the thin port; target prefill 10-300 s vs MLX.
  - Search online first: mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_fused_nax.h + nax.h, MLX matmul.cpp
    NAX dispatch rules, Metal 4 tensor ops (matmul2d) guidance, llama.cpp Metal tensor-API mul_mm PRs
- [x] I4.58 (CLOSED 2026-11-14: counters vs MLX (same occupancy, our F32 utilization 57 vs 70 %); overhead cuts + fast
  exp2 tried: no gain, reverted; bounded <= 0.6 / ~1.5 % e2e prefill; kernel-prefill-attention.md) (2026-11-14, revisit) Mac prefill attention vs MLX steel (12-19 % slower per layer at T 401 / 2048):
  counters side by side before another variant.
  - Search online first: MLX steel_attention.h (latest), metal-flash-attention, MLX attention PRs since 2026-10,
    FlashAttention-2/3 scheduling notes for causal tiles
  - 2026-11-14 bound: attention is 3 % of prefill 30 s and 12.5 % of a 2048-row chunk -> MLX's lead is worth <= 0.6 /
    ~1.5 % e2e prefill: deprioritized (after the iPhone items).
- [x] I4.59 (CLOSED 2026-11-14 by bound: the decode GEMVs already run at 342-395 GB/s of a ~400 GB/s measured peak
  (mps_vs_ours.swift) and the K-split GEMV does one K iteration per thread at K = 2048: compile-time K can't buy more
  than a few % of a GEMV; decode attention takes HD as a template already) (2026-11-14, revisit) Compile-time shapes in hot kernels: decode GEMVs / attention with K / head_dim as
  constants (function constants or templates) where they are runtime today; check with `prof-lokinfer metal regs`.
  - Search online first: Apple "Metal function specialization" (function constants vs templates), llama.cpp ggml-metal
    function-constant use (FC_mul_mv), MLX JIT kernel specialization
- [x] I4.60 (DONE 2026-11-14 17:07: all sub-items closed; lokinfer ahead of MPS / MPSGraph / Core AI / Core ML in every Qwen GPU case on the Mac and the iPhone, MPS used only for iPhone >= 1024-row LM GEMMs after own attempts failed; playbook docs/impl-notes/beating-apple-gpu-stack.md) (2026-11-14, user: "explore CoreML, MPSGraph, MPS"; GPU only, no ANE) Apple's closed-source GPU stack vs
  lokinfer on Qwen3-ASR f16, Mac + iPhone. Three questions, in order: (1) can a Qwen built with MPSGraph / Core ML
  (GPU compute unit) beat us on some cases (prefill / decode / encoder / e2e, results.html case list)? (2) can MPS /
  MPSGraph kernels beat ours on some Qwen shapes in a microbench? (3) where they win: analyze (profile, counters,
  disassembly of their pipelines) and do better to beat them back. Same rules as I4.48 / I4.50: f16 like-for-like,
  same inputs, golden transcript / logits checked, cool-down, interleaved A/B (docs/impl-notes/beating-llama-cpp.md).
  - [x] I4.60a (DONE 2026-11-14: Mac microbench: ours ahead of MPS everywhere and of MPSGraph up to M = 1000, MPSGraph
    +3..10 % at M = 2048; iPhone in-model via f16.mps_gemm_min_rows: MPS >= 1024 rows -0.9 / -1.4 % on prefill 111 / 300 s,
    401 rows +4 %; the Swift microbench itself is Mac-only) MPS kernel microbench (cheapest first): MPSNDArrayMatrixMultiplication / MPSMatrixMultiplication f16
    (f32 accumulate where selectable) on the Qwen GEMM / GEMV shapes (decode M = 1, prefill M = 50-2048; qkv, o,
    gate|up, down, LM head; encoder shapes), MPSGraph scaledDotProductAttention for decode / prefill attention shapes;
    cold weights, same command buffers as ours (bench/llama_compare harness style), Mac then iPhone.
    - Search online first: MPS / MPSGraph f16 matmul and SDPA docs (accumulation precision, transposes), WWDC23-25
      MPSGraph sessions (SDPA, quantized matmul, KV cache ops), MPSGraph vs MLX / llama.cpp benchmarks, PyTorch MPS
      backend issues on MPS GEMM speed, tinygrad / ggml notes on MPS kernels
  - [x] I4.60b (CLOSED 2026-11-14 by evidence: Core AI's GPU path is Apple's own MPSGraph build of Qwen3, measured on
    both devices (I4.60e); a hand-built MPSGraph Qwen would measure the same compiler with a less tuned graph) (2026-11-14: largely answered by I4.60e: Core AI's GPU path IS MPSGraph, with Apple's own Qwen3
    authoring + SDPA / RoPE / RMSNorm composites, and it is behind us everywhere; a hand-built MPSGraph Qwen stays
    optional) Qwen3-ASR in MPSGraph directly (Swift / ObjC++ harness, compiled MPSGraphExecutable, fixed shapes per
    case + KV cache as graph inputs): decode step, prefill chunk, encoder; Mac then iPhone; verify vs our golden.
    - Search online first: MPSGraph LLM examples (Apple sample code, WWDC24 "Accelerate machine learning with Metal"
      KV-cache / SDPA / in-place updates), MPSGraphExecutable compile options, mlx / llama.cpp comparisons with MPSGraph
  - [x] I4.60c (Mac done 2026-11-14: lokinfer ahead in every case, rows "Core ML"; iPhone: the app crashed at the first
    prediction, open) Core ML GPU baseline: convert Qwen3-ASR (coremltools, stateful KV cache, flexible / enumerated shapes),
    run with computeUnits = .cpuAndGPU (GPU only path), Mac then iPhone; verify vs golden.
    - Search online first: Apple ML research "On Device Llama 3.1 with Core ML", coremltools stateful models / KV cache
      guide, WWDC24 "Deploy machine learning and AI models on-device with Core ML", Whisper / ASR Core ML ports
      (whisperkit, argmaxinc) GPU numbers
  - [x] I4.60e (Mac + iPhone done 2026-11-14: lokinfer ahead everywhere except iPhone prefill 300 s (Core AI 1512 vs our
    1570 ms); rows recorded on both devices) Core AI GPU baseline (Apple's Core ML successor, WWDC 2026, iOS / macOS 27; found 2026-11-14): convert
    the Qwen3-ASR LM decoder first (torch.export -> TorchConverter().to_coreai(), built-in attention / RoPE / RMSNorm
    ops, f16, GPU), then the encoder; decode step + prefill + e2e, Mac then iPhone; verify vs golden. Third-party
    numbers: Core AI GPU "pipelined" 180 tok/s vs MLX 115 on Qwen3-0.6B (iPhone 17 Pro), 2.47x MLX on an M4 Mac for
    0.6B, ~1.05x at 8B: the lead is per-step overhead on small models = the regime of our Mac decode. Check what
    "pipelined" times (steps overlapped before the token read-back = E2E pipelining, not our synchronous step).
    - Search online first: Apple Core AI docs (AIProgram, AIModel, SpecializationOptions, compute-unit selection, state /
      KV cache), WWDC26 Core AI sessions, github john-rocky/apple-silicon-llm-bench (harness + numbers), Core AI
      custom Metal kernels docs, https://www.infoq.com/news/2026/06/apple-core-ai-wwdc/
  - [x] I4.60f (DONE 2026-11-14 17:02: prefill 300 s 1494.8 ms vs Core AI 1512 (-1.1 %), 111 s 474.5 (was 480.6); own levers on the attention (full-block loads -2.4 %, sg8 -1.8 %) then, on the GEMMs, own levers failed (split-K, swizzle 0 / 2 / 3, 128x128) -> MPS for >= 1024-row LM GEMMs on iphone-gpu (gpu.native_apple_kernels, policy; encoder off: +0.3 %); e2e 111 / 300 s golden with it) Beat Core AI on iPhone prefill 300 s (1512 ms vs our 1570): our long-context tensor-op
    attention is the gap (GEMMs at peak). Done: unguarded full-block K / V loads (-2.4 %, 1537 ms). Next: GQA-paired
    attention (f16.attn_tensor_gqa2): +4..+38 %, opt-in only; 8 simdgroups per attention threadgroup: iphone-gpu default
    (-1.8 %); recorded 1512.5 ms = tie with Core AI. fast::exp2 softmax: no gain (reverted). Tensor GEMM swizzle 0 / 2 / 3: no gain. Next: 128x128 tile at >= 1024 rows; try to beat MPS's GEMM at >= 1024 rows
    on the iPhone with our tensor-op GEMM; if that fails, MPS behind gpu.native_apple_kernels (policy) gives -1.3 % vs Core AI.
    - Search online first: MLX steel_attention_nax.h (aligned paths, split-KV for long keys), FlashAttention-2 / 3 GQA
      packing (q heads of one kv head in one CTA), metal-flash-attention long-context blocking
  - [x] I4.60g (DONE 2026-11-14 16:57: root cause = iOS MPSGraph dynamic-shape bug on the RoPE multiply (cos / sin from arange(q_len), a second `?` dim), not memory; positions from ids' own length + KV cap 5120 + one MLState per case -> runs; iPhone Core ML rows recorded: prefill 2 / 30 / 111 / 300 s 58.6 / 180.1 / 567.2 / 1680.6 ms, decode 2 / 300 s 46.4 / 103.0 ms; lokinfer ahead in every case) Core ML on the iPhone crashed at its first prediction (no crash log in systemCrashLogs: check
    JetsamEvent / memory, model compile on device) -> fix the harness and record the iPhone Core ML rows.
    - Search online first: Core ML stateful model iOS memory limits, MLState on iOS 18+ GPU, coremltools issues on
      large stateful LLMs on iPhone
  - [x] I4.60d (Mac CLOSED 2026-11-14 by bound + attempts: Apple's NDArray matmul (NNA14) wins only bare GEMMs at
    2048 rows (5-8 %); tried and failed: swizzle, 128x64 / 64x128 tiles, own async-copy GEMM (+12..30 %); our steel GEMM
    already has aligned / unguarded tiles (gemm_loop<true, true>) so shape specialization is not the gap; in-model value
    on the Mac: MPS for those GEMMs = -0.3 % at prefill 300 s, 0 elsewhere -> not worth more Mac work. iPhone part
    continues in I4.60f.) For every case / shape where they win: analyze (prof-lokinfer counters / metal regs on our side; Metal
    System Trace + GPU counters on theirs) and beat it back; record their rows on the dashboard like the other
    baselines.
    - Search online first: whatever the analysis points at (their kernel names from the trace; Apple Metal
      optimization guides for that kernel class)
  - Search online first: MLX steel_gemm_thin_nax (local mlx-swift checkout), llama.cpp ggml-metal-tuning.cpp fa_vec_pick
    (Apple10 NE / split choices), Apple Metal 4 tensor API (MPP matmul2d) docs
- [x] I4.48 (2026-11-13, DONE 20:58 on the Mac GPU: method write-up docs/impl-notes/beating-llama-cpp.md, tools bench/llama_compare/; every dashboard case faster than llama.cpp, rows recorded for both with the cool-down; keep optimizing; user: "we should always always beat them", "in any shape", "do better than what they do",
  "I only worry about GPU here"; f16 like-for-like, 12-bit out of scope) Qwen3-ASR GPU (Mac + iPhone) beats llama.cpp in
  EVERY dashboard case. Losing now (f16): Mac decode 2 / 5 s (-9 / -6 %), Mac prefill 2-30 s (-6..-14 %, busy-machine
  record), iPhone decode all contexts (-2..-12 %), iPhone e2e 5-300 s (-5..-20 %). Method (user): investigate them:
  (a) microbench llama.cpp's kernels vs ours on the exact losing shapes (test-backend-ops perf + our op workloads,
  same protocol, also cold-weight), (b) per-step GPU-busy vs wall for both engines (Metal System Trace) to separate
  kernels from runtime, (c) read the source for every difference found, then do better.
  Progress 2026-11-13 18:25-19:06: decode WON. Cold-weight GEMV microbench vs llama's own kernel_mul_mv_f16_f32_4
  (compiled from b12125): it beat all our GEMVs; new K-split lk_f16o_[rms_]gemv_ks (its structure) -3..-10 % vs it.
  Defaults now: Qwen GPU LM weights [N, K] ("nk"), mac-gpu f16.gemv_nk = ks8x1, last-layer row pruning (prune_last,
  llama.cpp's qwen3 graph does it; -2..-4 % prefill). Final interleaved A/B (3 rounds): decode -2.5..-12.5 %, e2e 5 / 30 s
  -12..-19 %, prefill 30 s -1..-7 %, prefill 10 s tie (-0.3 / -0.9 %), prefill 2 / 5 s still +4..+7 % behind on some
  stats (heat-sensitive: the M2 Max GPU slows ~14 % after ~1.6 s of sustained load, raw-kernel loop). Tests: nk 330,
  Qwen GPU slow tier 84, prune test 2. Next: prefill GEMM microbench vs llama's mul_mm at M = 50 / 90 / 149.
  19:06-19:33: nk path's missing split SwiGLU fixed (shared encodeSplitSwigluNt); sustained-load slowdown recovers after
  8 s idle -> LOKINFER_BENCH_COOL_S (both harnesses). Cooled A/B, 3 rounds: EVERY measured case won: decode -12..-14 %,
  prefill 2 / 5 / 10 / 30 s -10 / -8 / -5 / -7 %, e2e 5 / 30 s -21 % (docs/models/qwen3-asr.md table). Remaining: encoder
  rows + longer cases (running), then keep optimizing (attention threadgroups at small T, per-shape GEMM kernels).
  19:35-20:05: encoder + 60 / 111 / 300 s cases also won (enc -41..-59 %, prefill -8..-20 %, decode -2.5..-7 %). New
  one-pass rmsnorm+GEMV (lk_f16o_rmsi_gemv_ks, mac-gpu f16.rms_gemv_fused = 2): decode -4 %; golden s2-s111 identical,
  s300 = the documented near-tie. Not kept: attn split sizes, attn prefill nsg, mm_nt_wide, prologue-fused rms.
  20:05-20:45: NE = 4 decode attention (opt-in, M2 +0.5..+1.8 %, iPhone candidate); shifted partial M tile
  (f16.steel_shift_m, mac-gpu default): prefill -7.4 / -5.6 / -2.9 / -1.1 % at T = 50 / 90 / 149 / 401. Dashboard
  re-record of BOTH engines with the cool-down (LOKINFER_BENCH_COOL_S=8, stated in the rows' notes) running.
  21:00-21:45 (after closing): swiglu_split rows<=160, steel_splitk 1024, K-split LM head (all mac-gpu): prefill T 50
  31 -> 27.1 ms over the day; full Mac tier green (3213 / unit / lit). Prefill GEMMs now ~60 % of MMA peak: the next
  lever is a new small-M GEMM kernel design (research-small-m-gemm-apple.md items 1 / 3).
- [x] I4.49 (2026-11-13, done: _consts caches the GPU copy on the np.memmap weight array itself (lives as long as the caller's weights): 3 graphs 6857 -> 6860 MB RSS (was +3.1 GB each), decode unchanged) Memory: two Qwen generate graphs built from the same numpy weights in one process: +3.1 GB RSS
  each (docs said captured tensors are shared by reference) and alternating calls between them ~3x slower; find
  where the copy happens (lk.from_numpy of memmaps? fold arrays?) and share them
  Cause found (2026-11-13): models/qwen3_asr/model.py _consts() calls lk.from_numpy(sd[key], device="gpu") per build:
  a GPU copy of every weight per graph. Fix options: a per-sd constants cache (lokinfer Tensors take no weakrefs, so a
  module-level cache would pin ~3 GB for the process; key it to the sd dict's lifetime instead), or capture the
  memmaps by reference (lk.from_numpy without device + the runtime's no-copy wrap). Only matters for several graphs
  over one weight set in a process (tests, A/B scripts; phase 3 multi-entry captures once).
  - Search online first: none (lokinfer internals: python/lokinfer/graph.py capture path, runtime wrapStorage)
  - Search online first: llama.cpp ggml-metal source (local b12125: ggml-metal-ops.cpp, ggml-metal-tuning.cpp,
    ggml-metal-fusion.cpp, ggml-metal-context.m, kernels/mul_mv*, fa_*), test-backend-ops perf docs, ggml-metal PRs on
    mul_mv / flash_attn_ext_vec tuning for Apple10 (A19/A20), llama.cpp discussions on Apple Silicon decode speed
- [x] I4.46 (2026-11-13, user: "disable them for now and put them behind an option") 12-bit lossless LM weights made
  opt-in: build_generate default "kn" on every device; re-enable with lm_weights="w12" / LOKINFER_QWEN_W12=1 /
  bench --lm-weights w12; test case gpu-w12 (slow tier 56 passed: gpu = kn + gpu-w12). Numbers + how-to:
  docs/models/qwen3-asr.md "12-bit weights (opt-in)"; memory note
- [x] I4.47 (2026-11-13, done: Mac GPU 30 rows, iPhone GPU 25 rows, transcripts golden; table in docs/models/qwen3-asr.md) Re-record the Qwen GPU dashboard rows (iPhone + Mac) with the f16 default (user:
  "update the dashboards with the latest numbers for qwen", "rerun bench if needed")
  - Search online first: none needed (measurement only; protocol in bench_qwen3asr*.py docstrings)
- [x] I4.41 (2026-11-13, done: history from the I2.6 worklog + re-measured: no model has init transforms, GPT-2 multi vs separate no difference; guide-details filled; added because guide-details still said Todo) Support optimized multi graph: write the design alternatives considered and blockers hit in the original I2.6 build, from docs/impl-notes, docs/worklog.md, docs/compiler.md, todo history; leave a narrower Todo for anything never recorded
  - Search online first: MLX mx.compile multi-function / shared constants, ONNX Runtime multiple sessions sharing initializers (session.use_env_allocators / prepacked weights sharing), TensorRT multiple optimization profiles, ExecuTorch multi-method .pte
- [x] I4.42 (2026-11-13, done: P12 worklog record + TVM USMP comparison; guide-details filled; added because guide-details still said Todo) Make compiler aware of scratchpad data: alternatives / blockers of the original P12 scratch feature from worklog / impl-notes / compiler.md
  - Search online first: IREE stream dialect transient allocations, XLA scratch / temp buffer assignment (BufferAssignment), TVM workspace pools (USMP), MLIR bufferization docs
- [x] I4.43 (2026-11-13, done: GGML_PAD / MLX read (size / bounds padding only, no stride padding); C++ port of the padding A/B run on Mac + iPhone: no gain on either; guide-details filled; added because guide-details still said Todo) Support buffer padding: iPhone A/B of padded strides on the real prefill GEMM (or state why it can't be run), and what llama.cpp GGML_PAD / MLX alignment actually do
  - Search online first: ggml.h GGML_PAD + ggml-metal buffer alignment, MLX allocator page / alignment (mlx/backend/metal/allocator.cpp), Apple GPU memory bank / channel conflict notes
- [x] I4.44 (2026-11-13, done: history from the design docs (parametric dims by design, GPU-driven dims dropped 2026-11-02, Qwen N_a via CPU dim.read); guide-details filled; added because guide-details still said Todo) General graph break avoidance: history of the parametric-dimension work that removed earlier breaks (which breaks, when, numbers) from worklog / impl-notes / diaries
  - Search online first: PyTorch dynamic shapes (backed / unbacked symints), TVM Relax symbolic shapes, IREE dynamic dims, XLA bounded dynamic shapes
- [x] I4.45 (2026-11-13, done: init = bindings / views / allocs only in all 11 models; Mac GPU load / first / second call per model (first +8..+47 ms: GPU wake + driver first use); guide-details filled; added because guide-details still said Todo) Init time: per model (GPT-2, Kokoro, ResNet, MobileNet, ...) final-IR audit of work done at load vs first call (init graph, constant folding, hoisted work), load / first-call / steady numbers on the Mac
  - Search online first: ONNX Runtime session init / graph optimizations at load, TensorRT engine build vs deserialize, Core ML model load / first prediction latency (specialization), MLX lazy init
- [x] I4.40 (2026-11-13, done: fresh LokiHost process, 0.4 s gaps: first call 52 / 34 ms vs 33-34 for any call
  after 0.4 s idle and 25.9 back-to-back -> no Mac-style wiring cost on the phone; a C = 1 warm-up (38 ms) leaves the
  first real call at 40.7 ms (first use of its 55 MB KV) -> warm-up is a Mac-only fix; iPhone diary) iPhone side of
  I4.39: fresh-load first call vs steady on the phone (Qwen decode
  C = 480), and whether a throwaway C = 1 call at load removes it there too; numbers into the iPhone diary
  - Search online first: ebiten issue 3866, kapitsa PR 206 (iOS / macOS 27 wiring on first use), Apple forum threads on
    first MTLCommandBuffer latency on iOS
- [x] I4.39 (2026-11-13, done: Metal System Trace of a fresh-process first call (xctrace --launch): the GPU work is
  18 ms, the rest is driver "Wire Memory" at submit: 92 + 364 + 364 + 272 MiB (~1.06 GiB, 26-57 ms each) of
  driver-internal memory beyond the 2.6 GB of weights, one chunk per command buffer; not moved by one or five extra
  submits at load, by anonymous instead of file-backed weights, by replay off, or by separate size-capped residency
  sets for the weights (MLX PR 4211 / slipstream split, tried and reverted). A throwaway call on a C = 1 KV cache at
  load takes all of it: next real first call 66-70 -> 12 ms (= any call after 0.4 s idle). Generic runtime warm-up
  can't pick valid inputs (Kokoro's dim.read) -> phase 3 SpeechToText load does it; runtime-gpu.md diary) The ~27 ms
  once-per-process cost of Qwen's first call (after gpu.resident_at_load): find whether it is
  pipeline JIT (then a Metal 4 archive: MTL4Compiler + MTL4PipelineDataSetSerializer -> MTL4Archive) or first-use
  allocations (arena, the 55 MB KV wrap); Instruments time profile of a cold first call
  - Search online first: Apple "Using the Metal 4 compilation API", MTL4Archive / MTL4PipelineDataSetSerializer docs,
    forum thread 856142 (serializer crash with many threads), WWDC20 10615 / WWDC22 10102
- [x] I4.38 (2026-11-13: all models' unfused memory-bound kernels bounded: Kokoro transform / stats settled by earlier measurements, GPT-2 bias_gelu needs steel (loses ~27 us / GEMM to MPS), CNNs < 0.15 ms -> nothing to build; table in guide-details) Kernel fusion (general): revisit (summary-only section): re-run the adjacent-pair audit on the current IR of
  all models (not only Qwen), try the best candidates, measure; complete the section with the method
  - Search online first: TVM / XLA fusion heuristics, torch inductor fusion decisions, llama.cpp fused ops list
- [-] I4.23 DECLINED (user 2026-11-13: no lossy conversion at this stage) 8-bit KV cache (dequant in attention; every engine ships it; ~−18 % decode at 15.6k, half the KV memory):
  LOSSY -> needs the user's precision decision before any work
  - Search online first: vLLM / TensorRT-LLM fp8 KV, MLX quantized KV cache, llama.cpp q8_0 KV + flash-attn, accuracy
    studies on KV quantization for ASR / small LMs
- [x] I4.9 (bounded 2026-11-13, not built: timing-only build of the f16 SME2 panel without its in-loop zips (= what
  pre-packing would remove; verified live on the phone: GEMM tests fail with it), iPhone CPU prefill 30 s, SME2 at
  every row count: 1542 ms without zips vs 1514 with (sgemm 1079-1183, the rule ~ sgemm): the zips cost nothing
  measurable, so pre-packing cannot close the ~30-45 % gap to Accelerate at >= 149 rows; rule unchanged) Our SME2 GEMM at >= 149 rows: pre-pack weights into k-pair interleaved panels (no in-loop zips), measure
  vs Accelerate sgemm
  - Search online first: KleidiAI kai_matmul_clamp_f16_f16_f16p SME2 kernels + its packing (x16p2vlx2b), Arm "Hello
    SME" streaming-mode costs, MpGEMM paper (arXiv 2512.21473) packing, Jena SME GEMM pages
- [x] I4.3 Shader math mode (per-step search: Apple MTLMathMode docs, Dawn relaxed-math change, llama.cpp #14528 safe
  quantize kernels, MLX #3592): f16_fused.metal safe+contract(off) vs relaxed+off vs relaxed+fast, GPU busy, 2
  alternating passes on decode / prefill 2 s / 30 s / enc 30 s: no consistent winner (pass-to-pass flips) -> safe
  kept (precision: precise exp / RoPE angles / -inf softmax init)
- [x] (see I4.1 above) Research pass for every phase-2 section (the guide's "search online" ~15x; done 7 lookups): one report per
  topic in docs/impl-notes/research-*.md, then new todo items from them
  - Search online first: vLLM, SGLang, ThunderKittens, FlashInfer, MLX, llama.cpp, MPSGraph, metal-flash-attention:
    their kernels, fusion lists, KV layouts, replay / CUDA-graph usage, issues and posts on Apple GPU performance
- [x] I4.2 (done: research-attention-kv-fusion.md section 2, 5 engines vs ours; the two fusions we lack are bounded, I2.4 / I4.4) Fused-kernel list of Qwen3 (or Qwen2 / Llama) in llama.cpp, MLX and vLLM vs ours: imitate their fusions
  - Search online first: llama.cpp graph dumps / GGML_SCHED debug output, MLX compile graphs, vLLM fused ops
    (fused_add_rms_norm, rotary + cache write, silu_and_mul), TensorRT-LLM plugin list
- [x] I4.3b (2026-11-11; research: WWDC23 10127 "Optimize GPU renderers" on function-constant specialization; no
  published -Os/-O2 data found) Metal optimization level A/B, 2 alternating passes, GPU busy on decode / prefill 2 s /
  30 s / enc 30 s: -O3 (ours) best or tied, -O2 equal to +17 %, -Os 3-4x slower -> -O3 stays. Function constants vs
  templates: our hot kernels are already template-specialized (remaining runtime branches: epilogue flags, edge
  checks; no evidence of a cost there) -> not pursued. Shader compile options: MTLMathMode / fast-math off vs on, optimization level, function constants vs
  templates on the top kernels (steel GEMM, w12 GEMV, flash attention), measured
  - Search online first: Apple Metal compiler options docs (MTLCompileOptions mathMode / mathFloatingPointFunctions),
    WWDC shader-performance sessions, MLX / llama.cpp compile flags, posts on Metal fast-math performance
- [x] I4.4 (bounded 2026-11-13, not built: Mac prefill 30 s = 95 % GEMMs at ~7.7 / 10 TF/s; MLP intermediate round
  trip <= 0.5 %, qknorm_rope_kv 0.3 %; DeepFusionKernel is decode-only, vLLM keeps prefill rope / cache separate.
  Guide-details MLP + attention sections) Whole-MLP kernel (gate|up + SwiGLU + down) for prefill shapes; RoPE + KV write + attention fused (prefill)
  - Search online first: fused MLP kernels (FlashInfer, Liger, TensorRT-LLM fused MoE/MLP), fused RoPE + cache-write
    kernels (vLLM rotary_embedding + reshape_and_cache, FlashInfer append_paged_kv_cache), MLX fast.rope
- [x] I4.5 (done through I4.16, 2026-11-12: research-runtime-replay-concurrency.md; cubecl's ICB copy fix built as gpu.replay=2: bit-identical, no win, opt-in; guide-details replay section) Replay revisited with an online deep dive (ICB / Metal 4 command reuse for LLM decode)
  - Search online first: Metal indirect command buffers for ML (MLX / llama.cpp issues), Metal 4 MTL4CommandBuffer
    reuse, CUDA graphs for decode in vLLM / llama.cpp CUDA backend (bucketing, pointer updates)
- [x] I4.6 Native API loads the per-model / device runtime_options.json (C++ API + the app's Kokoro / later Qwen path)
  - Search online first: how MLX / llama.cpp / ONNX Runtime ship per-device tuned configs (ORT session options files,
    llama.cpp per-device params)
  - Done 2026-11-12 (docs/runtime.md "Per-model settings in the model file"): .lkm v4 string metadata; save(...,
    runtime_options=) stores the per-device settings; Executable::create applies this device's under the caller's
    (RuntimeOptions::modelSettings = false to skip); Executable::setting(key). Tests: C++ [options], Python
    test_model_file_runtime_options; unit / remote / save-load tests pass. The app gets them when the phase 3 export
    passes runtime_options (Kokoro has no tuned file)
- [x] I4.29 Prefill attention vs MLX steel (from I4.7: MLX 19 % / 12 % faster at T = 401 / 2048): flash2 forced at
  <= 2048 keys: attention -4 % at T = 2048, +14 % at 401, e2e in noise (rule unchanged); K stored transposed in
  threadgroup memory (MLX's layout, new `_t1` variants): attention +5-12 % at 2048, +4 % at 401 (scalar scatter stores)
  -> reverted (2026-11-13). Bound: an MLX-level kernel saves ~1.5 % of prefill 300 s, ~0.6 % at 30 s; next try only
  with `prof-lokinfer counters` on both kernels first (report section 4 item 1a)
  - Search online first: MLX steel_attention.h (BQ 32 / BK 16, transposed K, V before softmax), MFA
    AttentionKernel (D-blocked S, 128-key traversal, spilled O) - done by the I4.7 agent
- [x] I4.30 (built opt-in 2026-11-13, user: "try it behind a setting"): `f16.gemm_acc16` = steel f16 GEMM + SwiGLU GEMM
  `_a16` variants (AccumType half) on the default tiles; kernel test (f16-sum bound, checks the setting takes effect).
  Mac, alternating x2: prefill 30 s -13 / -8 %, 300 s -12 / -9.5 % (busy machine). Accuracy: 13 transcripts = golden,
  s300 argmax kept at all 16 positions, but encoder RMS 15-40x torch f16's, s300 logits 10-40x, 14 prefill + 10
  encoder checks fail the contract -> stays off; user decision 2026-11-13: keep it off by default, available as the opt-in setting. Not on the 12-bit direct / tensor paths
  Precision decision (user): f16 accumulators in the prefill GEMMs (MFA's default for all-f16 GEMMs):
  measured -14 % GEMM time on our shapes (up to ~-10 % prefill, inferred); numerically lossy like the 8-bit KV ->
  not done (user 2026-11-13: no lossy changes at this stage)
  - Search online first: MFA GEMMDescriptor registerPrecisionC, f16-accumulation accuracy studies for LLM prefill
- [x] I4.31 (2026-11-13: the kernel is fine: kcase profile 4.10 ms GPU per GEMM = in-model 4.15; the bench's 4.71 ms includes the read-back of its 8 x 16 MB outputs, the 5.65 ms was a contended run; it also times the f16 [K, N] ops, not the 12-bit path: documented in the bench docstring) bench_f16_fused_gpu.py --only gemm reports much slower GEMMs than the in-model profile (qkv M=2048 5.65 vs
  4.15 ms; enc fc1 6.26 vs 4.24): find out why before using it for GEMM A/Bs
  - Search online first: n/a (tooling; compare its kernel / tile choice and timing method with prof-lokinfer)
- [x] I4.7 (2026-11-13, docs/impl-notes/research-apple-kernel-libs.md: MFA + MLX on our shapes; our GEMMs at parity
  or faster at the same precision; MFA needed an IR-level workaround on macOS 27) Study metal-flash-attention and other Apple GPU kernel libraries (profile them on our shapes)
  - Search online first: philipturner/metal-flash-attention, metal-benchmarks, MLX kernels, MPSGraph internals posts

- [x] I3.9 (closed 2026-11-13 with I4.0e: Mac GPU keeps the 12-bit planes + transient unpack above 50 rows, no f16
  copy; iPhone CPU keeps `rows<=120:sme; *:sgemm`, now ahead of llama.cpp at 10 / 30 / 300 s) Discuss the llama.cpp lead on prefill with the user (Mac GPU: w12 unpack vs f16 weights; iPhone CPU: our
  Accelerate GEMMs vs ggml's NEON f16), then act on the agreed plan
  - Search online first: llama.cpp mul_mm.metal / mul_mv_ext and its ggml-cpu f16 NEON GEMMs, MLX steel small-M paths,
    issues comparing llama.cpp vs MLX prefill on Apple Silicon, Accelerate f16 GEMM behaviour (BNNS / AMX) reports
- [x] I3.10 (2026-11-13, user allowed read-only git: `git archive v0.0.1`; perf/tags/v0.0.1.json = the best lokinfer number per device / case from the tag's own perf/results.json, 7 models; Qwen3-ASR did not exist in 0.0.1 -> N.A by definition) Compute the lokinfer 0.0.1 snapshot (perf/tags/v0.0.1.json) for the dashboard's compare views (later: user)
  - Search online first: how other projects keep per-release benchmark baselines (MLX, llama.cpp perf CI, asv)
- [x] I3.8 (DONE 2026-11-14 14:05-14:50, all 30 Mac GPU opt cases with today's defaults: enc 2 / 30 / 300 / 1200 s 8.24 / 47.65 / 447.05 / 2155.5 ms, prefill 2 / 30 / 111 / 300 s 26.69 / 136.91 / 500.79 / 1528.75 ms, decode 2 / 300 / 1200 s 9.84 / 11.62 / 16.42 ms, e2e 5 / 30 / 111 / 300 s / 30 min 254.1 / 1006.5 / 5929 / 15247 / 114412 ms; e2e 1200 s 96.2 s, non-golden at token 763 as known since 2026-11-05) Re-record the Mac GPU Qwen dashboard rows on a quiet machine (night, display asleep, `caffeinate -i -s`):
  the 2026-11-11 daytime record (load 2.3-4.1, display + aerial wallpaper) overwrote the 2026-11-10 rows with slower
  values (decode 30 s 10.59 -> 12.7, e2e 30 s 1083 -> 1159, e2e 30 min 110.7 -> 137 s; enc unaffected). Re-recorded 2026-11-11
  ~11:05 with the Mac free (user)
  - Search online first: how others record stable Apple GPU benchmarks: MLX / llama.cpp benchmark methodology, Apple GPU clock / power-state behaviour (powermetrics), posts on noisy Metal timings
- [x] I3.7 Mac decode: the two standalone rmsnorm dispatches per layer (2026-11-11): bound −0.31..−0.57 ms (3-6 %,
  GPU busy, daytime noise +-0.2 ms); built `*_w12_ss` ops (the producing GEMV leaves the sum of squares; modes:
  last-arrival total / consumer-summed partials): no resolvable gain (the device fence + atomic cost what the dispatch
  saved; partials per simdgroup cost more) -> opt-in `f16.rms_ss`, graph ready for a quiet-machine A/B
  (docs/kernels/gemm.md "rmsnorm sums of squares")
- [x] I3.3 Mac decode qkv path (65 % SOL): per-op GEMV shape for the rmsnorm ops (f16.gemv_w12_rmsop): 4x2 stays
  (others +1.1 to +7.6 %); with the fused-rms and prefetch results, the qkv headroom is the separate rmsnorm's
  latency, not addressable by shape
- [x] I3.2 iPhone audio_cnn conv GEMMs: 64x96 tensor tile for N = 480 (no 512 round-up): enc 30 s −0.4 % (noise),
  opt-in (f16.tensor_96)
- [x] I3.1 iPhone encoder window attention on tensor ops (2026-11-10): enc 30 / 300 s −2.9 / −2.5 % (recorded 51.56 ->
  50.07, 487.1 -> 476.0 ms)
- [x] I2.17 iPhone 12-bit tensor-op GEMM (2026-11-10, lk_f16t_gemm*_w12_nax, up to 112 rows): prefill 2 s −35 %, 5 s
  −9 %; above 112 rows unpack + f16 GEMM stays (B re-unpacked per 64-row tile). Tried: 64 rows per simdgroup (+70 to
  +89 %, registers). Bounded, not built: staging the unpacked B tile in threadgroup memory only halves the per-weight
  unpacks (M / 64 instead of M / 32), not enough at T = 401 (+43 % to recover)
- [x] I2.14 iPhone A/Bs (2026-11-10): auto split default on iOS, im2col_v8 default on iOS, decode_last / gqa_pair off
- [x] I2.15 Encoder I/O (2026-11-10): im2col 16 B per thread (Mac −1.9 %, iPhone −2.2 %), layernorm row in registers
  (0.86 -> 0.47 ms), audio_cnn batch tuning (no gain), rmsnorm vector path reverted (breaks fused-vs-separate bit
  identity)
- [x] I2.16 Prefill attention: q-head pairs share K / V tiles (f16.attn_gqa_pair, opt-in): iPhone +0.5 / +2.7 %, Mac
  +1.3 / +1.4 %: off
- [x] Re-record the Mac GPU Qwen rows on AC power (done 2026-11-10 09:19, worklog)
- [x] I2.13 Decode attention split count (2026-11-10): auto = ceil(n / 128) splits up to 16, macOS default (C = 15600
  −5.3 %, C = 480 / 4096 −0.7 / −0.9 %); [ ] iPhone A/B (iOS keeps 256)
- [x] I2.12 Decode attention without the combine dispatch (last split merges): no gain on Mac or iPhone -> removed
  (2026-11-10, simplifies the partials-as-scratch conversion)
- [x] iPhone: Qwen GPU model tests + kernel tests on the partials-as-scratch graph (409 passed, 2026-11-10)
- [x] I2.4 (bounded 2026-11-10, not built: skipping qknorm_rope_kv entirely saves 0.06-0.2 ms per decode step, <= 1.5 %
  upper bound; the two dispatch removals that were built (no-combine attention, fused rmsnorm) gained 0 / lost) Decode: QKV GEMV + QK-norm / RoPE / KV write in one kernel (≈ 0.2 ms, −2 %; needs head-complete
  threadgroups: occupancy risk)
- [x] I2.5 "ncu mode" per-kernel GPU counters (tooling) (2026-11-09: `prof-lokinfer counters "<kernel case>"` = the
  `kcase:<case>` target (one op of bench_f16_fused_gpu.py's cases, x8 per call, looped) under Metal System Trace + GPU
  Counters: the trace-wide counters are that kernel's own; ~3 min per kernel (xctrace export). First reading: steel GEMM
  qkv M = 401: ALU limiter 93 % while busy, F32 utilization 85 %, F16 utilization 9 %, buffer read limiter 27 %,
  compute occupancy 36 %: the f16 GEMMs are compute-bound on the F32 pipe (float-accumulating simdgroup MMAs) — the
  practical ceiling for f16-in / f32-accumulate; only half accumulation (a semantics change vs the reference) would
  move it)
- [x] I2.6 Multi entry-point graphs (built 2026-11-09, user: "Build it now"): IR `exec @name`, .lkm v3, per-region
  passes / verifier, hoist-init per entry + init CSE (shared weight work runs once), runtime child executables sharing
  init results / constants / arenas, Python `lk.compile_multi` + `model.entry(name)`; tests: lit
  multi_entry_shared.lkir, tests/python/test_multi_entry.py (CPU + GPU + save / load). Gain for Qwen ~0 (weights
  already shared by reference, init does no work); docs compiler.md / python-api.md
  - [x] remote executors: ENTRY message (feature "entries", 2026-11-10; tested on serve + iPhone)
- [x] I2.7 Buffer padding / alignment requirements (measured 2026-11-10: misaligned K +3.5 to +8.7 % per steel f16 GEMM,
  misaligned N +1.3 %; no current GPU f16 model has such shapes: not built; pad K to 32 if a future model does)
- [x] I2.8 iPhone pass (P17; phone granted 2026-11-09 evening): deploy OK (Catch2 735,899 assertions), Qwen GPU model
  tests incl. gpu-w12 20 passed, new kernel tests (nk / w12 / attention / CNN incl. the tensor-op transposed SwiGLU)
  102 passed. In-model A/Bs (iPhone 18 Pro Max, nominal throughout; scratchpad phone/ab_phone.py, RUN2 device times):
  - commit growth 4 vs off, decode C = 480: 33.56 vs 33.58 ms (no effect on iOS) -> stays off
  - w12 vs [K, N] (alternating sessions): decode C = 480 26.69 vs 33.31 ms (−19.9 %); prefill 10 s 103.8 vs 66.6 ms
    (+56 %), 30 s 189.8 vs 151.0 (+26 %): the unpack costs ~38 ms per call on the 105 GB/s bus. LM weights 2.8 ->
    2.0 GB. DECIDED (best E2E, 2026-11-09 ~20:40): w12 is the GPU default; measured e2e kn -> w12: iPhone 5 s 781 ->
    653 ms (−17 %), 30 s 3030 -> 2438 (−20 %); Mac 5 s 291 -> 272 (−6.5 %), 30 s ~1255 -> ~1130 (−10 %)
  - [N, K] decode: 32.95–33.03 vs 33.31 ms (−1 %): not worth the prefill +2 %
  - attention head-dim split, prefill 300 s: 836 vs 821 ms (+1.8 %) -> stays off
  - [x] (fixed 2026-11-09 ~21:17: one mapping per file + one GPU wrap per constant memory per process, runtime.md
    "Memory"; Mac test via lokinfer-serve; iPhone: 3 Qwen decode copies = 2.79 GB GPU allocations total (was 10.84),
    all three run, identical logits) a GPU timeout ("MTL4CommandQueueErrorDomain 1") with 3 copies of the decode graph loaded in one session (also 3
    identical default graphs; each alone and any pair fine). Cause measured (MEMORY): every loaded model wraps its own
    MTLBuffers over the same weight blobs: gpu_allocated 0.51 -> 3.95 -> 7.40 -> 10.84 GB for 1 / 2 / 3 copies, beyond
    what the iPhone GPU keeps resident -> paging -> watchdog. Fix to build (Mac-testable with lokinfer-serve): share
    one mapping + GPU wrap per blob across the executor's models (production loads each model once: not urgent)
- [x] (2026-11-10: docs/impl-notes/phase2-gpu-forward-pass.md + phase2-fusion-and-io-audit.md; runtime / compiler /
  profiling / kernels docs updated as features landed) Docs: design notes per section (docs/impl-notes/phase2-*.md), runtime.md / compiler.md / profiling.md /
  qwen3-asr.md updated as features land

### Speech-to-text in lokinfer — Qwen3-ASR phase 3 (designed 2026-11-06; started 2026-11-14 night; status: impl-notes/phase3-plan.md)
Design + decisions: docs/impl-notes/speech-to-text-design.md; research: docs/impl-notes/research-speech-to-text.md.
**Ultimate goal (user): the full E2E binary faster than the PyTorch / MLX pipelines end to end (warm: model loaded,
call → text), with the same output as today's Python path (english-practice: transformers, English, greedy,
transcription_only).** Mac first, English only, Qwen3-ASR only with generic shared layers.
- [x] (COMPLETE 2026-11-15, step 7; IMPLEMENTED 2026-11-14: lokinfer_speech, tests green Mac + iPhone; docs/impl-notes/phase3-plan.md F1) Shared audio layer: WAV reader (FLLR / EXTENSIBLE / 8-16-24-32-bit / float), mean downmix, Kaiser-sinc polyphase
  resampler (kaiser_best constants; tests vs torchaudio ~1e-6), parameterized log-mel (≤ 1e-5 vs the HF extractor),
  quiet-point splitter (= reference.split_long)
  - Search online first: WAV parsing edge cases (libsndfile / dr_wav / miniaudio source), resampler design (libsamplerate, soxr, Kaiser-sinc polyphase references), what whisper.cpp / qwen-asr / mlx-audio do for input audio
- [x] (COMPLETE 2026-11-15, step 7; IMPLEMENTED 2026-11-14 except the generation loop (-> F3 / F4); phase3-plan.md F2) Shared text layer: byte-level BPE tokenizer in C++ (binary converted from tokenizer.json; NFC; Qwen2
  pre-tokenizer; tests + fuzz vs the Rust `tokenizers`), streaming detokenizer, generation loop (chunked prefill,
  session-owned KV cache, eos / max / capacity / cancel stops)
  - Search online first: byte-level BPE in C++: tokenizers-cpp, llama.cpp's llm_tokenizer_bpe (Qwen2 pre-tokenizer regex), sentencepiece / tiktoken C ports, NFC handling, test suites other ports use
- [x] (BUILT 2026-11-15 as P5, OPT-IN LOKINFER_STT_PIPELINE=1: argmax_f32_gpu + decode.gpu graph + runAsync; see the perf plan below) Device-side argmax in the decode graph (4 bytes read back per token); token id fed back on the device;
  pipelined decode (step N+1 enqueued before reading token N), then K steps per commit with the ICB replay
  - Search online first: device-side sampling / argmax: llama.cpp's Metal argmax + graph reuse, MLX generate loops (async eval), CUDA graphs for decode in vLLM / TensorRT-LLM, posts on removing per-token host round trips
- [x] (COMPLETE 2026-11-15, step 7; IMPLEMENTED 2026-11-14 as src/speech/speech_to_text.cpp + models/qwen3_asr/export.py; phase3-plan.md F3) models/qwen3_asr: `SpeechToText::load` / `transcribe(pcm, frames, rate, channels, options)` (prompt ids,
  N_a, chunk layout, chunked prefill, `max_new_tokens = 128 + 8·s`, transcription_only parsing, capacity-based split);
  a features-in path for golden tests; Python mirror
  - Search online first: speech-to-text APIs: whisper.cpp's C API, mlx-audio / qwen-asr / faster-whisper interfaces (options, streaming, long audio splitting), Qwen3-ASR's official inference code and chat template
- [ ] (DEFERRED 2026-11-14 night, mine: <= 56 MB of ~3.6 GB, needs model.py build_* restructured into one compile_multi; phase3-plan.md F6) Phase 3: compile the encoder and generate graphs as one multi-entry executable (shared arena: <= ~56 MB saved, I4.32)
- [x] (COMPLETE 2026-11-15, step 7; IMPLEMENTED 2026-11-14 as LoadOptions::warmup) Phase 3: SpeechToText load makes one throwaway call per graph on macOS (decode on a C = 1 KV cache: 48-53 ms
  at load; the first real call 66-70 -> 12 ms; I4.39: driver wiring on first use, not moved by any residency trick).
  Not on iOS: no such cost there, the warm-up made the first real call 34 -> 41 ms (I4.40)
  - Search online first: ebiten issue 3866 (first use after idle: driver-internal wiring), kapitsa PR 206 / ollama
    issue 18744 (macOS 27 unwiring), llama.cpp / MLX warm-up runs (llama-bench warmup, mlx_lm generate warmup)
- [x] (COMPLETE 2026-11-15, step 7; IMPLEMENTED 2026-11-14 as src/speech/model_store.cpp + download.mm; phase3-plan.md F7) Model cache: `--model <name>` downloads the pinned HF snapshot and converts it once (C++: HTTP download,
  safetensors reader, weight folding, tokenizer binary) into `~/.cache/lokinfer/models/<name>`
  - Search online first: model caches: Hugging Face hub cache layout and its C / C++ clients, llama.cpp's -hf download flow, whisper.cpp model download scripts, checksum / resume handling
- [x] (COMPLETE 2026-11-15, step 7; IMPLEMENTED 2026-11-14 as tools/speech_to_text.cpp; phase3-plan.md F5) `utils/speech-to-text` binary: `--input FILE|-`, `--raw-f32 --rate --channels`, `--model`, `--device`,
  `--max-pass-seconds`, `--max-new-tokens`, `--format txt|json`, `--timings`
  - Search online first: speech-to-text CLIs: whisper.cpp main / whisper-cli options, faster-whisper CLI, mlx-audio CLI (input formats, output formats, device flags)
- [x] (COMPLETE 2026-11-15, step 7; IMPLEMENTED 2026-11-14; phase3-plan.md F8: golden clips via the API exact, one pass vs split WER measured) Correctness: generated ids = transformers greedy `generate` on the golden clips (near-tie rule), text =
  `decode(transcription_only)`; > 20 min in one pass vs split (accuracy check)
  - Search online first: ASR correctness: Qwen3-ASR's official eval (transformers generate settings), WER tooling (jiwer), how whisper.cpp / mlx-audio validate against reference outputs, greedy near-tie handling
- [x] (COMPLETE 2026-11-15, step 7; FIRST ROUND 2026-11-14: lokinfer ahead of transformers MPS 1.30-1.88x and mlx-audio 1.05-1.52x in every case; other baselines pending; phase3-plan.md F9) E2E benchmark (warm; 2 s … 30 min + 48 kHz stereo) vs qwen-asr / transformers MPS + CPU, mlx-audio Python +
  Swift, llama.cpp mtmd; on the dashboard; lokinfer must win
  - Search online first: E2E ASR benchmarks: whisper.cpp / mlx-audio / faster-whisper benchmark methodology, Open ASR Leaderboard RTF measurement, long-audio chunking benchmarks
- [x] (DONE 2026-11-15: PASS, Mac + iPhone identical to Python on 55 / 55; user approved the reading) Qwen-ASR STT E2E correctness test (user's spec): tests/e2e/qwen_asr/, docs/qwen-asr-e2e-test.md
- Phase 3 perf plan (docs/impl-notes/phase3-perf-ideas.md, 2026-11-15 audit; user: do it after the tests and the user's check; no speculation):
  - [x] P1 (DONE 2026-11-15: Mac load 551 -> 214 ms, -61 %; footprint same; default tier green; iPhone not measured yet: phone away) map weight blobs MAP_SHARED
    - Search online first: geistlib issue 541, llama.cpp src/llama-mmap.cpp, Apple MTLResidencySet docs (private vs shared mappings)
  - [x] P2 (DONE 2026-11-15: LOKINFER_STT_LOAD_TIMES=1 stage timers; warm fresh-process load 223 ms = tokenizer 16 + encoder 64 + generate 45 + decode 10 + warm-up 80; first load after a new build 1.38 s = Metal shader compile, once per build -> binary archive idea) attribute the fresh-process load
    - Search online first: MLX mlx/io/load.cpp parallel pread, llama.cpp PR 18012, F_RDADVISE usage, WhisperKit / Core AI load paths
  - [x] P3 (CLOSED 2026-11-15: no cliff; the audit number was the GPU clock after a long decode, diary qwen3-asr-f16-mac-gpu.md) encoder 30 s -> 60 s cliff
    - Search online first: Qwen3-ASR encoder windowed attention (qwen_asr / transformers modeling), MLX / llama.cpp Whisper-style encoder kernels at long N
  - [x] P4 (CLOSED 2026-11-15: no exact cheap fix (clock ramp after idle; a prepare() can't hold the clock through speech); EXPLAINED 2026-11-15 with powermetrics: the GPU power budget steps the clock down to ~1040-1200 MHz after a few s of sustained load -> encoder / prefill up to 1.5x slower, decode unaffected; idle ramp ~15 ms at call start; 21 ms first decode step = 0.07 %, dropped) no GPU idle between stages + bounded pre-warm
    - Search online first: Asahi drm/asahi hw/mod.rs power tables, macmon, WWDC21 10157 / WWDC25 226 GPU performance state, Anukari Apple GPU clock posts
  - [x] P5 (BUILT 2026-11-15, OPT-IN LOKINFER_STT_PIPELINE=1: same tokens; Mac decode -1..-3 %/step but the power budget is spent sooner; iPhone on-device (GREEDY_TOK depth 1 vs 0): only -0.2..-0.7 % more: the per-step gap is already hidden; stays opt-in) pipelined greedy decode (GPU argmax, token stays on the GPU)
    - Search online first: MLX transforms.cpp / eval.cpp (MAX_ACTIVE_TASKS), Metal 4 MTL4CommandQueue commit:count: / indirect dispatch, mlx-lm generate_step, arXiv 2605.30571, arXiv 2608.08730
  - [x] P6 (CLOSED 2026-11-15: iPhone bound with the combine kernels skipped (timing only): 33.55 -> 33.42 ms per step at s30, 34.74 -> 34.21 at s111 = <= 0.4-1.5 %; Mac bounded <= 3 % in phase 2 (I4.55)) fold combine + o-projection into decode attention
    - Search online first: FlashDecoding++ / flash-decoding combine fusion, llama.cpp Metal flash-attn-ext vec + o-proj, MLX sdpa_vector 2-pass
  - [ ] P7 (PARKED 2026-11-15: only audio > ~5 min iPhone / > 20 min Mac is split; the app doesn't record that long) lockstep batched decode of split passes (identity-preserving wide GEMV, B = 2..7)
    - Search online first: mlx-audio PR 783, transcribe.cpp run_batched_step_loop, MLX issues 4265 / 4819, mlx-lm PR 443
  - [x] P8 (CLOSED 2026-11-15: english-practice never sends a context prompt (no prompt= in the web code), so nothing to reuse) prefix KV reuse with a context prompt
    - Search online first: llama.cpp prompt cache / --cache-reuse, antirez qwen-asr LCP prefill reuse, mlx-lm prompt_cache
  - [ ] P10 (PARKED 2026-11-15: prefill pruning + quiet CPU already in; powermetrics now usable for clock checks; left = tooling only: iPhone sustained bench, signposts) iPhone sustained bench; signposts
    - Search online first: antirez qwen-asr last-layer pruning, NeurIPS 2026 M4 contention study, WhisperKit sustained benchmarks, arXiv 2603.23640, macmon
  - [x] P11 (BUILT 2026-11-15, default on Mac + iPhone: same tokens (tests, golden, STT E2E 55/55 both devices); iPhone head 5.90 -> 2.63 ms per step (~-10 % decode); Mac neutral under sustained load (ALU-bound unpack at the lowered clock); +~250 MB) certified-exact LM head
  - [x] P11b (TRIED 2026-11-15, dropped: 8-bit screen 1.68 / 1.78 ms fresh / sustained vs dense 1.83 / 1.74 and 6-bit 1.24 / 1.33: more bytes, int8 -> float costs like the unpack; code removed) Mac: 8-bit (char4) screen
  - [x] Metal binary archive for the first load (CLOSED 2026-11-15, analysis: the first load after a build / install pays ~1.1 s of shader compile once; the macOS / iOS system shader cache keeps it warm afterwards (64 ms), a runtime-filled archive is invalidated by a rebuild exactly like that cache, so only a prebuilt per-GPU-family archive shipped with the app would help: ~1 s once per app update, not worth the offline harvesting)
    - Search online first: certhead (github nickharris808/certhead) bytes-vs-time notes, MLX qmv int8 kernels (quantized.metal), llama.cpp Metal q8_0 mul_mv kernel
    - Search online first: certified top-k / screening LM heads (certhead), MIPS screening with error bounds, llama.cpp / MLX LM-head costs
- Later: speed modes on top of the configurable options (deliberate splitting with parallel / batched passes,
  decoding beyond greedy, e.g. speculative), benchmarked as their own category, not against the reference-matched rows
- Later: iPhone binding, english-practice switch, timestamps, VAD, other languages, cold start

### Q8 — Docs
- [x] (2026-11-07: all listed gaps closed — perf-dashboard.md, baselines.md, iphone-baselines.md, status header,
  per-kernel profiles, the "Memory" section) `docs/models/qwen3-asr.md` (contract, gate results, correctness, memory, gap, bf16 side measurement),
  `docs/correctness-testing.md` (f16 calibrated-bound rule), `docs/perf-dashboard.md`, `docs/baselines.md`,
  `docs/runtime.md` if touched, `README.md` (models list) (2026-11-06: README, correctness-testing.md, baselines.md § 8,
  qwen3-asr.md mostly done; missing: perf-dashboard.md never mentions Qwen3-ASR; baselines.md table row 27 still says
  "not on the dashboard yet"; qwen3-asr.md status header says iPhone model tests / baselines / timings pending, no
  per-kernel profile or 300 s memory numbers; iphone-baselines.md llama.cpp section still says "no iPhone timing yet")

## Llama 3 f16 port (user, 2026-11-15; method: docs/how-to-port-model.txt; each item through docs/implementation-instructions.txt)

Models: Mac `meta-llama/Llama-3.1-8B-Instruct`, iPhone `meta-llama/Llama-3.2-1B-Instruct` (f16; weights ship bf16).
Forward pass only (no tokenizer / sampling / chat pipeline). Plan + status: `impl-notes/llama3-f16-port-plan.md`.

- [x] L0 (2026-11-15) Todo list (this section + the dashboard TODO) and the plan doc
- [x] L1 (2026-11-15: configs + reference semantics in the plan doc; needs a RoPE op from a precomputed f32 inv_freq table, head_dim 64 attention, GQA 4:1, untied head) Study the model (Llama 3.1 / 3.2 architecture: GQA, RoPE llama3 scaling, SwiGLU, tied vs untied head)
  - Search online first: HF transformers modeling_llama.py (LlamaRotaryEmbedding rope_type "llama3"), Meta llama-models reference model.py, the 3.1 / 3.2 model cards (config: layers, heads, head_dim, rope_theta, rope_scaling)
- [x] L2 (2026-11-15: reference greedy loop = transformers generate, 1B 80 / 80 and 8B 60 / 60 tokens, f16 MPS) Reference model: transformers LlamaForCausalLM at the pinned revisions, the exact settings we port (f16 weights, eager attention), run on the Mac (8B and 1B)
  - Search online first: transformers Llama fp16 known issues (overflow, attention implementation), the pinned commit of each repo
- [x] L3 (2026-11-15: impl-notes/llama3-f16-port-plan.md 'L3': reused Qwen's LM kernels; new: no QK-norm, llama3 RoPE table, head_dim 64, untied 128k head) Study for the port: what lokinfer already has (Qwen3-ASR LM kernels: GEMM / GEMV, decode / prefill attention, rmsnorm, rope, SwiGLU), what is new (head_dim 64 for 1B, llama3 RoPE frequencies, untied 128k-vocab head, no QK-norm, no biases), risks
  - Search online first: llama.cpp llama arch (llm_build_llama), MLX mlx-lm models/llama.py, how they handle llama3 rope scaling and head_dim 64
- [x] L4 (2026-11-15: 8B Mac prefill 16 / 128 / 512 / 2048, decode C 128 / 1024 / 4096 / 16384; 1B iPhone prefill 16 / 128 / 512 / 2048, decode C 128 / 1024 / 4096 / 8192; GPU only for now (mine)) Important shapes: prefill lengths and decode contexts per device (8B Mac / 1B iPhone; real chat use)
  - Search online first: llama-bench default cases (pp512 / tg128), MLX-lm benchmarks, typical on-device chat context lengths
- [x] L5 (2026-11-15: 1B 4 cases 3.2 min, 8B 4 cases ~15 min; f16 tokens vs f64 argmax differ only at near-ties (gaps 0.007 / 0.0025)) Golden data: decide precision + correctness rule (f16 calibrated bounds + near-tie rule, docs/correctness-testing.md), then float64 truth (streamed upcast) + torch f16 outputs + top-2 gaps on the shapes
  - Search online first: Qwen3-ASR golden setup (models/qwen3_asr/reference.py), big-models.md memory rules for an 8B f64 reference
- [x] L6 (2026-11-17 09:54: Core AI iPhone re-time done (L6a); 2026-11-16 reopened (user: the fastest frameworks are the baselines; Core AI, the expected fastest, was skipped): 2026-11-15: llama.cpp / MLX / torch MPS recorded; lokinfer iPhone 1B recorded (decode C=128 22.7 ms, prefill 2048 424 ms); iPhone llama.cpp recorded (new text-LLM harness lokinfer-baselines/llamacpp-ios --llama-llm, verify = golden tokens): lokinfer ahead on prefill -17..-35 %, decode a tie (-2..+0.4 %); MLX Swift on the iPhone recorded (new harness lokinfer-baselines/llama3-mlx-swift, verify = golden tokens): lokinfer ahead on all 8; the 1B on the Mac not needed (not a dashboard device)) Baselines on the shapes: llama.cpp (F16, Metal), MLX (mlx-lm f16), torch MPS f16, iPhone: llama.cpp + mlx-swift (1B); on results.html
  - Search online first: llama.cpp convert_hf_to_gguf --outtype f16, llama-bench, mlx-lm generate / benchmark, mlx-swift-examples LLMEval
  - [x] L6a (2026-11-16: recorded, lokinfer ahead on every case; Mac 8B: prefill 16 / 128 / 2048, decode C=128 / 1024 clean (decode 4096 / 16384, prefill 512 page on a 32 GB Mac: the 8B specialization is 31 GB; their best calls are still slower than lokinfer); iPhone 1B all 8 cases; 2026-11-17 09:54 iPhone re-time with the one-call prefill DONE + recorded (verify match): prefill 16 / 128 / 512 / 2048 = 26.15 / 33.46 / 110.70 / 449.16 ms (was 55.9 / 61.9 / 143.1 / 488.0), decode C=128 26.36 (unchanged) -> vs lokinfer 23.33 / 38.89 / 109.22 / 423.92: Core AI now AHEAD at prefill 128 (-14 %), prefill 512 within 1.4 % (re-measure) -> L15 reopened; earlier: the first attempt lost the phone connection right after load (CoreDevice 'connection invalidated'; the phone was on battery) -> the phone is unreachable ('available (paired)', not connected: unplugged / locked); waiting for it (checked every 5 min; still unreachable at 23:35), then retrying) Core AI (coreai-models f16 export): Mac 8B + iPhone 1B
- [x] L7 (2026-11-15: models/llama3/model.py basic graph + fold; new op rope_tab (CPU + GPU, tests); 1B basic on the Mac GPU = the golden tokens on 4 / 4 cases) Basic implementation (models/llama3: basic f16 graph, ops one by one, op tests incl. head_dim 64)
  - Search online first: lokinfer models/qwen3_asr/model.py build_generate basic path, docs/impl-notes/qwen3-asr-f16-kernels.md op contract
- [x] L8 (2026-11-15; near-tie token rule: Mac GPU 1B basic 4 / 4, 1B opt 4 / 4, 8B opt 4 / 4 (tests/models/test_llama3.py); iPhone GPU 1B opt: short identical, medium = the f64 near-tie at token 8 (bench/models/bench_llama3_iphone.py); logit bounds at 80 golden rows per case vs f64 (<= 4x torch f16's RMS error; worst 2.1x 1B opt, 1.5x 8B), tests/models/test_llama3.py *_logit_bounds) E2E model test vs the goldens (Mac 8B, iPhone 1B; optimized-variant-only rule for big models)
  - Search online first: tests/models/test_qwen3_asr.py structure, docs/correctness-testing.md f16 rules
- [x] L9 (2026-11-15: Qwen's optimized LM without QK-norm: rmsnorm+QKV GEMM, rope_kv_opt (new), attention_gqa_opt, o GEMM + residual, rmsnorm+gate|up GEMM + SwiGLU, down GEMM + residual, last-layer tail pruning, [N, K] weights) Fusion plan (decide the fused kernels: reuse Qwen's opt kernels where they fit)
  - Search online first: llama.cpp Metal kernel list for llama decode, MLX fused ops (rms_norm, rope, sdpa_vector)
- [x] L10 (2026-11-15: rope_kv_opt_f16_gpu, bit-identical to rope_tab + kv_write (6 cases, hd 64 / 128); opt graph passes the goldens: 1B 4 / 4, 8B 4 / 4) Fused kernels implemented + tested; E2E test still green
  - Search online first: the Qwen opt kernels (f16_fused.metal) and their tests
- [x] L11 (2026-11-16 done: worst kernel fixed = the few-row GEMM (prefill 16 69 -> 44 ms); 2026-11-15: prof-lokinfer targets llama3_{8b,1b}_{prefill,decode}; 8B prefill 2048: GEMMs 94 % of the time at 7.7-7.9 TF/s (peak ~10), attention 6 % at 50 % SOL; decode at ~405 GB/s = bandwidth) First kernel optimization pass (profile, fix the worst)
  - Search online first: docs/model-inference-optimization-guide.txt, prof-lokinfer on the new model
- [x] L12 (2026-11-15; 8B Mac: runtime_options.json from Qwen's + gpu.early_commit 0 + work budget 1000 GFLOP: decode 41 ms, ahead on 7 / 8 cases; the .lkm 'stored options not applied' / 'mmapped slower' findings re-tested: not reproduced, swap artifacts (options applied, .lkm decode 42.5 ms)) First model optimization pass (E2E profile, runtime options, autotune per device)
  - Search online first: docs/autotuning.md, docs/benchmarking.md iteration protocol
- [x] L13 (2026-11-16: every DEFAULT_META case recorded for lokinfer, llama.cpp, MLX / MLX Swift, Core AI, torch MPS (Core AI Mac: 3 paging cases not recordable, baselines.md § 9); main page: Llama 8B Mac + 1B iPhone, 8 rows each, all 'best') Benchmarks on the dashboard (results.html all shapes; main page <= 15 per device class)
  - Search online first: bench/perfdb.py DEFAULT_META, bench/models/bench_qwen3asr.py
- [x] L14 (2026-11-17 12:59: done with L15 (ahead on all 16 cases); 2026-11-16: prefill 512 settled: with 30 s idle before each case, 3 interleaved rounds, lokinfer 777.9 / MLX 857.3 / llama.cpp 929.0 ms (recorded); the earlier 'behind' was the bench window's thermal start state (powermetrics: lokinfer faster and ~16 % less energy per call sustained); decode ne4 / split sizes noise; 8B prefill 16 69 -> 44.4 ms with the new few-row MMA GEMM lk_f16o_gemm_fr (llama.cpp PR #29869 structure; llama.cpp 53.8); iPhone 1B prefill 16 24.0 -> 23.3; certified head: iPhone decode -12 % (C=128 19.9 vs llama.cpp 23.1), Mac neutral; next: prefill 512 / 2048 GEMM tiles (7.8 of ~10 TF/s)) Kernel optimization to the best (user, 2026-11-15: "implement the hell out of this model and beat the fastest reference frameworks")
  - Search online first: per kernel: llama.cpp Metal kernels (mul_mv_f16, flash_attn_ext), MLX (sdpa_vector, qmv / gemv), metal-flash-attention
- [x] L15 (2026-11-17 10:50: DONE: merged into the main tree (patch: f16_tensor.metal thin kernel templated on its block, f16.gemm_thin_tile rule, runtime_options.json iphone-gpu "*:32x32_ks1", test_f16_nk_gpu.py variants, diary llama3-f16-iphone-gpu.md); recorded iPhone 1B: prefill 16 / 128 / 512 / 2048 = 23.33 / 32.44 / 109.69 / 425.04, decode 19.90 / 20.30 / 21.55 / 23.48 ms -> ahead of Core AI (26.15 / 33.46 / 110.70 / 449.16, decode 26.36) and every other baseline on all 16 cases (512 by 0.9 %: compute peak for both, 5 levers tried); Mac kernel tests 2079 passed; LokiHost redeploy from main running; 10:33: iPhone 1B prefill 128 fixed in-model (agent, worktree ~/i/lokinfer-l15, to merge): thin tensor GEMM without K split, new f16.gemm_thin_tile = "*:32x32_ks1" on iphone-gpu: tune 39.37 (ks4) -> 34.24 (ks2) -> 32.83 ms (ks1) vs Core AI 33.46; 672 nk kernel tests passed on the phone, verify short / medium OK; prefill 512 a tie at the compute peak (5 levers tried, nothing kept); next: cooled 8-case bench + --record, then merge; 09:55: the risk materialized: Core AI iPhone 1B prefill 128 = 33.46 vs lokinfer 38.89 ms, prefill 512 110.70 vs 109.22 (thin); next: re-measure lokinfer 128 / 512 (30 s cool-down), then profile + optimize the 1B prefill at 128 rows on the iPhone; 2026-11-16: ahead of llama.cpp / MLX / MLX Swift / Core AI / torch MPS on all 16 dashboard cases; open risk: the iPhone Core AI prefill re-time (L6a) removes ~26 ms per prefill and could put Core AI ahead at prefill 128 (est. ~36 vs our 38.9 ms) -> then optimize that case) Model optimization until lokinfer beats the fastest baseline on every case, both devices
  - Search online first: docs/impl-notes/beating-llama-cpp.md, beating-apple-gpu-stack.md, the optimization diaries
- [x] L16 (2026-11-17 12:59: DONE: plan doc closed (L6 Core AI re-time, L14-L15 final numbers), docs/models/llama3.md iPhone table updated (Core AI re-time, prefill 128 32.4, decode with full GQA); 2026-11-16: docs/models/llama3.md written, README entry, baselines.md § 9, kernels/gemm.md + attention.md + runtime.md (few-row GEMM, RoPE ops), big-models.md (weights twice, disk), benchmarking.md (30 s protocol); time-accounting.md entry for the port (done 00:05), how-to-port-model-details.md step 0 got the forgetmenot rule; home-path scan of the public repo: fixed how-to-port-model-details.md, bench_llama3_baselines.py (now localconfig baselines_dir), phase3-plan.md (that line is also in commit c54f4ef); read-through of how-to-port-model-details.md done 00:33 (added: profiler-gap artifact + overhead / powermetrics method in step 12, re-measure before treating a case as lost in step 15); left: close the plan doc once L6a / L15's iPhone re-time is in (the iPhone unavailable: user 2026-11-17 09:08 "no iphone", /tmp/lokinfer-phone-disabled; deferred until the phone is back)) Final doc sweep + docs/models/llama3.md

## Llama 3 8-bit port (user, 2026-11-15 goal; started 2026-11-17 09:10, "keep going"; method: docs/how-to-port-model.txt; each item through docs/implementation-instructions.txt)

Models (user's choice, MLX affine int8, group 64): Mac `mlx-community/Meta-Llama-3.1-8B-Instruct-8bit`, iPhone
`mlx-community/Llama-3.2-3B-Instruct-8bit`. Forward pass only. **Goal (user): "optimize the hell out of this model
and beat the fastest reference frameworks"**: steps 14-15 (B14 / B15) are required, on both devices. iPhone unavailable now (user, 2026-11-17 09:08: "no
iphone", /tmp/lokinfer-phone-disabled): Mac first, iPhone items deferred. Plan + status:
`impl-notes/llama3-q8-port-plan.md`.

- [ ] Open (2026-11-17 14:31): an 8-bit opt graph built while the 8-bit BASIC graph (models/llama3 build_generate(..., "basic") on load_weights_q8) is alive returns all-zero logits; the opt graph alone, two opt graphs of two loads, and every opt op run alone next to the basic graph are correct; freeing the basic graph first fixes it (tests/models/test_llama3.py: basic fixture class-scoped). Not GPU memory (17 GB of 26.8 GB working set; a null-buffer check added in executable.cpp never fired). Repro: scripts/repro/llama3_q8_basic_then_opt.py basic_then_opt norun. Next: instrument the full opt graph (per-op outputs) with the basic graph alive. 2026-11-18 21:05: narrowed: NOT reproduced at 3B 8-bit (3.4 GB per load) nor at 8B 4-bit (the same buffer count as 8B 8-bit, half the bytes): it depends on the total bytes (~17 GB with both 8B 8-bit graphs), not the buffer count; consistent with allocations silently not resident past a byte limit (Apple GPUs read zeros from non-resident memory), unconfirmed. Metal shader validation (MTL_DEBUG_LAYER + MTL_SHADER_VALIDATION) on the 8B case was stopped after 9.5 min: it roughly doubles memory (swap 16.8 / 17.4 GB on the 32 GB Mac); do not rerun it here. Only two 8B 8-bit graphs in one process hit it (the test fixture already frees the basic graph first): low priority
  - Search online first: Metal residency-set / MTLBuffer aliasing issues with many no-copy wrapped mmapped buffers (Apple developer forums, MLX / llama.cpp issues on wrapped mmap buffers)
- [x] B0 (2026-11-17 09:10: this section, the dashboard item, impl-notes/llama3-q8-port-plan.md) Todo list (this section + the dashboard TODO) and the plan doc
- [x] B1 (2026-11-17 09:14: w = scale * q + bias, q uint8 natural order in the U32 words, f16 scales / biases per 64; embedding + 8B lm_head quantized, 3B head tied; MLX / llama.cpp kernel structures and dispatch noted; Core AI has no int8 weight preset -> not a baseline here; plan doc B1) Study the format: MLX affine quantization (packed uint32 weights, f16 / bf16 scales + biases per 64-weight group, which layers are quantized, the embedding / head handling), the two checkpoints' configs
  - Search online first: mlx `mlx/backend/metal/kernels/quantized.h` (affine_qmv / qmm), mlx-lm `utils.py` quantize / `models/llama.py`, the two HF repos' config.json "quantization" blocks
- [x] B2 (2026-11-17 09:20: models/llama3/reference_q8.py: quantized storage, dequant on the fly in the compute dtype (f64 CPU / f16 MPS), shared R.forward / R.greedy; dequant = mx.dequantize bit for bit after f16 rounding on 600 M weights; torch q8 f16 greedy = mlx-lm's tokens (8b_short, 35 / 35 compared); mlx-lm vs the f16 model: same 13 tokens then its own path) Reference model: mlx-lm with these exact checkpoints (the format's own implementation), greedy loop = mlx-lm generate; plus a float64 path on the dequantized weights for goldens
  - Search online first: mlx-lm generate / `mx.dequantize` semantics, MLX issues on affine int8 accuracy
- [x] B3 (2026-11-17 09:21: plan doc B3: reuse the f16 graph + the w12 op family layout as *_q8_opt ops; decode = K-split int8 GEMV with sum(x) per group shared by all rows; 2-16 rows = few-row MMA with exact byte -> half; prefill = unpack-to-f16 + steel first, a dequantizing loader if it shows) Study for the port: what the f16 Llama port gives (graph, attention, RoPE, few-row / GEMV structure) vs what is new (int8 GEMV / GEMM with per-group scale + bias, quantized embedding / LM head, 3B config on the iPhone), risks
  - Search online first: llama.cpp Q8_0 Metal kernels (kernel_mul_mv_q8_0, mul_mm q8_0), MLX qmv_fast / qmm_t, lokinfer's w12 GEMV / GEMM (docs/kernels/gemm.md)
- [x] B4 (2026-11-17 09:21: bench/perfdb.py DEFAULT_META "Llama-3.1-8B-Instruct-8bit" (the f16 8B's cases, comparable) and "Llama-3.2-3B-Instruct-8bit" (decode to C=8192)) Important shapes: 8B Mac (same cases as f16), 3B iPhone (prefill 16 / 128 / 512 / 2048, decode C up to 8192)
  - Search online first: llama-bench / MLX quantized benchmark cases; the f16 DEFAULT_META
- [x] B5 (2026-11-17 09:38: goldens.py --format q8, 15 min: 4 cases (prompts 46 / 515 / 2089 / 4233), torch f16 on the f16-rounded dequant + float64 on the exact (G-true) and f16-rounded (G-f16w) dequantized weights -> q8_8b_<case>.npz; torch f16 tokens = the f64 argmax at every position, min top-2 gap 0.012) Golden data: correctness rule for quantized weights (reference = the dequantized model: float64 on dequantized weights, plus mlx-lm's own tokens), near-tie rule
  - Search online first: docs/correctness-testing.md, models/llama3/goldens.py
- [x] B6 (2026-11-17 12:59: DONE: Mac (llama.cpp Q8_0 + MLX) and iPhone (llama.cpp Q8_0 + MLX Swift) recorded; MLX Swift decode C=8192 on the 3B dies on the phone (memory; alone too) -> unsupported; 11:58: iPhone 3B MLX Swift recorded (verify match): prefill 93.21 / 125.48 / 387.42 / 1508.00, decode C=128 / 1024 / 4096 = 32.80 / 33.57 / 36.85 ms; decode C=8192: the app died (memory, no exit line) -> retry alone queued; fastest iPhone baseline per case so far: prefill 16 / 128 llama.cpp (56.7 / 122.1), 512 / 2048 MLX Swift (387.4 / 1508.0), decode llama.cpp (32.5 / 33.3 / 36.6 / 40.8); lokinfer's own iPhone 3B run queued; 11:52: iPhone 3B llama.cpp Q8_0 recorded (verify match): prefill 16 / 128 / 512 / 2048 = 56.74 / 122.08 / 433.36 / 1852.41, decode C=128 / 1024 / 4096 / 8192 = 32.48 / 33.33 / 36.59 / 40.81 ms; MLX Swift running; 11:46: 3B Q8_0 GGUF converted (3.4 GB); 3B q8 goldens done (12 min; torch f16 tokens = the f64 argmax at every position, min gap 0.038); iPhone harnesses take LLAMA3_DATA (verify data dir; MLX Swift + llama.cpp apps rebuilt); iPhone 3B baselines running (llama.cpp Q8_0, then MLX Swift; one model on the phone at a time; ~20 min); 11:31: iPhone 3B started: mlx-community 3B 8-bit checkpoint present (3.4 GB), meta-llama/Llama-3.2-3B-Instruct downloaded (rev 0cb88a4, tokenizer + Q8_0 GGUF source); benches generalized (bench_llama3_baselines.py / bench_llama3_iphone.py --size 3b-q8, goldens XLONG 3b); Q8_0 GGUF conversion + 3B q8 goldens queued behind the Mac decode re-measure; next: MLX Swift + llama.cpp iPhone runs on 3B; 09:50: Mac recorded (--record): llama.cpp Q8_0 prefill 16 / 128 / 512 / 2048 = 52.6 / 241.1 / 1003.1 / 4533.8 ms, decode C=128 / 1024 / 4096 / 16384 = 33.5 / 39.3 / 43.2 / 50.3 ms; MLX prefill 81.1 / 254.1 / 1099.0 / 4528.3, decode 23.8 / 25.0 / 26.0 / 32.3 ms -> the fastest per case: prefill 16-512 llama.cpp, prefill 2048 + all decode MLX (MLX decode 23.8 ms = ~336 GB/s); left: iPhone 3B MLX Swift + llama.cpp (phone back 09:49); 09:39: llama.cpp Q8_0 GGUF conversion from the bf16 checkpoint running; 09:40: bench_llama3_baselines.py --size 8b-q8 (MLX on the mlx-community checkpoint, verify = the q8 golden tokens; llama.cpp on the Q8_0 GGUF, check = the f16 reference's first 8 words since Q8_0 is another quantization)) Baselines (top candidates only): Mac MLX (these exact checkpoints), llama.cpp (Q8_0 GGUF: same 8.5 bits / weight, symmetric blocks of 32: a fair equivalent); Core AI not supported (no int8 weight preset in coreai-models, B1); iPhone MLX Swift, llama.cpp (deferred: no iPhone)
  - Search online first: llama.cpp convert to Q8_0, coreai-models compression options (int8 per-block), mlx-swift-lm quantized loading
- [x] B7 (2026-11-17 09:39 done: the basic 8B 8-bit graph passes B8's tests; 09:24: dequant_q8 op CPU + GPU (one f32 fma, rounded to f16), transpose flag for the basic gemm's [K, N] layout; tests/kernels/test_dequant_q8.py 21 passed (vs exact f64 -> f16, edge values, both layouts); 09:28: models/llama3/model.py sizes "8b-q8" / "3b-q8" (3B config: 28 layers, d 3072, 24 / 8 heads, hd 128, ffn 8192, tied; checkpoint ff05489 downloaded, 3.2 GB), load_weights_q8 (mmapped from the safetensors, no fold), the basic graph through dequant_q8; its first run waits for the goldens job (one big model at a time)) Basic implementation: dequantize op (CPU + GPU) + the f16 graph on dequantized weights, then int8 GEMV / GEMM ops; op tests
  - Search online first: MLX affine dequantize reference, lokinfer w12 unpack ops
- [x] B8 (2026-11-17 09:39: tests/models/test_llama3.py test_8b_q8_basic_{greedy,logit_bounds}: 3 passed (greedy short / medium = the goldens; logits at 80 rows: worst RMS 1.93x torch f16's); the opt variant gets the same tests in B10; iPhone 3B deferred) E2E model test vs the goldens (Mac 8B; iPhone 3B deferred)
  - Search online first: tests/models/test_llama3.py
- [x] B9 (2026-11-17 09:41: plan doc B9: the f16 opt layer op for op with *_q8_opt ops (rmsnorm_gemm_q8_opt on folded qkv, gemm_add_q8_opt for o / down, rmsnorm_gemm_swiglu_q8_opt on gateup, embedding_q8_opt, lm_head_last_q8_opt); per M: K-split int8 GEMV / few-row MMA / dequant scratch + steel; fold_checkpoint_q8) Fusion plan (int8 decode GEMVs with rmsnorm / SwiGLU / residual fused like f16, quantized LM head)
  - Search online first: MLX qmv kernels, llama.cpp mul_mv_q8_0
- [x] B10 (2026-11-17 09:50: tests/kernels/test_q8_gpu.py 70 passed (M = 1 GEMV on all 6 shapes, M > 1 dequant + steel; 1 build fix); fold_checkpoint_q8 + the q8 opt graph (embedding_q8_opt, rmsnorm_gemm_q8_opt, rope_kv_opt, attention, gemm_add_q8_opt, rmsnorm_gemm_swiglu_q8_opt, lm_head_last_q8_opt, tail pruning); test_8b_q8_opt_{greedy,logit_bounds}: 3 passed; few-row MMA path -> B11; 09:44: written: Metal lk_q8_gemv_ks<SG, R[, swiglu]> (K-split int8 GEMV, s * sum(xq) + b * sum(x) per 16-byte lane slice), host Q8Psos / runGemmAddQ8 / runRmsGemmQ8 (M = 1 GEMV, M > 1 dequant scratch + steel), ops gemm_add_q8_opt / rmsnorm_gemm[_swiglu]_q8_opt, setting f16.q8_gemv; next: op tests, fold, opt graph; llama.cpp Q8_0 decode 33.5 / 39.3 / 43.2 / 50.3 ms is the target) Fused kernels implemented + tested
  - Search online first: the f16 opt kernels' tests
- [x] B11 (2026-11-17 12:58: DONE (first pass; further work in B12 / B14). Recorded iPhone 3B (verify short / medium identical): prefill 16 / 128 / 512 / 2048 = 42.40 / 106.71 / 381.51 / 1415.85, decode C=128 / 1024 / 4096 / 8192 = 31.70 / 32.83 / 36.90 / 40.28 ms vs the fastest (llama.cpp 56.74 / 122.08, MLX Swift 387.42 / 1508.00, decode llama.cpp 32.48 / 33.33 / 36.59 / 40.81): ahead on 7, decode C=4096 0.8 % behind (36.10 in the A/B: noise level, thin); iPhone 1B f16 decode re-recorded with full GQA: 19.89 / 20.35 / 21.43 / 22.72 ms (C=8192 was 23.48); Mac kernel tests 2835 passed; 12:55: full GQA A/B: iPhone 1B decode C=8192 -2.9 % (kept on the iPhone), Mac 8B q8 G = 4 neutral-to-worse (C=16384 31.55 vs 30.22) -> llama3 runtime_options.json mac-gpu full_gqa = 0; f16.attn_decode_un 8 / 16: no gain on either device (4 stays); recording the iPhone 3B q8 (8 cases) + the iPhone 1B f16 decode (token-io) with the final defaults; 12:37: decode attention ran G = 1 for the 3B (3 q heads per kv head: G was 2 if the group is even else 1) -> every K / V row read 3x; new G = 3 / 4 kernels + f16.attn_decode_full_gqa (default 1): iPhone 3B decode C=4096 / 8192 = 36.10 / 40.25 (rep 40.21) vs 37.39 / 47.16 with it off -> ahead of llama.cpp 36.59 / 40.81; attention tests 314 passed (+ 3B / 1B / 8B decode shapes); new f16.attn_decode_un (4 / 8 / 16 keys per simdgroup step; research: llama.cpp keeps 32 keys of loads in flight) tests pass with each; next: A/B full GQA (G 4 vs 2) on the f16 1B / 8B and q8 8B, UN on the phone; settings sweep (ne4, key splits) gave nothing; 12:30: iPhone decode: GEMV shapes all noise (bandwidth-bound); C=128 / 1024 = 31.6 / 33.0 ms (ahead of llama.cpp 32.48 / 33.33); C=4096 / 8192 behind (37.5 / 47.2 vs 36.59 / 40.81): profile: decode attention 15.7 ms at 60 GB/s (HD 128) -> attention settings A/B on the phone + research agent (llama.cpp flash_attn_ext_vec, MLX sdpa_vector); 12:27: iPhone split SwiGLU on the tensor f32 kernel: prefill 128 / 512 = 106.07 / 381.21 ms -> ahead of llama.cpp 122.08 / MLX Swift 387.42 (iPhone 3B prefill now ahead on all 4); next: iPhone decode (36.4 / 33.1 / 37.5 / 47.3 vs llama.cpp 32.5 / 33.3 / 36.6 / 40.8): GEMV shape A/B running; 12:26: shared-B tile q8s: worse (128 156.0 vs 122.8, 512 543.2 vs 438.2) -> off; profile iPhone prefill 512: the fused SwiGLU tensor GEMM 245 ms at 5.67 TF/s vs 7.7 for the plain ones -> split SwiGLU with a float-output tensor q8 GEMM (Apple10+); Mac tests 416 passed; iPhone deploy + tests + bench running; diary llama3-q8-iphone-gpu.md; 12:22: lk_f16t_gemm_q8_nax on the iPhone: op tests 396 passed on the phone, verify OK; prefill 128 / 512 / 2048 = 123.19 / 437.79 / 1402.15 ms (was 287.4 / 1099.6 / 1425.9; llama.cpp 122.1 at 128, MLX Swift 387.4 at 512, 1508 at 2048); the 512 gap: B re-dequantized per 32-row block -> ported the w12 shared-B-tile kernel (lk_f16t_gemm[_swiglu]_q8s_nax, 128 x 128, one dequant per 128 rows; f16.q8_tensor_shared_min_rows); iPhone tests + A/B running; 12:13: iPhone 3B prefill: f16.q8_direct_max_rows=1 (dequant + the f16 tensor GEMM) 128 / 512 = 226.66 / 742.62 ms vs direct steel 287.25 / 1099.32 (still far from llama.cpp 122.1 / MLX Swift 387.4: the per-call dequant of the whole model dominates) -> new lk_f16t_gemm[_swiglu]_q8_nax (the w12 tensor kernel with an int8 B loader, Apple10+ only, f16.q8_tensor_max_rows default 1024); Mac tests 399 passed; LokiHost redeploy + iPhone op tests + prefill bench running; MLX Swift decode C=8192 on the 3B: died again alone (phone memory) -> unsupported; 12:10: Mac re-recorded (30 s): prefill 39.24 / 230.16 / 849.46 / 3928.63, decode 23.74 / 24.58 / 25.46 / 29.48 ms (decode C=128 a tie with MLX 23.80); iPhone 3B first lokinfer run (verify short / medium identical, not recorded): prefill 16 / 128 / 512 / 2048 = 42.38 / 287.44 / 1099.59 / 1425.88, decode 36.35 / 33.13 / 37.52 / 47.27 ms -> ahead at prefill 16 / 2048; 128 / 512 far behind (the direct q8 GEMM is steel-only, the iPhone's f16 GEMMs use tensor ops: next = dequant + tensor GEMM on iphone-gpu), decode behind llama.cpp 32.5 / 33.3 / 36.6 / 40.8 (GEMV shape tuning on the phone next); 12:00: f16.q8_gemv 4x2 vs 8x1 (tune ranked 4x2 -11 % but all variants ~30 ms in one process) re-checked in separate processes: 8x1 22.83 / 24.16 / 25.45 vs 4x2 23.33 / 24.91 / 25.64 ms -> 8x1 stays; lesson in the diary; 11:51: decode means of 2 alternating rounds: lokinfer 23.44 / 24.24 / 25.31 vs MLX 24.23 / 25.01 / 26.01 ms (ahead ~3 %, thin: round 2 a near-tie); profile decode C=1024 at 94 % of speed of light (qkv 303 GB/s and attention the only headroom, ~1.2 ms); f16.q8_rms_gemv_fused (rmsnorm folded into the q8 GEMV): +14.5 % -> off; 11:39: decode re-measure (separate processes, alternating, 30 s cool-down): round 1 lokinfer C=128 / 1024 / 4096 = 22.53 / 23.41 / 24.54 vs MLX 23.86 / 25.52 / 26.01 ms (ahead 6-8 %); round 2 lokinfer 24.34 / 25.06 / 26.07 (the Mac ~7 % slower: other user processes active), MLX round 2 running; 11:29: with the split SwiGLU on: q8 opt model tests 3 passed; bench (30 s cool-down) prefill 128 / 512 / 2048 = 230.56 / 851.61 / 3813.22 ms -> prefill 128 now ahead of llama.cpp 241.1 (-4.4 %); next: re-measure decode interleaved vs MLX (recorded C=128 24.63 vs MLX 23.80; earlier runs 23.1-23.2), then record all 8; 11:10: f16.q8_swiglu_split (gate|up as one float-output lk_q8_gemm_*_f32 over the 2N rows + lk_f16o_swiglu_rows, row chunks of the 36 MB buffer): tune -2.0 % at prefill 128 -> default on up to 1024 rows; op tests 335 passed (chunked shape 640 x 1024 x 2 x 8192 included); model tests + bench briefly blocked by a forgetmenot setup change (fixed 11:16: FMN_PROJECT = lokinfer for this session); 11:02: recorded the Mac q8 bench (30 s cool-down): prefill 39.66 / 243.71 / 886.49 / 3815.14, decode 24.63 / 25.12 / 26.56 / 30.07 ms (decode C=128 read 23.1-23.2 in earlier runs: re-measure interleaved vs MLX 23.8); research agent #2 (MFA occupancy rule ~9 TGs / core, MLX qmm_splitk ~512 TGs, llama.cpp mul_mm 8x8-block layout): f16.q8_splitk (new lk_q8_gemm_sk + the f16 sk reduce) tuned 0 / 256 / 384 / 512: neutral (+-1 %) at 128 and 512 -> occupancy is not the limiter, kept off; next: f16.q8_swiglu_split (the 121 ms SwiGLU GEMM as one float GEMM over the 2N rows + swiglu_rows, as the f16 path at <= 160 rows), then a q8 port of the llama.cpp mul_mm structure (lk_f16o mul_mm kernel exists); 10:33: f16.q8_half_dequant (exact bytes -> half + half fma): bit-identical to the float path (new test), tune +0.7 / +0.8 % at 128 / 512 -> kept as an option, default off; f16.q8_tile_big 128x64 (4x2 sg) / 128x32: +7.6 / +8.3 % at 128, 512 tie -> 64x64 stays; 3 local tries without a win -> back online (research agent on the M = 128 dequant-GEMM limiter: llama.cpp mul_mm's 8x8-block threadgroup layout, MLX steel / qmm, split-K, occupancy); 10:21: full bench with the new defaults: prefill 16 / 128 / 512 / 2048 = 43.9 / 250.3 / 938.4 / 3873 ms, decode 23.14 / 24.39 / 25.12 / 29.78 -> ahead everywhere except prefill 128 (250.3 vs llama.cpp 241.1); profile prefill 128: q8 GEMMs 7.0-7.7 TF/s vs f16 lokinfer 9.5 (f16 prefill 128 = 202 ms) -> the B loader's dequant costs; tried f16.q8_prefetch (next tile's bytes into registers before the MMA, llama.cpp-style): +2.7 % at 128, +4.8 % at 512 (tune, interleaved) -> removed; next: f16.q8_half_dequant (exact (q | 0x6400) - 1024 + half fma, MLX / llama.cpp trick) with a bit-exactness test; 10:10: lk_q8_gemm_fr (few-row 8x8 MMA, int8 straight into registers, llama.cpp PR #29869 structure; f16.q8_few_max_rows default 16; op tests 172 passed): prefill 16 = 39.9 ms (ahead of llama.cpp 52.6); model tests still pass; prof target llama3_8b_q8_{prefill,decode} added; prof-lokinfer tune at prefill 128 (hot GPU, interleaved): q8_big_min_rows 64 -14 % vs 256, bk / small tile noise -> defaults big from 64 rows, direct up to 1024 rows (dequant + f16 GEMM above); bench 128 with big 64: 244.8 ms (llama.cpp 241.1: still behind ~1.5 %); full bench with the new defaults running; 10:00: lk_q8_gemm (steel + a B loader dequantizing int8 tiles to half in threadgroup memory, MLX qmm_t's design; settings f16.q8_direct_max_rows / q8_big_min_rows / q8_tile_small / q8_bk; op tests 120 passed): prefill 16 / 128 / 512 / 2048 = 85.3 / 267.4 / 882.9 / 4055 ms (was 154.9 / 287.4 / 1022.2 / 3832): 512 now ahead of llama.cpp 1003.1; 2048 worse than the dequant path (still ahead of MLX 4528) -> rule: dequant above ~1024 rows; research agent (MLX quantized.h / llama.cpp PR #29869 mul_mv_mma, MLX #4621 / #4826): M <= 16 needs llama.cpp's register-fragment few-row MMA (no threadgroup staging), M = 128 llama.cpp mul_mm 64x32x32 tile; tile variants next; 09:53: first bench (bench_llama3.py --size 8b-q8, new option): decode C=128 / 1024 / 4096 / 16384 = 23.23 / 24.39 / 25.30 / 30.66 ms (ahead of MLX 23.8 / 25.0 / 26.0 / 32.3), prefill 2048 3832 ms (ahead of MLX 4528); behind: prefill 16 154.9 (llama.cpp 52.6), 128 287.4 (241.1), 512 1022.2 (1003.1): the M > 1 path dequantizes every weight to an f16 scratch (8 GB -> 16 GB written + read per pass); next: few-row q8 MMA (M <= 16) + a dequantizing B loader in the steel GEMM (MLX qmm_t / llama.cpp mul_mm design); researching online first) First kernel optimization pass
  - Search online first: docs/model-inference-optimization-guide.txt, prof-lokinfer
- [x] B12 (2026-11-17 13:35: DONE: certified 8-bit head on the iPhone: decode 31.7 / 32.7 / 36.1 / 40.35 -> 30.81 / 31.90 / 35.21 / 39.50 ms (2 rounds, identical), recorded (--token-io, verify short / medium identical): 30.80 / 31.87 / 35.30 / 39.46 vs llama.cpp 32.48 / 33.33 / 36.59 / 40.81 (ahead 2.0-5.2 %); the Mac stays dense (certified +0.5..+2 ms: the screen pass is ALU-bound); Mac decode re-record: 24.06 / 24.52 / 26.03 / 29.43 (C=128 noisy: 22.5-24.3 across runs vs MLX 23.80) -> B14: qkv-only rmsnorm fold A/B (f16.q8_rms_gemv_fused = 2) running; 13:15: study (240 real decode states, 3B tied int8 head): coarse screens from the int8 codes: 6-bit survivors median / p99 / max 3 / 35 / 54, 5-bit 12 / 401 / 686, 4-bit useless (42 % > 2048); built lm_head_argmax_cert_q8_opt (the f16 6-bit screen / select / argmax + lk_q8_cert_rescore_ks: the dense q8 head's per-row arithmetic), cert_tables_q8 (codes from the exact dequantized weights; norms[0] = ||A_row||, A = |s q| + |b|: covers the q8 kernel's s sum(xq) / b sum(x) cancellation in the rounding term), the token-io q8 graph; kernel tests 5 passed (incl. the 128256 x 3072 shape, ties, fallback), 8B certified decode = goldens (short / medium); test bug found: each test re-loaded the weights (3 copies of 8.5 GB -> GPU timeout) -> one module fixture; iPhone deploy + tests + dense vs certified A/B running; 12:58: started: the LM head is 12 % of the iPhone 3B decode (tied int8 embedding, 394 MB per token, 3.7 ms at 113 GB/s) -> a certified head for 8-bit (the f16 port's screen + exact rescore: -12 % on the iPhone 1B decode); research first) First model optimization pass (runtime options per device)
  - Search online first: models/llama3/runtime_options.json, docs/autotuning.md
- [x] B13 (2026-11-17 12:58: Mac 8B (bench_llama3.py --size 8b-q8 --record, 30 s cool-down) + iPhone 3B (bench_llama3_iphone.py --size 3b-q8 --record) recorded with the baselines (llama.cpp Q8_0, MLX / MLX Swift; Core AI unsupported); perfdb DEFAULT_META has both models) Benchmarks on the dashboard
  - Search online first: bench/perfdb.py DEFAULT_META
- [x] B14 (2026-11-17 14:06: DONE: Mac decode settled: medians of 3 interleaved rounds lokinfer 22.85 / 23.76 / 24.68 / 30.77 vs MLX 23.95 / 24.81 / 26.01 / 31.82 ms (recorded both); decode at ~94 % of its bound; 2026-11-17 13:46: qkv-only rms fold: off 23.71 / 24.09 / 25.38 vs on 24.42 / 24.80 / 25.22 ms (3 rounds) -> not kept; Mac noise ~1 ms run to run: 3 interleaved lokinfer / MLX decode rounds running (median -> record both); 13:35: started: Mac decode C=128 is the thin case (noise 22.5-24.3 vs MLX 23.80); decode at 94 % of speed of light; qkv (303 GB/s) the one GEMV below bandwidth: rmsnorm fold for qkv only, 3-round A/B) Kernel optimization to the best (the user's goal: beat the fastest frameworks)
  - Search online first: per kernel: MLX qmv / qmm, llama.cpp q8_0 Metal, metal-flash-attention
- [x] B15 (2026-11-17 14:06: DONE: ahead of the fastest baseline on all 16 cases: Mac prefill 39.2 / 230.2 / 849.5 / 3928.6 vs llama.cpp 52.6 / 241.1 / 1003.1, MLX 4528.3; decode above; iPhone prefill 42.4 / 106.7 / 381.5 / 1415.9 vs llama.cpp 56.7 / 122.1, MLX Swift 387.4 / 1508.0; decode (certified head) 30.8 / 31.9 / 35.3 / 39.5 vs llama.cpp 32.5 / 33.3 / 36.6 / 40.8) Model optimization until lokinfer beats the fastest baseline on every case
  - Search online first: docs/impl-notes/beating-llama-cpp.md, the Llama f16 diary
- [x] B16 (2026-11-17 15:17: audit pass: kernel diaries (new kernel-q8-gemm-gemv.md; decode attention; f16 thin tile), model diaries in the README's format, diary index, baselines § 9 / 9b, iphone-baselines Llama section, profiling targets, correctness 8-bit rules, benchmarking decode-A/B rule, dashboard main page -> the 8-bit models; 14:06: DONE: + time-accounting.md, model-inference-optimization-guide-details.txt, worklog, plan doc closed; 2026-11-17 13:48: in progress, alongside B14's interleaved decode rounds: new docs/models/llama3-8bit.md (format, use, kernels per regime and device, correctness, both performance tables; Mac decode row after the rounds), llama3.md + README links, baselines.md row, runtime.md (the q8 / attention settings), kernels/gemm.md 8-bit section, kernels/attention.md (full GQA), big-models.md (re-load in tests), how-to-port-model-details.md (device regimes, quantized weights, head-count mismatches, in-process tune trap); plan doc closed at the end) Final doc sweep + docs/models/llama3.md 8-bit section

## Llama 3 4-bit port (user, 2026-11-18 11:15; method: docs/how-to-port-model.txt; each item through docs/implementation-instructions.txt)

Models (user's choice, MLX affine 4-bit, group 64): Mac `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit`, iPhone
`mlx-community/Llama-3.2-3B-Instruct-4bit`. Forward pass only. **Goal (user): "optimize the hell out of this model
and beat the fastest reference frameworks"**: steps 14-15 (C14 / C15) required, on both devices. Builds on the 8-bit
port (same graph, *_q8_opt op family, certified head). Plan + status: `impl-notes/llama3-q4-port-plan.md`.

- [x] C0 (2026-11-18 11:18: this section, the dashboard item, impl-notes/llama3-q4-port-plan.md) Todo list (this section + the dashboard TODO) and the plan doc
- [x] C1 (2026-11-18 11:18: U32 [out, in / 8] low nibble first, f16 s / b [out, in / 64], 4.5 bits / weight (s / b = 11 % of the bytes); embed + 8B head 4-bit, 3B tied; 8B 4.52 GB, 3B 1.81 GB; decode ~4.3 GB / token on the 8B; plan doc C1; kernel details from the research agent feed C3) Study the format: MLX affine 4-bit (8 nibbles per uint32, low nibble first; f16 scales / biases per 64), which layers are 4-bit, the 8B untied head / 3B tied embedding
  - Search online first: mlx `quantized.h` (qmv_fast / qmm_t for bits=4, the 4-bit dequant tricks), mlx-lm `utils.py` quantize, the two HF repos' config.json
- [x] C2 (2026-11-18 11:20: reference_q8.py takes the 4-bit checkpoints (sizes 8b-q4 / 3b-q4; packed uint8 [out, in / 2], unpacked in dequantize, width from the shapes); dequant = mx.dequantize(bits=4) bit for bit (3B q_proj 3072 x 3072); mlx-lm's tokens are checked by the MLX baseline's verify in C6) Reference: torch q4 (unpack + dequant in the compute dtype) through the shared R.forward / R.greedy, checked against mlx-lm's tokens and mx.dequantize bit for bit
  - Search online first: `mx.dequantize` bits=4 semantics, mlx-lm generate
- [x] C3 (2026-11-18 11:22: plan doc C3: MLX qmv_fast bits 4 (8 B / lane / row, pre-scaled x + uint16 masks, no shifts), affine_qmv_mma (PR #4787) for 3-16 rows, qmm_t 4-bit loader, NAX staged schedule; llama.cpp q4_0 GEMV / mul_mv_mma_q4_0 / mul_mm; baseline = llama.cpp Q4_0 (fastest 4-bit type on Metal), MLX, Core AI 4-bit if a Llama export runs) Study for the port: what the 8-bit port gives vs what is new (nibble unpack in GEMV / few-row MMA / steel loader / tensor loader, a 4-bit certified head, 2x less weight traffic -> decode moves toward attention / overheads)
  - Search online first: llama.cpp Q4_0 Metal (kernel_mul_mv_q4_0_f32, mul_mm q4_0 dequantize_q4_0), MLX qmv_fast bits=4, llama.cpp PR #29869 few-row MMA q4_0
- [x] C4 (2026-11-18 11:20: bench/perfdb.py DEFAULT_META Llama-3.1-8B-Instruct-4bit / Llama-3.2-3B-Instruct-4bit, the 8-bit cases) Important shapes: the same cases as the 8-bit port (8B Mac prefill 16-2048, decode C to 16384; 3B iPhone prefill 16-2048, decode C to 8192); perfdb DEFAULT_META entries
  - Search online first: bench/perfdb.py DEFAULT_META (8-bit entries), llama-bench 4-bit cases
- [x] C5 (2026-11-18 11:54: q4_3b_* (9 min) + q4_8b_* (19 min): torch f16 tokens = the f64 argmax at every position (min gap 3B 0.0093, 8B 0.0036)) Golden data: goldens.py --format q4 (float64 on the exact dequantized weights + torch f16 on the f16-rounded dequant), 8B + 3B
  - Search online first: docs/correctness-testing.md "Model-level 8-bit rules", models/llama3/goldens.py
- [x] C6 (2026-11-18 20:55: DONE: MLX / MLX Swift, llama.cpp Q4_0 on both devices, Core AI Mac (iPhone Core AI not run: the phone was away at the time; MLX Swift re-run 20:20 confirmed its numbers) 2026-11-18 11:54: iPhone recorded: llama.cpp Q4_0 prefill 53.7 / 118.9 / 431.9 / 1844.8, decode 19.74 / 20.59 / 23.46 / 27.73 ms (verify differs: another quantization); MLX Swift 4-bit (verify = the goldens) prefill 86.5 / 116.7 / 349.6 / 1403.0, decode 18.06 / 19.11 / 22.31 / 26.88 ms (C=8192 runs at 4 bits); first try killed (signal 9) by the LokiHost watchdog -> stopped it; Mac MLX + llama.cpp Q4_0 next, Core AI 4-bit (macOS-platform export, compression 4bit) to try) Baselines (top candidates only): Mac MLX (these checkpoints), llama.cpp Q4_0 (4.5 bits / weight, same budget); Core AI if it has an int4 preset; iPhone MLX Swift, llama.cpp Q4_0
  - Search online first: llama.cpp quantize Q4_0 vs Q4_K speed on Metal, coreai-models int4 / palettization presets, mlx-swift-lm 4-bit loading
- [x] C7 (2026-11-18 11:54: dequant_q4 op CPU + GPU (21 tests); model.py sizes 8b-q4 / 3b-q4 (BITS, op family per width, basic graph through dequant_q4, cert tables unpack nibbles); basic 8B passes C8's tests) Basic implementation: dequant_q4 op (CPU + GPU, exact f16 like dequant_q8), the basic graph through it; op tests
  - Search online first: MLX affine dequantize bits=4 reference, lokinfer dequant_q8
- [x] C8 (2026-11-18 12:22: Mac tests/models/test_llama3_q4.py 8 passed (basic + opt greedy = the goldens, logit bounds, certified-head decode); iPhone 3B bench verify short / medium: 64 tokens identical) E2E model test vs the goldens (Mac 8B basic; iPhone 3B through bench_llama3_iphone verify)
  - Search online first: tests/models/test_llama3.py (8-bit tests)
- [x] C9 (2026-11-18 11:35: plan doc C9: the 8-bit opt graph op for op with *_q4_opt on the same fold; the dequant scratch above 1024 rows to revisit (4x the weight bytes at 4 bits)) Fusion plan: the 8-bit opt graph op for op with *_q4_opt ops (same fold), certified 4-bit head
  - Search online first: MLX qmv bits=4, llama.cpp mul_mv_q4_0
- [x] C10 (2026-11-18 11:54: DONE: BITS = 4 on every q8 kernel (GEMV with MLX's pre-scaled-x nibble dot, cert rescore, steel + LkQ4LoaderB, split-K, few-row, tensor-op loader, embedding); host prepareQBits; *_q4_opt ops; op tests 445 passed on the Mac and the iPhone at the first run; model tests pass) Fused kernels implemented + tested (q4 GEMV, few-row, steel loader, iPhone tensor loader, split SwiGLU)
  - Search online first: tests/kernels/test_q8_gpu.py, docs/optimization-diaries/kernel-q8-gemm-gemv.md
- [x] C11 (2026-11-18 20:55: DONE: GEMV shapes Mac 4x2v32 (microbench), iPhone 4x4 (v32 on the phone 20:55: 4x2v32 18.78 vs 4x4 18.74 ms, 4x4v32 21.12: keep 4x4); tensor GEMM 64x64 tiles on the iPhone 2026-11-18 13:08: iPhone taken by the user (13:05; /tmp/lokinfer-phone-disabled): Mac only. f16.q4_gemv 4x4 + 4x4 LM head; 32-values-per-lane GEMV (v32) + separate f16.q4_gemv_swiglu; a GEMV microbench (stable within 2 %, the Mac's e2e is bimodal) -> mac-gpu 4x2v32 / 4x2v32: SwiGLU 289 -> 328 GB/s, in-model 340; decode C=1024 profile 14.56 ms (MLX 15.1-15.6 interleaved); iPhone: tensor half dequant kept (-2 %), 128 x 128 tile and MLX-staged tile reverted (2x slower); 3 interleaved Mac rounds vs MLX / llama.cpp running) First kernel optimization pass
  - Search online first: docs/model-inference-optimization-guide.txt, prof-lokinfer, MLX qmv_fast / llama.cpp q4_0 tile shapes
- [x] C12 (2026-11-18 20:55: DONE: token-io dense head, attention_rope_kv_opt, half dequant, rms fold (Mac qkv), gate-up paired SwiGLU (iPhone) 2026-11-18 14:46: 4-bit token-io = dense head + argmax (iPhone -4.5 %); attention_rope_kv_opt (RoPE + KV write in the decode attention prologue, bit-identical; Mac decode -2.5 %); f16.q4_half_dequant default on (few-row at 16 rows -16 % SwiGLU); rmsnorm fold / early commit / G = 4: no gain (diaries); interleaved rounds after all of it running) First model optimization pass (runtime options per device, certified 4-bit head)
  - Search online first: models/llama3/runtime_options.json, docs/autotuning.md
- [x] C13 (2026-11-18 15:40: Mac recorded from interleaved medians (lokinfer / llama.cpp / MLX) + Core AI (one run): lokinfer prefill 35.86 / 231.86 / 859.46 / 3912.97 (ahead on all 4), decode (token-io) 14.54 / 15.22 / 16.61 / 21.46 vs MLX 14.43 / 15.33 / 16.33 / 21.36 (+-2 %); iPhone baselines recorded, lokinfer provisional (the first full run; the phone was taken back); perf/pages.json main page -> the 4-bit models) Benchmarks on the dashboard (both devices, with the baselines)
  - Search online first: bench/perfdb.py DEFAULT_META
- [x] C14 (2026-11-18 20:55: DONE: Mac + iPhone kernels at their measured best (decode GEMVs 95-98 % of DRAM; prefill tensor GEMMs ~4.0-4.25 TF/s on the phone, every restructuring tried in the diaries) 2026-11-18 15:47: Mac: prefill ahead on all 4 (interleaved medians, recorded); decode (token-io) at MLX's level (+-2 %) -> more: attention keys per split rule (C=4096 -14 %, 16384 -4 % microbench), one split + direct output at <= 256 keys (-0.1 ms at C=128), qkv rmsnorm fold (f16.q4_rms_gemv_fused = 2, -5 % on qkv); tried without gain: row-split GEMV (MLX geometry), shuffled scale / bias loads, 7-simdgroup splits (diaries); research: no published M2 Max 8B 4-bit decode above ~70 tok/s (we and MLX ~69); token-io rounds vs MLX running) Kernel optimization to the best
  - 2026-11-18 20:45: iPhone prefill 512 closed: gate-up paired SwiGLU tensor kernel (f16.q4_swiglu_gu, -6.4 %) + 64 x 64 plain tiles (f16.q4_tensor_tile, -2 %): recorded 36.46 / 92.71 / 344.92 ms (MLX Swift re-run 348.8-349.2): ahead on all 8 iPhone cases; shared-B tile at 4 bits and fused SwiGLU measured worse. Left: re-record prefill 2048 on a cool phone (a warm run recorded 1418.4; the cool run was 1378.7; retry loop running, the phone went unreachable 20:45)
  - iPhone (phone back 2026-11-18 18:15): recorded 36.47 / 99.44 / 373.69 / 1382.60, decode 17.55 / 18.73 / 22.01 / 26.27 ms (verify identical): ahead on 7 / 8; left: prefill 512 (373.7 vs MLX Swift 349.6; the tensor loader's per-row fragment reads = metal-perf's slow 'rowwise' pattern (273 vs 363 GB/s on the Mac): a fold-time tiled repack is the next idea), v32 GEMV shapes on the phone
  - Search online first: per kernel: MLX qmv / qmm bits=4, llama.cpp q4_0 Metal, metal-flash-attention
- [x] C15 (2026-11-18 20:55: DONE: ahead of the fastest baseline on every case on both devices (dashboard 8 / 8 + 8 / 8); iPhone prefill 2048 re-recorded cool 1357.88 (the warm 1418.4 replaced) 2026-11-18 20:45: iPhone: ahead on all 8 after the prefill-512 work (re-record of 2048 pending); 17:20: Mac DONE: ahead of the fastest baseline on all 8 cases (recorded): prefill 35.86 / 231.86 / 859.46 / 3912.97 vs 40.24 / 240.70 / 907.85 / 4196.27, decode 14.05 / 14.41 / 16.55 / 21.40 vs MLX 14.47 / 16.06 / 17.42 / 21.90 (final interleaved rounds); iPhone: waits for the phone (C14 sub-item)) Model optimization until lokinfer beats the fastest baseline on every case
  - Search online first: docs/impl-notes/beating-llama-cpp.md, the Llama 8-bit diaries
- [x] C16 (2026-11-18 20:55: DONE: iPhone numbers in docs/models/llama3-4bit.md, README, diaries, guide details, worklog; 2026-11-18 16:43: done for the Mac part: docs/models/llama3-4bit.md (format, kernels, graph choices, both tables), README + llama3.md links, plan doc, diaries (llama3-q4-mac / -iphone, kernel-q8-gemm-gemv, kernel-decode-attention), baselines.md § 9c, iphone-baselines (4-bit + watchdog), gemm / attention / runtime / profiling / correctness docs, how-to-port-model-details, guide details, time-accounting, worklog; final iPhone numbers to add when the phone is back) Final doc sweep: docs/models/llama3-4bit.md, diaries (model + kernel), details docs, dashboard main page

- [x] C17 (2026-11-18 21:30: DONE: recorded MLX Swift release (3.33.0, MLX 36969c0: same speed, verify now differs from the goldens) and MLX Swift main (MLX 14dc9c6 with #4682; needed regenerated JIT sources via mlx-swift tools/update-mlx.sh + the mlx-c window_size line; verify = goldens): prefill 22.60 / 99.55 / 337.78 / 1373.92, decode 18.06 / 19.08 / 22.29 / 26.72 -> lokinfer 6 / 8: behind at prefill 16 (36.46 vs 22.60, 1.6x) and 512 (344.92 vs 337.78, 2 %)) Re-baseline MLX Swift on the iPhone with the newest MLX, then re-check every case
  - Search online first: ml-explore/mlx PR 4682 (split-K transposed quantized matmul on NAX), mlx / mlx-swift / mlx-swift-lm releases, mlx-c main
- [x] C18 (2026-11-19 09:40: DONE: lk_f16t_gemv[_gu]_q4_nax (inspired by MLX main affine_qmv_nax: k-permuted fragments, 16-byte loads per lane, 8 simdgroups over K, no staging): prefill 16 23.75 -> 20.81 ms recorded (MLX main 22.60); 2026-11-18 22:00: 16-row tensor tiles for 2-16 rows (f16.q4_tensor_small_rows = 16, plain 16x64 + gate-up paired 16-row kernel): 36.46 -> 23.35 ms recorded (verify OK), MLX main 22.60 (3 % behind); 32-column tiles no gain (23.54 vs 23.59); the kernels now run 79-84 GB/s = the phone's row-wise access-pattern ceiling (81 GB/s, prof-lokinfer-v2 access-pattern): 22:25: the cooperative / tiled loader as MLX's staged structure (q4st kernels, f16.q4_staged_max_rows): 30.4 vs 23.3 ms (512: 752 vs 348): off; 3 local tries without a win -> research next: how MLX feeds NAX tensor ops from threadgroup memory) iPhone prefill 16 vs MLX main (36.46 vs 22.60 ms): our 2-16-row path reads the 1.8 GB of weights at ~45 % of DRAM (MLX ~72 %); port / beat #4682's split-K NAX quantized matmul (16-row simdgroup schedule, fp32 partials + steel_gemm_splitk_accum)
  - Search online first: MLX main mlx/backend/metal/kernels/quantized_nax.h (affine_qmm_t_nax_splitk) + quantized.cpp dispatch (PR 4682), PR 3863 (16-row tile for M <= 16), llama.cpp few-row mul_mm
- [x] C19 (2026-11-19 09:40: DONE: recorded 309.26 ms at 512 (MLX main 337.78), 128 80.58 (99.55), 2048 1350.33 (1373.92); iPhone 8 / 8 vs MLX main; 2026-11-18 23:00: the staged 4-bit kernels re-done after studying MLX's source (vector A loads from clamped rows, idle simdgroups skip MMAs, no lambdas): prefill 512 346.8 -> 315.5 ms, 128 93.7 -> 83.4 in A/B (MLX main 337.8 / 99.6); default for 17-1024 rows; recording pending the phone op tests) iPhone prefill 512 vs MLX main (344.92 vs 337.78 ms)
  - Search online first: MLX main quantized_nax.h at large M (qmm_t_nax staged / 64-row schedule), PR 4682's M = 512 numbers
- [x] C20 (2026-11-19 10:55: DONE: 5 interleaved rounds (Mac in desktop use): decode C=1024 lokinfer 15.06 vs MLX main 15.63, C=4096 16.53 vs 16.81 -> Mac 8 / 8 vs MLX main (recorded). Our rounds spread wider than MLX's (14.43-20.07 vs 15.18-16.67): sensitivity to desktop interference, open as a robustness item; 2026-11-19 10:20: MLX main built (.venv-mlx-main, 0.32.5.dev+14dc9c6) and recorded as 'MLX main': prefill 44.87 / 254.61 / 918.73 / 4502.99 (slower than the release on this Mac), decode interleaved medians (3 rounds) lokinfer 13.86 / 15.20 / 16.40 / 21.32 vs MLX main 14.54 / 15.10 / 16.28 / 21.46 -> Mac 6 / 8 (behind by 0.7 % at C=1024 and 4096). (CORRECTED 10:50: the ~900 MHz was the overhead tool's measurement mode; in the bench both run at 1398 MHz; op microbenches: every lokinfer kernel as fast or faster than MLX main's) --power: MLX decodes at ~1396 MHz, lokinfer at ~840-980 MHz (our rounds swing 14.19-15.24 ms with the clock). Ruled out as the cause: GEMV shapes (clock 841-963), key splits (256 / 128 / 512: no gain), CPU spin-wait (gpu.wait_spin_ms=0: same clock), early commit (clock drops further). Profile C=4096: attention 202 GB/s (54 % SOL, +1.2 ms), qkv rms-folded GEMV 238 GB/s (+0.7 ms) = the kernel levers left. Paused 10:20: the Mac is in active desktop use (a run hit 519 MHz), timings unreliable; 00:15 started: the Mac baseline was MLX 0.32.4 (latest release); building MLX main 14dc9c6 into <baselines>/.venv-mlx-main (same packages otherwise); bench_llama3_baselines.py: LOKINFER_MLX_VENV / LOKINFER_MLX_LABEL to run and record it as "MLX main") Mac: re-baseline MLX with MLX main, re-check the 8 Mac cases
  - Search online first: MLX main commits since v0.32.4 touching quantized.cpp / quantized.h (non-NAX qmv / qmm paths on M2)

## prof-lokinfer-v2: the profiler in Rust (user, 2026-11-18 18:05; method: docs/implementation-instructions.txt; design: docs/prof-lokinfer.md)

Renamed 2026-11-19 (user): the Rust tool is now `prof-lokinfer` (tools/prof-lokinfer, crate tools/prof-lokinfer-rs), the Python tool `prof-lokinfer-legacy`; the items below keep the names of their time.

Same commands, flags, outputs and run format as prof-lokinfer (Python), plus Rust unit tests; then extensions inspired
by metal-perf (docs/impl-notes/research-metal-perf.md). Both tools are used side by side until v2 is deemed more
stable and better (user).

- [x] D0 (2026-11-18 18:12: docs/prof-lokinfer-v2.md (design, engine split, parity contract, crate layout, tests, extensions, plan verification); docs/profiling.md 'Two profilers' + a note in the 31 docs that mention the profiler) Plan + design doc (docs/prof-lokinfer-v2.md), todo, docs mention both tools
  - Search online first: clap / serde_json preserve_order, CPython float repr + json.dumps, math.fsum, random.Random MT19937
- [x] D1 (2026-11-18 18:25: python/lokinfer/prof/engine.py; commands hello / target_info / profile / overhead / tune_open..close / gpu_inspect / default_metallib / devices / trace_drive_start+stop / torch_profile / py_analysis + `workload` mode; replies on a private dup of fd 1, user logs as {"log"} lines) Python engine (lokinfer.prof.engine): JSON-lines server over stdin/stdout for everything that runs lokinfer / torch (targets, timed + profiled calls, IR passes, remote device, gpu_inspect, overhead measure, tune runner, workload loop, torch profile)
  - Search online first: python/lokinfer/prof/collect.py, overhead.py, tune/runners.py
- [x] D2 (2026-11-18 18:40: crate moved to tools/prof-lokinfer-v2-rs/ (the wrapper script needs the tools/prof-lokinfer-v2 name); argp.rs (argparse work-alike, no clap), cli.rs, engine.rs, paths.rs; wrapper tools/prof-lokinfer-v2 builds on demand; install-prof-tools.sh links it; serde_json float_roundtrip needed for exact float parsing) Rust crate (Cargo): CLI (every subcommand + flag), Python-compatible JSON / float formatting, statistics, MT19937
  - Search online first: CPython Objects/floatobject.c repr, Modules/_randommodule.c, Lib/statistics.py
- [x] D3 (2026-11-18 18:30: build_run byte-identical to Python on all 775 recorded lokinfer runs; Python 3.12+ sum() is Neumaier-compensated, ported) Analysis port (analysis.py: categories, signatures, FLOPs / bytes, SOL, aggregate, build_run, timeline, memory, dispatches, IR stats, torch run, compare)
  - 2026-11-18: src/analysis.rs ported (all functions; compare_runs ties ordered deterministically); 3 cargo tests vs Python values pass; full build_run JSON parity waits for D7.
  - Search online first: tests/tools/test_prof_analysis.py fixtures
- [x] D4 (2026-11-18 18:36: ls / compare identical; report.html identical on 31 runs; console summary + notes identical on 111 runs; live run mnist Mac GPU: same files, same run.json keys; viewer routes + path-traversal 404) Run / ls / compare / report / viewer (mlogs-viewer server) + collect orchestration
  - Search online first: viewer.py routes, report.py embedding
- [x] D5 (2026-11-18 18:38: metal.rs by agent (21 tests, parsers byte-identical); list / air / air-stats (--json) / source / info / regs identical to Python, stats / native differ only in pipeline-create timings; trace (Mac, 2 s Metal System Trace) + sample + devices run; iPhone trace / stats not run yet) Metal tools (list, air, air-stats, source, stats, native, regs, info), trace (xctrace record + summaries), sample, counters, devices
  - Search online first: metal.py, tests/tools/test_prof_metal.py
- [x] D6 (2026-11-18 18:36: tune/ + overhead.rs by agent (24 tests, logs + records byte-identical); live overhead / tune / autotune on mnist print the same lines as Python (test records removed from perf/tuning)) overhead, tune, autotune (space, strategies, successive halving, budget, rules, store, --apply)
  - Search online first: tune/*.py, tests/tools/test_tune.py
- [x] D7 (2026-11-18 18:52: cargo 18 lib + 15 metal + 24 tune tests; tests/tools/test_prof_v2_parity.py 9 tests (build_run fixtures + recorded runs, torch run, notes, compare, report, viewer JSON, ls / compare CLI, argparse errors, engine); tests/tools 82 passed) Tests: Rust unit tests (cargo test) + parity tests running both tools on the same fixtures / commands
  - Search online first: tests/tools/*.py
- [x] D8 (2026-11-18 19:00: independent review, 14 findings fixed (engine cwd, dead-engine SIGPIPE, SystemExit texts + multi-device skip rule, argparse chunks / short values / ambiguous prefixes / flag values / negative numbers, viewer port, NaN replies, tuner cleanup, run dir after measurement, ...); docs/prof-lokinfer-v2.md (engine, layout, tests, review, known differences), profiling.md, worklog, time-accounting) Review, docs, worklog
- [x] D9 (2026-11-18 18:55: peaks + access-pattern built (probe_read_gpu / probe_rows_gpu kernels, engine `probe`, perf/device_probes.json, tests/kernels/test_probe_gpu.py); measured Mac 363.6 GB/s, rowwise 76 % of tiled; iPhone 111.7 GB/s (first measured ceiling; LokiHost redeployed 82/82), rowwise 73 % of tiled. idle-gap built (engine `idle_gap` on real models): Mac GPU GPT-2 prefill 4.65 -> 30-40 ms and Kokoro 49.6 -> ~90 ms after >= 1.5 s idle. --power built (powermetrics per variant on run / overhead / tune / autotune; A/B clock differences visible); lines built (metal-tt keeps native DWARF: instructions per source line on the Mac, code bytes on the iPhone's A20 Pro, which applegpu cannot decode). gpudebug replay blocked: M2 Max unsupported ("GPU profiling requires Apple M3 / A17 Pro or later"), the iPhone needs the Xcode app running for remote capture / replay -> D11) Extensions from metal-perf: measured device peaks (Mac + iPhone via LokiHost), access-pattern probe over lokinfer's real read patterns, per-source-line code attribution, idle-gap check, GPU clock / power capture, gpudebug replay
  - Search online first: docs/impl-notes/research-metal-perf.md, metal-perf src/probe, src/dwarf
- [x] D10 (2026-11-18 20:58: DONE: closed with the option kept at its default (user); the app-side warm-up hook is not part of this work; 19:35: cause found + fixed in measurement: Mac = GPU clock + launch latency (one throwaway call -> +1.5 ms); iPhone = CPU clock (CPU kernels 7 -> 35 ms after 50 ms idle) + GPU clock; new runtime option gpu.wait_spin_ms (spin through GPU waits): iPhone +28 -> +1 ms after 50 ms idle, + one throwaway call -> +1 ms after 5 s; default stays 2 ms (user decision 2026-11-18); left: the app-side warm-up hook, when wanted) First-call latency after idle (found by D9 idle-gap, 2026-11-18): interactive calls after a >= 1.5 s pause cost 1.8x (Kokoro Mac +40 ms) to 7x (GPT-2 prefill); iPhone measured 2026-11-18 19:00: Kokoro 64.7 -> 92.5 ms after 50 ms idle, ~105 ms (+40 ms) after >= 0.5 s; split GPU clock ramp vs host-side driver work (Metal System Trace of one post-idle call), then try a pre-warm (a tiny dispatch when the user starts interacting / a low-rate keep-alive while a session is active) and measure its cost and win; report to the app side only with numbers
  - Search online first: Apple MPS tuning hints (empty command buffer up to 2.5 ms, keep the next command buffer queued), metal-perf book command-memory.md (pool shrink timer, 1 s), GPU DVFS ramp-up reports (CUDA cold-start threads), WWDC19 606
- [x] D12 (2026-11-19 11:30: lessons of the misleading clock comparison: `power -- CMD` (any framework's benchmark under the same sampler), a caveat line on every --power block, token-io Llama decode targets llama3_*_decode_tio (the recorded graph; the default decode targets build the logits graph), profiling.md section "Measuring clocks and comparing with other frameworks"; then the rename (prof-lokinfer-v2 -> prof-lokinfer, Python -> prof-lokinfer-legacy; wrappers, crate, build dir, install script, docs, tests)) Tool + doc fixes from where the tool misled; rename
  - Search online first: none (a lesson from our own measurement)
- [-] D11 (2026-11-18: dropped, user: skip this feature) gpudebug replay for in-model GPU counters on the iPhone (blocked: needs the Xcode app running for remote gpucapture / gpudebug; the Mac's M2 Max is too old for gpudebug profiling): capture LokiHost (MTL_CAPTURE_ENABLED=1, boundary = its command queue, count = command buffers per call), replay `profile run --gpu-state high --exec serial`, fetch counters / shader intervals, attach to the run's kernel table
  - Search online first: metal-perf src/gpudebug/session.rs + profile_args.rs (quirks: error: lines with exit 0, wait for disp0, no spaces in fetch paths), Apple gpudebug / gpucapture help, docs/impl-notes/research-metal-perf.md section 3 capture / profile

## Llama 3 MXFP8 port (G) (user, 2026-11-28; method: docs/how-to-port-model.txt; each item through docs/implementation-instructions.txt)

Model: iPhone only (the Mac's M2 Max has no MX formats in hardware / MLX's fast paths): `mlx-community/Llama-3.2-3B-Instruct-bf16`
converted with `mlx_lm.convert --q-mode mxfp8` (OCP microscaling: blocks of 32 values, one shared E8M0 power-of-two
scale, elements FP8 E4M3). Forward pass only. Goal (user): "optimize the hell out of this model and beat the fastest
reference frameworks" (steps 14-15 required). Plan + status: `impl-notes/llama3-mx-port-plan.md`.

- [x] G0 (2026-11-28 16:06: todo G / H, dashboard items, docs/impl-notes/llama3-mx-port-plan.md; F archived) Todo list + the plan doc
- [x] G1 (16:20: layout verified (mx.py = mx.dequantize bit for bit), exactness (f16: all MXFP4, all but 1 MXFP8 weight), research: MLX bit-trick decoders, Metal 4.1 native FP8 / FP4 + blockwise matmul2d (opt-in experiment); plan doc) Study the format: MLX's mxfp8 layout (packing, scale encoding, group size, which tensors are quantized: embedding / head / norms), the exact dequant (E4M3 incl. subnormals / NaN, E8M0 bias), A20 Pro (Apple10) hardware / Metal 4 support for FP8 (tensor ops, conversion instructions)
  - Search online first: OCP MX spec v1.0, MLX mlx/backend/metal/kernels/fp_quantized*.h / quantized.h (mxfp8 mode), mlx PRs adding mxfp4 / mxfp8 / nvfp4 (2025-2026), mlx_lm convert --q-mode docs, Apple Metal 4 / MSL 4 FP8 types, A19 / A20 GPU FP8 support
- [x] G2 (16:29: reference_mx.py + mx.py (= mx.dequantize bit for bit); MXFP4 f16 greedy = mlx-lm 30 / 30; MXFP8: our f16 = the float64 argmax everywhere on short; mlx-lm departs at token 12 where the f64 margin is 0.17 (MLX runs bf16 activations): the reference is right) Reference: the converted model in torch (exact dequant of the MLX arrays), checked against mlx-lm's greedy text on the same weights
  - Search online first: mlx-lm generate with mxfp8 models, MLX mx.dequantize mode="mxfp8"
- [x] G3 (16:20: plan doc Design: BITS 88 / 84 in the q8 family, bit-trick decode + power-of-two scale (exact f16(w)), native Metal 4.1 MX matmul2d as an opt-in A/B) Study for the port: which lokinfer kernels map (q8 family with an FP8 element decode + power-of-two scale: exact in half?), hardware FP8 paths on the iPhone tensor units, fusion plan reuse from the 8-bit / Q8_0 ports
  - Search online first: MLX qmv / qmm mxfp kernels, MLX Swift mx support, llama.cpp MXFP4 / FP8 Metal kernels, Apple tensor-op dtypes (mpp::tensor_ops supported element types)
- [x] G4 (16:08: DEFAULT_META Llama-3.2-3B-Instruct-MXFP8 / -MXFP4, the 3B's 8 cases) Important shapes (the 3B's Q8_0 / Q4_K_M cases) + DEFAULT_META entries
- [x] G5 (16:39: mxfp8_3b_* + mxfp4_3b_* (f16 tokens = the f64 argmax except near-ties)) Golden data (--format mxfp8, 3B)
- [x] G6 (17:32: closed: MLX Swift's numerics = mlx-lm's (same Metal kernels): its text departs from the float64 goldens only at the token-12 near-tie (bf16 activations, f64 margin 0.17); 16:26: MLX Swift main MXFP8 RECORDED (re-signed harness, profile to 12-05): prefill 33.1 / 107.2 / 378.0 / 1484.1, decode 31.91 / 32.80 / 36.08 ms, C=8192 died (memory, as on Q8_0); its verify vs the goldens pending (G5); the only exact MXFP8 baseline; 16:20: research done: MXFP8 = MLX Swift main only (no harness change); MXFP4 + llama.cpp via a lossless GGUF repack) Baselines on the iPhone: MLX Swift (main) on the same converted dir (the native engine), others that run MX formats (llama.cpp: MXFP4 only?, Core AI?)
  - Search online first: MLX Swift main mxfp8 support, llama.cpp ggml MXFP8 status, Core AI / Core ML fp8 on iOS 27
- [x] G7 (16:39: fold_checkpoint_mx / load_weights_mx (codes + E8M0 as stored; 9 bf16 gains round in f16, max 3e-8, as the Q8_0 3B); dequant_mx8 / mx4 ops CPU + GPU (agent: bit for bit, every code); basic graph = the goldens) Basic implementation: dequant op (CPU + GPU) + basic graph; op tests (incl. every E4M3 code)
- [x] G8 (16:39: tests/models/test_llama3_mx.py --run-slow 8 passed (opt + token-io short / medium, basic, lossless fold; both modes; MXFP4 medium = a near-tie at 28, margin 0.009)) E2E model test vs the goldens (iPhone 3B through the bench verify; Mac correctness via the basic / opt graphs where the kernels run)
- [x] G9 (16:39: the q8 family's fusion plan with BITS 88 / 84: fused qkv / gate|up GEMMs, rms-fused + SwiGLU paired kernels, attention_rope_kv_opt, dense head + argmax) Fusion plan (the q8 kernel family with an MXFP8 element decode)
- [x] G10 (16:51: + few-row tensor GEMV lk_f16t_gemv[_gu]_mx*_nax (f16.mx_gemv_nax_rows / _vl), rms-fused GEMV (f16.mx_rms_gemv_fused), Mac few-row MMA; test_mx_gpu.py 691 passed (Mac); 16:44: iPhone test_mx_gpu.py 511 passed (--device=iphone, tensor paths included); 16:39: agent: lk_mx.h decoders (MLX / Marlin bit tricks, scale folded: exact), GEMV (16 / 32 values per lane), tensor loaders + gu / small tiles, embedding, head, dequant; test_mx_gpu.py 511 passed (Mac); no Mac few-row / steel (dequant + f16 GEMM there), no rms-fused GEMV yet) Fused kernels implemented + tested (GEMV, few-row, tensor loaders, head, embedding)
- [x] G11 (17:08: closed: 17:04: few-row MX GEMV on (prefill 16 32.6 vs MLX 33.1), MXFP8 decode shape 8x1 (-5 %), rms-fused qkv (-1 %); prefill 16 / 128 / 512 / 2048 recorded, all best; decode cool rerun queued; first MXFP8 run: prefill 128 / 512 ahead of MLX Swift; prefill 16 61.1 vs 33.1 (few-row MX GEMV ported, A/B queued); decode measured warm; MX GEMV shape tune queued) First kernel optimization pass
- [x] G12 (17:08: rms-fused qkv GEMV (f16.mx_rms_gemv_fused, -1 % MXFP8), the q8 family's fusions (qkv / gate|up, RoPE + KV in the attention prologue); staged MX GEMM in A/B) First model optimization pass
- [x] G13 (17:08: MLX Swift main + lokinfer rows recorded: lokinfer best on all 7 comparable cases, C=8192 lokinfer-only (MLX Swift OOM)) Benchmarks on the dashboard
- [x] G14 (17:27: closed; 17:23: few-row GEMV (VL 32), staged MX GEMM (prefill 512 -5 %, 128 -9 %), decode shape 8x1, rms-fused measured (off); prefill re-record running) Kernel optimization to the best
  - Search online first: per kernel: MLX's mxfp qmv / qmm Metal kernels and their PR history
- [x] G15 (17:27: every comparable case best (7 / 7; C=8192 has no exact baseline: MLX Swift OOM); 17:08: ahead on every comparable case (prefill 32.63 / 93.93 / 339.84 / 1390.13 vs 33.14 / 107.22 / 377.95 / 1484.15; decode 30.61 / 31.72 / 35.12 vs 31.91 / 32.80 / 36.08); staged GEMM A/B pending) Model optimization until lokinfer beats the fastest baseline on every case
- [x] G16 (17:32: docs/models/llama3-mxfp8.md / mxfp4.md (agent draft + final tables), README / llama3.md links, plan doc status, diaries, guide + port details lessons, time accounting, dashboard main page = the MX models) Final doc sweep: docs/models/llama3-mxfp8.md, diaries, details docs, dashboard main page

## Llama 3 MXFP4 port (H) (user, 2026-11-28; after G; same method)

Model: iPhone only, `mlx-community/Llama-3.2-3B-Instruct-bf16` with `mlx_lm.convert --q-mode mxfp4` (blocks of 32, E8M0
scale, elements FP4 E2M1: 8 values {0, 0.5, 1, 1.5, 2, 3, 4, 6} x sign). Same goal and steps as G (H0-H16), reusing G's
plan, reference, baselines harness and kernels with an FP4 element decode.

- [x] H0-H5 (16:48: shared with G: plan doc, mx.py (mxfp4 = mx.dequantize bit for bit), reference_mx 3b-mxfp4 (f16 greedy = mlx-lm 30 / 30), DEFAULT_META, mxfp4_3b_* goldens) Plan section, format study, reference, shapes, goldens (as G0-G5, --q-mode mxfp4)
  - Search online first: MLX mxfp4 kernels (fp_quantized.h), gpt-oss MXFP4 on Apple GPUs (llama.cpp kernel_mul_mv_mxfp4, MLX), FP4 E2M1 decode tricks (LUT in registers / half construction)
- [x] H6 (17:10: closed; 16:26: MLX Swift main MXFP4 RECORDED: prefill 21.5 / 104.7 / 352.0 / 1435.5, decode 17.33 / 18.41 / 21.80 / 26.22 ms; agent building the lossless MXFP4 GGUF for llama.cpp) Baselines: MLX Swift main, llama.cpp (MXFP4 is a GGUF type: a converted GGUF of the same weights if exact)
- [x] H7-H10 (16:48: BITS 84 in the q8 family (agent), test_mx_gpu.py 511 Mac + 511 iPhone, test_llama3_mx.py (3b-mxfp4 opt / basic / fold); iPhone verify short identical, medium near-tie at 28) Basic + fused kernels with the FP4 decode, E2E test
- [x] H11-H15 (17:27: ALL 8 BEST: prefill 20.35 / 80.28 / 314.24 / 1361.14 vs best 21.52 / 104.67 / 352.04 / 1435.47, decode 16.56 / 17.55 / 20.90 / 25.08 vs 17.33 / 18.41 / 21.23 / 25.61 (few-row GEMV VL 16, staged MX GEMM, decode 4x4);  dashboard 7 / 8 best: decode 16.56 / 17.55 / 20.90 / 25.08 vs 17.33 / 18.41 / 21.23 / 25.61, prefill 16 / 128 / 2048 best; prefill 512 near (staged MX GEMM A/B running); few-row GEMV on (prefill 16 20.3 vs 21.5): prefill 16 / 128 / 2048 recorded best, 512 near (358.95 vs 352.04: staged MX GEMM being ported); decode ahead while fair, cool rerun queued; first run (fair): decode 16.46 / 17.53 / 20.89 ahead of both baselines, prefill 128 / 2048 ahead; to fix: prefill 16 (59.6 vs 21.5: few-row MX GEMV A/B queued), prefill 512 (+2 %), C=8192 (measured serious)) Optimization until lokinfer beats the fastest baseline on every case
- [x] H16 (17:32: with G16) Final doc sweep: docs/models/llama3-mxfp4.md
- [x] H17 (17:33: commit 408c0e2 (repo-local identity, private-info scan clean), bundle verified (main + v0.0.1 / v0.0.2), my-apps/lokinfer/lokinfer-bundle.zip; the user pushes from another device) After every todo task: commit + bundle zip to iCloud my-apps/lokinfer/ like before



## DROPPED 2026-12-06 (user): the v0.0.3 full test on main (T) -- main too stale after the MLX removal; restart on next

## Full test + v0.0.3 tag (T) (user, 2026-11-29; method: docs/how-to-full-lokinfer-test.txt, vs v0.0.2)

- [~] T1 (2026-11-30: main got the runtime GPU-release fix; the 8-bit 8B tests pass alone but time out in init after
  the f16 8B in the same process -> own_process marker: held back and re-run in a fresh pytest process at the session
  end via exec (tests/conftest.py; a child process with the parent alive still paged): verified 6 + 8 passed;
  full Mac release tier on main running 17:22; T docs on main updated: correctness-testing.md, todo.md, worklog) Step 1: all tests, Mac + iPhone, release tier (--run-long)
  - Mac: unit 80 (+2 skipped), lit 30, pytest 8107 passed / 4 failed / 33 errors (32 min): the 8B Llama memory overlap
    (fixed: class-scoped f16 8B fixture, certified-head test frees its 16 GB), MNIST dynamic batch (pressure only),
    prof_runtime remote_gpu_inspect (73 s > 30 s timeout: fixed). To re-run: the 8B Llama files on an idle Mac.
  - iPhone: on-device C++ 82 passed (x2); pytest 6757 passed / 25 failed / 34 errors in 2 h 12 min (USB-transfer bound,
    T6): 32 = the 8B overlap, 3 = BrokenPipe in the hangs, 4 MobileNetV2 GPU + ~20 more to identify (re-run queued). Fixed on the way:
    LokiHost stopped accepting after a client disconnect (re-listen + errno log), Q8_0 shared-B `_hd` kernel names.
- [x] T2 (03:44: both automatic compares PASS: Kokoro 225 / 225, durations identical, Mac / iPhone vs Python median 0.99700 /
  0.99702 (baseline 0.99710); Qwen-ASR Mac + iPhone 55 / 55 identical to Python, WER 0; pages e2e-runs/*/2026-11-29/; listening + reading approved by the user) Step 2:
  Kokoro + Qwen-ASR E2E (automatic compares gate steps 3-4; the user's listening / reading in parallel)
- [x] RESUMED 14:04 (was paused 2026-11-29 ~10:10 (user: laptop + iPhone unplugged, Mac on battery: no timing; resume later). Left: the
  iPhone re-run of step 1's failing areas (it reached tests/models/test_kokoro.py: 1 F + 1 E there, then the USB link
  dropped at 03:50), the 8B Llama files on an idle Mac, then T3-T5. Nothing was recorded after 03:44.
- [ ] T3 Step 3: re-record every stale lokinfer row (both devices; baselines untouched). PAUSED 2026-11-29 16:52 (user:
  start L first). Left: iPhone Qwen opt + basic GPU/CPU + 5 Llama benches; Mac Qwen GPU re-record (quiet Mac); the
  iPhone pytest re-run of the failing areas (scratchpad rerun2.sh); step 4 A/B (ab_step4.sh, 4 rounds).
- [ ] T4 Step 4: key models vs v0.0.2 (perf/tags/v0.0.2.json), fix regressions, re-run what they touch
- [x] T4b (2026-11-29: repo swept after the details doc: tracked + untracked text, docs, code, perf data; only this line matched; now vendor-neutral) Vendor-neutral sweep of the whole repo (user)
- [ ] T5 Commit + tag v0.0.3 + bundle zip to iCloud my-apps/lokinfer/
- [~] T6 (2026-11-30: analysis done (scratchpad iphone_tier_plan.md): ~50 GB = kernel tests re-sending identical
  weights per variant, ~20-25 GB = KV caches read back after every Llama call; step 1 (inputs >= 256 KiB via the
  phone's content-addressed put_tensor + run2, tests/conftest.py on main) and step 2 (kv_on_device marker: Llama
  KV caches stay on the phone between calls) written; phone verification pending (user took the iPhone 17:09)) iPhone release-tier pytest <= 30 min (user: "30m on iPhone should be the max too"; 2026-11-29: 2 h+, 50+ GB
  over USB): per-test traffic log (tests/conftest.py LOKINFER_TEST_TRAFFIC), keep outputs on the phone, upload weights
  once, visible progress
  - Search online first: pytest-xdist / remote-device test sharding, llama.cpp test-backend-ops on device, MLX test
    strategy for iOS; transfer-minimizing test oracles (on-device comparison, checksums)

