# Phase 3: ideas to make speech-to-text faster end to end (audit, 2026-11-15)

> Profiling tools: `tools/prof-lokinfer` (Rust) is the profiler; `tools/prof-lokinfer-legacy` is the Python tool it replaced (the same commands and run format, kept as the reference of the parity tests); see [docs/profiling.md](../profiling.md) "Two profilers".

The user asked (2026-11-15): "review the whole implementation for phase 3, do a full audit, and find places where you
think things can be optimized to get better perf E2E ... Don't add speculation techniques yet. The goal is to build a
list of ideas ... a kind of plan ... search online also to find tools / tricks / ideas". This file is that plan: what
the audit measured, every idea with its expected gain, cost, risk, how to measure it, and the sources. It also gives the
order to do them in.

**Hard rule for every item: the output text stays the reference's.** The tokens must be identical to today's, or a
first difference may appear only at a near-tie under the golden tests' rule (tests/python/test_speech_stt.py,
tests/models/test_qwen3_asr.py). The Qwen-ASR STT E2E test (docs/qwen-asr-e2e-test.md) must still pass.

**Excluded by the user ("no speculation yet")**: draft-verified decoding (the last partial transcript used as a draft:
for live dictation, 30 s final text ~1010 -> ~200-340 ms estimated, arXiv 2509.21740), a guessed preamble checked
afterwards, and any other guess-then-check scheme. These are parked in the "Later" section.

Research behind this plan (raw notes, with every URL, kept out of the repo): four parallel online passes on
- the decode loop;
- the encoder, prefill, load and tools;
- streaming input and the CPU path;
- batching long audio, cold start, and power / tools.

The sources that matter are cited on each item below.

## 1. What the audit measured (Mac M2 Max GPU, warm process, the shipped model folder)

Per stage (bench/speech/bench_e2e.py clips; the stage timers of `Transcription.timings`):

| clip | E2E | front end | encoder | prefill | decode (steps x ms) | decode share |
|---|---|---|---|---|---|---|
| 2 s | ~119 ms | <1 ms | ~6 ms | ~25 ms | ~8 x 10 | 69 % |
| 30 s | ~1010 ms | 3.7 ms | 49.5 ms | ~137 ms | ~79 x 10.2 | 79-81 % |
| 60 s | | | **164.8 ms** (3.3x the 30 s, for 2x the audio) | | | |
| 300 s | | | | | first step **21 ms**, then ~11 | 85 % |
| 1200 s | TTFT 13.8 s | | | | | |

Other measurements:
- **One decode step (~10.2 ms):**
  - ~77 % is the weight sweep at bandwidth;
  - ~12 % is ~200 dependent dispatches at 5-7 µs drain and ramp each;
  - 4-7 % is GPU idle between steps (0.4-0.7 ms);
  - the LM head is 13.6-15.6 % (622 MB of f16 per token);
  - attention is 3-4.5 % at C <= 480 and 18 % at C = 4860.
- **iPhone (A-series GPU):**
  - decode is 32-37 ms per step, of which 2.4-3.4 ms is the gap between steps;
  - 30 s E2E is ~2.9 s.
- **GPU idle ramp:**
  - after ~0.4 s of idle, the encoder of the 5 s clip takes 24-69 ms instead of 13.7 ms;
  - the first command buffers after idle run at a low clock.
- **Load (fresh process, pages cached):**
  - ~3.5 s with warm-up;
  - 1516 ms without warm-up;
  - the device, the 640 blob files, 640 buffers and 44 pipelines account for < ~100 ms, so the rest is page-in and
    wiring.
- **Front end:** 0.1-3.7 ms (resample 0.12 ms per audio-second, mel 30 min in 92 ms). It is not worth touching.
- **The host side of the decode loop** (argmax and logits copy) was already cut in F4 with no gain. The cost is the
  GPU idle between steps, not the CPU work.

## 2. The ideas, ranked (gain x confidence / cost)

Gains are for the Mac 30 s clip unless said otherwise. "decode %" x 0.8 ≈ E2E %.

### P1. Map the weight blobs `MAP_SHARED` instead of `MAP_PRIVATE` (load time) — DONE 2026-11-15: Mac load 551 -> 214 ms
- **What:** src/ir/binary.cpp, the blob mmap, has one flag. Metal's residency request on a private mapping walks or
  copies every wired page.
- **Measured by the research probe on this Mac** (512 MiB of a real blob, 3 runs): `requestResidency` took 57-69 ms
  with MAP_PRIVATE and ~5 ms with MAP_SHARED. That is ≈ 300 ms vs 25 ms per 2.6 GB, so a warm load would lose
  ~200-300 ms.
- **Cost:** XS. **Risk:**
  - the blobs are read-only, so check that nothing writes through the mapping;
  - check the iOS footprint accounting.
- **Measure:** fresh-process load time (10 runs, median) and the phys_footprint before and after; all tests.
- **Sources:**
  - https://github.com/geisten/geistlib/issues/541
  - llama.cpp src/llama-mmap.cpp

### P2. Attribute the load (stage timers, `mincore` per blob, `fs_usage`) before optimizing it further — DONE 2026-11-15
- Result (Mac, LOKINFER_STT_LOAD_TIMES=1, after P1): warm fresh-process load 223 ms = manifest + tokenizer 16, encoder
  graph 64, generate graph 45, decode graph 10, warm-up 80 ms. The first load after a new build: 1383 ms (encoder
  262, generate 927, decode 91) = Metal compiling the pipelines, once per build / install: a Metal binary archive would
  remove it (research: insurance, 0 ms when warm). Nothing else worth chasing.
- **What:** split the 1.5 s (no warm-up) / 3.5 s (warm-up) into its parts: open and map, residency, pipelines,
  warm-up pass. Then pick among:
  - parallel prefetch when pages are cold (`F_RDADVISE` or MLX-style parallel pread: ~1-2 s on a cold read, 0 when
    cached);
  - overlapping residency and warm-up with the caller's own work on a loader thread (~50-150 ms);
  - a cheaper warm-up: today's warm-up decodes a real pass, while one dispatch per pipeline plus one tiny step may
    do.
- **Cost:** S to measure. **Sources:**
  - MLX mlx/io/load.cpp (parallel pread)
  - https://github.com/ggml-org/llama.cpp/pull/18012
  - Apple MTLResidencySet docs

### P3. Encoder cliff between 30 s and 60 s (49.5 -> 164.8 ms for 2x the audio) — CLOSED 2026-11-15: no cliff
- Result: the encoder scales ~linearly; the audit's 60 s number was measured right after a long decode, which leaves
  the GPU at a low clock (compute-bound work up to 1.7x slower for a while). Diary: qwen3-asr-f16-mac-gpu.md.
- **What:** the encoder should scale ~linearly; it runs windowed attention over 8 s windows and per-chunk convolutions.
  3.3x for 2x the audio is a kernel or shape cliff:
  - a GEMM picking another tile rule above some row count;
  - attention over the full sequence instead of per window;
  - a scratch reallocation.
- **Steps:**
  - profile s30 / s60 / s111 / s300 with prof-lokinfer (per-kernel time per call);
  - find which kernel grows superlinearly;
  - fix its rule.
- **Gain:**
  - up to ~100 ms at 60 s (~5 % E2E);
  - proportionally more at 111-300 s if the cliff continues: the encoder is ~10-15 % of TTFT for long clips.
- **Cost:** S to find, S-M to fix. **Risk:** low (encoder outputs are checked against the reference by the model
  tests).

### P4. Keep the GPU from going idle inside one call (encoder -> prefill -> first decode step) and at the call start — CLOSED 2026-11-15
- Closed: the slow start is the clock ramp after idle; a prepare() at record start can't hold the clock through seconds
  of speech (it drops within ms), only a continuous spin kernel would (Apple advises against; power). The measured
  after-idle penalty was also inconsistent (0 ms after 1 s, +16 ms after 3 s). No exact cheap fix.
- Measured 2026-11-15 (powermetrics every 25 ms, samples aligned to the stages): the slow state is the GPU's power
  budget. After a few seconds of sustained load (an s111 call: decode 4.3 s) the clock steps down from 1398 MHz to
  ~1040-1200 MHz for several seconds: the next s30 call's encoder 48 -> 68 ms (1113 MHz), prefill 137 -> 205-211 ms
  (1183-1340 MHz); decode unchanged (797-807 ms even at 1041 MHz: memory-bound). After 1 s idle the compute stages are
  back at 1398 MHz. Idea from it (new, P12): decode doesn't need the top clock; anything that lowers the decode's GPU
  power (fewer redundant dispatches, less wasted work) leaves budget for the next compute-bound stage.
- **What:**
  - (a) Remove the host round trips between stages: the encoder output, the prefill chunks and the first argmax each
    end with commitAndWait today. Every wait lets the GPU drop its clock. Asahi's firmware tables: the controller
    targets ~85 % utilization with a ~2 ms power-off delay.
  - (b) Explain the 21 ms first decode step on long clips (KV growth? a buffer created on demand? the attention kernel
    picking a split count?). A spike that big is a bug-like cost.
  - (c) A short, bounded GPU "pre-warm" when the caller announces intent (an explicit `prepare()`, e.g. when the app
    starts recording). Never a permanent spin: Apple advises against spin kernels.
- **Gain:**
  - (a) 0.5-1.5 % at 30 s, more on 2-5 s clips;
  - (b) 10 ms per long call;
  - (c) on a 2 s call after idle, up to ~5-10 % of 119 ms.
- **Cost:** S-M. **Risk:** none to the output.
- **Measure:** first the ceiling. Run Instruments' Metal System Trace with GPU Performance State = Maximum vs the
  default on the 2 / 5 / 30 s clips; the difference is everything DVFS costs (`macmon` also samples GPU frequency
  without sudo). Then add an "after idle" bench case (the app's real pattern: GPU idle while the user speaks, then
  transcribe).
- **Sources:**
  - Asahi drivers/gpu/drm/asahi/hw/mod.rs
  - https://github.com/vladkens/macmon
  - WWDC21 10157 / WWDC25 226 (Metal tracing)

### P5. Pipelined greedy decode (GPU argmax + token stays on the GPU + 2-3 steps in flight) — BUILT 2026-11-15, opt-in
- Result (Mac): same tokens; decode -1..-3 % per step; E2E -1.8 % (30 s) / -4.9 % (5 s) after 1 s idle, but +5..+15 %
  back to back: the next call's encoder + prefill run ~1.8x slower after an idle-free decode (GPU clock state). Opt-in
  (LOKINFER_STT_PIPELINE=1) until the iPhone A/B and P4's clock measurements. Diary: qwen3-asr-f16-mac-gpu.md.
- iPhone A/B 2026-11-15 (on-device loop GREEDY_TOK, LokiHost; ms per decode step, old generate-graph loop / decode
  graph synchronous / one step queued ahead): s5 32.42 / 29.08 / 28.89, s30 33.40 / 29.54 / 29.44, s111 34.74 / 30.85 /
  30.64; tokens identical. Queuing ahead buys only 0.2-0.7 % more: stays opt-in. (The -10..-12 % is P11's certified head.)
- **What:** today every decode step:
  - ends with a GPU->CPU sync;
  - leaves the host to pick the token;
  - encodes the next step, so the GPU idles 0.4-0.7 ms (Mac) / 2.4-3.4 ms (iPhone) per token.

  This is not speculation: every step's token is the same greedy argmax, just computed on the GPU and fed to the
  next step without a host trip. The design follows the round-1 notes in phase3-plan.md "F4":
  - an argmax fused into the LM-head kernel, using torch's first-index tie rule;
  - an embedding gather from a GPU token;
  - a per-step GenState slot (token, position);
  - an asynchronous run mode in `Executable` (no final sync);
  - 2-4 command buffers in flight: MLX keeps up to 10, and lokinfer's `gpu.inflight` already goes to 4;
  - the pre-encoded steps committed as an array (`MTL4CommandQueue commit:count:`);
  - the steps after EOS made free by indirect dispatch grids that the argmax zeroes (fallback: an early-exit flag).
- **Gain:**
  - Mac 4-7 % of decode (3-5.5 % E2E, 30-55 ms of 1010);
  - iPhone 7-10 %;
  - plus whatever the clock controller gives once the GPU never idles.
  - Reference points: Core AI's pipelined loop 20-25 % on its own slower loop (measured here); CUDA graphs 1.26x
    (H100) / 1.03x (L4).
- **Cost:** L. It is a runtime change for every model, so keep it behind a decode-only entry point. **Risk:** medium.
- **Measure:**
  - GPU idle per step -> ~0 (CB_TIMES / prof-lokinfer);
  - tokens identical on all golden clips;
  - decode ms/step A/B, cooled.
- **Sources:**
  - MLX transforms.cpp (`MAX_ACTIVE_TASKS = 10`), eval.cpp
  - Metal 4 MTL4CommandQueue.h
  - https://huggingface.co/papers/2605.30571
  - WebGPU dispatch study https://arxiv.org/html/2608.08730v3

### P6. Fewer dependent dispatches per decode step (fold combine + o-projection into decode attention, C <= ~2000) — CLOSED 2026-11-15
- iPhone bound (combine kernels skipped, timing only, old dense loop, 200 steps): s30 33.55 -> 33.42 ms, s111 34.74 ->
  34.21 ms per step (<= 0.4-1.5 %); Mac <= 3 % (phase 2 I4.55). Not worth a new kernel.
- **What:** the o-projection is linear, so each head's threadgroup can multiply its attention output by its 2048x128
  block of W_o. The cross-head sum and the residual are then folded into the next kernel's prologue, the
  `f16.rms_ss` partial-sum pattern. This removes 56 dependent dispatches per step.
- **Gain:** 56 x 5-7 µs = 0.28-0.39 ms ≈ 3 % of decode at C <= ~2000 (30 s to 2.5 min).
- **Cost:** M-L. **Risk:**
  - the summation order changes, so it goes through the near-tie rule;
  - W_o read by few threadgroups may fall below bandwidth.
- **Measure first** (timing only): a LOKINFER_DEBUG_SKIP_KERNELS upper bound.

### P7. Lockstep batched decode of the split passes (long audio beyond one pass, B = 2..7) — PARKED (the app's audio is never split)
- **What:** when the input is split anyway (> ~20 min on the Mac, > ~5 min on the iPhone):
  - prefill all passes, then decode B streams per step, so each weight byte read serves B tokens;
  - give each pass its own KV slab;
  - drop finished rows.

  Rows are independent, so each stream's tokens equal its B = 1 decode **if** the kernel keeps the per-row
  arithmetic. That means a "wide GEMV" that runs exactly the B = 1 reduction per column, not GEMM tiles: MLX's tiles
  flipped 30-38 of 256 greedy tokens in one report.
- **Gain:**
  - 20 min as 7 x 180 s: 59 s -> ~26-33 s estimated;
  - mlx-audio measured 1.9x at 4 and 3.1x at 20 segments on Qwen3-ASR-1.7B;
  - zero for one-pass clips.
- **Cost:** M. **Risk:** bitwise identity per row must be designed in and tested.
- **Measure:** a 30 min Mac / 12 min iPhone clip, tokens per pass = the sequential run's.
- **Sources:**
  - https://github.com/Neywa-Labs/mlx-audio/pull/783
  - transcribe.cpp `run_batched_step_loop`
  - https://github.com/ml-explore/mlx/issues/4265
  - https://github.com/ml-explore/mlx/issues/4819

### P8. Prefix KV reuse across calls when a `context` prompt is given — CLOSED 2026-11-15 (the app sends no context)
- **What:** keep the KV rows of the unchanged leading prompt (header + context) between calls. Always prefill that
  prefix as its own chunk, cached or not, so the kernel choices are identical in both paths.
- **Gain:** only with a context: e.g. a 100-token context at 30 s is ~25 ms (2.5 %), more on short clips. Zero
  without one (the header is 9 rows).
- **Cost:** S. **Risk:** low. **Measure:** E2E with a 100-token context, cached vs not; KV bytes equal.

### P10. Smaller items (each <= ~1-3 %, cheap) — PARKED (pruning + quiet CPU already in; the rest is tooling)
- **Last-layer prefill pruning:** the last layer needs K/V only for the non-last rows and the full MLP only for the
  last row: ~3.3 % of prefill (0.3 s per 20 min). Source: antirez/qwen-asr.
- **Keep the CPU quiet during GPU decode:**
  - decode uses ~84 % of the memory bus, and a saturating CPU load cost -72 % on an M4 (NeurIPS 2026 workshop);
  - park the CPU thread pool during GPU decode;
  - keep the host thread at user-interactive QoS.

  Measure decode with 0 / 4 / 8 busy CPU threads.
- **iPhone sustained regime:**
  - public data shows 38-65 % of burst speed after 1-4 min;
  - add a "sustained" bench with a 1 Hz thermal series (WhisperKit, arXiv 2603.23640), then test duty-cycle pacing.
- **Tools:**
  - os_signpost per stage and per decode step, plus one combined xctrace capture;
  - a sudo-less power / GPU-frequency sampler in bench_e2e.py (joules per audio-minute, DVFS check; `macmon`).

### P11. Certified-exact LM head (coarse screen + exact rescoring) — needs the user's OK
- **Study 2026-11-15 (user OK'd the study)**: 697 real decode hidden states (golden s5..s111, the GPU opt graph), the
  151,936 x 2048 f16 head; coarse codes symmetric with one f16 scale per 64-element group; rigorous bounds (row: ||x||
  ||e_row||; group: sum of per-group Cauchy-Schwarz) + a margin for the dense kernel's f32 rounding; exact logits in f64.
  Dense GPU argmax = f64 argmax on 697 / 697 (min top-2 gap 0.083). Survivors (median / p99 / max), bytes vs dense f16:
  4-bit group 4526 / 137814 / 147130 (useless: 59 % of steps > 2048 survivors); 5-bit group 3 / 142 / 1139, 0.34;
  **6-bit row 1 / 6 / 24, 0.39**; 8-bit 1 / 2 / 3, 0.52. The true winner survived in every step of every variant.
  Pick: 6-bit codes + per-group scales + one row norm (survivors <= 24: compaction trivial). Estimate: head ~1.45 ->
  ~0.6 ms per step if the coarse pass runs near bandwidth: decode ~-8 %, E2E ~-6-7 %. **Memory: +~250 MB (6-bit) /
  +~230 MB (5-bit), not the +95-120 MB first estimated** (codes alone: 151,936 x 2048 x 6 / 8 = 233 MB). Building it
  needs the user's go on that memory (iPhone budget).
- **Built 2026-11-15 (user: build it, Mac + iPhone)**: kernel lm_head_argmax_cert_opt (f16_fused.metal: screen, select,
  rescore with the dense K-split kernel's own per-row arithmetic, argmax with torch's rule; fallback = every row),
  tables embed.cert.codes / scales / norms (model.py cert_tables = model_store.cpp, byte for byte: exact int64 norms,
  direct double -> f16 rounding), used by the decode-step graph (decode.gpu) that SpeechToText now runs for every GPU
  decode step. Tests: 8 kernel tests (ties, NaN, fallback, both dense variants, the real table) = the dense argmax;
  golden clips; STT E2E 55 / 55 identical on Mac and iPhone. Speed (head + argmax per step, device-timed): **iPhone
  5.90 -> 2.63 ms (-3.3 ms, ~-10 % of the ~33 ms step), fresh and sustained**; Mac 1.85 -> 1.24 ms fresh but 1.79 ->
  1.81 under sustained load (the 6-bit unpack is ALU-bound and the GPU clock drops during decode, P4): Mac E2E neutral
  (interleaved one-process A/B -3..+2.5 %). Mac retry: an 8-bit (char4) screen (less ALU, 0.52x bytes, +~330 MB).
- **What:** a low-bit copy of the 151,936 x 2048 head screens the candidates. Only the survivors are rescored in f16,
  with a rigorous bound, so the argmax is provably the dense one. Otherwise it falls back to the dense head.
- **Why it needs the user's OK:** it stores a quantized index (+95-120 MB) even though the output stays exact.
- **Gain:** -6..-8 % of decode if the coarse pass reaches bandwidth; also on the iPhone.
- **Step 0 is a numpy study** on the golden clips' hidden states (survivor and fallback counts); build only if
  survivors are <= 2-3 %.

## 3. Checked and not worth doing (with the reason)

- **Prefill chunk-size tuning:** flat from 512 to 2048 (mlx-lm #1781).
- **Prefix cache of the 9-18 header tokens without a context:** < 0.1 s per 20 min.
- **Overlapping the next pass's encoder / prefill on a second queue:** 0-4 s at best and possibly zero, because one
  Apple GPU gives one queue's work most of the machine.
- **CPU / ANE encoder or CPU+GPU split prefill:** breaks token identity (FusionML arXiv 2607.22785: 1 of 6 configs
  flipped a near-tie), and is no faster than the 49.5 ms GPU encoder.
- **SME2 for the decode GEMV:** bandwidth-bound.
- **One big weight file, dyld tuning, direct I/O:** <= ~30 ms or a loss.
- **Metal 4 binary archive:** insurance for the first run after an update or reboot, 0 ms when the shader cache is
  warm.
- **ICB replay, persistent megakernels, GPU priority APIs:** closed earlier (phase 2 research; no forward-progress
  guarantee on Apple8).
- **Forcing the `language English<asr_text>` preamble:** already done. The SUFFIX ends with 11528 6364 151704, so
  lokinfer never decodes those 3 tokens.

## 4. Later (excluded now by the user: speculation)

- **Draft-verified greedy decode for live dictation** (the last partial transcript as the draft; one batched verify
  pass instead of K steps): 30 s 1010 -> ~200-340 ms estimated; larger ratio on the iPhone and CPU.
- **Volatile partial text while recording:** UI only, never the final.

## Outcome (2026-11-15)

Kept: P1 (Mac load 551 -> 214 ms), P11 (certified LM head: iPhone decode -10..-12 % per step in-model, Mac
neutral, same tokens). Built but opt-in: P5 (pipelined decode). Explained / closed: P2, P3, P4, P6, P8, P11b, binary
archive. Deleted: P9 (user). Parked: P7, P10.

## 5. Order of work

Each step goes through the Implementation Instructions, with an online search first (the item's sources above), an
optimization-diary entry, the perf/todo.json line, and the STT E2E test (docs/qwen-asr-e2e-test.md) plus the golden
tests after every change.

1. **Measure:**
   - P4's ceiling (forced max GPU state vs default);
   - P2's load split;
   - P3's encoder profile.

   All small; they decide how much P4 / P5 are worth.
2. **P1** (one flag), then **P3** (the encoder cliff), then **P4 (a)(b)** (no idle between stages, the 21 ms first
   step).
3. **P5** pipelined decode. This is the big one: design note first, decode-only entry point, Mac then iPhone.
4. **P6**, **P8**, **P10**'s pruning and CPU-quiet items.
5. **P7** batched multi-pass decode (iPhone long recordings benefit most).
6. **P11** (quantized screening index): the user OK'd the study (2026-11-15).
