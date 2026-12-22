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
- Gemma 4 31B QAT Q4_0 port (G4) done 2026-12-17 (Mac GPU forward pass, #1 on 8 / 8, 1.17-1.91x; archive).
- Qwen3.8 27B UD-Q5_K_M port (Q38) done 2026-12-19 (Mac GPU forward pass, L1 154 / 154, L2 8 / 8; archive).
- Gemma 4 26B-A4B E2E explode (G26X) done 2026-12-20 (closed by the user; L1 0 losers, L2 7 / 7, L3 #1 6 / 6:
  TTFT 1.27x, TPOT 1.40x vs the best engine; archive perf/todo-g26x-archive.json).
- Open: Mistral 5 Nano MXFP4 port (MN5, below; started 2026-12-20 18:30).
- Open, in parallel: lokinfer-server for pi (SRV, below; background agents).

## Mistral 5 Nano Preview MXFP4 port, Mac GPU (MN5) (user, 2026-12-20; started 18:30, plan docs/impl-notes/mn5-port-plan.md)

User, verbatim: "Port this model with the how-to-port-transformer-model doc. The goal is to optimize the hell out of this
model and completely explode the fastest reference frameworks, and surpass yourself."
Model: ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF, NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf (53.38 GB; text model,
no mmproj; optional mtp-...-MXFP4.gguf 3.53 GB speculative head later). Upstream mistralai/NemoChonk-Nano-95B-A7B-Preview:
experts trained with MXFP4 fake-quant (params.json experts_fake_quant mxfp4) -> MXFP4 experts are lossless.
Constraint: the Mac has 32 GB -> the model does not fit in RAM: experts streamed from SSD + RAM expert cache
(docs/impl-notes/moe-expert-offloading-survey.md, requirements 1-8; lossless by default). References: llama.cpp (b13465+,
mainline MoE cache with direct I/O) and MLX (mlx-lm PR #2203 / oMLX) on the same machine.
Architecture: 72 layers, hybrid pattern (linear-attention "M", DSA sparse attention top-2048 "*", MoE "E"), dim 3072,
512 experts top-10 + 1 shared, expert latent 768, squared-ReLU FFN, vocab 262144, 1M context.
Correctness (user 2026-12-20: "the hard part is generating golden data once"; "can be done by running model piece by
piece"): goldens generated ONCE by running the official checkpoint piece by piece (one layer's weights loaded at a time,
all prompts' activations through it on the CPU, saved, freed); plain-PyTorch stand-ins for GPU-only kernels (DSA, FP8
indexer / KV) checked against the reference code's math; llama.cpp on the same GGUF as a second independent check.
Perf references per level (proposed + approved by the user 2026-12-20: "love it, keep that"): L1 = MLX ops (mxfp4 gather_qmm etc.) + llama.cpp
test-backend-ops; L2 = a layer-truncated GGUF that fits in RAM (same shapes, compute only) run by lokinfer and llama.cpp
(MLX only if the mlx-lm PR model code runs it); L3 = the full model out of core vs llama.cpp with its MoE cache (same file,
same machine, same cache budget); MLX L3 not comparable (no expert streaming: swap).

### MN5 L3: what is left, in the user's order (user, 2026-12-21 21:59-22:08)
- [x] 1. C++ driver FIRST (user: "rewriting the driver in C++ must be the very first task"). Worktree ~/i/lokinfer-mn5cpp.
      - [~] 1 export: packed trunk (fold.pack -> packed/), Mn5(export=True), models/mn5/export_text.py (one multi-entry
            "mn5.gpu" skeleton, runner manifest, state as kv_groups); export run queued.
      - [~] 2 runner hook in src/text/pipeline.cpp (manifest "runner": moe_stream; synchronous logits path): compiles.
      - [x] 3 C++ ExpertCache (src/text/runners/moe_stream.cpp: GPU pool + host level, 4 pread readers, cold prefill,
            pf_cold, prefetch): gate-correct since 22:42; + copiers, pf_cancel, host_auto, pressure handler (12-22).
      - [x] 4 segment driver + layer-major prefill (same file): multi-turn checked 12-22 02:37 (1169 tokens reused
            through the [/INST] snapshot marker, same tokens as a cold run).
      - [x] 5 gate PASSED 22:42 (commit b50925f, branch mn5-cpp): answer-long greedy ids sha 8310f5bc3616 = the
            Python driver (first try differed: the export baked the empty mn5 runtime_options.json instead of
            MN5_OPTIONS -> other kernels, other summation order; write_graph(runtime_options=) fixed it). Load 1.4-1.7 s
            (Python 7.06, llama.cpp 3.13), TPOT 64.4 vs 68.7 ms Python, TTFT 4467; cache bookkeeping 0.42 ms / token
            (Python 2.2); 2nd request same tokens (state never re-zeroed: correct).
      - [x] 6 component table with the C++ engine (bench/models/mn5_components.py C++ arm): 12-22 04:00, every row
            ours: TTFT 0.75x / 0.72x / 0.59x (cold / multiturn-warm / warm cache), TPOT 0.36-0.37x, render 0.64x.
      - [~] 7 the fixes in the C++ cache (pf_votes, copier threads, rank-gated SSD prefetch) under the rule.
            Search online first (done 22:48): SPICE (arXiv 2608.21240: gate on the predicted set's probability mass,
            adaptive depth), SpecMD (2602.03921: score-based prefetch uses bandwidth better), MoE-CORE (2610.01950:
            bounded transfer of the top-ranked experts), Ferry (2612.14885: rank-prioritized), Fate (2502.12224:
            shallow layers predict worst). Plan: pf_votes 3 for multi-row prefetches (sweep knee: 2 / 3 / 5 / 8 =
            26.17 / 25.63 / 25.29 / 25.16 GB); SSD prefetch only ranks < k or until cumulative weight >= tau (host
            prefetches always); copier threads for demotions.
      - [ ] 8 GPU-side slot table / fewer submits. Search online first (done 23:08): a Metal commit + wait round trip
            is ~0.12 ms on an empty kernel (M2 Max) and up to 2.5 ms worst case (Apple MPS tuning hints, dev forum
            767853); Apple: avoid waitUntilCompleted in batched work. 57 synchronous calls / token cost ~12 ms. (a)
            async_mix: commit each block's mixer with runAsync (no CPU wait), its FFN queues behind it on the same
            queue -> 29 waits / token instead of 57 (patch drafted, env LOKINFER_MN5_ASYNC_MIX, A/B after A/B 6).
            (b) later: commit the FFN before the experts land, the GPU waiting on a shared event the readers signal
            (MTL4CommandQueue waitForEvent; caveat: a timed-out wait unblocks the queue -> needs a fallback).
            (c) the submit cliff itself (23:12 research): a Metal porting playbook (metalwatch-vi.github.io/playbook)
            reports a wire / unwire cliff once queue-attached residency sets pass ~13.7-17 GiB on a 24 GB Mac
            (MoltenVK #2890: 521k wire / 549k unwire events, GPU idle 83 % -> 0 % and 3.4x FPS after the fix); fixes:
            per-command-buffer residency sets holding only what that buffer uses (<= 32 per buffer) instead of one
            queue-attached set, and fewer, larger command buffers. Ours attaches every allocation to the queue's set:
            a per-call set (the call's constants + arena + inputs + the pool) would keep each buffer's set well under
            the limit -> the one-level ~16 GB pool (no host copies, TTFT -14..-20 %) without the cliff. Runtime option,
            default off (user 12-21). A/B 7 first checks whether async commits alone dodge it.
            A/B 7 (C++, cooled, 2 rounds, same tokens), TTFT / TPOT ms, vs votes3 4243 / 67.6 and 4130 / 62.2:
              + async_mix  4127 / 59.6 and 4122 / 59.2 -> ACCEPTED (TPOT -4.8 % on the clean round, TTFT equal)
              + pf_cancel  4040 / 61.9 and 4049 / 62.0 -> ACCEPTED (TTFT -2..-5 %, ~830 reads cancelled, TPOT equal)
              one level 9.9 GB, no host level: 4158 / 102.4 (the cliff); + async_mix: 4278 / 337.8 -> a fed queue makes
              the cliff 3x WORSE: the cost follows commits / buffers in flight, not GPU idle. iogpu: wired collector on,
              dynamic low-water mark (root sysctls are not our fix) -> per-buffer residency sets, micro-test next.
            12-22 00:22 CLIFF FOUND (metal-cpp micro-test, tiny buffers each touching 3.3 MB of the held memory):
            16 GB in the QUEUE-ATTACHED residency set -> 0.494 ms per back-to-back buffer vs 0.048 with the same 16 GB
            in a detached (requested-resident) set; 10 GB attached: 0.047. Fix direction: keep the big expert pool
            out of the queue's set (per-command-buffer sets / detached), then the one-level ~16 GB pool. Next micro-
            test (after A/B 9): per-buffer 1 GB sets and one 10 GB per-buffer set.
- [x] 2. Fix the 4 stages the user picked (from the component table). RULE (user): "the goal isn't to fix them at all
      costs. I fix only can be accepted if it doesn't affect negatively something else" (gate: TTFT, TPOT, multiturn,
      bytes, same tokens). Columns as in the user's table: ours | llama.cpp | winner | why | effect on E2E.
      - [x] A. KV reset for a new prompt (DONE in C++: never re-zeroed, same tokens on a 2nd request): 4-5 ms | 0 ms | llama.cpp | fresh zeroed state tensors each request | 0.1 %
            of TTFT (easy fix). Python: reset keeps the KV tensors (guard test passed: same tokens; A/B running). C++:
            never re-zeroed (the kernels reset the state at position 0).
      - [ ] B. Prefill expert bytes: 27.9 GB | ~23.5 GB | llama.cpp (+19 %) | prefill prefetch + two-level cache read
            more | up to ~0.7 s of TTFT. 22:26 round 1: pf_votes 3 (a prefill prefetch only for experts >= 3 rows
            predict; the filter only acts on multi-row prefetches) = prefill SSD 27.87 -> 25.63 GB, TTFT 4364 -> 4001
            ms (-8.3 %), TPOT 68.7 -> 68.0, same tokens. Round 2 (a slow round: default 5321 ms): TTFT 5211 vs 5321
            (-2.1 %), TPOT 70.16 vs 70.02 (+0.2 %, noise) -> passes the rule (better or equal everywhere). Sweep 2 / 5 / 8 queued (SeqMoE: prefetch the
            high-frequency experts first; Ostinato: thresholds are non-monotonic).
            C++ A/B 6 (cooled, mac_wait_cool before every arm, same tokens): TTFT 4452 / 4463 -> 4129 / 4120 ms
            (-7.3 / -7.7 %), TPOT 63.4 / 64.6 -> 62.6 / 64.2 ms, prefill reads 8338 -> 7667 (25.6 GB). ACCEPTED by
            the rule: becomes the manifest default (expert_cache pf_votes 3) once A/B 7 ends.
      - [~] C. Decode SSD bytes: 65 reads (218 MB) | 46 reads (155 MB) | llama.cpp (+41 %) | wrong prefetch guesses
            (pf_read cut them 14 %) | bandwidth / energy, part of the 15.3 ms wait. pf_votes does not touch decode
            (65.22 vs 65.27 reads / token): needs its own lever (next). 23:01 C++ rank6 (SSD prefetch only ranks < 6
            in decode, env LOKINFER_MN5_PF_SSD_RANK): SSD loads -18 % (73.4 -> 60.0 / token incl. prefill), wasted
            prefetches 44.3k -> 28.5k, but the exposed wait stays 21-22 ms (skipped ranks come back as demand misses);
            TPOT noise-level -> cooled A/B 6 running 23:03; next try = cumulative-mass gate (SPICE).
            A/B 6 (cooled, 2 rounds, same tokens): decode SSD reads 65.3 -> 51.9 / token (-20.5 %) but TPOT 63.4 / 64.6
            -> 65.9 / 66.2 ms (+3.9 / +2.4 %): REJECTED by the rule (as pf_ssd_min in Python): a skipped right guess
            becomes an exposed demand miss, a wrong guess only costs idle SSD time. Bytes need better precision, not
            gating; open.
      - [x] D. Host-level copies + demotions: ~29 ms of reader-thread time / token | none | ours costs | evicted experts
            copied to RAM on the same 4 reader threads as the SSD reads (~20 % of their capacity) | inside the 15.3 ms
            wait, new lever. copy_pool 2: TPOT -6.1 % but TTFT +1.4 % -> rejected by the rule; copy_pool 4 round 1:
            TPOT -1.7 %, TTFT +0.6 %; round 2: TPOT -2.7 %, TTFT -12.2 % -> too noisy to call; re-measured in the
            C++ cache (real copier threads).
            DONE 12-22 01:29 (C++, A/B 9-13, cooled, same tokens): copiers v1 rejected (TTFT +2.3 %, cancels lost);
            v2 TTFT +1.9 % r2 -> rejected; v3 (a cv per queue, copiers for decode loads only, a demoted job stays
            cancellable): TPOT -4.5 / -5.9 %, TTFT +0.4 / -0.05 % -> ACCEPTED, manifest default copiers 2. The one-level
            pool route (no copies at all) is closed on this Mac: past ~10 GB the GPU working set leaves the wired
            budget (13 GB attached per buffer: 281 ms / token; detached: wrong tokens at 15 GB).
- [x] 3. Beat and improve TTFT / TPOT as much as possible (user: "the goal is still to beat and really improve as much
      12-22 09:10 DONE (user approved L3: "and I approve for L3"): RECORD 5 (2026-12-22T08-22-57, eda6013) 12 / 12
      lokinfer #1: TTFT 0.16-0.71x, TPOT 0.24-0.37x vs llama.cpp (table in docs/results/e2e-results.md).
      as possible TTFT / TPOT"): completely crush llama.cpp. Now TTFT 4673 vs 5545 ms (0.84x), TPOT 66.4 vs 117.8 ms
      (0.56x); open losers on the recorded page: answer-long TTFT 1.15 (L3.9), multiturn-warm 0.905 (re-record).
      Beat llama.cpp at EVERY stage of the pipeline too, not just overall (user 19:16).
      12-22 00:15 (C++ driver, answer-long, side runs, not a record): TTFT ~4030 vs 5789 ms (0.70x), TPOT ~60 vs 119
      ms (0.50x), with pf_votes 3 + pf_cancel + async_mix as defaults. The recorded page still needs the L3 re-record
      (L3 #1 step 6 -> the record with the C++ engine).
      12-22 01:44 host level (C++ footprint is smaller -> room for more host RAM): A/B 14 (cooled, 2 rounds, same
      tokens, no swap-outs): 9 / 10 / 11 GB TPOT 45.9-47.7 / 43.8-47.5 / 42.2-42.8 ms vs ~58-59 at 6 GB (-28 %),
      TTFT unchanged (~4.0 s); decode SSD reads ~35 / token (llama.cpp 46: Fix C now flips through capacity).
      ACCEPTED: host_auto (cap 11 GB, sized at load from free + inactive + purgeable RAM minus the GPU pool minus 4 GB
      headroom). Now TTFT ~4.0 vs 5.79 s (0.69x), TPOT ~42 vs 119 ms (0.36x). A/B 15 (01:56): auto = 11 GB as
      designed; 12 / 13 GB TPOT means 42.1 / 40.0 vs 41.8 (within noise), TTFT equal -> cap 11 kept, retest 13-15 GB
      (3 rounds) once the pressure handler below is in.
      [x] memory-pressure handler (host level gives back half its slots on WARN, all on CRITICAL, regrows on NORMAL;
          DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, applied on the load path, MADV_FREE_REUSABLE): a safety net for the
          bigger host level. Search online first (done 01:43): Apple dispatch memory-pressure source docs, WebKit
          MemoryPressureHandlerCocoa (purges caches on CRITICAL), Chromium memory_pressure_monitor_mac (NORMAL / WARN /
          CRITICAL mapping). Test: simulated warn -> normal mid-generation, same tokens.
      [x] copier count with the big host level: decode now does ~105 host-level loads / token (~350 MB of memcpy) +
          ~35 demotions, exposed wait 14.4 ms / token, graph 27.1 ms. A/B 16: copiers 2 / 3 / 4 + GPU pool 5.5 GB.
          Search online first (done 01:45): M-series per-core copy bandwidth (macOS-memory-benchmark: ~107 GB/s copy
          on 10 threads; M4 Pro one P core ~120 GB/s read; arXiv 2502.05317 M-series bandwidth study).
          Pressure test: memory_pressure -S needs root (rc 255) -> test hook LOKINFER_MN5_PRESSURE_AT=fwd:level
          (warn 200, critical 500, normal 800; queued after A/B 16).
          DONE 02:20: same tokens, 2 events, host slots back to 3291, idle cost within noise -> default on.
          (memory_pressure without -S allocates for real: it swapped ~0.9 GB and slowed the next run 50 %; never again.)
          A/B 16 (02:20): copiers 3 / 4 TPOT 45.2-43.6 / 44.5-44.0 vs copiers 2 42.8 -> rejected (more wait: one
          mutex for both queues + bandwidth taken from the GPU); GPU pool 5.5 GB 47.4 / 46.5 (graph +6 ms / token,
          the residency edge) -> rejected.
      [x] waiter_help (A/B 17, help 0 / 1 / 2): decode graph time 27 ms / token = the L2 one-graph compute scaled to 40
          blocks (6.9 ms / 8 blocks) -> TPOT = compute 27 + exposed expert wait ~13 ms; the waiting main thread runs
          queued copier (1) or copier + reader (2) tasks itself. + wait split stats (wait per blocking job kind: SSD /
          host x demand / prefetch, and the part still queued). Search online first (done 01:58): SGLang SSD Expert
          Pack post (an on-demand read puts the full load latency on the layer's critical path), MoEpic (split each
          expert, overlap the bottom segment's load), FlashMoE (a single miss is a big penalty), fMoE.
          DONE 02:35: help1 TPOT -0.7 / -3.8 %, TTFT equal -> default 1; help2 +5 % (rejected). Wait split: SSD demand
          9.3 ms / token (10.8 reads x 0.87 ms), SSD prefetch in flight 3.2, host demand copies 2.4; queued time ~0
          -> the lever is per-load latency.
      [x] split demand reads: REJECTED by the splitrd micro-test before the A/B (02:37): one 3.34 MB read 0.73 ms idle,
          2 / 4 / 8 parallel chunks the same; under 3 background streams all ~1.98 ms (bandwidth-shared). Decode's
          demand reads (0.87 ms) are at the floor: only fewer misses help. Search online first (done 02:24): Apple
          XNU tests/ioperf.c (F_NOCACHE + F_RDAHEAD 0), Eclectic Light internal-SSD read sizes, MoEpic expert split.
      [x] multi-turn on the C++ engine (02:37): template ids = scenario, 1169 tokens reused, same tokens as cold, warm
          TTFT 1.50-1.53 s vs llama.cpp 2.24 s (0.68x).
      [x] host cap 13 / 15 GB (A/B 19, 02:51): 13 GB no gain (TPOT 42.4 vs 42.0, TTFT +3.7 %); 15 GB swapped 8.9 GB (TPOT
          107 ms) without a single pressure event (macOS swaps before WARN) -> cap 11 GB stays; lever closed.
      [x] component table with the C++ engine (L3 #1 step 6: bench.models.mn5_components --engines cpp,llamacpp) then
          the L3 RE-RECORD with the C++ engine (bench.e2e.run --model mn5 --engines lokinfer,llamacpp --rounds 2
          --repeats 1 --record, quiet machine).
          03:00 record STOPPED after our round 1 (TPOT 69-79 ms vs 42 alone): TPOT drifts across requests in one
          process. Cause: the executable's arena pool keeps the largest prefill need forever (+ the storage recycling
          pool keeps 512 MB resident): decode runs with ~0.5-1 GB more in the queue-attached residency set -> the
          cliff (graph / token 30.4 -> 39.4 after 1-2k-token prefills). Fix in test: Executable::releaseArenas() +
          rt::trimStoragePool() (new explicit calls, other models unchanged) after each MN5 prefill (runner
          release_arenas). DONE 03:45 (c6d4c89): GPU bytes flat 11.16-11.19 GB, balanced TPOT 108 -> 59 ms, after-
          prefill decode graph 39.4 -> 28.7 ms / token, TTFT equal or better. Record relaunched 03:45. Search online first (done 03:22): MLX caching allocator pool growth (ml-explore/mlx #3350),
          projects clearing the Metal cache during generation.
      [x] records 02:54 / 04:00 stopped (TPOT 68-77): the E2E worker loaded models/mn5 = the old Python-driver package;
          models/mn5 now -> the C++ export (bare worker TPOT 48.5, load 2.7 s). L3 re-record (C++) 04:18.
      [x] L3 RECORD 4 with the C++ engine (session 2026-12-22T04-18-11, mn5cpp b6a2f1b): 12 / 12 cells ours.
          TTFT ours / llama.cpp: chat-short 2.80 / 5.17 s (0.54x), answer-long 3.04 / 4.91 (0.62x), balanced 6.12 /
          13.31 (0.46x), prompt-long 7.51 / 27.08 (0.28x), prompt-xl 16.04 / 108.4 (0.15x), multiturn-warm 1.67 / 2.29
          (0.73x). TPOT: 49.0 / 119.1 (0.41x), 45.5 / 117.2 (0.39x), 60.7 / 119.7 (0.51x), 68.3 / 119.9 (0.57x),
          49.7 / 114.8 (0.43x), 50.5 / 120.3 (0.42x). Not done (user: keep crushing): our balanced / prompt-long rows
          swing between rounds (TTFT 7.1 vs 5.1 s, TPOT 56-80 vs 56-65): investigating (drift3 in-process, record order).
      [x] L3 RECORD 5 (08:58, session 2026-12-22T08-22-57, mn5cpp b32135c on eda6013: waiter_help 3 + pf_defer +
          mix_shared): 12 / 12 cells ours. TTFT ours / llama.cpp: chat-short 2.73 / 4.01 s (0.68x), answer-long 2.99 /
          4.97 (0.60x), balanced 5.01 / 13.30 (0.38x), prompt-long 6.11 / 27.05 (0.23x), prompt-xl 17.03 / 108.3
          (0.16x), multiturn-warm 1.62 / 2.28 (0.71x). TPOT: 44.4 / 118.9 (0.37x), 41.9 / 117.5 (0.36x), 31.4 / 120.0
          (0.26x), 29.0 / 121.3 (0.24x), 31.5 / 113.7 (0.28x), 41.7 / 120.3 (0.35x). Not done: keep crushing. Watch:
          prompt-xl TTFT 17.0 +- 1.2 s vs 16.0 (rec 4; graph-bound prefill, heat), the short-prompt TTFT ratios
          (0.60-0.71x: llama.cpp's chat-short TTFT moved 5.17 -> 4.01 s).
      [ ] fairness: sweep llama.cpp's moe_cache_mib (8000 / 10000 / 12000 / 14000, knobs note says "sweep pending")
          before quoting the final margin; re-record with its best setting.
          Search online first: llama.cpp docs/moe-cache.md sizing advice, hit-rate vs size reports.
      [ ] next TPOT lever: decode per-kernel profile (kernel sum vs graph wall per call) -> pick from the 04:23 research
          list (aligned MXFP4 layout, one dispatch per projection for all 10 experts + fused gate/up, concurrent
          encoders, pre-encoded command buffers gated by shared events). Search online first (done 04:23): llama.cpp
          kernel_mul_mv_id, MLX gather_qmv, arXiv 2610.31479 (Apple-silicon MoE), arXiv 2609.04244 (MonoMoE).
          05:03 cb times (full speed): 51.4 ms / token = GPU busy 28.4 + idle 23.0 (0.155 ms before each of 28 mixers =
          4.3 ms host round trip; FFN gaps = expert wait; last FFN + head 3.9 ms).
          [x] early_mix: commit mix_{i+1} behind ffn_i (async, double-buffered outputs), wait after. Built 05:06, A/B 36
              (gate sha + TPOT, on/off/off/on) running. Search online first (done 05:06): Apple forums 767853
              (waitUntilCompleted ~0.12 ms on M2 Max), moeflux deferred MoE dispatch (one serial queue).
              DONE 05:57 (mn5cpp 7797352): needed 2 runtime fixes (runAsync fell back to commit + wait: trailing
              gpu_to_cpu sync, unbound offset-view outputs). Mixer gaps 0.15 -> 0.001 ms; TPOT -0.75 % (in-process
              ABBA) / -1.7 %; same tokens; default on. The expert wait is now the exposed path.
          [ ] next: the expert wait (~11-15 ms / token of idle): demand SSD misses after the id readback. Ideas:
              start the demand reads from the PREDICTED ids before the readback (speculative begin), raise
              prediction recall, GPU-side slot table so all-hit blocks skip the host. Search online first: MoE
              expert prefetch recall (Pre-gated MoE, ProMoE, HOBBIT), llama.cpp moe cache prefetch.
              06:12 split (helped_ms): 15.9 ms = SSD demand 7.0 + prefetch in flight 1.45 + main-thread copies 7.4.
              [x] keep_host (host hit keeps its copy, no demotion): REJECTED 06:17, TPOT +23 % (+37 % SSD reads).
              [x] waiter_help 3 (don't help while the awaited job already runs): TPOT -2.2 %, default (06:29, ca1a3c2).
              [x] split one SSD read into parallel chunks: no gain (0.89 vs 0.86-0.95 ms); 3 busy readers -> 1.83 ms.
              [ ] next: demand reads first / fewer wasted prefetch reads (39 % wasted, they slow demand reads 2x).
                  Search online first: fMoE (pause prefetch on miss), SP-MoE cutoff, PreScope cost model.
                  [~] pf_defer: decode host-level prefetches at once, SSD prefetches only after the block's demand
                      reads landed (fMoE-style demand first). Defer-all loses (+1.5 %); rank 5 ACCEPTED: 8-arm ABBA
                      median -2.2 % / mean -0.7 %, same tokens, default ({t}, 2a2e31f).
                  [x] mix_shared: the shared expert + latent_down move into the mixer graph (committed before the
                      expert wait; Megatron's shared-expert overlap); same bits. TPOT -3.8 % (gate ABBA), prompt-xl
                      cold decode -6 %, prefill equal (08:21, eda6013).
                  [x] L3 RECORD 5 (08:58): see below.
                  [ ] next: hide the remaining wait behind the routed experts already present (ProMoE reordered
                      inference, made exact: per-expert down partials + fixed-order combine; numerics change once).
                  [x] stage B recheck ({t}): llama.cpp's direct-I/O counter: its prefill read 7032 experts + reused
                      938 from its load-time warm-up; ours reads the 7510 distinct needed from an empty cache: tie.
          [x] round-to-round TTFT swing (05:05): SSD stalls (sustained-read test: 6.7 GB/s, one 2.8 GB/s second), not code.
          Search online first: n/a (harness config bug, found by reproducing through the worker protocol).
- [~] 4. THEN (user 22:08): once L3 is done and TTFT / TPOT completely crush llama.cpp -> switch to the MN5 server work
      with pi: optimize serving MN5 through pi (lokinfer-server merged to main + the C++ driver).
      12-22 09:13 START (user: "you can keep going to the next tasks"): read SRV + server worktree state, research,
      merge mn5-cpp + server into main, then measure / optimize MN5 serving through pi.
      - [x] 4a merge: server was already in main (0ed166d); mn5-cpp merged 09:14 (502595e, clean merge-tree).
      - [x] 4b Mistral tool-call parser (tool_format "mistral": [TOOL_CALLS]NAME[ARGS]{...}, parallel calls, streamed
            args, cut-off / bad-name / tool_choice none) + Catch2 tests; MN5 export + manifest get "tool_format".
            Search online first: vLLM mistral_tool_parser (v11+ name + args layout), llama.cpp common/chat.cpp Mistral
            paths, the MN5 chat template's tool blocks.
      - [x] 4c MN5 behind lokinfer-server: load (1 slot: one expert cache, never weights twice), greedy ids via HTTP =
            the pipeline, tool calls round-trip through the template, pi end to end (read / edit / bash session).
            Search online first: pi models.json custom OpenAI provider, llama-server --jinja Mistral tool handling.
            09:37 found: the server maps reasoning_effort to enable_thinking only; MN5's template reads its own
            reasoning_effort (low / high / max, default high, anything else raises): pi's thinking level does nothing on
            MN5. Fix: manifest "reasoning_effort_map" (none / minimal / low -> low, medium / high -> high, xhigh -> max)
            applied by the server into the template kwargs (= vLLM's --reasoning-effort-map for low / high / max
            templates, docs.vllm.ai features/reasoning_outputs; vLLM issue 38560: Mistral Small 4's template reads the
            same variable). Gates: the tool round trip's 128 tokens may end inside
            MN5's thinking (effort high by default): run it with effort low on MN5.
            DONE 12-22 10:12: reasoning_effort_map in the export + installed manifests; openai.cpp passes the effort
            itself into the template kwargs (an explicit chat_template_kwargs value wins), text_engine.cpp maps it (an
            unmapped value -> the template default); unit test; lokinfer_server_tests 45 / 45. Real-model gates next.
            11:15 real-model gates on MN5 (LK_SERVER_REAL_MODEL=mn5): 13 passed, 1 skipped (cross-slot prefix copy: a
            recurrent-state model can't, copyPrefixFrom = 0 by design). Tool round trip at effort low ({"city": "Paris"},
            26 reasoning tokens, answer from the tool result), concurrent = alone, pi E2E (--thinking low): read call
            executed, "lighthouse", turn 2 cacheRead 1435. Tests adapted for effort-level templates (no thinking-off).
            11:17 real pi coding session (mn5-mxfp4-128k, --ctx-size 131072, pi contextWindow 131072, --thinking low):
            "tests fail, find the bug, fix with edit, re-run" on a 3-function stats.py (median missing parentheses):
            turn 1 = 3 parallel calls (bash test run, read x2), turn 2 = edit (correct fix), turn 3 = bash -> "all
            tests passed", turn 4 = summary; 24 s wall, 4 requests, 0 failed, turns 2-4 cacheRead 1462-1853. DONE.
      - [x] 4d serving perf vs llama-server (same GGUF, same moe cache budget) through the HTTP bench worker: pi-shaped
            prompts (pi system prompt + tools, multi-turn prefix reuse): TTFT cold / warm, TPOT. Search online first:
            llama-server slot prompt cache / cache_reuse, vLLM benchmark_serving multi-turn.
            11:40 bench/server/pi_task.py (new): pi runs real coding tasks (fix a bug; add a function + tests) against
            each server, rounds alternating. Preliminary (lokinfer greedy vs llama-server's default sampling 0.8):
            12 / 12 solved; median wall fix-median 28.5 vs 48.7 s, add-function 30.5 vs 77.9 s. Re-run with both on the
            model's recommended sampling: DONE 11:57 (both servers temperature 1.0 / top_p 1.0 / min_p 0.005, 3 rounds,
            12 / 12 solved, same median turns and output tokens): fix-median 26.9 vs 49.9 s, add-function 32.6 vs 66.7 s
            (llama.cpp 1.9x / 2.0x slower). 4f: no losing cell.
            12:42 rerun on lokinfer with the new per-request timing line (always on, prefill / decode rates): 24.0 / 33.1 s,
            6 / 6 solved; decode inside pi 54 ms / token = 18.5 tok/s (30 requests) vs llama-server 123 ms = 8.1 tok/s
            (31); first ~1,400-token prompt 5.6 s vs 10.2-11.7 s.
      - [x] 4e sampled decode (pi's default temperature): measure the unpipelined CPU-sampling path on MN5, fix if it
            loses. Search online first: llama.cpp GPU sampling (backend sampler), MLX sampling on device.
            DONE 11:46: Mistral's recommended sampling (temperature 1.0, top_p 1.0, min_p 0.005; LM Studio listing /
            model-card summaries) is now the MN5 chat default (e2e_options "*/chat"; benches stay greedy) and
            llama-server's flags in bench/server/concurrency.py. Measured (lokinfer-server, answer-long, 256 tokens,
            ABAB x 3): sampled 86 ms vs greedy 57 ms. Not content: sampled had FEWER expert loads (44-47 vs 49 SSD /
            token). `sample`: 45 % of decode inside sampleToken: with no top_k, partial_sort over the whole 262k vocab
            = a heapsort, ~35 ms / token. Fix (src/text/sampler.cpp): greedy = linear argmax; min_p without top_p =
            pre-filter on the logits (l >= max + ln(min_p), as llama.cpp's min_p on logits, PR 17004) then sort the
            survivors; others std::sort. Sampled now 48-61 ms = greedy 53. test_text_sampler 30 / 30 (+ a 262k-vocab
            min_p support test vs numpy).
      - [ ] 4f optimize every serving cell that loses, re-record.
      - [ ] context size for pi (user 09:31: "128k context size seems nice, 256k would be even better ... How are
            these things decided?"): pi auto-compacts at contextWindow - 16384 and keeps ~20k recent tokens (pi
            docs/compaction.md), so 32k compacts almost every turn: >= 64k. After 4c.1 + the host_auto fix: export 64k /
            128k / 256k, measure TPOT / TTFT empty + filled, host slots left, one pi session with a compaction; expected
            default 128k (user 09:32: "I'm thinking the same, but let's measure"; 09:32: report TPOT + tok/s for each size).
            User 09:53: "we're talking about long context right? not long prompts": fill the context the pi way
            (many turns of a few k tokens, prefix reuse) and measure the next answer's TTFT / TPOT; keep one big-prompt
            case only as the worst case (cache miss: the whole conversation re-read at once). Turn sizes: 1k (typical:
            message / small tool result) and 8k (a big file read) on top of held contexts 0 / 32k / 64k / 128k / 240k
            (bench/server/depth.py: untimed setup turns, then one timed turn with prefix reuse). pi truncates every
            tool result to 2000 lines / 50 KB (DEFAULT_MAX_LINES / DEFAULT_MAX_BYTES in pi's dist): <= ~12-15k tokens per
            turn; a 96k single input = a cache miss (whole conversation re-read) or a huge paste only (user 09:55: "is
            it common to have a 96k input?" -> no). User 09:56: "please research instead first" (how people bench
            speed at larger context sizes): no context bench before the research pass (agent running 09:56).
            RESULT 11:03 (bench/server/depth.py, mn5-mxfp4-256k export, after the residency fix 53aa55b; one 2k-token
            turn + 128 tokens out at each depth; llama-server same GGUF, moe-cache 10 GB, capped at 32k: its fill runs
            ~110 tok/s):
              depth | lokinfer TTFT / TPOT        | llama.cpp TTFT / TPOT
              0     | 6.5 s / 28.6 ms (35 tok/s)  | 12.9 s / 120.6 ms (8.3 tok/s)
              4k    | 6.5 s / 55.4 ms (18 tok/s)  | 15.4 s / 120.7 ms (8.3)
              8k    | 6.5 s / 28.5 ms (35 tok/s)  | 13.5 s / 118.7 ms (8.4)
              17k   | 6.3 s / 60.1 ms (17 tok/s)  | 20.0 s / 116.7 ms (8.6)
              33k   | 6.6 s / 31.2 ms (32 tok/s)  | 15.7 s / 114.4 ms (8.7)
              65k   | 6.1 s / 32.0 ms (31 tok/s)  | -
              131k  | 6.3 s / 33.1 ms (30 tok/s)  | -
              229k  | 6.1 s / 36.9 ms (27 tok/s)  | -
            cold re-read (cache miss, 1 token out): 35k = 74 s, 133k = 318 s. The 55-60 ms rows = the L3.9 bimodal
            decode (turn-to-turn, not depth). Depth costs ~nothing up to 229k; the real cost of a big window is a cache
            miss (server restart / switching pi sessions on the single slot): ~5 min at 128k, ~9 min at 229k.
            09:59 research done, METHOD DECIDED (user: "decide the best way to bench and get meaningful numbers"):
            llama-bench depth convention (-d: context filled untimed, then the timed run; labels pp2048 @ dD / tg128 @
            dD; maintainers' sweep 0 / 4k / 8k / 16k / 32k, llama.cpp discussion 16578, PR 13096) through both servers'
            OpenAI endpoints like llama-benchy --enable-prefix-caching (load the context, time only the follow-up):
            depths 0 / 4k / 8k / 16k / 32k / 64k / 128k (+ ~240k for the 256k decision); per depth decode tok/s, TTFT of a
            2048-token append, cold full re-read at 32k / 64k / 128k (cache-miss case); REAL text (MoE routing and so
            expert loading depend on content: random ids would fake the cache behavior); lokinfer-server vs
            llama-server (same GGUF, MoE cache 10 GB); peak memory; warm-up + repetitions. Agent sessions for the
            shapes: LMCache agentic traces (context 14-37k, output ~100-220), TraceLab, SGLang agentic-trace. Search online first: pi compaction settings, llama.cpp / LM Studio defaults for agent contexts.
      - [ ] 4c.1 capacity cost: the 32k export = TPOT 43.2 / 43.8 vs 40.2 / 40.0 ms (8448), same tokens, same cache
            (3291 host slots, same SSD loads); wait_ms +2-3 s / 1024 tokens. Indexer score / select kernels are bounded by
            pos (checked). Find the kernel / copy that scales with the capacity (prof-lokinfer counters on decode).
            09:36 per-buffer GPU times (mn5_cb ABBA, warm cache): GPU busy 28.35 / 25.80 (8448) vs 25.96 / 25.96 ms/token
            (32k), TPOT 49.07 / 45.82 vs 46.86 / 47.22: the GPU work does not scale with the capacity; the cold A/B's
            gap sat in the expert wait with identical loads (machine state, not the allocation). Settled by the
            context-size bench (empty TPOT 8448 -> 256k, ABBA) running 09:37.
            Search online first: llama.cpp KV view sizing (n_kv padded to used cells), Metal buffer residency / heap size.
      - [x] long-prompt prefill memory: DONE 12-22 (919e5d0, prefill_window 16384: 48k prompt 0 swapouts, 95.4 vs 104.0 s, bit-exact). (09:50, context-size bench): layer-major prefill holds the whole prompt's
            residual stream (f32[3, T, 3072] = 36.9 KB / token, in + out, + mix_shared aux 7.7 KB / token): a 96k prompt
            = ~7-8 GB -> heavy swap during the 128k filled run (swap 1.4 -> 2.55 GB, 100-400k swapouts / 10 s); the 256k
            filled arm (192k prompt, ~15 GB) was stopped before it started. Fix: a bounded layer-major window (super-
            chunks of 16-32k tokens through all blocks; each extra window re-reads ~48 GB of experts, ~7 s), window
            picked from the available memory at run time. Search online first: FlexGen zig-zag block schedule
            (activation memory vs weight reloads), llama.cpp ubatch / n_batch memory, MoE-Lightning CGOPipe.
      - [x] empty-context capacity cost: ROOT CAUSE 12-22 10:40 = macOS 27 GPU residency, not the KV reads. Every
            allocation sat in the ONE queue-attached residency set; past ~13 GB wired, macOS re-wires the whole set
            before each command buffer (sample: 69 % of decode time in IOGPUCommandQueueSubmitCommandBuffers, ~6 ms
            before each of the 57 buffers / token at 256k; GPU idle). Same as MoltenVK issue 2890 (13.7 GiB), slipstream
            PR 1 (split capped sets), oMLX issue 5996. Not memory: a forced 4 GB host level (1 GB free) was as slow.
            Fix: gpu.detach_min_mb 64 (allocations >= 64 MB in a second set attached per command buffer; manifest
            runtime_settings). mn5_cb TPOT: 128k 88 -> 55, 256k 362 -> 58-61 ms; ABAB x 3 (user ~10:38: "only worth
            if it doesn't hurt perf for 128k or less"): 8k 52.3 -> 52.2, 32k 53.1 -> 52.7 ms = equal. ACCEPTED 10:45. Also: host_auto counts only reclaimable memory (free +
            speculative + purgeable + file-backed inactive) and work_gb 2.0 (arenas measured +1.0-2.7 GB).
            Search online first (done): MoltenVK 2890, slipstream PR 1, oMLX 5996, Apple "residency sets" doc.
      - [ ] (old notes) empty-context capacity cost (context-size bench, 256-token answer-long, cold): TPOT 52.0 (8448) / 56.9 (64k)
            / 60.2 ms (128k): grows with the KV allocation although decode reads only the filled rows (GPU busy equal in
            mn5_cb). Suspect the KV in the queue's residency set (wired, 0.6 / 1.3 GB) like the release_arenas finding
            (0.5-1 GB more resident -> graph / token 30 -> 39 ms). Fix candidates: KV allocated in growing chunks, or
            outside the residency set. Also the indexer score scratch f32[chunk, capacity] (0.5 GB / DSA segment at 128k).
      - [x] host_auto ignores the KV / state bytes: DONE 12-22 (919e5d0, state bytes subtracted). (sized at load, KV allocated per session after): harmless <= 32k
            (0.3 GB), at 256k+ the KV eats the 4 GB headroom -> swap. Subtract the session's state bytes x slots.
            (user 09:27: "long text => shrink expert cache, sounds great"; 09:29: "I have 32GB free in theory. But in practice no, other things are running": keep the 4 GB headroom for the user's apps). Search online first: llama.cpp --fit / moe
            cache fit with n_ctx.
      - [-] DROPPED (user 09:24: "dont worry about that let's move on"). L3 record 5 early llama.cpp divergence (user 09:22 asked "is it bad?"): llama.cpp leaves our greedy ids at
            token 1 (prompt-xl), 3 (balanced, prompt-long); 88-286 on the others. Ours = goldens. Check each split is a
            near-tie (llama.cpp's token = our #2, margin < NEAR_TIE) as in MN5.18; else find the engine at fault.
            Search online first: llama.cpp MXFP4 / Metal non-determinism issues on long prompts, docs/correctness-testing.md.

- [x] MN5.0 plan + todo + dashboard + research (18:30: plan doc docs/impl-notes/mn5-port-plan.md; GGUF header parsed:
      40 blocks, experts MXFP4 bit-exact, trunk Q8_0 re-quantized from BF16, experts 47.9 GB / rest 5.45 GB; forward pass
      traced in the official code + llama.cpp + mlx-lm; GGUF downloaded 53.38 GB)
      Search online first: llama.cpp PR #35028 (NemoChonk support) + #35215, mlx-lm PR #2203, the model card, GGUF tensor
      types of the MXFP4 file, MoE SSD-streaming engines (llama.cpp moe cache, flash-moe, BigMoeOnEdge, paged-moe).
- [x] MN5.1 study the model (step 1): per-op notes in the plan doc; tensor list; state sizes; decode cost model
      (18:45: forward pass checked line by line in llama.cpp nemochonk.cpp + the gated-delta-net CPU op: decay on the
      first Householder step, q read on the last, scale 1/sqrt(128); relu clamp 16 tanh(x/16) on shared/dense/experts)
      Search online first: official vLLM fork mistral_large5 code (gdp.py, wide_residual.py, moe.py, indexer.py), llama.cpp
      src/models/nemochonk.cpp, FLA gated delta product paper + kernels (DeltaProduct, arXiv 2502.10297).
- [x] MN5.2 PyTorch reference of the exact GGUF model, run piece by piece (models/mn5/reference_gguf.py: mmap the GGUF,
      dequant Q8_0 / MXFP4 / BF16 per block, CPU f32, one block resident at a time) (step 2)
      (18:55: 37 s for a 6-token prompt over all 40 blocks; top-10 = llama.cpp's, same order, log-prob diff <= 0.06;
      MXFP4 / BF16 dequant added to models/llama3/gguf.py, bit-identical to gguf-py)
      Search online first: gguf-py reader + dequant (gguf/quants.py MXFP4, Q8_0), llama.cpp nemochonk graph per op,
      mlx-lm nemochonk layers.py, FLA naive recurrent gated delta rule reference.
- [x] MN5.3 ops list + online research per op (GDP conv + recurrence, DSA indexer + top-k, MQA attention, wide-residual
      read/write, sigmoid router + bias top-10, latent MoE (MXFP4 up/down, clamped relu2), Q8_0 GEMV/GEMM, LM head) (step 3)
      (19:40: ops table in the plan doc, research docs/impl-notes/mn5-ops-research.md: routed MoE input is the PRE-mixer
      residual -> expert reads overlap the mixer; hc mixes diagonal; GDP fused decode, no v padding)
      Search online first: per op: llama.cpp Metal kernels (gated_delta_net, ssm_conv, lightning_indexer, mul_mv_id mxfp4),
      MLX gather_qmm mxfp4 + metal gated delta, FLA chunked kernels, DeepSeek DSA / FlashMLA indexer.
- [x] MN5.4 shapes (step 4): prefill 16 / 128 / 512 / 2048 / 8192, decode C = 128 / 1024 / 4096 / 16384 (DSA top-k edge
      at 2048); expert-cache sizes 8 / 12 / 16 GB
      (final set: prefill 16 / 128 / 512 / 2048 / 4096, decode C = 128 / 1024 / 4096 / 16384; 4096 / 16384 run the indexer)
      Search online first: Mistral chat usage lengths, llama-bench default shapes, DSA top-k edge cases.
- [x] MN5.5 golden data, generated once piece by piece (step 5): GGUF-exact goldens (gate) + official-checkpoint check
      (ranged block downloads; report only); routing traces saved for cache studies
      (19:55: models/mn5/goldens.py: llama.cpp greedy (MoE cache, --no-repack: without it llama.cpp repacks the experts
      into 45 GB of anonymous memory and swaps) + one f64 piece-by-piece pass, 10 min: short 25+64 / medium 1852+48 /
      long 2723+32 tokens; f64 argmax vs llama.cpp tokens 0 / 64, 1 / 48 (router gap 1.7e-4 there), 0 / 32; ~40 % of
      rows have a router near-tie < 1e-4 in some layer -> the model test needs the router-gap rule. Official-checkpoint
      comparison: later, informative only)
      Search online first: HF ranged safetensors reads (huggingface_hub get_hf_file_metadata / HTTP Range), lokinfer
      docs/correctness-testing.md, golden prompts used for Gemma 4 / Qwen3.8.
- [x] MN5.6 reference frameworks (step 6): llama.cpp build with NemoChonk support (Metal, MoE cache flags), its greedy
      output on the golden prompts (second correctness check); test-backend-ops perf for L1; truncated GGUF for L2;
      MLX ops for L1 (mlx-lm PR model for L2 if it runs)
      (llama.cpp 3b72f5d built, greedy goldens done in MN5.5; 19:10 bench/models/mn5_truncate_gguf.py: 8-block GGUF
      9.34 GB, 196 tensors byte-equal to the source; loads in llama.cpp; L1 ops exported (199) + timed by
      bench/models/mn5_l1_llamacpp.py; MLX op refs: bench/models/mn5_l1_mlx.py + ab_gpu_time MODEL=mn5, 12-21)
      12-21 04:40: mlx-lm PR #2203 (NemoChonk text model) still open, last update 12-18, loads HF safetensors only:
      a truncated MLX L2 reference would need ~32 GB of bf16 shards + an mxfp4-experts conversion on this 32 GB Mac.
      Not part of the approved L2 reference (llama.cpp); re-check at MN5.14 start if it merged. Closed.
      Search online first: llama.cpp docs/moe-cache.md + flags, test-backend-ops perf mode, gguf-py truncation
      (gguf_new_metadata / writer), MLX mxfp4 quantized ops.
- [x] MN5.7 expert streaming design + SSD measurements (pread throughput by queue depth / size, F_NOCACHE, cache hit
      rate vs size from routing traces)
      (19:25: SSD 6.6 GB/s with 2-4 readers, 4.7 single; LRU decode hit 0.81 at 12 GB, ~54 misses / token; design in
      mn5-port-plan.md "MN5.7")
      Search online first: docs/impl-notes/moe-expert-offloading-survey.md, flash-moe, llama.cpp moe-cache, Apple
      F_NOCACHE / F_RDADVISE, "LLM in a flash" (arXiv 2312.11514), MoE-Infinity / ProMoE prefetch.
- [x] MN5.8 basic implementation + op tests (step 7): every op in lokinfer kernels, block-level tests vs the reference
      (19:00: kernels/gpu/mn5_basic.metal + mn5_gpu.cpp, 15 ops, tests/kernels/test_mn5_gpu.py 24 / 24 pass; fold
      models/mn5/fold.py (trunk + experts.bin page-aligned slots); models/mn5/model.py basic graph + expert cache)
      Search online first: per op as in MN5.3; lokinfer lk_mx.h MXFP4 paths; Qwen3.8 / Gemma 4 MoE kernels in-tree.
- [x] MN5.9 E2E forward-pass correctness test vs the goldens (step 8) (tests/models/test_mn5.py)
      (first run: short pass; medium / long row RMS 0.45 / 0.22 > provisional 0.12. Diagnosis: large-RMS rows = rows
      with router near-tie flips (98.7 % of expert picks equal f64; clean rows 0.01-0.07). Gates recalibrated: route
      agreement >= 97 %, clean-row RMS <= 0.12, any row <= 0.6, median <= 0.08; rerun: 3 / 3 pass, 6 min)
      Search online first: docs/correctness-testing.md thresholds for 4-bit MoE, llama.cpp perplexity / KL tools.
- [x] MN5.10 expert cache + streaming implementation (lossless; resident trunk; slot cache; parallel preads; overlap)
      (19:50: one compile_multi model + pool from a 12 GB GPU budget (submit cliff): decode 1064 -> 190 ms / token.
      19:58: router fused into the previous block's graph + 4-thread preads + 11 GB budget: medium decode ~100 ms.
      20:01: reads overlapped with the mixer (split MoE blocks): ~79 ms. Prefill 1024-token chunk 14.6 s: 9.7 s in the
      basic per-token expert kernels -> MN5.11-12 grouped MXFP4 expert GEMM)
      Search online first: survey section 3 (engines), dispatch_io vs pread pools on macOS, Metal shared-storage buffers
      over host memory (newBufferWithBytesNoCopy).
- [x] MN5.11-12 fused kernels plan + implementation (steps 9-10)
      (20:22: optimized router (f32 input, GEMV / MMA logits, simdgroup top-k) 18.9 -> 2.9 ms per token; one command
      buffer per call + graphs cut at host syncs: medium decode ~108 ms per token. 20:26: decode expert kernels
      (25 -> 9 ms per token). 20:41: grouped MXFP4 expert GEMM for prefill: 1024-token chunk 14.6 -> 6.7 s (experts
      9.7 -> 0.72 s; now SSD-bound). 20:45: expert prefetch one block ahead: decode 102.8 -> 93.2 ms per token, prompt
      12.4 -> 10.8 s. 20:51: host-RAM second expert level (6 GB): decode 94 -> 79 ms per token. Next: Q8 GEMV fusions,
      lm_head, decode expert kernel bandwidth, host overhead (57 calls per token); 20:52: lm_head alone 2.14 ms
      = 400 GB/s (llama.cpp test-backend-ops 2.22 ms): profile mode inflates small kernels; the remaining kernel work is
      measured in MN5.13)
      Search online first: llama.cpp fusion of mul_mv_id + add, MLX fused gated delta, FLA fused recurrent, DSA kernels.
- [x] MN5.13 L1: every kernel at every shape vs MLX / llama.cpp test-backend-ops (step 11)
      (20:53: method = the approved reference: llama.cpp test-backend-ops perf on the ops exported from its MN5 graphs
      (ub 512 / 1024 + decode); bench/models/mn5_l1.py times each lokinfer kernel the same way (op repeated in one
      graph, GPU time per op) against the llama.cpp ops doing the same work (their unfused elementwise / concat / state
      copies included); 30 cells x T 1 / 512 / 1024. MLX op refs (quantized_matmul 8-bit, mxfp4 gather_qmm) next.
      21:03: first record docs/impl-notes/mn5-mac-l1-scorecard.md: 70 / 82 won vs llama.cpp; losers dsa_attn x3 (decode
      24x: 1.5 ms per call), indexer x3, emb 512 / 1024, router 512 / 1024, experts 512, latent_down 512 (tie).
      Repeats serialized with the new gpu.barrier_all setting (independent repeats overlapped).
      21:15: dsa_attn flipped x3: 0.80 / 0.69 / 0.65 (decode: one threadgroup per 32-key block x row + parallel
      combine; prefill: one threadgroup per row on MMA, 32-key blocks of the selection gathered once for the 16 heads,
      512 threads; 6 block / simdgroup configs raced). 21:24: indexer flipped x3: 0.84 / 0.56 / 0.55 (scores on
      MMA with qi as [T * 4, 128] rows; decode: simdgroup per key; select: first pass binned by value, then radix on
      the threshold bin). 21:32: emb flipped (q8 gather 16 values per thread: 0.62 / 0.71 / 0.83), router flipped
      (f32 logits GEMM 32 x 32 tiles on 8 simdgroups instead of 4: 0.76 / 0.94 / 0.96; raced in one process, separate
      processes drifted +-20 %). 22:06: experts 1024 flipped (23.2 vs 27.8 ms = 0.83; 32-row expert slabs on 8
      simdgroups, MMA skipped on padding slabs; 16-row slabs below 768 rows), experts 512 now 1.045 (16.1 -> 14.7 ms;
      ref split: up 5.89 + down 5.86 + act 2.1 ms); latent_down 512 flipped (0.97, q8 64 x 32 tile from n >= 512 via
      f16.q8_tile_small = 64x32@512, MN5 default; every q8 cell still wins). Lost: double buffering, half-math
      dequant, blocked and 8-expert-group kernels, llama.cpp / MLX per-simdgroup shapes.
      22:20: MLX experts reference added (bench/external/ab_gpu_time.py MODEL=mn5 CASE experts: gather_qmm mxfp4 over
      the same bytes): ours / MLX 0.72 (T 1) / 0.90 (8) / 0.91 (16, was 1.40) / 0.91 (32, was 1.14) / 0.57 (128) /
      0.72 (512) / 0.69 (1024); decode kernels now up to T 32 (were T 8). Register prefetch on the 32-row tile: 1024
      23.26 -> 22.74 ms. Lost at 512: post-MMA block scaling, gated half math, role split, 16-byte stores, BK 32 + PF,
      BK 128. 22:23 record: 81 / 82 won. Open: experts 512 vs llama.cpp (1.045), MLX q8 GEMM refs)
      GATE (user 22:40, "0.985 is not enough"; "do not move to level 2 before a substantial advantage on level 1"):
      every cell <= 0.90 before MN5.14. 23:05 record: 73 / 82 <= 0.90 (gated_norm vectorized 0.17; Q8_0 split K in the
      MN5 options). 23:06: router split K (slices summed by the top-k, 4 at 512 / 2 at 1024) + half threadgroup tiles
      with f32 accumulate (llama.cpp's own f32 x f32 tile precision, mul_mm.metal) + fast-exp top-k: router 0.73 /
      0.84 / 0.89 (75 / 82). 23:18: gdp_rec batched form (prepass of the per token x head scalars: norms, Gram terms
      kn_i . kn_j / kn_r . qn, beta, decay; then 4 independent reductions per row and token instead of 8 with a 3-deep
      chain): 0.905 / 0.901 -> 0.307 / 0.299 (77 / 82). Lost on the Q8_0 split-K GEMM (latent_down, gdp_gate): last-slice
      fixup without the reduce (+1..9 %), Q8_0 half dequant (+1 %), 128-row tiles, BK 64, slice counts, 32x32 tiles.
      23:34: Q8_0 split-K register prefetch (f16.q80_sk_pf, bit-identical, -1.3..-2.6 % on every Q8_0 cell) + 6 K
      slices: latent_down 0.898 / 0.895, gdp_gate 512 0.889. Full L1 record 23:24: 81 / 82 won, 80 / 82 <= 0.90.
      23:47: experts was a workload mismatch: the reference's ids route every token to experts 0-9 (test-backend-ops
      init of exported MUL_MAT_ID ids); with the same ids ours 0.553 / 0.704 / 0.612; on uniform routing (llama.cpp
      harness patched, side build) llama.cpp up + down 25.9 / 34.5 ms vs ours 14.6 / 22.3. 82 / 82 won, 81 / 82 <= 0.90.
      Left: lm_head 1 0.955 = DRAM ceiling (855 MB at ~400 GB/s; 0.90 needs ~427 GB/s): asked the user for the call.
      lm_head 1 is at the DRAM ceiling (~400 GB/s); the reference is too.
      12-21 00:10: MLX q8 references added (bench/external/ab_gpu_time.py MODEL=mn5 CASE q80:nkN_K: quantized_matmul
      8-bit group 32 over the same shapes, CHAIN 16). Ours / MLX at T 1 / 512 / 1024: decode GEMVs lost up to 1.70
      (latent_up), fixed by f16.q80_gemv 8x1s + f16.q8_gemv_small 4x4:8192 (all T 1 cells now 0.47-0.90 vs MLX,
      0.34-0.75 vs llama.cpp). Prefill vs MLX still > 0.90: gdp_gate 1.015 / 0.98, latent_down 1.05 / 1.02, latent_up
      1.015 / 1.00, idx_qb 0.90 / 1.055, beta / alpha / idx_k 1.07-1.2 (noisy), gdp_qkv 0.94 / 0.86, gdp_out 0.96,
      dsa_q 0.95, dsa_kv 0.96 / 0.94, dense_up 0.94 / 0.86. Gate (<= 0.90 vs the fastest reference) NOT met: next =
      the Q8_0 prefill GEMM vs MLX's qmm_t.
      01:09: split-K k-major weight staging (f16.q80_sk_pf 2, MN5 default): every split-K cell equal or better vs MLX
      (latent_down 1.036 / 0.999, gdp_gate 0.997 / 0.948, latent_up 1.000 / 0.980, idx_qb 0.919 / 1.033). Diagnosis
      (ablation, disassembly): MMA phase ~8.6 TFLOPS of 13.6; weight loads 7 %, barriers 3.5 %, reduce ~6 %. Next:
      async-copied raw weights (Apple8 simdgroup_async_copy), 48x48 / 3x3-fragment tiles, reduce-free split K.
      01:30: beta | alpha packed into one N = 96 projection (ssm_ba, vLLM's in_proj_ba; gdp_rec reads the packed rows
      when b and a are the same tensor, bit-identical): cell gdp_beta|alpha vs MLX 0.82 / 0.66 / 0.66, vs llama.cpp
      0.40 / 0.28 / 0.33 (replaces the beta and alpha cells). Model test passed (route agreement unchanged).
      01:23: the prefetch + k-major loop for aligned unsplit 64 x 64 tiles (lk_q80_gemm_pt_64x64, f16.q80_pt 1, MN5
      default): -3.1..-3.2 % (gdp_qkv 512, dense_up 512, dsa_q 1024); unchanged where the 128-row tile runs.
      01:37: DSA [k | v | indexer k] packed into one N = 640 projection + fused cache write mn5_kvi_write (k, v and the
      LayerNorm'd indexer k into their caches; test vs the 3 separate ops: k / v bit-identical, indexer k <= 2^-10):
      cell dsa_k|v|idx_k vs llama.cpp 0.32 / 0.56 / 0.73, vs MLX (its 3 projections) 0.81-0.52 / 0.91-0.49 (MLX side
      unstable between runs); kv_write (fused) vs llama.cpp 0.16 / 0.09 / 0.09. Replaces dsa_kv, idx_k. Model test
      passed. Split-K slice cap sweep (3 / 4 / 6 / 8): 6 stays best except the packed kvi cell (3 at 512, 4 at 1024).
      01:52 full record vs llama.cpp: 76 / 76 won, 74 <= 0.90 (lm_head 1 0.951 = DRAM ceiling; emb 1024 0.901 = noise:
      0.83 with its neighbours; emb 32 values per thread lost 1.21). 02:02: MLX record tool bench/models/mn5_l1_mlx.py
      (perf/l1/mn5-mac-l1-mlx.jsonl) running. Next lever (arXiv 2612.03052): dequant hoisted out of the MMA loop
      (Q8_0 -> f16 scratch once per call + dense GEMM; 1.04-1.12x over MLX qmm in the paper) -> probing our dense f16
      GEMM vs our Q8_0 GEMM at the MN5 shapes.
      02:05: hoisted dequant lost (1.03-1.17x: our dense f16 GEMM is only 0-9 % faster than our Q8_0 loop); the GPU
      has 30 cores (~10.7 TFLOPS): big Q8_0 cells at 86-88 % of peak, MLX ~78 %. 02:12: stream-K lost (3-4 % slower
      than split-K at its best G = 240 = 8 resident tiles per core). 02:32: per-shape K slices f16.q80_sk_s (uneven
      slices; measured, randomized rounds): -1..-10 % on 6 shapes (dsa_k|v|idx_k 512 0.50 vs llama.cpp, latent_up
      0.74 / 0.67). vs MLX still > 0.90: latent_down 1.03 / 1.00, idx_qb 0.91 / 1.02, gdp_gate 1.00 / 0.96, latent_up
      0.97 / 0.95, dsa_q 0.93 / 0.92, dense_up 512, gdp_qkv 512, gdp_out 1024 ~0.91. For the user: the model test's
      long case flips one argmax (gap 0.56 > NEAR_TIE 0.3) under a harmless reorder (kvi 1024 S4 left out for it).
      02:48: research (MFA / MLX / llama.cpp / ThunderMittens): reachable MMA peak ~94 % of paper -> big cells at 92-94 %
      of reachable. Short-K decode GEMV shape f16.q8_gemv_short 2x4:768: latent_up 1 -12 % (0.46 vs llama.cpp, 0.78 vs
      MLX). 128x64 pt tile lost (-14..18 %). Next: retile split-K cells before splitting (48x48 / 64x32 per MFA's rule).
      02:58: retiling: 64x32 / 128x32 lose on split cells except gdp_out 1024 / latent_up 1024 (-2 %, f16.q8_t64x32);
      pt 64x32 port lost. MLX's prefill side drifts ~4 % per hour (gdp_out 1024 MLX 1224 -> 1175 us).
      03:09: one packed GDP input projection [qkv | beta | alpha | zero 32 | gate] (N 18560, vLLM in_proj_qkvz idea;
      zero rows keep N % 64 == 0, unpadded was 5 % slower): new cell gdp_qkv|ba|gate 0.73 / 0.73 / 0.72 vs llama.cpp,
      0.87 / 0.89 / 0.85 vs MLX (same packed matrix); gdp_gate loser gone. Model test green. Next: pack the DSA
      [q | k | v | idx_k] projections from the same input.
      03:16: emb 1024 re-measured 0.83 -> vs llama.cpp 69 / 70 <= 0.90 (lm_head 1 = DRAM ceiling). Q8 small-N knobs
      re-raced, current table wins; research agent on new Q8 GEMM structures (Q8 losers vs MLX at parity, 0.91-1.03).
      03:28: counters (latent_down 512): ALU-limited 83 % in-kernel, threadgroup limiters ~5 % -> no staging-layout
      lever; BK 64 / bigger tiles cost residency (128x64 lost). Small-N Q8 cells vs MLX wait on the user's gate call.
      03:37: up projection + relu2c in one op (gemm_relu2c_q80_opt, one-exp tanh; split-K reduce / pt epilogue):
      -1.2..-1.7 % at 512 / 1024, model test green; cells shexp_up+relu2c / dense_up+relu2c 0.67-0.73 vs llama.cpp,
      vs MLX unchanged (0.85-0.93).
      03:42: one packed DSA projection [q | k | v | idx_k] (N 4736): -12 % / -1.6 % / -2.7 % (T 1 / 512 / 1024), model
      test green; cell 0.36-0.74 vs llama.cpp, 0.86-0.92 vs MLX (same packed matrix).
      03:47: decode GEMV + relu2c in one dispatch (has_res bit 31): T 1 -10.6 % (N 4096) / -2.6 % (N 12288).
      03:56: L1 tool time-based (warm-up >= 1 s, >= 2 s measured; decode cells were bimodal); full re-record hit
      thermal pressure 1 (GPU ~1000 MHz, 1.3-1.4x slow): rows tagged, re-record vs llama.cpp when nominal.
      04:13: dead split-K entry (N 640) dropped; the long-case tolerance question is moot (its shape is packed away).
      04:45: half dequant in the k-major Q8_0 tiles neutral (dropped); K slices re-probed on gdp_out / idx_qb /
      latent_up 512: current table wins. Loser cells vs MLX run at 70-84 % of the ALU peak (MLX 64-78 %).
      05:35: the T 1 losers vs llama.cpp (idx_qb 1.57, latent_down 1.15) were the L1 tool idling the GPU (64-repeat
      cap: 979 MHz vs llama.cpp's 1327, prof-lokinfer power); cap 1024 -> T 1 row re-recorded: 20 / 20 won, idx_qb
      0.58, latent_down 0.57 (GEMV-shape variants lost there, dropped). gdp_qkv|ba|gate 1 / lm_head 1 keep their
      nominal rows (the re-check ran at ~910 MHz from heat).
      05:45: research: simdgroup MMA ceiling ~80 % of paper peak (metal-benchmarks); MLX is at 77-78 % on latent_down
      512 / 1024 and idx_qb 1024, so <= 0.90 vs MLX there is out of reach on this GPU. 05:50: idx_qb 512 in 9 K slices
      -> 0.900 vs MLX (was 0.913).
      06:56: back on the gate after MN5.16-18. Re-checked levers for gdp_out / latent_up (closest: need 80-84 % of
      peak, ours 77-78 %): norm fusion into the A-load (48 N tiles re-read o: ~150 MB) and double-buffered tiles
      (lost 11 % on the f16 GEMM, 12-07) are out; gated_norm / gdp_rec have no MLX reference (fusion = L2 gain only).
      Online research pass on Apple simdgroup-MMA GEMM efficiency (MLX qmm / steel, llama.cpp mul_mm PRs, MFA) running.
      07:04: THE L1 NUMBER (user: each cell vs its fastest reference only; bench/models/mn5_l1_summary.py): 64 cells,
      faster 61 / 64, <= 0.90 50 / 64. Not faster: latent_down 512 / 1024, idx_qb 1024. Earlier per-framework counts
      were wrong (double count; router 1024 is 0.969). Research: the 512-row Q8_0 loss is the dispatch drain (79 % of
      peak at 512 rows vs 89 % at 4096, same loop) -> hybrid stream-K kernel (f16.q80_hy) being built.
      07:08: USER GOALS (per cell vs its fastest reference): #1 beat all (< 1): 61 / 64 (misses latent_down 512 / 1024,
      idx_qb 1024); #2 >= 5 % faster (<= 0.95): 57 / 64; #3 >= 10 % faster (<= 0.90): 50 / 64. Work #1 misses first.
      07:18: GOAL #1 64 / 64 (#2 59 / 64, #3 50 / 64). The hybrid / fused-reduce stream-K had already lost on Qwen3.8
      (docs re-read): deleted. Diagnosis (gpu_counts): latent_down / idx_qb repeats ran 32 dispatches + 31 barriers
      per 16 calls (shared split-K partials serialize siblings). f16.q8_overlap + q8_splitk_direct 768:512 (explicit
      q80_sk_s entries now win: idx_qb 512 keeps S 9): latent_down 512 1.034 -> 0.972, 1024 1.000 -> 0.947, idx_qb
      1024 1.020 -> 0.913. Next: #2 misses gdp_out T1, latent_down 512, latent_up 512, router 1024, lm_head T1.
      07:27: #1 64 / 64, #2 62 / 64, #3 52 / 64. latent_up 512 64x32 unsplit 0.970 -> 0.942; router 1024 re-recorded
      clean (old row at thermal pressure 1) 0.969 -> 0.887; T 1 MLX cells re-recorded at CHAIN 48 (CHAIN 16 left the
      GPU at low clocks: MLX gdp_out T1 26-43 us per block): gdp_out T1 0.976 -> 0.799, every T 1 cell <= 0.88.
      Research (agent): neither reference splits K at latent_down 512; every idea found already lost here or on
      Qwen3.8. Left #2: latent_down 512 (0.972 llama.cpp), lm_head T1 (0.968, ~397 GB/s = DRAM ceiling).
      08:06: #3 cells (big dependent GEMMs vs MLX): counters ours F32 83-84 % vs MLX 77-78 %, both ALU ~91 %
      (non-math = B loader). Lost: 128-row tiles, paired 32-bit weight staging (2 versions). Next: research pass on
      register-direct B (weights repacked fragment-major at load), then build if the evidence holds.
      Search online first: Marlin / Machete layouts, Metal simdgroup_matrix lane ownership, MFA direct loads.
      08:27: #1 64, #2 62, #3 51 / 64. DP + split-K hybrid rebuilt (f16.q80_hy; it had only been raced on a small
      grid): gdp_out 512 574.7 -> 555.9 us, 1024 1089.6 -> 1080.2 (both orders). gdp_out 512 re-recorded 0.913 vs MLX:
      its old 0.857 row had MLX at 668.8 us, every run today 608-609 (optimistic outlier) -> #3 52 -> 51. Register-
      direct B parked (weights repack for every Q8_0 kernel, est. 0-5 %).
      08:50: #1 64, #2 62, #3 51 / 64 (unchanged). B-path ablation: removing every weight load / dequant / store
      after the first K step saves only ~7 % (shexp_up 1024 0.925 -> 0.860) = the ceiling of any loader redesign;
      register-direct B priced ~0 net (keeps the dequant, doubles A loads): not built. Lost: shuffle-paired 32-bit
      weight stores (+3 %), tile swizzle (no effect). Research agent on MMA-utilization levers running.
      Search online first: MFA GEMM descriptor / async copy, llama.cpp mul_mm PRs, MLX steel NAX, barrier cost.
      09:24: #1 64, #2 61, #3 58 / 64. Occupancy: the Q8_0 64x64 pt / skpt / hybrid tiles on 32-bit offsets (71-73 ->
      67-69 GPRs, 6 tiles per core instead of 5): -2..-4 % on 7 cells (f16.q80_pt 2, f16.q80_sk_pf 3). Lost: mem_none
      WAR barrier (no effect). latent_down 1024 recorded 0.997 (harness noise 0.90-1.00 on an unchanged path). Left:
      latent_down 512 / 1024, latent_up 512 / 1024, idx_qb 1024 (all on the 64x32 tile), lm_head T 1. Next: the same
      register cut on the 64x32 tile (lean prefetch + k-major 64x32 kernel).
      Search online first: 64x32 / narrow-tile occupancy on Apple GPUs (metal-benchmarks occupancy tables).
      09:40: #1 64, #2 63, #3 58 / 64. Lean 64x32 tile (f16.q80_pt32, 45 GPRs): latent_down 512 0.986 -> 0.929,
      latent_up 0.942 / 0.926 -> 0.921 / 0.904. mn5_l1.py ARMS (in-process A / B). Lost: 64x32 at 1024 rows. Left #3:
      latent_down 512 / 1024, latent_up 512 / 1024, idx_qb 1024; #2: lm_head T 1.
      Search online first: per losing kernel: llama.cpp mul_mm / MLX qmm source for N 512-768 at 512-1024 rows.
      10:35: #1 64, #2 63, #3 58 / 64 (unchanged). latent_up 512 hybrid 0.921 -> 0.909. Lost: 64x48 tile, persistent
      64x32, 64x32 padding, hybrid latent_down 1024, sliced-K 64x64 (+17..21 %). llama.cpp-harness spread = GPU clock
      sag under sustained load (585 -> 639 us within one process), not placement.
      Search online first: Apple GPU clock / power limit under sustained compute; few-tile GEMM latency on M-series.
      Search online first: per losing kernel: the reference kernel source + issues; profile MLX's kernel vs ours.
      Search online first: per losing kernel: the reference kernel source + issues.
      10:58: #1 64, #2 63, #3 60 / 64. Hybrid as two barrier-free dispatches (f16.q80_hy2; 69 -> 67 GPRs): gdp_out
      512 / 1024 0.876 / 0.880, latent_up 512 0.894, latent_up 1024 on the hybrid 14:3 0.882. Left #3: latent_down
      512 / 1024, idx_qb 1024 (llama.cpp, serialized); #2: lm_head T 1.
      Search online first: device-direct A fragment loads (no threadgroup staging) on Apple GPUs; llama.cpp mul_mm at
      N 512-768.
      11:15: #1 64, #2 63, #3 60 / 64 (unchanged). Lost (both orders, both harnesses): hybrid latent_down 1024 at 67
      GPRs, f16.q80_mix (full waves + smaller-tile tail GEMM), idx_qb 1024 K split 2 / 4 and 64x32 tiles, device-
      direct A on the 64x32 tile (+21..27 %). The 3 left sit where overlapped chains want direct tiles and serialized
      calls want split K; idx_qb 1024 reads 0.877 in-process (recorded 0.917 late in a hot run).
      Search online first: 64x32-class tile efficiency on Apple GPUs (llama.cpp kernel_mul_mm 32-token tiles, MLX
      qmm BM 32); split-K partials without a shared buffer.
      12:37: LIVE_REF=1 (reference re-timed next to ours, equal ~1 s windows, nominal thermal pressure only): #1 64,
      #2 63, #3 61 / 64. Misses: lm_head T1 0.958 (at the 400 GB/s DRAM limit; a packed format = user decision, open),
      dense_down T1 0.930, latent_down 512 0.924 (all llama.cpp). Next: dense_down T1, then latent_down 512 (user order).
      Search online first: llama.cpp kernel_mul_mv_q8_0 at K 12288 (decode down projection), MLX qmv for Q8.
      12:45: #1 64, #2 64 (1 exception), #3 63 / 64 (1 exception). lm_head T1 = user-approved exception (DRAM-bound,
      above the measured read peak). dense_down T1 0.895 (f16.q8_gemv_long 8x1:8192). Left #3: latent_down 512 0.926.
      Search online first: llama.cpp kernel_mul_mm at N 768 x 512 tokens, MLX qmm BM 32 / split-K for N < K.
      12:57: #1 64 / 64, #2 64 / 64, #3 64 / 64 (lm_head T1 = user-approved DRAM-bound exception for #2 / #3).
      latent_down 512 0.926 -> 0.848 via f16.q80_sk_serial (split K only when the dispatch follows a barrier). L1 goals
      met on the recorded page; L2 (MN5.14) still waits for the user's OK. Keep optimizing L1 margins meanwhile.
      Search online first: margins on the 0.88-0.90 cells (gdp_out, latent_up, dense_down T1, latent_down 1024).
- [x] MN5.14 L2: forward pass on the truncated GGUF vs llama.cpp at every shape (step 12)
      Search online first: llama-bench on truncated models, graph-level fusion in llama.cpp nemochonk.
      12-21 13:05 IN PROGRESS (user OK "level 2"): Mn5(n_blocks=8) + preload_experts (2048 expert slots, 0 misses);
      bench/models/bench_mn5.py --engine ours|ref|check; check 47 / 48 teacher-forced argmax agree with llama.cpp's
      greedy (1 near tie, gap 0.001). Cases: prefill 512 / 1024 / 1024@1024 / 1024@3072, decode C=128 / 1024 / 4000.
      13:20 record 1 (bench/l2/qwen38_fwd.py --model mn5, ours / llama.cpp / llama.cpp / ours, WARM_S 6): 5 / 7 won;
      prefill 0.55-0.62, decode C=128 0.873, LOSERS decode C=1024 1.028 / C=4000 1.006. Cause: 9 command buffers per
      token (a host read of the router ids before each MoE block): 1.4 ms of 7.45 GPU idle. Fix (model only, runtime
      untouched): Mn5(resident=True, default with n_blocks): one [512, slot] pool per MoE block in file order, router ids
      index it on the GPU, the whole forward = ONE graph: 1 buffer, idle 0.6 ms, decode 7.45 -> 6.9 ms; same 47 / 48
      check. gpu.early_commit 2 / 16 / 32 no better (GPU waits on encoding).
      13:41 record 2 (resident): 7 / 7 won vs llama.cpp: prefill 0.543 / 0.563 / 0.536 / 0.516, decode 0.785 / 0.826 /
      0.794 (docs/impl-notes/mn5-mac-l2-scorecard.md, commit 3fb91ce). MLX: not a reference (mlx-lm support only in an
      unmerged PR; user 12-21: don't set that up). Waiting on the user's review before L3.
      15:12 user: done (L1 64 / 64 goals 1-3 with the approved lm_head T1 exception; L2 7 / 7 recorded).
      Search online first (per step): llama.cpp nemochonk graph fusions (rms_norm+mul, moe top-k fusion), llama-bench
      -ub sweeps on MoE, MoE router backend-noise ties (llama.cpp test change).
- [x] MN5.15 L3: full model out of core vs llama.cpp MoE cache (same file, same cache budget) (step 13)
      Search online first: llama.cpp moe-cache benchmarks, flash-moe numbers, prefetch / prediction papers.
      12-21 13:50 STARTED (L2 7 / 7 recorded). Steps (each: its own online search first):
      - [~] L3.1 llama.cpp E2E worker on the MN5 checkout (llama.cpp-e2e b13039 predates NemoChonk): build.sh / run.sh
            pick the checkout per model; knobs cpu_moe (experts in host memory, as -cmoe) + moe_cache_mib; knobs
            sweep (cache size, ubatch, load mode) -> llamacpp.knobs.json mac-gpu/mn5.
            Search: llama.cpp docs/moe-cache.md, common/arg.cpp -cmoe override pattern, moe-cache-tune.py.
            13:52 worker DONE: LOKINFER_LLAMACPP_CHECKOUT per model (engines.json env_by_model mn5 -> llama.cpp-mn5,
            static build in build-e2e-static), knobs cpu_moe / repack / moe_cache_mib. Gotcha: -cmoe without
            --no-repack puts the experts in CPU_REPACK (cannot be read back): MoE cache disabled, 100 s load, CPU
            experts, 166-372 ms / token. With repack false: direct I/O auto (44.6 GB experts vs 13.9 GB free), 10 GB
            cache, 81 % decode hits, 101-106 ms / token, load 1.4 s. Next: cache-size / ubatch sweep on the scenarios.
      - [x] L3.2 lokinfer E2E worker: "lokinfer-python/1" model folders run models/mn5/pipeline.py (same stamps).
            Search: models/mn5/cli.py stats stamps, the worker protocol (bench/e2e/README.md).
            13:53 DONE: PyModel in lokinfer_worker.py (manifest "lokinfer-python/1": the model's Pipeline, stamps rebased
            on CLOCK_UPTIME_RAW); smoke: prompt ids = llama.cpp's, TTFT 1.4 s / TPOT 71 ms vs llama.cpp 1.37 s / 101 ms.
      - [x] L3.3 MN5 scenarios (bench/e2e/scenarios/mn5): the 26B set within ctx 4096; gates on a quick run.
            Search: gemma-4-26b scenario set, docs/how-to-port-transformer-model-details.md E2E dashboard section.
            14:00 scenarios built (bench/e2e/scenarios/mn5: ISL 128 / 256 / 1024 / 2048 / 8192 + multiturn 1210, cached
            1169); _Ref adapter = the GGUF template + lokinfer's converted tokenizer. --quick gate run running.
            14:29 quick run done (1905 s, exit 0, gates passed). TTFT ours / llama.cpp ms: chat-short 3761 / 3924,
            answer-long 5061 / 4956 (LOSS), balanced 6199 / 13417, prompt-long 16332 / 26593, prompt-xl 51156 / 107664,
            multiturn-warm 2288 / 2243 (LOSS). TPOT 72-83 vs 110-114 ms (6 / 6 won). llama.cpp cache: decode hits
            83.4 %, 2.5 TB direct I/O read over the session. TTFT losers -> L3.7 (layer-major prefill) + L3.6.
      - [x] L3.5 one-level expert cache: llama.cpp keeps ~16.5 GB GPU-visible (10 GB MoE cache + mmap'd trunk) without
            the ~12.5 GB "submit cliff" that capped ours at 11 GB (+ a 6 GB host level = a copy per host hit). Find
            what differs (no-copy mmap buffers? heap / residency? which allocation counts), then try one ~16 GB GPU
            pool (behind an option, default off if it touches the runtime: user 12-21).
            Search: ggml-metal buffer allocation (newBufferWithBytesNoCopy, residency sets), docs/big-models.md cliff.
            13:58 first read: ggml-metal puts every buffer in an MTLResidencySet + requestResidency, but so does our
            runtime (gpu_internal.h): not the difference. Next lead: the cliff is per submit; count llama.cpp's command
            buffers per decode token vs our ~57 (gpu_record_cb_times / Metal System Trace), and its GPU allocated size.
            15:30 research: ggml-metal (Apple Silicon) allocates every buffer with vm_allocate + newBufferWithBytesNoCopy
            (shared) in a FEW big buffers (MoE cache = one 10 GB buffer); our runtime also wraps host memory NoCopy
            (GpuContext::wrapNoCopy) but per tensor / arena: many allocations in one residency set. Apple: residency
            add / commit cost grows with the number of resources; the driver attaches every queue residency set to
            each committed buffer. Hypothesis: the cliff depends on the allocation COUNT, not only the size.
            Micro-test running (equal total as 1 GB vs 8 MB pieces, 10-16 GB; tiny graph per call).
            Search (done): Apple residency-set docs, AdaptiveCpp Metal PR 2196 (per-launch residency O(allocations)),
            mlx-native residency commit storm, ggml-metal-device.m buffer allocation.
            15:32 micro-test: the cliff does NOT depend on the allocation count (1 GB vs 8 MB pieces identical):
            p90 per call 0.22 ms up to 10 GB, 1.7 ms at 12 GB, 2.8-2.9 ms at 13-16 GB (p50 jumps from 14 GB). It is
            the total. Difference found: Mn5.c() COPIES the 5.45 GB trunk from its mmap into anonymous GPU memory;
            llama.cpp wraps its file mmap (file-backed pages). New option trunk_alias (graph constants alias the
            mmap'd trunk zero-copy; default off). Test running: trunk_alias + one 9.9 GB GPU pool, no host level vs
            default vs the same pool without alias.
            15:41 RESULT (chat-short / answer-long / balanced, one process each): TTFT ms | TPOT ms | GPU alloc
              default (GPU 1480 slots + host 1795)    4732 / 4072 / 6333 | 73.3 / 72.6 / 85.3   | 11.2-11.8 GB
              one level 2962 slots + trunk_alias      3792 / 3397 / 5456 | 99.6 / 95.7 / 103.5  | 16.5-17.1 GB
              one level 2962 slots, trunk copied      3824 / 3239 / 5191 | 105 / 112 / 120      | 16.6-17.1 GB
            => file-backed pages count the same (alias: no escape); the one-level pool WINS TTFT (-14..-20 %: more
            experts stay between prompts) but LOSES decode on the cliff. llama.cpp sits past the cliff too (~16.5
            GB) but submits far fewer command buffers per token. Next: count ours per token (cb / busy / idle /
            gaps via lokinfer.prof.overhead.measure, running), then cut submits so a big pool stops costing decode.
            15:45 decode token anatomy (answer-long, 200 tokens after 100 warm, lokinfer.prof.overhead.measure):
              default:   e2e 70.4 ms = GPU busy 34.9 + idle 35.4 (gaps 33.1) | 57 command buffers, 754 dispatches
              one level: e2e 98.5 ms = GPU busy 40.0 + idle 58.5           | 57 buffers (the cliff: +5 busy, +23 idle)
            SSD bench: 6.6 GB/s flat for 2-16 threads (slot or half-slot reads); 74 slots = 37.8 ms. => decode is
            SSD-bound (~74 reads / token ~ 37 ms) and the reads do not overlap the GPU (idle 35 ms): each block's
            prefetch starts only when the previous block's router has run. 15:46 pf_depth option (predict the
            block after next too, from the same router input; Fate arXiv 2502.12224 cross-layer gate, PreScope arXiv
            2509.23638 multi-layer prefetch): A B A B pf_depth 1 / 2 running.
            15:50 pf_depth 2 REJECTED: e2e 70.3 / 72.3 (depth 1) vs 78.5 / 82.6 ms (depth 2), A B A B; busy +3-5 ms
            (52 more dispatches, SSD contention) and idle +3-8 ms (more wasted reads queued ahead of demand misses).
            Option kept (default 1). Next idea: overlap the demand misses' reads with the block's hit experts.
            15:51 host profile (150 tokens): 57 graph calls / token (start + 28 x (mix + ffn)); read wait 18.2 ms /
            token; reader threads also spend ~9 ms / token in host-level memcpy. Bound: SSD ~37 ms + GPU ~35 ms are
            nearly serialized (70 ms); full overlap would be ~40 ms. Levers left: (a) hit experts first while the
            misses load (MoEpic arXiv 2509.08342: split experts, hits run early), needs a subset expert kernel;
            (b) a GPU-side slot table so the host is off the per-block path. 15:52 E2E quick rerun of the TTFT
            losers (answer-long, multiturn-warm, + chat-short) vs llama.cpp running.
            16:21 E2E quick rerun (layered + cold prefill), ours / llama.cpp: TTFT chat-short 3316 / 3902 (0.85),
            answer-long 4584 / 5507 (0.83), multiturn-warm 2150 / 2844 (0.76): BOTH TTFT LOSERS FLIPPED; TPOT
            73.8 / 107.5, 72.9 / 111.6, 80.9 / 123.7 (0.65-0.69). Rejected experiment options removed from the code
            (results above + diary); kept cold_prefill + pf_cold + ssd / host load counters. Tests: 22 / 23 then
            test_chat_cli_multi_turn failed once in the full run (no message captured), passed 3 reruns (alone x2,
            file 20 / 20): watch it (flaky?).
      - [~] L3.6 per-component E2E breakdown, both engines, every scenario (user 12-21: every E2E component must be
            faster than llama.cpp's, except components with a negligible share of E2E): template + tokenize, prefill
            compute, expert I/O (SSD MB read, cache hit rate, host-level copies), GPU idle / host round trips, decode
            compute, sampling + detokenize, per-token host overhead. Ours: pipeline stamps, ExpertCache stats, cb busy /
            idle; llama.cpp: llama_moe_cache stats, direct I/O MB, llama_perf, Metal System Trace. A table per record;
            each slower non-negligible component = an open item.
            Search: llama.cpp llama_perf / GGML_METAL trace options, Metal System Trace per process.
            FIRST component (user 12-21: "the biggest concerning one"): the expert cache, both engines per scenario:
            hit rate at equal memory (LRU vs frequency-aware eviction, pinned hot experts, one-level 16 GB pool = L3.5),
            miss cost (MB read / token, SSD GB/s, exposed read wait; readers 4 vs llama.cpp 8 x 2 MiB slots),
            prediction overlap (pf_used / pf_reads, exposed time), host-level copy time, prefill expert traffic per
            chunk (llama.cpp: 29 % hits at ubatch > 8, 13.7 GB uploaded).
            Search: oMLX / flash-moe eviction + I/O split, ProMoE prefetch, "LLM in a flash" row-column bundling, Apple
            F_RDADVISE / F_NOCACHE throughput by queue depth.
            14:40 policy sim on a real session trace (5 requests, 2939 decode tokens, ~/.cache/lokinfer/mn5/traces;
            llama.cpp's ClassLRU read in src/llama-moe-cache.cpp: per-frequency-class LRU, CRF half-life 128 tokens,
            batches > max_batch skip the cache). Decode hit rate by slots (LRU / ClassLRU / prefill-no-promote within
            0.2 pt): 1481 64 %, 1795 68 %, 3137 81 % (= llama.cpp's measured 83 % at 10 GB), 3276 82 % (our GPU + host
            levels), 4000 86 %, 5000 91 %, 6000 94 %. => eviction policy is NOT a lever; capacity is (50 misses /
            token at 3276 -> 25 at 5000), and at equal memory both engines sit at ~82 %. Prefill-no-promote (prefill
            misses enter at the LRU end, prefill hits not refreshed) cuts later prefills' SSD reads ~20 % (41.2k ->
            32.5k at 3276) at equal decode hits: implement next (TTFT losers answer-long / multiturn-warm).
            14:45 cold_prefill implemented (ExpertCache option, default on; model-local, no runtime change): prefill
            loads + their prefetches go to the LRU end at the next begin(), prefill hits not refreshed. Tools in the
            repo: bench/models/mn5_trace.py (session trace) + mn5_cache_sim.py --trace. Commit 5403e60 = L3.2 / L3.3 /
            L3.7 (23 MN5 tests passed with layered prefill). A/B cold 0 vs 1 over a 6-request session running.
            14:51 A/B (same session, cold 0 -> 1): TTFT answer-long 4374 -> 3916 ms (-10.5 %; repeat 4403 -> 3943),
            prompt-long 7078 -> 6526 (-8 %), balanced 6159 -> 6054, chat-short repeat 3513 -> 3412; first request equal
            (empty cache); TPOT equal or lower (68-83 ms); decode hits equal (80.5-83.7 %). KEPT (default on).
            Note: begin() "misses" undercount traffic (prefetched experts count as hits): new ssd_loads / host_loads
            counters; per-request breakdown (prefill GB from SSD, host copies, exposed wait; decode per token) running.
            14:58 BREAKDOWN (ours, cold prefill; session order): TTFT / prefill SSD GB / exposed read wait | TPOT /
            decode SSD loads per token / host-level loads per token / exposed wait per token:
              chat-short   3800 ms / 24.4 GB / 3.20 s | 73.5 ms / 104 / 74 / 31 ms
              answer-long  3921 ms / 24.5 GB / 3.05 s | 68.4 ms /  74 / 75 / 20 ms
              balanced     5848 ms / 35.7 GB / 3.75 s | 83.4 ms / 113 / 76 / 35 ms
              prompt-long  6829 ms / 39.3 GB / 3.20 s | 77.5 ms / 179 / 63 / 50 ms
            => prefill = SSD-bound at ~6.1-6.6 GB/s (the drive's ceiling; 128 tokens already touch ~6-7k experts).
            => decode expert I/O is a SLOWER COMPONENT than llama.cpp's: we read 74-179 experts / token from the SSD (+75
            host copies) vs llama.cpp ~47 (83 % real hits, no prefetch); we win TPOT on compute only. Cause #1: decode
            prefetches 28-32 % mispredicted (e.g. 32148 read / 23011 used), each evicting a useful expert. Fix under
            test: pf_cold (unused prefetch -> LRU end at its block). Then: prefetch confidence cut, one-level cache.
            15:10 A/B (5-request session; TPOT avg / decode SSD loads per token): pf_cold off 74.8 ms / 74-179;
            pf_cold on 72.7 ms (-2.8 %, within noise) / same SSD (unused prefetches come back later: used 72 -> 60 %);
            prefetch OFF 80.4 ms / 53-146 (demand-only reads: 30 % less SSD, but exposed waits) and short-prompt TTFT
            better (3734 vs 3785, 3829 vs 3930: prefill prefetch adds ~1000-1200 SSD reads that a 128-256-row
            sweep never uses). pf_cold kept (default on, neutral-to-better). Next (L3.6c): prefetch only the
            predictor's most confident picks (decode) and skip prefill prefetch for short sweeps.
            15:28 L3.6c A/B (options pf_topk / pf_prefill_min_rows, defaults unchanged): decode TPOT weighted over
            2939 tokens: top-10 (current) 70.9 ms, top-8 71.3 (SSD -9 %), top-6 73.7 (SSD -19 %); no prefill prefetch
            under 512 rows: short TTFT +1 % (the prefetch does overlap). Single-session noise is up to +-10 % on one
            request (balanced 78.6 vs 96.6 ms, same config): decide on the weighted session average only.
            => prefetch tuning exhausted; the remaining decode loss is the exposed wait (20-35 ms / token) from GPU
            capacity (1481 slots + host copies 60-80 / token) -> L3.5 one-level cache next.
      - [x] L3.7 prefill = one expert sweep per prompt, not per chunk: quick run 14:02-14:12 ours TTFT chat-short 3.8 s,
            answer-long 5.1, balanced 6.2, prompt-long 16.3 s: each 1024-row chunk routes to ~all 512 experts of the 28
            MoE blocks = ~48 GB re-read per chunk (~7 s at 6.6 GB/s). Fix: whole-prompt chunks (or layer-major prefill:
            every chunk through block i before block i + 1) so each block's experts are read once, double-buffered
            behind the previous block's compute; prefill experts must not evict the decode-hot set.
            Search (done 14:10): layered prefill (arXiv 2510.08055: chunked prefill re-loads experts, +39 % traffic),
            Tideway (arXiv 2611.14848: layer-by-layer prefill over a double buffer), SSD-streaming 35B MoE
            (arXiv 2609.18063: whole-layer expert loads for prefill).
            14:31 implemented (Mn5.prefill, pipeline uses it; layered_prefill option, default on): long golden prompt
            (2723 tokens) logits BIT-EXACT vs chunked (rms diff 0, same argmax); TTFT 16.1 -> 6.7 s (chunk 1024),
            28.2 -> 6.4 s (chunk 512). Single-chunk prompts (chat-short 128, answer-long 256, multiturn 41 new) are
            unchanged: their cost is the expert reads of one sweep (~400 experts / block touched) -> L3.6 (I/O rate,
            hits, pollution). Next: pytest test_mn5 + pipeline, then the E2E rerun of the 2 TTFT losers.
      - NEXT after L3 (user 22:08): once L3 E2E is done and TTFT / TPOT completely crush llama.cpp, optimize serving
            MN5 through pi (lokinfer-server + MN5 C++ runner).
      - [~] L3.8 STARTED 21:04 (user 21:03: "should we just do that already? ... profiling / perf / estimation"; fine if
            it does not fix the submit cliff). Python-side tuning frozen after the pf_read A/B. Step 1: map the C++ text
            pipeline + research C++ / Metal MoE-offload drivers: DONE 21:10 -> docs/impl-notes/mn5-cpp-driver-plan.md
            (runtime has multi-entry executables + caller storage; missing: MN5 export, `segments` runner role, reader
            pool, ExpertCache port ~1k lines C++; prior art: llama.cpp per-layer round trips on Metal, a C++/Metal engine
            at one command buffer per token via a GPU slot resolve + shared events + MTLIOCommandQueue). Next: step 1
            (export) after the component table.
            22:07 user: the C++ driver is the VERY FIRST task of the L3 work ("rewriting the driver in C++ must be the
            very first task"); the 4 picked fixes go into the C++ cache. Worktree ~/i/lokinfer-mn5cpp (branch mn5-cpp,
            from server 25a2b6e; merged to main after the server merge) so C++ edits never rebuild the install running
            jobs use. 22:08 design written (plan doc "Design"): opt-in runner in TextModel (manifest "runner": one
            multi-entry skeleton + expert_cache geometry + state), ModelRunner interface (prefill / decode -> logits,
            reset / snapshot / restore), src/text/runners/moe_stream.cpp (ExpertCache + segment driver), gate = same
            tokens as the Python driver (sha 8310f5bc3616).
            Steps: [ ] 1 export (models/mn5/export_text.py; packed dsa_all / gdp_all into the fold so constants alias)
                   [ ] 2 ModelRunner hook in TextModel / Generation (synchronous logits path)
                   [ ] 3 C++ ExpertCache (pool storage, host level, LRU, cold prefill, pf_cold, reader + copy threads)
                   [ ] 4 segment driver: decode + layer-major prefill, prefix reuse via state snapshot
                   [ ] 5 gate: same tokens; component table + L3 scenarios with the C++ engine
                   [ ] 6 the 4 user fixes in C++ (KV reset, prefill bytes, decode bytes, host copies), no regression
                   [ ] 7 GPU-side slot table / fewer submits
            (was: PLANNED, user 14:21: the Python driver is the fast-iteration path, not the end state): MN5
            orchestration in C++ (expert cache, reader threads, segment driver: an opt-in model runner, default runtime
            unchanged) once the cache design settles (after L3.5 / L3.7 / eviction policy); removes the Python adapter
            (lokinfer-decode, a future server) and the Python share of the ~150 us GPU idle per MoE block.
            Search: llama.cpp MoE cache host path (llama-moe-cache.cpp), our C++ text pipeline Session hooks.
      - [x] L3.4 record vs llama.cpp (rounds, rotated), losers -> fixes (GPU slot lookup to drop the per-block host
            16:21 RECORD 1 running: bench.e2e.run --model mn5 --engines lokinfer,llamacpp --rounds 2 --repeats 1 --record
            (default 3 x 3 = ~1.5 h, shrunk to ~30-35 min per the time rule; balanced engine rotation).
            16:27 caveat: another session's CPU job (tts_calib, ~4 cores, 4.7 GB) runs during round 1 (not mine:
            left alone); ours chat-short TPOT 105.7 ms vs 73-78 in quiet runs. Cells hit by it get rerun if they lose.
            16:36 STOPPED (no result recorded, partial raw file deleted): the machine was not quiet (another session's
            jobs: wired memory 24.7 GB, free 23 %; llama.cpp chat-short TPOT 277 ms vs 107-113 normally). Round 1 ours
            (contaminated, for reference only): TTFT 3486 / 4267 / 5889 / 8140 / 22502 / 2333 ms, prompt-xl 51 -> 22.5 s
            with layer-major prefill. Rerun the record when the Mac is quiet (no other GPU / big-memory job).
            16:54 GPU pool 1 GB smaller (cache_gb 3.95 + host 7, same total; alloc 10.0 vs 11.4 GB), A B A B decode
            tokens: 76.6 / 72.2 (default) vs 68.0 / 72.0 ms; GPU busy once 24.7 vs 38.1 then equal: the cliff moves
            over time, no stable gain: default kept (note: a margin below ~12 GB matters, see docs/big-models.md).
            16:54 RECORD 2 launched on a quiet machine (rounds 2 x repeats 1).
            17:42 record 2 done (12 rows -> perf/e2e-results.json), NOT CLEAN on the reference side: another session's
            jobs ran during it; llama.cpp TPOT swung 107-218 ms (+-46..105 ms) vs its quiet 107-113. Ours stable:
            TTFT chat-short 3432, answer-long 4957 (+-1631), balanced 6243, prompt-long 7472, prompt-xl 15798 (was
            51156), multiturn-warm 2034 ms; TPOT 70.5-85.7 ms. llama.cpp (contaminated): TTFT 4910 / 5487 / 14157 /
            27065 / 134852 / 3368. Every cell ours, but a win over an inflated reference does not count: re-record when
            quiet before calling L3 won.
            18:47 RECORD 3 (18:09-18:47, quiet-watcher start, reference CLEAN: llama.cpp TPOT 110.5-118.8 +-0..8): KEPT on
            the page: lokinfer #1 in 5 / 6 TTFT, 6 / 6 TPOT. TTFT ours / llama.cpp: chat-short 3520 / 4295, answer-long
            5636 (+-1998) / 4899 = 1.15 LOSER, balanced 5969 / 13220, prompt-long 6844 / 27028, prompt-xl 18763 / 107682,
            multiturn-warm 2033 / 2247 (0.905: misses goal #3). TPOT 69.3-82.4 / 110.5-118.8 (0.59-0.69).
            answer-long is BIMODAL on our side in both records (6635 / 4637 here, +-1631 in record 2); round 1 overlapped
            another session's job, but the same spread twice = investigate, not excuse. Next: L3.9.
            round trips; prefetch / prediction), re-record.
            Search: ProMoE / flash-moe / oMLX overlap designs, llama.cpp in-graph cache lookup (CUDA only).
- [x] MN5.16 E2E pipeline: tokenizer (gpt2 BPE, tekken-num3 pre-tokenizer), GDP state + DSA KV cache, sampler,
      generation loop, chat template (reasoning effort, [THINK]), configurable pipeline
      12-21 06:20: started while the L1 gate waits on the user (functional work, no L2 / L3 record: the port doc's
      "first get everything working correctly"). Step 1 tokenizer DONE: tekken-num3 split + GGUF vocabulary export,
      1016 / 1016 identical to llama-tokenize; tests/python/test_text_tokenizer_mn5.py (goldens + live fuzz).
      06:35: step 2 chat template DONE: the GGUF template renders byte-identically to transformers over 400+ cases
      (tests/python/test_text_chat_template_mn5.py), and a rendered prompt tokenizes = llama.cpp (control tokens).
      06:32: step 3 generation loop DONE: models/mn5/pipeline.py (template -> segment-wise encode, user text never
      parsed as control tokens -> chunked prefill + decode on Mn5 -> greedy / sample_token -> stop on </s> or stop
      strings -> [THINK] / [/THINK] split like the reference engine's Mistral 3 parser). tests/models/test_mn5_pipeline.py:
      prompt ids = llama.cpp's on all 3 golden cases; free-running greedy = llama.cpp greedy 35 / 64 then a legal
      divergence (f64 near-tie / f64 argmax). Chat smoke: '17*23' -> reasoning + '391', eos after 39 tokens.
      06:36: step 4 configurable pipeline DONE: lokinfer's E2EConfig bound to Python (C.text.E2EConfig,
      knob_registry); new knobs prefill.chunk, moe.gpu_cache_gb / moe.host_cache_gb / moe.prefetch, template.reasoning_effort
      (also --reasoning-effort in lokinfer-decode / -chat); models/mn5/e2e_options.json (bench: greedy, ignore-EOS, the
      template's effort). The pipeline resolves every knob through it (CLI flags = the registry's). MN5.16 DONE.
      Follow-up (E2E perf, L3 time): the sampled path costs ~40 ms / token (262k-float list -> C++ sampler): 8.8 vs
      13.7 tok/s greedy; pass the logits without a copy / sample on the GPU.
      Search online first: mistral-common tokenizer + chat formatting, llama.cpp tekken pre-tokenizer, the GGUF template.
- [x] MN5.17 lokinfer-decode / lokinfer-chat support + E2E dashboard entries
      Search online first: existing lokinfer CLI code for Qwen3.8 / Gemma 4, llama-cli flags for parity.
      06:40: decode DONE: a model folder with manifest "format": "lokinfer-python/1" makes lokinfer-decode exec the
      model's Python runner with the unchanged arguments (before C++ parsing); models/mn5/cli.py mirrors the flags,
      output, stats block and lokinfer.e2e.stats/1 JSON and refuses flags that don't apply (--think, --pipeline-depth 1,
      other devices / dtypes). `python -m models.mn5.cli install` writes ~/.cache/lokinfer/models/mn5. Real run:
      TTFT 1.95 s (25-token prompt, cold experts), 14.8 tok/s decode (informal). Next: lokinfer-chat (multi-turn with
      the GDP state snapshot at each prompt end + DSA KV truncation for prefix reuse). Dashboard entries = L3: wait.
      06:49: lokinfer-chat DONE: the same dispatch (tools/python_runner.h, both CLIs); models/mn5/cli.py chat mirrors
      lokinfer-chat (commands, overflow, interrupt, per-turn stats, dimmed [thinking]); the history keeps each answer's
      reasoning (Mistral: replay the thinking; the template renders it). Prefix reuse (kv.prefix_reuse, chat default):
      continue the held state when the new ids extend it, else restore the recurrent-state snapshot + prompt-end logits
      (Mn5.snapshot / restore; DSA rows are overwritten before any causal read). Measured: turn 2 cached 42 / 50, /regen
      50 / 50 (TTFT 12 ms); reuse logits = full prefill (RMS < 0.25, same argmax). Mn5.close() frees 18 -> 2.7 GB (never
      two copies when a CLI test spawns its own model). Remaining in MN5.17: the E2E dashboard entries = L3 records:
      wait for the L1 gate (user).
- [x] MN5.18 E2E correctness: lokinfer greedy vs llama.cpp greedy vs goldens on the golden prompts
      Search online first: docs/correctness-testing.md E2E section.
      06:53: DONE. Pipeline O1 on short / medium / long: 35 / 64, 29 / 48, 32 / 32, each first difference legal. Gates
      shown to fail: stale-token loop (O1, step 2); decode pos + 64 (teacher-forced RMS 0.125 / 1.62 > 0.08 / 0.6).
      pos + 1 is inside f16 noise on this hybrid model (recorded in docs/correctness-testing.md).
- [x] MN5.19 results.html entries + homepage shapes (L2 / L3 records vs the fastest reference) (12-22 11:58 checked: results.json L2 7 cases, homepage summary 7 / 7; e2e-results.json record 5: 6 scenarios x 2 engines)
      Search online first: docs/how-to-port-transformer-model-details.md results section.
- [x] MN5.20 (12-22 09:10: L1 64/64, L2 7/7, L3 12/12 recorded, user approved) beat every reference on every case (L1 -> L2 -> L3), then keep optimizing against ourselves (steps 14-15)
      Search online first: per step, per losing case.
      - [x] L3.9 (closed by RECORD 5, 12-22: answer-long TTFT 0.60x, multiturn-warm 0.71x) short-prompt TTFT: answer-long (256 tok) loser 1.15 + bimodal 4.6 / 6.6 s; multiturn-warm 0.905.
            18:47 start: find the bimodality first (repeat answer-long alone, count SSD / host loads + read wait per
            run), then cut short-prefill expert bytes / overlap. Search online first: MoE prefill expert offloading
            (MoE-Lightning, Fiddler CPU-compute for cold experts, llama.cpp op-offload batch threshold), SSD read
            scheduling for prefill.
            19:01 probe (answer-long alone, bench order, per-request counters): the slow runs (7.1-9.0 s vs 4.0-4.5 s)
            do the SAME SSD / host loads (ssd ~7.3k, host ~0.4k for the prefill) -> not cache state. They coincide with
            2-5 GB of swap-in / swap-out / decompression per request while another session's MLX whisper job runs: the
            6 GB host level is pageable, macOS compresses / swaps it, and swap traffic shares the SSD with expert
            reads (TPOT also 125-148 ms in those runs). Quiet: TTFT 4.03-4.46 s vs llama.cpp 4.90 (0.82-0.91).
            Research (agent): llama.cpp --mlock exists for exactly this (macOS eagerly compresses model memory);
            llama.cpp moe-cache: large batches only read the cache; idea list in the diary. Next: host_lock A/B
            (mlock of the host level, MN5-only option), then overlap / bytes levers for the quiet margin.
      - [~] L3.10 STAGE-BY-STAGE vs llama.cpp's SSD-MoE path (user 19:19: "be better at each step of the pipeline, not
            just overall"; TPOT total win hides stages where llama.cpp's expert path is better). Stages, same inputs,
            both engines: (1) SSD reader, (2) SSD expert reads per decode token (hit rate at equal memory incl. wasted
            prefetch), (3) exposed read wait per token, (4) GPU compute per token, (5) host gaps / submits per token,
            (6) prefill expert bytes + GB/s, (7) memory footprint / pinning / behaviour under pressure (llama.cpp pins
            its weights within ram/2 - margin and sizes from available RAM; ours: host level pageable, Metal buffers
            unwired after idle -> compressed under pressure, L3.9 probe).
            19:19 (1) SSD reader, same random experts, F_NOCACHE, scratch C bench (ours: T threads x one 3.34 MB pread
            straight into the slot; theirs: 8 threads x 2 MiB pieces -> 32 staging slots -> in-order memcpy upload):
            batch 1 expert 0.76-0.78 ms vs 0.84-0.90; 3: 1.86-1.92 vs 1.97-1.98; 6: 3.39-3.40 vs 3.46-3.54; 12:
            6.48-6.54 vs 6.51-9.18 => OURS by 3-10 %, no staging copy. (2) next: llama.cpp's own stats say 83.09 %
            decode hits at 3136 one-level slots = ~47.6 SSD expert reads / token; ours 74-179 (wasted prefetches):
            likely THEIR win on the biggest stage -> measure both on the identical decode stream.
            Search: llama.cpp moe-cache CRF / warmup docs, PR 31233 / 29887; ProMoE / HybriMoE prefetch accuracy.
            19:32 (2) MEASURED (bench/models/mn5_stage_compare.py, answer-long, fresh load each, 2 rounds alternated;
            counts identical across rounds): per decode token llama.cpp 46.28 SSD expert reads (154.7 MB, 83.5 % hits,
            one level 3136 slots), TPOT 111-118 ms; ours 66.6 SSD reads (222.6 MB) + 80.3 host copies, 104.4 prefetches
            of which ~50 never used, TPOT 67.5-72.9 => THEIR WIN on SSD bytes (x1.44). Ours with prefetch OFF: 46.72 SSD
            reads + 50.75 host copies, TPOT 74.6 => (2a) the cache itself TIES (two levels at equal memory = their one
            level); (2b) the speculative prefetch is the loser: +20 SSD reads + 30 host copies / token (half wasted)
            to buy ~5 ms of overlap. Next: a prefetch that keeps the overlap without the waste (confidence-gated SSD
            prefetch, host-level prefetch always: a host copy ~0.1 ms vs an SSD read ~0.6 ms). Research first.
            19:35 (3-5) Metal System Trace, 10 s inside answer-long decode, both engines (prof-lokinfer trace pid:<PID>,
            new attach mode): GPU busy / token ours ~39 ms vs ~53 (OURS), idle ~33 vs ~60 ms (OURS), GPU intervals ~61
            vs ~171 / token; both run the GPU in the Minimum performance state 86-91 % of decode (idle gaps keep the
            clock down: a later lever for both); CPU memmove 30 % (our host copies) vs 27 % (their staging copies).
            Research (agent): wrong guesses evicting cached experts = pollution -> fix 1 staging ring (mixtral-offloading,
            PreScope), 2 cost-aware SSD gating, 3 cumulative-probability cut, 4 demand preempts speculation.
            19:44 pf_stage A/B (ring of 16 / 32 pool slots, promote on use, host copies kept): ids identical; SSD reads /
            token 76.6 / 77.1 vs 66.6, TPOT 73.1 / 79.3 vs 72.2 => WORSE, off. Accounting: without prefetch 97.5 loads /
            token; ~54 used prefetches replace demand loads, ~50 wasted ones (mostly SSD: mispredicted experts are rarely
            in the host level) come on top: the waste itself, not pollution, is the cost (and the ring copies host hits
            instead of moving them). 19:44 next: pf_ssd_min (SSD prefetch only for a predicted weight share >= tau, host
            prefetches always) sweep 0.05 / 0.08 / 0.12 running.
            pf_ssd_min A/B (answer-long, 2 rounds alternated): none 66.6 SSD reads / token, TPOT 67.7 / 69.9 ms; 0.08:
            55.8, 69.0 / 70.8; 0.12: 46.7 (= llama.cpp), 75.6. => bytes trade against latency (off by default).
            Per-block probe (400 decode tokens): MoE block 0 (layer 3) is NEVER predicted (recall 0: nothing runs
            before it); recall per block 0.41 (blk 2) .. 0.82 (blk 24), ~0.65 overall; precision by prediction rank
            0.96 0.90 0.83 0.75 0.69 0.61 0.55 0.49 0.43 0.34; the weight share separates right / wrong poorly (>= 0.08
            keeps 83 % of right, 56 % of wrong). At begin() the wrong prefetches are 45.5 done / 8.4 running / 0.7
            queued per token: cancelling saves nothing; they use idle SSD time (cost = bytes / energy, not latency).
            STAGE VERDICT so far: exposed read wait ours (GPU idle ~33 vs ~60 ms / token), SSD bytes theirs (x1.44,
            spent on speculation). To win bytes too: precision. 20:06 next: (a) predict MoE block 0 from layer 0's input
            (split the start graph: ~3 layers of lead), (b) shallow blocks 0-2 (recall 0.41-0.66): Fate's
            shallow-favoring cache, (c) per-block / per-rank SSD gating from measured precision. Research first.
            20:07 locality / residency probe (400 decode tokens, per block at begin(), after prefetch): block 0 has
            3.6 / 10 experts in the GPU pool, 2.5 in the host level, 3.8 SSD misses, ALL exposed (never predicted);
            overlap with the previous token 0.08 (last 4 tokens 0.20): the most token-specific layer. Blocks 1-2:
            6.2-6.7 / 1.4-1.8 / 1.9-2.0, overlap 0.06-0.07. Blocks 3-27: 7.7-9.4 in GPU, 0.3-1.3 misses, overlap
            0.10-0.49. => block 0 = ~2-3 ms / token of pure exposed wait. Options: (a) predict it from layer 0's input
            (~3 layers of lead), (b) dedicated residency for block 0 (512 experts = 1.7 GB).
            Research (agent): Fate pins shallow layers (Qwen1.5-MoE: L = 3 of 24) and splits the rest evenly, ARC
            inside a layer; PreScope / DAOP skip predicting the first blocks; Mixtral Table 5: layer 0 consecutive-
            token reuse "close to random"; a pre-attention MLP predictor reaches 93-97 % on the first layer
            (2511.10676); AdapMoE allocates cache per layer by DP (+2.6 %). 20:10 pin_moe option (every expert of the
            first N MoE blocks in pool slots of its own, loaded once; off by default): A/B pin 1 vs default running.
            pin_moe 1 vs default (answer-long, 2 rounds alternated): TTFT 4191 / 4173 vs 4532 / 4982 ms (-8..-16 %),
            TPOT 69.4 / 74.3 vs 67.6 / 67.8 ms (+3..+10 %); SSD reads 72.3 vs 66.6, host copies 98.7 vs 80.3 / token:
            the 512 pinned slots (35 % of the GPU pool) cost the other 27 blocks more than block 0's exposed wait.
            Off. 20:16 pf_first (decode: a small "embed" graph predicts block 0 from the embedding stream, its experts
            load while layers 0-2 run; one more submit / token): all 10 guesses TPOT 72.4 / 71.9 vs 70.6, SSD 69.8 vs
            66.6 (worse: ranks 5-10 mostly wrong). 20:20 pf_first k = top-k only (k 4 / 2 vs default, 2 rounds): TPOT 71.7 / 68.8 (k 4), 68.1 / 68.1 (k 2) vs 70.0 / 68.2; SSD 67.3 / 66.8 vs 66.6; same ids. A tie within noise: block 0's exposed wait is ~2-3 ms / token and top-2 recovers part of it while the extra embed submit costs ~0.5 ms; off (would need held-out scenarios anyway).
            20:26 docs/big-models.md: SSD path levers, stage table, smaller-format research (parked, user: maybe later),
            what llama.cpp's MoE cache does (none of the 4 formats; no prediction; has --moe-cache-cpu-share, default 0
            = misses computed on the CPU instead of uploaded), overfitting rule for knobs (check held-out scenarios).
            20:33 reference run with --moe-cache-cpu-share 0.25 vs 0 (worker knob moe_cache_cpu_share, stage_compare --lkw, 2
            rounds): TPOT 111.5 / 110.0 vs 115.0 / 140.6 (swap noise), uploads 125 vs 155 MB / token, SSD 48.9 vs 46.3 reads:
            -3..-4 % for llama.cpp, still far from ours (~68-70). Candidate reference knob for the next record (both arms run).
            20:38 (b) per-block cache split, trace replay (bench/models/mn5_cache_split.py, exact DP): best static split
            100.6 / 50.8 decode misses / token at 1481 / 3276 slots vs global LRU 101.0 / 50.3 (even split 102.3 / 56.1);
            block 0 x3 weighting costs 2-4 misses / token overall (= pin_moe's loss). Global LRU already allocates well:
            not a lever here (Fate's gain was on Qwen1.5-MoE). Next: (c) per-rank SSD gating / better block-0-2 predictor.
            20:39 (c') predictor input: research (DALI 2602.03495 residual-correction vector, Speculating Experts
            2603.19289 quasi-hidden state, MoE-CORE 2610.01950): the next router should see the next block's input. Ours
            reads the streams with THIS block's stream mix + norm; pf_read option (off) uses the NEXT block's (structural,
            nothing tuned). Precision probe (400 decode tokens), default -> pf_read: answer-long rank precision
            0.96 .90 .83 .75 .69 .61 .55 .49 .43 .34 -> 0.97 .93 .87 .81 .73 .67 .60 .52 .47 .38, recall block 1 0.54 -> 0.75,
            block 2 0.41 -> 0.54; HELD-OUT balanced: 0.95 .89 .82 .75 .67 .60 .54 .47 .41 .33 -> 0.96 .91 .86 .80 .73 .65 .58
            .52 .43 .36, block 1 0.59 -> 0.77, block 2 0.47 -> 0.58. Holds on held-out. 20:54 TPOT A/B answer-long running.
            Round 1 (pf_read vs default): TPOT 68.2 vs 68.6, SSD 65.3 vs 66.6 / token, host copies 74.9 vs 80.3, wasted
            prefetches 44.3k vs 51.3k (-14 %). NEW: prefill SSD 27.9 GB (ours) vs llama.cpp ~23.5 GB (direct I/O - decode
            uploads): prefill expert traffic is a stage we lose on bytes (answer-long TTFT loser).
            20:58 per-component table shown to the user; missing cells (do after pf_read): llama.cpp prefill SSD GB + compute
            vs I/O split (moe_cache stats + Metal trace), then per-token sampling + detokenize + host overhead on both
            engines (user 20:58: "not expecting a big difference, but maybe worth measuring it after").
            21:02 component list agreed to exclude the forward pass (user): load / cold start, prompt-cache lookup, template
            + tokenize, prefill expert traffic (stage_compare now reports llama.cpp prefill_ssd_GB = direct I/O - decode
            uploads; earlier run ~23.5 GB vs ours ~24.5), host-level copies (exposed share unknown: measure), encode +
            submit, completion wait, sampling, detokenize, state save, cache carry-over. User picks which.
            21:06 COMPONENT TABLE (user 21:05: "measuring all those ... a big table ... who wins, by how much, why, how much
            it would affect E2E"; GO 21:09): bench/models/mn5_components.py (session: load, R1 answer-long cold, R2
            multiturn-warm, R3 answer-long warm expert cache; per-component host timers both engines) + worker.cpp
            "components" stamps. 21:08 pf_read made default (guard test: same tokens), commit 6975c5c. Session queued
            behind the SRV agent's Gemma bench (lock).
            21:22 smoke round (1 round, both engines): load 8.4 s ours vs 3.0 s llama.cpp (LOSER: we copy the 5.45 GB
            trunk to GPU memory, copy 4.9 GB of zeros into the pool, pack dsa_all / gdp_all in memory; llama.cpp mmaps);
            template + tokenize 0.3 vs 1.0 ms; detokenize 1.6 vs 2.2 us / token; multiturn-warm TTFT 2068 vs 2351 (1169
            cached both); expert-cache carry-over: our R3 TTFT -8 % vs R1, llama.cpp none; reset per request ~4-5 ms
            (fresh zero state tensors). llama.cpp "sampling" 8 ms / token = its async decode's GPU wait (worker now splits
            llama_synchronize from sampling). Fixes queued for the table: load = alias trunk (fold v2 with the packed
            dsa_all / gdp_all, then alias=True), pool without the zero copy.
            21:55 TABLE DONE (2 rounds, medians; docs/big-models.md "Component table vs llama.cpp"): TTFT 4673 vs 5545,
            TPOT 66.4 vs 117.8, multiturn 2149 vs 2245. LOSERS: load 7.06 vs 3.13 s; prefill expert bytes 27.9 vs ~23.5
            GB; decode SSD bytes 218 vs 155 MB / token; negligible: detokenize 2.1 vs 1.1 us, reset 4-5 ms, state save 2.2
            ms. NEW LEVER: demotions + host copies = ~29 ms reader-thread time / token on the 4 SSD readers. Exposed expert
            wait 15.3 ms / token = 23 % of TPOT; prefill expert wait 3846 ms = 82 % of TTFT. Fresh Metal trace queued.
            21:56 fix 1: copy_pool n option (off): host-level copies on their own threads, SSD reads alone on the readers
            (research: llama.cpp 8 readers + staging, MoE-Infinity on-demand vs prefetch queues, oMLX 12 pread workers).
            Guard test + A/B (copy_pool 2 vs default) queued. Next: fix 2 load (lk.empty pool, alias the trunk), fix 3
            prefill bytes.
            21:59 USER picked the fixes (load NOT picked): KV reset (4-5 ms), prefill expert bytes (+19 %), decode SSD
            bytes (+41 %), host-level copies + demotions. Rule (user): "a fix can only be accepted if it doesn't affect
            negatively something else" -> every fix gated on the full component table (TTFT, TPOT, multiturn, bytes),
            same tokens.
            TODO (was): reference run with --moe-cache-cpu-share 0.1-0.3 (is llama.cpp at its best?); held-out check of any
            knob before it becomes a default.
- [x] MN5.21 doc sweep + full normal suite (step 16)
      Search online first: docs/how-to-port-model-details.md step 16 checklist.
      Done 12:40: doc sweep (docs/models/mn5.md); normal suite green: unit 150 / 152 (2 skipped), lit 30 / 30, pytest
      19037 passed / 5790 skipped (rest) + 18128 passed / 5479 skipped (kernels), 0 failed.

## lokinfer-server: OpenAI-compatible server for pi, Mac (SRV) (user, 2026-12-21 14:27; separate from MN5, run by
## background agents; C++ chosen by the user 15:01; worktree ~/i/lokinfer-server, branch server)

- [x] SRV.1 lokinfer-serve (DONE 2026-12-21 22:47, merged to main 0ed166d; user GO 14:27; parallel to MN5, run by background agents): OpenAI-compatible server so
      the pi coding agent runs on lokinfer; model-agnostic over the C++ text pipeline (per-family tool-call parsers; no
      Python-pipeline adapter: MN5 joins after its C++ driver, L3.8). Mac only. Testing throughout. Phases (user):
      - [x] S1 huge research phase -> docs/impl-notes/lokinfer-serve-research.md (OpenAI surface pi 0.73.1 needs,
            llama-server / mlx-lm / vLLM / Ollama internals, prefix-KV reuse for agents, tool-call formats, server
            benchmarking, test plan, design) + C++ vs Rust, perf-first: THE USER DECIDES before any code. 14:27 agent.
            Search online first: pi docs/models.md + pi-ai openai provider source, llama.cpp tools/server, mlx-lm
            server, vLLM OpenAI frontend, hyper/axum vs cpp-httplib/Beast benchmarks, cxx / bindgen FFI.
            14:45 DONE (1297-line doc): pi needs only streaming POST /v1/chat/completions (content, reasoning, tool calls
            by index, finish_reason, usage incl. cached tokens; Esc = disconnect; 400 context-overflow wording).
            C++ vs Rust measured on this Mac: cpp-httplib vs axum ~62-66 us median per streamed token (gap < 3 us, 0.6 %
            of a 10 ms Gemma token): perf equal; recommendation C++ (template / tokenizer / reuse / parsers stay C++).
            Found: name lokinfer-serve is taken (tools/lokinfer_serve.cpp remote executor); Gemma 26B fold + 1B folder
            not on disk; Gemma's sliding ring breaks reuse when thinking is dropped (fix: ring-window snapshot).
            8 open questions (doc section 11) -> WAITING for the user (C++ / Rust, name, ctx size, small model...).
            15:01 USER DECIDED: C++ (Q2). Decided by me (reversible, autonomous): Q1 binary name lokinfer-server (the
            remote executor keeps lokinfer-serve); Q6 tool_choice required / named = prompt-only for now; Q8 2 slots.
            Q3 ctx size / Q4 small model / Q5 thinking default: still the user's, needed by S4-S7. Q7 (17:44 user): no separate server results page yet.
      - [x] S2 first implementation on a mock model (deterministic tokens, scripted tool calls); protocol tests.
            15:02 agent started in worktree ~/i/lokinfer-server (branch server, own build dir; nice'd builds, no GPU
            work while /tmp/lokinfer-bigmodel.lock is held). Plan = research doc section 10 S2 (OutputParser gemma4 +
            hermes_json, openai_map + SSE, ServeEngine + MockEngine, HTTP shell, pytest conformance, pi on the mock).
            Search online first: cpp-httplib chunked content provider + SSE, llama.cpp tools/server streaming code,
            OpenAI chat-completions streaming spec, pi-ai openai-completions provider.
            15:37 DONE (branch server, 7 commits 3ad027a..13dfe94): OutputParser (gemma4 + hermes_json, token ids),
            OpenAI mapping + SSE, ServeEngine (2 slots, FIFO, cancel) + mock, HTTP shell lokinfer-server (cpp-httplib
            v0.72.0), /v1/chat/completions /v1/models /health /lk/stats. Tests: Catch2 32 / 32, conformance pytest
            35 / 35, pi 0.73.1 end to end 2 / 2 (scripted read / edit / bash loop, prefix reuse, Ctrl+C cancels).
            Perf vs targets: per-token token -> client p50 47.7 / p99 107 us (10 ms pace), connect -> role chunk p50
            0.43 / p99 0.96 ms, disconnect -> cancel p50 1.45 ms. Decided (me, reversible): a tool call cut by
            max_tokens is held back, never emitted (a coding agent must not run a partial edit).
      - [x] S3 optimize the server path hard; compare with other servers (llama-server, mlx-lm server).
            15:38 agent (same worktree): per-token path profile, render + tokenize 10k-100k, 400 KB parse, httplib
            per-request overhead (90-135 us vs 18 us raw), transport vs llama-server / mlx-lm server (GPU runs under
            the big-model lock). Targets: <= 50 us / token p50, render + tokenize 50k <= 20 ms, parse 400 KB <= 2 ms.
            Search online first: llama.cpp server per-token path, cpp-httplib keep-alive / TCP_NODELAY / writev,
            simdjson vs nlohmann parse speed, vLLM benchmark_serving methodology.
            16:11 DONE (7 commits 6d6c085..e3637a4): per-token overhead within 0-8 us of the OS floor (bare thread handoff +
            loopback send), 0 allocations / token; render + tokenize 50k 22.7 -> 9.5 ms (shared tokenizer: flat merge
            table, exact SPM pre-split, ASCII LUT; HF goldens Gemma 4 / Qwen3.8 / Llama 3 / MN5 all equal, ids identical
            on 10k-100k conversations); 400 KB parse 1.38 -> 0.55 ms. vs llama-server (CPU, tiny model, alternated):
            overhead per request ~70 vs 250-290 us, request -> first content 240 vs 400-440 us; vs mlx_lm.server:
            it adds 3-4.5 ms per token over in-process MLX. Generic OpenAI HTTP worker for bench/e2e. Tool calls cut
            by max_tokens are held back (Option B). Tests 34 + 55 Catch2, 41 / 41 Python. NOTE before merging to
            main: the tokenizer change touches every model -> full text test suite on main after the merge.
            Decided (me, reversible): mlx-lm as a permanent baseline venv outside the repo (lokinfer-baselines);
            S4 model = Llama 3.2 1B (already ported; its folder must be re-exported), the user's Q4 can still switch it.
      - [x] S4 a super-small real model: server perf + correctness.
            17:58 DONE (agent, server commits 968dd4a..bf58210): real engine, Llama 3.2 1B f16; HTTP vs the fastest of
            llama-server / mlx_lm.server: TTFT 0.59-0.95x, TPOT 0.74-0.79x on all 8 cells; per-token server overhead
            within noise; greedy ids through HTTP = pipeline; pi E2E ok; HTTP bench worker double-send bug fixed
            (earlier keep-alive numbers void). Notes: docs/impl-notes/lokinfer-server-s4.md (server worktree).
            16:11 agent (worktree): Llama 3.2 1B behind lokinfer-server (re-export the model folder), real tokenizer +
            template + Session prefix reuse, tool calls (Llama 3 JSON), correctness = greedy ids equal to
            lokinfer-chat / llama-server on goldens, perf vs llama-server + mlx_lm.server on the same weights (GPU runs
            under the big-model lock). Search online first: Llama 3.2 tool-call format, llama-server --jinja tool
            parsing, vLLM llama3_json tool parser.
      - [x] S5 lokinfer-server concurrency (branch server, bdd0d49..ae11215; 19:41 agent): llama-server pinned to b13039;
            slot picker (empty slot, then LRU; warm = continues the slot's prompt; shared-prefix KV copy); step-wise
            generation + decode_b2 batched decode + decode-first scheduler (512-token prefill chunks while decoding).
            1B, 2 slots x 2 clients: #1 on 12/12 cells vs llama-server / mlx_lm.server (TTFT cold 0.65-0.72x, warm
            0.70-0.79x, TPOT 0.81-0.89x, tok/s 1.14-1.31x); scheduler overhead < 0.1 ms per round. Open: batched decode
            1.4x a single step (2-row GEMMs), prefill stalls decode during a cold long prefill (fused mixed batch),
            decode_b2 exported only for the 1B. Notes: docs/impl-notes/lokinfer-server-s5.md (server worktree).
      - [x] S6 DONE 21:58 (cbd5780, a02c307, 2848107; privacy grep clean): parser fixes, decode_b2 for the 26B (not
            batch-invariant: concurrent gate relaxed to 16 agreeing tokens on the 26B), gates 14/14 (1B 12 + 1 skip), pi
            coding session (fix + feature, 4/4 tests), 7/8 repeat runs (fresh seed per request); perf vs llama-server
            b13039 + mlx_lm.server, 1 + 2 clients, pi / 8k / 16k: #1 on 24/24 cells (TTFT cold 0.41-0.75x, warm
            0.45-0.89x, TPOT 0.62-0.79x, tok/s 1.38-1.54x). Open: 2-stream decode ~2x a single step on the MoE. Notes:
            docs/impl-notes/lokinfer-server-s6.md (server branch).
            (was: S6 Gemma-4-26B-A4B QAT Q4_0 (the target) + pi end to end (19:41 started, agent): Gemma 4 tool-call parser,
            decode_b2 for the 26B, correctness gates + pi sessions, perf vs llama-server b13039 / mlx_lm.server.
            Search online first: Gemma 4 function-calling format (chat template tool blocks), llama.cpp gemma tool
            parser (common/chat.cpp), mlx-lm tool parsing.
      - [-] S7 DROPPED by the user 22:08 (finalize + merge server -> main instead, MN5 continues on top; 22:11 user: the agent writes / updates ALL docs in detail first: user guide, architecture, perf + tests, README, port details doc, notes, diary, gotchas). Was: optimize; compare (21:59 agent started; 22:05 user: "Forget 2 clients, there wont be 2 clients" -> single client; 22:06 user: S7 is to speed up the SHARED stack on the smaller Gemma so MN5 gains later -> scope: server path, template / tokenizer / prefix cache, sampling + detok, runtime encode / submit / wait, C++ Session / runner; NO Gemma-only kernels; step 1 = component table vs llama-server, reported before any change).
      - [x] 22:47 FINALIZED + MERGED to main (0ed166d; branch server at 49f5fdf, privacy grep clean): docs/server.md (user
            guide, benches, results S2-S6, tests) + docs/server-architecture.md + "Serving: lokinfer-server" in the
            details doc; unit 148 (+2 skip), server 43, lit 30, pytest kernels 18128 passed, the rest green (parallel
            flakes rerun green), real-model gates 1B 13/13 (+1 skip), 26B 14/14. Open (agent): sampled decode
            (temperature > 0 = pi's default) is unpipelined with CPU sampling over 262k logits (unmeasured; matters for
            MN5 via pi too); presence / frequency penalties parsed but not applied; Gemma 4 empty turn after a tool
            response (template gap). README lines proposed by the agent (README not edited: user's file).
      Installed: pi 0.73.1 (nvm Node 22 bin), no ~/.pi/agent/models.json yet.

## Gemma 4 26B-A4B QAT UD-Q4_K_XL GGUF port, Mac GPU (G26) (user, 2026-12-19 07:00)

Goal (user): "port gemma-4-26b-a4b-it-qat GGUF UD-Q4_K_XL on Mac GPU (unsloth/gemma-4-26B-A4B-it-qat-GGUF) with the
how-to-port-model doc. The goal is to optimize the hell out of this model and beat the fastest reference frameworks."
Forward pass only (L1 kernels, then L2 forward pass; no E2E), docs/how-to-port-model.txt steps 0-16, each feature
through docs/implementation-instructions.txt. Model: 30 layers (25 sliding + 5 global, the Gemma 4 31B pattern),
hidden 2816, 16 q heads, sliding 8 KV x 256 / global 2 KV x 512 (k_eq_v), per layer a dense GeGLU MLP (2112) PLUS a
MoE block (128 experts, top 8, expert GeGLU 704, router = unscaled rmsnorm x scale / sqrt(2816) -> f32 proj 128 ->
softmax -> top 8 -> renormalize -> x per-expert scale); every matrix Q4_0 (14.2 GB, experts 12.8 GB), router f32.
Reuse: the Gemma 4 31B port (attention, norms, RoPE, head, Q4_0 GEMV / GEMM family). New: the MoE path.

- [x] G26.0 todo list + dashboard (this section, perf/todo.json; Q38 archived to todo-archive.md /
      perf/todo-qwen38-archive.json); GGUF downloaded (14.25 GB)
- [x] G26.1 study the model (config, transformers modeling_gemma4 MoE block, GGUF tensor list) -- done 07:07 (plan doc
      docs/impl-notes/gemma4-26b-port-plan.md); started 07:04:
      tensors all Q4_0 + F32 norms / router (ffn_gate_inp f32 [128, 2816], ffn_gate_inp.scale, ffn_down_exps.scale =
      per-expert scale; gate_up_exps [128, 1408, 2816], down_exps [128, 2816, 704]); attn_v absent on the 5 global layers
      Search online first: HF gemma-4-26B-A4B card + blog, transformers modeling_gemma4 (Gemma4TextRouter / Experts),
      llama.cpp gemma4 graph (build_moe_ffn, ggml mul_mat_id) + ggml-metal kernel_mul_mv_id / mul_mm_id, mlx-lm gemma4
      (switch_glu / gather_qmm), unsloth UD QAT notes.
- [x] G26.2 PyTorch reference of the exact GGUF model (models/gemma4moe/reference_gguf.py: Q4_0 experts dequantized
      on the fly per selected expert; CPU f32) -- done 07:07: greedy "The capital of France is Paris."; the file's router
      scale needs the 1/sqrt(2816) (folded = wrong answer)
      Search online first: transformers Gemma4 MoE forward, gguf-py Q4_0 dequant, llama.cpp gemma4 tensor mapping.
- [x] G26.3 ops list + online research per op (router softmax / top-k / renorm, MoE gather GEMV at decode (8 experts),
      grouped expert GEMM at prefill (token sort by expert / mul_mm_id), weighted scatter-add, dual post-norms)
      Search online first: llama.cpp ggml-metal mul_mv_id / mul_mm_id + MoE PRs, MLX gather_qmm / gather_mm sources,
      vLLM / SGLang fused_moe (Triton), MegaBlocks, Marlin MoE, FlashInfer MoE.
      Done 07:09: plan doc "G26.3" (reuse vs new; llama.cpp gemma4 graph + Metal MoE kernels, MLX SwitchGLU, fused_moe).
- [x] G26.4 shapes: prefill 16 / 128 / 512 / 2048, decode C=128 / 1024 / 4096 / 16384 (the Gemma 4 / Q38 set) -- done
      07:09: kept; 16 is below llama.cpp's mul_mm_id switch (32 tokens), 128+ above it
      Search online first: typical chat / agent prompt and context lengths for Gemma 4 MoE (model card, LM Arena).
- [x] G26.5 golden data (07:08-07:20: short / medium / long npz; f16 greedy = f64 argmax except 2 long positions) (docs/correctness-testing.md): torch greedy + float64 at short / medium / long prompts
      Search online first: MoE golden-data pitfalls (top-k ties, router precision f32 vs bf16).
- [x] G26.6 reference frameworks on the Mac: llama.cpp (Metal, this GGUF), MLX (mlx-lm, a 4-bit QAT conversion),
      record all 8 cases (07:17: gguf_q40_to_mlx.py + bench_gemma4_baselines.py take gemma4moe, perfdb meta added;
      07:50 recorded; fastest: llama.cpp everywhere but prefill 2048 (MLX 2613 ms);
      decode llama.cpp 11.30 / 12.09 / 12.63 / 14.65 ms; MLX with mlx-lm's router convention) (results.html, lokinfer empty)
      (11:15 reference check: llama.cpp -> master 53e4a1a, prefill best of -ub 512 / 2048 per case: prefill 2048 fastest
      = llama.cpp 2420.7 ms (was MLX 2612.5); other Mac MoE frameworks wrap MLX / llama.cpp or lack Gemma 4 MoE; diary)
      Search online first: mlx-community gemma-4-26b-a4b 4-bit QAT repos, llama.cpp gemma4 MoE Metal status / issues.
- [x] G26.7 basic implementation + op tests (router, top-k, expert GEMV / GEMM, scatter-add; dual MLP block) (07:17:
      ops moe_router_g4 / moe_gemm_q40 / moe_wsum + 22 tests pass; models/gemma4moe/model.py basic; fold 13 GB)
      Search online first: the reused Gemma 4 31B kernels' docs (docs/models/gemma4.md), MoE op test patterns.
- [x] G26.8 E2E forward-pass correctness test vs the goldens (tests/models/test_gemma4_26b.py) (07:46: basic 6 / 6;
      MoE rules: router near-tie rows + torch f16's own top-2 noise, docs/correctness-testing.md)
      Search online first: docs/correctness-testing.md tiers, the 31B / Q38 model tests.
- [x] G26.9-10 fused kernels (fusion plan: router + top-k in one kernel, gate_up GeGLU expert GEMV, down + weighted
      sum, norm fusions) + implementation + tests
      Search online first: llama.cpp MoE fusion PRs (topk_moe, mul_mv_id fused), vLLM fused_moe, SGLang moe_align.
  - [x] design (plan "G26.9 Fusion design", 07:51; research source map gemma4-26b-moe-research.md)
  - [x] opt graph v0: 31B opt kernels at 26B shapes + basic MoE ops (07:55, E2E 12 / 12)
  - [x] moe_router_opt_g4 (08:05: decode C=128 26.6 -> 11.25 ms)
  - [x] decode moe_gateup_geglu (8 experts in one grid, GeGLU epilogue; 08:09, decode GPU 11.3 -> 10.79 ms; dense
    fusion into the same grid deferred to the dispatch-count step)
        Search online first: llama.cpp mmvq fused GLU (#33019 / #29948), flint GateUp, mistral.rs routed_qmv.
  - [x] decode moe_down_combine (8-expert weighted sum in registers) + moe_postnorm3_add_rms (08:15: decode C=128
    10.22 ms vs llama.cpp 11.30, all decode cells ahead; prefill 16 46.7 vs 53.6)
        Search online first: flint DownCombine, unsloth #1580, uzu moe_mega down combine, TRT finalize.
  - [x] prefill moe_map + grouped gate_up / down GEMMs + combine (08:31: moe_experts_q40, BM 16, grouped from 24
    tokens; prefill 512 1395 -> 483 ms vs llama.cpp 503)
        Search online first: MLX schedule_row_tile / gather_qmm_rhs, llama.cpp #30373 / #30047, Marlin MoE, vLLM align.
- [x] G26.11-12 first optimization (L1 vs MLX / llama.cpp at every shape; L2 forward pass)
  - [x] L1: 51 / 51 E2E cells won vs MLX (08:41, docs/impl-notes/gemma4-26b-mac-l1-scorecard.md)
  - [x] L2: forward pass record vs llama.cpp / MLX (08:56: page 8 / 8 won; prefill 1.15 / 1.03 / 1.04 / 1.25 x,
    decode 1.09 / 1.08 / 1.16 / 1.18 x)
      Search online first: per kernel at the time (rules: every step its own search).
- [x] G26.13 results.html entries + homepage shapes (L2 record vs the fastest reference) (08:56: 8 cases on the page, summary 8 / 8)
- CLOSED (user 2026-12-19 16:19: "it's good enough, stop opti, finish the rest"); was paused 12:55
- [x] G26.14-15 beat every reference on every case (L1 then L2) -- closed 16:19 by the user (L1 51 / 51 vs MLX, page 8 / 8) -- page 8 / 8 since 08:56 (11:15 vs the stronger llama.cpp -ub 2048: prefill 2048 1.16x; 11:59 prefill 128 / 512 1.12 / 1.08x); widening the thin margins
      (10:40: L1 moe re-raced 0.501 .. 0.903; L2 re-recorded 8 / 8: prefill 1.45 / 1.09 / 1.07 / 1.25 x, decode
      1.24 / 1.28 / 1.25 / 1.32 x vs the fastest reference)
      Search online first: per kernel / per experiment.
  - [x] decode graph (T = 1): dense MLP fused into the experts' grids + postnorm with both norms (12 -> 9 dispatches)
        Search online first: llama.cpp graph fusion of MoE + shared expert (ggml-metal ops fusion), MLX compile.
        (09:22: alone a tie under sustained load (clock-bound); with HX -1.5..-2.8 %: kept, model.dec_graph 1)
  - [x] HX subnormal block decode in the expert GEMVs (moe.gemv_hx 1): decode -3.5..-6 %, prefill 16 -24 %;
        GEMV / grouped crossover 24 -> 40 tokens (09:22)
        Search online first: f16 subnormal / magic-number int4 dequant on Apple GPUs (subnormals kept for f16).
  - [x] prefill 128 / 512 margins, closed by the user 16:19 at 1.12 / 1.08x (dense Q4_0 GEMMs, grouped experts ~6 TFLOPS: counters first)
    - [x] router logits as an f32 MMA GEMM + RMS in the top-k (moe.router_mma_min_t 32): MoE block GPU time 128 -1 %, 512 -3.5 % (11:45)
          Search online first: MoE router GEMM + fused top-k (TensorRT-LLM MoE blog, Triton fused MoE dispatch).
    - [x] wider grouped tiles: BM 32 latency-bound (occupancy 23 vs 33 %), BN 128 at BM 16 ~5-6 % slower (GPU time vs
          MLX): dropped, BM 16 x BN 64 stays (11:40)
          Search online first: llama.cpp mul_mm_id 64x32 tiles, MLX gather_qmm_rhs BM16 x BN32 choice.
        Search online first: llama.cpp kernel_mul_mm_id, MLX gather_qmm_rhs, few-row register-decoded MMA.
        (09:50: counters: experts ALU-bound at the float MMA rate; few-row grouped MMA kernels default, -1..-2 %;
        next: why the grouped tiles run 5.9 TFLOPS vs the dense Q4_0 GEMMs' 8.5)
        (10:35: research -> row-fragment skipping in the tiled grouped GEMM: experts -11 % at prefill 128; few-row
        from 256 tokens)
  - [x] thinnest L1 dense cells oq / og 128: k64 tiles from 64 tiles + split-K for K >= 8192: 0.987 -> 0.977, 0.987 -> 0.961 (12:23)
        Search online first: MLX qmm split-K heuristic (512 / threadgroups), small-M quantized GEMM occupancy.
  - [x] L1 re-check g4as 128@0 (12:33 read 1.05-1.18 with 16 blocks, 0.995 at CHAIN 16 vs recorded 0.943: a loser)
        -> fixed 13:00: the Qwen3.8 ML / KP fragment loads on the G 2 flash kernel (g4.pf_ml256 kp, bk 32 from 512
        rows; blocked path off): 128@0 71.2 -> 54.9 us (0.773), 16@0 32 -> 27, 512@0 516 -> 380 (0.635),
        1024@0 1845 -> 1374, 1024@1024 2830 -> 2645 (0.59), 2048@0 4345 -> 3884 (0.436)
        Search online first: short-sequence flash attention on Apple GPUs (MLX sdpa full kernel small T)
  - [x] thinnest L1 attention cells, closed by the user 16:19 (g4as fixed 13:00; g4ag stays 0.943): g4ag global prefill 1024@1024 0.943, g4as sliding 128@0 0.943 (prefill 2048 split
        12:03: experts 979 ms (parity with the reference's grouped GEMMs), dense Q4_0 842, attention 179)
        Search online first: head-dim-512 flash attention on Apple GPUs (metal-flash-attention, MLX sdpa full / vector
        kernels, llama.cpp flash_attn_ext dk512), the 31B port's g4ag diary entries (blocked path, BK 8 / 16).
- [x] G26.16 doc sweep (16:25: model doc, scorecard, plan, diary, guide details; forward-pass model tests re-run) (docs/models/gemma4-26b.md, how-to-port-model-details.md, diaries, guide details) + the normal
      Mac test suite (scripts/test.sh: unit + lit + default pytest; not the long / optional tiers)
      (10:30: docs/models/gemma4-26b.md drafted (results table after the L2 re-record), port plan status, guide
      details (MoE prefill tiles, sustained-decode fusions), port details (MoE regimes))
      (10:59: normal suite green: unit 95, lit rc 0, pytest 10575 + 6548 + 845 passed, 0 failed)

## E2E ports queue (user, 2026-12-19 12:35): three models end to end, in this order; G26 optimization keeps going
## in parallel ("keep doing the optimization work too for the current model, this doesn't end")
## Gemma 4 26B-A4B E2E: explode the references, Mac GPU (G26X) (user, 2026-12-19 16:35)

Plan: docs/impl-notes/gemma4-26b-e2e-explode-plan.md. Goal: lead the fastest references at Level 1 (kernels at every
E2E shape), Level 2 (forward pass at every E2E shape) and Level 3 (E2E, every scenario), IN THAT ORDER, then keep
beating our own numbers near the measured ceilings. Start (recorded 15:44 vs llama.cpp): TTFT 1.12-1.49x, TPOT
1.37-1.44x; MLX not recorded yet.

- [x] G26X.0 plan + todo + dashboard + research (engines, MoE optimization passes) (16:45: plan doc + research notes;
      references = llama.cpp (fastest expected) + mlx-lm; mistral.rs / Core AI / uzu not eligible)
      Search online first: Mac engines running Gemma 4 26B-A4B (llama.cpp, mlx-lm, mistral.rs, Ollama, LM Studio,
      vllm-metal), vLLM fused_moe / SGLang / TRT-LLM MoE kernels, llama.cpp Metal mul_mm_id PRs.
- [x] G26X.1 references (17:00: MLX's 41 ms TPOT = the exact checkpoint's f32 router promoting its residual to f32;
      knob router_convention "mlx-lm" (f16 router + 8-bit router.proj, mlx-lm's own conversion) -> MLX 14.6-18.9 ms
      TPOT, TTFT 318-11970 ms (quick, indicative). Fastest reference per cell: llama.cpp every TPOT + TTFT chat-short /
      answer-long / multiturn-warm; MLX TTFT balanced / prompt-long / prompt-xl. MLX multiturn-warm rejected: its
      rotating cache can't trim once wrapped (1180 > 1024). Level 1 races both: REF=llamacpp = llama.cpp's own ggml
      graph in the race process, bench/external/ggml_ref.py)
      Search online first: mlx-lm gemma4 MoE slow decode issues, RotatingKVCache + SwitchGLU, mistral.rs gemma4 Metal.
- [x] G26X.2 E2E shape list (trace the 6 scenarios) + floors (decode bytes / token, prefill FLOPs) (16:55: 88 op
      shapes, perf/gemma4-26b-e2e-shapes.json; decode 275 dispatches / token; floors decode 6.2-7.0 ms (we 9.4-10.8),
      prefill 2048 ~1.3 s (we 2.18), 8192 ~5.9 s (we 9.54))
      Search online first: trace-driven kernel shape selection, llama.cpp / mlx-lm server prefill chunking.
- [x] G26X.3 L1 tool coverage for every E2E kernel (decode-graph fusions, small ops, attention T@P, head last row)
      (17:27: 52 cells, every E2E kernel in exactly one: qkv / qkg, attention g4asq / g4agq at T:P (norms + rope + KV
      write + attention), oq / og, ffn (whole FFN block, decode fused kernels at T = 1), head, emb; both references:
      REF=llamacpp = llama.cpp's own ggml graph in the race process (bench/external/ggml_ref.py); ab_gpu_time disk
      guard after a 7.5 GB orphan trace filled the disk at 17:10)
      Search online first: llama.cpp test-backend-ops perf (per-op Metal timing), MLX op equivalents.
- [x] G26X.4 L1 scorecard at every E2E shape, losers listed (18:58: 52 / 52 cells measured vs both references,
      docs/impl-notes/gemma4-26b-e2e-l1-scorecard.md + perf/l1/gemma4-26b-e2e-mac-l1.jsonl)
      Search online first: per kernel family (previous scorecard + diaries, then the reference kernels' sources).
- [x] G26X.5 L1 losers fixed, thin margins widened (closed 21:45 on the recorded scorecard: 52 / 52 won by the CI95 rule, max 0.956) (18:58: 0 losers, 52 / 52 ahead; flipped: qkv / qkg / og 51, oq 51,
      global attention 51@1180 / 3072 / 5120 / 7168 (g4.pf_bq_overlap 2), oq 128, og 128 / 256 (split-K off);
      rejected: double-buffered P V, split-K at 51 rows, 32x64 tile, 288 MB chunk; doing: widen the thin cells
      (global attention 1024@3072 / 5120 / 7168 0.999 / 0.992 / 0.990: P V 7.3 vs 9.1 TF/s; ffn 1024 0.948 (19:11 re-race,
      CHAIN=1; grouped_bm 32 / 64, fr_min_t 512 all slower),
      g4asq 51@1180 0.984 -> 0.682 at 20:57 via split-KV g4.pf_splits256 5,64,512) to <= ~0.97;
      21:13 qkv 51 (0.971 vs llama.cpp): 56-row tiles / small tiles / k64 all lost (deleted); researching M2 small-M GEMM;
      21:30 qkv 51 0.937 / oq 51 0.940 via gated split-K (f16.q8_splitk 512, max_rows 64, max_tiles 128); qkg 128 0.970 -> 0.935 (21:42, 128x64 tile gated); next thin: qkg 256 0.956, qkv / og 256 0.950; widened 19:05: oq / og 256 0.935 / 0.950 (f16.q40_k64_min_n 2817); 4 thin cells left, doing P V;
      19:29: global 1024@5120 re-measured 1.016 / 1.026 = loser again; P V tries rejected: direct-register P 1.274,
      simdgroup barriers 1.09, half P fails accuracy (4.9 % of elements); racing SLC-sized scratch chunks + overlap;
      19:59 win rule = pair-ratio CI95 below 1.0: losers 1024@5120 + 1024@3072 (ties); research: P precision practice;
      20:04 user: half P (industry practice) -> lk_g4_gpv_h128 default (FA2-bar test): 1024@1024 / 3072 / 5120
      0.860 / 0.974 / 0.987 won; 1024@7168 1.012 = the 1 loser left (was 1.030 on float P);
      20:35 g4.pf_bq_e16 (half E scratch): 7168 0.948, 5120 / 3072 0.949, 1024@1024 0.858; CI check of all 106 rows: 1 tie left, qkv 128 vs llama.cpp (ci95 to 1.014),
      re-raced 20:39: 0.948 (0.947..0.949) -> 52 / 52 won by the CI rule; thin: g4asq 51@1180 0.983 (ci95 to 0.993))
      Search online first: per cell (P V: MLX steel GEMM loop vs ours, Apple GPU float MMA staging).
- [x] G26X.6 L2 forward pass at every E2E shape vs llama.cpp + MLX
      21:45 started (L1 gate: scorecard 21:42 "52 / 52 measured, 52 won vs both references by the CI95 rule", every
      cell <= 0.956 vs the faster reference). Tool: bench_gemma4.py / bench_gemma4_baselines.py --case e2e (new
      "prefill T@P" = llama-bench pp T @ d P): 8 prefill chunks + 6 decode positions x 3 engines.
      21:55 first pass (docs/impl-notes/gemma4-26b-e2e-l2-scorecard.md): 13 / 14 ahead of the fastest reference,
      prefill 0.57-0.98, decode 0.90-0.94; C=383 1.32 = noise (re-run 10.8 vs 15.0 ms); doing: balanced round
      (bench/l2/qwen38_fwd.py --model gemma4moe, warm 6 s) on 128@0 + the 6 decode cells vs llama.cpp.
      22:02 balanced: decode 6 / 6 won (0.80-0.90); LOSER prefill 128@0 1.046 (179.3 vs 171.4 ms). L2 13 / 14.
      22:06 diagnosis: moe_experts = 56 % of 128@0; L1 ffn / moe cells used uniform random routing (~128 experts x 8
      tokens) while real text routes to ~86 experts with up to 97 tokens on one: llama.cpp gains from skew, we do not.
      22:16 new L1 cell moex (experts only, real routing ids captured from a prompt): 128@0 ours 0.835 vs
      llama.cpp (3.19 vs 3.82 ms / layer), 0.770 vs MLX (uniform routing 0.720): experts are NOT the loser.
      22:22 balanced re-run: 128@0 1.063, 51@1180 1.000 (tie). 22:36 cause = unmatched clock state: Metal trace per
      call: ours 146 ms GPU for ~4.5 s then 175-183, llama.cpp 167 then 195-203; our timeit waited 6 s, llama-bench
      -r 5 timed its first second. Matched: 0.87 fast / 0.89 sustained. Fix: llama.cpp runner honours
      LOKINFER_BENCH_WARM_S (samples after W s of reps). 22:43 matched 2 cells: 0.973 / 0.922.
      23:09 DONE: docs/impl-notes/gemma4-26b-e2e-l2-scorecard.md "L2 record: ... 14 / 14 won vs llama.cpp" (0.606-0.917; MLX
      1.5-2.2x slower on every cell). Thinnest: decode C=8319 0.917, C=2175 0.897;
      Search online first: llama.cpp / mlx-lm forward loops at chunked prefill + long-context decode.
- [x] G26X.7 L3 pipeline levers + recorded session (all engines)
      23:12 started (L2 gate: scorecard 23:09 "14 / 14 won vs llama.cpp"). doing: E2E record vs llama.cpp (the fastest
      reference at L1 / L2; MLX 1.5-2.2x behind), 2 rounds x 2 repeats, ~25 min; then levers per scenario.
      23:26 recorded (session 2026-12-19T23-10-50): lokinfer #1 on 12 / 12 vs llama.cpp; TTFT 0.69-0.94, TPOT 0.70-0.74.
      Short TTFT below the 15:44 record = post-decode GPU clock state (prefill after 256 decode steps +30-40 ms ours,
      +10-20 llama.cpp; forward itself faster than at 15:44); parked (no Metal perf-state API).
      23:48 MLX rows recorded (session 2026-12-19T23-38-13; multiturn-warm rejected: mlx-lm reused 0 of 1180 cached
      tokens). DONE on the recorded page docs/results/e2e-results.md: "lokinfer #1 in 6 / 6 scenarios", overall TTFT
      1.22x / TPOT 1.37x faster than the best (llama.cpp), vs llama.cpp + MLX. TTFT lead below the 15:44 record (1.29x):
      post-decode clock state (A B B A today's vs 15:44 options: same penalty, today's prefill 2 % faster).
      Search online first: async decode / prefill chunk policies in llama.cpp server, mlx-lm, vLLM.
- [x] G26X.8 surpass ourselves: ladder + floors, next levers (closed 2026-12-20 10:20 by the user: "perf is good
      enough"; final recorded state: L1 0 losers, L2 7 / 7, L3 session 2026-12-20T09-28-15 #1 6 / 6, TTFT 1.27x /
      TPOT 1.40x vs the best engine per scenario, geomean)
      Search online first: per lever.
      00:05 fr2 few-row MMA experts kernel (half decode in MMA registers): lost everywhere (moex 128@0 1.37-1.74x,
      51@1180 1.255 vs default 0.75), reverted. 00:27 decode (CHAIN 96 L1): sliding decode attention 64-key splits
      below a full window (1@383 16.2 -> 13.0 us) + router K-split (ffn 1 157 -> 152 us) adopted; dense NR 4, fused
      post2 + router: no gain (deleted). L2 decode ABBA (00:27-00:37) unreadable: the machine ran 9-34 ms per decode
      in both arms (re-check later). 01:15 prefill experts: size-bucketed tiles (moe.grouped_big 64:1024): moex 1024
      0.98 -> 0.947 vs llama.cpp; 64x32 tile lost (reverted). Next: more prefill levers (global attention P V, dense
      GEMMs at 7.7 TFLOP/s), then an L2 round + L3 record of all G26X.8 defaults.
      01:33 L2 balanced round of the touched cells: 6 / 6 won (prefill 1024@0 / 3072 / 7168 0.829 / 0.647 / 0.528,
      was 0.841 / 0.715 / 0.606; decode 0.890 / 0.828 / 0.831, drift-heavy second half: re-measure decode C=128).
      01:40 global attention P V 64 x 256 tile (h256, 16 simdgroups): lost 9-13 % on all 3 cells, deleted.
      02:05 experts: the BM 64 grouped kernels held 106 / 104 GPRs (row masks; occupancy 15 %); FULL whole-block
      kernels 62 / 67 GPRs: moex 1024 0.93 -> 0.845 vs llama.cpp (-8 %), adopted.
      02:23 global decode attention splits clamp(keys / 208, 30, 40) (was the 31B's 15..60): g4agq 2175 -10 %, 8319
      -6.4 %, adopted. 02:37 sliding decode variants: no clean win (dropped). 02:59 L2 round of the touched cells:
      7 / 7 won (prefill 1024@0 / 3072 / 7168 0.670 / 0.570 / 0.483; decode ratios drift-flattered, not a record).
      03:02 L3 run stopped: the E2E package baked 6 of 23 runtime options (stale since 12-19 15:34; G26X.5-8 never
      reached E2E). bench/e2e/package.py now re-exports before every lokinfer run (quick proof: prompt-xl TTFT 9496 ->
      8579 ms). 03:22 L3 recorded (session 2026-12-20T03-07-45): page "lokinfer #1 in 6 / 6", overall TTFT 1.26x
      (was 1.22x) / TPOT 1.37x vs best; prompt-xl TTFT 0.637 vs llama.cpp. Loop back to L1: 03:33 decode down +
      combine NR 3 (~1.03 waves) adopted, ffn 1 -2 %; gate_up NR 3 lost (91 GPRs). Next: down two blocks per lane;
      norms / router (~1 ms per token). 04:15 prefill 128-256 rows: BM 16 down as 1 x 4 simdgroups lost
      (+9..+40 %, deleted); qkv / og 256 tile + split-K arms and moex 256 BM 32 (+62 %) / 64-row buckets (tie) lost;
      counters: experts at 256 rows ALU-limited 81 % (F32 64 %, occupancy 31 %).. 04:47 BK 64, 8-row
      tiles, register prefetch (experts) and threadgroup-staged decode down inputs all lost, deleted; E2E chat-short
      bimodal TTFT = GPU clock under sustained load (both engines), not overhead.. 05:17 experts with <= 3 rows run
      row GEMVs beside the MMA tiles (moe.single_max 3): moex 51@1180 0.721 -> 0.605, 128@0 0.807 -> 0.724, 256@0
      0.870 -> 0.838, 1024 -1 %; adopted, slow tier passed. 05:29 L2 round 4 / 4 won (51@1180 0.738, 128@0
      0.943, 256@0 0.938, 1024@0 0.786; drift-heavy). Multi-row few-expert GEMV lost (101 GPRs), deleted. 05:48 L3
      recorded (session 2026-12-20T05-34-03): page "lokinfer #1 in 6 / 6", overall TTFT 1.32x (was 1.26x) / TPOT
      1.40x vs best; chat-short 0.834, answer-long 0.908. Loop back to L1. 06:12 decode GEMV 4x4s adopted (bit-identical, GEMV
      time per token 2.42 -> 1.99 ms). CORRECTION: single_max 3 fails test_greedy_golden[medium] (E2E tests had run on a
      stale package; they re-export now); default back to 0, the 05:34 record's config fails the gate. 06:16 L2 decode
      round 3 / 3 won at the shipped defaults (C=128 0.777, 1023 0.750, 8319 0.768). 06:34 L3 re-recorded (session 2026-12-20T06-19-13,
      shipped defaults): page "lokinfer #1 in 6 / 6", overall TTFT 1.24x / TPOT 1.39x vs best; thinnest answer-long
      TTFT 0.966, chat-short 0.905. Loop back to L1 (short-prefill cells).
      Then: investigate the single_max flip against the rounding bound.
      06:40 single_max analysis: teacher-forced KL vs G-true (48 / 48 / 33 rows), 0 -> 3: short 5.98e-6 = 5.98e-6,
      medium mean 3.92e-4 -> 3.96e-4 (median 5.5e-5 -> 1.35e-4, 1 flip), long 8.35e-4 -> 2.40e-3 (torch f16
      1.43e-3). Experts block alone vs f64 (real routing 256@0, K = N = 1024): the row GEMVs are MORE accurate (rel rms
      on the tokens touching <= 3-row experts 5.1e-4 -> 4.8e-4), so no kernel bug. Spread over 0 / 1 / 2 / 3: long mean
      KL 8.35e-4 / 6.33e-4 / 7.33e-4 / 2.40e-3, medium 3.92e-4 / 3.28e-4 / 4.76e-4 / 3.96e-4, medium flips 0 / 0 / 1 / 1:
      routing-flip chaos with 3 the outlier on long; 1 is the lowest everywhere. 06:52 single_max 1 adopted: slow
      tier 16 + 12 passed (env and default, package checked); moex 51@1180 0.721 -> 0.650, 128@0 0.807 -> 0.757,
      256@0 0.870 -> 0.845, 1024@0 tie. 07:06 L2 prefill round 4 / 4 won (51@1180 0.833, 128@0
      0.861, 256@0 0.868, 1024@0 0.802; L2 harness now pauses the background ML daemons). 07:35 L3 recorded twice (sessions 07-06-35,
      07-21-42): #1 6 / 6; ours chat-short 188 -> 171-175, answer-long 355 -> 335, warm 110 -> 97 ms TTFT; llama.cpp's
      round-2 process ran 1.1-1.4x slow in both (medians inflated; vs its clean round: 0.815 / 0.898 / 0.812 / 0.765 /
      0.630 / 0.704). Re-record on a settled machine with the next change. 07:50 profile 256@0 (279 ms wall, GPU
      274.9 ms): routed experts 144.0 ms (52 %), dense GEMMs 88.4 + GeGLU 27.2 (qkv 1.66 ms / layer 7.1 TF/s, o 0.77
      7.7 TF/s, down 0.40 7.5 TF/s), attention 5.4, router 3.2, norms ~5.5, gaps 2.3. Next L1: the experts tile at
      BM 16 (2 x 2 simdgroups: 5 fragment loads per 4 MMAs); candidates from the 07:00 research: X tile by
      simdgroup async copy (Apple 8), 48 x 48 tiles.
      Search online first: simdgroup_async_copy usage on M1 / M2 (metal-flash-attention source), grouped MoE GEMM tile
      shapes at 8-32 rows per expert (llama.cpp mul_mm_id, MLX gather_qmm).
      07:46 lost: transposed operand order for the 16-row expert tiles (weights as the left MMA operand, X staged
      k-major: 5 contiguous fragment loads per 4 MMAs instead of 9): ours 51@1180 tie, 128@0 3644 -> 3632 us, 256@0
      5951 -> 6024, 1024@0 16780 -> 16977; deleted. Fragment loads are not the limiter. simdgroup async copy: no longer
      compiles (asm labels rejected since macOS 26), dropped.
      07:48 moe.grouped_big 64:1 at 51-256 rows: no gain (kept at 64:1024). 07:55 decode profile C=1023 vs byte
      floors: gate_up 82 %, down + combine 65 %, attention 43 % (53 us in the graph; its L1 cell g4asq, first
      measured: 1@128 0.314, 1@1023 0.556, 1@8319 0.521 vs llama.cpp, 37 us chained), lm_head at the floor; 3 small
      ops ~50 us / layer. Next: decode down + combine (65 % of its byte floor).
      Search online first: MoE decode down-projection + weighted combine GEMV on Apple GPUs (llama.cpp mul_mv_id q4_0,
      MLX gather_qmv), split-K vs rows per simdgroup at K = 704.
      07:59 lost: K-split twin of the decode down + combine (NSG 2 / 4 simdgroups sharing 2 / 4 rows, ~2 blocks per
      lane instead of ~8, threadgroup reduction; 228 MoE tests passed): ffn 1 152.0 -> 151.1-151.9 us at the same
      recording position in two arm orders (tie; later arms drift: llama.cpp 227 -> 270 us inside one recording);
      deleted. Research: llama.cpp / MLX do worse at K = 704 (69 % / 75 % lane use; separate weighted-sum kernel).
      Lesson: in ab_gpu_time ARMS, compare arms at the same recording position (rotate the order), not ratios
      across positions.
      08:22 L3 re-recorded on a clean machine (session 2026-12-20T08-08-20): page "lokinfer #1 in 6 / 6", overall TTFT
      1.33x vs best; ours / llama.cpp TTFT 0.856 / 0.902 / 0.730 / 0.714 / 0.620 / 0.639, TPOT ~0.70. Thinnest:
      answer-long 0.902, chat-short 0.856 (short prefills: experts 52 % at 256 rows).
      08:35 answer-long TTFT anatomy: all GPU prefill (tokenize ~1 ms); the 256-token prefill runs 253 ms fresh and
      ~380 ms after 3-4 s of sustained load (GPU 1.4 -> ~1.1 GHz at ~25 W, also with 16-token decodes): TTFT is set by
      the sustained clock. Next: re-race the prefill variants that lost at a fresh clock (BM 32 / 128 x 64 dense tiles,
      fewer dequant instructions) after a sustained warm-up, and compare energy per prefill.
      Search online first: Apple GPU DVFS / sustained clock under compute load (M2 Max), energy per FLOP of f16 vs f32
      MMA accumulation on Apple GPUs.
      08:33 warm re-race (WARM_S 6, both arm orders) of the 128 x 64 dense tile at 256 rows: qkv 1.043-1.044 vs
      default 0.952-0.960, qkg 1.045 vs 0.929: loses warm too; the default's warm ratios match the cold ones. Next:
      decode small ops (moe_postnorm3_add_rms 20 us, router 18 us, postnorm_add_rms2 13 us per layer, ~1.5 ms / token).
      08:40 moe.post_hoist adopted (one-row calls: every operand loaded before the first barrier, the two post-norm
      sums in one float2 reduction; bit-identical, 209 MoE tests): ffn 1 151.9 -> 149.8 / 152.1 -> 151.2 us in both arm
      orders. Next: the same for moe_postnorm_add_rms2 (13 us).
      08:41 the same hoist on moe_postnorm_add_rms2: tie in both arm orders (149.9 / 151.8 vs 151.0 / 150.6 us):
      deleted (one barrier-separated phase less to hide). 08:44-08:50 router top k folded into the gate_up grid (one
      dispatch fewer; the top-k dispatch measured at ~6.3 us of the router's 15 us): per simdgroup +12 us, per
      threadgroup (shared, one barrier) +5..8 us at ffn 1 (decode is issue-bound: 704 redundant selections cost more
      than the boundary). Deleted. Next: decode attention (53 us / layer in-graph, 43 % of its byte floor).
      Search online first: llama.cpp kernel_flash_attn_ext_vec (nsg / nwg split, Gemma head 256 / 512), MLX
      sdpa_vector_2pass, FlashDecoding++ (unified max), Apple GPU decode attention write-ups.
      09:06 decode split merge vectorized (counters: 37 % of the hd 512 decode attention): g4agq 1@1023 40.1 -> 37.1
      us, 1@8319 133 -> 129, g4asq 1@383 18.0 -> 17.4 (bit-identical, adopted g4.dec_comb_vec 1). Next: the merge
      folded into the attention kernel for few splits, or fewer / larger global splits now that merging is cheaper.
      09:11 global splits re-raced (45/60, 20/30): the 30..40 rule stays. 09:17 L2 decode 3 / 3 (0.82-0.85, drifted
      round; opening pairs 0.67-0.75). Next: sliding decode attention with interleaved key assignment (key j -> split
      j % S: all threadgroups stream the same rows; MLX sdpa_vector_2pass) and more, lighter splits.
      Search online first: done 09:15 (llama.cpp fa_vec_common.metal, MLX sdpa_vector.h + PRs 4077 / 4596 / 4685,
      FlashInfer decode.cuh).
      09:33 interleaved keys: ties chained + in-graph, deleted. 09:34 L3 re-record launched (decode changes since
      08:08: moe.post_hoist, g4.dec_comb_vec).
      09:43 L3 session 2026-12-20T09-28-15: #1 6 / 6, TTFT 1.27x / TPOT 1.40x vs the best (geomean). Back to L1:
      prefill (TTFT is the larger gap: answer-long 0.925, chat-short 0.885 vs llama.cpp).
      09:44-09:52 router / dense-MLP overlap +3..5 us, down + combine unroll-by-2 +4..5 us: deleted. 10:04 router top
      k in the logits kernel's last threadgroup (moe.router_fuse_topk 1): ffn 1 -1.3 / -3.2 us, bit-identical (220k
      stress calls). Next: the same last-arrival tail for the post-attention norms (after o) and the end-of-layer
      norm (after down + combine).
      Search online first: done 10:00 (MSL 3.2 device-scope fences, CUDA threadFenceReduction sample, Slang issue
      14010 on Metal device barriers).
      10:18 end-of-layer norm (postnorm3) as the last-arrival tail of the dense down + combine grid (4-simdgroup
      replay of its sum order, bit-identical over 5 x 40 calls): ffn 1 148.7 -> 164.9 / 151.2 -> 165.6 us (the
      one 128-thread tail pays one memory latency per column per phase where the own dispatch has 704 threads;
      registers unchanged at 62). A load-batched tail needed 82 GPRs (576 threads / threadgroup for the whole grid):
      not raced, all code deleted. Search online first: done 10:13 (last-block GEMV + norm fusion pattern, epilogue
      norm-fusion write-ups).
      Open (parked): moe.single_max 3 vs the greedy golden. The forward-pass golden (ROUTER_TIE 2e-3) passes with it;
      the E2E greedy test checks only the diverging position's router gap (1e-3), not the earlier rows whose K / V
      feed it. Needed: a teacher-forced per-layer router-gap trace of medium up to token 31 for both settings.
      Search online first: MoE greedy-decode golden tests and flip attribution (vLLM / SGLang MoE tests, llama.cpp KLD).
- [x] G26X.9 tests + docs + diaries + commit (11:05 on e25605b: normal suite 18195 passed / 5295 skipped / 0 failed;
      26B slow tier 16 + 12 passed incl. the forward-pass golden and the E2E greedy tests)
      Search online first: none.

## Gemma 4 31B QAT UD-Q4_K_XL E2E pipeline, Mac GPU (G31E) (user, 2026-12-19 12:35)

Goal (user): `unsloth/gemma-4-31B-it-qat-GGUF/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf` working correctly end to end (chat in, text out) with docs/how-to-port-transformer-model.txt,
passing all tests; little optimization time ("not too slow"; slower than the references is OK for now). Mac GPU only.
Every step follows docs/implementation-instructions.txt (7 steps). Reuses the Llama 3 E2E pipeline (L0-L9).
Forward pass already ported + optimized (Gemma 4 31B port). Shares tokenizer + template with G26E (do them once here).
- [x] G31E.0 plan: read the guide + details doc, a research pass per section, plan doc (12:58: plan doc written;
      design: SPM-BPE tokenizer scheme, manifest kv_groups (sliding ring 2048 + global linear), ring-aware LCP,
      zero-copy constants pointing into the fold's .npy files)
      docs/impl-notes/gemma4-31b-e2e-plan.md, todo items refined
      Search online first: Gemma 4 chat format docs (ai.google.dev), mlx-lm gemma4 support, llama.cpp gemma4 chat template / tool-call issues
- [x] G31E.1 reference artifacts (13:00: models/gemma4/pipeline_reference.py, tests/data/text/gemma4/: 174 tokenizer, 58 template
      (thinking on / off, tools), 3 greedy cases lifted from the float64 forward goldens; the 26B files are identical): pinned tokenizer.json / tokenizer_config / chat template / generation_config (google/gemma-4-31B-it + the GGUF metadata),
      models/gemma4/pipeline_reference.py (reference rendering + token ids + greedy continuation on these GGUF weights),
      goldens in tests/data/text/gemma4-31b/ (fixed date for templates that print one)
      Search online first: HF apply_chat_template for this family, llama.cpp --jinja chat rendering, GGUF tokenizer metadata (tokenizer.ggml.*)
- [x] G31E.2 tokenizer (13:05: SPM BPE scheme, kTokSpm; goldens + 4,000-per-generator fuzz 0 mismatches; encode 1.47 ms
      for 2100 tokens vs HF 2.12, decode 12x faster): Gemma 4 BPE (SentencePiece-style, byte_fallback, " " -> "▁", 262k vocab) from tokenizer.json; encode / decode / streaming detokenization; 0 mismatches vs the HF
      tokenizer on the corpus + edge cases; speed check (not a bottleneck vs HF tokenizers / llama.cpp)
      Search online first: HF tokenizers BPE byte_fallback, llama.cpp llama-vocab.cpp SPM / gemma, sentencepiece BPE mode
- [x] G31E.3 chat template + special tokens (13:08: the C++ Jinja already renders the 31B template like HF on the
      full matrix incl. tools; new: template.thinking -> enable_thinking (--think), ReasoningSplitter (manifest
      "reasoning", result.reasoning, chat shows thoughts dimmed); golden ids through the folder: in .7): render byte-identical to the reference (system / user / assistant,
      multi-turn, thinking on / off (Gemma 4 thinking channel), tool / system turns as the template defines), stop ids from generation_config, raw / no-template mode
      Search online first: Gemma 4 chat_template.jinja (turn markers, thinking), llama.cpp common/chat.cpp gemma handling
- [x] G31E.4 model folder + KV / state (13:20: models/gemma4/export_text.py, 10 MB folder referencing the fold in place ({file, offset, size} constants, from_numpy alias=True), kv_groups + ring-aware prefix reuse; first greedy run = the 65-token golden, 20.3 tok/s, TTFT 332 ms; unit tests ranged constants CPU/GPU + ring reuse + alias; text suite 208 passed): export the text package from the GGUF (opt graph, runtime_options.json),
      KV: 50 sliding layers (ring buffer, window 1024) + 10 global layers (k_eq_v, head 512); chunked prefill, extend on an existing cache, measured memory budget; unit tests
      Search online first: llama.cpp SWA cache (llama-kv-cache-iswa), mlx-lm RotatingKVCache, Gemma 3/4 sliding-window cache notes
- [x] G31E.5 generation loop (13:24: stop / context / cancel / seeded sampling / thinking split tested on the 31B; multi-turn reuse stops at the template's divergence point after <|turn>model\n (the empty thought channel is dropped from history); lokinfer-chat 2 turns thinking on: cached 29 / 47): greedy + sampler set, stop ids / strings, UTF-8-safe streaming, interrupt, multi-turn
      reuse (longest common prefix; sliding ring limits rewind); lokinfer-decode and lokinfer-chat run this model
      Search online first: mlx-lm stream_generate / prompt cache for this family, llama.cpp server slot reuse
- [x] G31E.6 configuration (13:24: e2e_options.json from generation_config (T 1, top-k 64, top-p 0.95), bench = greedy + ignore EOS + thinking off, Mac ctx 8448; --print-config test; bench registry entry moves to .8): models/gemma4/e2e_options.json defaults (thinking off for benchmarks), registry entry, config hash
      Search online first: the model card's recommended sampling settings, generation_config.json
- [x] G31E.7 correctness tests (13:24: 16 tests, all pass in ~3.5 min: greedy goldens short / medium / long (2100 tokens, past the ring) identical to the reference, pipelined == sync, split prefill == cold across the ring, warm == cold + ring invalidation, KL short 1.03e-5 vs torch f16 8.7e-6, long 5.8e-6 vs 6.3e-6, 0 flips; template goldens through the folder; injected fault caught (KL 4.8e-3)) (tests/models/test_gemma4_31b_e2e.py): greedy golden for a short prompt + fixed max
      tokens vs the reference, equivalent paths (pipelined == sync, warm == cold, chunked == unchunked, multi-turn reuse
      == fresh), teacher-forced KL / same-top-token vs the reference (llama.cpp --kl-divergence style), template tests
      Search online first: vLLM log-prob closeness tests, llama.cpp perplexity --kl-divergence, SGLang kl_test_utils
- [x] G31E.8 light performance pass (14:08: recorded on perf/e2e.html, Mac GPU, 2 rounds: lokinfer #1 on 6 / 6 vs llama.cpp b13039 on the same GGUF, TTFT 0.75-0.97x, TPOT 0.68-0.76x; machine state: GPU held at ~970 MHz while 97 % active (docs/benchmarking.md 'is the machine healthy?'), both engines alike; MLX skipped: a converted copy needs ~17 GB, 8.9 GB free): E2E scenarios on perf/e2e.html (Mac GPU) for lokinfer + llama.cpp + MLX on the
      same weights (greedy, warm process, thinking off); one profile for host gaps / easy wins only
      Search online first: llama-bench / llama-cli timings, mlx_lm.generate stats, AIPerf TTFT / TPOT definitions
- [x] G31E.9 wrap-up (14:25: docs/models/gemma4.md E2E section, plan status, E2E diary, details doc; normal Mac suite green: unit 103, lit, pytest 18025 passed / 0 failed in 3 shards ~13 min): docs (docs/models page, details doc, diaries, port plan), normal suite green, commit
      Search online first: none (doc sweep)

## Qwen3.8 27B UD-Q5_K_M E2E pipeline, Mac GPU (Q38E) (user, 2026-12-19 12:35)

Goal (user): `unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q5_K_M.gguf` working correctly end to end (chat in, text out) with docs/how-to-port-transformer-model.txt,
passing all tests; little optimization time ("not too slow"; slower than the references is OK for now). Mac GPU only.
Every step follows docs/implementation-instructions.txt (7 steps). Reuses the Llama 3 E2E pipeline (L0-L9).
Forward pass already ported + optimized (Qwen3.8 port, hybrid attention + Gated DeltaNet).
- [x] Q38E.0 plan (14:12: docs/impl-notes/qwen38-27b-e2e-plan.md: state groups that cannot rewind + one snapshot at the template's divergence point, kTokMarks tokenizer flag, weights in place): read the guide + details doc, a research pass per section, plan doc
      docs/impl-notes/qwen38-27b-e2e-plan.md, todo items refined
      Search online first: Qwen3.8 model card (thinking / non-thinking, sampling), mlx-lm qwen3_next / gated delta support, llama.cpp qwen3.8 issues
- [x] Q38E.1 reference artifacts (14:14: models/qwen38/pipeline_reference.py, tests/data/text/qwen38/: 180 tokenizer, 50 template, 3 greedy cases re-rendered exactly): pinned tokenizer.json / tokenizer_config / chat template / generation_config (Qwen/Qwen3.8-27B + the GGUF metadata),
      models/qwen38/pipeline_reference.py (reference rendering + token ids + greedy continuation on these GGUF weights),
      goldens in tests/data/text/qwen38-27b/ (fixed date for templates that print one)
      Search online first: HF apply_chat_template for this family, llama.cpp --jinja chat rendering, GGUF tokenizer metadata (tokenizer.ggml.*)
- [x] Q38E.2 tokenizer (14:29: kTokMarks (combining marks in letter runs) in both converters + the split; CF NFC fixes: leading U+FEFF kept, Hangul LV + trailing jamo composed; goldens + 4,000-per-generator fuzz 0 mismatches; encode 2.2-2.8x faster than HF): Qwen byte-level BPE (Qwen regex, NFC) from tokenizer.json; encode / decode / streaming detokenization; 0 mismatches vs the HF
      tokenizer on the corpus + edge cases; speed check (not a bottleneck vs HF tokenizers / llama.cpp)
      Search online first: HF tokenizers ByteLevel BPE, llama.cpp unicode regex for qwen2 pre-tokenizer, tiktoken-style merges
- [x] Q38E.3 chat template + special tokens (14:31: the C++ Jinja renders Qwen3.8's chat_template.jinja identical to HF on the full matrix x thinking default / on / off (test_text_jinja qwen38_27b); <think> 248068 / </think> 248069 single ids -> manifest reasoning markers in .4; stop ids 248046, 248044): render byte-identical to the reference (system / user / assistant,
      multi-turn, thinking on / off (<think> blocks, enable_thinking), tool turns as the template defines), stop ids from generation_config, raw / no-template mode
      Search online first: Qwen3.8 chat_template.jinja (enable_thinking, history <think> stripping), llama.cpp common/chat.cpp qwen handling
- [x] Q38E.4 model folder + KV / state (14:37: kv_groups "kind": "state" (conv f16 / ssm f32, reuse only on exact continuation) + one snapshot after <|im_start|>assistant\n (stateReusablePrefix / stateSnapshotPoint, unit tests); models/qwen38/export_text.py, shared models/text_export.py (Gemma re-export byte-identical); folder 31 MB, weights in the fold; first greedy run identical to the 65-token golden, 17.9 tok/s; thinking-on turn 2 restored the snapshot (65 cached) == cold): export the text package from the GGUF (opt graph, runtime_options.json),
      KV for the full-attention layers + the Gated DeltaNet recurrent / conv state (cannot rewind: snapshot at turn ends); chunked prefill, extend on an existing cache, measured memory budget; unit tests
      Search online first: llama.cpp recurrent memory (llama-memory-recurrent / hybrid), mlx-lm ArraysCache for gated delta, vLLM mamba state cache
- [x] Q38E.5 generation loop (14:45: generic loop runs it as is; lokinfer-chat: sampled turns, turn 2 cached 63 / 88, /regen restored the snapshot (86 of 88 cached); vLLM's qwen3 parser keeps the text after </think> as is (a partition), so do we): greedy + sampler set, stop ids / strings, UTF-8-safe streaming, interrupt, multi-turn
      reuse (attention KV prefix + recurrent state snapshots at turn boundaries); lokinfer-decode and lokinfer-chat run this model
      Search online first: mlx-lm stream_generate / prompt cache for this family, llama.cpp server slot reuse
- [x] Q38E.6 configuration (14:44: e2e_options.json from generation_config (T 1.0, top-k 20, top-p 0.95), bench = greedy / no EOS / thinking off, mac-gpu ctx 8448 (--print-config); bench MODEL_NAMES + _Ref adapter, 6 scenarios built (multi-turn cached 1008 / 1059); llama.cpp worker model entry; MLX worker: quantized dirs allowed, a hybrid cache that cannot trim runs cold): models/qwen38/e2e_options.json defaults (thinking off for benchmarks), registry entry, config hash
      Search online first: the model card's recommended sampling settings, generation_config.json
- [x] Q38E.7 correctness tests (14:53: tests/models/test_qwen38_e2e.py 16 / 16 in 2:44: goldens identical (short / medium / long, 2104 tokens = 2 chunks), KL short 1.3e-6 / long 1.4e-5 vs torch f16 5.9e-6 / 1.8e-5, 0 flips; pipelined == sync, split == cold, state rules (continuation / snapshot restore / branch -> 0) == cold, multi-turn off / on == cold, stop / context, seeded sampling, cancel, fault caught (KL 0.72); found + fixed a renderIds user / template boundary bug (all models)) (tests/models/test_qwen38_e2e.py): greedy golden for a short prompt + fixed max
      tokens vs the reference, equivalent paths (pipelined == sync, warm == cold, chunked == unchunked, multi-turn reuse
      == fresh), teacher-forced KL / same-top-token vs the reference (llama.cpp --kl-divergence style), template tests
      Search online first: vLLM log-prob closeness tests, llama.cpp perplexity --kl-divergence, SGLang kl_test_utils
- [x] Q38E.8 light performance pass (15:34: recorded session 2026-12-19T14-53-12: lokinfer #1 on 6 / 6 vs llama.cpp b13039, same GGUF; TTFT 0.64-0.95x, TPOT 0.56-0.65x; GPU held at ~600 MHz for both engines (recorded, not gated); no host gap (E2E = forward-pass speed), so no profile; MLX not recorded: requantized copy, not the same weights): E2E scenarios on perf/e2e.html (Mac GPU) for lokinfer + llama.cpp + MLX on the
      same weights (greedy, warm process, thinking off); one profile for host gaps / easy wins only
      Search online first: llama-bench / llama-cli timings, mlx_lm.generate stats, AIPerf TTFT / TPOT definitions
- [x] Q38E.9 wrap-up (16:14: docs/models/qwen38.md E2E section, details doc (state groups, snapshot, renderIds pitfall), diary, plan status; normal Mac suite green: unit 104 + lit 30 + pytest 3368 / 4490 / 10182 passed, 0 failed; iPhone part not run (user, this session)): docs (docs/models page, details doc, diaries, port plan), normal suite green, commit
      Search online first: none (doc sweep)

## Gemma 4 26B-A4B QAT UD-Q4_K_XL E2E pipeline, Mac GPU (G26E) (user, 2026-12-19 12:35)

Goal (user): `unsloth/gemma-4-26B-A4B-it-qat-GGUF/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` working correctly end to end (chat in, text out) with docs/how-to-port-transformer-model.txt,
passing all tests; little optimization time ("not too slow"; slower than the references is OK for now). Mac GPU only.
Every step follows docs/implementation-instructions.txt (7 steps). Reuses the Llama 3 E2E pipeline (L0-L9).
Forward pass ported + optimized (G26, ongoing). Tokenizer + template come from G31E (same Gemma 4 family): verify, do not redo.
- [x] G26E.0 plan (14:54: docs/impl-notes/gemma4-26b-e2e-plan.md; tokenizer / template / tokenizer_config / generation_config byte-identical to the 31B's; fold, goldens (with router gaps), MLX copy present): read the guide + details doc, a research pass per section, plan doc
      docs/impl-notes/gemma4-26b-e2e-plan.md, todo items refined
      Search online first: Gemma 4 26B-A4B card, mlx-lm gemma4 MoE generate, llama.cpp gemma4 MoE E2E issues
- [x] G26E.1 reference artifacts (14:56: tests/data/text/gemma4/greedy_26b.json from the npz goldens (+ per-position router gaps; min 1.8e-6 short), files_identical_to the 31B pinned in its manifest): pinned tokenizer.json / tokenizer_config / chat template / generation_config (google/gemma-4-26B-A4B-it + the GGUF metadata),
      models/gemma4moe/pipeline_reference.py (reference rendering + token ids + greedy continuation on these GGUF weights),
      goldens in tests/data/text/gemma4-26b/ (fixed date for templates that print one)
      Search online first: HF apply_chat_template for this family, llama.cpp --jinja chat rendering, GGUF tokenizer metadata (tokenizer.ggml.*)
- [x] G26E.2 tokenizer (14:56: the 31B's: test_26b_ships_the_same_tokenizer_files pins the 4 files byte-identical; every Gemma 4 tokenizer golden covers it): reuse the Gemma 4 tokenizer from G31E (check the vocab / merges are identical); encode / decode / streaming detokenization; 0 mismatches vs the HF
      tokenizer on the corpus + edge cases; speed check (not a bottleneck vs HF tokenizers / llama.cpp)
      Search online first: diff of the two checkpoints' tokenizer.json files
- [x] G26E.3 chat template + special tokens (14:56: gemma4_26b in the Jinja-vs-HF matrix x thinking default / on / off: identical): render byte-identical to the reference (system / user / assistant,
      multi-turn, thinking on / off as G31E), stop ids from generation_config, raw / no-template mode
      Search online first: diff of the 26B and 31B chat templates
- [x] G26E.4 model folder + KV / state (15:36: models/gemma4moe/export_text.py over models/text_export.py; token_io / no_head in _build_opt_graph (decode = the T = 1 graph); folder ~10 MB, 39.8 GiB referenced; first greedy run identical to the 65-token golden, 116 tok/s, TTFT 90 ms): export the text package from the GGUF (opt graph, runtime_options.json),
      KV: 25 sliding (ring, window 1024) + 5 global layers (k_eq_v, head 512), as G31E; chunked prefill, extend on an existing cache, measured memory budget; unit tests
      Search online first: same as G31E (sliding ring), MoE-specific memory: expert weights resident
- [x] G26E.5 generation loop (15:37: generic; chat / multi-turn / thinking split / cancel covered by the E2E tests): greedy + sampler set, stop ids / strings, UTF-8-safe streaming, interrupt, multi-turn
      reuse (longest common prefix, as G31E); lokinfer-decode and lokinfer-chat run this model
      Search online first: mlx-lm stream_generate / prompt cache for this family, llama.cpp server slot reuse
- [x] G26E.6 configuration (15:38: e2e_options as the 31B's (same generation_config), ctx 8448; bench MODEL_NAMES + _Ref (shared Gemma 4 adapter), 6 scenarios built; llama.cpp worker entry; MLX models-e2e link (4-bit group 32 = the QAT Q4_0 weights)): models/gemma4moe/e2e_options.json defaults (thinking off for benchmarks), registry entry, config hash
      Search online first: the model card's recommended sampling settings, generation_config.json
- [x] G26E.7 correctness tests (15:37: tests/models/test_gemma4_26b_e2e.py 16 / 16: short / medium identical, long first difference at 17 where we give the f64 argmax (the golden is torch f16's greedy run, which leaves the f64 argmax at 17 and 22: greedy_*.json gen_ids now = the teacher-forced sequence, argmax_f64 kept apart); KL short 8.8e-5 / long 9.4e-4 vs torch f16 9.8e-5 / 1.5e-3, 0 flips; fault caught by the KL gate (O1 alone does not see a one-position RoPE shift on this model)) (tests/models/test_gemma4_26b_e2e.py) (tests/models/test_gemma4_26b_e2e.py): greedy golden for a short prompt + fixed max
      tokens vs the reference, equivalent paths (pipelined == sync, warm == cold, chunked == unchunked, multi-turn reuse
      == fresh), teacher-forced KL / same-top-token vs the reference (llama.cpp --kl-divergence style), template tests
      Search online first: vLLM log-prob closeness tests, llama.cpp perplexity --kl-divergence, SGLang kl_test_utils
- [x] G26E.8 light performance pass (15:58: recorded session 2026-12-19T15-44-35: lokinfer #1 on 6 / 6 vs llama.cpp b13039, same GGUF; TTFT 0.67-0.89x, TPOT 0.69-0.73x; MLX not recorded (15:43 decision: the goal accepts being slower than references; 3 engines = 3 rounds)): E2E scenarios on perf/e2e.html (Mac GPU) for lokinfer + llama.cpp + MLX on the
      same weights (greedy, warm process, thinking off); one profile for host gaps / easy wins only
      Search online first: llama-bench / llama-cli timings, mlx_lm.generate stats, AIPerf TTFT / TPOT definitions
- [x] G26E.9 wrap-up (16:14: docs/models/gemma4-26b.md E2E section, details doc (golden-sequence pitfall, router near-ties, fault gate), diary, plan status; same normal Mac suite run green): docs (docs/models page, details doc, diaries, port plan), normal suite green, commit
      Search online first: none (doc sweep)

## Goals

1. **(user, 2026-11-02) Kokoro-82M and GPT-2 124M: lokinfer #1 in every configuration** (every device × case on
   the dashboard), never regress. Kokoro is the most important model. Guarded by `tests/perf/test_dashboard_goals.py`.
2. **(user, 2026-11-02)** Other v0.0.1 models: within 5-10 % of the best baseline, ideally #1.
3. **(user)** Strictly apples to apples (same model, inputs, work and precision as the baselines).
4. **(user, 2026-11-14)** Qwen GPU always ahead of llama.cpp; GPU is what matters.
5. **(user, 2026-11-19)** Llama 3 Q8_0 and Q4_K_M: "optimize the hell out of this model and beat the fastest
   reference frameworks" (steps 14-15 of how-to-port-model.txt required, both devices).
6. **(user, 2026-12-14)** Gemma 4 31B QAT UD-Q4_K_XL on Mac GPU: "optimize the hell out of this model and beat the
   fastest reference frameworks" (section G4).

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
  - [x] L8.15b prefill attention vs MLX (kernel scorecard): MLX steel_attention was 7-30 % ahead -> ported (f16.attn_steel,
    compile-time aligned kernels) + _sl (separate V buffer, lazy rescale): ahead of MLX on every shape (-16 / -8 / -5 %
    at T 1024 / pos 0 / 2048, level-to-ahead at 4096 / 6144); Mac default bk16_h0_sl
    - Search online first: done 2026-11-30 (MLX steel_attention.h / sdpa dispatch, llama.cpp fa kernels; impl notes
      llama3-mac-long-prefill-research.md); next: beat MLX at 6144 (K/V double-buffer, lazy rescale, exp2 folding)
  - [x] L8.15c decode attention at 16k keys (forward pass decode C=16384 57.1 vs MLX 55.1 ms): race T = 1 at 8k-16k keys
    vs MLX sdpa_vector_2pass; GQA K/V sharing across the 4 q heads, split count per key length
    - Search online first: MLX sdpa_vector.h 2-pass (threadgroup (32, gqa), 64 blocks, TK 4 prefetch), llama.cpp
      kernel_flash_attn_ext_vec (nwg / nsg / C), long-context decode comparisons on M-series (research agent running)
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


- [x] X1 Bug (2026-11-28 14:28: FIXED (agent): not offsets / aliasing: the two 8B 8-bit graphs need 33.5 GB of GPU memory (the basic graph's f16 weight copies were missed: 8.53 + 16.06 + 8.94 GB), above the Mac's 26.8 GB wired limit; Metal still created the buffers and the GPU read zeros. Fix in src/runtime (gpu.cpp gpuWorkingSetCheck + executable.cpp): an over-limit allocation is now an explicit error (LOKINFER_GPU_WORKING_SET_LIMIT_MB overrides; off on iOS), and freed buffers leave the residency set at once (they stayed resident until the next commit). tests/python/test_gpu_working_set.py; tests/python 260 + tests/kernels 6626 passed; 8B 8-bit slow tests 8 passed; docs/impl-notes/bug-x1-large-weights.md)
- CPU items: [todo-lower-priority.md](todo-lower-priority.md)
