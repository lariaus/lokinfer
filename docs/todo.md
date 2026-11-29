# lokinfer — TODO

**Every change here is mirrored the same turn in perf/todo.json** (the dashboard's TODO column at
http://127.0.0.1:8766/: statuses, sub-items, eta, progress = this file's checkboxes of the current phase only).

Legend: `[ ]` todo, `[~]` in progress, `[x]` done. A `[x]` means tested, not just written. **Done items leave this
file** (user, 2026-11-19): the history up to then is in [todo-archive.md](todo-archive.md), older history in git and
docs/worklog.md.

## Status

- **v0.0.2 tagged (2026-11-14, local)**; v0.0.1 published at https://github.com/lariaus/lokinfer.
- Done since v0.0.2 (archive): Qwen3-ASR phase 3 (speech-to-text), Llama 3 f16 / MLX 8-bit / MLX 4-bit ports and the
  Q8_0 GGUF port (E, 2026-11-19) (ahead of the fastest baseline on every dashboard case, Mac + iPhone), prof-lokinfer
  in Rust.
- Done since: Llama 3 Q4_K_M GGUF port (F, 2026-11-28: ahead of llama.cpp on all 16 cases; archive).
- Llama 3 MXFP8 (G) + MXFP4 (H) done 2026-11-28 (iPhone; archive).
- **Now: the Llama 3 E2E pipeline (L), in the `next` worktree.** The v0.0.3 full test (T) is paused (2026-11-29 16:52)
  and resumes on main once L is complete.

## Goals

1. **(user, 2026-11-02) Kokoro-82M and GPT-2 124M: lokinfer #1 in every configuration** (every device × case on
   the dashboard), never regress. Kokoro is the most important model. Guarded by `tests/perf/test_dashboard_goals.py`.
2. **(user, 2026-11-02)** Other v0.0.1 models: within 5-10 % of the best baseline, ideally #1.
3. **(user)** Strictly apples to apples (same model, inputs, work and precision as the baselines).
4. **(user, 2026-11-14)** Qwen GPU always ahead of llama.cpp; GPU is what matters.
5. **(user, 2026-11-19)** Llama 3 Q8_0 and Q4_K_M: "optimize the hell out of this model and beat the fastest
   reference frameworks" (steps 14-15 of how-to-port-model.txt required, both devices).

## Full test + v0.0.3 tag (T) (user, 2026-11-29; method: docs/how-to-full-lokinfer-test.txt, vs v0.0.2)

- [~] T1 Step 1: all tests, Mac + iPhone, release tier (--run-long)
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
- [ ] T6 iPhone release-tier pytest <= 30 min (user: "30m on iPhone should be the max too"; 2026-11-29: 2 h+, 50+ GB
  over USB): per-test traffic log (tests/conftest.py LOKINFER_TEST_TRAFFIC), keep outputs on the phone, upload weights
  once, visible progress
  - Search online first: pytest-xdist / remote-device test sharding, llama.cpp test-backend-ops on device, MLX test
    strategy for iOS; transfer-minimizing test oracles (on-device comparison, checksums)

## Llama 3 E2E pipeline (L) (user, 2026-11-29; NOW, in the `next` worktree; method docs/how-to-port-transformer-model.txt + -details.md; plan docs/impl-notes/llama3-e2e-plan.md)

Goal (user, both): "optimize the hell out of this model and completely explode the fastest reference frameworks, and
surpass yourself" (E2E: TTFT + TPOT on the fixed scenarios + the multi-turn one). L1 = Llama-3.1-8B-Instruct f16 on the
Mac GPU; L2 = Llama-3.2-1B-Instruct f16 on the iPhone GPU (whole pipeline on the phone). v0.0.3 (T) is paused until L
is complete, then resumes on main.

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
- [~] L3 (2026-11-29: sampler (llama.cpp / HF unit tables, chi-square, seeds), stop strings, interrupt, multi-turn
  LCP, lokinfer-chat, pipelined == sync, warm == cold, logits-path == GPU greedy: done; left: O3 prefill-vs-decode
  self-consistency + O5 teacher-forced KL gate (need an all-rows logits graph), tiny model, injected-fault records)
  Correctness breadth: sampler set + chi-square, stop strings, interrupt, multi-turn LCP, lokinfer-chat,
  equivalent-path / self-consistency / teacher-forced gates, tiny model
  - Search online first: llama.cpp tests/test-sampling.cpp, HF test_logits_process.py, vLLM sampler tests +
    check_stop_strings, SGLang kl_test_utils.py, llama.cpp perplexity --kl-divergence
- [~] L4 (2026-11-29: LOAD_PIPELINE / GENERATE / FREE_PIPELINE work on the phone; tests/models/test_llama3_e2e.py
  --device=iphone: 9 passed in 15 s (every 1B golden, equivalences, chat mode); CANCEL (watcher thread, disconnect
  cancels) passes locally + through lokinfer-serve; left: the on-device CANCEL run after the next LokiHost deploy) iPhone on-device pipeline: LOAD_PIPELINE / GENERATE / CANCEL / RESULT in LokiHost, C++ text suite + E2E
  goldens on the phone
  - Search online first: MLX Swift LLMEval / llama.swiftui / ExecuTorch iOS LLaMA demo (on-device loops), iOS
    os_proc_available_memory + jetsam limits for LLM apps
- [~] L5 (2026-11-29: registry, e2e_options.json, precedence + warnings, bench constraints, hash, lokinfer-decode;
  left: lokinfer-chat on the same resolver) Configuration: knob registry, models/llama3/e2e_options.json, precedence + override warning, config hash
  - Search online first: llama.cpp common/arg.cpp (env < CLI), vLLM generation-config handling, mlx-lm defaults
- [~] L6 (2026-11-29: scenarios, harness, dashboard page perf/e2e.html, workers for llama.cpp (Mac + iPhone app),
  MLX (Mac), MLX Swift (iPhone app), Core AI (Mac 1B + iPhone app; the 8B cannot fit Core AI's specialization on 32 GB);
  identical f16 weights verified per engine; iPhone quick session: lokinfer ahead in every cell; left: the recorded
  sessions (iPhone running, Mac 8B queued))
  Benchmarking: scenarios with stored prompts, adapters (lokinfer, llama.cpp F16, MLX / MLX Swift fp16, Core
  AI f16), E2E dashboard page perf/e2e.html
  - Search online first: vLLM benchmarks/serve.py timing, AIPerf metric definitions, MLPerf Client ISL/OSL, mlx_lm
    benchmark.py, llama.cpp examples/simple + chat API, coreai-models InferenceEngine
- [~] L7 (2026-11-29: candidate list + sources in the plan doc; fused hd64 / hd128 decode attention built, A/B
  running; harness levers (settings A/B arms) in place) Easy wins: component benches (tokenizer, sampler, detok) vs the libraries; pipelining, in-graph first-token
  argmax, prefill chunk, KV prealloc, keep-alive across pauses
  - Search online first: mlx-lm async_eval loop, SGLang overlap scheduler, llama.cpp graph reuse, Metal
    MTLSharedEvent latency, tiktoken / bpe crate benchmarks
- [ ] L8 Beat every reference on every scenario, then keep beating ourselves (TTFT + TPOT; 8B Mac, 1B iPhone)
  - Search online first: per experiment (each gets its own targeted search: flash-decoding on Metal, prefill GEMM
    efficiency on M2 Max / A19, MLX sdpa_vector, llama.cpp Metal FA kernels, Core AI internals)
- [ ] L9 Release tier on both devices (<= 30 min each), docs (text-pipeline.md, models, benchmarking, correctness),
  diaries, details doc sweep
  - Search online first: none new (re-read the guide + details doc end to end)

## Test-suite audit (A) (user, 2026-11-29; after T)

Goal (user): "optimize / simplify / drop tests as much as possible": tests keep being added; some are duplicates or
not useful, some do extra work and are too slow. Scope (user): the long tiers (--run-slow / --run-long) only; the
default iPhone suite is fine as it is. Targets: the release tier (--run-long) <= 30 min on the Mac (~32 now) and on the
iPhone (2 h+ on 2026-11-29), never more. Coverage that must stay: every kernel code path, every model's
golden check, the regression guards (goals, dashboard).

- [ ] A1 Measure: per-test durations (Mac + iPhone, `--durations=0`), per-test USB traffic (LOKINFER_TEST_TRAFFIC),
  test counts per file / parametrization (11 k kernel tests: nk 1824, q4 1953, mx 1496, q80 1279, q8 764, fused 647,
  w12 602)
  - Search online first: pytest --durations / pytest-profiling, test-impact analysis, combinatorial (pairwise) test
    reduction for shape sweeps, llama.cpp test-backend-ops case selection, MLX / PyTorch kernel-test sweep sizes
- [ ] A2 Find duplicates / low-value tests: same code path at many near-identical shapes, tests superseded by a newer
  one, basic-vs-opt pairs where an op test already covers the kernel, the same golden run at several tiers
- [ ] A3 Make the expensive ones cheap: share model loads / graph builds across tests (fixtures), compare on the device
  (checksums / max error) instead of pulling full outputs back, smaller shapes that hit the same code paths, move long
  sweeps to --run-long only
- [ ] A4 Drop / merge / re-tier (with a written reason per change in docs/correctness-testing.md), then re-time both
  devices and record the before / after

## Open / deferred items (carried over 2026-11-19)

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
