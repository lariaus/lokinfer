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
- [x] L8 (closed 2026-11-30 17:00: see docs/impl-notes/llama3-e2e-plan.md "Closing". Earlier status 2026-11-30 00:30. Done: (a) Mac small-T extend attention: rows for T <= 8 + key-split flash for T <= 64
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
  - [x] L8.7 (closed: moved to Open / deferred X-L1) from the recorded sessions: pick the closest cells per device and attack them (research first)
- [x] L9 (2026-11-30: Mac release tier 19 min + runtime fix; iPhone targeted set green; doc sweep done) Release tier on both devices (<= 30 min each), docs (text-pipeline.md, models, benchmarking, correctness),
  diaries, details doc sweep
  - Search online first: none new (re-read the guide + details doc end to end)
  - [x] L9.1 Mac release tier: 19 min, 7975 passed + 1 error in the 8-bit 8B tests (not L code). Fixed the runtime bug it
    exposed (src/runtime/gpu.cpp: a dropped graph's buffers stayed allocated while a command buffer was open; the
    working-set check now finishes open work before refusing). The 8-bit 8B tests then hit a GPU timeout in their
    24.6 GB init under 5.4 GB of swap: rerun after a reboot in the v0.0.3 full test (T)
  - [x] L9.2 iPhone: targeted set (Llama 3 E2E + attention / fused kernel files touched in L) 169 + 96 passed in
    ~3.5 min after fixing a test reference (variant 7 is the default); the full --run-long tier (~2.5 h) is phase A's job
  - [x] L9.3 final doc sweep (details doc, models/llama3.md, diaries, plan closing)
  - [x] L9.4 next: v0.0.3 full test + tag on main (T), then rebase next onto the tag, drop the worktree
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
