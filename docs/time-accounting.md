# Where the time goes (iPhone vs Mac)

Measured wall times of everything done on the Qwen3-ASR work, to plan the next experiments (user, 2026-11-06: "how
long everything takes … for the next experiments … measure all that"). Times come from the logs' start / end stamps.
The compact planning table is in [big-models.md](big-models.md) ("How long things take"); the step-by-step history in
[worklog.md](worklog.md).

## Reference: how long each kind of work takes

Wall time from start to "done and verified" (agent working time + machine time), from the 2026-11-06 examples below.
Use it to size the next experiments; a step that grows past ~20–30 min gets split.

| work effort | typical time | example (2026-11-06) |
|---|---|---|
| **iPhone round trip after any native change** (build, deploy, 71 on-device tests) | 4–5 min | 5 deploys |
| **runtime bug, found by measurement → fix → Mac repro → deploy → re-measure** | ~40 min | GPU memory kept after free (residency trim) |
| **small remote-protocol feature** (server message + client + test + docs) | ~15 min | BLOBS message |
| **follow-up compatibility fix** (old server on the phone) | ~10 min + a lost 10 min run | `blobs_query` flag |
| **bench script option** (code + doc) | 5–10 min | `--quick`, `--cool-to` |
| **test-harness change** (code + test update + suite in 2 modes) | ~20 min | conftest mirrors |
| **C++ API + binding + Python use + byte-identical test** | ~20 min | `lkm_split` |
| **build-system bug diagnosed from a test failure** | ~25 min | Debug -O0 shaders (3 wrong guesses first: env, metallib staleness) |
| **flaky-test investigation** | ~20 min | leaked `lokinfer-serve` processes |
| **device-memory bug in the test harness** (guess-and-fix vs measure) | 85 min guessing, 6 min once measured | `LOKINFER_TEST_MEMLOG` |
| **one iPhone baseline batch** (12 long-clip cases, one framework) | 6–8 min run + 10 min cool-down | MLX Swift, llama.cpp Metal |
| **llama.cpp CPU long clips on the iPhone** | 30+ min, hangs / heat-bound | needs a cool phone, alone |
| **re-measure every lokinfer iPhone row** (34 cases, cool per case) | ~40 min incl. deploy | night queue |
| **a full basic-kernel sweep on the Mac** (≤ 300 s, both devices) | ~65 min | 6 + 25.5 + 35 min |
| **basic 1200 s cases, CPU** | ~45 min | 405 s per prefill call |
| **per-kernel profiles, 3 stages × 2 devices** | Mac < 1 min, iPhone ~6 min | |
| **Mac default-tier test suite** (unit + Python + models) | ~4–5 min | |
| **Mac slow tier, everything** (1,533 tests) | ~6 min | Qwen 56 in 1.5 min + the rest in 4.4 min |
| **Mac long tier** (4 Qwen 1200 s tests) | 3 min | |
| **iPhone slow-tier kernel test file** | ~3 min | fused CPU kernels |
| **iPhone fused GPU kernels + Python suite, slow tier** (277 tests) | ~5 min | with the memory-threshold harness (20 min with a reconnect per test) |
| **iPhone Qwen model slow tier** (60 tests) | ~4 min | |
| **kernel timing table, basic vs opt** (25–28 cases, one device) | Mac CPU 2.4 min, iPhone CPU 4.3 min, iPhone GPU 4 min | `bench_f16_fused_gpu.py [--cpu] [--iphone]` |
| **docs sweep after a phase** (5 docs, agent) | ~3 min agent time + review | |
| **todo audit with evidence** (agent) | ~3 min + review | 22 items |
| **updating result tables in the docs** | 5–10 min per table | iPhone comparison table |
| **standalone CPU GEMV microbench round** (1 GB distinct weights, 5–7 variants × 6 alternating rounds) | ~5–20 s run + ~2 min to write a variant | 2026-11-07 decode GEMV |
| **in-model Mac CPU A/B** (decode 2 s + 30 s, 3 alternations, one process per side) | ~1.2 min | 2026-11-07 |
| **Mac CPU record, decode 2 s … 1200 s + e2e 5 … 300 s** | ~7 min (+ the wait for load < 2) | 2026-11-07 |
| **s300 transcript, one CPU pass** | ~45 s | 2026-11-07 |
| **iPhone kernel-constant variant** (setvar + incremental deploy 71/71 + decode profile) | ~1 min (deploy ~15 s) + cool-down; the phone-lock wait behind other agents was 5–16 min per session | 2026-11-07 tasks-per-thread A/B |
| **iPhone CPU decode record, 7 cases, cool per case** | ~12 min (two sessions) | 2026-11-07 |
| **iPhone memory-pressure experiment** (balloon 0 → 3.5 GB, 20 decode steps per point, 2-3 pin modes) | ~2 min GPU, ~5 min CPU (incl. graph load) | 2026-11-07 `pressure_qwen3asr_iphone.py` |
| **small server message + client + test, deployed** (MEMORY pressure fields, PIN_MODEL) | ~10 min code + 1.5 min deploy | 2026-11-07 |
| **new GPU kernel family, first correct version** (Metal 4 tensor-op GEMM: write, Mac debug of 2 toolchain/layout surprises, tests) | ~15 min | 2026-11-07 `f16_tensor.metal` |
| **iPhone fused GPU kernel tests, default tier** (139 + 119 skipped) | 7.6 min | 2026-11-07, incl. ~5 min waiting for the phone lock |
| **Qwen model tests, Mac GPU, slow tier** | ~0.5 min | 2026-11-07 (28 tests) |
| **iPhone fused GPU + rms-GEMM kernel tests, slow tier** (193 + 101 skipped) | 13 min | 2026-11-07, LokiHost relaunched with an env var |
| **iPhone Qwen model tests, slow tier, CPU + GPU** | ~4 min | 2026-11-07 (56 tests) |
| **iPhone in-model `--quick` A/B, 4 GPU cases × 2 sides** (cool to fair, <= 60 s per case) | ~7 min | 2026-11-07 tile / steel A/B |
| **waiting for the shared phone lock** (3 agents, <= 15 min sessions) | 3–15 min per session | 2026-11-07 evening |
| **profiler analysis feature** (pure Python: columns, summary, tests on fixtures, HTML report) | 5–10 min | 2026-11-09 speed-of-light columns |
| **porting a ~3 kLOC Python tool to Rust with byte-identical output** (2 parallel agents for the big modules + main thread; parity checked on real data) | ~1 h | 2026-11-18 prof-lokinfer |
| **parity sweep: re-running an analysis over every recorded run** (775 runs, both implementations) | ~70 s | 2026-11-18 |
| **runtime option plumbing across C++ / Python / remote / config file + tests** | ~10 min | 2026-11-09 `RuntimeOptions::settings` |
| **non-perturbing runtime measurement tool** (Metal feedback times + CLI + test) | ~3 min | 2026-11-09 `prof-lokinfer overhead` |
| **runtime A/B, alternating in one process** (2–4 variants × 4–10 rounds) | 30 s–1 min per model | 2026-11-09 commit growth |
| **new GPU kernel family from a microbench, first correct version** ([N, K] GEMVs, w12 GEMVs) | 5–7 min code + 1 test-fix round | 2026-11-09 |
| **GPU microbench (standalone .mm, 28 distinct weights per shape)** | ~2 min to write, 7–60 s to run | 2026-11-09 GEMV layout, w12 |
| **Mac default test tier** (unit + Python + kernels + models + e2e + perf) | 5.3 min | 2026-11-09 (1571 tests) |
| **Qwen model tests, Mac, default tier, 3 variants** | 26 s | 2026-11-09 |
| **one-time weight conversion** (2–2.6 GB written) | 9–13 s | 2026-11-09 fold_nk / fold_w12 |
| **lost: GPU shared with another heavy process** (timing impossible) | 30+ min (do non-timing work) | 2026-11-09 the crawler |
| **e2e A/B across processes** (2 formats x 3-6 alternating pairs, --quick) | Mac ~1.5 min, iPhone ~2 min | 2026-11-09 kn vs w12 |
| **iPhone GPU dashboard record, prefill + decode + e2e <= 300 s (18 cases)** | ~6.5 min | 2026-11-09 20:53–20:59 |
| **iPhone deploy (incremental, new kernels)** | ~22 s (+ Catch2 on device) | 2026-11-09 21:08 |
| **new op pair end to end** (2 Metal kernels + host + rules + tests + model fold + model tests + A/B on 2 devices) | ~7 min | 2026-11-09 w12 LM head / embedding |
| **multi-entry graphs, Python side + init CSE + lit / Python tests + docs** | ~12 min (one free-ordering bug) | 2026-11-09 |
| **kernel experiment, in-model verdict** (edit + kernel tests + alternating A/B via tune or rebuilds) | 3–10 min | 2026-11-10: ~12 experiments, 4 kept |
| **new tensor-op kernel for the iPhone, first correct + measured** (write, deploy, device tests, A/B, model tests) | ~15 min of phone time | 2026-11-10 tensor-op attention |
| **lost: the deploy watchdog relaunching the app on the user's phone after it was taken back** | user disruption | kill the watchdog with the flag (now automatic) |
| **lost: a dashboard record on battery / during my own build** | ~6 min + 14 rows to redo on AC | sustained GPU load on battery runs ~30 % slow; never build during a record |
| **autotuning infrastructure** (rules in C++, Python package: spaces / runners / strategies / pruning / budget / rule synthesis / store, CLI, tests, doc) | ~1.5 h | 2026-11-11 |
| **op-workload sweep** (8-11 shapes x 2-7 choices) | Mac 0.5-6 min, iPhone ~2 min | 2026-11-11 w12 path, attention variants |
| **whole-model explicit tune** (3-5 configs, one case) | 1-3 min Mac | 2026-11-11 |
| **thorough local search** (7 settings, whole model, Mac) | ~4 min (ended early) + a 2-min explicit confirm | 2026-11-11 decode: chased noise, fixed |
| **kernel-variant family from a design note** (template knobs, 11 variants, tests, setting, op workload) | ~25 min | 2026-11-11 lko_flash2 |
| **bound -> two implementations -> verdict** (timing-only switch, producer / consumer op pair, tests, 4 A/B rounds) | ~45 min | 2026-11-11 rmsnorm sums of squares: no gain |
| **Mac GPU Qwen dashboard record, all 30 cases** | ~22 min (e2e 1200 s / 30 min ~10 of it) | 2026-11-11 (daytime: noisy, to redo) |
| **Mac full tier** (unit + lit + pytest 2425) | 5.4-5.8 min | 2026-11-11 |
| **Qwen long tier, Mac GPU** (60 tests) | 2 min | 2026-11-11 |
| **lost: a daytime dashboard record** (load 2.3-4.1, display + aerial wallpaper) | ~25 min + rows to redo at night | perfdb now keeps quiet rows over slower busy ones |
| **lost: iPhone app suspended mid-session** (no request reaches LokiHost) | 10 min hung run, then background retries | ping the executor (cheap RPC) before a long phone run |
| **beat a baseline engine on one device, all cases** (diagnose, microbench vs their kernels, ports, re-tunes, record both engines, docs) | Mac ~2.5 h (I4.48), iPhone ~2.9 h (I4.50) | 2026-11-13 18:25–21:00, 22:45–01:28 |
| **runtime anomaly found by command-buffer timestamps** (per-call dump, probes, CB_TIMES, A/B, default) | 51 min, most of it on memory hypotheses before CB_TIMES | 2026-11-14 iPhone early commit |
| **record all 25 iPhone GPU Qwen rows, cooled 8 s per case, golden e2e** | ~10 min | 2026-11-14 01:15–01:25 |
| **one settings experiment on the iPhone with no gain** (setting + tests + deploy + process-per-variant A/B + diary) | ~6–12 min | 2026-11-14 I4.52 (2 in 12 min) |
| **a closed-source whole-model baseline, end to end** (export, 1-layer + full checks vs torch, placement trace, timing sweep, rows, docs) | Core AI Mac ~45 min, Core ML Mac ~25 min, iPhone harness app + runs ~1 h | 2026-11-14 I4.60 |
| **kernel-level comparison vs a closed library** (Swift harness, cold weights, error check) | ~30 min first version, ~5 min per new variant | 2026-11-14 mps_vs_ours.swift |
| **GPU counters of a competitor's kernel next to ours** (their loop under xctrace + prof summarize) | ~15 min | 2026-11-14 MLX attention |
| **compile-time kernel variant A/B** (second metallib via altlib.sh + LOKINFER_METALLIB, one process per variant) | ~5 min setup + the A/B | 2026-11-14 lko_flash, fast exp2 |
| **lost: deploys failing on "device locked"** (idle tunnel + another paired iPhone; wrongly assumed a lock) | ~25 min | pin the UDID, wake the tunnel, diagnose instead of waiting |
| **20 GB model, Level 2 balanced round** (ours / ref / ref / ours, one process each, 3-5 cases) | 12-16 min | 2026-12-18 Qwen3.8 27B record (load ~30 s + prefill to C=16384 per process) |
| **L1 guard race, 12 GEMV cells** (CHAIN 48, one process per cell) | ~4 min | 2026-12-18 Qwen3.8 q5k / q6k M = 1 |
| **order-balanced L1 race, 2 arms x 2 orders, one cell** (CHAIN 48, cool-down before each) | ~4 min | 2026-12-19 Qwen3.8 q5k v32s |
| **sustained decode A/B, 2 cooled pairs** (prof_qwen38_decode --series 150 --tail 100) | ~8 min | 2026-12-19 Qwen3.8 C=1024 |
| **E2E port of a model whose forward pass exists, new pipeline features** (tokenizer scheme, template, KV kind, tests, record) | ~1.5-2 h incl. a ~40 min record | 2026-12-19 Gemma 4 31B (G31E), Qwen3.8 27B (Q38E: recurrent-state snapshot) |
| **E2E port of a sibling model** (same tokenizer / template, forward pass exists) | ~40 min incl. a ~12 min record | 2026-12-19 Gemma 4 26B-A4B (G26E) |
| **lost: re-running an experiment the diary already rejected** (summary dropped it) | ~75 min | grep the diary for the variant name first |

## 2026-11-06 (afternoon → night)

### iPhone

| step | wall time | notes |
|---|---|---|
| `scripts/ios_deploy.sh` (iOS build, install, 71 on-device unit tests, relaunch) | ~4–5 min | 5 deploys today ≈ 22 min |
| lokinfer CPU e2e 300 s (3 passes) | 6.7 min | hot phone: 113.6 s per pass |
| lokinfer GPU e2e 300 s (fresh LokiHost) | 6.3 min | 46.9 s per pass |
| llama.cpp Metal long clips (12 cases incl. verify s300) | 6.4 min | + ~1 min install / data copy |
| MLX Swift long clips (12 cases) | 6 min | after a 10 min idle cool-down |
| llama.cpp CPU long clips, 1st attempt | ~9 min **lost** | hung mid-encode on a hot phone |
| llama.cpp CPU long clips, 2nd attempt (11 of 12 cases) | 32 min | stopped in e2e 300 s: ~9 min per call hot |
| CPU fused-kernel tests, slow tier (108) | 2.9 min | |
| lokinfer GPU long cases, attempt 1 | ~5 min | stopped when the app was closed on the phone (4 rows kept) |
| lokinfer GPU long cases, attempt 2 | ~10 min **lost** | 10 min cool-down, then my client bug (BLOBS mode 3 sent to an older server) |
| lokinfer GPU long cases, attempt 3 (6 cases) | 15 min | incl. the waits for "nominal" |
| per-kernel profiles (6 runs, CPU + GPU) | ~6 min | |
| lokinfer CPU re-measure while hot (20 of 24) | ~12 min + 10 min cool **superseded** | still "serious" after 10 min idle on the charger; replaced at night |
| phone unavailable (user) | 18:05 → 21:39 | Mac-only work |
| **night**: deploy | 4 min | |
| **night**: all lokinfer rows from "nominal" (CPU 24 cases, GPU 10) | 36 min | B1 decode 1 min, B2 prefill 5, B3 enc + e2e 5/30 s 2, B4 e2e 111/300 s 11, B5 GPU 17 |
| **night**: GPU kernel bench (25 cases, basic vs opt) | 4 min | |
| **night**: idle cool-down before llama.cpp CPU | 10 min | |
| **night**: llama.cpp CPU e2e 300 s (verify + 1 warm-up + 3 runs) | 26 min | 3.4 min verify, ~3.7 min per call, one 9.4 min throttled call |
| **night**: push Kokoro / other baseline data (~2.9 GB) | 2 min | |
| **night**: final deploy | < 1 min | nothing rebuilt |
| **night**: CPU kernel table, Mac (28 cases) | 2.4 min | `bench_f16_fused_gpu.py --cpu` |
| **night**: CPU kernel table, iPhone (25 cases) | 4.3 min | started at "nominal", no wait |
| **night**: `lokinfer basic` iPhone GPU (14 cases ≤ 30 s) | 12.5 min | incl. 62 s first load (basic weights uploaded) |
| **night**: `lokinfer basic` iPhone CPU (14 cases ≤ 30 s) | 17 min | prefill 30 s 8.3 s per call |

### Mac

| step | wall time | notes |
|---|---|---|
| GPU memory leak repro (local server, load + prefill + reconnects) | ~1 min per run | 4 runs |
| Kokoro CPU + GPU re-time (16 cases × 2 devices × 2 sweeps) | 7 min | + 1 min isolated re-check |
| per-kernel profiles (6 runs, CPU + GPU, 30 s clip) | < 1 min | |
| `lokinfer basic` ≤ 30 s (28 rows, both devices) | 6 min | |
| `lokinfer basic` 60–300 s, CPU (11 rows) | 25.5 min | e2e 300 s: 172 s per call |
| `lokinfer basic` 60–300 s, GPU (11 rows) | 35 min | e2e 300 s: 380 s per call (attention not key-split) |
| `lokinfer basic` 1200 s, GPU | 3.5 min, then fails | GPU watchdog (one > 10 s dispatch) |
| `lokinfer basic` 1200 s, CPU (3 rows) | 42 min | prefill 1200 s: 405 s per call × 4 |
| basic s300 divergence check (one transcription) | ~4 min | |
| test suites: Python non-model (1,322) | 60–77 s | |
| test suites: models + e2e + perf default tier (147) | 2:15–2:32 | Qwen default tier alone: 8 s |
| test suites: `--device=serve` (python + fused kernels, 314) | 65–90 s | |
| `--quick` bench, 3 Mac GPU cases | 8.5 s | vs minutes with the full protocol |
| full CMake rebuild after the shader-flag change | ~1–2 min | incremental `lokinfer-serve`: ~20 s |

### Night 2026-11-06 21:39 → 2026-11-07 01:35 (autonomous, phone available)

| block | time | what |
|---|---|---|
| lokinfer iPhone rows re-measured cool (34 cases) | 40 min | incl. deploy |
| iPhone kernel bench rows (GPU) + CPU kernel tables (Mac + iPhone) | 11 min | |
| llama.cpp CPU e2e 300 s + data push + redeploy | 28 min | incl. 10 min cool-down |
| `lokinfer basic` on the iPhone (28 cases ≤ 30 s) | 30 min | |
| Mac slow + long tiers | 9 min | all green |
| `--device=iphone` harness memory bug (4 fix attempts) | 85 min | found by measuring in 6 min |
| full default-tier suite through the phone + the Kokoro SNR finding | 32 min | 1364 passed, 1 failed (Kokoro app47m, for the user) |
| docs / logs / tables in between | ~25 min | overlapped with runs |

Where the phone time went tonight: ~3.4 h busy of 3.9 h (deploys < 1 min each when incremental; cool-downs ~20 min;
the rest measurements and tests). Mac: benches / tests ~1.5 h, the rest editing, analysis and docs alongside the
phone runs.

### Lost / duplicated time

| what | time | lesson |
|---|---|---|
| orphaned pre-restart Claude Code session doing the same work in parallel | ~1 h (duplicate load, one wrong todo edit) | check for orphans after a restart |
| leaked `lokinfer-serve` processes → test timeouts | ~20 min debugging | fixtures kill the server in `finally` |
| monitors / waiters matching their own command line (`pgrep -f`) | 3 stale watchers | `pgrep -f "[p]attern"` or wait on a PID |
| hot-phone measurements later superseded | ~45 min of phone time | cool before every case (`--cool-to`), time off the charger |
| llama.cpp CPU hang + hot e2e 300 s | ~40 min | run the long baseline cases alone on a cool phone |
| network outage, 2026-11-07 07:55–15:09 (API unreachable; 3 agents stopped mid-task) | 7 h 14 min | resume agents from their transcripts; check locks / half-applied edits first |
| `--device=iphone` session crashes from accumulated models (night, 23:51–01:15) | ~85 min of runs + fixes | 4 attempts: reconnect per test (works, 5.7× slower), memory-threshold reconnect (freed a fixture's state), FREE_MODEL by weakref (temporaries' ids lost), FREE_MODEL by id (works, same speed). Measure first: `LOKINFER_TEST_MEMLOG=1` found the cause in 6 min |

## 2026-11-07 (perf + memory with 3 parallel agents, finishing phase 1)

| block | time | notes |
|---|---|---|
| 3 agents, Mac-side work (07:44 → ~15:50) | ~1.5 h of work + a 7 h 14 min network outage (07:55–15:09) | GPU GEMM, CPU decode GEMV, memory pressure, in parallel by file area |
| phone taken (15:32 → 18:46), Mac-only | ~3 h 15 min | agents finished Mac-side parts; coordinator made the unvalidated tensor GEMM opt-in |
| phone validation, first try (18:46 → 19:17) | 31 min, then the phone dropped ("unavailable") until ~21:10 | kernel slow tier with tensor ops passed; CPU kernels validated |
| phone validation + sweeps + recording (21:10 → ~22:55) | ~1 h 45 min of phone time, 3 agents sharing it through the lock | tensor GEMM default (+ "_nax" ~2×), CPU settings sweep (3 deploys), memory A/B + table, GPU / CPU rows recorded cool |
| close phase 1 (status lines, comparison, final Mac tier) | ~10 min | |

Lessons: phone time is the bottleneck when 3 agents share it (lock queueing up to ~14 min per session); agents' first
worklog entries had future end times until told to log only after a step ends; an unvalidated kernel must not become
a device default (made opt-in until the phone tests passed).

## 2026-11-13 evening → 2026-11-14 night (beat llama.cpp / MLX Swift on every Qwen GPU case)

| block | time | notes |
|---|---|---|
| Mac GPU vs llama.cpp (I4.48): A/B, graph dump, GEMV / mul_mm microbenches, ks GEMVs, pruning, cool-down protocol, record both engines | 18:25 → 21:00, ~2.6 h | every Mac case ahead at 20:45 |
| Mac re-tunes + LM head + fused prologue + I4.49 memory fix + tests | 21:00 → 22:13, ~1.2 h | small wins each (-1..-4 %) |
| re-record + method doc + reusable tools | 22:13 → 22:45, 32 min | beating-llama-cpp.md |
| iPhone (I4.50): full results check, iPhone A/B tool, decode defaults, greedy loop, MLX thin-GEMM port (agent) | 22:45 → ~23:55, ~70 min | end time approximate |
| iPhone decode anomaly → early commit 16 | 00:00 → 00:51, 51 min | CB_TIMES found it; memory hypotheses first |
| early-commit sweep, NE 4 A/B, record 25 rows, docs, tests | 00:51 → 01:28, 37 min | I4.50 done, 25 / 25 ahead |
| I4.52 margin attempts (rms GEMV 2 rows, decode nsg 4) | 01:28 → 01:40, 12 min | no gain |

Lessons: check the runtime (command-buffer gaps, harness loop) before kernel work: the single biggest iPhone decode
win was a setting found in one probe once the right tool (CB_TIMES) was used; check the full results page, not the
dashboard subset; hand-typed times in docs ran 10–25 min ahead three times (take every time from `date` or measured_at).

| **full pre-tag test** (user's how-to-full-lokinfer-test.txt: all tests Mac + iPhone, Kokoro E2E, re-measure stale lokinfer rows on both devices in parallel, regression check vs the tag) | ~3 h 50 min wall (17:21–21:09), of which step 3 ~2 h 50 | 2026-11-14; costly parts: Qwen CPU cases > 300 s (removed after), Qwen basic rows, iPhone cool-down waits, one 15 min phone stall |

## 2026-11-15 → 2026-11-16 (Llama 3 f16 port: 8B Mac GPU, 1B iPhone GPU, beat the fastest)

| block | time | notes |
|---|---|---|
| L0-L5, L7-L10: plan, reference, goldens (1B + 8B), basic + optimized graphs, new RoPE ops, model tests | 15:55 → 17:35, ~1.7 h | reusing Qwen's LM kernels: most of the port was wiring + 2 small ops; 8B goldens ~15 min |
| L6 baselines 8B Mac (llama.cpp, MLX, torch MPS) + L12 bimodal decode (early commit) | inside the block above | the decode fix was a runtime setting found by command-buffer timing |
| L6 iPhone baselines (llama.cpp, MLX Swift), L8 logit bounds, few-row MMA GEMM (research + kernel + tests), certified head on the iPhone | 17:45 → 18:15 + earlier, ~1 h | prefill 16 69 -> 44 ms in one research-led kernel |
| Core AI baseline (exporter wrapper, harness, Mac + iPhone, verify) | 09:36 → 10:20 + 19:50 → 20:45, ~1.6 h | ~40 % of it lost to memory: per-entry-point and per-shape weight copies thrashing the 32 GB Mac |
| prefill 512 "regression" | ~21:40 → 23:00, ~1.3 h | not real: the ~1 s case depended on the GPU's thermal start state; found with interleaved rounds + powermetrics; 30 s idle protocol |
| forgetmenot setup (rule, gate, tests) | ~21:35 → 22:00 | the gate blocked me once at 23:00 (python gated too: edit TODO files with the editor) |

Lessons: a port that reuses an existing model's kernels is mostly baselines and measurement work; budget more for
baselines (Core AI alone ~1.6 h) than for the graph. For the fastest-engine comparison, measure all top candidates
first (Core AI was skipped and had to be added late). Treat any ~1 s case where engines are within ~15 % as noise
until it is measured interleaved with long idles. Big models on a 32 GB Mac: watch the page-out rate, not swap.

## 2026-11-17 (Llama 3 8-bit port: 8B Mac GPU, 3B iPhone GPU; f16 port closed)

| block | time | notes |
|---|---|---|
| B0-B10: format study, float64 reference + goldens (8B 15 min, 3B 12 min), basic + opt graphs, q8 GEMV / dequant GEMM / embedding / head kernels, tests | 09:05 → 09:50, ~45 min | the f16 graph and the w12 op family were the template; Mac baselines (llama.cpp Q8_0 conversion + MLX) ran meanwhile |
| B11 Mac: dequant-in-loader GEMM, few-row MMA, tile tune, 4 loader / tile / split-K / SwiGLU experiments | 09:50 → 11:30, ~1.7 h | wins: few-row MMA (prefill 16 155 -> 40), split SwiGLU (prefill 128 ahead); 4 tries without a win; ~1 ms run-to-run decode noise all day |
| iPhone: 3B goldens, GGUF, 2 baseline harnesses, tensor-op q8 GEMM, split SwiGLU, full-GQA attention | 11:30 → 12:55, ~1.4 h | the structural finds came from profiles (fused SwiGLU tensor kernel 5.7 TF/s; attention at 60 GB/s = G = 1) |
| B12 certified 8-bit head (study, kernels, tables, tests, A/B) | 12:58 → 13:35, ~40 min | -2.7 % iPhone decode; a test re-loading the weights (3 copies -> GPU timeout) cost ~10 min |
| f16 port leftovers: Core AI iPhone re-time, L15 (fork agent: thin tensor GEMM without K split), L16 | 09:48 → 10:50 in parallel | the fork edited the main tree first ("worktree" isolation was the session's repo) |
| forgetmenot interruptions (another project's config applied to this session; fixed with FMN_PROJECT) | ~10:59 → 11:16 | |

Lessons: on a quantized port the iPhone needs its own kernel path (tensor ops), not the Mac's; read each model's head
counts against the kernels' assumptions (G = 1 for 3-head groups); confirm decode A/Bs in separate processes.

### Llama 3 4-bit port (2026-11-18, 11:15 → 16:45; Mac + iPhone until 13:05, Mac only after)

| block | time | notes |
|---|---|---|
| C0-C10: format study, reference (= mx.dequantize bit for bit), goldens (3B 9 min, 8B 19 min), BITS = 4 on every q8 kernel + *_q4_opt ops + tests | 11:15 → 11:55, ~40 min | the 8-bit kernels took a BITS parameter: op tests passed at the first run on both devices |
| C6 baselines: Q4_0 GGUFs, iPhone llama.cpp + MLX Swift, Mac MLX + llama.cpp, Core AI 8B 4-bit export + run | 11:30 → 14:35 in parallel | iPhone runs first died (signal 9) to the LokiHost watchdog (~10 min) |
| C11-C12 iPhone: GEMV shapes, dense head + argmax, tensor half dequant, 2 tile restructurings (both slower) | 12:00 → 13:05 | the phone was taken back mid-work |
| C11-C15 Mac: GEMV bytes-in-flight (4x4, v32 4x2), half-dequant few-row, RoPE in the attention prologue, split rules, interleaved rounds | 12:00 → 16:30 | ~45 % of the time went to measurement under a shared, bimodal GPU; microbenches (op alone, 16 distinct weights) made ranking possible |
| a full slow test_llama3.py run (other models' 16 + 8.5 GB) swapped the Mac | ~16:28 → 16:35 | never run other models' big suites during a port |

Lessons: re-tune bytes in flight per lane when the bits per weight change; a "fewer bytes" trick (certified head)
can invert at lower precision; on a shared Mac rank kernels on op microbenches and settle cases with interleaved rounds.

### Llama 3 Q8_0 GGUF port (2026-11-19, 10:40 → 12:15; Mac + iPhone)

| block | time | notes |
|---|---|---|
| E0-E5: todo cleanup + plan, GGUF reader, reference (= llama.cpp's text), byte-identity check vs our old Q8_0 GGUFs, goldens (3B 9 min, 8B 15 min, background) | 10:40 → 11:00 | a research agent read llama.cpp / MLX meanwhile |
| E10: BITS 80 on every q8 kernel + host + ops + settings + tests | 10:55 → 11:10 | 627 op tests passed on both devices at the first full run |
| E7 / E8: fold (repack + un-permute), basic views, model tests (8 passed) | 11:10 → 11:22 | |
| E6: MLX checkpoints converted from the GGUF, MLX / MLX main (Mac), MLX Swift main (iPhone); llama.cpp rows carried over | 11:15 → 11:35 | the identical files saved a full llama.cpp re-baseline (~1 h) |
| E11-E12 iPhone: few-row tensor GEMV (1 indexing bug), 7 + 3 option A/Bs, decode head / GEMV shapes | 11:25 → 12:05 | |
| two contaminated Mac runs + the clean re-runs, 3 interleaved decode rounds (20 min) | 11:25 → 12:05 | a research agent's 8B numpy scan, then the iPhone bench's Mac-side work |
| E13-E14: recording, main page, results-page meta fix, prof-lokinfer SOL check | 12:00 → 12:10 | |

Lessons: check whether a "new" file is byte-identical to one already benchmarked before re-running baselines; a
format that maps onto an existing kernel family (Q8_0 = signed int8, scale only) is a template parameter, not a port;
never run a big-model iPhone bench or a multi-GB checkpoint scan next to a Mac timing run.


### Llama 3 Q4_K_M GGUF port (F), 2026-11-19 / 2026-11-28

| Step | Wall time | Notes |
|---|---|---|
| F0-F10: study, reference, goldens, planar repack, BITS 41 / 61 kernels + tests | 2026-11-19 12:20 → 14:25 (~2 h) | goldens 3B 9 min / 8B 15 min |
| iPhone chain deadlock on the macbench lock | ~2 h lost (11-19) | fixed in ios_deploy.sh |
| F11 Mac decode: profile, timing stub, fold v2, v32 GEMV, masked Q6_K | 2026-11-28 13:00 → 13:30 | -33 % decode |
| fused decode qkv, head shape, research agents (3), X1 bug agent | 13:30 → 14:00 | in parallel |
| iPhone launch failures (detached chains), popup loop, tunnel drops | ~45 min lost | root-caused, rules saved |
| certified q6h head (agent) + Mac regression fix | 14:30 → 15:00 | iPhone -0.5 ms |
| iPhone comparison protocol (7x slower than the Mac) | ~30 min lost | lokinfer-only runs vs recorded baselines, thermal gate |

Lessons: on the iPhone, measure only lokinfer against recorded baseline rows (baselines don't change), gate on the
phone's thermal state, never detach phone chains, and restart the host after killing a client; on the Mac a timing
stub of the metadata decode found a third of the decode step in one profile.

### Llama 3 MXFP8 / MXFP4 ports (G, H), 2026-11-28

| Step | Wall time | Notes |
|---|---|---|
| G0-G6: plan, format study (2 research agents), conversion, reference, goldens, MLX Swift + llama.cpp baselines | 16:00 -> 16:33 | Mac crash at 16:10; HF Xet stall (local bf16 used) |
| G7-G10: fold + graph (me) in parallel with the BITS 88 / 84 kernel family (agent) | 16:15 -> 16:38 | 511 kernel tests first try |
| G11-G15 / H11-H15: few-row GEMV, staged GEMM, shape / rms tunes, cool re-records | 16:43 -> 17:30 | phone heat gated every record (nominal) |

Lessons: a new quantized format is a template value on an existing kernel family (all of its per-path wins carry
over); a second agent on the kernels while I wire the model cut the port to ~1.5 h; agents must keep every saved
state compiling (a half-saved kernel broke the shared build that phone benches rebuild).

### Llama 3 E2E pipeline (L), 2026-11-29 / 30 (in progress)

| Step | Wall time | Notes |
|---|---|---|
| L0-L5: plan, references, tokenizer + Jinja + pipeline + CLIs, correctness gates, iPhone messages, config | 2026-11-29 day | 5 research agents in parallel; tokenizer 0 mismatches vs HF |
| L6: harness + 4 baseline engines (agents) + quick sessions | ~6 h | the Mac slept from ~20:00 (DarkWake thermal) until caffeinate -dimsu |
| L8: iPhone attention variants (research agent 7 min, build 30 min, device tests + A/B 10 min) | ~1 h | variant 7: -2.6 % prompt-xl TTFT |
| L8: Mac small-T attention (microbench 10 min, two paths + tests 50 min, in-model A/Bs 30 min) | ~1.5 h | warm TTFT 8B -19..-34 % |
| harness fixes (CoreDevice name retry, --lk-settings, SIGTERM daemons) | ~30 min | three earlier A/Bs void |
| E2E page rebuilt on results.html's code (agent + user-driven fixes) | ~1 h | should have started from results.html |
| Mac decode energy (research, E1, cool / hot sweeps) -> ks8x2 | ~3 h incl. a 12 h battery sleep | judge by J / token |
| Mac long prefill (research x2, power traces, 6 setting / tile A/Bs) | ~2.5 h | tied with MLX: at the roof |
| L9 release tiers + runtime GPU-release fix | ~1 h | iPhone full tier ~2.5 h: phase A |

Lessons: microbench extend shapes early; phone test steps load the Mac CPU (never under a Mac recording); log the
effective settings of every A/B arm.
- 2026-12-03..06 · MLX removal + re-earning Mac 8B levels 1-3 (own kernels): ~3.5 days wall time; ~1 day of it lost to
  measurement artefacts (laptop sleep on battery, run drift, WindowServer intervals in traces, disk full from ktrace).

### Qwen3-ASR E2E audio pipeline (S), 2026-12-08 -> 12-12

| Step | Wall time | Notes |
|---|---|---|
| S0-S9: plan, reference, front end, pipeline, CLI, tests, config, benchmarks, real time, VoiceDictation | 2026-12-08 -> 12-09 (~1.5 days) | the features came in under their estimates (S2 4 h vs 6, S3 2.5 h vs 10) |
| S10 Mac L1 (792 cells) | 2026-12-09 -> 12-10 morning | the throughput rebuild (one xctrace per sweep, pipelined processes) made full sweeps practical |
| S11 Mac L2 (42 cells) | ~1.5 h | ~1 h lost to a throttled / unhealthy Mac (GPU duty-cycling, 15 GB swap) |
| S12 Mac L3 | ~4.5 h | per-card cooled record; clip-20min throttled all afternoon |
| S10 iPhone L1 (775 cells) | 2026-12-10 18:35 -> 12-11 23:05 (~1.2 days incl. pauses) | 2.6 cells / h at the slowest stretch; the user wanted ~20x: parallel fixes, batched deploys, phone never idle |
| S11 iPhone L2 (38 cells) | ~2.5 h | 4 runs; the phone's disk filled (Core AI scratch) |
| S12 iPhone L3 | 47 min record + ~10 min setup | 7 h paused while the user had the phone; ~25 min idle afterwards waiting for a verdict |

Lessons:
- On the phone the time goes to deploys and thermal waits, not to kernel code. Batch deploys, and generate the race
  inputs on the phone.
- Never wait idle for a verdict. Start the next step as soon as a record lands.

### iPhone Llama-3.2-1B f16 decode megakernel (K), 2026-12-13 07:05 -> 12-14 ~07:45

| Step | Wall time | Notes |
|---|---|---|
| K0 research + docs + plan | ~1 h | two research agents, docs/megakernels/ |
| K1 infrastructure | ~3 h | incl. ~1 h paused while the user had the phone |
| K2 A20 Pro measurements | ~1 h | barrier ~= dispatch, GEMVs already at the DRAM ceiling |
| K3 task bodies + validator | ~1.5 h | bit for bit with the graph |
| K4 first full step | ~3 h | correct, x0.50-0.53 of the graph |
| K6 v1-v15 optimization versions | ~13 h (overnight) | v1 x0.94 -> v12 x1.002-1.009; v4 / v6 / v7 / v14 / v15 dropped |
| K5 forward-pass + E2E records | ~2.5 h | records #1-#4 lost to host lookups / throttling; #5 paired A/B recorded |
| K7 step back: bandwidth ceiling + theoretical limits | ~1 h | stream sweep + CPU + GPU mix probe: DRAM ~113 GB/s, at most x1.04-1.06 left |
| Wrap-up: tests, docs, archive, bundle | ~1 h | |

Lessons:
- Measure the hardware ceiling (and the baseline's distance to it) before building: K2 already showed the graph's
  GEMVs at 110-111 GB/s, i.e. at most a few % for any megakernel on this phone. The theoretical-limits table
  (docs/megakernels/theoretical-limits.md) would have set the expectation on day one.
- On the phone, E2E records lose more time to the harness (host lookups, throttling) than to the kernel: paired A/B
  from the start.

