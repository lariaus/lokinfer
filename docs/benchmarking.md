# Benchmarking and profiling

> **Before any kernel work, read [how-to-optimize-kernels.txt](how-to-optimize-kernels.txt)** (the user's kernel optimization checklist).

> Before any measurement: read docs/how-to-port-transformer-model-details.md, section "Profiling and optimization:
> tools and docs to use FIRST" (which doc to open, which tool for which job, the measurement rules that keep being
> relearned: GPU time, dependent chains for sub-0.5 ms calls, time must scale with work).

> Profiling tools: `tools/prof-lokinfer` (Rust) is the profiler; `tools/prof-lokinfer-legacy` is the Python tool it replaced (the same commands and run format, kept as the reference of the parity tests); see [docs/profiling.md](profiling.md) "Two profilers".

How lokinfer measures speed, decides between kernel variants and detects regressions. How to *explain* a number
(per-kernel profiles on all four devices, Instruments traces, shader inspection, lokinfer vs PyTorch):
[profiling.md](profiling.md). Sections are marked
**[built]** or **[planned]**; the methodology is fixed now so every number produced from here on is comparable.

## Principles

- **Kernels are benchmarked through the kernel library, not the runtime** (original plan). Model and graph
  timings go through the runtime; kernel tuning does not.
- **Compare CPU to CPU and GPU to GPU**, and against the best framework that works on that device (PyTorch
  eager and torch.compile on CPU and MPS, MLX / MLX Swift on the Mac GPU; on the iPhone ExecuTorch XNNPACK on the
  CPU and MLX Swift on the GPU, [baselines.md](baselines.md)). **iPhone targets** (user decision, todo M0; computed in
  M2): an artificial target = the Mac result × (Mac peak / iPhone peak) per device class, peaks measured in the M2
  conv proof (`impl-notes/m2-conv-proof.md`); the goal is to beat it.
- **Every result records the machine state**: Low Power Mode, thermal state, concurrent CPU load, device,
  commit. perfdb never lets a measurement replace a faster one taken in a better state: on battery vs AC, in Low Power
  Mode vs not, or at a hotter thermal state (nominal < fair < serious < critical, ranked since 2026-11-14). Numbers measured before 2026-11-01 were taken in Low Power Mode; the Kokoro baselines were re-measured
  with it off (todo M0), MNIST, the runtime-overhead benchmark and the research numbers below were not yet.
- **Median plus spread** (p10/p90 or IQR) over rounds, after warm-up; re-run when the spread is large. Never a
  single run.
- **Report a percentage of the measured peak** next to absolute time (TFLOP/s, GB/s), so a kernel's headroom is
  visible without context.
- **Sustained-load slowdown (M2 Max, measured 2026-11-13)**: the GPU slows 15-40 % within seconds of continuous load
  and recovers after ~8 s idle, so a case's median depends on the work that ran just before it. Engine-vs-engine A/Bs
  interleave rounds and set `LOKINFER_BENCH_COOL_S=8` (an idle cool-down before every case, read by both the Python
  timeit and the llama.cpp CLI harness; perfdb notes it in the recorded row). 8 s is not always enough: after a
  multi-GB model job, a ~1 s case (Llama 8B prefill 512, 2026-11-16) still swung 780-1270 ms run to run with 8 s idle
  and ranked the engines differently each time; with `LOKINFER_BENCH_COOL_S=30` and 3 interleaved rounds every engine
  repeated within ~1-4 % (lokinfer 778-780 ms). When engines are within ~15 % on a 0.5-2 s case, compare that way and
  record the median of the rounds. **Recorded forward-pass rows (bench_llama3*.py --record) always use this protocol for
  every engine** (2026-12-01: rows re-recorded without the idle ranked decode / prefill 128 by case order). Power is measurable: `sudo -n /usr/bin/powermetrics --samplers gpu_power -i 1000`
  during a 20 s back-to-back loop gives W and MHz per engine (energy per call = W x time). Method for beating a baseline:
  [impl-notes/beating-llama-cpp.md](impl-notes/beating-llama-cpp.md); tools in bench/llama_compare/.
- **Big-model decode A/Bs: one process per variant (2026-11-17).** `prof-lokinfer tune` keeps every variant's graph in
  one process: for the Llama 8B 8-bit decode, 6 variants all ran ~30 ms (vs 23 ms for one graph) and the ranking
  inverted (4x2 "-11 %" was +2-3 % in separate processes). Compare decode settings with `bench_llama3.py` + the
  `LOKINFER_*` env override, one process each, alternating, 2-3 rounds. The day's Mac decode spread was ~1 ms run to
  run (other processes active): the recorded 8-bit decode rows are medians of 3 rounds interleaved with MLX.
- **Apple's closed GPU stack** (MPS, MPSGraph, Core AI, Core ML): how to bench, verify (outputs, Neural Engine
  placement), profile and beat it: [impl-notes/beating-apple-gpu-stack.md](impl-notes/beating-apple-gpu-stack.md).
- **iPhone A/B of runtime settings**: `bench/llama_compare/iphone_setting_ab.py ROUNDS "cases" base NAME=key=val,...`
  runs each variant as a fresh bench process (`--set`), waits for thermal nominal and cools 8 s per case.
- **Per-call times**: `LOKINFER_BENCH_DIST=1` makes the Qwen benches print every timed call. Steady within a process
  but different between processes means runtime state (command-buffer gaps: check `RemoteDevice.cb_times`), not heat
  or kernels (2026-11-14 iPhone decode, fixed by `gpu.early_commit`).

## Local configuration

Machine-specific settings live in a git-ignored `lokinfer.local.json` at the repo root (copy the committed
`lokinfer.local.example.json`). Each key can be overridden by an environment variable:

| key | env | use |
|---|---|---|
| `iphone_udid` | `LOKINFER_IPHONE` | the test iPhone (remote executor, `scripts/ios_deploy.sh`, iPhone benches) |
| `ios_team_id` | `LOKINFER_TEAM` | Apple development team used to sign LokiHost |
| `ios_bundle_id` | `LOKINFER_BUNDLE_ID` | LokiHost bundle id (default `com.example.lokinfer.testhost`) |
| `baselines_dir` | `LOKINFER_BASELINES` | separate checkout of the reference-baseline harnesses (`<baselines>` in the docs) |
| `english_practice_dir` | `LOKINFER_ENGLISH_PRACTICE` | the english-practice app checkout (Kokoro reference and e2e corpus) |
| `mlx_python` | `LOKINFER_MLX_PYTHON` | Python of a separate venv with MLX, for the MLX baselines |
| `work_dir` | `LOKINFER_WORK_DIR` | downloads and scratch for research scripts (default `.cache/work` in the repo) |

In the docs, `<udid>`, `<team-id>`, `<bundle-id>`, `<baselines>` and `<english-practice>` stand for these values.

A new `git worktree` starts WITHOUT this file (it is git-ignored): copy it from the main checkout first, or every
reference worker that resolves `baselines_dir` (the llama.cpp E2E worker's run.sh / build.sh) fails at its first
`load` with an empty reply (seen as a JSONDecodeError in the bench). Reference workers are also built per checkout
(build/e2e-llamacpp-*): the first run in a worktree builds them.

The E2E worker loads `~/.cache/lokinfer/models/<scenario model>` (e.g. `models/mn5`), not the folder an exporter
writes by default. Before a record, check that folder's `manifest.json` `format` is the engine you mean to measure
(`lokinfer-text/1` = the C++ runner, `lokinfer-python/1` = a Python driver). 2026-12-22, MN5: `models/mn5` was still
the old Python-driver package while every A/B and the component bench used `models/mn5-mxfp4` (the C++ export). Two
E2E records measured the Python driver (TPOT 68-77 ms vs 42-48 on C++, load 8.5 s vs 1-2 s). Fix: `models/mn5` ->
the C++ package. A model load several times slower than in your A/Bs is the tell.

## Tools

| tool | status | use |
|---|---|---|
| `bench/runtime_overhead.cpp` (Google Benchmark) | built | runtime overhead vs direct kernel call |
| `bench/models/bench_mnist.py`, `bench_kokoro*.py`, `bench_m6_models.py`, `bench_remote_models.py` (iPhone), `bench_*_baselines.py` | built | model vs PyTorch / MLX / ExecuTorch baselines, Mac and iPhone |
| `perf/results.json` + `perf/results.html` (linked from `perf/index.html`) (`scripts/perf_dashboard.sh`) | built | latest E2E time per model / device / case / implementation, grouped bar charts ([perf-dashboard.md](perf-dashboard.md)) |
| `bench/research/*` | built (one-off) | the research micro-benchmarks (Metal, AMX, Kokoro baselines) |
| `tools/kbench` (`bench/harness/`): kernel harness over every registered kernel at its real model shapes | built | `kbench run -d mac-cpu,mac-gpu,iphone-cpu,iphone-gpu`: one-kernel graphs, CPU wall time ÷ R, GPU counter-heap timestamps of R dependent dispatches in one command buffer ÷ R ([Kernel harness](#kernel-harness-built)) |
| `build-release/lokinfer_bench_kernels` (`bench/kernels/kernel_gbench.cpp`, Google Benchmark) | built | the same CPU cases called directly through the kernel registry (no runtime) |
| Kernel harness on the iPhone | built (remote executor: `kbench run -d iphone-cpu,iphone-gpu`; LokiHost `--bench` / `--bench-amx` for the conv proof and the AMX bench); first iPhone run pending | both devices, same cases |
| Results DB `perf/kernels.sqlite` + `kbench compare` | built | keyed by device, build id, kernel, shape, power state; history kept; compare two runs and flag regressions |
| Conv-proof benches (`bench/kernels/conv1d_cpu.cpp`, `conv1d_gpu.cpp`, `conv_bench.cpp`) and `bench/kernels/amx_bench.cpp` (`lokinfer-bench-conv amx`) | built | M2 conv candidates; multi-stream sgemm re-verification ([m2-conv-proof.md](impl-notes/m2-conv-proof.md)) |
| Per-kernel profiler in the runtime + `prof-lokinfer` (CPU wall time per kernel, Metal 4 counter-heap GPU timestamps per kernel, dispatch log, memory plans, IR per pass, HTML report; Mac + iPhone) | built | the optimize loop: [profiling.md](profiling.md) |
| `prof-torch` + `mlogs-viewer` (PyTorch reference per-op profile in the same format; localhost viewer, side-by-side compare) | built | lokinfer vs torch by op category: [profiling.md](profiling.md) |
| `xctrace` CLI (Metal System Trace, GPU counters / shader profiler, Time Profiler, CPU Counters) via `prof-lokinfer trace` | built | deep dives, both devices: [profiling.md](profiling.md) |
| Speed-regression tests (`tests/perf/test_kokoro_speed.py`) | built: Kokoro real117, Mac CPU + GPU, optional iPhone; planned: other models | fail thresholds = baseline × margin tuned from measured noise (below) |

## Performance dashboard

**[built]** End-to-end model numbers are reported as grouped bar charts (one per model and device; Y = time per
forward pass, X = input cases, one color per implementation) on a local web page. The `bench/models/bench_*.py`
scripts update `perf/results.json` automatically through `bench/perfdb.py`;
only the entries a run measured change. Open it with `scripts/perf_dashboard.sh`. Details, schema and naming
conventions: [perf-dashboard.md](perf-dashboard.md).
Reference baselines (frameworks, versions, methods, reproduction): [baselines.md](baselines.md).

## Kernel variants

Same-semantics kernels carry a variant suffix (`gemm_f32_cpu`, `gemm_f32_cpu_accelerate`, `gemm_f32_gpu`,
`gemm_f32_gpu_mps`). [planned] The benchmark DB (`perf/kernels.sqlite`, built) is meant to produce a **per-device variant table** (kernel family × shape
class → fastest variant) that the Python layer can consult, so switching a model to a faster variant is a table
update, not a code edit. This is the seed of the future `lk.nn` layer.

## Reference numbers (M2 Max)

Re-measured out of Low Power Mode (2026-11-02, AC; [m2-conv-proof.md](impl-notes/m2-conv-proof.md) "Multi-stream
AMX"): Accelerate `sgemm` ≈ 1.2–1.55 TFLOPS per single-threaded stream, 1.9–2.7 with its own threading, 3.0–3.4
aggregate from three concurrent single-threaded streams and up to 4.7 with six (512×768×768). Runtime overhead
(below): ≈ 320 ns per one-kernel CPU graph call, ≈ 94 µs per one-kernel GPU graph call. Still from the LPM research
(`research-kernels.md`, `research-metal-runtime.md`; not re-measured): one P-core NEON f32 ≈ 74 GFLOPS; GPU f32
≈ 9.8 TFLOPS peak, ≈ 335 GB/s DRAM; Metal 4 dependent dispatch ≈ 2 µs, independent ≈ 0.2 µs; CPU↔GPU round trip
≈ 120 µs.

## Runtime overhead [built]

`build-release/lokinfer_bench_runtime` (`bench/runtime_overhead.cpp`, Google Benchmark; run with
`--benchmark_min_warmup_time=1 --benchmark_min_time=0.4s --benchmark_repetitions=5 --benchmark_report_aggregates_only=true`,
median). 2026-11-02, M2 Max, LPM off, AC:

| case | 1 024 floats | 1 M floats |
|---|---|---|
| direct `add_f32` call | 58 ns | 122.0 µs |
| one-kernel CPU graph (`Executable::run`) | 379 ns | 122.5 µs |
| one-kernel GPU graph | 94.4 µs | 433 µs |

The CPU graph costs ≈ 320 ns per call over the direct call (input checks, output allocation, one interpreter
step); the old LPM figure was ~200 ns. A GPU call is dominated by the submit-to-complete latency of one command
buffer. The kernel harness amortizes both by repeating the kernel R times per call (below); its runtime path and
the direct-call Google Benchmark path agree within 4 % (geometric mean over 64 CPU kernels).

## Kernel vs a reference engine: in-process, interleaved [built 2026-12-03]

Comparing one of our kernels with another engine's (MLX) by running the two in separate processes one after the
other is NOT reliable on a long-loaded Mac: the same kernel drifted +-10-15 % between runs minutes apart, as large as
the gaps being chased (2026-12-03, Mac attention parity). Use:

- **Ours vs the reference engine:** `bench/external/ab_vs_mlx_attention.py` (setup in its docstring: a scratch venv
  with mlx + our editable build). MLX runs as a separate library in the same Python process -- never inside lokinfer
  (user rule) -- alternating 1 s blocks after a 2 s warm-up, wall time of synced calls, per-block medians, ours / MLX
  per block. Long shapes (~30 calls per block) need >= 16 blocks.
- **Ours vs ours:** `bench/kernels/ab_attention_inproc.py` (interleaved, GPU command-buffer times) or
  `prof-lokinfer autotune <workload>` (GPU time on the Mac since 2026-12-03; confirm its winner with the interleaved
  A/B). The baseline arm must be one of OUR kernels (`--base` / `ARM_A=`), never a vendored MLX default.
- What the reference runs: record it with `prof-lokinfer trace ext:mlx_sdpa:... -t gpu-counters` (the shader profiler
  table names its kernel and specialization, e.g. `..._align_Q_t_align_K_t_..._do_causal_t`).
- **Same command-buffer structure on both sides (2026-12-18).** A GPU-time race of a chain of tiny kernels measures the
  command-buffer layout as much as the kernels: the runtime's early commit (`gpu.early_commit` 2, `gpu.commit_growth`
  4) cut a 48-kernel chain into 4 command buffers while MLX's eval ran it as one, and the GPU idled while the CPU
  encoded the next segment (Qwen3.8 alpha decode: 2.9 -> 1.9 us per call with `gpu.early_commit` 0, every kernel the
  same). `bench/external/ab_gpu_time.py` therefore runs our arm with `gpu.early_commit` 0 for MODEL=qwen38 (opt out:
  `L1_EARLY_COMMIT=1`); the early commit is a wall-time feature and is judged at Level 2. Check with
  `lokinfer._lokinfer.gpu_counts()` (commits, residency commits, dispatches, barriers) around one call.

## Kernel harness [built]

`tools/kbench` (code in `bench/harness/`; `tools/install-prof-tools.sh` links it). Goal: every registered kernel
benchmarked **once, at the shapes real models run it with**, on all four devices, results in a DB with history.

1. **Cases** (`kbench extract` → `bench/harness/cases.json`, checked in): builds every model of the profiler
   registry (`lokinfer.prof.targets`: Kokoro app59f, MNIST B=64, MobileNetV2 / ResNet-18 N=1, DCGAN G/D N=1, GPT-2
   prefill T=128 and decode P=512) for the CPU and the GPU, plus the basic Kokoro CPU graph, runs one profiled call
   on the Mac and pairs each exec kernel op of the final IR (attribute names and values, scalar operands) with the
   profile's concrete int arguments (symbolic dims resolved). Identical (kernel, signature, attributes) are merged;
   `instances` counts them per model. 2026-11-02: 446 cases (237 CPU, 209 GPU) over 117 of the 169 registered kernels; the 52
   kernels no model build runs (alternative variants: steel/gemv GEMMs, 2-D Winograd, attention variants, ...) have
   no real shape and are listed by `kbench coverage`.
2. **One case = one stand-alone graph** (`cases.case_ir`): exec inputs = the operands (seeded uniform [-1, 1];
   valid data where the kernel checks it: durations summing to `frames`, embedding ids in range, the Winograd
   transform table, decode position 512), outputs allocated once, the kernel **repeated R times on the same
   buffers** (R so one call lasts ≈ 2 ms, ≤ 64). On the GPU the repeats are write-after-write dependent dispatches in
   one command buffer (a barrier between each). Compiled with an empty pass pipeline (verifier only).
3. **Timing** (`kbench run`): the dashboard protocol (≥ 3 calls and ≥ 1 s warm-up, then ≥ 30 calls and ≥ 2 s,
   median, p10/p90). CPU kernels: wall time per call ÷ R. GPU kernels: then ≥ 10 profiled calls; the GPU time is
   last end − first begin of the Metal counter-heap timestamps of the R dispatches, ÷ R (the per-dispatch timestamp
   cost is spread over R). Wall time ÷ R is stored too. TF/s for GEMM / conv kernels (`analysis.flops_of`).
   Mac: in process. iPhone: the same graph through LokiHost's remote executor (`RUN` with warm-up / iteration
   counts, `PROFILE` / `TAKE_PROFILE` for the GPU timestamps).
4. **DB** `perf/kernels.sqlite` (`bench/harness/kdb.py`): `runs` (device, hardware, build id = hash of the
   `_lokinfer` module + metallib on the Mac, LokiHost's Mach-O UUID on the iPhone; Low Power Mode, power, thermal
   at start / end, harness `runtime` | `gbench`, protocol settings) and `results` (case key, kernel, signature,
   models, R, n, median / p10 / p90 / wall µs, GFLOP, TF/s, thermal after the case, error). Every run is kept.
   (`source_rev` is filled from `.git` when the tree is a repository; it is not one today.)
5. **Report**: `kbench ls`, `kbench show RUN`, `kbench compare A B [--threshold 0.1] [--fail]` (B / A per case;
   a regression must exceed the threshold **and** fall outside both runs' p10–p90; geometric mean; exit 1 on
   regressions with `--fail`), `kbench coverage`. `A`/`B` are run ids or `latest:<device>` (`latest:mac-gpu`).
6. **Google Benchmark path** (`kbench gbench-export DIR [--one-per-kernel]`, then
   `build-release/lokinfer_bench_kernels DIR [--part I/N] --benchmark_min_warmup_time=1 --benchmark_min_time=0.4s
   --benchmark_repetitions=5 --benchmark_report_aggregates_only=true --benchmark_out=gb.json`, then
   `kbench gbench-import gb.json --dir DIR`): CPU cases called directly through `KernelEntry::prepare/run`, no
   runtime (the original plan's "through the kernel library").

Usage rules: hold the locks (Mac runs under `/tmp/lokinfer-macbench.lock`, phone runs under
`/tmp/lokinfer-phone.lock`); use `--kernel REGEX` / `--model NAME` / `--part I/N` / `--append latest:<device>` for
short, targeted sessions — a change to one kernel re-runs that kernel's cases only, then `kbench compare`.
`kbench check` compiles and runs every case once without timing (finds broken cases in seconds).

**Results 2026-11-02 (Mac, LPM off, AC, thermal nominal throughout):** run 1 Mac CPU (237 cases / 64 kernels),
run 2 Mac GPU (209 / 53), run 3 Mac CPU direct calls (Google Benchmark, one shape per kernel, 64 cases). Median
p10–p90 spread 5 %. Fastest GEMM-class cases: GPU `gemm_f32_gpu_mps` 6.6–7.3 TF/s, `gemm_splitk_f32_gpu` 4.9;
CPU `conv1d_nobias_f32_cpu` (1×1 conv, Kokoro) 2.06 TF/s, `gemm_split_f32_cpu_accelerate` 1.94,
`gemm_bias_act_f32_cpu_accelerate` 1.84. The iPhone runs (CPU + GPU) are implemented and pending.

## CPU runtime variants [built]

The original plan's mono-thread vs thread pool vs P-core-pinned QoS, as environment knobs read once by
`ThreadPool::global()` (`src/runtime/thread_pool.cpp`): `LOKINFER_THREADS=N` (pool size incl. the caller; 1 =
mono-thread) and `LOKINFER_POOL_QOS=default|utility|user-initiated|user-interactive` (workers' QoS; the shipped
default is user-interactive, the way macOS / iOS let a thread ask for P-cores — there is no hard affinity).
`bench/harness/runtime_variants.py --mac` runs each variant in its own process (mono-thread also sets
`VECLIB_MAXIMUM_THREADS=1`); `--iphone` relaunches LokiHost with the variables (`bench/harness/lokihost.sh`, which
also restores the standard watchdog; LokiHost's HELLO reports them as `runtime_env`). Results in
`bench/harness/results_runtime_variants.json`. Dashboard protocol, median ms:

| Mac CPU (M2 Max, 2026-11-02, LPM off, AC) | MNIST B=64 | MobileNetV2 N=1 | Kokoro app59f |
|---|---|---|---|
| mono-thread | 0.161 | 4.01 | 278.8 |
| pool, default QoS | 0.165 | 1.69 | 114.2 |
| **pool, P-core QoS (shipped)** | **0.161** | **1.59** | **113.9** |

- The pool is 2.5× faster than mono-thread on MobileNetV2 and 2.45× on Kokoro; MNIST B=64 runs its three GEMMs
  inline below the pool threshold, so all variants tie.
- User-interactive QoS beats default QoS by 6 % on MobileNetV2 (many short parallel kernels, where a worker landing
  on an E-core delays the join) and ties on Kokoro (long kernels). The shipped default stays.
- iPhone: **needs an iPhone run** (`runtime_variants.py --iphone`, inside the phone lock).

## Speed-regression test [built]

`LOKINFER_PERF_TESTS=1 .venv/bin/python -m pytest -s tests/perf` times Kokoro real117 (CPU and GPU) with the dashboard
timing protocol and fails when slower than the per-device baseline in `tests/perf/kokoro_speed.json` × its margin
(margins from measured run-to-run noise). Add `LOKINFER_IPHONE=<udid>` to also check the phone (remote executor).
Update the baseline after an intended speedup. Opt-in because it needs an idle machine and ~30 s.

## Iteration protocol: test and bench by change size [built 2026-11-09]

From the phase 1 logs (docs/time-accounting.md): most lost time was full sweeps after small changes and idle
waits on the phone's cool-down. Pick the smallest tier that covers what changed; the bigger ones run once at the end
of a piece of work.

| tier | when | tests | benchmarks | wall time |
|---|---|---|---|---|
| **S** | one kernel / one Python tool / one doc | the touched op's kernel tests (`-k`), or tests/tools | `prof-lokinfer run` of the 1–3 affected cases, or the kernel bench row; A/B alternating in one process (`set_options`, env vars) | 1–3 min |
| **M** | a model's kernels / graph, runtime code paths | + the model's default tier (`tests/models/test_<model>.py`), unit tests (`lokinfer_unit_tests`) | `bench_<model>.py --quick --case ...` for the touched stages | 5–10 min |
| **L** | shared runtime / compiler / kernel changes | + Mac default tier (all), the slow tier of the model, Kokoro + GPT-2 guard cases (`tests/perf/test_dashboard_goals.py` cases the change can touch) | dashboard rows of the touched model only (`--record`) | 15–30 min |
| **XL** | before a commit / a phase end | everything, both devices (the phone in a granted window) | dashboard re-records of stale rows; other models only if shared code changed | 1 h+ |

- Mac first, always; the iPhone gets batched work in the windows the user grants (never wait for it: the Mac work
  continues; `/tmp/lokinfer-phone-disabled` when it is taken back).
- On the phone, work other queued phone items while one cools only if they don't heat it; otherwise do Mac work
  meanwhile. Never sit in a cool-down wait.
- CPU work has the lowest priority; Mac CPU before iPhone CPU.
- Other models (Kokoro, GPT-2, ...) are not re-benchmarked during a model's project unless a shared kernel / runtime
  path changed: then only their affected guard cases (tier L), and the full set at XL.
- Decide by the profile's headroom (docs/profiling.md "Speed of light") before writing code: an item whose bound is
  < 2 % of its stage is closed with the number, not implemented.

## How Mac GPU benchmarks are done for real (research 2026-12-10; the method for every engine-vs-engine comparison)

What trusted projects do (sources read, not recalled):
- llama.cpp `llama-bench`: warm-up run on by default (discarded), `-r` 5 repetitions, mean +- sample stddev,
  `--delay` cool-off exists but defaults to 0 (README / tools/llama-bench/llama-bench.cpp).
- `mlx_lm.benchmark`: 1 untimed warm-up, 5 trials, no cool-down; MLX kernel benchmarks: 5-10 warm-up + 40-100 timed
  iterations with `mx.eval` in the loop, small ops as dependent chains of 8 calls (benchmarks/python/time_utils.py,
  sdpa_bench.py).
- Apple: GPU time from `MTLCommandBuffer` gpuStartTime / gpuEndTime; the GPU ramps up slowly (short loads read
  underclocked) and there is intentionally no API to lock a performance / thermal state (forum 702651, "Analyzing the
  performance of your Metal app").
- arXiv 2511.05502 (MLX vs llama.cpp / Ollama / MLC / MPS on Apple Silicon): one warm-up per load, N = 10 trials,
  mean +- std + percentiles, background services off, power-state sensitivity handled by INTERLEAVING trials.
- Geekbench 6: a 2-5 s pause between workloads, not minutes. Google Benchmark: randomized interleaving of the
  compared benchmarks cuts run-to-run variance ~40 %.

The recipe (no idle cool-downs; user 2026-12-10: "people that run benchmarks on GPU never wait 10 minutes"):
1. Warm up each engine (>= 1 run; kernels: time-based warm-up).
2. Alternate the engines in randomized / rotated order, >= 5 repetitions per engine (our timeit: >= 30 runs / 2 s per
   block), dependent chains for calls < ~0.5 ms; GPU timestamps or a sync per call.
3. At most a 2-5 s pause between runs; never wait minutes.
4. Report median (or mean +- std) with percentiles; record the thermal state per row (mac_soc_temp.thermal_state),
   flag warm rows instead of waiting. (2026-12-10 10:57, user: run, record, finish -> the pressure gate below is opt-in only, --gate; engines alternate so both see the same machine; a moderate-pressure decode measured clean, the throttle theory was wrong.) Kernel pressure level: `notifyutil -g
   com.apple.system.thermalpressurelevel` (mac_soc_temp.pressure_level(); 0 nominal, 1 moderate, 2 heavy) can read
   2 = heavy while NSProcessInfo.thermalState says only 1 "fair" and the die is a cool 47 C (chassis / skin heat after
   hours of runs). 2026-12-10 10:30-10:52: heavy pressure made BOTH engines 6-10x slow (decode 50-140 ms vs 9-10 ms
   clean, prefill 8-10x) and --accept-thermal 1 let it through; the ratios were noise (0.2x to 1.6x). Moderate (1) throttles
   too (10:53: an s10 151-row tail prefill 665 ms vs 55-80 ms clean): every clean row was nominal, so qwen_fwd.py
   starts each block at level 0 and voids short blocks that end at >= 1 (long clips: >= 2). After hours of
   back-to-back runs the chassis stays warm and the level flips 1 <-> 2 with a cool die: short blocks still fit
   between drops to nominal. Sanity check
   every block against a known clean number (decode ~9-10 ms on s10): a 5x jump on both sides = the machine, not code.
5. Quiet machine: AC power, background apps / Spotlight / iCloud off, one GPU job at a time. Measure it, don't
   assume it: 2026-12-10 the 'machine-wide slowdowns' were the Mac in use (Chrome 112 % CPU + audio, WindowServer 29 %:
   both engines 5-15x slow while thermals read nominal). bench/l2/qwen_fwd.py samples other processes' CPU around each
   block and voids blocks above 50 %; long runs start only after 60 s under 30 %.
6. Cross-check reference numbers against that engine's recorded E2E.
8. One engine per process for memory-bound work (2026-12-10: lokinfer + mlx-audio loaded in ONE process made the
   decode step 5-6x slow on BOTH engines -- 57-68 vs 10.5 ms standalone -- while prefill ratios stayed sane; that is
   why llama-bench / mlx_lm.benchmark each run alone). Alternate short per-engine process blocks instead.
7. PILOT FIRST, then ONE full run (2026-12-10: ~2 h lost relaunching a full L2 run ~10 times to try method ideas).
   Prove the method on a few cells / a few minutes (catches throttling, result-key mismatches, shell bugs, a busy
   machine); then launch the full run once and let it finish; judge clean rows afterwards from the recorded state.
   Restart only for a real bug, never to try an idea mid-run.

## Before a record: is the machine healthy? (2026-12-10)

Check in 10 s, before launching: `prof-lokinfer power -- <one known cell>` (GPU MHz near the chip's max when 98 %
active; M2 Max ~1.4 GHz), `uptime` load average ~ CPU use, `sysctl vm.swapusage` (not near full), no Spotlight
indexing (`corespotlightd` at ~0 %). 2026-12-10 after 11 days up: GPU 682 MHz at 98 % active / 11.8 W, load 10-13
with idle CPUs, 15 / 16 GB swap, Spotlight 110 %: every engine 3-10x slow, ratios noise. Record the machine state with
the rows and tell the user; never reboot or ask for one (user, 2026-12-13); do not gate, wait or re-run on it.
This Mac heats fast: the 4-min healthy 14-cell run took kernel pressure 0 -> 4 (die 42 -> 62 C). Throttled, the
GPU is duty-cycled: per-kernel timestamps show ~6 ms all-idle gaps between consecutive kernels (7 in one 60 ms decode
call, host queue 1-3 us ahead) -- the OS pausing the GPU. A cb span >> kernel sum is the first thing to check against
the pressure level before calling it runtime overhead (bench/kernels/cb_idle_fwd.py).
E2E records: a long card (clip-20min, ~2 min per run) heat-soaks this Mac for the cards after it (2026-12-10: TPOT
17-24 ms vs 9 on the next five cards). Record long cards in their own session, last.
Warm-up for cards > 60 s decodes 64 tokens (full prefill) -- two full 20-min decodes per round only heated the Mac.
2026-12-10 14:51: the unhealthy state came back after ~3 h of records (GPU 444 MHz at 24 % active, prefill:s10 226 ms):
clip-20min ran 11x slow; stop, health-check, report the state to the user (no reboot), re-run.
When the Mac throttles within a minute (2026-12-10 afternoon), record one card per session with scripts/mac_wait_cool.py
(pressure 0) before each: a per-test delay, as llama-bench --delay does.
Keep that delay short: gate on pressure 0 with a 10 s floor (LOKINFER_COOL_MIN_S=10), never a fixed 90 s at a cool die
(2026-12-10: 3 x 92 s idle per 20 s card).

Decode after a long prefill (2026-12-15, Gemma 4 31B): a 4096-token prefill leaves the M2 Max GPU at 885-1040 MHz
for the decode that follows (powermetrics gpu_power; a pure DRAM read holds 1398 MHz), so decode C=4096 measured 64.8
or 78.2 ms on two "cool" runs and kernel time grew 58 -> 72 ms over 20 calls. Read the clock (`sudo -n powermetrics
--samplers gpu_power -i 250`) when decode rows disagree, alternate engines, and record decode cards in their own
session after scripts/mac_wait_cool.py.

### Machine-state stamp and per-race statistics (adopted 2026-12-19, Qwen3.8 port)

- `scripts/mac_box_state.py`: one line per 3 s window with the swap-in rate (the signal; swap *used* is not), free +
  purgeable + inactive GB, die temperature, thermal pressure and state, and busy processes; `quiet` when nothing
  stands out. `LOKINFER_BOX_STAMP=1` stamps every MLX case of bench/models/bench_qwen38_baselines.py. Proven on
  2026-12-18 / 19: every race that drifted (sustained decode 83 -> 118 ms within 8 arms) ran at thermal pressure 2,
  which the stamp reads (same value as `notifyutil -g com.apple.system.thermalpressurelevel`). Stamp before a race or
  a record; at pressure 2 wait (scripts/mac_wait_cool.py) or alternate the arms tightly and say so in the notes.
- `bench/external/ab_gpu_time.py` always writes `ci95` (bootstrap 95 % interval of the median paired ratio) and
  `win_frac` (share of block pairs ours wins) into the RESULTS JSON; `AB_STATS=1` prints them. Proven 2026-12-18: the
  two anomalous q5k:gate M = 1 runs of a guard race (ours 402 / 430 us instead of ~171) carried ci95 up to 1.38 /
  1.42 and win_frac 0.38, every clean run a ci95 narrower than 0.5 % and win_frac 1.0. Rule: a run with win_frac <
  0.75 or a ci95 wider than ~2 % is void, re-run it; a flip needs the whole ci95 below 1. Same-session arm races
  (O N N O) still decide between our own variants: ci95 is within one run and does not see drift between runs.

## Benchmark fast without losing the answer (user, 2026-12-10: "running too much is crazy")

Every level (kernel, forward pass, E2E) answers one question: do we beat the fastest reference at the E2E shapes.
These rules cut runs 5-10x while keeping that answer:

- **Sample shapes, don't enumerate.** Cost is smooth in rows / context. Per op family: min, max, a few evenly spaced
  points, every kernel-switch threshold (tile / option rule boundaries) and alignment edge (e.g. M % 64, where an
  unaligned tile can cost 1-3 %: Qwen3-ASR proj2 at M = 15597). Add points only where the margin is thin (< ~1.10x).
  Still derived from the scenarios (cover each scenario's range; no convenient hand-picks).
- **Race only the fastest reference.** Pick it from the recorded E2E (perf/e2e-results.json), confirm on one cell, drop
  the rest (Qwen3-ASR Mac: mlx-audio beat mlx-qwen3-asr on every prefill / decode cell).
- **One pass by default;** repeat only cells within +-5 % of 1.0x. Score repeats by the per-side minimum over clean
  blocks (slowdowns only ever add time, symmetric for both engines).
- **Cross-check every reference number against its recorded E2E** before trusting a ratio (2026-12-10: MLX decode read
  25-60 ms in a forward-pass sweep vs its recorded 10.3 ms TPOT: the Mac was throttled, the ratios were 2-5x wrong).
- **Thermals: read the real state, cool only when needed.** `pmset -g therm` reported nothing while
  `com.apple.system.thermalpressurelevel` was 2 (heavy) and the GPU sat at 444 MHz / 2.4 W (prof-lokinfer power).
  Use scripts/mac_soc_temp.py thermal_state(); record it at each block end and FLAG warm rows. Do NOT idle-wait for
  cool-downs (user, 2026-12-10: "people that run benchmarks on GPU never wait 10 minutes doing nothing"): warm up, then
  alternate the engines back to back so heat hits both equally (bench/l2/qwen_fwd.py --no-cool).
- **Separate processes per engine, short blocks, rotated order** for forward passes (each engine in its own process
  at different times is only fair from the same start state; L1 kernel races interleave in one process instead).
- **Cheap setup:** build teacher-forced caches with batched forwards, never one step at a time (mlx-qwen3-asr's
  20 min clip: ~10 min per block step-wise); time a tail prefill at position P by caching the prefix untimed.
- **Smoke one cell on every engine before a long run** (a renamed result key or a /bin/sh-only script silently lost
  runs twice on 2026-12-10).

## Long runs: watch them

Large models (GBs of weights): see [big-models.md](big-models.md) for the full playbook (estimates, machine state, moving weights to the
iPhone, device-resident state, profiling, correctness at that size).

Rule (user, 2026-11-05): Before launching any benchmark, test sweep, deploy or agent job, estimate its total wall time (calls × runs × cases) and shrink anything over ~20-30 min. While it runs, check it actively at least every 5 minutes: progress in its log, who holds each `/tmp/lokinfer-*.lock` (`lsof -t`), stuck or zombie processes, the phone reachable, swap. Make sure nothing is blocked and unblock it at once. Never sit idle waiting for a notification: keep doing other unblocked work meanwhile. (A full-dashboard sweep once held the Mac for 4.5 h while nothing else happened.)

Queueing a job behind another with `until ! pgrep -f "<pattern>"; do sleep 5; done` deadlocks when the waiting
shell's own command line contains the pattern (2026-12-15: two queued jobs waited on each other for minutes). Wait on
a marker line in the previous job's log, or chain the jobs in one script.

Disk space: a Metal System Trace is big. `xctrace record` keeps its raw buffer as `instruments*.ktrace` in the temp
dir (~1.3 GB per minute of a Level 1 race) until the save; a race killed mid-recording leaves it behind. 2026-12-19:
with 13 GB free, a stopped race left a 7.5 GB buffer that took the disk to 0 bytes, and every other process on the
Mac failed with ENOSPC. `bench/external/ab_gpu_time.py` now (1) deletes stale `instruments*.ktrace` buffers before
recording (under its record lock, untouched for 60 s), (2) refuses to record with less than `MIN_FREE_GB` (15) free,
(3) stops the recording if free space drops below 5 GB, and (4) on SIGTERM stops xctrace and removes its buffer. Check
`df -h /` with the other items at each 5-minute check of a long run; never stop a race with SIGKILL.

## Shared-resource locks (concurrent sessions) [built]

Several sessions (agents) may build, benchmark and use the iPhone at the same time. Timing runs must not overlap
(a concurrent GPU/CPU load or a second phone session skews numbers by 20 %+; an unlocked iPhone sweep on 2026-11-01
read Kokoro GPU real117 at 305 ms instead of 248 ms). Wrap the command in `scripts/lk-lock LOCKFILE COMMAND...`
(blocking exclusive `fcntl.flock`; macOS has no `flock(1)`):

| lock file | held while |
|---|---|
| `/tmp/lokinfer-build.lock` | building the shared `build/` dir (`cmake --build build`) — **also take the macbench lock** around any build (`scripts/lk-lock /tmp/lokinfer-macbench.lock scripts/lk-lock /tmp/lokinfer-build.lock cmake --build build`): a build loads every core and corrupts a concurrent Mac timing run |
| `/tmp/lokinfer-macbench.lock` | any Mac timing or profiling run (bench scripts, `prof-lokinfer`, `prof-torch`, pytest perf tests), and any build (Mac `cmake --build`, the iOS build inside `scripts/ios_deploy.sh`, which takes it itself). **Also around big-model iPhone benches** (`bench_llama3_iphone.py`, iPhone A/B scripts): they build the graph and hash / upload GBs of weights on the Mac (2026-11-19: a Mac 8B decode read 31.6 ms instead of 23.9 next to one), and around any multi-GB numpy scan of a checkpoint (a GGUF type / exactness scan did the same to a Mac prefill run) |
| `/tmp/lokinfer-phone.lock` | any iPhone session (remote benches, `prof-lokinfer -d iphone-*`, baseline apps); `scripts/ios_deploy.sh` takes it itself (it relaunches LokiHost, killing whatever runs on the phone) unless `LOKINFER_PHONE_LOCK_HELD=1` says the caller holds it |
| `/tmp/lokinfer-bigmodel.lock` | any Mac job that holds a full multi-GB model in memory (Qwen3-ASR: torch, torch.compile, MPS, MLX, llama.cpp, golden-data capture): one at a time, so the 32 GB Mac does not swap; check `sysctl vm.swapusage` first. Timed jobs take it before the macbench lock |
| `/tmp/lokinfer-perfdb.lock` | taken by `bench/perfdb.py record()` itself around its load -> edit -> save of `perf/results.json` (2026-11-29): parallel Mac + iPhone chains could otherwise drop each other's rows. Never hold it around a bench |

Lock order is always phone → bigmodel → macbench → build when nesting (never the reverse), so sessions can't deadlock.
**iPhone tunnel rule (root-caused 2026-11-28):** CoreDevice cancels the USB tunnel ~10-15 s after the last
`devicectl` session holding a *usage assertion* ends (macOS log, remotepairingd: "Canceling connection, errorMessage:
'No active usage assertions'"); a bench's TCP connection to `<udid>.coredevice.local` holds none, so it dies with
"No route to host" / "nodename nor servname" / "Connection reset". Keep one `devicectl device process launch --console`
session of LokiHost alive for the whole phone session (ios_deploy.sh's watchdog does; scripts/iphone_wait_nominal.py
does), never kill it with a signal (scripts/ios_stop_host.sh terminates the app on the device instead), and read the
macOS log with `/usr/bin/log` (in zsh, `log` is a builtin).

iPhone protocol (2026-11-28, user: the iPhone comparison was ~7x slower than the Mac's): baselines are fixed, so
measure only lokinfer and compare with the recorded baseline rows (taken at thermal nominal); re-run a baseline only
when its build or the file changes. Gate each run on the phone's own state (`scripts/iphone_wait_nominal.py`: polls
the host's thermal state until "nominal") instead of fixed sleeps, and redeploy LokiHost after a baseline app with
`LOKINFER_DEPLOY_FAST=1 scripts/ios_deploy.sh` (install + serve: seconds; the full deploy rebuilds and runs the Catch2
A failed cmake configure / xcodebuild (or no destination) aborts `scripts/ios_deploy.sh` (2026-12-01: a killed Catch2 sub-build used to install the previous app silently, so phone A/Bs measured the old runtime).
suite, ~1.5-2 min). Back-to-back phone runs heat this phone to "fair" / "serious" within ~5 min.
iPhone benches (bench/models/bench_llama3_iphone.py) take only the phone lock: they hold the macbench lock themselves
during their Mac-heavy setup (weights, graph build, upload) and release it before the device-timed loop, so iPhone and
Mac timing runs overlap (2026-11-28, user). Exception: no big-model Mac job (> ~10 GB resident, swap growing) during an
iPhone run: on 2026-11-28 a 17 GB repro pushed swap to 14.5 GB and the phone's USB tunnel dropped twice (LokiHost
killed, then the phone 'unavailable'). `scripts/ios_deploy.sh` also takes the macbench lock for its build: a caller that already holds it sets
`LOKINFER_MACBENCH_LOCK_HELD=1` (2026-11-19: an iPhone chain under the macbench lock deadlocked on it for 2 h).

Shell pipelines go through `sh -c '...'`: `scripts/lk-lock /tmp/lokinfer-macbench.lock sh -c 'prof-lokinfer run ... | grep e2e'`.

## Release regression check (full test step 4) [2026-11-14]

Comparing key-model rows with the tag snapshot (`perf/tags/<tag>.json`) is only a screen: those are single recorded
values, and on 2026-11-14 they were off by up to +-15 % in both directions (v0.0.1 rebuilt and re-run on the same Mac:
Kokoro Mac GPU s9f 93.3 ms vs the snapshot's 87.3, s6f 74.0 vs 87.4). For any case that looks slower than ~2 %:
1. re-measure it alone on a quiet machine (Mac) / cool phone, a few times;
2. if still slower: A/B against the tag's own build, interleaved, one process per version per round, >= 4 rounds:
   `git archive <tag>` (read-only) into the scratchpad, build its extension (`cmake -S . -B buildpy -G Ninja
   -DCMAKE_BUILD_TYPE=Release -DLOKINFER_BUILD_PYTHON=ON -DLOKINFER_BUILD_TESTS=OFF -DLOKINFER_BUILD_DEV_TOOLS=OFF
   -DPython_EXECUTABLE=.venv/bin/python -Dnanobind_DIR=$(.venv/bin/python -m nanobind --cmake_dir)`, ~15 s), stage
   `python/lokinfer` + the built `.so` / metallib in one directory and import it with the repo's editable finder removed
   from `sys.meta_path` (each version runs its own `models/` code; same timing protocol). A regression = the medians
   differ beyond the rounds' spread.
Models that did not exist at the tag are skipped (user's doc).

2026-11-14 (vs v0.0.1): Kokoro Mac GPU all 16 cases within noise of the v0.0.1 build (interleaved: -1.3..+2.9 %, ranges
overlapping); Kokoro iPhone GPU 15 / 16 faster or equal (long ones -29 / -31 %), s6f 98.8-106.7 ms vs 102.4 (noise);
Qwen: new since v0.0.1, skipped.

## Speech to text, end to end [2026-11-14]

`bench/speech/bench_e2e.py` (warm, PCM in memory -> text, one engine per process, 8 s idle per case; engines lokinfer,
lokinfer CPU, transformers MPS / CPU, mlx-audio via `bench/speech/runners/mlx_audio_e2e.py` in the mlx venv) appends to
`~/.cache/lokinfer/qwen3asr/bench/stt_e2e.jsonl`; the rows go to the dashboard model "Qwen3-ASR-1.7B speech-to-text".
`bench/speech/long_audio_wer.py`: long-audio WER, one pass vs splits. Results: docs/impl-notes/phase3-plan.md (F8, F9).

## E2E Text LLM Results (TTFT / TPOT) [built 2026-11-29]

**What "explode the references" means (user, revised 2026-12-01)** - (1) lead the fastest references on all three levels independently: kernels, forward pass, E2E pipeline (the leads compound into a faster E2E); (2) have tried really hard to beat ourselves, not only the references, and be close to the hardware ceilings (measured: bandwidth floor for decode, compute peak for prefill). A tie is acceptable only at a proven ceiling (see below).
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


**Done means the recorded results meet the goal on every card.** A phase or perf item is complete only when the recorded result pages (perf/e2e.html, perf/results.html) show the goal met on every cell (for a "beat the references" goal: lokinfer #1 on every scenario / case, by a clear margin). Before marking anything done, open the page, quote its #1 counts and compare them with the goal. Side measurements, roofline or "hardware limit" arguments and "no levers left" never substitute; if blocked, say so and ask. (2026-11-30: the Llama 3 E2E phase was closed while perf/e2e.html showed the Mac card at 2 / 6, and had to be reopened.)


bench/e2e/ (README there) measures whole pipelines: messages in, streamed text out, TTFT = text in -> first text out,
TPOT = (E2E - TTFT) / (n - 1), greedy, warm process, identical f16 weights, fixed scenarios with stored ids.
- iPhone baseline apps (MLX Swift / llama.cpp / Core AI forward-pass and kernel benches): ALWAYS through
  `scripts/ios_run_app.py --app <path>.app [--env K=V] [--log FILE] -- <app args>` (2026-12-01, user: "future proof
  scripts"): phone lock, install, 30 s settle before the first launch (a console launch ~20 s after an install failed
  with CoreDeviceError 10002 "Invalid argument" and kept failing for minutes), console streamed live to the log (watch
  it with a monitor, results per case as they land), 60 s backoff + retries on a failed launch, LokiHost reinstalled at
  the end even on failure.
- Mac: `.venv/bin/python -m bench.e2e.run --model <id> --device mac-gpu --engines lokinfer,llamacpp,mlx [--record]`
  (run.py, bench.e2e.iphone_baselines and scripts/ios_deploy.sh take their lock themselves. Wrapping them in
  `scripts/lk-lock` on the same file deadlocked twice on 2026-12-01; since then lk-lock is re-entrant: it exports
  LOKINFER_HELD_LOCKS (+ LOKINFER_PHONE_LOCK_HELD for the phone lock) and these tools skip a lock an ancestor holds.)
  (one worker process per engine, rounds with rotated order, the assertions, Photos ML daemons paused for the session;
  a die-temperature cool-down before EVERY engine block, scripts/mac_wait_cool.py, and --record refuses a round count
  that is not a multiple of the engine count: 2026-11-30, 2 rounds x 3 engines ran lokinfer first then last after
  ~50 min of the others' load, +30-50 % TTFT in its late slot. Die temps: scripts/mac_soc_temp.py, IOKit HID, no sudo;
  powermetrics' thermal pressure stays "Nominal" while the package heats).
- Warm-up, per engine block (every engine, every round): load; every scenario once untimed (per-shape pipelines
  compile, caches allocate); then the shortest scenario until >= 3 requests and >= 1 s (GPU clock up); then the timed
  runs. Open (2026-12-01): lokinfer's ROUND 0 still ran 10-20 % slow (TTFT and TPOT, from ~2 min into the block) in
  sessions 2, 4, 5 while rounds 1-2 led every long cell. Not the die temperature (every block starts at 51-52 C) and
  no paging seen in a normal run. Hypothesis under test: right after a rebuild of lokinfer.metallib (sessions 4 and 5
  followed one), the system shader compiler (MTLCompilerService) recompiles / caches the new kernels in the background
  for the first process, competing for CPU / power; later rounds hit the warm cache. Check: its CPU during the first
  block; if confirmed, warm the shader cache (one untimed process) before a recorded session. Session 6 (2026-12-01):
  compiler 0 % CPU and page-ins < 10 MB per request (both ruled out); powermetrics showed macOS thermal PRESSURE
  "Heavy" right after the first lokinfer block while the die read 51 C -> the cool-down also waits for
  NSProcessInfo.thermalState == 0 (system-wide, chassis / skin) from session 7 on.
- iPhone: `.venv/bin/python -m bench.e2e.iphone_baselines --model llama-3.2-1b-instruct --engines
  lokinfer,llamacpp,mlx-swift [--record]` (lokinfer in LokiHost, baselines in their harness apps; cool-down per block;
  each app's output file is emptied on the phone before its launch and an empty read-back redoes the block: 2026-12-01, a
  failed launch had replayed a previous run's records);
  Core AI: bench/e2e/workers/coreai_iphone.py.
- Results: perf/e2e-results.json (strict schema `lokinfer.e2e.results/1`) -> perf/e2e.html, the same viewer design and
  code as perf/results.html (docs/perf-dashboard.md "One design for both result pages"); raw per-run records in
  perf/e2e-raw/.
- Unattended sessions keep the Mac awake (`caffeinate -dimsu`): a sleeping Mac looks like slow runs and phone timeouts.
- caffeinate cannot hold system sleep on battery (2026-11-30: 12 h asleep after USB-C was unplugged); check
  `pmset -g batt` when unattended runs stall.
- Keep A/Bs short (user, 2026-11-30): one scenario that shows the effect, 2 trials, a short warm-up, one forward + one
  reverse pair (~3-5 min); judge decode / prefill kernels by J per token at equal clock (prof-lokinfer power), on a
  cool and a hot run.
- Phone sessions survive USB link resets: iphone_baselines.py / run.py retry a lokinfer block (drop the partial round,
  relaunch LokiHost); RemoteDevice.connect retries name failures for 3 min.


### Kernel vs MLX by GPU time, interleaved (2026-12-03, the standard for Level 1 GEMM / short-kernel races)
`bench/external/ab_gpu_time.py CASE ROWS [BLOCKS]` (venv with mlx + the editable build): both engines in ONE process,
alternating blocks with idle gaps, while xctrace (Metal System Trace) records the process. Ours = command-buffer GPU
time per call; MLX = the trace's metal-gpu-intervals per block / calls. Self-check printed per case: our blocks
measured by the same trace / our command-buffer time (1.000 on the first run). Why not the others:
wall time per call carries ~0.1 ms host overhead (attention 128@0 read 1.17 by wall, 0.69-0.80 by GPU time);
N independent calls per evaluation let MLX overlap kernels (biased to MLX); separate runs drift with the GPU clock
(qkv 128 rows: 768-913 us for the same config within an hour; that drift produced a false "qkv 1.05 loser").
Attention: bench/external/ab_vs_mlx_attention.py with CHAIN=32 (dependent calls) is also fair.
- Single-call GPU time vs chained (2026-12-03): a trivial op's command buffer costs 12 us GPU on the M2 Max (MLX ~10:
  no runtime problem), but a low-occupancy kernel run alone on an idle GPU is latency-bound: attention 128@0 = 116 us
  alone vs 39 us per call in a chain of 32 dependent calls (MLX 66.5 / 57). In a forward pass the GPU is busy back to
  back, so for sub-0.2 ms kernels the chained number is the representative kernel metric; Level 2 (forward pass) is the
  arbiter. ab_gpu_time.py is the GEMM / long-kernel method (ms-scale: these effects vanish).
- Decode-shape kernels (rows = 1): CHAIN=32 in ab_gpu_time.py (dependent calls through zero-cost views; MLX slices)
  and ab_vs_mlx_attention.py. Single-call GPU time made decode attention read 1.3-2.2x vs MLX; chained it is
  0.69-0.96 (2026-12-03).
- Long calls (2026-12-19): a chained evaluation of > ~100 ms (Gemma 4 global prefill attention 1024@7168 = 36 ms x
  CHAIN 4) broke the trace's block split: ours and MLX read the same time (36172 / 36165 us), self-check 1.07, per-pair
  range 0.92..1.76. CHAIN=1 BLOCK_S=1 gave a clean row (self-check 1.000, range 1.063..1.171: a real loser hidden by
  the broken split). Rule: CHAIN=1 + BLOCK_S=1 for calls > ~10 ms; never trust a row whose self-check is off 1.000.
- Row list vs blocks: `CASE 128,1024` = two rows; `CASE 128 1024` = row 128 with 1024 blocks (a 5-minute recording,
  a 6 GB trace buffer).
- REF=llamacpp (2026-12-19, MODEL=gemma4moe): the reference side is llama.cpp's own ggml graph of the model
  (bench/external/ggml_ref.py: the ops of src/models/gemma4.cpp in its node order, so its Metal backend applies the
  same fusions), run on its Metal backend in the race process and timed from the same trace. Its residency-set
  heartbeat thread (requestResidency for 3 min after the last use) runs as in llama.cpp itself.
