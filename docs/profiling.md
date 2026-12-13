# Profiling and debugging

> **Before any kernel work, read [how-to-optimize-kernels.txt](how-to-optimize-kernels.txt)** (the user's kernel optimization checklist).

> Before any measurement: read docs/how-to-port-transformer-model-details.md, section "Profiling and optimization:
> tools and docs to use FIRST" (which doc to open, which tool for which job, the measurement rules that keep being
> relearned: GPU time, dependent chains for sub-0.5 ms calls, time must scale with work).

How to find out where a lokinfer model spends its time, on each of the four devices (Mac CPU, Mac GPU, iPhone CPU,
iPhone GPU), and how to compare it with the PyTorch reference. Sections are marked **[built]** (implemented and
tested) or **[planned]**. Measurement rules (timing protocol, power state) are in [benchmarking.md](benchmarking.md)
and [perf-dashboard.md](perf-dashboard.md); this page is about *explaining* a number.

## The profiler: prof-lokinfer (Rust), and prof-lokinfer-legacy (Python) [renamed 2026-11-19]

- `tools/prof-lokinfer`: **the profiler**, in Rust (crate `tools/prof-lokinfer-rs/`, design: [prof-lokinfer.md](prof-lokinfer.md)).
  Every command on this page. What has to execute lokinfer graphs or PyTorch (building targets, timed and profiled
  calls, the remote iPhone, GPU inspect) runs in a Python engine process the Rust tool drives
  (`lokinfer.prof.engine`, JSON lines); everything else (CLI, analysis, reports, viewer, Metal / xctrace / sample
  tooling, the tuner's search) is native Rust. The wrapper builds the crate on first use (`build/prof-lokinfer/`).
  `mlogs-viewer` is `prof-lokinfer viewer`, `prof-torch` is `prof-lokinfer torch`; `prof-minfer` is an alias.
  Beyond the Python tool it has `peaks`, `access-pattern`, `idle-gap`, `lines`, `power` and `--power`
  (inspired by metal-perf, [impl-notes/research-metal-perf.md](impl-notes/research-metal-perf.md)).
- `tools/prof-lokinfer-legacy`: the Python implementation it replaced (`python/lokinfer/prof/`; was `prof-lokinfer`
  until 2026-11-19, when the Rust tool, until then `prof-lokinfer-v2`, took the name). The same commands, flags, text
  output and run format: a run written by one is read by the other's `ls` / `compare` / `report` and by mlogs-viewer.
  It stays the reference of the parity tests (`tests/tools/test_prof_parity.py`: analysis, report, ls / compare and the
  metal tools byte-identical; `build_run` identical on all 775 recorded runs at the port).
- **Measuring clocks and comparing with other frameworks** (lesson of 2026-11-19): a `--power` block's clocks belong
  to that command's workload and measurement mode. `overhead` / `tune` record command-buffer times and the default
  Llama decode targets build the logits graph, not the token-io step the dashboard records: their ~900 MHz was read
  against MLX's benchmark at 1398 MHz as "MLX gets the top clock", which was wrong (both run 1398 MHz in the
  benchmarks). Compare clocks with `prof-lokinfer power -- <benchmark command>` around each framework's real
  benchmark, and profile / A/B the decode step on the `llama3_*_decode_tio` targets (the recorded graph).

## Quick start [built]

```sh
tools/prof-lokinfer run kokoro -d mac-gpu --open      # profile + HTML report in the viewer
tools/prof-lokinfer run kokoro -d all                  # Mac CPU, Mac GPU, iPhone CPU, iPhone GPU
tools/prof-torch kokoro -d mps                         # the PyTorch reference, same inputs, same report format
tools/prof-lokinfer compare <lokinfer run> <torch run> --open
tools/mlogs-viewer                                     # browse every run (http://127.0.0.1:8766/)
```

`tools/install-prof-tools.sh` links the commands into `~/.local/bin` (`prof-minfer` is an alias of
`prof-lokinfer`). If your shell already defines another `prof-torch`, use `prof-lokinfer torch ...` or
`tools/prof-torch`. Every tool runs with the repo's `.venv`. Runs go to `prof-runs/` (git-ignored; override with
`LOKINFER_PROF_DIR`).

Models: `kokoro`, `mnist`, `resnet18`, `mobilenet_v2`, `dcgan_g`, `dcgan_d`, `gpt2`, `gpt2_decode` (one decode step at `-c "decode P=512"`; the cache is not prefilled, which does not change the work), `qwen3asr_enc` / `qwen3asr_prefill` / `qwen3asr_decode` (the optimized Qwen3-ASR graphs on the golden inputs: `-c "enc 30s"`, `-c "prefill 300s"` = its first 2048-id chunk, `-c "decode C=4096"` = one step over 4096 keys; the KV cache is allocated on the profiled device like the bench's (capacity rounded up to 1024, the first C rows filled with random data); 4 GB of weights: under the big-model lock), `llama3_8b_prefill` / `llama3_8b_decode` / `llama3_1b_prefill` / `llama3_1b_decode` (Llama 3 f16) and `llama3_8b_q8_prefill` / `llama3_8b_q8_decode` / `llama3_3b_q8_prefill` / `llama3_3b_q8_decode` (the 8-bit port; the 4-bit
port: `llama3_8b_q4_*` / `llama3_3b_q4_*`; `-c "prefill 128"`, `-c "decode C=1024"`; decode = one step over C keys of a non-prefilled cache, filled per layer in float32; big models under the big-model lock. Caution: `prof-lokinfer tune` keeps every variant's graph in one process: for the 8B decode it slowed all variants ~30 % and inverted a ranking; confirm decode choices with one process per variant) (the benches' builds, cases and
inputs, `python/lokinfer/prof/targets.py`), or a saved `model.lkm` with `--inputs args.npz` (arrays in argument
order). `-c CASE` picks the input case (Kokoro: `real28`, `real117` (default), `rand510`).

## The tools

| command | status | what it does |
|---|---|---|
| `prof-lokinfer run MODEL -d DEVICE[,DEVICE] [-c CASE] [--serialize] [--open]` | built | e2e timing + per-kernel profile + IR after every pass + memory plan + timeline + `report.html` |
| `prof-lokinfer compare A B [--open]` | built | two runs side by side: e2e, per category, per kernel name (text, or the viewer) |
| `prof-lokinfer ls` / `report RUN` | built | list runs / regenerate a run's `report.html` |
| `prof-lokinfer trace MODEL -d DEVICE -t metal\|gpu-counters\|time\|cpu-counters\|system` | built | Instruments trace with `xctrace` (Mac process, or LokiHost on the iPhone) + a text summary |
| `prof-lokinfer sample MODEL -d mac-cpu\|mac-gpu --seconds N` | built (Mac) | CPU call-stack sampling with `sample(1)` |
| `prof-lokinfer metal list\|air\|air-stats\|source\|stats\|native\|info [FUNC...] [--iphone]` | built | shader and pipeline inspection (AIR, native binary sizes, pipeline limits) |
| `prof-lokinfer devices` | built | which devices can be profiled (Mac GPU, LokiHost reachable and new enough) |
| `prof-torch MODEL -d cpu\|mps [--compare RUN]` | built | per-op profile of the PyTorch reference, same run format |
| `mlogs-viewer [--run ID] [--compare A B] [--no-open] [--stop]` | built | localhost viewer for all runs |
| `kbench run / compare` | built | per-kernel timings at real model shapes in isolation (all four devices), history in `perf/kernels.sqlite`, regression report: [benchmarking.md](benchmarking.md) "Kernel harness" |

`prof-lokinfer` refuses to touch the iPhone while `bench_remote_models.py` is running (`--force` overrides).

## Devices: how each one is profiled [built]

| device | how | GPU timing |
|---|---|---|
| Mac CPU | in process (`CompiledModel._exe.set_profile`) | - |
| Mac GPU | in process | Metal 4 counter-heap timestamps around every GPU kernel |
| iPhone CPU | LokiHost's remote executor: the graph is compiled on the Mac, uploaded (`.lkm`), run on the phone; the protocol's `PROFILE` / `TAKE_PROFILE` messages switch the recorder on and fetch the records | - |
| iPhone GPU | same | same counter-heap timestamps, on the A-series GPU |

The phone must run a LokiHost built with this protocol (`scripts/ios_deploy.sh`; `prof-lokinfer devices` says so
when it is too old). Older clients and servers keep working: the new messages are optional and advertised in HELLO's
`"features"`. No relaunch with environment variables is needed any more (the old way, `DEVICECTL_CHILD_LOKINFER_PROFILE=2`
plus the console log, still works).

## How a run is measured [built]

1. **Build** the graph for the device (`K.build(weights, gpu=True)` etc.).
2. **E2E time**, no instrumentation, the dashboard protocol: warm-up ≥ 3 calls and ≥ 1 s, then ≥ `--runs` calls and
   ≥ 2 s; median, p10, p90. This is the number to compare with the dashboard.
3. **Profiled calls** (`--iters`, default 5): the runtime records, per call,
   - every kernel: CPU wall time (start, end; for GPU kernels this is the *encode* time), its int arguments (all
     dims + int attributes, so dynamic shapes are exact per call), and for GPU kernels two GPU timestamps;
   - for GPU kernels, the CPU time spent blocked on the previous in-flight command buffer before encoding
     ("wait in-flight segment": the runtime keeps one segment in flight);
   - events: `commit` (a CPU kernel starts the pending GPU work), `sync_to_cpu` / `sync_to_gpu`, `finish`;
   - every Metal dispatch: pipeline function, grid, threadgroup size (MPS work shows as `(MPS)`);
   - memory: every `mem.plan` (total, arena size, alignment, and each buffer's size, live range and offset) and
     every `buffer.alloc`.
4. **IR per pass**: the traced source IR, then the IR after each prefix of the default pipeline (`dce`,
   `bufferize`, `plan-memory`, `hoist-init`; each verified), as `ir/NN-pass.mlir`. A
   loaded `.lkm` only has its final IR.
5. **Machine state**: Low Power Mode, power source, thermal state (the phone's at the start and end).

### GPU timestamps

Default mode (`gpu_mode: stream`): the runtime writes a Metal 4 counter-heap timestamp (`writeTimestamp`, *precise*
granularity) right after the barrier of a kernel's first dispatch and after its last dispatch. The GPU row of a
kernel is `end - begin`: its own execution time, inside the normal command stream, with no extra commits. Timestamps
are converted to the CPU's `CLOCK_UPTIME_RAW` timeline (heap entries tick at `queryTimestampFrequency()` = 24 MHz,
paired with `sampleTimestamps()`), so the timeline shows CPU and GPU lanes on one axis. Measured overhead on Kokoro
GPU: profiled call 126.7 ms vs 125.4 ms unprofiled (+1 %). `LOKINFER_PROFILE_STAMPS=relaxed` lets Metal coalesce
the timestamps (cheaper, coarser).

`--serialize` (`gpu_mode: serialize`, also what `LOKINFER_PROFILE=1` does): commit + wait after every GPU kernel.
Per-kernel GPU times stay exact, but CPU/GPU overlap disappears and the call is slower (Kokoro: 182 vs 128 ms).
Use it only to rule out interference between concurrent dispatches.

Precise timestamps can serialize dispatches that would otherwise overlap (independent kernels without a barrier).
The *sum* of GPU kernel times is then an upper bound of the GPU's busy time; `GPU busy` in the report is the union
of the intervals.

### Zero cost when off

`setProfile` defaults to level 0; the checks are one branch per instruction and one per dispatch. Nothing is
allocated until profiling is switched on.

## Runtime overhead at full speed: `prof-lokinfer overhead` [built 2026-11-09; Mac GPU; iPhone GPU 2026-11-10]

On `-d iphone-gpu` the phone's server records the same data itself (CB_TIMES message: each timed RUN2 iteration's host
window + the command buffers' commit-feedback times + counters, on the phone's clock), one loaded model per variant,
alternating. iPhone Qwen decode C = 480 (2026-11-10): idle 0.53 ms of 25.3 (start 0.18, gaps 0.05, tail 0.16).


`prof-lokinfer overhead MODEL -d mac-gpu [-c CASE] [--calls 50] [--rounds 4] [--set k=v] [--ab k=v[,k=v]]...`
records each committed command buffer's GPU start / end from Metal 4's commit feedback (`GPUStartTime` /
`GPUEndTime`, host clock; `GpuContext::setRecordCommandBufferTimes`) around plain calls: no per-kernel timestamps,
so the calls run at full speed (the per-kernel profile adds ~0.5 ms gaps at segment boundaries and a late GPU start).
Per call (medians): e2e, GPU busy (union of the buffers), idle = start (call -> first buffer running) + gaps
(between buffers) + tail (last GPU end -> return), command buffers and residency-set commits per call. `--ab`
variants of runtime settings (docs/runtime.md "Runtime options") alternate A B C ... in every round in one process:
**process-to-process variance is up to ~8 %** on Qwen3-ASR decode (11.6 / 12.2 / 12.6 / 12.4 ms in four fresh
processes, each stable within itself), so never compare separate processes for a small change. `gpu.inflight` is
process-wide and sticks across variants: give it in `--set` when a variant changes it.

### Finding WHY a kernel is slower than a reference (2026-12-03 recipe)

1. Counters side by side at the losing shape: `prof-lokinfer counters "<bench case>"` with the variant selected by its
   env setting (e.g. `LOKINFER_F16_ATTN_OWN=sg8_lzflf`) vs `prof-lokinfer trace ext:mlx_sdpa:T:POS:QH:KVH:HD -d mac-gpu
   -t gpu-counters` (MLX's own kernel, its own process). Read ALU utilization (total issue), F32 utilization (math),
   ALU - F32 (non-math: integer / address / converts), compute occupancy, buffer / threadgroup limiters.
   Low utilization at similar occupancy = stalls; same utilization but lower F32 = overhead instructions.
2. Per-phase attribution: the same counters / timings on measurement-only ablation variants (skip a phase).
3. Native loop: `prof-lokinfer lines FUNC --out DIR` writes `FUNC.dis` (applegpu disassembly). The main loop is the
   longest `jmp_exec_any` back-edge; count instruction classes in it (integer ops, threadgroup loads `x` vs `xy`,
   matrix ops) and normalize per matrix op; compare with the reference kernel's disassembly (a vendored copy can be
   disassembled -- reading, not running). `lines` per-source-line counts are static (not per execution).
4. Confirm any "cause" with a variant that removes it before building on it (2026-12-03: removing the counted overhead
   made the kernel slower because the fix added a barrier).

### iPhone traces (2026-12-03)

- `prof-lokinfer trace <x.lkm> -d iphone-gpu --inputs x.npz -t ...`: the drive thread now holds big inputs as device
  tensors and loops calls on the phone (RUN2); before, every call re-sent its inputs (25 MB for an attention case) and
  a 15 s recording held ONE GPU interval. Now 710 calls / 91 % GPU busy in 10 s.
- GPU counters on the A20: the `gpu-counters` template records only `RT Unit Active` on the phone (gpu-counter-info
  lists one counter); `xctrace --show-recording-options` exposes no counter-set choice for *Metal GPU Counters*, so
  the limiter counters (ALU / F32 / occupancy) are not reachable from the CLI on iOS 27 [open]. Use ablation variants
  + `prof-lokinfer autotune` time splits on the phone instead, and the Mac counters for the shared kernel logic.
- 2026-12-11, asked the A20 itself: LokiHost's device state now includes `gpu_counters` (MTLDevice.counterSets).
  The answer is `{"timestamp": ["GPUTimestamp"]}`, sampling at stage boundaries only (not per dispatch). Apps get no
  limiter / occupancy counters. With Instruments 27.2 (`xctrace`, any counter set: 1 counter) and `gpudebug` (remote
  replay needs the Xcode GUI), the iPhone has NO hardware-counter route from the terminal. Re-check on each new
  Xcode / iOS: `RemoteDevice.state()["gpu_counters"]`, and `xcrun xctrace export --toc` ("Counter Set:" + the
  number of `gpu-counter-info` rows).
- External engines on the Mac: `prof-lokinfer trace ext:mlx_sdpa:T:POS:QH:KVH:HD | ext:mlx_matmul:M:N:K -d mac-gpu -t
  gpu-counters` (MLX's own kernels in their own process via $LOKINFER_MLX_PYTHON; never inside lokinfer).

### Per-kernel GPU counters: `prof-lokinfer counters` [built 2026-11-09; Mac GPU]

`prof-lokinfer counters "<case>"` records one op of `bench/kernels/bench_f16_fused_gpu.py`'s case list (e.g.
`"gemm qkv M=401 [2048x4096]"`, `"attention_gqa prefill T=2048 pos=0"`) repeated 8x per call in an open-ended loop
(the `kcase:<case>` profiling target, also usable with `run` / `trace`), under Metal System Trace + the Metal GPU
Counters instrument, so the trace-wide counter summary is that kernel's own: ALU / F32 / F16 utilization and limiters,
buffer load / store, threadgroup memory, compute occupancy, cache and bandwidth (the ncu equivalent). ~3 min per kernel
(mostly xctrace's export). The repeats reuse their weights (SLC-resident), so DRAM-bound decode GEMVs look better than
in the model. Reading (2026-11-09, M2 Max): steel f16 GEMM M = 401: ALU limiter 93 %, F32 utilization 85 %, F16 9 %,
occupancy 36 % — compute-bound on the F32 pipe that the float-accumulating MMAs use.

### Autotuning: `prof-lokinfer tune` [built 2026-11-09; Mac GPU]

`prof-lokinfer tune MODEL -d mac-gpu -c CASE --grid key=v1,v2 [--grid key2=...] [--set k=v] [--rounds 4]
[--calls 20]` runs the cartesian product of the grid's runtime settings (docs/runtime.md "Runtime options"; kernel
variants included: `f16.steel_small`, `f16.steel_big`, `f16.gemv_nk`, `f16.attn_keys_per_split`, ...) as alternating
variants in one process (the `overhead` protocol: command-buffer GPU times, no profiler), ranks them by e2e median and
prints the winner as a `models/<model>/runtime_options.json` entry. Variant changes re-create the executable
(`CompiledModel.set_options`; init runs again, weights are not copied). Keep grids small: variants × rounds × calls
× call time (+ ~1 s warm-up per variant and round).

## Reading a report [built]

`report.html` (self-contained, in each run directory) and the viewer show the same tabs:

- **Summary**: E2E median (p10/p90, n); profiled call and its overhead; **GPU busy** (union of GPU kernel
  intervals) and its share of the e2e time; **CPU kernels** (sum of CPU kernel wall time); **sync / finish wait**
  (the CPU blocked on the GPU at `sync gpu_to_cpu` and at the end); **in-flight wait**; **encode** (`encode_ms`,
  `encode_us_per_kernel`: the single-thread CPU encode time of the call's GPU kernels, waits excluded; also printed by
  `prof-lokinfer run`, 2026-11-13); arena sizes; machine state;
  notes (Low Power Mode, throttling, serialize mode, profiler overhead > 10 %).
- **Kernels**: one row per kernel name: calls per iteration, total ms per iteration, % of the e2e median, mean /
  min / max per call, and for GPU kernels the encode and wait times. GPU kernels use their GPU time, CPU kernels their
  wall time; on a mixed graph both run concurrently, so the % column can add up to more than 100.
- **By shape**: the same, split by signature (`f32[1,512,128] f32[...] -> f32[...] {attrs}`).
- **TF/s** (Kernels, By shape, and the CLI summary): achieved arithmetic throughput of GEMM / GEMV / conv kernels
  over their own time, FLOPs = 2 · (output elements / last dim) · (weight elements) (`analysis.flops_of`; the weight
  is the 2nd input, except for the fused `rmsnorm_gemm*(x, g, w)` ops, where it is the 3rd: the 2nd is the norm's
  gains). Winograd ops (`*wino*`) show no TF/s (their weights are the transformed ones). Compare it
  with the device ceiling before optimizing a kernel: f32 steel ≈ 6.3–6.5 TF on the M2 Max, 2.63–2.69 TF on the
  iPhone; Kokoro's convs already reach it on both (2026-11-01), so only fewer FLOPs or fusion can help them.
- **Speed of light** [built 2026-11-09] (Summary cards, a Headroom table, columns GB/s, % SOL, headroom ms, bound
  in Kernels / By shape, and the CLI summary): per kernel, the **compulsory bytes** (`analysis.bytes_of`: every
  operand read once and every result written once; gathers count only the rows they output) and the FLOPs (GEMM /
  GEMV / conv rule above; attention `4 · rows · keys · q width`, causal prefill over `C − (T − 1) / 2` keys per row,
  windows over their width; Qwen3-ASR's `audio_cnn` from its 3 convs + `conv_out`). SOL time = max(FLOPs / peak
  FLOP/s, bytes / peak GB/s); **% SOL** = SOL / measured time; **headroom** = time − SOL, the most a perfect kernel
  could save; **bound** = which roof is higher. Peaks per device: `perf/device_peaks.json` (measured, with the
  source of each number; `analysis.DEVICE_PEAKS` is the fallback). M2 Max GPU: 375 GB/s (DRAM streaming read
  341–345 GB/s on 1 GB, the in-model LM head GEMV 373 GB/s) and 10 TF/s f16 (best measured GEMM 8.2–9.1 TF/s,
  theoretical 13.6). iPhone values are estimates until measured. **GPU idle** = e2e − GPU busy: the runtime's cost
  (encode on the critical path, commit latency, bubbles).
  Sort by headroom to choose the next kernel, never by % of time alone: a 98 %-of-SOL kernel taking 40 % of the
  call has nothing left (Qwen3-ASR decode's LM head).
- **Quiet calls** [built 2026-11-09]: with ≥ 4 profiled calls (default 10), the kernel tables use only the calls
  within 5 % of the fastest profiled one (interference only adds time; one noisy call of 5 had inflated every
  prefill row by 28 %). The summary gives `profiled_calls` / `quiet_calls`.
- **Instances**: one row per kernel *op* in the exec region. The op number links to its line in the final IR.
- **Categories**: coarse buckets (conv, conv_transpose, matmul, lstm, norm, signal, activation, elementwise, layout,
  attention, embedding) shared with prof-torch, so a lokinfer and a torch run can be compared op family by op family.
- **Timeline**: the median profiled call. Lanes: CPU kernels, CPU encode (GPU kernels being encoded), CPU sync
  (sync, finish, in-flight waits), GPU. Wheel to zoom, drag to pan, hover for name, op number, duration, signature.
  Gaps in the GPU lane are idle GPU; a long encode that is really a wait shows in the sync lane.
- **Memory**: each `mem.plan` as a picture (x = live range in op indices, y = offset), with the lower bound (peak of
  simultaneously live bytes) and the planner's efficiency (lower bound / total).
- **Kernel GPU times under a work budget [fixed 2026-11-10]**: on iOS a 200-GFLOP command-buffer budget commits
  mid-op; the op's end stamp is now written before that commit (it was dropped: iPhone prefill showed gemm_add_w12 at
  an impossible 34 TF/s). Remote profiles honor `--dispatch-times` too (level 2 was sent as 1).
- **Metal dispatches**: per pipeline function, dispatches per call, the kernels using it, example grids; with
  `prof-lokinfer run --dispatch-times` (profile level 2 [built 2026-11-09; Metal caps a timestamp heap at 4096
  entries, so bigger calls keep their first 4096 stamps (2026-11-10: asking for more silently disabled all GPU times)]: a counter-heap timestamp after every
  dispatch) also its GPU time (`total_ms`; a dispatch lasts from the previous dispatch of its kernel, or the kernel's
  begin, to its own end). Splits multi-dispatch kernels (audio_cnn: conv1 / im2col / GEMMs; attention + combine).
  More serialization than level 1: compare its totals with a level-1 run.
- **IR per pass**: pick a pass, optionally highlight lines new since the previous pass; the final IR is annotated
  with each kernel's ms/iter.
- **Settings & files**: the raw profile, IR files, settings.

### Methodology

1. Start from the dashboard number (e2e median) and check the run's notes: Low Power Mode off, AC power, thermal
   nominal. A ⚠ run is not comparable.
2. On a GPU model, compare **GPU busy** with **E2E**. If GPU busy ≪ e2e, the GPU is starved: look at the timeline
   for CPU kernels on the critical path, sync waits, in-flight waits and encode gaps. If GPU busy ≈ e2e, the GPU
   kernels themselves are the work: go down the Kernels tab.
3. For the top kernels, check calls × mean against the expected FLOPs / bytes (dashboard peak numbers in
   [benchmarking.md](benchmarking.md)); *By shape* shows which shapes are slow.
4. For a slow GPU kernel: `prof-lokinfer metal stats FUNC` (threads per threadgroup, threadgroup memory),
   `metal air-stats FUNC` (loads / stores per address space, FMAs, barriers), `metal regs FUNC` (registers, spills, instructions), `metal native FUNC` (native code size
   on this GPU), then an Instruments trace with GPU counters for occupancy / ALU / memory bound.
5. For a slow CPU kernel: `prof-lokinfer sample MODEL -d mac-cpu` or `trace -t time` (both devices) for the hot
   functions, `trace -t cpu-counters` (Mac) for the CPU bottleneck breakdown.
6. Compare with PyTorch by category (`prof-torch`, `compare`): a category where lokinfer is slower is the next
   kernel to write or tune.

## prof-torch [built]

`prof-torch MODEL -d cpu|mps` runs the registry model's PyTorch reference with the same inputs (Kokoro:
english-practice's `infer()` math, `bench/models/bench_kokoro.torch_infer`) and writes a run with `kind: torch`:

1. E2E time with the dashboard protocol, no instrumentation.
2. Per-op times with a `TorchDispatchMode` timer (leaf aten ops, after autograd). Each op is attributed to the
   innermost *leaf* `nn.Module` around it (`Conv1d`, `LSTM`, `Linear`, `AdaIN1d`, `LayerNorm`, `SineGen`, ...),
   which sets its category, e.g. `aten::mul @lstm` for the element-wise work of the MPS LSTM. On MPS every op is
   followed by `torch.mps.synchronize()`, so rows are real (serialized) GPU times and their sum exceeds the e2e time.
3. `torch.profiler` (CPU activity, `record_shapes`) over 2 calls: `torch_trace.json` (Chrome trace, open it in
   <https://ui.perfetto.dev>) and `torch_key_averages.txt`, as torch produces them.

`compare` maps lokinfer kernels and torch ops through the categories (the "per-op mapping"); kernels with the same
name only match between two lokinfer runs (e.g. before / after a change, CPU vs GPU, Mac vs iPhone).

## mlogs-viewer [built]

`tools/mlogs-viewer` starts `python -m lokinfer.prof.cli mlogs-viewer --foreground` in the background (log:
`prof-runs/viewer.log`) on `http://127.0.0.1:8766/` (`--port` or `MLOGS_PORT`; localhost only) and opens it. It is
idempotent (reuses a running server); `--stop` stops it. The run list filters by text; tick two runs and *Compare*.
Routes: `/api/runs`, `/api/run/<id>`, `/api/run/<id>/file/<path>`, `/api/compare?a=&b=`, `/runs/<id>/report.html`.
The viewer reads run directories only; it never runs models.

## Tool map: NVIDIA → Apple [built where marked]

| NVIDIA | Apple / lokinfer | status |
|---|---|---|
| `nsys` timeline | `prof-lokinfer run` timeline (CPU + GPU lanes, per kernel); `trace -t metal` (Metal System Trace: command buffers, encoders, GPU intervals, driver, residency, **GPU performance state** = DVFS level) | runtime timeline: built (Mac + iPhone); Metal System Trace: built, tested on the Mac |
| `ncu` per-kernel metrics | `counters "<kernel case>"` (one kernel looped: its own counters, 2026-11-09); `trace -t gpu-counters` (Metal System Trace + the *Metal GPU Counters* instrument): the GPU's 31 counters sampled over time (ALU / F32 / F16 utilization and limiters, buffer load / store, threadgroup memory, last-level cache, compute occupancy, MMU / TLB, read / write bandwidth), summarized per counter (mean, mean while non-zero, max), plus the shader profiler's **per-shader GPU time** (`metal-shader-profiler-intervals`, by pipeline function); `metal stats` | built (Mac); iPhone [not yet run] |
| `ncu` source view / instruction-level hot spots | Instruments' shader profiler (needs the GUI: per-line costs from `-frecord-sources`, which the build embeds); the `gpu-shader-profiler-*` tables are exported when present | GUI only |
| PTX | **AIR** (LLVM IR for Apple GPUs): `metal air FUNC` disassembles the shipped metallib (`metal-objdump -d`), `metal source FUNC --emit-air` recompiles the `.metal` file to textual AIR (`metal -S`) with the build's flags, `metal air-stats` gives the static instruction mix | built |
| SASS | the **native GPU binary**: `metal native FUNC [--iphone]` compiles the function into an `MTLBinaryArchive` on the device and extracts the `applegpu_gNN` slice (`metal-lipo`); it reports the `__compute` section size. **Disassembly: `metal regs [FUNC ...] [--arch applegpu_gNN] [--json] [--out DIR]`** (2026-11-12): `metal-tt` compiles the metallib's function to native code for the target (default this Mac's GPU, e.g. `applegpu_g14s`), dougallj's [applegpu](https://github.com/dougallj/applegpu) disassembler (pinned commit, cloned once into `~/.cache/lokinfer/applegpu`) prints it; the table gives GPRs (highest `rN` + 1), half registers, spill ops (`stack_load` / `stack_store`), instruction count, the max threads / threadgroup the register count allows (Apple 7 / 8 band) and the pipeline's actual value; the `.dis` files stay in the output dir. Apple's own `metal-objdump` has no AGX printer. All 385 kernels: ~minutes ([research-register-occupancy.md](impl-notes/research-register-occupancy.md)) | built (Mac; Apple 9+ allocates registers dynamically) |
| `cuobjdump --dump-resource-usage` (registers, shared memory) | `metal stats`: `maxTotalThreadsPerThreadgroup` (drops when a kernel uses many registers), `threadExecutionWidth` (SIMD width, 32), `staticThreadgroupMemoryLength`, pipeline creation time. register counts and spills: `metal regs` | built (Mac + iPhone) |
| `nvidia-smi` clocks / throttling | `trace`: `gpu-performance-state-intervals` (time per GPU performance state), `device-thermal-state-intervals`; runs record thermal state + Low Power Mode | built |
| `perf` / VTune hot spots | `sample MODEL` (Mac), `trace -t time` (Time Profiler, Mac + iPhone; top self / inclusive symbols) | built (Mac tested; iPhone recording verified by hand) |
| `perf stat` PMU counters | `trace -t cpu-counters` (CPU Counters template: CPU bottleneck breakdown, e.g. MNIST B=64 CPU: useful 73 %, processing 26 %, delivery 1 %, discarded 1 %; specific PMU events need a custom template passed by path, `-t /path/x.tracetemplate`) | built (Mac); iPhone [unverified] |
| CUDA events / CUPTI | Metal 4 counter heaps (`MTL4CounterHeap`, `writeTimestamp`), used by the runtime profiler | built |
| Nsight Graphics GPU capture | Xcode GPU frame capture (`MTLCaptureManager` → `.gputrace`) | planned (GUI to open; not wired) |

### What is not available on Apple GPUs

- No public ISA disassembler and no register count per kernel (only the indirect `maxTotalThreadsPerThreadgroup`).
- No hardware counters through a public API: `MTLDevice.counterSets` has only `timestamp` (`GPUTimestamp`), sampled
  only at stage boundaries (M2 Max: `supportsCounterSampling` is true for stage boundaries, false for dispatch /
  draw / blit boundaries), and Metal 4 counter heaps only hold timestamps. GPU counters come from Instruments.
- The shader profiler's per-line costs need the Instruments / Xcode GUI.
- `sample(1)` does not exist on iOS; use `trace -t time` against LokiHost.
- AMX (the matrix coprocessor behind Accelerate's BLAS/BNNS) has no counters of its own; it shows up as time inside
  Accelerate frames (`libBLAS`, `APL*`, `BNNS*`) in the Time Profiler, and its share of a CPU kernel can only be
  inferred (compare with the single-stream sgemm ≈ 1 TFLOP/s reference in benchmarking.md).

## xctrace details [built]

- Mac: `trace` starts the workload (`prof-lokinfer _workload`: builds the model, warms up ~1 s, prints `ready`,
  then calls it in an open-ended loop until killed), attaches `xctrace record --attach <pid>` for `--time-limit`
  (default 10 s), then kills the workload. Model build time is not in the trace.
- iPhone: the model is uploaded to LokiHost; a background thread keeps running it through the remote executor while
  `xctrace record --device <udid> --attach <pid>` records (xctrace can't find device processes by name; the pid comes
  from `devicectl device info processes`); the trace is pulled back to the Mac. Status: recording a Time Profiler
  trace attached to LokiHost's pid on the iPhone 18 Pro Max was verified by hand (2026-11-01); the integrated
  `trace -d iphone-*` path has not been run end to end yet (the phone was busy with benches).
- The trace (`*.trace`, open it in Instruments yourself if you want the GUI), `toc.xml`, the exported XML of the
  summarized tables and `trace_summary.txt/.json` go to `prof-runs/traces/<id>/`. Summarized tables:
  `time-profile` (top self / inclusive symbols, filtered to the process), `metal-gpu-intervals` (GPU busy per
  channel, filtered to the process), `gpu-performance-state-intervals`, `device-thermal-state-intervals`,
  `metal-shader-profiler-intervals` (GPU time per shader), `metal-gpu-counter-intervals`, `MetricAggregationForProcess`
  (CPU Counters: useful / processing / delivery / discarded breakdown and cycles), `gpu-counter-value`
  (streamed: ~1.1 GB of XML / 7.6 M samples for 3 s of Kokoro, summarized in ~20 s, then deleted). Exports parse the
  `id`/`ref` de-duplication.
- Cost: traces are large (a 3 s Kokoro GPU-counters trace is 127 MB) and exports take tens of seconds to minutes;
  keep `--time-limit` short (a few seconds of steady state is enough: the workload is already warm).
- Example (Kokoro real117, Mac GPU, `-t gpu-counters`, 3 s): GPU performance state *Maximum* 99.9 % of the time;
  per-shader time dominated by `lk_conv1d_lc_f32` (~90 % of sampled shader time); counters while non-zero: ALU
  limiter 67 %, ALU utilization 63 %, F32 utilization 53 %, buffer read limiter 9 %, threadgroup load limiter 11 %,
  **compute occupancy 22 %**: ALU-bound convs at low occupancy.

## Pitfalls

- **GPU DVFS warm-up.** The GPU clock ramps up under load. A cold GPU runs small graphs several times slower
  (iPhone: a 1-kernel call ~290 µs cold, < 50 µs warm). The runs warm up ≥ 1 s first; a Metal System Trace of a
  tiny model shows the GPU mostly in its *Minimum* performance state (MNIST on the M2 Max: 92 % of the time), which
  is why small-model GPU numbers are dominated by latency, not throughput.
- **iPhone thermal throttling.** Runs record the thermal state at start and end; anything other than `nominal` is
  flagged. Let the phone cool down between heavy runs (see the dashboard's timing protocol), keep it on power, and
  keep Low Power Mode off.
- **Profiler overhead.** Stream mode adds ~1 % on Kokoro; serialize mode removes overlap (call +40 %). Always read
  kernel times next to the unprofiled e2e number, never the profiled call total alone.
- **% of e2e on mixed graphs.** CPU and GPU kernels overlap, so per-kernel percentages can add up to more than 100.
- **Encode time includes waits.** A GPU kernel's CPU time may include waiting for the previous in-flight segment;
  the report separates it (`wait µs`, in-flight wait lane).
- **Torch MPS per-op times are serialized** (synchronize after each op); compare categories, not sums.
- **Concurrent benches.** Never profile on the phone while another bench drives it (the tool checks for
  `bench_remote_models.py`); results would interfere both ways. Serialize every Mac/iPhone timing session with
  `scripts/lk-lock` (`docs/benchmarking.md`).

### Metal kernel pitfalls found with these tools

- **Register arrays indexed by a runtime value spill to memory.** The first register-blocked 3×3 depthwise kernel
  indexed `in[o * stride + k]` with a runtime stride and was *slower* than the scalar kernel; making the stride a
  template parameter (all indices compile-time, loops unrolled) made it 4.4× faster (MobileNetV2 N=8 depthwise
  2.4 → 0.55 ms on the Mac). Same lesson as GPT-2's attention (fully unrolled: 3× faster, `docs/models/gpt2.md`).
- **Tiled kernels starve on small M.** A 32×32-tile GEMM at M = 1 runs on ⌈N/32⌉ threadgroups that each walk all of
  K (MNIST 784→128: 192 µs); split K across a threadgroup instead (`gemm_bias_smallm_f32`). The timeline's GPU lane
  and the dispatch grids in the report show this at a glance.
- **Mac-tuned tile choices don't transfer to the iPhone.** Check both: the steel GEMM that wins at M = 1024 on the
  Mac loses to the plain 32×32 kernel on the phone.

## Formats

### Raw profile (runtime → tools) [built]

`Executable::takeProfileJson()` / `CompiledModel._exe.take_profile()` / `RemoteDevice.take_profile(mid)`:

```json
{"version": 1, "uses_gpu": true, "num_exec_ops": 1001,
 "ops": [[op, "conv1d_lc_f32_gpu", "gpu", num_operands, [arg ranks], [arg dtypes]], ...],
 "calls": [{"call": 0, "total_ns": 126701917, "gpu_mode": "stream", "gpu_timestamps": true,
            "kernels": [[op, cpu_t0, cpu_t1, gpu_t0, gpu_t1, [ints], cpu_wait], ...],
            "events": [[op, "commit" | "sync_to_cpu" | "sync_to_gpu" | "finish", t0, t1], ...],
            "dispatches": [[op, "lk_conv1d_lc_f32", gx, gy, gz, tx, ty, tz, threadgroups], ...],
            "memory": [{"op": 0, "kind": "plan", "total": 1096704, "arena": 1654784, "align": 256,
                        "buffers": [[size, start, end, offset], ...]},
                       {"op": 996, "kind": "alloc", "bytes": 883200, "output": true}]}]}
```

Times are ns from the call start; GPU times are -1 when not measured; `op` is the instruction index in the exec
region, which is also the line `exec_line + 1 + op` of the final IR. Python: `exe.set_profile(level, gpu_serialize)`;
C++: `Executable::setProfile(ProfileOptions{1, false})`. Remote protocol: `PROFILE` (7), `TAKE_PROFILE` (8),
`GPU_INSPECT` (9), see `include/lokinfer/remote/server.h`.

### Run directory [built]

`run.json` (`schema: "lokinfer-prof/1"`): `kind` (`lokinfer` | `torch`), `model`, `case`, `device`, `backend`,
`created`, `machine_state`, `host`, `settings`, `summary`, `kernels`, `kernels_by_shape`, `ops` (lokinfer),
`categories`, `dispatches` / `memory` / `ir` (lokinfer), `timeline`, `notes`, `files`. Next to it:
`raw_profile.json`, `ir/NN-pass.mlir`, `report.html`, and for torch `torch_trace.json`, `torch_key_averages.txt`.
The analysis is in `python/lokinfer/prof/analysis.py` (pure Python, unit-tested in `tests/tools/`).

## Planned

- Init-region profile (weight preparation): today only exec calls are recorded.
- Xcode GPU capture (`.gputrace`) on request, for the shader profiler's per-line view (GUI to open it).

## Comparing against another engine (llama.cpp)

The method that made Qwen3-ASR faster than llama.cpp on every Mac GPU case (interleaved cooled A/B, graph debug
dumps, the baseline's own kernels compiled into a standalone metallib and benchmarked next to ours on cold weights):
docs/impl-notes/beating-llama-cpp.md; tools in bench/llama_compare/.
