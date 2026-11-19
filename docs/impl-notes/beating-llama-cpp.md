# How lokinfer was made faster than llama.cpp (and MLX Swift) on Qwen3-ASR (Mac GPU 2026-11-13, iPhone GPU 2026-11-14)

> Profiling tools: `tools/prof-lokinfer` (Rust) is the profiler; `tools/prof-lokinfer-legacy` is the Python tool it replaced (the same commands and run format, kept as the reference of the parity tests); see [docs/profiling.md](../profiling.md) "Two profilers".

A method note for the next time a baseline beats us. Goal (user): faster than llama.cpp on every dashboard case, same
f16 weights on both sides. Starting point: decode and short-prompt prefill 2-10 % behind; end of the day: every Mac GPU
case ahead (decode -12..-24 %, prefill -10..-23 %, e2e -19 %, encoder -43..-60 %; docs/models/qwen3-asr.md).
The per-experiment record is in docs/optimization-diaries/kernel-f16-gemv-gemm.md, kernel-decode-attention.md and
qwen3-asr-f16-mac-gpu.md; this note is the method.

## 1. Make the comparison trustworthy before reading anything into it

- **Interleave, never compare one run of each.** `bench/llama_compare/ab_llama.sh OUT ROUNDS case...` alternates the
  llama.cpp CLI harness (bench/models/bench_qwen3asr_baselines.py, "llama.cpp Metal") and our bench
  (bench/models/bench_qwen3asr.py) for several rounds and prints median-of-rounds and best call per case.
- **Cool the GPU before each case.** The M2 Max GPU slows 15-40 % within seconds of sustained load and recovers after
  ~8 s idle (a raw Swift GEMM loop shows it with no runtime at all). Without a cool-down a case's numbers depend on the
  work that ran just before it (the encoder, an untimed prefill), in both engines. `LOKINFER_BENCH_COOL_S=8` makes both
  harnesses idle before every case (the Python timeit and the llama.cpp CLI's timeit read the same variable);
  perfdb.record() writes it into the row's notes when set. Dashboard rows for both engines were recorded this way.
- **Look at best call as well as median**; a loss that only shows in medians is often heat.
- **Settings A/B: one process per variant.** `bench/llama_compare/setting_ab.sh OUT ROUNDS decode|prefill "sizes"
  name=ENV=value ...` (driver qwen_step.py). Several graphs alternating calls in one process were 3x slower and not
  comparable (each graph had its own copy of the weights until I4.49, and alternating thrashes residency).
- Don't explain a loss away ("busy machine", "12-bit was off") without measuring it.

## 2. See exactly what llama.cpp runs

- The baseline source is pinned locally: `<baselines>/llama.cpp` (b12125, LOKINFER_PIN.txt). Read the code that runs,
  not the docs: ggml/src/ggml-metal/ggml-metal-ops.cpp (kernel choice + dispatch grid), ggml-metal-device.cpp (pipeline
  constants: nsg, nr0, smem), ggml-metal-tuning.cpp (per-device tables), kernels/*.metal, src/models/qwen3*.cpp.
- `GGML_METAL_GRAPH_DEBUG=2 GGML_METAL_FUSION_DEBUG=1` on the CLI harness prints every encoded node of every graph,
  which ran concurrently, and what was fused: one Qwen decode step = 536 dispatches, 142 concurrent, only
  rms_norm+mul fused (we run ~7 per layer). Dispatch count was not the gap.
- `test-export-graph-ops -m <gguf> -c 256 -ub 149 -b 149 -o ops.txt` + `test-backend-ops perf -b MTL0 --test-file
  ops.txt` give llama.cpp's per-op times on our model's exact ops. Caveat: it repeats one op on the same weights, so
  they sit in the 48 MB SLC (decode GEMVs showed 430-576 GB/s, above DRAM peak): good for prefill GEMMs, misleading
  for bandwidth-bound decode.
- Two source-reading agents (decode / prefill), each told to cite file:line on both sides and rank changes, found the
  structural differences fast (GEMV work split, last-layer row pruning, per-device attention tuning).

## 3. Microbenchmark their kernel against ours, same harness, cold weights

The decisive step. Compile llama.cpp's kernel source into a standalone metallib and dispatch it with exactly its
function constants, grid and threadgroup memory, next to our kernels, in one Swift harness:

```
K=<baselines>/llama.cpp/ggml/src
xcrun -sdk macosx metal -std=metal3.2 -O3 -I $K -I $K/ggml-metal -I $K/ggml-metal/kernels \
  -c $K/ggml-metal/kernels/mul_mv.metal -o mul_mv.air && xcrun -sdk macosx metallib mul_mv.air -o llama_mul_mv.metallib
swiftc -O bench/llama_compare/gemv_vs_llama.swift -o gemv_vs_llama
./gemv_vs_llama llama_mul_mv.metallib <lokinfer.metallib>        # mm_vs_llama.swift likewise with mul_mm.metal
```

- Function constants (`FC_MUL_MV` = 600: nsg, nxpsg, ne12, r2, r3, split; `FC_MUL_MM` = 700: bc_inp, bc_out, ne12,
  ne13, r2, r3) and the args structs (`ggml_metal_kargs_mul_mv` / `_mul_mm`) come from ggml-metal-impl.h and
  ggml-metal-device.cpp; the grids from ggml-metal-ops.cpp.
- **Cold weights:** distinct copies of each weight >= 256 MB, rotated per dispatch, so every read comes from DRAM as
  in a real decode step. **Same clock state:** all variants interleaved in rounds of the same command-buffer pattern;
  GPU timestamps; median of 7-9 rounds.
- Result that settled decode: llama.cpp's `kernel_mul_mv_f16_f32_4` beat every GEMV we had (our [K, N] +5..+27 %, our
  [N, K] +0..+4 %). The structural reason (read in its source): K is split across 4 simdgroups for 2 rows per
  threadgroup (one pass per row, many requests in flight), where ours streamed whole rows per simdgroup.

## 4. Do better than what they do, then re-check in-model

- Copy the idea, not the code: `lk_f16o_gemv_ks_<SG>x<R>` (K split, our epilogues) beat their kernel by 3-10 % per
  shape (8 simdgroups x 1 row was best on M2). Then go further than they do: rmsnorm folded into the same single pass
  (`lk_f16o_rmsi_gemv_ks`, -4 % decode; they run a separate rms_norm dispatch).
- Things they do in the graph matter as much as kernels: last-layer row pruning (their qwen3 graph keeps only the
  output row after the last attention; -2..-4 % prefill).
- Their small-M GEMM (`kernel_mul_mm`) vs our steel tiles per shape showed ours already won the narrow shapes; the
  wins came from fixing our edge handling (partial last M tile moved up instead of bounds-checked loads, -1..-7 %),
  split-K for o / down, and re-tuning the SwiGLU split after that.
- Every kernel change: per-shape microbench -> settings A/B in-model -> golden transcripts (token-identical s2..s111)
  and the kernel tests with the setting forced -> make it the device default in models/qwen3_asr/runtime_options.json
  with a `_why_` entry.
- Things that did NOT transfer (measured, kept opt-in or dropped): their NE = 4 decode attention layout (they use it
  only on Apple10; slower on M2), a GEMM with no threadgroup memory (ThunderMittens' M2 design: +36..+1000 %), more
  prefill attention threadgroups, our port of their mul_mm structure (+2..+4 % vs their own kernel).

## 5. The iPhone (2026-11-14, I4.50): llama.cpp and MLX Swift

Same method, plus what the phone added:
- **A/B per process on the phone** (`bench/llama_compare/iphone_setting_ab.py ROUNDS "cases" base NAME=key=val,...`):
  each variant is a fresh bench process with `--set` settings, waits for thermal nominal, cooled 8 s per case.
- **MLX had the better small-M prefill GEMM.** Its source (mlx steel_gemm_thin_nax: 32 x 32 blocks, K split 4, B read
  straight from device memory through the Metal 4 tensor API) was read and ported (`lk_f16t_gemm_thin_nt`), used for
  M <= 128: prefill 2 s -19 % with the SwiGLU split re-tuned. Closed-source baselines are not needed when the
  competitor's kernels are open: read the kernel that wins for the shape you lose on.
- **Harness parity:** their e2e loops on the device; ours made one RPC per token. An on-device greedy loop (server
  message `Greedy`) removed +4 ms per token. Check the loop, not only the kernels.
- **The biggest decode win was not a kernel.** The bench's decode 30 s was "bimodal": steady 32.7 or 35.7 ms per
  process, with identical per-kernel GPU times. Command-buffer timestamps per call (CB_TIMES / `RemoteDevice.cb_times`)
  showed the GPU idle 2.4-3.4 ms between our 2-kernel early-commit buffer and the rest of the step (the CPU encode
  ran ~2x slower in those processes). llama.cpp commits its first max(64, 10 % of nodes) nodes; a 16-kernel first
  segment (`gpu.early_commit`) fixed it: decode -2..-10 %. Before blaming kernels or memory layout (we tested cache
  size, page faults, address-space reservation first: all no-ops), measure the gaps between command buffers.
- Re-check earlier decisions after such a fix: NE = 4 attention had been picked in the gap regime and lost afterwards.

## 6. Checklist for the next baseline

1. Interleaved A/B with a cool-down; list the losing cases (median and best call) on the full results page, not the
   dashboard subset.
1b. Harness parity (who loops where, one RPC per step?) and per-call command-buffer gaps (CB_TIMES) before kernels.
1c. Compute the floor of every losing case (weight + KV bytes / measured bandwidth for decode, FLOPs / measured
    TFLOP/s for prefill) and write it next to both engines' numbers: it says which cases kernel work can still move.
2. Graph-level dump of the baseline (dispatches, fusions, concurrency) vs our profile (prof-lokinfer run, per-dispatch
   times with --dispatch-times).
3. For each losing op class: their kernel compiled standalone vs ours, exact launch parameters, cold data, interleaved.
4. Read their source for the structural difference; build our version; beat their kernel in the microbench first.
5. In-model A/B (one process per variant) with the transcript checked in the same run, correctness (golden + tests), default per device, record both engines'
   dashboard rows the same way.
6. Write each experiment into the diaries (wins and failures), and the method into this note if it changed.

## 7. Going faster next time (lessons from the Mac and iPhone efforts, 2026-11-13 / 14)

What cost the most time, and the shortcut that would have avoided it. Times from docs/worklog.md.

**Order of attack.** The wins came in this order of size per hour: harness / runtime (greedy loop on the device,
command-buffer gaps, cool-down protocol) >> reading the winning competitor kernel for the exact losing shape (MLX thin
GEMM: -19 % prefill 2 s) > settings re-tune after each structural change (split thresholds, split-K: -1..-4 %
each, minutes) > writing new kernel variants from our own ideas (most were no gain). Start at the top.

**Diagnosing "our numbers jump around":**
- `LOKINFER_BENCH_DIST=1` prints every timed call. Steady inside a process but different between processes =
  runtime state (command-buffer gaps, residency, CPU encode), not kernels and not heat. Heat drifts within a process.
- Then CB_TIMES (`RemoteDevice.cb_times`) right away: one probe showed the 2.4-3.4 ms gap. Before it, most of a 51-min block went
  to plausible memory hypotheses (KV capacity, page faults, address-space reservation: one deploy + revert) that a
  per-kernel profile had already ruled out (identical GPU times).
- A decode step's wall time minus the sum of its kernels' GPU times is the budget for runtime fixes; look at it first.

**Copy the competitor's runtime choices, not only kernels.** llama.cpp's first command buffer holds
max(64, 10 % of nodes) nodes, ours held 2: the biggest iPhone decode win (-2..-10 %) was one setting. List their
commit strategy, buffers in flight, concurrency and fusion (section 2) as carefully as their kernels.

**Don't port shapes blindly.** MLX's decode attention uses 32 x gqa threads per threadgroup; ours with 4 simdgroups
was no faster on the iPhone (-0.1..+0.7 %). A kernel at 87 % of peak in the profile (rms qkv GEMV) did not give
time back with 2 rows per threadgroup either. Port what wins *their* microbench on *our* shape, after section 3.

**Too-good results are bugs until the output is checked.** `gpu.replay = 1` measured e2e -51 %: the transcript
diverged at token 2 (host code reads the position; replay freezes it, I4.51). Every A/B that touches the runtime or
the loop checks the transcript in the same run.

**Re-validate per device and after every structural fix.** Early commit 16 did nothing on the Mac; NE = 4 attention,
chosen while the gap existed, lost once it was gone. Defaults live per device in runtime_options.json with a `_why_`.

**Keep the baseline honest and current.** Margins of ~1 % (iPhone decode 111 / 300 s) are within process-to-process
noise; before claiming them, re-measure the baseline's rows under the same cool-down protocol (llama.cpp re-measured
slightly slower than its older rows, so ours were conservative; record that either way). Check the full results page,
not the dashboard subset: 14 of 25 iPhone cases were losing while the dashboard looked fine.

**Stop when at the floor.** iPhone decode 2 s is 31.68 ms vs a ~30.7 ms bandwidth floor (97 %): more decode-kernel
work there has a ~3 % ceiling; prefill (MLX's 2-21 % margins) is where effort still pays.

**Machine time (for planning).** iPhone deploy round trip with on-device tests ~4-5 min; an iPhone process-per-variant
A/B pays graph load + thermal-nominal wait + 8 s cool per case for every variant and round (time the first round, then
size the rest); recording all 25 iPhone
GPU rows cooled ~10 min (01:15-01:25); Mac in-model A/B a few minutes. Use one probe script with an open-ended loop and
read it per round instead of many short runs.

## 8. Apple's own closed-source GPU stack (2026-11-14, I4.60): how to measure it, what we learned

Full playbook: [beating-apple-gpu-stack.md](beating-apple-gpu-stack.md). Summary:

- **Which Apple stacks exist for a GPU-only comparison:** MPS (kernel library), MPSGraph (graph compiler; Core AI's GPU
  path runs on it), Core AI (WWDC 2026, Core ML's successor) and Core ML. MLX is Apple-made but open source.
- **Kernel level first (cheapest):** bench/llama_compare/mps_vs_ours.swift puts MPS / MPSGraph / MPSNDArray matmuls next
  to ours on the model's shapes (cold weights, interleaved, error vs f64). Compile MPSGraph at optimization level 0:
  level 1 may silently run all-f16 work on the Neural Engine.
- **Find Apple's kernel:** Metal System Trace's shader list (metal-shader-profiler-shader-list table) names it
  (NDArrayMatrixMultiplyNNA14 on the M2 Max); `prof-lokinfer metal air-stats --metallib <system MPSNDArray
  default.metallib> <kernel>` shows its structure (there: async-copy tiles, function-constant specialized).
- **Whole model:** Core AI via Apple's coreai-models exporter (f16 needs `--compression none`), timed with Apple's
  llm-benchmark (sequential = synchronous like us; pipelined keeps 3 steps in flight) and with our own harness
  (`<baselines>/qwen3asr-coreai`, Mac + iPhone); Core ML via Apple's stateful-KV recipe. Verify outputs (greedy tokens vs
  torch) and placement (Instruments: no ane-hw-intervals) before any number counts.
- **Fusion decides the in-model value:** Apple's matmul won bare (5-8 % at 2048 rows) but only qkv / o / down could
  move to it without unfusing (MPS's third source carries the residual); in-model it was ~0 % on the Mac and -0.9..-1.4 %
  on long iPhone prefill. Judge Apple kernels in-model with our fusions kept.
- **Policy (user):** use Apple kernels only where we tried and failed to beat them, behind `gpu.native_apple_kernels`.
  Used once so far: iPhone LM GEMMs >= 1024 rows (our split-K, swizzle, 128x128 tile all lost), which put prefill 300 s
  ahead of Core AI (1494.8 vs 1512 ms).
- **Outcome (2026-11-14):** lokinfer ahead of MPS / MPSGraph whole-model use, Core AI and Core ML in every Qwen GPU case,
  Mac and iPhone.
- **Debug iOS-only failures from the app console**, not crash logs: Core ML's iPhone abort was an MPSGraph dynamic-shape
  check printed only on `devicectl device process launch --console`.
- **Time sinks to avoid:** the Python Core AI runtime can't set expectFrequentReshapes (the full model crashed there; use
  Swift); transformers 4.x reads the HF v5 config's RoPE base wrongly (fake 0.15 errors); AOT Core AI bundles store the
  weights per entry point (9 GB for a 3.4 GB model) - too big for the phone, load the .aimodel instead; the s300 token-48
  mismatch is the documented f16 near-tie, not a regression (check docs before bisecting).
