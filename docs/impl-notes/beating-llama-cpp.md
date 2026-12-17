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

### Q4_0 decode GEMV: `bench/llama_compare/gemv_q40_vs_llama.swift` (Gemma 4 31B shapes, 2026-12-14)

llama.cpp's `kernel_mul_mv_q4_0_f32` (18-byte `block_q4_0`, f32 x / out) against our `lk_q40_gemv_ks_*` (planar q u8
[N, K/2] + f16 scales [N, K/32], f16 x / out), every `LK_Q40_GEMV` instantiation (4x4, 4x2, 2x4, 8x1 and the v32 ones
4x2, 8x2, 4x4, 2x4, 4x8), on the 9 decode shapes of Gemma 4 31B (N x K: 8192 / 4096 / 16384 / 2048 / 43008 / 262144
x 5376, 5376 x 8192 / 16384 / 21504).

- llama.cpp's dispatch as in ggml-metal-device.cpp / ggml-metal-ops.cpp for ne11 = 1: function constants nsg = 2
  (`N_SG_Q4_0`), ne12 = r2 = r3 = 1, split = false; nr0 = 4 rows per simdgroup; no threadgroup memory; grid
  ceil(N / 8) x 1 x 1, threads 32 x 2 x 1. Ours as `encodeGemvQ8` in f16_gpu.cpp (buffers x, q, sc, bi, out, res,
  params {k, n, has_res}; ceil(N / R) threadgroups of SG x 32).
- The same random weights in both layouts. Before timing, per shape: llama.cpp vs a CPU reference on 32 rows (1e-3
  of max |out|), then every variant of ours vs llama.cpp on all rows (1e-2 of max |out|); a failure aborts.
- Timing as above: distinct copies >= 256 MB per variant (one copy for the 793 MB head), variants alternating in each
  round, serial dispatches, GPU timestamps, median of 9 rounds. A full run takes ~20 s.

```
K=<baselines>/llama.cpp/ggml/src
xcrun -sdk macosx metal -std=metal3.2 -O3 -I $K -I $K/ggml-metal -I $K/ggml-metal/kernels \
  -c $K/ggml-metal/kernels/mul_mv.metal -o mul_mv.air && xcrun -sdk macosx metallib mul_mv.air -o llama_mul_mv.metallib
swiftc -O bench/llama_compare/gemv_q40_vs_llama.swift -o gemv_q40_vs_llama
scripts/lk-lock /tmp/lokinfer-bigmodel.lock ./gemv_q40_vs_llama llama_mul_mv.metallib build/lokinfer.metallib [NxK]
```

The optional last argument runs one shape (e.g. `8192x5376`). Output: one line per shape (MB, copies, GB/s, check
errors), then a table shape | llama us | best ours (name) us | ours/llama | per-variant us. First run (Mac, 2026-12-14):
ours ahead on all 9 shapes, ours/llama 0.865 .. 0.950 (4x4 best on 6 shapes, 4x2 on 2, 8x2v32 on 2048 x 5376); 8x1 and
4x8v32 lose to llama.cpp on most shapes.

### Q4_0 prefill GEMM: `bench/llama_compare/mm_q40_vs_llama.swift` (Gemma 4 31B shapes, 2026-12-15)

llama.cpp's Q4_0 x f32 `mul_mat` at ne11 = M rows vs our `gemm_q40_opt_f16_gpu` (`runGemmQ8NoRes`) at M = 16 / 128 /
512 / 2048 on the 6 projection shapes (N x K: 8192 / 16384 / 43008 x 5376, 5376 x 8192 / 16384 / 21504).

- llama.cpp's choice on an M2-class GPU (no tensor API: `ggml_metal_has_tensor` is Apple10+ only), as
  ggml-metal-ops.cpp `ggml_metal_op_mul_mat_impl` + ggml-metal-common.cpp + ggml-metal-device.cpp do it: the few-row
  MMA test comes first (`ggml_metal_op_mul_mat_use_mma`: Q4_0, 2 <= M <= 16), so M = 16 runs
  `kernel_mul_mv_mma_q4_0_f32_nt<NT>_rt2` (NSG 8 for N > 6144 else 16, NT = 4 halved to min(16384 / (NSG RT 256),
  N / 1024), constants 2300.. {nsg, 1, 1, 1, ne00 = K, add = false}, smem NSG NT RT 256 B, grid ceil(N / 8NT) x
  ceil(M / 16), threads 32 x NSG); M > 16 runs `kernel_mul_mm_q4_0_f32` (64 x 32 tile, constants 700.. bc_inp / bc_out,
  smem 6144, grid ceil(M / 32) x ceil(N / 64), threads 32 x 4). `mul_mv_ext` (2..8 rows) never runs here.
- Ours with the code defaults (`prepareQBits(40)`; Gemma's runtime_options.json sets none of these keys): M <= 16
  `lk_q40_gemm_fr_<NT>x2_hd` (encodeFewRowsQ8's NSG / NT rule); M <= 1024 `lk_q40_gemm_64x64x32_2x2_hd` with constant
  40 (every shape here has >= 128 64-tiles at M >= 128); M = 2048 `lk_f16_dequant_q40` into the f16 [N, K] scratch +
  `lk_f16o_gemm_64x64_nt` (constant 41), both dispatches timed together. Alternatives: the other few-row NT, non-_hd,
  the direct tiles 32x32 / 64x32 / 128x64 / 128x32, split-K at target 512 (where it applies), and the other side of the
  direct / dequant switch.
- Checks before timing, per (shape, M): every variant vs a CPU reference on 3 rows (2e-2 of max |ref|) and vs
  llama.cpp's output on all M x N values (2e-2 of max |llama|). Timing: cold weights (copies >= 256 MB per variant),
  variants alternating per round, serial dispatches, GPU timestamps, median of 7 rounds (5 at M = 2048). ~4 min.

```
K=<baselines>/llama.cpp/ggml/src
for f in mul_mm mul_mv_mma; do xcrun -sdk macosx metal -std=metal3.2 -O3 -I $K -I $K/ggml-metal -I $K/ggml-metal/kernels \
  -c $K/ggml-metal/kernels/$f.metal -o $f.air; done && xcrun -sdk macosx metallib mul_mm.air mul_mv_mma.air -o llama_mm_q40.metallib
swiftc -O bench/llama_compare/mm_q40_vs_llama.swift -o mm_q40_vs_llama
scripts/lk-lock /tmp/lokinfer-bigmodel.lock ./mm_q40_vs_llama llama_mm_q40.metallib build/lokinfer.metallib [NxK|all] [M]
```

First run (M2 Max, 2026-12-15), ours default / llama.cpp (GPU time per call):

| shape (N x K) | M = 16 | 128 | 512 | 2048 |
|---|---|---|---|---|
| q 8192 x 5376 | 0.986 | **1.014** | 0.957 | 0.911 |
| qkv / global q 16384 x 5376 | 0.992 | 0.977 | 0.942 | 0.910 |
| o 5376 x 8192 | 0.947 | 0.930 | 0.947 | 0.922 |
| global o 5376 x 16384 | 0.957 | 0.926 | 0.950 | 0.920 |
| gate+up 43008 x 5376 | 0.997 | 0.947 | 0.943 | 0.909 |
| down 5376 x 21504 | 0.956 | 0.914 | 0.951 | 0.927 |

- One loser: q 8192 x 5376 at M = 128 (1.014; the 32x32 tile there 0.986). M = 16 is near parity on the N > 6144
  shapes (0.986 .. 0.997: both sides pick the same NT 4 / NSG 8 tiling); there `fr_2x2_hd` was faster on q (0.910).
  On the N = 5376 shapes at M = 16 the forced `fr_4x2_hd` (NSG 8) beat the default `fr_2x2_hd` (NSG 16) by 3-4 %.
- M = 512: the non-_hd 64x64 was 0.5-1.5 % faster than the default _hd on every shape. M = 2048: dequant + steel beats
  the direct 64x64 by 3-5 % (the default's choice is right there). Split-K (S 2-4) beat the default 64x64 at M = 128
  only on q (1501 vs 1532 us; 32x32 faster still), and lost on o / global o / down.
- The q 8192 x 5376 M = 128 cell ran at ~7.5 TF/s on both sides vs ~5.5-6 elsewhere; re-run that cell alone
  (`8192x5376 128`) before acting on it.

### K-quants + Q8_0, M = 1 .. 2048: `bench/llama_compare/mm_qk_vs_llama.swift` (Qwen3.8 27B shapes, 2026-12-17)

The same harness for Q4_K / Q5_K / Q6_K / Q8_0 (format argument) against llama.cpp master 3c7ab9a
(`<baselines>/llama.cpp-master`), on the Qwen3.8 27B projections (N x K: gate 17408 x 5120, down 5120 x 17408, qkv
10240 x 5120, q 6144 x 5120, out 5120 x 6144, k 1024 x 5120) at M = 1 / 16 / 128 / 512 / 2048. Random valid llama.cpp
blocks, converted on the CPU to our planar layouts (as models/llama3/gguf.py planar_q4_k / planar_q5_k / planar_q6_k /
split_q8_0). llama.cpp per M (M2 class): M = 1 `kernel_mul_mv_<t>_f32` (nsg / nr0 from ggml-metal-impl.h); M = 16 the
few-row MMA `kernel_mul_mv_mma_<t>_f32_nt<NT>_rt2` (Q5_K has its own kernel with ne00 as a constant; Q4_K / Q6_K / Q8_0
at RT 2 the generic one); M > 16 `kernel_mul_mm_<t>_f32`. Ours = runGemmQ8NoRes defaults (`lk_<p>_gemv_ks_4x4s` /
`lk_q80_gemv_ks_8x1`, `lk_<p>_gemm_fr_<NT>x<RT>_hd` / `lk_q80_gemm_fr_*`, the direct 64x64 / 32x32 GEMM up to 1024 rows,
dequant + steel above). `--alts` adds alternatives, `--check-only` runs only the checks (CPU reference on 3 rows +
llama.cpp on all values, 2e-2; all 4 formats x 6 shapes x 5 M passed, 2026-12-17). Our bytes are 1-2.5 % above
llama.cpp's (the unpacked 6-bit scales); M = 1 GB/s is per side's own bytes.

```
K=<baselines>/llama.cpp-master/ggml/src
for f in mul_mm mul_mv_mma mul_mv; do xcrun -sdk macosx metal -std=metal3.2 -O3 -I $K -I $K/ggml-metal -I $K/ggml-metal/kernels \
  -c $K/ggml-metal/kernels/$f.metal -o $f.air; done && xcrun -sdk macosx metallib mul_mm.air mul_mv_mma.air mul_mv.air -o llama_mm_qk.metallib
swiftc -O bench/llama_compare/mm_qk_vs_llama.swift -o mm_qk_vs_llama
scripts/lk-lock /tmp/lokinfer-bigmodel.lock ./mm_qk_vs_llama llama_mm_qk.metallib <lokinfer.metallib> q5k [NxK|all] [M,M..|all] [--alts] [--check-only]
```

First run (M2 Max, 2026-12-17, Q5_K gate 17408 x 5120), ours default / llama.cpp: M = 1 0.697 (170.0 vs 243.7 us: 369
vs 251 GB/s), 16 0.361 (507.7 vs 1404.6 us; `fr_2x2_hd` 0.316), 128 0.821 (2974 vs 3624 us), 512 0.778 (12867 vs 16537
us; 128x64 direct 0.716, dequant + steel 0.752). llama.cpp's Q5_K few-row MMA reaches only ~2 TF/s here (in line with
its in-model prefill 16 of 298.8 ms).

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
