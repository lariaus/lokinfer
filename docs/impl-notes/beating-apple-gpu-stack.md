# Apple's closed-source GPU stack (MPS, MPSGraph, Core AI, Core ML): benching, profiling, learning from it, beating it

> Profiling tools: `tools/prof-lokinfer` (Rust) is the profiler; `tools/prof-lokinfer-legacy` is the Python tool it replaced (the same commands and run format, kept as the reference of the parity tests); see [docs/profiling.md](../profiling.md) "Two profilers".

Started 2026-11-14 (I4.60, user request). Companion to [beating-llama-cpp.md](beating-llama-cpp.md) (open-source
competitors). This note is about the stacks we can't read: how to measure them fairly, how to see what they run, how
to turn that into our own faster kernels, and when it is OK to use them instead (policy at the end).

## 1. What exists (GPU only)

| stack | what it is | how a model reaches it | inspectable |
|---|---|---|---|
| **MPS** (MetalPerformanceShaders) | kernel library: GEMM / GEMV (`MPSMatrixMultiplication`, `MPSMatrixVectorMultiplication`, `MPSNDArrayMatrixMultiplication`), convs, ... | called per op (lokinfer already does for some f32 GEMMs: kernels/gpu/mps.mm) | system metallibs (AIR) |
| **MPSGraph** | graph compiler on Metal: fusion, memory planning, picks MPS or generated kernels | build a graph, `compile` to an `MPSGraphExecutable`, `encode` | its executables / packages (`mpsExecutable.mpsgraphpackage`) |
| **Core AI** (WWDC 2026, iOS / macOS 27) | Core ML's successor; GPU path = MPSGraph; composite ops (SDPA, RoPE, RMSNorm) | `coreai-torch` / Apple's coreai-models exporter -> `.aimodel` (-> `.aimodelc`) | Instruments "Core AI" template, the MPSGraph package inside `.aimodelc` |
| **Core ML** | older framework, stateful programs (KV cache as `MLState`), fused SDPA | coremltools convert -> `.mlpackage` -> `.mlmodelc` | Instruments "Core ML" template |

MLX is Apple-made but open source (read its source: beating-llama-cpp.md section 5).

## 2. Benchmarking them fairly

Rules (same as the open baselines): same model and weights in f16, same inputs, f32 accumulation where ours has it,
one process per variant, idle cool-down per case, median of rounds, outputs verified, placement verified.

- **Kernel level** (cheapest, do first): `bench/llama_compare/mps_vs_ours.swift` runs ours, MPS (`MatrixVector`,
  `MatrixMultiplication`, `NDArray MatMul`) and a compiled MPSGraph matmul on the model's shapes, cold weights
  (>= 256 MB of copies), interleaved, error vs f64 printed per variant. Env: `SWZ` (our swizzles), `TILES` (extra steel
  tiles), `ALIB` / `AKERNELS` (an experimental metallib's kernels).
  - **MPSGraph: compile with `optimizationLevel = .level0`.** Level 1 may run all-f16 work on the Neural Engine
    (philipturner's GEMM gist), which is not a GPU number.
  - Time MPS / ours by command-buffer GPU time; MPSGraph by wall time over many calls (it may split command buffers).
- **Whole model, Core AI:** Apple's coreai-models exporter (`coreai.llm.export <hf dir> --experimental --compression none
  --compute-precision float16`; the default is 4-bit). Time it two ways:
  - Apple's `llm-benchmark` (`swift build -c release --product llm-benchmark`), `--inference-engine-variant
    coreai-sequential` (one synchronous step per token, like us) and `coreai-pipelined` (3 steps in flight, GPU argmax:
    report it, label it, don't compare it 1:1);
  - our harness `<baselines>/qwen3asr-coreai` (Swift, public Core AI API: `AIModel(contentsOf:options:)` with
    `.gpu` + `expectFrequentReshapes`, `loadFunction`, KV states via `InferenceFunction.MutableViews.insert`), iOS app +
    Mac CLI, prints `RESULT coreai <case> median min`. Validated on the Mac against llm-benchmark (within ~3 %).
- **Whole model, Core ML:** Apple's stateful recipe (KV cache as registered buffers -> `ct.StateType`, fused SDPA from a
  macOS 15 target, `RangeDim` shapes, `CPU_AND_GPU`), timed by the same harness (`coreml` engine) or Python `predict`.
- **iPhone:** install the harness app (same bundle id as LokiHost; redeploy LokiHost after), copy models with
  `devicectl device copy to --domain-type appDataContainer` file by file, launch with `--console`. Core AI on the phone:
  copy the `.aimodel` and let it specialize on the device (first load ~2 min, cached); the AOT `.aimodelc` is ~3x the
  weights (MPSGraph stores them per entry point: 9 GB for a 3.4 GB model).

## 3. Verifying before any number counts

- **Outputs:** greedy tokens vs torch f32 on real prompts (Apple's `llm-runner --raw-tokens ... --sampling-strategy
  greedy` for Core AI; our check scripts for 1-layer exports at q = 1 / 16 / 17 / 401 / 2048 + decode steps).
  Dynamic-shape lowering bugs exist (Core AI issue #84; a plain-torch RoPE gave a wrong prefill on the GPU).
- **Placement:** "prefer GPU" still allows the Neural Engine. Record the run with Instruments:
  `xcrun xctrace record --template "Core AI" --instrument "Neural Engine" --instrument "Metal Application" --launch -- ...`
  (add `--device <UDID>` on the phone, launching the app's bundle id with its arguments), then
  `xctrace export --xpath '//table[@schema="ane-hw-intervals"]'`: zero rows = GPU only. The CoreAIProfile table shows
  which backend ran (`call.MPSGraph`).
- **Their quirks we hit:** the Python Core AI runtime can't set `expectFrequentReshapes` (the full model crashed in an
  MPSGraph assertion: use Swift); `position_ids` must cover the whole sequence so far (the cache offset is
  `len(position_ids) - len(input_ids)`); KV state shape is `[layers, 1, kv_heads, cap, head_dim]`; transformers 4.x
  misreads HF v5 configs' RoPE base (`rope_parameters`) and makes the torch reference wrong.
- **Dynamic shapes on iOS:** give every dynamic tensor one source of its length. Core ML on the iPhone aborted on a
  multiply whose operands' `?` dims came from two places (ids and an `arange(q_len)`); the Mac's compiler accepted it.
  Derive positions from the input tensor (`cumsum(ones_like(ids))`) instead. The error is only in the app's console
  (`devicectl device process launch --console`), not in crash logs.

## 4. Seeing what a closed kernel does

1. **Name it.** Record a loop of the op with `xctrace record --template "Metal System Trace"` and export the
   `metal-shader-profiler-shader-list` table, filtered to your process: it lists the pipeline names (MPSGraph's f16
   matmul on the M2 Max: `NDArrayMatrixMultiplyNNA14`). A `MTLCaptureManager` .gputrace also works but is binary.
2. **Find its library.** `grep -l <kernel name>` over `/System/Library/Frameworks/MetalPerformanceShaders.framework/**/
   *.metallib` (MPSNDArray's `default.metallib` for the NDArray kernels).
3. **Read its structure, not its code.** `prof-lokinfer metal air-stats --metallib <that metallib> <kernel>` (loads /
   stores per address space, MMAs, barriers, function-constant predicates) and `prof-lokinfer metal air ...` for the
   intrinsic histogram. NNA14: zero plain device loads, 33 `air.simdgroup_async_copy_2d`, f32-accumulating
   `simdgroup_matrix_8x8_multiply_accumulate`, 13 function-constant predicates (shape-specialized). Registers
   (`metal regs`) may fail on system libraries (air-tt).
4. **Compare limiters.** GPU counters (Instruments' Metal counters or `prof-lokinfer counters` for ours) side by side on
   the same shape: occupancy, ALU vs memory limiter, L1 / last-level hit rates. Do this before guessing a rewrite.
5. **Measure the in-model value first.** `LOKINFER_DEBUG_SKIP_KERNELS` bounds what removing / speeding a kernel can
   give; MPS can be dropped into the model for a direct A/B (`gpu.native_apple_kernels` + `f16.mps_gemm_min_rows`).

## 5. Replicating / beating

- **Keep our fusions in the comparison.** Apple's matmul beat ours by 5-8 % bare at 2048 rows, but only GEMMs with no
  epilogue or a residual (MPS's third source, beta 1) could move to it; in-model the gain was ~0 % on the Mac and
  -0.9 / -1.4 % on long iPhone prefill. Judge in-model.
- **Copy structure, then tune for our shapes.** Tried: async-copy tiles (MFA's IR-rename recipe,
  research-apple-kernel-libs.md section 3): our first version was 12-30 % slower, so async copies alone are not their
  edge. Next attempts: counters first (section 4.4), then their specialization (function-constant M / N / K, no bounds
  code in aligned tiles).
- **Whole-model wins come from the weakest kernel class.** Core AI beat us only on iPhone prefill 300 s; the profile
  pinned it on long-context attention (GEMMs were at the measured peak). Unguarded full-block K / V loads and a
  GQA-paired attention kernel were the response (I4.60f): full-block loads -2.4 %, 8 simdgroups -1.8 %, GQA pairing
  failed (+4..+38 %); the last ~2 % came from MPS on the >= 1024-row GEMMs after our GEMM levers failed (section 6).
- **Side findings count:** benchmarking our own tiles next to Apple's found our 64x64 steel tile slower than 32x32 below
  ~1500 rows -> per-graph tile thresholds, encoder -2.8..-6.7 %, prefill 111 s -5 % (I4.56).

## 5b. Attempts log (what moved, what didn't)

| target | attempt | result |
|---|---|---|
| Mac 2048-row GEMM (MPSGraph's NNA14) | swizzle, 128x64 / 64x128 tiles, own async-copy GEMM | no gain / +12..30 %; closed by in-model bound (<= 0.3 %) |
| iPhone long-context attention (vs Core AI) | unguarded full-block K / V loads | -2.4 % at prefill 300 s (kept) |
| same | 8 simdgroups per threadgroup | -1.8 % (kept, iphone-gpu default) |
| same | GQA-paired simdgroups (one K / V load for both q heads) | +4..+38 % (spills; opt-in only) |
| same | fast::exp2 softmax | no gain (reverted) |
| iPhone >= 1024-row GEMMs (vs MPS) | tensor split-K 2 / 4, swizzle 0 / 2 / 3, 128x128 tile | +0..+2.5 % / +8..+11 %: failed -> MPS behind gpu.native_apple_kernels (-1.5 / -2.1 % at prefill 111 / 300 s) |
| Mac prefill attention (vs MLX steel, I4.58) | counters side by side; loader / select overhead cuts; fast::exp2 | no gain (reverted); closed by bound |

## 6. Using Apple's kernels (policy)

User (2026-11-14): Apple kernels are allowed for ops where we **tried and failed** to beat them, behind an option.
lokinfer: master switch `gpu.native_apple_kernels` (default 0); per-op settings (`f16.mps_gemm_min_rows`) only act when
it is 1. Record the tried-and-failed evidence next to any default that turns it on (runtime_options.json `_why_`).

In use (2026-11-14): iphone-gpu only, `gpu.native_apple_kernels = 1` + `f16.mps_gemm_min_rows = 1024` for the LM graphs
(`encoder:f16.mps_gemm_min_rows = 0`: no gain there), after split-K, swizzle and tile attempts failed (section 5b).
Mac: off (in-model value <= 0.3 %).

## 7. Results so far (2026-11-14)

| | Mac GPU | iPhone GPU |
|---|---|---|
| MPS GEMV / GEMM | ours faster on every shape | MPS >= 1024 rows in-model -0.9 / -1.4 % (prefill 111 / 300 s; opt-in) |
| MPSGraph matmul | faster than ours only at 2048 rows (3-8 %) | - |
| Core AI | behind us everywhere (decode 14.3-16.4 ms sync / 11.4-14.5 pipelined vs ours 9.9-11.6) | behind everywhere: prefill 300 s 1512 vs our 1570 -> 1494.8 (two attention changes + MPS for >= 1024-row LM GEMMs; I4.60f) |
| Core ML | behind everywhere (closest prefill 300 s, ours -6.6 %) | behind everywhere (prefill 300 s 1681 vs our 1494.8; decode 46-103 vs 32-37 ms) |

Code / data: bench/llama_compare/mps_vs_ours.swift, `<baselines>/qwen3asr-coreai`, docs/impl-notes/research-core-ai.md,
results.html rows "Core AI", "Core AI pipelined", "Core ML".
