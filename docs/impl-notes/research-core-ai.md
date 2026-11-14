# Core AI (Apple, WWDC 2026) as a GPU baseline for the Qwen3-ASR LM decoder (todo I4.60e)

2026-11-14, M2 Max, macOS 27.0.1, Xcode 27.2 (SDK MacOSX27.2). Research and toy checks only: nothing here loads
the 1.7B model. **Measured** = run on this Mac; everything else is quoted from the cited sources.

## 1. Python conversion toolchain

`TorchConverter(...).add_exported_program(ep).to_coreai()` comes from **`coreai-torch`** (Apple, BSD-3, repo
github.com/apple/coreai-torch, docs https://apple.github.io/coreai-torch). It is not coremltools.

| package | version (PyPI, 2026-11-14) | requires-python | role |
|---|---|---|---|
| `coreai-torch` | 0.4.3 (0.4.0-0.4.3) | >=3.11 | torch.export -> Core AI converter, composite ops, custom Metal kernels |
| `coreai-core` | 1.0.0b3 (pre-release only, so `pip index versions` needs `--pre`) | >=3.11,<3.15 | `coreai.authoring` (AIProgram, AIModelAsset) and `coreai.runtime` (Python bindings of the OS runtime: AIModel, NDArray, SpecializationOptions) |
| `coreai-opt` | 0.4.0 | >=3.11,<3.15 | compression (not needed for f16) |

- **Install (measured, works):** `uv venv -p python3.13 venv && uv pip install coreai-torch==0.4.3 torch==2.9.0`.
  - `coreai-torch` pulls in `coreai-core==1.0.0b3` (wheels cp311-cp314, macosx_26_0_arm64).
  - Without a pin it also pulls in torch 2.15, which makes `coreai_torch/__init__.py` warn: `_TORCH_MAX_VERSION = "2.13.0"`.
  - Apple's LLM repo pins `torch==2.9.0`, `transformers==5.12.1`, `coreai-core==1.0.0b3`, `coreai-torch==0.4.3` and
    `coreai-opt==0.4.0` (github.com/apple/coreai-models `python/pyproject.toml`).
- **LLM exporter:** github.com/apple/coreai-models.
  - Command: `uv run coreai.llm.export <HF id or registry name> --platform macOS --compression none --compute-precision float16 [--max-context-length N] [--num-layers N] [--experimental]`.
  - The macOS default compression is 4-bit, so f16 needs `--compression none`.
  - `--num-layers` truncates the model for debugging.
  - Options are listed in `python/src/coreai_models/llm/export.py`.
- **Ahead-of-time compile:** `xcrun coreai-build compile M.aimodel --platform macOS|iOS --preferred-compute gpu
  [--expect-frequent-reshapes] [--architecture h18p] --output dir/`.
  - The tool ships in the Metal toolchain cryptex (`xcrun --find coreai-build`).
  - It produces one `.aimodelc` per GPU architecture, and iOS needs this step.
  - **Measured:** it compiled the toy for all 22 macOS archs (h13*-h18g) in 2 s.
  - Docs: https://developer.apple.com/documentation/coreai/compiling-core-ai-models-ahead-of-time

### Toy proof (measured, scratch only)

The toy is one Qwen3-style decoder layer: hidden 256, 4 q heads / 2 kv heads, head_dim 64, fused QKV, fused QK-norm,
SwiGLU, random f16 weights. The KV cache is a registered buffer written in place
(`k_cache[:, :, off:seq_len] = k`). The query length is dynamic (`torch.export.Dim`), and
`offset = position_ids.shape[-1] - x.shape[1]`, which is Apple's trick from `models/macos/qwen3.py`.

Conversion and asset:
- Converted with `add_pytorch_module(..., externalize_modules=[ExternalizeSpec(RMSNormImpl,"rms_norm",...), ExternalizeSpec(RoPE,"rope",...), ExternalizeSpec(SDPA,"scaled_dot_product_attention",...)], state_names=["k_cache","v_cache"])`, in about 2 s on the CPU.
- `coreai-build inspect` shows:
  - inputs `x: Float16 1×?×256` and `position_ids: Int32 1×?`
  - states `k_cache`, `v_cache: Float16 1×2×64×64`
  - output `y: 1×?×256`

Each run is prefill 5 tokens, then 2 decode steps, compared against torch eager f16:

| run | result |
|---|---|
| GPU-preferred, all three composites | max abs diff 0.002 on outputs and on the in-place KV state (output magnitude ~4). One GPU check of a few seconds, under the bench lock. |
| CPU-only, composite RoPE | `inferenceFailed(-1)` (fails on the CPU) |
| CPU-only, RMSNorm + SDPA composites, plain-torch RoPE | 0.012 |
| GPU, plain-torch RoPE | **wrong prefill (diff 1.94)**, correct decode (0.012) |

**Use the composite RoPE on GPU and check every shape against torch.** The plain-torch RoPE result above is a dynamic-shape
lowering bug of the same family as apple/coreai-models issue #84 (stateful dynamic prefill nondeterministic for query
length >16). Apple's own `initialize_rope` comment cites a runtime mis-lowering of the composite RoPE for *partial*
rotary (rdar://178555985); ours is full rotary.

The same GPU run logged `ANECCompile() FAILED ... MLIR MPS to ANEC conversion failed` three times, then produced
correct output (see blocker 1).

The toy scripts are in the session scratch dir, not in the repo.

## 2. Runtime API (Swift only)

The SDK has **no C or Objective-C headers**. `CoreAI.framework` is Swift-only:
`Modules/CoreAI.swiftmodule/*.swiftinterface` contains just `@_exported public import CoreAIDelegates`.

The real interfaces are in `$SDK/System/Library/SubFrameworks/{CoreAIRuntime,CoreAIDelegates,CoreAIAsset,...}.framework/Versions/A/Modules/*.swiftmodule/arm64e-apple-macos.swiftinterface`.
They use Swift 6.4 experimental features (`~Copyable`, `~Escapable`, Span, lifetimes).

The CoreAIAsset TBD lists MetalPerformanceShadersGraph as an allowed client, and the GPU path compiles through MPSGraph:
the toy's error path ran in `com.apple.MetalPerformanceShadersGraph/mpsgraph-*`. So Core AI GPU = MPSGraph underneath,
which relates to I4.60b.

To use it from lokinfer (C++), we need a small Swift CLI or a Swift shim with `@_cdecl` exports.

A Python runtime (`coreai.runtime`) also exists: `asset.executable(SpecializationOptions...)`, then
`await fn({"x": NDArray(np)}, state={...})`. It is fine for correctness checks but not for timing.

### Loading and the compute unit

From `CoreAIDelegates.swiftinterface`:

```swift
extension AIModel {
  public init(contentsOf modelURL: URL, options: SpecializationOptions = .default) async throws
  public static func specialize(contentsOf:options:cache:cachePolicy:) async throws -> AIModel
  public func loadFunction(named functionName: String) throws -> InferenceFunction?
  public static var deviceArchitectureName: String { get }
}
public enum ComputeUnitKind { case cpu, gpu, neuralEngine }
public struct SpecializationOptions {
  public static let `default`: SpecializationOptions
  public static let cpuOnly: SpecializationOptions
  public init(preferredComputeUnitKind: ComputeUnitKind)
  public var allowedComputeUnitKinds: Set<ComputeUnitKind> { get }   // read-only
  public var expectFrequentReshapes: Bool
}
```

- **There is no GPU-only switch.** Only CPU-only exists.
  - `SpecializationOptions(preferredComputeUnitKind: .gpu)` still has `allowed = {cpu, gpu, neuralEngine}`
    (measured via the Python binding).
  - Ops that the preferred unit does not support fall back to the other allowed units
    (https://developer.apple.com/documentation/coreai/specializationoptions).
  - Apple's LLM loader (`swift/Sources/CoreAIShared/Runtime/ModelStructure.swift`:85-95) uses
    `.gpu + expectFrequentReshapes = true` for dynamic-shape LLMs.
- Placement must be checked after the fact, with the Core AI Debugger app or the Instruments Core AI template
  (https://developer.apple.com/documentation/coreai/inspecting-debugging-and-profiling-core-ai-models).
- The first load specializes the model, which is slow, and caches the result in `AIModelCache.default`.
  Clear it with `deleteEntries(for:)` to force re-specialization.

### Calling a function (from `CoreAIRuntime.swiftinterface`)

```swift
// synchronous-style (awaits completion)
func run(inputs: [String: NDArray], states: consuming MutableViews = .init(), outputViews: consuming MutableViews = .init()) async throws -> Outputs
// asynchronous: enqueue on a ComputeStream (wraps an MTLCommandQueue), returns AsyncValues immediately
func encode(inputs: [String: AsyncValue], states: consuming AsyncMutableViews = .init(), outputViews: consuming AsyncMutableViews = .init(), to stream: ComputeStream) throws -> [String: AsyncValue]
final class ComputeStream { init(commandQueue: any MTLCommandQueue); func currentWorkCompleted() async }
```

- **Zero-copy MTLBuffers:**
  - Inputs: `AsyncValue(unsafeBuffer: MTLBuffer, byteOffset:, scalarType: .float16, shape:, strides:)`.
  - States (KV cache) and outputs: `AsyncMutableValue(unsafeBuffer: ...)`.
  - For the `run` path: `NDArray.MutableView(metalBuffer:...)` and `NDArray.View(metalBuffer:...)`.
  - IOSurface and Span variants also exist.
  - Scalar types include float16, bfloat16, float32, int32 and fp8/fp4.
- **Stateful KV cache:**
  - Convert with `state_names=[...]`. The state is a registered buffer that is mutated in place.
  - Bind it per call with `AsyncMutableViews.insert(&value, for: "k_cache")` (or the `MutableViews` equivalent).
  - Core AI updates the bound buffer in place, so we own the buffer and its max length.
  - Apple's layout is `[n_layers, B, H_kv, max_S, D]` f16, one tensor for K and one for V. Apple's custom op is
    `coreai::mutable_slice_update` / `mutable_cache_update_and_fetch` (`python/src/coreai_models/primitives/_ops.py`);
    the plain buffer slice assignment also works (toy).
  - The InfoQ article's `AICacheModel` is really `AIModelCache`, the *specialization* cache. It is not a KV cache.
- **Shapes:**
  - Dynamic dims come from `torch.export.Dim`. Note: a Dim whose max equals the cache length tripped a
    `64*q != 4096` guard; use max-1.
  - One graph serves prefill (q = chunk) and decode (q = 1). Specialization re-optimizes per new shape unless
    `expectFrequentReshapes` is set.
  - Static, enumerated graphs are the ANE path (iOS `--max-context-length`, chunked static); they are not needed on GPU.
  - Apple's macOS Qwen3 export has two entry points, both dynamic over query length and context:
    - `main`: logits. In `prefill_mode` Apple returns no logits.
    - `prefill`: no outputs.
- **Timing a single synchronous forward:**
  1. Keep all inputs, states and outputs as pre-bound MTLBuffers.
  2. Per step: `t0`, then `let out = try fn.encode(..., to: stream)`, then `await stream.currentWorkCompleted()`, then
     read the token, then `t1`.
     - Alternative: `try await fn.run(...)`.
  3. Warm up first, because specialization is cached per shape.
  4. Apple's `llm-benchmark` (`swift/Sources/Tools/benchmark/BenchmarkMain.swift`) times:
     - prompt tok/s = prompt / TTFT
     - decode tok/s = (n-1) / (t_last - t_first)
     - It uses the pipelined engine.

## 3. Composite ops and custom kernels

- `coreai_torch.composite_ops`: `SDPA(scale, is_causal, window_size)`, `RoPE(scale, base, dims, interleaved)`,
  `RMSNorm(dim, eps, n_heads)` / `RMSNormImpl(eps)`, `GatherMM`, `GatedDeltaUpdate`.
- **They only survive as composites when externalized.** Use `add_pytorch_module(..., externalize_modules=[ExternalizeSpec(target_class=SDPA, composite_op_name="scaled_dot_product_attention", composite_attrs=["scale","is_causal","window_size"]), ...])`.
  - Apple's list is in `python/src/coreai_models/export/externalize.py`:27-52: rms_norm (axes, eps), rope (scale,
    base, dims, interleaved), scaled_dot_product_attention, gather_mm, gated_delta_update.
  - Without externalization they decompose into primitive ops.
  - **The converter does not pattern-match `F.scaled_dot_product_attention` or a hand-written RMSNorm**; the model must
    be re-authored with these modules.
  - Apple re-authors Qwen3 itself (`python/src/coreai_models/models/macos/qwen3.py`): fused qkv_proj, fused QK RMSNorm
    with `n_heads = H + H_kv`, composite RoPE on the fused QK, composite SDPA.
- **SDPA:**
  - Supports GQA natively (do not pre-repeat K/V).
  - `is_causal` with q_len != k_len uses the **lower_right** mask (`_sdpa.py` CausalVariant), which is right for a
    prefill chunk after the cache.
  - Also supports a sliding window and sinks.
- **Custom Metal kernels (experimental):**
  - `coreai_torch.TorchMetalKernel(name, input_names, result_names, src=<MSL body>, torch_defn=..., metal_params=[MetalParameter(...)], template_dtypes=...)`, then `converter.register_custom_kernels([...])`.
  - `converter.register_torch_lowering(...)` adds custom lowerings.
  - Guide: https://apple.github.io/coreai-torch/main/guides/custom-metal-kernels.html. WWDC26 session 325 covers it.

## 4. Public benchmarks (github.com/john-rocky/apple-silicon-llm-bench; continued in john-rocky/edge-llm-bench)

- **Conversion:** `coreai.llm.export ... --platform macOS --compression 4bit --compute-precision float16 --experimental`.
  All their Core AI numbers are **INT4**, not f16.
- **Engine:** Apple's `CoreAILM` `EngineFactory`, which picks `coreai-pipelined` for dynamic GPU bundles.
- **Mac numbers** come from Apple's `llm-benchmark` (512 prompt / 1024 gen); iPhone numbers from their app.

What **"pipelined"** means (`swift/Sources/CoreAILanguageModels/InferenceEngines/CoreAIPipelinedEngine.swift`):
- `pipelineDepth = 3` (line 28) and `PipelineGate(capacity: pipelineDepth)` (line 648).
- The decode input token is read from the previous step's GPU output buffer, "no CPU write needed" (line 986), and
  argmax / top-k runs on the GPU with MPSGraph.
- Each step is `encode(...)` "commits + uses runAfterSyncPoint (no stream wait) — enables true pipelining" (line 1072).
  The token reaches the CPU in a completion callback.
- **So up to 3 decode steps are in flight, and the CPU never waits for a token before enqueuing the next step.** It is
  not a synchronous step, and it hides all CPU-side per-step overhead. EOS is noticed a few steps late.

Their numbers (INT4, decode tok/s, prefill in parentheses):

| device | model | Core AI GPU | MLX |
|---|---|---|---|
| M4 Max, macOS 27 beta, 2026-06 | Qwen3-0.6B | 484 (9,396) | 432 |
| M4 Max | Qwen3-4B | 145.4 | 145.8 |
| M4 Max | Qwen3-8B | 94.1 | 90.0 |
| M4 Max, coreai-torch 0.4.1 (July) | Qwen3-1.7B | 298.2 | n/a |
| iPhone 17 Pro | Qwen3-0.6B | 193.3 cold | 178.8 |
| iPhone 17 Pro | Qwen3-1.7B | 67.6 warm (457.6) | 65.1 |

- The "2.47x MLX" figure is a macOS-26-exported 0.6B artifact: 1,116 vs 455. A macOS-27 export gives 484.
- The repo's `methodology/coreai-export-lowering.md` attributes this to a different INT4 lowering (native quantized
  Linear vs explicit dequantize), **not to the runtime**.
- Their own logs show session-to-session MLX swings of up to 35 %.

Issues to know (apple/coreai-models):
- #84: nondeterministic stateful dynamic prefill for q > 16, even in fp16.
- #124: iOS GPU-pipelined KV ≥ 2048 gives corrupt output.
- #212: the pipelined engine fails with fixed-length-1 logits graphs.
- #312: GPU command-buffer failures are silently ignored.

## 5. Feasibility and plan

**Feasible.** The Qwen3-ASR LM is exactly Qwen3-1.7B:
- 28 layers, hidden 2048, 16/8 heads, head_dim 128, QK-norm, RoPE θ 1e6.
- **Plain 1-D positions** (no M-RoPE), tied lm_head (`research-qwen3-asr.md` §4).

So Apple's own `models/macos/qwen3.py` re-authoring and `coreai.llm.export` apply as they are. The only difference is
audio embeddings spliced into the prefill.

Steps:
1. **Environment.** A separate venv: Python 3.13, `coreai-torch==0.4.3`, `torch==2.9.0`, `transformers==5.12.1`, and a
   coreai-models checkout. **Not** lokinfer's `.venv`.
2. **One layer.**
   - Write the LM weights as a HF `Qwen3ForCausalLM` dir: `config.json` from the thinker `text_config`, plus the
     `model.*` and `lm_head` safetensors (tied).
   - Export with `coreai.llm.export <dir> --platform macOS --compression none --compute-precision float16 --num-layers 1 --max-context-length 4096 --experimental`.
   - Run `main` with the Python runtime under the bench lock (GPU-preferred) and compare against torch.
   - Shapes: q = 1, 16, 17, 64, 401, 2048, plus decode at several offsets. Per #84, test above 16.
3. **Whole LM.** Export all 28 layers. f16 is about 3.4 GB of weights, plus the KV cache (8 heads × 128 × 2 × 28 × 2 B
   ≈ 115 KB per token). Follow the big-model memory rules: one job at a time, watch swap.
4. **Swift harness.**
   - Location: lokinfer `bench/coreai/`, a SwiftPM CLI against the macOS 27 SDK.
   - Setup: `AIModel(contentsOf:, options: .init(preferredComputeUnitKind: .gpu))` with
     `expectFrequentReshapes = true`, then `loadFunction("main")`. Pre-allocate MTLBuffers for ids, position ids,
     the K/V states and the logits.
   - **(a) Synchronous step**, like-for-like with lokinfer: per step, `encode` → `currentWorkCompleted` → CPU argmax
     (or GPU argmax plus a 4-byte read) → next.
   - **(b) Pipelined**: Apple's `llm-benchmark -p N -g M`, run as is on our exported bundle.
   - Timing: time-based warm-up, ≥30 runs / ≥2 s median, under `lk-lock /tmp/lokinfer-macbench.lock`.
   - Cases: decode at our dashboard context lengths, and prefill chunks of 401 and 2048.
5. **Verify.**
   - Greedy tokens vs our golden transcript for the 30 s clip, using the audio-spliced prefill.
   - Simplest path: a `prefill_embeds` variant of Apple's wrapper (the same model, `forward(inputs_embeds, position_ids, k, v)`).
   - Alternatively, Apple's engine has an `InputEmbeddings.swift` / `embedModel` path.
   - For timing only, prefill with token ids of the same length; the cost is the same apart from one gather.
6. **Placement check.** Confirm all-GPU placement with Instruments (the Core AI template) and the Metal System Trace.
7. **iPhone, later.** `coreai-build compile --platform iOS --preferred-compute gpu --architecture <arch>`, then the same
   Swift CLI in an app. Watch #124 for KV ≥ 2048.

Blockers and risks:
1. **No hard GPU-only switch.** Preferred-GPU still allows CPU and the ANE. The toy run tried ANE compiles; they failed
   and the run fell back. Placement must be verified per export, and a CPU or ANE segment would invalidate "GPU only".
2. **Dynamic-shape correctness bugs.**
   - The plain-torch RoPE gave a wrong GPU prefill in the toy.
   - Issue #84.
   - Every shape must be checked against torch before any number counts.
3. **Swift-only API**, with experimental noncopyable/lifetime features. It needs Xcode 27.2's Swift 6.4 and no
   C/ObjC header; bridge it via `@_cdecl` if lokinfer must call it in-process.
4. **Pipelined vs synchronous.** Third-party "pipelined" numbers overlap three steps and do GPU sampling. We must
   report both modes, and compare (a) against our synchronous decode, and (b) against a pipelined lokinfer decode if
   we build one.
5. **Toolchain churn.**
   - Pre-release `coreai-core 1.0.0b3`.
   - coreai-torch was validated only up to torch 2.13.
   - Exports from different OS versions perform differently (the 0.6B 2.3x swing).
   - Record the coreai-core, coreai-torch and OS versions with every number.

## 6. Measured on the Mac GPU (2026-11-14, I4.60e)

What was actually done (scratch dir, not the repo):
1. HF dir from the Qwen3-ASR snapshot: `model.language_model.*` -> `model.*`, f16, `text_config` + Qwen3ForCausalLM.
2. `coreai.llm.export <dir> --experimental --platform macOS --compression none --compute-precision float16
   --max-context-length 8192 [--num-layers 1]` (1 layer: 1.7 min; 28 layers: ~3 min, 3.4 GB).
3. 1-layer check through the Python runtime vs torch f32: prefill q = 1 / 16 / 17 / 64 / 401 / 2048 and 2 decode steps
   each: max rel err 4.5e-4..6.9e-4, argmax equal everywhere. Gotcha: `position_ids` must cover the whole sequence so
   far (the graph takes the cache offset from `len(position_ids) - len(input_ids)`), not just the new positions.
4. The 28-layer model **crashes in the Python runtime** (MPSGraph assertion "MLIR pass manager failed ... operand #0
   does not dominate this use", raised from its Neural Engine validation path), also from an AOT-compiled
   `.aimodelc` (`coreai-build compile --preferred-compute gpu --architecture h14s`): the Python binding cannot set
   `expectFrequentReshapes`. Apple's Swift engine (gpu + expectFrequentReshapes) runs it fine.
5. Correctness of the full model: Apple's `llm-runner --raw-tokens ... --sampling-strategy greedy`: 24 greedy tokens
   identical to torch f32 `generate` on a 46-token and a 368-token text prompt.
6. Placement: `xctrace record --template "Core AI" --instrument "Neural Engine"` of llm-benchmark: 0 `ane-hw-intervals`
   rows; Core AI's profile shows only `call.MPSGraph` -> GPU only.
7. Timing: `llm-benchmark -p T -g n -n 3 --inference-engine-variant coreai-sequential|coreai-pipelined`, 8 s idle per
   size, T / n = each clip's prompt length / golden token count. First load specializes ~40-60 s (cached after).

Results (rows on results.html, table in docs/models/qwen3-asr.md): lokinfer ahead in every case, also of the pipelined
engine: decode 9.85-11.60 ms vs sequential 14.3-16.4 / pipelined 11.4-14.5; prefill 2 s 26.7 vs 45.1 ms, 300 s 1529 vs
1739 ms (pipelined).

## 7. Core ML (the older stack) on the GPU, I4.60c (2026-11-14)

Recipe: Apple's "On Device Llama 3.1 with Core ML" (machinelearning.apple.com/research/core-ml-on-device-llama): KV
cache as registered buffers -> Core ML states, fused SDPA (macOS 15+ target), flexible query / mask lengths
(`ct.RangeDim`), fp16, `CPU_AND_GPU`. Our own minimal Qwen3 torch module (fused qkv / gate|up, QK-norm, RoPE from the
mask length, last-row logits only, like lokinfer's prefill / decode), `torch.jit.trace` + coremltools 9.0
(torch 2.7.0, Python 3.12, scratch venv). Gotchas:
- SDPA operands must share a dtype: keep the torch module in fp32 with fp16 state buffers (cast on write / read) and
  let `compute_precision=FLOAT16` lower everything; fp16 weights + fp16 cache failed (key fp32 vs query fp16).
- transformers 4.57 (coremltools' torch range) does not read the v5 `rope_parameters` of the HF config: the torch
  reference silently used RoPE base 10000 (errors ~0.15) until `cfg.rope_theta = 1e6` was set.
- 1-layer check vs torch f32: max rel err 5e-4..2.3e-3 at q = 1 / 17 / 401 / 2048 + 2 decode steps, argmax equal;
  one outlier (0.18) at the 3-key context after a 1-token prefill only.
- 28 layers: conversion ~1 min (12 GB RSS peak), check vs torch f32 at q = 17 / 401 + 2 decode steps: 6e-4..8e-4
  (one 4.6e-2 outlier), argmax equal. Timing (scratch cml_bench.py, Python predict, 8 s idle per case): decode
  14.05 / 13.62 / 13.86 / 15.07 / 16.79 / 21.04 / 34.18 ms at the 2..300 s contexts, prefill 61.2 / 72.6 / 99.6 /
  188.1 / 323.9 / 590.6 / 1638.0 ms: behind lokinfer and behind Core AI on decode; decode slows fast with context
  (34 ms at C = 4860: the cache is read in full, repeat_interleave'd for GQA, every step). Placement not traced
  (`CPU_AND_GPU` excludes the Neural Engine; some ops may run on the CPU). Rows "Core ML" on results.html.
- iPhone crash (I4.60g, 2026-11-14): not memory. iOS MPSGraph aborted at the first predict with
  `'mps.multiply' op operands don't have broadcast-compatible shapes` (the RoPE multiply) then `shape for TensorData is
  not static`: cos / sin came from `arange(q_len)`, a second dynamic dim that the iOS compiler can't match to q's (the
  Mac accepted it). Fix: positions from the ids tensor itself (`cumsum(ones_like(ids[0])) - 1 + start`), same accuracy
  (1-layer check unchanged). Also: KV capacity 5120 (was 8192; enough for C = 4860) and one MLState per case in the
  harness.
