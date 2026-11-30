# Reference baselines: what they are and how they are measured

Every bar on the perf dashboard ([perf-dashboard.md](perf-dashboard.md), `perf/results.json`) whose impl does not
start with `lokinfer` (and is not `target`) is a **reference baseline**: the same model, run through another
framework, on the same device class. This page explains each one: what the framework is, where its copy of the
model comes from, how it is run and timed on each device, what makes it comparable, and how to reproduce it.

Hardware: **Mac** = M2 Max (`Mac CPU` / `Mac GPU`); **iPhone** = iPhone 18 Pro Max (iPhone19,3, iOS 27.0,
UDID `<udid>`; `iPhone CPU` / `iPhone GPU`). Everything is f32, except Qwen3-ASR-1.7B, which runs in f16 on every
device and in every framework (§ 8).

`<baselines>` is the separate checkout holding the baseline harnesses (key `baselines_dir` in `lokinfer.local.json`,
env `LOKINFER_BASELINES`); `<udid>`, `<team-id>` and `<bundle-id>` are the keys `iphone_udid`, `ios_team_id`,
`ios_bundle_id` ([benchmarking.md § Local configuration](benchmarking.md#local-configuration)).

Related pages: [impl-notes/iphone-baselines.md](impl-notes/iphone-baselines.md) (iPhone baselines in full detail),
[impl-notes/research-models.md](impl-notes/research-models.md) §8 (non-Kokoro Mac baselines, result table),
[impl-notes/research-kokoro.md](impl-notes/research-kokoro.md) §5 (Kokoro framework survey),
[impl-notes/kokoro-port-plan.md](impl-notes/kokoro-port-plan.md) (Kokoro targets).

## 1. Coverage (from `perf/results.json`, 2026-11-01)

Reference impls per model × device. `target` (an artificial goal, never a baseline) is not listed.

| model | Mac CPU | Mac GPU | iPhone CPU | iPhone GPU |
|---|---|---|---|---|
| Qwen3-ASR-1.7B (f16, § 8; 2026-11-06) | torch eager, torch.compile, llama.cpp | torch MPS, torch.compile MPS, MLX, MLX Swift (Mac CLI), llama.cpp Metal, Core AI (+ pipelined), Core ML (LM only, 2026-11-14) | llama.cpp | MLX Swift, llama.cpp Metal, Core AI, Core ML (LM only, 2026-11-14) |
| Llama 3 f16 (§ 9; 2026-11-16): 8B Mac, 1B iPhone | — | torch MPS, MLX, llama.cpp Metal, Core AI | — | MLX Swift, llama.cpp Metal, Core AI |
| Llama 3 8-bit (§ 9; 2026-11-17): 8B Mac, 3B iPhone | — | MLX (the mlx-community checkpoints), llama.cpp Metal Q8_0 (converted from the bf16 originals: same 8.5 bits / weight); Core AI: no int8 preset | — | MLX Swift (decode C=8192 dies: phone memory), llama.cpp Metal Q8_0 |
| Llama 3 4-bit (§ 9c; 2026-11-18): 8B Mac, 3B iPhone | — | MLX (the mlx-community checkpoints), llama.cpp Metal Q4_0, Core AI (macOS 4-bit preset, INT4 per block of 32) | — | MLX Swift, llama.cpp Metal Q4_0 |
| Kokoro-82M | torch eager, torch.compile, ExecuTorch XNNPACK | torch MPS, torch.compile MPS, MLX, MLX Swift | ExecuTorch XNNPACK | MLX Swift |
| ResNet-18 | torch eager, torch eager tuned, torch.compile | torch MPS, torch.compile MPS, MLX | in progress (ExecuTorch XNNPACK) | none yet |
| MobileNetV2 | torch eager, torch.compile | torch MPS, torch.compile MPS, MLX | in progress (ExecuTorch XNNPACK) | none yet |
| DCGAN G | torch eager, torch eager tuned, torch.compile | torch MPS, torch.compile MPS, MLX | in progress (ExecuTorch XNNPACK) | none yet |
| DCGAN D | torch eager, torch eager tuned, torch.compile | torch MPS, torch.compile MPS, MLX | in progress (ExecuTorch XNNPACK) | none yet |
| GPT-2 124M | torch eager, torch.compile | torch MPS, torch.compile MPS, MLX | in progress (ExecuTorch XNNPACK) | none yet |
| MNIST MLP | torch eager | torch MPS | in progress (inputs prepared only) | none yet |

"In progress" = `<baselines>/other/` holds the shared inputs, weights and torch references for every
non-Kokoro model (`prep_data.py`) and ExecuTorch XNNPACK `.pte` programs for ResNet-18, MobileNetV2 and DCGAN G/D
(`export_et.py`); no iPhone harness run and no dashboard entries exist yet. No iPhone GPU reference exists for any
non-Kokoro model. The coverage rule (every model gets all four cards, each with measured baselines) is in
[perf-dashboard.md](perf-dashboard.md#card-headline-and-coverage).

**Not on the dashboard:** ONNX Runtime has no entries, nor Core ML for the models other than Qwen3-ASR (its LM: "Core
ML" and "Core AI" rows on the Mac and iPhone GPU, § 8.2). ONNX Runtime 1.31.1 was tried once for Kokoro
(research-kokoro.md §5.2: CPU EP ~2× slower than torch eager; CoreML EP fails to run the model) and not for the
other models (research-models.md §8: not installed). Core ML conversions of Kokoro are documented but not measured
(research-kokoro.md §5.3).

## 2. The apples-to-apples rule

A baseline number is recorded only if it does the same job as lokinfer:

1. **Same model and weights, f32.** Kokoro-82M v1.0 (`hexgrad/Kokoro-82M` @ `f3ff357`); torchvision
   `ResNet18_Weights.IMAGENET1K_V1`, `MobileNet_V2_Weights.IMAGENET1K_V2`; HF `hussamalafandi/DCGAN_CelebA` @
   `0c4e26b8`; HF `openai-community/gpt2` @ `607a30d7` (sdpa). Each framework's f32-ness is checked, not assumed
   (per-framework checks below).
2. **Exact reference inputs.** Kokoro: the cases of `models/kokoro/reference.py` (`R.load_case`: ids wrapped in
   `[0, …, 0]`, the voice row `ref_s`, `speed`). Other models: `np.random.default_rng(0)` inputs from
   `bench_other_baselines.py:make_inputs`.
3. **Same work.**
   - Kokoro: the output must be exactly the reference length, 600·F samples (same durations ⇒ same frame count ⇒
     same generator work). A framework that predicts its own durations may land one frame off: within 0.2 % the
     entry is recorded with the F difference in its notes, beyond that it is not recorded. The iPhone harnesses
     go further and **force** the reference durations.
   - Other models: the output is verified against torch eager CPU, rel err = max|y − ref| / max|ref| ≤ 1e-3,
     else not recorded (DCGAN D is verified on its pre-sigmoid logits, because the sigmoid saturates to 1.0).
4. **E2E per call.** One full forward per timed call, median after warm-up, with the GPU synced inside the call.
5. **Machine state recorded.** Low Power Mode, power source and thermal state go into each entry's `state`; the
   dashboard flags ⚠ when LPM is on, on battery, or thermal is not nominal. A ⚠ number must be re-measured.

## 3. Frameworks

### 3.1 torch eager (CPU) and torch MPS (Mac GPU)

**What.** PyTorch eager mode: each op dispatched from Python to ATen kernels as it executes. CPU uses PyTorch's
own CPU kernels (8 intra-op threads on the M2 Max); `torch MPS` is the same eager model on the `mps` device
(Metal Performance Shaders / MPSGraph). torch **2.14.1** in lokinfer's `.venv`. Mac only.

**Kokoro** (`bench/models/bench_kokoro.py`). The model is the `kokoro` package's `KModel` (kokoro 0.7.16) loaded
from the hexgrad snapshot (`R.load_model()` on CPU; a second `KModel` moved to `mps`). The timed function
`torch_infer` is english-practice's exact `kokoro_model.infer()` math: build `input_ids` from the ids, BERT, duration
encoder, LSTM, durations (predicted by the model itself), alignment, F0/N, text encoder, decoder, `.cpu()` readback
(which also syncs MPS). torch eager CPU **is** the reference implementation, so its durations equal the reference
ones by construction. Timing (`bench_kokoro.timeit`): ≥ 2 calls and ≥ 1 s of warm-up, then ≥ 7 calls and ≥ 2 s
measured, median. The first call's output length is checked against the reference (`length_check`, the §2 rule) for
both CPU and MPS; MPS's own durations matched the reference on every case so far (torch.compile too).

**Other models** (`bench/models/bench_other_baselines.py`, research-models.md §8). Models built with torchvision /
the pytorch/examples DCGAN classes (strict `load_state_dict`) / HF `GPT2LMHeadModel`; `eval()`, `inference_mode`.
GPT-2 prefill uses `use_cache=False, logits_to_keep=1`; decode runs one token at position 512 against a 512-token
`DynamicCache` built untimed and cropped back after each step. Timing: 3 warm-ups, then ≥ 10 runs and ≥ 2 s (≤ 1000),
median of per-call times; `torch.mps.synchronize()` inside each MPS call; inputs and outputs stay on the device.

**MNIST MLP** (`bench/models/bench_mnist.py`). `mnist_mlp.torch_reference()`, inputs `default_rng(0)`,
`inference_mode`; each round = mean over N calls sized for ~0.2 s, median of 7 rounds after 3 warm-ups; MPS
synced per call.

### 3.2 torch eager tuned (Mac CPU)

torch eager with **NNPACK disabled** (`torch.backends.nnpack.flags(enabled=False)`) and the model and input in
**channels_last** (research-models.md §4.4). Only for ResNet-18 and DCGAN G/D: skipped for MobileNetV2 (its
depthwise convs get 3–8× slower) and GPT-2 (no convs). Same harness and verification as §3.1. It exists because
default eager hits pathological NNPACK paths (DCGAN D N=64: 429 ms eager vs 18.7 ms tuned).

### 3.3 torch.compile and torch.compile MPS

**What.** PyTorch 2's compiler (TorchDynamo graph capture + Inductor codegen), same torch 2.14.1. Mac only.

- **Kokoro** (`bench/models/bench_kokoro_baselines.py --compile`): `m.decoder` and `m.bert` wrapped in
  `torch.compile(..., dynamic=True)`, the rest eager (as measured in research-kokoro.md §5.2). The first call
  compiles (untimed) and its output length is checked against the reference (`length_check`); then the
  `bench_kokoro.timeit` protocol (≥ 3 calls and ≥ 1 s warm-up, ≥ 7 calls and ≥ 2 s measured, median).
- **Other models** (`bench_other_baselines.py`): `torch.compile(model)` default mode, same timing/verification as
  §3.1. Known anomalies kept as measured: MobileNetV2 N=1 on CPU (~280 ms, slower than N=8) and DCGAN D N=64 on CPU
  (still on the NNPACK path, ~430 ms).

### 3.4 MLX (Python, Mac GPU)

**What.** Apple's array framework for Apple silicon: lazy graph, evaluated on the Metal GPU by `mx.eval`;
`mx.compile` traces and fuses a function. **mlx 0.32.5**, run as a subprocess in a **separate venv** (mlx is not a
lokinfer dependency) pointed to by `LOKINFER_MLX_PYTHON`. Mac GPU only (MLX CPU is unusable for Kokoro:
research-kokoro.md §5.2).

- **Kokoro** (`bench_kokoro_baselines.py --mlx` → `bench/models/runners/kokoro_mlx.py`): the **mlx-audio** Kokoro
  port (`mlx_audio.tts.utils.load_model`), with weights in `LOKINFER_MLX_MODEL`: fp32 safetensors converted from
  the hexgrad pth (548 tensors). The conversion step itself is not scripted in the repo. mlx-audio takes a phoneme
  string, so the ids are mapped back through the model's own vocab (an exact inverse). Durations are **MLX's own**
  (not forced): every case matches the reference length except rand510, F = 1100 vs 1101, and s28f, F = 1047 vs
  1048 (−0.09 / −0.10 % work, noted on the entries). f32 check: every parameter is `mx.float32`. Timing: ≥ 2 calls and ≥ 1 s of warm-up, then ≥ 7 calls,
  stopping at ≥ 30 calls or ≥ 2 s, median; `mx.eval(audio)` in the call. `LOKINFER_MLX_PYTHON` (key `mlx_python`) /
  `LOKINFER_MLX_MODEL` point at a local MLX venv / fp32 MLX weights dir. Fidelity: correlation with torch ≈ 0.88 (research-kokoro.md §5.2: different numerics; mlx-audio also clamps
  durations to 100 frames/token).
- **Other models** (`bench_other_baselines.py` → `bench/models/runners/other_mlx.py`): **our own direct
  transcriptions** of the PyTorch models (same ops, unfused eval BatchNorm, NCHW in/out with the NHWC transposes
  inside the timed call; GPT-2 from HF's `model.safetensors`, KV cache concatenated without keeping). Weights are
  the torch state dict passed as `.npz`. Each case is timed plain and `mx.compile`d; both outputs are verified
  against torch eager CPU and the faster valid one is recorded (it was `mx.compile` everywhere; the notes give both
  times). Same timing loop as §3.1.

The MLX interpreter comes from `mlx_python` in `lokinfer.local.json` (or `LOKINFER_MLX_PYTHON`, see
[benchmarking.md § Local configuration](benchmarking.md#local-configuration)): point it at a venv with
`mlx==0.32.5` + numpy (+ `mlx-audio` for Kokoro).

### 3.5 ExecuTorch XNNPACK (Kokoro: iPhone CPU, Mac CPU)

**What.** ExecuTorch is PyTorch's on-device runtime. A model is captured ahead of time with `torch.export`, lowered
(`to_edge_transform_and_lower` with the `XnnpackPartitioner`), and serialized into a `.pte` program; at run time the
ExecuTorch C++ runtime loads the program and executes it without Python. **XNNPACK** is its CPU backend (delegate):
the partitioned subgraphs run as XNNPACK graphs, the remaining ops through ExecuTorch's kernel libraries
(`kernels_optimized` is linked). Unlike PyTorch eager there is no Python or per-op dispatcher at run time, shapes
are exported ahead of time, and activations are memory-planned when the program is built (for Kokoro, planned for
the largest shapes N = 512, F = 2400, hence a 5.6 GB peak on the iPhone).

**Version.** ExecuTorch **1.5.1**: prebuilt xcframeworks (`executorch`, `backend_xnnpack`, `kernels_optimized`,
`threadpool`) from `https://ossci-ios.s3.amazonaws.com/executorch/<name>-1.5.1.zip`, `ios-arm64` and `macos-arm64`
slices, used through the C++ `Module` API.

**Model.** The published export `lee-futo/Kokoro-82M-executorch` (HF), `xnnpack_fp32/kokoro.pte` (325 MB, exported
with ExecuTorch 1.5.1 from hexgrad @ `f3ff357`; export scripts in its `export/`). One program, two methods:
`predict(input_ids, ref_s, speed) → d, t_en, duration` and `vocode(d, t_en, aln, ref_s, rand_ini, sine_noise) →
waveform`. The export rolls the six LSTMs into dynamic-length `scan` loops, bakes weight norm into the weights,
takes the vocoder noise as inputs, and uses Kokoro's `disable_complex=True` STFT path (`CustomSTFT`).
f32 check (`scripts/et_dtype_check.py`): all 4446 XNNPACK values are `xnn_datatype_fp32`; non-delegated tensors are
only Float/Long/Int/Bool.

**Harness.** `<baselines>/executorch/kokoro_et.{h,cpp}`, shared by the Mac CLI (`mac_main.cpp`,
`build_mac.sh`) and the iOS app (`executorch/ios/`: `main.mm`, CMake → Xcode project `EtKokoro`). One timed call =
`predict` + host-built alignment from the **forced reference durations** + `vocode` (fed the reference SineGen
noise) + copy of the waveform into a host vector. It also checks that ExecuTorch's own predicted durations equal
the reference ones (they do, on every case), the output length (600·F), correlation/SNR vs the reference audio, and
memory footprint. CPU work is synchronous, so no extra sync is needed. Threads set via the threadpool
(`_unsafe_reset_threadpool`): iPhone 6 (best of a 1/2/3/4/6 sweep; default 2), Mac 8 (default; 12 within noise).
Timing (both devices, since 2026-11-01 evening): ≥ 2 calls and ≥ 1 s of warm-up, then ≥ 7 calls, stopping at ≥ 30
calls or ≥ 2 s, median (`EtBenchOptions`: `warmup`/`minWarmS`, `runs`/`maxRuns`/`minRunS`). Cross-check: `executorch/kokoro_et_py.py`
runs the same cases through pip `executorch==1.5.1` (`<baselines>/.venv-et`) with identical output.

**Caveats.** Fidelity vs the reference audio is correlation ≈ 0.926 / 0.915 / 0.930: this comes from the
`disable_complex=True` STFT path baked into the export, not the runtime (eager kokoro 0.9.4 with
`disable_complex=True` gives the same 0.926; ExecuTorch vs that eager model: 0.9999). Its own predicted durations
equal the reference ones on every case (the 7 app/word cases too). The Mac rows are measured under the Mac bench
lock like every other Mac row (until 2026-11-01 evening they were calibration runs on a shared Mac).

### 3.6 MLX Swift (Kokoro: iPhone GPU, Mac GPU)

**What.** MLX's Swift bindings (**mlx-swift 0.30.2**): the same lazy array runtime and Metal GPU kernels as Python
MLX, usable in an iOS app. The model is **KokoroSwift**, the community port in `mlalma/kokoro-ios` @ `4d6d1d8`,
**patched** by `<baselines>/patches/kokoro-ios-lokinfer-baselines.patch`:

- `KokoroTTS.forward(paddedIds:refS:speed:forcedDurations:)`: the model forward from token ids (G2P skipped). It
  still computes the predicted durations and reads them back (the same sync as the unpatched code), then builds the
  alignment on the host from the **forced reference durations** (own durations would give F = 95/367/1098 on
  iPhone vs reference 95/368/1101).
- `SineGen.forcedNoise`: feeds the reference SineGen noise (for the correlation check; no change in work).
- `weightDtypes`: reports the dtype of every loaded weight.

**Weights.** `kokoro-v1_0.safetensors` from `mlalma/KokoroTestApp` (LFS `Resources/`): 548 tensors, all float32,
**bit-identical** to the hexgrad pth (`scripts/check_mlx_weights.py`); the app prints 548/548 float32 at load.

**Harness.** `<baselines>/mlx-swift/`: `App/Bench.swift` (shared), `App/AppMain.swift` (iOS app
`MlxKokoro`), `MacCLI/main.swift` (`MlxKokoroMac`), XcodeGen `project.yml`. One timed call = `forward` +
`eval(audio)` + `asArray` readback (GPU work complete and copied to host). Timing: same protocol as ExecuTorch (≥ 2
calls and ≥ 1 s warm-up, ≥ 7 calls, stop at ≥ 30 calls or ≥ 2 s, median) on both devices. Memory: MLX's default
memory config for every case but iPhone rand510, which needs `MLX_MEMLIMIT_MB=5500` and `MLX_CACHE_MB=2500` (with the
default 10.9 GB limit the buffer cache outgrows the app's ~6 GB and jetsam kills it), so it runs in its own launch.
The harness empties MLX's buffer cache (`Memory.clearCache()`) before each case: without it, nine cases in one iPhone
launch grew the cache to 5.2 GB and jetsam killed the app after the sixth. KokoroSwift's own durations equal the
reference on every case except rand510 (F = 1100 vs 1101) and s28f (1047 vs 1048), on both devices; the harness forces the reference ones.

**Caveats.** The port's audio is offset ~250–300 samples (about half a frame) from the reference, so the raw
correlation is ~0 (lag-aligned per segment: 0.84–0.97 on real28).

## 4. How the iPhone numbers are taken

Both iOS harnesses are minimal UIKit apps (UIScene lifecycle, a single label) that read their command line at
launch, run the benchmark on a background thread, print `RESULT {json}` lines to the console and `exit()`.

| step | how |
|---|---|
| build | ExecuTorch: `cmake -G Xcode` (`executorch/ios/CMakeLists.txt`) then `xcodebuild`; MLX Swift: `xcodegen generate` then `xcodebuild` (SwiftPM's CLI cannot build MLX's Metal shaders). Release, `-allowProvisioningUpdates` |
| sign | Automatic signing, team `<team-id>`, bundle id **`<bundle-id>`** (LokiHost's App ID): each app installs as an update of LokiHost, so no new App ID is used and the data container survives |
| entitlement | `com.apple.developer.kernel.increased-memory-limit` in both apps (ExecuTorch is killed by jetsam during the first forward without it; with it `os_proc_available_memory` ≈ 6.1 GB). The free team accepts it |
| inputs | `scripts/prep_cases.py` writes each reference case to `cases/<case>.kkc` (ids, `ref_s`, speed, reference durations, `rand_ini`, reference SineGen noise, reference audio). `xcrun devicectl device copy to --domain-type appDataContainer --domain-identifier <bundle-id>` puts the model and cases in `Documents/baselines/` |
| launch | `pkill -f lokinfer-ios-watchdog` first (LokiHost's relauncher would fight for the bundle id), then `xcrun devicectl device process launch --console --terminate-existing <bundle-id> -- --et-bench W R THREADS cases…` or `-- --mlx-bench W R FORCE_DUR FORCE_NOISE cases…` |
| state | Each `RESULT` carries `state_before` / `state_after` (thermal state, Low Power Mode, power from the battery state); the idle timer is disabled. Recorded numbers: LPM off, AC, thermal nominal before and after every case, except iPhone s28f (ExecuTorch) and s20f/s28f (MLX Swift), which ended at `fair` (impl-notes/iphone-baselines.md) |
| record | save the console to `<baselines>/results/<name>.log`; `scripts/record_baselines.py` asserts the length checks, takes the device state from `state_after` (Mac: from a `perfdb.machine_state()` JSON line appended to the log) and calls `perfdb.record` with the version/method notes |
| restore | `scripts/ios_deploy.sh` reinstalls LokiHost |

lokinfer depends on none of this: frameworks, apps, downloads and patches all live in `<baselines>/`.

## 5. Reproducing

Run from the repo root with Low Power Mode off, on AC, on a quiet machine. Each command overwrites only the
entries it measures.

| numbers | command |
|---|---|
| Kokoro torch eager + torch MPS | `.venv/bin/python bench/models/bench_kokoro.py [case …]` (no case = every dashboard case; also re-measures lokinfer basic/fused unless `--no-lokinfer`; `--no-mps`) |
| Kokoro torch.compile (CPU + MPS) | `.venv/bin/python bench/models/bench_kokoro_baselines.py --compile [case …]` |
| Kokoro MLX | `[LOKINFER_MLX_PYTHON=<mlx venv python> LOKINFER_MLX_MODEL=<fp32 mlx weights dir>] .venv/bin/python bench/models/bench_kokoro_baselines.py --mlx [case …]` |
| other models, all Mac impls | `.venv/bin/python bench/models/bench_other_baselines.py [--model resnet18\|mobilenetv2\|dcgan_g\|dcgan_d\|gpt2] [--impl NAME] [--no-record]` (MLX needs `LOKINFER_MLX_PYTHON`) |
| MNIST torch eager + MPS | `.venv/bin/python bench/models/bench_mnist.py` (also re-measures the lokinfer bars) |
| Qwen3-ASR, all Mac impls (torch, MLX, llama.cpp and MLX Swift through their Mac CLIs) | `scripts/lk-lock /tmp/lokinfer-bigmodel.lock .venv/bin/python bench/models/bench_qwen3asr_baselines.py --verify [--impl NAME …]`; timing without `--verify`, under the big-model lock then the Mac bench lock, `--case dashboard --record` to record (§ 8) |
| Qwen3-ASR llama.cpp CPU / Metal, MLX Swift (iPhone) | the command block in [impl-notes/iphone-baselines.md § Reproducing (Qwen3-ASR)](impl-notes/iphone-baselines.md#reproducing-qwen3-asr), then `.venv/bin/python bench/models/record_qwen3asr_iphone_baselines.py [--max-word-diffs 8] "MLX Swift"\|"llama.cpp CPU"\|"llama.cpp Metal" LOG…` (`--max-word-diffs` only for the long-clip logs, § 8) |
| Kokoro ExecuTorch XNNPACK, MLX Swift (iPhone + Mac) | the command block in [impl-notes/iphone-baselines.md § Reproducing](impl-notes/iphone-baselines.md#reproducing), then `.venv/bin/python <baselines>/scripts/record_baselines.py et-iphone\|et-mac\|mlx-iphone-f32\|mlx-mac LOG…` |

Mac CLIs of the iPhone harnesses (run each under `scripts/lk-lock /tmp/lokinfer-macbench.lock`, append the
`perfdb.machine_state()` JSON to the log, then `record_baselines.py et-mac|mlx-mac LOG`):

```sh
B=<baselines>
$B/executorch/build_mac.sh && $B/executorch/kokoro_et_mac $B/downloads/executorch-kokoro/xnnpack_fp32/kokoro.pte \
  $B/cases 2 7 0 $CASES                                  # min-warmup min-runs threads(0 = default) cases
cd $B/mlx-swift && xcodegen generate && \
  xcodebuild -project MlxKokoro.xcodeproj -scheme MlxKokoroMac -configuration Release -derivedDataPath build/dd build
DYLD_FRAMEWORK_PATH=$PWD/build/dd/Build/Products/Release/PackageFrameworks build/dd/Build/Products/Release/MlxKokoroMac \
  $B/KokoroTestApp/Resources/kokoro-v1_0.safetensors $B/cases 2 7 1 1 $CASES
```

with `CASES` = the dashboard's Kokoro cases (`perfdb.DEFAULT_META`, e.g. `"word real28 app47f … s20f s28f rand510"`;
each must first be exported by `scripts/prep_cases.py`).

## 6. Where the code lives

| path | role |
|---|---|
| `bench/models/bench_kokoro.py` | Kokoro torch eager / MPS (english-practice's `infer()` math, `length_check`), plus lokinfer CPU |
| `bench/models/bench_kokoro_baselines.py` | Kokoro torch.compile (CPU/MPS) and MLX, with the output-length rule |
| `bench/models/runners/kokoro_mlx.py` | mlx-audio Kokoro runner (separate venv) |
| `bench/models/bench_other_baselines.py` | ResNet-18, MobileNetV2, DCGAN G/D, GPT-2: all torch impls + MLX, with verification |
| `bench/models/runners/other_mlx.py` | MLX transcriptions of those models (separate venv) |
| `bench/models/bench_mnist.py` | MNIST torch eager / MPS |
| `bench/models/bench_qwen3asr_baselines.py` | Qwen3-ASR torch (CPU / MPS, eager / compile), MLX, llama.cpp and MLX Swift Mac CLIs (Mac): verification, case kinds, `--record` |
| `bench/models/record_qwen3asr_iphone_baselines.py` | records the Qwen3-ASR iPhone harness logs (only if every `verify:` line passed) |
| `bench/models/runners/qwen3asr_mlx.py` | mlx-audio Qwen3-ASR runner, f16 (separate venv) |
| `bench/perfdb.py` | `record` / `machine_state` into `perf/results.json` |
| `models/kokoro/reference.py` | Kokoro reference cases (ids, voice row, speed, durations, noise, audio) |
| `<baselines>/executorch/` | ExecuTorch harness, Mac CLI, iOS app (`ios/`) |
| `<baselines>/mlx-swift/` | MLX Swift harness, iOS app, Mac CLI |
| `<baselines>/kokoro-ios/`, `patches/` | patched KokoroSwift and the patch |
| `<baselines>/downloads/` | ExecuTorch 1.5.1 xcframeworks, the Kokoro `.pte` + its export scripts, kokoro 0.9.4 (fidelity check) |
| `<baselines>/scripts/` | `prep_cases.py`, `record_baselines.py`, f32 checks (`et_dtype_check.py`, `check_mlx_weights.py`), fidelity checks (`et_selfcheck.py`, `k094_check.py`) |
| `<baselines>/results/` | raw console logs of every recorded iPhone/Mac harness run |
| `<baselines>/other/` | in progress: non-Kokoro iPhone baselines (`prep_data.py`, `export_et.py`, `data/`) |
| `<baselines>/llama.cpp`, `<baselines>/.venv-llamacpp` | llama.cpp b12125 (patched converter / xcframework script, `patches/`), its converter venv |
| `<baselines>/models/qwen3-asr/`, `models/qwen3-asr-mlx-f16/` | Qwen3-ASR f16 GGUF + mmproj; f16 MLX weights |
| `<baselines>/qwen3asr/` | `data/` (clip WAV / `.ref` / `.f32` from `scripts/prep_qwen3asr.py`), `asr_prompt.jinja` |
| `<baselines>/llamacpp-ios/`, `<baselines>/qwen3asr-mlx-swift/`, `<baselines>/mlx-audio-swift` | Qwen3-ASR harnesses (iOS app + Mac CLI each) and the patched mlx-audio-swift |
| `<baselines>/.venv-mlx` | mlx 0.32.5 (+ mlx-lm 0.32.2 for the Llama E2E worker) + mlx-audio 0.6.4 (`mlx_python`) |

## 7. Known caveats on the current numbers

- The **MNIST** torch entries were recorded with `state.power = battery` (LPM off, thermal nominal), so the dashboard
  flags them ⚠; they need a re-run on AC. (The Kokoro Mac rows are all on AC, nominal.)
- Non-Kokoro Mac CPU rows vary by up to ~±15 % between runs (other sessions benchmarking concurrently; the harness
  waits up to 2 min for other processes < 200 % CPU and writes the load it saw into the notes). GPU rows: ~±5 %.
- Fidelity differs by framework even though the work is the same: ExecuTorch ≈ 0.93 correlation (export's STFT
  path), MLX Swift offset by ~half a frame, mlx-audio ≈ 0.88. These are timing baselines, not numerical references;
  the numerical reference is always torch eager CPU.

## 8. Qwen3-ASR-1.7B (f16)

**[built and verified 2026-11-05, milestone Q6 of [impl-notes/qwen3-asr-port-plan.md](impl-notes/qwen3-asr-port-plan.md);
every baseline on the dashboard 2026-11-06 (Q7): Mac 2–30 s cases, iPhone 2–300 s.]** Qwen3-ASR runs in **f16 on every device and in every
framework** (user decision, plan decision 9). Model: HF `Qwen/Qwen3-ASR-1.7B-hf` @ `bcd2b5b7` (bf16 checkpoint, every
framework converts that same snapshot to f16). Inputs: the caller contract of `models/qwen3_asr/reference.py`
(`R.prepare(clips.load(name))`: features, N_a, the prompt ids). Case kinds (plan decision 4): `enc` (encoder +
projector), `prefill` (the whole prompt, T = N_a + 18, in ≤ 2048-id chunks at pos 0, last-row logits), `decode@C` (one
token attending over C keys, on a cache holding the prompt + the clip's reference tokens teacher-forced; C = T + n − 1
by default, the clip's last greedy step), `e2e` (encoder + prefill + the greedy loop, model time only).

**Verification before timing.** Each framework's greedy transcript of s10 (10.09 s, T = 149, 22 tokens) and s30
(29.48 s, T = 401, 80 tokens) must equal the **f32 CPU reference** (`R.manual_generate` on an f32 CPU model, cached
in `~/.cache/lokinfer/qwen3asr/baselines/ref_<clip>.json`). torch and MLX are compared token for token; llama.cpp
by the decoded text (its CLI and harness return text). All passed (2026-11-05). The iPhone long-clip rows (60 / 111 /
300 s) were recorded with `record_qwen3asr_iphone_baselines.py --max-word-diffs 8`: `verify:s300` may differ from the
reference in at most 8 words (≈ 1 %; the diff is in each row's notes), because llama.cpp's front end feeds extra audio
tokens and MLX Swift hits an f16 near-tie ([impl-notes/iphone-baselines.md](impl-notes/iphone-baselines.md),
Qwen3-ASR section); short clips stay exact.

| framework | Mac CPU | Mac GPU | iPhone CPU | iPhone GPU |
|---|---|---|---|---|
| torch eager | ✓ (f16, slow generic fallback) | MPS ✓ | — | — |
| torch.compile | ✓ | MPS ✓ | — | — |
| MLX (Python, mlx-audio) | — | ✓ | — | — |
| MLX Swift (mlx-audio-swift) | — | ✓ (Mac CLI, cross-check) | — | ✓ |
| llama.cpp | ✓ | Metal ✓ | ✓ | Metal ✓ |

### 8.1 How f16 is forced, and what stays f32

| framework | version | f16 forcing | kept in f32 (known) |
|---|---|---|---|
| torch eager / torch.compile, CPU and MPS | torch 2.14.1, transformers 5.20.2 (lokinfer `.venv`), sdpa attention | `R.load_model(torch.float16, dev)`: the bf16 checkpoint cast to f16 per tensor; every parameter and buffer checked f16 at load; features cast to f16 by the model input path | RMSNorm / QK-norm math (HF casts to f32 inside), RoPE cos/sin built in f32 then cast to f16, logits `.float()` before argmax; GEMM / softmax accumulation inside the backends' kernels. torch CPU f16 is PyTorch's generic f16 path (GEMM ≈ 3.5× slower than f32 on a 148×2048×6144 test, GEMV slightly faster): recorded and labelled as is |
| MLX (Python) | mlx 0.32.4, mlx-audio 0.6.4 (`<baselines>/.venv-mlx`, `mlx_python`) | the snapshot's tensors cast `astype(float16)` one at a time into `<baselines>/models/qwen3-asr-mlx-f16/` (`<baselines>/scripts/convert_qwen3asr_mlx_f16.py`); the runner checks every parameter is f16 and also casts mlx-audio's encoder sinusoid table (an f32 attribute, not a parameter, which would otherwise promote the encoder to f32 after `conv_out`) | `mx.fast` RMSNorm / LayerNorm / RoPE / SDPA compute internally in f32; matmul accumulation f32; logits stay f16 (argmax on f16) |
| MLX Swift | mlx-audio-swift @ `927d4e30` (patched), mlx-swift 0.33.0 | the same f16 file; the patch casts the sinusoid table to the activations' dtype | as MLX |
| llama.cpp | release b12125, commit `7d516e25` (`<baselines>/llama.cpp`, Metal build with **`GGML_BLAS=OFF`**) | `convert_hf_to_gguf.py --outtype f16` (LM 3.21 GiB + mmproj 612 MiB), f16 KV cache (default) | GGUF stores 1-D tensors in f32 (norm weights, biases, the encoder's sinusoid table); **activations, residual stream and norms are f32** in ggml (f16 weights × f32 activations; it cannot run f16 activations); Metal matmuls accumulate in f32. CPU f16 matmul (FEAT_FP16 builds: Mac native, iOS `armv8.6-a+fp16`): activations converted to f16, NEON `vfmaq_f16` partial sums **in f16**, f32 final sum. With the default macOS / iOS build, Accelerate BLAS handles batched CPU matmuls as f32 `sgemm` on f32-converted weights: not f16 compute, so BLAS is off |

### 8.2 Per framework

- **torch** (`bench/models/bench_qwen3asr_baselines.py`): HF `Qwen3ASRForConditionalGeneration`; the case functions
  are the reference's own (`R.audio_embeddings`, `R.prompt_embeddings` + chunked `language_model` forward with a
  `DynamicCache`, the LM head on the last row, `R.manual_generate` for e2e). torch.compile wraps the audio tower,
  projector, language model and LM head forwards (`torch.compile(..., dynamic=True)`) in place; the audio tower
  graph-breaks at a `.item()` (window lengths). The first compiled call takes ≈ 100 s. MPS synced inside every timed call.
- **MLX** (`bench/models/runners/qwen3asr_mlx.py`, run by the bench script with `mlx_python`): mlx-audio's
  `qwen3_asr` modules fed lokinfer's prepared features and ids; splice by one concatenate (mlx-audio's own loops over
  every row in Python), LM head on the last row only, chunked prefill, `KVCache.trim(1)` after each decode step. Plain
  MLX (no `mx.compile`).
- **llama.cpp, Mac**: `llama-mtmd-cli` for the verification (the reference prompt forced by a jinja template,
  `<baselines>/qwen3asr/asr_prompt.jinja`; `--temp 0`; CPU: `-ngl 0 -dev none --no-mmproj-offload`) and the
  harness's Mac CLI (`<baselines>/llamacpp-ios/llamacpp_asr_mac`, the same C++ core as the iPhone app, all case
  kinds). `llama-bench` covers prefill at a given T (`-p T -n 0`) and decode at a context (`-p 0 -n 1 -d C−1`); CPU runs
  need `-dev none` so nothing runs on Metal (by default ggml may offload large CPU batches to the GPU).
  - Conversion of the `-hf` snapshot needs a small patch (`<baselines>/patches/llama.cpp-qwen3asr-hf-convert.patch`):
    the converter only knew the original `thinker.*` layout. The patch maps `model.audio_tower.*` → `audio_tower.*`
    and `model.multi_modal_projector.linear_{1,2}` → `audio_tower.proj{1,2}`, reads the top-level `audio_config`, and
    writes the original checkpoint's M-RoPE sections `[24, 20, 20]` (the `-hf` config has plain 1-D RoPE; with the
    same position on every section, as for all text and audio tokens here, both are the same rotation).
  - **Work difference**: llama.cpp's audio preprocessing pads the last partial 1 s chunk of each 8 s window to 100
    frames and keeps all 13 tokens, so its prompt has up to 12 more audio tokens (s10: 161 vs 149; s30: 408 vs 401).
    `enc` / `e2e` include that; `prefill` / `decode` use the reference ids (exact T and C).
- **MLX Swift, Mac**: the iPhone harness's Mac CLI (`MlxQwen3AsrMac`, same `Bench.swift`), run by the bench script;
  default MLX memory limits.
- **Core AI, Mac GPU** (Apple, macOS 27; 2026-11-14, I4.60e): the LM decoder only, exported f16 with Apple's
  coreai-models exporter, timed with Apple's own `llm-benchmark` (sequential engine = "Core AI", pipelined engine =
  "Core AI pipelined"); prompts are token ids of the clip's prompt length (the audio rows' embedding gather is the only
  work difference); GPU-only placement checked in Instruments (no Neural Engine intervals). Setup, versions and the
  steps: [impl-notes/research-core-ai.md](impl-notes/research-core-ai.md). No encoder / e2e rows (LM only).
- **Core ML, Mac GPU** (2026-11-14, I4.60c): the LM decoder as a stateful fp16 ML program (Apple's Llama 3.1 Core ML
  recipe: KV cache as states, fused SDPA), `CPU_AND_GPU`, timed with Python `predict` (one call per prefill / decode
  step). Recipe and gotchas: [impl-notes/research-core-ai.md](impl-notes/research-core-ai.md) section 7.
- **Core AI / Core ML harness, Mac + iPhone** (`<baselines>/qwen3asr-coreai`: App/Bench.swift + an iOS app and a Mac
  CLI, project via `gen_project.sh` / xcodegen, same bundle id as LokiHost): synchronous Core AI (`prefill` function
  over T - 1 tokens + `main` on the last one; decode = one `main` step at context C, KV states bound with
  `InferenceFunction.MutableViews`, shape [28, 1, 8, cap, 128]) and Core ML (`MLState`, `.cpuAndGPU`) at the dashboard
  sizes; prints `RESULT <engine> <prefill|decode>_<clip> median min`. Mac check vs Apple's llm-benchmark / Python:
  Core AI prefill 2 s 43.8 vs 45.1 ms, decode 13.8 vs 14.3 ms; Core ML 67.0 / 14.3 vs 61.2 / 14.1 ms. iPhone: the AOT
  Core AI bundle is 9 GB (MPSGraph's executable stores the weights per entry point), so the phone loads the 3.2 GB
  `.aimodel` and specializes on the device. Core ML on the iPhone (2026-11-14 evening): KV capacity 5120, one `MLState`
  per case, positions derived from the ids tensor (an `arange(q_len)` RoPE crashed iOS MPSGraph's dynamic-shape check);
  converter scratch `cml_convert.py`, compiled with `xcrun coremlcompiler compile`, copied file by file, run with
  `--coreai-qwen3asr coreml <dir>.mlmodelc 2 5 <cases>`.
- **iPhone** (llama.cpp CPU / Metal, MLX Swift): [impl-notes/iphone-baselines.md](impl-notes/iphone-baselines.md),
  Qwen3-ASR section. Dashboard rows: 2–30 s and 60 / 111 / 300 s for all three (llama.cpp CPU: no e2e 300 s row).

### 8.3 Indicative timings (2026-11-05, superseded by the dashboard rows)

Mac (M2 Max, AC, LPM off), median ms, under the Mac bench lock, `bench_qwen3asr_baselines.py` protocol. s10: T = 149,
decode @170; s30: T = 401, decode @480. iPhone MLX Swift: impl-notes/iphone-baselines.md.

| impl | enc s10 | prefill s10 | decode @170 | e2e s10 | enc s30 | prefill s30 | decode @480 | e2e s30 |
|---|---|---|---|---|---|---|---|---|
| MLX (Mac GPU) | 38.0 | 106.7 | 14.4 | 502 | 84.6 | 457 | 17.3 | 1724 |
| torch MPS | 85.2 | 127.3 | — | — | — | — | — | — |
| torch.compile MPS | 122.9 | 169.7 | 26.6 | 1101 | 234.9 | 325.3 | 29.7 | 3463 |
| torch eager CPU (f16 generic path) | 4158 | 2051 | 73.1 | 8550 | 10857 | 6304 | 78.0 | 24449 |
| torch.compile CPU ‡ | 3622 | 3924 | 52.8 | 10103 | 14411 | 9249 | — | — |

‡ overlapped another session's model job (the Mac was swapping): not trustworthy; the run was stopped there.
torch MPS decode / e2e: the first run hit a `DynamicCache.crop` API change (fixed: `crop(-1)`). These were replaced
by the Q7 dashboard runs (2026-11-06: shared harness, decision 11 protocol, every dashboard case, llama.cpp Mac and
iPhone included). Observations: MLX prefill is slower on the M2 Max than
on the iPhone (s30: 457 vs 145 ms; the A20's GPU has f16 matrix units, the M2's has none). torch CPU f16 is dominated
by the encoder's f16 convolutions (s10: 4.2 s).

## 9. Llama 3 f16 (8B Mac GPU, 1B iPhone GPU; 2026-11-15 / 16)

Cases: `bench/perfdb.py` DEFAULT_META (prefill 16 / 128 / 512 / 2048; decode C = 128 / 1024 / 4096 / 16384 on the
8B, 8192 on the 1B); 8 s idle before each case for every engine (`LOKINFER_BENCH_COOL_S=8`). Every harness checks
the golden greedy tokens (models/llama3/goldens.py) before timing. Results and the comparison:
[models/llama3.md](models/llama3.md).

- **llama.cpp** (b12125, GGUF F16 from `convert_hf_to_gguf.py --outtype f16`): Mac `llama-bench` JSON (prefill
  `-p T -n 0`, decode at depth); iPhone `<baselines>/llamacpp-ios --llama-llm` (Metal).
- **MLX** (Mac, `.venv-mlx`, mlx-lm; weights converted f16): `bench/models/bench_llama3_baselines.py`, the faster of
  mlx-lm's two-pass prefill and one pass; **MLX Swift** (iPhone): `<baselines>/llama3-mlx-swift` (mlx-swift-lm 3.32.3).
- **torch MPS** (Mac): the reference model with SDPA, `inference_mode`, `cache.crop(-1)`.
- **Core AI** (Apple, macOS / iOS 27): `<baselines>/coreai-llama3/export_llama3.py` wraps Apple's coreai-models
  exporter: no Llama module, so the Mistral classes (same architecture) with Llama 3's RoPE frequency table (the
  Mistral path silently drops `rope_scaling`); `LLAMA3_SINGLE_ENTRY=1` = one `main` entry point returning last-row
  logits (Core AI keeps one weight copy per entry point). Harness `<baselines>/llama3-coreai` (Mac CLI + iOS app, same
  bundle id as LokiHost): GPU-preferred, `expectFrequentReshapes`; prefill = one `main` call per 2048-token chunk;
  decode = `main` at position C over a non-prefilled cache. The iOS platform export (Apple's static-shape engine) puts
  int8 embeddings in even with `--compression none`, so the phone runs the dynamic export, specialized on the
  device. Mac 8B: the specialization is a 31 GB MPSGraph package (two weight layouts); one case per fresh process,
  `native_server_cli` stopped; decode C = 4096 / 16384 and prefill 512 still page intermittently and are not recorded
  (best single calls 58 / 63 / 823 ms, all slower than lokinfer). The verify ran on the two-entry export (64 / 64
  tokens; per-shape re-specialization makes a greedy verify of the 8B take ~16 GB per step) and on the 1B single-entry
  export (identical).
- **Core AI iPhone re-time (2026-11-17):** prefill = ONE `main` call over the whole prompt (not 2048-chunk loops over a
  prefilled cache): 1B prefill 16 / 128 / 512 / 2048 = 26.15 / 33.46 / 110.70 / 449.16 ms (was 55.9 / 61.9 / 143.1 /
  488.0); results `<baselines>/results/llama3_1b_coreai_iphone_onecall.log`. lokinfer's prefill 128 then needed the
  thin tensor GEMM without K split (32.44 ms).

### 9b. Llama 3 8-bit (8B Mac GPU, 3B iPhone GPU; 2026-11-17)

The 8-bit port (docs/models/llama3-8bit.md) compares against the top candidates that run an 8-bit model:
- **MLX** (Mac): mlx-lm on the mlx-community checkpoint itself (the same weights lokinfer runs);
  `bench/models/bench_llama3_baselines.py --size 8b-q8 --impl MLX`, verify = the q8 golden tokens.
- **llama.cpp Q8_0** (Mac + iPhone): GGUF converted from the bf16 originals with `convert_hf_to_gguf.py --outtype q8_0`
  (`<baselines>/models/llama3/Llama-3.1-8B-Instruct-Q8_0.gguf`, `Llama-3.2-3B-Instruct-Q8_0.gguf`): the same 8.5 bits
  per weight (symmetric blocks of 32 + an f16 scale) as MLX's affine groups of 64 (+ scale and bias); a different
  quantization, so the Mac check compares the first words of text with the f16 reference and the iPhone verify
  compares tokens (both matched). Mac `--impl llama.cpp`; iPhone `<baselines>/llamacpp-ios --llama-llm`.
- **MLX Swift** (iPhone): `<baselines>/llama3-mlx-swift` on the mlx-community 3B 8-bit dir; decode C=8192 dies on the
  phone (no exit line, alone too: memory), so that case is unsupported for it.
- **Core AI: not supported**: coreai-models has no int8 weight preset (macOS: none / 4-bit symmetric / fp8 / fp4;
  iOS: 4-bit palettization) and no affine option.
- The iPhone harnesses read their verify data from `Documents/baselines/$LLAMA3_DATA` (default `llama3`; the 3B
  uses `llama3-3b-q8`: short.ids / short.tok from the q8 3B goldens, long.ids shared); one framework (one model copy)
  on the phone at a time. The commands: impl-notes/iphone-baselines.md "Llama 3".
- Close Mac decode cases (~1 ms run-to-run spread on 2026-11-17): recorded as the medians of 3 rounds alternating
  lokinfer and MLX in separate processes, 30 s cool-down before each case.

### 9c. Llama 3 4-bit (8B Mac GPU, 3B iPhone GPU; 2026-11-18)

The 4-bit port (docs/models/llama3-4bit.md), against the top candidates that run a 4-bit model:
- **MLX** (Mac) / **MLX Swift** (iPhone) on the mlx-community 4-bit checkpoints themselves (the same weights);
  verify = the q4 golden tokens (match on both devices). MLX Swift's decode C=8192 runs at 4 bits. Correction
  (2026-11-18 21:00): the recorded MLX Swift numbers came from mlx-swift-lm 3.32.3 -> mlx-swift 0.32.3, which vendors
  MLX v0.32.2 (`1f8e74e`), not `36969c0` as written here before. Re-baselined (2026-11-18 evening) with two newer
  builds: **release** = mlx-swift-lm 3.33.0 -> mlx-swift 0.33.0 -> MLX `36969c0` (after v0.32.4, the latest MLX
  release, 2026-10-14); **main** = the same with the vendored MLX at main `14dc9c6` (2026-11-18, contains PR #4682's
  split-K quantized matmul on NAX, merged after v0.32.4; mlx-c at its main `a26f2d5` + one local line: MLX main's new
  `window_size` argument of `scaled_dot_product_attention` (#4734) passed as -1 = no window). Apps:
  `<baselines>/llama3-mlx-swift` (release) and `<baselines>/llama3-mlx-swift-main` (main, local packages under
  `<baselines>/downloads/mlx-main-build`).
- **llama.cpp Q4_0** (Mac + iPhone): `llama-quantize` Q4_0 of the f16 GGUFs (`<baselines>/models/llama3/
  Llama-3.1-8B-Instruct-Q4_0.gguf` 4.66 GB, `Llama-3.2-3B-Instruct-Q4_0.gguf` 1.92 GB; the 3B's f16 GGUF converted with
  `<baselines>/.venv-llamacpp`): 4.5 bits per weight like MLX's 4-bit groups of 64 and the fastest 4-bit type on Metal
  (picked from llama.cpp's published Apple numbers: M1 Max 7B Q4_0 pp512 536 / tg128 61.4 tok/s vs Q4_K_M 470 / 49.2;
  not measured on our devices; Q4_K / Q6_K have their own Metal GEMV / mul_mm kernels too — corrected 2026-11-19, this
  line said they only ran generic paths). llama-quantize keeps the tied output / embedding at q6_K (no `--pure`), so
  each llama.cpp decode step reads a bigger head than an all-Q4_0 file would: its 4-bit decode rows are somewhat
  pessimistic. The GGUF Q4_K_M port (docs/impl-notes/llama3-gguf-port-plan.md) measures llama.cpp on the format most
  people run. A different quantization: the Mac check compares the first words with the f16 reference (OK);
  the iPhone token verify differs from the MLX-format goldens (expected).
- **Core AI** (Mac): no Llama 3 preset; the f16 port's Mistral-class export (`coreai-llama3/export_llama3.py`) with the
  macOS `--compression 4bit` preset (INT4 symmetric per block of 32, a different 4-bit format), single entry point
  (`llama31-8b-4bit-1e-last`, 4.2 GB, 16512 context), harness `llama3-coreai-mac`. iPhone: not run (the user took the
  phone during the port).
- Mac timings are noisy when other apps use the GPU (bimodal: the same config 15 or 25 ms): every Mac case recorded
  as the median of 3 rounds alternating lokinfer / llama.cpp / MLX in separate processes, 30 s cool-down per case.

### 9d. Llama 3 GGUF Q8_0 (8B Mac GPU, 3B iPhone GPU; 2026-11-19)

The models are llama.cpp files (bartowski's Q8_0 GGUFs, docs/models/llama3-q8_0.md), so llama.cpp runs them
natively and the other frameworks run the same weights through a conversion:
- **llama.cpp** b12125 (upstream master is 418 commits ahead; none touch the Q8_0 / Q4_K / Q6_K matmuls or flash
  attention, research 2026-11-19): the files are byte-identical to the Q8_0 GGUFs of § 9b, so § 9b's llama.cpp rows
  (same build, same files) are carried over to the Q8_0 models.
- **MLX / MLX main** (Mac) and **MLX Swift main** (iPhone, `llama3-mlx-swift-main`) on
  `bench/models/gguf_q80_to_mlx.py`'s output (`<baselines>/models/llama3/mlx-Llama-3.{1-8B,2-3B}-Instruct-Q8_0`):
  every Q8_0 matrix as MLX affine 8-bit with group 32 (`q + 128`, scale `d`, bias `-128 d`; exact), Q / K rows
  un-permuted, norms f16. mlx-lm's greedy text on the 3B equals llama.cpp's on the GGUF; the iPhone verify equals the
  q8_0 goldens. (MLX's own GGUF loader keeps Q8_0 quantized the same way, but mlx-lm / mlx-swift-lm can't generate
  from a GGUF.) MLX's group-32 8-bit kernels are much slower than its group-64 ones on the M2 Max (decode 34 vs 24 ms,
  release); MLX main is faster (25.6 ms). MLX Swift main's decode C=8192 is killed (memory) as with the 8-bit model.
- Other GGUF engines: Ollama / LM Studio / PocketPal = llama.cpp; Magnitude (own Metal kernels, claims decode above
  llama.cpp) is the one candidate not run yet.
