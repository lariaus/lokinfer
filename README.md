# lokinfer

An ML inference framework for Apple silicon (macOS and iOS), on the CPU (NEON, SME2, Accelerate) and on the GPU
(Metal 4). Its main target is the **Kokoro-82M** text-to-speech model, which it runs 1.7-3.6x faster than the
fastest other framework tested, on every device and input length measured.

- A small MLIR-style IR with a verifier, a compiler pipeline (DCE, bufferization, memory planning, hoisting of
  weight preparation) and a runtime that runs the compiled model with no copies of inputs, outputs or weights.
- Devices are explicit in the graph: a GPU model is GPU end to end, with Metal kernels written for it.
- A Python layer (nanobind) to build, compile, run, save and load models; a C++ API to load and run saved models
  in an app.
- f32 everywhere (except Qwen3-ASR, f16 by design): results are compared with PyTorch at f32.

Version **0.0.3** (see [Versions](#versions)).

## Performance

Median time of one forward pass, f32, against the fastest baseline measured on the same device (PyTorch eager /
`torch.compile` / MPS, MLX, MLX Swift, ExecuTorch, ONNX Runtime, Core ML). Mac: M2 Max. iPhone: iPhone 18 Pro Max,
iOS 27.

| Model, case | Device | lokinfer | Fastest baseline |
|---|---|---|---|
| Kokoro-82M, 4 s sentence (59 tokens) | Mac CPU | 107 ms | 324 ms (torch.compile) |
| | Mac GPU | 49 ms | 108 ms (MLX) |
| | iPhone CPU | 108 ms | 289 ms (ExecuTorch XNNPACK) |
| | iPhone GPU | 66 ms | 210 ms (MLX Swift) |
| Kokoro-82M, 26 s paragraph (487 tokens) | Mac CPU | 641 ms | 1909 ms (torch.compile) |
| | Mac GPU | 261 ms | 775 ms (MLX Swift) |
| | iPhone CPU | 912 ms | 2619 ms (ExecuTorch XNNPACK) |
| | iPhone GPU | 617 ms | 1633 ms (MLX Swift) |
| GPT-2 124M, decode 1 token (512-token cache) | Mac CPU | 8.1 ms | 19.8 ms (torch eager) |
| | Mac GPU | 2.0 ms | 3.2 ms (torch.compile MPS) |
| | iPhone CPU | 5.5 ms | 8.7 ms (ExecuTorch XNNPACK) |
| | iPhone GPU | 5.6 ms | 6.0 ms (MLX Swift) |

lokinfer is fastest in every Kokoro and GPT-2 configuration measured (16 Kokoro cases, 3 GPT-2 cases, 4 devices).
The other models (MNIST MLP, ResNet-18, MobileNetV2, DCGAN) are at or near the fastest baseline. Every case and baseline is in
the perf dashboard (`perf/index.html`, data in `perf/results.json`; see [docs/perf-dashboard.md](docs/perf-dashboard.md)).

Kokoro audio quality was checked end to end against the reference Python implementation on 225 texts (one word to
80 s, 10 voices): same durations, and the same spectral similarity as two runs of the reference implementation
([tests/e2e/kokoro/](tests/e2e/kokoro/README.md)). Qwen3-ASR speech-to-text was checked the same way on 50 synthesized
texts and real recordings: lokinfer's transcripts on the Mac GPU and the iPhone GPU are identical to the reference
Python implementation's ([docs/qwen-asr-e2e-test.md](docs/qwen-asr-e2e-test.md)).

## In progress

- **Qwen3-ASR-1.7B** (speech recognition, f16 on all four devices): the neural model (audio encoder, LM prefill and
  decode with a caller-owned KV cache) runs on the Mac CPU and GPU and on the iPhone CPU and GPU, matching the
  reference transcripts; its model tests pass on all four devices, and it is on the perf dashboard with its baselines
  (torch, MLX, MLX Swift, llama.cpp). Phase 1 is complete (2026-11-07): lokinfer is ahead of the best baseline on all
  four devices (geomean over the dashboard cases: Mac CPU 2.4×, Mac GPU 1.07×, iPhone CPU 2.0×, iPhone GPU 1.14×;
  status, numbers and remaining gaps: [docs/models/qwen3-asr.md](docs/models/qwen3-asr.md)).
- **End-to-end speech-to-text (phase 3, features complete 2026-11-15)**: audio in, text out, entirely in lokinfer
  (WAV / PCM front end, tokenizer, generation loop, model cache, the `speech-to-text` binary, the C++ `SpeechToText`
  API); identical transcripts to the reference Python path on the Mac and iPhone GPU, and faster end to end than
  transformers (MPS) and mlx-audio on the Mac: [docs/speech-to-text.md](docs/speech-to-text.md). Now: the perf plan
  [docs/impl-notes/phase3-perf-ideas.md](docs/impl-notes/phase3-perf-ideas.md).
- **Llama 3 f16** (Llama-3.1-8B-Instruct on the Mac GPU, Llama-3.2-1B-Instruct on the iPhone GPU; forward pass with a
  caller-owned KV cache): matches the reference greedy tokens and float64 logit bounds, and is ahead of llama.cpp,
  MLX / MLX Swift, Core AI and torch MPS on all 16 dashboard cases: [docs/models/llama3.md](docs/models/llama3.md).
- **Llama 3 8-bit** (MLX affine int8 checkpoints: Llama-3.1-8B-Instruct-8bit on the Mac GPU, Llama-3.2-3B-Instruct-8bit
  on the iPhone GPU): int8 GEMV / few-row MMA / dequantizing steel and tensor-op GEMMs, a certified 8-bit LM head;
  ahead of llama.cpp Q8_0 and MLX / MLX Swift on the dashboard cases: [docs/models/llama3-8bit.md](docs/models/llama3-8bit.md).
- **Llama 3 4-bit** (MLX affine 4-bit checkpoints: Llama-3.1-8B-Instruct-4bit on the Mac GPU, Llama-3.2-3B-Instruct-4bit
  on the iPhone GPU): the 8-bit kernels with a 4-bit unpack, 16-byte-per-lane GEMVs, RoPE + KV write folded into the
  decode attention, a gate-up paired SwiGLU tensor kernel on the iPhone; ahead of the fastest baseline (llama.cpp
  Q4_0 / MLX / MLX Swift / Core AI) on every case on both devices (Mac 8B 8 / 8, iPhone 3B 8 / 8):
  [docs/models/llama3-4bit.md](docs/models/llama3-4bit.md).
- **Llama 3 Q8_0** (llama.cpp GGUF files, bartowski's Meta-Llama-3.1-8B-Instruct-Q8_0 on the Mac GPU,
  Llama-3.2-3B-Instruct-Q8_0 on the iPhone GPU): a GGUF reader, a lossless planar repack at fold time, the 8-bit
  kernels with a signed / scale-only Q8_0 variant and a few-row tensor GEMV; ahead of llama.cpp, MLX and MLX Swift
  (on the same weights) on every dashboard case: [docs/models/llama3-q8_0.md](docs/models/llama3-q8_0.md).
- **Llama 3 Q4_K_M** (llama.cpp GGUF, the Q4_K / Q6_K per-tensor mix; bartowski's Meta-Llama-3.1-8B-Instruct-Q4_K_M
  on the Mac GPU, Llama-3.2-3B-Instruct-Q4_K_M on the iPhone GPU): a lossless planar repack with the K-quant
  scales unpacked at fold time, per-matrix Q4_K / Q6_K kernels, a certified Q6_K LM head on the iPhone; ahead of llama.cpp on all 16 dashboard
  cases (Mac + iPhone):
  [docs/models/llama3-q4_k_m.md](docs/models/llama3-q4_k_m.md).
- **Llama 3 MXFP8 / MXFP4** (MLX microscaling, iPhone): `mlx_lm.convert --q-mode mxfp8 / mxfp4` of Llama-3.2-3B-Instruct,
  used as stored (E4M3 / E2M1 elements, E8M0 block scales) with exact bit-trick decoders in the q8 kernel family; ahead
  of MLX Swift and llama.cpp on the dashboard cases: [docs/models/llama3-mxfp8.md](docs/models/llama3-mxfp8.md),
  [docs/models/llama3-mxfp4.md](docs/models/llama3-mxfp4.md).

## Requirements

- macOS 27 / iOS 27 on Apple silicon (the GPU path uses Metal 4).
- Xcode with the Metal toolchain, CMake 3.28+, Ninja.
- Python 3.14 and [uv](https://docs.astral.sh/uv/) for the Python layer, the tests and the benchmarks.

## Building

C++ library, tools and unit tests:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET=27.0
cmake --build build
build/lokinfer_unit_tests
```

iOS (static libraries for an app; `scripts/ios_deploy.sh` builds and runs the on-device test host):

```sh
cmake -S . -B build/ios -G Ninja -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos \
      -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=27.0
cmake --build build/ios
```

Python (editable; C++ changes are rebuilt on `import lokinfer`):

```sh
uv venv --python 3.14 && source .venv/bin/activate
uv pip install scikit-build-core==1.1.1 nanobind==3.1.0 numpy torch==2.14.1 lit filecheck
uv pip install --no-build-isolation -e .
```

The GPU kernels are compiled into `lokinfer.metallib`, which ships with the library (the Python package finds it by
itself; C++ apps set `LOKINFER_METALLIB`, see below).

## Using it

### Python: build, compile, run, save

```python
import lokinfer as lk
from lokinfer import ops

w, b = lk.randn(784, 128, seed=1).to("gpu"), lk.randn(128, seed=2).to("gpu")  # constants live on their device
model = lk.compile(lambda x: ops.gemm_bias_relu_f32_gpu(ops.to_gpu(x), w, b),  # device boundaries are explicit
                   inputs=[lk.randn(1, 784)])
y = model(lk.randn(1, 784)).numpy()       # synchronous; model.submit(...) runs it on a worker thread
model.save("model.lkm", bake_init=True)   # self-contained file, weights included
m2 = lk.load("model.lkm")                 # weights are mmapped, not copied
```

Kokoro-82M is built from its PyTorch weights by `models/kokoro/model.py` (`build(fold_weights(...), gpu=True)` for
the GPU model); see [docs/models/kokoro.md](docs/models/kokoro.md) and the end-to-end example in
[tests/e2e/kokoro/](tests/e2e/kokoro/README.md). The whole Python API: [docs/python-api.md](docs/python-api.md).

### C++: load a saved model and run it

```cpp
#include "lokinfer/ir/binary.h"
#include "lokinfer/ir/verify.h"
#include "lokinfer/runtime/runtime.h"

auto model = lk::readModelFile("model.lkm");                     // weights are mmapped
if (!model) return model.status();
LK_RETURN_IF_ERROR(lk::verifyModel(**model, lk::VerifyOptions{true}));  // never run unverified IR
auto exe = lk::rt::Executable::create(std::shared_ptr<const lk::Model>(model.take()), {});
if (!exe) return exe.status();
std::vector<lk::rt::TensorView> inputs = {{x.data(), lk::DType::F32, {1, 784}}};
std::vector<lk::rt::OwnedTensor> outputs;
LK_RETURN_IF_ERROR((*exe)->run(inputs, outputs));                // outputs[0].data(), outputs[0].shape
```

Link `lokinfer_runtime`. Kernels register themselves. GPU models load their kernels from `lokinfer.metallib`: set
`LOKINFER_METALLIB` to its path before the first GPU model is created (an iOS app ships it in its bundle, as
`ios/TestHost/main.mm` does). One executable runs one call at a time.

## Tests

The iPhone, baseline and end-to-end tooling reads machine-local settings (device UDID, signing team, paths of
other checkouts) from a git-ignored `lokinfer.local.json`; copy `lokinfer.local.example.json` and see
[docs/benchmarking.md](docs/benchmarking.md#local-configuration). The library itself needs none of it.

```sh
build/lokinfer_unit_tests       # C++ unit tests (Catch2)
lit -q tests/lit                # IR / pass tests (FileCheck)
python -m pytest -q             # kernels, models, Python API, perf-dashboard goals
scripts/ios_deploy.sh           # the C++ tests on a connected iPhone
```

Model tests compare against the PyTorch reference at f32 (Qwen3-ASR, f16: against float64 goldens, bounded by
PyTorch f16's own error, [docs/correctness-testing.md](docs/correctness-testing.md)); Kokoro also has free-running
(random-phase) audio tests on real sentences in both app voices and extra voices.

## Repository layout

| Path | What |
|---|---|
| `include/`, `src/` | IR, verifier, compiler passes, runtime (CPU thread pool, Metal 4 GPU context), remote executor |
| `kernels/` | CPU (NEON, SME2, Accelerate) and GPU (Metal) kernels |
| `python/` | the Python package and its nanobind extension |
| `models/` | model graphs: Kokoro-82M, Qwen3-ASR-1.7B, Llama 3, GPT-2, ResNet-18, MobileNetV2, DCGAN, MNIST |
| `tests/` | unit, lit, Python, model, perf-goal and end-to-end tests |
| `bench/`, `perf/` | benchmarks, baselines and the perf dashboard data |
| `ios/` | the iOS test host (runs the C++ tests on the device, then serves as a remote executor) |
| `tools/` | `lokinfer-opt` (run passes on IR text), `lokinfer-serve` (remote executor on the Mac) |
| `docs/` | design and reference docs: [compiler](docs/compiler.md), [runtime](docs/runtime.md), [verifier](docs/verifier.md), [profiling](docs/profiling.md), [benchmarking](docs/benchmarking.md), models |

Only sources, docs, tests and recorded data are committed, never build outputs or caches: [git hygiene](docs/git-hygiene.md).

## Versions

The version is in `VERSION` (CMake reads it; `pyproject.toml` must match) and each release is a git tag
`v<version>`. To depend on a fixed release from CMake:

```cmake
include(FetchContent)
FetchContent_Declare(lokinfer GIT_REPOSITORY <this repository's URL> GIT_TAG v0.0.3)
set(LOKINFER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(lokinfer)
target_link_libraries(my_app PRIVATE lokinfer_runtime)
```

C++ code sees the version as the `LOKINFER_VERSION` macro, Python as `lokinfer.__version__`.

As a dependency, lokinfer builds only its libraries and `lokinfer.metallib` (`LOKINFER_BUILD_DEV_TOOLS` defaults to
off unless lokinfer is the top-level project), on macOS and iOS.

### Building only what an app uses

| CMake option | Default | Effect |
|---|---|---|
| `LOKINFER_MODELS` | `all` | the models whose GPU kernels `lokinfer.metallib` holds, e.g. `kokoro` (lists in [models/kernels.cmake](models/kernels.cmake)) |
| `LOKINFER_BUILD_TEXT` | `ON` | `lokinfer_text`, the text LLM pipeline |
| `LOKINFER_BUILD_SPEECH` | `ON` | `lokinfer_speech`, speech-to-text (needs text) |
| `LOKINFER_BUILD_REMOTE` | `ON` | `lokinfer_remote`, the remote device server (needs text) |
| `LOKI_METAL_DEBUG_INFO` | `ON` | kernel sources and line tables in the metallib (for shader profiling) |

Kokoro only, before `FetchContent_MakeAvailable(lokinfer)`:

```cmake
set(LOKINFER_MODELS kokoro CACHE STRING "" FORCE)
set(LOKINFER_BUILD_TEXT OFF CACHE BOOL "" FORCE)
set(LOKINFER_BUILD_SPEECH OFF CACHE BOOL "" FORCE)
set(LOKINFER_BUILD_REMOTE OFF CACHE BOOL "" FORCE)
set(LOKI_METAL_DEBUG_INFO OFF CACHE BOOL "" FORCE)
```

`lokinfer.metallib` size with debug info off (measured 2026-12-08; the kernels are always compiled at `-O3`, so Debug
and Release builds give the same file):

| | macOS Debug | macOS Release | iOS Debug | iOS Release |
|---|---|---|---|---|
| `LOKINFER_MODELS=kokoro` | 1.09 MB | 1.09 MB | 1.09 MB | 1.09 MB |
| `LOKINFER_MODELS=all` | 16.4 MB | 16.4 MB | 16.4 MB | 16.4 MB |

A model run on a metallib built without its kernels fails with an error naming the missing
kernel and `LOKINFER_MODELS`; it never falls back to another kernel. Running a saved `.lkm` needs only
`lokinfer_runtime`: link that target alone. It pulls in `lokinfer_ir` (a `.lkm` is IR: parsing, verification, shapes)
and `lokinfer_compiler`, of which the app's binary keeps only the buffer placement used at load (`planOffsets`,
one object file); the rest of the compiler is never linked in.

## License

MIT, see [LICENSE](LICENSE). lokinfer contains no MLX code (the vendored MLX kernels were removed on 2026-12-03;
the build fails if MLX sources or includes come back: cmake/LokiMetal.cmake).
