# lokinfer

A machine-learning inference engine for Apple silicon (macOS and iOS), written from scratch: its own IR and compiler,
a runtime with no copies of inputs, outputs or weights, and hand-written Metal 4 GPU kernels plus NEON / SME2 CPU
kernels. It runs language models, speech recognition and text-to-speech on the Mac and the iPhone, and serves
language models to coding agents through an OpenAI-compatible server.

Each model is ported with one goal: be faster than the fastest other engine on the same machine and the same weights
(llama.cpp, MLX / MLX Swift, PyTorch, ExecuTorch, ONNX Runtime, Core ML, ...), with outputs checked against the
reference implementation.

Version **0.0.3** (see [Versions](#versions)). Mac: M2 Max, 32 GB. iPhone: iPhone 18 Pro Max. Both on OS 27.

## Highlights

### Mistral 5 Nano (95B MoE, MXFP4) on a 32 GB Mac: 2-4x faster than llama.cpp

A 95-billion-parameter mixture-of-experts model (512 experts, 10 active per token, ~6.7 B active parameters) whose 53.4 GB of weights do not fit
in memory. lokinfer keeps the shared part on the GPU and streams experts from the SSD through a two-level expert
cache. llama.cpp is the only other engine that runs it on this Mac. MLX would swap.
Details: [docs/models/mn5.md](docs/models/mn5.md).

| Same GGUF file, same Mac | lokinfer | llama.cpp |
|---|---|---|
| Writing speed (decode), 6 chat scenarios | **29-44 ms / token (23-34 tok/s)** | 114-121 ms / token (8-9 tok/s) |
| Wait for the first token, 128-token prompt | **2.7 s** | 4.0 s |
| Wait for the first token, 8,192-token prompt | **17 s** | 108 s |
| pi coding agent, "fix a bug" task (median of 3, all solved) | **24.0 s** | 49.9 s |
| pi coding agent, "add a function + tests" task | **33.1 s** | 66.7 s |
| Decode inside those pi sessions (every request) | **18.5 tok/s** | 8.1 tok/s |
| 2k-token turn on a conversation already 33k tokens long | **6.6 s, then 32 tok/s** | 15.7 s, then 8.7 tok/s |

Speed barely depends on how full the context is: a 2k-token turn starts in 6.1-6.6 s from 0 to 229k cached tokens.

### Gemma 4 26B-A4B (MoE, Q4_0): 1.3-1.4x faster than the fastest of llama.cpp and MLX

The whole model sits on the GPU (~14.6 GB). Details: [docs/models/gemma4-26b.md](docs/models/gemma4-26b.md).

| Mac GPU | lokinfer | llama.cpp | MLX |
|---|---|---|---|
| Writing speed (decode), 128-token chat | **8.9 ms / token (113 tok/s)** | 12.6 ms (79 tok/s) | 14.1 ms (71 tok/s) |
| Writing speed, 8,192-token prompt | **10.5 ms / token (95 tok/s)** | 14.9 ms (67 tok/s) | 16.3 ms (61 tok/s) |
| First token, 1,024-token prompt | **1.0 s** | 1.4 s | 1.4 s |
| First token, 8,192-token prompt | **8.9 s** | 14.0 s | 11.3 s |
| Served to pi (one client): first token cold / warm, decode | **1.41 s / 0.31 s, 9.8 ms** | 1.88 s / 0.53 s, 14.0 ms | |

Served to pi with 1 or 2 clients, lokinfer was ahead of llama-server on 24 of 24 cells.

### Qwen3-ASR 1.7B (speech to text): #1 on every scenario, Mac and iPhone

Audio in, text out, entirely in lokinfer (decoding, resampling, mel features, encoder, LM, the generation loop), with
the same transcripts as the reference Python implementation. Compared with llama.cpp, mlx-audio, mlx-audio-swift,
mlx-qwen3-asr and transcribe.cpp. Details: [docs/models/qwen3-asr.md](docs/models/qwen3-asr.md),
[docs/speech-to-text.md](docs/speech-to-text.md).

| Time to the first word of the transcript | lokinfer | fastest other engine |
|---|---|---|
| Mac GPU, 10 s clip | **80 ms** | 113 ms (mlx-qwen3-asr) |
| Mac GPU, 5 min recording | **2.0 s** | 2.8 s (mlx-audio-swift) |
| Mac GPU, 20 min recording | **12.3 s** | 14.2 s (mlx-audio-swift) |
| iPhone GPU, 10 s clip | **78 ms** | 214 ms (mlx-audio-swift) |
| iPhone GPU, 5 min recording | **2.3 s** | 3.8 s (mlx-audio-swift) |

Over all scenarios lokinfer is #1 on 12 / 12 on the Mac (first word 1.51x faster, geomean) and 11 / 11 on the iPhone
(2.24x faster).

## All models

Results are recorded on two pages: one forward pass per model and device
([docs/results/model-results.md](docs/results/model-results.md)), and full text-in / text-out runs
([docs/results/e2e-results.md](docs/results/e2e-results.md)). "#1" counts the cells where lokinfer is the fastest of
all engines measured.

| Model | Devices | Forward pass #1 | End to end #1 | Doc |
|---|---|---|---|---|
| Mistral 5 Nano 95B-A7B MXFP4 (experts from the SSD) | Mac GPU | 7 / 7 | 6 / 6 | [mn5](docs/models/mn5.md) |
| Gemma 4 26B-A4B QAT Q4_0 | Mac GPU | 8 / 8 | 6 / 6 | [gemma4-26b](docs/models/gemma4-26b.md) |
| Gemma 4 31B QAT Q4_0 | Mac GPU | 8 / 8 | 6 / 6 | [gemma4](docs/models/gemma4.md) |
| Qwen3.8 27B Q5_K_M | Mac GPU | 8 / 8 | 6 / 6 | [qwen38](docs/models/qwen38.md) |
| Qwen3-ASR 1.7B f16 | Mac + iPhone, CPU + GPU | 81 / 84 | 23 / 23 | [qwen3-asr](docs/models/qwen3-asr.md) |
| Llama 3.1 8B / 3.2 1B f16 | Mac GPU / iPhone GPU | 19 / 19, 19 / 19 | 6 / 6, 6 / 6 | [llama3](docs/models/llama3.md) |
| Llama 3 8-bit, 4-bit, Q8_0, Q4_K_M, MXFP8, MXFP4 | Mac GPU, iPhone GPU | 4-8 / 8 each | | [llama3-*](docs/models/) |
| Kokoro-82M (text to speech) | Mac + iPhone, CPU + GPU | 64 / 64 | | [kokoro](docs/models/kokoro.md) |
| wav2vec2-base-960h (forced alignment) | Mac GPU | 5 / 5 | | [wav2vec2](docs/models/wav2vec2.md) |
| GPT-2 124M | Mac + iPhone, CPU + GPU | 12 / 12 | | [gpt2](docs/models/gpt2.md) |
| ResNet-18, MobileNetV2, DCGAN, MNIST MLP | Mac + iPhone, CPU + GPU | 6-8 / 8 | | [models](docs/models/) |

## Try it

Build the server, export a model folder once, start the server, and point any OpenAI-compatible client at it.
The full guide, with every flag and pi's setup, is [docs/server.md](docs/server.md).

```sh
cmake -S . -B build-server -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_OSX_DEPLOYMENT_TARGET=27.0
cmake --build build-server --target lokinfer-server
.venv/bin/python -m models.gemma4moe.export_text      # or models.mn5.export_text, models.qwen38.export_text, ...
build-server/lokinfer-server --model gemma-4-26b-a4b-it-qat-q4_0 --ctx-size 32768 --port 8080
```

With the [pi](https://github.com/badlogic/pi-mono) coding agent: add the server to `~/.pi/agent/models.json`
(docs/server.md section 4), then:

```sh
pi --provider lokinfer --model gemma-4-26b-a4b-it-qat-q4_0
```

The server prints one line per request: prompt tokens, cached tokens, prefill and decode speed.

Speech to text from the command line ([docs/speech-to-text.md](docs/speech-to-text.md)):

```sh
cmake --build build --target lokinfer-transcribe
build/lokinfer-transcribe recording.m4a                 # text on stdout
```

## Building

Requirements: macOS 27 / iOS 27 on Apple silicon (Metal 4), Xcode with the Metal toolchain, CMake 3.28+, Ninja,
Python 3.14 and [uv](https://docs.astral.sh/uv/) for the Python layer, tests and benchmarks.

```sh
# C++ library, tools, unit tests
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET=27.0
cmake --build build
build/lokinfer_unit_tests

# iOS static libraries (scripts/ios_deploy.sh builds and runs the on-device test host)
cmake -S . -B build/ios -G Ninja -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos \
      -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=27.0
cmake --build build/ios

# Python (editable: C++ changes are rebuilt on `import lokinfer`)
uv venv --python 3.14 && source .venv/bin/activate
uv pip install scikit-build-core==1.1.1 nanobind==3.1.0 numpy torch==2.14.1 lit filecheck
uv pip install --no-build-isolation -e .
```

The GPU kernels are compiled into `lokinfer.metallib`, which ships with the library. The Python package finds it by
itself. C++ apps set `LOKINFER_METALLIB` to its path before creating the first GPU model.

## Using the library

Python: build, compile, run, save ([docs/python-api.md](docs/python-api.md)):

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

C++: load a saved model and run it (link `lokinfer_runtime`; one executable runs one call at a time):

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

Higher-level C++ APIs: text generation ([docs/text-pipeline.md](docs/text-pipeline.md)) and speech to text
(`lk::speech::SpeechToText`, [docs/speech-to-text.md](docs/speech-to-text.md)).

## Documentation

| Topic | Docs |
|---|---|
| How it works | [compiler](docs/compiler.md), [runtime](docs/runtime.md), [verifier](docs/verifier.md), [text pipeline](docs/text-pipeline.md), [server](docs/server.md), [server architecture](docs/server-architecture.md) |
| Models too big for memory | [big-models.md](docs/big-models.md): expert streaming from the SSD, expert caches, GPU residency on large working sets |
| Porting a model | [how-to-port-transformer-model-details.md](docs/how-to-port-transformer-model-details.md), [how-to-port-model-details.md](docs/how-to-port-model-details.md) |
| Measuring and profiling | [benchmarking](docs/benchmarking.md), [baselines](docs/baselines.md), [profiling](docs/profiling.md), [prof-lokinfer](docs/prof-lokinfer.md), [autotuning](docs/autotuning.md), [perf dashboard](docs/perf-dashboard.md) |
| Correctness | [correctness-testing.md](docs/correctness-testing.md), [Kokoro E2E](docs/kokoro-e2e-test.md), [Qwen3-ASR E2E](docs/qwen-asr-e2e-test.md), [wav2vec2 alignment E2E](docs/wav2vec2-align-e2e-test.md) |
| Results | [model results](docs/results/model-results.md), [end-to-end results](docs/results/e2e-results.md) |
| What was tried, kept and rejected | [optimization diaries](docs/optimization-diaries/), one per model and device |

## Tests

```sh
build/lokinfer_unit_tests       # C++ unit tests (Catch2)
lit -q tests/lit                # IR / pass tests (FileCheck)
python -m pytest -q -n 6        # kernels, models, Python API, server (pytest-xdist)
scripts/ios_deploy.sh           # the C++ tests on a connected iPhone
```

Model tests compare against the reference implementation (PyTorch at f32; f16 models against float64 goldens, bounded
by the reference's own f16 error). The iPhone, baseline and end-to-end tooling reads machine-local settings from a
git-ignored `lokinfer.local.json` (copy `lokinfer.local.example.json`, see
[docs/benchmarking.md](docs/benchmarking.md#local-configuration)). The library itself needs none of it.

## Repository layout

| Path | What |
|---|---|
| `include/`, `src/` | IR, verifier, compiler passes, runtime (CPU thread pool, Metal 4 GPU), text and speech pipelines, server |
| `kernels/` | CPU (NEON, SME2, Accelerate) and GPU (Metal) kernels |
| `python/` | the Python package and its nanobind extension |
| `models/` | model graphs, exports and reference implementations |
| `tools/` | `lokinfer-server`, `lokinfer-transcribe`, `lokinfer-opt`, `lokinfer-serve` (remote executor for the iPhone), `prof-lokinfer` |
| `tests/`, `bench/`, `perf/` | tests, benchmarks and the recorded results |
| `ios/` | the iOS test host |
| `docs/` | everything above |

Only sources, docs, tests and recorded data are committed, never build outputs or caches ([git hygiene](docs/git-hygiene.md)).

## Versions

The version is in `VERSION` (`pyproject.toml` matches) and each release is a git tag `v<version>`. As a CMake
dependency:

```cmake
include(FetchContent)
FetchContent_Declare(lokinfer GIT_REPOSITORY <this repository's URL> GIT_TAG v0.0.3)
set(LOKINFER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(lokinfer)
target_link_libraries(my_app PRIVATE lokinfer_runtime)
```

C++ sees the version as `LOKINFER_VERSION`, Python as `lokinfer.__version__`. As a dependency lokinfer builds only its
libraries and `lokinfer.metallib`. To build only what an app uses:

| CMake option | Default | Effect |
|---|---|---|
| `LOKINFER_MODELS` | `all` | the models whose GPU kernels `lokinfer.metallib` holds, e.g. `kokoro` ([models/kernels.cmake](models/kernels.cmake)); `kokoro` alone is 1.09 MB, `all` 16.4 MB |
| `LOKINFER_BUILD_TEXT` | `ON` | `lokinfer_text`, the text LLM pipeline |
| `LOKINFER_BUILD_SPEECH` | `ON` | `lokinfer_speech`, speech to text (needs text) |
| `LOKINFER_BUILD_REMOTE` | `ON` | `lokinfer_remote`, the remote device server (needs text) |
| `LOKI_METAL_DEBUG_INFO` | `ON` | kernel sources and line tables in the metallib (for shader profiling) |

A model run on a metallib built without its kernels fails with an error naming the missing kernel; it never falls back
to another kernel.

## License

MIT, see [LICENSE](LICENSE). lokinfer contains no code from other inference engines: every kernel is its own.
