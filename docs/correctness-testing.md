# Correctness testing

How lokinfer proves a kernel, a graph or a model is right. Sections are marked **[built]** or **[planned]**.
The rules come from `impl-notes/original-plan.txt` (test through graphs; references from another framework or
from another kernel in the project) and from the 2026-11-01 plan review.

## Levels

1. **Unit tests [built]** — C++ (Catch2, `tests/unit/`): dims, text and binary round trips, verifier, passes,
   runtime end to end on tiny graphs. Compiler passes have FileCheck tests (`tests/lit/`, one directory per pass).
   Python (`tests/python/`): tensor interop, tracing, compile, save/load, remote protocol.
2. **Kernel tests [built]** — `tests/kernels/` (Kokoro basic + fused CPU/GPU sets, GEMM, steel, Winograd,
   depthwise, transformer kernels): every kernel runs through a one-op graph
   (eager call) and is compared with the PyTorch functional op over **varied shapes**: odd sizes, length 1, every
   stride/dilation/padding combination the target models use, batch 1 and typical batch. Tolerances are stated
   per kernel in the test and justified (f32 reordering grows with the reduction length: use `rtol·√K`).
3. **Fused-kernel tests [built: vs the float64 torch composition of the ops a fused kernel replaces
   (`test_kokoro_conv_fused.py`, `test_winograd_gpu.py`, `test_transformer_fused.py`, ...); planned: vs the
   composition of lokinfer's basic kernels]** — a fused kernel is compared with the **composition of basic kernels**
   it replaces, over the same shape sweeps, in addition to PyTorch. The basic kernels are therefore a reference
   layer: kept simple, never optimized, and the oracle on devices without PyTorch (the iPhone).
4. **Stage tests [built, M1]** — a model graph is built with named intermediates; each is compared with the
   captured reference (`models/kokoro/reference.py` captures every stage of Kokoro bit-exactly from the reference
   PyTorch `infer()` math; `tests/models/test_kokoro.py::test_stages_forced_durations`, CPU and GPU builds).
   Token-rate stages must match to ~1e-4 relative; frame-rate stages to ~1e-3; anything looser needs a written
   reason (measured: token-rate and decoder ≤ 5e-5; `post` < 1e-2 and the harmonic source judged by magnitude +
   energy-weighted phase, both phase-sensitive, see the golden rule below).
5. **Model tests [built]** — the whole forward vs the reference outputs: exact where exactness is cheap
   and decisive (Kokoro durations: a ±1 frame flip changes the output length), metric-based where f32
   reordering makes bit-closeness meaningless (Kokoro audio: SNR against the reference, threshold set from the
   float64 golden below). Plus whole-dataset checks when they exist (MNIST test accuracy = 97.44 %). The other
   models (`tests/models/`) are compared with torchvision / Hugging Face / PyTorch outputs; GPT-2 generation must
   match HF `generate` token for token.
6. **Speed-regression tests [built: Kokoro; planned: other models]** — `tests/perf/`, see `docs/benchmarking.md`.

## Test tiers [built 2026-11-05]

Plain `pytest` runs the **default tier**: fast, and it still covers every code path. Tests marked `slow` run with
`--run-slow` (or `LOKINFER_RUN_SLOW=1`): the milestone tier. Tests marked `long` run with `--run-long`
(`LOKINFER_RUN_LONG=1`, implies `--run-slow`): the release tier, minutes to an hour. Qwen3-ASR's model tests use all
three: default = 2 s, 10 s, the padding clip, a 1-row last encoder window and silence (~1-2 min per device); slow = the
other clips up to 111 s and the 300 s encoder / prefill and teacher-forced passes; long = the 20 min ones (slow on the basic kernels by
design: run it on the optimized ones). On the iPhone the 20 min ones skip (KV capacity > the phone's one 5 min pass,
`MAX_CAP["iphone"]` = 6656 tokens; 2026-11-14). Add longer contexts to slow / long, not new code paths: those belong in the
default tier.

**Which tier to run (user, 2026-12-19):** at the end of a step, a port or a phase, run the **normal suite only**:
`scripts/test.sh` = Catch2 unit + lit + plain `pytest` (default tier). Do **not** run the long / optional tiers
(`--run-slow`, `--run-long`, the megakernel tests, the long E2E tests) unless the user asks for them or starts a
pre-tag full test. A port's own golden model test (`tests/models/test_<model>.py --run-slow`) is the only exception,
when a change touches that model's forward pass.

## Rules

- **Test through graphs, not kernels in isolation.** The runtime overhead is ~320 ns per one-kernel graph call (LPM off, 2026-11-02), so a
  one-op graph costs nothing and tests the ABI, the type rule and the kernel together.
- **Op definitions live in Python; the C++ adapter must agree.** [built] `tests/python/test_registry.py`: every
  Python op is registered on the device its name says, and every registered kernel has a Python definition.
  Attribute order needs no check: kernel attrs reach the adapter in attribute-name order and structural attrs are
  never passed (`isStructuralAttr`).
- **Golden references for phase-sensitive math.** [built] Kokoro's harmonic source accumulates ~5·10⁵ rad of
  phase; f32 ulp there is ~0.03 rad, so torch's own f32 result is not a bit-exact oracle. A float64 numpy golden
  of SineGen/STFT/iSTFT is the reference; both torch and lokinfer are measured against it, and the test
  tolerance is torch's own error (`reference.golden_audio`, used by the free-running SNR tests).
- **Forced inputs for data-dependent paths.** The Kokoro graph accepts forced durations so the decoder can be
  tested independently of duration flips; `repeat_interleave` must reject `frames ≠ Σdur` rather than pad.
- **Never silently widen a tolerance.** A failing stage test is a bug or a documented numerical difference.
- **Untrusted input is tested as such.** [built] The `.lkm` loader, text and dim parsers (`tests/unit/test_binary.cpp`,
  `test_text.cpp`, `test_dim.cpp`) and the remote protocol get fuzz-style cases (truncation, overflow, out-of-range
  enums, bad ids) that must return errors, never crash.
  Remote protocol: `tests/unit/test_remote_fuzz.cpp` (`[remote][fuzz]`, in the unit suite on the Mac and on the
  phone) drives the real server session (`lk::remote::serveConnection`, the code of `lokinfer-serve` and LokiHost)
  over a socketpair: malformed headers (bad magic/version, > 2 GiB, a 2 GiB claim then a hang-up with a footprint
  check, truncated header), ~50 hand-written hostile requests (every message type: bad shas, path traversal, hash
  mismatch, dtype 9 / 256, rank 17, negative / overflowing / `INT64_MAX` dims, shape↔nbytes mismatches both ways,
  truncated data, scalar byte counts, unknown model ids, generated-input and comparison abuse), 3000 seeded random /
  mutated frames, and 400 corrupted model blobs that are loaded and, when the loader and verifier accept them, run.
  After each, the session must still serve a valid RUN correctly. `tests/python/test_remote.py::
  test_hostile_frames_against_lokinfer_serve` repeats a few against a real `lokinfer-serve` process. Bugs it found
  (fixed): non-UTF-8 GPU_INSPECT names aborted the process inside Metal (`newFunction(nil)`); a header claiming 2 GiB
  made the server allocate 2 GiB before reading anything; dtype values ≥ 256 wrapped to F32 before the range check; a
  0-d tensor's byte count was not checked against its dtype.

## Model-level f16 rules (Qwen3-ASR) [built 2026-11-06]

A low-precision (f16) model can't be compared with a float64 reference element by element: f16 rounding noise,
amplified through dozens of layers, is the expected error. `tests/models/test_qwen3_asr.py` measures lokinfer against
G-f16w (float64 on the f16-rounded weights) and bounds it by **torch f16's own error on the same quantity** (plus an
absolute floor of 2e-4 on each relative-error bound: torch f16 can be lucky on a tiny case), with each quantity
checked for what it can reliably show. Every output must also be finite (no NaN / inf).

| quantity | rule | catches |
|---|---|---|
| encoder output, LM final normed hidden state of every prompt row (`lm_norm`) | RMS rel. error ≤ 2× torch's and max ≤ 4× torch's | systematic precision loss (an f16 accumulation, a wrong rounding), a gross local error (a wrong chunk / row) |
| logits (prefill's last row; the long passes' 16 sampled positions) | argmax = G-f16w's unless G-true's top-2 gap < 0.05; RMS ≤ 4× torch's per row; pooled RMS over the 16 positions ≤ 2× torch's | functional errors (a wrong RoPE angle, a wrong mask) |
| transcripts (clips ≤ 111 s) | greedy tokens = G-true's, first difference allowed only at a near-tie | anything that changes the output |

Why not "max element error ≤ 2× torch's" (the first rule): it is a lottery. Four equally precise CPU encoder variants
gave a 111 s worst row of 8.3e-3 … 2.26e-2 vs torch's 9.5e-3 (RMS 1.8–2.4e-3 vs 2.1e-3, p50 / p90 / p99 below
torch's). Why not RMS on logits alone: one row of logits is ill-conditioned: hidden states as accurate as torch's
(layer 27: CPU 3.05e-3, GPU 3.15e-3, torch 2.80e-3) gave last-row logit RMS of 1.6e-3 … 6.4e-3 depending on the
direction of their tiny errors (2026-11-06 investigation; CPU prefill bit-deterministic).

Power, checked with injected faults (2026-11-06, GPU): weights perturbed at bf16 precision (×(1 ± 2⁻⁹)) fail the
encoder rule at 300 s; RoPE θ off by 1 % fails the logit rules at 300 s (aggregate hidden-state statistics can't see
it: 2.90e-2 vs torch's 2.49e-2); one-ulp f16 weight noise (2⁻¹¹) passes, as it should. Short clips (10 s) pass all
three faults: short positions barely move under them, the long clips are the ones that show them.

## Model-level 8-bit rules (Llama 3 8-bit) [built 2026-11-17]

A pre-quantized checkpoint (MLX affine int8: `w = s * q + b` per group of 64) defines the model as its exactly
dequantized weights, not the original bf16 model:
- Goldens (`python -m models.llama3.goldens <size> --format q8`): float64 on the exact dequantized weights (truth),
  plus torch f16 MPS on the f16-rounded dequant (the "f16 engine" reference for the RMS ratio); the same token / near-tie
  rule and logit bounds as the f16 rules above (8B: worst 1.93x torch f16's RMS).
- Kernels (`tests/kernels/test_q8_gpu.py`): two references by path. M = 1 GEMVs never round the weight: reference =
  the exact dequant, bound = f16 output rounding + 2^-22 per group of the separate `|s sum(xq)| + |b sum(x)|` products
  (they cancel: b ~ -128 s, so the float error follows their size, not w's). Every M > 1 path rounds the weight once to
  half (`half(fma(s, q, b))`, the `dequant_q8` value): reference = x @ f16(w)^T, the one-rounding GEMM bound. A new
  path must keep that rounding (the half-dequant option is tested bit-identical to the float one).
- The certified 8-bit head (`lm_head_argmax_cert_q8_opt`) must equal the dense q8 head + argmax exactly: its rescore
  is the dense kernel's per-row arithmetic, and its screening tables store ||A_row|| (A = |s q| + |b|) in the
  row-norm slot so the screen's rounding term covers the dense q8 kernel's error (tests: random, the full head shape,
  duplicate best rows, a flat head forcing the fallback; Mac and phone).
- Model tests of big checkpoints: build every graph of a module from ONE weight load (module fixture) and free a
  second weight set (e.g. the basic variant's raw planes, class-scoped) before the next is built.
- 4-bit (MLX affine 4-bit, 2026-11-18): the same rules (`--format q4` goldens, `tests/kernels/test_q4_gpu.py` with the
  same two references and bounds, `tests/models/test_llama3_q4.py` in its own module so the 4-bit and 8-bit weight
  sets are never loaded together). The reference's unpack is checked bit for bit against `mx.dequantize(bits=4)`.

- Mixture of experts (Gemma 4 26B-A4B, 2026-12-19): the top-k router is a discrete choice. Where the float64
  reference's 8th and 9th router logits nearly tie, an f16 run (ours, or torch f16 itself) can select another expert,
  and that row's logits jump 3-30x above the usual f16 error (observed at G-true router gaps 1e-5 - 1.1e-3). The
  goldens record `g_true_router_gap` (per sampled row, the smallest 8th - 9th gap over the layers;
  `python -m models.gemma4moe.goldens --router-gaps` adds it to existing files). A row may exceed the 4x RMS bound only
  if its gap < 2e-3 AND its RMS stays <= 0.05 (torch f16's own worst flip), on at most 10 % of the sampled rows; tokens
  and argmax: a near-tie is a G-true top-2 gap below max(0.05, torch f16's own measured top-2 gap perturbation on the
  case) (0.31-0.52 here: router flips move logits ~10x more than in a dense model), and the median RMS ratio over the
  rows must stay <= 1.5 (basic: 0.58 / 0.91 / 1.20) so a systematic error still fails. Reference pitfall: the float64
  golden pass must run with the same torch thread count (12) to be reproducible: a re-run at the default count
  differed by up to 3.1 in a logit (long case), with 12 threads it matched exactly. Kernel tests of the router use well-separated logits plus an explicit tie case
  (identical expert rows -> the lowest index), as llama.cpp's test_topk_moe.

## On the iPhone [built; run on the phone 2026-11-02]

`scripts/ios_deploy.sh` runs the C++ suite on the phone and then keeps the remote executor up.

**Python graph suite on the phone** (`tests/conftest.py`): `pytest --device=iphone` (or `LOKINFER_DEVICE=iphone`;
the UDID comes from `LOKINFER_IPHONE` or `devicectl`). Every compiled graph — `CompiledModel.__call__`, which also
serves eager kernel calls — runs on the phone through the remote executor: the model is uploaded once by content
hash, and the phone's outputs are what the test asserts on (they are written into the result tensors the same graph
produces on the Mac, so tests see ordinary `lokinfer.Tensor`s). Mutable inputs (`lk.MutableType`, KV caches) go
through a device tensor per call — written, run in place, read back into the caller's own array, freed — so the
caller sees the device's writes exactly as on the Mac (slow; small caches only) [2026-11-05]. A test that ran no graph on the phone (tensor
interop, save/load, registry) is reported **skipped**, never passed; `tests/tools` and `tests/perf` are Mac-only.
References stay on the Mac (PyTorch, float64 numpy, `~/.cache/lokinfer/<model>/ref/`). First phone run
(2026-11-02): sweeps + remote + MobileNetV2 + MNIST + GPU depthwise 62 passed / 1 skipped (Mac-only), Kokoro app59f
(CPU + GPU stages, free-running durations, SNR) 5 passed. `--device=serve` runs the same remote path against a local
`lokinfer-serve`, to validate it without the phone.

**Former known failure on the phone, fixed 2026-12-12:** `tests/models/test_kokoro.py::
test_free_running_durations_match[app47m]` failed on the iPhone CPU path (36.7 dB vs the 37.45 dB limit; accepted by the
user 2026-11-07). Cause: the CPU harmonic source copied torch's f32 op order and rounded SineGen's ~1e6 rad phase to f32
(~0.06 rad), so the audio SNR vs the f64 golden moved with every summation-order change upstream. The phase now runs in
double (kernels/cpu/kokoro_signal.cpp); app47m 51.7 dB on the iPhone (Mac 51.8), every case well above torch f32. The
harmonic-source kernel tests judge it against the float64 SourceModuleHnNSF.

**On-device reference sweeps** (`tests/python/test_device_sweeps.py`, 26 cases): one graph computes an optimized
kernel and its oracle side by side — the fused MobileNetV2 block vs conv 1×1 → depthwise 3×3 → conv 1×1 (CPU), the
GPU depthwise conv vs the CPU one, the GPU `gemm_bias` (small-M, steel, tiled) vs the basic CPU GEMM — with inputs
**generated on the device from a seed** and the two outputs **compared on the device** (RUN2): only the small model
and a few numbers cross the cable. They run against a local `lokinfer-serve` by default, the phone with
`--device=iphone`.

**Test data crosses the cable once** (RUN2, `include/lokinfer/remote/server.h`): `RemoteDevice.put_tensor(x)`
stores an input or reference as a content-addressed blob (sha256 of the encoded tensor; the phone keeps blobs in
Application Support across sessions and reinstalls, like models; the client remembers which it already sent),
`run2(mid, [Blob, Generated(shape, seed), array], compare=[(output, Blob or other output, rtol, atol)],
return_outputs=False)` runs on them and returns per-output statistics computed on the device (mismatches at
`atol + rtol·|ref|`, worst index, max error, sums of squares for relative RMS / SNR). `lokinfer.remote.generate`
reproduces the device's generator (splitmix64 + Box-Muller) in numpy, so a Mac-side reference for generated inputs
needs no transfer either.

## End-to-end model tests (the full test's step 2)

- Kokoro TTS: [kokoro-e2e-test.md](kokoro-e2e-test.md) (audio similarity vs the Python reference, Mac + iPhone GPU,
  listening page).
- Qwen3-ASR speech-to-text: [qwen-asr-e2e-test.md](qwen-asr-e2e-test.md) (fully native and automatic since S5,
  2026-12-08: the whole pipeline on the Mac and on the iPhone vs the transformers reference on Kokoro-synthesized
  texts, LibriSpeech clips 2 s - 5 min, edge clips, context / detected-language variants and the user's recordings;
  gates: WER agreement vs a bf16 baseline, accuracy, sanity, generated ids with the near-tie rule, language; each
  gate broken on purpose by `compare.py --inject`).

## Text pipeline (E2E) rules [built 2026-11-29]

The text layer (docs/text-pipeline.md) is tested against Hugging Face at every stage, with tolerances fixed before the
first run (method: docs/how-to-port-transformer-model-details.md "General guidelines for writing tests"):
- Tokenizer and chat templates: **exact** (ids and rendered text byte-identical; seeds, fuzz, 10 template families).
- Greedy generation (O1): ids equal the torch-f16 golden until a first difference allowed only at an f64 near-tie (top-2
  gap < 0.05); from there the golden is teacher-forced and every position must give the f64 argmax or a near-tie.
- Distribution (O5): teacher-forced KL(f64 || ours) on our top-64 + a lumped tail, mean <= 4 x torch f16's own KL vs
  f64 + 1e-5, no top-1 flip outside a near-tie (measured: ~4x below torch f16).
- Equivalent paths (O2): pipelined == synchronous decode and logits-path == GPU-argmax greedy are exact; warm (prefix
  reuse) == cold is near-tie class.
- Every gate was shown to fail on an injected bug (`LOKINFER_TEXT_FAULT=pos+1`: O1 diverges at token 12, KL 3000x).
- On the phone: `pytest --device=iphone tests/models/test_llama3_e2e.py` runs the same checks with the whole pipeline in
  LokiHost.

### Added in the E2E port's L8 / L9 (2026-11-29 / 30)

- Small-T attention paths (rows / key-split flash): `test_attention_gqa_small_t_rows` (both modes vs float64; the
  ksplit mode adds the tensor-op term on the iPhone because cases below its gate fall through to the tensor kernel).
- iPhone tensor attention variants: `test_attention_gqa_tensor_ops` v1..v7 (v1 bit-identical to variant 0, pinned
  explicitly since the default became 7), Llama 1B chunk shapes in GQA_CASES / GQA_SLOW.
- GEMV / GEMM: `test_f16_nk_gpu.py` variants ks8x2 (plain + folded rmsnorm), one-loop SwiGLU, 128x64 big tiles with
  their SwiGLU twins.
- GPU memory: the working-set check finishes open / in-flight GPU work before refusing an allocation (a dropped
  graph's buffers were held while a command buffer stayed open); `tests/python/test_gpu_working_set.py`.

### Mistral 5 Nano E2E (MN5.18, 2026-12-21)

- O1 through the whole pipeline (`tests/models/test_mn5_pipeline.py::test_greedy_vs_llamacpp`): free-running greedy
  on the three golden prompts = llama.cpp's greedy until a first difference at a float64 near-tie (MN5's NEAR_TIE 0.3,
  calibrated in tests/models/test_mn5.py) or onto the float64 argmax: short 35 / 64, medium 29 / 48, long 32 / 32.
  The teacher-forced rest (logit RMS, routing agreement) is `test_mn5_teacher_forced`. Warm == cold: the chat reuse
  paths (continue, snapshot restore) give the full-prefill logits within the clean-row bound and the same argmax.
- Gates shown to fail: a decode loop feeding the previous token fails O1 at step 2 (f64 margin 3.3). Decode positions
  shifted by 64 pass O1 (the tokens survive), but the teacher-forced gates catch them: decode-row logit RMS vs f64
  median 0.125 / max 1.62 against 0.017 / 0.21 correct (limits 0.08 / 0.6). **A +1 position shift is undetectable on
  this model** (median 0.010, inside f16 noise): 32 of 40 layers are GDP (no positions) and DSA's RoPE barely moves at
  a one-step shift, so the classic `pos+1` fault is no gate test for hybrid recurrent models. Use +64 or a stale token.

## Process isolation and phone transfers (2026-11-30)

- `@pytest.mark.own_process`: tests that need (nearly) the whole GPU working set (the 8-bit 8B graphs: 24.6 GB of the
  M2 Max's 26.8 GB). Alone they pass; after other big models in the same process the freed memory is not reclaimed
  yet, the init dequant pages and hits the GPU watchdog. In a mixed run conftest holds them back and, at the end,
  replaces the pytest process with a fresh one that runs them (exec: a child process with the parent alive still
  paged); the exit status is the worse of the two runs.
- Runtime: the GPU working-set check finishes open / in-flight GPU work before refusing an allocation (freed buffers
  are released only when the command buffer that may use them completes).
- `--device=iphone` / `serve` transfers: inputs >= 256 KiB go through the device's content-addressed tensor store
  (uploaded once per distinct tensor, kept across sessions; the blobs a test module stored are removed at its end).

## Where things are

| what | where |
|---|---|
| C++ unit + E2E | `tests/unit/*.cpp`, `scripts/test.sh` |
| speed regression | `tests/perf/` (opt-in, `LOKINFER_PERF_TESTS=1`) |
| pass tests | `tests/lit/<pass>/*.lkir` |
| Python API | `tests/python/` |
| kernel sweeps | `tests/kernels/` |
| model stage/E2E | `tests/models/` |
| references | `models/<model>/reference.py` → `~/.cache/lokinfer/<model>/ref/` |
| remote protocol fuzzing | `tests/unit/test_remote_fuzz.cpp`, `tests/python/test_remote.py` |
| device parameter, on-device sweeps | `tests/conftest.py`, `tests/python/test_device_sweeps.py` |
