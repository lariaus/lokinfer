# wav2vec2-base-960h (CTC) on lokinfer

## Supported variants

- wav2vec2-base-960h on Mac GPU: `facebook/wav2vec2-base-960h` (Wav2Vec2ForCTC, 94.4 M parameters). Weights f16
  (the checkpoint's values are exactly representable in f16: lossless), activations f32, attention with f16 Q / K / V
  inputs and f32 accumulation / softmax (as every fast wav2vec2 engine does; accepted by the user 2026-12-20).

Plan and history: [impl-notes/wav2vec2-port-plan.md](../impl-notes/wav2vec2-port-plan.md); optimization diary
[optimization-diaries/wav2vec2-mac-gpu.md](../optimization-diaries/wav2vec2-mac-gpu.md); Level 1 scorecard
[impl-notes/wav2vec2-mac-l1-scorecard.md](../impl-notes/wav2vec2-mac-l1-scorecard.md); alignment E2E test
[wav2vec2-align-e2e-test.md](../wav2vec2-align-e2e-test.md).

## What it computes

One mono 16 kHz waveform in -> per-frame CTC logits and natural-log probabilities [frames, 32] out, frames =
(samples - 400) // 320 + 1 (20 ms per frame), columns in the checkpoint's vocabulary order (0 = `<pad>` = the CTC
blank, 4 = `|` = word delimiter, 5..31 = `E T A O N I H S R D L U M W C F G Y P B V K ' X J Q Z`). The whole forward
pass is one lokinfer GPU graph, the processor's per-waveform mean / variance normalization included: pass raw samples,
normalized exactly once (by the graph).

Input contract (Python `models/wav2vec2/model.py` `validate`, C++ `Wav2Vec2Ctc::run`): f32 samples on the PCM16 grid
(int16 / 32768), finite, 400 samples (one frame) to 480000 (30 s, one attention context). Longer audio is refused,
never split: the caller chooses the split (the app's aligner splits a pass into ceil(n / 30 s) numpy.array_split
parts and concatenates their rows). No state is kept between calls; any length in any order on one loaded model.

## Use

Python:

```python
from models.wav2vec2 import model as M
m = M.Wav2Vec2Ctc.load()                 # builds the opt graph from the HF checkpoint
m = M.Wav2Vec2Ctc.from_package()         # or: the exported package (no HF / PyTorch needed)
logits, log_probs = m(samples)           # f32 [frames, 32] each, caller-owned copies
```

Package (`lokinfer-ctc/1`, made once by `python models/wav2vec2/export.py [OUT]`, default
`~/.cache/lokinfer/models/wav2vec2-base-960h`, ~189 MB): `manifest.json` (format, HF id + revision, sample rate,
min / max samples, frame geometry, vocabulary, blank, word delimiter, graphs), `forward.gpu.skel` + `blobs/<sha256>`,
and `.complete` written last (a folder without it is refused).

C++ (`include/lokinfer/speech/wav2vec2.h`, library `lokinfer_speech`): `lk::speech::Wav2Vec2Ctc::load(dir)` ->
`run(samples, n)` -> `CtcOutput {frames, logits, logProbs}`; `ctcGreedy` gives a quick transcript for logs.

CLI `lokinfer-wav2vec2` (`tools/lokinfer_wav2vec2.cpp`): one model load, any number of chunks, one JSON line per chunk
(index, file, start, end, samples, frames, ms, greedy CTC text, .npy paths):

```sh
lokinfer-wav2vec2 [--model DIR] [--out DIR] [--logits] AUDIO...      # whole files (<= 30 s each)
lokinfer-wav2vec2 --manifest chunks.txt --out npy/                  # lines: PATH [START_S END_S]
lokinfer-wav2vec2 --bench 30 clip.wav                               # + warm median / p95, peak memory
```

Audio files of any format / rate / channel count are downmixed, resampled to 16 kHz and put on the PCM16 grid; a
chunk outside 400 samples .. 30 s prints an `error` line and the exit code is 1. A 46 min recording = ~100 chunks in
one process; the alignment E2E run (93 calls) takes 3.4 s wall with a 124 ms model load.

## Correctness

- Model tests (`tests/models/test_wav2vec2.py`, rule in the plan doc "Correctness rule", decided before any lokinfer
  output existed): logits and log-probs vs float64 truth on synthetic signals, LibriSpeech slices of every length
  (1 frame .. 30 s, stride-boundary lengths) and, locally, real recordings from `$LOKINFER_W2V_AUDIO_DIR` (never
  committed); bounds = PyTorch fp16's envelope; argmax 100 %; repeated / changing lengths bit-identical; invalid inputs;
  normalization once; vocabulary order. Package and CLI: bit-identical to the in-memory model.
- Op tests: `tests/kernels/test_wav2vec2_gpu.py` (basic graph ops) and `tests/kernels/test_wav2vec2_opt_gpu.py`
  (every GEMM tile, attention, conv stack, positional conv, CTC head, multi-threadgroup normalization) vs float64.
- Alignment E2E ([wav2vec2-align-e2e-test.md](../wav2vec2-align-e2e-test.md)): word alignments from lokinfer vs the
  PyTorch reference with the app's aligner on 80 items / 2777 words: PASS (99.96 % of boundaries within 1 frame, the
  same words aligned, the same accuracy against MFA / Kokoro reference timings).

## Performance (Mac GPU, M2 Max)

References (user: only the 1-2 best): MLX (mlx-audio's model code, fp16, compiled for >= 10 s) and torch MPS (sdpa,
fp16); MLX is the fastest at every case.

| level | result |
|---|---|
| L1 kernels at every E2E shape (1 / 5 / 10 / 20 / 30 s) | 45 / 45 won vs MLX, avg 0.811 (min 0.392, max 0.979) |
| L2 forward pass (results.html) | 5 / 5 won vs MLX fp16 |
| L3 E2E | dropped by the user ("ok ignore l3") |

L2 (record 6, 2026-12-20, clean start), median ms per call:

| case | lokinfer | MLX fp16 | torch MPS | lokinfer / fastest |
|---|---|---|---|---|
| 1 s | 3.73 | 6.05 | 9.95 | 0.616 |
| 5 s | 13.12 | 14.36 | 18.10 | 0.914 |
| 10 s | 24.17 | 27.87 | 29.37 | 0.867 |
| 20 s | 49.48 | 52.64 | 57.32 | 0.940 |
| 30 s | 76.32 | 80.98 | 90.10 | 0.942 |

What made it fast (details in the diary): a W2V GEMM family on f16-exact weights with a per-shape tile table and a
shifted last row tile; an own flash attention (8 simdgroups sharing each K / V tile, hoisted fragment addresses, K
transposed for T >= 384, f16 inputs); the positional conv as one split-K grouped GEMM fused with GELU / residual / LN;
the CTC head on simdgroup matrices; conv0 statistics specialized for kernel 10 / stride 5; the input normalization
over many threadgroups. Declined / lost: f16 GEMM inputs (broke the test bounds; declined by the user), 48x48 tiles,
f16 activations elsewhere.
