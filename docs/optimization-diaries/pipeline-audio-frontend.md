# Pipeline component: audio front end

Current state (2026-12-08): `src/audio/` (namespace `lk::audio`, header `include/lokinfer/audio/audio.h`):
`readAudioFile` (ExtAudioFile: wav / flac / m4a / mp3), downmix, the torchaudio kaiser_best resampler + `ResamplerStream`,
the log-mel as one DFT GEMM + one mel GEMM on Accelerate in 64-frame blocks aligned to absolute frames, `MelSpec` knobs
for other models, `StreamingLogMel` (raw rows of stable frames cached, whole-input max clamp applied last), `AudioSpec`
(the manifest's `inputs.audio`). Streaming == batch bit for bit on Mac and iPhone; vs transformers <= 3e-5 (Qwen3-ASR
recipe) / rtol 1e-4 (6 other recipes). Batch log-mel on the M2 Max: 10 s 1.25 ms, 30 s 2.37 ms, 300 s 18.9 ms.

## 2026-12-08 · S2 generic front end + streaming exactness · kept
- Idea: one front end for every audio model (JSON recipe), and a streaming path that recomputes only what new samples
  change, so real-time STT (S8) reuses features without drifting from the offline result.
- Method: tests/python/test_audio_frontend.py (54: recipes vs transformers.audio_utils, streaming vs batch after every
  push in 6 patterns + a late loud click, stream resampler vs one-shot at 6 rates x 3 patterns, decoder vs ffmpeg PCM),
  tests/unit/test_audio.cpp (same exactness checks, run on the Mac and on the iPhone 18 Pro Max through scripts/ios_test.sh).
  Timing: `.venv/bin/python`, 30 runs, median, after one warm call.
- Result:
  - Resampler stream: bit-exact only once each output's dot product has a fixed summation order (4 interleaved double
    accumulators, `(a0 + a1) + (a2 + a3)`); a fixed-order float sum was exact but 2.2e-7 off torchaudio (> 2e-7 gate).
  - Mel stream: exact on the Mac with GEMM blocks of any size starting at the requested frame; **not on the iPhone**
    (first push differs): Accelerate on the phone gives different bits for the same row at a different M. Fix: GEMM
    blocks of exactly 64 rows aligned to absolute frame indices (unused rows zero), the vForce log run on the whole
    block -> exact on both devices (3307 assertions on the phone).
  - Cost of the fixed blocks: batch 10 s 1.19 -> 1.25 ms, 30 s 2.09 -> 2.37 ms, 300 s 15.9 -> 18.9 ms (+5..19 %, about
    0.1 % of E2E). Accepted: exactness on both devices matters more; revisit only if a profile shows the front end.
  - Decoder: wav / flac identical to ffmpeg; mp3 <= 1e-4 after parsing the LAME / Lavc tag's delay + padding (Core Audio
    ignores it for these files); m4a <= 1e-6 when encoded without PNS (ffmpeg `-aac_pns 0` or afconvert).
- Decision: kept. Next for the front end: features into a shared MTLBuffer (S3, MediaEncoder), the L7-style component
  bench vs HF / torchaudio / whisper.cpp-style mel at S7.
- Tooling found on the way: scripts/ios_test.sh trusted the console, which stopped at the failing test's header and
  exited 0 with 2 failures; it now reads the device JUnit report (and rejects a report older than the launch).
- Refs: docs/impl-notes/qwen3-asr-e2e-plan.md S2, docs/how-to-port-transformer-model-details.md "Front end (features)",
  src/audio/mel.cpp, src/audio/resample.cpp, src/audio/decode.cpp.
