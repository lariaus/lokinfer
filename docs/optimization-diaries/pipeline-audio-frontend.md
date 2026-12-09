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

## 2026-12-09 03:34: S10 prep, resampler prototype (scratch, not integrated)
- Why: the S7 component bench loses 44.1 kHz -> 16 kHz to torchaudio.Resample (2 s: 4.68 vs 0.25 ms).
- Research (docs/impl-notes/research-asr-e2e/s10-frontend.md): torchaudio reduces the ratio to 441 / 160 and runs one conv1d
  that Accelerate lowers to a GEMM on the matrix unit; ours did 2.2x fewer MACs but scalar f64 with a div / mod per output.
- Measured (standalone copy of our kaiser_best filter, 1 thread, median of >= 30 runs):
  | 44.1k -> 16k | current | NEON f32 polyphase | 2 x strided sgemm |
  |---|---|---|---|
  | 2 s | 3.47 ms | 0.90 ms (maxdiff 4.5e-8) | 0.052 ms (maxdiff 1.9e-7) |
  | 30 s | 52.3 ms | 13.7 ms | 0.41 ms (maxdiff 2.4e-7) |
  The sgemm form reads the input in place: K = 2 width + orig split into chunks of orig, each chunk a row-major
  [Q x orig] view with lda = orig (rows overlap legally), times the dense [orig x new] slice of the filter.
- 48 kHz -> 16 kHz (new = 1) is a GEMV: sgemm 2.39 ms, worse; NEON f32 0.75 vs 3.74 ms there.
- Open before integrating: streaming must equal offline bit for bit (the GEMM sum order may depend on the block
  size: feed whole periods in fixed-size blocks), and the torchaudio parity tests with f32 sums.

## 2026-12-09 03:45: S7 log-mel bench artifact (fixed)
- The S7 component row "log-mel clip-2s 0.76 ms vs torch.stft 0.31" was not the features: the log_mel binding built
  a new MelExtractor (f64 400 x 201 DFT basis + mel filters) and parsed the spec JSON on every call (0.65 ms at 20 ms
  of audio). The pipeline builds the extractor once at load; torchaudio's MelSpectrogram module keeps its tables.
- Fix: the bindings cache the extractor per spec string. Re-measured: 1 thread #1 at every length (2 s 0.158 vs
  0.304 ms, 20 min 79.6 vs 144.0 ms); 8 threads #1 at 2 s / 30 s, loses 5 min (19.5 vs 16.7) and 20 min (79.7 vs
  63.7): ours runs one thread. Lesson: check a component row's fixed cost against a near-empty input first.

## 2026-12-09 04:08: S7 resampler bench artifact (fixed)
- Same pattern as the log-mel row: the resample / resample_stream bindings built the kaiser filter per call (44.1 kHz:
  160 phases x 815 taps of Bessel evaluations, 2.7 ms); the pipeline caches it per rate. Bindings now cache per
  (from, to). 44.1k 2 s 4.68 -> 1.91 ms. 48 kHz #1 everywhere; 44.1 kHz still loses 2 s / 30 s (1 thread) and up to
  5 min (8 threads) to torchaudio.Resample: real, S10 (the strided-sgemm prototype above).
- 2026-12-09 05:41 follow-up (scratch): row bits vs block size, Mac, 30 s at 44.1k: 2..1000 periods per call ==
  one call; 1 period (M = 1, Accelerate's GEMV path) differs on 41 % of outputs. Integration plan: fixed aligned
  period blocks (as the mel extractor), re-checked on the iPhone (its sgemm varies with M).

## 2026-12-09 09:08: S10 resampler GEMM + NEON paths (in lokinfer)
- Built from the scratch prototype: ratios with new >= 16 (44.1 / 22.05 / 11.025 kHz -> 16k) run fixed 16-period blocks,
  each = chunks in-place strided sgemms [16, orig] x [orig, new] over a zero-padded copy of the block's input window;
  blocks aligned to absolute period indices, the same code in process() and ResamplerStream (stream == batch bit-exact,
  unit [audio] 3264 assertions). Other ratios: per-output NEON f32 dot (16 lanes, fixed order by tap count).
- 1 thread, Python binding (cached filter): 44.1k 2 s 1.91 -> 0.10 ms (torchaudio.Resample 0.25), 30 s 7.2 -> 0.73 ms;
  48k 2 s 2.0 -> 0.43 ms, 30 s 7.8 -> 1.66 ms.
- Accuracy vs the f64 torchaudio reference: max |diff| / peak <= 5.8e-7 (torchaudio's own f32: 4.4e-7 .. 2.3e-5); the
  parity tolerance moved from 3e-7 to 1e-6 x peak, documented in the test.
- Still to do: iPhone unit run (sgemm bits vary with M there; the fixed 16-period shape should hold), component rows.

## 2026-12-09 09:26: S10 log-mel across cores
- rawFrames splits its 64-frame blocks over dispatch_apply workers (>= 16 blocks per worker); each block is computed
  alone at the fixed [64, 400] x [400, 402] / [64, 201] x [201, 128] shapes, so the bits equal the single-thread
  path (unit test: 25 / 61 / 130 s x threads 0 / 2 / 3 / 8).
- Binding timing (cached extractor): 30 s 1.82 -> 1.15 ms, 5 min 18.0 -> 7.4 ms, 20 min 75.5 -> 31.0 ms; the S7
  8-thread references: torchaudio 5 min 16.7 ms, 20 min 63.7 ms -> now behind us. 2 s unchanged (one block).
- Resampler GEMM path: iPhone [audio] 3264 assertions pass (fixed 16-period blocks give stream == batch there too).
- 2026-12-09 11:30 StreamingLogMel features(): kept normalized buffer; only rows from the last stable count are renormalized
  unless the global max (Whisper clamp max - 8) rose, then all. Exact vs batch (unit test incl. a loud event = clamp move;
  --check stream vs hf-numpy <= 3.1e-5). 100 ms pushes, read every 2 s, 1 thread: 5 min 178 -> 35.3 ms, 20 min 3.64 s ->
  138 ms (O(n^2) -> O(n) per take). Sources: kaldi-native-fbank OnlineFeature (frames kept, only new ones served);
  TensorRT-Edge-LLM melSpectrogram docs (whisper max-clamp drift at boundaries without care).
- 2026-12-09 11:54 component record (1 + 8 threads, perf/asr-components.json): #1 on all 20 mel / resampler rows. 44.1k
  resampler (GEMM path) 2 s 0.118 vs torchaudio.Resample 0.253 ms (was 4.68 at the S7 record); threaded mel 8 threads
  20 min 36.8 vs torchaudio 63.8 (was 79.7). Tip: re-record both thread counts in one background script right after
  the change lands (~23 min total here; the slow references (libsamplerate sinc_best, torchaudio.functional at 48 kHz)
  dominate the wall time, ours is < 1 %).
