# Phase 3 (speech-to-text in lokinfer): plan and feature list

Started 2026-11-14 ~22:00 (user: "go ahead with phase 3"; "do lots of research first", "build a plan", "divide the big
plan into a list of features / steps", "each feature implemented one by one following the Implementation
Instructions", "be autonomous", "don't ask me anything", "you have full iPhone access"; the user is asleep).

Design (decided with the user 2026-11-06): [speech-to-text-design.md](speech-to-text-design.md). Research:
[research-speech-to-text.md](research-speech-to-text.md) (2026-11-06) and the 2026-11-14 round (section "Research
2026-11-14" below, five parallel passes: audio front end, text layer, decode loop, API / CLI / model cache, E2E
benchmarking).

## How each feature is done (docs/implementation-instructions.txt, autonomous mode)

lokinfer's instructions have 7 steps (no user-testing step; the user renumbered the last one, 2026-11-15): 1. read
the docs / code; 2. a per-feature plan in this file + the todo list (docs/todo.md and the dashboard's perf/todo.json in
sync); 3. verify the plan against the source; 4. implement + tests; 5. re-read all new code against the plan, fix (here:
an independent code review, 15 fixes); 6. run the new + impacted tests (Mac and iPhone); 7. final doc sweep, tick the
last todo, mark the feature complete. (Until 2026-11-15 this file wrongly listed english-practice's 10 steps with
"user testing" and "git review": that is why the features below said "awaiting user testing".)

## Features, in order

| # | feature | depends on | done when (my testing) |
|---|---|---|---|
| F1 | **Audio front end** (C++ `lokinfer_speech`): WAV reader, mean downmix, Kaiser-sinc resampler (kaiser_best), Qwen / Whisper log-mel, quiet-point splitter; Python bindings | - | resampler vs torchaudio ~1e-6; mel vs the HF extractor <= 1e-5; WAV edge-case files; splitter = reference.split_long |
| F2 | **Text layer**: tokenizer data converted from tokenizer.json, byte-level BPE decode (+ encode), streaming UTF-8-safe detokenizer | - | decode = HF on the golden token streams; encode = HF on fixed + fuzz cases; streamed = full decode |
| F3 | **SpeechToText API** (`models/qwen3_asr` C++ package): load (encoder + generate graphs, options, tokenizer), transcribe(pcm, frames, rate, channels, options): features, prompt ids, chunked prefill, greedy loop, transcription_only parsing, capacity split; features-in path; Python mirror | F1, F2 | golden clips: ids = reference tokens (near-tie rule), text = reference text, Mac GPU + CPU |
| F4 | **Fast decode loop**: argmax on the device, token id fed back on the device, pipelined steps (enqueue N+1 before reading N) | F3 | same tokens; decode ms / token below the host-loop version; e2e rows measured |
| F5 | **CLI** `speech-to-text`: --input FILE|-, --raw-f32 --rate --channels, --model, --device, --max-pass-seconds, --max-new-tokens, --format txt|json, --timings | F3 | text = reference on the golden clips (WAV), 48 kHz stereo input works |
| F6 | **One executable + warm load**: encoder + generate as one multi-entry model (shared arena), throwaway warm-up call per graph at load on macOS | F3 | memory saved measured; first real call ~ warm call |
| F7 | **Model cache**: `--model qwen3-asr-1.7b` downloads the pinned HF snapshot (C++), reads safetensors, folds weights (C++ port of fold_weights / fold_opt / fold_nk), writes the weight files for the shipped graph skeletons + tokenizer data into ~/.cache/lokinfer/models/<name> | F3, F5 | a cold cache produces byte-identical weight files to the Python fold; the CLI runs from it |
| F8 | **E2E correctness suite**: every golden clip through the public API (16 kHz and 48 kHz stereo), long audio one pass vs split, near-tie rule | F3-F7 | all green, documented |
| F9 | **E2E benchmark** vs qwen-asr / transformers (MPS, CPU), mlx-audio (Py, Swift), llama.cpp mtmd, warm, 2 s ... 30 min + 48 kHz stereo; dashboard rows | F3-F8 | rows recorded; lokinfer ahead (else: next optimization items) |

Later (not phase 3 scope, design doc): speed modes (split + batch, speculative), iPhone binding, english-practice
switch, timestamps, VAD, other languages, cold start.

## Status

| # | status |
|---|---|
| F1 | **complete (implemented 2026-11-14 22:39; step 7 doc sweep 2026-11-15)**: lokinfer_speech (src/speech: wav, resample, mel, split), Python `_lokinfer.speech`, tests/python/test_speech_frontend.py (60 passed), tests/unit/test_speech.cpp (Mac + iPhone C++ suite 80 cases passed). Resampler within 1e-7 of float64 torchaudio (closer than torchaudio's own f32 path); mel within 3e-5 of an f64 port (HF's own f32 extractor: 2.1e-5); 44.1 kHz resampling 0.12 ms / audio-s (parallel), mel 30 min 92 ms |
| F2 | **complete (implemented 2026-11-14 22:45; step 7 doc sweep 2026-11-15)**: src/speech/tokenizer.cpp (decode, streaming, Rust-lossy UTF-8), tokenizer_encode.cpp (hand-coded Qwen2 split + 'ſ, Unicode 16 tables from tools/gen_unicode_tables.py, BPE by rank; NFC skipped below U+0300, CoreFoundation above: limitation L3), asr_text.cpp (transcription_only + repetition fix on code points); lokinfer.speech.convert_tokenizer (tokenizer.json -> .lktok, 3.5 MB); tests/python/test_speech_tokenizer.py 19 passed (all 151,936 ids x 2, 5000 random runs, golden transcriptions, 415 repetition cases, 31 hard + 4000 fuzz encodes, context prompt = processor ids); C++ 2 cases. iPhone C++ run: with F3's deploy |
| F3 | **complete (implemented 2026-11-14 22:54; step 7 doc sweep 2026-11-15)**: include/lokinfer/speech/speech_to_text.h + src/speech/speech_to_text.cpp (load from a model folder, transcribe PCM / features, quiet split beyond capacity joined with a space, context prompt, on_text / on_progress / cancel, timings), src/speech/json.cpp, models/qwen3_asr/export.py (model folder: 4 skeletons + 640 shared blobs, 6.4 GB: the CPU and GPU LM layouts differ), lkm_split gained a metadata argument, Python mirror `_lokinfer.speech.SpeechToText`. tests/python/test_speech_stt.py 30 passed (every golden clip s2..s1200 + 7 edge clips on the Mac GPU, s2..s30 + edge on the CPU, features path, 48 kHz stereo, streaming, limits, context, forced split). Warm Mac GPU e2e: s30 1009 ms (= the model-only row 1006 ms: front end 3.7 ms), load 1.1 s |
| F4 | **host part done 2026-11-14; pipelining built 2026-11-15 as perf-plan P5, opt-in (LOKINFER_STT_PIPELINE=1)**: after F9 showed thin margins vs mlx-audio at 30 s - 5 min, the host side of the decode loop was cut (vDSP_maxvi argmax = torch's first index on ties; logits written into a reused caller buffer, no 594 KB output per step): s10 10.189 -> 10.102 ms / step, s30 10.294 -> 10.309 (noise): the host work was never the cost. The remaining per-token gap is the GPU idle between steps (the full wait, the CPU wake-up, encoding the next step's first segment): only pipelining removes it, and the runtime allows one command buffer in flight (gpu_internal.h commitAsync: the next segment's first dispatch waits for it), so it needs a runtime redesign (several segments in flight: params ring, residency, hazard tracking; plus a GPU argmax op + a decode graph whose token stays on the GPU). Too risky for every model without the user; design notes kept below. Earlier text: **deferred after F9 (mine, 2026-11-14 night)**: pipelining needs an asynchronous run mode in the runtime (every run() ends with the GPU->CPU sync; the per-step inputs (token id, position) live in arena memory the host rewrites, so an in-flight step would race), per-step input buffers and a GPU argmax op: a substantial runtime change for an estimated 3.5-6 % of decode on the Mac (research). Measure the E2E standing first (F9); build F4 if the margin needs it |
| F5 | **complete (implemented 2026-11-14 22:56; step 7 doc sweep 2026-11-15)**: tools/speech_to_text.cpp (target `speech-to-text`): WAV or raw f32 (stdin) in, txt / json out, --model / --device / --context / --max-new-tokens / --max-pass-seconds / --timings (stage breakdown + RTF) / --progress / --output / --quiet; tests/python/test_speech_cli.py 4 passed (WAV -> reference text, json, 48 kHz stereo raw stdin, errors). s30 warm 1022 ms (RTF 0.035) |
| F6 | **complete (warm-up implemented 2026-11-14 22:57; step 7 doc sweep 2026-11-15)**: LoadOptions::warmup (macOS default on, iOS off per I4.40): a 0.5 s silence pass at load; first call 262.7 ms = warm 263.5 (was 301.5), load +14-37 ms. **Multi-entry executable deferred (mine)**: <= ~56 MB of ~3.6 GB (I4.32) and it needs model.py's build_* restructured into one compile_multi (the phase-2 benches build them separately) |
| F7 | **complete (implemented 2026-11-14 23:06; step 7 doc sweep 2026-11-15)**: include/lokinfer/speech/model_store.h, src/speech/model_store.cpp (safetensors reader, fold rules by weight name, every constant checked against its pinned sha256, atomic writes, .complete marker, a lock per model, HF cache reuse), src/speech/download.mm (NSURLSession, Range resume / restart, streaming sha256, retries), src/speech/tokenizer_convert.cpp (tokenizer.json -> .lktok, byte-identical to the Python converter), json::dump, the package models/qwen3_asr/package (360 KB: package.json + 4 skeletons + enc.pos literal) embedded by cmake/embed_files.cmake; CLI --cache-dir / --offline / --download-only. A C++ convert from the HF cache = the Python export byte for byte (all 640 blobs, skeletons, tokenizer) in 14 s; real HF download of tokenizer.json OK (0.7 s, redirect to the CDN, hash checked). tests/python/test_speech_model_store.py 6 passed. The full 4 GB download path was not run end to end (the HF cache was reused) |
| F8 | **complete (implemented 2026-11-14 23:18; step 7 doc sweep 2026-11-15)**: the E2E correctness suite is tests/python/test_speech_stt.py + test_speech_cli.py (every golden clip through the public API on GPU and CPU, 48 kHz stereo, WAV CLI). Long audio (bench/speech/long_audio_wer.py, WER vs the LibriSpeech transcripts, Whisper normalizer, Mac GPU): s1200 one pass 2.63 % (84.5 s), 2 x 600 s 2.94 % (76.8 s), 4 x 300 s 2.94 % (64.4 s), 7 x 180 s 2.66 % (59.1 s); s1800 auto (2 passes) 1.81 % (115.7 s), 600 s 1.81 % (98.9), 300 s 1.81 % (88.6), 180 s 1.61 % (85.2). One pass up to 20 min is not less accurate than splitting (QwenLM issue 37's degradation is not reproduced; differences +-0.3 pt = ~10 words): the default stays the reference behavior. Splitting into 180 s passes is ~25-30 % faster at equal accuracy (shorter attention contexts): a candidate "speed mode", benchmarked separately (design) |
| F9 | **complete (first round 2026-11-14 23:41; step 7 doc sweep 2026-11-15)**: bench/speech/bench_e2e.py (+ runners/mlx_audio_e2e.py), warm E2E, PCM in memory -> text, Mac GPU, dashboard model "Qwen3-ASR-1.7B speech-to-text" (24 rows). lokinfer ahead of both baselines in every case: vs transformers MPS (the reference path) 1.30-1.88x, vs mlx-audio 1.05-1.52x (ms, lokinfer / mlx-audio / transformers MPS: 2 s 119 / 181 / 223; 5 s 258 / 339 / 416; 10 s 299 / 396 / 475; 30 s 1131 (min 1013) / 1199 / 1473; 60 s 2277 / 2432 / 3016; 111 s 5641 / 5935 / 7632; 300 s 14.4 / 15.3 / 20.6 s; 20 min 84.6 / 94.4 / 146.6 s). CPU (23:46): lokinfer CPU 413 / 831 / 967 ms vs transformers CPU 2206 / 3318 / 5606 ms at 2 / 5 / 10 s (4.0-5.8x; texts equal; Mac CPU rows on the dashboard). Texts equal across the three up to 111 s; 300 s / 20 min differ at the documented greedy near-ties (lokinfer passes the golden tests there). Thin margin vs mlx-audio at 30 s - 5 min (5-7 %, decode-bound) -> F4 back on. Not yet run E2E (their harnesses take precomputed features; their model-only e2e rows are already behind lokinfer on every Mac case, phase 2): mlx-audio-swift, llama.cpp mtmd; also qwen-asr 0.0.6 (its own venv; not the reference on the Mac), transcribe.cpp. The mlx f16 model folder needed preprocessor_config.json + tokenizer files for mlx-audio's own front end (added from the pinned snapshot) |
| iPhone | the speech library builds for iOS and its C++ tests pass on the phone (82 cases incl. F1 / F2); the iPhone binding of SpeechToText is later (design) |
| STT E2E test | **built + run 2026-11-15 (user's spec), PASS, approved by the user 2026-11-15**: docs/qwen-asr-e2e-test.md, tests/e2e/qwen_asr/: 50 Kokoro-TTS texts + the user's 5 recordings; lokinfer Mac GPU and iPhone GPU (model graphs via LokiHost) identical to english-practice's Python path on 55 / 55 (the bf16 Python baseline: 53 / 55); WER vs the original texts 0.57 % for all |
| Perf plan | **2026-11-15 audit**: docs/impl-notes/phase3-perf-ideas.md (P1-P11 ranked, no speculation per the user); user: do it after the tests and the user's check |

## F1 plan: audio front end

Goal: canonical model input from any PCM, and Qwen3-ASR's exact features, in C++ (no Python in the product path).

Files (mine):
- `include/lokinfer/speech/audio.h`, `src/speech/audio.cpp`: `std::vector<float> downmix(const float* pcm, size_t frames,
  int channels)` (arithmetic mean, user decision via design); `class Resampler` (from_rate -> 16000: torchaudio
  `sinc_interp_kaiser` closed form with the kaiser_best constants: width 64, rolloff 0.9475937167399596, beta
  14.769656459379492; polyphase table `[phases][taps]` built once per (from, to) pair and cached; 16 kHz passes
  through untouched); `toCanonical(pcm, frames, rate, channels)` = downmix + resample.
- `include/lokinfer/speech/wav.h`, `src/speech/wav.cpp`: `Expected<Wav> readWav(path | bytes)`: RIFF/WAVE chunk walk
  (skip unknown chunks incl. FLLR / JUNK / LIST, odd-size pad byte), `fmt ` PCM / IEEE float / EXTENSIBLE (sub-format
  GUID), PCM 8 (unsigned) / 16 / 24 / 32 and float 32 / 64 -> float32 interleaved; `data` size 0 or 0xFFFFFFFF = to
  end of file; oversized size clamped; anything else (A-law, mu-law, ADPCM, RIFX, RF64 if not handled) = a clear error
  "convert first (afconvert / ffmpeg)".
- `include/lokinfer/speech/mel.h`, `src/speech/mel.cpp`: `struct MelSpec { int n_mels = 128, n_fft = 400, hop = 160,
  min_samples = 8000, pad_frames_to = 100; ... }` (parameterized, filled from the model's preprocessor_config.json
  later); `std::vector<float> logMel(const float* x, size_t n, const MelSpec&, int* frames)`: zero-pad to min_samples,
  reflect-pad n_fft/2, periodic Hann, |rfft|^2 (n_fft 400 = 25 * 16: vDSP DFT if it supports the length, else an
  exact own real DFT of length 400 via the mixed-radix path chosen from the research), Slaney mel filters (built once),
  log10(max(., 1e-10)), max(L, max(L) - 8) over the whole pass, (L + 4) / 4, last frame dropped, time axis padded to
  a multiple of 100 with 0.0; output laid out `[n_chunks, 128, 100]` (the encoder's input) + `nAudioTokens(F)`.
- `include/lokinfer/speech/split.h`, `src/speech/split.cpp`: `splitQuiet(x, n, maxSamples, searchSamples, window)`
  = reference.split_long (cut points only, as sample offsets).
- CMake: `add_library(lokinfer_speech STATIC ...)` linking Accelerate (vDSP); unit tests in `tests/unit/test_speech.cpp`
  (C++: WAV parser on in-memory files, splitter invariants); Python bindings (`lokinfer.speech.*` in
  python/ext/module.cpp) for the numerical tests in `tests/python/test_speech_frontend.py` against torchaudio /
  the HF extractor / reference.split_long.
- english-practice note: a new CMake library needs its build-xcode.sh merge-list entry when the app links it
  (memory: build-xcode merge list) - not in phase 3 (app switch is later).

Tests (numbers from the design): resampler vs `torchaudio.functional.resample(x, sr, 16000,
resampling_method="sinc_interp_kaiser", lowpass_filter_width=64, rolloff=0.9475937167399596, beta=14.769656459379492)`
max abs <= 1e-5 (f32 accumulation; design said ~1e-6); mel vs `processor.feature_extractor` <= 1e-5 on 16 kHz input
(2 s, 0.3 s (< 0.5 s), 30 s, a golden clip), N_a = reference.n_audio_tokens; WAV: files made by afconvert (FLLR),
`say`, Python `wave` (16-bit), soundfile-style 24-bit / float / EXTENSIBLE written by a test helper, odd chunk sizes,
truncated data; splitter = reference.split_long on synthetic audio with quiet gaps.

Decisions (mine): f32 accumulation in the resampler and the DFT (the reference is f32 torch / f64 numpy; tolerance
above); tables cached per process; single-threaded first, measured (the research gives the speed bar), threads only if
the mel takes > ~1 % of a warm call.

## Research 2026-11-14 (findings that change the design; full notes in the session's research files, summarized here)

API / CLI / model cache pass:
- **The reference applies a repetition fix** (contradicts design "no repetition fix"): transformers 5.20.2
  `decode(return_format="transcription_only")` strips, runs `_detect_and_fix_repetitions(text, 20)` (= qwen-asr's: a
  character repeated > 20 times, or a pattern of <= 20 characters repeated >= 20 times, collapsed; on code points), strips
  again. lokinfer ports it, on by default (F2 / F3). mlx-audio doesn't apply it (its text differs when greedy loops).
- **The app passes a context prompt** (`prompt=` hotwords as the system message): TranscribeOptions gets `context`, so
  the BPE **encoder** is needed at runtime (F2 scope: encode + decode), not only hardcoded prompt ids.
- mlx-audio's CLI splits at 30 s by default (`--chunk-duration 30`): benchmark it via the Python API or
  `--chunk-duration 1200` (F9).
- Model cache (F7): ship the graph skeletons (lkmSplit / readModelSplit) and the `enc.pos` sinusoid table (not in the
  checkpoint); bf16 -> f16 round-to-nearest-even (overflow -> inf); the checkpoint is one 4.08 GB BF16 safetensors file
  (707 tensors, 88 KB header); NSURLSession in one .mm (no libcurl on iOS); a compiled-in pinned manifest (paths, sizes,
  sha256); reuse an existing HF cache snapshot; `.part` + Range resume + streaming sha256 (X-Linked-Etag), the signed
  CDN URL expires after 3600 s (re-resolve), never forward Authorization to the CDN; own safetensors reader (~150 lines);
  JSON: yyjson (MIT) or a small own parser. `bcd2b5b7` is still the latest revision, the model is not gated.
- API shape: `load` / `transcribe` return Expected<...>; options add language (English only), context, fix_repetitions
  (default on), keep_token_ids; callbacks on_progress (stage, pass, seconds, tokens; false cancels) + on_text (deltas);
  result: passes with stop reasons, timings, truncated / cancelled flags; download in a separate ModelStore::ensure()
  (load never touches the network).
- CLI additions: positional / multiple inputs, --language, --context, --output, --progress, --quiet, an RTF line in
  --timings, --cache-dir, --offline, --download-only, --raw-text.

Decode-loop pass (F4):
- Ranked: (1) pipelined decode with direct encoding, 1-2 steps ahead, token id kept on the GPU (Mac: removes the measured
  0.4-0.7 ms GPU idle per token = 3.5-6 %; iPhone 2.4-3.4 ms start gap = 7-10 %); a GenState buffer (tokens[i] slots +
  a stop flag) read by the host while step N+1 runs; (2) argmax on the GPU fused into the LM-head kernel's end
  (threadgroup partials + a small reduce, the 151,936-wide logits row never written): < 1 % alone, required by (1);
  (3) a GPU stop flag: after EOS the queued extra steps return early (~0.5-1 ms instead of a full step); (4) no host sync
  between encoder, prefill chunks and the first decode step; (5) first call: a tiny warm-up at load, one cheap GPU command
  at transcribe() entry; residency heartbeat 0.5-1 s (lokinfer's 5 ms is far more than needed), A/B the queue-attached
  residency set (kapitsa, macOS 27).
- **Dropped from the design**: "K steps per commit with the ICB replay" (lokinfer measured replay slower; llama.cpp gave
  up on ICB too: pre-encoding showed no gain, PR 14570).
- **Ties: argmax must return the smallest index** (torch.argmax on f32-cast logits; ggml's Metal argmax returns the
  largest; MLX matches torch).
- mlx-audio-swift's loop is not pipelined (reads each token) and stops greedy when the last 24 tokens have <= 3 distinct
  ids: its text can differ from the reference (check text equality, F9). Mel / encoder overlap is worth ~0.2 % only.

Benchmark / correctness pass (F8 / F9):
- Warm E2E timed span = the Open ASR Leaderboard's: float32 PCM in memory -> features -> generate -> detokenize -> text
  (no file decoding, model load, normalization); median of warm calls + min / p10 / p90; first call separately;
  engines interleaved with the 8 s cool-down.
- **The true reference is transformers-native `Qwen3-ASR-1.7B-hf`** (MPS f16 and CPU). **qwen-asr 0.0.6 is a separate
  row, not the reference**: on the Mac its transformers path skips the encoder's 8 s attention windows (QwenLM issue
  213, fix PR 103 open) -> clips > 8 s are encoded differently (changed transcripts); own venv (pins transformers
  4.57.6); judged by word diff, not token-exact.
- Baselines (F9): transformers MPS + CPU (reference), qwen-asr 0.0.6, mlx-audio Python 0.6.5 (`model.generate(arr,
  language="English", max_tokens=N)`, its own front end), mlx-audio-swift (E2E mode in our harness: generate(audio:...);
  the caller resamples), llama.cpp mtmd b12387 (own f16 GGUF; harness, not the CLI that reloads; text equality checked:
  extra-audio-tokens difference still on master), optional transcribe.cpp (ggml C++/Metal, F16 GGUF; publishes 243 ms
  for 11 s, 959 ms for 35 s on an M4 Max at Q8_0).
- Correctness contract (F8): tokens exact up to the first difference; there, pass only a top-2 swap with a small margin
  (the existing near-tie rule, f64 margin < 0.05); then teacher-force on our tokens and keep comparing; long clips: a
  word-diff budget with no WER change (Whisper EnglishTextNormalizer + jiwer).
- **Split passes are joined with a space** (mine; design said "no separator, as qwen-asr": that is qwen-asr issue 217,
  "to thestore"; mlx-audio joins with a space).
- **Long one-pass accuracy is unproven**: QwenLM issue 37 reports 30 min in one pass worse than 180 s chunks; the Mac
  check measures WER vs human transcripts (TED-LIUM long-form / Earnings-22-like), not only equality with the reference.

## F2 plan: text layer

Goal: token ids <-> text in C++ exactly like the reference (HF `tokenizers` + transformers' Qwen3-ASR decode), plus a
streaming decoder for on_text callbacks.

Scope (user, design + research 2026-11-14): decode (generated ids -> text, `transcription_only`, repetition fix: the
reference path) and encode (the `context` option's system prompt: rare, but needed for the app's hotwords path).

Files (mine):
- `include/lokinfer/speech/tokenizer.h`, `src/speech/tokenizer.cpp`: `class Tokenizer` loading a compact binary
  (`tokenizer.lktok`): raw-byte vocab (the ByteLevel unicode alphabet undone), merges as (left, right) -> (rank, merged
  id), added tokens (id, content, special), flags (NFC, pre-tokenizer kind = qwen2). API: `decode(ids, skipSpecial)`
  (UTF-8 with Rust `from_utf8_lossy` replacement, = HF's ByteLevel decoder), `encode(text)` (added-token split, NFC,
  Qwen2 pre-tokenizer, byte-level BPE by merge rank), `class StreamDecoder` (accumulate bytes, emit up to the last
  complete UTF-8 character; flush at the end).
- `src/speech/unicode.cpp` + a generated table file: \p{L}, \p{N} and White_Space ranges for the hand-coded Qwen2 split
  (no regex engine: llama.cpp's experience, std::regex overflowed the stack) — generated once by a script from Python's
  unicodedata and committed.
- NFC: CoreFoundation `CFStringNormalize(kCFStringNormalizationFormC)` (macOS + iOS) unless the research shows a
  divergence from Rust's unicode-normalization on realistic text.
- `include/lokinfer/speech/asr_text.h`, `src/speech/asr_text.cpp`: `transcriptionOnly(text)` = transformers'
  `_parse_single_output` (strip, "assistant\n" split, repetition fix, `<asr_text>` split, "language None" heuristic,
  strip) and `fixRepetitions(text, 20)` ported on code points; Python's `str.strip()` whitespace set.
- Converter: `python/lokinfer/speech/tokenizer_data.py` (tokenizer.json -> .lktok) for now; F7 adds the C++ converter
  (it needs the JSON parser).
- Bindings `_lokinfer.speech.Tokenizer`, `transcription_only`, `fix_repetitions`.

Tests: decode of every golden clip's tokens = `reference.decode` (skip special) and transcription_only = the reference
text; decode of all 151,705 single ids and random id runs = HF tokenizer decode (incl. U+FFFD for partial UTF-8);
encode = HF encode on fixed hard cases (contractions, digits, whitespace runs, newlines, emoji, CJK, combining marks,
accented, mixed scripts) + a fuzz of random Unicode strings; fixRepetitions = transformers' on synthetic repeats;
streamed text = full decode for every prefix split.

## F3 plan: SpeechToText API (C++ + Python mirror)

Model folder (mine; the format F7's C++ converter will also produce): `<dir>/manifest.json` (format
"lokinfer-speech/1": model name, HF id + revision, graphs, tokenizer, recipe constants), `tokenizer.lktok`,
`<graph>.<device>.skel` (the .lkm skeleton incl. the device's tuned runtime options, graph-scoped keys resolved per
graph), `blobs/<sha256>` (one file per constant, content-addressed: the CPU and GPU graphs share their weights, as the
remote executor's split transport does). Graphs: `encoder`, `generate` for `gpu` and `cpu` (the "opt" variants, the
default LM weights). Export: `models/qwen3_asr/export.py` (Python, from the folded weights; F7 replaces it with C++).

C++ (`include/lokinfer/speech/speech_to_text.h`, `src/speech/speech_to_text.cpp`, `src/speech/json.cpp`):
- `SpeechToText::load(dir, LoadOptions{device})`: manifest (own small JSON parser), tokenizer, readModelSplit +
  Executable::create for the encoder and generate graphs of the device (the file's tuned settings apply), mel tables.
- `transcribe(pcm, frames, rate, channels, TranscribeOptions)` -> Expected<Transcription>: toModelInput, passes
  (split with splitQuiet only when 18 + N_a + max_new for the whole input exceeds the device's KV capacity
  (manifest: mac 25,600, iphone 6,656 positions); pieces joined with a space), per pass: log-mel -> encoder ->
  prompt ids (PREFIX [+ context: encode("<|im_start|>system\n" + ctx + "<|im_end|>\n<|im_start|>user\n<|audio_start|>")]
  + AUDIO_PAD x N_a + SUFFIX), chunked prefill (<= 2048 ids, audio rows sliced per chunk), greedy decode (host argmax,
  smallest index on ties; F4 moves it to the GPU), stops: eos {151643, 151645}, max_new = 128 + 8 s (or the option),
  cancel; text = transcriptionOnly(decode(ids)); on_text gets StreamDecoder deltas; timings per stage.
- `transcribeFeatures(...)` (features-in path for the golden tests).
- KV cache: one GPU (or host) storage per SpeechToText, grown on demand, reused across calls; calls are serialized
  (a mutex: one model, one call at a time).
- Python mirror `lokinfer.speech.SpeechToText` (bindings).

Tests: golden clips (16 kHz, all lengths the Mac holds): ids = reference tokens with the near-tie rule (as
tests/models/test_qwen3_asr.py), text = reference transcription; context prompt ids = the processor's; 48 kHz stereo
input runs; CPU and GPU; the iPhone through the remote path later (F8).

## F7 plan: model cache (C++ download + convert)

Finding (2026-11-14): every constant of the 4 graphs (encoder / generate x gpu / cpu) is one named folded weight
(content-hash match against model.load_weights_opt(); 40 name patterns: the fold_checkpoint / fold_opt / fold_nk
arrays), all bf16 -> f16 (round to nearest even) + transposes / permutes / concatenations, except `enc.pos` (13 x 1024
f16 sinusoids computed in torch f32: shipped as a 26 KB literal, not recomputed: float32 sin / cos / exp differ by an
ulp across libraries).

Shipped package (mine): `models/qwen3_asr/package/` in the repo, written by export.py: `package.json` (pinned HF files
with size + sha256, per graph: skeleton file + for each constant its weight name, byte size and sha256, the recipe),
the 4 skeletons (~48 KB each), `enc_pos.f16`. Embedded into lokinfer_speech at build time (CMake generates a source
with the bytes), so the CLI is self-contained.

C++ (`include/lokinfer/speech/model_store.h`, `src/speech/model_store.cpp`, `src/speech/safetensors.cpp`,
`src/speech/download.mm`):
- `ModelStore::ensure(name, StoreOptions{cacheDir, offline, onProgress})` -> folder path: a complete folder
  (`.complete` marker) is reused; else the pinned source files are taken from the HF cache snapshot when present
  (`~/.cache/huggingface/hub/models--Qwen--Qwen3-ASR-1.7B-hf/snapshots/<rev>/`), else downloaded (NSURLSession,
  `<cache>/downloads/<sha256>.part`, Range resume, streaming sha256 checked against the pinned value; re-resolve
  when the signed CDN URL expires); then converted: tokenizer.json -> tokenizer.lktok (C++ port of
  tokenizer_data.py), safetensors (own reader: 8-byte header length, JSON header, mmap) -> each constant folded by
  its name's rule and checked against the package's sha256, written to blobs/ (atomic rename), skeletons + manifest
  written, `.complete` last. A lock file serializes concurrent converts.
- `load` never touches the network (unchanged); the CLI calls ensure() for a name (not for a folder path), with
  `--cache-dir`, `--offline`, `--download-only`.
Tests: a fresh folder converted in C++ from the HF cache == the Python export byte for byte (every blob sha256 from the
package; skeletons identical; tokenizer.lktok identical); the CLI transcribes from it; the download path tested with a
local HTTP server serving a small file (resume, bad hash) - the real 4 GB download is not repeated in tests.

## Step 6: code review (2026-11-15 02:06, an independent reviewer over all phase 3 code)

Fixed (each with a regression test where it applies):
1. **--context with audio > ~156 s failed** (high): the prefill chunker took the audio rows' start from the manifest's
   fixed audio_start, but a context makes the prompt longer: speech_to_text.cpp now uses this prompt's own pad start
   (test_context_with_long_audio: s300 + a context, GPU).
2. **A crafted WAV rate (2^31 - 1 Hz) aborted the process** (high): the resampler's kernel size overflowed int; sizes
   are now computed in double and rejected before allocating (test_crafted_rates_and_channels_fail_cleanly).
3. Capacity: the context's tokens and the split's 5 s search margin are counted; a max_pass_seconds above the
   device's capacity is a clear error (was an obscure kv_write error); a prompt over capacity too.
4. A complete model folder is tied to the package it was built from (`.complete` holds the package's sha256; a lokinfer
   with a new package rebuilds it); export.py writes the same marker.
5. tokenizer.json is sha256-checked before conversion (it is not covered by the folds' hashes).
6. Model-folder writes are flushed (F_FULLFSYNC) before the rename (a complete folder is trusted by size).
7. export.py: only a gpu + cpu export rewrites the shipped package and prunes blobs; `.complete` removed first.
8. JSON numbers locale-independent (strtod_l / snprintf_l, NaN / Inf -> null); 9. transcribeFeatures validates frames /
   chunks; 10. bindings validate channels and the mel parameters; 11. tellg failures (FIFOs) are errors; 12. the
   safetensors size is checked before reading its header length; 13. the per-rate resampler cache is bounded (8);
   14. callbacks run under the instance lock (documented); 15. the CLI treats an existing directory as a folder.
Tests after the fixes: speech Python 118 passed (slow tier incl.), C++ suite green.


## How to try it yourself (written 2026-11-15 03:44; optional, not an instructions step)

```sh
cmake --build build-release --target speech-to-text   # from the repository root
build-release/speech-to-text --timings some.wav           # any WAV; --format json, --context "...", --progress
build-release/speech-to-text --raw-f32 --rate 48000 --channels 2 - < audio.f32
```
- The model folder already exists (~/.cache/lokinfer/models/qwen3-asr-1.7b). To try the C++ model cache from scratch:
  `build-release/speech-to-text --cache-dir /tmp/lk --download-only` (converts from the HF cache in ~15 s;
  with `HF_HUB_CACHE=/nonexistent` it downloads ~4 GB instead).
- Python: `from lokinfer import _lokinfer as C; stt = C.speech.SpeechToText.load(path, "gpu"); stt.transcribe(pcm, rate, channels).text`.
- Tests: `.venv/bin/python -m pytest tests/python/test_speech_*.py [--run-slow]`; E2E bench: bench/speech/bench_e2e.py.
- Open decisions for the user: F4 pipelining (needs the runtime to allow several command buffers in flight); the
  multi-entry executable; the remaining E2E baselines (mlx-audio-swift, llama.cpp mtmd, qwen-asr, transcribe.cpp); a
  "fast" split mode (180 s passes: ~25-30 % faster at equal WER, a separate speed category per the design).
