# Speech to text (Qwen3-ASR-1.7B)

Audio in, text out, in C++ (library + CLI) with the reference behavior of today's Python path (transformers
Qwen3-ASR: English, greedy, `max_new_tokens = 128 + 8 s`, `transcription_only` with the repetition clean-up).
Design: [impl-notes/speech-to-text-design.md](impl-notes/speech-to-text-design.md); implementation plan, decisions and
status per feature: [impl-notes/phase3-plan.md](impl-notes/phase3-plan.md).

## Command line

`lokinfer-transcribe` (S4, 2026-12-08; conventions from whisper-cli, OpenAI transcriptions, mlx-qwen3-asr and
llama-bench: [impl-notes/research-asr-e2e/s4-transcribe-cli.md](impl-notes/research-asr-e2e/s4-transcribe-cli.md)):

```sh
cmake --build build --target lokinfer-transcribe
build/lokinfer-transcribe recording.m4a                          # text on stdout
build/lokinfer-transcribe --language auto --format verbose_json talk.mp3
build/lokinfer-transcribe --context "Kubernetes, kubectl, etcd" --stats-json stats.json talk.wav
cat clip.wav | build/lokinfer-transcribe -
build/lokinfer-transcribe --raw-f32 --rate 48000 --channels 2 - < audio.f32
```

- Input: any file the platform decodes (WAV through lokinfer's own reader; m4a / AAC, mp3, flac, aiff, caf through
  ExtAudioFile), any rate and channel count; `-` = stdin (WAV in memory, other formats through a temporary file); raw
  interleaved float32 with `--raw-f32 --rate --channels`.
- `--language auto|NAME`: forced language as Qwen3-ASR names it (default English, the reference's) or `auto` (the model
  detects it; the detected name is in `verbose_json` / `--stats-json`). `--context TEXT` / `--context-file FILE`
  (`--prompt` = `--context`): the system message, names / domain words (qwen-asr's `context`).
- `--format txt|json|verbose_json`: one line per input; `{"text"}`; OpenAI's verbose shape `{task, language, duration,
  text, segments[{id, start, end, text}]}` (one segment per pass). `--output FILE` instead of stdout.
- `--stats-json FILE|-` (`-` = stderr): per input `audio_seconds`, `load_ms`, `ttft_ms` (call to first generated token:
  front end + encoder + prefill + first step), `tpot_ms` (decode ms per step), `total_ms`, `rtfx`, `stages_ms`,
  prompt / generated tokens, language. `--timings`: the same on stderr for humans. `--progress`, `--quiet`.
- `--model NAME|DIR` (default `qwen3-asr-1.7b`, built on first use; `--offline`, `--cache-dir`), `--device
  auto|gpu|cpu`, `--max-new-tokens`, `--max-pass-seconds`, `--no-fix-repetitions`.
- Configuration (S6): every option is a knob of the E2E registry (docs/text-pipeline.md "Knobs"): defaults from the
  model folder's `e2e_options.json` per device (`ctx.size` mac-gpu 25600 / iphone-gpu 6656, `decode.pipeline_depth` 0,
  `media.cache` off, `asr.language` English, `asr.max_new_*` 128 + 8 s), then `--config FILE`, `LOKINFER_E2E_<KNOB>`,
  flags (`-c`, `--pipeline-depth`, `--media-cache`, `--max-new-base`, `--max-new-per-second`, `--opt KNOB=VALUE`); an
  override of a file / env value prints a warning. `--print-config` shows each value and its source + the config hash
  (also in `--stats-json`). `--mode bench`: the model's bench constraints (greedy, to EOS, no encoder cache) and no lossy
  knob (`--max-pass-seconds`): exit 2 otherwise.
- Exit codes: 0 ok, 1 runtime error (any input failed; each on stderr), 2 invalid arguments, 130 interrupted (^C stops
  the current pass; a second ^C leaves at once).

`speech-to-text` (phase 3 F5: WAV / raw PCM only, English only, `--format txt|json`) stays for one release as the old
name; new scripts use `lokinfer-transcribe`.

## Real-time streaming (S8, built + verified 2026-12-09 on Mac and iPhone)

Algorithm: qwen-asr 0.0.6's streaming (ported in `models/qwen3_asr/pipeline_reference.py`, design and research in
[impl-notes/research-asr-e2e/s8-streaming.md](impl-notes/research-asr-e2e/s8-streaming.md)): every `chunk_s` of new
audio, one pass over ALL the audio so far with the previous text minus its last `unfixed_tokens` tokens as the assistant
prefix (no prefix for the first `unfixed_chunks` chunks; the cut grows while it would split a UTF-8 character).
Output per update = the reference's, token for token (tests/python/test_speech_streaming.py, the `st_*` traces).

Measured with `bench/e2e/live.py` (live scenarios paced at 1x, every update gated against the trace; finalize = end of
the audio -> final text). Live mode is profiled with that script, not on the ranked results page perf/e2e.html (user,
2026-12-09): the page compares engines on identical requests (TTFT / TPOT), live numbers depend on pacing and the
streaming algorithm. Its live-like ranked scenario is `dictation-growing` (one take re-sent as it grows). How to run it
and the other live tools: bench/e2e/README.md "Live streaming: a profiling script".

| device | live-10s update p50 / finalize | live-30s | live-2min (ms) |
|---|---|---|---|
| Mac (M-series GPU) | 156 / 190 | 187 / 188 | 279 / 402 |
| iPhone 18 Pro Max (STT_STREAM) | 364 / 492 | 382 / 358 | 512 / 692 |

The 2 s chunk is never overrun: the slowest live-2min update is ~0.8 s on the Mac and ~1.0 s on the iPhone (the update
after a louder frame raises the mel clamp: every window is re-encoded). Window reuse is the lever that matters
(live-2min p50 551 -> 276 ms Mac, 760 -> 511 ms iPhone); incremental mel and pipelined decode are neutral at these
lengths (A/B tables in s8-streaming.md).

Exact reuse that keeps those outputs (each lever has a switch for A/B runs):
- `incrementalMel`: `StreamingLogMel` (bit-identical to the batch log-mel after every push).
- `windowReuse`: the audio goes in as one media item per 8 s encoder window (800 mel frames = 104 tokens, the encoder's
  own window), keyed by (stream, window, mel max) once finished: unchanged windows hit the pipeline's encoder cache
  (LRU, 256 MB) and the KV prefix match re-prefills only the tail.

```sh
build/lokinfer-transcribe --live talk.wav                    # paced at 1x, the line updates in place (revisable part dimmed)
build/lokinfer-transcribe --live --live-speed 0 --format json talk.wav   # unpaced, one JSON line per update
build/lokinfer-transcribe --mic                         # the default microphone (macOS); ^C ends the take
sox -d -q -t raw -e floating-point -b 32 -c 1 -r 48000 - | build/lokinfer-transcribe --live --raw-f32 --rate 48000 -  # mic via stdin
```

Knobs `asr.stream_chunk_s` (`--chunk-s`, 2), `asr.stream_unfixed_chunks` (`--unfixed-chunks`, 2),
`asr.stream_unfixed_tokens` (`--unfixed-tokens`, 5). `--stats-json` adds per-update mean / max and the lag behind the
audio. C++: `lk::speech::StreamingTranscriber(stt, StreamOptions)` with `push(pcm, frames, rate, channels)` (runs an
update when a chunk is complete; any rate / channel count, resampled exactly by `ResamplerStream`), `finish()`,
`text()`; every `StreamUpdate` carries `stableText` / `volatileText` and its timings. C API for apps:
`include/lokinfer/c/stt.h` (`lk_stt_load`, `lk_stt_stream_new / push / finish / latest / cancel`), used by
[voice-dictation.md](voice-dictation.md). iPhone: the remote `STT_STREAM` message runs a paced stream on the device
(`RemoteDevice.stt_stream`, tests/python/test_remote_stt_stream.py).

## C++ API

`include/lokinfer/speech/speech_to_text.h` (library `lokinfer_speech`):

```cpp
auto dir = lk::speech::ModelStore::ensure("qwen3-asr-1.7b");          // builds the folder once (network allowed)
auto stt = lk::speech::SpeechToText::load(*dir);                       // never touches the network
auto t = (*stt)->transcribe(pcm, frames, sampleRate, channels, opts);  // Expected<Transcription>
std::puts(t->text.c_str());
```

`TranscribeOptions`: `context`, `maxNewTokens`, `maxPassSeconds`, `fixRepetitions`, `keepTokenIds`, `onText` (raw text
deltas as tokens arrive), `onProgress` (returns false to cancel), `cancel` (atomic flag). `Transcription`: `text`
(passes joined with a space), `passes` (start, seconds, prompt tokens, generated, stop reason, text), `timings`,
`truncated`, `cancelled`. `LoadOptions`: `device`, `warmup` (macOS: one 0.5 s pass at load so the first real call
runs at warm speed). Calls on one `SpeechToText` are serialized.

Since S3 (2026-12-08) every GPU pass is a request to the generic text pipeline (`lk::text`, docs/text-pipeline.md
"Media input"): the model's chat template with the context as the system message and one audio part, the assistant
prefix `language English<asr_text>`, the features as the media item, no KV prefix reuse and no encoder cache between
calls (the class's timing semantics). Same prompt ids, graphs and tokens as before (tests/python/test_speech_stt.py
unchanged). The CPU device and older `lokinfer-speech/1` folders use this class's own loop; `LOKINFER_STT_LEGACY=1`
forces it on the GPU too (A/B runs).

Lower layers (same library): `lokinfer/audio/audio.h`, namespace `lk::audio` (since 2026-12-08; `lokinfer/speech/audio.h`
re-exports it into `lk::speech`): WAV reader, `readAudioFile` (ExtAudioFile: wav / flac / m4a / mp3), downmix, the
torchaudio kaiser_best resampler + `ResamplerStream`, the log-mel with its `MelSpec` knobs + `StreamingLogMel` (== batch
bit for bit after every push), `AudioSpec` (the manifest's `inputs.audio` JSON), the audio-token formula, quiet-point
split; `tokenizer.h` (byte-level BPE decode / encode, streaming decoder; the transcription parsing moved to
`lokinfer/text/postprocess.h`),
`model_store.h` (model folders, download), `json.h`.

Python mirror: `lokinfer._lokinfer.speech` (`SpeechToText.load(dir, device)`, `.transcribe(pcm, rate, channels, ...)`,
`read_wav`, `read_audio_file`, `resample`, `log_mel`, `Tokenizer`, `model_ensure`, ...; `lokinfer._lokinfer.audio`: `spec_normalize`,
`log_mel(x, spec)`, `log_mel_stream`, `resample_stream`).

## Model folders

`manifest.json` (format `lokinfer-text/1` since S3: the text pipeline's keys incl. `inputs.audio`, the graph alias
`prefill.gpu` = `generate.gpu` with a media input, `post_process: qwen3_asr`, plus the speech `recipe`; older folders:
`lokinfer-speech/1`), `chat_template.jinja` (the pinned HF file), `tokenizer.lktok`,
`<graph>.<device>.skel` (the lokinfer graph skeletons with every target's tuned runtime options), `blobs/<sha256>`
(the weights, one file per constant, shared across graphs), `.complete`. Built by the C++ `ModelStore` from the
checkpoint (fold rules + the package in `models/qwen3_asr/package/`, embedded at build time; every constant checked
against its pinned sha256), or by `models/qwen3_asr/export.py` (Python, which also regenerates that package): the two
give byte-identical folders.

## Behavior and accuracy

- One pass whenever prompt + generated tokens fit the device's KV cache (Mac 25,600 positions: ~20 min; iPhone 6,656:
  ~5 min); longer audio is split at quiet points (qwen-asr's rule) and the pieces' texts joined with a space.
- Golden clips (2 s ... 20 min + edge cases): the generated ids equal transformers' greedy ids (the near-tie rule at
  most), the text equals `processor.decode(..., "transcription_only")`.
- Long audio, one pass vs splits: see impl-notes/phase3-plan.md (F8, WER vs the LibriSpeech transcripts).

## Performance notes (2026-11-15, docs/impl-notes/phase3-perf-ideas.md)

- Load: the weight blobs are mapped `MAP_SHARED` (Metal's residency request on a private mapping cost ~10x more):
  Mac `SpeechToText::load` 551 -> 214 ms with the page cache warm.
- Certified LM head (P11, default): every GPU decode step runs the model folder's `decode.gpu` graph, whose head
  screens the 151,936 vocabulary rows with a 6-bit copy and scores only the provable candidates with the full f16
  head (same token, guaranteed; +~250 MB). iPhone: the head 5.9 -> 2.6 ms per step; Mac: neutral.
  `LOKINFER_STT_DECODE_GRAPH=0` = the old generate-graph logits + host argmax (A/B).
- Pipelined decode (`LOKINFER_STT_PIPELINE=1`, **opt-in**): the model folder's `decode.gpu` graph keeps the token on the
  GPU (GPU argmax) and one step is queued before the previous token is read. Same tokens as the default loop; on the
  Mac only ~1-3 % per decode step (the per-step idle was already mostly hidden), and its idle-free decode uses up the
  GPU's power budget sooner (see below), so it stays off by default until the iPhone A/B.
- The GPU clock drives the stage times: after a few seconds of sustained GPU work (a long decode, back-to-back calls)
  the clock steps down from 1398 MHz to ~1040-1200 MHz for several seconds (powermetrics, M2 Max): the compute-bound
  encoder and prefill then take up to ~1.5x longer, decode (memory-bound) does not change. The first call after an
  idle second pays a short ramp (encoder ~+15 ms at 30 s).

## Performance vs other engines (S12, recorded on perf/e2e.html)

On the E2E page, lokinfer is #1 on every Qwen3-ASR card on both devices. Each ratio compares lokinfer with the fastest
other engine on that card.

| device | cards | TTFT | TPOT | session |
|---|---|---|---|---|
| Mac GPU (M2 Max) | 12 / 12 #1 | 1.06 - 1.56x | 1.06 - 1.25x | 2026-12-10 (clip-20min: 2026-12-08) |
| iPhone GPU (iPhone 18 Pro Max) | 11 / 11 #1 | 1.56 - 2.88x | 1.15 - 1.20x | 2026-12-12T19-37-40 |

The engines are mlx-audio-swift, mlx-audio, mlx-qwen3-asr, llama.cpp, and transcribe.cpp. Per-level scorecards:
docs/models/qwen3-asr.md.

## Switching an app to lokinfer's speech to text (notes for english-practice, S13)

english-practice runs Qwen3-ASR through embedded Python (native-server/speech_to_text/qwen_transcriber.cpp, Mac CLI
build only). It pins lokinfer v0.0.3, which predates this pipeline. To switch to lokinfer:

**Library**

1. **Dependency.** No release is tagged after v0.0.3 (user, 2026-12-12). Pin the FetchContent `GIT_TAG` to the
   main-branch commit that closes S13. Link `lokinfer_speech`. `LOKINFER_BUILD_TEXT` and `LOKINFER_BUILD_SPEECH` are on
   by default; `LOKINFER_BUILD_REMOTE` can be turned off. The headers need C++20 (same as kokoro_lokinfer today).
2. **Model folder.** `lk::speech::ModelStore::ensure("qwen3-asr-1.7b")` returns the folder. It builds the folder in
   `~/.cache/lokinfer` from the pinned Hugging Face checkpoint on first use. For the iPhone app, ship a folder built
   by `python -m models.qwen3_asr.export`. Re-export after every lokinfer update: the tuned kernel options ride in the
   folder's .skel files.
3. **Offline.** `SpeechToText::load(dir)` once, then `transcribe(pcm, frames, sampleRate, channels, {language,
   context})`. It takes any rate and channel count, splits long audio, and returns text, language, and timings. It
   replaces the Python call one for one.
4. **Live.** `StreamingTranscriber(stt).push(pcm, frames, rate, channels)` returns an update every 2 s of audio.
   `finish()` returns the final update. Show `stableText` + `volatileText`; the final update's `text` is the
   transcript.
5. **GPU file.** Bundle the `lokinfer.metallib` of the same lokinfer build. build-xcode.sh already refreshes it on
   every build for Kokoro.
6. **iPhone budget.** The f16 weights are ~3.4 GB. One pass holds 6,656 positions (~5 min of audio); longer audio is
   split automatically. Check the app's memory with Kokoro loaded too, and never hold the weights twice.

**App**

The macOS VoiceDictation app now lives in lokinfer as LokiDictation (`apps/voice-dictation/`, docs/voice-dictation.md):
same behavior, running on `StreamingTranscriber`. The copy in english-practice (`voice-dictation-app/`) can retire
once LokiDictation is the installed one.

## Tests

`tests/python/test_speech_frontend.py`, `test_speech_tokenizer.py`, `test_speech_stt.py` (needs the model folder),
`test_speech_cli.py`, `test_speech_model_store.py`, `test_transcribe_cli.py` (lokinfer-transcribe: clip and S1 offline
goldens through the CLI, context / detected language, stdin, m4a, stats, exit codes), `test_remote_audio.py` (S4:
`GENERATE` with audio blobs, the whole pipeline on the device: `--device iphone` / `serve`); C++: `tests/unit/test_speech.cpp` (also on the iPhone).
End to end against the Python reference on TTS texts, LibriSpeech clips, edge clips, context / language variants and
real recordings, the whole pipeline on the Mac and on the iPhone, automatic verdict:
[qwen-asr-e2e-test.md](qwen-asr-e2e-test.md) (run 2026-12-08-s5: PASS, ids equal on 74 / 75 + 1 near-tie on the Mac,
75 / 75 on the iPhone).
