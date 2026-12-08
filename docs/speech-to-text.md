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

## Tests

`tests/python/test_speech_frontend.py`, `test_speech_tokenizer.py`, `test_speech_stt.py` (needs the model folder),
`test_speech_cli.py`, `test_speech_model_store.py`, `test_transcribe_cli.py` (lokinfer-transcribe: clip and S1 offline
goldens through the CLI, context / detected language, stdin, m4a, stats, exit codes), `test_remote_audio.py` (S4:
`GENERATE` with audio blobs, the whole pipeline on the device: `--device iphone` / `serve`); C++: `tests/unit/test_speech.cpp` (also on the iPhone).
End to end against the Python reference on TTS texts, LibriSpeech clips, edge clips, context / language variants and
real recordings, the whole pipeline on the Mac and on the iPhone, automatic verdict:
[qwen-asr-e2e-test.md](qwen-asr-e2e-test.md) (run 2026-12-08-s5: PASS, ids equal on 74 / 75 + 1 near-tie on the Mac,
75 / 75 on the iPhone).
