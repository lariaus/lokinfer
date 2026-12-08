# Speech to text (Qwen3-ASR-1.7B)

Audio in, text out, in C++ (library + CLI) with the reference behavior of today's Python path (transformers
Qwen3-ASR: English, greedy, `max_new_tokens = 128 + 8 s`, `transcription_only` with the repetition clean-up).
Design: [impl-notes/speech-to-text-design.md](impl-notes/speech-to-text-design.md); implementation plan, decisions and
status per feature: [impl-notes/phase3-plan.md](impl-notes/phase3-plan.md).

## Command line

```sh
cmake --build build --target speech-to-text
build/speech-to-text recording.wav                      # text on stdout
build/speech-to-text --timings --format json a.wav b.wav
build/speech-to-text --raw-f32 --rate 48000 --channels 2 - < audio.f32
build/speech-to-text --context "Kubernetes, kubectl, etcd" talk.wav
```

- Input: WAV (PCM 8 / 16 / 24 / 32-bit, float 32 / 64, WAVE_FORMAT_EXTENSIBLE, RF64; any rate and channel count), or
  raw interleaved float32 (`--raw-f32` with `--rate` and `--channels`). Other formats: convert first
  (`afconvert -f WAVE -d LEI16@16000 in.m4a out.wav`, `ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav`).
- `--model NAME|DIR`: a name (default `qwen3-asr-1.7b`) is built on first use from the pinned Hugging Face checkpoint
  into `~/.cache/lokinfer/models/<name>` (reusing the Hugging Face cache when it has the files, else downloading ~4 GB;
  `--offline`, `--cache-dir`, `--download-only`); a path is a model folder used as is.
- `--device auto|gpu|cpu`, `--max-new-tokens`, `--max-pass-seconds` (split longer audio at quiet points; default: only
  when the device can't hold the input in one pass), `--no-fix-repetitions`, `--format txt|json`, `--output`,
  `--timings` (stage breakdown + real-time factor), `--progress`, `--quiet`.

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
`test_speech_cli.py`, `test_speech_model_store.py`; C++: `tests/unit/test_speech.cpp` (also on the iPhone).
End to end against english-practice's Python path on TTS texts + real recordings, Mac and iPhone:
[qwen-asr-e2e-test.md](qwen-asr-e2e-test.md) (run 2026-11-15: identical on 55 / 55, approved by the user).
