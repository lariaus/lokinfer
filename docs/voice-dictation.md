# LokiDictation (macOS menu-bar dictation on lokinfer)

`apps/voice-dictation/` (S9 of the Qwen3-ASR E2E plan). Speak instead of typing: the speech is transcribed live by
Qwen3-ASR-1.7B on the Mac GPU (lokinfer, f16, real time), pasted where the cursor is, and the recording plays back.
Nothing leaves the Mac.

## Build and install

```sh
apps/voice-dictation/scripts/build.sh            # SIGN_IDENTITY=<certificate SHA-1> keeps permissions across rebuilds
```

The script:
- builds lokinfer's `lokinfer_capi` target and merges the static libraries into `build/lokinfer/liblokinfer_all.a`;
- builds the Swift app;
- bundles `lokinfer.metallib` into Resources, signs (ad-hoc by default) and installs `~/Applications/LokiDictation.app`.

It never launches the app. The model `qwen3-asr-1.7b` is built in `~/.cache/lokinfer` on first use from the pinned
Hugging Face checkpoint, the same as `lokinfer-transcribe`. `LOKI_DICTATION_MODEL` can name another model or folder.

## Use

- **⌃⌥T**: start / stop. A floating panel shows the live text: an update every 2 s of audio, the last tokens still
  open to revision.
- **Stop:** the final text (the stream's finish update) is pasted into the focused field, and the take plays back.
- **Esc** while recording: cancel.
- **Panel:** replay, 0.75x replay, star, close.
- **Menu bar:** recent takes, Change Shortcut…, Launch at Login, Open Recordings Folder, Quit.
- **Permissions:** Microphone, and Accessibility (to paste with ⌘V; without it the text stays on the clipboard).
  macOS asks again for any new bundle id (a grant does not carry over from another app). After granting Accessibility,
  **quit and relaunch the app**: the running process keeps its old event-posting state (`CGPreflightPostEventAccess`
  stays false until relaunch), so takes keep landing on the clipboard only. The log says
  `paste: no event-posting (Accessibility) permission` in that case and `paste: posted ⌘V to <app>` once it works.
- **Storage:** takes are kept 3 days (starred: forever) in `~/Library/Application Support/LokiDictation/takes/`.
- **Review export:** after the paste, every take longer than 60 s is also copied to
  english-practice's `~/i/english-practice/ai-reviews/entries/record<N>/` (2026-12-19; was `~/i/ai-review-exp/`).
  N is the highest existing `record<N>` + 1 (the next free one if english-practice's server takes it meanwhile). The folder holds `audio.m4a` and
  `entry.json` only. The `entry.json` fields are: source id / createdAt (ms) / path / origin "LokiDictation", and
  recorddb with name "LokiDictation <N>", the duration, reviews "structured-speaking" and a fixed howToReview
  (`Sources/VoiceDictationCore/ReviewExporter.swift`). The export runs in the background and never blocks or changes
  the paste. On failure it removes the partial folder and logs `review export failed: ...`; on success it logs
  `review export: <folder>`, then POSTs `http://127.0.0.1:8000/ai-reviews/do-reviews` (1 s timeout, result ignored)
  so english-practice's orchestrator reviews it right away.
- **Log:** `~/Library/Logs/LokiDictation.log`.
- **Self-test:** `open -n ~/Applications/LokiDictation.app --args --self-test-recorder` records 2 s and logs PASS / FAIL.

## How it uses lokinfer

- **C API:** `include/lokinfer/c/stt.h` (`src/capi/stt_c.cpp`) wraps `lk::speech::SpeechToText` /
  `StreamingTranscriber`. The Swift target `CLokinfer` imports it.
- **Calls:** all of them run on one serial queue:
  - `lk_stt_load` once, at launch;
  - per take, `lk_stt_stream_new`;
  - per recorder buffer (16 kHz mono float32), `lk_stt_stream_push`;
  - on stop, `lk_stt_stream_finish`, with a 5 s cap;
  - on Esc, `lk_stt_stream_cancel` (any thread).
- **Streaming:** qwen-asr's algorithm (2 s chunks, 2 unfixed chunks, 5 unfixed tokens), with lokinfer's exact reuse:
  incremental mel, encoder windows cached, KV of finished windows kept
  (docs/impl-notes/research-asr-e2e/s8-streaming.md).

## Status

Complete 2026-12-09: confirmed by the user on the real machine (dictating into VS Code: record, transcribe, paste,
playback). Stop -> final text (headless self-test, 1x, Mac): 195 ms (10 s take), 210 ms (17.6 s), 433 ms (2 min);
the ⌘V paste adds a few ms. Model load 0.47-0.51 s warm, 3.6 s cold. Known: 2 macOS 27 deprecation warnings in
AudioRecorder (input-device selection via audioUnit; SDK 27 moves it to withAudioUnit), no behavior impact.
