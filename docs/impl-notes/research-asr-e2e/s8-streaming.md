# S8 real-time STT: design, research per step, levers

Started 2026-12-08. The upfront research is [streaming.md](streaming.md). This file holds the per-step research and the
decisions. Plan: [qwen3-asr-e2e-plan.md](../qwen3-asr-e2e-plan.md) S8.

## Step 1: StreamingTranscriber API and the reference algorithm

**Research:**

- qwen-asr 0.0.6 `streaming_transcribe` / `finish_streaming_transcribe` (streaming.md §1.1). The S1 port is
  `models/qwen3_asr/pipeline_reference.py`; its 8 traces are `tests/data/audio/qwen3_asr/st_*.json`.
- No other implementation of the rollback scheme was found:
  - vLLM's realtime path (`Qwen3ASRRealtimeBuffer`, 5 s segments) segments the audio instead.
  - whisper.cpp's `whisper-stream` uses sliding windows (`--step` / `--length`) or VAD-gated windows. It is a "naive
    example" (README).
- **CLI conventions:**
  - whisper-stream: `--step` / `--length` in ms; it warns when processing falls behind.
  - Deepgram `dg listen -`: raw stdin, 16 kHz mono by default.
  - qwen-asr-cli: `--stdin` (WAV or raw s16le).
  - V-Blaze / AssemblyAI pace a file at 1x (`pv -L`) to simulate live audio.

**API** (`include/lokinfer/speech/speech_to_text.h`):

- `StreamOptions`: chunk s, unfixed chunks / tokens, language, context, max new tokens (4096 by default), cancel.
- `StreamingTranscriber(stt, opts)`:
  - `push(pcm, frames, rate, channels)` returns the updates that ran (one per full chunk). Any input rate works:
    downmix, then `audio::ResamplerStream`, whose output is bit-equal to the batch resampler.
  - `finish()` returns the final update, or nothing when no audio is pending.
  - `text()` / `language()` / `samples()`.
- `StreamUpdate`:
  - `prefix` (fed back) and `raw` (prefix + generated).
  - `text`: the whole transcript, post-processed as `pipeline_reference.parse`.
  - `stableText` / `volatileText`: the post-processed prefix vs the rest. This is the display split, because only the
    last `unfixedTokens` tokens plus new text can change.
  - `ms`.
- Engine: `SpeechToText::transcribePass` runs one pass over 16 kHz mono with no splitting, plus
  `TranscribeOptions::assistantPrefix`.
  - The prefix is encoded with special tokens recognized, as HF `tok.encode`.
  - Decode does not skip special tokens, as HF `tok.decode`.
  - The U+FFFD loop is as the reference's.

**CLI:** `lokinfer-transcribe --live`.

- Files play at `--live-speed` (1x by default) in 100 ms blocks. `--raw-f32 -` reads stdin as it arrives.
- Knobs `asr.stream_chunk_s` / `asr.stream_unfixed_chunks` / `asr.stream_unfixed_tokens` (`--chunk-s` / ...).
- A terminal shows one rewritten line, with the revisable part dimmed. `--format json` writes one JSON line per update.
- The stats record update mean / max ms and the lag: the time from when the update's audio arrived to the end of the
  update. The gate is "every live-2min update < chunk duration".

**Tests:**

- `tests/python/test_speech_streaming.py`, per update: prefix, prompt ids, tokens (near-tie rule), raw, text. Also: push
  sizes don't matter, 48 kHz input, misuse.
- `tests/python/test_transcribe_cli.py` live tests: they check the S1 trace texts with 2 s and 1 s chunks, paced 4x,
  and stdin.

## Levers (exact reuse): what can be reused when audio grows

**Research** (transformers `modeling_qwen3_asr.py`, read 2026-12-08):

- **Encoder:**
  - The conv stack runs on independent 100-frame (1 s) chunks.
  - Attention runs inside windows, via `get_audio_cu_seqlens`. `window_aftercnn` = `max_len_after_cnn` (13 once one
    full chunk exists) x `n_window_infer / (2 n_window)` = 13 x 8 = 104 tokens = 8 s.
  - A finished 8 s window's output therefore depends only on its own 800 mel frames.
  - Caveat: under 1 s of audio, the window size follows the partial chunk's length.
- **Mel** (Whisper recipe):
  - `log_spec = max(log_spec, log_spec.max() - 8)` uses the max over the whole clip. A louder frame arriving later
    raises the floor, which changes the earlier clamped values.
  - So a cached window stays valid only while the floor stays at or under that window's own values. The check is
    cheap: the frames' min vs the new floor.
  - The reflect padding at the end (center STFT) touches only the last frames, never a finished window.
  - `audio.log_mel_stream` (S2) already caches the finished frames (pre-clamp).
- **LM:** causal. When nothing in the prompt before them changed, the KV of the prompt head (system / context) and of
  the audio rows of finished windows is the same for the next update. The tail (open window rows, suffix, language
  tag, prefix text) is prefilled on top. That is exact math, though the chunked prefill may change summation order
  (near-tie rule).
- Expected effect (my estimate from the Mac offline rows):
  - Uncached update at 2 min of audio: about TTFT(2 min) 0.86 s + about 10 tokens x 11 ms, roughly 1 s, under the 2 s
    chunk.
  - At 5 min: TTFT 2.2 s, over the chunk duration.
  - With reuse, an update costs one window encoder pass (at most 8 s) + a tail prefill (at most ~104 + 60 rows) + the
    decode of the revised tail, so it stays flat in the stream length.

Order: incremental mel → encoder window cache (+ clamp invalidation) → KV prefix reuse → tail-only prefill → pipelined
decode. One lever at a time, each with its own research pass, measured on live-2min / live-10min.

## Lever implementation (2026-12-08, written before the first build; the Mac was recording)

- **Incremental mel:** `StreamOptions::incrementalMel` feeds `audio::StreamingLogMel` (bit-identical to
  `MelExtractor::extract` on all audio so far, S2 tests). The update passes its features to `transcribeFeatures`.
- **Window reuse:** `StreamOptions::windowReuse` calls `SpeechToText::transcribeWindows`:
  - The audio goes in as one `text::Media` item per 8 s window. The prompt is rendered with the chat template, and its
    one `<|audio_pad|>` is replaced by K placeholders. The expanded ids are identical to the single-item prompt (a run
    of N_a pads; N_a is additive over 100-frame chunks).
  - Each window has a key:
    - Finished window (all 800 frames, every row stable in the `StreamingLogMel`): hash(stream nonce, index, mel max).
    - Open window: a hash of its feature data.
  - When a louder frame raises the Whisper clamp, the max changes, every key changes, and every window is re-encoded.
    Invalidation is by construction.
- **KV reuse / tail-only prefill:**
  - Uses `keepCache = true` and the existing LCP over (token id, media key) per position.
  - It keeps the prompt head and the finished windows' rows, then prefills from the first changed window (open window
    rows + suffix + language tag + fixed prefix).
- **Encoder cache:** the session cache was FIFO with 4 items. A stream hits every finished window at every update, so
  it is now LRU, bounded by 256 MB of rows (104 rows x 2048 x 2 B = 426 KB per window, ~600 windows = 80 min).
- **Known cost left at O(stream length) per update:**
  - `StreamingLogMel::features()` normalizes and lays out every frame.
  - The rows tensor is assembled by host memcpy of every window.
  - The LCP compare.
  - All are cheap next to the encoder / prefill; measure `mel_ms` first.

## Pipelined-decode lever (research 2026-12-08 21:27, before measuring)

- No new code: P5 (phase3-perf-ideas.md) is the load knob `decode.pipeline_depth` (GPU argmax, the token stays on the
  GPU, 1 step queued ahead). A stream inherits it from the loaded TextModel, so the A/B is `--pipeline-depth 0 / 1`
  on the live scenarios (and `pipeline_depth=` in the STT_STREAM device load).
- Expectation from P5's own numbers: an update decodes only the revised tail (5-60 tokens) after up to 2 s of idle;
  P5 measured -1.8 % (30 s) / -4.9 % (5 s) E2E after 1 s idle on the Mac and 0.2-0.7 % from queuing ahead on the iPhone.
  So a few ms per update at most; worth keeping only if live update p50 / max drops on both devices.
- Online pass: general serving work overlaps the next step's CPU preparation with the current GPU step (xLLM technical
  report arXiv 2510.14686; APEX arXiv 2506.03296); nothing ASR-streaming specific found. The per-update host work
  we could overlap instead is the next update's mel + window keys while the GPU decodes: measure melMs first (it is
  < 1 ms per 2 s chunk with the incremental mel, so it is not worth a thread).

## Lever A/B (Mac, 2026-12-09 02:09; run.py live scenarios at 1x, --quick 1 x 2, --lk-settings arms)

| arm | live-10s p50 / max / finalize | live-30s p50 / max / finalize | live-2min p50 / max / finalize (ms) |
|---|---|---|---|
| base (all levers on, pipeline_depth 0) | 159 / 189 / 189 | 188 / 243 / 193 | 276 / 821 / 405 |
| stream.incremental_mel=0 | 156 / 197 / 198 | 187 / 241 / 185 | 279 / 827 / 384 |
| stream.window_reuse=0 (no window cache, no KV prefix reuse, full prefill) | 165 / 192 / 242 | 232 / 329 / 316 | 551 / 1013 / 1018 |
| pipeline_depth=1 | 158 / 197 / 202 | 186 / 247 / 186 | 284 / 828 / 400 |

Window reuse is the lever that matters (it carries the KV prefix reuse and the tail-only prefill); incremental mel and
pipelined decode are within noise at these lengths. The live-2min max (~821 ms) is the update after a mel-clamp raise
(every window re-encoded, the KV rebuilt from the template): an S10 lead (clamp-raise cost).

## Lever A/B (iPhone 18 Pro Max, 2026-12-09 02:22; remote STT_STREAM paced at 1x, 2 reps, live-2min 1 rep)

| arm | live-10s p50 / max / finalize | live-30s p50 / max / finalize | live-2min p50 / max / finalize (ms) |
|---|---|---|---|
| base (all levers on, pipeline_depth 0) | 337 / 417 / 213 | 381 / 545 / 358 | 511 / 1036 / 686 |
| incremental_mel=0 | 337 / 417 / 213 | 381 / 542 / 355 | 510 / 1034 / 683 |
| window_reuse=0 | 340 / 393 / 237 | 443 / 595 / 481 | 760 / 1282 / 1282 |
| pipeline_depth=1 | 335 / 413 / 238 | 379 / 536 / 355 | 510 / 1030 / 683 |

Same picture as the Mac. The live-2min gate holds on both devices (max update 1036 ms iPhone, 821 ms Mac < 2 s).
