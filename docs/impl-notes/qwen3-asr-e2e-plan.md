# Qwen3-ASR E2E audio pipeline: plan (S)

Method: docs/how-to-port-transformer-model.txt (the user's guide, written for text models) +
docs/how-to-port-transformer-model-details.md (its companion; "Overall planning / implementation process", the three
levels, and the new "Audio input models" section) + the user's request "AppDev: Qwen-ASR E2E" (2026-12-08). Every
feature follows docs/implementation-instructions.txt. Written 2026-12-08 17:30; the plan evolves with the work.

## Goal (user, 2026-12-08)

| id | model | variant | device | today |
|---|---|---|---|---|
| S-mac | `Qwen/Qwen3-ASR-1.7B-hf` (rev `bcd2b5b7`) | f16 (bf16 checkpoint cast to f16, the variant shipped today) | Mac GPU (M2 Max) | forward pass ported + tuned; `SpeechToText` C++ pipeline with its own loop |
| S-iph | same | f16 | iPhone GPU (iPhone 18 Pro Max), **whole pipeline on the phone** | forward pass ported + tuned; the loop / front end / detokenizer run on the Mac over the remote executor |

No CPU. "Optimize the hell out of it and explode the E2E performance against the reference on both devices": all
three steps of the guide, the three levels (kernels at every E2E shape -> forward pass at every shape -> E2E), never
skipping ahead, tie only at a proven ceiling, done only when the recorded pages show it on every cell.

Deliverables:
1. A **generic audio-input pipeline** (front end -> encoder -> splice into the LM prompt -> the generic text generation
   loop), reusable for the next audio / speech model.
2. **Correctness tests** per component + E2E, fully automatic and native (replaces the hybrid
   docs/qwen-asr-e2e-test.md; the user then moves Qwen-ASR E2E into step 5 of the full test).
3. **E2E dashboard** rows on perf/e2e.html (TTFT / TPOT + the audio-specific columns), vs every eligible engine.
4. **CLI** `lokinfer-transcribe` (audio file + optional text context -> text; `--live` for real time).
5. **Real-time speech to text** (streaming input) in the library, optimized, on both devices.
6. **VoiceDictation** rebuilt inside lokinfer (macOS, same behavior as english-practice's app), on the real-time library.

## Standing rules for this phase (copied here so no step forgets them)

- **Research online at EVERY step, during implementation too** (user, 2026-12-08: "at every step of the way ... also
  during implem at each step"): the upfront pass below does not cover the build steps. Every item has a
  `Research online:` line and gets its own fresh targeted search right before its first line of code, plus another when
  a sub-problem appears mid-step. Agents read source + issues, not only search results; cite sources in the notes.
- **Docs at every step, not at the end** (user): after each item, update
  - the details doc (docs/how-to-port-transformer-model-details.md, "Audio input models" + any section touched),
  - the optimization diaries (`qwen3-asr-e2e-f16-mac-gpu.md`, `qwen3-asr-e2e-f16-iphone-gpu.md`,
    `pipeline-audio-frontend.md`, `pipeline-streaming-asr.md`, plus the kernel diaries for kernel work),
  - the Qwen-ASR docs (docs/models/qwen3-asr.md "E2E pipeline", docs/speech-to-text.md),
  - docs/model-inference-optimization-guide-details.txt when a perf step finishes,
  - docs/todo.md + perf/todo.json (same turn), docs/worklog.md with wall times, docs/time-accounting.md.
- Levels in order per device: L1 kernels at every E2E shape (offline AND streaming shapes) win -> L2 forward pass at
  every shape -> L3 E2E. A slow E2E cell sends its shapes back to L1.
- Own code only: no MLX / llama.cpp / other open-source kernels or code (ideas are fine, cited).
- Never edit the user's .txt guides. No personal info in lokinfer (public repo).
- Commits: one per finished unit, bookkeeping folded in.

## Upfront research (2026-12-08, 4 parallel passes; reports in docs/impl-notes/research-asr-e2e/)

| report | key findings that shape this plan |
|---|---|
| metrics.md | Serving benches sample real corpora; long-form is a separate track. TTFT = PCM in -> first text out (front end + encoder + prefill); TPOT = (E2E - TTFT) / (n - 1); RTFx = audio s / E2E s. Greedy, forced language, natural EOS with a generous cap, warm, WER gate. Short clips rank on time to final, long ones on RTFx. Qwen3-ASR report: TTFT 102 ms avg (1.7B, unstated method). |
| frontend.md | Our F1 front end is right; generalize it (schema: log-mel / Kaldi fbank / raw waveform). Keep the mel on the CPU (DFT-as-GEMM, 1.5 ms per 30 s on the M2 Max; a GPU mel was tried and dropped elsewhere). Streaming mel can be incremental and exact (cache raw log-mel, re-apply the whole-input max clamp). Add ExtAudioFile decoding (m4a / mp3 / flac). VAD: Silero-class model later. |
| streaming.md | Official Qwen3-ASR streaming (`qwen_asr` `streaming_transcribe`, vLLM only): every 2 s chunk re-feeds ALL audio, prefix = previous text minus the last 5 tokens (none for the first 2 chunks), greedy, `max_new_tokens` 32; finish = last update. Encoder: 1 s conv chunks (13 tokens), attention block-diagonal over 8 s windows (104 tokens): finished windows never change (except through the mel max clamp). Metrics: first-partial latency, finalization latency (end of audio -> final), per-update latency, RTF < 1, flicker (UPWR / normalized erasure), WER vs offline. |
| engines.md | Mac f16 / bf16 engines: transcribe.cpp, llama.cpp mtmd, mlx-qwen3-asr, mlx-audio-swift, CrispASR, mlx-audio (Python), transformers MPS. iPhone: mlx-audio-swift (ships), llama.cpp / transcribe.cpp / CrispASR xcframeworks (need our harness). Pitfalls: qwen-asr bug #213 (window mask not applied on sdpa / eager), mlx-audio drops `--context`, transcribe.cpp uses full (not windowed) encoder attention. |

## Decisions (with reasons; revisit with evidence)

1. **One generic pipeline, not a second loop.** The audio model becomes a text-pipeline model with a media input:
   `lk::text` gets prompt *segments* (text | media placeholder) and a `MediaEncoder` stage; Qwen3-ASR's model folder
   (manifest `lokinfer-text/1` + an `inputs.audio` block) carries the front-end spec, the encoder graph and the
   splice rule. The sampler, stop set, streaming detokenizer, KV, stats / stamps, `LOAD_PIPELINE` / `GENERATE` on the
   phone and the bench workers are all reused. `lk::speech::SpeechToText` stays as a thin API over it (english-practice
   uses it). Reason: the guide asks for generic; the Llama port already built and optimized all of that.
2. **Reference = the Python model** (user, 2026-12-08: "use the python reference model as the reference"):
   - offline: transformers Qwen3-ASR f16 (MPS), greedy, forced English, the existing caller contract
     (`models/qwen3_asr/reference.py`), plus the bf16 run as the "how far a correct implementation lands" yardstick;
   - real time: the official `qwen_asr` streaming algorithm (`streaming_transcribe`: chunk, re-feed all, prefix minus
     5 tokens) ported line for line onto the same transformers model (vLLM does not run here), on the same pushed
     audio. lokinfer's real-time output must match it update by update (token ids; near-tie rule), not the offline
     transcript and not the TTS input text.
   - Check bug #213 first: our reference must apply the 8 s window mask (our existing goldens do).
3. **Real-time algorithm = the reference's, made incremental while staying exact**: incremental mel (raw log-mel
   cache + lazy max clamp), cached encoder windows (invalidated when the max clamp moves), KV reuse of the prompt head
   and the audio tokens of finished windows (prefix caching by token LCP, already in the text layer), re-prefill only
   the tail (last window + suffix + fixed prefix text), decode only the new tokens. **No draft-verified decoding**
   (user, 2026-12-08: "not yet"). Chunk size / unfixed counts are knobs with the reference's defaults (2 s / 2 / 5).
4. **Streaming API shaped like Apple's SpeechAnalyzer** (user hint, 2026-12-08: the dictation app's streaming mode):
   push PCM at any rate; results are `final` (appended: the part fed back as fixed prefix) or `volatile` (replaces the
   tail: the unfixed tokens + new text), plus `finish()` (flush, returns the final text) and `cancel()`. The app's
   `TranscriptAssembler` logic maps 1:1. Apple's recognizer is also a streaming baseline row (information only:
   another model).
5. **Front end stays on the CPU** (Accelerate), output in a shared `MTLBuffer` (zero copy); a GPU mel only if L3
   profiles show the front end on the critical path (it is ~0.4 % of 30 s today).
6. **Resampler**: keep kaiser_best (the path english-practice's reference takes); parity tests feed 16 kHz.
   A soxr-HQ-like mode only if an engine comparison needs it.
7. **Scenarios** (below) reuse the pinned LibriSpeech clips (models/qwen3_asr/clips.json, CC BY 4.0) so the forward-pass
   rows and the E2E rows share shapes; short clips (<= 30 s) are committed under bench/e2e/audio/ (the guide: inputs
   stored in the repo), long ones stay sha-pinned downloads.
8. **CLI name `lokinfer-transcribe`** (audio in -> text out; generic over audio models; `--live` streams a file at 1x or
   stdin PCM). The old `speech-to-text` binary becomes an alias for one release, then goes.
9. **VoiceDictation**: macOS only (user, 2026-12-08), `apps/voice-dictation/`, same behavior and storage layout as the
   english-practice app (spec copied, personal identifiers replaced: bundle id, signing identity from the environment),
   recognition through lokinfer's real-time library (Swift <-> C++ interop or a small C API: decided in V1 after
   research). KeyboardShortcuts (MIT) stays as its only Swift dependency unless research says otherwise.
10. **Out of scope now**: VAD / endpointing (push-to-talk app; Silero-class VAD noted for later), timestamps (forced
    aligner), other languages beyond what the reference does, CPU.

## E2E scenarios and metrics (S5; from metrics.md, adapted to our clips)

Offline (`bench/e2e/scenarios/qwen3-asr-1.7b/`): one request at a time, warm process, PCM 16 kHz f32 in memory ->
text. Forced English, empty context, greedy, natural EOS, `max_new_tokens = 128 + 8 * s` (the reference rule, same
for every engine), output ids must equal the reference's (near-tie rule).

| id | audio | audio tokens (N_a; prompt adds ~10) | ~output tokens | devices | ranked on |
|---|---|---|---|---|---|
| clip-2s | s2 (2.45 s) | 32 | ~10 | both | TTFT, time to final |
| clip-5s | s5 | 72 | ~20 | both | TTFT, time to final |
| clip-10s | s10 | 132 | ~35 | both | TTFT, TPOT, time to final |
| clip-30s | s30 | 383 | ~90 | both | TTFT, TPOT, RTFx |
| clip-2min | s111 | 1455 | ~350 | both | TTFT, TPOT, RTFx |
| clip-5min | s300 | 3902 | ~900 | both | TTFT, TPOT, RTFx |
| clip-20min | s1200 | 15597 | ~3500 | Mac | TTFT, TPOT, RTFx |
| ctx-short | s10 + ~100-token context (domain words) | +100 prefill | | both | TTFT |
| ctx-long | s10 + ~1000-token context | +1000 prefill | | both | TTFT |
| auto-lang | s10, language not forced | | +3 (the tag) | both | TTFT (to the first transcript token) |
| tts-dictation | a 15 s Kokoro clip (dictation-style sentence) | | | both | TTFT, time to final |

Real time (`live-*`): the clip is pushed at 1x in 2 s chunks (and a burst mode: pushed as fast as possible, for
throughput), the reference algorithm's knobs.

| id | audio | metrics |
|---|---|---|
| live-10s / live-30s / live-2min | s10 / s30 / s111 | per-update latency p50 / p90 (chunk in -> volatile text out), finalization latency (finish() -> final text), real-time margin (update time / chunk duration < 1 at every update), burst RTFx, flicker (normalized erasure) |

Columns per cell: TTFT (with front end / encoder / prefill sub-times), TPOT, time to final, RTFx, n_out, WER vs the
reference, peak memory. "#1" = lokinfer leads every engine on every ranked metric of every cell.

## Engines (S5 / S6; each must pass: same f16 values (lossless), same prompt / language mode, same output ids)

| engine | Mac GPU | iPhone GPU | streaming | notes |
|---|---|---|---|---|
| transformers MPS f16 (the reference path) | yes | - | the ported reference algorithm | slowest expected; the correctness anchor |
| llama.cpp mtmd (F16 GGUF) | yes | xcframework in our iPhone harness (exists for Llama) | - | 8 s windows kept; per-window encode |
| transcribe.cpp (F16) | yes | xcframework (new harness) | - | full encoder attention: different math, flag it (ids may differ) |
| mlx-qwen3-asr (fp16) | yes | - | yes (own algorithm: info only) | fastest published fp16 Mac number |
| mlx-audio (Python, f16) | yes (exists: bench/speech/runners) | - | - | drops `--context` |
| mlx-audio-swift | yes | yes (ships on iOS) | yes (own algorithm: info only) | `--chunk-duration 60` for long audio (issue #249) |
| CrispASR (F16) | yes | maybe | - | if the f16 path runs |
| Core AI | yes (LM part exists) | yes (LM part exists) | - | needs the encoder exported too (S5 research decides) |
| Apple SpeechAnalyzer | streaming row | streaming row | yes | different model: latency / WER for information, never ranked |

## Phases

**docs/implementation-instructions.txt runs once per feature / sub-part, not once for this plan** (user, 2026-12-08):
every item and sub-item below (e.g. S2's incremental mel, S2's decoder, S8's encoder window cache) gets its own full
cycle: research online -> plan -> verify against code -> implement + tests -> re-read -> run tests -> doc sweep
(diaries, details doc, Qwen-ASR docs, todo.md + todo.json, worklog). Estimates are wall time.

| phase | content | exit criteria | estimate |
|---|---|---|---|
| **S0 plan** | this doc, research reports, the details doc's "Audio input models" section, todo.md + todo.json. Research online: done (4 passes above). | plan verified against the code; todo lists in sync | 3 h (done 2026-12-08) |
| **S1 reference artifacts** | Pin `qwen-asr` + transformers versions. `models/qwen3_asr/pipeline_reference.py`: offline (exists: reference.py, check #213) + the streaming algorithm port (`stream_reference(pcm, chunk_s, unfixed_chunks, unfixed_tokens, max_new)` -> per-update ids / text). Goldens in `tests/data/audio/qwen3_asr/`: offline ids per scenario clip + context / auto-lang variants; streaming update traces for 3 clips x 2 chunk sizes. Research online: qwen_asr `qwen3_asr.py` streaming code + `demo_streaming.py`, vLLM `qwen3_asr_realtime.py`, HF transformers qwen3_asr processor (context / language), issue #213. | the streaming port reproduces vLLM's algorithm on paper line by line (review); the reference reproduces itself; goldens carry manifests | 4 h |
| **S2 generic audio front end** | `include/lokinfer/audio/` (from `lk::speech` audio.h): `AudioSpec` JSON schema (frontend.md), `FeatureExtractor` (log-mel now; Kaldi fbank / raw stubs with tests later), `Resampler` with streaming `push()`, `IncrementalLogMel` (raw cache + lazy max clamp), ExtAudioFile decoder (m4a / mp3 / flac / wav). Research online: HF WhisperFeatureExtractor / Qwen3ASR extractor, NeMo FilterbankFeatures, kaldi-native-fbank, ExtAudioFile docs + forum issues, streaming resampler designs (speexdsp, soxr ideas). | mel = HF <= 3e-5 on all clips; incremental mel == batch mel bit-exact at every chunk split; decoder = ffmpeg PCM; unit tests on the phone too | 6 h |
| **S3 pipeline integration (Mac)** | text layer: prompt segments + `MediaEncoder` (encoder graph per window, splice embeddings at the placeholders), `inputs.audio` in the manifest, Qwen3-ASR folder export update, prompt builder from the chat template (context = system message, forced language suffix), output parsing (`transcription_only` + repetition fix) as a model-folder post-processor. `SpeechToText` re-based on it (same API). Research online: vLLM multimodal processor / placeholder ranges, llama.cpp mtmd chunk API (ideas), HF Qwen3ASR processor template. | all offline goldens: ids == reference (near-tie rule); old `test_speech_*` suites green unchanged; no speed regression vs today (A/B on clip-2s / 30s / 5min) | 10 h |
| **S4 CLI + iPhone on-device** | `lokinfer-transcribe` (`--model`, `--audio FILE|-`, `--context`, `--language`, `--max-new-tokens`, `--device`, `--format txt|json`, `--dump-stats`, `--verbose`, `--live`, E2E knobs); remote: `GENERATE` with an audio payload (blob) so the whole pipeline runs on the phone, device stamps; Python bindings. Research online: whisper.cpp / transcribe.cpp / mlx-audio CLI flags, our lokinfer-decode stats section. | CLI tests; iPhone offline goldens on device (ids == reference); no weights twice | 6 h |
| **S5 correctness breadth + automatic native E2E test** | Unit / small / E2E tests (tests section below). Replace docs/qwen-asr-e2e-test.md's hybrid with `tests/e2e/qwen_asr/` native mode: Mac and iPhone both run the full lokinfer pipeline; inputs: the 50 Kokoro TTS texts, LibriSpeech clips of every scenario length, edge clips, the user's recordings (optional, private), context prompts on a subset; automatic compare (agreement vs Python ref, accuracy vs the original text) only, no manual page needed. Break-it-on-purpose for every gate. Research online: Open ASR Leaderboard normalizer + eval scripts, vLLM / transformers ASR tests, how engines test streaming (whisper_streaming, WhisperLive tests). | all gates green on both devices, each with a recorded injected-fault failure; the old hybrid steps retired in the doc (the user edits the full-test .txt) | 8 h |
| **S6 configuration** | knobs: chunk size / unfixed chunks / unfixed tokens, max_new rule, pass split seconds, mel device, encoder window batching, pipeline depth; per-device defaults in `models/qwen3_asr/e2e_options.json`; bench mode rejects lossy knobs. Research online: the details doc config section, qwen-asr / vLLM option names. | config tests | 2 h |
| **S7 benchmarking** | E2E scenarios (above) on perf/e2e.html (same page; audio columns appear for audio cards); worker protocol extended (`audio` instead of `messages`; `live` scenarios: push schedule + per-update stamps); adapters for every engine in the table, each verified (ids + same weights) before timing; component benches (front end vs HF / librosa / torchaudio, resampler, detokenizer). Research online: each engine's API + timing hooks (engines.md), AIPerf / vLLM audio bench code. | every card filled; wall time of a full sweep recorded | 10 h |
| **S8 real-time** | `lk::audio::StreamingTranscriber` (push / results final + volatile / finish / cancel), the reference algorithm, then exactness-preserving reuse one lever at a time (incremental mel -> encoder window cache -> KV prefix reuse -> tail-only prefill -> pipelined decode), each A/B'd and checked update by update vs the S1 traces; `lokinfer-transcribe --live` (file at 1x, stdin, mic on macOS); streaming on the phone (remote `STREAM_PUSH` / results). Research online before each lever: streaming.md sources + a fresh pass on that lever (encoder caching in NeMo / Voxtral realtime, vLLM realtime anchor requests, prefix-cache invalidation). | live goldens identical on Mac + iPhone; every update under the chunk duration on both devices for live-2min | 12 h |
| **S9 VoiceDictation in lokinfer** | `apps/voice-dictation/` (SwiftPM, macOS 26): port the app file by file (state machine, recorder, panel, paste, player, take store, retention, hotkeys, self-test) with `Transcriber` re-based on `StreamingTranscriber` (final + volatile -> TranscriptAssembler), model preload at launch, finalize timeout kept; build script; spec doc `docs/voice-dictation.md`. Research online at each sub-step: Swift 6.2 C++ interop with CMake static libs, AVAudioEngine tap latency / RemoteIO, the original's gotchas (signing, KeyboardShortcuts, MainActor isolation). | `swift test` green; the self-test passes; user-confirmed on the real machine (dictation into VS Code, paste, replay); latency measured (stop -> paste) | 10 h |
| **S10 L1 kernels at every E2E shape** | Shape list derived from the scenarios (offline + live): encoder conv / GEMMs / window attention per clip length, prefill rows (audio tokens + prompt + context) per scenario incl. ctx-long, streaming tail prefills on a cached KV (rows ~100-250 at positions up to 2 min), decode positions up to prefill + n_out; raced vs llama.cpp / MLX / transcribe.cpp kernels (measured, never included). Research online before each kernel change (kernel diaries list the sources). | L1 scorecard: lokinfer ahead on every shape (tie only at a proven ceiling) on each device | open-ended (main effort) |
| **S11 L2 forward pass at every shape** | encoder pass, prefill chunk, decode step, streaming update at every scenario shape vs the references' forward passes. Research online first. | L2 scorecard N / N on each device | open-ended |
| **S12 L3 E2E + beat ourselves** | record E2E (offline + live) on both devices; slow cell -> its shapes back to S10; pipeline levers (overlap front end / encoder / prefill, encoder windows as one batch, the long-audio next-pass overlap, warm KV, GPU argmax for token 0, command-buffer replay); ladder table; then keep improving vs our own best. Research online before each lever. | perf/e2e.html: lokinfer #1 on every Qwen3-ASR card, every scenario, clear margin; ladder recorded | open-ended |
| **S13 doc sweep + usual tests** (user 2026-12-12: no release, no tag, no full-test procedure) | default-tier tests on both devices, docs (details doc audio section complete, speech-to-text.md, qwen3-asr.md, correctness-testing.md, benchmarking.md, voice-dictation.md), diaries, this plan closed; tell english-practice how to switch (app + library). | step 7 of implementation-instructions; the user confirms | 3 h |

Order: S1 -> S2 -> S3 -> S4 -> S5 -> S6 -> S7 (correct + measured on both devices) -> S8 (real time correct) -> S9 (app)
-> S10 -> S11 -> S12 (levels in order; real-time shapes are part of every level) -> S13. Easy wins (the guide's step 2)
happen inside S8 / S12 only after S7 has baseline rows. The app (S9) comes before the perf levels because it is a
user-facing deliverable that only needs correctness; its latency improves for free as S10-S12 land.

## S3 design (2026-12-08; research: research-asr-e2e/s3-pipeline.md)

Facts from our code: the Qwen3-ASR `generate` graph already takes (ids, audio rows f16[A, 2048], pos, kv) and splices
the rows into the `<|audio_pad|>` ids in order inside the graph; its pipelined `decode` graph is (token, pos, kv) ->
token, the same contract as lk::text's `decode.gpu`. So the text layer needs a media-rows input, not a new graph kind.

1. Manifest (`lokinfer-text/1`, backward compatible): `inputs.audio` = AudioSpec JSON (S2) + `placeholder_id`
   (the pad id the template emits once per audio) + `encoder` (graph name); a graph entry may list `inputs`
   (default `["ids", "pos", "kv"]`; Qwen3-ASR prefill: `["ids", "media", "pos", "kv"]`); `post_process`
   (`"qwen3_asr"`: transcription parsing + repetition fix) applied to the result text, the raw text kept.
2. Request: `GenerateRequest.media` = audio items (PCM any rate / channels, or precomputed features), in prompt order;
   chat content parts `{"type": "audio"}` render through the model's own chat template (one placeholder each);
   `assistantPrefix` (text after the generation prompt: Qwen3-ASR's `language English<asr_text>`).
3. Tokenize, then expand placeholder k to N_k copies (AudioSpec token formula on the frame count: known before the
   encoder runs, so the KV capacity check and the prompt length are exact before any GPU work).
4. MediaEncoder stage: front end (resample + log-mel, S2) -> encoder graph -> rows on the GPU (the features written
   into a shared MTLBuffer); encoder outputs cached per session by media hash (S8 reuses it per window).
5. Prefix cache: kvIds plus a parallel media key per position (0 for text, hash for audio rows): the LCP compares
   both, so the same pad ids with different audio never reuse K/V.
6. Chunked prefill: each chunk gets the rows its pad ids take (k0..k1), as SpeechToText does today; the sampled path
   and prefill_kv pass a dummy 1-row media input when the graph lists `media`.
6b. Checks (vLLM / HF raise on these): N == 0 rejected (too short); encoder rows == sum N before the prefill.
6c. Positions are plain 1-D (Qwen3-ASR's mrope rows are identical); the audio span is causal in the LM, so any chunk
   split is valid. Media prefix reuse only for whole spans with the same hash (vLLM #51374 class of bug otherwise).
7. Stamps: `frontEnd`, `encoded` between `tokenized` and `prefillDone` (TTFT still from submit).
8. SpeechToText keeps its API and becomes a client of lk::text (quiet-point passes, max_new rule, callbacks).
9. Export: models/qwen3_asr/export_text.py (lokinfer-text/1 folder, HF chat template + tokenizer, the same graphs).

## Tests (follow the details doc "General guidelines for writing tests")

- **Unit** (`tests/unit/test_audio_*.cpp`, Catch2, also on the phone): spec parsing, window / filterbank vs closed
  form, resampler push == one-shot, incremental mel == batch, ExtAudioFile decode, prompt segment builder, placeholder
  counts (`N_a` formula on every edge length), streaming state machine (prefix rollback incl. the UTF-8 cut rule,
  final / volatile split), output parsing.
- **Small correctness** (`tests/python/test_audio_*.py`): mel vs HF on every clip, encoder windows cached == recomputed,
  one short offline clip ids == golden, one short live trace == golden, context / auto-language prompts == the HF
  processor's ids.
- **E2E** (slow / long tiers + `tests/e2e/qwen_asr/` native): every scenario clip offline (ids == reference, near-tie
  rule), live traces on 3 clips x 2 chunk sizes, the 50 TTS texts + recordings (agreement + accuracy gates of today's
  test), Mac and iPhone; equivalent paths give the same ids (one pass vs split, cached vs uncached streaming, pipelined
  vs synchronous decode).

## Status

| item | state | notes |
|---|---|---|
| S0 | done | 2026-12-08: research (4 reports), this plan, details doc "Audio input models", todo items |
| S1 | done (2026-12-08) | models/qwen3_asr/pipeline_reference.py (offline with context / language; qwen-asr 0.0.6 streaming loop ported line for line); goldens tests/data/audio/qwen3_asr/ (4 offline variants, 8 streaming traces: s10 / s30 / s111 x 2 s (2, 5) and 1 s (4, 5), + s10 auto-lang and context; 1.7 MB, manifest); tests/python/test_audio_reference.py (8, no model); self-check: reruns identical, default request == the existing s10 golden. Short context = 76 tokens, long = 1018. The tts-dictation clip's golden moves to S7 (scenario audio) |
| S2 | done (2026-12-08) | include/lokinfer/audio/ (lk::audio): AudioSpec JSON (unknown keys fail), MelSpec knobs (6 recipes vs transformers), StreamingLogMel + ResamplerStream == batch bit for bit on Mac and iPhone (mel GEMMs in 64-frame blocks aligned to absolute frames: the iPhone's sgemm row bits depend on M), readAudioFile (ExtAudioFile; mp3 LAME delay trim) vs ffmpeg. Shared MTLBuffer moved to S3. Tests: tests/unit/test_audio.cpp, tests/python/test_audio_frontend.py. scripts/ios_test.sh now reads the device JUnit report |
| S3 | done (2026-12-08) | audio through lk::text: manifest inputs.audio / inputs.audio_encoder / per-graph inputs / post_process; chat parts {"type": "audio"} rendered by the model's template (== HF), placeholders expanded before the encoder, rows per prefill chunk, media-keyed prefix reuse, encoder cache; Qwen3-ASR folder = lokinfer-text/1 (export + ModelStore identical); post_process qwen3_asr (== HF parser, fuzz); SpeechToText = client of lk::text (GPU). Gates: every S1 offline golden + every clip golden 2 s - 20 min exact or near-tie; test_speech_* unchanged; A/B s2 / s30 / s300 neutral (+0.2 % s300). Research: research-asr-e2e/s3-pipeline.md |
| S4 | done (2026-12-08) | tools/lokinfer_transcribe.cpp (any audio format / stdin, --language auto, --context / --context-file, txt / json / verbose_json, --stats-json TTFT / TPOT / RTFx, exit 0/1/2/130); SpeechToText language auto / forced names; remote GENERATE with audio blobs ("text_media") + RemoteDevice.generate(audio=...). Gates: test_transcribe_cli 10/10; test_remote_audio 11/11 on lokinfer-serve AND on the iPhone (whole pipeline in LokiHost); no weights twice (GPU +4.1 GB, footprint +3 MB). `--live` moved to S8. Research: research-asr-e2e/s4-transcribe-cli.md |
| S5 | done (2026-12-08) | tests/e2e/qwen_asr native + automatic (run_all.py; 75 requests: 50 TTS, LibriSpeech 2 s - 5 min, edge clips, context / auto-lang variants; iPhone = the whole pipeline in LokiHost; new gates ids (near-tie rule) + language); run 2026-12-08-s5 PASS (Mac 74 equal + 1 near-tie, iPhone 75 equal, WER vs reference 0); every gate broken on purpose (--inject, test_qwen_asr_e2e_compare.py); equivalent paths (split == segments, cache paths == fresh). Streaming parts moved to S8. Research: research-asr-e2e/s5-tests.md |
| S6 | done (2026-12-08) | ASR knobs in the E2E registry (asr.*, media.cache; ctx.size / decode.pipeline_depth now reach SpeechToText), models/qwen3_asr/e2e_options.json per device with _why lines + model-declared bench constraints ("_bench_forced": to EOS, encoder cache off), lokinfer-transcribe on E2EConfig (--config / env / flags / --opt / --print-config / --mode bench, hash in --stats-json), Python binding args. Streaming knobs -> S8. Tests: test_transcribe_config.py 17 |
| S7 | done (2026-12-09) | audio scenarios on perf/e2e.html, all engines, Mac + iPhone |
| S8 | done | real-time STT: reference algorithm, exact reuse |
| S9 | done (2026-12-09) | VoiceDictation app in lokinfer (macOS), user-confirmed |
| S10 | done (Mac 2026-12-10, iPhone 2026-12-11) | Mac L1 792 / 792 cells won vs MLX (qwen3-asr-mac-l1-scorecard.md); iPhone 765 / 775 won vs MLX Swift, min 0.94 / avg 1.33 / max 3.57x, closed by the user ('good enough'; qwen3-asr-iphone-l1-scorecard.md) |
| S11 | done (Mac 2026-12-10, iPhone 2026-12-12) | iPhone L2 38 / 38 won vs the fastest ref per shape (min / avg / max 1.004 / 1.19 / 2.11x; perf/l2/qwen3asr-iphone-l2.jsonl). Mac L2 42 / 42 sampled forward-pass shapes won (min / avg / max 1.005 / 1.27 / 2.56x); cb-idle item: big rows span = kernel sum (no runtime idle) |
| S12 | done (Mac 2026-12-10, iPhone 2026-12-12; ladder closed by the user 2026-12-10: good enough) | iPhone perf/e2e.html 11 / 11 cards #1 (TTFT 1.56-2.88x, TPOT 1.15-1.20x; session 2026-12-12T19-37-40). Mac perf/e2e.html 12 / 12 cards #1 (TTFT 1.06-1.56x, TPOT 1.06-1.25x; clip-20min = the 12-08 cool-Mac session for every engine: today's Mac throttles on long runs) |
| S13 | doing (2026-12-12) | default-tier tests Mac + iPhone, doc sweep; no release / tag (user) |

## Ladder (S12): one row per rung

| rung | lever | device | scenario | protocol | before -> after | gate | artifact |
|---|---|---|---|---|---|---|---|
