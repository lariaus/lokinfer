# S7 benchmarking: per-adapter research and decisions (2026-12-08)

Starting point: [engines.md](engines.md) (ranking), [metrics.md](metrics.md) (protocol). One pass per adapter, before
its code (user rule: research at every step).

## Mac reference set: 5 engines (user decision 2026-12-09)

Ranked on the Mac GPU: mlx-qwen3-asr, mlx-audio, transcribe.cpp, llama.cpp, mlx-audio-swift. Analysis of the recorded
cells (22 TTFT / TPOT cells, 2026-12-09): the best reference per cell was mlx-audio 9 (TPOT), mlx-qwen3-asr 6 (short-clip
TTFT), transcribe.cpp 3, llama.cpp 2 (ctx-* TPOT: mlx-audio cannot run the context scenarios), mlx-audio-swift 1
(clip-20min TTFT 14.2 s vs 19.7 s for the next one; transcribe.cpp stops at 17.6 s), transformers 1 (clip-5min TTFT,
a 0.6 % tie with mlx-audio-swift), CrispASR 0. Top 3 only would loosen the bar by 38 % (clip-20min TTFT), 9 %
(clip-5min) and 2-3 % (ctx TPOT). Dropped from the page: transformers (stays the correctness reference: goldens, S5
tests) and CrispASR (never best, slowest). Their adapters stay in bench/e2e/workers for spot checks; their 20 Mac rows
were removed from perf/e2e-results.json (raw files kept). iPhone keeps all 3 (each is the best reference somewhere).

## Protocol (all engines)

- Input: the scenario's raw 16 kHz mono f32 PCM file, read before the request (untimed). Each engine runs its own
  front end (mel), encoder, prefill and decode inside the timed span; forced English (`language English<asr_text>`
  assistant prefix) except auto-lang; context = the system turn.
- Cold requests to EOS (no prefix / encoder cache), greedy. Gates before timing: prompt ids == the scenario's
  (audio rows as `<|audio_pad|>`), output ids == the reference or first different at a reference near-tie (< 0.05).
- Metrics: TTFT (submit -> first non-empty text), TPOT, time to final (submit -> done), RTFx, stage times where the
  engine exposes them (front_end / encoder / prefill).

## transformers (MPS f16)

- transformers >= 5.13 native Qwen3-ASR (`-hf` checkpoint): per-window encoder attention (the reference semantics;
  official qwen-asr skips the window mask on sdpa / eager, QwenLM/Qwen3-ASR#213). TextStreamer subclass stamps the
  first / last non-empty text; processor inside the timed span.
- Smoke 2026-12-08: ids gates pass on clip-2s / clip-10s / ctx-short / auto-lang.

## llama.cpp mtmd (b13039, in-process)

- Online pass 2026-12-08: no open Qwen3-ASR + Metal perf issue found (closest: #22582 mtmd encode slow in
  llama-server for a vision model, BF16 mmproj on CPU: we use an F16 mmproj with use_gpu). Source read at the pin:
  `tools/mtmd/mtmd.cpp` (PROJECTOR_TYPE_QWEN3A wraps the audio in `<|audio_start|>` / `<|audio_end|>`, one span,
  qwen3a preprocessor = mel), `mtmd-helper.cpp` mtmd_helper_eval_chunk_single (text decode / encode + decode_image_chunk).
- Worker (bench/e2e/workers/llamacpp/worker.cpp): prompt text = the model template's ChatML with mtmd's media marker
  (the HF template renders audio only for list content, so the worker renders the same string; the ids gate checks
  it), mtmd_bitmap_init_from_audio -> mtmd_tokenize -> per chunk text decode or encode + decode_image_chunk ->
  greedy to EOS. Stages summed over chunks (one encode + prefill per 8 s window in llama.cpp).
- Weights: F16 GGUF + F16 mmproj converted from the bf16 HF checkpoint 2026-11-05 (matmul weights F16, norms F32).

## transcribe.cpp (research pass 2026-12-08, main fcdf11c)

- C API (include/transcribe.h): transcribe_model_load_file -> transcribe_session_init -> transcribe_run(sess, pcm, n,
  &rp) with rp.language "en" (-> `language English<asr_text>` tokens, model.cpp:503) and rp.prompt (system turn);
  transcribe_get_timings: mel_ms (CPU), encode_ms, decode_ms (incl. prefill). No per-token callback for qwen3_asr and
  no token ids (transcribe_n_tokens = 0): exact ids + per-token stamps need a patch of the greedy loop
  (src/arch/qwen3_asr/model.cpp ~1055-1097) in our pinned checkout.
- **Encoder = full unmasked attention over the whole clip** (encoder.h:8-38, not configurable): a different function
  from the reference on clips > 8 s, so the ids gate can reject it there (<= 8 s it is equivalent). Decision: run it,
  record only gate-passing rows; a rejected scenario is listed with the reason (never silently timed).
- Decode: EOS / repetition guard / ~12 tokens per audio second budget (issue #239); flash attention on; step graph KV
  width rounded to a power of 2 (>= 1024); no pipelining (PR #288 closed). Weights: handy-computer/Qwen3-ASR-1.7B-gguf
  F16 (converter writes BF16 only).

## mlx-qwen3-asr (research pass 2026-12-08, v0.4.4 41878a1)

- `Session("Qwen/Qwen3-ASR-1.7B", dtype=mx.float16)`; `transcribe()` returns text only -> the worker mirrors
  transcribe.py:566-612: compute_features (GPU mx.fft.rfft) -> audio_tower (eval) -> tokenizer.build_prompt_tokens(
  n_audio, language, context) -> model.prefill -> model.step greedy until 151643 / 151645 (generate.py:31).
- Encoder windowed (8 s block mask, per-segment at >= 20 windows): reference semantics. fp16 (bf16 ~3x slower on
  M5, PR #33). PR #32 (open) adds mx.async_eval pipelining (1.12x): applied in the worker as the engine's best
  available setting only if ids stay equal (documented as a knob).
- Gate run 2026-12-08: prompt ids and output ids pass on clip-2s, clip-10s, ctx-short, auto-lang and tts-dictation
  (17.6 s, so > 8 s: full attention stayed within the near-tie rule there). Longer clips decide per scenario.

## mlx-audio-swift (pinned 927d4e3, research = source read of the pin + engines.md 3.6)

- `Qwen3ASRModel.generate` -> `generateSingleChunk` (private, text only): preprocessAudio (MLXAudioCore
  computeMelSpectrogram, MLX rfft on the GPU) -> buildPrompt (ChatML string -> tokenizer) -> getAudioFeatures (eval)
  -> mergeAudioFeatures -> chunked prefill (2048, eval + Memory.clearCache between chunks) -> greedy loop with
  asyncEval pipelining, EOS 151645 / 151643, 24-token repetition backstop. Default chunkDuration 1200 s (long audio
  is pathological there, issue #249: a 20-min clip is one chunk; the worker keeps the library default = one chunk,
  same as the other engines' single request).
- Worker: harness <baselines>/qwen3asr-mlx-swift App/E2EWorker.swift (`MlxQwen3AsrMac --worker <model_dir>`), the
  same steps with stamps; weights = the f16 safetensors already used for the component baselines (same values as
  lokinfer), tokenizer via AutoTokenizer (as fromPretrained). iPhone rows: the same code in the harness app (next).

- iPhone (2026-12-08): the first clip-2min run died with SIGKILL and no crash / jetsam report (device
  systemCrashLogs). Mac footprint of the same request: 7.9 GB peak (MLX keeps its buffer cache up to the memory
  limit by default). Knob cache_mb -> Memory.cacheLimit; 512 MB = the value mlx-audio-swift's own iOS example app
  sets (Examples/VoicesApp/.../TTSViewModel.swift): 5.2 GB peak, same TTFT / TPOT (clip-2min 1084 vs 1100 ms /
  14.1 vs 14.2 ms). Applied on iphone-gpu only (mlx-audio-swift.knobs.json).

## mlx-audio (Python, 0.6.4)

- `Qwen3ASRModel.stream_generate` (yields tokens only, drops EOS): WhisperFeatureExtractor mel (numpy, CPU) ->
  _build_prompt -> get_audio_features -> _build_inputs_embeds -> mlx_audio.lm.generate.generate_step (prefill 2048).
  The worker mirrors it with stamps; generate_step needs the inner Qwen3ASRModel (load_model returns a wrapper whose
  `__call__(*args, **kwargs)` fails generate_step's input_embeddings signature check).
- Context: `system_prompt` is rendered as "{context}\n" (one newline more than the reference): the ids gate rejects
  ctx-short / ctx-long for this engine (listed, never timed).

## CrispASR (research pass 2026-12-08, main)

- No one-call transcription for Qwen3-ASR (`qwen3_asr_transcribe()` is a stub, src/qwen3_asr.cpp:1680); the CLI
  adapter drives the building blocks (examples/cli/crispasr_backend_qwen3.cpp:163-450): init_from_file ->
  compute_mel (host) -> run_encoder -> tokenize + splice -> embed_tokens -> kv_init / kv_reset -> run_llm_kv (prefill,
  then one call per step; full-vocab F32 logits copied to the host every step).
- Encoder (crisp_audio/src/audio_tower.cpp): **full attention by default**; CRISP_AUDIO_WINDOWED_ATTN=1 gives the
  reference 8 s windows. LLM: flash attention + F16 KV always. Prompt (src/core/qwen3_prompt.h:18-38) == the
  reference ChatML. CLI chunks at 30 s unless --chunk-seconds 0. F16: HF cstr/qwen3-asr-1.7b-GGUF.
- Decision: worker = the CLI adapter's sequence in-process, windowed attention (reference semantics) as its knob.
- Built (2026-12-08): the codeload tarball has no submodules: ggml (CrispStrobe/ggml 1c9bc99) and
  third_party/c2pa-audio (e40329b) fetched at the commits main pins (LOKINFER_PIN.txt); only the static `qwen3_asr`
  target (+ crispasr-core, crisp_audio, ggml) with -DGGML_METAL=ON. The C API is enough (prompt ids = our own
  tokenize call, stamps between the calls): no patch. bench/e2e/workers/crispasr/ (worker.cpp, build.sh, run.sh).
- Gate: all 5 smoke scenarios pass with the default full-attention encoder. Smoke: TPOT 17-27 ms, growing with the
  output length (every step copies 152k F32 logits to the host and runs a host argmax + softmax), TTFT 72-217 ms.

## iPhone adapters (decided 2026-12-08 21:58)

- llama.cpp: the libmtmd audio path in <baselines>/llamacpp-e2e-ios (core/e2e_llama.cpp audio branch = the Mac worker's
  mtmd sequence), same pinned llama.cpp-e2e tree as the Mac rows (LLAMA_BUILD_MTMD=ON static iOS libs), F16 GGUF +
  F16 mmproj, knob n_ctx 6656.
- transcribe.cpp: officially supports iOS 16+ (bindings/swift Package.swift; scripts/ci/build_xcframework.sh builds the
  iOS slice; release v0.3.0 ships TranscribeCpp.xcframework). Harness <baselines>/transcribecpp-e2e-ios
  (core/e2e_transcribe.cpp: the Mac worker's transcribe_run request in the plan protocol; static libs of the same
  pinned, trace-patched checkout with that script's iOS flags; every archive -force_load'ed as that script does).
  Scenarios <= 17.6 s only (the full-attention encoder fails the ids gate on longer clips on the Mac too).
- CrispASR: Mac only. Its repository has no iOS build (CMake desktop builds; only a third-party Dart wrapper claims
  iOS), and on the Mac it is the slowest engine (TPOT ~100 ms at clip-2min: a host copy + argmax of 152k F32 logits
  per step).

## Core AI

- apple/coreai-models: speech = Whisper + Parakeet only; Qwen3 entries are text LLMs (1.7B 6-bit). The only Core AI
  Qwen3-ASR-1.7B port (john-rocky/coreai-model-zoo, coreai-kit KitTranscriber) has an int8 decoder and a 30 s cap:
  not f16 -> no Core AI row (not lossless; noted, not benchmarked).

## Memory column (2026-12-08)

- Research: WWDC22 session 10106 (phys_footprint = the Apple-platform memory metric; includes GPU objects on Apple
  silicon; peak = ri_lifetime_max_phys_footprint via proc_pid_rusage), xnu tests/phys_footprint_interval_max.c
  (per-interval peak needs the private proc_reset_footprint_interval), the openquack Mac whisper bench (peak RSS
  sampled at 100 ms), soniqo's Qwen3-ASR vs Whisper page (RTF + peak RSS per engine).
- Decision: bench/e2e/footprint.py, orchestrator-side 100 ms sampler of the worker process tree (no worker changes,
  same method for every engine). Two numbers per timed run, max over the runs in the row: peak_footprint_mb (what
  iOS enforces) and peak_resident_mb (counts weights mapped from the file, which lokinfer uses and phys_footprint
  does not count). iPhone rows: not yet (needs the device-side value in LokiHost / the harness).

## Long-clip gate results (2026-12-08)

- transcribe.cpp: full attention (its design; no window option in its API), ids diverge from clip-30s (index 48,
  margin 0.21) and clip-2min (index 159, margin 7.4): recorded only on the scenarios up to 17.6 s.
- CrispASR: same divergence with its default; knob windowed_attn (CRISP_AUDIO_WINDOWED_ATTN=1) passes everything
  through clip-2min -> the Mac default. Its decode slows with the context (TPOT 17 ms at clip-2s, 36 ms at clip-30s,
  101 ms at clip-2min; final 42.8 s for 112 s of audio): clip-20min (3969 tokens) would take > 15 min per run, so its
  session skips clip-20min.

## Apple SpeechAnalyzer live rows (research 2026-12-08, information only)

- WWDC25 session 277 (SpeechAnalyzer): input and results are decoupled async sequences (feed audio in one task,
  read results in another); volatile results are opt-in rough guesses refined as audio arrives, finals never replace
  earlier finals. Apple developer forums thread 794720: finalization ~2.1 s after speech in one voice pipeline;
  prepareToAnalyze lowers the average first-result delay (1.45 s vs 2.2 s, large variance 0.05-3 s); feeding 16 kHz
  mono instead of 48 kHz reportedly saves ~200 ms (anecdotal). No published controlled benchmark.
- Plan: rows after S8's live scenarios exist (same push schedule, per-update stamps: first volatile, each final,
  last final after the end of audio), prepareToAnalyze called untimed, 16 kHz input via bestAvailableAudioFormat
  conversion untimed; a different model, so never ranked (plan table: "for information").
