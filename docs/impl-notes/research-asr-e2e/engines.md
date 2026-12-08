# Qwen3-ASR inference engines on Apple Silicon (Mac GPU / iPhone GPU) — competitor survey

Date: 2026-12-08. Method: source code reads of each repo's `main`/`master` plus GitHub issues/PRs (3 parallel research passes, llama.cpp mel path re-verified by hand).
Speed numbers are the authors' own unless marked; none were measured here.

## 1. Summary table

| # | Engine | Lang / backend | 1.7B unquantized | Mac GPU | iPhone GPU | Streaming (real) | Context prompt | Mel on | Encoder windowing | Timing output |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **transcribe.cpp** (handy-computer) | C++ / ggml Metal | F16 + BF16 GGUF | yes | xcframework (ios arm64 + Metal), Swift bindings | no | yes | CPU (custom mixed-radix FFT, threaded) | **full attention over whole clip** (not 8 s windows); utterance batching `--batch` | mel_ms / encode_ms / decode_ms JSON |
| 2 | **llama.cpp mtmd** (`qwen3a`) | C++ / ggml Metal | BF16 GGUF (F16 via convert) | yes | xcframework with `LLAMA_BUILD_MTMD=ON` | no | yes (`-p`, system turn) | **ggml graph (DFT-as-matmul) on backend scheduler -> likely Metal** | 800-frame windows, one encode + prefill call per window (not batched) | per-window encode ms + `llama_perf` prompt/eval tok/s |
| 3 | **CrispASR** | C++ / ggml Metal | F16 GGUF | yes | `build-ios.sh` xcframework + Metal | yes (`--stream/--mic/--live`) | yes | CPU (recursive FFT, 25-pt DFT leaf) | whole clip in one graph, N x N block-diag mask, cached graph | `-v` per-stage; `CRISPASR_METAL_PROFILE=1` |
| 4 | **mlx-qwen3-asr** (moona3k) | Python / MLX | fp16/bf16 from original HF repo | yes | no | yes (re-decode + prefix rollback, 2 s chunks) | yes `--context` | **MLX GPU** (`mx.fft.rfft`) | dense mask <20 windows, per-window segments >=20 | latency + RTF (`scripts/benchmark_asr.py`) |
| 5 | **mlx-audio** (Blaizzy / Neywa-Labs) | Python / MLX | bf16 (`mlx-community/Qwen3-ASR-1.7B-bf16`) | yes | no | token stream only (offline pass) | `system_prompt=` (CLI `--context` silently dropped) | CPU (HF WhisperFeatureExtractor numpy) | conv stem batched; dense O(L^2) block mask | prompt_tps/generation_tps (both divided by total time - misleading) |
| 6 | **mlx-audio-swift** | Swift / MLX | bf16 | yes | **yes (iOS 17, MLX Metal)** | yes (incremental mel + 8 s window encoder) | yes `context:` | **MLX GPU** rfft | **windows grouped by length, batched `[B,win,d]` up to 256, no mask** | promptTps/generationTps over total time |
| 7 | HF transformers >= 5.13 (`Qwen3ASR*`, `-hf` checkpoints) | Python / PyTorch MPS | bf16 | probably (MPS untested upstream) | no | no | yes | torch.stft, `device=` arg (can be MPS) | per-window loop (correct) | none built in |
| 8 | official `qwen-asr` (QwenLM) | Python / transformers or vLLM | bf16 | MPS probably works, untested | no | vLLM only | yes `context=` | CPU torch.stft | **bug #213: window mask not applied on sdpa/eager (all Mac)** | none |
| 9 | vllm-metal | Python / MLX or PyTorch-MPS | 0.6B tested only | yes | no | `/v1/realtime` (upstream) | yes | - | - | server metrics |
| 10 | speech-swift (soniqo) | Swift / MLX + CoreML | **no** (4/5/8-bit only for ASR) | yes | yes (quantized; CoreML 0.6B INT8 ANE) | VAD-segmented | yes | CPU Accelerate (DFT as vDSP_mmul) | dense block mask | time + RTF |
| 11 | audio.cpp (0xShug0) | C++ / ggml | F16 GGUF or safetensors | `--backend metal` | no | yes (`--mode streaming`) | yes `--text` | - | perf_mode batches 2 chunks | `--metrics` wall/RTF |
| 12 | chatllm.cpp (foldl) | C++ / ggml | yes | `-ngl all` | not seen | no | - | CPU, 4 hard-coded threads | full attention | ggml perf |
| 13 | antirez/qwen-asr | C / BLAS | BF16 mmap | **no (CPU only, Metal refused by design)** | no | yes (2 s chunks, rollback) | `--prompt` | CPU DFT tables | 8 s windows, cached in streaming | stderr inference time + xRT |
| 14 | QwenASR (Rust crate `qwen-asr`, huanglizhuo) | Rust / NEON/SME/AMX/Accelerate | yes | CPU only | CPU only (iOS static lib) | yes | no | CPU vDSP | - | `--profile` |
| - | Others (quantized-only, 0.6B-only, Mac-CPU-only, or unsupported) | see section 3 | | | | | | | | |

**Bottom line:** For f16/bf16 1.7B on Mac GPU, the real competitors are transcribe.cpp, llama.cpp mtmd, CrispASR, mlx-qwen3-asr, mlx-audio, mlx-audio-swift (+ PyTorch MPS as a slow baseline). For **iPhone GPU with unquantized 1.7B**, only **mlx-audio-swift** (MLX Metal), **llama.cpp** (xcframework) and **transcribe.cpp / CrispASR** (xcframeworks) are viable; nobody publishes an iPhone Qwen3-ASR number.

## 2. Official model facts (needed to match work for fair comparison)

### Prompt format (qwen_asr source, HF chat_template)
```
<|im_start|>system\n{context}<|im_end|>\n
<|im_start|>user\n<|audio_start|>{<|audio_pad|> x N}<|audio_end|><|im_end|>\n
<|im_start|>assistant\n[language English<asr_text>]      <- appended only when language is forced
```
- Token ids: audio_start 151669, audio_end 151670, audio_pad 151676, `<asr_text>` 151704, EOS `<|im_end|>` 151645 / `<|endoftext|>` 151643.
- Without forced language the model emits `language English<asr_text>...text...`; with forced language it emits text directly (fewer decoded tokens -> compare like with like).
- `transcribe(audio, context="", language=None, return_time_stamps=False)`: `context` = system message text. Greedy; `max_new_tokens` 512 (transformers) / 4096 (vLLM).
- Parsing `parse_asr_output`: `detect_and_fix_repetitions` (threshold 20), split on `<asr_text>`, `language None` = empty audio.

### Audio front end (reference)
- librosa load, channel mean downmix, `librosa.resample` to 16 kHz, peak-normalize only if >1.0.
- WhisperFeatureExtractor: 128 mel, n_fft 400, hop 160, Slaney filterbank, log10, clamp to max-8, (x+4)/4, `padding=True` (pad to batch longest, NOT 30 s), `truncation=False`. Last STFT frame dropped -> n_samples/160 frames. torch.stft runs on CPU in qwen-asr.
- Long audio: split at most every 1200 s (180 s with timestamps), cut at lowest-energy point within +-5 s.

### Audio encoder
- Mel cut into 100-frame (1 s) chunks; 3x Conv2d (k3, s2, 480 ch, GELU), 128 -> 16 freq, linear 7680 -> d_model; sinusoidal positions restart per chunk -> 13 tokens/s.
- Attention block-diagonal over `n_window_infer = 800` frames (8 s, 104 tokens). `conv_chunksize` 500.
- 1.7B: encoder 24 layers d1024 16 heads FFN 4096 -> proj 2048; LLM 28 layers, hidden 2048, 16 q / 8 kv heads, head_dim 128, FFN 6144, tied embeddings, vocab 151936, MRoPE [24,20,20] theta 1e6 (effectively 1-D for audio).
- 0.6B: encoder 18 layers d896 -> 1024; LLM hidden 1024, FFN 3072.
- Note the windowing split among engines: llama.cpp / CrispASR / antirez / mlx-audio-swift / transformers honor 8 s windows; **transcribe.cpp and chatllm.cpp run full attention** (transcribe.cpp claims windowing "scores worse WER"); qwen-asr on sdpa (Mac) accidentally runs full attention (#213). Full attention is O(L^2) but one kernel; windowed is O(L) and batchable.

### Streaming (official)
- vLLM backend only: `chunk_size_sec=2.0`, `unfixed_chunk_num=2`, `unfixed_token_num=5`, `max_new_tokens=32`. Each step re-feeds all audio so far + previous text minus last 5 tokens; no KV reuse, cost grows with length (#199). Streaming WER 1.7B 3.33 vs offline 2.69.

### Qwen3-ForcedAligner-0.6B
- Non-autoregressive, one forward of `model.thinker`; input `<|audio_start|>pads<|audio_end|>` + each word followed by two `<timestamp>` tokens (id 151705). Argmax over 5000 classes x 80 ms per timestamp slot (max 400 s); `fix_timestamp` LIS repair for monotonicity. 180 s chunks, 11 languages. API `Qwen3ForcedAligner.from_pretrained(...).align(audio, text, language)` -> `.text/.start_time/.end_time`. Reported 42.9 ms mean alignment error.
- Implemented also in transformers >= 5.13 (`Qwen3-ForcedAligner-0.6B-hf`), mlx-audio (Python), speech-swift (float decoder). Not in llama.cpp. Only relevant if we benchmark `return_time_stamps=True`.

## 3. Per-engine notes

### 3.1 transcribe.cpp — https://github.com/handy-computer/transcribe.cpp
- Weights: HF `handy-computer/Qwen3-ASR-1.7B-gguf` F16 (4.09 GB, LibriSpeech WER 1.62 %), BF16, Q8_0, Q4-Q6.
- Mel: CPU `src/transcribe-mel.cpp`, fp32 mixed-radix Cooley-Tukey with naive-DFT leaf + sin/cos table, Accelerate for radix-2, threaded STFT.
- Encoder `src/arch/qwen3_asr/encoder.{h,cpp}`: conv subsampler as separate graph over chunk groups (`kConvChunkGroup`), transformer full unmasked attention, optional flash attention; multiple utterances batched on ne[2] with key-padding mask.
- CLI: `transcribe-cli -m Qwen3-ASR-1.7B-F16.gguf x.wav --threads N --backend metal -r <repeat> --prompt "..."`; `--batch --batch-jsonl` emits `mel_ms`, `encode_ms`, `decode_ms`.
- Published (catalog/qwen3-asr-1.7b.json): M4 Max Q8_0 jfk 11 s: mel 3 ms, encode 27 ms, decode 212 ms, total 243 ms (45x RT); 35 s clip 37x; Q4_K_M 53x; plain M4 Q8_0 13x; 0.6B Q8_0 M4 Max 75x. No F16 speed rows published.
- **Strongest published Mac-GPU numbers; benchmark first.**

### 3.2 llama.cpp mtmd — https://github.com/ggml-org/llama.cpp
- Added PR #19441 (merged 2026-04-12, b8769). Early garbage/loop output (#22357) fixed by PR #23073 (ngxson, b9173, 2026-05-15) adding the dedicated `qwen3a` preprocessor. Another research pass also cites later PRs #32697 (tail padding), #33135 (context in system turn), #32571 (language prefix handling) — verify numbers before citing.
- Weights: `ggml-org/Qwen3-ASR-1.7B-GGUF` BF16 + Q8_0 with matching `mmproj`. F16 via `convert_hf_to_gguf.py --outtype f16` (+ `--mmproj`).
- Mel (verified by hand): `mtmd_audio_preprocessor_qwen3a` (`tools/mtmd/mtmd-audio.cpp:604`) reflection-pads 200 samples, drops last frame, Whisper normalization on CPU; the STFT+filterbank+log itself is `mtmd_audio_log_mel` (`tools/mtmd/mtmd-subcontext.cpp:~600-700`): a ggml graph (DFT as matmul with window folded in, `ggml_mul_mat` with filterbank, log) in fixed 2048-frame blocks, run on the mtmd backend scheduler — so likely on Metal. Audio decode/resample via miniaudio.
- Encoder `tools/mtmd/models/qwen3a.cpp`: 100-frame conv chunks batched on ne[3] inside a window; full attention within one 800-frame window; **each 8 s window is a separate encode call and separate prefill** (no cross-window batching).
- CLI: `llama-mtmd-cli -m Qwen3-ASR-1.7B-BF16.gguf --mmproj mmproj-Qwen3-ASR-1.7B-BF16.gguf --audio x.wav -p "<prompt>" -ngl 99 --temp 0`. Also `llama-server` `/v1/audio/transcriptions`.
- Timings: "audio slice encoded in N ms" per window, `llama_perf_context_print` (prompt eval / eval tok/s) -> TTFT derivable.
- No streaming for Qwen3-ASR. Experimental status upstream. No official Apple numbers; asrctl (Zig wrapper, 0.6B Q8_0, M2 Pro) reports 17 s audio in ~1.7 s in-process / ~0.6 s warm server.

### 3.3 CrispASR — https://github.com/CrispStrobe/CrispASR
- Backends `qwen3` (0.6B), `qwen3-1.7b`; F16/Q8_0/Q5_0/Q4_K GGUF. Metal, iOS xcframework (`build-ios.sh`) + SwiftUI example.
- Mel CPU (`src/qwen3_asr.cpp:548-700`), threaded `core_mel`; window and filterbank stored in GGUF.
- Encoder: whole clip in one graph, conv chunks batched on ne[3], additive N x N block-diagonal window mask (`qwen3_asr_build_graph_encoder`); graph cached across same shapes. Decoder: flash attn, optional KV quant, mmap.
- CLI: `crispasr --backend qwen3-1.7b -m model.gguf -f x.wav -t N -fa -v` (no VAD: 30 s chunks, `-ck`). Streaming `--stream/--mic/--live`. Context+hotwords in ChatML prompt.
- No Apple numbers published.

### 3.4 mlx-qwen3-asr (moona3k) — https://github.com/moona3k/mlx-qwen3-asr
- Loads original `Qwen/Qwen3-ASR-1.7B`; `--dtype float16|bfloat16|float32`, default fp16.
- Mel on GPU: `mx.fft.rfft` over `as_strided` frames, cached Hann + filterbank (`audio.py:446-523`); resample via ffmpeg subprocess, native-WAV fast path skips ffmpeg.
- Encoder hybrid (`encoder.py:17`): dense block mask for <20 windows, segmented per-window for >=20 (up to 4.2x faster on long audio). Long audio split by energy at 30 s.
- Decode: preallocated KV cache, fused GQA SDPA, speculative decoding with 0.6B draft (slower in practice), PR #32 `mx.async_eval` pipelining (+1.12x E2E, M5 Ultra). PR #20 fixed bf16/fp16 mixing that promoted to fp32 (15-30 % latency).
- Streaming: `init_streaming(chunk_size_sec=2.0, max_context_sec=30.0)`, reuses encoder output + KV for the stable part; `--streaming`, `--mic`.
- CLI: `mlx-qwen3-asr a.wav --model Qwen/Qwen3-ASR-1.7B --dtype float16 --context "..."`; bench `python scripts/benchmark_asr.py a.wav --model Qwen/Qwen3-ASR-1.7B --warmup-runs 1 --runs 5 --json-output x.json` (mean latency, RTF; no TTFT/tok/s).
- Published M4 Pro fp16: 1.7B 0.36 s on 2.5 s, 0.73 s on 10 s (RTF 0.077), LibriSpeech RTF 0.086-0.091; 0.6B 0.30 s on 10 s.
- **Best MLX Python competitor for unquantized 1.7B.**

### 3.5 mlx-audio (Python) — https://github.com/Blaizzy/mlx-audio (now Neywa-Labs)
- `mlx_audio/stt/models/qwen3_asr/qwen3_asr.py`; bf16 + 4/5/6/8-bit; forced aligner included.
- Mel CPU: HF WhisperFeatureExtractor (numpy). Resampler: Kaiser polyphase matching librosa `kaiser_best` (`mlx_audio/utils.py:646`).
- Encoder: conv stem batched (padded chunks stacked) but attention over one sequence with dense O(L^2) block-diagonal mask built in a Python loop (`_create_block_attention_mask`, l.418).
- Long audio: energy split, default `chunk_duration=1200`; `batch_size>1` batch-decodes chunks of one file. Prefill via mlx-lm `generate_step`, `prefill_step_size=2048`.
- CLI: `python -m mlx_audio.stt.generate --model mlx-community/Qwen3-ASR-1.7B-bf16 --audio a.wav --output-path out --language English --verbose`. Context only via `--gen-kwargs '{"system_prompt":"..."}'` (`--context` silently dropped).
- Reported prompt_tps/generation_tps are divided by total wall time (l.1629-1638) — measure TTFT ourselves. No published Qwen3-ASR speed; QwenASR Rust README measured it at 660 ms for 28 s clip, 0.6B, M5 Pro.

### 3.6 mlx-audio-swift — https://github.com/Blaizzy/mlx-audio-swift (now Neywa-Labs)
- `Sources/MLXAudioSTT/Models/Qwen3ASR/Qwen3ASR.swift`; bf16 + quant; macOS 14 / **iOS 17**.
- Mel on GPU: `MLXFFT.rfft` (`MLXAudioCore/DSP.swift` `computeMelSpectrogram` l.236); resample `AVAudioConverter`.
- **Encoder trick:** conv stem in batches of 128 chunks; encoder windows grouped by length and run as `[B, win, d]` batches (<=256), no mask (l.538-625) — the cleanest implementation of "batch encoder windows". Chunked prefill step 2048.
- Real-time streaming: `Streaming/StreamingInferenceSession.swift`, `StreamingEncoder.swift`, `IncrementalMelSpectrogram.swift` (incremental mel, 800-frame windows encoded once). PR #393 (open) R2T2 stable-prefix.
- CLI: `swift run mlx-audio-swift-stt --model mlx-community/Qwen3-ASR-1.7B-bf16 --audio a.wav --output-path out --language English --chunk-duration 60`. **Default chunkDuration 1200 pathological on long audio** (issue #249: 108 min did not finish; 60 s chunks -> RTF 0.042, M4 Pro, 1.7B 4-bit).
- Timings: promptTps/generationTps over total time; prefillTime hard-coded 0 in stream path.
- **Only engine with a working unquantized-1.7B Qwen3-ASR path on iPhone GPU.**

### 3.7 Hugging Face transformers — https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen3_asr
- PR #43838 merged 2026-06-26, v5.13.0; new checkpoints `Qwen/Qwen3-ASR-1.7B-hf`, `-0.6B-hf`, `Qwen3-ForcedAligner-0.6B-hf`; hotwords/language parsing PR #47111.
- API: `processor.apply_transcription_request(audio, prompt=..., language=...)` -> `model.generate` -> `processor.decode(return_format="parsed"|"transcription_only")`.
- `Qwen3ASRFeatureExtractor` uses torch.stft with `device=` (mel can run on MPS); sdpa/eager runs attention per window (correct, no #213). MPS not officially tested. Use as "PyTorch MPS baseline".

### 3.8 Official qwen-asr — https://github.com/QwenLM/Qwen3-ASR
- Backends transformers (pinned `transformers==4.57.6`, #220) and vLLM. `Qwen3ASRModel.from_pretrained(..., dtype, device_map, max_inference_batch_size, max_new_tokens)`; `.transcribe(audio, context, language, return_time_stamps)`.
- On Mac: `device_map="mps"` plausibly works (rotary special-cases MPS, `modeling_qwen3_asr.py:829`) but untested. Bugs: #213 window mask ignored on sdpa/eager (24.9 % encoder output diff, M4 Pro CPU fp32), #201 `attn_implementation` ignored, #207 mixed-length batch corrupts shorter clip.
- Published speed: only "0.6B: 2000x throughput at concurrency 128" (GPU server, vLLM). Not an Apple reference; at most a correctness reference.

### 3.9 vLLM / vllm-metal — https://github.com/vllm-project/vllm-metal
- Upstream vLLM `qwen3_asr.py`, `/v1/realtime` (`qwen3_asr_realtime.py`, 5 s segments).
- vllm-metal: MLX STT path (`vllm_metal/stt/qwen3_asr/`, one request at a time; #943 always loaded fp16) and PyTorch-MPS path (continuous batching).
- #1326 (M5 Pro, 0.6B bf16): MLX ~30-33 s audio / s at 1 req; MPS 28-31 at 1, 183 at 16 concurrent. 1.7B untested; v0.34.0rc0 removes the config the MLX path imports (in flux). Relevant only for throughput, not single-stream latency.

### 3.10 speech-swift (soniqo, ex qwen3-asr-swift) — https://github.com/soniqo/speech-swift
- ASR MLX path accepts only 4/5/8-bit (`MLXBundleConfiguration.swift:18`) -> **no unquantized 1.7B**. CoreML path `aufklarer/Qwen3-ASR-CoreML` = 0.6B INT8 on ANE (iOS 18). Issue #479: MLX path runs on iPhone 17 Pro, crashes on iOS 27 beta (MLX CPU bf16 kernel).
- Mel trick: exact 400-pt DFT as two batched `vDSP_mmul` with window folded in, vDSP mel matmul, `vvlog10f`. Decode: double-buffered `asyncEval` (~5 %), `transcribeBatch` (+11 %).
- CLI: `audio transcribe a.wav --engine qwen3 --model 1.7B`; `AsrBenchmark` target.
- Published M5 Pro LibriSpeech: 1.7B-8bit RTF 0.033, 0.6B-8bit 0.015, 0.6B-4bit 0.012. Useful as a quantized reference only.

### 3.11 Pure CPU engines (not GPU competitors, but strong baselines)
- **antirez/qwen-asr** https://github.com/antirez/qwen-asr — C, BF16 mmap (encoder weights to F32), NEON/AVX + Accelerate BLAS; CUDA/ROCm paths exist but **no Metal by design**. CPU DFT tables, windowed-sinc resampler. `./qwen_asr -d qwen3-asr-1.7b -i x.wav -S 0 -t N --silent`; `--stream` (2 s, 5-token rollback), `--prompt`, `--past-text`. M3 Max CPU: 1.7B jfk 11 s 2.6 s (4.3x), 45 s clip 5.9 s (7.6x).
- **QwenASR Rust** https://github.com/huanglizhuo/QwenASR (crate `qwen-asr`) — NEON/SME/AMX + vDSP, P/E-core scheduling, iOS static lib (CPU). M5 Pro, 0.6B, 28.16 s clip: 529 ms (53x RT); same table: mlx-audio GPU 660 ms, second-state MLX 1296 ms, antirez 1604 ms. Proof that a good CPU path beats naive GPU ports for 0.6B.

### 3.12 Others checked
- **audio.cpp** https://github.com/0xShug0/audio.cpp — ggml, F16/Q8 GGUF or safetensors, `--backend metal`; `audiocpp_cli --task asr --family qwen3_asr --model M --backend metal --audio x.wav --text "" --metrics` (RTF). Streaming `--mode streaming --request-option audio_chunk_seconds=5`. perf_mode: flash attn, packed QKV / gate-up, F16 KV, 2-chunk batching. No Apple numbers.
- **chatllm.cpp** https://github.com/foldl/chatllm.cpp — ggml Metal (`-ngl all`), 0.6B/1.7B, full-attention encoder, CPU mel with 4 hard-coded threads, ffmpeg decode. `chatllm -m qwen3-asr.bin -p audio.wav -ngl all`. No numbers.
- **second-state/qwen3_asr_rs** https://github.com/second-state/qwen3_asr_rs — Rust on mlx-c; M4 Mac mini 1.7B 8 s audio 6.26 s (slow).
- **OminiX-MLX** https://github.com/OminiX-ai/OminiX-MLX (Rust mlx-rs) — 8-bit targeted, bf16 fallback likely loads; CPU rustfft mel, rubato resampler; no context, no streaming; M4 Max 1.7B-8bit ~30x RT.
- **qwen3-asr-mlx (gabrimatic, PyPI)** — numpy per-frame FFT loop, linear interp resample, dense mask; no timings. Weak.
- **mlx-audio-plus** — stale fork of mlx-audio.
- **ontypehq/mlx-swift-asr** (macOS, MLX rfft mel, batched conv stem; 0.6B-6bit RTF 0.15-0.27 M1 Pro), **xocialize/qwen3-asr-mlx-swift** (Accelerate dgemm mel, batched windows no mask, R2T2 streaming), **odysa/qwen3-asr-mlx-c** (MLX C API, BF16 default, vDSP mel; 0.6B-q8 ~170 ms/FLEURS clip M1 Max), **drguptavivek/qwen3-asr-mlx-runtime** (1.7B 4.61x RT sequential).
- **Argmax Pro SDK** (`WhisperKitPro(.qwen3ASR())`, `argmaxinc/qwenasrkit-pro`) — paid, compressed (~1.8 GB), CoreML; "10x" claim. Not lossless.
- **FluidAudio** — 0.6B CoreML pipeline, fails ANE compile on iPhone 15 Pro (#654), to be deprecated.
- **ExecuTorch** — upstream not done (#23164); Software Mansion 0.6B `.pte` (XNNPACK 8da4w / CoreML+MLX 4-bit) for react-native-executorch. Quantized only.
- **sherpa-onnx** — 0.6B int8 CPU only; 1.7B requested (#3535), streaming requested (#3865).
- **MNN** — `llmexport` Qwen3ASRAudio + `omni.cpp`, CPU `whisper_fbank`; Metal/iOS exist in MNN but community conversions are 0.6B INT8.
- **LiteRT-LM** — 1.7B int8 LM, 0.6B 5 s-window bundles for iOS/macOS; no context (#4360). Quantized.
- **Candle** — upstream PR #3509 closed; docs.rs crates `qwen3-asr` 0.2.2 / `voxora-qwen3asr` pick Metal, no numbers.
- **ncnn** (`xxzigou/wen3-ASR-ncnn`) — 0.6B, x86 CPU only. **CrisperWhisper-like / RapidSpeech.cpp** — Qwen3-ASR "in progress".
- **Ollama, LM Studio** — no Qwen3-ASR support found (LM Studio only appears as a link on community MLX model cards). **ONNX** `andrewleech/qwen3-asr-1.7b-onnx` fp32/int4 (transcribe-rs), CPU.

## 4. Preprocessing / pipeline speed tricks seen in the wild

1. **GPU mel**: llama.cpp (DFT-as-matmul ggml graph, window folded into DFT matrix, fixed 2048-frame blocks so compute buffer is length-independent), mlx-qwen3-asr and mlx-audio-swift (`rfft` on MLX). CPU alternatives done well: speech-swift / xocialize (DFT as one vDSP_mmul/dgemm), transcribe.cpp (threaded custom FFT; 3 ms for 11 s on M4 Max — mel is not the bottleneck if done natively).
2. **Batched encoder windows**: mlx-audio-swift (group windows by length, `[B,800,d]`, no mask) and xocialize — vs. llama.cpp (one call per window) and mlx-audio / CrispASR (dense N x N block mask, wasted O(L^2)). mlx-qwen3-asr switches dense -> per-window at >= 20 windows.
3. **Batched conv stem**: all good ports stack 100-frame chunks on a batch dim (llama.cpp ne[3], CrispASR ne[3], mlx-audio-swift 128-chunk batches).
4. **Full attention instead of windows** (transcribe.cpp, chatllm.cpp): one big kernel, differs from reference semantics (transcribe.cpp claims better WER).
5. **Decode**: async eval double-buffering (speech-swift, moona3k PR #32: +5-12 %), preallocated KV, fused GQA SDPA, chunked prefill 2048, graph caching (CrispASR), speculative decode with 0.6B draft (not a win in practice).
6. **Forced language** skips the `language X<asr_text>` tokens (~4-5 fewer decode steps) — make sure all engines are run in the same mode.
7. **Long audio**: energy-based splitting at 30-60 s (moona3k, mlx-audio-swift fix) instead of 1200 s; avoids quadratic masks and huge prefills.

## 5. Which to benchmark against, ranked

**Mac GPU, 1.7B f16/bf16 (single stream, latency/RTF):**
1. **transcribe.cpp** (F16 GGUF, `--backend metal`) — fastest published numbers, per-stage timings built in.
2. **llama.cpp mtmd** (BF16 or self-converted F16 GGUF, `-ngl 99`) — the reference everyone knows; `llama_perf` gives prefill/decode tok/s.
3. **mlx-qwen3-asr** (fp16) — fastest MLX path, GPU mel, has a benchmark script.
4. **mlx-audio-swift** (bf16, `--chunk-duration 60`) — batched encoder windows, GPU mel.
5. **CrispASR** (F16, `-fa`) — ggml Metal, single-graph encoder.
6. **mlx-audio** Python (bf16) — popular reference; measure time ourselves (its tps fields are wrong).
7. PyTorch MPS via transformers >= 5.13 (`-hf` checkpoints) — slow baseline; avoid official qwen-asr on Mac (#213 changes the math).
- Optional CPU sanity baselines: QwenASR Rust, antirez/qwen-asr.

**iPhone GPU, 1.7B unquantized:**
1. **mlx-audio-swift** (only shipping Swift/iOS MLX path with bf16 Qwen3-ASR).
2. **llama.cpp** xcframework with libmtmd (BF16/F16 GGUF; needs a small harness app).
3. **transcribe.cpp** / **CrispASR** xcframeworks (Metal) — need harness; memory for 4 GB F16 on iPhone is tight.
- Quantized-only iPhone references (report separately, not lossless): speech-swift (MLX 8-bit / CoreML 0.6B), Argmax, LiteRT-LM, ExecuTorch.

**Timing method notes:** warm up, use forced language + identical context for all engines, report mel / encode / prefill (TTFT) / decode tok/s separately where the engine exposes it (transcribe.cpp `--batch-jsonl`, llama.cpp perf print, CrispASR `-v`); for MLX engines wrap the Python/Swift API with our own timers since their tps fields divide by total time.

## 6. Sources
- https://github.com/QwenLM/Qwen3-ASR (qwen_asr/inference/qwen3_asr.py, inference/utils.py, inference/qwen3_forced_aligner.py, core/transformers_backend/*; issues #199 #201 #207 #213 #220)
- https://huggingface.co/Qwen/Qwen3-ASR-1.7B (config.json, chat_template.json, preprocessor_config.json)
- https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen3_asr (PR #43838, #47111)
- https://github.com/ggml-org/llama.cpp/pull/19441 , /pull/23073 , /issues/22357 , /pull/22343 , /pull/23066 ; https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/mtmd-audio.cpp ; tools/mtmd/mtmd-subcontext.cpp ; tools/mtmd/models/qwen3a.cpp ; https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF
- https://github.com/handy-computer/transcribe.cpp (catalog/qwen3-asr-1.7b.json, docs/models/qwen3-asr-1.7b.md, docs/porting/families/qwen3_asr.md) ; https://huggingface.co/handy-computer/Qwen3-ASR-1.7B-gguf
- https://github.com/CrispStrobe/CrispASR ; https://huggingface.co/Qwen/Qwen3-ASR-0.6B/discussions/12
- https://github.com/moona3k/mlx-qwen3-asr (docs/BENCHMARKS.md, PR #20, #32, issue #31)
- https://github.com/Blaizzy/mlx-audio ; https://github.com/Blaizzy/mlx-audio-swift (issue #249, PR #310, PR #393)
- https://github.com/soniqo/speech-swift (issue #479) ; https://huggingface.co/aufklarer/Qwen3-ASR-CoreML ; https://forums.swift.org/t/speech-swift-on-device-speech-processing-for-apple-silicon-asr-tts-diarization-speech-to-speech/85182
- https://github.com/vllm-project/vllm-metal/issues/1326 , /issues/943
- https://github.com/antirez/qwen-asr ; https://github.com/huanglizhuo/QwenASR ; https://lib.rs/crates/qwen-asr
- https://github.com/0xShug0/audio.cpp ; https://github.com/foldl/chatllm.cpp ; https://github.com/agent-rt/asrctl ; https://github.com/second-state/qwen3_asr_rs ; https://github.com/OminiX-ai/OminiX-MLX ; https://github.com/gabrimatic/qwen3-asr-mlx ; https://github.com/DePasqualeOrg/mlx-audio-plus ; https://github.com/ontypehq/mlx-swift-asr ; https://github.com/xocialize/qwen3-asr-mlx-swift ; https://github.com/odysa/qwen3-asr-mlx-c ; https://github.com/drguptavivek/qwen3-asr-mlx-runtime
- https://github.com/FluidInference/FluidAudio/issues/654 ; https://app.argmaxinc.com/docs/guides/managing-models ; https://huggingface.co/software-mansion/Qwen3-ASR-ExecuTorch ; https://github.com/pytorch/executorch/issues/23164 ; https://github.com/k2-fsa/sherpa-onnx/issues/3535 , /issues/3865 ; https://github.com/alibaba/MNN ; https://huggingface.co/litert-community/Qwen3-ASR-1.7B ; https://github.com/google-ai-edge/LiteRT-LM ; https://github.com/huggingface/candle/pull/3509 ; https://huggingface.co/xxzigou/wen3-ASR-ncnn ; https://huggingface.co/andrewleech/qwen3-asr-1.7b-onnx
