# Generic audio-input pipeline for lokinfer: research report (2026-12-08)

Scope: a reusable audio front end (decode -> resample -> [VAD] -> features -> model) for a C++/Metal engine on Mac + iPhone.
The first user is Qwen3-ASR-1.7B; later users are Whisper, Voxtral, Parakeet/FastConformer, Moonshine, Kyutai, Gemma 3n and Phi-4-MM.
This report has ideas and sources only. It contains no MLX or llama.cpp source.

Context checked locally: lokinfer already ships phase-3 F1 (`include/lokinfer/speech/audio.h`, `src/speech/{wav,resample,mel,split}.cpp`).
That covers a WAV reader, a mean downmix, a kaiser_best sinc resampler, a Whisper/Qwen log-mel (DFT as a GEMM on Accelerate) and the quiet-point splitter.
Its `MelSpec` is Qwen/Whisper-specific (n_mels, n_fft, hop, minSamples, padFrames). The proposal below generalizes it rather than replacing it.

---

## 1. How existing engines structure audio preprocessing

### 1.1 llama.cpp libmtmd (`tools/mtmd/mtmd-audio.{h,cpp}`)
- **One base class plus a subclass per model family.** The base class is `mtmd_audio_preprocessor`. It runs in two phases:
  - `preprocess()` is cheap and only fixes shapes. It returns per-chunk outputs and can keep the raw samples.
  - `compute()` produces the real log-mel later, on the encoding thread. A `shape_only` flag returns zero-filled tensors of the right shape.
  - `initialize()` builds the tables: sin/cos, Hann window and a runtime-built mel filterbank (each preprocessor owns its cache).
- **The mel config is a flat parameter struct.** It covers:
  - Spectral: n_mel, n_fft bins, window size, hop, sample rate.
  - Filterbank: f_min/f_max, Slaney area norm on/off, HTK vs Slaney scale, scale factor.
  - Framing: center padding vs no padding, preemphasis.
  - Magnitude: power or magnitude; natural or base-10 log; mel floor applied as max(x, floor) or as x + floor.
  - Normalization: optional per-feature normalization and where the epsilon goes; plus thread count.
  - This is close to a complete "mel recipe" schema.
- **Per-model subclasses** cover Whisper, Conformer, Qwen3A, Gemma4A (30 s segments), Granite, LFM, MiMo, Parakeet, Nemotron, Dots/Higgs (4 s chunks) and others.
  - Some subclasses use raw waveforms with no mel at all: VibeVoice at 24 kHz with RMS gain normalization, Pocket-TTS, and Muse.
  - One uses a Kaldi fbank with a Hamming window (Zonos3 speaker).
  - So the "feature" stage must allow **raw waveform** and **Kaldi fbank**, not only Whisper mel.
- **The Qwen3A preprocessor** mirrors the HF WhisperFeatureExtractor with truncation=False:
  - n_fft/2 reflect pad at both ends, the last frame dropped, and Whisper log10 / max-8 / (x+4)/4 normalization over the kept frames.
  - The output is split into 800-frame windows (`n_window_infer`), and the graph zero-pads the last 100-frame chunk.
- **The FFT is a CPU mixed-radix FFT**: batched odd-length DFTs (for example 25 for n_fft=400) followed by radix-2 stages. The mel is computed on the CPU.
- Sources: [mtmd-audio.h](https://github.com/ggml-org/llama.cpp/blob/master/tools/mtmd/mtmd-audio.h), [mtmd-audio.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/mtmd/mtmd-audio.cpp)

### 1.2 whisper.cpp
- **The mel is CPU only.** The design is:
  - A global cache of sin/cos tables of size N_FFT and a periodic Hann window.
  - A recursive radix-2 FFT that falls back to an O(N²) DFT on odd sizes (400 → 25).
  - Frames striped across `n_threads` workers (frame i goes to thread i mod n).
  - log10(max(·, 1e-10)), then clamp to max-8, then (x+4)/4.
  - The signal gets 30 s of zero padding on the right plus a 200-sample reflect pad.
- **The filters are stored in the model file**, not computed at load time.
- **A CUDA mel was added and then disabled.** PR #2206 refactored the mel into a polymorphic class with a CUDA implementation. It assumed audio ≤ 30 s, which produced blank output on audio longer than 10 min, and was then disabled (`#if 0`) (discussion #2225).
  - Lesson: a GPU mel adds bug surface for little gain.
- **Silero VAD runs as a native ggml model** (`--vad-model ggml-silero-v5.1.2.bin`, and v6.2.0 is also published). So a VAD can be just another engine model.
- Sources: [whisper.cpp source](https://github.com/ggml-org/whisper.cpp/blob/master/src/whisper.cpp), [PR #2206 overview](https://app.semanticdiff.com/gh/ggerganov/whisper.cpp/pull/2206/overview), [discussion #2225](https://github.com/ggerganov/whisper.cpp/discussions/2225), [whisper-vad models](https://huggingface.co/ggml-org/whisper-vad), [issue #3003 (Silero into whisper.cpp)](https://github.com/ggml-org/whisper.cpp/issues/3003)

### 1.3 Hugging Face feature extractors (the reference recipes)

| Extractor | sr | n_fft / win / hop | window | mel | magnitude | log & floor | normalization | padding |
|---|---|---|---|---|---|---|---|---|
| WhisperFeatureExtractor | 16k | 400/400/160 | periodic Hann, center reflect | 80 or 128, Slaney scale + Slaney norm, 0-8 kHz | power | log10(max(x, 1e-10)) | global clamp to max-8, (x+4)/4; last frame dropped | pad/truncate to 30 s |
| Qwen3ASRFeatureExtractor | 16k | 400/400/160 | as Whisper | 128 Slaney | power | as Whisper | as Whisper | min 8000 samples; mel axis padded to a multiple of 2·n_window=100; no truncation |
| ParakeetFeatureExtractor (≈ NeMo) | 16k | 512/400/160 | **symmetric** Hann(400), center, zero pad | 80 Slaney | power | ln(x + 2^-24) ("add" guard) | per-feature mean/std over valid frames (std uses N-1, +1e-5), padded frames zeroed | longest |
| Gemma3nAudioFeatureExtractor | 16k | 1024 (512 frame × 2 "overdrive") / 512 / 160 | periodic Hann(512) | 128 **HTK** scale, **no norm**, 125-7600 Hz | **magnitude** | ln(max(x, 1e-5)) | optional per-bin mean/std (off) | preemph 0.97 HTK-flavored; pad to a multiple of 128; max 30 s |
| Phi4MultimodalFeatureExtractor | 16k | 512/400/160 | **symmetric Hamming** | 80 **Kaldi** scale, 0-7690 Hz | power | ln(max(x, 1.0)) | none; samples ×32768 after preemph 0.97 | longest |
| Voxtral (mistral_common) | 16k | 400/400/160 | Whisper | 128 | power | log10 | offline: Whisper; **Realtime: fixed global max 1.5** instead of the data max | 30 s chunks (offline) |
| Moonshine v1/v2 | 16k | — | — | **no mel**: raw waveform into a conv stem (strides 64·3·2); v2 uses 80-sample windows + CMVN + asinh + causal convs | — | — | — | — |
| Kyutai STT / Mimi | 24k | — | — | **no mel**: raw-waveform codec at 12.5 Hz | — | — | — | — |

- **Qwen3-ASR token count**: 13 tokens per full 100 frames, plus ceil-halving the remainder three times. The encoder attends in 800-frame (8 s) windows (`n_window_infer`); the tech report says "dynamic flash attention window 1 s to 8 s".
- Sources: [feature_extraction_whisper.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/whisper/feature_extraction_whisper.py), [Parakeet docs](https://huggingface.co/docs/transformers/main/en/model_doc/parakeet), [feature_extraction_parakeet.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/parakeet/feature_extraction_parakeet.py), [feature_extraction_gemma3n.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma3n/feature_extraction_gemma3n.py), [feature_extraction_phi4_multimodal.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/phi4_multimodal/feature_extraction_phi4_multimodal.py), [feature_extraction_qwen3_asr.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_asr/feature_extraction_qwen3_asr.py), [vLLM qwen3_asr processor](https://docs.vllm.ai/en/v0.16.0/api/vllm/transformers_utils/processors/qwen3_asr/), [Voxtral Realtime paper](https://arxiv.org/abs/2602.11298), [Voxtral Realtime docs](https://huggingface.co/docs/transformers/main/model_doc/voxtral_realtime), [Moonshine paper](https://arxiv.org/html/2410.15608v2), [Moonshine v2](https://arxiv.org/html/2602.12241v1), [Kyutai DSM repo](https://github.com/kyutai-labs/delayed-streams-modeling), [Kyutai DSM paper](https://arxiv.org/html/2509.08753v2), [Qwen3-ASR tech report](https://arxiv.org/html/2601.21337)

### 1.4 NeMo `FilterbankFeatures` (Parakeet/Canary/FastConformer source of truth)
- **Defaults:**
  - sr 16k, window 320 (Parakeet configs use 400), stride 160, n_fft = next power of two.
  - Hann (`periodic_window=False`), with hamming, blackman, bartlett or none as options.
  - preemph 0.97, dither 1e-5 in training only, nfilt 64 (Parakeet uses 80/128), Slaney scale + norm, mag_power 2.
  - Log guard "add" 2^-24 (or "clamp"), `log_base` None (natural log).
  - normalize = per_feature / all_features / fixed mean+std / none.
  - `pad_to` 16 frames; `exact_pad` and `snip_edges` change the centering; `frame_splicing`.
- **Per-feature normalization is not streamable.** The cache-aware streaming Conformer paper drops normalization from the mel step because it needs statistics over the whole input.
- **kaldi-native-fbank** ships a buffered `OnlineNemoFbank` for exactly this (re-featurize a moving buffer).
- Sources: [NeMo features.py](https://github.com/NVIDIA/NeMo/blob/main/nemo/collections/asr/parts/preprocessing/features.py), [Stateful Conformer paper](https://arxiv.org/html/2312.17279v3), [Megatron-core NeMo preprocessing doc](https://docs.nvidia.com/megatron-core/developer-guide/0.19.0/apidocs/core/core.models.audio.nemo_audio_preprocessing.html)

### 1.5 sherpa-onnx / kaldi-native-fbank
- **Kaldi `FrameExtractionOptions` + `MelBanksOptions`:**
  - Framing: samp_freq, frame_shift/length (ms), dither, preemph_coeff, remove_dc_offset, window_type (povey/hann/hamming), round_to_power_of_two, snip_edges.
  - Mel: num_bins, low/high freq, htk_mode, an is_librosa flag, norm.
- **Streaming API:** accept_waveform → num_frames_ready → get_frame(i). Only new frames are computed: the feature extractor keeps the tail samples.
- **It is the model for an incremental mel.** The online fbank keeps the last `frame_length - frame_shift` samples, so each new frame is computed exactly once.
- Source: [kaldi-native-fbank](https://github.com/csukuangfj/kaldi-native-fbank)

### 1.6 vLLM
- **Each audio model registers its own processor** (`*ProcessingInfo`, `*MultiModalProcessor`, `*DummyInputsBuilder`) that wraps the HF feature extractor.
  - The processor computes placeholder-token counts from the feature attention mask.
  - Example: Qwen3-ASR's `_get_feat_extract_output_lengths`.
- **Long audio is the model's job.** Voxtral computes the log-mel per waveform and then splits it into 30 s chunks inside the model.
- Lesson: keep the "how many embedding tokens does this audio produce" formula next to the feature recipe. The text layer needs it before the encoder runs.
- Sources: [vLLM qwen2_audio](https://docs.vllm.ai/en/v0.9.1/api/vllm/model_executor/models/qwen2_audio.html), [vLLM voxtral model](https://docs.vllm.ai/en/v0.10.2/api/vllm/model_executor/models/voxtral.html), [vLLM voxtral processor](https://docs.vllm.ai/en/v0.22.0/api/vllm/transformers_utils/processors/voxtral/)

### 1.7 ExecuTorch
- **The front end is exported as a model.** `extension/audio/mel_spectrogram.py` (`WhisperAudioProcessor`) is a torch module with `torch.stft` + the mel matmul.
  - It is exported with a dynamic waveform dim to `whisper_preprocess.pte` and lowered through XNNPACK (CPU).
  - Limitation: no batching, so only clips under 30 s.
- **Lesson:** the mel *can* be expressed as plain tensor ops (frame → window → DFT-as-matmul → |·|² → mel matmul → log → reduce-max → clamp), so an engine could run it as a tiny graph. It is still a CPU graph in their case.
- Sources: [executorch PR #13538](https://github.com/pytorch/executorch/pull/13538), [PR #13661](https://github.com/pytorch/executorch/pull/13661/files), [PR #13752](https://github.com/pytorch/executorch/pull/13752)

### 1.8 What varies across models
- **Raw waveform stage:** sample rate (8/16/24/44.1 kHz), mono downmix, peak/RMS/LUFS normalization, input scale (×32768), dither, preemphasis (classic vs HTK-flavored first sample), DC removal.
- **STFT:** n_fft (400/512/1024), win_length (320/400/512), hop (160 typically).
- **Window:** Hann/Hamming/Povey, periodic vs symmetric.
- **Framing:** center + pad mode (reflect / constant) vs snip-edges vs exact-pad; drop the last frame or not.
- **Spectrum:** power vs magnitude.
- **Mel filterbank:** n_mels (64/80/128), f_min/f_max, scale (Slaney / HTK / Kaldi), filter norm (Slaney area / none).
- **Log:** base e / 10; floor applied as clamp or add, with values 1e-10, 2^-24, 1e-5 or 1.0.
- **Normalization:** Whisper global (max-8, +4, /4) with a data max or a fixed max; per-feature or all-feature CMVN; fixed per-bin mean/std; none.
- **Layout and length:** minimum length; pad to a fixed duration (30 s) or to a multiple of N frames (16 / 100 / 128); chunking into encoder windows (100 / 800 / 3000 frames); the output token-count formula; output layout ([mels, T] vs [T, mels]).

---

## 2. Fast log-mel on Apple

- **vDSP cannot do n_fft=400.** Accelerate's DFT setups take f·2^n lengths with f ∈ {1, 3, 5, 15}.
  - Checked locally: `vDSP_DFT_zrop_CreateSetup(…, 400)` and `zop(400)` return NULL, while 480 and 512 work.
  - Zero-padding to 512 changes the bins, so it is not an option for exactness.
- **Ways to compute a 400-point STFT exactly:**
  - (a) A mixed-radix FFT (5·5·16): what llama.cpp mtmd and MLX do.
  - (b) A recursive radix-2 FFT with a DFT leaf: whisper.cpp.
  - (c) The **DFT as a GEMM**: frames[T×400] · basis[400×402] (cos|sin with the window folded in). This runs on the AMX through `cblas_sgemm`. lokinfer already does this.
- **Measured locally** (M2 Max; Whisper-shape 128 mels; one probe = frame copy + DFT GEMM + power + mel GEMM + log10 + max-8 + scale; best of 20, single call):
  - **30 s audio: 1.5 ms** (DFT GEMM 0.64 ms).
  - **10 min: 22 ms** (DFT GEMM 9.2 ms, frame copy 1.6 ms).
  - lokinfer's own F1 note: "mel 30 min 92 ms".
  - That is about 20,000-40,000× real time on the CPU. The DFT GEMM is about 0.97 GFLOP per 30 s.
- **The GEMM is the "single-GEMM mel" idea.** MelT (arXiv 2606.01009) goes one step further. It folds the mel projection into a non-uniform DFT basis, which gives one GEMM per frame batch.
  - It reports 1.64-3.29× lower latency than the FFT pipelines on devices from the A18 Pro to the H100.
  - WER is statistically equivalent on frozen Whisper ≥ medium.
  - It is *not* bit-equivalent to the reference mel, so it is fine for new models and risky for exact parity.
- **GPU mel: not worth it for lokinfer's offline path.**
  - The CPU cost is already ≤ 1-2 % of a 1.7B encoder+decoder pass.
  - Unified memory means no transfer cost either way (`storageModeShared` buffer).
  - A GPU mel adds a dispatch and a global max reduction pass, plus the bug surface whisper.cpp hit (its 30 s CUDA buffer assumption).
  - mlx-spectro reports only about 1.4× over torch-MPS for a 1 s, 512-point STFT and 2.7× for big batches: GPU STFT pays off only for large batched work, such as training or TTS iSTFT.
  - Keep a GPU path as an option only if (i) batched server mode arrives or (ii) the mel must sit in one GPU graph with the conv stem to avoid a CPU/GPU sync on iPhone. In that case express it as GEMM ops in the existing GEMM kernels (no FFT kernel needed).
- **For non-power-of-two n_fft in a Metal FFT**, MLX's design is a reference: Stockham mixed radix (2, 3, 4, 5, 7) in threadgroup memory for N ≤ 2048, Bluestein for other N, four-step for large N (MLX PR #981). That is ideas only, and an own implementation is needed.
- **Streaming / incremental mel:**
  - Each STFT frame depends only on n_fft samples. Keep a ring buffer of the last n_fft-hop samples (plus the n_fft/2 reflect-pad state at t=0) and compute only new frames, as kaldi-native-fbank's online API does.
  - The non-local parts are the normalization (Whisper global max, NeMo per-feature CMVN) and the trailing reflect pad, which only the final frames see.
- **The global max can be streamed exactly.** Cache the *pre-normalization* log10 mel per frame, keep a running max, and re-apply clamp + scale cheaply (one vector pass) when the max changes.
  - Frames whose values all sit above the new floor are bit-identical, so encoder windows over them can be reused.
  - This matters because Qwen3-ASR's official streaming re-feeds **all accumulated audio** every chunk (`chunk_size_sec=2.0`, `unfixed_chunk_num=2`, `unfixed_token_num=5` rollback). That means O(n²) mel + encoder work unless lokinfer caches it.
  - Voxtral Realtime avoids the problem by using a fixed global max (1.5).
- Sources: [vDSP DFT guide](https://developer.apple.com/library/ios/documentation/Performance/Conceptual/vDSP_Programming_Guide/USingDFTFunctions/USingDFTFunctions.html), [vDSP_DFT_zop_CreateSetup](https://developer.apple.com/documentation/accelerate/vdsp_dft_zop_createsetup), [MelT](https://arxiv.org/abs/2606.01009), [mlx-spectro](https://pypi.org/project/mlx-spectro/), [MLX PR #981](https://github.com/ml-explore/mlx/pull/981), [MLX PR #915](https://github.com/ml-explore/mlx/pull/915), [Qwen3-ASR streaming code](https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/inference/qwen3_asr.py), [Qwen3-ASR README](https://github.com/QwenLM/Qwen3-ASR)

---

## 3. Resampling

- **The reference stacks disagree.** This is the important finding for exact parity:
  - **The `qwen-asr` toolkit** (`qwen_asr/inference/utils.py`) loads local files with `librosa.load(sr=None)` and resamples with `librosa.resample`, whose default since 0.10 is **`soxr_hq`**, not kaiser_best.
    - It also peak-normalizes when |x|max > 1, clips to [-1, 1], caps input at 1200 s, pads chunks under 0.5 s, and splits at the quietest 100 ms window within ±5 s.
  - **transformers `load_audio(backend="auto")`** uses torchcodec (FFmpeg swresample) when available, otherwise soundfile + **soxr_hq** (identical to librosa).
    - `backend="torchaudio"` uses `torchaudio.functional.resample` with its default **sinc_interp_hann, width 6**, which "matches serving stacks such as sglang bit-for-bit".
  - **torchaudio "kaiser_best"** (width 64, rolloff 0.9476, beta 14.77) imitates resampy's old kaiser_best and is *not* the default of any of the above.
  - **So lokinfer's current kaiser_best resampler is a high-quality choice but does not match the default path of the official toolkit (soxr_hq) or of HF.** For parity tests, feed 16 kHz WAV (bypass), or add a soxr-HQ-equivalent mode.
    - Differences are about -100 dB and do not affect WER in practice.
- **Algorithms:**
  - torchaudio: a band-limited sinc interpolation reduced by the GCD into `new` phases. This is a polyphase FIR implemented as a strided conv; the kernel is cached in `transforms.Resample`.
  - soxr (LGPL-2.1): J.O. Smith band-limited interpolation + FFT-based oversampling (multi-stage). Streaming via `soxr_process`, and multi-channel threading. HQ latency is about 20 ms at 44.1→48.
  - libsamplerate (BSD-2): sinc with fastest/medium/best presets (about 97-102 dB SNR, 80-97 % bandwidth). Slow.
  - speexdsp (BSD): quality 0-10 (default 4; Q6 has a 91.5 % cutoff and about 100 dB stopband), Kaiser-windowed polyphase, streaming, fixed-point capable. Very small.
  - AVAudioConverter / AudioConverter: "Mastering" complexity is a windowed sinc with 128-512+ taps (quality Min to Max). Apple engineers recommend Mastering + Max for offline and Normal + Medium for real time. Default quality is not documented as a dB figure.
- **Speed** (python-soxr README, 10 s 48→44.1 kHz, Colab CPU):
  - soxr HQ 10.8 ms, torchaudio 13.8 ms, soxr VHQ 14.5 ms, scipy 21 ms.
  - resampy kaiser_best 310 ms, libsamplerate sinc_best 794 ms.
  - lokinfer's own kaiser_best polyphase does 44.1 kHz at 0.12 ms per audio-second (parallel), already in soxr's class.
- **For 16 kHz targets:**
  - 48→16 is an integer 3:1 decimation (a single-phase polyphase FIR, the cheapest case).
  - 44.1→16 is 160/441, which has 160 phases.
  - 24 kHz targets (Mimi, VibeVoice) are 1:2 from 48 kHz.
  - A precomputed per-(from, to) polyphase kernel cache covers everything.
- **Streaming resampling** needs a polyphase state: the input history of about 2·width/ratio samples plus the fractional phase.
  - All of soxr, speexdsp and libsamplerate expose it.
  - lokinfer's `Resampler::process` is whole-buffer and needs a `push(chunk) → out` variant with carried history. Done that way, it is bit-identical to the whole-buffer output (same kernel, exact phase bookkeeping).
- Sources: [Qwen3-ASR utils.py](https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/inference/utils.py), [librosa.resample 0.10.2](https://librosa.org/doc/0.10.2/generated/librosa.resample.html), [librosa.load](https://librosa.org/doc/main/generated/librosa.load.html), [librosa changelog](https://librosa.org/doc/main/changelog.html), [transformers audio_utils.py](https://github.com/huggingface/transformers/blob/main/src/transformers/audio_utils.py), [torchaudio resampling tutorial](https://docs.pytorch.org/audio/stable/tutorials/audio_resampling_tutorial.html), [libsoxr](https://github.com/chirlu/soxr), [python-soxr README/bench](https://github.com/dofuuz/python-soxr), [libsamplerate quality doc](https://sources.debian.org/src/libsamplerate/0.2.2-4/docs/quality.md), [LAD post on SRC SNR](https://ccrma.stanford.edu/mirrors/lalists/lad/2005/06/0237.html), [speex resampler header](https://people.freebsd.org/%7Eariff/zresampler/src/speex/speex_resampler.h), [speexdsp resample.c](https://android.googlesource.com/platform/external/speex/+/refs/heads/android11-dev/libspeexdsp/resample.c), [Apple SRC settings](https://developer.apple.com/documentation/avfaudio/sample-rate-conversion-settings), [coreaudio-api: complexity vs quality](https://lists.apple.com/archives/coreaudio-api/2008/Jul/msg00153.html), [coreaudio-api: setting SRC quality](https://lists.apple.com/archives/coreaudio-api/2010/May/msg00240.html)

---

## 4. Audio decoding and microphone capture on Apple

- **Files:**
  - **ExtAudioFile** (AudioToolbox, C API, usable from C++): open, set `kExtAudioFileProperty_ClientDataFormat` to packed native-endian Float32 interleaved, then `ExtAudioFileRead`. It decodes m4a/AAC, ALAC, mp3, wav, aiff, caf and flac.
    - Setting the client sample rate lets the built-in AudioConverter resample too. Don't use that path for parity: its quality is not documented.
    - Gotchas: `'fmt?'` errors for exotic client PCM formats, and channel-layout tags breaking multichannel client formats.
  - **AVAudioFile** (Obj-C/Swift) wraps the same machinery with `processingFormat` = deinterleaved float.
  - **Recommendation:** `src/speech/decode_apple.mm` (ExtAudioFile → float, native rate), then lokinfer's own downmix + resampler. This removes the "WAV only, run afconvert first" restriction on Mac and iOS with no new dependencies.
- **Portable, minimal dependencies:**
  - dr_wav / dr_flac / dr_mp3 (mackron dr_libs) are single-header, public domain or MIT-0. dr_mp3 is derived from minimp3.
  - minimp3 is CC0, SIMD (SSE/NEON) and ISO conformant.
  - SDL_mixer switched its default MP3 backend to dr_mp3 in 2022.
  - Neither does AAC/m4a (patent-encumbered, so you need the OS decoder).
  - lokinfer already has its own WAV reader, so add dr_mp3/dr_flac only if a non-Apple target appears.
- **Microphone capture:**
  - **AVAudioEngine `installTap`** has a community-reported practical floor of about 100 ms (4800 frames at 48 kHz). Smaller requested sizes are ignored, and the documented range is 100-400 ms.
    - Fine for ASR, which batches 0.5-2 s chunks anyway.
    - The tap format must be the input node's hardware format: convert to 16 kHz yourself.
  - **For low latency** (VAD end-of-speech or barge-in), use an AURemoteIO / AUHAL render callback with `AVAudioSession.setPreferredIOBufferDuration` (a hint: iOS 18 ignores it when Sound Recognition or Vocal Shortcuts is on; one report says macOS 27 sticks to 512 frames).
  - Always read the actual frame count of each delivered buffer.
  - The engine API should accept arbitrary-size pushes of float PCM at any rate. The capture layer stays in the app (Swift/ObjC), not in the engine.
- Sources: [coreaudio-api: ExtAudioFile decode to float](https://lists.apple.com/archives/coreaudio-api/2008/Dec/msg00180.html), [coreaudio-api: client format errors](https://lists.apple.com/archives/coreaudio-api/2009/Oct/msg00126.html), [AVAudioConverter docs](https://developer.apple.com/documentation/avfaudio/avaudioconverter), [dr_mp3](https://github.com/mackron/dr_libs/blob/master/dr_mp3.h), [minimp3](https://github.com/lieff/minimp3), [SDL_mixer dr_mp3 switch](https://discourse.libsdl.org/t/sdl-mixer-use-dr-mp3-instead-of-minimp3-for-default-mp3-support/36377), [installTap 4800 minimum](https://developer.apple.com/forums/thread/797033), [installTap docs](https://developer.apple.com/documentation/avfaudio/avaudionode/installaudiotap(onbus:buffersize:format:tapprovider:)), [coreaudio-api 2018 on the 100 ms limit](https://lists.apple.com/archives/coreaudio-api/2018/Jul/msg00016.html), [iOS 18 IO buffer bug](https://developer.apple.com/forums/thread/769245), [macOS 27 512-frame report](https://developer.apple.com/forums/thread/853348)

---

## 5. Voice activity detection

- **Silero VAD** (MIT):
  - Versions: v5 (2024-06), v6 (2025-08), v6.2 (2025-12; "ifless" ONNX + a tinygrad 16k model).
  - Size: about 260 K params (the wiki; ports say about 0.4 M), 2 MB JIT/ONNX.
  - Rates: 8 and 16 kHz. Window 512 samples at 16 kHz (256 at 8 kHz) plus 64 samples of carried context, so each call sees 576 samples = 32 ms.
  - Architecture, per community ports:
    - Reflect pad, then a *learned* STFT as Conv1d (kernel 256, stride 128) and magnitude, giving 129 bins × 4.
    - Four Conv1d + ReLU (129→128→64 s2→64 s2→128).
    - An LSTMCell with 128 hidden units (state [2, 1, 128]).
    - A 1×1 conv and a sigmoid.
  - Speed: under 1 ms per chunk on one CPU thread.
  - **It can be an engine model.** whisper.cpp converts it to ggml (v5.1.2 and v6.2.0), and an MLX port exists.
    - In lokinfer it should run on the **CPU** (Accelerate BLAS for the convs, plus a hand LSTM cell): the per-32 ms work is tiny, and a GPU dispatch would cost more than the math.
    - Batch only when scanning long files offline: then all windows except the LSTM are parallel, and the LSTM is a sequential 128-wide cell.
- **TEN VAD** (Apache-2.0 plus conditions; the pitch code is LPCNet-derived BSD):
  - 16 kHz, hop 160 or 256 (10 / 16 ms).
  - Libraries of 300-730 KB (iOS 320 KB).
  - RTF 0.016 on M1 and 0.005 on iPhone 8.
  - It claims better precision than Silero and WebRTC and much faster speech→silence transitions (Silero lags by "several hundred ms").
  - Its features include a pitch estimator, and it ships as an ONNX + prebuilt library. Its prebuilt-binary form is awkward for an own-code engine.
- **WebRTC VAD** (BSD): a GMM over sub-band energies; 10/20/30 ms frames at 8/16/32/48 kHz; aggressiveness 0-3; microseconds per frame.
  - Clearly weaker: MCC 0.41 vs Silero 0.72 in a 2026 window-size study. Picovoice's ROC puts Silero ahead at 1-5 % false-positive rates.
  - Good only as a first-stage energy gate.
- **Recommendation:**
  - Silero v6.x as an own-code lokinfer model (CPU path, about 2 MB weights, 32 ms hop). Ideas from whisper.cpp's ggml conversion only, no code.
  - Its output feeds (i) offline segmentation (replace or augment `splitQuiet`'s energy cut) and (ii) streaming end-of-utterance detection with hysteresis (min speech / min silence / speech pad, as the Silero `get_speech_timestamps` parameters).
  - Keep an energy gate as the fallback.
- Sources: [silero-vad](https://github.com/snakers4/silero-vad), [Silero versions wiki](https://github.com/snakers4/silero-vad/wiki/Version-history-and-Available-Models), [Silero v5 LiteRT port (architecture)](https://huggingface.co/soniqo/Silero-VAD-v5-LiteRT), [mlx-community silero-vad-v6](https://huggingface.co/mlx-community/silero-vad-v6), [TEN VAD](https://github.com/TEN-framework/ten-vad), [VAD window-size study](https://arxiv.org/html/2601.17270v1), [Picovoice VAD comparison](https://picovoice.ai/blog/best-voice-activity-detection-vad/), [VAD diarization study](https://arxiv.org/pdf/2406.15516), [VAD_Benchmark](https://github.com/Anwarvic/VAD_Benchmark), [whisper-vad ggml models](https://huggingface.co/ggml-org/whisper-vad)

---

## Proposed generic audio pipeline design for lokinfer

### Stages (each one a reusable C++ object with its own spec; the model package carries the specs as JSON)

```
Source -> Decode -> Condition -> Resample -> [VAD/Segment] -> Features -> Chunk/Layout -> Encoder
 file      ExtAudioFile   downmix,        polyphase       Silero (CPU)   mel | fbank |    windows + token
 push()    / WAV reader   gain, dither,   kernel cache,   or energy      raw-waveform     count formula
 (mic)                    preemph         streaming state  gate
```

- **Decode** (`decode_apple.mm` + the existing WAV reader). Output: float32 interleaved at the native rate. Not model-specific.
- **Condition**: downmix (mean), optional peak-limit (qwen-asr: divide by the peak if > 1, then clip), RMS/LUFS target, input scale, dither (with a seed; default off at inference), DC removal, preemphasis (classic | htk_flavor).
- **Resample**: the existing kaiser_best polyphase, plus a `soxr_hq`-matching mode for parity with qwen-asr/librosa, plus a streaming `push()` with carried history. A kernel cache per (from, to).
- **VAD/Segment**: an optional stage feeding a segmenter policy. Choices: `none` | `quiet_split` (current qwen-asr cut) | `vad` (Silero-like model, CPU) | `fixed` (30 s / 4 s chunks).
- **Features**: one `FeatureExtractor` interface with three implementations:
  - `LogMel`: STFT via DFT-as-GEMM or a mixed-radix FFT, then filterbank, log and normalization.
  - `KaldiFbank`: povey window, snip_edges, remove-DC, Kaldi mel.
  - `RawWaveform`: framing only (Moonshine, Mimi, VibeVoice).
- **Chunk/Layout**: pad rules and encoder windows. It also exposes `tokens_for(samples)` so the prompt builder can place the audio placeholders before the encoder runs (the vLLM pattern).

### Parameter schema (superset of HF / NeMo / Kaldi / mtmd; model JSON selects values)

```jsonc
"audio_frontend": {
  "sample_rate": 16000,                      // 16000 | 24000 | 8000 ...
  "channels": "mean",                        // mean | first
  "resample": {"method": "kaiser_best"},     // kaiser_best | soxr_hq | hann_w6 (torchaudio default)
  "waveform": {
    "peak_limit": false,                     // qwen-asr: x/=max|x| if >1, clip
    "target_rms_dbfs": null, "target_lufs": null,
    "scale": 1.0,                            // phi4: 32768 (applied after preemph)
    "dither": 0.0, "dither_seed": 0,
    "remove_dc": false,
    "preemphasis": 0.0, "preemphasis_mode": "classic"   // classic | htk | per_frame (phi4/kaldi)
  },
  "features": {
    "type": "log_mel",                       // log_mel | kaldi_fbank | raw
    "n_fft": 400, "win_length": 400, "hop_length": 160,
    "window": "hann", "window_periodic": true,          // hann | hamming | povey | none
    "framing": "center",                     // center | snip_edges | exact_pad
    "pad_mode": "reflect",                   // reflect | constant
    "drop_last_frame": true,                 // Whisper/Qwen
    "power": 2.0,                            // 2 power | 1 magnitude
    "mel": {"n_mels": 128, "f_min": 0, "f_max": null, "scale": "slaney", "norm": "slaney"},  // scale: slaney|htk|kaldi; norm: slaney|none
    "log": {"base": "10", "floor": 1e-10, "floor_mode": "clamp"},  // base: e|10|none; floor_mode: clamp|add
    "normalize": {"type": "whisper", "dynamic_range": 8.0, "offset": 4.0, "scale": 0.25,
                   "max": "data"},           // whisper(max: data | <fixed e.g. 1.5>) | per_feature | all_features | fixed(mean[],std[]) | none
    "norm_std_ddof": 1, "norm_eps": 1e-5, "norm_eps_mode": "add_to_std",
    "layout": "mels_by_frames"               // mels_by_frames | frames_by_mels
  },
  "length": {
    "min_samples": 8000, "max_samples": null, "truncate": false,
    "pad_samples_to": null,                  // e.g. 480000 (Whisper 30 s)
    "pad_frames_to_multiple": 100,           // Qwen 100, NeMo 16, Gemma 128
    "pad_value": 0.0, "zero_padded_frames": true
  },
  "chunking": {"segment": "quiet_split", "max_seconds": 1200, "search_seconds": 5, "window_ms": 100,
               "encoder_window_frames": 800, "conv_chunk_frames": 100},
  "tokens": {"formula": "qwen3_asr"},       // named formula (qwen3_asr | whisper_1500 | ceil_div:8 | conv_strides:[2,2,2] ...)
  "streaming": {"incremental": true, "chunk_seconds": 2.0}
}
```

### Implementation recommendations
1. **Generalize, don't rewrite.** Turn `MelSpec` into the `features` + `length` part of the schema.
   - Keep the DFT-as-GEMM STFT for any n_fft: it is exact, about 1.5 ms per 30 s on M2 Max, and needs no FFT.
   - Precompute window × basis and the filterbank per spec, in double, then store as f32.
2. **Validate every new model's recipe against its HF extractor** (already the F1 practice; ≤ 3e-5). Add golden tests per knob: symmetric vs periodic window, HTK vs Slaney vs Kaldi, add vs clamp floor, per-feature ddof=1.
3. **Keep the mel on the CPU (Accelerate/AMX)** on both Mac and iPhone.
   - Make the output buffer an `MTLBuffer` in shared storage, so the encoder reads it with zero copies.
   - Revisit a GPU mel only for batched serving or a fused stem. It would be GEMMs in lokinfer's own kernels, never a third-party FFT.
4. **Make streaming first-class:**
   - `push(pcm, rate)` → resampler state → mel ring buffer (n_fft-hop tail) → cached raw log-mel frames.
   - Normalization is re-applied lazily (Whisper running max; exact).
   - Encoder windows (Qwen 800 frames) are cached and invalidated only when the max moves past their clamp floor.
   - This turns Qwen3-ASR's reference "re-feed all audio every 2 s" into incremental work with identical output.
   - Models with per-utterance CMVN must declare `streaming.incremental=false` (or use fixed stats).
5. **Fix the resampler parity question.**
   - Document that qwen-asr and HF default to soxr_hq or FFmpeg, not torchaudio kaiser_best.
   - Either add a soxr-HQ-like mode (own code, ideas only: libsoxr is LGPL) or keep kaiser_best and use 16 kHz inputs in parity tests.
6. **Add Apple decoding** (ExtAudioFile → float32, native rate) so m4a/mp3 work on both platforms. Keep the WAV reader for portability.
7. **Add a VAD as an engine model:**
   - Silero v6-style, CPU path, about 2 MB, 32 ms hop.
   - It feeds both segmentation (an alternative to the energy `splitQuiet`) and streaming end-of-utterance.
   - Keep a WebRTC-style energy gate as a zero-cost pre-filter.
8. **Keep microphone capture out of the engine.** The app owns AVAudioEngine/RemoteIO (about 100 ms tap floor; read the actual frame counts) and pushes float PCM at any rate.

---

## Sources (consolidated)
- llama.cpp mtmd: https://github.com/ggml-org/llama.cpp/blob/master/tools/mtmd/mtmd-audio.h , https://github.com/ggml-org/llama.cpp/blob/master/tools/mtmd/mtmd-audio.cpp
- whisper.cpp: https://github.com/ggml-org/whisper.cpp/blob/master/src/whisper.cpp , https://github.com/ggerganov/whisper.cpp/discussions/2225 , https://app.semanticdiff.com/gh/ggerganov/whisper.cpp/pull/2206/overview , https://huggingface.co/ggml-org/whisper-vad , https://github.com/ggml-org/whisper.cpp/issues/3003
- HF extractors: https://github.com/huggingface/transformers/blob/main/src/transformers/models/whisper/feature_extraction_whisper.py , https://github.com/huggingface/transformers/blob/main/src/transformers/models/parakeet/feature_extraction_parakeet.py , https://huggingface.co/docs/transformers/main/en/model_doc/parakeet , https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma3n/feature_extraction_gemma3n.py , https://github.com/huggingface/transformers/blob/main/src/transformers/models/phi4_multimodal/feature_extraction_phi4_multimodal.py , https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_asr/feature_extraction_qwen3_asr.py , https://github.com/huggingface/transformers/blob/main/src/transformers/audio_utils.py
- NeMo: https://github.com/NVIDIA/NeMo/blob/main/nemo/collections/asr/parts/preprocessing/features.py , https://arxiv.org/html/2312.17279v3 , https://docs.nvidia.com/megatron-core/developer-guide/0.19.0/apidocs/core/core.models.audio.nemo_audio_preprocessing.html
- kaldi-native-fbank: https://github.com/csukuangfj/kaldi-native-fbank
- vLLM: https://docs.vllm.ai/en/v0.16.0/api/vllm/transformers_utils/processors/qwen3_asr/ , https://docs.vllm.ai/en/v0.9.1/api/vllm/model_executor/models/qwen2_audio.html , https://docs.vllm.ai/en/v0.10.2/api/vllm/model_executor/models/voxtral.html , https://docs.vllm.ai/en/v0.22.0/api/vllm/transformers_utils/processors/voxtral/
- ExecuTorch: https://github.com/pytorch/executorch/pull/13538 , https://github.com/pytorch/executorch/pull/13661/files , https://github.com/pytorch/executorch/pull/13752
- Qwen3-ASR: https://github.com/QwenLM/Qwen3-ASR , https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/inference/utils.py , https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/inference/qwen3_asr.py , https://arxiv.org/html/2601.21337
- Voxtral / Moonshine / Kyutai: https://arxiv.org/abs/2602.11298 , https://huggingface.co/docs/transformers/main/model_doc/voxtral_realtime , https://arxiv.org/html/2410.15608v2 , https://arxiv.org/html/2602.12241v1 , https://github.com/kyutai-labs/delayed-streams-modeling , https://arxiv.org/html/2509.08753v2
- Apple FFT / GPU mel: https://developer.apple.com/library/ios/documentation/Performance/Conceptual/vDSP_Programming_Guide/USingDFTFunctions/USingDFTFunctions.html , https://developer.apple.com/documentation/accelerate/vdsp_dft_zop_createsetup , https://arxiv.org/abs/2606.01009 , https://pypi.org/project/mlx-spectro/ , https://github.com/ml-explore/mlx/pull/981 , https://github.com/ml-explore/mlx/pull/915
- Resampling: https://librosa.org/doc/0.10.2/generated/librosa.resample.html , https://librosa.org/doc/main/generated/librosa.load.html , https://librosa.org/doc/main/changelog.html , https://docs.pytorch.org/audio/stable/tutorials/audio_resampling_tutorial.html , https://github.com/chirlu/soxr , https://github.com/dofuuz/python-soxr , https://sources.debian.org/src/libsamplerate/0.2.2-4/docs/quality.md , https://ccrma.stanford.edu/mirrors/lalists/lad/2005/06/0237.html , https://people.freebsd.org/%7Eariff/zresampler/src/speex/speex_resampler.h , https://android.googlesource.com/platform/external/speex/+/refs/heads/android11-dev/libspeexdsp/resample.c , https://developer.apple.com/documentation/avfaudio/sample-rate-conversion-settings , https://lists.apple.com/archives/coreaudio-api/2008/Jul/msg00153.html , https://lists.apple.com/archives/coreaudio-api/2010/May/msg00240.html
- Decoding / capture: https://lists.apple.com/archives/coreaudio-api/2008/Dec/msg00180.html , https://lists.apple.com/archives/coreaudio-api/2009/Oct/msg00126.html , https://developer.apple.com/documentation/avfaudio/avaudioconverter , https://github.com/mackron/dr_libs/blob/master/dr_mp3.h , https://github.com/lieff/minimp3 , https://discourse.libsdl.org/t/sdl-mixer-use-dr-mp3-instead-of-minimp3-for-default-mp3-support/36377 , https://developer.apple.com/forums/thread/797033 , https://developer.apple.com/documentation/avfaudio/avaudionode/installaudiotap(onbus:buffersize:format:tapprovider:) , https://lists.apple.com/archives/coreaudio-api/2018/Jul/msg00016.html , https://developer.apple.com/forums/thread/769245 , https://developer.apple.com/forums/thread/853348
- VAD: https://github.com/snakers4/silero-vad , https://github.com/snakers4/silero-vad/wiki/Version-history-and-Available-Models , https://huggingface.co/soniqo/Silero-VAD-v5-LiteRT , https://huggingface.co/mlx-community/silero-vad-v6 , https://github.com/TEN-framework/ten-vad , https://arxiv.org/html/2601.17270v1 , https://picovoice.ai/blog/best-voice-activity-detection-vad/ , https://arxiv.org/pdf/2406.15516 , https://github.com/Anwarvic/VAD_Benchmark

Local measurement (a throwaway probe, not kept: Accelerate cblas_sgemm DFT-as-GEMM probe, M2 Max, best of 20).
