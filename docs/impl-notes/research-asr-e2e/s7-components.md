# S7 component benches: log-mel, resampler, streaming detokenizer (research 2026-12-08)

Bench: bench/components/asr_frontend.py (results perf/asr-components.json). Research = one agent pass reading the
source and PRs below; decisions at the end.

## Log-mel (n_fft 400, hop 160, 128 mels, log10 / max - 8 / (x + 4) / 4)

- HF WhisperFeatureExtractor: `_np_extract_fbank_features` / `_torch_extract_fbank_features` (`__call__` takes the
  torch path when torch is installed), pads to 30 s, drops the last STFT frame, per-clip max - 8 clamp
  (transformers/models/whisper/feature_extraction_whisper.py). torch STFT ~4x numpy (transformers PR 26119);
  faster-whisper PR 1106: 30 s on 4 threads torch 5.66 ms, numpy 10.36 ms; PR 1750 (open): blocked STFT (256
  frames) 20-40 % faster, 1 h of audio 1 GiB instead of 3.5 GiB; transformers PR 47351: a non-contiguous
  `stft[..., :-1]` made the mel matmul ~8x slower.
- whisper.cpp `log_mel_spectrogram` (src/whisper.cpp): own radix-2 FFT, 400 = 16 x 25 falls back to an O(N^2) size-25
  DFT, frames split across n_threads, always pads 30 s. kaldi-native-fbank WhisperFeatureComputer: same FFT; log /
  clamp / scale left to the caller. mlx-whisper `log_mel_spectrogram`: lazy (mx.eval in the timed span), GPU default.
- Accelerate: vDSP_DFT_zrop_CreateSetup only takes f * 2^n with f in {3, 5, 15}: no 400-point real DFT (Apple docs +
  developer forum thread 812415). librosa: pass pad_mode="reflect" (its default is constant); torchaudio
  MelSpectrogram: mel_scale / norm "slaney". numpy >= 2 runs f32 FFTs natively (pocketfft C++).

## Resampler (44.1 / 48 kHz -> 16 kHz)

- python-soxr README (10 s 48k -> 44.1k): soxr HQ 10.8 ms, torchaudio 13.8, soxr VHQ 14.5, scipy 21.3, resampy
  kaiser_fast 108, libsamplerate sinc_medium 223, resampy kaiser_best 310, libsamplerate sinc_best 794. python-soxr
  is single-threaded (OpenMP off), PFFFT.
- librosa >= 0.10 defaults to soxr_hq; kaiser_best goes through resampy (numba JIT: warm up). torchaudio
  functional.resample rebuilds its kernel per call, transforms.Resample caches it; kaiser_best in torchaudio =
  sinc_interp_kaiser, width 64, rolloff 0.9476, beta 14.77 (= our recipe, the english-practice reference's path).

## Streaming detokenizer (byte-level BPE, Qwen)

- tokenizers DecodeStream (Rust PR 1677, Python 1678, multi-id 1856; API changing in 2807: pin the version). vLLM
  v1 detokenizer.py (Fast = DecodeStream, Slow = prefix_offset / read_offset incremental, U+FFFD hold-back);
  vLLM PR 67153 / 51281 (priming cost), PR 65444 (O(n) `output_text +=` per token). transformers TextStreamer
  re-decodes its cache every token: quadratic on long lines. llama.cpp common_token_to_piece: raw bytes, the caller
  buffers partial UTF-8.

## Decisions

- Inputs: the E2E scenarios' PCM (clip-2s / 30s / 5min / 20min); 44.1 / 48 kHz inputs made with soxr VHQ (untimed);
  detokenizer ids = the reference transcripts (clip-5min 940, clip-20min 3968 tokens), a 32k tiling and a
  multi-byte mix (CJK, emoji, accents; 1480 tokens).
- Single thread for the primary rows (OMP / VECLIB / OPENBLAS / MKL / NUMBA = 1, torch.set_num_threads(1)), --threads N
  for P-core rows. Warm-up 1 call + 0.5 s; >= 30 calls or >= 2 s, median.
- Accuracy before speed: mel vs HF numpy (max |diff| <= 1e-3; measured 1e-5 for lokinfer, hf-torch, torch.stft,
  librosa, torchaudio); resampler vs torchaudio kaiser_best (lokinfer batch + 10 ms stream: <= 2e-6; resampy
  kaiser_best differs by 4e-3 and soxr / libsamplerate by 1.5-2.3e-3: other recipes, speed reference only);
  detokenizer: concatenated pieces == decode(all) (all rows pass, incl. the multi-byte mix).
- Rows: lokinfer, HF numpy / torch, librosa, torch.stft, torchaudio (mel); lokinfer batch / 10 ms stream, torchaudio
  functional / transform, resampy, soxr HQ / VHQ, libsamplerate (resampler); lokinfer StreamDecoder, tokenizers
  DecodeStream, naive re-decode (<= 5k tokens). Not yet: whisper.cpp / kaldi-native-fbank mel rows (C API / output
  convention to verify), streaming mel timing (needs a pure timing binding: build after the Mac records),
  iPhone rows. Note: lokinfer's StreamDecoder loop runs in C++ (one binding call), DecodeStream is one Python call per
  token: both are what a caller of each library does.

## Results (2026-12-09 01:44, Mac, perf/asr-components.json)

Same-recipe ranking only (soxr / libsamplerate / resampy are other recipes: speed references, not ranked). 20 min
references were not run (linear in length, > 1 h single-thread: the clip-5min rows give their rate).
'lokinfer' resample = Resampler::process (16k-output blocks on all cores); 'lokinfer-1-thread' = one-push stream.

| component | case | lokinfer (ms) | best same-recipe reference (ms) | |
|---|---|---|---|---|
| log-mel | clip-2s | lokinfer 0.158 | torch.stft 0.304 | #1 |
| log-mel | clip-30s | lokinfer 1.809 | torchaudio 3.406 | #1 |
| log-mel | clip-5min | lokinfer 19.264 | torchaudio 36.556 | #1 |
| log-mel | clip-20min | lokinfer 79.563 | torchaudio 143.975 | #1 |
| resample | clip-2s@48000 | lokinfer 2.048 | torchaudio.Resample 14.381 | #1 |
| resample | clip-30s@48000 | lokinfer 7.823 | torchaudio.functional 193.823 | #1 |
| resample | clip-5min@48000 | lokinfer 66.968 | torchaudio.Resample 2514.233 | #1 |
| resample | clip-20min@48000 | lokinfer 266.099 | - (not run) | #1 |
| resample | clip-2s@44100 | lokinfer 1.906 | torchaudio.Resample 0.254 | LOSS |
| resample | clip-30s@44100 | lokinfer 7.219 | torchaudio.Resample 4.052 | LOSS |
| resample | clip-5min@44100 | lokinfer 61.810 | torchaudio.Resample 89.771 | #1 |
| resample | clip-20min@44100 | lokinfer 245.433 | - (not run) | #1 |
| detokenizer | clip-5min | lokinfer StreamDecoder 0.057 | tokenizers DecodeStream 0.703 | #1 |
| detokenizer | clip-20min | lokinfer StreamDecoder 0.259 | tokenizers DecodeStream 2.976 | #1 |
| detokenizer | 32k | lokinfer StreamDecoder 2.127 | tokenizers DecodeStream 24.503 | #1 |
| detokenizer | mixed-utf8 | lokinfer StreamDecoder 0.092 | tokenizers DecodeStream 1.068 | #1 |

P-cores (8 threads):

| component | case | lokinfer (ms) | best same-recipe reference (ms) | |
|---|---|---|---|---|
| log-mel | clip-2s | lokinfer 0.166 | torch.stft 0.402 | #1 |
| log-mel | clip-30s | lokinfer 1.843 | torchaudio 2.061 | #1 |
| log-mel | clip-5min | lokinfer 19.509 | torchaudio 16.657 | LOSS |
| log-mel | clip-20min | lokinfer 79.681 | torchaudio 63.683 | LOSS |
| resample | clip-2s@48000 | lokinfer 2.042 | torchaudio.Resample 3.532 | #1 |
| resample | clip-30s@48000 | lokinfer 7.811 | torchaudio.functional 47.694 | #1 |
| resample | clip-5min@48000 | lokinfer 66.955 | torchaudio.functional 788.662 | #1 |
| resample | clip-20min@48000 | lokinfer 265.497 | - (not run) | #1 |
| resample | clip-2s@44100 | lokinfer 1.927 | torchaudio.Resample 0.308 | LOSS |
| resample | clip-30s@44100 | lokinfer 7.280 | torchaudio.Resample 1.445 | LOSS |
| resample | clip-5min@44100 | lokinfer 62.276 | torchaudio.Resample 20.862 | LOSS |
| resample | clip-20min@44100 | lokinfer 246.796 | - (not run) | #1 |
| detokenizer | clip-5min | lokinfer StreamDecoder 0.058 | tokenizers DecodeStream 0.711 | #1 |
| detokenizer | clip-20min | lokinfer StreamDecoder 0.261 | tokenizers DecodeStream 2.996 | #1 |
| detokenizer | 32k | lokinfer StreamDecoder 2.128 | tokenizers DecodeStream 24.674 | #1 |
| detokenizer | mixed-utf8 | lokinfer StreamDecoder 0.091 | tokenizers DecodeStream 1.069 | #1 |

Log-mel rows re-measured 2026-12-09 03:45: the clip-2s "fixed per-call cost" was the bench binding rebuilding the extractor
tables (f64 DFT basis) and parsing the spec on every call; the pipeline builds them once at load, like torchaudio's
module. The bindings now cache the extractor per spec (python/ext/speech.cpp), so the rows time the features only.
Resampler rows re-measured 2026-12-09 04:07: same artifact, the bindings built the kaiser filter per call (44.1 kHz: 2.7 ms);
now cached per rate as the pipeline does (44.1k 2 s 4.68 -> 1.91 ms; real loss to torchaudio.Resample remains).

Losers -> S10 leads: log-mel is single-threaded (8 threads: torchaudio wins 5 min and 20 min by 1.2-1.25x);
resampler at 44.1 kHz (torchaudio.Resample: conv1d with the cached kernel, stride = orig; scratch prototype of 2
strided sgemms: 2 s 0.052 ms, see docs/optimization-diaries/pipeline-audio-frontend.md).
