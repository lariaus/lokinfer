# S10: CPU audio frontend (resample 44.1k -> 16k, Whisper log-mel) - research

Research only (2026-12-09). Nothing here was benchmarked. External code was read for ideas only; never copy it into lokinfer.
Our sources: `src/audio/resample.cpp`, `src/audio/mel.cpp`, `include/lokinfer/audio/audio.h`.
The torch facts come from the local torch 2.14.1 wheel: `torch.__config__.show()` reports `BLAS_INFO=accelerate`,
`USE_MKLDNN=OFF`, and `USE_NNPACK=ON`.

## 1. Resampling 44.1 kHz -> 16 kHz (ours 4.68 ms vs torchaudio 0.25 ms, 2 s clip)

**What torchaudio does.** `resample()` takes `gcd(44100, 16000) = 100`, which gives orig 441 and new 160.
`_get_sinc_resample_kernel` builds one dense row per output phase:
- `width = ceil(64 * 441 / (160 * 0.9476)) = 187`
- `idx = arange(-width, width + orig) / orig`, so each row has **K = 2 * 187 + 441 = 815 taps**
- the result is a weight tensor `[160, 1, 815]`, cached as a module buffer

`_apply_sinc_resample_kernel` pads by `(width, width + orig)`, then calls `conv1d(..., stride=orig)` and reshapes the
160 output channels into time.
Source: https://github.com/pytorch/audio/blob/main/src/torchaudio/functional/functional.py (`_get_sinc_resample_kernel`,
`_apply_sinc_resample_kernel`).

On our build, `torch._C._select_conv_backend` returns **Slow2d** for this shape (checked locally). Slow2d unfolds the
input with im2col, then runs one `cpublas::gemm` on Accelerate sgemm, which uses AMX.
Source: https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/Convolution.cpp and `ConvolutionMM2d.cpp`.

For 2 s of audio, the GEMM is M = 160 phases, N = 200 periods, K = 815, which is **26 M MACs, or 815 MACs per output
sample**. The source comment admits that most taps are ~0 ("filters will be very unbalanced").

It is still fast because it is a single large sgemm at about 100 GMAC/s. Throughput like that comes from AMX or
multi-core sgemm, not from scalar code.

At 48k -> 16k the reduced ratio is 3/1, so the GEMM has M = 1 (a GEMV). That explains why we win at that ratio.

**What we do.** We build the same kernel in double and trim each phase to `|t| < 64`. That leaves **~372 taps per
output, 2.2x fewer MACs than torchaudio**. For 2 s this is 32000 x 372 = 11.9 M MACs, and they run in
`Resampler::output`:
- one output at a time
- a scalar f32->f64 multiply into 4 double accumulators
- `/` and `%` per output, and a separate heap vector per phase

We reach ~2.5 GMAC/s, even with 2 dispatch blocks running in parallel. That is under 1 MAC per cycle per core. One
P-core can do 4 x 4-lane f32 FMA per cycle, and AMX is much faster than that. We do fewer MACs; the loss is entirely
instruction efficiency.

**Other libraries (all polyphase with an exact rational phase count; none matches kaiser_best bit for bit):**
- **speexdsp** (https://github.com/xiph/speexdsp/blob/master/libspeexdsp/resample.c):
  - phase position is tracked as `int_advance` / `frac_advance` (num/den). There is no divide per output.
  - Q10 at 441/160 gives `filt_len = 256 * 441/160` rounded up to 712.
  - it picks a direct table (`den_rate x filt_len`) or a cubic-interpolated oversampled table, whichever uses less
    memory. Here the interpolated table wins, so each tap costs 4 MACs.
  - the inner product is NEON asm with 4 x 4-lane f32 FMA accumulators (`resample_neon.h`).
- **FFmpeg swresample** (https://github.com/FFmpeg/FFmpeg/blob/master/libswresample/resample.c, `resample_template.c`,
  `aarch64/resample.S`):
  - `exact_rational=1` reduces the phase count to the exact denominator (160 here) with `av_reduce`.
  - the filter bank is one flat aligned array, `filter_alloc` per phase. The default `filter_size=32` gives only
    ~89 taps at this ratio.
  - phase stepping is `dst_incr_div/mod`, and the dot product is an NEON `fmla` loop.
- **libsamplerate** (https://github.com/libsndfile/libsamplerate/blob/master/src/src_sinc.c, `calc_output_single`):
  - it rebuilds every coefficient on the fly by linear interpolation in a half-filter table and accumulates in double.
  - it is built for arbitrary or varying ratios, and it is the slow design that our loop most resembles.
- **soxr** (https://github.com/chirlu/soxr, `src/cr.c`, README): a cascade of an FFT (DFT-stage) overlap-save
  oversampling stage and a short polyphase FIR. This makes the per-sample cost close to O(log N) instead of O(taps).
  The cost is latency (README: about 1000 samples at 44.1 -> 48k) and a different filter.

**Levers for our code:**
- **(a) Zero-copy polyphase sgemm.**
  - In torchaudio's layout, output period q reads padded input `[q*441, q*441 + 815)`.
  - Pad K to 882 = 2 x 441 with zero taps and split it into two chunks of 441.
  - Chunk c of row q is padded row `q + c` of the input seen as a `[*, 441]` matrix with `lda = 441`. Strides are
    legal, so no im2col copy is needed.
  - Run 2 `cblas_sgemm` calls (beta 0, then beta 1): `[Q x 441] x [441 x 160]`. That is 28 M MACs on AMX, about the
    same work as torchaudio.
  - Costs: f32 accumulation, like torchaudio itself, instead of our double accumulation. The weight matrix takes
    882 x 160 x 4 B = 565 KB.
  - Streaming must stay bit-exact. Reuse the mel trick: fixed-shape sgemm blocks aligned to absolute periods, because
    the iPhone sgemm row bits depend on M.
- **(b) NEON f32 phase-major dot.**
  - Pack all phases into one contiguous array, each padded to a multiple of 16 taps, and keep the trimmed ~372 taps.
  - Loop over phases first, then periods. One phase's 1.5 KB of taps stays in registers/L1 while the loop walks over q.
  - Use 4-8 vector accumulators and step phases with an integer `frac_advance` counter.
  - Expected 5-15x on one core. The sum order is fixed per output, so streaming stays bit-exact without block shapes.
- **(c) Parallelism granularity.** `kBlock = 16384` outputs gives a 2 s clip only 2 blocks. Smaller blocks (~2-4 k
  outputs) would let 8 threads help on short clips.

## 2. Whisper log-mel, n_fft 400 / hop 160 / 128 mels (ours 0.76 ms vs 0.31 ms, 2 s, 1 thread; torch wins at 8 threads)

**What we do** (`MelExtractor::rawFrames`):
- the DFT is a dense GEMM `[64 x 400] x [400 x 402]`: **160 k MACs per frame**.
- the mel step is a dense GEMM `[64 x 201] x [201 x 128]`: 25.7 k MACs per frame.
- a fixed `kBlock = 64`, so a 2 s clip (200 frames) computes 256 rows, 28 % of them zeros.
- no threading of our own. AMX is one unit per CPU cluster, so threading an AMX GEMM stops scaling once each cluster's
  unit is busy.

**What torch does.**
- `torchaudio.functional.spectrogram` calls `torch.stft` (reflect pad, strided frames, window).
- ATen's `SpectralOps.cpp` sends the r2c to **pocketfft** when `AT_POCKETFFT_ENABLED`. MKL is off on macOS arm64. The
  call passes no thread count, so pocketfft's `nthreads = 1` applies.
- pocketfft's `general_r2c` still **vectorizes across transforms**: `VLEN<float> = 4` on NEON copies 4 frames into SIMD
  lanes, so every butterfly is a vertical op with no shuffles.
- `rfftp` factors 400 as 4 x 4 x 5 x 5 (`radf4`/`radf5`). That is roughly 2.5 N log2 N, about **9 k flops per frame**,
  versus our 320 k.
- Mel is a dense `torch.matmul(spec^T, fb)` on Accelerate sgemm.
- Sources: https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/mkl/SpectralOps.cpp,
  https://github.com/mreineck/pocketfft/blob/cpp/pocketfft_hdronly.h (`VLEN`, `general_r2c`, `rfftp::factorize`),
  torchaudio `transforms/_transforms.py` (`MelScale.forward`).
- At 8 threads torch's elementwise ops and sgemm parallelize, while our path stays serial.

**whisper.cpp** (https://github.com/ggml-org/whisper.cpp/blob/master/src/whisper.cpp, `fft`, `dft`,
`log_mel_spectrogram_worker_thread`):
- a recursive radix-2 FFT with a shared 400-entry sin/cos table. At an odd length (25) it falls back to an O(N^2)
  `dft`, so 400 becomes 16 x DFT-25.
- threads take frames round-robin (`i += n_threads`).
- the mel step is a scalar dense dot (4-way unrolled, double sum).
- simple and threaded, but not SIMD: a design reference for threading only.

**Accelerate and n = 400 (checked locally on this macOS SDK).**
- `vDSP_DFT_zrop_CreateSetup`, `vDSP_DFT_zop_CreateSetup` and `vDSP_DFT_Interleaved_CreateSetup` (c2c and r2c) all
  **return NULL for 25, 50, 100, 200 and 400**. 480 and 512 succeed.
- The header says zop/zrop lengths are `f * 2^n` with f in {1, 3, 5, 15}, so 400 = 25 x 16 is out.
- The header also claims Interleaved supports `5*5 * 2^n`, but the call still fails. Apple has acknowledged that this
  documentation is wrong: https://developer.apple.com/forums/thread/812415.
- `vDSP_fft_zrip` is power-of-2 only.
- **Zero-padding to 512 is not an option.** It changes the bin grid (31.25 Hz instead of 40 Hz), so the Slaney filters
  and the reference values no longer match.
- Exact options with vDSP:
  - Bluestein (chirp-z) through 1024-point FFTs: about 50 k flops per frame, still 3x under our GEMM.
  - or **400 = 5 x 80**: 80 = 5 x 2^4 is a supported zop length, so run 5 vDSP DFT-80s plus our own radix-5 + twiddle
    stage. Packing real input as a 200-point complex sequence (200 = 5 x 40, also supported) halves the work.

**GEMM mel filterbank via BLAS/AMX.**
- A dense filterbank is what torchaudio does, and it is reasonable on AMX.
- But Slaney triangles have at most 2 nonzeros per bin, about 400 nonzeros per frame instead of 25.7 k.
- A sparse per-filter `[start, len]` range apply on NEON costs about the same as the power-spectrum step. It also has a
  fixed sum order, which helps bit-exact streaming.
- Keep the GEMM only if the DFT stays on AMX in the same block.

## Ranked experiments

**Resampler (44.1k -> 16k)**
1. NEON f32 phase-major polyphase dot (lever b). Expected 5-15x on 1 core, from ~0.6 to ~6+ MAC per cycle.
   - Streaming stays bit-exact with no block-shape constraints.
   - Check parity against torchaudio's f32 output.
2. Zero-copy two-chunk sgemm (lever a). Torchaudio's own mechanism without im2col: about 0.15-0.25 ms for 2 s on AMX.
   - Needs fixed-shape blocks for streaming == batch on the iPhone.
   - A/B it against #1 at 2 s and 30 s.
3. Smaller dispatch blocks (~2-4 k outputs) with integer `frac_advance` stepping (no `/` or `%`), applied on top of
   the winner. This one matters for the 8-thread and long-input cells.

**Log-mel (n_fft 400)**
1. Our own mixed-radix (4 x 4 x 5 x 5) real FFT, vectorized 4 frames per NEON register (SoA). This is the pocketfft
   idea, written ourselves.
   - Cuts the DFT from 160 k MACs to ~9 k flops per frame. Expected: the 1-thread 2 s cell drops well under 0.3 ms.
   - Fallback if it is too much code: vDSP DFT-80 (or complex-packed DFT-40) plus our radix-5 stage.
2. Sparse Slaney filter apply plus a small fixed block (8-16 frames), fusing window, FFT, power, mel and log10 per
   block in L1. Removes the 25.7 k MACs per frame and the 28 % padded-row waste of `kBlock = 64`.
3. `dispatch_apply` over absolute-aligned frame blocks. The NEON FFT scales per core where the AMX GEMM does not.
   Targets the 8-thread cells up to 20 min. The block alignment already keeps results bit-identical for any split.
