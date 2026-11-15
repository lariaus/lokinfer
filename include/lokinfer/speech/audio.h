// Speech front end (phase 3, F1; docs/impl-notes/phase3-plan.md): any PCM -> the canonical model input (float32 mono
// 16 kHz) -> Qwen3-ASR / Whisper-style log-mel features. No codecs: WAV only (the CLI's input), everything else is
// converted beforehand (afconvert / ffmpeg).
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "lokinfer/ir/status.h"

namespace lk::speech {

constexpr int kModelRate = 16000;

// ---- WAV ------------------------------------------------------------------------------------------------------------

struct Wav {
  int rate = 0;
  int channels = 0;
  std::vector<float> samples;  // interleaved, [-1, 1]; frames = samples.size() / channels
  size_t frames() const { return channels ? samples.size() / static_cast<size_t>(channels) : 0; }
};

// RIFF/WAVE: walks the chunks (unknown ones skipped, e.g. afconvert's FLLR, LIST, JUNK; odd sizes padded), `fmt ` PCM /
// IEEE float / WAVE_FORMAT_EXTENSIBLE; PCM 8 (unsigned) / 16 / 24 / 32 bit and float 32 / 64. A `data` size of 0 or
// 0xFFFFFFFF (streamed) means "to the end of the file"; a size past the end is clamped. Anything else (A-law, mu-law,
// ADPCM, RIFX, RF64, AIFF, ...) fails with a "convert it first" message.
Expected<Wav> readWav(const uint8_t* bytes, size_t size);
Expected<Wav> readWavFile(const std::string& path);

// ---- PCM -> canonical -----------------------------------------------------------------------------------------------

// Arithmetic mean of the channels (interleaved input); mono input is copied.
std::vector<float> downmix(const float* pcm, size_t frames, int channels);

// torchaudio.functional.resample(..., resampling_method="sinc_interp_kaiser") in closed form with the "kaiser_best"
// constants (lowpass_filter_width 64, rolloff 0.9475937167399596, beta 14.769656459379492): the same polyphase kernel
// (built in double, stored f32), each phase trimmed to the filter's support (the dropped taps are ~1e-17). Output
// length ceil(n * to / from). from == to returns the input unchanged.
class Resampler {
 public:
  static constexpr int kWidth = 64;
  static constexpr double kRolloff = 0.9475937167399596;
  static constexpr double kBeta = 14.769656459379492;
  // Fails for rates <= 0 or a reduced ratio whose kernel would exceed ~16 M taps (e.g. 16001 Hz: no common factor).
  static Expected<std::shared_ptr<const Resampler>> create(int fromRate, int toRate);
  std::vector<float> process(const float* x, size_t n) const;
  int fromRate() const { return from_; }
  int toRate() const { return to_; }
  size_t taps() const;  // total kernel taps after trimming (cost per output period)

 private:
  Resampler() = default;
  int from_ = 0, to_ = 0;  // full rates
  int orig_ = 0, new_ = 0;  // reduced by the gcd
  int width_ = 0;          // torchaudio's `width` (input samples of padding on the left)
  struct Phase {
    int first = 0;            // offset of the first kept tap within the torchaudio kernel row
    std::vector<float> taps;  // the kept taps
  };
  std::vector<Phase> phases_;  // new_ phases
};

// downmix + resample to kModelRate (16 kHz mono passes through bit-exact). The resampler is cached per rate.
Expected<std::vector<float>> toModelInput(const float* pcm, size_t frames, int rate, int channels);

// ---- log-mel ----------------------------------------------------------------------------------------------------------

// Whisper-style log-mel with Qwen3-ASR's length handling (transformers Qwen3ASRFeatureExtractor): inputs shorter than
// `minSamples` are zero-padded to it; STFT n_fft / hop, periodic Hann, centered with reflect padding, the last frame
// dropped (F = n / hop frames); power spectrum; `nMels` Slaney mel filters over [0, sr / 2] with Slaney area
// normalization; log10(max(., 1e-10)); max(L, max(L) - 8) with the max over the whole input; (L + 4) / 4; the time axis
// padded to a multiple of `padFrames` with 0.0.
struct MelSpec {
  int sampleRate = kModelRate;
  int nMels = 128;
  int nFft = 400;
  int hop = 160;
  int minSamples = 8000;
  int padFrames = 100;  // 2 * n_window
};

struct Features {
  int frames = 0;          // valid frames F (before the pad to padFrames)
  int chunks = 0;          // ceil(F / padFrames)
  std::vector<float> data;  // [chunks, nMels, padFrames] (Qwen3-ASR's encoder input layout)
};

// Precomputed tables (window, DFT matrix, mel filters) for one MelSpec; thread-safe to use concurrently.
class MelExtractor {
 public:
  explicit MelExtractor(const MelSpec& spec);
  ~MelExtractor();
  Features extract(const float* x, size_t n) const;
  const MelSpec& spec() const { return spec_; }

 private:
  MelSpec spec_;
  struct Tables;
  std::unique_ptr<Tables> t_;
};

// Qwen3-ASR's audio-token count for F valid mel frames: 13 * (F / 100) + c(c(c(F % 100))) (0 if F % 100 == 0),
// c(x) = (x - 1) / 2 + 1.
int qwenAudioTokens(int frames);

// ---- long audio ---------------------------------------------------------------------------------------------------------

// qwen-asr's split (= models/qwen3_asr/reference.split_long): while more than maxSamples remain, look within
// +-searchSamples of the boundary for the `window`-sample run with the lowest sum of |x| and cut at its quietest sample.
// Returns the piece boundaries as sample offsets: [0, b1, ..., n].
std::vector<size_t> splitQuiet(const float* x, size_t n, size_t maxSamples, size_t searchSamples, size_t window);

}  // namespace lk::speech
