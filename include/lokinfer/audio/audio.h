// Generic audio front end (docs/impl-notes/qwen3-asr-e2e-plan.md S2; first written as the speech front end, phase 3
// F1): any PCM -> the model's canonical input (float32 mono at the spec's rate) -> features, for any audio-input model.
// The model folder describes its recipe as an AudioSpec (JSON, "inputs.audio" in the manifest); the knobs cover the
// Whisper / Qwen3-ASR family and the common variants (HTK mel, magnitude spectra, natural log, no normalization).
// Streaming: StreamingLogMel gives, after every push, exactly the batch features of all samples so far.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "lokinfer/ir/status.h"

namespace lk::json { struct Value; }

namespace lk::audio {

constexpr int kModelRate = 16000;

// ---- files ----------------------------------------------------------------------------------------------------------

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
// Any file the platform decodes (WAV through readWav; m4a / AAC, mp3, flac, aiff, caf ... through Apple's ExtAudioFile),
// as interleaved float32 at the file's own rate and channel count.
Expected<Wav> readAudioFile(const std::string& path);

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
  // GEMM path (new_ >= kGemmMinNew, e.g. 44.1 -> 16 kHz = 441 / 160): the dense kernel [chunks_ * orig_, new_] and
  // outputs in blocks of kPeriods periods aligned to absolute period indices, each block = chunks_ sgemms of fixed shape
  // [kPeriods, orig_] x [orig_, new_] reading the padded input in place (lda = orig_). Fixed shape + alignment = the
  // same bits for an output whatever the call or push pattern (the iPhone's sgemm differs by M).
  static constexpr int kGemmMinNew = 16;
  static constexpr int kPeriods = 16;
  bool gemm_ = false;
  int chunks_ = 0;
  std::vector<float> dense_;
  // periods [q0, q0 + kPeriods) of an input of n samples, x holding samples [base, ...) (all samples the block reads
  // that are < n must be present); writes kPeriods * new_ outputs to y. scratch: (kPeriods + chunks_) * orig_ floats.
  void block(const float* x, int64_t base, size_t n, size_t q0, float* scratch, float* y) const;
  friend class ResamplerStream;
  // Output m of an input of n samples (n = the input's total length: past it the taps read zeros). A fixed summation
  // order (not vDSP_dotpr, whose order may depend on length / alignment), so the stream gives the same bits.
  float output(const float* x, int64_t base, size_t n, size_t m) const;
};

// Streaming resampling with the same output as Resampler::process on the whole input, bit for bit: an output is emitted
// once every input sample under its taps exists (latency ~ the kernel half width: 64 / rolloff input periods of the
// slower rate, ~4 ms at 48 -> 16 kHz); finish() emits the rest with the end-of-input zero padding, up to
// ceil(n * to / from) outputs. Keeps only the input still under future taps.
class ResamplerStream {
 public:
  explicit ResamplerStream(std::shared_ptr<const Resampler> r);
  void push(const float* x, size_t n, std::vector<float>& out);  // appends the outputs now final
  void finish(std::vector<float>& out);                          // the tail; the stream is then reset
  size_t inputSamples() const { return n_; }

 private:
  std::shared_ptr<const Resampler> r_;
  std::vector<float> buf_;  // input samples [base_, n_)
  int64_t base_ = 0;
  size_t n_ = 0;            // input samples pushed
  size_t next_ = 0;         // next output index (GEMM path: a multiple of new_ * kPeriods until finish)
  std::vector<float> scratch_, ybuf_;
};

// downmix + resample to kModelRate (16 kHz mono passes through bit-exact). The resampler is cached per rate.
Expected<std::vector<float>> toModelInput(const float* pcm, size_t frames, int rate, int channels);

// ---- log-mel ----------------------------------------------------------------------------------------------------------

// Log-mel features. The defaults are Whisper's / Qwen3-ASR's (transformers Qwen3ASRFeatureExtractor): inputs shorter
// than `minSamples` are zero-padded to it (the padding counts as valid frames); STFT n_fft / hop, periodic Hann,
// centered with reflect padding, the last frame dropped (F = n / hop frames); power spectrum; `nMels` Slaney mel filters
// over [fMin, fMax] with Slaney area normalization; log10(max(., 1e-10)); max(L, max(L) - 8) with the max over the
// whole input; (L + 4) / 4; the time axis padded to a multiple of `padFrames` with `padValue`.
struct MelSpec {
  int sampleRate = kModelRate;
  int nMels = 128;
  int nFft = 400;
  int hop = 160;
  int minSamples = 8000;
  int padFrames = 100;  // 2 * n_window; 1 = no time padding
  // variants (transformers.audio_utils spectrogram / mel_filter_bank semantics)
  enum class Window { Hann, Hamming } window = Window::Hann;
  bool periodicWindow = true;      // false: symmetric (denominator n_fft - 1)
  bool center = true;              // pad n_fft / 2 on both sides; false: frames start at sample 0 (1 + (n - n_fft) / hop)
  bool reflectPad = true;          // center padding: reflect (true) or zeros
  bool dropLastFrame = true;       // Whisper / Qwen drop the last centered frame
  float power = 2.0f;              // 2 = power spectrum, 1 = magnitude
  enum class MelScale { Slaney, Htk } melScale = MelScale::Slaney;
  bool slaneyNorm = true;          // area normalization of each filter
  double fMin = 0.0, fMax = 0.0;   // 0 = sampleRate / 2
  enum class Log { Log10, Ln, None } log = Log::Log10;
  float logFloor = 1e-10f;
  bool floorAdd = false;           // log(x + floor) instead of log(max(x, floor))
  enum class Norm { Whisper, None } norm = Norm::Whisper;
  float dynamicRange = 8.0f, normOffset = 4.0f, normScale = 0.25f;  // Whisper: (max(L, max - 8) + 4) / 4
  float padValue = 0.0f;
  // false where the normalization needs statistics the stream cannot have (none of the current kinds)
  bool streamable() const { return true; }
};

struct Features {
  int frames = 0;           // valid frames F (before the pad to padFrames)
  int chunks = 0;           // ceil(F / padFrames)
  std::vector<float> data;  // [chunks, nMels, padFrames] (Qwen3-ASR's encoder input layout)
};

// Precomputed tables (window, DFT matrix, mel filters) for one MelSpec; thread-safe to use concurrently.
class MelExtractor {
 public:
  explicit MelExtractor(const MelSpec& spec);
  ~MelExtractor();
  // threads: 0 = all cores for long inputs (>= 32 blocks of 64 frames, ~20 s), 1 = the calling thread only. The bits
  // never depend on it (every 64-frame block is computed alone at a fixed shape).
  Features extract(const float* x, size_t n, int threads = 0) const;
  const MelSpec& spec() const { return spec_; }

  // The building blocks (extract = frameCount + rawFrames over all frames + normalize; StreamingLogMel reuses them so
  // both give bit-identical values):
  int frameCount(size_t n) const;  // F for n input samples (after the minSamples pad)
  // Log-mel rows [f1 - f0, nMels] (before the whole-input normalization) of frames [f0, f1) of x[0, n) (n already
  // >= minSamples). Every row depends only on its own samples: any split of the frame range gives the same bits.
  void rawFrames(const float* x, size_t n, int f0, int f1, float* out, int threads = 0) const;
  // The features of raw rows [F, nMels] whose maximum is `maxLog` (normalization + layout + time pad).
  Features normalize(const float* raw, int F, float maxLog) const;
  // normalize() of rows [from, F) into `out`, which already holds rows [0, from) normalized with the same maxLog
  // (out grows to F frames; new chunk space is padValue). Bit-identical to normalize() of all F rows.
  void normalizeRows(const float* raw, int from, int F, float maxLog, Features& out) const;
  // The last frame index + 1 whose window lies inside x[0, n): later samples never change frames below it.
  int stableFrames(size_t n) const;

 private:
  MelSpec spec_;
  struct Tables;
  std::unique_ptr<Tables> t_;
};

// Streaming features: push samples (at the spec's rate, mono) in any sizes; features() always equals
// MelExtractor::extract(all samples so far) bit for bit. Rows whose window is complete are computed once and cached;
// the few rows at the right edge (reflect padding sees the current end) and inputs shorter than minSamples are
// recomputed on demand. The whole-input normalization (Whisper's max clamp) is applied when features are read.
class StreamingLogMel {
 public:
  explicit StreamingLogMel(std::shared_ptr<const MelExtractor> ex);
  void push(const float* x, size_t n);
  void reset();
  size_t samples() const { return pcm_.size(); }
  // The features of all samples so far (= MelExtractor::extract of them, bit for bit). Incremental: only rows that are
  // new, or edge rows recomputed against the current end, are normalized again, unless the clamp (maxLog) moved; the
  // reference stays valid until the next push / reset.
  const Features& features();
  // Raw (pre-normalization) rows of all frames so far, [frames, nMels], and their maximum (after features()).
  const std::vector<float>& raw() const { return raw_; }
  float maxLog() const { return max_; }
  int cachedFrames() const { return stable_; }

 private:
  std::shared_ptr<const MelExtractor> ex_;
  std::vector<float> pcm_;
  std::vector<float> raw_;  // [frames, nMels]: stable rows then the edge rows of the last features() call
  int stable_ = 0;          // rows of raw_ that no future sample changes
  float stableMax_ = -1e30f, max_ = -1e30f;
  Features norm_;               // normalized output of the last features() call
  int normDone_ = 0;            // rows of norm_ final for normMax_ (the stable rows at that call)
  float normMax_ = -1e30f;
};

// Audio-token count of an audio-input model for F valid frames, by formula name ("qwen3_asr": Qwen3-ASR's
// 13 * (F / 100) + c(c(c(F % 100))), c(x) = (x - 1) / 2 + 1).
int qwenAudioTokens(int frames);
Expected<int> audioTokens(const std::string& formula, int frames);

// ---- the model's recipe ---------------------------------------------------------------------------------------------

// What a model folder's manifest says about its audio input ("inputs.audio"): sample rate, channel handling, the
// resampler, the features, the token formula and the encoder's window (for streaming reuse). Unknown keys fail.
struct AudioSpec {
  int sampleRate = kModelRate;
  std::string channels = "mean";         // mean of the channels (the only one so far)
  std::string resample = "kaiser_best";  // torchaudio sinc_interp_kaiser "kaiser_best" (the only one so far)
  std::string features = "log_mel";      // log_mel (kaldi_fbank / raw: later models)
  MelSpec mel;
  std::string tokens = "qwen3_asr";
  int encoderWindowFrames = 800;         // frames per encoder attention window (Qwen3-ASR: 8 s); 0 = whole input
  static Expected<AudioSpec> fromJson(const json::Value& v);
  json::Value toJson() const;
  static AudioSpec qwen3Asr();           // the defaults above
};

// ---- long audio ---------------------------------------------------------------------------------------------------------

// qwen-asr's split (= models/qwen3_asr/reference.split_long): while more than maxSamples remain, look within
// +-searchSamples of the boundary for the `window`-sample run with the lowest sum of |x| and cut at its quietest sample.
// Returns the piece boundaries as sample offsets: [0, b1, ..., n].
std::vector<size_t> splitQuiet(const float* x, size_t n, size_t maxSamples, size_t searchSamples, size_t window);

}  // namespace lk::audio
