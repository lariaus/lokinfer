// Log-mel features (S2 generic front end; first written for phase 3 F1): transformers' Qwen3ASRFeatureExtractor
// (Whisper log-mel + Qwen's length handling) by default, plus the common variants (transformers.audio_utils semantics).
// The n_fft-point real DFT is a matrix product (frames x n_fft) * (n_fft x 2 * (n_fft / 2 + 1)) on Accelerate's BLAS:
// n_fft = 400 = 25 * 16 is not a vDSP FFT length, and the GEMM runs on the AMX units at a fraction of a millisecond
// per second of audio. Tables are built in double and stored f32, as transformers builds the mel filters (numpy f64)
// and torch runs the STFT in f32. Accelerate's sgemm gives each output row the same bits whatever the block of rows
// it is computed in (checked 2026-12-08, block sizes 1..4096 and offsets; tests/unit/test_audio.cpp re-checks it on
// every device): the streaming extractor relies on it.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <thread>

#include "lokinfer/audio/audio.h"

namespace lk::audio {
namespace {

double hzToMel(double f, MelSpec::MelScale s) {
  if (s == MelSpec::MelScale::Htk) return 2595.0 * std::log10(1.0 + f / 700.0);
  const double logstep = 27.0 / std::log(6.4);
  return f >= 1000.0 ? 15.0 + std::log(f / 1000.0) * logstep : 3.0 * f / 200.0;
}
double melToHz(double m, MelSpec::MelScale s) {
  if (s == MelSpec::MelScale::Htk) return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0);
  const double logstep = std::log(6.4) / 27.0;
  return m >= 15.0 ? 1000.0 * std::exp(logstep * (m - 15.0)) : 200.0 * m / 3.0;
}

// Frames per GEMM block. Blocks are aligned to absolute frame indices and always run at this exact shape (rows outside
// the request are zeros): a row's bits then depend only on its own samples and its position in the block, never on the
// call's range. Streaming == batch needs that: the iPhone's sgemm gives different bits for the same row at a different
// M (the Mac's did not), and vForce's tail path may differ from its SIMD body.
constexpr int kBlock = 64;

}  // namespace

struct MelExtractor::Tables {
  int bins = 0;                 // n_fft / 2 + 1
  std::vector<float> window;    // [n_fft]
  std::vector<float> basis;     // [n_fft, 2 * bins]: cos | sin columns
  std::vector<float> filters;   // [bins, n_mels]
};

MelExtractor::MelExtractor(const MelSpec& spec) : spec_(spec), t_(std::make_unique<Tables>()) {
  const int N = spec.nFft, nb = N / 2 + 1, M = spec.nMels;
  t_->bins = nb;
  t_->window.resize(static_cast<size_t>(N));
  const double den = spec.periodicWindow ? N : N - 1;
  const double a0 = spec.window == MelSpec::Window::Hann ? 0.5 : 0.54;
  for (int i = 0; i < N; ++i)
    t_->window[static_cast<size_t>(i)] = static_cast<float>(a0 - (1.0 - a0) * std::cos(2.0 * M_PI * i / den));
  t_->basis.resize(static_cast<size_t>(N) * 2 * nb);
  for (int i = 0; i < N; ++i)
    for (int k = 0; k < nb; ++k) {
      // exact angle reduction: (i * k) mod N keeps the argument small (cos / sin accurate to the last bit)
      const double a = 2.0 * M_PI * static_cast<double>((static_cast<int64_t>(i) * k) % N) / N;
      t_->basis[static_cast<size_t>(i) * 2 * nb + k] = static_cast<float>(std::cos(a));
      t_->basis[static_cast<size_t>(i) * 2 * nb + nb + k] = static_cast<float>(std::sin(a));
    }
  // transformers.audio_utils.mel_filter_bank(nb, M, fMin, fMax, sr, norm, mel_scale)
  const double fMax = spec.fMax > 0 ? spec.fMax : spec.sampleRate / 2.0;
  const double melMin = hzToMel(spec.fMin, spec.melScale), melMax = hzToMel(fMax, spec.melScale);
  std::vector<double> ff(static_cast<size_t>(M) + 2);
  for (int i = 0; i < M + 2; ++i)
    ff[static_cast<size_t>(i)] = melToHz(melMin + (melMax - melMin) * i / (M + 1), spec.melScale);
  t_->filters.assign(static_cast<size_t>(nb) * M, 0.0f);
  for (int k = 0; k < nb; ++k) {
    const double f = static_cast<double>(spec.sampleRate / 2) * k / (nb - 1);  // np.linspace(0, sr // 2, nb)
    for (int m = 0; m < M; ++m) {
      const double down = -(ff[static_cast<size_t>(m)] - f) / (ff[static_cast<size_t>(m) + 1] - ff[static_cast<size_t>(m)]);
      const double up = (ff[static_cast<size_t>(m) + 2] - f) / (ff[static_cast<size_t>(m) + 2] - ff[static_cast<size_t>(m) + 1]);
      const double tri = std::max(0.0, std::min(down, up));
      const double enorm = spec.slaneyNorm ? 2.0 / (ff[static_cast<size_t>(m) + 2] - ff[static_cast<size_t>(m)]) : 1.0;
      t_->filters[static_cast<size_t>(k) * M + m] = static_cast<float>(tri * enorm);
    }
  }
}

MelExtractor::~MelExtractor() = default;

int MelExtractor::frameCount(size_t n) const {
  n = std::max(n, static_cast<size_t>(spec_.minSamples));
  const size_t N = static_cast<size_t>(spec_.nFft), hop = static_cast<size_t>(spec_.hop);
  if (spec_.center) return static_cast<int>(n / hop + (spec_.dropLastFrame ? 0 : 1));
  return n < N ? 0 : static_cast<int>(1 + (n - N) / hop);
}

int MelExtractor::stableFrames(size_t n) const {
  if (n < static_cast<size_t>(spec_.minSamples)) return 0;  // the zero pad to minSamples moves with every sample
  const int64_t N = spec_.nFft, hop = spec_.hop, half = spec_.center ? N / 2 : 0;
  // frame f reads original samples [f * hop - half, f * hop - half + N): stable once they all exist (the right reflect
  // pad of a centered frame reads x[n - 2 ...], which moves with n)
  const int64_t last = static_cast<int64_t>(n) - N + half;  // largest f * hop allowed
  const int64_t s = last < 0 ? 0 : last / hop + 1;
  return static_cast<int>(std::min<int64_t>(s, frameCount(n)));
}

void MelExtractor::rawFrames(const float* x, size_t n, int f0, int f1, float* out, int threads) const {
  const int N = spec_.nFft, hop = spec_.hop, nb = t_->bins, M = spec_.nMels;
  const int half = spec_.center ? N / 2 : 0;
  const bool reflect = spec_.reflectPad;
  // sample i of the padded signal (torch.stft center=True: reflect or zero padding)
  auto at = [&](int64_t i) -> float {
    int64_t s = i - half;
    if (s < 0) {
      if (!reflect) return 0.0f;
      s = -s;
    }
    if (s >= static_cast<int64_t>(n)) {
      if (!reflect) return 0.0f;
      s = 2 * (static_cast<int64_t>(n) - 1) - s;
    }
    return x[s];
  };
  // blocks [bA, bB) (indices of 64-frame blocks overlapping [f0, f1)), each with its own buffers
  auto run = [&](int bA, int bB) {
  std::vector<float> frames(static_cast<size_t>(kBlock) * N), spec(static_cast<size_t>(kBlock) * 2 * nb),
      power(static_cast<size_t>(kBlock) * nb), mel(static_cast<size_t>(kBlock) * M);
  for (int b0 = bA * kBlock; b0 < bB * kBlock; b0 += kBlock) {
    const int lo = std::max(f0, b0) - b0, hi = std::min(f1, b0 + kBlock) - b0;  // requested rows of this block
    for (int f = 0; f < kBlock; ++f) {
      float* row = frames.data() + static_cast<size_t>(f) * N;
      if (f < lo || f >= hi) {
        std::fill(row, row + N, 0.0f);
        continue;
      }
      const int64_t start = static_cast<int64_t>(b0 + f) * hop;  // in padded coordinates
      if (start >= half && start + N - half <= static_cast<int64_t>(n)) {
        vDSP_vmul(x + (start - half), 1, t_->window.data(), 1, row, 1, static_cast<vDSP_Length>(N));
      } else {
        for (int i = 0; i < N; ++i) row[i] = at(start + i) * t_->window[static_cast<size_t>(i)];
      }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, kBlock, 2 * nb, N, 1.0f, frames.data(), N,
                t_->basis.data(), 2 * nb, 0.0f, spec.data(), 2 * nb);
    for (int f = 0; f < kBlock; ++f) {
      const float* re = spec.data() + static_cast<size_t>(f) * 2 * nb;
      const float* im = re + nb;
      float* p = power.data() + static_cast<size_t>(f) * nb;
      if (spec_.power == 2.0f) {
        for (int k = 0; k < nb; ++k) p[k] = re[k] * re[k] + im[k] * im[k];
      } else {
        for (int k = 0; k < nb; ++k) p[k] = std::pow(std::sqrt(re[k] * re[k] + im[k] * im[k]), spec_.power);
      }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, kBlock, M, nb, 1.0f, power.data(), nb, t_->filters.data(),
                M, 0.0f, mel.data(), M);
    // log with vForce (elementwise; scalar log dominated long inputs: 23 M values for 30 min), always the whole block
    const vDSP_Length nl = static_cast<vDSP_Length>(kBlock) * M;
    const int count = static_cast<int>(nl);
    const float floor = spec_.logFloor;
    if (spec_.log != MelSpec::Log::None) {
      if (spec_.floorAdd) vDSP_vsadd(mel.data(), 1, &floor, mel.data(), 1, nl);
      else vDSP_vthr(mel.data(), 1, &floor, mel.data(), 1, nl);
      if (spec_.log == MelSpec::Log::Log10) vvlog10f(mel.data(), mel.data(), &count);
      else vvlogf(mel.data(), mel.data(), &count);
    }
    std::copy(mel.begin() + static_cast<ptrdiff_t>(lo) * M, mel.begin() + static_cast<ptrdiff_t>(hi) * M,
              out + static_cast<size_t>(b0 + lo - f0) * M);
  }
  };
  if (f1 <= f0) return;
  const int b0 = f0 / kBlock, b1 = (f1 + kBlock - 1) / kBlock, nblocks = b1 - b0;
  // S10: blocks across the cores for long inputs (each block is independent and runs at the same shape, so the bits
  // are those of the single-thread path). 8 threads at 20 min: single-threaded we lost to torchaudio (79.7 vs 63.7 ms).
  constexpr int kMinBlocksPerWorker = 16;
  const int cores = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  const int want = threads <= 0 ? cores : threads;
  const int workers = std::min(want, nblocks / kMinBlocksPerWorker);
  if (workers <= 1) {
    run(b0, b1);
    return;
  }
  const int per = (nblocks + workers - 1) / workers;
  dispatch_apply(static_cast<size_t>(workers), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
    const int a = b0 + static_cast<int>(w) * per;
    if (a < b1) run(a, std::min(b1, a + per));
  });
}

Features MelExtractor::normalize(const float* raw, int F, float maxLog) const {
  const int M = spec_.nMels, P = std::max(spec_.padFrames, 1);
  const bool whisper = spec_.norm == MelSpec::Norm::Whisper;
  const float floor = maxLog - spec_.dynamicRange, off = spec_.normOffset, sc = spec_.normScale;
  Features out;
  out.frames = F;
  out.chunks = (F + P - 1) / P;
  out.data.assign(static_cast<size_t>(out.chunks) * M * P, spec_.padValue);  // the time pad (after normalization)
  for (int f = 0; f < F; ++f) {
    const float* src = raw + static_cast<size_t>(f) * M;
    const int c = f / P, t = f % P;
    float* dst = out.data.data() + static_cast<size_t>(c) * M * P + t;
    if (whisper) {
      for (int m = 0; m < M; ++m) dst[static_cast<size_t>(m) * P] = (std::max(src[m], floor) + off) * sc;
    } else {
      for (int m = 0; m < M; ++m) dst[static_cast<size_t>(m) * P] = src[m];
    }
  }
  return out;
}

void MelExtractor::normalizeRows(const float* raw, int from, int F, float maxLog, Features& out) const {
  const int M = spec_.nMels, P = std::max(spec_.padFrames, 1);
  const bool whisper = spec_.norm == MelSpec::Norm::Whisper;
  const float floor = maxLog - spec_.dynamicRange, off = spec_.normOffset, sc = spec_.normScale;
  from = std::clamp(from, 0, std::min(F, out.frames));
  const int chunks = (F + P - 1) / P;
  out.data.resize(static_cast<size_t>(chunks) * M * P, spec_.padValue);  // new chunks start as the time pad
  out.frames = F;
  out.chunks = chunks;
  for (int f = from; f < F; ++f) {
    const float* src = raw + static_cast<size_t>(f) * M;
    const int c = f / P, t = f % P;
    float* dst = out.data.data() + static_cast<size_t>(c) * M * P + t;
    if (whisper) {
      for (int m = 0; m < M; ++m) dst[static_cast<size_t>(m) * P] = (std::max(src[m], floor) + off) * sc;
    } else {
      for (int m = 0; m < M; ++m) dst[static_cast<size_t>(m) * P] = src[m];
    }
  }
}

namespace {
float maxOf(const float* v, size_t n, float init) {
  if (!n) return init;
  float mx = init;
  vDSP_maxv(v, 1, &mx, n);
  return std::max(mx, init);
}
}  // namespace

Features MelExtractor::extract(const float* x, size_t n, int threads) const {
  // zero-pad short inputs (the padding counts as valid frames, as in the reference)
  std::vector<float> padded;
  if (n < static_cast<size_t>(spec_.minSamples)) {
    padded.assign(static_cast<size_t>(spec_.minSamples), 0.0f);
    std::copy(x, x + n, padded.begin());
    x = padded.data();
    n = padded.size();
  }
  const int F = frameCount(n);
  std::vector<float> raw(static_cast<size_t>(F) * spec_.nMels);
  rawFrames(x, n, 0, F, raw.data(), threads);
  return normalize(raw.data(), F, maxOf(raw.data(), raw.size(), -1e30f));
}

// ---- streaming ---------------------------------------------------------------------------------------------------------

StreamingLogMel::StreamingLogMel(std::shared_ptr<const MelExtractor> ex) : ex_(std::move(ex)) {}

void StreamingLogMel::push(const float* x, size_t n) { pcm_.insert(pcm_.end(), x, x + n); }

void StreamingLogMel::reset() {
  pcm_.clear();
  raw_.clear();
  stable_ = 0;
  stableMax_ = max_ = -1e30f;
  norm_ = Features();
  normDone_ = 0;
  normMax_ = -1e30f;
}

const Features& StreamingLogMel::features() {
  const MelSpec& s = ex_->spec();
  const size_t M = static_cast<size_t>(s.nMels);
  const float* x = pcm_.data();
  size_t n = pcm_.size();
  std::vector<float> padded;
  if (n < static_cast<size_t>(s.minSamples)) {
    padded.assign(static_cast<size_t>(s.minSamples), 0.0f);
    std::copy(pcm_.begin(), pcm_.end(), padded.begin());
    x = padded.data();
    n = padded.size();
  }
  const int F = ex_->frameCount(n);
  const int stable = ex_->stableFrames(pcm_.size());
  raw_.resize(static_cast<size_t>(stable_) * M);  // drop the previous call's edge rows
  if (stable > stable_) {  // newly stable rows: computed once, cached
    raw_.resize(static_cast<size_t>(stable) * M);
    ex_->rawFrames(x, n, stable_, stable, raw_.data() + static_cast<size_t>(stable_) * M);
    stableMax_ = maxOf(raw_.data() + static_cast<size_t>(stable_) * M, static_cast<size_t>(stable - stable_) * M, stableMax_);
    stable_ = stable;
  }
  raw_.resize(static_cast<size_t>(F) * M);  // the edge rows: recomputed against the current end
  if (F > stable_) ex_->rawFrames(x, n, stable_, F, raw_.data() + static_cast<size_t>(stable_) * M);
  max_ = maxOf(raw_.data() + static_cast<size_t>(stable_) * M, static_cast<size_t>(F - stable_) * M, stableMax_);
  // rows normalized at the last call stay valid while the clamp is unchanged and the row was stable then (edge rows
  // were recomputed against the new end); a louder frame moves the clamp and renormalizes everything
  const int from = max_ == normMax_ ? std::min(normDone_, F) : 0;
  ex_->normalizeRows(raw_.data(), from, F, max_, norm_);
  normMax_ = max_;
  normDone_ = stable_;
  return norm_;
}

// ---- token formulas ------------------------------------------------------------------------------------------------------

int qwenAudioTokens(int frames) {
  auto c = [](int v) { return (v - 1) / 2 + 1; };
  const int r = frames % 100;
  return 13 * (frames / 100) + (r ? c(c(c(r))) : 0);
}

Expected<int> audioTokens(const std::string& formula, int frames) {
  if (formula == "qwen3_asr") return qwenAudioTokens(frames);
  return Status::error("unknown audio token formula '" + formula + "'");
}

}  // namespace lk::audio
