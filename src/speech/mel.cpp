// Log-mel features (phase 3 F1): transformers' Qwen3ASRFeatureExtractor (Whisper log-mel + Qwen's length handling).
// The n_fft-point real DFT is a matrix product (frames x n_fft) * (n_fft x 2 * (n_fft / 2 + 1)) on Accelerate's BLAS:
// n_fft = 400 = 25 * 16 is not a vDSP FFT length, and the GEMM runs on the AMX units at a fraction of a millisecond
// per second of audio. Tables are built in double and stored f32, as transformers builds the mel filters (numpy f64)
// and torch runs the STFT in f32.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>

#include "lokinfer/speech/audio.h"

namespace lk::speech {
namespace {

double hzToMelSlaney(double f) {
  const double logstep = 27.0 / std::log(6.4);
  return f >= 1000.0 ? 15.0 + std::log(f / 1000.0) * logstep : 3.0 * f / 200.0;
}
double melToHzSlaney(double m) {
  const double logstep = std::log(6.4) / 27.0;
  return m >= 15.0 ? 1000.0 * std::exp(logstep * (m - 15.0)) : 200.0 * m / 3.0;
}

constexpr int kBlock = 4096;  // frames per GEMM block (bounded scratch for any length)

}  // namespace

struct MelExtractor::Tables {
  int bins = 0;                 // n_fft / 2 + 1
  std::vector<float> window;    // [n_fft] periodic Hann
  std::vector<float> basis;     // [n_fft, 2 * bins]: cos | sin columns
  std::vector<float> filters;   // [bins, n_mels]
};

MelExtractor::MelExtractor(const MelSpec& spec) : spec_(spec), t_(std::make_unique<Tables>()) {
  const int N = spec.nFft, nb = N / 2 + 1, M = spec.nMels;
  t_->bins = nb;
  t_->window.resize(static_cast<size_t>(N));
  for (int i = 0; i < N; ++i) t_->window[static_cast<size_t>(i)] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * M_PI * i / N));
  t_->basis.resize(static_cast<size_t>(N) * 2 * nb);
  for (int i = 0; i < N; ++i)
    for (int k = 0; k < nb; ++k) {
      // exact angle reduction: (i * k) mod N keeps the argument small (cos / sin accurate to the last bit)
      const double a = 2.0 * M_PI * static_cast<double>((static_cast<int64_t>(i) * k) % N) / N;
      t_->basis[static_cast<size_t>(i) * 2 * nb + k] = static_cast<float>(std::cos(a));
      t_->basis[static_cast<size_t>(i) * 2 * nb + nb + k] = static_cast<float>(std::sin(a));
    }
  // transformers.audio_utils.mel_filter_bank(nb, M, 0, sr / 2, sr, norm="slaney", mel_scale="slaney")
  const double melMin = hzToMelSlaney(0.0), melMax = hzToMelSlaney(spec.sampleRate / 2.0);
  std::vector<double> ff(static_cast<size_t>(M) + 2);
  for (int i = 0; i < M + 2; ++i) ff[static_cast<size_t>(i)] = melToHzSlaney(melMin + (melMax - melMin) * i / (M + 1));
  t_->filters.assign(static_cast<size_t>(nb) * M, 0.0f);
  for (int k = 0; k < nb; ++k) {
    const double f = static_cast<double>(spec.sampleRate / 2) * k / (nb - 1);  // np.linspace(0, sr // 2, nb)
    for (int m = 0; m < M; ++m) {
      const double down = -(ff[static_cast<size_t>(m)] - f) / (ff[static_cast<size_t>(m) + 1] - ff[static_cast<size_t>(m)]);
      const double up = (ff[static_cast<size_t>(m) + 2] - f) / (ff[static_cast<size_t>(m) + 2] - ff[static_cast<size_t>(m) + 1]);
      const double tri = std::max(0.0, std::min(down, up));
      const double enorm = 2.0 / (ff[static_cast<size_t>(m) + 2] - ff[static_cast<size_t>(m)]);
      t_->filters[static_cast<size_t>(k) * M + m] = static_cast<float>(tri * enorm);
    }
  }
}

MelExtractor::~MelExtractor() = default;

Features MelExtractor::extract(const float* x, size_t n) const {
  const int N = spec_.nFft, hop = spec_.hop, nb = t_->bins, M = spec_.nMels, P = spec_.padFrames;
  // zero-pad short inputs (the padding counts as valid frames, as in the reference)
  std::vector<float> padded;
  if (n < static_cast<size_t>(spec_.minSamples)) {
    padded.assign(static_cast<size_t>(spec_.minSamples), 0.0f);
    std::copy(x, x + n, padded.begin());
    x = padded.data();
    n = padded.size();
  }
  const int F = static_cast<int>(n / static_cast<size_t>(hop));  // centered STFT has n / hop + 1 frames; the last is dropped
  const int half = N / 2;
  // sample i of the reflect-padded signal (torch.stft center=True, pad_mode="reflect")
  auto at = [&](int64_t i) -> float {
    int64_t s = i - half;
    if (s < 0) s = -s;
    if (s >= static_cast<int64_t>(n)) s = 2 * (static_cast<int64_t>(n) - 1) - s;
    return x[s];
  };
  std::vector<float> logmel(static_cast<size_t>(F) * M);  // [F, M]
  std::vector<float> frames(static_cast<size_t>(kBlock) * N), spec(static_cast<size_t>(kBlock) * 2 * nb),
      power(static_cast<size_t>(kBlock) * nb);
  for (int f0 = 0; f0 < F; f0 += kBlock) {
    const int bf = std::min(kBlock, F - f0);
    for (int f = 0; f < bf; ++f) {
      float* row = frames.data() + static_cast<size_t>(f) * N;
      const int64_t start = static_cast<int64_t>(f0 + f) * hop;  // in padded coordinates
      if (start >= half && start + N - half <= static_cast<int64_t>(n)) {
        vDSP_vmul(x + (start - half), 1, t_->window.data(), 1, row, 1, static_cast<vDSP_Length>(N));
      } else {
        for (int i = 0; i < N; ++i) row[i] = at(start + i) * t_->window[static_cast<size_t>(i)];
      }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, bf, 2 * nb, N, 1.0f, frames.data(), N, t_->basis.data(),
                2 * nb, 0.0f, spec.data(), 2 * nb);
    for (int f = 0; f < bf; ++f) {
      const float* re = spec.data() + static_cast<size_t>(f) * 2 * nb;
      const float* im = re + nb;
      float* p = power.data() + static_cast<size_t>(f) * nb;
      for (int k = 0; k < nb; ++k) p[k] = re[k] * re[k] + im[k] * im[k];
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, bf, M, nb, 1.0f, power.data(), nb, t_->filters.data(), M,
                0.0f, logmel.data() + static_cast<size_t>(f0) * M, M);
  }
  // log10(max(v, 1e-10)) with vForce (scalar log10 dominated long inputs: 23 M values for 30 min)
  const float lo = 1e-10f;
  float mx = -1e30f;
  const vDSP_Length nl = logmel.size();
  if (nl) {
    vDSP_vthr(logmel.data(), 1, &lo, logmel.data(), 1, nl);
    const int count = static_cast<int>(nl);
    vvlog10f(logmel.data(), logmel.data(), &count);
    vDSP_maxv(logmel.data(), 1, &mx, nl);
  }
  const float floor = mx - 8.0f;
  Features out;
  out.frames = F;
  out.chunks = (F + P - 1) / P;
  out.data.assign(static_cast<size_t>(out.chunks) * M * P, 0.0f);  // the time pad is 0.0 (after normalization)
  for (int f = 0; f < F; ++f) {
    const float* src = logmel.data() + static_cast<size_t>(f) * M;
    const int c = f / P, t = f % P;
    float* dst = out.data.data() + static_cast<size_t>(c) * M * P + t;
    for (int m = 0; m < M; ++m) dst[static_cast<size_t>(m) * P] = (std::max(src[m], floor) + 4.0f) / 4.0f;
  }
  return out;
}

int qwenAudioTokens(int frames) {
  auto c = [](int v) { return (v - 1) / 2 + 1; };
  const int r = frames % 100;
  return 13 * (frames / 100) + (r ? c(c(c(r))) : 0);
}

}  // namespace lk::speech
