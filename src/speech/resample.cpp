// Downmix + Kaiser-sinc resampler (phase 3 F1): torchaudio.functional.resample's "sinc_interp_kaiser" kernel, built in
// double exactly as torchaudio builds it (functional.py _get_sinc_resample_kernel / _apply_sinc_resample_kernel).
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <numeric>

#include "lokinfer/speech/audio.h"

namespace lk::speech {
namespace {

// Modified Bessel function of the first kind, order 0 (power series; converges fast for the |x| <= ~15 used here).
double besselI0(double x) {
  const double h = 0.25 * x * x;
  double term = 1.0, sum = 1.0;
  for (int k = 1; k < 500; ++k) {
    term *= h / (static_cast<double>(k) * k);
    sum += term;
    if (term < 1e-17 * sum) break;
  }
  return sum;
}

}  // namespace

std::vector<float> downmix(const float* pcm, size_t frames, int channels) {
  std::vector<float> out(frames);
  if (channels <= 1) {
    std::copy(pcm, pcm + frames, out.begin());
    return out;
  }
  const float inv = 1.0f / static_cast<float>(channels);
  for (size_t i = 0; i < frames; ++i) {
    const float* f = pcm + i * static_cast<size_t>(channels);
    float s = 0.0f;
    for (int c = 0; c < channels; ++c) s += f[c];
    out[i] = s * inv;
  }
  return out;
}

Expected<std::shared_ptr<const Resampler>> Resampler::create(int fromRate, int toRate) {
  if (fromRate <= 0 || toRate <= 0) return Status::error("sample rates must be positive");
  std::shared_ptr<Resampler> r(new Resampler());
  r->from_ = fromRate;
  r->to_ = toRate;
  const int g = std::gcd(fromRate, toRate);
  r->orig_ = fromRate / g;
  r->new_ = toRate / g;
  if (fromRate == toRate) return std::shared_ptr<const Resampler>(r);
  const int L = kWidth;
  const double base = std::min(r->orig_, r->new_) * kRolloff;
  // sizes in double first: a crafted rate (e.g. 2^31 - 1 Hz in a WAV header) must fail cleanly, not overflow int
  const double width = std::ceil(L * static_cast<double>(r->orig_) / base);
  const double kTaps = 2 * width + r->orig_;
  if (kTaps * r->new_ > 16e6)
    return Status::error("resampling " + std::to_string(fromRate) + " -> " + std::to_string(toRate) +
                         " Hz needs too large a filter (no common factor); resample to a common rate first");
  r->width_ = static_cast<int>(width);
  const int K = static_cast<int>(kTaps);
  const double scale = base / r->orig_;
  const double i0b = besselI0(kBeta);
  r->phases_.resize(static_cast<size_t>(r->new_));
  std::vector<double> row(static_cast<size_t>(K));
  for (int j = 0; j < r->new_; ++j) {
    int first = K, last = -1;
    for (int k = 0; k < K; ++k) {
      double t = (-static_cast<double>(j) / r->new_ + static_cast<double>(k - r->width_) / r->orig_) * base;
      const bool inside = std::abs(t) < L;  // outside: sin(pi * L) / (pi * L) * window(L) ~ 1e-17, dropped
      t = std::clamp(t, -static_cast<double>(L), static_cast<double>(L));
      const double w = besselI0(kBeta * std::sqrt(std::max(0.0, 1.0 - (t / L) * (t / L)))) / i0b;
      const double a = t * M_PI;
      row[static_cast<size_t>(k)] = (a == 0.0 ? 1.0 : std::sin(a) / a) * w * scale;
      if (inside) first = std::min(first, k), last = std::max(last, k);
    }
    Phase& p = r->phases_[static_cast<size_t>(j)];
    if (last < first) first = last = 0;
    p.first = first;
    p.taps.assign(row.begin() + first, row.begin() + last + 1);
  }
  return std::shared_ptr<const Resampler>(r);
}

size_t Resampler::taps() const {
  size_t n = 0;
  for (const Phase& p : phases_) n += p.taps.size();
  return n;
}

std::vector<float> Resampler::process(const float* x, size_t n) const {
  if (from_ == to_) return std::vector<float>(x, x + n);
  // torchaudio: pad (width, width + orig), conv1d with stride orig -> outputs [n_out_periods, new], truncated to
  // ceil(new * n / orig). Output m = q * new + j reads padded input q * orig + k for the kept k of phase j.
  const size_t outLen = static_cast<size_t>(std::ceil(static_cast<double>(new_) * static_cast<double>(n) / orig_));
  std::vector<float> y(outLen);
  const int64_t W = width_;
  auto range = [&](size_t m0, size_t m1) {
    for (size_t m = m0; m < m1; ++m) {
      const size_t q = m / static_cast<size_t>(new_), j = m % static_cast<size_t>(new_);
      const Phase& p = phases_[j];
      // padded index s = q * orig + first + i  ->  input index s - W
      const int64_t s0 = static_cast<int64_t>(q) * orig_ + p.first - W;
      const int64_t len = static_cast<int64_t>(p.taps.size());
      const int64_t skip = s0 < 0 ? -s0 : 0;
      const int64_t end = std::min<int64_t>(len, static_cast<int64_t>(n) - s0);  // past the input: zero padding
      float acc = 0.0f;
      if (end > skip) vDSP_dotpr(x + s0 + skip, 1, p.taps.data() + skip, 1, &acc, static_cast<vDSP_Length>(end - skip));
      y[m] = acc;
    }
  };
  // Independent outputs: blocks of 1 s (16k outputs) across the cores for long inputs (44.1 kHz costs ~2 ms per
  // second of audio on one core).
  constexpr size_t kBlock = 16384;
  const size_t blocks = (outLen + kBlock - 1) / kBlock;
  if (blocks <= 1) {
    range(0, outLen);
  } else {
    dispatch_apply(blocks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t b) { range(b * kBlock, std::min(outLen, (b + 1) * kBlock)); });
  }
  return y;
}

Expected<std::vector<float>> toModelInput(const float* pcm, size_t frames, int rate, int channels) {
  if (channels <= 0) return Status::error("channel count must be positive");
  if (rate <= 0) return Status::error("sample rate must be positive");
  std::vector<float> mono = downmix(pcm, frames, channels);
  if (rate == kModelRate) return mono;
  static std::mutex mu;
  static std::map<int, std::shared_ptr<const Resampler>> cache;
  std::shared_ptr<const Resampler> r;
  {
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(rate);
    if (it == cache.end()) {
      if (cache.size() >= 8) cache.clear();  // bounded: odd rates can hold tens of MB of taps each
      auto c = Resampler::create(rate, kModelRate);
      if (!c) return c.status();
      it = cache.emplace(rate, *c).first;
    }
    r = it->second;
  }
  return r->process(mono.data(), mono.size());
}

}  // namespace lk::speech
