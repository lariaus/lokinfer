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

#include "lokinfer/audio/audio.h"

namespace lk::audio {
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

float Resampler::output(const float* x, int64_t base, size_t n, size_t m) const {
  // torchaudio: pad (width, width + orig), conv1d with stride orig -> outputs [n_out_periods, new]. Output
  // m = q * new + j reads padded input q * orig + k for the kept k of phase j, i.e. input index q * orig + k - width.
  // x holds input samples [base, n).
  const size_t q = m / static_cast<size_t>(new_), j = m % static_cast<size_t>(new_);
  const Phase& p = phases_[j];
  const int64_t s0 = static_cast<int64_t>(q) * orig_ + p.first - width_;
  const int64_t len = static_cast<int64_t>(p.taps.size());
  const int64_t skip = s0 < 0 ? -s0 : 0;
  const int64_t end = std::min<int64_t>(len, static_cast<int64_t>(n) - s0);  // past the input: zero padding
  if (end <= skip) return 0.0f;
  const float* xs = x + (s0 + skip - base);
  const float* t = p.taps.data() + skip;
  const int64_t cnt = end - skip;
  // four interleaved partial sums, then a fixed combine (the order never depends on where x lives or on the length)
  double a0 = 0, a1 = 0, a2 = 0, a3 = 0;  // double sums: closer to torchaudio's f64 result than vDSP_dotpr was
  int64_t i = 0;
  for (; i + 4 <= cnt; i += 4) {
    a0 += static_cast<double>(xs[i]) * t[i];
    a1 += static_cast<double>(xs[i + 1]) * t[i + 1];
    a2 += static_cast<double>(xs[i + 2]) * t[i + 2];
    a3 += static_cast<double>(xs[i + 3]) * t[i + 3];
  }
  for (; i < cnt; ++i) a0 += static_cast<double>(xs[i]) * t[i];
  return static_cast<float>((a0 + a1) + (a2 + a3));
}

std::vector<float> Resampler::process(const float* x, size_t n) const {
  if (from_ == to_) return std::vector<float>(x, x + n);
  const size_t outLen = static_cast<size_t>(std::ceil(static_cast<double>(new_) * static_cast<double>(n) / orig_));
  std::vector<float> y(outLen);
  float* yp = y.data();
  auto range = [&](size_t m0, size_t m1) {
    for (size_t m = m0; m < m1; ++m) yp[m] = output(x, 0, n, m);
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

ResamplerStream::ResamplerStream(std::shared_ptr<const Resampler> r) : r_(std::move(r)) {}

void ResamplerStream::push(const float* x, size_t n, std::vector<float>& out) {
  if (r_->from_ == r_->to_) {
    out.insert(out.end(), x, x + n);
    n_ += n;
    return;
  }
  buf_.insert(buf_.end(), x, x + n);
  n_ += n;
  const Resampler& r = *r_;
  for (;; ++next_) {
    const size_t q = next_ / static_cast<size_t>(r.new_), j = next_ % static_cast<size_t>(r.new_);
    const Resampler::Phase& p = r.phases_[j];
    const int64_t s0 = static_cast<int64_t>(q) * r.orig_ + p.first - r.width_;
    if (s0 + static_cast<int64_t>(p.taps.size()) > static_cast<int64_t>(n_)) break;  // taps not all here yet
    out.push_back(r.output(buf_.data(), base_, n_, next_));
  }
  // drop input no future output reads: outputs >= next_ start at or after period q's first sample - width
  const int64_t keep = static_cast<int64_t>(next_ / static_cast<size_t>(r.new_)) * r.orig_ - r.width_;
  if (keep - base_ > 65536) {
    buf_.erase(buf_.begin(), buf_.begin() + (keep - base_));
    base_ = keep;
  }
}

void ResamplerStream::finish(std::vector<float>& out) {
  if (r_->from_ != r_->to_) {
    const Resampler& r = *r_;
    const size_t outLen = static_cast<size_t>(std::ceil(static_cast<double>(r.new_) * static_cast<double>(n_) / r.orig_));
    for (; next_ < outLen; ++next_) out.push_back(r.output(buf_.data(), base_, n_, next_));
  }
  buf_.clear();
  base_ = 0;
  n_ = next_ = 0;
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

}  // namespace lk::audio
