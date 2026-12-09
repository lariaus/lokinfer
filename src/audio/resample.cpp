// Downmix + Kaiser-sinc resampler (phase 3 F1): torchaudio.functional.resample's "sinc_interp_kaiser" kernel, built in
// double exactly as torchaudio builds it (functional.py _get_sinc_resample_kernel / _apply_sinc_resample_kernel).
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <arm_neon.h>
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
  // GEMM path (S10, docs/optimization-diaries/pipeline-audio-frontend.md): torchaudio runs this ratio as one conv1d that
  // Accelerate lowers to a GEMM; here the kernel rows k = 0..K-1 (input offset within an output period) are split in
  // chunks of orig so each chunk reads the padded input in place as a [periods, orig] matrix with lda = orig.
  const int chunks = (K + r->orig_ - 1) / r->orig_;
  if (r->new_ >= kGemmMinNew && static_cast<double>(chunks) * r->orig_ * r->new_ <= 8e6) {
    r->gemm_ = true;
    r->chunks_ = chunks;
    r->dense_.assign(static_cast<size_t>(chunks) * r->orig_ * r->new_, 0.0f);
    for (int j = 0; j < r->new_; ++j) {
      const Phase& p = r->phases_[static_cast<size_t>(j)];
      for (size_t i = 0; i < p.taps.size(); ++i)
        r->dense_[(static_cast<size_t>(p.first) + i) * r->new_ + static_cast<size_t>(j)] = p.taps[i];
    }
  }
  return std::shared_ptr<const Resampler>(r);
}

void Resampler::block(const float* x, int64_t base, size_t n, size_t q0, float* scratch, float* y) const {
  // padded input index i (torchaudio pads `width` zeros on the left) = input sample i - width_
  const int64_t rows = static_cast<int64_t>(kPeriods + chunks_) * orig_;
  const int64_t start = static_cast<int64_t>(q0) * orig_ - width_;  // input sample of scratch[0]
  const int64_t lo = std::max<int64_t>(start, 0), hi = std::min<int64_t>(start + rows, static_cast<int64_t>(n));
  if (hi <= lo) {
    std::fill(scratch, scratch + rows, 0.0f);
  } else {
    std::fill(scratch, scratch + (lo - start), 0.0f);
    std::copy(x + (lo - base), x + (hi - base), scratch + (lo - start));
    std::fill(scratch + (hi - start), scratch + rows, 0.0f);
  }
  for (int c = 0; c < chunks_; ++c)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, kPeriods, new_, orig_, 1.0f,
                scratch + static_cast<size_t>(c) * orig_, orig_, dense_.data() + static_cast<size_t>(c) * orig_ * new_,
                new_, c ? 1.0f : 0.0f, y, new_);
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
  // 16 f32 lanes (4 NEON accumulators), then a fixed combine: the order depends only on cnt, never on where x lives
  // (S10: 3.9x over the former scalar f64 sums; |diff| <= 5e-8 vs f64)
  float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
  int64_t i = 0;
  for (; i + 16 <= cnt; i += 16) {
    a0 = vfmaq_f32(a0, vld1q_f32(xs + i), vld1q_f32(t + i));
    a1 = vfmaq_f32(a1, vld1q_f32(xs + i + 4), vld1q_f32(t + i + 4));
    a2 = vfmaq_f32(a2, vld1q_f32(xs + i + 8), vld1q_f32(t + i + 8));
    a3 = vfmaq_f32(a3, vld1q_f32(xs + i + 12), vld1q_f32(t + i + 12));
  }
  for (; i + 4 <= cnt; i += 4) a0 = vfmaq_f32(a0, vld1q_f32(xs + i), vld1q_f32(t + i));
  float tail = 0.0f;
  for (; i < cnt; ++i) tail += xs[i] * t[i];
  return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))) + tail;
}

std::vector<float> Resampler::process(const float* x, size_t n) const {
  if (from_ == to_) return std::vector<float>(x, x + n);
  const size_t outLen = static_cast<size_t>(std::ceil(static_cast<double>(new_) * static_cast<double>(n) / orig_));
  std::vector<float> y(outLen);
  float* yp = y.data();
  if (gemm_) {
    const size_t per = static_cast<size_t>(kPeriods) * new_;
    const size_t nblocks = (outLen + per - 1) / per;
    const size_t scratchN = static_cast<size_t>(kPeriods + chunks_) * orig_;
    auto blocks = [&](size_t b0, size_t b1) {
      std::vector<float> scratch(scratchN), yb(per);
      for (size_t b = b0; b < b1; ++b) {
        block(x, 0, n, b * kPeriods, scratch.data(), yb.data());
        const size_t m0 = b * per, cnt = std::min(per, outLen - m0);
        std::copy(yb.begin(), yb.begin() + static_cast<int64_t>(cnt), yp + m0);
      }
    };
    constexpr size_t kGroup = 64;  // blocks per worker (~1 M outputs... ~10 s of 44.1 kHz input per group)
    const size_t groups = (nblocks + kGroup - 1) / kGroup;
    if (groups <= 1) blocks(0, nblocks);
    else
      dispatch_apply(groups, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     ^(size_t g) { blocks(g * kGroup, std::min(nblocks, (g + 1) * kGroup)); });
    return y;
  }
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
  if (r.gemm_) {
    const size_t per = static_cast<size_t>(Resampler::kPeriods) * r.new_;
    scratch_.resize(static_cast<size_t>(Resampler::kPeriods + r.chunks_) * r.orig_);
    ybuf_.resize(per);
    for (;;) {  // a block is final once every input sample it reads exists
      const size_t q0 = next_ / static_cast<size_t>(r.new_);
      const int64_t need = static_cast<int64_t>(q0 + Resampler::kPeriods + r.chunks_) * r.orig_ - r.width_;
      if (need > static_cast<int64_t>(n_)) break;
      r.block(buf_.data(), base_, n_, q0, scratch_.data(), ybuf_.data());
      out.insert(out.end(), ybuf_.begin(), ybuf_.end());
      next_ += per;
    }
    const int64_t keep = static_cast<int64_t>(next_ / static_cast<size_t>(r.new_)) * r.orig_ - r.width_;
    if (keep - base_ > 65536) {
      buf_.erase(buf_.begin(), buf_.begin() + (keep - base_));
      base_ = keep;
    }
    return;
  }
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
    if (r.gemm_) {
      const size_t per = static_cast<size_t>(Resampler::kPeriods) * r.new_;
      scratch_.resize(static_cast<size_t>(Resampler::kPeriods + r.chunks_) * r.orig_);
      ybuf_.resize(per);
      for (; next_ < outLen; next_ += per) {
        r.block(buf_.data(), base_, n_, next_ / static_cast<size_t>(r.new_), scratch_.data(), ybuf_.data());
        out.insert(out.end(), ybuf_.begin(), ybuf_.begin() + static_cast<int64_t>(std::min(per, outLen - next_)));
      }
    } else {
      for (; next_ < outLen; ++next_) out.push_back(r.output(buf_.data(), base_, n_, next_));
    }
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
