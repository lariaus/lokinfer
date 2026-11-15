// Long-audio split at quiet points (phase 3 F1): qwen-asr's split_audio_into_chunks, as models/qwen3_asr/reference.py
// split_long implements it (window sums of |x|, first minimum, then the quietest sample inside that window).
#include <algorithm>
#include <cmath>

#include "lokinfer/speech/audio.h"

namespace lk::speech {

std::vector<size_t> splitQuiet(const float* x, size_t n, size_t maxSamples, size_t searchSamples, size_t window) {
  std::vector<size_t> cuts{0};
  window = std::max<size_t>(window, 4);
  size_t start = 0;
  std::vector<double> prefix;
  while (maxSamples > 0 && n - start > maxSamples) {
    const size_t cut = start + maxSamples;
    const size_t left = std::max(start, cut > searchSamples ? cut - searchSamples : 0);
    const size_t right = std::min(n, cut + searchSamples);
    size_t boundary = cut;
    if (right - left > window) {
      // sums of |x| over each `window` run in [left, right): prefix sums in double
      const size_t len = right - left;
      prefix.assign(len + 1, 0.0);
      for (size_t i = 0; i < len; ++i) prefix[i + 1] = prefix[i] + std::fabs(x[left + i]);
      size_t best = 0;
      double bestSum = prefix[window] - prefix[0];
      for (size_t w = 1; w + window <= len; ++w) {
        const double s = prefix[w + window] - prefix[w];
        if (s < bestSum) bestSum = s, best = w;
      }
      size_t q = best;
      for (size_t i = best + 1; i < best + window; ++i)
        if (std::fabs(x[left + i]) < std::fabs(x[left + q])) q = i;
      boundary = left + q;
    }
    boundary = std::min(std::max(boundary, start + 1), n);
    cuts.push_back(boundary);
    start = boundary;
  }
  cuts.push_back(n);
  return cuts;
}

}  // namespace lk::speech
