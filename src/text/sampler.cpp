// CPU reference sampler (details doc "The Sampler" §1-§5). See include/lokinfer/text/sampler.h for the chain order.
#include "lokinfer/text/sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_map>

namespace lk::text {
namespace {

uint32_t fmix32(uint32_t h) {
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  h *= 0xc2b2ae35u;
  h ^= h >> 16;
  return h;
}

uint32_t mix(uint32_t h, uint32_t k) {
  k *= 0xcc9e2d51u;
  k = (k << 15) | (k >> 17);
  k *= 0x1b873593u;
  h ^= k;
  h = (h << 13) | (h >> 19);
  return h * 5 + 0xe6546b64u;
}

// The edited logits (bias, penalties, temperature) of every token, then the surviving candidate ids sorted by logit
// (descending, ties by id) after top-k / top-p / min-p.
std::vector<int32_t> survivors(const float* logits, int64_t V, const SamplingParams& p,
                               const std::vector<int32_t>& history, std::vector<float>& l) {
  l.assign(logits, logits + V);
  for (auto& x : l)
    if (std::isnan(x)) x = -std::numeric_limits<float>::infinity();  // NaN never wins (a bug upstream; debug tests catch it)
  for (const auto& [id, b] : p.logitBias)
    if (id >= 0 && id < V) l[static_cast<size_t>(id)] += b;
  if (p.repetitionPenalty != 1.0 || p.presencePenalty != 0.0 || p.frequencyPenalty != 0.0) {
    std::unordered_map<int32_t, int> count;
    const size_t start = p.penaltyLastN < 0 || history.size() <= static_cast<size_t>(p.penaltyLastN)
                             ? 0
                             : history.size() - static_cast<size_t>(p.penaltyLastN);
    for (size_t i = start; i < history.size(); ++i) ++count[history[i]];
    for (int32_t id : p.noPenalty) count.erase(id);
    for (const auto& [id, c] : count) {
      if (id < 0 || id >= V) continue;
      float& x = l[static_cast<size_t>(id)];
      if (p.repetitionPenalty != 1.0)
        x = static_cast<float>(x < 0 ? x * p.repetitionPenalty : x / p.repetitionPenalty);
      x -= static_cast<float>(p.presencePenalty + p.frequencyPenalty * c);
    }
  }
  const float invT = p.greedy() ? 1.0f : static_cast<float>(1.0 / p.temperature);
  for (auto& x : l) x *= invT;
  std::vector<int32_t> ids(static_cast<size_t>(V));
  std::iota(ids.begin(), ids.end(), 0);
  const auto better = [&](int32_t a, int32_t b) {
    const float la = l[static_cast<size_t>(a)], lb = l[static_cast<size_t>(b)];
    return la != lb ? la > lb : a < b;
  };
  // top-k first (no full-vocabulary sort): the k best by partial sort; else a sort of the finite candidates.
  // 12-22 (MN5, V = 262k, temperature 1 / min_p 0.005 = Mistral's recommended sampling): a partial_sort over the whole
  // vocabulary is a heapsort, ~35 ms per token = 45 % of decode. Greedy: one linear argmax. min_p without top_p: only
  // the tokens with l >= max + ln(min_p) can pass the exact check below (p_i / p_max = exp(l_i - max)), so they are
  // the only ones sorted (llama.cpp filters min_p on the logits too); the rest: std::sort (introsort, not a heap).
  if (p.topK > 0 && static_cast<int64_t>(p.topK) < V) {
    const size_t keep = static_cast<size_t>(p.topK);
    std::partial_sort(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(keep), ids.end(), better);
    ids.resize(keep);
  } else if (p.greedy()) {
    ids.assign(1, *std::min_element(ids.begin(), ids.end(), better));
  } else if (p.topP >= 1.0 && p.minP > 0.0) {
    float mx = -std::numeric_limits<float>::infinity();
    for (float x : l) mx = std::max(mx, x);
    const double cut = static_cast<double>(mx) + std::log(p.minP) - 1e-6;  // margin: the exact test follows
    size_t n = 0;
    for (size_t i = 0; i < l.size(); ++i)
      if (static_cast<double>(l[i]) >= cut) ids[n++] = static_cast<int32_t>(i);
    ids.resize(n);
    std::sort(ids.begin(), ids.end(), better);
  } else {
    std::sort(ids.begin(), ids.end(), better);
  }
  while (!ids.empty() && std::isinf(l[static_cast<size_t>(ids.back())]) && l[static_cast<size_t>(ids.back())] < 0)
    ids.pop_back();  // banned (-inf) tokens never survive
  if (ids.empty()) return ids;
  if (p.greedy()) {
    ids.resize(1);
    return ids;
  }
  // probabilities of the survivors (fp64 sums; renormalized after top-k, as HF's warpers chain)
  const double mx = l[static_cast<size_t>(ids[0])];
  std::vector<double> pr(ids.size());
  double z = 0;
  for (size_t i = 0; i < ids.size(); ++i) z += pr[i] = std::exp(static_cast<double>(l[static_cast<size_t>(ids[i])]) - mx);
  for (auto& x : pr) x /= z;
  if (p.topP < 1.0) {
    // HF's TopPLogitsWarper exactly, in fp32: sort ascending, cumulative sum, drop tokens while the cumulative mass
    // is <= 1 - top_p (the boundary token, crossing top_p from above, is kept); at least one token. Threshold cases
    // (a mass landing exactly on top_p) then fall on the same side as the reference.
    std::vector<float> p32(pr.size());
    for (size_t i = 0; i < pr.size(); ++i) p32[i] = static_cast<float>(pr[i]);
    const float thr = static_cast<float>(1.0 - p.topP);
    float cum = 0.0f;
    size_t n = ids.size();
    while (n > 1) {
      cum += p32[n - 1];
      if (cum > thr) break;
      --n;
    }
    ids.resize(n);
    pr.resize(n);
  }
  if (p.minP > 0.0) {  // p_i >= min_p * p_max (in the same, renormalized, distribution)
    const double thr = p.minP * pr[0];
    size_t n = 0;
    while (n < ids.size() && pr[n] >= thr) ++n;
    ids.resize(std::max<size_t>(n, 1));
  }
  return ids;
}

}  // namespace

double counterUniform(uint64_t seed, int64_t position, int32_t token) {
  uint32_t h = 0x9747b28cu;
  h = mix(h, static_cast<uint32_t>(seed));
  h = mix(h, static_cast<uint32_t>(seed >> 32));
  h = mix(h, static_cast<uint32_t>(position));
  h = mix(h, static_cast<uint32_t>(static_cast<uint64_t>(position) >> 32));
  h = mix(h, static_cast<uint32_t>(token));
  h = fmix32(h ^ 20u);
  // 24 bits -> the open interval (0, 1): (r + 0.5) / 2^24 never rounds to 0 or 1 in double
  return ((h >> 8) + 0.5) / 16777216.0;
}

int32_t sampleToken(const float* logits, int64_t V, const SamplingParams& p, int64_t position,
                    const std::vector<int32_t>& history) {
  std::vector<float> l;
  const std::vector<int32_t> ids = survivors(logits, V, p, history, l);
  if (ids.empty()) return -1;
  if (p.greedy()) return ids[0];
  // Gumbel-max: argmax(l_i + g_i), g = -log(-log u) keyed by token id (so a draw over the survivors equals a full-row
  // draw with the same mask)
  int32_t best = ids[0];
  double bestv = -std::numeric_limits<double>::infinity();
  for (int32_t id : ids) {
    const double u = counterUniform(p.seed, position, id);
    const double v = static_cast<double>(l[static_cast<size_t>(id)]) - std::log(-std::log(u));
    if (v > bestv || (v == bestv && id < best)) bestv = v, best = id;
  }
  return best;
}

std::vector<std::pair<int32_t, double>> samplingDistribution(const float* logits, int64_t V, const SamplingParams& p,
                                                             const std::vector<int32_t>& history) {
  std::vector<float> l;
  std::vector<int32_t> ids = survivors(logits, V, p, history, l);
  std::vector<std::pair<int32_t, double>> out;
  if (ids.empty()) return out;
  if (p.greedy()) return {{ids[0], 1.0}};
  const double mx = l[static_cast<size_t>(ids[0])];
  double z = 0;
  for (int32_t id : ids) z += std::exp(static_cast<double>(l[static_cast<size_t>(id)]) - mx);
  for (int32_t id : ids) out.emplace_back(id, std::exp(static_cast<double>(l[static_cast<size_t>(id)]) - mx) / z);
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace lk::text
