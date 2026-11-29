// Token sampling for the E2E text pipeline (details doc "The Sampler"). The reference chain runs on the CPU over one
// fp32 logits row; greedy decode never comes here (the decode graph's certified argmax on the GPU).
//
// Order (temperature first, like HF transformers / vLLM, and the min-p / top-n-sigma papers): logit bias -> repetition
// / presence / frequency penalties -> temperature -> top-k -> top-p -> min-p -> draw. The draw is Gumbel-max over the
// survivors with noise from a stateless counter RNG keyed by (seed, position, token id): the same seed gives the same
// tokens however the loop is pipelined, chunked or interrupted, and a test can regenerate the noise exactly.
#pragma once
#include <cstdint>
#include <utility>
#include <vector>

namespace lk::text {

struct SamplingParams {
  double temperature = 0.0;   // 0 (or < 1e-5): greedy (argmax, first maximum on ties)
  int topK = 0;                // 0 = off
  double topP = 1.0;            // >= 1 = off; the token that crosses the mass is kept
  double minP = 0.0;            // 0 = off; keeps p_i >= minP * p_max (after temperature)
  double repetitionPenalty = 1.0;  // CTRL / HF: logit < 0 ? *r : /r, once per distinct token of the window
  int penaltyLastN = 64;       // window of recent tokens (prompt + output) for the three penalties; -1 = everything
  double presencePenalty = 0.0;   // OpenAI semantics: -= presence once per distinct token of the window
  double frequencyPenalty = 0.0;   // -= frequency * count
  uint64_t seed = 0;
  std::vector<std::pair<int32_t, float>> logitBias;  // added to the logit (-inf bans)
  std::vector<int32_t> noPenalty;  // ids never penalized (the stop ids: a penalized EOS can make a model unable to stop)

  bool greedy() const { return temperature < 1e-5; }
  bool needsLogits() const {  // false: greedy with no logit edits (the GPU argmax path is exact)
    return !greedy() || repetitionPenalty != 1.0 || presencePenalty != 0.0 || frequencyPenalty != 0.0 ||
           !logitBias.empty();
  }
};

// The uniform in (0, 1) of the counter RNG for (seed, position, token id) (murmur3-style mix, 24-bit mantissa).
double counterUniform(uint64_t seed, int64_t position, int32_t token);

// One draw from `logits` (fp32, V entries) at absolute position `position`, after the chain above. `history` = the
// tokens the penalties look at (prompt + generated so far, oldest first).
int32_t sampleToken(const float* logits, int64_t V, const SamplingParams& p, int64_t position,
                    const std::vector<int32_t>& history);

// The probability of every surviving candidate after the chain (the exact distribution the draw samples from), for
// tests: (id, prob) sorted by id.
std::vector<std::pair<int32_t, double>> samplingDistribution(const float* logits, int64_t V, const SamplingParams& p,
                                                             const std::vector<int32_t>& history);

}  // namespace lk::text
