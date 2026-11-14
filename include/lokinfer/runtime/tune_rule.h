// Piecewise tuning rules: a runtime setting whose value depends on a shape quantity (docs/autotuning.md).
//
//   "unpack"                                  -> always "unpack"
//   "rows<=32:direct; rows<=112:tensor; *:unpack"
//                                             -> "direct" for rows <= 32, "tensor" for 33..112, else "unpack"
//
// Steps are tried in order (the first whose bound holds wins); "*" (or a missing variable) is the fallback. One rule
// names one variable (e.g. rows, n, k, keys); a kernel evaluates it with the value it knows at run time. Rules come
// from `prof-lokinfer autotune` (per-shape measurements collapsed into the fewest steps), or are written by hand.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "lokinfer/ir/status.h"

namespace lk::rt {

struct TuneRule {
  std::string var;                                     // the shape quantity the bounds refer to ("" for a constant)
  std::vector<std::pair<int64_t, std::string>> steps;  // (inclusive upper bound, choice), ascending
  std::string otherwise;                               // "*" choice

  // The choice for `v`.
  const std::string& pick(int64_t v) const;
  bool constant() const { return steps.empty(); }
};

// Parses a rule ("a", "rows<=32:a; *:b", "n<=4096:x;n<=8192:y;*:z"); whitespace is ignored. Errors on a malformed
// step, mixed variables, non-ascending bounds or a missing fallback in a non-constant rule.
Expected<TuneRule> parseTuneRule(std::string_view text);

}  // namespace lk::rt
