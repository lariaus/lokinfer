// Stop strings on the streamed text (details doc "The Generation Loop" §6): byte-level KMP per pattern with hold-back.
// Text that could still be the start of a match is held; everything else is released at once (no hold-back at all
// when there is no pattern). The match that completes earliest wins (ties: the earliest start); the text before it is
// released, the match itself is not (unless includeMatch). UTF-8 is self-synchronizing, so byte matching of valid
// patterns on valid text only matches at character boundaries.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace lk::text {

class StopMatcher {
 public:
  explicit StopMatcher(std::vector<std::string> patterns, bool includeMatch = false);
  // Feeds text; returns the text that is final now. After a match, done() is true and later feeds return nothing.
  std::string feed(std::string_view text);
  // End of stream (no match can complete any more): releases what is held.
  std::string finish();
  bool done() const { return matched_ >= 0; }
  int matched() const { return matched_; }  // index of the pattern that matched, -1 = none
  size_t held() const { return held_.size(); }

 private:
  std::vector<std::string> pats_;
  std::vector<std::vector<int>> fail_;  // KMP failure functions
  std::vector<size_t> state_;           // per pattern: length of the longest suffix of the text that is a prefix
  std::string held_;
  bool include_;
  int matched_ = -1;
};

}  // namespace lk::text
