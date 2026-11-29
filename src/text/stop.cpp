// Stop strings (details doc "The Generation Loop" §6): see include/lokinfer/text/stop.h.
#include "lokinfer/text/stop.h"

#include <algorithm>

namespace lk::text {

StopMatcher::StopMatcher(std::vector<std::string> patterns, bool includeMatch) : include_(includeMatch) {
  for (auto& p : patterns)
    if (!p.empty()) pats_.push_back(std::move(p));
  for (const auto& p : pats_) {
    std::vector<int> f(p.size() + 1, 0);
    f[0] = -1;
    for (size_t i = 1, k = 0; i < p.size(); ++i) {  // f[i + 1] = longest proper border of p[0..i]
      while (k > 0 && p[i] != p[k]) k = static_cast<size_t>(f[k]);
      if (p[i] == p[k]) ++k;
      f[i + 1] = static_cast<int>(k);
    }
    fail_.push_back(std::move(f));
  }
  state_.assign(pats_.size(), 0);
}

std::string StopMatcher::feed(std::string_view text) {
  if (done()) return {};
  if (pats_.empty()) return std::string(text);
  std::string out;
  for (char c : text) {
    held_.push_back(c);
    int hit = -1;
    size_t hitLen = 0;
    for (size_t k = 0; k < pats_.size(); ++k) {
      const std::string& p = pats_[k];
      size_t s = state_[k];
      while (s > 0 && p[s] != c) s = static_cast<size_t>(fail_[k][s]);
      if (p[s] == c) ++s;
      if (s == p.size()) {
        if (hit < 0 || p.size() > hitLen) hit = static_cast<int>(k), hitLen = p.size();  // same end: earliest start
        s = static_cast<size_t>(fail_[k][s]);
      }
      state_[k] = s;
    }
    if (hit >= 0) {
      matched_ = hit;
      const size_t cut = held_.size() - hitLen;
      out.append(held_, 0, include_ ? held_.size() : cut);
      held_.clear();
      return out;
    }
    // keep only what can still begin a match: the longest partial-match suffix over all patterns
    size_t keep = 0;
    for (size_t s : state_) keep = std::max(keep, s);
    if (held_.size() > keep) {
      out.append(held_, 0, held_.size() - keep);
      held_.erase(0, held_.size() - keep);
    }
  }
  return out;
}

std::string StopMatcher::finish() {
  std::string out;
  out.swap(held_);
  return done() ? std::string() : out;
}

}  // namespace lk::text
