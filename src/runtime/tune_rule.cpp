#include "lokinfer/runtime/tune_rule.h"

#include <cctype>
#include <cstdlib>

namespace lk::rt {

const std::string& TuneRule::pick(int64_t v) const {
  for (const auto& [bound, choice] : steps)
    if (v <= bound) return choice;
  return otherwise;
}

namespace {
std::string strip(std::string_view s) {
  std::string out;
  for (char c : s)
    if (!std::isspace(static_cast<unsigned char>(c))) out += c;
  return out;
}
}  // namespace

Expected<TuneRule> parseTuneRule(std::string_view text) {
  const std::string t = strip(text);
  TuneRule r;
  if (t.empty()) return Status::error("tune rule: empty");
  if (t.find(':') == std::string::npos) {  // a constant choice
    if (t.find(';') != std::string::npos || t.find("<=") != std::string::npos)
      return Status::error("tune rule '" + t + "': expected 'choice' or 'var<=N:choice; ...; *:choice'");
    r.otherwise = t;
    return r;
  }
  bool haveFallback = false;
  size_t pos = 0;
  while (pos <= t.size()) {
    size_t end = t.find(';', pos);
    if (end == std::string::npos) end = t.size();
    const std::string step = t.substr(pos, end - pos);
    pos = end + 1;
    if (step.empty()) {
      if (end == t.size()) break;
      continue;
    }
    const size_t colon = step.find(':');
    if (colon == std::string::npos || colon + 1 >= step.size())
      return Status::error("tune rule '" + t + "': step '" + step + "' needs 'cond:choice'");
    const std::string cond = step.substr(0, colon), choice = step.substr(colon + 1);
    if (haveFallback) return Status::error("tune rule '" + t + "': '*' must be the last step");
    if (cond == "*") {
      r.otherwise = choice;
      haveFallback = true;
      continue;
    }
    const size_t le = cond.find("<=");
    if (le == std::string::npos || le == 0) return Status::error("tune rule '" + t + "': condition '" + cond + "' needs 'var<=N'");
    const std::string var = cond.substr(0, le), num = cond.substr(le + 2);
    char* e = nullptr;
    const long long bound = std::strtoll(num.c_str(), &e, 10);
    if (num.empty() || !e || *e) return Status::error("tune rule '" + t + "': bad bound '" + num + "'");
    if (!r.var.empty() && r.var != var) return Status::error("tune rule '" + t + "': one variable per rule");
    if (!r.steps.empty() && bound <= r.steps.back().first)
      return Status::error("tune rule '" + t + "': bounds must ascend");
    r.var = var;
    r.steps.emplace_back(bound, choice);
  }
  if (!haveFallback) return Status::error("tune rule '" + t + "': missing the '*:choice' fallback");
  return r;
}

}  // namespace lk::rt
