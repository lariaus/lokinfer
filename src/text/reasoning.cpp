// Reasoning output split (include/lokinfer/text/reasoning.h).
#include "lokinfer/text/reasoning.h"

#include "lokinfer/text/tokenizer.h"

namespace lk::text {

Expected<ReasoningFormat> ReasoningFormat::fromJson(const json::Value& v, const Tokenizer& tok) {
  ReasoningFormat f;
  if (v.isNull()) return f;
  if (!v.isObject()) return Status::error("manifest reasoning: an object {open, close, label} is expected");
  f.open = tok.idOf(v["open"].asString());
  f.close = tok.idOf(v["close"].asString());
  if (f.open < 0 || f.close < 0)
    return Status::error("manifest reasoning: open / close must each be one token ('" + v["open"].asString() + "', '" +
                         v["close"].asString() + "')");
  f.label = v["label"].asString();
  return f;
}

ReasoningSplitter::ReasoningSplitter(ReasoningFormat f, const std::vector<int32_t>& promptIds) : fmt_(std::move(f)) {
  if (!fmt_.valid()) return;
  for (auto it = promptIds.rbegin(); it != promptIds.rend(); ++it) {
    if (*it == fmt_.close) break;
    if (*it == fmt_.open) {
      in_ = true;
      // the label (if any) was already in the prompt or will not come: only a block opened by the model carries one
      break;
    }
  }
}

ReasoningSplitter::Channel ReasoningSplitter::route(int32_t id) {
  if (!active()) return Channel::Answer;
  if (id == fmt_.open) {
    in_ = true;
    labelSeen_ = 0;
    labelDone_ = fmt_.label.empty();
    held_.clear();
    return Channel::Marker;
  }
  if (id == fmt_.close) {
    in_ = false;
    labelDone_ = true;  // an unfinished label prefix stays dropped: it was the label's start, not reasoning
    held_.clear();
    return Channel::Marker;
  }
  return in_ ? Channel::Reasoning : Channel::Answer;
}

std::string ReasoningSplitter::reasoningText(std::string_view delta) {
  if (labelDone_) return std::string(delta);
  std::string out;
  for (size_t i = 0; i < delta.size(); ++i) {
    if (labelDone_) {
      out.append(delta.substr(i));
      break;
    }
    if (delta[i] == fmt_.label[labelSeen_]) {
      held_.push_back(delta[i]);
      if (++labelSeen_ == fmt_.label.size()) {  // the whole label: dropped
        held_.clear();
        labelDone_ = true;
      }
    } else {  // not the label after all: release what was held
      out.append(held_);
      held_.clear();
      labelDone_ = true;
      out.append(delta.substr(i));
      break;
    }
  }
  return out;
}

std::string ReasoningSplitter::finish() {
  // a label prefix still held at the end of generation was the label's start (as at a close marker): dropped
  // (Gemma 4 can end its turn right after "<|channel>thought")
  held_.clear();
  labelDone_ = true;
  return {};
}

}  // namespace lk::text
