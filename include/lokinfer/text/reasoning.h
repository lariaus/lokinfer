// Reasoning ("thinking") output split from the answer, on token ids (docs/impl-notes/gemma4-31b-e2e-plan.md G31E.3;
// details doc "Reasoning / thinking formats in detail"). A model folder's manifest declares its markers:
//   "reasoning": {"open": "<|channel>", "close": "<channel|>", "label": "thought\n"}   (Gemma 4)
//   "reasoning": {"open": "<think>", "close": "</think>"}                              (Qwen3.x)
// The start state comes from the prompt, not from a per-model flag (the llama.cpp autoparser idea: the template's
// generation prompt decides): a prompt whose last open marker has no close after it (Qwen3.x thinking on:
// "...assistant\n<think>\n") starts in reasoning; otherwise (Gemma 4 thinking off ends "<|channel>thought\n<channel|>")
// in the answer. The marker ids themselves are consumed (neither channel shows them); `label` is text the model writes
// right after each open marker (Gemma 4's channel name), removed from the reasoning text.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "lokinfer/ir/status.h"
#include "lokinfer/text/json.h"

namespace lk::text {

class Tokenizer;

struct ReasoningFormat {
  int32_t open = -1, close = -1;
  std::string label;
  bool valid() const { return open >= 0 && close >= 0; }
  // From a manifest's "reasoning" object (null / absent: an invalid format = no split). Unknown marker text: error.
  static Expected<ReasoningFormat> fromJson(const json::Value& v, const Tokenizer& tok);
};

class ReasoningSplitter {
 public:
  enum class Channel { Answer, Reasoning, Marker };
  ReasoningSplitter() = default;
  ReasoningSplitter(ReasoningFormat f, const std::vector<int32_t>& promptIds);
  bool active() const { return fmt_.valid(); }
  bool inReasoning() const { return in_; }
  // The channel of a generated id (and the state change of a marker).
  Channel route(int32_t id);
  // Reasoning text deltas (decoded) -> what to show: the label is removed at the start of each reasoning block (held
  // back while the text so far could still be the label).
  std::string reasoningText(std::string_view delta);
  // End of stream: whatever is still held back.
  std::string finish();

 private:
  ReasoningFormat fmt_;
  bool in_ = false;
  size_t labelSeen_ = 0;  // bytes of the current block matched against the label so far
  bool labelDone_ = true;
  std::string held_;
};

}  // namespace lk::text
