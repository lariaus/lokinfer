// ReasoningSplitter (include/lokinfer/text/reasoning.h): start state from the prompt, marker ids consumed, the label
// removed with hold-back. Ids below are Gemma 4's (<|channel> 100, <channel|> 101) and Qwen3.x's (<think> 248068,
// </think> 248069); the splitter only compares ids.
#include <catch2/catch_test_macros.hpp>

#include "lokinfer/text/reasoning.h"

using lk::text::ReasoningFormat;
using lk::text::ReasoningSplitter;
using Ch = ReasoningSplitter::Channel;

namespace {
ReasoningFormat gemma() { return ReasoningFormat{100, 101, "thought\n"}; }
ReasoningFormat qwen() { return ReasoningFormat{248068, 248069, ""}; }
}  // namespace

TEST_CASE("reasoning: Gemma 4 thinking off starts in the answer", "[text][reasoning]") {
  // generation prompt "<|turn>model\n<|channel>thought\n<channel|>"
  ReasoningSplitter rs(gemma(), {2, 105, 4368, 107, 100, 45518, 107, 101});
  CHECK(rs.active());
  CHECK_FALSE(rs.inReasoning());
  CHECK(rs.route(1234) == Ch::Answer);
}

TEST_CASE("reasoning: Gemma 4 thinking on: a block opened by the model, label removed", "[text][reasoning]") {
  ReasoningSplitter rs(gemma(), {2, 105, 4368, 107});
  CHECK_FALSE(rs.inReasoning());
  CHECK(rs.route(100) == Ch::Marker);
  CHECK(rs.inReasoning());
  CHECK(rs.route(45518) == Ch::Reasoning);
  CHECK(rs.reasoningText("thou") == "");
  CHECK(rs.reasoningText("ght") == "");
  CHECK(rs.reasoningText("\nThe user") == "The user");
  CHECK(rs.reasoningText(" greets.") == " greets.");
  CHECK(rs.route(101) == Ch::Marker);
  CHECK_FALSE(rs.inReasoning());
  CHECK(rs.route(9) == Ch::Answer);
}

TEST_CASE("reasoning: text that only starts like the label is released", "[text][reasoning]") {
  ReasoningSplitter rs(gemma(), {});
  rs.route(100);
  CHECK(rs.reasoningText("tho") == "");
  CHECK(rs.reasoningText("se") == "those");
  rs.route(101);
  rs.route(100);  // a second block: the label again
  CHECK(rs.reasoningText("thought\nx") == "x");
  CHECK(rs.finish().empty());
}

TEST_CASE("reasoning: Qwen3.x thinking on starts in reasoning (open marker in the prompt)", "[text][reasoning]") {
  ReasoningSplitter rs(qwen(), {151644, 77091, 198, 248068, 198});
  CHECK(rs.inReasoning());
  CHECK(rs.route(5) == Ch::Reasoning);
  CHECK(rs.reasoningText("hm") == "hm");
  CHECK(rs.route(248069) == Ch::Marker);
  CHECK(rs.route(6) == Ch::Answer);
}

TEST_CASE("reasoning: closed blocks in the history do not count", "[text][reasoning]") {
  ReasoningSplitter rs(qwen(), {248068, 5, 248069, 7, 151644});
  CHECK_FALSE(rs.inReasoning());
  ReasoningSplitter off(ReasoningFormat{}, {248068});
  CHECK_FALSE(off.active());
  CHECK(off.route(248068) == Ch::Answer);
}

TEST_CASE("reasoning: an unfinished label prefix at the end of a block is dropped", "[text][reasoning]") {
  ReasoningSplitter rs(gemma(), {});
  rs.route(100);
  CHECK(rs.reasoningText("thought") == "");
  CHECK(rs.route(101) == Ch::Marker);
  CHECK(rs.finish().empty());
}

TEST_CASE("reasoning: a label prefix still held when generation ends is dropped", "[text][reasoning]") {
  // Gemma 4 can end its turn right after "<|channel>thought" (no newline, no close marker): no reasoning text
  ReasoningSplitter rs(gemma(), {});
  rs.route(100);
  CHECK(rs.reasoningText("thought") == "");
  CHECK(rs.finish().empty());
}
