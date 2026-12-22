// OutputParser (include/lokinfer/text/output_parser.h): gemma4 + hermes_json goldens, fed id by id with the text split
// into tokens at random boundaries (UTF-8 characters split across ids included): every split must give the same result
// as the golden, names are emitted whole and once, argument fragments concatenate to the call's JSON.
#include <catch2/catch_test_macros.hpp>

#include <map>
#include <random>
#include <string>
#include <vector>

#include "lokinfer/text/json.h"
#include "lokinfer/text/output_parser.h"
#include "lokinfer/text/tokenizer.h"

using namespace lk::text;
using Kind = OutputEvent::Kind;

namespace {

// A vocabulary that grows on demand: the special markers have fixed ids, any other byte string gets an id when first
// tokenized (so a test can split text anywhere, like a real BPE vocabulary would at token boundaries).
class TestVocab final : public Vocab {
 public:
  TestVocab() {
    for (const char* s : {"<bos>", "<eos>", "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|tool_call>",
                          "<tool_call|>", "<|\"|>", "<|tool_response>", "<think>", "</think>", "<tool_call>",
                          "</tool_call>", "<|python_tag|>", "<|eom_id|>", "[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]",
                          "[INST]", "[/INST]"})
      add(s, true);
  }
  std::string_view bytes(int32_t id) const override { return pieces_[static_cast<size_t>(id)]; }
  bool special(int32_t id) const override { return special_[static_cast<size_t>(id)]; }
  int32_t idOf(std::string_view p) const override {
    auto it = ids_.find(std::string(p));
    return it == ids_.end() ? -1 : it->second;
  }
  int32_t add(const std::string& p, bool sp = false) {
    auto it = ids_.find(p);
    if (it != ids_.end()) return it->second;
    pieces_.push_back(p);
    special_.push_back(sp);
    return ids_[p] = static_cast<int32_t>(pieces_.size() - 1);
  }
  // Specials matched literally; other text cut into pieces of 1..maxPiece bytes (maxPiece 0: one piece per run).
  std::vector<int32_t> tokenize(const std::string& text, std::mt19937* rng = nullptr, int maxPiece = 0) {
    std::vector<int32_t> ids;
    std::string run;
    auto flush = [&] {
      size_t i = 0;
      while (i < run.size()) {
        size_t n = run.size() - i;
        if (rng && maxPiece > 0) n = std::min(n, static_cast<size_t>(1 + (*rng)() % maxPiece));
        ids.push_back(add(run.substr(i, n)));
        i += n;
      }
      run.clear();
    };
    for (size_t i = 0; i < text.size();) {
      bool hit = false;
      for (size_t k = 0; k < pieces_.size(); ++k) {
        if (!special_[k] || text.compare(i, pieces_[k].size(), pieces_[k]) != 0) continue;
        flush();
        ids.push_back(static_cast<int32_t>(k));
        i += pieces_[k].size();
        hit = true;
        break;
      }
      if (!hit) run.push_back(text[i++]);
    }
    flush();
    return ids;
  }

 private:
  std::vector<std::string> pieces_;
  std::vector<bool> special_;
  std::map<std::string, int32_t> ids_;
};

struct Call {
  std::string name, args;
  bool operator==(const Call&) const = default;
};
struct Parsed {
  std::string content, reasoning;
  std::vector<Call> calls;
  int truncated = 0, malformed = 0;
  bool operator==(const Parsed&) const = default;
};

bool validUtf8(const std::string& s) { return utf8Lossy(s) == s; }

Parsed run(TestVocab& v, ToolFormat tf, const std::string& prompt, const std::string& output, std::mt19937* rng,
           int maxPiece, bool parseTools = true, bool hold = false) {
  ReasoningFormat rf;
  if (tf == ToolFormat::Gemma4) rf = ReasoningFormat{v.idOf("<|channel>"), v.idOf("<channel|>"), "thought\n"};
  if (tf == ToolFormat::HermesJson) rf = ReasoningFormat{v.idOf("<think>"), v.idOf("</think>"), ""};
  if (tf == ToolFormat::Mistral) rf = ReasoningFormat{v.idOf("[THINK]"), v.idOf("[/THINK]"), ""};
  auto fmt = OutputFormat::make(tf, rf, v);
  REQUIRE(fmt.isOk());
  OutputParser p(*fmt, v, v.tokenize(prompt), parseTools);
  p.holdToolCalls(hold);
  std::vector<OutputEvent> ev;
  for (int32_t id : v.tokenize(output, rng, maxPiece)) {
    const size_t before = ev.size();
    p.push(id, ev);
    if (hold) {  // hold mode: a call is emitted whole (its begin and end in one push), never while it is open
      std::map<int, int> open;
      for (size_t i = before; i < ev.size(); ++i) {
        if (ev[i].kind == Kind::ToolBegin) open[ev[i].index] = 1;
        if (ev[i].kind == Kind::ToolEnd) open.erase(ev[i].index);
      }
      CHECK(open.empty());
    }
  }
  p.finish(ev);
  Parsed r;
  std::map<int, int> begun;
  for (const auto& e : ev) {
    CHECK(validUtf8(e.text));
    switch (e.kind) {
      case Kind::Content: r.content += e.text; break;
      case Kind::Reasoning: r.reasoning += e.text; break;
      case Kind::ToolBegin:
        CHECK(begun.count(e.index) == 0);  // a name is emitted once, whole
        CHECK(e.index == static_cast<int>(r.calls.size()));
        begun[e.index] = 1;
        r.calls.push_back({e.text, ""});
        break;
      case Kind::ToolArgs:
        REQUIRE(begun.count(e.index) == 1);  // never args before the name
        r.calls[static_cast<size_t>(e.index)].args += e.text;
        break;
      case Kind::ToolEnd: CHECK(begun.count(e.index) == 1); break;
    }
  }
  r.truncated = p.truncatedCalls();
  r.malformed = p.malformedCalls();
  return r;
}

// The golden through one piece per run, byte-by-byte tokens, and 40 random splits: all equal.
Parsed check(ToolFormat tf, const std::string& prompt, const std::string& output, bool parseTools = true) {
  TestVocab v;
  const Parsed whole = run(v, tf, prompt, output, nullptr, 0, parseTools);
  std::mt19937 rng(1234);
  CHECK(run(v, tf, prompt, output, &rng, 1, parseTools) == whole);
  for (int i = 0; i < 40; ++i) CHECK(run(v, tf, prompt, output, &rng, 1 + i % 7, parseTools) == whole);
  // Hold mode (the server's): identical when no call is cut off; a cut-off (last) call is dropped whole.
  for (int i = 0; i < 8; ++i) {
    Parsed held = run(v, tf, prompt, output, i == 0 ? nullptr : &rng, i == 0 ? 0 : i, parseTools, true);
    Parsed want = whole;
    if (whole.truncated > 0) want.calls.pop_back();
    CHECK(held == want);
  }
  return whole;
}

std::string canon(const std::string& jsonText) {
  auto v = lk::json::parse(jsonText);
  REQUIRE(v.isOk());
  return lk::json::dump(*v, -1);
}

const std::string kG4Prompt = "<bos><|turn>user\nhi<turn|>\n<|turn>model\n";
const std::string kG4PromptNoThink = "<bos><|turn>user\nhi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";

}  // namespace

TEST_CASE("output parser: plain content, UTF-8 split across ids", "[text][output_parser]") {
  auto r = check(ToolFormat::Gemma4, kG4PromptNoThink, "h\xC3\xA9llo \xE4\xB8\x96\xE7\x95\x8C \xF0\x9F\x98\x80!");
  CHECK(r.content == "h\xC3\xA9llo \xE4\xB8\x96\xE7\x95\x8C \xF0\x9F\x98\x80!");
  CHECK(r.reasoning.empty());
  CHECK(r.calls.empty());
}

TEST_CASE("output parser: gemma4 thinking then answer, label removed", "[text][output_parser]") {
  auto r = check(ToolFormat::Gemma4, kG4Prompt, "<|channel>thought\nLet me think: 2+2.<channel|>It is 4.");
  CHECK(r.reasoning == "Let me think: 2+2.");
  CHECK(r.content == "It is 4.");
}

TEST_CASE("output parser: gemma4 tool call, arguments translated to JSON", "[text][output_parser]") {
  auto r = check(ToolFormat::Gemma4, kG4PromptNoThink,
                 "<|tool_call>call:get_weather{city:<|\"|>Paris \"quoted\" \\ \xC3\xA9\n<|\"|>,n:42,f:-1.5e3,flag:true,"
                 "none:null,obj:{a:[1,<|\"|>x<|\"|>,{}],b:{}},list:[]}<tool_call|>");
  REQUIRE(r.calls.size() == 1);
  CHECK(r.calls[0].name == "get_weather");
  CHECK(r.calls[0].args ==
        "{\"city\":\"Paris \\\"quoted\\\" \\\\ \xC3\xA9\\n\",\"n\":42,\"f\":-1.5e3,\"flag\":true,\"none\":null,"
        "\"obj\":{\"a\":[1,\"x\",{}],\"b\":{}},\"list\":[]}");
  CHECK(canon(r.calls[0].args) == canon(r.calls[0].args));  // parses
  CHECK(r.content.empty());
  CHECK(r.malformed == 0);
  CHECK(r.truncated == 0);
}

TEST_CASE("output parser: gemma4 key styles and bare words", "[text][output_parser]") {
  auto r = check(ToolFormat::Gemma4, kG4PromptNoThink,
                 "<|tool_call>call:f{\"a b\":1,'c':2,<|\"|>d e<|\"|>:3,unit:c, word : hello world ,q:\"s\\\"t\"}"
                 "<tool_call|>");
  REQUIRE(r.calls.size() == 1);
  CHECK(canon(r.calls[0].args) == canon(R"({"a b":1,"c":2,"d e":3,"unit":"c","word":"hello world","q":"s\"t"})"));
}

TEST_CASE("output parser: gemma4 parallel calls after content", "[text][output_parser]") {
  auto r = check(ToolFormat::Gemma4, kG4PromptNoThink,
                 "Checking both.\n<|tool_call>call:read{path:<|\"|>a.txt<|\"|>}<tool_call|>\n"
                 "<|tool_call>call:read{path:<|\"|>b.txt<|\"|>}<tool_call|>\n");
  CHECK(r.content == "Checking both.\n");
  REQUIRE(r.calls.size() == 2);
  CHECK(r.calls[0] == Call{"read", R"({"path":"a.txt"})"});
  CHECK(r.calls[1] == Call{"read", R"({"path":"b.txt"})"});
}

TEST_CASE("output parser: gemma4 call from inside an unclosed thought", "[text][output_parser]") {
  auto r = check(ToolFormat::Gemma4, kG4Prompt,
                 "<|channel>thought\nI need the file.<|tool_call>call:read{path:<|\"|>x<|\"|>}<tool_call|>");
  CHECK(r.reasoning == "I need the file.");
  CHECK(r.content.empty());
  REQUIRE(r.calls.size() == 1);
  CHECK(r.calls[0] == Call{"read", R"({"path":"x"})"});
}

TEST_CASE("output parser: gemma4 malformed header becomes content", "[text][output_parser]") {
  auto r = check(ToolFormat::Gemma4, kG4PromptNoThink, "A<|tool_call>oops{x:1}<tool_call|>B");
  CHECK(r.calls.empty());
  CHECK(r.content == "Aoops{x:1}B");
  CHECK(r.malformed == 1);
}

TEST_CASE("output parser: gemma4 call cut off by the length limit", "[text][output_parser]") {
  auto r = check(ToolFormat::Gemma4, kG4PromptNoThink, "<|tool_call>call:write{path:<|\"|>a<|\"|>,text:<|\"|>hel");
  REQUIRE(r.calls.size() == 1);
  CHECK(r.calls[0].args == R"({"path":"a","text":"hel)");
  CHECK(r.truncated == 1);
}

TEST_CASE("output parser: gemma4 call ended by the turn instead of <tool_call|>", "[text][output_parser]") {
  // the arguments closed, then generation stopped (<turn|> / <eos> are stop ids): the call is complete, held or not
  auto r = check(ToolFormat::Gemma4, kG4PromptNoThink, "<|tool_call>call:read{path:<|\"|>a.txt<|\"|>}");
  REQUIRE(r.calls.size() == 1);
  CHECK(r.calls[0] == Call{"read", R"({"path":"a.txt"})"});
  CHECK(r.truncated == 0);
}

TEST_CASE("output parser: gemma4 header without call", "[text][output_parser]") {
  auto r = check(ToolFormat::Gemma4, kG4PromptNoThink, "<|tool_call>:read{path:<|\"|>a<|\"|>}<tool_call|>");
  REQUIRE(r.calls.size() == 1);
  CHECK(r.calls[0] == Call{"read", R"({"path":"a"})"});
}

TEST_CASE("output parser: hold mode drops only the cut-off call", "[text][output_parser]") {
  // check() runs hold mode too: the closed call and the text before survive, the cut-off call is gone.
  auto r = check(ToolFormat::Gemma4, kG4PromptNoThink,
                 "Editing.<|tool_call>call:read{path:<|\"|>a<|\"|>}<tool_call|><|tool_call>call:write{path:<|\"|>a");
  REQUIRE(r.calls.size() == 2);
  CHECK(r.content == "Editing.");
  CHECK(r.truncated == 1);
  auto h = check(ToolFormat::HermesJson, "<|im_start|>assistant\n",
                 "Ok.<tool_call>\n{\"name\": \"write\", \"arguments\": {\"path\": \"a\", \"text\": \"he");
  REQUIRE(h.calls.size() == 1);
  CHECK(h.truncated == 1);
}

TEST_CASE("output parser: gemma4 call closed before its braces is repaired", "[text][output_parser]") {
  auto r = check(ToolFormat::Gemma4, kG4PromptNoThink, "<|tool_call>call:f{a:{b:[1,<|\"|>x<tool_call|>");
  REQUIRE(r.calls.size() == 1);
  CHECK(canon(r.calls[0].args) == canon(R"({"a":{"b":[1,"x"]}})"));
  CHECK(r.malformed == 1);
}

TEST_CASE("output parser: tool_choice none keeps calls as text without markers", "[text][output_parser]") {
  auto r = check(ToolFormat::Gemma4, kG4PromptNoThink, "<|tool_call>call:f{a:<|\"|>x<|\"|>}<tool_call|>", false);
  CHECK(r.calls.empty());
  CHECK(r.content == "call:f{a:x}");
}

TEST_CASE("output parser: hermes_json call with thinking", "[text][output_parser]") {
  auto r = check(ToolFormat::HermesJson, "<|im_start|>assistant\n",
                 "<think>\nNeed weather.\n</think>\n\nSure.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "
                 "{\"city\": \"Par\\\"is \xC3\xA9\", \"days\": [1, 2], \"o\": {\"k\": null}}}\n</tool_call>");
  CHECK(r.reasoning == "Need weather.");  // whitespace at the block's edges trimmed
  CHECK(r.content == "Sure.\n");
  REQUIRE(r.calls.size() == 1);
  CHECK(r.calls[0].name == "get_weather");
  CHECK(r.calls[0].args == "{\"city\": \"Par\\\"is \xC3\xA9\", \"days\": [1, 2], \"o\": {\"k\": null}}");
}

TEST_CASE("output parser: reasoning whitespace inside is kept, edges trimmed", "[text][output_parser]") {
  auto r = check(ToolFormat::HermesJson, "<|im_start|>assistant\n<think>\n", "\n  a\n\nb  \n</think>\n\n  c d \n");
  CHECK(r.reasoning == "a\n\nb");
  CHECK(r.content == "c d \n");
}

TEST_CASE("output parser: hermes_json arguments before name, stringified, missing", "[text][output_parser]") {
  auto r = check(ToolFormat::HermesJson, "",
                 "<tool_call>{\"arguments\": {\"a\": 1}, \"name\": \"f\"}</tool_call>"
                 "<tool_call>{\"name\": \"g\", \"arguments\": \"{\\\"b\\\": 2}\"}</tool_call>"
                 "<tool_call>{\"name\": \"h\"}</tool_call>");
  REQUIRE(r.calls.size() == 3);
  CHECK(r.calls[0] == Call{"f", R"({"a": 1})"});
  CHECK(r.calls[1] == Call{"g", R"({"b": 2})"});
  CHECK(r.calls[2] == Call{"h", "{}"});
  CHECK(r.content.empty());
}

TEST_CASE("output parser: hermes_json malformed body becomes content", "[text][output_parser]") {
  auto r = check(ToolFormat::HermesJson, "", "<tool_call>not json</tool_call>ok");
  CHECK(r.calls.empty());
  CHECK(r.content == "not jsonok");
}

TEST_CASE("output parser: llama3_json calls (whole reply, python_tag, several, arguments)", "[text][output_parser]") {
  const std::string kP = "<|start_header_id|>assistant<|end_header_id|>\n\n";
  auto r = check(ToolFormat::Llama3Json, kP,
                 "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Par\\\"is \xC3\xA9\", \"days\": [1, 2]}}");
  REQUIRE(r.calls.size() == 1);
  CHECK(r.calls[0] == Call{"get_weather", canon("{\"city\": \"Par\\\"is \xC3\xA9\", \"days\": [1, 2]}")});
  CHECK(r.content.empty());
  // <|python_tag|> form (Meta's ipython format), "arguments", several calls separated by ';'
  r = check(ToolFormat::Llama3Json, kP,
            "\n<|python_tag|>{\"name\": \"f\", \"arguments\": {\"a\": 1}}; {\"type\": \"function\", \"name\": \"g\", "
            "\"parameters\": {}}<|eom_id|>");
  REQUIRE(r.calls.size() == 2);
  CHECK(r.calls[0] == Call{"f", R"({"a":1})"});
  CHECK(r.calls[1] == Call{"g", "{}"});
  CHECK(r.content.empty());
  // stringified arguments; a missing parameters object is {}; the OpenAI-like {"function": {...}} wrapper
  r = check(ToolFormat::Llama3Json, kP,
            "{\"name\": \"f\", \"arguments\": \"{\\\"b\\\": 2}\"}\n{\"name\": \"h\"}\n"
            "{\"type\": \"function\", \"function\": {\"name\": \"k\", \"arguments\": {\"x\": \"}\"}}}");
  REQUIRE(r.calls.size() == 3);
  CHECK(r.calls[0] == Call{"f", R"({"b":2})"});
  CHECK(r.calls[1] == Call{"h", "{}"});
  CHECK(r.calls[2] == Call{"k", R"({"x":"}"})"});
}

TEST_CASE("output parser: llama3_json text replies stay content", "[text][output_parser]") {
  const std::string kP = "<|start_header_id|>assistant<|end_header_id|>\n\n";
  auto r = check(ToolFormat::Llama3Json, kP, "The answer is {\"name\": \"x\"}.");  // not at the start: text
  CHECK(r.calls.empty());
  CHECK(r.content == "The answer is {\"name\": \"x\"}.");
  CHECK(r.malformed == 0);
  r = check(ToolFormat::Llama3Json, kP, "{\"answer\": 4}");  // a JSON answer that is not a call
  CHECK(r.calls.empty());
  CHECK(r.content == "{\"answer\": 4}");
  CHECK(r.malformed == 1);
  r = check(ToolFormat::Llama3Json, kP, "{\"name\": \"f\", \"parameters\": {}} and then text");  // text after a call
  REQUIRE(r.calls.size() == 1);
  CHECK(r.content == "and then text");
  r = check(ToolFormat::Llama3Json, kP, "{\"name\": \"f\", \"parameters\": {}}", false);  // parseTools false
  CHECK(r.calls.empty());
  CHECK(r.content == "{\"name\": \"f\", \"parameters\": {}}");
  r = check(ToolFormat::Llama3Json, kP, "  \n ");  // whitespace only
  CHECK(r.content == "  \n ");
}

TEST_CASE("output parser: llama3_json cut-off call (Option B: dropped in hold mode)", "[text][output_parser]") {
  TestVocab v;
  const std::string out = "{\"name\": \"f\", \"parameters\": {}};{\"name\": \"g\", \"parameters\": {\"a\": \"tex";
  const Parsed held = run(v, ToolFormat::Llama3Json, "", out, nullptr, 0, true, true);
  REQUIRE(held.calls.size() == 1);
  CHECK(held.calls[0] == Call{"f", "{}"});
  CHECK(held.truncated == 1);
  CHECK(held.content.empty());
  const Parsed streamed = run(v, ToolFormat::Llama3Json, "", out, nullptr, 0, true, false);
  CHECK(streamed.truncated == 1);
  CHECK(streamed.content == "{\"name\": \"g\", \"parameters\": {\"a\": \"tex");
  CHECK(toolFormatFromName("llama3_json").isOk());
  CHECK(std::string(toolFormatName(ToolFormat::Llama3Json)) == "llama3_json");
}

TEST_CASE("output parser: mistral thinking, content, parallel calls", "[text][output_parser]") {
  auto r = check(ToolFormat::Mistral, "[INST]hi[/INST]",
                 "[THINK]Read it first.[/THINK]On it.[TOOL_CALLS]read[ARGS]{\"path\": \"a \\\"b\\\" \xC3\xA9.txt\", "
                 "\"lines\": [1, {\"x\": \"}\"}]}[TOOL_CALLS]bash[ARGS] {\"command\": \"ls\"}\n");
  CHECK(r.reasoning == "Read it first.");
  CHECK(r.content == "On it.");
  REQUIRE(r.calls.size() == 2);
  CHECK(r.calls[0] == Call{"read", "{\"path\": \"a \\\"b\\\" \xC3\xA9.txt\", \"lines\": [1, {\"x\": \"}\"}]}"});
  CHECK(r.calls[1] == Call{"bash", "{\"command\": \"ls\"}"});
  CHECK(r.truncated == 0);
  CHECK(r.malformed == 0);
}

TEST_CASE("output parser: mistral cut-off call, bad name, tool_choice none", "[text][output_parser]") {
  auto cut = check(ToolFormat::Mistral, "", "ok[TOOL_CALLS]edit[ARGS]{\"path\": \"x\", \"new");
  CHECK(cut.content == "ok");
  REQUIRE(cut.calls.size() == 1);  // stream mode: begun, then ended as truncated (hold mode drops it: check())
  CHECK(cut.truncated == 1);
  auto bad = check(ToolFormat::Mistral, "", "[TOOL_CALLS]not a name[ARGS]{}");
  CHECK(bad.calls.empty());
  CHECK(bad.malformed == 1);
  CHECK(bad.content == "not a name{}");
  auto none = check(ToolFormat::Mistral, "", "[TOOL_CALLS]f[ARGS]{\"a\": 1}", false);
  CHECK(none.calls.empty());
  CHECK(none.content == "f{\"a\": 1}");
}

TEST_CASE("output parser: utf8CompletePrefix and jsonEscapeAppend", "[text][output_parser]") {
  CHECK(utf8CompletePrefix("ab") == 2);
  CHECK(utf8CompletePrefix("a\xC3") == 1);
  CHECK(utf8CompletePrefix("a\xE4\xB8") == 1);
  CHECK(utf8CompletePrefix("a\xE4\xB8\x96") == 4);
  CHECK(utf8CompletePrefix("\xF0\x9F\x98") == 0);
  CHECK(utf8CompletePrefix("\x80") == 1);  // a stray continuation byte counts as complete (replaced later)
  std::string out;
  jsonEscapeAppend("a\"b\\c\n\x01\xC3\xA9", out);
  CHECK(out == "a\\\"b\\\\c\\n\\u0001\xC3\xA9");
}
