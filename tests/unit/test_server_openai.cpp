// lokinfer-server OpenAI mapping (include/lokinfer/server/openai.h): requests as pi 0.73.1 sends them, validation
// errors, and SSE framing (every chunk parsed back as JSON).
#include <catch2/catch_test_macros.hpp>

#include <regex>
#include <set>

#include "lokinfer/server/openai.h"

using namespace lk::server;
using lk::json::Value;
using Kind = lk::text::OutputEvent::Kind;

namespace {

Value parse(std::string_view s) {
  auto v = lk::json::parse(s);
  REQUIRE(v.isOk());
  return *v;
}

// Splits SSE frames; each must be "data: <payload>\n\n".
std::vector<std::string> frames(const std::string& sse) {
  std::vector<std::string> out;
  size_t pos = 0;
  while (pos < sse.size()) {
    REQUIRE(sse.compare(pos, 6, "data: ") == 0);
    const size_t end = sse.find("\n\n", pos);
    REQUIRE(end != std::string::npos);
    out.push_back(sse.substr(pos + 6, end - pos - 6));
    pos = end + 2;
  }
  return out;
}

ResponseCtx ctx() {
  ResponseCtx c;
  c.id = "chatcmpl-abc";
  c.created = 1766300000;
  c.model = "mock-gemma4";
  return c;
}

// A request body shaped like pi's (openai-completions provider, an unknown host: "full OpenAI" defaults).
const char* kPiRequest = R"({
  "model": "mock-gemma4", "stream": true, "stream_options": {"include_usage": true}, "store": false,
  "max_completion_tokens": 16384, "reasoning_effort": "medium", "prompt_cache_key": "x",
  "messages": [
    {"role": "developer", "content": "You are a coding agent."},
    {"role": "user", "content": [{"type": "text", "text": "Read a.txt"}]},
    {"role": "user", "content": [{"type": "text", "text": "then b.txt"}, {"type": "text", "text": "please"}]},
    {"role": "assistant", "content": null, "reasoning_content": "I will read it.",
     "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a.txt\",\"limit\":10}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "hello"}
  ],
  "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file",
             "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}, "strict": false}}]
})";

}  // namespace

TEST_CASE("openai: a pi request is accepted and normalized", "[server][openai]") {
  ChatRequest r;
  auto err = parseChatRequest(parse(kPiRequest), r);
  REQUIRE_FALSE(err.has_value());
  CHECK(r.model == "mock-gemma4");
  CHECK(r.stream);
  CHECK(r.includeUsage);
  CHECK(r.maxTokens == 16384);
  CHECK(r.toolChoice == ToolChoice::Auto);
  CHECK(r.tools.isArray());
  CHECK(r.templateKwargs["enable_thinking"].boolean);
  const Value& m = r.messages;
  REQUIRE(m.array.size() == 5);
  CHECK(m[0]["role"].asString() == "system");
  CHECK(m[1]["content"].asString() == "Read a.txt");
  CHECK(m[2]["content"].asString() == "then b.txt\nplease");
  CHECK(m[3]["content"].asString() == "");
  CHECK(m[3]["reasoning_content"].asString() == "I will read it.");
  const Value& call = m[3]["tool_calls"][0];
  CHECK(call["id"].asString() == "call_1");
  CHECK(call["function"]["arguments"]["path"].asString() == "a.txt");  // the JSON string became an object
  CHECK(call["function"]["arguments"]["limit"].asInt() == 10);
  CHECK(m[4]["role"].asString() == "tool");
  CHECK(m[4]["name"].asString() == "read");  // from the assistant call with the same id
  CHECK(m[4]["tool_call_id"].asString() == "call_1");
}

TEST_CASE("openai: thinking switches", "[server][openai]") {
  ChatRequest r;
  REQUIRE_FALSE(parseChatRequest(parse(R"({"messages":[{"role":"user","content":"x"}],"reasoning_effort":"none"})"), r));
  CHECK_FALSE(r.templateKwargs["enable_thinking"].boolean);
  CHECK_FALSE(r.stream);
  CHECK_FALSE(r.includeUsage);
  REQUIRE_FALSE(parseChatRequest(
      parse(R"({"messages":[{"role":"user","content":"x"}],"reasoning_effort":"high",
               "chat_template_kwargs":{"enable_thinking":false,"preserve_thinking":true,"other":1}})"),
      r));
  CHECK_FALSE(r.templateKwargs["enable_thinking"].boolean);  // the explicit kwarg wins
  CHECK(r.templateKwargs["reasoning_effort"].asString() == "high");  // the effort itself (the model maps it)
  CHECK(r.templateKwargs["preserve_thinking"].boolean);
  CHECK(r.templateKwargs["other"].asInt() == 1);  // any key reaches the template (S4: date_string)
  CHECK(parseChatRequest(parse(R"({"messages":[{"role":"user","content":"x"}],
      "chat_template_kwargs":{"add_generation_prompt":false}})"), r));  // set by the server: refused
  REQUIRE_FALSE(parseChatRequest(parse(R"({"messages":[{"role":"user","content":"x"}],"max_tokens":5,"stop":"END",
      "tool_choice":"none","temperature":0.5,"seed":7,"ignore_eos":true})"), r));
  CHECK(r.maxTokens == 5);
  CHECK(r.stop == std::vector<std::string>{"END"});
  CHECK(r.toolChoice == ToolChoice::None);
  CHECK(r.temperature == 0.5);
  CHECK(r.seed == 7u);
  CHECK(r.ignoreEos);
}

TEST_CASE("openai: invalid requests give 400 with a param", "[server][openai]") {
  struct Case {
    const char* body;
    const char* param;
  };
  const Case cases[] = {
      {R"({"messages":[]})", "messages"},
      {R"({"model":"x"})", "messages"},
      {R"({"messages":[{"role":"robot","content":"x"}]})", "messages[0].role"},
      {R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:"}}]}]})",
       "messages[0].content"},
      {R"({"messages":[{"role":"user","content":"x"}],"n":2})", "n"},
      {R"({"messages":[{"role":"user","content":"x"}],"temperature":3})", "temperature"},
      {R"({"messages":[{"role":"user","content":"x"}],"max_tokens":-1})", "max_tokens"},
      {R"({"messages":[{"role":"user","content":"x"}],"stop":[1]})", "stop"},
      {R"({"messages":[{"role":"user","content":"x"}],"stream":"yes"})", "stream"},
      {R"({"messages":[{"role":"user","content":"x"}],"tool_choice":"required"})", "tool_choice"},
      {R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"a"}}],
          "tool_choice":{"type":"function","function":{"name":"b"}}})", "tool_choice"},
      {R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function"}]})", "tools[0]"},
      {R"({"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_object"}})", "response_format"},
      {R"({"messages":[{"role":"user","content":"x"}],"logprobs":true})", "logprobs"},
  };
  for (const auto& c : cases) {
    ChatRequest r;
    auto err = parseChatRequest(parse(c.body), r);
    INFO(c.body);
    REQUIRE(err.has_value());
    CHECK(err->status == 400);
    CHECK(err->param == c.param);
    Value e = parse(errorBody(*err));
    CHECK(e["error"]["message"].asString() == err->message);
    CHECK(e["error"]["type"].asString() == "invalid_request_error");
    CHECK(e["error"]["param"].asString() == c.param);
  }
}

TEST_CASE("openai: context overflow matches pi's overflow pattern", "[server][openai]") {
  ApiError e = contextOverflow(9000, 8192);
  CHECK(e.status == 400);
  CHECK(std::regex_search(e.message, std::regex("exceeds the available context size", std::regex::icase)));
  Value b = parse(errorBody(e));
  CHECK(b["error"]["code"].asString() == "context_length_exceeded");
}

TEST_CASE("openai: SSE chunks", "[server][openai]") {
  ResponseCtx c = ctx();
  c.usageNull = true;
  std::string sse;
  appendRoleChunk(c, sse);
  appendEventChunk(c, {Kind::Reasoning, -1, "think \"hard\""}, "", sse);
  appendEventChunk(c, {Kind::Content, -1, "caf\xC3\xA9\n"}, "", sse);
  appendEventChunk(c, {Kind::Content, -1, ""}, "", sse);  // nothing
  appendEventChunk(c, {Kind::ToolBegin, 0, "read"}, "call_X", sse);
  appendEventChunk(c, {Kind::ToolArgs, 0, "{\"path\":"}, "", sse);
  appendEventChunk(c, {Kind::ToolArgs, 0, "\"a\"}"}, "", sse);
  appendEventChunk(c, {Kind::ToolEnd, 0, ""}, "", sse);  // nothing
  appendFinishChunk(c, FinishReason::ToolCalls, sse);
  Usage u;
  u.promptTokens = 100;
  u.cachedTokens = 60;
  u.completionTokens = 12;
  u.reasoningTokens = 3;
  appendUsageChunk(c, u, sse);
  sse += kDone;
  auto f = frames(sse);
  REQUIRE(f.size() == 9);
  CHECK(f.back() == "[DONE]");
  for (size_t i = 0; i + 1 < f.size(); ++i) {
    Value v = parse(f[i]);
    CHECK(v["id"].asString() == "chatcmpl-abc");
    CHECK(v["object"].asString() == "chat.completion.chunk");
    CHECK(v["created"].asInt() == 1766300000);
    CHECK(v["model"].asString() == "mock-gemma4");
    if (i + 2 < f.size()) {
      CHECK(v["usage"].isNull());
      REQUIRE(v["choices"].array.size() == 1);
      CHECK(v["choices"][0]["index"].asInt() == 0);
    }
  }
  CHECK(parse(f[0])["choices"][0]["delta"]["role"].asString() == "assistant");
  CHECK(parse(f[0])["choices"][0]["finish_reason"].isNull());
  CHECK(parse(f[1])["choices"][0]["delta"]["reasoning_content"].asString() == "think \"hard\"");
  CHECK(parse(f[2])["choices"][0]["delta"]["content"].asString() == "caf\xC3\xA9\n");
  const Value f3 = parse(f[3]), f4 = parse(f[4]);
  const Value& tb = f3["choices"][0]["delta"]["tool_calls"][0];
  CHECK(tb["index"].asInt() == 0);
  CHECK(tb["id"].asString() == "call_X");
  CHECK(tb["type"].asString() == "function");
  CHECK(tb["function"]["name"].asString() == "read");
  CHECK(tb["function"]["arguments"].asString() == "");
  const Value& ta = f4["choices"][0]["delta"]["tool_calls"][0];
  CHECK(ta["index"].asInt() == 0);
  CHECK(ta["id"].isNull());
  CHECK(ta["function"]["arguments"].asString() == "{\"path\":");
  CHECK(parse(f[6])["choices"][0]["finish_reason"].asString() == "tool_calls");
  Value uc = parse(f[7]);
  CHECK(uc["choices"].isArray());
  CHECK(uc["choices"].array.empty());
  CHECK(uc["usage"]["prompt_tokens"].asInt() == 100);
  CHECK(uc["usage"]["completion_tokens"].asInt() == 12);
  CHECK(uc["usage"]["total_tokens"].asInt() == 112);
  CHECK(uc["usage"]["prompt_tokens_details"]["cached_tokens"].asInt() == 60);
  CHECK(uc["usage"]["completion_tokens_details"]["reasoning_tokens"].asInt() == 3);
  CHECK(uc["timings"]["cache_n"].asInt() == 60);
  CHECK(uc["timings"]["prompt_n"].asInt() == 40);

  std::string err;
  appendErrorEvent(badRequest("boom"), err);
  auto ef = frames(err);
  REQUIRE(ef.size() == 1);
  CHECK(parse(ef[0])["error"]["message"].asString() == "boom");
}

TEST_CASE("openai: reasoning key is configurable", "[server][openai]") {
  ResponseCtx c = ctx();
  c.reasoningKey = "reasoning";
  std::string sse;
  appendEventChunk(c, {Kind::Reasoning, -1, "r"}, "", sse);
  Value v = parse(frames(sse)[0]);
  CHECK(v["choices"][0]["delta"]["reasoning"].asString() == "r");
  CHECK(v["usage"].isNull());
  CHECK_FALSE(v.object.count("usage"));  // no include_usage: no usage key at all
}

TEST_CASE("openai: non-streaming body", "[server][openai]") {
  MessageAccumulator m;
  m.add({Kind::Reasoning, -1, "plan"}, "");
  m.add({Kind::ToolBegin, 0, "read"}, "call_A");
  m.add({Kind::ToolArgs, 0, "{\"p\":"}, "");
  m.add({Kind::ToolArgs, 0, "1}"}, "");
  m.add({Kind::ToolBegin, 1, "ls"}, "call_B");
  m.add({Kind::ToolArgs, 1, "{}"}, "");
  Usage u;
  u.promptTokens = 5;
  u.completionTokens = 7;
  Value v = parse(completionBody(ctx(), m, FinishReason::ToolCalls, u));
  CHECK(v["object"].asString() == "chat.completion");
  const Value& msg = v["choices"][0]["message"];
  CHECK(msg["role"].asString() == "assistant");
  CHECK(msg["content"].isNull());
  CHECK(msg["reasoning_content"].asString() == "plan");
  REQUIRE(msg["tool_calls"].array.size() == 2);
  CHECK(msg["tool_calls"][0]["id"].asString() == "call_A");
  CHECK(msg["tool_calls"][0]["function"]["arguments"].asString() == "{\"p\":1}");
  CHECK(msg["tool_calls"][1]["function"]["name"].asString() == "ls");
  CHECK(v["choices"][0]["finish_reason"].asString() == "tool_calls");
  CHECK(v["usage"]["total_tokens"].asInt() == 12);

  MessageAccumulator plain;
  plain.add({Kind::Content, -1, "hi"}, "");
  Value p = parse(completionBody(ctx(), plain, FinishReason::Length, u));
  CHECK(p["choices"][0]["message"]["content"].asString() == "hi");
  CHECK(p["choices"][0]["message"]["tool_calls"].isNull());
  CHECK(p["choices"][0]["finish_reason"].asString() == "length");
}

TEST_CASE("openai: ids", "[server][openai]") {
  std::mt19937_64 rng(1);
  std::set<std::string> seen;
  for (int i = 0; i < 1000; ++i) {
    std::string id = newToolCallId(rng);
    CHECK(id.size() == 29);
    CHECK(id.rfind("call_", 0) == 0);
    CHECK(seen.insert(id).second);
  }
  CHECK(newCompletionId(rng).rfind("chatcmpl-", 0) == 0);
  Value m = parse(modelsBody({"a", "b"}, 5));
  CHECK(m["object"].asString() == "list");
  CHECK(m["data"][1]["id"].asString() == "b");
  CHECK(m["data"][0]["object"].asString() == "model");
}

TEST_CASE("json: string decoding around bulk-copied runs", "[json][server]") {
  using lk::json::parse;
  auto one = [](std::string_view text) {
    auto v = parse(text);
    REQUIRE(v.isOk());
    return v->asString();
  };
  CHECK(one(R"("")") == "");
  CHECK(one(R"("plain text")") == "plain text");
  CHECK(one(R"("a\"b\\c\/d\n\t\r\b\f")") == "a\"b\\c/d\n\t\r\b\f");
  CHECK(one(R"("\n")") == "\n");
  CHECK(one(R"("caf\u00e9 \ud83d\ude00 x")") == "caf\xC3\xA9 \xF0\x9F\x98\x80 x");
  CHECK(one("\"caf\xC3\xA9 raw UTF-8\"") == "caf\xC3\xA9 raw UTF-8");
  CHECK(one(R"("\ud800 lone")") == "\xEF\xBF\xBD lone");
  const std::string big(100000, 'x');
  CHECK(one("\"" + big + "\\\"" + big + "\"") == big + "\"" + big);
  CHECK_FALSE(parse("\"abc").isOk());               // unterminated after a run
  CHECK_FALSE(parse("\"ab\\").isOk());              // unterminated after an escape
  CHECK_FALSE(parse("\"a\x01b\"").isOk());          // control character inside a run
  CHECK_FALSE(parse("\"a\\qb\"").isOk());           // bad escape
  auto obj = parse(R"({"k\"ey":"v","n":[1,"two",{"x":"y"}]})");
  REQUIRE(obj.isOk());
  CHECK((*obj)["k\"ey"].asString() == "v");
  CHECK((*obj)["n"][1].asString() == "two");
  CHECK((*obj)["n"][2]["x"].asString() == "y");
}
