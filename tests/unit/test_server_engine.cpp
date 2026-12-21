// lokinfer-server engine + mock model (include/lokinfer/server/engine.h, mock.h): scripted replies through the real
// OutputParser, prefix reuse and the ring rule, slot choice, stop strings, limits, faults, cancellation, the FIFO.
#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <thread>

#include "lokinfer/server/engine.h"
#include "lokinfer/server/mock.h"

using namespace lk::server;
using lk::json::Value;
using Kind = lk::text::OutputEvent::Kind;

namespace {

Value parse(std::string_view s) {
  auto v = lk::json::parse(s);
  REQUIRE(v.isOk());
  return *v;
}

std::shared_ptr<Model> mock(const std::string& script) {
  auto m = makeMockModel(parse(script));
  REQUIRE(m.isOk());
  return *m;
}

struct Done {
  std::string content, reasoning;
  std::vector<std::pair<std::string, std::string>> calls;
  std::shared_ptr<Job> job;
};

std::shared_ptr<Job> makeJob(const Model& m, const std::string& request) {
  ChatRequest r;
  REQUIRE_FALSE(parseChatRequest(parse(request), r).has_value());
  auto ids = m.renderIds(r.messages, r.tools, r.templateKwargs);
  REQUIRE(ids.isOk());
  auto j = std::make_shared<Job>();
  j->promptIds = *ids;
  j->messages = r.messages;
  j->maxTokens = r.maxTokens;
  j->ignoreEos = r.ignoreEos;
  j->stop = r.stop;
  j->parseTools = r.toolChoice != ToolChoice::None;
  j->user = r.user;
  return j;
}

Done wait(const std::shared_ptr<Job>& j) {
  Done d;
  d.job = j;
  std::unique_lock<std::mutex> lk(j->mu);
  j->cv.wait(lk, [&] { return j->done; });
  for (auto& o : j->events) {
    const auto& e = o.event;
    if (e.kind == Kind::Content) d.content += e.text;
    if (e.kind == Kind::Reasoning) d.reasoning += e.text;
    if (e.kind == Kind::ToolBegin) d.calls.push_back({e.text, ""});
    if (e.kind == Kind::ToolArgs) d.calls[static_cast<size_t>(e.index)].second += e.text;
  }
  return d;
}

Done runOne(ServeEngine& eng, const std::string& request) {
  auto j = makeJob(eng.model(), request);
  REQUIRE(eng.submit(j));
  return wait(j);
}

const char* kScript = R"({
  "token_delay_ms": 0, "prefill_us_per_token": 0,
  "rules": [
    {"match": {"role": "user", "contains": "weather"},
     "reply": {"reasoning": "Need the tool.", "tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris", "days": 2}}]}},
    {"match": {"role": "tool"}, "reply": {"content": "It is sunny in Paris."}},
    {"match": {"contains": "stopme"}, "reply": {"content": "Hello END world"}},
    {"match": {"contains": "long"}, "reply": {"content": "x", "end": "none"}},
    {"match": {"contains": "boom"}, "reply": {"content": "abcdefgh"}, "fault": {"error_after_tokens": 3}},
    {"match": {"contains": "slow"}, "reply": {"content": "s", "end": "none"}, "token_delay_ms": 5}
  ]})";

std::string userReq(const std::string& text, const std::string& extra = "") {
  return R"({"messages":[{"role":"system","content":"You are helpful."},{"role":"user","content":")" + text +
         "\"}]" + extra + "}";
}

}  // namespace

TEST_CASE("engine: scripted tool call then answer, with usage", "[server][engine]") {
  ServeEngine eng(mock(kScript), {});
  const std::string tools =
      R"(,"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}],
         "chat_template_kwargs":{"enable_thinking":true})";
  Done d = runOne(eng, userReq("weather in Paris?", tools));
  CHECK(d.reasoning == "Need the tool.");
  CHECK(d.content.empty());
  REQUIRE(d.calls.size() == 1);
  CHECK(d.calls[0].first == "get_weather");
  CHECK(parse(d.calls[0].second)["days"].asInt() == 2);
  CHECK(d.job->finish == FinishReason::ToolCalls);
  CHECK(d.job->usage.promptTokens == static_cast<int>(d.job->promptIds.size()));
  CHECK(d.job->usage.completionTokens > 10);
  CHECK(d.job->usage.reasoningTokens == static_cast<int>(std::string("thought\nNeed the tool.").size()));
  CHECK(d.job->usage.cachedTokens == 0);

  // turn 2: the tool result; the prompt extends turn 1's (thoughts after the last user message are kept), so all of
  // turn 1's prompt + output is reused except what the template re-renders differently
  const std::string turn2 = R"({"messages":[{"role":"system","content":"You are helpful."},
    {"role":"user","content":"weather in Paris?"},
    {"role":"assistant","content":null,"reasoning_content":"Need the tool.","tool_calls":[{"id":"call_1","type":"function",
      "function":{"name":"get_weather","arguments":"{\"city\":\"Paris\",\"days\":2}"}}]},
    {"role":"tool","tool_call_id":"call_1","content":"sunny"}])" + tools + "}";
  Done d2 = runOne(eng, turn2);
  CHECK(d2.content == "It is sunny in Paris.");
  CHECK(d2.job->finish == FinishReason::Stop);
  // reused: turn 1's whole prompt + its output up to the stop id (the template renders the call identically)
  CHECK(d2.job->usage.cachedTokens >= static_cast<int>(d.job->promptIds.size()) + d.job->usage.completionTokens - 1);
}

TEST_CASE("engine: the ring rule limits reuse after a long divergence", "[server][engine]") {
  auto conv = [](const std::string& assistantReasoning) {
    return R"({"chat_template_kwargs":{"enable_thinking":true},"messages":[{"role":"user","content":"q1"},
      {"role":"assistant","content":"a1","reasoning_content":")" + assistantReasoning + R"("},
      {"role":"user","content":"q2"}]})";
  };
  const std::string longThought(3000, 't');
  for (bool ring : {false, true}) {
    std::string script = R"({"token_delay_ms":0,"prefill_us_per_token":0)";
    if (ring) script += R"(,"kv_rings":[{"rows":2048,"window":1024}])";
    script += "}";
    ServeEngine eng(mock(script), {});
    // turn A: the history as generated (its thoughts are rendered: they are after the last user message)
    Done a = runOne(eng, R"({"chat_template_kwargs":{"enable_thinking":true},"messages":[{"role":"user","content":"q1"},
      {"role":"assistant","content":"a1","reasoning_content":")" + longThought + R"("}]})");
    (void)a;
    // turn B: a new user message: the template strips the old thoughts -> divergence ~3000 tokens before the end
    Done b = runOne(eng, conv(longThought));
    if (ring) CHECK(b.job->usage.cachedTokens == 0);  // start over (ringReusablePrefix)
    else CHECK(b.job->usage.cachedTokens > 5);        // linear KV: the common prefix is kept
  }
}

TEST_CASE("engine: two conversations keep their own slots", "[server][engine]") {
  for (int slots : {1, 2}) {
    EngineOptions o;
    o.slots = slots;
    ServeEngine eng(mock(kScript), o);
    const std::string a1 = userReq(std::string(400, 'a') + " echo");
    const std::string b1 = userReq(std::string(400, 'b') + " echo");
    runOne(eng, a1);
    runOne(eng, b1);
    Done a2 = runOne(eng, a1);
    Done b2 = runOne(eng, b1);
    if (slots == 2) {
      CHECK(a2.job->usage.cachedTokens > 400);
      CHECK(b2.job->usage.cachedTokens > 400);
      CHECK(a2.job->slot != b2.job->slot);
    } else {
      CHECK(a2.job->usage.cachedTokens < 100);  // evicted by b (only the shared system prompt survives)
    }
    CHECK(eng.stats().slots.size() == static_cast<size_t>(slots));
  }
}

TEST_CASE("engine: a cold conversation takes a free slot and copies the shared prefix", "[server][engine]") {
  // two agents with one long system prompt (S5 slot rule): B's first turn shares only the system prompt with A's slot;
  // it must not cut A's conversation while a slot is free, and must not prefill the shared prompt again
  const std::string sys = std::string(600, 's');
  auto req = [&](const std::string& turns) {
    return R"({"messages":[{"role":"system","content":")" + sys + R"("},)" + turns + "]}";
  };
  const std::string a1 = req(R"({"role":"user","content":"alpha echo"})");
  const std::string b1 = req(R"({"role":"user","content":"bravo echo"})");
  for (int slots : {1, 2}) {
    EngineOptions o;
    o.slots = slots;
    ServeEngine eng(mock(kScript), o);
    Done x = runOne(eng, a1);
    Done y = runOne(eng, b1);
    CHECK(y.job->usage.cachedTokens >= 600);  // the system prompt: reused (1 slot) or copied (2 slots)
    if (slots == 2) {
      CHECK(y.job->slot != x.job->slot);
      CHECK(y.job->copiedTokens >= 600);
      const std::string a2 = req(R"({"role":"user","content":"alpha echo"},{"role":"assistant","content":")" +
                                 x.content + R"("},{"role":"user","content":"again echo"})");
      Done x2 = runOne(eng, a2);
      CHECK(x2.job->slot == x.job->slot);  // A's whole first turn is still cached
      // (the mock's Gemma-style template renders the generation prompt's empty thought channel only on the last
      // turn: the new prompt diverges in the old one's last ids)
      CHECK(x2.job->usage.cachedTokens + 16 >= static_cast<int>(x.job->promptIds.size()));
      CHECK(x2.job->copiedTokens == 0);
    } else {
      CHECK(y.job->copiedTokens == 0);  // one slot: plain reuse of the shared prefix
    }
  }
}

TEST_CASE("engine: two agents arriving together: the second copies the first's fresh system prompt", "[server][engine]") {
  const std::string sys = std::string(600, 's');
  auto req = [&](const std::string& u) {
    return R"({"messages":[{"role":"system","content":")" + sys + R"("},{"role":"user","content":")" + u + R"("}]})";
  };
  EngineOptions o;
  o.slots = 2;
  ServeEngine eng(mock(kScript), o);
  auto a = makeJob(eng.model(), req("alpha echo"));
  auto b = makeJob(eng.model(), req("bravo echo"));
  REQUIRE(eng.submit(a));
  REQUIRE(eng.submit(b));
  Done da = wait(a), db = wait(b);
  CHECK(da.job->slot != db.job->slot);
  CHECK(da.job->copiedTokens == 0);
  CHECK(db.job->copiedTokens >= 600);  // copied when its prefill started, after a's
  CHECK(db.job->usage.cachedTokens >= 600);
}

TEST_CASE("engine: no free slot -> the least recently used one", "[server][engine]") {
  EngineOptions o;
  o.slots = 2;
  ServeEngine eng(mock(kScript), o);
  Done a = runOne(eng, userReq(std::string(300, 'a') + " echo"));
  Done b = runOne(eng, userReq(std::string(300, 'b') + " echo"));
  Done c = runOne(eng, userReq(std::string(300, 'c') + " echo"));
  CHECK(a.job->slot != b.job->slot);
  CHECK(c.job->slot == a.job->slot);  // a is the LRU
  Done b2 = runOne(eng, userReq(std::string(300, 'b') + " echo"));
  CHECK(b2.job->slot == b.job->slot);
  CHECK(b2.job->usage.cachedTokens > 300);
}

TEST_CASE("engine: echo is deterministic", "[server][engine]") {
  ServeEngine eng(mock(kScript), {});
  Done x = runOne(eng, userReq("hello"));
  Done y = runOne(eng, userReq("hello"));
  CHECK(x.content.rfind("echo ", 0) == 0);
  CHECK(x.content == y.content);
  CHECK(y.job->usage.cachedTokens == static_cast<int>(y.job->promptIds.size()) - 1);
}

TEST_CASE("engine: stop strings, max tokens, ignore_eos, tool_choice none", "[server][engine]") {
  ServeEngine eng(mock(kScript), {});
  Done s = runOne(eng, userReq("stopme", R"(,"stop":["END"])"));
  CHECK(s.content == "Hello ");
  CHECK(s.job->finish == FinishReason::Stop);

  Done l = runOne(eng, userReq("long", R"(,"max_tokens":20)"));
  CHECK(l.job->finish == FinishReason::Length);
  CHECK(l.job->usage.completionTokens == 20);
  CHECK(l.content.size() == 20);

  Done z = runOne(eng, userReq("long", R"(,"max_tokens":0)"));
  CHECK(z.job->finish == FinishReason::Length);
  CHECK(z.job->usage.completionTokens == 0);

  Done e = runOne(eng, userReq("stopme", R"(,"max_tokens":40,"ignore_eos":true)"));
  CHECK(e.job->usage.completionTokens == 40);
  CHECK(e.job->finish == FinishReason::Length);

  const std::string tools = R"(,"tools":[{"type":"function","function":{"name":"get_weather"}}],"tool_choice":"none")";
  Done n = runOne(eng, userReq("weather?", tools));
  CHECK(n.calls.empty());
  CHECK(n.content.find("call:get_weather") != std::string::npos);
  CHECK(n.job->finish == FinishReason::Stop);
}

TEST_CASE("engine: a mid-stream fault ends the job with an error", "[server][engine]") {
  ServeEngine eng(mock(kScript), {});
  Done d = runOne(eng, userReq("boom"));
  REQUIRE(d.job->error.has_value());
  CHECK(d.job->error->status == 500);
  CHECK(d.content == "abc");
  CHECK(eng.stats().failed == 1);
}

TEST_CASE("engine: cancel stops within one mock token", "[server][engine]") {
  ServeEngine eng(mock(kScript), {});
  auto j = makeJob(eng.model(), userReq("slow"));
  REQUIRE(eng.submit(j));
  {
    std::unique_lock<std::mutex> lk(j->mu);
    j->cv.wait(lk, [&] { return j->events.size() >= 3 || j->done; });
  }
  j->cancelNs = lk::text::nowNs();
  j->cancel = true;
  Done d = wait(j);
  CHECK(d.job->cancelled);
  CHECK(d.job->tokensAfterCancel <= 1);
  const double ms = static_cast<double>(d.job->endNs - d.job->cancelNs) / 1e6;
  CHECK(ms < 10.0);  // one 5 ms token at most
  auto st = eng.stats();
  CHECK(st.cancelled == 1);
  REQUIRE(st.cancels.size() == 1);
  // the slot is reusable: the next request is served normally
  Done n = runOne(eng, userReq("stopme"));
  CHECK(n.content == "Hello END world");
}

TEST_CASE("engine: jobs run in FIFO order; a job cancelled while queued never runs", "[server][engine]") {
  EngineOptions o;
  o.slots = 1;  // one job at a time: b and c wait in the queue
  ServeEngine eng(mock(kScript), o);
  auto a = makeJob(eng.model(), userReq("slow", R"(,"max_tokens":10)"));
  auto b = makeJob(eng.model(), userReq("stopme"));
  auto c = makeJob(eng.model(), userReq("stopme"));
  REQUIRE(eng.submit(a));
  REQUIRE(eng.submit(b));
  REQUIRE(eng.submit(c));
  b->cancel = true;
  Done da = wait(a), db = wait(b), dc = wait(c);
  CHECK(db.job->cancelled);
  CHECK(db.job->events.empty());
  CHECK(dc.content == "Hello END world");
  CHECK(da.job->endNs <= dc.job->startNs);
  CHECK(da.job->usage.completionTokens == 10);
}

TEST_CASE("engine: jobs on different slots run at the same time; a third waits for a slot", "[server][engine]") {
  EngineOptions o;
  o.slots = 2;
  ServeEngine eng(mock(kScript), o);
  auto a = makeJob(eng.model(), userReq("slow a", R"(,"max_tokens":20)"));
  auto b = makeJob(eng.model(), userReq("slow b", R"(,"max_tokens":20)"));
  auto c = makeJob(eng.model(), userReq("slow c", R"(,"max_tokens":5)"));
  REQUIRE(eng.submit(a));
  REQUIRE(eng.submit(b));
  REQUIRE(eng.submit(c));
  Done da = wait(a), db = wait(b), dc = wait(c);
  CHECK(da.content == std::string(20, 's'));
  CHECK(db.content == std::string(20, 's'));
  CHECK(dc.content == std::string(5, 's'));
  CHECK(da.job->slot != db.job->slot);
  CHECK(db.job->startNs < da.job->endNs);  // interleaved, not one after the other
  CHECK(dc.job->startNs >= std::min(da.job->endNs, db.job->endNs));
  // per-slot token clocks: two streams of 20 x 5 ms take ~100 ms, not ~200 ms
  CHECK(std::max(da.job->endNs, db.job->endNs) - std::min(da.job->startNs, db.job->startNs) < 180'000'000ull);
}

TEST_CASE("engine: hermes_json mock round trip", "[server][engine]") {
  ServeEngine eng(mock(R"({"format":"hermes_json","token_delay_ms":0,"prefill_us_per_token":0,"rules":[
    {"match":{"role":"user"},"reply":{"reasoning":"hmm","content":"ok","tool_calls":[{"name":"ls","arguments":{"dir":"."}}]}}]})"),
                  {});
  Done d = runOne(eng, R"({"chat_template_kwargs":{"enable_thinking":true},"messages":[{"role":"user","content":"x"}],
    "tools":[{"type":"function","function":{"name":"ls"}}]})");
  CHECK(d.reasoning == "hmm");
  CHECK(d.content == "ok");
  REQUIRE(d.calls.size() == 1);
  CHECK(d.calls[0].first == "ls");
  CHECK(parse(d.calls[0].second)["dir"].asString() == ".");
  CHECK(d.job->finish == FinishReason::ToolCalls);
}
