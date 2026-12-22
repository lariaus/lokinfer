// OpenAI chat-completions mapping (include/lokinfer/server/openai.h).
#include "lokinfer/server/openai.h"

#include <cmath>
#include <cstdio>
#include <map>

namespace lk::server {

using json::Value;
using text::jsonEscapeAppend;
using text::OutputEvent;

namespace {

Value str(std::string s) {
  Value v;
  v.kind = Value::Kind::String;
  v.string = std::move(s);
  return v;
}
Value boolean(bool b) {
  Value v;
  v.kind = Value::Kind::Bool;
  v.boolean = b;
  return v;
}
Value object() {
  Value v;
  v.kind = Value::Kind::Object;
  return v;
}
Value array() {
  Value v;
  v.kind = Value::Kind::Array;
  return v;
}
void set(Value& o, const std::string& k, Value v) {
  if (!o.object.count(k)) o.order.push_back(k);
  o.object[k] = std::move(v);
}
bool has(const Value& o, std::string_view k) { return o.isObject() && o.object.count(std::string(k)) != 0; }

void quoted(std::string_view s, std::string& out) {
  out += '"';
  jsonEscapeAppend(s, out);
  out += '"';
}

void num(double d, std::string& out) {
  char buf[32];
  if (std::isfinite(d) && d == std::floor(d) && std::fabs(d) < 1e15) std::snprintf(buf, sizeof buf, "%.0f", d);
  else std::snprintf(buf, sizeof buf, "%.3f", d);
  out += buf;
}

const char* kAlnum = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

std::string randomAlnum(std::mt19937_64& rng, int n) {
  std::string s;
  for (int i = 0; i < n; ++i) s += kAlnum[rng() % 62];
  return s;
}

// A content value (string, null or an array of parts) -> text.
std::optional<ApiError> contentText(const Value& c, const std::string& param, std::string& out) {
  out.clear();
  if (c.isNull()) return std::nullopt;
  if (c.isString()) {
    out = c.string;
    return std::nullopt;
  }
  if (!c.isArray()) return badRequest("content must be a string or an array of content parts", param);
  bool first = true;
  for (const Value& p : c.array) {
    const std::string& t = p["type"].asString();
    if (t == "text" || t == "input_text") {
      if (!first) out += '\n';
      out += p["text"].asString();
      first = false;
    } else if (t == "image_url" || t == "input_image" || t == "image") {
      return badRequest("image input is not supported by this model", param);
    } else if (t == "input_audio" || t == "audio") {
      return badRequest("audio input is not supported by this model", param);
    } else {
      return badRequest("unsupported content part type '" + t + "'", param);
    }
  }
  return std::nullopt;
}

bool optNumber(const Value& body, const char* key, double lo, double hi, double& out, std::optional<ApiError>& err) {
  const Value& v = body[key];
  if (v.isNull()) return false;
  if (!v.isNumber() || v.number < lo || v.number > hi) {
    char buf[128];
    std::snprintf(buf, sizeof buf, "%s must be a number in [%g, %g]", key, lo, hi);
    err = badRequest(buf, key);
    return false;
  }
  out = v.number;
  return true;
}

}  // namespace

ApiError badRequest(std::string message, std::string param) {
  ApiError e;
  e.status = 400;
  e.message = std::move(message);
  e.param = std::move(param);
  return e;
}

ApiError contextOverflow(int promptTokens, int ctxSize) {
  ApiError e;
  e.status = 400;
  e.type = "exceed_context_size_error";
  e.code = "context_length_exceeded";
  e.message = "the request exceeds the available context size (" + std::to_string(promptTokens) + " prompt tokens, " +
              std::to_string(ctxSize) + " context), try increasing it or compacting the conversation";
  return e;
}

std::optional<ApiError> normalizeMessages(const Value& in, Value& out) {
  if (!in.isArray() || in.array.empty()) return badRequest("messages must be a non-empty array", "messages");
  out = array();
  std::map<std::string, std::string> callNames;  // tool_call_id -> function name
  for (size_t i = 0; i < in.array.size(); ++i) {
    const Value& m = in.array[i];
    const std::string param = "messages[" + std::to_string(i) + "]";
    if (!m.isObject()) return badRequest("each message must be an object", param);
    std::string role = m["role"].asString();
    Value o = object();
    std::string text;
    if (auto e = contentText(m["content"], param + ".content", text)) return e;
    if (role == "system" || role == "developer") {
      set(o, "role", str("system"));
      set(o, "content", str(text));
    } else if (role == "user") {
      set(o, "role", str("user"));
      set(o, "content", str(text));
    } else if (role == "assistant") {
      set(o, "role", str("assistant"));
      set(o, "content", str(text));
      for (const char* k : {"reasoning_content", "reasoning", "reasoning_text"}) {
        if (m[k].isString() && !m[k].string.empty()) {
          set(o, "reasoning_content", str(m[k].string));
          break;
        }
      }
      const Value& tc = m["tool_calls"];
      if (!tc.isNull()) {
        if (!tc.isArray()) return badRequest("tool_calls must be an array", param + ".tool_calls");
        Value calls = array();
        for (size_t j = 0; j < tc.array.size(); ++j) {
          const Value& c = tc.array[j];
          const std::string cp = param + ".tool_calls[" + std::to_string(j) + "]";
          const Value& fn = c["function"];
          if (!fn.isObject() || !fn["name"].isString() || fn["name"].string.empty())
            return badRequest("a tool call needs function.name", cp);
          Value call = object();
          if (c["id"].isString()) {
            set(call, "id", str(c["id"].string));
            callNames[c["id"].string] = fn["name"].string;
          }
          set(call, "type", str("function"));
          Value f = object();
          set(f, "name", str(fn["name"].string));
          const Value& a = fn["arguments"];
          if (a.isString()) {
            auto parsed = json::parse(a.string);
            set(f, "arguments", parsed.isOk() ? *parsed : a);  // not JSON: kept as the raw string
          } else if (a.isNull()) {
            set(f, "arguments", object());
          } else {
            set(f, "arguments", a);
          }
          set(call, "function", std::move(f));
          calls.array.push_back(std::move(call));
        }
        if (!calls.array.empty()) set(o, "tool_calls", std::move(calls));
      }
    } else if (role == "tool") {
      set(o, "role", str("tool"));
      set(o, "content", str(text));
      const std::string id = m["tool_call_id"].asString();
      if (!id.empty()) set(o, "tool_call_id", str(id));
      std::string name = m["name"].asString();
      if (name.empty()) {
        auto it = callNames.find(id);
        if (it != callNames.end()) name = it->second;
      }
      if (!name.empty()) set(o, "name", str(name));
    } else {
      return badRequest("unsupported message role '" + role + "'", param + ".role");
    }
    out.array.push_back(std::move(o));
  }
  return std::nullopt;
}

std::optional<ApiError> parseChatRequest(const Value& body, ChatRequest& r) {
  if (!body.isObject()) return badRequest("the request body must be a JSON object");
  r = ChatRequest{};
  r.model = body["model"].asString();
  if (auto e = normalizeMessages(body["messages"], r.messages)) return e;

  const Value& n = body["n"];
  if (!n.isNull() && (!n.isNumber() || n.number != 1)) return badRequest("only n = 1 is supported", "n");
  if (!body["stream"].isNull()) {
    if (body["stream"].kind != Value::Kind::Bool) return badRequest("stream must be a boolean", "stream");
    r.stream = body["stream"].boolean;
  }
  r.includeUsage = r.stream && body["stream_options"]["include_usage"].kind == Value::Kind::Bool &&
                   body["stream_options"]["include_usage"].boolean;
  for (const char* k : {"max_tokens", "max_completion_tokens"}) {  // the latter wins
    const Value& v = body[k];
    if (v.isNull()) continue;
    if (!v.isNumber() || v.number < 0 || v.number != std::floor(v.number))
      return badRequest(std::string(k) + " must be a non-negative integer", k);
    r.maxTokens = v.number > 1e9 ? 1000000000 : static_cast<int>(v.number);
  }
  const Value& stop = body["stop"];
  if (stop.isString()) {
    if (!stop.string.empty()) r.stop.push_back(stop.string);
  } else if (stop.isArray()) {
    for (const Value& s : stop.array) {
      if (!s.isString()) return badRequest("stop must be a string or an array of strings", "stop");
      if (!s.string.empty()) r.stop.push_back(s.string);
    }
  } else if (!stop.isNull()) {
    return badRequest("stop must be a string or an array of strings", "stop");
  }
  std::optional<ApiError> err;
  optNumber(body, "temperature", 0, 2, r.temperature, err);
  optNumber(body, "top_p", 0, 1, r.topP, err);
  optNumber(body, "min_p", 0, 1, r.minP, err);
  optNumber(body, "presence_penalty", -2, 2, r.presencePenalty, err);
  optNumber(body, "frequency_penalty", -2, 2, r.frequencyPenalty, err);
  double d = 0;
  if (optNumber(body, "top_k", -1, 1e9, d, err)) r.topK = static_cast<int>(d);
  if (optNumber(body, "seed", -9.2e18, 9.2e18, d, err)) r.seed = static_cast<uint64_t>(static_cast<int64_t>(d));
  if (err) return err;
  if (body["logprobs"].kind == Value::Kind::Bool && body["logprobs"].boolean)
    return badRequest("logprobs are not supported", "logprobs");
  const std::string rf = body["response_format"]["type"].asString();
  if (!rf.empty() && rf != "text") return badRequest("response_format '" + rf + "' is not supported", "response_format");

  // tools
  const Value& tools = body["tools"];
  std::vector<std::string> names;
  if (!tools.isNull()) {
    if (!tools.isArray()) return badRequest("tools must be an array", "tools");
    for (size_t i = 0; i < tools.array.size(); ++i) {
      const Value& t = tools.array[i];
      const Value& fn = t["function"];
      if (t["type"].asString() != "function" || !fn.isObject() || !fn["name"].isString() || fn["name"].string.empty())
        return badRequest("each tool must be {type: \"function\", function: {name, ...}}",
                          "tools[" + std::to_string(i) + "]");
      names.push_back(fn["name"].string);
    }
    if (!tools.array.empty()) r.tools = tools;
  }
  const Value& tc = body["tool_choice"];
  if (tc.isString()) {
    if (tc.string == "auto") r.toolChoice = ToolChoice::Auto;
    else if (tc.string == "none") r.toolChoice = ToolChoice::None;
    else if (tc.string == "required") r.toolChoice = ToolChoice::Required;
    else return badRequest("tool_choice must be none, auto, required or a named function", "tool_choice");
  } else if (tc.isObject()) {
    r.toolChoice = ToolChoice::Named;
    r.toolName = tc["function"]["name"].asString();
    bool found = false;
    for (const auto& nm : names) found |= nm == r.toolName;
    if (!found) return badRequest("tool_choice names a function that is not in tools", "tool_choice");
  } else if (!tc.isNull()) {
    return badRequest("tool_choice must be none, auto, required or a named function", "tool_choice");
  }
  if ((r.toolChoice == ToolChoice::Required || r.toolChoice == ToolChoice::Named) && names.empty())
    return badRequest("tool_choice requires tools", "tool_choice");

  // chat_template_kwargs and reasoning_effort (thinking)
  r.templateKwargs = object();
  const Value& kw = body["chat_template_kwargs"];
  if (!kw.isNull() && !kw.isObject()) return badRequest("chat_template_kwargs must be an object", "chat_template_kwargs");
  // every key goes to the template, like llama.cpp's server (tools/server/server-common.cpp passes all
  // chat_template_kwargs items through; S4: date_string etc.), except the variables the server itself provides
  if (kw.isObject())
    for (const std::string* k : kw.keys()) {
      if (*k == "messages" || *k == "tools" || *k == "add_generation_prompt" || *k == "bos_token" || *k == "eos_token")
        return badRequest("chat_template_kwargs." + *k + " is set by the server", "chat_template_kwargs");
      set(r.templateKwargs, *k, kw[*k]);
    }
  const Value& effort = body["reasoning_effort"];
  if (effort.isString() && !has(r.templateKwargs, "enable_thinking"))
    set(r.templateKwargs, "enable_thinking", boolean(effort.string != "none"));
  // the effort itself too (templates with effort levels: Mistral 5 Nano; the model's reasoning_effort_map maps it)
  if (effort.isString() && !has(r.templateKwargs, "reasoning_effort")) set(r.templateKwargs, "reasoning_effort", effort);

  if (body["ignore_eos"].kind == Value::Kind::Bool) r.ignoreEos = body["ignore_eos"].boolean;
  if (body["cache_prompt"].kind == Value::Kind::Bool) r.cachePrompt = body["cache_prompt"].boolean;
  r.user = body["user"].asString();
  return std::nullopt;
}

const char* finishReasonName(FinishReason f) {
  switch (f) {
    case FinishReason::Length: return "length";
    case FinishReason::ToolCalls: return "tool_calls";
    default: return "stop";
  }
}

std::string newCompletionId(std::mt19937_64& rng) { return "chatcmpl-" + randomAlnum(rng, 29); }
std::string newToolCallId(std::mt19937_64& rng) { return "call_" + randomAlnum(rng, 24); }

namespace {

// `data: {"id":...,"object":"chat.completion.chunk","created":...,"model":...,"choices":[` (open: the caller writes
// the choices and closes with chunkEnd)
void chunkStart(const ResponseCtx& c, std::string& out) {
  out += "data: {\"id\":";
  quoted(c.id, out);
  out += ",\"object\":\"chat.completion.chunk\",\"created\":";
  out += std::to_string(c.created);
  out += ",\"model\":";
  quoted(c.model, out);
  out += ",\"system_fingerprint\":\"lokinfer\",\"choices\":[";
}
void chunkEnd(const ResponseCtx& c, std::string& out) {
  out += c.usageNull ? "],\"usage\":null}\n\n" : "]}\n\n";
}
void choiceStart(std::string& out) { out += "{\"index\":0,\"delta\":{"; }
void choiceEnd(std::string& out, const char* finish) {
  out += "},\"logprobs\":null,\"finish_reason\":";
  if (finish) quoted(finish, out);
  else out += "null";
  out += '}';
}

}  // namespace

void appendRoleChunk(const ResponseCtx& c, std::string& out) {
  chunkStart(c, out);
  choiceStart(out);
  out += "\"role\":\"assistant\",\"content\":\"\"";
  choiceEnd(out, nullptr);
  chunkEnd(c, out);
}

void appendEventChunk(const ResponseCtx& c, const OutputEvent& e, std::string_view toolCallId, std::string& out) {
  if (e.kind == OutputEvent::Kind::ToolEnd) return;
  if ((e.kind == OutputEvent::Kind::Content || e.kind == OutputEvent::Kind::Reasoning ||
       e.kind == OutputEvent::Kind::ToolArgs) && e.text.empty())
    return;
  chunkStart(c, out);
  choiceStart(out);
  switch (e.kind) {
    case OutputEvent::Kind::Content:
      out += "\"content\":";
      quoted(e.text, out);
      break;
    case OutputEvent::Kind::Reasoning:
      quoted(c.reasoningKey, out);
      out += ':';
      quoted(e.text, out);
      break;
    case OutputEvent::Kind::ToolBegin:
      out += "\"tool_calls\":[{\"index\":";
      out += std::to_string(e.index);
      out += ",\"id\":";
      quoted(toolCallId, out);
      out += ",\"type\":\"function\",\"function\":{\"name\":";
      quoted(e.text, out);
      out += ",\"arguments\":\"\"}}]";
      break;
    case OutputEvent::Kind::ToolArgs:
      out += "\"tool_calls\":[{\"index\":";
      out += std::to_string(e.index);
      out += ",\"function\":{\"arguments\":";
      quoted(e.text, out);
      out += "}}]";
      break;
    default: break;
  }
  choiceEnd(out, nullptr);
  chunkEnd(c, out);
}

void appendFinishChunk(const ResponseCtx& c, FinishReason f, std::string& out) {
  chunkStart(c, out);
  choiceStart(out);
  choiceEnd(out, finishReasonName(f));
  chunkEnd(c, out);
}

std::string usageJson(const Usage& u) {
  std::string out = "{\"prompt_tokens\":" + std::to_string(u.promptTokens) +
                    ",\"completion_tokens\":" + std::to_string(u.completionTokens) +
                    ",\"total_tokens\":" + std::to_string(u.promptTokens + u.completionTokens) +
                    ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(u.cachedTokens) +
                    "},\"completion_tokens_details\":{\"reasoning_tokens\":" + std::to_string(u.reasoningTokens) + "}}";
  return out;
}

namespace {
void timingsJson(const Usage& u, std::string& out) {
  out += "\"timings\":{\"cache_n\":" + std::to_string(u.cachedTokens) +
         ",\"prompt_n\":" + std::to_string(u.promptTokens - u.cachedTokens) + ",\"prompt_ms\":";
  num(u.promptMs, out);
  out += ",\"predicted_n\":" + std::to_string(u.completionTokens) + ",\"predicted_ms\":";
  num(u.predictedMs, out);
  out += ",\"queue_ms\":";
  num(u.queueMs, out);
  out += '}';
}
}  // namespace

void appendUsageChunk(const ResponseCtx& c, const Usage& u, std::string& out) {
  ResponseCtx last = c;
  last.usageNull = false;
  chunkStart(last, out);
  out += "],\"usage\":";
  out += usageJson(u);
  out += ',';
  timingsJson(u, out);
  out += "}\n\n";
}

std::string errorBody(const ApiError& e) {
  std::string out = "{\"error\":{\"message\":";
  quoted(e.message, out);
  out += ",\"type\":";
  quoted(e.type, out);
  out += ",\"param\":";
  if (e.param.empty()) out += "null";
  else quoted(e.param, out);
  out += ",\"code\":";
  if (e.code.empty()) out += std::to_string(e.status);
  else quoted(e.code, out);
  out += "}}";
  return out;
}

void appendErrorEvent(const ApiError& e, std::string& out) {
  out += "data: ";
  out += errorBody(e);
  out += "\n\n";
}

void MessageAccumulator::add(const OutputEvent& e, std::string_view toolCallId) {
  switch (e.kind) {
    case OutputEvent::Kind::Content: content += e.text; break;
    case OutputEvent::Kind::Reasoning: reasoning += e.text; break;
    case OutputEvent::Kind::ToolBegin: calls.push_back({std::string(toolCallId), e.text, ""}); break;
    case OutputEvent::Kind::ToolArgs:
      if (e.index >= 0 && static_cast<size_t>(e.index) < calls.size()) calls[static_cast<size_t>(e.index)].args += e.text;
      break;
    default: break;
  }
}

std::string completionBody(const ResponseCtx& c, const MessageAccumulator& m, FinishReason f, const Usage& u) {
  std::string out = "{\"id\":";
  quoted(c.id, out);
  out += ",\"object\":\"chat.completion\",\"created\":" + std::to_string(c.created) + ",\"model\":";
  quoted(c.model, out);
  out += ",\"system_fingerprint\":\"lokinfer\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
  if (m.content.empty() && !m.calls.empty()) out += "null";
  else quoted(m.content, out);
  if (!m.reasoning.empty()) {
    out += ',';
    quoted(c.reasoningKey, out);
    out += ':';
    quoted(m.reasoning, out);
  }
  if (!m.calls.empty()) {
    out += ",\"tool_calls\":[";
    for (size_t i = 0; i < m.calls.size(); ++i) {
      if (i) out += ',';
      out += "{\"id\":";
      quoted(m.calls[i].id, out);
      out += ",\"type\":\"function\",\"function\":{\"name\":";
      quoted(m.calls[i].name, out);
      out += ",\"arguments\":";
      quoted(m.calls[i].args, out);
      out += "}}";
    }
    out += ']';
  }
  out += "},\"logprobs\":null,\"finish_reason\":";
  quoted(finishReasonName(f), out);
  out += "}],\"usage\":" + usageJson(u) + ',';
  timingsJson(u, out);
  out += '}';
  return out;
}

std::string modelsBody(const std::vector<std::string>& ids, int64_t created) {
  std::string out = "{\"object\":\"list\",\"data\":[";
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i) out += ',';
    out += "{\"id\":";
    quoted(ids[i], out);
    out += ",\"object\":\"model\",\"created\":" + std::to_string(created) + ",\"owned_by\":\"lokinfer\"}";
  }
  out += "]}";
  return out;
}

}  // namespace lk::server
