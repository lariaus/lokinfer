// OpenAI chat-completions mapping for lokinfer-server (docs/impl-notes/lokinfer-server-s2.md; API surface:
// docs/impl-notes/lokinfer-serve-research.md section 2). Pure functions, no I/O:
//   - request JSON -> ChatRequest (validated; messages normalized for the chat template);
//   - parser events -> SSE chunk bytes (`data: {...}\n\n`), the final finish / usage chunks, errors;
//   - non-streaming: events accumulated into one chat.completion body.
// Chunks are written by hand (no JSON tree per token): they are built per generated token on the hot path.
#pragma once
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "lokinfer/text/json.h"
#include "lokinfer/text/output_parser.h"

namespace lk::server {

// An OpenAI-shaped error: HTTP status + {"error": {"message", "type", "param", "code"}}.
struct ApiError {
  int status = 400;
  std::string message;
  std::string type = "invalid_request_error";
  std::string param;  // empty: null
  std::string code;   // empty: the HTTP status as a number (llama.cpp's shape)
};
ApiError badRequest(std::string message, std::string param = {});
// The context-overflow error: a 400 whose message matches pi's overflow patterns ("exceeds the available context
// size", llama.cpp's wording), so pi compacts instead of retrying.
ApiError contextOverflow(int promptTokens, int ctxSize);

enum class ToolChoice { Auto, None, Required, Named };

struct ChatRequest {
  std::string model;
  json::Value messages;        // normalized for the chat template (see normalizeMessages)
  json::Value tools;           // the request's tools array (OpenAI shape), null when none / empty
  ToolChoice toolChoice = ToolChoice::Auto;
  std::string toolName;        // ToolChoice::Named
  json::Value templateKwargs;  // object: enable_thinking (from chat_template_kwargs / reasoning_effort), ...
  bool stream = false, includeUsage = false;
  int maxTokens = -1;          // max_completion_tokens, else max_tokens; -1 = unset
  std::vector<std::string> stop;
  // sampling: < 0 / unset = the model's defaults
  double temperature = -1, topP = -1, minP = -1;
  int topK = -1;
  double presencePenalty = 0, frequencyPenalty = 0;
  std::optional<uint64_t> seed;
  bool ignoreEos = false;      // extension (benchmarks)
  bool cachePrompt = true;     // extension: false = never reuse a slot's KV for this request
  std::string user;            // the `user` field (a slot-affinity key)
};

// Parses and validates a request body. Unknown fields are ignored (pi sends store, strict, prompt_cache_key, ...).
std::optional<ApiError> parseChatRequest(const json::Value& body, ChatRequest& out);

// OpenAI messages -> the chat template's messages:
//   system / developer -> system; content parts -> text joined with "\n" (images / audio: an error);
//   assistant content null -> ""; tool_calls[].function.arguments (a JSON string) -> the parsed object (kept as a
//   string when it is not JSON); reasoning_content / reasoning / reasoning_text -> reasoning_content;
//   tool messages get `name` from the assistant call with the same tool_call_id (Gemma 4 renders response:NAME).
std::optional<ApiError> normalizeMessages(const json::Value& in, json::Value& out);

enum class FinishReason { Stop, Length, ToolCalls };
const char* finishReasonName(FinishReason f);

struct Usage {
  int promptTokens = 0, completionTokens = 0, cachedTokens = 0, reasoningTokens = 0;
  // timings extension (llama.cpp-style names), ms
  double queueMs = 0, promptMs = 0, predictedMs = 0;
};

// Identity of one response: the same on every chunk.
struct ResponseCtx {
  std::string id;          // chatcmpl-...
  int64_t created = 0;     // unix seconds
  std::string model;       // echoed from the request
  std::string reasoningKey = "reasoning_content";  // or "reasoning"
  bool usageNull = false;  // include_usage: every chunk but the last carries "usage": null (OpenAI's shape)
};

std::string newCompletionId(std::mt19937_64& rng);
std::string newToolCallId(std::mt19937_64& rng);  // call_ + 24 alphanumerics

// SSE events, each a complete `data: ...\n\n` frame, appended to `out`.
void appendRoleChunk(const ResponseCtx& c, std::string& out);
// One parser event. ToolBegin needs the call's id; ToolEnd writes nothing.
void appendEventChunk(const ResponseCtx& c, const text::OutputEvent& e, std::string_view toolCallId, std::string& out);
void appendFinishChunk(const ResponseCtx& c, FinishReason f, std::string& out);
void appendUsageChunk(const ResponseCtx& c, const Usage& u, std::string& out);
void appendErrorEvent(const ApiError& e, std::string& out);
inline constexpr std::string_view kDone = "data: [DONE]\n\n";

// Response bodies.
std::string errorBody(const ApiError& e);
std::string usageJson(const Usage& u);

// Non-streaming: the events of one response accumulated into a message.
struct MessageAccumulator {
  struct Call {
    std::string id, name, args;
  };
  std::string content, reasoning;
  std::vector<Call> calls;
  void add(const text::OutputEvent& e, std::string_view toolCallId);
};
std::string completionBody(const ResponseCtx& c, const MessageAccumulator& m, FinishReason f, const Usage& u);

std::string modelsBody(const std::vector<std::string>& ids, int64_t created);

}  // namespace lk::server
