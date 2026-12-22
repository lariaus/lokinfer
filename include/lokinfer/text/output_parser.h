// Model output -> OpenAI-style message parts, on token ids (lokinfer-server, docs/impl-notes/lokinfer-serve-research.md
// 5.3; S2 notes: docs/impl-notes/lokinfer-server-s2.md). The parser sees every generated id (special ones included:
// Gemma 4's tool-call markers and string delimiter are special tokens that the streamed text skips) and emits a stream
// of events: content / reasoning text deltas, and tool calls (begin with the name, argument JSON fragments, end).
//
// Formats (manifest key "tool_format"):
//   gemma4       <|tool_call>call:NAME{key:<|"|>str<|"|>,n:42,flag:true,obj:{...},list:[...]}<tool_call|>
//                (arguments translated to JSON on the fly: bare / quoted / <|"|> keys, <|"|> strings escaped, numbers,
//                booleans, null copied, nested objects and lists; a bare word that is not a JSON scalar becomes a string)
//   hermes_json  <tool_call>\n{"name": NAME, "arguments": {...}}\n</tool_call>  (Qwen3 / Hermes; the arguments' JSON
//                text is streamed as the model writes it, held until the name is known)
//   llama3_json  {"name": NAME, "parameters": {...}} as the whole reply (Llama 3.1 / 3.2 JSON tool calls), optionally
//                after <|python_tag|>; several calls separated by ';' / whitespace; "arguments" accepted for
//                "parameters" (stringified JSON too). There is no close marker: a reply whose first non-whitespace text
//                is '{' (or that reaches <|python_tag|>) is held and decided at finish(): calls if every object is a
//                call, else content. Text after the calls is content; an unbalanced trailing object counts as truncated.
//                Only enable it when the request has tools (a JSON answer to a plain question must stay content).
//   mistral      [TOOL_CALLS]NAME[ARGS]{...} per call, repeated for parallel calls, then the end of the reply (Mistral
//                v11+ templates: Mistral 5 Nano, Magistral, Devstral). The bytes between [TOOL_CALLS] and [ARGS] are
//                the name; the argument object is streamed as written; a call ends at the next [TOOL_CALLS] or at
//                finish() (complete when its object closed, else truncated).
//   none         no tool parsing (tool_choice "none": calls stay text, the markers are dropped like any special token)
// Reasoning uses the manifest's "reasoning" markers (lokinfer/text/reasoning.h); a tool-call open marker also ends an
// unclosed reasoning block (Gemma 4 may call a tool from inside its thoughts).
//
// Whitespace at reasoning boundaries is trimmed (Qwen writes "<think>\nR\n</think>\n\nA": reasoning "R", content "A").
// Guarantees: a tool call's name is emitted whole, once; its argument fragments concatenate to the call's JSON text
// (valid JSON when the call was closed); text deltas are whole UTF-8 characters; content never contains special tokens.
// A call whose header is malformed ("call:" missing, no name) becomes content. A call cut off by the end of generation
// (length) keeps what was streamed (truncated JSON, as the OpenAI API does) and counts in truncatedCalls(); with
// holdToolCalls(true) (the server's mode) a call's events are released only when it is closed, so a cut-off call is
// never emitted at all (it still counts in truncatedCalls(), not in toolCalls()).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "lokinfer/ir/status.h"
#include "lokinfer/text/reasoning.h"

namespace lk::text {

class Tokenizer;

// What the parser needs from a vocabulary: raw bytes per id (special tokens included), which ids are special, and the
// id of a marker string. Implemented over lk::text::Tokenizer (TokenizerVocab) and by the server's mock model.
class Vocab {
 public:
  virtual ~Vocab() = default;
  virtual std::string_view bytes(int32_t id) const = 0;
  virtual bool special(int32_t id) const = 0;
  virtual int32_t idOf(std::string_view piece) const = 0;  // -1: none
};

class TokenizerVocab final : public Vocab {
 public:
  explicit TokenizerVocab(std::shared_ptr<const Tokenizer> tok) : tok_(std::move(tok)) {}
  std::string_view bytes(int32_t id) const override;
  bool special(int32_t id) const override;
  int32_t idOf(std::string_view piece) const override;

 private:
  std::shared_ptr<const Tokenizer> tok_;
};

enum class ToolFormat { None, Gemma4, HermesJson, Llama3Json, Mistral };
Expected<ToolFormat> toolFormatFromName(std::string_view name);
const char* toolFormatName(ToolFormat f);

struct OutputFormat {
  ToolFormat tools = ToolFormat::None;
  int32_t toolOpen = -1, toolClose = -1;  // gemma4 <|tool_call> / <tool_call|>; hermes_json <tool_call> / </tool_call>;
                                          // llama3_json <|python_tag|> / none; mistral [TOOL_CALLS] / none
  int32_t argsMarker = -1;                // mistral [ARGS]
  int32_t stringDelim = -1;               // gemma4 <|"|>
  ReasoningFormat reasoning;              // invalid = no reasoning split
  // The marker ids of `tools` from the vocabulary (an error names a missing marker).
  static Expected<OutputFormat> make(ToolFormat tools, ReasoningFormat reasoning, const Vocab& vocab);
};

struct OutputEvent {
  enum class Kind { Content, Reasoning, ToolBegin, ToolArgs, ToolEnd };
  Kind kind = Kind::Content;
  int index = -1;    // tool calls: 0, 1, ... in output order
  std::string text;  // Content / Reasoning: UTF-8 text; ToolBegin: the name; ToolArgs: a JSON fragment
};

class OutputParser {
 public:
  // promptIds decide the start state of the reasoning split (a prompt ending inside an open block starts in it).
  // parseTools false: tool markers are ignored (tool_choice "none").
  OutputParser(OutputFormat fmt, const Vocab& vocab, const std::vector<int32_t>& promptIds, bool parseTools = true);
  ~OutputParser();
  // One generated id (not a stop id: the caller handles those). Appends events to `out`.
  void push(int32_t id, std::vector<OutputEvent>& out);
  // End of generation: releases held text; an unterminated call ends (see truncatedCalls()).
  void finish(std::vector<OutputEvent>& out);
  // Hold each tool call's events (begin, arguments) until its close marker; an unclosed call is dropped.
  void holdToolCalls(bool hold) { holdCalls_ = hold; }

  int toolCalls() const { return calls_; }  // calls begun (ToolBegin emitted; in hold mode: not dropped)
  int truncatedCalls() const { return truncated_; }
  int malformedCalls() const { return malformed_; }
  int reasoningTokens() const { return reasoningTokens_; }
  bool inToolCall() const;

  struct Impl;

 private:
  OutputFormat fmt_;
  const Vocab& vocab_;
  bool parseTools_;
  bool holdCalls_ = false;
  ReasoningSplitter split_;
  std::string textPend_;    // answer bytes not yet emitted (an incomplete UTF-8 tail)
  std::string reasonPend_;  // reasoning bytes, same
  std::string wsHeld_;      // whitespace-only content after a tool call (dropped unless text follows)
  std::string reasonWs_;    // trailing whitespace of the reasoning so far (dropped if the block ends here)
  bool reasonLead_ = false;   // at the start of a reasoning block: leading whitespace dropped
  bool contentLead_ = false;  // right after a reasoning block: leading whitespace dropped
  int calls_ = 0, truncated_ = 0, malformed_ = 0, reasoningTokens_ = 0;
  std::unique_ptr<Impl> call_;  // the tool call being parsed, null outside one
  enum class L3 { Start, Plain, Hold } l3_ = L3::Start;  // llama3_json: reply not yet decided / text / held as calls
  std::string l3Buf_;                                     // llama3_json: held reply bytes

  void text(std::string_view bytes, bool reasoning, std::vector<OutputEvent>& out);
  void flushText(std::vector<OutputEvent>& out, bool final);
  void emitContent(std::string s, std::vector<OutputEvent>& out);
  void endCall(bool closed, std::vector<OutputEvent>& out);
  void l3Push(int32_t id, std::vector<OutputEvent>& out);
  void l3Finish(std::vector<OutputEvent>& out);
};

// The length of the longest prefix of `s` that ends on a UTF-8 character boundary (an incomplete multi-byte sequence
// at the end is excluded; invalid bytes count as complete).
size_t utf8CompletePrefix(std::string_view s);
// Appends `s` as JSON string content (no quotes): ", \ and control characters escaped, other bytes copied.
void jsonEscapeAppend(std::string_view s, std::string& out);

}  // namespace lk::text
