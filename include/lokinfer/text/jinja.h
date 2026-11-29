// Chat templates: a Jinja2-subset interpreter reproducing Hugging Face's chat-template environment byte for byte
// (transformers' ImmutableSandboxedEnvironment(trim_blocks, lstrip_blocks, loopcontrols) + raise_exception, strftime_now
// and the json.dumps-style tojson). Pure C++20, no exceptions, no regex engine: runs on iOS. Design notes: src/text/jinja.cpp.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "lokinfer/ir/status.h"
#include "lokinfer/text/json.h"

namespace lk::text {

// A run of rendered text. `user`: the bytes come from message / tool / document strings (input marking, llama.cpp PR
// #18462 semantics): one-to-one string ops keep the flag, concatenation of marked and unmarked text splits segments,
// split() / replace() results are marked only if their whole source was. The tokenizer encodes user segments with
// added-token matching off (HF's sanitize_control_tokens).
struct TemplateSegment {
  std::string text;
  bool user = false;
};

struct TemplateOptions {
  bool addGenerationPrompt = true;
  json::Value kwargs;              // extra template variables (an object): enable_thinking, date_string, reasoning_effort,
                                   // tools, documents, other special tokens (pad_token, ...). tools / documents are
                                   // input-marked like messages.
  std::string bosToken, eosToken;  // bos_token / eos_token (left undefined when empty, like HF when the tokenizer has none)
  int64_t nowUnixSeconds = 0;      // strftime_now's clock (0 = the real clock), rendered in the local time zone
};

namespace jinja_detail {
struct Program;
}

class ChatTemplate {
 public:
  // Parses a template (syntax errors: "line:col: message").
  static Expected<std::shared_ptr<const ChatTemplate>> parse(std::string_view source);
  // messages: a JSON array of {role, content, ...}. Errors: raise_exception(msg) -> Status::error(msg) (exact message);
  // other render errors carry "line:col: ".
  Expected<std::vector<TemplateSegment>> render(const json::Value& messages, const TemplateOptions& o) const;
  Expected<std::string> renderText(const json::Value& messages, const TemplateOptions& o) const;  // segments joined

  ~ChatTemplate();
  ChatTemplate(const ChatTemplate&) = delete;
  ChatTemplate& operator=(const ChatTemplate&) = delete;

 private:
  ChatTemplate();
  std::unique_ptr<jinja_detail::Program> prog_;
};

}  // namespace lk::text

#define LK_TEXT_HAVE_CHAT_TEMPLATE 1
