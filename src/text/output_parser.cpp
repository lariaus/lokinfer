// Output parser (include/lokinfer/text/output_parser.h): ids -> content / reasoning / tool-call events.
#include "lokinfer/text/output_parser.h"

#include <cstring>

#include "lokinfer/text/tokenizer.h"

namespace lk::text {

std::string_view TokenizerVocab::bytes(int32_t id) const { return tok_->tokenBytes(id, false); }
bool TokenizerVocab::special(int32_t id) const { return tok_->isSpecial(id); }
int32_t TokenizerVocab::idOf(std::string_view piece) const { return tok_->idOf(piece); }

Expected<ToolFormat> toolFormatFromName(std::string_view name) {
  if (name.empty() || name == "none") return ToolFormat::None;
  if (name == "gemma4") return ToolFormat::Gemma4;
  if (name == "hermes_json") return ToolFormat::HermesJson;
  if (name == "llama3_json") return ToolFormat::Llama3Json;
  if (name == "mistral") return ToolFormat::Mistral;
  return Status::error("unknown tool_format '" + std::string(name) + "' (gemma4, hermes_json, llama3_json, none)");
}

const char* toolFormatName(ToolFormat f) {
  switch (f) {
    case ToolFormat::Gemma4: return "gemma4";
    case ToolFormat::HermesJson: return "hermes_json";
    case ToolFormat::Llama3Json: return "llama3_json";
    case ToolFormat::Mistral: return "mistral";
    default: return "none";
  }
}

Expected<OutputFormat> OutputFormat::make(ToolFormat tools, ReasoningFormat reasoning, const Vocab& vocab) {
  OutputFormat f;
  f.tools = tools;
  f.reasoning = std::move(reasoning);
  auto need = [&](const char* s, int32_t& id) -> Status {
    id = vocab.idOf(s);
    if (id < 0) return Status::error(std::string("tool_format ") + toolFormatName(tools) + ": no token '" + s + "'");
    return Status::ok();
  };
  if (tools == ToolFormat::Gemma4) {
    LK_RETURN_IF_ERROR(need("<|tool_call>", f.toolOpen));
    LK_RETURN_IF_ERROR(need("<tool_call|>", f.toolClose));
    LK_RETURN_IF_ERROR(need("<|\"|>", f.stringDelim));
  } else if (tools == ToolFormat::HermesJson) {
    LK_RETURN_IF_ERROR(need("<tool_call>", f.toolOpen));
    LK_RETURN_IF_ERROR(need("</tool_call>", f.toolClose));
  } else if (tools == ToolFormat::Llama3Json) {
    f.toolOpen = vocab.idOf("<|python_tag|>");  // optional: -1 when the vocabulary has none
  } else if (tools == ToolFormat::Mistral) {
    LK_RETURN_IF_ERROR(need("[TOOL_CALLS]", f.toolOpen));
    LK_RETURN_IF_ERROR(need("[ARGS]", f.argsMarker));
  }
  return f;
}

size_t utf8CompletePrefix(std::string_view s) {
  const size_t n = s.size();
  // look back at most 3 bytes for a lead byte whose sequence is not complete
  for (size_t back = 1; back <= 3 && back <= n; ++back) {
    const unsigned char c = static_cast<unsigned char>(s[n - back]);
    if ((c & 0xC0) == 0x80) continue;  // continuation byte: keep looking for the lead
    size_t need = 0;
    if ((c & 0xE0) == 0xC0) need = 2;
    else if ((c & 0xF0) == 0xE0) need = 3;
    else if ((c & 0xF8) == 0xF0) need = 4;
    if (need > back) return n - back;  // the sequence starting here is still incomplete
    return n;
  }
  return n;
}

void jsonEscapeAppend(std::string_view s, std::string& out) {
  static const char* hex = "0123456789abcdef";
  size_t run = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c >= 0x20 && c != '"' && c != '\\') continue;
    out.append(s.data() + run, i - run);
    run = i + 1;
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      default:
        out += "\\u00";
        out += hex[c >> 4];
        out += hex[c & 15];
    }
  }
  out.append(s.data() + run, s.size() - run);
}

namespace {

bool isWs(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }
bool allWs(std::string_view s) {
  for (char c : s)
    if (!isWs(c)) return false;
  return true;
}
std::string_view trim(std::string_view s) {
  while (!s.empty() && isWs(s.front())) s.remove_prefix(1);
  while (!s.empty() && isWs(s.back())) s.remove_suffix(1);
  return s;
}

// A JSON scalar literal (number, true, false, null)?
bool jsonScalar(std::string_view s) {
  if (s == "true" || s == "false" || s == "null") return true;
  size_t i = 0;
  if (i < s.size() && s[i] == '-') ++i;
  if (i >= s.size()) return false;
  if (s[i] == '0') ++i;
  else if (s[i] >= '1' && s[i] <= '9') while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
  else return false;
  if (i < s.size() && s[i] == '.') {
    ++i;
    const size_t d = i;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    if (i == d) return false;
  }
  if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
    ++i;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
    const size_t d = i;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    if (i == d) return false;
  }
  return i == s.size();
}

}  // namespace

// The tool call being parsed. Gemma 4: a header "call:NAME{" then the argument translator (a char-level state machine
// over a stack of objects / lists; the string delimiter arrives as its own id). Hermes: a JSON scanner over the body
// that finds "name" and streams the "arguments" value.
struct OutputParser::Impl {
  ToolFormat fmt;
  int index = 0;
  bool begun = false;     // ToolBegin emitted
  bool argsDone = false;  // the arguments' JSON is complete
  bool bad = false;       // malformed: the rest of the call is ignored (after begin) / becomes content (before)
  std::string raw;        // the call's text (non-special bytes) for the content fallback
  std::string header;     // gemma4: bytes before '{'
  std::string out;        // argument JSON produced by this push (UTF-8-complete part emitted)
  std::string pend;       // argument JSON held back (an incomplete UTF-8 tail)
  std::vector<OutputEvent> held;  // hold mode: this call's events until it is closed

  // ---- gemma4 argument translator
  enum class Fr { Obj, Arr };
  enum class St { KeyOrEnd, BareKey, QuotedKey, DelimKey, Colon, Value, Scalar, JsonStr, DelimStr, After };
  std::vector<Fr> stack;
  St st = St::KeyOrEnd;
  char quote = 0;
  bool esc = false;
  std::string tok;  // a bare key / scalar being read

  // ---- hermes_json scanner
  int depth = 0;
  bool inStr = false, hesc = false;
  bool expectKey = false;   // depth 1: the next string is a key
  std::string key, strBuf;  // the current depth-1 key; a depth-1 string value being read
  enum class Hv { None, Name, Args, Skip } hv = Hv::None;
  bool argsIsString = false, argsStarted = false;
  size_t valDepth = 0;
  std::string name, heldArgs;
  std::string strArgs;  // "arguments" given as a JSON string (stringified JSON): held, decoded at the end
  bool sawArgs = false, bodyDone = false;
};

OutputParser::OutputParser(OutputFormat fmt, const Vocab& vocab, const std::vector<int32_t>& promptIds, bool parseTools)
    : fmt_(std::move(fmt)), vocab_(vocab), parseTools_(parseTools && fmt_.tools != ToolFormat::None),
      split_(fmt_.reasoning, promptIds) {
  reasonLead_ = split_.inReasoning();
}

OutputParser::~OutputParser() = default;

bool OutputParser::inToolCall() const { return call_ != nullptr || l3_ == L3::Hold; }

void OutputParser::emitContent(std::string s, std::vector<OutputEvent>& out) {
  if (s.empty()) return;
  if (calls_ > 0) {  // whitespace between / after tool calls is not content
    if (allWs(s)) {
      wsHeld_ += s;
      return;
    }
    s.insert(0, wsHeld_);
    wsHeld_.clear();
  }
  if (!out.empty() && out.back().kind == OutputEvent::Kind::Content) out.back().text += s;
  else out.push_back({OutputEvent::Kind::Content, -1, std::move(s)});
}

void OutputParser::text(std::string_view bytes, bool reasoning, std::vector<OutputEvent>& out) {
  std::string& pend = reasoning ? reasonPend_ : textPend_;
  pend.append(bytes);
  const size_t n = utf8CompletePrefix(pend);
  if (n == 0) return;
  std::string s = utf8Lossy(std::string_view(pend).substr(0, n));
  pend.erase(0, n);
  if (reasoning) {
    s = split_.reasoningText(s);
    if (reasonLead_) {
      size_t k = 0;
      while (k < s.size() && isWs(s[k])) ++k;
      s.erase(0, k);
      if (s.empty()) return;
      reasonLead_ = false;
    }
    if (s.empty()) return;
    s.insert(0, reasonWs_);
    size_t keep = s.size();
    while (keep > 0 && isWs(s[keep - 1])) --keep;
    reasonWs_ = s.substr(keep);
    s.resize(keep);
    if (s.empty()) return;
    if (!out.empty() && out.back().kind == OutputEvent::Kind::Reasoning) out.back().text += s;
    else out.push_back({OutputEvent::Kind::Reasoning, -1, std::move(s)});
  } else {
    if (contentLead_) {
      size_t k = 0;
      while (k < s.size() && isWs(s[k])) ++k;
      s.erase(0, k);
      if (s.empty()) return;
      contentLead_ = false;
    }
    emitContent(std::move(s), out);
  }
}

void OutputParser::flushText(std::vector<OutputEvent>& out, bool final) {
  if (!reasonPend_.empty()) {
    std::string s = split_.reasoningText(utf8Lossy(reasonPend_));
    reasonPend_.clear();
    if (!s.empty()) out.push_back({OutputEvent::Kind::Reasoning, -1, std::move(s)});
  }
  reasonWs_.clear();  // the block ends (or pauses for a call): its trailing whitespace is dropped
  if (final) {
    std::string s = split_.finish();
    if (!s.empty()) out.push_back({OutputEvent::Kind::Reasoning, -1, std::move(s)});
  }
  if (!textPend_.empty()) {
    std::string s = utf8Lossy(textPend_);
    textPend_.clear();
    emitContent(std::move(s), out);
  }
}

namespace {

using Impl = OutputParser::Impl;

void argsOut(Impl& c, std::string_view s) { c.out.append(s); }

// gemma4: a value / key position closes (after a value in the current frame)
void g4AfterValue(Impl& c) { c.st = Impl::St::After; }

void g4EndScalar(Impl& c) {
  const std::string_view t = trim(c.tok);
  if (jsonScalar(t)) {
    argsOut(c, t);
  } else {
    argsOut(c, "\"");
    jsonEscapeAppend(t, c.out);
    argsOut(c, "\"");
  }
  c.tok.clear();
  g4AfterValue(c);
}

void g4Close(Impl& c) {  // '}' or ']' closing the top frame
  argsOut(c, c.stack.back() == Impl::Fr::Obj ? "}" : "]");
  c.stack.pop_back();
  if (c.stack.empty()) c.argsDone = true;
  c.st = Impl::St::After;
}

void g4Char(Impl& c, char ch) {
  using St = Impl::St;
  using Fr = Impl::Fr;
  if (c.argsDone) return;  // bytes after the closing brace (before <tool_call|>): ignored
  switch (c.st) {
    case St::KeyOrEnd:
      if (isWs(ch)) return;
      if (ch == '}') return g4Close(c);
      if (ch == '"' || ch == '\'') {
        c.quote = ch;
        c.st = St::QuotedKey;
        argsOut(c, "\"");
        return;
      }
      c.st = St::BareKey;
      c.tok.assign(1, ch);
      return;
    case St::BareKey:
      if (ch == ':') {
        argsOut(c, "\"");
        jsonEscapeAppend(trim(c.tok), c.out);
        argsOut(c, "\":");
        c.tok.clear();
        c.st = St::Value;
        return;
      }
      c.tok.push_back(ch);
      return;
    case St::QuotedKey:
      if (c.esc) {
        c.esc = false;
        if (ch == '\'') argsOut(c, "'");
        else {
          argsOut(c, "\\");
          argsOut(c, std::string_view(&ch, 1));
        }
        return;
      }
      if (ch == '\\' && c.quote == '"') {
        c.esc = true;
        return;
      }
      if (ch == c.quote) {
        argsOut(c, "\"");
        c.st = St::Colon;
        return;
      }
      jsonEscapeAppend(std::string_view(&ch, 1), c.out);
      return;
    case St::DelimKey:
      jsonEscapeAppend(std::string_view(&ch, 1), c.out);
      return;
    case St::Colon:
      if (ch == ':') {
        argsOut(c, ":");
        c.st = St::Value;
      }
      return;  // anything else between key and ':' is ignored
    case St::Value:
      if (isWs(ch)) return;
      if (ch == '{') {
        argsOut(c, "{");
        c.stack.push_back(Fr::Obj);
        c.st = St::KeyOrEnd;
        return;
      }
      if (ch == '[') {
        argsOut(c, "[");
        c.stack.push_back(Fr::Arr);
        c.st = St::Value;
        return;
      }
      if (ch == ']' && !c.stack.empty() && c.stack.back() == Fr::Arr) return g4Close(c);  // empty list
      if (ch == '"') {
        argsOut(c, "\"");
        c.st = St::JsonStr;
        return;
      }
      c.st = St::Scalar;
      c.tok.assign(1, ch);
      return;
    case St::Scalar:
      if (ch == ',' || ch == '}' || ch == ']') {
        g4EndScalar(c);
        return g4Char(c, ch);
      }
      c.tok.push_back(ch);
      return;
    case St::JsonStr:  // a "..." string value (accepted like llama.cpp's generic value rule): copied, escapes kept
      if (c.esc) {
        c.esc = false;
        argsOut(c, std::string_view(&ch, 1));
        return;
      }
      if (ch == '\\') c.esc = true;
      if (ch == '"') {
        argsOut(c, "\"");
        g4AfterValue(c);
        return;
      }
      if (static_cast<unsigned char>(ch) < 0x20) return jsonEscapeAppend(std::string_view(&ch, 1), c.out);
      argsOut(c, std::string_view(&ch, 1));
      return;
    case St::DelimStr:
      jsonEscapeAppend(std::string_view(&ch, 1), c.out);
      return;
    case St::After:
      if (isWs(ch)) return;
      if (ch == ',') {
        argsOut(c, ",");
        c.st = c.stack.back() == Fr::Obj ? St::KeyOrEnd : St::Value;
        return;
      }
      if ((ch == '}' && c.stack.back() == Fr::Obj) || (ch == ']' && c.stack.back() == Fr::Arr)) return g4Close(c);
      return;  // stray character: ignored
  }
}

void g4Delim(Impl& c) {  // the <|"|> id
  using St = Impl::St;
  if (c.argsDone) return;
  switch (c.st) {
    case St::KeyOrEnd:
      argsOut(c, "\"");
      c.st = St::DelimKey;
      return;
    case St::DelimKey:
      argsOut(c, "\"");
      c.st = St::Colon;
      return;
    case St::Value:
      argsOut(c, "\"");
      c.st = St::DelimStr;
      return;
    case St::DelimStr:
      argsOut(c, "\"");
      g4AfterValue(c);
      return;
    default:
      return;  // a delimiter in an odd place: ignored
  }
}

// Closes whatever is open so the arguments are valid JSON (a call closed by <tool_call|> before its braces were).
void g4Repair(Impl& c) {
  using St = Impl::St;
  switch (c.st) {
    case St::BareKey: argsOut(c, "\""); jsonEscapeAppend(trim(c.tok), c.out); argsOut(c, "\":null"); break;
    case St::QuotedKey: case St::DelimKey: argsOut(c, "\":null"); break;
    case St::Colon: argsOut(c, ":null"); break;
    case St::Value:
      if (!c.stack.empty() && c.stack.back() == Impl::Fr::Obj) argsOut(c, "null");
      break;
    case St::Scalar: g4EndScalar(c); break;
    case St::JsonStr: case St::DelimStr: argsOut(c, "\""); break;
    default: break;
  }
  while (!c.stack.empty()) {
    argsOut(c, c.stack.back() == Impl::Fr::Obj ? "}" : "]");
    c.stack.pop_back();
  }
  c.argsDone = true;
}

// hermes_json: one body byte (sets c.bad when the body is not an object).
// mistral: one byte of the argument object after [ARGS] (copied until the top-level object closes).
void mistralChar(Impl& c, char ch) {
  if (c.argsDone || c.bad) return;
  if (!c.argsStarted) {
    if (isWs(ch)) return;
    if (ch != '{') {
      c.bad = true;
      return;
    }
    c.argsStarted = true;
    c.sawArgs = true;
  }
  c.out.push_back(ch);
  if (c.inStr) {
    if (c.hesc) c.hesc = false;
    else if (ch == '\\') c.hesc = true;
    else if (ch == '"') c.inStr = false;
    return;
  }
  if (ch == '"') c.inStr = true;
  else if (ch == '{' || ch == '[') ++c.depth;
  else if ((ch == '}' || ch == ']') && --c.depth == 0) c.argsDone = true;
}

void hermesChar(Impl& c, char ch) {
  using Hv = Impl::Hv;
  if (c.bodyDone) return;
  // streaming the arguments' raw JSON text
  const bool inArgs = c.hv == Hv::Args;
  if (c.inStr) {
    if (inArgs) c.out.push_back(ch);
    if (c.hesc) {
      c.hesc = false;
      if (!inArgs && c.depth == 1) c.strBuf.push_back(ch);
      return;
    }
    if (ch == '\\') {
      c.hesc = true;
      if (!inArgs && c.depth == 1) c.strBuf.push_back(ch);
      return;
    }
    if (ch == '"') {
      c.inStr = false;
      if (c.depth == 1 && !inArgs) {
        if (c.expectKey) {
          auto v = json::parse("\"" + c.strBuf + "\"");
          c.key = v.isOk() ? v->asString() : c.strBuf;
          c.expectKey = false;
        } else if (c.hv == Hv::Name) {
          auto v = json::parse("\"" + c.strBuf + "\"");
          c.name = v.isOk() ? v->asString() : c.strBuf;
          c.hv = Hv::None;
        }
        c.strBuf.clear();
      } else if (inArgs && c.argsIsString && c.depth == 1) {  // "arguments": "<json text>" ends
        c.hv = Hv::None;
        c.sawArgs = true;
      }
      return;
    }
    if (!inArgs && c.depth == 1) c.strBuf.push_back(ch);
    return;
  }
  if (inArgs) {
    if (!c.argsStarted) {
      if (isWs(ch)) return;
      c.argsStarted = true;
      c.argsIsString = ch == '"';
    }
    if (ch == '"') {
      c.inStr = true;
      c.out.push_back(ch);
      return;
    }
    if (ch == '{' || ch == '[') {
      ++c.depth;
      c.out.push_back(ch);
      return;
    }
    if (ch == '}' || ch == ']') {
      if (c.depth == 1) {  // the arguments value was a scalar, now ended by the body's '}'
        c.hv = Hv::None;
        c.sawArgs = true;
      } else {
        --c.depth;
        c.out.push_back(ch);
        if (c.depth == 1) {
          c.hv = Hv::None;
          c.sawArgs = true;
        }
        return;
      }
    } else if (ch == ',' && c.depth == 1) {
      c.hv = Hv::None;
      c.sawArgs = true;
    } else {
      c.out.push_back(ch);
      return;
    }
  }
  if (isWs(ch)) return;
  if (c.depth == 0) {
    if (ch == '{') {
      c.depth = 1;
      c.expectKey = true;
    } else {
      c.bad = true;
    }
    return;
  }
  if (c.depth == 1) {
    if (ch == '"') {
      c.inStr = true;
      if (!c.expectKey && c.hv == Hv::None) c.hv = Hv::Skip;
      if (c.hv == Hv::Skip) c.strBuf.clear();
      return;
    }
    if (ch == ':') {
      if (c.key == "name") c.hv = Hv::Name;
      else if (c.key == "arguments" || c.key == "parameters") {
        c.hv = Hv::Args;
        c.argsStarted = false;
      } else c.hv = Hv::Skip;
      return;
    }
    if (ch == ',') {
      c.expectKey = true;
      c.hv = Hv::None;
      return;
    }
    if (ch == '}') {
      c.depth = 0;
      c.bodyDone = true;
      return;
    }
    if (ch == '{' || ch == '[') ++c.depth;  // a skipped value's nesting
    return;
  }
  // depth > 1 inside a skipped value
  if (ch == '"') c.inStr = true;
  else if (ch == '{' || ch == '[') ++c.depth;
  else if (ch == '}' || ch == ']') --c.depth;
}

}  // namespace

void OutputParser::push(int32_t id, std::vector<OutputEvent>& out) {
  if (call_ && fmt_.tools == ToolFormat::Mistral && id == fmt_.toolOpen) endCall(call_->begun && call_->argsDone, out);
  if (call_) {
    Impl& c = *call_;
    if (id == fmt_.toolClose) return endCall(true, out);
    std::vector<OutputEvent>& dst0 = holdCalls_ ? c.held : out;
    if (fmt_.tools == ToolFormat::Mistral) {
      if (id == fmt_.argsMarker) {
        if (c.begun || c.bad) return;
        const std::string_view h = trim(c.header);
        if (h.empty() || h.find_first_of(" \t\r\n{}[]\"") != std::string_view::npos) {
          c.bad = true;
          return;
        }
        c.begun = true;
        ++calls_;
        dst0.push_back({OutputEvent::Kind::ToolBegin, c.index, std::string(h)});
        return;
      }
      if (vocab_.special(id)) return;
      const std::string_view b = vocab_.bytes(id);
      c.raw.append(b);
      if (!c.begun) {
        if (!c.bad) c.header.append(b);
        return;
      }
      for (char ch : b) mistralChar(c, ch);
      if (c.out.empty()) return;
      c.pend += c.out;
      c.out.clear();
      const size_t n = utf8CompletePrefix(c.pend);
      if (n > 0) {
        dst0.push_back({OutputEvent::Kind::ToolArgs, c.index, utf8Lossy(std::string_view(c.pend).substr(0, n))});
        c.pend.erase(0, n);
      }
      return;
    }
    std::vector<OutputEvent>& dst = holdCalls_ ? c.held : out;  // hold mode: released when the call closes
    if (fmt_.tools == ToolFormat::Gemma4 && id == fmt_.stringDelim) {
      if (!c.begun) {
        c.raw += "\"";
        c.header += '\x01';  // a delimiter in the header: malformed
        return;
      }
      g4Delim(c);
    } else {
      if (vocab_.special(id)) return;  // other special ids inside a call carry no text
      const std::string_view b = vocab_.bytes(id);
      c.raw.append(b);
      if (fmt_.tools == ToolFormat::Gemma4) {
        size_t i = 0;
        if (!c.begun && !c.bad) {
          for (; i < b.size(); ++i) {
            if (b[i] == '{') break;
            c.header.push_back(b[i]);
          }
          if (i == b.size()) return;
          // header complete: "call:NAME" (or ":NAME": some checkpoints drop "call", vLLM's gemma4 parser accepts it)
          std::string_view h = trim(c.header);
          const size_t skip = h.substr(0, 5) == "call:" ? 5 : h.substr(0, 1) == ":" ? 1 : std::string_view::npos;
          if (skip == std::string_view::npos || trim(h.substr(skip)).empty() ||
              c.header.find('\x01') != std::string::npos) {
            c.bad = true;
            return;
          }
          c.begun = true;
          ++calls_;
          dst.push_back({OutputEvent::Kind::ToolBegin, c.index, std::string(trim(h.substr(skip)))});
          c.out = "{";
          c.stack.push_back(Impl::Fr::Obj);
          c.st = Impl::St::KeyOrEnd;
          ++i;
        }
        if (c.bad) return;
        for (; i < b.size(); ++i) g4Char(c, b[i]);
      } else {
        for (char ch : b) hermesChar(c, ch);
        if (c.bad) return;
        if (c.argsIsString) {  // stringified arguments: decoded once complete
          c.strArgs += c.out;
          c.out.clear();
        }
        if (!c.begun && !c.name.empty()) {
          c.begun = true;
          ++calls_;
          dst.push_back({OutputEvent::Kind::ToolBegin, c.index, c.name});
        }
        if (!c.begun) {  // arguments before the name: held
          c.heldArgs += c.out;
          c.out.clear();
          return;
        }
        if (!c.heldArgs.empty()) {
          c.out.insert(0, c.heldArgs);
          c.heldArgs.clear();
        }
      }
    }
    if (!c.begun || c.out.empty()) return;
    c.pend += c.out;
    c.out.clear();
    const size_t n = utf8CompletePrefix(c.pend);
    if (n > 0) {
      dst.push_back({OutputEvent::Kind::ToolArgs, c.index, utf8Lossy(std::string_view(c.pend).substr(0, n))});
      c.pend.erase(0, n);
    }
    return;
  }
  if (parseTools_ && id == fmt_.toolOpen && fmt_.tools != ToolFormat::Llama3Json) {
    flushText(out, false);
    if (split_.inReasoning()) split_.route(fmt_.reasoning.close);  // a call ends an unclosed reasoning block
    contentLead_ = false;
    wsHeld_.clear();
    call_ = std::make_unique<Impl>();
    call_->fmt = fmt_.tools;
    call_->index = calls_;
    return;
  }
  const auto ch = split_.route(id);
  if (ch == ReasoningSplitter::Channel::Marker) {
    flushText(out, false);
    reasonLead_ = split_.inReasoning();
    contentLead_ = !split_.inReasoning();
    return;
  }
  if (ch == ReasoningSplitter::Channel::Reasoning) ++reasoningTokens_;
  if (parseTools_ && fmt_.tools == ToolFormat::Llama3Json && ch != ReasoningSplitter::Channel::Reasoning)
    return l3Push(id, out);
  if (vocab_.special(id)) return;
  text(vocab_.bytes(id), ch == ReasoningSplitter::Channel::Reasoning, out);
}

void OutputParser::l3Push(int32_t id, std::vector<OutputEvent>& out) {
  if (id >= 0 && id == fmt_.toolOpen) {  // <|python_tag|>: what follows is a call (text before it stays content)
    if (l3_ == L3::Start) l3Buf_.clear();  // leading whitespace before the tag
    if (l3_ != L3::Hold) flushText(out, false);
    l3_ = L3::Hold;
    return;
  }
  if (vocab_.special(id)) return;
  const std::string_view b = vocab_.bytes(id);
  if (l3_ == L3::Plain) return text(b, false, out);
  l3Buf_.append(b);
  if (l3_ == L3::Hold) return;
  size_t k = 0;  // Start: the first non-whitespace byte decides
  while (k < l3Buf_.size() && isWs(l3Buf_[k])) ++k;
  if (k == l3Buf_.size()) return;
  if (l3Buf_[k] == '{') {
    l3_ = L3::Hold;
    return;
  }
  l3_ = L3::Plain;
  std::string s = std::move(l3Buf_);
  l3Buf_.clear();
  text(s, false, out);
}

namespace {

// The end (one past the closing brace) of the JSON object starting at s[i] == '{', or npos if it is not closed.
size_t jsonObjectEnd(std::string_view s, size_t i) {
  int depth = 0;
  bool str = false, esc = false;
  for (; i < s.size(); ++i) {
    const char ch = s[i];
    if (str) {
      if (esc) esc = false;
      else if (ch == '\\') esc = true;
      else if (ch == '"') str = false;
      continue;
    }
    if (ch == '"') str = true;
    else if (ch == '{' || ch == '[') ++depth;
    else if ((ch == '}' || ch == ']') && --depth == 0) return i + 1;
  }
  return std::string_view::npos;
}

// A Llama 3 call object -> name + compact argument JSON. Accepts {"name", "parameters" | "arguments"} (extra keys such
// as "type" ignored) and the {"type": "function", "function": {...}} wrapper; arguments may be stringified JSON.
bool l3Call(const json::Value& v, std::string& name, std::string& args) {
  if (!v.isObject()) return false;
  const json::Value* o = &v;
  if (v["name"].isNull() && v["function"].isObject()) o = &v["function"];
  const json::Value& n = (*o)["name"];
  if (!n.isString() || n.asString().empty()) return false;
  const json::Value* a = &(*o)["parameters"];
  if (a->isNull()) a = &(*o)["arguments"];
  json::Value decoded;
  if (a->isString()) {
    auto d = json::parse(a->asString());
    if (!d.isOk()) return false;
    decoded = std::move(*d);
    a = &decoded;
  }
  if (a->isNull()) args = "{}";
  else if (a->isObject()) args = json::dump(*a, -1);
  else return false;
  name = n.asString();
  return true;
}

}  // namespace

void OutputParser::l3Finish(std::vector<OutputEvent>& out) {
  std::string buf = utf8Lossy(l3Buf_);
  l3Buf_.clear();
  const std::string_view s = buf;
  std::vector<std::pair<std::string, std::string>> found;
  size_t i = 0;
  bool cut = false, bad = false;
  auto skipSep = [&] {
    while (i < s.size() && (isWs(s[i]) || s[i] == ';')) ++i;
  };
  skipSep();
  while (i < s.size() && s[i] == '{') {
    const size_t end = jsonObjectEnd(s, i);
    if (end == std::string_view::npos) {
      cut = true;
      break;
    }
    auto v = json::parse(s.substr(i, end - i));
    std::string name, args;
    if (!v.isOk() || !l3Call(*v, name, args)) {
      bad = true;
      break;
    }
    found.emplace_back(std::move(name), std::move(args));
    i = end;
    skipSep();
  }
  if (bad || (found.empty() && !cut)) {  // not (only) calls: the whole reply is content
    ++malformed_;
    emitContent(std::move(buf), out);
    return;
  }
  for (auto& [name, args] : found) {
    const int index = calls_++;
    out.push_back({OutputEvent::Kind::ToolBegin, index, std::move(name)});
    out.push_back({OutputEvent::Kind::ToolArgs, index, std::move(args)});
    out.push_back({OutputEvent::Kind::ToolEnd, index, {}});
  }
  if (cut) {  // an object cut off by the end of generation
    ++truncated_;
    if (!holdCalls_) emitContent(std::string(s.substr(i)), out);  // stream mode keeps the text; hold mode drops it
    return;
  }
  if (i < s.size()) emitContent(std::string(s.substr(i)), out);  // text after the calls (llama.cpp keeps it)
}

void OutputParser::endCall(bool closed, std::vector<OutputEvent>& out) {
  std::unique_ptr<Impl> cp = std::move(call_);
  Impl& c = *cp;
  if (!c.begun) {  // never a valid header / body: the call's text is content
    if (c.fmt == ToolFormat::HermesJson && !c.bad && c.bodyDone && c.name.empty()) c.bad = true;
    ++malformed_;
    emitContent(utf8Lossy(c.raw), out);
    return;
  }
  if (closed) {
    if (c.fmt == ToolFormat::Gemma4) {
      if (!c.argsDone) g4Repair(c), ++malformed_;
    } else if (c.argsIsString) {
      auto v = json::parse(c.strArgs);
      c.out += v.isOk() && v->isString() ? v->asString() : c.strArgs;
    } else if (!c.sawArgs) {
      if (c.heldArgs.empty() && c.pend.empty()) c.out += "{}";  // no "arguments": an empty object
    }
  } else {
    ++truncated_;
    if (holdCalls_) {  // never emitted: the call is dropped whole and does not count
      --calls_;
      return;
    }
  }
  c.pend += c.heldArgs + c.out;
  for (auto& e : c.held) out.push_back(std::move(e));
  if (!c.pend.empty()) out.push_back({OutputEvent::Kind::ToolArgs, c.index, utf8Lossy(c.pend)});
  out.push_back({OutputEvent::Kind::ToolEnd, c.index, {}});
}

void OutputParser::finish(std::vector<OutputEvent>& out) {
  // gemma4: a call whose arguments closed but whose <tool_call|> never came (the turn ended on <turn|> / <eos>, which
  // some checkpoints emit instead: vLLM's gemma4 parser takes them as the terminator) is complete
  if (call_)
    endCall((call_->fmt == ToolFormat::Gemma4 || call_->fmt == ToolFormat::Mistral) && call_->begun && call_->argsDone,
            out);
  if (l3_ == L3::Start && !l3Buf_.empty()) textPend_.insert(0, l3Buf_), l3Buf_.clear();  // whitespace only
  if (l3_ == L3::Hold) l3Finish(out);
  flushText(out, true);
  wsHeld_.clear();
}

}  // namespace lk::text
