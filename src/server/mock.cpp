// lokinfer-server mock model (include/lokinfer/server/mock.h).
#include "lokinfer/server/mock.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <thread>

namespace lk::server {

using json::Value;
using text::Finish;

namespace {

const char* kSpecials[] = {
    // Gemma 4
    "<pad>", "<eos>", "<bos>", "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>",
    "<|\"|>", "<|tool_response>", "<tool_response|>", "<|tool>", "<tool|>", "<|think|>",
    // Qwen / Hermes
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
    "<tool_response>", "</tool_response>"};

// 256 byte ids, then the special tokens.
class MockVocab final : public text::Vocab {
 public:
  MockVocab() {
    for (int b = 0; b < 256; ++b) pieces_.push_back(std::string(1, static_cast<char>(b)));
    for (const char* s : kSpecials) {
      ids_[s] = static_cast<int32_t>(pieces_.size());
      pieces_.push_back(s);
    }
  }
  std::string_view bytes(int32_t id) const override {
    return id >= 0 && static_cast<size_t>(id) < pieces_.size() ? std::string_view(pieces_[id]) : std::string_view();
  }
  bool special(int32_t id) const override { return id >= 256 && static_cast<size_t>(id) < pieces_.size(); }
  int32_t idOf(std::string_view p) const override {
    if (p.size() == 1) return static_cast<unsigned char>(p[0]);
    auto it = ids_.find(std::string(p));
    return it == ids_.end() ? -1 : it->second;
  }
  // Special tokens matched literally (longest first), every other byte its own id.
  void encode(std::string_view text, std::vector<int32_t>& out) const {
    for (size_t i = 0; i < text.size();) {
      int32_t hit = -1;
      size_t len = 0;
      if (text[i] == '<') {
        for (const auto& [s, id] : ids_)
          if (s.size() > len && text.compare(i, s.size(), s) == 0) hit = id, len = s.size();
      }
      if (hit >= 0) {
        out.push_back(hit);
        i += len;
      } else {
        out.push_back(static_cast<unsigned char>(text[i++]));
      }
    }
  }

 private:
  std::vector<std::string> pieces_;
  std::map<std::string, int32_t> ids_;
};

struct Reply {
  std::string reasoning, content, raw;
  bool hasRaw = false;
  Value toolCalls;  // array of {name, arguments}
  bool eos = true;
  bool echo = false;
};

struct Rule {
  std::string role, contains;
  Reply reply;
  double tokenDelayMs = -1;
  int errorAfter = -1, stallAfter = -1;
  double stallMs = 0;
};

Reply parseReply(const Value& r) {
  Reply y;
  y.reasoning = r["reasoning"].asString();
  y.content = r["content"].asString();
  if (r["raw"].isString()) y.hasRaw = true, y.raw = r["raw"].string;
  y.toolCalls = r["tool_calls"];
  y.eos = r["end"].asString() != "none";
  return y;
}

// JSON value -> Gemma 4's argument notation (bare keys, <|"|> strings).
void gemmaValue(const Value& v, std::string& out) {
  switch (v.kind) {
    case Value::Kind::Object: {
      out += '{';
      bool first = true;
      for (const std::string* k : v.keys()) {
        if (!first) out += ',';
        first = false;
        out += *k;
        out += ':';
        gemmaValue(v.object.at(*k), out);
      }
      out += '}';
      break;
    }
    case Value::Kind::Array:
      out += '[';
      for (size_t i = 0; i < v.array.size(); ++i) {
        if (i) out += ',';
        gemmaValue(v.array[i], out);
      }
      out += ']';
      break;
    case Value::Kind::String: out += "<|\"|>" + v.string + "<|\"|>"; break;
    default: out += json::dump(v, -1);
  }
}

uint64_t fnv1a(const std::vector<int32_t>& ids) {
  uint64_t h = 1469598103934665603ull;
  for (int32_t id : ids) {
    h ^= static_cast<uint32_t>(id);
    h *= 1099511628211ull;
  }
  return h;
}

class MockModel;

class MockSlot final : public Slot {
 public:
  explicit MockSlot(const MockModel& m) : m_(m) {}
  size_t reusablePrefix(const std::vector<int32_t>& ids) const override;
  size_t cachedTokens() const override { return cached_.size(); }
  void begin(const SlotRequest& req) override;
  bool prefilling() const override { return phase_ == Phase::Prefill; }
  bool done() const override { return phase_ == Phase::Done; }
  void step(int maxPrefill) override;
  SlotResult result() override { return r_; }
  void reset() override { cached_.clear(); }
  size_t copyPrefixFrom(const Slot& src, size_t n) override;

 private:
  bool decodeOne();  // one token (false: finished)

  const MockModel& m_;
  std::vector<int32_t> cached_;
  // the generation in progress
  enum class Phase { Prefill, Decode, Done } phase_ = Phase::Done;
  const SlotRequest* req_ = nullptr;
  SlotResult r_;
  size_t pos_ = 0, k_ = 0;
  const Rule* rule_ = nullptr;
  bool eos_ = true;
  std::vector<int32_t> ids_, filler_;
  double delay_ = 0;
  std::chrono::steady_clock::time_point next_;
};

class MockModel final : public Model {
 public:
  ModelInfo info_;
  MockVocab vocab_;
  bool gemma = true;
  double tokenDelayMs = 9.7, prefillUsPerToken = 1000;
  int prefillChunk = 1024;
  std::vector<text::KvRing> rings;
  std::vector<Rule> rules;
  Reply fallback;

  const ModelInfo& info() const override { return info_; }
  const text::Vocab& vocab() const override { return vocab_; }
  std::unique_ptr<Slot> newSlot() override { return std::make_unique<MockSlot>(*this); }

  Expected<std::vector<int32_t>> renderIds(const Value& messages, const Value& tools,
                                           const Value& kwargs) const override {
    const bool thinking = kwargs["enable_thinking"].kind == Value::Kind::Bool && kwargs["enable_thinking"].boolean;
    std::string s = gemma ? renderGemma(messages, tools, thinking) : renderHermes(messages, tools, thinking);
    std::vector<int32_t> ids;
    vocab_.encode(s, ids);
    return ids;
  }

  static size_t lastUser(const Value& msgs) {
    size_t lu = 0;
    for (size_t i = 0; i < msgs.array.size(); ++i)
      if (msgs.array[i]["role"].asString() == "user") lu = i;
    return lu;
  }

  std::string renderGemma(const Value& msgs, const Value& tools, bool thinking) const {
    std::string s = "<bos>";
    size_t first = 0;
    std::string sys;
    if (!msgs.array.empty() && msgs.array[0]["role"].asString() == "system") sys = msgs.array[0]["content"].asString(), first = 1;
    if (!sys.empty() || thinking || tools.isArray()) {
      s += "<|turn>system\n";
      if (thinking) s += "<|think|>\n";
      s += sys;
      if (tools.isArray())
        for (const Value& t : tools.array) {
          const Value& fn = t["function"];
          s += "<|tool>declaration:" + fn["name"].asString() + "{description:<|\"|>" + fn["description"].asString() +
               "<|\"|>,parameters:";
          gemmaValue(fn["parameters"].isNull() ? Value{} : fn["parameters"], s);
          s += "}<tool|>";
        }
      s += "<turn|>\n";
    }
    const size_t lu = lastUser(msgs);
    bool inModel = false;
    std::string last;
    for (size_t i = first; i < msgs.array.size(); ++i) {
      const Value& m = msgs.array[i];
      const std::string role = m["role"].asString();
      last = role;
      if (role == "user" || role == "system") {
        if (inModel) s += "<turn|>\n";
        inModel = false;
        s += "<|turn>" + role + "\n" + m["content"].asString() + "<turn|>\n";
      } else if (role == "assistant") {
        if (!inModel) s += "<|turn>model\n";
        inModel = true;
        const std::string r = m["reasoning_content"].asString();
        if (i > lu && !r.empty()) s += "<|channel>thought\n" + r + "<channel|>";  // thoughts before the last user
        s += m["content"].asString();                                            // turn are stripped (Gemma 4)
        for (const Value& c : m["tool_calls"].array) {
          s += "<|tool_call>call:" + c["function"]["name"].asString();
          const Value& a = c["function"]["arguments"];
          if (a.isObject()) gemmaValue(a, s);
          else s += "{}";
          s += "<tool_call|>";
        }
      } else if (role == "tool") {
        if (!inModel) s += "<|turn>model\n";
        inModel = true;
        s += "<|tool_response>response:" + m["name"].asString() + "{value:<|\"|>" + m["content"].asString() +
             "<|\"|>}<tool_response|>";
      }
    }
    if (last == "user" || last == "system") {
      s += "<|turn>model\n";
      if (!thinking) s += "<|channel>thought\n<channel|>";
    } else if (last == "assistant") {
      s += "<turn|>\n<|turn>model\n";
      if (!thinking) s += "<|channel>thought\n<channel|>";
    }
    return s;
  }

  std::string renderHermes(const Value& msgs, const Value& tools, bool thinking) const {
    std::string s;
    size_t first = 0;
    std::string sys;
    if (!msgs.array.empty() && msgs.array[0]["role"].asString() == "system") sys = msgs.array[0]["content"].asString(), first = 1;
    if (!sys.empty() || tools.isArray()) {
      s += "<|im_start|>system\n" + sys;
      if (tools.isArray()) {
        s += "\n\n# Tools\n<tools>";
        for (const Value& t : tools.array) s += "\n" + json::dump(t["function"], -1);
        s += "\n</tools>";
      }
      s += "<|im_end|>\n";
    }
    const size_t lu = lastUser(msgs);
    for (size_t i = first; i < msgs.array.size(); ++i) {
      const Value& m = msgs.array[i];
      const std::string role = m["role"].asString();
      if (role == "assistant") {
        s += "<|im_start|>assistant\n";
        const std::string r = m["reasoning_content"].asString();
        if (i > lu && !r.empty()) s += "<think>\n" + r + "\n</think>\n\n";
        s += m["content"].asString();
        for (const Value& c : m["tool_calls"].array)
          s += "<tool_call>\n{\"name\": " + json::dump(c["function"]["name"], -1) +
               ", \"arguments\": " + json::dump(c["function"]["arguments"], -1) + "}\n</tool_call>";
        s += "<|im_end|>\n";
      } else if (role == "tool") {
        s += "<|im_start|>user\n<tool_response>\n" + m["content"].asString() + "\n</tool_response><|im_end|>\n";
      } else {
        s += "<|im_start|>" + role + "\n" + m["content"].asString() + "<|im_end|>\n";
      }
    }
    s += "<|im_start|>assistant\n";
    s += thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
    return s;
  }

  const Rule* match(const Value* messages) const {
    if (!messages || !messages->isArray() || messages->array.empty()) return nullptr;
    const Value& last = messages->array.back();
    const std::string role = last["role"].asString();
    const std::string& content = last["content"].asString();
    for (const Rule& r : rules) {
      if (!r.role.empty() && r.role != role) continue;
      if (!r.contains.empty() && content.find(r.contains) == std::string::npos) continue;
      return &r;
    }
    return nullptr;
  }

  // The reply as the model would write it (native format), tokenized; `stop` is appended when the reply ends with EOS.
  std::vector<int32_t> replyIds(const Reply& y, const std::vector<int32_t>& prompt, bool& eos) const {
    std::string s;
    eos = y.eos;
    if (y.echo) {
      char buf[96];
      std::snprintf(buf, sizeof buf, "echo %016llx n=%zu", static_cast<unsigned long long>(fnv1a(prompt)),
                    prompt.size());
      s = buf;
    } else if (y.hasRaw) {
      s = y.raw;
    } else if (gemma) {
      if (!y.reasoning.empty()) s += "<|channel>thought\n" + y.reasoning + "<channel|>";
      s += y.content;
      for (const Value& c : y.toolCalls.array) {
        s += "<|tool_call>call:" + c["name"].asString();
        if (c["arguments"].isObject()) gemmaValue(c["arguments"], s);
        else s += "{}";
        s += "<tool_call|>";
      }
    } else {
      // thinking on when the prompt ends inside an open <think>
      const int32_t open = vocab_.idOf("<think>"), close = vocab_.idOf("</think>");
      bool inThink = false;
      for (auto it = prompt.rbegin(); it != prompt.rend(); ++it) {
        if (*it == close) break;
        if (*it == open) {
          inThink = true;
          break;
        }
      }
      if (inThink) s += y.reasoning + "\n</think>\n\n";
      s += y.content;
      for (const Value& c : y.toolCalls.array)
        s += "<tool_call>\n{\"name\": " + json::dump(c["name"], -1) + ", \"arguments\": " +
             json::dump(c["arguments"].isNull() ? Value{} : c["arguments"], -1) + "}\n</tool_call>";
    }
    std::vector<int32_t> ids;
    vocab_.encode(s, ids);
    if (eos) {
      const bool calls = y.toolCalls.isArray() && !y.toolCalls.array.empty();
      ids.push_back(gemma ? vocab_.idOf(calls ? "<|tool_response>" : "<turn|>") : vocab_.idOf("<|im_end|>"));
    }
    return ids;
  }
};

size_t MockSlot::reusablePrefix(const std::vector<int32_t>& ids) const {
  size_t lcp = 0;
  const size_t n = std::min(ids.size(), cached_.size());
  while (lcp < n && ids[lcp] == cached_[lcp]) ++lcp;
  size_t r = text::ringReusablePrefix(lcp, cached_.size(), m_.rings);
  if (r >= ids.size() && !ids.empty()) r = ids.size() - 1;  // at least one token is evaluated
  return r;
}

size_t MockSlot::copyPrefixFrom(const Slot& src, size_t n) {
  const auto* o = dynamic_cast<const MockSlot*>(&src);
  if (!o || o == this || !m_.rings.empty()) return 0;  // ring caches: not copied (as the pipeline)
  n = std::min(n, o->cached_.size());
  cached_.assign(o->cached_.begin(), o->cached_.begin() + static_cast<std::ptrdiff_t>(n));
  return n;
}

void sleepMs(double ms) {
  if (ms > 0) std::this_thread::sleep_for(std::chrono::nanoseconds(static_cast<int64_t>(ms * 1e6)));
}

void MockSlot::begin(const SlotRequest& req) {
  req_ = &req;
  r_ = SlotResult{};
  phase_ = Phase::Prefill;
  const size_t n = req.promptIds.size();
  const size_t ctx = static_cast<size_t>(m_.info_.ctxSize);
  if (n >= ctx) {
    r_.finish = Finish::Context;
    r_.prefillDoneNs = text::nowNs();
    phase_ = Phase::Done;
    return;
  }
  const size_t reuse = req.keepCache ? reusablePrefix(req.promptIds) : 0;
  r_.cachedTokens = static_cast<int>(reuse);
  r_.prefilledTokens = static_cast<int>(n - reuse);
  cached_.resize(reuse);
  pos_ = reuse;
}

void MockSlot::step(int maxPrefill) {
  const SlotRequest& req = *req_;
  auto cancelled = [&] { return req.cancel && req.cancel->load(std::memory_order_relaxed); };
  if (phase_ == Phase::Prefill) {  // one chunk; cancel is checked between chunks
    const size_t n = req.promptIds.size();
    size_t chunk = static_cast<size_t>(std::max(1, m_.prefillChunk));
    if (maxPrefill > 0) chunk = std::min(chunk, static_cast<size_t>(maxPrefill));
    const size_t len = std::min(chunk, n - pos_);
    sleepMs(static_cast<double>(len) * m_.prefillUsPerToken / 1000.0);
    cached_.insert(cached_.end(), req.promptIds.begin() + static_cast<long>(pos_),
                   req.promptIds.begin() + static_cast<long>(pos_ + len));
    pos_ += len;
    if (cancelled()) {
      r_.finish = Finish::Interrupt;
      r_.prefillDoneNs = text::nowNs();
      phase_ = Phase::Done;
      return;
    }
    if (pos_ < n) return;
    r_.prefillDoneNs = text::nowNs();
    rule_ = m_.match(req.messages);
    const Reply& reply = rule_ ? rule_->reply : m_.fallback;
    eos_ = true;
    ids_ = m_.replyIds(reply, req.promptIds, eos_);
    filler_.clear();
    m_.vocab_.encode("lorem ipsum dolor sit amet, consectetur adipiscing elit. ", filler_);
    delay_ = rule_ && rule_->tokenDelayMs >= 0 ? rule_->tokenDelayMs : m_.tokenDelayMs;
    next_ = std::chrono::steady_clock::now();
    k_ = 0;
    phase_ = Phase::Decode;
    return;
  }
  if (phase_ == Phase::Decode && !decodeOne()) phase_ = Phase::Done;
}

bool MockSlot::decodeOne() {
  using Clock = std::chrono::steady_clock;
  const SlotRequest& req = *req_;
  auto cancelled = [&] { return req.cancel && req.cancel->load(std::memory_order_relaxed); };
  const size_t ctx = static_cast<size_t>(m_.info_.ctxSize);
  const auto& stops = m_.info_.stopIds;
  const size_t k = k_++;
  if (req.maxTokens >= 0 && r_.outputTokens >= req.maxTokens) {
    r_.finish = Finish::Length;
    return false;
  }
  if (cached_.size() >= ctx) {
    r_.finish = Finish::Context;
    return false;
  }
  if (rule_ && rule_->stallAfter >= 0 && static_cast<int>(k) == rule_->stallAfter) {
    const auto until = Clock::now() + std::chrono::nanoseconds(static_cast<int64_t>(rule_->stallMs * 1e6));
    while (Clock::now() < until && !cancelled()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    next_ = Clock::now();
  }
  if (rule_ && rule_->errorAfter >= 0 && static_cast<int>(k) == rule_->errorAfter) {
    r_.finish = Finish::Error;
    r_.error = "mock fault: error after " + std::to_string(k) + " tokens";
    return false;
  }
  if (delay_ > 0) {  // each slot keeps its own token clock (interleaved slots then pace like a batched decode)
    next_ += std::chrono::nanoseconds(static_cast<int64_t>(delay_ * 1e6));
    std::this_thread::sleep_until(next_);
  }
  if (cancelled()) {
    r_.finish = Finish::Interrupt;
    return false;
  }
  // past the reply: "end": "none" repeats the reply; after a stop id (ignore_eos) filler text follows
  const int32_t id = k < ids_.size() ? ids_[k]
                     : (!eos_ && !ids_.empty()) ? ids_[k % ids_.size()]
                                                : filler_[(k - ids_.size()) % filler_.size()];
  cached_.push_back(id);
  ++r_.outputTokens;
  const bool isStop = std::find(stops.begin(), stops.end(), id) != stops.end();
  if (!req.onToken(id)) {
    r_.finish = Finish::Interrupt;
    return false;
  }
  if (isStop && !req.ignoreEos) {
    r_.finish = Finish::Eos;
    r_.stopId = id;
    return false;
  }
  return true;
}

}  // namespace

Expected<std::shared_ptr<Model>> makeMockModel(const Value& script) {
  auto m = std::make_shared<MockModel>();
  if (!script.isNull() && !script.isObject()) return Status::error("mock script: a JSON object is expected");
  const std::string fmt = script["format"].isString() ? script["format"].string : "gemma4";
  if (fmt != "gemma4" && fmt != "hermes_json") return Status::error("mock script: format must be gemma4 or hermes_json");
  m->gemma = fmt == "gemma4";
  m->info_.id = script["model"].isString() ? script["model"].string : (m->gemma ? "mock-gemma4" : "mock-hermes");
  m->info_.ctxSize = static_cast<int>(script["ctx_size"].asInt(32768));
  if (m->info_.ctxSize < 16) return Status::error("mock script: ctx_size must be >= 16");
  m->tokenDelayMs = script["token_delay_ms"].asDouble(9.7);
  m->prefillUsPerToken = script["prefill_us_per_token"].asDouble(1000);
  m->prefillChunk = static_cast<int>(script["prefill_chunk"].asInt(1024));
  for (const Value& r : script["kv_rings"].array) m->rings.push_back({r["rows"].asInt(), r["window"].asInt()});
  for (const Value& r : script["rules"].array) {
    Rule rule;
    rule.role = r["match"]["role"].asString();
    rule.contains = r["match"]["contains"].asString();
    rule.reply = parseReply(r["reply"]);
    rule.tokenDelayMs = r["token_delay_ms"].asDouble(-1);
    rule.errorAfter = static_cast<int>(r["fault"]["error_after_tokens"].asInt(-1));
    rule.stallAfter = static_cast<int>(r["fault"]["stall_after_tokens"].asInt(-1));
    rule.stallMs = r["fault"]["stall_ms"].asDouble(0);
    m->rules.push_back(std::move(rule));
  }
  const Value& d = script["default"];
  if (d.isObject()) m->fallback = parseReply(d["reply"]);
  else m->fallback.echo = true;

  text::ReasoningFormat rf;
  text::ToolFormat tf;
  if (m->gemma) {
    rf = {m->vocab_.idOf("<|channel>"), m->vocab_.idOf("<channel|>"), "thought\n"};
    tf = text::ToolFormat::Gemma4;
    for (const char* s : {"<eos>", "<turn|>", "<|tool_response>"}) m->info_.stopIds.push_back(m->vocab_.idOf(s));
  } else {
    rf = {m->vocab_.idOf("<think>"), m->vocab_.idOf("</think>"), ""};
    tf = text::ToolFormat::HermesJson;
    for (const char* s : {"<|im_end|>", "<|endoftext|>"}) m->info_.stopIds.push_back(m->vocab_.idOf(s));
  }
  auto of = text::OutputFormat::make(tf, rf, m->vocab_);
  if (!of.isOk()) return of.status();
  m->info_.output = *of;
  return std::shared_ptr<Model>(std::move(m));
}

}  // namespace lk::server
