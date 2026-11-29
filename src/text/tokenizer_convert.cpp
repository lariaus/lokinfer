// tokenizer.json -> .lktok in C++ (phase 3 F7; Llama 3 added 2026-11-29): the same bytes as
// python/lokinfer/text/tokenizer_data.py.
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <map>

#include "lokinfer/text/json.h"
#include "lokinfer/text/tokenizer.h"

namespace lk::text {
namespace {

const char kQwen2Split[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|"
    "\\s+(?!\\S)|\\s+";
const char kLlama3Split[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|"
    "\\s+(?!\\S)|\\s+";

// GPT-2 bytes_to_unicode, inverted: alphabet code point -> byte.
std::map<char32_t, uint8_t> byteDecoder() {
  std::vector<int> bs;
  for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
  for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
  for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
  std::vector<int> cs = bs;
  int n = 0;
  for (int b = 0; b < 256; ++b)
    if (std::find(bs.begin(), bs.end(), b) == bs.end()) bs.push_back(b), cs.push_back(256 + n++);
  std::map<char32_t, uint8_t> m;
  for (size_t i = 0; i < bs.size(); ++i) m[static_cast<char32_t>(cs[i])] = static_cast<uint8_t>(bs[i]);
  return m;
}

bool toBytes(const std::string& s, const std::map<char32_t, uint8_t>& dec, std::string& out) {
  out.clear();
  for (size_t i = 0; i < s.size();) {
    const auto b = static_cast<uint8_t>(s[i]);
    const int n = b < 0x80 ? 1 : b < 0xE0 ? 2 : b < 0xF0 ? 3 : 4;
    char32_t cp = n == 1 ? b : n == 2 ? (b & 0x1F) : n == 3 ? (b & 0x0F) : (b & 0x07);
    for (int k = 1; k < n && i + k < s.size(); ++k) cp = (cp << 6) | (static_cast<uint8_t>(s[i + k]) & 0x3F);
    i += static_cast<size_t>(n);
    auto it = dec.find(cp);
    if (it == dec.end()) return false;
    out.push_back(static_cast<char>(it->second));
  }
  return true;
}

void put32(std::vector<uint8_t>& v, uint32_t x) {
  for (int i = 0; i < 4; ++i) v.push_back(static_cast<uint8_t>(x >> (8 * i)));
}

}  // namespace

Expected<std::vector<uint8_t>> convertTokenizerJson(const std::string& path) {
  auto j = json::parseFile(path);
  if (!j) return j.status();
  const json::Value& t = *j;
  const json::Value& model = t["model"];
  if (model["type"].asString() != "BPE") return Status::error("tokenizer: only byte-level BPE is supported");
  if ((model["byte_fallback"].kind == json::Value::Kind::Bool && model["byte_fallback"].boolean) || !model["dropout"].isNull())
    return Status::error("tokenizer: model.byte_fallback / model.dropout are not supported");
  uint32_t flags = kTokQwen2Split;
  const json::Value& norm = t["normalizer"];
  if (!norm.isNull() && norm["type"].asString() != "NFC")
    return Status::error("tokenizer: normalizer: only NFC or none is supported, got " + norm["type"].asString());
  if (!norm.isNull()) flags |= kTokNfc;
  if (model["ignore_merges"].kind == json::Value::Kind::Bool && model["ignore_merges"].boolean) flags |= kTokIgnoreMerges;
  const json::Value& pre = t["pre_tokenizer"];
  const std::vector<json::Value> one{pre};
  const std::vector<json::Value>& pts = pre["type"].asString() == "Sequence" ? pre["pretokenizers"].array : one;
  bool split = false, byteLevel = false, seenSplit = false;
  for (const auto& p : pts) {
    if (p["type"].asString() == "Split" && !seenSplit) {
      seenSplit = true;
      const std::string& rx = p["pattern"]["Regex"].asString();
      split = (rx == kQwen2Split || rx == kLlama3Split) && p["behavior"].asString() == "Isolated";
      if (rx == kLlama3Split) flags |= kTokDigits3;
    }
    if (p["type"].asString() == "ByteLevel") byteLevel = true;
  }
  if (!split) return Status::error("tokenizer: pre_tokenizer: only the Qwen2 or Llama 3 split regex is supported");
  if (!byteLevel || t["decoder"]["type"].asString() != "ByteLevel")
    return Status::error("tokenizer: pre_tokenizer / decoder: only ByteLevel is supported");
  const auto dec = byteDecoder();
  int64_t nIds = 0;
  for (const auto& [s, id] : model["vocab"].object) nIds = std::max(nIds, id.asInt() + 1);
  // added tokens: tokenizer.json's, then those declared only in tokenizer_config.json's added_tokens_decoder
  std::map<int64_t, std::pair<std::string, bool>> added;
  for (const auto& a : t["added_tokens"].array) added[a["id"].asInt()] = {a["content"].asString(), a["special"].boolean};
  {
    std::string cfgPath = path;
    const size_t slash = cfgPath.find_last_of('/');
    cfgPath = (slash == std::string::npos ? std::string() : cfgPath.substr(0, slash + 1)) + "tokenizer_config.json";
    if (FILE* f = std::fopen(cfgPath.c_str(), "rb")) {
      std::fclose(f);
      auto cfg = json::parseFile(cfgPath);
      if (!cfg) return cfg.status();
      for (const auto& [k, a] : (*cfg)["added_tokens_decoder"].object) {
        const int64_t id = std::strtoll(k.c_str(), nullptr, 10);
        if (!added.count(id)) added[id] = {a["content"].asString(), a["special"].boolean};
      }
    }
  }
  for (const auto& [id, a] : added) nIds = std::max(nIds, id + 1);
  std::vector<std::string> entries(static_cast<size_t>(nIds));
  std::vector<uint8_t> kinds(static_cast<size_t>(nIds), 0);
  std::string b;
  for (const auto& [s, id] : model["vocab"].object) {
    if (!toBytes(s, dec, b)) return Status::error("tokenizer: vocab entry outside the byte-level alphabet");
    entries[static_cast<size_t>(id.asInt())] = b;
    kinds[static_cast<size_t>(id.asInt())] = 1;
  }
  for (const auto& [id64, a] : added) {
    const auto id = static_cast<size_t>(id64);
    entries[id] = a.first;
    kinds[id] = a.second ? 3 : 2;
  }
  const json::Value& vocab = model["vocab"];
  std::vector<uint32_t> merges;
  for (const auto& m : model["merges"].array) {
    std::string l, r;
    if (m.isString()) {
      const size_t sp = m.string.find(' ');
      l = m.string.substr(0, sp), r = m.string.substr(sp + 1);
    } else {
      l = m[0].asString(), r = m[1].asString();
    }
    const json::Value &a = vocab[l], &c = vocab[r], &lr = vocab[l + r];
    if (!a.isNumber() || !c.isNumber() || !lr.isNumber()) return Status::error("tokenizer: merge of unknown tokens");
    merges.push_back(static_cast<uint32_t>(a.asInt()));
    merges.push_back(static_cast<uint32_t>(c.asInt()));
    merges.push_back(static_cast<uint32_t>(lr.asInt()));
  }
  std::vector<uint8_t> out{'L', 'K', 'T', 'O', 'K', '1', 0, 0};
  put32(out, flags), put32(out, static_cast<uint32_t>(nIds)), put32(out, static_cast<uint32_t>(merges.size() / 3));
  uint32_t off = 0;
  for (const auto& e : entries) put32(out, off), off += static_cast<uint32_t>(e.size());
  put32(out, off);
  out.insert(out.end(), kinds.begin(), kinds.end());
  while (out.size() % 4) out.push_back(0);
  for (uint32_t v : merges) put32(out, v);
  for (const auto& e : entries) out.insert(out.end(), e.begin(), e.end());
  return out;
}

}  // namespace lk::text
