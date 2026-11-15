// Byte-level BPE encode (phase 3 F2): added-token split, NFC, the Qwen2 pre-tokenizer split (hand-coded, no regex
// engine: llama.cpp's std::regex version overflowed the stack, #21257), byte-level BPE by merge rank.
//
// The split regex (tokenizer.json, Oniguruma semantics: at each position the first alternative that matches wins):
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+
//   | \s+(?!\S) | \s+
#include <CoreFoundation/CoreFoundation.h>

#include <algorithm>
#include <cstdint>

#include "lokinfer/speech/tokenizer.h"

namespace lk::speech {
namespace {

struct CpRange {
  char32_t lo, hi;
};
#include "unicode_tables.inc"

template <size_t N>
bool inRanges(const CpRange (&r)[N], char32_t c) {
  const CpRange* it = std::upper_bound(std::begin(r), std::end(r), c, [](char32_t v, const CpRange& x) { return v < x.lo; });
  return it != std::begin(r) && c <= (it - 1)->hi;
}
bool isL(char32_t c) { return c < 0x80 ? ((c | 0x20) >= 'a' && (c | 0x20) <= 'z') : inRanges(kLetters, c); }
bool isN(char32_t c) { return c < 0x80 ? (c >= '0' && c <= '9') : inRanges(kNumbers, c); }
// Unicode White_Space (Oniguruma's \s with Unicode)
bool isS(char32_t c) {
  return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
         c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
bool isNl(char32_t c) { return c == '\r' || c == '\n'; }

struct Cp {
  char32_t c;
  size_t byte;  // offset of the character in the UTF-8 string
};

std::vector<Cp> decodeUtf8(std::string_view s) {
  std::vector<Cp> out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    const auto b = static_cast<uint8_t>(s[i]);
    int n = b < 0x80 ? 1 : b < 0xE0 ? 2 : b < 0xF0 ? 3 : 4;
    char32_t cp = n == 1 ? b : n == 2 ? (b & 0x1F) : n == 3 ? (b & 0x0F) : (b & 0x07);
    for (int k = 1; k < n && i + k < s.size(); ++k) cp = (cp << 6) | (static_cast<uint8_t>(s[i + k]) & 0x3F);
    out.push_back({cp, i});
    i += static_cast<size_t>(n);
  }
  return out;
}

// One match of the split regex at character index i (returns the end index, > i).
size_t matchAt(const std::vector<Cp>& t, size_t i) {
  const size_t n = t.size();
  auto at = [&](size_t k) -> char32_t { return k < n ? t[k].c : 0; };
  // case-insensitive: ASCII, plus U+017F (long s) which Unicode case folding maps to 's' (HF matches "'\u017f")
  const auto lower = [](char32_t c) -> char32_t { return c < 0x80 ? (c | 0x20) : c == 0x17F ? U's' : c; };
  // (?i:'s|'t|'re|'ve|'m|'ll|'d)
  if (at(i) == '\'' && i + 1 < n) {
    const char32_t a = lower(at(i + 1)), b = i + 2 < n ? lower(at(i + 2)) : 0;
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
  }
  // [^\r\n\p{L}\p{N}]?\p{L}+
  {
    size_t j = i;
    const char32_t c = at(i);
    if (!isNl(c) && !isL(c) && !isN(c) && i < n && isL(at(i + 1))) j = i + 1;
    if (j < n && isL(at(j))) {
      while (j < n && isL(at(j))) ++j;
      return j;
    }
  }
  // \p{N}
  if (isN(at(i))) return i + 1;
  // ' '?[^\s\p{L}\p{N}]+[\r\n]*
  {
    size_t j = i;
    if (at(j) == ' ') ++j;
    const size_t s = j;
    while (j < n && !isS(at(j)) && !isL(at(j)) && !isN(at(j))) ++j;
    if (j > s) {
      while (j < n && isNl(at(j))) ++j;
      return j;
    }
  }
  // the three whitespace alternatives over the maximal whitespace run [i, e)
  size_t e = i;
  while (e < n && isS(at(e))) ++e;
  if (e > i) {
    // \s*[\r\n]+ : greedy \s* backtracks to the last newline in the run
    for (size_t k = e; k > i; --k)
      if (isNl(at(k - 1))) {
        // the [\r\n]+ part may extend over the newlines that follow k - 1 in the run: it already ends at k
        return k;
      }
    // \s+(?!\S) : the whole run at the end of the text, else the run minus its last character (if >= 2)
    if (e == n) return e;
    if (e - i >= 2) return e - 1;
    // \s+
    return e;
  }
  return i + 1;  // unreachable: every character starts one of the alternatives
}

// NFC. Text whose UTF-8 bytes are all < 0xCC (code points < U+0300: no combining marks, nothing composes) is already
// NFC: returned as is (English always takes this path). Otherwise CoreFoundation's NFC. Known limitation (research
// 2026-11-14, docs/todo-lower-priority.md L3): HF tokenizers 0.23 normalizes with Unicode 9.0 tables and
// CFStringNormalize follows newer Unicode and has a few bugs, so characters added after Unicode 9.0 (and some rare
// scripts) can encode differently. Encode only serves the optional context prompt.
std::string nfc(std::string_view s) {
  bool simple = true;
  for (char c : s) simple &= static_cast<uint8_t>(c) < 0xCC;
  if (simple) return std::string(s);
  CFStringRef in = CFStringCreateWithBytes(nullptr, reinterpret_cast<const UInt8*>(s.data()), static_cast<CFIndex>(s.size()),
                                           kCFStringEncodingUTF8, false);
  if (!in) return std::string(s);
  CFMutableStringRef m = CFStringCreateMutableCopy(nullptr, 0, in);
  CFRelease(in);
  CFStringNormalize(m, kCFStringNormalizationFormC);
  const CFIndex len = CFStringGetLength(m);
  CFIndex used = 0;
  CFStringGetBytes(m, CFRangeMake(0, len), kCFStringEncodingUTF8, 0, false, nullptr, 0, &used);
  std::string out(static_cast<size_t>(used), '\0');
  CFStringGetBytes(m, CFRangeMake(0, len), kCFStringEncodingUTF8, 0, false, reinterpret_cast<UInt8*>(out.data()), used,
                   nullptr);
  CFRelease(m);
  return out;
}

}  // namespace

std::vector<int32_t> Tokenizer::bpe(std::string_view piece) const {
  // ignore_merges is false for Qwen (the converter rejects true): merges decide even when the whole piece is a token
  std::vector<int32_t> sym;
  sym.reserve(piece.size());
  for (char c : piece) sym.push_back(byteToken_[static_cast<uint8_t>(c)]);
  while (sym.size() > 1) {
    uint32_t best = UINT32_MAX;
    size_t at = 0;
    int32_t merged = -1;
    for (size_t i = 0; i + 1 < sym.size(); ++i) {
      auto it = merges_.find((static_cast<uint64_t>(sym[i]) << 32) | static_cast<uint32_t>(sym[i + 1]));
      if (it != merges_.end() && it->second.first < best) best = it->second.first, at = i, merged = it->second.second;
    }
    if (merged < 0) break;
    sym[at] = merged;
    sym.erase(sym.begin() + static_cast<std::ptrdiff_t>(at) + 1);
  }
  return sym;
}

std::vector<int32_t> Tokenizer::encode(std::string_view text) const {
  std::vector<int32_t> ids;
  auto encodeSegment = [&](std::string_view seg) {
    if (seg.empty()) return;
    const std::string norm = (flags_ & 1) ? nfc(seg) : std::string(seg);
    const std::vector<Cp> cps = decodeUtf8(norm);
    for (size_t i = 0; i < cps.size();) {
      const size_t j = matchAt(cps, i);
      const size_t b0 = cps[i].byte, b1 = j < cps.size() ? cps[j].byte : norm.size();
      for (int32_t id : bpe(std::string_view(norm).substr(b0, b1 - b0))) ids.push_back(id);
      i = j;
    }
  };
  // added tokens (special or not) are matched literally on the raw text, longest first, and never split further
  size_t start = 0, i = 0;
  while (i < text.size()) {
    int32_t hit = -1;
    size_t len = 0;
    for (const auto& [content, id] : added_)
      if (!content.empty() && text.compare(i, content.size(), content) == 0) {
        hit = id, len = content.size();
        break;
      }
    if (hit >= 0) {
      encodeSegment(text.substr(start, i - start));
      ids.push_back(hit);
      i += len;
      start = i;
    } else {
      ++i;
    }
  }
  encodeSegment(text.substr(start));
  return ids;
}

}  // namespace lk::speech
