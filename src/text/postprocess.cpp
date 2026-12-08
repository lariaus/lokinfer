// transformers' Qwen3-ASR output parsing (processing_qwen3_asr.py _parse_single_output, _detect_and_fix_repetitions =
// qwen-asr's utils), ported on Unicode code points (Python str semantics), phase 3 F2.
#include <algorithm>

#include "lokinfer/text/postprocess.h"

namespace lk::text {
namespace {

using U32 = std::u32string;

U32 toU32(std::string_view s) {  // s is valid UTF-8 (the tokenizer's lossy decode guarantees it)
  U32 out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    const auto c = static_cast<uint8_t>(s[i]);
    char32_t cp;
    int n;
    if (c < 0x80) cp = c, n = 1;
    else if (c < 0xE0) cp = c & 0x1F, n = 2;
    else if (c < 0xF0) cp = c & 0x0F, n = 3;
    else cp = c & 0x07, n = 4;
    for (int k = 1; k < n && i + k < s.size(); ++k) cp = (cp << 6) | (static_cast<uint8_t>(s[i + k]) & 0x3F);
    out.push_back(cp);
    i += static_cast<size_t>(n);
  }
  return out;
}

std::string toUtf8(const U32& s) {
  std::string out;
  out.reserve(s.size());
  for (char32_t c : s) {
    if (c < 0x80) {
      out.push_back(static_cast<char>(c));
    } else if (c < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (c >> 6)));
      out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    } else if (c < 0x10000) {
      out.push_back(static_cast<char>(0xE0 | (c >> 12)));
      out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (c >> 18)));
      out.push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    }
  }
  return out;
}

// Python str.isspace(): bidirectional class WS / B / S, or category Zs.
bool pySpace(char32_t c) {
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

U32 pyStrip(const U32& s) {
  size_t a = 0, b = s.size();
  while (a < b && pySpace(s[a])) ++a;
  while (b > a && pySpace(s[b - 1])) --b;
  return s.substr(a, b - a);
}

U32 fixCharRepeats(const U32& s, int thresh) {
  U32 res;
  size_t i = 0;
  const size_t n = s.size();
  while (i < n) {
    size_t count = 1;
    while (i + count < n && s[i + count] == s[i]) ++count;
    if (count > static_cast<size_t>(thresh)) res.push_back(s[i]);
    else res.append(s, i, count);
    i += count;
  }
  return res;
}

U32 fixPatternRepeats(const U32& s, int thresh, int maxLen = 20) {
  const int64_t n = static_cast<int64_t>(s.size());
  const int64_t minRepeat = 2 * static_cast<int64_t>(thresh);
  if (n < minRepeat) return s;
  int64_t i = 0;
  U32 result;
  bool found = false;
  while (i <= n - minRepeat) {
    found = false;
    for (int64_t k = 1; k <= maxLen; ++k) {
      if (i + k * thresh > n) break;
      bool valid = true;
      for (int64_t rep = 1; rep < thresh && valid; ++rep)
        valid = s.compare(static_cast<size_t>(i + rep * k), static_cast<size_t>(k), s, static_cast<size_t>(i),
                          static_cast<size_t>(k)) == 0;
      if (valid) {
        int64_t end = i + thresh * k;
        while (end + k <= n && s.compare(static_cast<size_t>(end), static_cast<size_t>(k), s, static_cast<size_t>(i),
                                         static_cast<size_t>(k)) == 0)
          end += k;
        result.append(s, static_cast<size_t>(i), static_cast<size_t>(k));
        result += fixPatternRepeats(s.substr(static_cast<size_t>(end)), thresh, maxLen);
        i = n;
        found = true;
        break;
      }
    }
    if (found) break;
    result.push_back(s[static_cast<size_t>(i)]);
    ++i;
  }
  if (!found) result.append(s, static_cast<size_t>(i), std::string::npos);
  return result;
}

const U32 kAssistant = U"assistant\n";
const U32 kMarker = U"<asr_text>";

}  // namespace

std::string fixRepetitions(std::string_view text, int threshold) {
  return toUtf8(fixPatternRepeats(fixCharRepeats(toU32(text), threshold), threshold));
}

std::string transcriptionOnly(std::string_view text, bool fixRep) {
  U32 t = pyStrip(toU32(text));
  if (t.empty()) return {};
  if (size_t p = t.find(kAssistant); p != U32::npos) t = t.substr(p + kAssistant.size());
  if (fixRep) t = fixPatternRepeats(fixCharRepeats(t, 20), 20);
  if (size_t p = t.find(kMarker); p != U32::npos) t = t.substr(p + kMarker.size());
  return toUtf8(pyStrip(t));
}

// _parse_single_output's language: the first non-empty line of the text before the marker ("language X" -> X; "language
// none" -> none).
std::string asrLanguage(const U32& prefix) {
  U32 p = pyStrip(prefix);
  U32 low;
  for (char32_t c : p) low.push_back(c < 128 ? static_cast<char32_t>(std::tolower(static_cast<int>(c))) : c);
  if (low == U"language none") return {};
  size_t i = 0;
  while (i <= p.size()) {
    const size_t e = std::min(p.find(U'\n', i), p.size());
    U32 line = pyStrip(p.substr(i, e - i));
    i = e + 1;
    if (line.empty()) {
      if (e >= p.size()) break;
      continue;
    }
    static const U32 kLang = U"language ";
    U32 l2;
    for (char32_t c : line.substr(0, kLang.size())) l2.push_back(c < 128 ? static_cast<char32_t>(std::tolower(static_cast<int>(c))) : c);
    if (l2 == kLang) return toUtf8(pyStrip(line.substr(kLang.size())));
    return toUtf8(line);
  }
  return {};
}

Expected<PostProcessed> postProcess(const std::string& name, std::string_view assistantPrefix, std::string_view output) {
  if (name != "qwen3_asr") return Status::error("unknown post_process '" + name + "'");
  PostProcessed r;
  const U32 pre = toU32(assistantPrefix);
  if (size_t m = pre.find(kMarker); m != U32::npos) {  // forced language: the marker is in the prompt
    r.language = asrLanguage(pre.substr(0, m));
    const U32 t = pyStrip(toU32(output));  // qwen-asr parse_asr_output, forced language: strip + repetition fix only
    if (!t.empty()) r.text = toUtf8(fixPatternRepeats(fixCharRepeats(t, 20), 20));
    return r;
  }
  U32 t = pyStrip(toU32(output));
  if (t.empty()) return r;
  if (size_t p = t.find(kAssistant); p != U32::npos) t = t.substr(p + kAssistant.size());
  t = fixPatternRepeats(fixCharRepeats(t, 20), 20);
  const size_t m = t.find(kMarker);
  if (m == U32::npos) {
    r.text = toUtf8(pyStrip(t));
    return r;
  }
  r.language = asrLanguage(t.substr(0, m));
  r.text = toUtf8(pyStrip(t.substr(m + kMarker.size())));
  return r;
}

}  // namespace lk::text
