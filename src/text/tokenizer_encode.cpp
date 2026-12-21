// BPE encode (phase 3 F2; Llama 3 added 2026-11-29; Gemma 4 SPM BPE 2026-12-19): added-token split, NFC (Qwen) or none, the
// Qwen2-family pre-tokenizer split (hand-coded, no regex engine: llama.cpp's std::regex version overflowed the stack,
// #21257), byte-level BPE by merge rank (O(n log n): heap of candidate merges over a linked symbol list, as HF
// `tokenizers` and llama.cpp's llm_tokenizer_bpe_session), ignore_merges (Llama 3).
//
// The split regex (tokenizer.json, Oniguruma semantics: at each position the first alternative that matches wins):
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+
//   | \s+(?!\S) | \s+
// Llama 3 / GLM-4: the same with \p{N}{1,3} (runs of up to three digits) instead of \p{N}.
// Qwen3.5 / 3.8 (kTokMarks): [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ and ' '?[^\s\p{L}\p{M}\p{N}]+[\r\n]* (marks join letter runs).
// Mistral tekken-num3 (kTokTekkenNum3, 2026-12-21; the regex as llama.cpp's LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3 states it):
//   [^\r\n\p{L}\p{N}]?U*L+ | [^\r\n\p{L}\p{N}]?U+L* | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
//   | ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// with U = [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}], L = [\p{Ll}\p{Lm}\p{Lo}\p{M}] (overlapping: Lm, Lo, M are both).
#include <CoreFoundation/CoreFoundation.h>

#include <algorithm>
#include <cstdint>
#include <queue>

#include "lokinfer/text/tokenizer.h"

namespace lk::text {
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
bool isM(char32_t c) { return c >= 0x300 && inRanges(kMarks, c); }
// Unicode White_Space (Oniguruma's \s with Unicode)
bool isS(char32_t c) {
  return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
         c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
bool isNl(char32_t c) { return c == '\r' || c == '\n'; }
bool isUp(char32_t c) { return c < 0x80 ? (c >= 'A' && c <= 'Z') : inRanges(kTekkenUpper, c); }
bool isLo(char32_t c) { return c < 0x80 ? (c >= 'a' && c <= 'z') : inRanges(kTekkenLower, c); }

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
size_t matchAt(const std::vector<Cp>& t, size_t i, bool digits3, bool marks) {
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
  // [^\r\n\p{L}\p{N}]?\p{L}+ (marks: [\p{L}\p{M}]+; a mark can also be the optional prefix, and when nothing
  // letter-like follows it the regex backtracks to the run starting at the mark itself)
  const auto word = [&](char32_t x) { return isL(x) || (marks && isM(x)); };
  {
    size_t j = i;
    const char32_t c = at(i);
    if (!isNl(c) && !isL(c) && !isN(c) && i < n && word(at(i + 1))) j = i + 1;
    if (j < n && word(at(j))) {
      while (j < n && word(at(j))) ++j;
      return j;
    }
  }
  // \p{N} (Qwen2) or \p{N}{1,3} (Llama 3: greedy, up to three)
  if (isN(at(i))) {
    size_t j = i + 1;
    if (digits3)
      while (j < n && j < i + 3 && isN(at(j))) ++j;
    return j;
  }
  // ' '?[^\s\p{L}\p{N}]+[\r\n]*
  {
    size_t j = i;
    if (at(j) == ' ') ++j;
    const size_t s = j;
    while (j < n && !isS(at(j)) && !word(at(j)) && !isN(at(j))) ++j;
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

// CFStringNormalize leaves a precomposed LV syllable + a trailing jamo (U+11A8..U+11C2) apart (2026-12-19: U+CD24
// U+11B1 stayed two characters; HF and Python compose them to U+CD2E); Unicode's algorithmic Hangul composition fixes
// it after the fact. Only text holding a trailing jamo (UTF-8 E1 86 A8 .. E1 87 82) is scanned.
std::string composeHangulLvT(std::string s) {
  if (s.find("\xE1\x86") == std::string::npos && s.find("\xE1\x87") == std::string::npos) return s;
  const std::vector<Cp> cps = decodeUtf8(s);
  std::string out;
  out.reserve(s.size());
  const auto put = [&](char32_t c) {
    if (c < 0x80) {
      out += static_cast<char>(c);
    } else if (c < 0x800) {
      out += static_cast<char>(0xC0 | (c >> 6));
      out += static_cast<char>(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
      out += static_cast<char>(0xE0 | (c >> 12));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (c & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (c >> 18));
      out += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (c & 0x3F));
    }
  };
  for (size_t i = 0; i < cps.size(); ++i) {
    const char32_t c = cps[i].c;
    const bool lv = c >= 0xAC00 && c <= 0xD7A3 && (c - 0xAC00) % 28 == 0;
    if (lv && i + 1 < cps.size() && cps[i + 1].c >= 0x11A8 && cps[i + 1].c <= 0x11C2) {
      put(c + (cps[i + 1].c - 0x11A7));
      ++i;
    } else {
      const size_t b0 = cps[i].byte, b1 = i + 1 < cps.size() ? cps[i + 1].byte : s.size();
      out.append(s, b0, b1 - b0);  // the original bytes (also for malformed sequences)
    }
  }
  return out;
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
  // CFStringCreateWithBytes drops a leading U+FEFF as a byte-order mark (2026-12-19: "\uFEFFbom" lost its first
  // token): keep it out of the round trip (U+FEFF neither composes nor is composed with)
  if (s.size() >= 3 && s.substr(0, 3) == "\xEF\xBB\xBF") return std::string(s.substr(0, 3)) + nfc(s.substr(3));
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
  return composeHangulLvT(std::move(out));
}

}  // namespace

void Tokenizer::bpe(std::string_view piece, std::vector<int32_t>& out) const {
  if (piece.size() == 1) {
    out.push_back(byteToken_[static_cast<uint8_t>(piece[0])]);
    return;
  }
  // ignore_merges (Llama 3): a pre-token that is a vocabulary row is that row, whatever the merges would give
  // (HF tokenizers BPE::tokenize; llama.cpp vocab.get_ignore_merges()). Only the whole pre-token counts.
  if (flags_ & kTokIgnoreMerges) {
    auto it = vocab_.find(piece);
    if (it != vocab_.end()) {
      out.push_back(it->second);
      return;
    }
  }
  std::vector<int32_t> ids(piece.size());
  for (size_t i = 0; i < piece.size(); ++i) ids[i] = byteToken_[static_cast<uint8_t>(piece[i])];
  mergeSymbols(ids, out);
}

// SPM BPE (Gemma 4; HF tokenizers BPE::merge_word with byte_fallback): the initial symbols are the segment's UTF-8
// characters (their vocabulary rows), a character without a row becomes its bytes' <0xHH> rows; then the merges by rank
// over the whole segment (no pre-split: segments can be paragraphs, the heap keeps it O(n log n)).
void Tokenizer::bpeSpm(std::string_view seg, std::vector<int32_t>& out) const {
  std::vector<int32_t> ids;
  ids.reserve(std::min<size_t>(seg.size(), 4096));
  size_t prev = std::string_view::npos;  // start of the previous character in the current piece
  for (size_t i = 0; i < seg.size();) {
    const auto b = static_cast<uint8_t>(seg[i]);
    size_t n = b < 0x80 ? 1 : b < 0xC0 ? 1 : b < 0xE0 ? 2 : b < 0xF0 ? 3 : 4;
    n = std::min(n, seg.size() - i);
    if (prev != std::string_view::npos) {  // an exact split point before this character (see fromBytes)
      const char pc = seg[prev];
      bool cut = spmSplitNl_ && ((seg[i] == '\n') != (pc == '\n' && i - prev == 1));
      if (!cut && spmSplitSpace_ && seg[i] == ' ' && !(pc == ' ' && i - prev == 1)) {
        cut = true;
        const std::string_view x = seg.substr(prev, i - prev);
        for (const auto& g : spmSpaceGlue_)
          if (x == g) cut = false;
      }
      if (cut) {
        mergeSymbols(ids, out);
        ids.clear();
      }
    }
    if (b < 0x80) {
      ids.push_back(spmAscii_[b] >= 0 ? spmAscii_[b] : byteToken_[b]);
    } else if (auto it = vocab_.find(seg.substr(i, n)); it != vocab_.end()) {
      ids.push_back(it->second);
    } else {
      for (size_t k = 0; k < n; ++k) ids.push_back(byteToken_[static_cast<uint8_t>(seg[i + k])]);
    }
    prev = i;
    i += n;
  }
  mergeSymbols(ids, out);
}

void Tokenizer::mergeSymbols(std::vector<int32_t>& ids, std::vector<int32_t>& out) const {
  if (ids.size() <= 1) {
    out.insert(out.end(), ids.begin(), ids.end());
    return;
  }
  struct Sym {
    int32_t id;
    int32_t prev, next;  // -1 = none; id -1 = merged away
  };
  struct Cand {
    uint32_t rank;
    int32_t pos, left, right, merged;
    bool operator>(const Cand& o) const { return rank != o.rank ? rank > o.rank : pos > o.pos; }
  };
  // scratch reused across calls on this thread (pre-split pieces are short and many: no allocation per piece)
  thread_local std::vector<Sym> sym;
  thread_local std::vector<Cand> heapBuf;
  const auto n = static_cast<int32_t>(ids.size());
  sym.resize(static_cast<size_t>(n));
  for (int32_t i = 0; i < n; ++i) sym[static_cast<size_t>(i)] = {ids[static_cast<size_t>(i)], i - 1, i + 1 < n ? i + 1 : -1};
  heapBuf.clear();
  // a min-heap on (rank, pos) over heapBuf (std::priority_queue would own and reallocate its vector each call)
  struct Heap {
    std::vector<Cand>& v;
    bool empty() const { return v.empty(); }
    const Cand& top() const { return v.front(); }
    void push(const Cand& c) {
      v.push_back(c);
      std::push_heap(v.begin(), v.end(), std::greater<Cand>());
    }
    void pop() {
      std::pop_heap(v.begin(), v.end(), std::greater<Cand>());
      v.pop_back();
    }
  } heap{heapBuf};
  const auto consider = [&](int32_t pos) {
    if (pos < 0) return;
    const Sym& a = sym[static_cast<size_t>(pos)];
    if (a.next < 0) return;
    const Sym& b = sym[static_cast<size_t>(a.next)];
    const MergeTable::Slot* m =
        merges_.find((static_cast<uint64_t>(static_cast<uint32_t>(a.id)) << 32) | static_cast<uint32_t>(b.id));
    if (m) heap.push({m->rank, pos, a.id, b.id, m->merged});
  };
  for (int32_t i = 0; i + 1 < n; ++i) consider(i);
  while (!heap.empty()) {
    const Cand c = heap.top();
    heap.pop();
    Sym& a = sym[static_cast<size_t>(c.pos)];
    if (a.id != c.left || a.next < 0) continue;  // stale: this symbol changed since the candidate was queued
    Sym& b = sym[static_cast<size_t>(a.next)];
    if (b.id != c.right) continue;
    a.id = c.merged;
    b.id = -1;
    a.next = b.next;
    if (a.next >= 0) sym[static_cast<size_t>(a.next)].prev = c.pos;
    consider(a.prev);
    consider(c.pos);
  }
  for (int32_t i = 0; i >= 0; i = sym[static_cast<size_t>(i)].next) out.push_back(sym[static_cast<size_t>(i)].id);
}

// The whitespace alternatives \s*[\r\n]+ | \s+(?!\S) | \s+ at i (0 when i is not whitespace).
size_t matchSpaces(const std::vector<Cp>& t, size_t i) {
  const size_t n = t.size();
  size_t e = i;
  while (e < n && isS(t[e].c)) ++e;
  if (e == i) return 0;
  for (size_t k = e; k > i; --k)
    if (isNl(t[k - 1].c)) return k;  // greedy \s* backtracks to the last newline of the run
  if (e == n) return e;
  if (e - i >= 2) return e - 1;
  return e;
}

// One match of the tekken-num3 split at character index i (returns the end index, > i).
size_t matchTekkenNum3(const std::vector<Cp>& t, size_t i) {
  const size_t n = t.size();
  auto at = [&](size_t k) -> char32_t { return k < n ? t[k].c : 0; };
  constexpr size_t kNo = SIZE_MAX;
  // U*L+ from s: the greedy U* gives back characters until one of class L follows, then L+ runs to its end
  const auto upLow = [&](size_t s) -> size_t {
    size_t u = s;
    while (u < n && isUp(at(u))) ++u;
    for (size_t k = u + 1; k-- > s;)
      if (k < n && isLo(at(k))) {
        size_t e = k;
        while (e < n && isLo(at(e))) ++e;
        return e;
      }
    return kNo;
  };
  // U+L* from s
  const auto upPlus = [&](size_t s) -> size_t {
    size_t e = s;
    while (e < n && isUp(at(e))) ++e;
    if (e == s) return kNo;
    while (e < n && isLo(at(e))) ++e;
    return e;
  };
  const char32_t c = at(i);
  const bool prefix = !isNl(c) && !isL(c) && !isN(c);  // [^\r\n\p{L}\p{N}] (whitespace and marks included)
  if (prefix)
    if (size_t e = upLow(i + 1); e != kNo) return e;
  if (size_t e = upLow(i); e != kNo) return e;
  if (prefix)
    if (size_t e = upPlus(i + 1); e != kNo) return e;
  if (size_t e = upPlus(i); e != kNo) return e;
  // \p{N}{1,3} leaving a multiple of 3 digits in the run (right-aligned groups)
  if (isN(c)) {
    size_t r = i;
    while (r < n && isN(at(r))) ++r;
    const size_t len = r - i, k = len % 3 ? len % 3 : 3;
    return i + k;
  }
  // ' '?[^\s\p{L}\p{N}]+[\r\n/]*
  {
    size_t j = i;
    if (c == ' ') ++j;
    const size_t s = j;
    while (j < n && !isS(at(j)) && !isL(at(j)) && !isN(at(j))) ++j;
    if (j > s) {
      while (j < n && (isNl(at(j)) || at(j) == '/')) ++j;
      return j;
    }
  }
  if (size_t e = matchSpaces(t, i)) return e;
  return i + 1;  // unreachable: every character starts one of the alternatives
}

void Tokenizer::encodeSegment(std::string_view seg, std::vector<int32_t>& out) const {
  if (seg.empty()) return;
  if (flags_ & kTokSpm) {  // the normalizer maps " " to U+2581; entries are stored with " ": read U+2581 as " " too
    if (seg.find("\xE2\x96\x81") == std::string_view::npos) return bpeSpm(seg, out);
    std::string s(seg);
    for (size_t i = s.find("\xE2\x96\x81"); i != std::string::npos; i = s.find("\xE2\x96\x81", i + 1)) s.replace(i, 3, " ");
    return bpeSpm(s, out);
  }
  const std::string norm = (flags_ & kTokNfc) ? nfc(seg) : std::string(seg);
  const std::vector<Cp> cps = decodeUtf8(norm);
  const bool digits3 = flags_ & kTokDigits3, marks = flags_ & kTokMarks;
  for (size_t i = 0; i < cps.size();) {
    const size_t j = (flags_ & kTokTekkenNum3) ? matchTekkenNum3(cps, i) : matchAt(cps, i, digits3, marks);
    const size_t b0 = cps[i].byte, b1 = j < cps.size() ? cps[j].byte : norm.size();
    bpe(std::string_view(norm).substr(b0, b1 - b0), out);
    i = j;
  }
}

void Tokenizer::encodeImpl(std::string_view text, int specialMode, std::vector<int32_t>& out) const {
  // added tokens are matched literally on the raw text, longest first, and never split further; special ones are
  // emitted as their id (mode 0), skipped as plain text (mode 1), or isolated as a plain-text segment of their own
  // (mode 2). Non-special added tokens always match. A first-byte prefilter skips the scan at almost every position.
  size_t start = 0, i = 0;
  while (i < text.size()) {
    int32_t hit = -1;
    size_t len = 0;
    if (addedFirst_[static_cast<uint8_t>(text[i])])
      for (const auto& [content, id] : added_) {
        const bool special = kinds_[static_cast<size_t>(id)] == 3;
        if ((specialMode != 1 || !special) && text.compare(i, content.size(), content) == 0) {
          hit = id, len = content.size();
          break;
        }
      }
    if (hit >= 0) {
      encodeSegment(text.substr(start, i - start), out);
      if (specialMode == 2 && kinds_[static_cast<size_t>(hit)] == 3)
        encodeSegment(text.substr(i, len), out);
      else
        out.push_back(hit);
      i += len;
      start = i;
    } else {
      ++i;
    }
  }
  encodeSegment(text.substr(start), out);
}

void Tokenizer::encodeAppend(std::string_view text, bool allowSpecial, std::vector<int32_t>& out) const {
  encodeImpl(text, allowSpecial ? 0 : 1, out);
}

void Tokenizer::encodeUserTextAppend(std::string_view text, std::vector<int32_t>& out) const { encodeImpl(text, 2, out); }

bool Tokenizer::containsSpecialText(std::string_view text) const {
  for (size_t i = 0; i < text.size(); ++i)
    if (addedFirst_[static_cast<uint8_t>(text[i])])
      for (const auto& [content, id] : added_)
        if (kinds_[static_cast<size_t>(id)] == 3 && text.compare(i, content.size(), content) == 0) return true;
  return false;
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool allowSpecial) const {
  std::vector<int32_t> ids;
  ids.reserve(text.size() / 3 + 4);
  encodeAppend(text, allowSpecial, ids);
  return ids;
}

}  // namespace lk::text
