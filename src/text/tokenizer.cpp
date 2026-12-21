// Byte-level BPE tokenizer (phase 3 F2; generalized for the E2E text pipeline 2026-11-29): .lktok loading, decode,
// streaming decode. Encode: tokenizer_encode.cpp.
#include "lokinfer/text/tokenizer.h"

#include <algorithm>
#include <cstring>
#include <fstream>

namespace lk::text {

void Tokenizer::MergeTable::reserve(size_t n) {
  size_t cap = 16;
  while (cap < 2 * n) cap <<= 1;
  slots.assign(cap, Slot{});
  mask = cap - 1;
  shift = 64 - __builtin_ctzll(cap);
  size = 0;
}

void Tokenizer::MergeTable::emplace(uint64_t key, uint32_t rank, int32_t merged) {
  if (2 * (size + 1) > slots.size()) {  // grow (load <= 1/2), re-inserting in slot order keeps first-wins
    std::vector<Slot> old = std::move(slots);
    reserve(std::max<size_t>(size + 1, old.size()));
    for (const Slot& s : old)
      if (s.key != ~0ull) emplace(s.key, s.rank, s.merged);
  }
  for (uint64_t i = (key * 0x9E3779B97F4A7C15ull) >> shift;; i = (i + 1) & mask) {
    Slot& s = slots[i];
    if (s.key == key) return;
    if (s.key == ~0ull) {
      s = {key, rank, merged};
      ++size;
      return;
    }
  }
}
namespace {

uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

// Length of the UTF-8 sequence a lead byte starts (0 = not a valid lead byte).
int seqLen(uint8_t c) {
  if (c < 0x80) return 1;
  if (c >= 0xC2 && c <= 0xDF) return 2;
  if (c >= 0xE0 && c <= 0xEF) return 3;
  if (c >= 0xF0 && c <= 0xF4) return 4;
  return 0;
}
// Valid range of the second byte for a lead byte (Unicode Table 3-7, well-formed UTF-8).
bool secondOk(uint8_t lead, uint8_t b) {
  if (lead == 0xE0) return b >= 0xA0 && b <= 0xBF;
  if (lead == 0xED) return b >= 0x80 && b <= 0x9F;
  if (lead == 0xF0) return b >= 0x90 && b <= 0xBF;
  if (lead == 0xF4) return b >= 0x80 && b <= 0x8F;
  return b >= 0x80 && b <= 0xBF;
}
bool cont(uint8_t b) { return b >= 0x80 && b <= 0xBF; }

// Length of the valid sequence at s[i] (0 if invalid); `maximal` = the length of the maximal invalid subpart to
// replace with one U+FFFD (>= 1) when invalid; `incomplete` = a valid prefix cut off by the end of the input.
size_t scan(std::string_view s, size_t i, size_t* maximal, bool* incomplete) {
  const auto c = static_cast<uint8_t>(s[i]);
  const int n = seqLen(c);
  *incomplete = false;
  if (n == 0) { *maximal = 1; return 0; }
  if (n == 1) return 1;
  size_t k = 1;
  while (static_cast<int>(k) < n) {
    if (i + k >= s.size()) { *maximal = k; *incomplete = true; return 0; }
    const auto b = static_cast<uint8_t>(s[i + k]);
    if (k == 1 ? !secondOk(c, b) : !cont(b)) { *maximal = k; return 0; }
    ++k;
  }
  return static_cast<size_t>(n);
}

const char kReplacement[] = "\xEF\xBF\xBD";

}  // namespace

std::string utf8Lossy(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    size_t maximal = 0;
    bool incomplete = false;
    const size_t n = scan(s, i, &maximal, &incomplete);
    if (n) {
      out.append(s.substr(i, n));
      i += n;
    } else {
      out.append(kReplacement);
      i += maximal;
    }
  }
  return out;
}

Expected<std::shared_ptr<const Tokenizer>> Tokenizer::load(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return Status::error("cannot open tokenizer " + path);
  const std::streamsize size = f.tellg();
  if (size < 0) return Status::error("cannot read tokenizer " + path);
  std::vector<uint8_t> bytes(static_cast<size_t>(size));
  f.seekg(0);
  if (!f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
    return Status::error("cannot read tokenizer " + path);
  return fromBytes(std::move(bytes));
}

Expected<std::shared_ptr<const Tokenizer>> Tokenizer::fromBytes(std::vector<uint8_t> bytes) {
  std::shared_ptr<Tokenizer> t(new Tokenizer());
  t->file_ = std::move(bytes);
  const uint8_t* p = t->file_.data();
  const size_t size = t->file_.size();
  if (size < 20 || std::memcmp(p, "LKTOK1\0\0", 8) != 0) return Status::error("not a lokinfer tokenizer file (.lktok v1)");
  t->flags_ = rd32(p + 8);
  const uint32_t nIds = rd32(p + 12), nMerges = rd32(p + 16);
  size_t off = 20;
  const size_t offBytes = (static_cast<size_t>(nIds) + 1) * 4;
  if (nIds == 0 || off + offBytes + nIds > size) return Status::error("tokenizer file truncated");
  t->offsets_ = reinterpret_cast<const uint32_t*>(p + off);  // 4-aligned: 20 + 4 k
  off += offBytes;
  t->kinds_.assign(p + off, p + off + nIds);
  off += nIds;
  off += (4 - off % 4) % 4;
  if (off + static_cast<size_t>(nMerges) * 12 > size) return Status::error("tokenizer file truncated (merges)");
  const uint8_t* mp = p + off;
  off += static_cast<size_t>(nMerges) * 12;
  t->blob_ = p + off;
  const size_t blobSize = size - off;
  if (t->offsets_[nIds] != blobSize) return Status::error("tokenizer file: byte blob size mismatch");
  for (uint32_t i = 0; i < nIds; ++i)
    if (t->offsets_[i] > t->offsets_[i + 1]) return Status::error("tokenizer file: bad offsets");
  t->merges_.reserve(nMerges);
  for (uint32_t r = 0; r < nMerges; ++r) {
    const uint32_t a = rd32(mp + 12 * r), b = rd32(mp + 12 * r + 4), m = rd32(mp + 12 * r + 8);
    if (a >= nIds || b >= nIds || m >= nIds) return Status::error("tokenizer file: merge id out of range");
    t->merges_.emplace((static_cast<uint64_t>(a) << 32) | b, r, static_cast<int32_t>(m));
  }
  std::fill(std::begin(t->byteToken_), std::end(t->byteToken_), -1);
  t->vocab_.reserve(nIds);
  for (uint32_t i = 0; i < nIds; ++i) {
    const uint8_t k = t->kinds_[i];
    std::string_view s(reinterpret_cast<const char*>(t->blob_ + t->offsets_[i]), t->offsets_[i + 1] - t->offsets_[i]);
    if (k == 4) {  // SPM byte-fallback row: its byte
      if (s.size() == 1) t->byteToken_[static_cast<uint8_t>(s[0])] = static_cast<int32_t>(i);
    } else if (k == 1) {
      if (s.size() == 1 && !(t->flags_ & kTokSpm)) t->byteToken_[static_cast<uint8_t>(s[0])] = static_cast<int32_t>(i);
      t->vocab_.emplace(s, static_cast<int32_t>(i));
    } else if ((k == 2 || k == 3) && !s.empty()) {
      t->added_.emplace_back(s, static_cast<int32_t>(i));
      t->addedFirst_[static_cast<uint8_t>(s[0])] = true;
    }
  }
  for (int b = 0; b < 256; ++b)
    if (t->byteToken_[b] < 0) return Status::error("tokenizer file: byte " + std::to_string(b) + " has no token");
  if (t->flags_ & kTokSpm) {
    // Exact pre-split points for SPM BPE (no pre-tokenizer: a segment is merged whole). Only merges create multi-char
    // tokens, so a boundary no merge result can span splits the segment without changing the result: between newline
    // and non-newline characters if no merge result mixes them; before a space that follows a character X if no merge
    // result contains "X " (Gemma 4: only "> </" does, so X = '>' keeps its space).
    bool mixNl = false;
    std::vector<std::string> glue;
    for (const auto& slot : t->merges_.slots) {
      if (slot.key == ~0ull) continue;
      const auto m = static_cast<uint32_t>(slot.merged);
      std::string_view s(reinterpret_cast<const char*>(t->blob_ + t->offsets_[m]), t->offsets_[m + 1] - t->offsets_[m]);
      const size_t nl = std::count(s.begin(), s.end(), '\n');
      if (nl > 0 && nl < s.size()) mixNl = true;
      for (size_t k = 1; k < s.size(); ++k) {
        if (s[k] != ' ' || s[k - 1] == ' ') continue;
        size_t c0 = k - 1;  // the start of the UTF-8 character before the space
        while (c0 > 0 && (static_cast<uint8_t>(s[c0]) & 0xC0) == 0x80) --c0;
        std::string x(s.substr(c0, k - c0));
        if (std::find(glue.begin(), glue.end(), x) == glue.end()) glue.push_back(std::move(x));
      }
    }
    for (int c = 0; c < 128; ++c) {
      const char ch = static_cast<char>(c);
      auto it = t->vocab_.find(std::string_view(&ch, 1));
      t->spmAscii_[c] = it == t->vocab_.end() ? -1 : it->second;
    }
    t->spmSplitNl_ = !mixNl;
    t->spmSplitSpace_ = glue.size() <= 8;  // a long list: the vocabulary joins words, no space split
    if (t->spmSplitSpace_) t->spmSpaceGlue_ = std::move(glue);
  }
  std::stable_sort(t->added_.begin(), t->added_.end(),
                   [](const auto& x, const auto& y) { return x.first.size() > y.first.size(); });
  return std::shared_ptr<const Tokenizer>(t);
}

int32_t Tokenizer::idOf(std::string_view piece) const {
  for (const auto& [content, id] : added_)
    if (content == piece) return id;
  auto it = vocab_.find(piece);
  return it == vocab_.end() ? -1 : it->second;
}

std::string_view Tokenizer::tokenBytes(int32_t id, bool skipSpecial) const {
  if (id < 0 || static_cast<size_t>(id) >= kinds_.size()) return {};
  const uint8_t k = kinds_[static_cast<size_t>(id)];
  if (k == 0 || (skipSpecial && k == 3)) return {};
  return {reinterpret_cast<const char*>(blob_ + offsets_[id]), offsets_[id + 1] - offsets_[id]};
}

std::string Tokenizer::decode(const int32_t* ids, size_t n, bool skipSpecial) const {
  std::string bytes;
  for (size_t i = 0; i < n; ++i) bytes.append(tokenBytes(ids[i], skipSpecial));
  return utf8Lossy(bytes);
}

std::string StreamDecoder::push(int32_t id) {
  pending_.append(tok_->tokenBytes(id, skip_));
  // emit everything up to an incomplete (but so far valid) sequence at the end
  size_t i = 0, keep = pending_.size();
  while (i < pending_.size()) {
    size_t maximal = 0;
    bool incomplete = false;
    const size_t n = scan(pending_, i, &maximal, &incomplete);
    if (incomplete) { keep = i; break; }
    i += n ? n : maximal;
  }
  std::string out = utf8Lossy(std::string_view(pending_).substr(0, keep));
  pending_.erase(0, keep);
  return out;
}

std::string StreamDecoder::flush(bool replacePartial) {
  std::string out = replacePartial ? utf8Lossy(pending_) : std::string();
  pending_.clear();
  return out;
}

}  // namespace lk::text
