// Text layer: byte-level BPE token ids <-> text, the same results as Hugging Face `tokenizers` (+ transformers'
// decode), from lokinfer's compact tokenizer file (.lktok, written by lokinfer.text.convert_tokenizer or
// convertTokenizerJson from tokenizer.json). Started for Qwen3-ASR (phase 3 F2, then lk::speech), generalized for the
// E2E text pipeline (docs/impl-notes/llama3-e2e-plan.md; details: docs/how-to-port-transformer-model-details.md
// "The Tokenizer").
//
// Supported tokenizer.json families (anything else is a conversion error that names the field):
//   - model BPE, byte-level (ByteLevel pre-tokenizer + decoder), no byte_fallback / dropout; ignore_merges on or off;
//   - normalizer NFC (Qwen) or none (Llama 3, GLM-4, gpt-oss);
//   - Split pre-tokenizer with the Qwen2 regex (\p{N}: single digits) or the Llama 3 regex (\p{N}{1,3});
//   - or SentencePiece-style BPE (Gemma 4): byte_fallback, normalizer Replace(" " -> U+2581), decoder Replace +
//     ByteFallback + Fuse. Decode concatenates bytes then replaces invalid UTF-8 like from_utf8_lossy; HF's ByteFallback
//     gives one U+FFFD per byte of an invalid byte-fallback run instead (only invalid sequences differ).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "lokinfer/ir/status.h"

namespace lk::text {

// .lktok header flags.
enum TokenizerFlags : uint32_t {
  kTokNfc = 1u << 0,           // NFC normalizer
  kTokQwen2Split = 1u << 1,    // the Qwen2-family split regex (set for every supported file)
  kTokDigits3 = 1u << 2,       // \p{N}{1,3} instead of \p{N} (Llama 3, GLM-4)
  kTokIgnoreMerges = 1u << 3,  // a pre-token that is a vocabulary row is emitted as is, before any merge
  // SentencePiece-style BPE (Gemma 4): no pre-split, BPE from the characters of each whole segment (U+2581 read as a
  // space: entries are stored decoded), a character without a vocabulary row -> its byte-fallback rows (kind 4)
  kTokSpm = 1u << 4,
  // Qwen3.5 / 3.8: the Qwen2 split with combining marks counted as letters ([\p{L}\p{M}]+ runs, and no \p{M} in the
  // punctuation run)
  kTokMarks = 1u << 5,
  // Mistral tekken-num3 (Mistral 5 Nano, GGUF tokenizer.ggml.pre): case-split words
  // [^\r\n\p{L}\p{N}]?[Lu Lt Lm Lo M]*[Ll Lm Lo M]+ | [^\r\n\p{L}\p{N}]?[Lu Lt Lm Lo M]+[Ll Lm Lo M]*, digits in
  // right-aligned groups of 3, ' '?[^\s\p{L}\p{N}]+[\r\n/]*, no contractions
  kTokTekkenNum3 = 1u << 6,
};

class Tokenizer {
 public:
  static Expected<std::shared_ptr<const Tokenizer>> load(const std::string& path);
  static Expected<std::shared_ptr<const Tokenizer>> fromBytes(std::vector<uint8_t> bytes);

  // ids -> UTF-8 text: the tokens' bytes concatenated (ByteLevel decoder), invalid UTF-8 replaced with U+FFFD per
  // maximal invalid subpart (Rust's String::from_utf8_lossy, as `tokenizers` does). Ids with no token (e.g. the padded
  // logits rows past the vocabulary) are skipped; special added tokens too when skipSpecial.
  std::string decode(const int32_t* ids, size_t n, bool skipSpecial = true) const;
  std::string decode(const std::vector<int32_t>& ids, bool skipSpecial = true) const {
    return decode(ids.data(), ids.size(), skipSpecial);
  }
  // The raw bytes of one id ("" for none / skipped special).
  std::string_view tokenBytes(int32_t id, bool skipSpecial = true) const;

  // text -> ids (HF `tokenizer(text, add_special_tokens=False)`): added tokens matched literally first (longest
  // first), then per segment the normalizer, the split, byte-level BPE. allowSpecial = false: special added tokens are
  // plain text (HF split_special_tokens=True; chat mode encodes user text this way, details doc "Special-token
  // injection policy"); non-special added tokens still match.
  std::vector<int32_t> encode(std::string_view text, bool allowSpecial = true) const;
  void encodeAppend(std::string_view text, bool allowSpecial, std::vector<int32_t>& out) const;
  // Chat-mode user text (transformers' apply_chat_template(sanitize_control_tokens=True)): every special-token string
  // in the text is plain text *and its own segment* (the text is split there and each piece encoded separately, so
  // " <|" cannot merge across the boundary). Differs from allowSpecial = false, which merges through (HF
  // split_special_tokens).
  void encodeUserTextAppend(std::string_view text, std::vector<int32_t>& out) const;
  // Whether `text` contains a special added token's string (then encodeUserTextAppend differs from encodeAppend).
  bool containsSpecialText(std::string_view text) const;

  size_t size() const { return kinds_.size(); }
  uint32_t flags() const { return flags_; }
  bool isSpecial(int32_t id) const { return id >= 0 && static_cast<size_t>(id) < kinds_.size() && kinds_[id] == 3; }
  bool isAdded(int32_t id) const { return id >= 0 && static_cast<size_t>(id) < kinds_.size() && (kinds_[id] == 2 || kinds_[id] == 3); }
  // The id whose bytes are exactly `piece` (vocabulary row or added token), -1 if none.
  int32_t idOf(std::string_view piece) const;

 private:
  Tokenizer() = default;
  std::vector<uint8_t> file_;
  const uint32_t* offsets_ = nullptr;
  const uint8_t* blob_ = nullptr;
  std::vector<uint8_t> kinds_;  // 0 unused, 1 vocab, 2 added, 3 added + special, 4 byte-fallback row (SPM)
  uint32_t flags_ = 0;
  // (left << 32 | right) -> (rank, merged): an open-addressing table (linear probing, load <= 1/2; S3 of the server
  // work: the BPE merge loop is one lookup per adjacent pair, 2-3x faster than std::unordered_map's node chasing).
  struct MergeTable {
    struct Slot {
      uint64_t key = ~0ull;  // ~0: empty (ids are < 2^31, so no real key is ~0)
      uint32_t rank = 0;
      int32_t merged = -1;
    };
    std::vector<Slot> slots;
    uint64_t mask = 0;
    int shift = 64;
    size_t size = 0;
    void reserve(size_t n);
    // Inserts unless the key is present (the first insert wins, like unordered_map::emplace).
    void emplace(uint64_t key, uint32_t rank, int32_t merged);
    const Slot* find(uint64_t key) const {
      if (slots.empty()) return nullptr;
      for (uint64_t i = (key * 0x9E3779B97F4A7C15ull) >> shift;; i = (i + 1) & mask) {
        const Slot& s = slots[i];
        if (s.key == key) return &s;
        if (s.key == ~0ull) return nullptr;
      }
    }
  };
  MergeTable merges_;
  // SPM BPE exact pre-split (computed at load from the merge results, see fromBytes): split between newline and
  // non-newline characters / before a space that follows a character not in spmSpaceGlue_.
  bool spmSplitNl_ = false, spmSplitSpace_ = false;
  std::vector<std::string> spmSpaceGlue_;
  int32_t spmAscii_[128] = {};  // SPM: the vocabulary row of each ASCII character (-1: byte fallback)
  std::unordered_map<std::string_view, int32_t> vocab_;                // raw bytes (views into file_) -> id
  std::vector<std::pair<std::string_view, int32_t>> added_;            // added tokens, longest first
  bool addedFirst_[256] = {};                                          // first bytes of added tokens (prefilter)
  int32_t byteToken_[256] = {};                                        // single-byte tokens (SPM: the <0xHH> rows)
  void bpe(std::string_view piece, std::vector<int32_t>& out) const;
  void bpeSpm(std::string_view seg, std::vector<int32_t>& out) const;
  void mergeSymbols(std::vector<int32_t>& ids, std::vector<int32_t>& out) const;
  void encodeSegment(std::string_view seg, std::vector<int32_t>& out) const;
  void encodeImpl(std::string_view text, int specialMode, std::vector<int32_t>& out) const;  // 0 parse, 1 text, 2 isolate
};

// Incremental decode for streaming callbacks: push ids, get the text that is final so far (up to the last complete
// UTF-8 character); concatenating every push() and the final flush() equals Tokenizer::decode of all ids (the
// "parity" end-of-stream policy; flush(false) drops an incomplete trailing character instead: the chat policy).
class StreamDecoder {
 public:
  StreamDecoder(std::shared_ptr<const Tokenizer> tok, bool skipSpecial = true) : tok_(std::move(tok)), skip_(skipSpecial) {}
  std::string push(int32_t id);
  std::string flush(bool replacePartial = true);
  size_t pendingBytes() const { return pending_.size(); }

 private:
  std::shared_ptr<const Tokenizer> tok_;
  bool skip_;
  std::string pending_;  // bytes held back: an incomplete UTF-8 sequence at the end
};

// Rust's String::from_utf8_lossy: invalid sequences -> U+FFFD per maximal subpart.
std::string utf8Lossy(std::string_view bytes);

// tokenizer.json (+ the tokenizer_config.json next to it, for added tokens declared only there) -> the .lktok bytes,
// identical to python/lokinfer/text/tokenizer_data.py's output.
Expected<std::vector<uint8_t>> convertTokenizerJson(const std::string& path);

}  // namespace lk::text
