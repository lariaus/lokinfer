// Text layer (phase 3 F2; docs/impl-notes/phase3-plan.md): byte-level BPE token ids <-> text, the same results as
// Hugging Face `tokenizers` + transformers' Qwen3-ASR decode, from lokinfer's compact tokenizer file (.lktok, written by
// lokinfer.speech.convert_tokenizer from tokenizer.json).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "lokinfer/ir/status.h"

namespace lk::speech {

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

  // text -> ids: added tokens matched literally first, then per segment NFC, the Qwen2 split, byte-level BPE.
  std::vector<int32_t> encode(std::string_view text) const;

  size_t size() const { return kinds_.size(); }
  bool isSpecial(int32_t id) const { return id >= 0 && static_cast<size_t>(id) < kinds_.size() && kinds_[id] == 3; }

 private:
  Tokenizer() = default;
  std::vector<uint8_t> file_;
  const uint32_t* offsets_ = nullptr;
  const uint8_t* blob_ = nullptr;
  std::vector<uint8_t> kinds_;  // 0 unused, 1 vocab, 2 added, 3 added + special
  uint32_t flags_ = 0;
  std::unordered_map<uint64_t, std::pair<uint32_t, int32_t>> merges_;  // (left << 32 | right) -> (rank, merged)
  std::unordered_map<std::string, int32_t> vocab_;                     // raw bytes -> id (encode)
  std::vector<std::pair<std::string, int32_t>> added_;                 // added tokens, longest first (encode)
  int32_t byteToken_[256] = {};                                        // single-byte tokens (encode)
  std::vector<int32_t> bpe(std::string_view piece) const;
};

// Incremental decode for streaming callbacks: push ids, get the text that is final so far (up to the last complete
// UTF-8 character); concatenating every push() and the final flush() equals Tokenizer::decode of all ids.
class StreamDecoder {
 public:
  StreamDecoder(std::shared_ptr<const Tokenizer> tok, bool skipSpecial = true) : tok_(std::move(tok)), skip_(skipSpecial) {}
  std::string push(int32_t id);
  std::string flush();

 private:
  std::shared_ptr<const Tokenizer> tok_;
  bool skip_;
  std::string pending_;  // bytes held back: an incomplete UTF-8 sequence at the end
};

// Rust's String::from_utf8_lossy: invalid sequences -> U+FFFD per maximal subpart.
std::string utf8Lossy(std::string_view bytes);

// transformers' Qwen3-ASR decode(return_format="transcription_only") after the tokenizer decode (_parse_single_output):
// strip, keep what follows "assistant\n", the repetition fix, keep what follows "<asr_text>", strip (Python
// str.strip() whitespace).
std::string transcriptionOnly(std::string_view text, bool fixRepetitions = true);
// qwen-asr's _detect_and_fix_repetitions(text, threshold) on Unicode code points: a character repeated more than
// `threshold` times -> once; then a pattern of 1..20 characters repeated >= threshold times -> once (and the rest of
// the text processed again).
std::string fixRepetitions(std::string_view text, int threshold = 20);

}  // namespace lk::speech

namespace lk::speech {
// tokenizer.json (HF `tokenizers`, byte-level BPE + NFC + the Qwen2 split) -> the .lktok bytes, identical to
// python/lokinfer/speech/tokenizer_data.py's output (the C++ model cache, phase 3 F7).
Expected<std::vector<uint8_t>> convertTokenizerJson(const std::string& path);
}  // namespace lk::speech
