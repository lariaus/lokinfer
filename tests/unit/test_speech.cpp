// Phase 3 F1 (speech front end): C++ checks that also run on the iPhone (the numerical comparisons against torchaudio /
// transformers are in tests/python/test_speech_frontend.py).
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <cstring>

#include "lokinfer/speech/audio.h"

using namespace lk::speech;

namespace {

void put16(std::vector<uint8_t>& v, uint16_t x) { v.push_back(x & 0xFF), v.push_back(x >> 8); }
void put32(std::vector<uint8_t>& v, uint32_t x) {
  for (int i = 0; i < 4; ++i) v.push_back((x >> (8 * i)) & 0xFF);
}
void tag(std::vector<uint8_t>& v, const char* t) { v.insert(v.end(), t, t + 4); }

std::vector<uint8_t> wav16(int rate, int channels, const std::vector<int16_t>& s, uint16_t format = 1) {
  std::vector<uint8_t> v;
  tag(v, "RIFF"), put32(v, 0), tag(v, "WAVE");
  tag(v, "fmt "), put32(v, 16), put16(v, format), put16(v, channels), put32(v, rate),
      put32(v, rate * channels * 2), put16(v, channels * 2), put16(v, 16);
  tag(v, "FLLR"), put32(v, 3), v.insert(v.end(), {1, 2, 3, 0});  // unknown chunk, odd size + pad byte
  tag(v, "data"), put32(v, s.size() * 2);
  for (int16_t x : s) put16(v, static_cast<uint16_t>(x));
  const uint32_t riff = static_cast<uint32_t>(v.size() - 8);
  std::memcpy(v.data() + 4, &riff, 4);
  return v;
}

}  // namespace

TEST_CASE("speech: WAV 16-bit stereo with an unknown odd-size chunk", "[speech]") {
  auto b = wav16(48000, 2, {0, 16384, -32768, 32767});
  auto w = readWav(b.data(), b.size());
  REQUIRE(w.isOk());
  CHECK(w->rate == 48000);
  CHECK(w->channels == 2);
  REQUIRE(w->frames() == 2);
  CHECK(w->samples[1] == 0.5f);
  CHECK(w->samples[2] == -1.0f);
}

TEST_CASE("speech: WAV errors are explicit", "[speech]") {
  auto mulaw = wav16(8000, 1, {0}, 7);
  auto w = readWav(mulaw.data(), mulaw.size());
  REQUIRE_FALSE(w.isOk());
  CHECK_THAT(w.status().message(), Catch::Matchers::ContainsSubstring("convert it first"));
  const uint8_t junk[16] = {'F', 'O', 'R', 'M'};
  CHECK_FALSE(readWav(junk, sizeof junk).isOk());
}

TEST_CASE("speech: 16 kHz mono passes through, other rates resample to ceil(n * 16000 / rate)", "[speech]") {
  std::vector<float> x(48000, 0.25f);
  auto same = toModelInput(x.data(), 16000, 16000, 1);
  REQUIRE(same.isOk());
  CHECK(same->size() == 16000);
  auto r = toModelInput(x.data(), 48000, 48000, 1);
  REQUIRE(r.isOk());
  REQUIRE(r->size() == 16000);
  // unit DC gain inside (away from the zero-padded edges)
  CHECK(std::fabs((*r)[8000] - 0.25f) < 1e-4f);
  auto r441 = Resampler::create(44100, 16000);
  REQUIRE(r441.isOk());
  CHECK((*r441)->process(x.data(), 44100).size() == 16000);
}

TEST_CASE("speech: log-mel shape, short-input padding and the audio-token count", "[speech]") {
  MelExtractor ex{MelSpec{}};
  std::vector<float> x(4800, 0.01f);  // 0.3 s: padded to 0.5 s = 50 frames
  Features f = ex.extract(x.data(), x.size());
  CHECK(f.frames == 50);
  CHECK(f.chunks == 1);
  CHECK(f.data.size() == 128u * 100u);
  CHECK(f.data[99] == 0.0f);  // the time pad
  CHECK(qwenAudioTokens(50) == 7);
  CHECK(qwenAudioTokens(3000) == 390);
  CHECK(qwenAudioTokens(737) == 96);
}

TEST_CASE("speech: quiet-point split covers the input and respects the limit", "[speech]") {
  std::vector<float> x(16000 * 13, 0.5f);
  for (size_t i = 16000 * 5 + 300; i < 16000 * 5 + 500; ++i) x[i] = 0.0f;  // a quiet run near the 5 s boundary
  auto cuts = splitQuiet(x.data(), x.size(), 16000 * 5, 16000, 160);
  REQUIRE(cuts.front() == 0);
  REQUIRE(cuts.back() == x.size());
  CHECK(cuts[1] >= 16000 * 5 + 300);
  CHECK(cuts[1] < 16000 * 5 + 500);
  for (size_t i = 1; i + 1 < cuts.size(); ++i) CHECK(cuts[i + 1] - cuts[i] <= 16000 * 6);
}

// ---- text layer (F2) ---------------------------------------------------------------------------------------------

#include "lokinfer/speech/tokenizer.h"

namespace {

// A tiny .lktok: ids 0..255 = single bytes, 256 = "ab" (merge a + b), 257 = "<|eot|>" (added, special).
std::vector<uint8_t> tinyTokenizer() {
  std::vector<std::string> tok;
  for (int b = 0; b < 256; ++b) tok.push_back(std::string(1, static_cast<char>(b)));
  tok.push_back("ab");
  tok.push_back("<|eot|>");
  std::vector<uint8_t> v{'L', 'K', 'T', 'O', 'K', '1', 0, 0};
  put32(v, 3), put32(v, static_cast<uint32_t>(tok.size())), put32(v, 1);
  uint32_t off = 0;
  for (const auto& t : tok) put32(v, off), off += static_cast<uint32_t>(t.size());
  put32(v, off);
  for (size_t i = 0; i < tok.size(); ++i) v.push_back(i < 257 ? 1 : 3);
  while (v.size() % 4) v.push_back(0);
  put32(v, 'a'), put32(v, 'b'), put32(v, 256);
  for (const auto& t : tok) v.insert(v.end(), t.begin(), t.end());
  return v;
}

}  // namespace

TEST_CASE("speech: tokenizer decode, special skip, lossy UTF-8, streaming", "[speech]") {
  auto t = Tokenizer::fromBytes(tinyTokenizer());
  REQUIRE(t.isOk());
  CHECK((*t)->encode("abc") == std::vector<int32_t>{256, 'c'});
  CHECK((*t)->encode("x<|eot|>") == std::vector<int32_t>{'x', 257});
  CHECK((*t)->decode({256, 257, 'c'}) == "abc");
  CHECK((*t)->decode({256, 257}, false) == "ab<|eot|>");
  CHECK((*t)->decode({0xE2, 0x82}) == "\xEF\xBF\xBD");  // an incomplete sequence: one U+FFFD
  StreamDecoder d(*t);
  std::string s = d.push(0xE2);
  s += d.push(0x82);
  CHECK(s.empty());  // held back: still a valid prefix
  s += d.push(0xAC);
  CHECK(s == "\xE2\x82\xAC");  // the euro sign once complete
}

TEST_CASE("speech: transcription_only parsing and the repetition fix", "[speech]") {
  CHECK(transcriptionOnly("  language English<asr_text> hello  ") == "hello");
  CHECK(transcriptionOnly(" plain ") == "plain");
  CHECK(transcriptionOnly("\xE3\x80\x80") == "");  // U+3000 is whitespace
  CHECK(fixRepetitions(std::string(25, 'a') + "b") == "ab");
  std::string ha;
  for (int i = 0; i < 30; ++i) ha += "ha";
  CHECK(fixRepetitions(ha) == "ha");
  CHECK(fixRepetitions("no repeats here") == "no repeats here");
}
