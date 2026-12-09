// S9: the speech-to-text C API (include/lokinfer/c/stt.h) end to end on the exported Qwen3-ASR folder: errors are
// reported through lk_stt_last_error, a stream over a synthetic signal runs its updates and finishes, misuse fails.
// The transcripts themselves are checked against the goldens by the Python tests (test_speech_streaming.py).
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "lokinfer/c/stt.h"

namespace {
std::string modelDir() {
  const char* home = std::getenv("HOME");
  return std::string(home ? home : "") + "/.cache/lokinfer/models/qwen3-asr-1.7b";
}
}  // namespace

TEST_CASE("C API: load errors are reported", "[capi]") {
  CHECK(lk_stt_load(nullptr, nullptr, 1, 0) == nullptr);
  CHECK(std::string(lk_stt_last_error()).find("no model") != std::string::npos);
  CHECK(lk_stt_load("/nonexistent/folder/x", nullptr, 1, 0) == nullptr);
  CHECK(std::string(lk_stt_last_error()).size() > 0);
  CHECK(lk_stt_stream_new(nullptr, nullptr) == nullptr);
  CHECK(lk_stt_stream_push(nullptr, nullptr, 0, 16000, 1) == -1);
  lk_stt_update u = lk_stt_stream_latest(nullptr);
  CHECK(std::string(u.text).empty());
}

TEST_CASE("C API: a stream runs its updates and finishes", "[capi][model]") {
  if (!std::filesystem::exists(modelDir() + "/manifest.json")) SKIP("no Qwen3-ASR model folder");
  lk_stt* stt = lk_stt_load(modelDir().c_str(), nullptr, 1, 0);
  REQUIRE(stt != nullptr);
  // 5.3 s of a quiet tone at 48 kHz stereo (resampled + downmixed by the stream): 2 full 2 s updates + the tail
  const int rate = 48000, frames = static_cast<int>(5.3 * rate);
  std::vector<float> pcm(static_cast<size_t>(frames) * 2);
  for (int i = 0; i < frames; ++i)
    pcm[2 * i] = pcm[2 * i + 1] = 0.05f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / rate);
  lk_stt_stream_options o{2.0, -1, -1, "English", nullptr};
  lk_stt_stream* s = lk_stt_stream_new(stt, &o);
  REQUIRE(s != nullptr);
  int updates = 0;
  for (int at = 0; at < frames; at += rate / 10) {  // 100 ms pushes
    const int n = std::min(rate / 10, frames - at);
    const int r = lk_stt_stream_push(s, pcm.data() + 2 * static_cast<size_t>(at), static_cast<size_t>(n), rate, 2);
    REQUIRE(r >= 0);
    updates += r;
  }
  CHECK(updates == 2);
  CHECK(lk_stt_stream_latest(s).final == 0);
  CHECK(lk_stt_stream_latest(s).audio_seconds == 4.0);
  CHECK(lk_stt_stream_finish(s) == 1);
  const lk_stt_update u = lk_stt_stream_latest(s);
  CHECK(u.final == 1);
  CHECK(u.update_ms > 0);
  CHECK(std::string(u.text) == std::string(u.stable_text) + u.volatile_text);
  CHECK(lk_stt_stream_finish(s) == 0);                          // finished: nothing pending
  CHECK(lk_stt_stream_push(s, pcm.data(), 10, rate, 2) == -1);  // push after finish
  CHECK(std::string(lk_stt_last_error()).find("finish") != std::string::npos);
  lk_stt_stream_free(s);
  // offline on the same model
  CHECK(lk_stt_transcribe(stt, pcm.data(), static_cast<size_t>(frames), rate, 2, "English", nullptr) != nullptr);
  lk_stt_free(stt);
}
