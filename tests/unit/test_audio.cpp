// S2 (generic audio front end): C++ checks that also run on the iPhone. Streaming must equal batch bit for bit (the
// numerical comparisons against transformers / ffmpeg are in tests/python/test_audio_frontend.py).
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <cstring>
#include <random>

#include "lokinfer/audio/audio.h"
#include "lokinfer/text/json.h"

using namespace lk::audio;

namespace {

// Speech-like test signal: a few tones, noise, and a loud click late in the input (moves the whole-input max).
std::vector<float> signal(size_t n, int rate, size_t clickAt) {
  std::mt19937 g(7);
  std::normal_distribution<float> noise(0.f, 0.01f);
  std::vector<float> x(n);
  for (size_t i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) / rate;
    x[i] = static_cast<float>(0.2 * std::sin(2 * M_PI * 220 * t) + 0.1 * std::sin(2 * M_PI * 1375 * t) *
                                                                       std::sin(2 * M_PI * 1.5 * t)) +
           noise(g);
  }
  for (size_t i = clickAt; i < std::min(n, clickAt + 40); ++i) x[i] = 0.95f;
  return x;
}

bool same(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

}  // namespace

TEST_CASE("audio: streaming log-mel equals batch after every push", "[audio]") {
  auto ex = std::make_shared<const MelExtractor>(MelSpec{});
  const size_t n = 16000 * 7 + 123;
  const auto x = signal(n, 16000, 16000 * 6);
  const std::vector<std::vector<size_t>> patterns = {
      {16000}, {160}, {1}, {3200, 17, 8000, 401}, {5000, 1, 1, 1, 30000}, {n}};
  for (const auto& pat : patterns) {
    StreamingLogMel s(ex);
    size_t at = 0, k = 0;
    while (at < n) {
      const size_t m = std::min(pat[k++ % pat.size()], n - at);
      s.push(x.data() + at, m);
      at += m;
      // Check at sparse points for the 1-sample pattern (cost), every push otherwise.
      if (pat[0] == 1 && at % 4001 != 0 && at != n) continue;
      const Features a = s.features();
      const Features b = ex->extract(x.data(), at);
      INFO("pattern " << pat[0] << " at " << at);
      REQUIRE(a.frames == b.frames);
      REQUIRE(a.chunks == b.chunks);
      REQUIRE(same(a.data, b.data));
      CHECK(s.cachedFrames() <= a.frames);
    }
    CHECK(s.samples() == n);
  }
}

TEST_CASE("audio: streaming log-mel caches the stable rows and resets", "[audio]") {
  auto ex = std::make_shared<const MelExtractor>(MelSpec{});
  const auto x = signal(16000 * 3, 16000, 16000 * 2);
  StreamingLogMel s(ex);
  s.push(x.data(), x.size());
  (void)s.features();
  CHECK(s.cachedFrames() == ex->stableFrames(x.size()));
  CHECK(s.cachedFrames() > 0);
  CHECK(s.cachedFrames() < ex->frameCount(x.size()));  // the right-edge frames still wait for samples
  s.reset();
  CHECK(s.samples() == 0);
  CHECK(s.cachedFrames() == 0);
  s.push(x.data(), 16000);
  CHECK(same(s.features().data, ex->extract(x.data(), 16000).data));
}

TEST_CASE("audio: multi-threaded log-mel equals the single-thread path bit for bit", "[audio]") {
  auto ex = std::make_shared<MelExtractor>(AudioSpec::qwen3Asr().mel);
  for (size_t seconds : {size_t(25), size_t(61), size_t(130)}) {  // 25 s: 2..3 workers; 130 s: all cores
    const size_t n = 16000 * seconds + 123;
    const auto x = signal(n, 16000, n / 3);
    const auto one = ex->extract(x.data(), n, 1);
    for (int threads : {0, 2, 3, 8}) {
      INFO("seconds " << seconds << " threads " << threads);
      REQUIRE(same(ex->extract(x.data(), n, threads).data, one.data));
    }
  }
}

TEST_CASE("audio: streaming resampler equals one-shot for every push pattern", "[audio]") {
  for (int rate : {8000, 22050, 24000, 44100, 48000}) {
    auto r = Resampler::create(rate, 16000);
    REQUIRE(r.isOk());
    const size_t n = static_cast<size_t>(rate) * 3 + 77;
    const auto x = signal(n, rate, n / 2);
    const auto want = (*r)->process(x.data(), n);
    for (size_t step : {size_t(1), size_t(441), size_t(rate / 10), n}) {
      ResamplerStream s(*r);
      std::vector<float> got;
      for (size_t at = 0; at < n; at += step) s.push(x.data() + at, std::min(step, n - at), got);
      CHECK(s.inputSamples() == n);
      s.finish(got);
      INFO("rate " << rate << " step " << step);
      REQUIRE(same(got, want));
    }
  }
}

TEST_CASE("audio: AudioSpec JSON round trip and explicit errors", "[audio]") {
  const AudioSpec d = AudioSpec::qwen3Asr();
  auto back = AudioSpec::fromJson(d.toJson());
  REQUIRE(back.isOk());
  CHECK(lk::json::dump(back->toJson()) == lk::json::dump(d.toJson()));
  CHECK(back->mel.nMels == 128);
  CHECK(back->encoderWindowFrames == 800);

  auto v = lk::json::parse(R"({"mel": {"nmels": 80}})");
  REQUIRE(v.isOk());
  auto bad = AudioSpec::fromJson(*v);
  REQUIRE(!bad.isOk());
  CHECK_THAT(bad.status().message(), Catch::Matchers::ContainsSubstring("unknown key 'nmels'"));

  auto v2 = lk::json::parse(R"({"mel": {"n_mels": 80, "mel_scale": "htk"}, "tokens": "qwen3_asr"})");
  REQUIRE(v2.isOk());
  auto ok = AudioSpec::fromJson(*v2);
  REQUIRE(ok.isOk());
  CHECK(ok->mel.nMels == 80);
  CHECK(ok->mel.melScale == MelSpec::MelScale::Htk);
}

TEST_CASE("audio: token formula", "[audio]") {
  CHECK(qwenAudioTokens(1000) == 130);
  auto t = audioTokens("qwen3_asr", 1000);
  REQUIRE(t.isOk());
  CHECK(*t == 130);
  CHECK(!audioTokens("nope", 100).isOk());
}
