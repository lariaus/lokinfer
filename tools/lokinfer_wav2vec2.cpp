// lokinfer-wav2vec2: audio chunks in, wav2vec2 CTC log-probs out (docs/models/wav2vec2.md). One model load, any number
// of chunks (a long recording = a manifest of <= 30 s windows), one JSON line per chunk on stdout.
//
//   lokinfer-wav2vec2 [--model DIR] [--out DIR] [--logits] AUDIO...
//   lokinfer-wav2vec2 [--model DIR] [--out DIR] --manifest FILE      (lines: "PATH [START_S END_S]", # comments)
//   lokinfer-wav2vec2 --bench K AUDIO                                (cold load, warm median / p95, peak memory)
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "lokinfer/audio/audio.h"
#include "lokinfer/speech/wav2vec2.h"

using namespace lk;
using Clock = std::chrono::steady_clock;

namespace {

const char* kUsage = R"(usage: lokinfer-wav2vec2 [options] AUDIO... | --manifest FILE
  AUDIO              an audio file (WAV, m4a, mp3, ...: any rate / channels; downmixed + resampled to 16 kHz mono,
                     then put on the PCM16 grid); the whole file is one chunk (<= 30 s)
  --manifest FILE    one chunk per line: PATH [START_S END_S] (seconds in the file; # starts a comment)
  --model DIR        the package folder (default ~/.cache/lokinfer/models/wav2vec2-base-960h,
                     made by models/wav2vec2/export.py)
  --out DIR          write NNNNN.logprobs.npy (f32 [frames, 32]) per chunk there
  --logits           also write NNNNN.logits.npy
  --bench K          time K warm calls per chunk after one untimed call (adds ms_median / ms_p95)
  -h, --help
Each chunk prints one JSON line: index, file, start, end, samples, frames, ms, text (greedy CTC), npy paths.
A chunk outside 400 samples .. 30 s prints an "error" line (never split here); the exit code is then 1.)";

double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

std::string esc(const std::string& s) {
  std::string o;
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += char(c); }
    else if (c == '\n') o += "\\n";
    else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
    else o += char(c);
  }
  return o;
}

bool writeNpy(const std::string& path, const std::vector<float>& data, int64_t rows, int64_t cols) {
  std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(rows) + ", " +
                    std::to_string(cols) + "), }";
  while ((10 + hdr.size() + 1) % 64) hdr += ' ';
  hdr += '\n';
  std::ofstream f(path, std::ios::binary);
  const unsigned char magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
  f.write(reinterpret_cast<const char*>(magic), 8);
  const uint16_t len = static_cast<uint16_t>(hdr.size());
  f.put(char(len & 0xff));
  f.put(char(len >> 8));
  f << hdr;
  f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
  return bool(f);
}

struct Chunk {
  std::string file;
  double start = -1, end = -1;  // seconds; < 0 = the whole file
};

// The decoded file, kept while consecutive chunks read the same one.
struct AudioCache {
  std::string path;
  std::vector<float> pcm;  // 16 kHz mono, PCM16 grid
  Status load(const std::string& p) {
    if (p == path) return Status::ok();
    auto wav = audio::readAudioFile(p);
    if (!wav) return wav.status();
    const size_t frames = wav->samples.size() / std::max(1, wav->channels);
    auto mono = audio::toModelInput(wav->samples.data(), frames, wav->rate, wav->channels);
    if (!mono) return mono.status();
    pcm = std::move(*mono);
    for (float& x : pcm) x = std::clamp(std::nearbyint(x * 32768.0f), -32768.0f, 32767.0f) / 32768.0f;
    path = p;
    return Status::ok();
  }
};

double peakMiB() {
  rusage u{};
  getrusage(RUSAGE_SELF, &u);
  return double(u.ru_maxrss) / (1024.0 * 1024.0);  // bytes on macOS
}

}  // namespace

int main(int argc, char** argv) {
  std::string modelDir = speech::Wav2Vec2Ctc::defaultDir(), outDir, manifest;
  bool logits = false;
  int bench = 0;
  std::vector<Chunk> chunks;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "lokinfer-wav2vec2: %s needs a value\n", a.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (a == "-h" || a == "--help") { std::puts(kUsage); return 0; }
    else if (a == "--model") modelDir = next();
    else if (a == "--out") outDir = next();
    else if (a == "--manifest") manifest = next();
    else if (a == "--logits") logits = true;
    else if (a == "--bench") bench = std::max(0, std::atoi(next().c_str()));
    else if (!a.empty() && a[0] == '-') { std::fprintf(stderr, "lokinfer-wav2vec2: unknown option %s\n%s\n", a.c_str(), kUsage); return 2; }
    else chunks.push_back({a});
  }
  if (!manifest.empty()) {
    std::ifstream f(manifest);
    if (!f) { std::fprintf(stderr, "lokinfer-wav2vec2: cannot read %s\n", manifest.c_str()); return 2; }
    const std::string base = std::filesystem::path(manifest).parent_path().string();
    for (std::string line; std::getline(f, line);) {
      if (auto h = line.find('#'); h != std::string::npos) line.resize(h);
      std::istringstream ss(line);
      Chunk c;
      if (!(ss >> c.file)) continue;
      if (ss >> c.start) {
        if (!(ss >> c.end) || c.end < c.start || c.start < 0) {
          std::fprintf(stderr, "lokinfer-wav2vec2: bad manifest line: %s\n", line.c_str());
          return 2;
        }
      } else {
        c.start = -1;
      }
      if (std::filesystem::path(c.file).is_relative() && !base.empty()) c.file = base + "/" + c.file;
      chunks.push_back(c);
    }
  }
  if (chunks.empty()) { std::fprintf(stderr, "%s\n", kUsage); return 2; }
  if (!outDir.empty()) std::filesystem::create_directories(outDir);

  const auto t0 = Clock::now();
  auto model = speech::Wav2Vec2Ctc::load(modelDir);
  if (!model) { std::fprintf(stderr, "lokinfer-wav2vec2: %s\n", model.status().message().c_str()); return 1; }
  const double loadMs = ms(t0, Clock::now());
  std::fprintf(stderr, "lokinfer-wav2vec2: model loaded in %.0f ms\n", loadMs);
  const auto& m = **model;

  AudioCache cache;
  int failed = 0;
  double firstMs = -1;
  for (size_t k = 0; k < chunks.size(); ++k) {
    const Chunk& c = chunks[k];
    std::string head = "{\"index\": " + std::to_string(k) + ", \"file\": \"" + esc(c.file) + "\"";
    auto fail = [&](const std::string& msg) {
      std::printf("%s, \"error\": \"%s\"}\n", head.c_str(), esc(msg).c_str());
      std::fflush(stdout);
      ++failed;
    };
    if (Status s = cache.load(c.file); !s.ok()) { fail(s.message()); continue; }
    size_t b = 0, e = cache.pcm.size();
    if (c.start >= 0) {
      b = std::min(e, static_cast<size_t>(std::llround(c.start * 16000)));
      e = std::min(e, static_cast<size_t>(std::llround(c.end * 16000)));
      char buf[96];
      std::snprintf(buf, sizeof buf, ", \"start\": %.3f, \"end\": %.3f", c.start, c.end);
      head += buf;
    }
    const auto t1 = Clock::now();
    auto r = m.run(cache.pcm.data() + b, e - b);
    const double callMs = ms(t1, Clock::now());
    if (!r) { fail(r.status().message()); continue; }
    if (firstMs < 0) firstMs = callMs;
    char buf[160];
    std::snprintf(buf, sizeof buf, ", \"samples\": %zu, \"frames\": %lld, \"ms\": %.2f", e - b, (long long)r->frames, callMs);
    std::string line = head + buf;
    if (bench > 0) {
      std::vector<double> t;
      for (int i = 0; i < bench; ++i) {
        const auto ta = Clock::now();
        auto rr = m.run(cache.pcm.data() + b, e - b);
        t.push_back(ms(ta, Clock::now()));
        if (!rr) { fail(rr.status().message()); break; }
      }
      std::sort(t.begin(), t.end());
      std::snprintf(buf, sizeof buf, ", \"ms_median\": %.3f, \"ms_p95\": %.3f", t[t.size() / 2],
                    t[std::min(t.size() - 1, static_cast<size_t>(std::ceil(0.95 * t.size())) - 1)]);
      line += buf;
    }
    line += ", \"text\": \"" + esc(speech::ctcGreedy(*r, m.vocab(), m.blank())) + "\"";
    if (!outDir.empty()) {
      char name[32];
      std::snprintf(name, sizeof name, "%05zu", k);
      const std::string lp = outDir + "/" + name + ".logprobs.npy";
      if (!writeNpy(lp, r->logProbs, r->frames, 32)) { fail("cannot write " + lp); continue; }
      line += ", \"logprobs\": \"" + esc(lp) + "\"";
      if (logits) {
        const std::string lg = outDir + "/" + name + ".logits.npy";
        if (!writeNpy(lg, r->logits, r->frames, 32)) { fail("cannot write " + lg); continue; }
        line += ", \"logits\": \"" + esc(lg) + "\"";
      }
    }
    std::printf("%s}\n", line.c_str());
    std::fflush(stdout);
  }
  std::fprintf(stderr, "lokinfer-wav2vec2: %zu chunks (%d failed); load %.0f ms, first call %.1f ms, peak RSS %.0f MiB\n",
               chunks.size(), failed, loadMs, firstMs, peakMiB());
  return failed ? 1 : 0;
}
