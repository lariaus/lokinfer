// speech-to-text: audio file (WAV) or raw float32 PCM in, text out (phase 3 F5; docs/impl-notes/phase3-plan.md).
// Superseded by lokinfer-transcribe (S4: any audio format, language auto, verbose_json, --stats-json); kept one release.
//
//   speech-to-text [options] FILE.wav [FILE2.wav ...]
//   speech-to-text --raw-f32 --rate 48000 --channels 2 - < audio.f32
//
// Text on stdout (one line per input), logs and --timings on stderr. Other formats: convert first, e.g.
// `afconvert -f WAVE -d LEI16@16000 in.m4a out.wav` or `ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav`.
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "lokinfer/speech/audio.h"
#include "lokinfer/speech/model_store.h"
#include "lokinfer/speech/speech_to_text.h"

using namespace lk::speech;

namespace {

const char* kUsage = R"(usage: speech-to-text [options] INPUT...
  INPUT                    a WAV file (PCM 8/16/24/32-bit or float, any rate / channels), or - for stdin
  --input FILE             same as a positional INPUT
  --raw-f32                inputs are raw interleaved float32 little-endian PCM (needs --rate, --channels)
  --rate HZ, --channels N  for --raw-f32
  --model NAME|DIR         a model name (default qwen3-asr-1.7b: built on first use from the pinned Hugging Face
                           checkpoint, reusing the HF cache, else downloading ~4 GB), or a model folder path
  --cache-dir DIR          where models are kept (default ~/.cache/lokinfer)
  --offline                never download (the checkpoint must be in the Hugging Face cache, or the model built)
  --download-only          build / download the model, then exit
  --device auto|gpu|cpu    (default auto: the GPU)
  --language NAME          English (the only one in this version)
  --context TEXT           extra system prompt: names, domain words (the reference's `prompt`)
  --max-new-tokens N       per pass (default 128 + 8 * seconds)
  --max-pass-seconds S     split longer audio at quiet points (default: only beyond the device's capacity)
  --no-fix-repetitions     skip the reference's repetition clean-up
  --format txt|json        txt: one line per input; json: text, passes, timings
  --output FILE            write the result there instead of stdout
  --timings                stage breakdown and real-time factor on stderr
  --progress               tokens per pass on stderr while decoding
  --quiet                  no load / progress messages
  -h, --help
)";

int die(const std::string& msg) {
  std::fprintf(stderr, "speech-to-text: %s\n", msg.c_str());
  return 1;
}

std::string jsonEscape(const std::string& s) {
  std::string o;
  for (unsigned char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof b, "\\u%04x", c);
          o += b;
        } else {
          o += static_cast<char>(c);
        }
    }
  }
  return o;
}

bool readAll(const std::string& path, std::vector<uint8_t>& out) {
  if (path == "-") {
    uint8_t buf[1 << 16];
    ssize_t n;
    while ((n = ::read(0, buf, sizeof buf)) > 0) out.insert(out.end(), buf, buf + n);
    return n == 0;
  }
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  return true;
}

bool isPath(const std::string& m) {
  std::error_code ec;
  return m.find('/') != std::string::npos || std::filesystem::is_directory(m, ec);
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> inputs;
  std::string model = "qwen3-asr-1.7b", device = "auto", format = "txt", output;
  bool raw = false, timings = false, progress = false, quiet = false, downloadOnly = false;
  StoreOptions store;
  int rate = 0, channels = 0;
  TranscribeOptions opts;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) { std::fprintf(stderr, "speech-to-text: %s needs a value\n", a.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (a == "-h" || a == "--help") { std::fputs(kUsage, stdout); return 0; }
    else if (a == "--input") inputs.push_back(next());
    else if (a == "--raw-f32") raw = true;
    else if (a == "--rate") rate = std::atoi(next());
    else if (a == "--channels") channels = std::atoi(next());
    else if (a == "--model") model = next();
    else if (a == "--cache-dir") store.cacheDir = next();
    else if (a == "--offline") store.offline = true;
    else if (a == "--download-only") downloadOnly = true;
    else if (a == "--device") device = next();
    else if (a == "--language") opts.language = next();
    else if (a == "--context") opts.context = next();
    else if (a == "--max-new-tokens") opts.maxNewTokens = std::atoi(next());
    else if (a == "--max-pass-seconds") opts.maxPassSeconds = std::atof(next());
    else if (a == "--no-fix-repetitions") opts.fixRepetitions = false;
    else if (a == "--format") format = next();
    else if (a == "--output") output = next();
    else if (a == "--timings") timings = true;
    else if (a == "--progress") progress = true;
    else if (a == "--quiet") quiet = true;
    else if (a.size() > 1 && a[0] == '-' && a != "-") { std::fprintf(stderr, "speech-to-text: unknown option %s\n%s", a.c_str(), kUsage); return 2; }
    else inputs.push_back(a);
  }
  if (inputs.empty() && !downloadOnly) { std::fputs(kUsage, stderr); return 2; }
  if (format != "txt" && format != "json") return die("--format must be txt or json");
  if (raw && (rate <= 0 || channels <= 0)) return die("--raw-f32 needs --rate and --channels");
  if (device != "auto" && device != "gpu" && device != "cpu") return die("--device must be auto, gpu or cpu");

  LoadOptions lo;
  lo.device = device == "gpu" ? Device::Gpu : device == "cpu" ? Device::Cpu : Device::Auto;
  const auto t0 = std::chrono::steady_clock::now();
  std::string dir = model;
  if (!isPath(model)) {
    if (!quiet)
      store.onProgress = [last = std::string()](const StoreProgress& p) mutable {
        if (p.stage != last) std::fprintf(stderr, "%s%s\n", last.empty() ? "" : "\n", p.stage.c_str()), last = p.stage;
        std::fprintf(stderr, "\r%s: %llu / %llu", p.stage.c_str(), static_cast<unsigned long long>(p.done),
                     static_cast<unsigned long long>(p.total));
      };
    auto d = ModelStore::ensure(model, store);
    if (!quiet && store.onProgress) std::fputc('\n', stderr);
    if (!d) return die(d.status().message());
    dir = *d;
  }
  if (downloadOnly) {
    std::printf("%s\n", dir.c_str());
    return 0;
  }
  auto stt = SpeechToText::load(dir, lo);
  if (!stt) return die(stt.status().message());
  const double loadMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (!quiet) std::fprintf(stderr, "loaded %s (%s) in %.0f ms\n", dir.c_str(), (*stt)->usesGpu() ? "gpu" : "cpu", loadMs);
  if (progress)
    opts.onProgress = [](const Progress& p) {
      std::fprintf(stderr, "\rpass %d/%d: %d tokens", p.pass + 1, p.passes, p.tokens);
      return true;
    };

  std::string out = format == "json" ? "[" : "";
  int failures = 0;
  for (size_t k = 0; k < inputs.size(); ++k) {
    const std::string& in = inputs[k];
    std::vector<uint8_t> bytes;
    if (!readAll(in, bytes)) { failures += die("cannot read " + in); continue; }
    Wav w;
    if (raw) {
      w.rate = rate, w.channels = channels;
      w.samples.resize(bytes.size() / 4 / static_cast<size_t>(channels) * static_cast<size_t>(channels));
      std::memcpy(w.samples.data(), bytes.data(), w.samples.size() * 4);
    } else {
      auto r = readWav(bytes.data(), bytes.size());
      if (!r) { failures += die(in + ": " + r.status().message()); continue; }
      w = r.take();
    }
    auto t = (*stt)->transcribe(w.samples.data(), w.frames(), w.rate, w.channels, opts);
    if (progress) std::fputc('\n', stderr);
    if (!t) { failures += die(in + ": " + t.status().message()); continue; }
    const double seconds = static_cast<double>(w.frames()) / w.rate;
    if (timings) {
      const Timings& m = t->timings;
      std::fprintf(stderr,
                   "%s: %.2f s audio, %zu pass(es): front end %.1f ms, encoder %.1f ms, prefill %.1f ms, decode %.1f ms "
                   "(%d steps, %.2f ms/step), total %.1f ms, RTF %.4f (%.1fx real time)\n",
                   in.c_str(), seconds, t->passes.size(), m.frontEnd, m.encoder, m.prefill, m.decode, m.decodeSteps,
                   m.decodeSteps ? m.decode / m.decodeSteps : 0.0, m.total, m.total / 1000.0 / seconds,
                   seconds * 1000.0 / m.total);
    }
    if (t->truncated && !quiet) std::fprintf(stderr, "%s: warning: a pass hit max_new_tokens (text may be cut)\n", in.c_str());
    if (format == "txt") {
      out += t->text + "\n";
    } else {
      char num[256];
      out += std::string(k ? "," : "") + "\n {\"input\": \"" + jsonEscape(in) + "\", \"text\": \"" + jsonEscape(t->text) + "\"";
      std::snprintf(num, sizeof num, ", \"seconds\": %.3f, \"truncated\": %s, \"timings_ms\": {\"front_end\": %.3f, "
                    "\"encoder\": %.3f, \"prefill\": %.3f, \"decode\": %.3f, \"decode_steps\": %d, \"total\": %.3f}",
                    seconds, t->truncated ? "true" : "false", t->timings.frontEnd, t->timings.encoder,
                    t->timings.prefill, t->timings.decode, t->timings.decodeSteps, t->timings.total);
      out += num;
      out += ", \"passes\": [";
      for (size_t p = 0; p < t->passes.size(); ++p) {
        const Pass& ps = t->passes[p];
        std::snprintf(num, sizeof num, "%s{\"start\": %.3f, \"seconds\": %.3f, \"prompt_tokens\": %d, \"generated\": %d, ",
                      p ? ", " : "", ps.startSeconds, ps.seconds, ps.promptTokens, ps.generated);
        out += std::string(num) + "\"stop\": \"" + ps.stop + "\", \"text\": \"" + jsonEscape(ps.text) + "\"}";
      }
      out += "]}";
    }
  }
  if (format == "json") out += "\n]\n";
  if (output.empty()) {
    std::fwrite(out.data(), 1, out.size(), stdout);
  } else {
    std::ofstream f(output, std::ios::binary);
    if (!f) return die("cannot write " + output);
    f << out;
  }
  return failures ? 1 : 0;
}
