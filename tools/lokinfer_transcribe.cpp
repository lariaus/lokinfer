// lokinfer-transcribe: audio in (any format the platform decodes), text out (AppDev Qwen-ASR E2E, step S4;
// conventions researched in docs/impl-notes/research-asr-e2e/s4-transcribe-cli.md: whisper-cli, OpenAI
// transcriptions, mlx-qwen3-asr, llama-bench).
//
//   lokinfer-transcribe [options] FILE [FILE ...]
//   lokinfer-transcribe --language auto --format verbose_json talk.m4a
//   cat clip.wav | lokinfer-transcribe -
//   lokinfer-transcribe --live talk.m4a          (real time: the file played at 1x through StreamingTranscriber, S8)
//
// Transcripts on stdout (or --output), logs / --timings / --progress on stderr, machine-readable stats with
// --stats-json FILE|-. Exit codes: 0 ok, 1 runtime error (any input failed), 2 invalid arguments, 130 interrupted.
#include <TargetConditionals.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "lokinfer/speech/audio.h"
#include "lokinfer/speech/model_store.h"
#include "lokinfer/speech/speech_to_text.h"
#include "lokinfer/text/json.h"
#include "lokinfer/text/options.h"
#include "mic_capture.h"

using namespace lk::speech;

namespace {

const char* kUsage = R"(usage: lokinfer-transcribe [options] INPUT...
  INPUT                    an audio file (WAV, m4a / AAC, mp3, flac, aiff, caf ...: any rate / channel count),
                           or - for stdin
  --raw-f32                inputs are raw interleaved float32 little-endian PCM (needs --rate, --channels)
  --rate HZ, --channels N  for --raw-f32
  --model NAME|DIR         a model name (default qwen3-asr-1.7b: built on first use from the pinned Hugging Face
                           checkpoint) or a model folder
  --cache-dir DIR          where models are kept (default ~/.cache/lokinfer)
  --offline                never download
  --device auto|gpu|cpu    (default auto: the GPU)
  --language auto|NAME     forced language as the model names it (English, French, Chinese, ...; default English,
                           the reference's), or auto: detected by the model
  --context TEXT           context for the model (names, domain words); --prompt is an alias
  --context-file FILE      the context, read from a file
  --max-new-tokens N       per pass (default asr.max_new_base + asr.max_new_per_second * seconds = 128 + 8 s)
  --max-pass-seconds S     split longer audio at quiet points (default: only beyond the device's capacity; lossy)
  --no-fix-repetitions     skip the reference's repetition clean-up
  -c, --ctx-size N         KV capacity = the longest one pass (default: the model's per-device value)
  --pipeline-depth 0|1     queue one decode step ahead (P5)
  --no-media-cache         (the default) / --media-cache: reuse the encoder output of an identical clip
  --mode decode|bench      bench: the model's bench constraints (greedy, to EOS, no encoder cache, no lossy knob)
  --config FILE            JSON config layer {knob: value}; --opt KNOB=VALUE sets any knob; precedence built-in <
                           the model folder's e2e_options.json < --config < LOKINFER_E2E_<KNOB> < flags
  --print-config           the resolved configuration (value + source per knob) and its hash, then exit
  --format txt|json|verbose_json
                           txt: one line per input; json: {"text"} per input; verbose_json: {task, language,
                           duration, text, segments[{id, start, end, text}]} per input (OpenAI's shape)
  --output FILE            write the transcripts there instead of stdout
  --stats-json FILE|-      (- = stderr) per input: audio seconds, load / TTFT / TPOT / total ms, stage times, RTFx
  --timings                human-readable stage breakdown on stderr
  --progress               tokens per pass on stderr while decoding
  --live                   real-time transcription (StreamingTranscriber): each input is played at --live-speed
                           in 100 ms blocks and transcribed as it arrives; a terminal shows the running text (the
                           part still open to revision dimmed), --format json writes one JSON line per update.
                           With - and --raw-f32, stdin is read as it arrives (e.g. a live capture piped in)
  --mic                    live from the default microphone (macOS; implies --live, no INPUT): ^C ends the
                           take and prints the final text (a second ^C leaves at once)
  --live-speed X           playback speed of file inputs (default 1 = real time; 0 = as fast as possible)
  --chunk-s S              live: audio seconds per update (default 2)
  --unfixed-chunks N       live: updates before the output is fed back as a fixed prefix (default 2)
  --unfixed-tokens N       live: trailing tokens each update may revise (default 5)
  --quiet                  no load messages
  -h, --help
)";

std::atomic<bool> gCancel{false};
std::atomic<bool> gMic{false}, gMicStop{false};  // --mic: the first ^C ends the take

void onSigint(int) {
  if (gMic.load() && !gMicStop.exchange(true)) return;
  if (gCancel.exchange(true)) std::_Exit(130);  // second ^C: leave now
}

int fail(const std::string& msg) {
  std::fprintf(stderr, "lokinfer-transcribe: %s\n", msg.c_str());
  return 1;
}

[[noreturn]] void usageError(const std::string& msg) {
  std::fprintf(stderr, "lokinfer-transcribe: %s\n(see --help)\n", msg.c_str());
  std::exit(2);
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

std::string num(double v, int prec = 3) {
  char b[64];
  std::snprintf(b, sizeof b, "%.*f", prec, v);
  return b;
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

// stdin: WAV in memory; anything else goes through a temporary file (ExtAudioFile needs a path).
lk::Expected<Wav> readStdin() {
  std::vector<uint8_t> bytes;
  if (!readAll("-", bytes)) return lk::Status::error("cannot read stdin");
  if (bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0) return readWav(bytes.data(), bytes.size());
  const auto tmp = std::filesystem::temp_directory_path() / ("lokinfer-transcribe-" + std::to_string(::getpid()));
  {
    std::ofstream f(tmp, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  }
  auto w = readAudioFile(tmp.string());
  std::error_code ec;
  std::filesystem::remove(tmp, ec);
  return w;
}

bool isPath(const std::string& m) {
  std::error_code ec;
  return m.find('/') != std::string::npos || std::filesystem::is_directory(m, ec);
}

double msSince(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

// --live (S8): one input through StreamingTranscriber. `next(block)` fills the next block of interleaved PCM and returns
// false at the end; `paced`: the source is a file played at `speed` (else it arrives at its own pace).
struct LiveResult {
  std::string text, language;
  int updates = 0;
  double audioSeconds = 0, wallMs = 0, maxUpdateMs = 0, sumUpdateMs = 0, maxLagMs = 0, finalLagMs = 0;
  bool cancelled = false;
};

lk::Expected<LiveResult> runLive(const SpeechToText& stt, const StreamOptions& so, int rate, int channels,
                                 const std::function<bool(std::vector<float>&)>& next, double speed, bool paced,
                                 const std::string& format, bool tty, std::string& jsonl) {
  StreamingTranscriber st(stt, so);
  LiveResult r;
  const auto t0 = std::chrono::steady_clock::now();
  size_t frames = 0;  // input frames pushed
  int cols = 100;
  if (tty) {
    winsize ws{};
    if (::ioctl(1, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 8) cols = ws.ws_col;
  }
  // when the last sample of the audio an update covers arrived (wall ms from t0): the lag is measured from there
  const auto arrivedMs = [&](size_t samples16k) {
    const double s = static_cast<double>(samples16k) / 16000.0;
    return paced && speed > 0 ? s * 1000.0 / speed : -1.0;
  };
  std::vector<float> block;
  auto show = [&](const std::vector<StreamUpdate>& ups, double pushEndMs, double arrivedFallbackMs) {
    for (const StreamUpdate& u : ups) {
      ++r.updates;
      r.maxUpdateMs = std::max(r.maxUpdateMs, u.ms);
      r.sumUpdateMs += u.ms;
      double arrived = arrivedMs(u.samples);
      if (arrived < 0) arrived = arrivedFallbackMs;
      const double lag = std::max(0.0, pushEndMs - arrived);
      r.maxLagMs = std::max(r.maxLagMs, lag);
      if (u.final) r.finalLagMs = lag;
      if (format == "json") {
        jsonl += "{\"update\": " + std::to_string(u.chunk) + ", \"audio_seconds\": " + num(u.samples / 16000.0) +
                 ", \"final\": " + (u.final ? "true" : "false") + ", \"text\": \"" + jsonEscape(u.text) +
                 "\", \"stable\": \"" + jsonEscape(u.stableText) + "\", \"volatile\": \"" + jsonEscape(u.volatileText) +
                 "\", \"language\": \"" + jsonEscape(u.language) + "\", \"update_ms\": " + num(u.ms) + ", \"lag_ms\": " +
                 num(lag) + ", \"generated\": " + std::to_string(u.generated) + "}\n";
        if (tty) std::fputs(jsonl.c_str(), stdout), std::fflush(stdout), jsonl.clear();
      } else if (tty) {  // one rewritten line: the tail of the text that fits, the revisable part dimmed
        std::string stable = u.stableText, vol = u.volatileText;
        const size_t width = static_cast<size_t>(cols - 1);
        if (stable.size() + vol.size() > width) {  // keep the end (byte-based; a cut UTF-8 character is skipped)
          const size_t drop = stable.size() + vol.size() - width;
          if (drop >= stable.size()) vol = vol.substr(drop - stable.size()), stable.clear();
          else stable = stable.substr(drop);
          std::string& h = stable.empty() ? vol : stable;
          while (!h.empty() && (static_cast<unsigned char>(h[0]) & 0xC0) == 0x80) h.erase(0, 1);
        }
        std::fprintf(stdout, "\r\033[K%s\033[2m%s\033[0m", stable.c_str(), vol.c_str());
        std::fflush(stdout);
      }
    }
  };
  while (!gCancel.load()) {
    block.clear();
    if (!next(block)) break;
    const size_t n = block.size() / static_cast<size_t>(channels);
    frames += n;
    if (paced && speed > 0) {  // wait until this block's audio has "arrived"
      const auto due = t0 + std::chrono::microseconds(static_cast<int64_t>(frames * 1e6 / rate / speed));
      std::this_thread::sleep_until(due);
    }
    const double arrived = msSince(t0);
    auto ups = st.push(block.data(), n, rate, channels);
    if (!ups) return ups.status();
    show(*ups, msSince(t0), arrived);
  }
  if (gCancel.load()) {
    r.cancelled = true;
    return r;
  }
  const double endArrived = msSince(t0);
  auto fin = st.finish();
  if (!fin) return fin.status();
  show(*fin, msSince(t0), endArrived);
  r.wallMs = msSince(t0);
  r.audioSeconds = static_cast<double>(frames) / rate;
  r.text = st.text(), r.language = st.language();
  if (tty && format != "json") std::fputs("\r\033[K", stdout), std::fflush(stdout);
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> inputs;
  std::string model = "qwen3-asr-1.7b", device = "auto", format = "txt", output, statsPath, contextFile;
  bool raw = false, timings = false, progress = false, quiet = false;
  std::string mode = "decode", configFile;
  bool printConfig = false;
  bool live = false, mic = false;
  double liveSpeed = 1.0;
  std::vector<std::array<std::string, 3>> knobs;  // key, value, flag (the CLI layer)
  auto knob = [&](const std::string& key, const std::string& value, const std::string& flag) {
    knobs.push_back({key, value, flag});
  };
  StoreOptions store;
  int rate = 0, channels = 0;
  TranscribeOptions opts;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) usageError(a + " needs a value");
      return argv[++i];
    };
    if (a == "-h" || a == "--help") { std::fputs(kUsage, stdout); return 0; }
    else if (a == "--raw-f32") raw = true;
    else if (a == "--rate") rate = std::atoi(next());
    else if (a == "--channels") channels = std::atoi(next());
    else if (a == "--model") model = next();
    else if (a == "--cache-dir") store.cacheDir = next();
    else if (a == "--offline") store.offline = true;
    else if (a == "--device") device = next();
    else if (a == "--language") knob("asr.language", next(), a);
    else if (a == "--context" || a == "--prompt") knob("asr.context", next(), a);
    else if (a == "--context-file") contextFile = next();
    else if (a == "--max-new-tokens") knob("gen.max_output_tokens", next(), a);
    else if (a == "--max-new-base") knob("asr.max_new_base", next(), a);
    else if (a == "--max-new-per-second") knob("asr.max_new_per_second", next(), a);
    else if (a == "--max-pass-seconds") knob("asr.pass_seconds", next(), a);
    else if (a == "--no-fix-repetitions") knob("asr.fix_repetitions", "false", a);
    else if (a == "-c" || a == "--ctx-size") knob("ctx.size", next(), a);
    else if (a == "--pipeline-depth") knob("decode.pipeline_depth", next(), a);
    else if (a == "--no-media-cache") knob("media.cache", "false", a);
    else if (a == "--media-cache") knob("media.cache", "true", a);
    else if (a == "--mode") mode = next();
    else if (a == "--config") configFile = next();
    else if (a == "--opt") {
      const std::string kv = next();
      const size_t eq = kv.find('=');
      if (eq == std::string::npos) usageError("--opt needs KNOB=VALUE");
      knob(kv.substr(0, eq), kv.substr(eq + 1), "--opt " + kv.substr(0, eq));
    }
    else if (a == "--print-config") printConfig = true;
    else if (a == "--format") format = next();
    else if (a == "--output") output = next();
    else if (a == "--stats-json") statsPath = next();
    else if (a == "--timings") timings = true;
    else if (a == "--progress") progress = true;
    else if (a == "--quiet") quiet = true;
    else if (a == "--live") live = true;
    else if (a == "--mic") mic = true, live = true;
    else if (a == "--live-speed") liveSpeed = std::atof(next());
    else if (a == "--chunk-s") knob("asr.stream_chunk_s", next(), a);
    else if (a == "--unfixed-chunks") knob("asr.stream_unfixed_chunks", next(), a);
    else if (a == "--unfixed-tokens") knob("asr.stream_unfixed_tokens", next(), a);
    else if (a.size() > 1 && a[0] == '-') usageError("unknown option " + a);
    else inputs.push_back(a);
  }
  if (mic && !inputs.empty()) usageError("--mic takes no INPUT");
  if (mic) inputs.push_back("mic"), gMic = true;
  if (inputs.empty() && !printConfig) usageError("no input");
  if (mode != "decode" && mode != "bench") usageError("--mode must be decode or bench");
  if (format != "txt" && format != "json" && format != "verbose_json")
    usageError("--format must be txt, json or verbose_json");
  if (raw && (rate <= 0 || channels <= 0)) usageError("--raw-f32 needs --rate and --channels");
  if (live && format == "verbose_json") usageError("--live: --format txt or json");
  if (liveSpeed < 0) usageError("--live-speed must be >= 0");
  if (device != "auto" && device != "gpu" && device != "cpu") usageError("--device must be auto, gpu or cpu");
  if (!contextFile.empty()) {
    std::vector<uint8_t> b;
    if (!readAll(contextFile, b)) usageError("cannot read " + contextFile);
    knob("asr.context", std::string(b.begin(), b.end()), "--context-file");
  }

  std::signal(SIGINT, onSigint);
  opts.cancel = &gCancel;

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
    if (!d) return fail(d.status().message());
    dir = *d;
  }
  // The E2E configuration (details doc "E2E Pipeline Configurable"; plan S6)
#if defined(__APPLE__) && TARGET_OS_IPHONE
  const std::string devKey = device == "cpu" ? "iphone-cpu" : "iphone-gpu";
#else
  const std::string devKey = device == "cpu" ? "mac-cpu" : "mac-gpu";
#endif
  lk::text::E2EConfig cfg(devKey, mode);
  if (std::filesystem::exists(dir + "/e2e_options.json")) {
    auto o = lk::json::parseFile(dir + "/e2e_options.json");
    if (!o) usageError(o.status().message());
    if (lk::Status st = cfg.applyModelDefaults(*o); !st) usageError(st.message());
  }
  if (!configFile.empty())
    if (lk::Status st = cfg.applyFile(configFile); !st) usageError(st.message());
  cfg.applyEnv();
  for (const auto& [k, v, f] : knobs)
    if (lk::Status st = cfg.setCli(k, v, f); !st) usageError(st.message());
  std::vector<std::string> warnings;
  if (lk::Status st = cfg.resolve(warnings); !st) {
    std::fprintf(stderr, "lokinfer-transcribe: %s", st.message().c_str());
    return 2;
  }
  for (const auto& w : warnings) std::fprintf(stderr, "%s\n", w.c_str());
  std::string modelSha;
  if (auto man = lk::json::parseFile(dir + "/manifest.json"))
    for (const auto& [n, h] : (*man)["sha256"].object) modelSha += n + ":" + h.asString() + ";";
  const std::string cfgHash = cfg.hash(modelSha);
  if (printConfig) {
    std::printf("{\"config\": %s, \"hash\": \"%s\"}\n", cfg.toJson(true).c_str(), cfgHash.c_str());
    return 0;
  }
  opts.language = cfg.str("asr.language");
  if (opts.language == "auto") opts.language.clear();
  opts.context = cfg.str("asr.context");
  opts.maxNewTokens = std::max(0, static_cast<int>(cfg.num("gen.max_output_tokens")));
  opts.maxNewBase = static_cast<int>(cfg.num("asr.max_new_base"));
  opts.maxNewPerSecond = static_cast<int>(cfg.num("asr.max_new_per_second"));
  opts.maxPassSeconds = cfg.num("asr.pass_seconds");
  opts.fixRepetitions = cfg.flag("asr.fix_repetitions");
  opts.mediaCache = cfg.flag("media.cache");
  if (opts.maxPassSeconds < 0 || opts.maxNewBase < 0 || opts.maxNewPerSecond < 0) usageError("negative asr.* knob");
  lo.ctxSize = static_cast<int>(cfg.num("ctx.size"));
  lo.pipelineDepth = static_cast<int>(cfg.num("decode.pipeline_depth"));
  auto stt = SpeechToText::load(dir, lo);
  if (!stt) return fail(stt.status().message());
  const double loadMs = msSince(t0);
  if (!quiet)
    std::fprintf(stderr, "loaded %s (%s) in %.0f ms | ctx %d | config %s\n", dir.c_str(), (*stt)->usesGpu() ? "gpu" : "cpu",
                 loadMs, (*stt)->maxPositions(), cfgHash.substr(0, 12).c_str());

  // TTFT: from the transcribe() call to the first generated token (the front end, encoder and prefill included).
  std::chrono::steady_clock::time_point callStart;
  double ttftMs = -1;
  opts.onProgress = [&](const Progress& p) {
    if (ttftMs < 0 && p.tokens >= 1) ttftMs = msSince(callStart);
    if (progress) std::fprintf(stderr, "\rpass %d/%d: %d tokens", p.pass + 1, p.passes, p.tokens);
    return !gCancel.load();
  };

  std::string out, stats = "[";
  int failures = 0, done = 0;
  StreamOptions so;
  so.language = opts.language.empty() ? "auto" : opts.language;
  so.context = opts.context;
  so.chunkSeconds = cfg.num("asr.stream_chunk_s");
  so.unfixedChunks = static_cast<int>(cfg.num("asr.stream_unfixed_chunks"));
  so.unfixedTokens = static_cast<int>(cfg.num("asr.stream_unfixed_tokens"));
  so.cancel = &gCancel;
  if (live && (so.chunkSeconds <= 0 || so.unfixedChunks < 0 || so.unfixedTokens < 0)) usageError("bad asr.stream_* knob");
  const bool tty = ::isatty(1) && output.empty();
  for (size_t k = 0; k < inputs.size() && !gCancel.load(); ++k) {
    const std::string& in = inputs[k];
    if (live) {  // S8: real time through StreamingTranscriber
      std::function<bool(std::vector<float>&)> next;
      int lr = rate, lc = channels;
      bool paced = true;
      Wav whole;
      size_t at = 0;
      lk::tools::MicCapture capture;
      if (mic) {  // arrives at its own pace; ^C (gMicStop) ends the take, then finish() runs as for a file
        if (std::string e = capture.start(); !e.empty()) { failures += fail("--mic: " + e); continue; }
        paced = false;
        lr = capture.sampleRate(), lc = 1;
        if (!quiet) std::fprintf(stderr, "listening (%d Hz); ^C ends the take\n", lr);
        next = [&capture](std::vector<float>& b) {
          while (!gMicStop.load())
            if (capture.pop(b, 100) && !b.empty()) return true;
          capture.stop();
          return capture.pop(b, 0) && !b.empty();  // the tail captured before the stop
        };
      } else if (raw && in == "-") {  // arrives at its own pace: 100 ms reads
        paced = false;
        next = [lr, lc](std::vector<float>& b) {
          const size_t want = static_cast<size_t>(lr / 10) * static_cast<size_t>(lc) * 4;
          std::vector<uint8_t> bytes(want);
          size_t got = 0;
          while (got < want) {
            const ssize_t n = ::read(0, bytes.data() + got, want - got);
            if (n <= 0) break;
            got += static_cast<size_t>(n);
          }
          const size_t frames = got / 4 / static_cast<size_t>(lc);
          b.resize(frames * static_cast<size_t>(lc));
          std::memcpy(b.data(), bytes.data(), b.size() * 4);
          return frames > 0;
        };
      } else {
        lk::Expected<Wav> w = lk::Status::error("unread");
        if (raw) {
          std::vector<uint8_t> bytes;
          if (!readAll(in, bytes)) { failures += fail("cannot read " + in); continue; }
          Wav r;
          r.rate = rate, r.channels = channels;
          r.samples.resize(bytes.size() / 4 / static_cast<size_t>(channels) * static_cast<size_t>(channels));
          std::memcpy(r.samples.data(), bytes.data(), r.samples.size() * 4);
          w = std::move(r);
        } else {
          w = in == "-" ? readStdin() : readAudioFile(in);
        }
        if (!w) { failures += fail(in + ": " + w.status().message()); continue; }
        whole = w.take();
        lr = whole.rate, lc = whole.channels;
        next = [&whole, &at, lr, lc](std::vector<float>& b) {
          const size_t blk = static_cast<size_t>(lr / 10) * static_cast<size_t>(lc), end = std::min(whole.samples.size(), at + blk);
          b.assign(whole.samples.begin() + static_cast<long>(at), whole.samples.begin() + static_cast<long>(end));
          at = end;
          return !b.empty();
        };
      }
      std::string jsonl;
      auto lr2 = runLive(**stt, so, lr, lc, next, liveSpeed, paced, format, tty, jsonl);
      if (!lr2) { failures += fail(in + ": " + lr2.status().message()); continue; }
      if (lr2->cancelled) break;
      if (format == "json") out += jsonl;
      else out += lr2->text + "\n";
      if (tty) std::fwrite(out.data(), 1, out.size(), stdout), std::fflush(stdout), out.clear();
      if (timings)
        std::fprintf(stderr, "%s: %.2f s audio live (chunk %.2f s): %d updates, update mean %.0f / max %.0f ms, max lag %.0f ms, "
                     "final %.0f ms after the end of the audio\n", in.c_str(), lr2->audioSeconds, so.chunkSeconds,
                     lr2->updates, lr2->updates ? lr2->sumUpdateMs / lr2->updates : 0.0, lr2->maxUpdateMs, lr2->maxLagMs,
                     lr2->finalLagMs);
      stats += std::string(done ? "," : "") + "\n {\"input\": \"" + jsonEscape(in) + "\", \"live\": true, \"audio_seconds\": " +
               num(lr2->audioSeconds) + ", \"chunk_s\": " + num(so.chunkSeconds) + ", \"updates\": " +
               std::to_string(lr2->updates) + ", \"load_ms\": " + num(loadMs) + ", \"update_mean_ms\": " +
               num(lr2->updates ? lr2->sumUpdateMs / lr2->updates : 0.0) + ", \"update_max_ms\": " + num(lr2->maxUpdateMs) +
               ", \"lag_max_ms\": " + num(lr2->maxLagMs) + ", \"final_lag_ms\": " + num(lr2->finalLagMs) +
               ", \"total_ms\": " + num(lr2->wallMs) + ", \"language\": \"" + jsonEscape(lr2->language) +
               "\", \"config_hash\": \"" + cfgHash + "\"}";
      ++done;
      continue;
    }
    lk::Expected<Wav> w = lk::Status::error("unread");
    if (raw) {
      std::vector<uint8_t> bytes;
      if (!readAll(in, bytes)) { failures += fail("cannot read " + in); continue; }
      Wav r;
      r.rate = rate, r.channels = channels;
      r.samples.resize(bytes.size() / 4 / static_cast<size_t>(channels) * static_cast<size_t>(channels));
      std::memcpy(r.samples.data(), bytes.data(), r.samples.size() * 4);
      w = std::move(r);
    } else {
      w = in == "-" ? readStdin() : readAudioFile(in);
    }
    if (!w) { failures += fail(in + ": " + w.status().message()); continue; }
    if (w->frames() == 0) { failures += fail(in + ": no audio"); continue; }
    ttftMs = -1;
    callStart = std::chrono::steady_clock::now();
    auto t = (*stt)->transcribe(w->samples.data(), w->frames(), w->rate, w->channels, opts);
    const double wallMs = msSince(callStart);
    if (progress) std::fputc('\n', stderr);
    if (!t) { failures += fail(in + ": " + t.status().message()); continue; }
    if (t->cancelled) break;
    const double seconds = static_cast<double>(w->frames()) / w->rate;
    const Timings& m = t->timings;
    // TPOT: per generated token after the first (decode steps are the tokens after the prefill's).
    const double tpot = m.decodeSteps ? m.decode / m.decodeSteps : 0.0;
    if (timings)
      std::fprintf(stderr,
                   "%s: %.2f s audio, %zu pass(es): front end %.1f ms, encoder %.1f ms, prefill %.1f ms, decode %.1f ms "
                   "(%d steps, TPOT %.2f ms), TTFT %.1f ms, total %.1f ms, %.1fx real time\n",
                   in.c_str(), seconds, t->passes.size(), m.frontEnd, m.encoder, m.prefill, m.decode, m.decodeSteps,
                   tpot, ttftMs, wallMs, seconds * 1000.0 / wallMs);
    if (t->truncated && !quiet) std::fprintf(stderr, "%s: warning: a pass hit max_new_tokens (text may be cut)\n", in.c_str());

    if (format == "txt") {
      out += t->text + "\n";
    } else if (format == "json") {
      out += "{\"text\": \"" + jsonEscape(t->text) + "\"}\n";
    } else {
      out += "{\"task\": \"transcribe\", \"language\": \"" + jsonEscape(t->language) + "\", \"duration\": " +
             num(seconds) + ", \"text\": \"" + jsonEscape(t->text) + "\", \"segments\": [";
      for (size_t p = 0; p < t->passes.size(); ++p) {
        const Pass& ps = t->passes[p];
        out += std::string(p ? ", " : "") + "{\"id\": " + std::to_string(p) + ", \"start\": " + num(ps.startSeconds) +
               ", \"end\": " + num(ps.startSeconds + ps.seconds) + ", \"text\": \"" + jsonEscape(ps.text) + "\"}";
      }
      out += "]}\n";
    }
    int generated = 0, promptTokens = 0;
    for (const Pass& ps : t->passes) generated += ps.generated, promptTokens += ps.promptTokens;
    stats += std::string(done ? "," : "") + "\n {\"input\": \"" + jsonEscape(in) + "\", \"audio_seconds\": " +
             num(seconds) + ", \"passes\": " + std::to_string(t->passes.size()) + ", \"prompt_tokens\": " +
             std::to_string(promptTokens) + ", \"generated_tokens\": " + std::to_string(generated) +
             ", \"load_ms\": " + num(loadMs) + ", \"ttft_ms\": " + num(ttftMs) + ", \"tpot_ms\": " + num(tpot) +
             ", \"total_ms\": " + num(wallMs) + ", \"rtfx\": " + num(seconds * 1000.0 / wallMs, 2) +
             ", \"stages_ms\": {\"front_end\": " + num(m.frontEnd) + ", \"encoder\": " + num(m.encoder) +
             ", \"prefill\": " + num(m.prefill) + ", \"decode\": " + num(m.decode) + "}, \"decode_steps\": " +
             std::to_string(m.decodeSteps) + ", \"truncated\": " + (t->truncated ? "true" : "false") +
             ", \"language\": \"" + jsonEscape(t->language) + "\", \"config_hash\": \"" + cfgHash + "\"}";
    ++done;
  }
  stats += "\n]\n";

  if (output.empty()) {
    std::fwrite(out.data(), 1, out.size(), stdout);
  } else {
    std::ofstream f(output, std::ios::binary);
    if (!f) return fail("cannot write " + output);
    f << out;
  }
  if (!statsPath.empty()) {
    if (statsPath == "-") {
      std::fwrite(stats.data(), 1, stats.size(), stderr);
    } else {
      std::ofstream f(statsPath, std::ios::binary);
      if (!f) return fail("cannot write " + statsPath);
      f << stats;
    }
  }
  if (gCancel.load()) {
    std::fprintf(stderr, "lokinfer-transcribe: interrupted\n");
    return 130;
  }
  return failures ? 1 : 0;
}
