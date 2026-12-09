// Python bindings of the speech layer (phase 3): lokinfer._lokinfer.speech.* (used by lokinfer.speech and the tests).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/shared_ptr.h>

#include <cstring>
#include <map>
#include <mutex>
#include <utility>
#include <stdexcept>

#include "lokinfer/speech/audio.h"
#include "lokinfer/text/json.h"
#include "lokinfer/speech/tokenizer.h"
#include "lokinfer/speech/speech_to_text.h"
#include "lokinfer/text/pipeline.h"
#include "lokinfer/speech/model_store.h"
#include <nanobind/stl/function.h>
#include <nanobind/stl/unique_ptr.h>

namespace nb = nanobind;
using namespace lk;

namespace {

using F32In = nb::ndarray<const float, nb::c_contig, nb::device::cpu>;

// A numpy array owning a moved std::vector<float>.
nb::ndarray<nb::numpy, float> toNumpy(std::vector<float>&& v, std::initializer_list<size_t> shape) {
  auto* owned = new std::vector<float>(std::move(v));
  nb::capsule owner(owned, [](void* p) noexcept { delete static_cast<std::vector<float>*>(p); });
  return nb::ndarray<nb::numpy, float>(owned->data(), shape.size(), shape.begin(), owner);
}

void requireChannels(int channels) {
  if (channels <= 0) throw std::runtime_error("channels must be positive");
}

template <typename T>
T take(Expected<T> e) {
  if (!e) throw std::runtime_error(e.status().message());
  return e.take();
}

// The pipeline keeps one Resampler per rate (audio::toModelInput); the bindings do the same, so a timed call measures
// the resampling and not the filter build (2.7 ms at 44.1 kHz), like torchaudio.transforms.Resample's cached kernel.
std::shared_ptr<const audio::Resampler> cachedResampler(int fromRate, int toRate) {
  static std::mutex mu;
  static std::map<std::pair<int, int>, std::shared_ptr<const audio::Resampler>> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find({fromRate, toRate});
  if (it == cache.end()) {
    if (cache.size() >= 8) cache.clear();  // odd rates can hold tens of MB of taps each
    it = cache.emplace(std::make_pair(fromRate, toRate), take(audio::Resampler::create(fromRate, toRate))).first;
  }
  return it->second;
}

nb::tuple wavTuple(speech::Wav w) {
  const size_t frames = w.frames();
  const size_t ch = static_cast<size_t>(w.channels);
  const int rate = w.rate;
  return nb::make_tuple(rate, toNumpy(std::move(w.samples), {frames, ch}));
}

}  // namespace

void bindSpeech(nb::module_& parent) {
  nb::module_ m = parent.def_submodule("speech", "speech front end (phase 3): WAV, downmix, resample, log-mel, split");
  m.attr("MODEL_RATE") = speech::kModelRate;

  m.def("read_wav", [](nb::bytes b) {
    return wavTuple(take(speech::readWav(reinterpret_cast<const uint8_t*>(b.c_str()), b.size())));
  }, "WAV bytes -> (rate, float32 [frames, channels])");
  m.def("read_wav_file", [](const std::string& path) { return wavTuple(take(speech::readWavFile(path))); });

  m.def("downmix", [](F32In pcm, int channels) {
    requireChannels(channels);
    const size_t frames = pcm.size() / static_cast<size_t>(channels);
    auto v = speech::downmix(pcm.data(), frames, channels);
    return toNumpy(std::move(v), {frames});
  }, "interleaved float32 PCM -> mean of the channels");

  m.def("resample", [](F32In x, int fromRate, int toRate) {
    auto r = cachedResampler(fromRate, toRate);
    auto v = r->process(x.data(), x.size());
    const size_t n = v.size();
    return toNumpy(std::move(v), {n});
  }, "torchaudio sinc_interp_kaiser (kaiser_best) resampling of mono float32");

  m.def("resampler_taps", [](int fromRate, int toRate) {
    return take(speech::Resampler::create(fromRate, toRate))->taps();
  });

  m.def("to_model_input", [](F32In pcm, int rate, int channels) {
    requireChannels(channels);
    auto v = take(speech::toModelInput(pcm.data(), pcm.size() / static_cast<size_t>(channels), rate, channels));
    const size_t n = v.size();
    return toNumpy(std::move(v), {n});
  }, "interleaved float32 PCM (any rate / channels) -> float32 mono 16 kHz");

  m.def("log_mel", [](F32In x, int n_mels, int n_fft, int hop, int min_samples, int pad_frames) {
    if (n_mels <= 0 || n_fft <= 1 || hop <= 0 || pad_frames <= 0 || min_samples <= n_fft / 2)
      throw std::runtime_error("log_mel: need n_mels, hop, pad_frames > 0, n_fft > 1, min_samples > n_fft / 2");
    speech::MelSpec s;
    s.nMels = n_mels, s.nFft = n_fft, s.hop = hop, s.minSamples = min_samples, s.padFrames = pad_frames;
    speech::MelExtractor ex(s);
    speech::Features f = ex.extract(x.data(), x.size());
    const int frames = f.frames, chunks = f.chunks;
    return nb::make_tuple(frames, toNumpy(std::move(f.data), {static_cast<size_t>(chunks), static_cast<size_t>(n_mels),
                                                              static_cast<size_t>(pad_frames)}));
  }, nb::arg("x"), nb::arg("n_mels") = 128, nb::arg("n_fft") = 400, nb::arg("hop") = 160,
     nb::arg("min_samples") = 8000, nb::arg("pad_frames") = 100,
     "16 kHz mono float32 -> (valid frames F, features float32 [chunks, n_mels, pad_frames])");

  m.def("qwen_audio_tokens", &speech::qwenAudioTokens);
  m.def("read_audio_file", [](const std::string& path) { return wavTuple(take(audio::readAudioFile(path))); },
        "any file the platform decodes -> (rate, float32 [frames, channels])");

  // ---- generic audio front end (lk::audio, Qwen3-ASR E2E plan S2) -----------------------------------------------------
  nb::module_ a = parent.def_submodule("audio", "generic audio front end: AudioSpec, log-mel (batch + streaming), "
                                                "streaming resampler, file decoding");
  auto specFrom = [](const std::string& js) {
    auto v = take(json::parse(js));
    return take(audio::AudioSpec::fromJson(v));
  };
  // The pipeline builds its MelExtractor once at load (tables: window, DFT basis, filters). The batch / stream bindings
  // keep one per spec string the same way, so a timed call measures the features, not the table setup (S7 bench).
  auto melFor = [specFrom](const std::string& js) -> std::pair<audio::AudioSpec, std::shared_ptr<const audio::MelExtractor>> {
    static std::mutex mu;
    static std::map<std::string, std::pair<audio::AudioSpec, std::shared_ptr<const audio::MelExtractor>>> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(js);
    if (it == cache.end()) {
      if (cache.size() >= 16) cache.clear();
      audio::AudioSpec sp = specFrom(js);
      auto ex = std::make_shared<const audio::MelExtractor>(sp.mel);
      it = cache.emplace(js, std::make_pair(sp, ex)).first;
    }
    return it->second;
  };
  a.def("spec_normalize", [specFrom](const std::string& js) { return json::dump(specFrom(js).toJson(), -1); },
        "AudioSpec JSON -> the full spec with every default filled in (fails on unknown keys / unsupported values)");
  a.def("log_mel", [melFor](F32In x, const std::string& spec, int threads) {
    auto [sp, ex] = melFor(spec);
    audio::Features f = ex->extract(x.data(), x.size(), threads);
    const int frames = f.frames, chunks = f.chunks, M = sp.mel.nMels, P = sp.mel.padFrames;
    return nb::make_tuple(frames, toNumpy(std::move(f.data), {static_cast<size_t>(chunks), static_cast<size_t>(M),
                                                              static_cast<size_t>(P)}));
  }, nb::arg("x"), nb::arg("spec") = "{}", nb::arg("threads") = 0);
  a.def("log_mel_stream", [specFrom](F32In x, const std::vector<size_t>& pushes, const std::string& spec) {
    // pushes x in the given sizes (the rest at the end) and returns the features after the last push plus, for every
    // push, whether its features equal a batch extract of the samples so far bit for bit (and the cached row count)
    audio::AudioSpec sp = specFrom(spec);
    auto ex = std::make_shared<audio::MelExtractor>(sp.mel);
    audio::StreamingLogMel st(ex);
    nb::list checks;
    size_t at = 0;
    auto step = [&](size_t n) {
      st.push(x.data() + at, n);
      at += n;
      audio::Features a1 = st.features(), b1 = ex->extract(x.data(), at);
      const bool same = a1.frames == b1.frames && a1.data.size() == b1.data.size() &&
                        std::memcmp(a1.data.data(), b1.data.data(), a1.data.size() * sizeof(float)) == 0;
      checks.append(nb::make_tuple(at, same, st.cachedFrames()));
    };
    for (size_t n : pushes) step(std::min(n, x.size() - at));
    if (at < x.size()) step(x.size() - at);
    return checks;
  }, nb::arg("x"), nb::arg("pushes"), nb::arg("spec") = "{}");
  a.def("log_mel_stream_run", [melFor](F32In x, size_t push, size_t every, const std::string& spec) {
    // timing-only (S7 component bench): x in `push`-sample blocks, features() every `every` samples and at the end
    auto [sp, ex] = melFor(spec);
    audio::StreamingLogMel st(ex);
    audio::Features f;
    size_t at = 0, next = every ? every : x.size();
    push = std::max<size_t>(1, push);
    while (at < x.size()) {
      const size_t n = std::min(push, x.size() - at);
      st.push(x.data() + at, n);
      at += n;
      if (at >= next) (void)st.features(), next += every ? every : x.size();  // timed: no copy of the result
    }
    f = st.features();
    const int frames = f.frames, chunks = f.chunks, M = sp.mel.nMels, P = sp.mel.padFrames;
    return nb::make_tuple(frames, toNumpy(std::move(f.data), {static_cast<size_t>(chunks), static_cast<size_t>(M),
                                                              static_cast<size_t>(P)}));
  }, nb::arg("x"), nb::arg("push") = 1600, nb::arg("every") = 32000, nb::arg("spec") = "{}");
  a.def("resample_stream", [](F32In x, int fromRate, int toRate, const std::vector<size_t>& pushes) {
    audio::ResamplerStream rs(cachedResampler(fromRate, toRate));
    std::vector<float> out;
    size_t at = 0;
    for (size_t n : pushes) {
      n = std::min(n, x.size() - at);
      rs.push(x.data() + at, n, out);
      at += n;
    }
    if (at < x.size()) rs.push(x.data() + at, x.size() - at, out);
    rs.finish(out);
    const size_t n = out.size();
    return toNumpy(std::move(out), {n});
  }, "pushes x in the given sizes, then finish(): the stream's whole output");

  m.attr("Tokenizer") = parent.attr("text").attr("Tokenizer");  // moved to the text layer (same class)
  m.def("transcription_only", [](const std::string& text, bool fix) { return speech::transcriptionOnly(text, fix); },
        nb::arg("text"), nb::arg("fix_repetitions") = true);
  m.def("fix_repetitions", [](const std::string& text, int threshold) { return speech::fixRepetitions(text, threshold); },
        nb::arg("text"), nb::arg("threshold") = 20);
  m.def("utf8_lossy", [](nb::bytes b) { return speech::utf8Lossy(std::string_view(b.c_str(), b.size())); });

  nb::class_<speech::Pass>(m, "Pass")
      .def_ro("start_seconds", &speech::Pass::startSeconds).def_ro("seconds", &speech::Pass::seconds)
      .def_ro("prompt_tokens", &speech::Pass::promptTokens).def_ro("generated", &speech::Pass::generated)
      .def_ro("stop", &speech::Pass::stop).def_ro("text", &speech::Pass::text).def_ro("tokens", &speech::Pass::tokens)
      .def_ro("language", &speech::Pass::language).def_ro("raw", &speech::Pass::raw)
      .def_ro("prompt_ids", &speech::Pass::promptIds).def_ro("cached_tokens", &speech::Pass::cachedTokens);
  nb::class_<speech::Timings>(m, "Timings")
      .def_ro("front_end", &speech::Timings::frontEnd).def_ro("encoder", &speech::Timings::encoder)
      .def_ro("prefill", &speech::Timings::prefill).def_ro("decode", &speech::Timings::decode)
      .def_ro("total", &speech::Timings::total).def_ro("decode_steps", &speech::Timings::decodeSteps);
  nb::class_<speech::Transcription>(m, "Transcription")
      .def_ro("text", &speech::Transcription::text).def_ro("passes", &speech::Transcription::passes)
      .def_ro("timings", &speech::Transcription::timings).def_ro("truncated", &speech::Transcription::truncated)
      .def_ro("cancelled", &speech::Transcription::cancelled).def_ro("language", &speech::Transcription::language);
  auto mkOpts = [](const std::string& context, int max_new_tokens, double max_pass_seconds, bool fix, bool keep,
                   nb::object on_text, const std::string& language = "English") {
    speech::TranscribeOptions o;
    o.language = language;
    o.context = context, o.maxNewTokens = max_new_tokens, o.maxPassSeconds = max_pass_seconds;
    o.fixRepetitions = fix, o.keepTokenIds = keep;
    if (!on_text.is_none()) o.onText = [on_text](const std::string& d) { nb::gil_scoped_acquire g; on_text(d); };
    return o;
  };
  nb::class_<speech::SpeechToText>(m, "SpeechToText")
      .def_static("load", [](const std::string& dir, const std::string& device, int warmup, int ctx_size,
                             int pipeline_depth, std::shared_ptr<lk::text::TextModel> text_model) {
        speech::LoadOptions lo;
        lo.textModel = std::move(text_model);
        if (warmup >= 0) lo.warmup = warmup != 0;
        lo.ctxSize = ctx_size, lo.pipelineDepth = pipeline_depth;
        lo.device = device == "gpu" ? speech::Device::Gpu : device == "cpu" ? speech::Device::Cpu : speech::Device::Auto;
        return take(speech::SpeechToText::load(dir, lo));
      }, nb::arg("dir"), nb::arg("device") = "auto", nb::arg("warmup") = -1, nb::arg("ctx_size") = 0,
         nb::arg("pipeline_depth") = -1, nb::arg("text_model").none() = nb::none(), "ctx_size / pipeline_depth: the S6 knobs ctx.size / decode.pipeline_depth (0 / -1 = defaults)")
      .def("transcribe", [mkOpts](const speech::SpeechToText& s, F32In pcm, int rate, int channels,
                                  const std::string& context, int max_new_tokens, double max_pass_seconds, bool fix,
                                  bool keep, nb::object on_text, const std::string& language, int max_new_base,
                                  int max_new_per_second, bool media_cache) {
        requireChannels(channels);
        auto o = mkOpts(context, max_new_tokens, max_pass_seconds, fix, keep, on_text, language);
        o.maxNewBase = max_new_base, o.maxNewPerSecond = max_new_per_second, o.mediaCache = media_cache;
        nb::gil_scoped_release r;
        return take(s.transcribe(pcm.data(), pcm.size() / static_cast<size_t>(channels), rate, channels, o));
      }, nb::arg("pcm"), nb::arg("rate") = 16000, nb::arg("channels") = 1, nb::arg("context") = "",
         nb::arg("max_new_tokens") = 0, nb::arg("max_pass_seconds") = 0.0, nb::arg("fix_repetitions") = true,
         nb::arg("keep_token_ids") = false, nb::arg("on_text") = nb::none(), nb::arg("language") = "English",
         nb::arg("max_new_base") = -1, nb::arg("max_new_per_second") = -1, nb::arg("media_cache") = false,
         "language: a name as the model writes it (English, French, ...) or \"auto\" (detected; GPU path)")
      .def("transcribe_features", [mkOpts](const speech::SpeechToText& s, F32In feats, int frames, double seconds,
                                           int max_new_tokens) {
        auto o = mkOpts("", max_new_tokens, 0, true, true, nb::none());
        if (feats.size() % (128 * 100)) throw std::runtime_error("features must be [chunks, 128, 100]");
        const int chunks = static_cast<int>(feats.size() / (128 * 100));
        nb::gil_scoped_release r;
        return take(s.transcribeFeatures(feats.data(), chunks, frames, seconds, o));
      }, nb::arg("features"), nb::arg("frames"), nb::arg("seconds"), nb::arg("max_new_tokens") = 0)
      .def("transcribe_pass", [mkOpts](const speech::SpeechToText& s, F32In pcm, const std::string& language,
                                       const std::string& context, const std::string& assistant_prefix,
                                       int max_new_tokens) {
        auto o = mkOpts(context, max_new_tokens, 0, true, true, nb::none(), language);
        o.assistantPrefix = assistant_prefix;
        nb::gil_scoped_release r;
        return take(s.transcribePass(pcm.data(), pcm.size(), o));
      }, nb::arg("pcm"), nb::arg("language") = "English", nb::arg("context") = "", nb::arg("assistant_prefix") = "",
         nb::arg("max_new_tokens") = 0, "exactly one pass over 16 kHz mono PCM (the streaming updates' engine)")
      .def_prop_ro("uses_gpu", &speech::SpeechToText::usesGpu)
      .def_prop_ro("max_positions", &speech::SpeechToText::maxPositions);

  nb::class_<speech::StreamUpdate>(m, "StreamUpdate")
      .def_ro("chunk", &speech::StreamUpdate::chunk).def_ro("samples", &speech::StreamUpdate::samples)
      .def_ro("final", &speech::StreamUpdate::final).def_ro("prefix", &speech::StreamUpdate::prefix)
      .def_ro("raw", &speech::StreamUpdate::raw).def_ro("text", &speech::StreamUpdate::text)
      .def_ro("language", &speech::StreamUpdate::language).def_ro("stable_text", &speech::StreamUpdate::stableText)
      .def_ro("volatile_text", &speech::StreamUpdate::volatileText)
      .def_ro("prompt_tokens", &speech::StreamUpdate::promptTokens).def_ro("generated", &speech::StreamUpdate::generated)
      .def_ro("stop", &speech::StreamUpdate::stop).def_ro("prompt_ids", &speech::StreamUpdate::promptIds)
      .def_ro("tokens", &speech::StreamUpdate::tokens).def_ro("ms", &speech::StreamUpdate::ms)
      .def_ro("mel_ms", &speech::StreamUpdate::melMs).def_ro("windows", &speech::StreamUpdate::windows)
      .def_ro("encoded_windows", &speech::StreamUpdate::encodedWindows)
      .def_ro("cached_tokens", &speech::StreamUpdate::cachedTokens);
  // keep_alive<1, 2>: the transcriber holds a reference to the SpeechToText
  nb::class_<speech::StreamingTranscriber>(m, "StreamingTranscriber")
      .def("__init__", [](speech::StreamingTranscriber* self, const speech::SpeechToText& stt, double chunk_s,
                          int unfixed_chunks, int unfixed_tokens, const std::string& language, const std::string& context,
                          int max_new_tokens, bool keep_token_ids, bool incremental_mel, bool window_reuse) {
        speech::StreamOptions o;
        o.incrementalMel = incremental_mel, o.windowReuse = window_reuse;
        o.chunkSeconds = chunk_s, o.unfixedChunks = unfixed_chunks, o.unfixedTokens = unfixed_tokens;
        o.language = language, o.context = context, o.maxNewTokens = max_new_tokens, o.keepTokenIds = keep_token_ids;
        new (self) speech::StreamingTranscriber(stt, o);
      }, nb::keep_alive<1, 2>(), nb::arg("stt"), nb::arg("chunk_s") = 2.0, nb::arg("unfixed_chunks") = 2,
         nb::arg("unfixed_tokens") = 5, nb::arg("language") = "English", nb::arg("context") = "",
         nb::arg("max_new_tokens") = 4096, nb::arg("keep_token_ids") = false, nb::arg("incremental_mel") = true,
         nb::arg("window_reuse") = true)
      .def("push", [](speech::StreamingTranscriber& t, F32In pcm, int rate, int channels) {
        requireChannels(channels);
        nb::gil_scoped_release r;
        return take(t.push(pcm.data(), pcm.size() / static_cast<size_t>(channels), rate, channels));
      }, nb::arg("pcm"), nb::arg("rate") = 16000, nb::arg("channels") = 1)
      .def("finish", [](speech::StreamingTranscriber& t) {
        nb::gil_scoped_release r;
        return take(t.finish());
      })
      .def_prop_ro("text", &speech::StreamingTranscriber::text)
      .def_prop_ro("language", &speech::StreamingTranscriber::language)
      .def_prop_ro("samples", &speech::StreamingTranscriber::samples);

  m.def("model_convert", [](const std::string& name, const std::string& safetensors, const std::string& tokenizer_json,
                            const std::string& out_dir) {
    nb::gil_scoped_release r;
    Status s = speech::ModelStore::convert(name, safetensors, tokenizer_json, out_dir);
    if (!s) throw std::runtime_error(s.message());
  });
  m.def("download_file", [](const std::string& url, const std::string& dest, uint64_t size, const std::string& sha) {
    nb::gil_scoped_release r;
    Status s = speech::downloadFile(url, dest, size, sha, nullptr);
    if (!s) throw std::runtime_error(s.message());
  });
  m.def("model_ensure", [](const std::string& name, const std::string& cache_dir, bool offline) {
    speech::StoreOptions o;
    o.cacheDir = cache_dir, o.offline = offline;
    nb::gil_scoped_release r;
    return take(speech::ModelStore::ensure(name, o));
  }, nb::arg("name"), nb::arg("cache_dir") = "", nb::arg("offline") = false);

  m.def("split_quiet", [](F32In x, size_t max_samples, size_t search_samples, size_t window) {
    return speech::splitQuiet(x.data(), x.size(), max_samples, search_samples, window);
  }, "cut offsets [0, ..., n] (qwen-asr's quiet-point split)");
}
