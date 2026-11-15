// Python bindings of the speech layer (phase 3): lokinfer._lokinfer.speech.* (used by lokinfer.speech and the tests).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/shared_ptr.h>

#include <stdexcept>

#include "lokinfer/speech/audio.h"
#include "lokinfer/speech/tokenizer.h"
#include "lokinfer/speech/speech_to_text.h"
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
    auto r = take(speech::Resampler::create(fromRate, toRate));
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

  nb::class_<speech::Tokenizer>(m, "Tokenizer")
      .def_static("load", [](const std::string& path) {
        return std::const_pointer_cast<speech::Tokenizer>(take(speech::Tokenizer::load(path)));
      })
      .def("decode", [](const speech::Tokenizer& t, const std::vector<int32_t>& ids, bool skip_special) {
        return t.decode(ids, skip_special);
      }, nb::arg("ids"), nb::arg("skip_special") = true)
      .def("decode_stream", [](std::shared_ptr<speech::Tokenizer> t, const std::vector<int32_t>& ids, bool skip_special) {
        // the pieces a streaming caller gets (one per id, then the flush), for tests
        speech::StreamDecoder d(t, skip_special);
        std::vector<std::string> out;
        for (int32_t id : ids) out.push_back(d.push(id));
        out.push_back(d.flush());
        return out;
      }, nb::arg("ids"), nb::arg("skip_special") = true)
      .def("encode", [](const speech::Tokenizer& t, const std::string& text) { return t.encode(text); })
      .def("__len__", &speech::Tokenizer::size);
  m.def("transcription_only", [](const std::string& text, bool fix) { return speech::transcriptionOnly(text, fix); },
        nb::arg("text"), nb::arg("fix_repetitions") = true);
  m.def("fix_repetitions", [](const std::string& text, int threshold) { return speech::fixRepetitions(text, threshold); },
        nb::arg("text"), nb::arg("threshold") = 20);
  m.def("utf8_lossy", [](nb::bytes b) { return speech::utf8Lossy(std::string_view(b.c_str(), b.size())); });

  nb::class_<speech::Pass>(m, "Pass")
      .def_ro("start_seconds", &speech::Pass::startSeconds).def_ro("seconds", &speech::Pass::seconds)
      .def_ro("prompt_tokens", &speech::Pass::promptTokens).def_ro("generated", &speech::Pass::generated)
      .def_ro("stop", &speech::Pass::stop).def_ro("text", &speech::Pass::text).def_ro("tokens", &speech::Pass::tokens);
  nb::class_<speech::Timings>(m, "Timings")
      .def_ro("front_end", &speech::Timings::frontEnd).def_ro("encoder", &speech::Timings::encoder)
      .def_ro("prefill", &speech::Timings::prefill).def_ro("decode", &speech::Timings::decode)
      .def_ro("total", &speech::Timings::total).def_ro("decode_steps", &speech::Timings::decodeSteps);
  nb::class_<speech::Transcription>(m, "Transcription")
      .def_ro("text", &speech::Transcription::text).def_ro("passes", &speech::Transcription::passes)
      .def_ro("timings", &speech::Transcription::timings).def_ro("truncated", &speech::Transcription::truncated)
      .def_ro("cancelled", &speech::Transcription::cancelled);
  auto mkOpts = [](const std::string& context, int max_new_tokens, double max_pass_seconds, bool fix, bool keep,
                   nb::object on_text) {
    speech::TranscribeOptions o;
    o.context = context, o.maxNewTokens = max_new_tokens, o.maxPassSeconds = max_pass_seconds;
    o.fixRepetitions = fix, o.keepTokenIds = keep;
    if (!on_text.is_none()) o.onText = [on_text](const std::string& d) { nb::gil_scoped_acquire g; on_text(d); };
    return o;
  };
  nb::class_<speech::SpeechToText>(m, "SpeechToText")
      .def_static("load", [](const std::string& dir, const std::string& device, int warmup) {
        speech::LoadOptions lo;
        if (warmup >= 0) lo.warmup = warmup != 0;
        lo.device = device == "gpu" ? speech::Device::Gpu : device == "cpu" ? speech::Device::Cpu : speech::Device::Auto;
        return take(speech::SpeechToText::load(dir, lo));
      }, nb::arg("dir"), nb::arg("device") = "auto", nb::arg("warmup") = -1)
      .def("transcribe", [mkOpts](const speech::SpeechToText& s, F32In pcm, int rate, int channels,
                                  const std::string& context, int max_new_tokens, double max_pass_seconds, bool fix,
                                  bool keep, nb::object on_text) {
        requireChannels(channels);
        auto o = mkOpts(context, max_new_tokens, max_pass_seconds, fix, keep, on_text);
        nb::gil_scoped_release r;
        return take(s.transcribe(pcm.data(), pcm.size() / static_cast<size_t>(channels), rate, channels, o));
      }, nb::arg("pcm"), nb::arg("rate") = 16000, nb::arg("channels") = 1, nb::arg("context") = "",
         nb::arg("max_new_tokens") = 0, nb::arg("max_pass_seconds") = 0.0, nb::arg("fix_repetitions") = true,
         nb::arg("keep_token_ids") = false, nb::arg("on_text") = nb::none())
      .def("transcribe_features", [mkOpts](const speech::SpeechToText& s, F32In feats, int frames, double seconds,
                                           int max_new_tokens) {
        auto o = mkOpts("", max_new_tokens, 0, true, true, nb::none());
        if (feats.size() % (128 * 100)) throw std::runtime_error("features must be [chunks, 128, 100]");
        const int chunks = static_cast<int>(feats.size() / (128 * 100));
        nb::gil_scoped_release r;
        return take(s.transcribeFeatures(feats.data(), chunks, frames, seconds, o));
      }, nb::arg("features"), nb::arg("frames"), nb::arg("seconds"), nb::arg("max_new_tokens") = 0)
      .def_prop_ro("uses_gpu", &speech::SpeechToText::usesGpu)
      .def_prop_ro("max_positions", &speech::SpeechToText::maxPositions);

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
