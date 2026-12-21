// Python bindings of the text layer (docs/impl-notes/llama3-e2e-plan.md): lokinfer._lokinfer.text.* (used by
// lokinfer.text, the tests and the E2E bench adapter).
#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/map.h>

#include <stdexcept>

#include <nanobind/stl/function.h>
#include <nanobind/stl/string_view.h>

#include "lokinfer/text/json.h"
#include "lokinfer/text/options.h"
#include "lokinfer/text/pipeline.h"
#include "lokinfer/text/postprocess.h"
#include "lokinfer/text/sampler.h"
#include "lokinfer/text/stop.h"
#include <nanobind/stl/pair.h>
#include "lokinfer/text/tokenizer.h"

namespace nb = nanobind;
using namespace lk;

namespace {

template <typename T>
T take(Expected<T> e) {
  if (!e) throw std::runtime_error(e.status().message());
  return e.take();
}

void check(const Status& s) {
  if (!s) throw std::runtime_error(s.message());
}

const char* scopeName(text::KnobScope s) {
  switch (s) {
    case text::KnobScope::Load: return "load";
    case text::KnobScope::Session: return "session";
    case text::KnobScope::Request: return "request";
    case text::KnobScope::Ux: return "ux";
  }
  return "?";
}

}  // namespace

void bindTextTemplate(nb::module_& m);

void bindText(nb::module_& parent) {
  nb::module_ m = parent.def_submodule("text", "text layer: tokenizer, chat template, E2E generation");

  nb::class_<text::Tokenizer>(m, "Tokenizer")
      .def_static("load", [](const std::string& path) {
        return std::const_pointer_cast<text::Tokenizer>(take(text::Tokenizer::load(path)));
      })
      .def_static("from_bytes", [](nb::bytes b) {
        std::vector<uint8_t> v(reinterpret_cast<const uint8_t*>(b.c_str()), reinterpret_cast<const uint8_t*>(b.c_str()) + b.size());
        return std::const_pointer_cast<text::Tokenizer>(take(text::Tokenizer::fromBytes(std::move(v))));
      })
      .def("decode", [](const text::Tokenizer& t, const std::vector<int32_t>& ids, bool skip_special) {
        return t.decode(ids, skip_special);
      }, nb::arg("ids"), nb::arg("skip_special") = true)
      .def("decode_stream", [](std::shared_ptr<text::Tokenizer> t, const std::vector<int32_t>& ids, bool skip_special,
                               bool replace_partial) {
        // the pieces a streaming caller gets (one per id, then the flush), for tests
        text::StreamDecoder d(t, skip_special);
        std::vector<std::string> out;
        for (int32_t id : ids) out.push_back(d.push(id));
        out.push_back(d.flush(replace_partial));
        return out;
      }, nb::arg("ids"), nb::arg("skip_special") = true, nb::arg("replace_partial") = true)
      .def("encode", [](const text::Tokenizer& t, const std::string& s, bool allow_special) {
        return t.encode(s, allow_special);
      }, nb::arg("text"), nb::arg("allow_special") = true)
      .def("token_bytes", [](const text::Tokenizer& t, int32_t id, bool skip_special) {
        const std::string_view v = t.tokenBytes(id, skip_special);
        return nb::bytes(v.data(), v.size());
      }, nb::arg("id"), nb::arg("skip_special") = false)
      .def("id_of", [](const text::Tokenizer& t, const std::string& piece) { return t.idOf(piece); })
      .def("is_special", &text::Tokenizer::isSpecial)
      .def("is_added", &text::Tokenizer::isAdded)
      .def_prop_ro("flags", &text::Tokenizer::flags)
      .def("__len__", &text::Tokenizer::size);
  m.def("convert_tokenizer_json", [](const std::string& path) {
    const std::vector<uint8_t> b = take(text::convertTokenizerJson(path));
    return nb::bytes(reinterpret_cast<const char*>(b.data()), b.size());
  });
  nb::class_<text::TextModel>(m, "TextModel")
      .def_static("load", [](const std::string& dir, int ctx_size, int pipeline_depth, bool warmup,
                             const std::map<std::string, std::string>& settings) {
        text::LoadOptions o;
        o.settings = settings;
        o.ctxSize = ctx_size;
        o.pipelineDepth = pipeline_depth;
        o.warmup = warmup;
        nb::gil_scoped_release rel;
        return take(text::TextModel::load(dir, o));
      }, nb::arg("dir"), nb::arg("ctx_size") = 0, nb::arg("pipeline_depth") = 1, nb::arg("warmup") = true,
         nb::arg("settings") = std::map<std::string, std::string>{})
      .def_prop_ro("tokenizer", [](const text::TextModel& t) { return std::const_pointer_cast<text::Tokenizer>(t.tokenizer()); })
      .def_prop_ro("stop_ids", &text::TextModel::stopIds)
      .def_prop_ro("ctx_size", &text::TextModel::ctxSize)
      .def_prop_ro("load_ms", &text::TextModel::loadMs)
      .def("runner_stats", &text::TextModel::runnerStatsJson, nb::arg("reset") = false)
      .def("render", [](const text::TextModel& t, const std::string& messages, const std::string& kwargs, bool agp) {
        return take(t.render(take(json::parse(messages)), take(json::parse(kwargs)), agp));
      }, nb::arg("messages"), nb::arg("kwargs") = "{}", nb::arg("add_generation_prompt") = true)
      .def("render_ids", [](const text::TextModel& t, const std::string& messages, const std::string& kwargs, bool agp,
                            bool allow_special) {
        return take(t.renderIds(take(json::parse(messages)), take(json::parse(kwargs)), agp, allow_special));
      }, nb::arg("messages"), nb::arg("kwargs") = "{}", nb::arg("add_generation_prompt") = true,
         nb::arg("allow_special_in_user") = false);

  nb::class_<text::Session>(m, "Session")
      .def(nb::init<std::shared_ptr<text::TextModel>>())
      .def("reset", &text::Session::reset)
      .def_prop_ro("cached_ids", &text::Session::cachedIds)
      .def("generate", [](text::Session& s, const std::string& messages, const std::string& raw_text, bool raw,
                          const std::string& kwargs, int max_output_tokens, bool ignore_eos, bool keep_cache,
                          nb::object on_delta, const std::vector<int32_t>& prompt_ids, bool add_generation_prompt,
                          double temperature, int top_k, double top_p, double min_p, double repetition_penalty,
                          double presence_penalty, double frequency_penalty, uint64_t seed,
                          const std::vector<std::string>& stop,
                          const std::vector<std::pair<int32_t, float>>& logit_bias, int top_logprobs,
                          int cancel_after_deltas, const std::vector<std::vector<float>>& audio,
                          const std::vector<int>& audio_rates, const std::string& assistant_prefix, bool media_cache) {
        text::GenerateRequest r;
        r.mediaCache = media_cache;
        r.assistantPrefix = assistant_prefix;
        for (size_t i = 0; i < audio.size(); ++i) {  // mono PCM per item (rate: audio_rates[i], default 16 kHz)
          text::Media md;
          md.pcm = audio[i].data();
          md.frames = audio[i].size();
          md.sampleRate = i < audio_rates.size() ? audio_rates[i] : 16000;
          r.media.push_back(md);
        }
        r.sampling.temperature = temperature;
        r.sampling.topK = top_k;
        r.sampling.topP = top_p;
        r.sampling.minP = min_p;
        r.sampling.repetitionPenalty = repetition_penalty;
        r.sampling.presencePenalty = presence_penalty;
        r.sampling.frequencyPenalty = frequency_penalty;
        r.sampling.seed = seed;
        r.stopStrings = stop;
        r.sampling.logitBias = logit_bias;
        r.topLogprobs = top_logprobs;
        r.addGenerationPrompt = add_generation_prompt;
        r.promptIds = prompt_ids;
        r.raw = raw;
        if (raw) r.text = raw_text;
        else if (prompt_ids.empty()) r.messages = take(json::parse(messages));
        r.templateKwargs = take(json::parse(kwargs));
        r.maxOutputTokens = max_output_tokens;
        r.ignoreEos = ignore_eos;
        r.keepCache = keep_cache;
        // cancel_after_deltas (tests): the request's cancel flag is set after that many deltas, as a Ctrl+C would
        auto cancel = std::make_shared<std::atomic<bool>>(false);
        auto seen = std::make_shared<int>(0);
        if (cancel_after_deltas > 0) r.cancel = cancel.get();
        r.onDelta = [on_delta, cancel, seen, cancel_after_deltas](std::string_view d) {
          if (!on_delta.is_none()) on_delta(nb::str(d.data(), d.size()));
          if (cancel_after_deltas > 0 && ++*seen >= cancel_after_deltas) cancel->store(true);
        };
        auto res = take(s.generate(r));
        const auto& st = res.stats;
        nb::dict stats;
        stats["prompt_tokens"] = st.promptTokens;
        stats["cached_tokens"] = st.cachedTokens;
        stats["prefilled_tokens"] = st.prefilledTokens;
        stats["output_tokens"] = st.outputTokens;
        stats["prefill_chunks"] = st.prefillChunks;
        stats["pipelined_steps"] = st.pipelinedSteps;
        stats["sync_steps"] = st.syncSteps;
        stats["sampled_steps"] = st.sampledSteps;
        stats["state_restores"] = st.stateRestores;
        stats["state_snapshots"] = st.stateSnapshots;
        stats["ttft_ms"] = st.ttftMs();
        stats["tpot_ms"] = st.tpotMs();
        stats["prefill_tok_s"] = st.prefillTokPerS();
        stats["media_tokens"] = st.mediaTokens;
        stats["encoded_media"] = st.encodedMedia;
        nb::dict t;
        t["submit"] = st.t.submit; t["rendered"] = st.t.rendered; t["tokenized"] = st.t.tokenized;
        t["features"] = st.t.features; t["encoded"] = st.t.encoded;
        t["prefill_done"] = st.t.prefillDone; t["first_token"] = st.t.firstToken; t["first_emit"] = st.t.firstEmit;
        t["last_emit"] = st.t.lastEmit; t["done"] = st.t.done;
        stats["stamps_ns"] = t;
        nb::dict d;
        d["text"] = res.text;
        d["output"] = res.output;
        d["reasoning"] = res.reasoning;
        d["language"] = res.language;
        d["prompt"] = res.prompt;
        d["prompt_ids"] = res.promptIds;
        d["output_ids"] = res.outputIds;
        d["finish"] = std::string(text::finishName(res.finish));
        d["stop_id"] = res.stopId;
        d["stop_string"] = res.stopString;
        d["top_logprobs"] = res.topLogprobs;
        d["logsumexp"] = res.logsumexp;
        d["stats"] = stats;
        return d;
      }, nb::arg("messages") = "[]", nb::arg("raw_text") = "", nb::arg("raw") = false, nb::arg("kwargs") = "{}",
         nb::arg("max_output_tokens") = -1, nb::arg("ignore_eos") = false, nb::arg("keep_cache") = true,
         nb::arg("on_delta") = nb::none(), nb::arg("prompt_ids") = std::vector<int32_t>{},
         nb::arg("add_generation_prompt") = true, nb::arg("temperature") = 0.0, nb::arg("top_k") = 0,
         nb::arg("top_p") = 1.0, nb::arg("min_p") = 0.0, nb::arg("repetition_penalty") = 1.0,
         nb::arg("presence_penalty") = 0.0, nb::arg("frequency_penalty") = 0.0, nb::arg("seed") = 0,
         nb::arg("stop") = std::vector<std::string>{},
         nb::arg("logit_bias") = std::vector<std::pair<int32_t, float>>{}, nb::arg("top_logprobs") = 0,
         nb::arg("cancel_after_deltas") = 0, nb::arg("audio") = std::vector<std::vector<float>>{},
         nb::arg("audio_rates") = std::vector<int>{}, nb::arg("assistant_prefix") = "", nb::arg("media_cache") = true);

  m.def("post_process", [](const std::string& name, const std::string& prefix, const std::string& output) {
    auto r = take(text::postProcess(name, prefix, output));
    return std::make_pair(r.text, r.language);
  }, nb::arg("name"), nb::arg("assistant_prefix"), nb::arg("output"));
  m.def("sample_token", [](const std::vector<float>& logits, double temperature, int top_k, double top_p, double min_p,
                           double repetition_penalty, uint64_t seed, int64_t position, const std::vector<int32_t>& history) {
    text::SamplingParams p;
    p.temperature = temperature; p.topK = top_k; p.topP = top_p; p.minP = min_p;
    p.repetitionPenalty = repetition_penalty; p.seed = seed;
    return text::sampleToken(logits.data(), static_cast<int64_t>(logits.size()), p, position, history);
  }, nb::arg("logits"), nb::arg("temperature") = 0.0f, nb::arg("top_k") = 0, nb::arg("top_p") = 1.0f,
     nb::arg("min_p") = 0.0f, nb::arg("repetition_penalty") = 1.0f, nb::arg("seed") = 0, nb::arg("position") = 0,
     nb::arg("history") = std::vector<int32_t>{});
  m.def("sampling_distribution", [](const std::vector<float>& logits, double temperature, int top_k, double top_p,
                                    double min_p, double repetition_penalty, const std::vector<int32_t>& history) {
    text::SamplingParams p;
    p.temperature = temperature; p.topK = top_k; p.topP = top_p; p.minP = min_p; p.repetitionPenalty = repetition_penalty;
    return text::samplingDistribution(logits.data(), static_cast<int64_t>(logits.size()), p, history);
  }, nb::arg("logits"), nb::arg("temperature") = 1.0f, nb::arg("top_k") = 0, nb::arg("top_p") = 1.0f,
     nb::arg("min_p") = 0.0f, nb::arg("repetition_penalty") = 1.0f, nb::arg("history") = std::vector<int32_t>{});
  m.def("stop_match", [](const std::vector<std::string>& patterns, const std::vector<std::string>& chunks, bool include) {
    text::StopMatcher sm(patterns, include);
    std::vector<std::string> out;
    for (const auto& c : chunks) out.push_back(sm.feed(c));
    out.push_back(sm.finish());
    return std::make_pair(out, sm.matched());
  }, nb::arg("patterns"), nb::arg("chunks"), nb::arg("include_match") = false);
  // E2E configuration (include/lokinfer/text/options.h): the same registry, layers and validation as the CLI tools, for
  // pipelines that run their loop in Python (models/mn5/pipeline.py)
  m.def("knob_registry", [] {
    std::vector<std::map<std::string, std::string>> out;
    for (const auto& k : text::knobRegistry())
      out.push_back({{"key", k.key}, {"cli", k.cli}, {"type", k.type}, {"scope", scopeName(k.scope)},
                     {"builtin", k.builtin}, {"help", k.help}});
    return out;
  });
  nb::class_<text::E2EConfig>(m, "E2EConfig")
      .def(nb::init<std::string, std::string>(), nb::arg("device"), nb::arg("mode"))
      .def("apply_model_defaults", [](text::E2EConfig& c, const std::string& j) {
        check(c.applyModelDefaults(take(json::parse(j))));
      }, nb::arg("e2e_options_json"))
      .def("apply_file", [](text::E2EConfig& c, const std::string& p) { check(c.applyFile(p)); })
      .def("apply_env", &text::E2EConfig::applyEnv)
      .def("set_cli", [](text::E2EConfig& c, const std::string& k, const std::string& v, const std::string& flag) {
        check(c.setCli(k, v, flag));
      }, nb::arg("key"), nb::arg("value"), nb::arg("flag") = "")
      .def("resolve", [](text::E2EConfig& c) {
        std::vector<std::string> w;
        check(c.resolve(w));
        return w;
      })
      .def("get", [](const text::E2EConfig& c, const std::string& k) { return c.get(k).value; })
      .def("source", [](const text::E2EConfig& c, const std::string& k) { return c.get(k).from; })
      .def("to_json", &text::E2EConfig::toJson, nb::arg("with_sources") = false)
      .def("hash", &text::E2EConfig::hash, nb::arg("model_files_sha") = "")
      .def_prop_ro("mode", &text::E2EConfig::mode);
  m.def("utf8_lossy", [](nb::bytes b) { return text::utf8Lossy(std::string_view(b.c_str(), b.size())); });
  bindTextTemplate(m);  // python/ext/text_template.cpp
}
