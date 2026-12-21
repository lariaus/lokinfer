// E2E pipeline configuration: see include/lokinfer/text/options.h. Design decisions (details doc "E2E Pipeline
// Configurable"): the override warning fires when a value set explicitly by the user (a config file or the
// environment) is overridden by a higher layer; model defaults behave like built-ins (overriding them is the normal
// use of a flag and prints nothing). Bench-mode forced values are constraints, not a layer: a user value that differs
// from a forced one is an error.
#include "lokinfer/text/options.h"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>

namespace lk::text {

const char* sourceName(Source s) {
  switch (s) {
    case Source::Builtin: return "builtin";
    case Source::Model: return "model";
    case Source::File: return "file";
    case Source::Env: return "env";
    case Source::Cli: return "cli";
  }
  return "?";
}

const std::vector<KnobSpec>& knobRegistry() {
  using S = KnobScope;
  using T = KnobTag;
  static const std::vector<KnobSpec> r = {
      {"ctx.size", "-c, --ctx-size", "int", S::Load, T::Exact, "8192", "KV capacity in tokens"},
      {"decode.pipeline_depth", "--pipeline-depth", "enum:0|1", S::Load, T::Exact, "1",
       "decode steps launched before the previous token is read"},
      {"kv.prefix_reuse", "--no-prefix-reuse", "bool", S::Load, T::Exact, "true",
       "reuse the KV cache up to the longest common token prefix (chat turns)"},
      {"prefill.chunk", "--prefill-chunk", "int", S::Load, T::Lossless, "0",
       "prompt rows per prefill pass; 0 = the model's default"},
      {"moe.gpu_cache_gb", "--expert-cache-gb", "float", S::Load, T::Exact, "0",
       "out-of-core MoE: GPU expert slot pool in GB; 0 = what fits next to the resident weights"},
      {"moe.host_cache_gb", "--expert-host-gb", "float", S::Load, T::Exact, "0",
       "out-of-core MoE: host-RAM second expert level in GB (0 = none)"},
      {"moe.prefetch", "--no-expert-prefetch", "bool", S::Load, T::Exact, "true",
       "out-of-core MoE: read each MoE block's predicted experts while the previous block runs"},
      {"template.reasoning_effort", "--reasoning-effort", "string", S::Session, T::None, "",
       "the template's reasoning_effort (e.g. low / high / max); empty = the template's default"},
      {"template.date", "--date", "string", S::Session, T::None, "", "the chat template's date (date_string); empty = today"},
      {"template.thinking", "--think", "enum:auto|on|off", S::Session, T::None, "auto", "thinking switch (models that have one)"},
      {"sampler.temperature", "--temp", "float", S::Request, T::None, "0", "0 = greedy"},
      {"sampler.top_k", "--top-k", "int", S::Request, T::None, "0", "0 = off"},
      {"sampler.top_p", "--top-p", "float", S::Request, T::None, "1", "1 = off"},
      {"sampler.min_p", "--min-p", "float", S::Request, T::None, "0", "0 = off"},
      {"sampler.repeat_penalty", "--repeat-penalty", "float", S::Request, T::None, "1", "1 = off"},
      {"sampler.presence_penalty", "--presence-penalty", "float", S::Request, T::None, "0", "OpenAI semantics"},
      {"sampler.frequency_penalty", "--frequency-penalty", "float", S::Request, T::None, "0", "OpenAI semantics"},
      {"sampler.seed", "-s, --seed", "int", S::Request, T::None, "0", "counter RNG seed"},
      {"gen.max_output_tokens", "-n, --max-output-tokens", "int", S::Request, T::None, "-1", "-1 = unlimited"},
      {"stop.ignore_eos", "--ignore-eos", "bool", S::Request, T::None, "false", "don't stop on stop ids"},
      {"out.stream", "--no-stream", "bool", S::Ux, T::Ux, "true", "stream text as it is generated"},
      // media input (S3 / S6) and speech to text (lokinfer-transcribe, SpeechToText)
      {"media.cache", "--no-media-cache", "bool", S::Load, T::Exact, "true",
       "encoder-output cache keyed by the audio content (a repeated clip skips the encoder)"},
      {"asr.language", "--language", "string", S::Session, T::None, "English",
       "forced language name (Qwen3-ASR: English, French, ...) or auto (detected)"},
      {"asr.context", "--context", "string", S::Session, T::None, "", "context / system prompt (names, domain words)"},
      {"asr.max_new_base", "--max-new-base", "int", S::Request, T::None, "128",
       "per pass output cap = base + per_second * audio seconds (the reference rule; -n overrides)"},
      {"asr.max_new_per_second", "--max-new-per-second", "int", S::Request, T::None, "8", "see asr.max_new_base"},
      {"asr.pass_seconds", "--max-pass-seconds", "float", S::Request, T::Lossy, "0",
       "split longer audio at quiet points (0 = one pass unless beyond the device's capacity): changes the output"},
      {"asr.fix_repetitions", "--no-fix-repetitions", "bool", S::Request, T::None, "true",
       "the reference's repetition clean-up of the transcript"},
      // real-time transcription (S8, StreamingTranscriber; qwen-asr's streaming defaults; the demo uses 1 / 4 / 5)
      {"asr.stream_chunk_s", "--chunk-s", "float", S::Session, T::None, "2",
       "live: seconds of audio per update (each update re-reads all audio so far)"},
      {"asr.stream_unfixed_chunks", "--unfixed-chunks", "int", S::Session, T::None, "2",
       "live: updates before the previous output is fed back as a fixed prefix"},
      {"asr.stream_unfixed_tokens", "--unfixed-tokens", "int", S::Session, T::None, "5",
       "live: tokens at the end of the previous output that each update may still revise"},
  };
  return r;
}

namespace {

const KnobSpec* spec(const std::string& key) {
  for (const auto& k : knobRegistry())
    if (k.key == key) return &k;
  return nullptr;
}

// bench mode (details doc "Modes"): forced values; a model may change / extend them (e2e_options.json
// "_bench_forced": e.g. speech to text runs to EOS like the reference and turns the encoder cache off)
const std::map<std::string, std::string>& benchForcedDefault() {
  static const std::map<std::string, std::string> f = {
      {"sampler.temperature", "0"}, {"stop.ignore_eos", "true"}, {"template.thinking", "off"}};
  return f;
}

std::string jsonScalar(const json::Value& v) {
  if (v.kind == json::Value::Kind::Bool) return v.boolean ? "true" : "false";
  if (v.isString()) return v.string;
  if (v.isNumber()) {
    if (std::floor(v.number) == v.number && std::fabs(v.number) < 1e15) return std::to_string(static_cast<int64_t>(v.number));
    char b[32];
    for (int prec = 1; prec <= 17; ++prec) {  // the shortest decimal that round-trips (Python's repr)
      std::snprintf(b, sizeof b, "%.*g", prec, v.number);
      if (std::strtod(b, nullptr) == v.number) break;
    }
    return b;
  }
  return {};
}

Status checkValue(const KnobSpec& s, const std::string& v) {
  char* end = nullptr;
  if (s.type == "int") {
    std::strtoll(v.c_str(), &end, 10);
    if (v.empty() || *end) return Status::error(s.key + ": not an integer: '" + v + "'");
  } else if (s.type == "float") {
    std::strtod(v.c_str(), &end);
    if (v.empty() || *end) return Status::error(s.key + ": not a number: '" + v + "'");
  } else if (s.type == "bool") {
    if (v != "true" && v != "false" && v != "1" && v != "0") return Status::error(s.key + ": not a boolean: '" + v + "'");
  } else if (s.type.rfind("enum:", 0) == 0) {
    std::string opts = s.type.substr(5) + "|";
    if (opts.find(v + "|") != 0 && opts.find("|" + v + "|") == std::string::npos)
      return Status::error(s.key + ": '" + v + "' is not one of " + s.type.substr(5));
  }
  return Status::ok();
}

bool sameValue(const KnobSpec& s, const std::string& a, const std::string& b) {
  if (s.type == "bool") {
    const auto t = [](const std::string& v) { return v == "true" || v == "1"; };
    return t(a) == t(b);
  }
  if (s.type == "float" || s.type == "int") return std::strtod(a.c_str(), nullptr) == std::strtod(b.c_str(), nullptr);
  return a == b;
}

std::string envName(const std::string& key) {
  std::string e = "LOKINFER_E2E_";
  for (char c : key) e += c == '.' ? '_' : static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return e;
}

}  // namespace

E2EConfig::E2EConfig(std::string device, std::string mode)
    : device_(std::move(device)), mode_(std::move(mode)), benchForced_(benchForcedDefault()) {
  for (const auto& k : knobRegistry()) layers_[k.key][Source::Builtin] = {k.builtin, Source::Builtin, "builtin"};
}

Status E2EConfig::applyModelDefaults(const json::Value& o) {
  // sections from least to most specific: "*" < "*/<mode>" < "<device>" < "<device>/<mode>"
  if (const json::Value& bf = o["_bench_forced"]; bf.isObject()) {
    for (const auto& [k, v] : bf.object) {
      const KnobSpec* sp = spec(k);
      if (!sp) return Status::error("e2e_options.json [_bench_forced]: unknown knob " + k);
      const std::string val = jsonScalar(v);
      LK_RETURN_IF_ERROR(checkValue(*sp, val));
      benchForced_[k] = val;
    }
  }
  for (const std::string& sec : {std::string("*"), "*/" + mode_, device_, device_ + "/" + mode_}) {
    const json::Value& s = o[sec];
    if (!s.isObject()) continue;
    for (const auto& [k, v] : s.object) {
      if (k.rfind("_", 0) == 0) continue;  // _why_ / _comment lines
      const KnobSpec* sp = spec(k);
      if (!sp) return Status::error("e2e_options.json [" + sec + "]: unknown knob " + k);
      const std::string val = jsonScalar(v);
      LK_RETURN_IF_ERROR(checkValue(*sp, val));
      layers_[k][Source::Model] = {val, Source::Model, "model e2e_options.json [" + sec + "]"};
    }
  }
  return Status::ok();
}

Status E2EConfig::applyFile(const std::string& path) {
  auto j = json::parseFile(path);
  if (!j) return j.status();
  if (!j->isObject()) return Status::error(path + ": a JSON object of knob -> value is expected");
  for (const auto& [k, v] : j->object) {
    const KnobSpec* sp = spec(k);
    if (!sp) return Status::error(path + ": unknown knob " + k);
    const std::string val = jsonScalar(v);
    LK_RETURN_IF_ERROR(checkValue(*sp, val));
    layers_[k][Source::File] = {val, Source::File, "config " + path};
  }
  return Status::ok();
}

void E2EConfig::applyEnv() {
  for (const auto& k : knobRegistry()) {
    const std::string n = envName(k.key);
    const char* v = std::getenv(n.c_str());
    if (v && *v) layers_[k.key][Source::Env] = {v, Source::Env, "env " + n};  // empty = unset (as RuntimeOptions::get)
  }
}

Status E2EConfig::setCli(const std::string& key, const std::string& value, const std::string& flag) {
  const KnobSpec* sp = spec(key);
  if (!sp) return Status::error("unknown e2e knob " + key);
  LK_RETURN_IF_ERROR(checkValue(*sp, value));
  layers_[key][Source::Cli] = {value, Source::Cli, "cli " + flag};
  return Status::ok();
}

Status E2EConfig::resolve(std::vector<std::string>& warnings) {
  resolved_.clear();
  std::string errors;
  for (auto& [key, ls] : layers_) {
    const KnobSpec* sp = spec(key);
    const Resolved& top = ls.rbegin()->second;  // highest source wins (std::map ordered by Source)
    for (const auto& [src, r] : ls) {
      if (src == Source::Builtin || src == Source::Model || src == top.source) continue;
      if (static_cast<int>(src) >= static_cast<int>(top.source)) continue;
      std::string line = "lokinfer: e2e option " + key + " = " + top.value + " (" + top.from + ") overrides " + r.value +
                         " (" + r.from + ")";
      warnings.push_back(line);
    }
    if (mode_ == "bench") {
      auto f = benchForced_.find(key);
      if (f != benchForced_.end()) {
        const bool userSet = top.source == Source::File || top.source == Source::Env || top.source == Source::Cli;
        if (userSet && !sameValue(*sp, top.value, f->second))
          errors += "  " + key + " = " + top.value + " (" + top.from + ") is not allowed in mode bench (forced " +
                    f->second + ")\n";
        resolved_[key] = {f->second, top.source, top.source == Source::Builtin ? "bench (forced)" : top.from};
        continue;
      }
      if (sp->tag == KnobTag::Lossy && top.source != Source::Builtin)
        errors += "  " + key + " (" + top.from + ") is lossy: not allowed in mode bench\n";
    }
    resolved_[key] = top;
  }
  if (!errors.empty()) return Status::error("invalid configuration:\n" + errors);
  return Status::ok();
}

const Resolved& E2EConfig::get(const std::string& key) const {
  static const Resolved none;
  auto it = resolved_.find(key);
  return it == resolved_.end() ? none : it->second;
}
double E2EConfig::num(const std::string& key) const { return std::strtod(get(key).value.c_str(), nullptr); }
bool E2EConfig::flag(const std::string& key) const { return get(key).value == "true" || get(key).value == "1"; }

std::string E2EConfig::toJson(bool withSources) const {
  std::string o = "{";
  bool first = true;
  for (const auto& [k, r] : resolved_) {
    o += std::string(first ? "" : ", ") + "\"" + k + "\": ";
    first = false;
    if (withSources) o += "{\"value\": \"" + r.value + "\", \"source\": \"" + r.from + "\"}";
    else o += "\"" + r.value + "\"";
  }
  return o + "}";
}

std::string E2EConfig::hash(const std::string& modelFilesSha) const {
  std::string canon = "device=" + device_ + ";mode=" + mode_ + ";model=" + modelFilesSha + ";";
  for (const auto& [k, r] : resolved_) {
    const KnobSpec* sp = spec(k);
    if (sp && sp->scope == KnobScope::Ux) continue;
    canon += k + "=" + r.value + ";";
  }
  unsigned char d[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(canon.data(), static_cast<CC_LONG>(canon.size()), d);
  static const char* hex = "0123456789abcdef";
  std::string s;
  for (unsigned char c : d) s += hex[c >> 4], s += hex[c & 15];
  return s;
}

void E2EConfig::applyTo(LoadOptions& lo) const {
  lo.ctxSize = static_cast<int>(num("ctx.size"));
  lo.pipelineDepth = static_cast<int>(num("decode.pipeline_depth"));
}

void E2EConfig::applyTo(GenerateRequest& r) const {
  r.sampling.temperature = num("sampler.temperature");
  r.sampling.topK = static_cast<int>(num("sampler.top_k"));
  r.sampling.topP = num("sampler.top_p");
  r.sampling.minP = num("sampler.min_p");
  r.sampling.repetitionPenalty = num("sampler.repeat_penalty");
  r.sampling.presencePenalty = num("sampler.presence_penalty");
  r.sampling.frequencyPenalty = num("sampler.frequency_penalty");
  r.sampling.seed = static_cast<uint64_t>(num("sampler.seed"));
  r.maxOutputTokens = static_cast<int>(num("gen.max_output_tokens"));
  r.ignoreEos = flag("stop.ignore_eos");
  r.keepCache = flag("kv.prefix_reuse");
  r.mediaCache = flag("media.cache");
  if (!str("template.date").empty()) {
    if (!r.templateKwargs.isObject()) r.templateKwargs.kind = json::Value::Kind::Object;
    json::Value v;
    v.kind = json::Value::Kind::String;
    v.string = str("template.date");
    r.templateKwargs.object["date_string"] = v;
  }
  // template.reasoning_effort -> the template's reasoning_effort kwarg (Mistral 5 Nano: low / high / max; the template
  // itself rejects other values). A value already in templateKwargs wins.
  if (const std::string& e = str("template.reasoning_effort"); !e.empty()) {
    if (!r.templateKwargs.isObject()) r.templateKwargs.kind = json::Value::Kind::Object;
    if (!r.templateKwargs.object.count("reasoning_effort")) {
      json::Value v;
      v.kind = json::Value::Kind::String;
      v.string = e;
      r.templateKwargs.object["reasoning_effort"] = v;
    }
  }
  // template.thinking: on / off -> the template's enable_thinking (Gemma 4, Qwen3.x); auto = the template's default.
  // A value the caller already put in templateKwargs (--template-kwargs) wins.
  if (const std::string& th = str("template.thinking"); th == "on" || th == "off") {
    if (!r.templateKwargs.isObject()) r.templateKwargs.kind = json::Value::Kind::Object;
    if (!r.templateKwargs.object.count("enable_thinking")) {
      json::Value v;
      v.kind = json::Value::Kind::Bool;
      v.boolean = th == "on";
      r.templateKwargs.object["enable_thinking"] = v;
    }
  }
}

}  // namespace lk::text
