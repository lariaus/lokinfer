// E2E pipeline configuration (docs/how-to-port-transformer-model.txt "E2E Pipeline Configurable"; design: details doc
// "E2E Pipeline Configurable"): one knob registry, per-model defaults (the model folder's e2e_options.json, sections
// "*" < "*/<mode>" < "<device>" < "<device>/<mode>"), and the precedence
//   built-in < model default < config file < environment (LOKINFER_E2E_<KEY>) < CLI
// with a warning on every override of a value a lower non-built-in layer set. Bench mode forces greedy / thinking off /
// ignore-EOS and rejects any user override of a forced knob (and any lossy knob); a model can change / extend the forced
// set (e2e_options.json "_bench_forced": speech to text runs to EOS as its reference and turns the encoder cache off). The resolved config has a hash
// (canonical JSON of every non-ux knob + the model's files): two rows with the same hash are comparable.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "lokinfer/ir/status.h"
#include "lokinfer/text/json.h"
#include "lokinfer/text/pipeline.h"

namespace lk::text {

enum class KnobScope { Load, Session, Request, Ux };
enum class KnobTag { Exact, Lossless, Lossy, Ux, None };
enum class Source { Builtin, Model, File, Env, Cli };
const char* sourceName(Source s);

struct KnobSpec {
  std::string key, cli, type;  // type: "int", "float", "bool", "string", "enum:a|b|c"
  KnobScope scope;
  KnobTag tag;
  std::string builtin, help;
};

// The registry (the docs table is generated from it).
const std::vector<KnobSpec>& knobRegistry();

struct Resolved {
  std::string value;
  Source source = Source::Builtin;
  std::string from;  // where it came from: "cli --temp", "env LOKINFER_E2E_SAMPLER_TEMPERATURE", "file x.json", ...
};

class E2EConfig {
 public:
  // `device`: mac-gpu / iphone-gpu ...; `mode`: chat / decode / bench.
  E2EConfig(std::string device, std::string mode);
  // Layers, applied in any order (precedence is by source, not call order).
  Status applyModelDefaults(const json::Value& e2eOptions);  // the folder's e2e_options.json
  Status applyFile(const std::string& path);
  void applyEnv();  // LOKINFER_E2E_<KEY upper, . -> _>
  Status setCli(const std::string& key, const std::string& value, const std::string& flag);
  // Validates (types, ranges, mode constraints); fills `warnings` with the override lines.
  Status resolve(std::vector<std::string>& warnings);

  const Resolved& get(const std::string& key) const;
  double num(const std::string& key) const;
  bool flag(const std::string& key) const;
  const std::string& str(const std::string& key) const { return get(key).value; }
  std::string toJson(bool withSources) const;      // resolved config
  std::string hash(const std::string& modelFilesSha) const;  // sha256 hex of the canonical non-ux config
  // The request / load settings this config implies.
  void applyTo(LoadOptions& lo) const;
  void applyTo(GenerateRequest& r) const;
  const std::string& mode() const { return mode_; }

 private:
  std::string device_, mode_;
  std::map<std::string, std::string> benchForced_;  // built-in, then the model's "_bench_forced"
  std::map<std::string, std::map<Source, Resolved>> layers_;  // key -> source -> value
  std::map<std::string, Resolved> resolved_;
};

}  // namespace lk::text
