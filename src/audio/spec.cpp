// AudioSpec <-> JSON (S2): a model folder's "inputs.audio" (docs/impl-notes/research-asr-e2e/frontend.md, the parameter
// schema). Only the values lokinfer implements are accepted; anything else fails with the key's name, so a new
// model's recipe never silently runs with a different front end.
#include <cmath>
#include <set>

#include "lokinfer/audio/audio.h"
#include "lokinfer/text/json.h"

namespace lk::audio {
namespace {

using json::Value;

Value num(double v) {
  Value x;
  x.kind = Value::Kind::Number;
  x.number = v;
  x.integral = std::floor(v) == v && std::fabs(v) < 9e15;
  x.integer = static_cast<int64_t>(v);
  return x;
}
Value str(const std::string& s) {
  Value x;
  x.kind = Value::Kind::String;
  x.string = s;
  return x;
}
Value boolean(bool b) {
  Value x;
  x.kind = Value::Kind::Bool;
  x.boolean = b;
  return x;
}
void put(Value& o, const std::string& k, Value v) {
  o.kind = Value::Kind::Object;
  if (!o.object.count(k)) o.order.push_back(k);
  o.object[k] = std::move(v);
}

Status checkKeys(const Value& o, const std::set<std::string>& allowed, const std::string& where) {
  if (!o.isObject()) return Status::error(where + ": expected an object");
  for (const std::string* k : o.keys())
    if (!allowed.count(*k)) return Status::error(where + ": unknown key '" + *k + "'");
  return Status::ok();
}

// Readers that keep the default when the key is absent and fail on a wrong type.
Status getInt(const Value& o, const char* k, int& out, const std::string& where) {
  const Value& v = o[k];
  if (v.isNull()) return Status::ok();
  if (!v.isNumber() || std::floor(v.number) != v.number) return Status::error(where + "." + k + ": expected an integer");
  out = static_cast<int>(v.number);
  return Status::ok();
}
Status getNum(const Value& o, const char* k, double& out, const std::string& where) {
  const Value& v = o[k];
  if (v.isNull()) return Status::ok();
  if (!v.isNumber()) return Status::error(where + "." + k + ": expected a number");
  out = v.number;
  return Status::ok();
}
Status getFloat(const Value& o, const char* k, float& out, const std::string& where) {
  double d = out;
  if (Status st = getNum(o, k, d, where); !st.isOk()) return st;
  out = static_cast<float>(d);
  return Status::ok();
}
Status getBool(const Value& o, const char* k, bool& out, const std::string& where) {
  const Value& v = o[k];
  if (v.isNull()) return Status::ok();
  if (v.kind != Value::Kind::Bool) return Status::error(where + "." + k + ": expected true / false");
  out = v.boolean;
  return Status::ok();
}
Status getStr(const Value& o, const char* k, std::string& out, const std::set<std::string>& allowed,
              const std::string& where) {
  const Value& v = o[k];
  if (v.isNull()) return Status::ok();
  if (!v.isString()) return Status::error(where + "." + k + ": expected a string");
  if (!allowed.empty() && !allowed.count(v.string)) return Status::error(where + "." + k + ": unsupported value '" + v.string + "'");
  out = v.string;
  return Status::ok();
}

#define LK_TRY(x)                      \
  do {                                 \
    if (Status st_ = (x); !st_.isOk()) \
      return st_;                      \
  } while (0)

}  // namespace

AudioSpec AudioSpec::qwen3Asr() { return AudioSpec{}; }

Expected<AudioSpec> AudioSpec::fromJson(const json::Value& v) {
  AudioSpec a;
  const std::string w = "inputs.audio";
  LK_TRY(checkKeys(v, {"sample_rate", "channels", "resample", "features", "mel", "tokens", "encoder_window_frames"}, w));
  LK_TRY(getInt(v, "sample_rate", a.sampleRate, w));
  if (a.sampleRate <= 0) return Status::error(w + ".sample_rate: must be positive");
  LK_TRY(getStr(v, "channels", a.channels, {"mean"}, w));
  LK_TRY(getStr(v, "resample", a.resample, {"kaiser_best"}, w));
  LK_TRY(getStr(v, "features", a.features, {"log_mel"}, w));
  LK_TRY(getStr(v, "tokens", a.tokens, {"qwen3_asr"}, w));
  LK_TRY(getInt(v, "encoder_window_frames", a.encoderWindowFrames, w));
  a.mel.sampleRate = a.sampleRate;
  const Value& m = v["mel"];
  if (!m.isNull()) {
    const std::string wm = w + ".mel";
    LK_TRY(checkKeys(m, {"n_mels", "n_fft", "hop_length", "min_samples", "pad_frames", "window", "periodic", "center",
                         "pad_mode", "drop_last_frame", "power", "mel_scale", "mel_norm", "f_min", "f_max", "log",
                         "log_floor", "floor_mode", "normalize", "dynamic_range", "offset", "scale", "pad_value"},
                     wm));
    MelSpec& s = a.mel;
    LK_TRY(getInt(m, "n_mels", s.nMels, wm));
    LK_TRY(getInt(m, "n_fft", s.nFft, wm));
    LK_TRY(getInt(m, "hop_length", s.hop, wm));
    LK_TRY(getInt(m, "min_samples", s.minSamples, wm));
    LK_TRY(getInt(m, "pad_frames", s.padFrames, wm));
    std::string window = "hann", padMode = "reflect", scale = "slaney", norm = "slaney", log = "log10", floorMode = "clamp",
                normalize = "whisper";
    LK_TRY(getStr(m, "window", window, {"hann", "hamming"}, wm));
    LK_TRY(getBool(m, "periodic", s.periodicWindow, wm));
    LK_TRY(getBool(m, "center", s.center, wm));
    LK_TRY(getStr(m, "pad_mode", padMode, {"reflect", "constant"}, wm));
    LK_TRY(getBool(m, "drop_last_frame", s.dropLastFrame, wm));
    LK_TRY(getFloat(m, "power", s.power, wm));
    LK_TRY(getStr(m, "mel_scale", scale, {"slaney", "htk"}, wm));
    LK_TRY(getStr(m, "mel_norm", norm, {"slaney", "none"}, wm));
    LK_TRY(getNum(m, "f_min", s.fMin, wm));
    LK_TRY(getNum(m, "f_max", s.fMax, wm));
    LK_TRY(getStr(m, "log", log, {"log10", "ln", "none"}, wm));
    LK_TRY(getFloat(m, "log_floor", s.logFloor, wm));
    LK_TRY(getStr(m, "floor_mode", floorMode, {"clamp", "add"}, wm));
    LK_TRY(getStr(m, "normalize", normalize, {"whisper", "none"}, wm));
    LK_TRY(getFloat(m, "dynamic_range", s.dynamicRange, wm));
    LK_TRY(getFloat(m, "offset", s.normOffset, wm));
    LK_TRY(getFloat(m, "scale", s.normScale, wm));
    LK_TRY(getFloat(m, "pad_value", s.padValue, wm));
    s.window = window == "hann" ? MelSpec::Window::Hann : MelSpec::Window::Hamming;
    s.reflectPad = padMode == "reflect";
    s.melScale = scale == "slaney" ? MelSpec::MelScale::Slaney : MelSpec::MelScale::Htk;
    s.slaneyNorm = norm == "slaney";
    s.log = log == "log10" ? MelSpec::Log::Log10 : log == "ln" ? MelSpec::Log::Ln : MelSpec::Log::None;
    s.floorAdd = floorMode == "add";
    s.norm = normalize == "whisper" ? MelSpec::Norm::Whisper : MelSpec::Norm::None;
    if (s.nMels <= 0 || s.nFft <= 1 || s.hop <= 0 || s.minSamples < 0 || s.padFrames <= 0)
      return Status::error(wm + ": n_mels, n_fft, hop_length, pad_frames must be positive");
    if (s.power <= 0) return Status::error(wm + ".power: must be positive");
    if (s.fMax > a.sampleRate / 2.0 || s.fMin < 0 || (s.fMax > 0 && s.fMin >= s.fMax))
      return Status::error(wm + ": need 0 <= f_min < f_max <= sample_rate / 2");
  }
  if (a.encoderWindowFrames < 0) return Status::error(w + ".encoder_window_frames: must be >= 0");
  return a;
}

json::Value AudioSpec::toJson() const {
  Value v, m;
  const MelSpec& s = mel;
  put(m, "n_mels", num(s.nMels));
  put(m, "n_fft", num(s.nFft));
  put(m, "hop_length", num(s.hop));
  put(m, "min_samples", num(s.minSamples));
  put(m, "pad_frames", num(s.padFrames));
  put(m, "window", str(s.window == MelSpec::Window::Hann ? "hann" : "hamming"));
  put(m, "periodic", boolean(s.periodicWindow));
  put(m, "center", boolean(s.center));
  put(m, "pad_mode", str(s.reflectPad ? "reflect" : "constant"));
  put(m, "drop_last_frame", boolean(s.dropLastFrame));
  put(m, "power", num(s.power));
  put(m, "mel_scale", str(s.melScale == MelSpec::MelScale::Slaney ? "slaney" : "htk"));
  put(m, "mel_norm", str(s.slaneyNorm ? "slaney" : "none"));
  put(m, "f_min", num(s.fMin));
  put(m, "f_max", num(s.fMax));
  put(m, "log", str(s.log == MelSpec::Log::Log10 ? "log10" : s.log == MelSpec::Log::Ln ? "ln" : "none"));
  put(m, "log_floor", num(s.logFloor));
  put(m, "floor_mode", str(s.floorAdd ? "add" : "clamp"));
  put(m, "normalize", str(s.norm == MelSpec::Norm::Whisper ? "whisper" : "none"));
  put(m, "dynamic_range", num(s.dynamicRange));
  put(m, "offset", num(s.normOffset));
  put(m, "scale", num(s.normScale));
  put(m, "pad_value", num(s.padValue));
  put(v, "sample_rate", num(sampleRate));
  put(v, "channels", str(channels));
  put(v, "resample", str(resample));
  put(v, "features", str(features));
  put(v, "mel", m);
  put(v, "tokens", str(tokens));
  put(v, "encoder_window_frames", num(encoderWindowFrames));
  return v;
}

}  // namespace lk::audio
