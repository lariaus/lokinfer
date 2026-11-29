// Minimal JSON reader (phase 3: model manifests, later config.json / safetensors headers for the model cache).
// RFC 8259 values; numbers are doubles; strings are UTF-8 (\u escapes incl. surrogate pairs decoded). No exceptions.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "lokinfer/ir/status.h"

namespace lk::json {

struct Value {
  enum class Kind { Null, Bool, Number, String, Array, Object };
  Kind kind = Kind::Null;
  bool boolean = false;
  double number = 0.0;
  bool integral = false;  // parsed from an integer literal (no fraction / exponent) that fits int64: `integer` is exact
  int64_t integer = 0;
  std::string string;
  std::vector<Value> array;
  std::map<std::string, Value> object;  // duplicate keys: the last wins (keeping the first one's position in `order`)
  // Insertion order of `object`'s keys as parsed (Python dict order; chat templates render tool schemas in it). Code that
  // builds objects by hand may leave it empty: use keys(), which falls back to the map's sorted order for keys missing here.
  std::vector<std::string> order;

  bool isNull() const { return kind == Kind::Null; }
  bool isObject() const { return kind == Kind::Object; }
  bool isArray() const { return kind == Kind::Array; }
  bool isString() const { return kind == Kind::String; }
  bool isNumber() const { return kind == Kind::Number; }
  // Member access: a shared null Value when absent / not an object.
  const Value& operator[](std::string_view key) const;
  const Value& operator[](size_t i) const;
  int64_t asInt(int64_t def = 0) const { return kind == Kind::Number ? static_cast<int64_t>(number) : def; }
  double asDouble(double def = 0.0) const { return kind == Kind::Number ? number : def; }
  const std::string& asString() const;
  // The object's keys in insertion order (`order`, then any key not listed there in sorted order); empty if not an object.
  std::vector<const std::string*> keys() const;
};

Expected<Value> parse(std::string_view text);
Expected<Value> parseFile(const std::string& path);

}  // namespace lk::json

namespace lk::json {
// Serializes `v` (objects in key order; numbers integral when exact). indent < 0: compact.
std::string dump(const Value& v, int indent = 1);
}  // namespace lk::json
