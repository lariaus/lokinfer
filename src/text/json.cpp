// Minimal recursive-descent JSON reader (phase 3). Depth-limited (256) so hostile input can't overflow the stack.
#include "lokinfer/text/json.h"

#include <xlocale.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>

namespace lk::json {
namespace {

const Value kNull{};
const std::string kEmpty;

struct Parser {
  std::string_view s;
  size_t i = 0;
  std::string err;

  void ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
  }
  bool fail(const std::string& m) {
    if (err.empty()) err = m + " at offset " + std::to_string(i);
    return false;
  }
  bool lit(std::string_view w) {
    if (s.substr(i, w.size()) != w) return fail("bad literal");
    i += w.size();
    return true;
  }
  static void utf8(std::string& o, uint32_t c) {
    if (c < 0x80) {
      o += static_cast<char>(c);
    } else if (c < 0x800) {
      o += static_cast<char>(0xC0 | (c >> 6)), o += static_cast<char>(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
      o += static_cast<char>(0xE0 | (c >> 12)), o += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      o += static_cast<char>(0x80 | (c & 0x3F));
    } else {
      o += static_cast<char>(0xF0 | (c >> 18)), o += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
      o += static_cast<char>(0x80 | ((c >> 6) & 0x3F)), o += static_cast<char>(0x80 | (c & 0x3F));
    }
  }
  bool hex4(uint32_t& v) {
    if (i + 4 > s.size()) return fail("truncated \\u escape");
    v = 0;
    for (int k = 0; k < 4; ++k) {
      const char c = s[i++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
      else return fail("bad \\u escape");
    }
    return true;
  }
  bool str(std::string& o) {
    ++i;  // opening quote
    while (i < s.size()) {
      {  // a run of plain bytes is appended at once (request bodies are mostly long strings: file contents)
        size_t j = i;
        while (j < s.size() && s[j] != '"' && s[j] != '\\' && static_cast<unsigned char>(s[j]) >= 0x20) ++j;
        if (j > i) o.append(s.data() + i, j - i), i = j;
        if (i >= s.size()) break;
      }
      const char c = s[i++];
      if (c == '"') return true;
      if (static_cast<unsigned char>(c) < 0x20) return fail("control character in string");
      if (c != '\\') {
        o += c;
        continue;
      }
      if (i >= s.size()) break;
      const char e = s[i++];
      switch (e) {
        case '"': o += '"'; break;
        case '\\': o += '\\'; break;
        case '/': o += '/'; break;
        case 'b': o += '\b'; break;
        case 'f': o += '\f'; break;
        case 'n': o += '\n'; break;
        case 'r': o += '\r'; break;
        case 't': o += '\t'; break;
        case 'u': {
          uint32_t v;
          if (!hex4(v)) return false;
          if (v >= 0xD800 && v <= 0xDBFF && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
            const size_t save = i;
            i += 2;
            uint32_t lo;
            if (!hex4(lo)) return false;
            if (lo >= 0xDC00 && lo <= 0xDFFF) v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
            else i = save;  // lone high surrogate: keep it as U+FFFD below
          }
          if (v >= 0xD800 && v <= 0xDFFF) v = 0xFFFD;
          utf8(o, v);
          break;
        }
        default: return fail("bad escape");
      }
    }
    return fail("unterminated string");
  }
  bool value(Value& v, int depth) {
    if (depth > 256) return fail("nesting too deep");
    ws();
    if (i >= s.size()) return fail("unexpected end");
    const char c = s[i];
    if (c == '{') {
      v.kind = Value::Kind::Object;
      ++i;
      ws();
      if (i < s.size() && s[i] == '}') return ++i, true;
      while (true) {
        ws();
        if (i >= s.size() || s[i] != '"') return fail("expected a key");
        std::string k;
        if (!str(k)) return false;
        ws();
        if (i >= s.size() || s[i] != ':') return fail("expected ':'");
        ++i;
        Value m;
        if (!value(m, depth + 1)) return false;
        auto [it, inserted] = v.object.insert_or_assign(std::move(k), std::move(m));
        if (inserted) v.order.push_back(it->first);
        ws();
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i < s.size() && s[i] == '}') return ++i, true;
        return fail("expected ',' or '}'");
      }
    }
    if (c == '[') {
      v.kind = Value::Kind::Array;
      ++i;
      ws();
      if (i < s.size() && s[i] == ']') return ++i, true;
      while (true) {
        Value m;
        if (!value(m, depth + 1)) return false;
        v.array.push_back(std::move(m));
        ws();
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i < s.size() && s[i] == ']') return ++i, true;
        return fail("expected ',' or ']'");
      }
    }
    if (c == '"') return v.kind = Value::Kind::String, str(v.string);
    if (c == 't') return v.kind = Value::Kind::Bool, v.boolean = true, lit("true");
    if (c == 'f') return v.kind = Value::Kind::Bool, v.boolean = false, lit("false");
    if (c == 'n') return v.kind = Value::Kind::Null, lit("null");
    if (c == '-' || (c >= '0' && c <= '9')) {
      const size_t start = i;
      if (s[i] == '-') ++i;
      while (i < s.size() && ((s[i] >= '0' && s[i] <= '9') || s[i] == '.' || s[i] == 'e' || s[i] == 'E' || s[i] == '+' ||
                              s[i] == '-'))
        ++i;
      const std::string num(s.substr(start, i - start));
      char* end = nullptr;
      v.kind = Value::Kind::Number;
      static locale_t c = newlocale(LC_NUMERIC_MASK, "C", nullptr);  // a host app's comma-decimal locale must not matter
      v.number = strtod_l(num.c_str(), &end, c);
      if (end != num.c_str() + num.size()) return fail("bad number");
      if (num.find_first_of(".eE") == std::string::npos) {
        errno = 0;
        const long long iv = std::strtoll(num.c_str(), &end, 10);
        if (errno == 0 && end == num.c_str() + num.size()) v.integral = true, v.integer = iv;
      }
      return true;
    }
    return fail("unexpected character");
  }
};

}  // namespace

const Value& Value::operator[](std::string_view key) const {
  if (kind != Kind::Object) return kNull;
  auto it = object.find(std::string(key));
  return it == object.end() ? kNull : it->second;
}
const Value& Value::operator[](size_t idx) const {
  return kind == Kind::Array && idx < array.size() ? array[idx] : kNull;
}
const std::string& Value::asString() const { return kind == Kind::String ? string : kEmpty; }

std::vector<const std::string*> Value::keys() const {
  std::vector<const std::string*> out;
  if (kind != Kind::Object) return out;
  out.reserve(object.size());
  size_t listed = 0;
  for (const std::string& k : order) {
    auto it = object.find(k);
    if (it != object.end()) out.push_back(&it->first), ++listed;
  }
  if (listed != object.size() || listed != order.size()) {  // hand-built / edited object: add the keys `order` misses
    std::vector<const std::string*> seen = out;
    std::sort(seen.begin(), seen.end(), [](const std::string* a, const std::string* b) { return *a < *b; });
    for (const auto& [k, m] : object)
      if (!std::binary_search(seen.begin(), seen.end(), &k, [](const std::string* a, const std::string* b) { return *a < *b; }))
        out.push_back(&k);
  }
  return out;
}

Expected<Value> parse(std::string_view text) {
  Parser p{text, 0, {}};
  Value v;
  if (!p.value(v, 0)) return Status::error("JSON: " + p.err);
  p.ws();
  if (p.i != text.size()) return Status::error("JSON: trailing characters at offset " + std::to_string(p.i));
  return v;
}

Expected<Value> parseFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return Status::error("cannot open " + path);
  std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  auto v = parse(text);
  if (!v) return Status::error(path + ": " + v.status().message());
  return v;
}

}  // namespace lk::json

namespace lk::json {
namespace {
void esc(std::string& o, const std::string& s) {
  o += '"';
  for (unsigned char c : s) {
    if (c == '"') o += "\\\"";
    else if (c == '\\') o += "\\\\";
    else if (c == '\n') o += "\\n";
    else if (c == '\r') o += "\\r";
    else if (c == '\t') o += "\\t";
    else if (c < 0x20) {
      char b[8];
      std::snprintf(b, sizeof b, "\\u%04x", c);
      o += b;
    } else o += static_cast<char>(c);
  }
  o += '"';
}
void dumpTo(std::string& o, const Value& v, int indent, int depth) {
  const std::string nl = indent < 0 ? "" : "\n" + std::string(static_cast<size_t>((depth + 1) * indent), ' ');
  const std::string end = indent < 0 ? "" : "\n" + std::string(static_cast<size_t>(depth * indent), ' ');
  switch (v.kind) {
    case Value::Kind::Null: o += "null"; break;
    case Value::Kind::Bool: o += v.boolean ? "true" : "false"; break;
    case Value::Kind::Number: {
      char b[40];
      static locale_t c = newlocale(LC_NUMERIC_MASK, "C", nullptr);
      if (!std::isfinite(v.number))
        std::snprintf(b, sizeof b, "null");  // JSON has no NaN / Inf
      else if (std::abs(v.number) < 9e15 && v.number == std::floor(v.number))
        std::snprintf(b, sizeof b, "%lld", static_cast<long long>(v.number));
      else
        snprintf_l(b, sizeof b, c, "%.17g", v.number);
      o += b;
      break;
    }
    case Value::Kind::String: esc(o, v.string); break;
    case Value::Kind::Array: {
      o += '[';
      for (size_t i = 0; i < v.array.size(); ++i) {
        if (i) o += ',';
        o += nl;
        dumpTo(o, v.array[i], indent, depth + 1);
      }
      if (!v.array.empty()) o += end;
      o += ']';
      break;
    }
    case Value::Kind::Object: {
      o += '{';
      bool first = true;
      for (const auto& [k, m] : v.object) {
        if (!first) o += ',';
        first = false;
        o += nl;
        esc(o, k);
        o += indent < 0 ? ":" : ": ";
        dumpTo(o, m, indent, depth + 1);
      }
      if (!v.object.empty()) o += end;
      o += '}';
      break;
    }
  }
}
}  // namespace

std::string dump(const Value& v, int indent) {
  std::string o;
  dumpTo(o, v, indent, 0);
  return o;
}
}  // namespace lk::json
