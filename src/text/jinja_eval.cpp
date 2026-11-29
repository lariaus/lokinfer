// Chat-template evaluator: Python / jinja2 value semantics, statements, filters, tests, str / dict / list methods,
// HF's globals (raise_exception, strftime_now) and tojson. See the design note in jinja.cpp.
#include <xlocale.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>

#include "jinja_internal.h"

namespace lk::text::jinja_detail {

// ---------------------------------------------------------------------------------------------------------------------
// Str

void Str::append(std::string_view t, bool user) {
  if (t.empty()) return;
  if (!user && spans.empty()) {
    s.append(t);
    return;
  }
  if (spans.empty() && !s.empty()) spans.push_back({static_cast<uint32_t>(s.size()), false});
  s.append(t);
  if (!spans.empty() && spans.back().user == user) spans.back().end = static_cast<uint32_t>(s.size());
  else spans.push_back({static_cast<uint32_t>(s.size()), user});
}
void Str::append(const Str& o) {
  if (o.spans.empty()) return append(std::string_view(o.s), false);
  o.forEachRun([&](std::string_view t, bool u) { append(t, u); });
}
void Str::appendRange(const Str& o, size_t pos, size_t len) {
  if (len == 0) return;
  if (o.spans.empty()) return append(std::string_view(o.s).substr(pos, len), false);
  const size_t end = pos + len;
  size_t b = 0;
  for (const Span& x : o.spans) {
    const size_t lo = std::max(b, pos), hi = std::min<size_t>(x.end, end);
    if (lo < hi) append(std::string_view(o.s).substr(lo, hi - lo), x.user);
    b = x.end;
    if (b >= end) break;
  }
}

Val Val::str(std::string s, bool user) {
  auto p = std::make_shared<Str>();
  p->s = std::move(s);
  if (user && !p->s.empty()) p->spans.push_back({static_cast<uint32_t>(p->s.size()), true});
  return str(std::shared_ptr<const Str>(std::move(p)));
}
Val Val::list(std::shared_ptr<List> l) {
  Val v;
  v.k = K::List;
  v.p = std::move(l);
  return v;
}
Val Val::dict(std::shared_ptr<Dict> d, bool ns) {
  Val v;
  v.k = ns ? K::NS : K::Dict;
  v.p = std::move(d);
  return v;
}

namespace {

Val strVal(Str s) { return Val::str(std::make_shared<const Str>(std::move(s))); }
Val tuple(std::vector<Val> items) {
  auto l = std::make_shared<List>();
  l->items = std::move(items);
  l->tuple = true;
  return Val::list(std::move(l));
}
Val listOf(std::vector<Val> items) {
  auto l = std::make_shared<List>();
  l->items = std::move(items);
  return Val::list(std::move(l));
}
bool isAscii(std::string_view s) {
  for (unsigned char c : s)
    if (c >= 0x80) return false;
  return true;
}
// Byte offsets of each code point, plus the end.
std::vector<size_t> cpOffsets(std::string_view s) {
  std::vector<size_t> o;
  o.reserve(s.size() + 1);
  size_t i = 0;
  while (i < s.size()) o.push_back(i), utf8Next(s, i);
  o.push_back(s.size());
  return o;
}
size_t cpCount(std::string_view s) {
  if (isAscii(s)) return s.size();
  size_t n = 0;
  for (unsigned char c : s)
    if ((c & 0xC0) != 0x80) ++n;
  return n;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Dict

namespace {
bool pyEq(const Val& a, const Val& b);
}

const Val* Dict::find(std::string_view key) const {
  for (const auto& [k, v] : items)
    if (k.k == K::Str && k.s().s == key) return &v;
  return nullptr;
}
const Val* Dict::find(const Val& key) const {
  if (key.k == K::Str) return find(std::string_view(key.s().s));
  for (const auto& [k, v] : items)
    if (pyEq(k, key)) return &v;
  return nullptr;
}
void Dict::set(const Val& key, Val v) {
  for (auto& [k, x] : items)
    if (pyEq(k, key)) {
      x = std::move(v);
      return;
    }
  items.emplace_back(key, std::move(v));
}

// ---------------------------------------------------------------------------------------------------------------------
// Python formatting

std::string pyFloatRepr(double v) {
  if (std::isnan(v)) return "nan";
  if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
  if (v == 0) return std::signbit(v) ? "-0.0" : "0.0";
  char buf[64];
  auto r = std::to_chars(buf, buf + sizeof buf, v, std::chars_format::scientific);
  std::string sci(buf, r.ptr);  // [-]d[.ddd]e[+-]XX
  std::string out;
  size_t p = 0;
  if (sci[0] == '-') out += '-', p = 1;
  const size_t e = sci.find('e');
  std::string digits;
  for (size_t k = p; k < e; ++k)
    if (sci[k] != '.') digits += sci[k];
  const int exp10 = std::atoi(sci.c_str() + e + 1);
  const int decpt = exp10 + 1;  // value = 0.DIGITS * 10^decpt
  if (decpt <= -4 || decpt > 16) {
    out += digits[0];
    if (digits.size() > 1) out += '.', out += digits.substr(1);
    char eb[16];
    std::snprintf(eb, sizeof eb, "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10));
    out += eb;
  } else if (decpt <= 0) {
    out += "0.";
    out += std::string(static_cast<size_t>(-decpt), '0');
    out += digits;
  } else if (static_cast<size_t>(decpt) >= digits.size()) {
    out += digits;
    out += std::string(static_cast<size_t>(decpt) - digits.size(), '0');
    out += ".0";
  } else {
    out += digits.substr(0, static_cast<size_t>(decpt));
    out += '.';
    out += digits.substr(static_cast<size_t>(decpt));
  }
  return out;
}

namespace {

// Python's str.isprintable() approximation (for repr): control, format, separator (except ' '), private-use chars.
bool pyPrintable(uint32_t c) {
  if (c < 0x20 || (c >= 0x7F && c <= 0xA0) || c == 0xAD) return false;
  if (c == 0x1680 || (c >= 0x2000 && c <= 0x200F) || (c >= 0x2028 && c <= 0x202F) || (c >= 0x205F && c <= 0x2064) ||
      c == 0x3000 || c == 0xFEFF || (c >= 0xFFF9 && c <= 0xFFFB) || (c >= 0xD800 && c <= 0xF8FF) ||
      (c >= 0xF0000) || c == 0x061C || c == 0x180E || (c >= 0x2066 && c <= 0x206F))
    return false;
  return true;
}

void pyReprStr(Str& out, const Str& s) {
  const bool hasSq = s.s.find('\'') != std::string::npos, hasDq = s.s.find('"') != std::string::npos;
  const char q = hasSq && !hasDq ? '"' : '\'';
  out.append(std::string_view(&q, 1), false);
  s.forEachRun([&](std::string_view t, bool user) {
    std::string o;
    size_t i = 0;
    while (i < t.size()) {
      const uint32_t c = utf8Next(t, i);
      if (c == static_cast<uint32_t>(q) || c == '\\') o += '\\', o += static_cast<char>(c);
      else if (c == '\n') o += "\\n";
      else if (c == '\r') o += "\\r";
      else if (c == '\t') o += "\\t";
      else if (!pyPrintable(c)) {
        char b[16];
        if (c < 0x100) std::snprintf(b, sizeof b, "\\x%02x", c);
        else if (c < 0x10000) std::snprintf(b, sizeof b, "\\u%04x", c);
        else std::snprintf(b, sizeof b, "\\U%08x", c);
        o += b;
      } else utf8Append(o, c);
    }
    out.append(o, user);
  });
  out.append(std::string_view(&q, 1), false);
}

const char* typeName(const Val& v) {
  switch (v.k) {
    case K::Undef: return "Undefined";
    case K::None: return "NoneType";
    case K::Bool: return "bool";
    case K::Int: return "int";
    case K::Float: return "float";
    case K::Str: return "str";
    case K::List: return v.l().tuple ? "tuple" : "list";
    case K::Dict: return "dict";
    case K::NS: return "Namespace";
    case K::Macro: return "Macro";
    case K::Func: return "builtin_function_or_method";
    case K::Loop: return "LoopContext";
  }
  return "object";
}

void pyStr(Str& out, const Val& v, bool repr);

void pyReprInto(Str& out, const Val& v) {
  if (v.k == K::Str) return pyReprStr(out, v.s());
  if (v.k == K::Undef) return out.append("Undefined", false);
  pyStr(out, v, true);
}

void pyStr(Str& out, const Val& v, bool repr) {
  switch (v.k) {
    case K::Undef: return;
    case K::None: return out.append("None", false);
    case K::Bool: return out.append(v.b ? "True" : "False", false);
    case K::Int: return out.append(std::to_string(v.i), false);
    case K::Float: return out.append(pyFloatRepr(v.f), false);
    case K::Str:
      if (repr) return pyReprStr(out, v.s());
      return out.append(v.s());
    case K::List: {
      const List& l = v.l();
      out.append(l.tuple ? "(" : "[", false);
      for (size_t i = 0; i < l.items.size(); ++i) {
        if (i) out.append(", ", false);
        pyReprInto(out, l.items[i]);
      }
      if (l.tuple && l.items.size() == 1) out.append(",", false);
      out.append(l.tuple ? ")" : "]", false);
      return;
    }
    case K::Dict:
    case K::NS: {
      if (v.k == K::NS) out.append("<Namespace ", false);
      out.append("{", false);
      bool first = true;
      for (const auto& [k, x] : v.d().items) {
        if (!first) out.append(", ", false);
        first = false;
        pyReprInto(out, k);
        out.append(": ", false);
        pyReprInto(out, x);
      }
      out.append("}", false);
      if (v.k == K::NS) out.append(">", false);
      return;
    }
    case K::Macro: return out.append("<Macro '" + v.macro().name + "'>", false);
    case K::Func: return out.append("<built-in method " + v.fn().name + ">", false);
    case K::Loop: return out.append("<LoopContext>", false);
  }
}

Str toStr(const Val& v) {
  Str o;
  pyStr(o, v, false);
  return o;
}

bool truthy(const Val& v) {
  switch (v.k) {
    case K::Undef:
    case K::None: return false;
    case K::Bool: return v.b;
    case K::Int: return v.i != 0;
    case K::Float: return v.f != 0;
    case K::Str: return !v.s().s.empty();
    case K::List: return !v.l().items.empty();
    case K::Dict: return !v.d().items.empty();
    default: return true;
  }
}

double numOf(const Val& v) { return v.k == K::Float ? v.f : v.k == K::Int ? static_cast<double>(v.i) : (v.b ? 1.0 : 0.0); }
int64_t intOf(const Val& v) { return v.k == K::Int ? v.i : v.k == K::Bool ? (v.b ? 1 : 0) : static_cast<int64_t>(v.f); }

bool pyEq(const Val& a, const Val& b) {
  if (a.isNumber() && b.isNumber()) {
    if (a.k != K::Float && b.k != K::Float) return intOf(a) == intOf(b);
    return numOf(a) == numOf(b);
  }
  if (a.k != b.k) return false;
  switch (a.k) {
    case K::Undef:
    case K::None: return true;
    case K::Str: return a.s().s == b.s().s;
    case K::List: {
      const List &x = a.l(), &y = b.l();
      if (x.tuple != y.tuple || x.items.size() != y.items.size()) return false;
      for (size_t i = 0; i < x.items.size(); ++i)
        if (!pyEq(x.items[i], y.items[i])) return false;
      return true;
    }
    case K::Dict: {
      const Dict &x = a.d(), &y = b.d();
      if (x.items.size() != y.items.size()) return false;
      for (const auto& [k, v] : x.items) {
        const Val* o = y.find(k);
        if (!o || !pyEq(v, *o)) return false;
      }
      return true;
    }
    default: return a.p == b.p;
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Case mapping (ASCII, Latin-1, Greek, Cyrillic: the scripts chat templates and their inputs realistically case-map).

uint32_t cpUpper(uint32_t c) {
  if (c >= 'a' && c <= 'z') return c - 32;
  if (c < 0x80) return c;
  if (c == 0xB5) return 0x39C;
  if ((c >= 0xE0 && c <= 0xFE && c != 0xF7)) return c - 32;
  if (c == 0xFF) return 0x178;
  if (c >= 0x100 && c <= 0x17F && c != 0x130 && c != 0x131 && c != 0x138 && c != 0x149 && c != 0x17F) {
    const bool pairEven = (c >= 0x139 && c <= 0x148) || (c >= 0x179 && c <= 0x17E);
    if (pairEven) return (c % 2 == 0) ? c - 1 : c;
    return (c % 2 == 1) ? c - 1 : c;
  }
  if (c >= 0x3B1 && c <= 0x3C9 && c != 0x3C2) return c - 32;
  if (c == 0x3C2) return 0x3A3;
  if (c >= 0x430 && c <= 0x44F) return c - 32;
  if (c >= 0x450 && c <= 0x45F) return c - 80;
  return c;
}
uint32_t cpLower(uint32_t c) {
  if (c >= 'A' && c <= 'Z') return c + 32;
  if (c < 0x80) return c;
  if (c >= 0xC0 && c <= 0xDE && c != 0xD7) return c + 32;
  if (c == 0x178) return 0xFF;
  if (c >= 0x100 && c <= 0x17F && c != 0x130 && c != 0x131 && c != 0x138 && c != 0x149 && c != 0x17F) {
    const bool pairEven = (c >= 0x139 && c <= 0x148) || (c >= 0x179 && c <= 0x17E);
    if (pairEven) return (c % 2 == 1) ? c + 1 : c;
    return (c % 2 == 0) ? c + 1 : c;
  }
  if (c >= 0x391 && c <= 0x3A9 && c != 0x3A2) return c + 32;
  if (c >= 0x410 && c <= 0x42F) return c + 32;
  if (c >= 0x400 && c <= 0x40F) return c + 80;
  return c;
}
bool cpIsUpper(uint32_t c) { return cpLower(c) != c; }
bool cpIsLower(uint32_t c) { return cpUpper(c) != c || c == 0xDF; }
bool cpIsAlpha(uint32_t c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= 0xC0 && c != 0xD7 && c != 0xF7 && !pyIsSpace(c) && pyPrintable(c) && !(c >= 0x2000 && c <= 0x2BFF) && !(c >= 0x3000 && c <= 0x303F) && !(c >= 0xFF00 && c <= 0xFF20));
}
bool cpIsDigit(uint32_t c) { return c >= '0' && c <= '9'; }

// Maps each code point (keeping spans).
template <typename F>
Str mapChars(const Str& s, F&& f) {
  Str o;
  s.forEachRun([&](std::string_view t, bool user) {
    std::string r;
    r.reserve(t.size());
    size_t i = 0;
    while (i < t.size()) utf8Append(r, f(utf8Next(t, i)));
    o.append(r, user);
  });
  return o;
}

// ---------------------------------------------------------------------------------------------------------------------
// The interpreter

struct Frame {
  Frame* parent = nullptr;
  std::vector<std::pair<std::string, Val>> vars;
  Val* findLocal(std::string_view n) {
    for (auto& [k, v] : vars)
      if (k == n) return &v;
    return nullptr;
  }
  Val* find(std::string_view n) {
    for (Frame* f = this; f; f = f->parent)
      if (Val* v = f->findLocal(n)) return v;
    return nullptr;
  }
  void set(std::string_view n, Val v) {
    if (Val* x = findLocal(n)) *x = std::move(v);
    else vars.emplace_back(std::string(n), std::move(v));
  }
};

enum class Flow { Ok, Break, Continue, Err };

struct Args {
  std::vector<Val> pos;
  std::vector<std::pair<std::string, Val>> kw;
  const Val* get(size_t i, std::string_view name) const {
    if (i < pos.size()) return &pos[i];
    for (const auto& [k, v] : kw)
      if (k == name) return &v;
    return nullptr;
  }
};

struct Interp {
  const TemplateOptions& opt;
  Frame globals, root;
  Str* out = nullptr;
  bool failed = false;
  std::string err;
  int depth = 0;
  const Val* placeholder = nullptr;

  explicit Interp(const TemplateOptions& o) : opt(o) { root.parent = &globals; }

  // ---- errors
  template <typename P>
  Val fail(const P& at, std::string m) {
    if (!failed) {
      failed = true;
      err = std::to_string(at.line) + ":" + std::to_string(at.col) + ": " + m;
    }
    return {};
  }
  Val raise(std::string m) {  // raise_exception: the exact message
    if (!failed) failed = true, err = std::move(m);
    return {};
  }
  static std::string describe(const Expr& e) {
    if (e.op == Op::Name) return "'" + e.name + "'";
    if (e.op == Op::GetAttr) return describe(*e.kids[0]) + "." + e.name;
    if (e.op == Op::GetItem) return describe(*e.kids[0]) + "[...]";
    return "value";
  }
  Val undefErr(const Expr& at, const Expr& what) { return fail(at, describe(what) + " is undefined"); }

  static Val func(std::string name, Val self = {}, bool method = false) {
    auto f = std::make_shared<Func>();
    f->name = std::move(name);
    f->self = std::move(self);
    f->method = method;
    Val v;
    v.k = K::Func;
    v.p = std::move(f);
    return v;
  }

  // ---- expressions
  Val eval(const Expr& e, Frame& f) {
    if (failed) return {};
    switch (e.op) {
      case Op::Const: return e.value;
      case Op::Placeholder: return placeholder ? *placeholder : Val{};
      case Op::Name: {
        if (Val* v = f.find(e.name)) return *v;
        return {};
      }
      case Op::GetAttr: {
        Val o = eval(*e.kids[0], f);
        if (failed) return {};
        if (o.isUndef()) return undefErr(e, *e.kids[0]);
        return getAttr(o, e.name);
      }
      case Op::GetItem: {
        Val o = eval(*e.kids[0], f);
        if (failed) return {};
        if (o.isUndef()) return undefErr(e, *e.kids[0]);
        if (e.kids[1]->op == Op::Slice) return slice(e, o, *e.kids[1], f);
        Val k = eval(*e.kids[1], f);
        if (failed) return {};
        return getItem(o, k);
      }
      case Op::Slice: return fail(e, "unexpected slice");
      case Op::Call: return call(e, f);
      case Op::Filter: return filter(e, f);
      case Op::Test: return test(e, f);
      case Op::Not: {
        Val x = eval(*e.kids[0], f);
        if (failed) return {};
        return Val::boolean(!truthy(x));
      }
      case Op::Neg:
      case Op::Pos: {
        Val x = eval(*e.kids[0], f);
        if (failed) return {};
        if (x.isUndef()) return undefErr(e, *e.kids[0]);
        if (x.k == K::Float) return Val::flt(e.op == Op::Neg ? -x.f : x.f);
        if (x.k == K::Int || x.k == K::Bool) return Val::integer(e.op == Op::Neg ? -intOf(x) : intOf(x));
        return fail(e, std::string("bad operand type for unary ") + (e.op == Op::Neg ? "-" : "+") + ": '" + typeName(x) + "'");
      }
      case Op::Add:
      case Op::Sub:
      case Op::Mul:
      case Op::Div:
      case Op::FloorDiv:
      case Op::Mod:
      case Op::Pow: {
        Val a = eval(*e.kids[0], f);
        if (failed) return {};
        Val b = eval(*e.kids[1], f);
        if (failed) return {};
        if (a.isUndef()) return undefErr(e, *e.kids[0]);
        if (b.isUndef()) return undefErr(e, *e.kids[1]);
        return arith(e, e.op, a, b);
      }
      case Op::Concat: {
        Str s;
        for (const auto& k : e.kids) {
          Val x = eval(*k, f);
          if (failed) return {};
          pyStr(s, x, false);
        }
        return strVal(std::move(s));
      }
      case Op::And: {
        Val a = eval(*e.kids[0], f);
        if (failed || !truthy(a)) return a;
        return eval(*e.kids[1], f);
      }
      case Op::Or: {
        Val a = eval(*e.kids[0], f);
        if (failed || truthy(a)) return a;
        return eval(*e.kids[1], f);
      }
      case Op::Compare: {
        Val a = eval(*e.kids[0], f);
        for (size_t k = 0; k < e.cmps.size(); ++k) {
          if (failed) return {};
          Val b = eval(*e.kids[k + 1], f);
          if (failed) return {};
          const Val r = compare(e, e.cmps[k], a, b);
          if (failed) return {};
          if (!r.b) return r;
          a = std::move(b);
        }
        return Val::boolean(true);
      }
      case Op::CondExpr: {
        Val c = eval(*e.kids[0], f);
        if (failed) return {};
        if (truthy(c)) return eval(*e.kids[1], f);
        return e.kids[2] ? eval(*e.kids[2], f) : Val{};
      }
      case Op::ListLit:
      case Op::TupleLit: {
        std::vector<Val> items;
        items.reserve(e.kids.size());
        for (const auto& k : e.kids) {
          items.push_back(eval(*k, f));
          if (failed) return {};
        }
        return e.op == Op::TupleLit ? tuple(std::move(items)) : listOf(std::move(items));
      }
      case Op::DictLit: {
        auto d = std::make_shared<Dict>();
        for (size_t k = 0; k + 1 < e.kids.size(); k += 2) {
          Val key = eval(*e.kids[k], f);
          if (failed) return {};
          Val v = eval(*e.kids[k + 1], f);
          if (failed) return {};
          if (key.k == K::List && !key.l().tuple) return fail(e, "unhashable type: 'list'");
          if (key.k == K::Dict) return fail(e, "unhashable type: 'dict'");
          d->set(key, std::move(v));
        }
        return Val::dict(std::move(d));
      }
    }
    return {};
  }

  Val compare(const Expr& e, Cmp c, const Val& a, const Val& b) {
    switch (c) {
      case Cmp::Eq: return Val::boolean(pyEq(a, b));
      case Cmp::Ne: return Val::boolean(!pyEq(a, b));
      case Cmp::In:
      case Cmp::NotIn: {
        const Val r = contains(e, b, a);
        if (failed) return {};
        return Val::boolean(c == Cmp::In ? r.b : !r.b);
      }
      default: break;
    }
    if (a.isUndef() || b.isUndef()) return fail(e, "'Undefined' cannot be compared");
    int r = 0;
    if (!order(a, b, r)) {
      static const char* names[] = {"==", "!=", "<", "<=", ">", ">="};
      return fail(e, std::string("'") + names[static_cast<int>(c)] + "' not supported between instances of '" + typeName(a) +
                         "' and '" + typeName(b) + "'");
    }
    switch (c) {
      case Cmp::Lt: return Val::boolean(r < 0);
      case Cmp::Le: return Val::boolean(r <= 0);
      case Cmp::Gt: return Val::boolean(r > 0);
      default: return Val::boolean(r >= 0);
    }
  }
  // Python ordering; false when the types don't order.
  static bool order(const Val& a, const Val& b, int& r) {
    if (a.isNumber() && b.isNumber()) {
      if (a.k != K::Float && b.k != K::Float) {
        const int64_t x = intOf(a), y = intOf(b);
        r = x < y ? -1 : x > y ? 1 : 0;
      } else {
        const double x = numOf(a), y = numOf(b);
        r = x < y ? -1 : x > y ? 1 : 0;
      }
      return true;
    }
    if (a.k == K::Str && b.k == K::Str) {
      const int c = a.s().s.compare(b.s().s);
      r = c < 0 ? -1 : c > 0 ? 1 : 0;
      return true;
    }
    if (a.k == K::List && b.k == K::List && a.l().tuple == b.l().tuple) {
      const auto &x = a.l().items, &y = b.l().items;
      for (size_t i = 0; i < x.size() && i < y.size(); ++i) {
        if (pyEq(x[i], y[i])) continue;
        return order(x[i], y[i], r);
      }
      r = x.size() < y.size() ? -1 : x.size() > y.size() ? 1 : 0;
      return true;
    }
    return false;
  }
  Val contains(const Expr& e, const Val& seq, const Val& x) {
    switch (seq.k) {
      case K::Undef: return Val::boolean(false);
      case K::Str:
        if (x.k != K::Str)
          return fail(e, std::string("'in <string>' requires string as left operand, not ") + typeName(x));
        return Val::boolean(seq.s().s.find(x.s().s) != std::string::npos);
      case K::List:
        for (const Val& v : seq.l().items)
          if (pyEq(v, x)) return Val::boolean(true);
        return Val::boolean(false);
      case K::Dict: return Val::boolean(seq.d().find(x) != nullptr);
      default: return fail(e, std::string("argument of type '") + typeName(seq) + "' is not iterable");
    }
  }

  Val arith(const Expr& e, Op op, const Val& a, const Val& b) {
    const char* sym = op == Op::Add ? "+" : op == Op::Sub ? "-" : op == Op::Mul ? "*" : op == Op::Div ? "/" : op == Op::FloorDiv ? "//" : op == Op::Mod ? "%" : "**";
    auto bad = [&]() {
      return fail(e, std::string("unsupported operand type(s) for ") + sym + ": '" + typeName(a) + "' and '" + typeName(b) + "'");
    };
    if (a.isNumber() && b.isNumber()) {
      const bool ints = a.k != K::Float && b.k != K::Float;
      const int64_t x = intOf(a), y = intOf(b);
      const double fx = numOf(a), fy = numOf(b);
      switch (op) {
        case Op::Add: return ints ? Val::integer(x + y) : Val::flt(fx + fy);
        case Op::Sub: return ints ? Val::integer(x - y) : Val::flt(fx - fy);
        case Op::Mul: return ints ? Val::integer(x * y) : Val::flt(fx * fy);
        case Op::Div:
          if (fy == 0) return fail(e, "division by zero");
          return Val::flt(fx / fy);
        case Op::FloorDiv:
          if (fy == 0) return fail(e, "integer division or modulo by zero");
          if (ints) {
            int64_t q = x / y;
            if ((x % y != 0) && ((x < 0) != (y < 0))) --q;
            return Val::integer(q);
          }
          return Val::flt(std::floor(fx / fy));
        case Op::Mod:
          if (fy == 0) return fail(e, "integer division or modulo by zero");
          if (ints) {
            int64_t m = x % y;
            if (m != 0 && ((m < 0) != (y < 0))) m += y;
            return Val::integer(m);
          } else {
            double m = std::fmod(fx, fy);
            if (m != 0 && ((m < 0) != (fy < 0))) m += fy;
            return Val::flt(m);
          }
        case Op::Pow:
          if (ints && y >= 0) {
            int64_t r = 1, base = x;
            for (int64_t k = y; k > 0; k >>= 1) {
              if (k & 1) r *= base;
              base *= base;
            }
            return Val::integer(r);
          }
          return Val::flt(std::pow(fx, fy));
        default: break;
      }
    }
    if (op == Op::Add) {
      if (a.k == K::Str && b.k == K::Str) {
        Str s;
        s.s.reserve(a.s().s.size() + b.s().s.size());
        s.append(a.s()), s.append(b.s());
        return strVal(std::move(s));
      }
      if (a.k == K::List && b.k == K::List && a.l().tuple == b.l().tuple) {
        std::vector<Val> items = a.l().items;
        items.insert(items.end(), b.l().items.begin(), b.l().items.end());
        return a.l().tuple ? tuple(std::move(items)) : listOf(std::move(items));
      }
      return bad();
    }
    if (op == Op::Mul) {
      const Val* seq = (a.k == K::Str || a.k == K::List) ? &a : (b.k == K::Str || b.k == K::List) ? &b : nullptr;
      const Val* n = seq == &a ? &b : &a;
      if (seq && (n->k == K::Int || n->k == K::Bool)) {
        const int64_t times = std::max<int64_t>(0, intOf(*n));
        if (seq->k == K::Str) {
          Str s;
          for (int64_t k = 0; k < times; ++k) s.append(seq->s());
          return strVal(std::move(s));
        }
        std::vector<Val> items;
        for (int64_t k = 0; k < times; ++k) items.insert(items.end(), seq->l().items.begin(), seq->l().items.end());
        return seq->l().tuple ? tuple(std::move(items)) : listOf(std::move(items));
      }
      return bad();
    }
    if (op == Op::Mod && a.k == K::Str) return percentFormat(e, a, b);
    return bad();
  }

  // "fmt" % args: %s %r %d %i %f (with optional precision) %%.
  Val percentFormat(const Expr& e, const Val& fmt, const Val& args) {
    std::vector<Val> vals;
    if (args.k == K::List && args.l().tuple) vals = args.l().items;
    else vals.push_back(args);
    size_t ai = 0;
    Str o;
    const std::string& s = fmt.s().s;
    size_t lit = 0;
    for (size_t i = 0; i < s.size(); ++i) {
      if (s[i] != '%') continue;
      o.appendRange(fmt.s(), lit, i - lit);
      size_t j = i + 1;
      std::string spec;
      while (j < s.size() && (std::isdigit(static_cast<unsigned char>(s[j])) || s[j] == '.' || s[j] == '-' || s[j] == '+' || s[j] == ' ' || s[j] == '0'))
        spec += s[j++];
      if (j >= s.size()) return fail(e, "incomplete format");
      const char c = s[j];
      if (c == '%') {
        o.append("%", false);
      } else {
        if (ai >= vals.size()) return fail(e, "not enough arguments for format string");
        const Val& v = vals[ai++];
        if (c == 's') pyStr(o, v, false);
        else if (c == 'r') pyReprInto(o, v);
        else if (c == 'd' || c == 'i' || c == 'f' || c == 'g' || c == 'e') {
          if (!v.isNumber()) return fail(e, std::string("%") + c + " format: a real number is required, not " + typeName(v));
          char b[64];
          if (c == 'd' || c == 'i') std::snprintf(b, sizeof b, ("%" + spec + "lld").c_str(), static_cast<long long>(numOf(v)));
          else std::snprintf(b, sizeof b, ("%" + spec + c).c_str(), numOf(v));
          o.append(b, false);
        } else {
          return fail(e, std::string("unsupported format character '") + c + "'");
        }
      }
      i = j;
      lit = j + 1;
    }
    o.appendRange(fmt.s(), lit, s.size() - lit);
    if (ai < vals.size() && !(vals.size() == 1 && args.k != K::List)) return fail(e, "not all arguments converted during string formatting");
    return strVal(std::move(o));
  }

  // ---- attribute / item access (sandbox: attribute first for obj.name, item first for obj[key])
  static bool isStrMethod(std::string_view n) {
    static const char* names[] = {"split", "rsplit", "strip", "lstrip", "rstrip", "startswith", "endswith", "upper", "lower",
                                  "replace", "title", "capitalize", "find", "rfind", "index", "rindex", "count", "join",
                                  "format", "isdigit", "isalpha", "isalnum", "isspace", "isupper", "islower", "isnumeric",
                                  "isdecimal", "splitlines", "removeprefix", "removesuffix", "swapcase", "zfill", "center",
                                  "ljust", "rjust", "partition", "rpartition", "casefold", "istitle", "expandtabs", "encode"};
    for (const char* x : names)
      if (n == x) return true;
    return false;
  }
  static bool isDictMethod(std::string_view n) {
    return n == "get" || n == "items" || n == "keys" || n == "values" || n == "copy";
  }
  static bool isDictUnsafe(std::string_view n) {
    return n == "pop" || n == "popitem" || n == "setdefault" || n == "update" || n == "clear";
  }
  static bool isListUnsafe(std::string_view n) {
    return n == "append" || n == "clear" || n == "pop" || n == "reverse" || n == "insert" || n == "sort" || n == "extend" ||
           n == "remove";
  }
  Val getAttr(const Val& o, std::string_view name) {
    switch (o.k) {
      case K::Dict:
        if (isDictMethod(name)) return func(std::string(name), o, true);
        if (isDictUnsafe(name)) return func("unsafe:" + std::string(name), o, true);
        if (const Val* v = o.d().find(name)) return *v;
        return {};
      case K::NS:
        if (const Val* v = o.d().find(name)) return *v;
        return {};
      case K::Str:
        if (isStrMethod(name)) return func(std::string(name), o, true);
        return {};
      case K::List:
        if (name == "index" || name == "count") return func("list." + std::string(name), o, true);
        if (isListUnsafe(name)) return func("unsafe:" + std::string(name), o, true);
        return {};
      case K::Loop: return loopAttr(o, name);
      default: return {};
    }
  }
  Val loopAttr(const Val& o, std::string_view n) {
    const LoopState& L = o.loop();
    const size_t len = L.items.size(), i = L.idx;
    if (n == "index") return Val::integer(static_cast<int64_t>(i + 1));
    if (n == "index0") return Val::integer(static_cast<int64_t>(i));
    if (n == "revindex") return Val::integer(static_cast<int64_t>(len - i));
    if (n == "revindex0") return Val::integer(static_cast<int64_t>(len - i - 1));
    if (n == "first") return Val::boolean(i == 0);
    if (n == "last") return Val::boolean(i + 1 == len);
    if (n == "length") return Val::integer(static_cast<int64_t>(len));
    if (n == "previtem") return i > 0 ? L.items[i - 1] : Val{};
    if (n == "nextitem") return i + 1 < len ? L.items[i + 1] : Val{};
    if (n == "depth") return Val::integer(1);
    if (n == "depth0") return Val::integer(0);
    if (n == "cycle") return func("loop.cycle", o, true);
    return {};
  }
  Val getItem(const Val& o, const Val& key) {
    switch (o.k) {
      case K::Dict:
      case K::NS:
        if (const Val* v = o.d().find(key)) return *v;
        if (key.k == K::Str) return getAttr(o, key.s().s);
        return {};
      case K::List:
        if (key.k == K::Int || key.k == K::Bool) {
          int64_t i = intOf(key);
          const int64_t n = static_cast<int64_t>(o.l().items.size());
          if (i < 0) i += n;
          if (i < 0 || i >= n) return {};
          return o.l().items[static_cast<size_t>(i)];
        }
        if (key.k == K::Str) return getAttr(o, key.s().s);
        return {};
      case K::Str:
        if (key.k == K::Int || key.k == K::Bool) {
          const Str& s = o.s();
          int64_t i = intOf(key);
          if (isAscii(s.s)) {
            const int64_t n = static_cast<int64_t>(s.s.size());
            if (i < 0) i += n;
            if (i < 0 || i >= n) return {};
            Str r;
            r.appendRange(s, static_cast<size_t>(i), 1);
            return strVal(std::move(r));
          }
          const std::vector<size_t> off = cpOffsets(s.s);
          const int64_t n = static_cast<int64_t>(off.size()) - 1;
          if (i < 0) i += n;
          if (i < 0 || i >= n) return {};
          Str r;
          r.appendRange(s, off[static_cast<size_t>(i)], off[static_cast<size_t>(i) + 1] - off[static_cast<size_t>(i)]);
          return strVal(std::move(r));
        }
        if (key.k == K::Str) return getAttr(o, key.s().s);
        return {};
      case K::Loop:
        if (key.k == K::Str) return loopAttr(o, key.s().s);
        return {};
      default: return {};
    }
  }
  // Python slice indices (clamped) for a sequence of length n.
  bool sliceIdx(const Expr& e, const Val* a, const Val* b, const Val* c, int64_t n, std::vector<int64_t>& idx) {
    auto asInt = [&](const Val* v, bool& present, int64_t& out) {
      present = v && v->k != K::None;
      if (!present) return true;
      if (v->k != K::Int && v->k != K::Bool) {
        fail(e, "slice indices must be integers or None");
        return false;
      }
      out = intOf(*v);
      return true;
    };
    bool hs, he, hst;
    int64_t start = 0, stop = 0, step = 1;
    if (!asInt(a, hs, start) || !asInt(b, he, stop) || !asInt(c, hst, step)) return false;
    if (!hst) step = 1;
    if (step == 0) return fail(e, "slice step cannot be zero"), false;
    if (step > 0) {
      start = !hs ? 0 : start < 0 ? std::max<int64_t>(0, start + n) : std::min(start, n);
      stop = !he ? n : stop < 0 ? std::max<int64_t>(0, stop + n) : std::min(stop, n);
      for (int64_t k = start; k < stop; k += step) idx.push_back(k);
    } else {
      start = !hs ? n - 1 : start < 0 ? std::max<int64_t>(-1, start + n) : std::min(start, n - 1);
      stop = !he ? -1 : stop < 0 ? std::max<int64_t>(-1, stop + n) : std::min(stop, n - 1);
      for (int64_t k = start; k > stop; k += step) idx.push_back(k);
    }
    return true;
  }
  Val slice(const Expr& e, const Val& o, const Expr& sl, Frame& f) {
    Val parts[3];
    for (int k = 0; k < 3; ++k)
      if (sl.kids[static_cast<size_t>(k)]) {
        parts[k] = eval(*sl.kids[static_cast<size_t>(k)], f);
        if (failed) return {};
        if (parts[k].isUndef()) return fail(e, "slice indices must be integers or None");
      }
    const Val* pa = sl.kids[0] ? &parts[0] : nullptr;
    const Val* pb = sl.kids[1] ? &parts[1] : nullptr;
    const Val* pc = sl.kids[2] ? &parts[2] : nullptr;
    std::vector<int64_t> idx;
    if (o.k == K::List) {
      if (!sliceIdx(e, pa, pb, pc, static_cast<int64_t>(o.l().items.size()), idx)) return {};
      std::vector<Val> items;
      items.reserve(idx.size());
      for (int64_t k : idx) items.push_back(o.l().items[static_cast<size_t>(k)]);
      return o.l().tuple ? tuple(std::move(items)) : listOf(std::move(items));
    }
    if (o.k == K::Str) {
      const Str& s = o.s();
      const bool ascii = isAscii(s.s);
      std::vector<size_t> off;
      if (!ascii) off = cpOffsets(s.s);
      const int64_t n = ascii ? static_cast<int64_t>(s.s.size()) : static_cast<int64_t>(off.size()) - 1;
      if (!sliceIdx(e, pa, pb, pc, n, idx)) return {};
      Str r;
      r.s.reserve(idx.size());
      const bool unit = !pc || parts[2].k == K::None || intOf(parts[2]) == 1;
      if (unit && !idx.empty()) {
        const size_t b = ascii ? static_cast<size_t>(idx.front()) : off[static_cast<size_t>(idx.front())];
        const size_t en = ascii ? static_cast<size_t>(idx.back()) + 1 : off[static_cast<size_t>(idx.back()) + 1];
        r.appendRange(s, b, en - b);
      } else {
        for (int64_t k : idx) {
          const size_t b = ascii ? static_cast<size_t>(k) : off[static_cast<size_t>(k)];
          const size_t en = ascii ? b + 1 : off[static_cast<size_t>(k) + 1];
          r.appendRange(s, b, en - b);
        }
      }
      return strVal(std::move(r));
    }
    return fail(e, std::string("'") + typeName(o) + "' object is not subscriptable");
  }

  // ---- iteration
  bool iterate(const Expr& at, const Val& v, std::vector<Val>& out) {
    switch (v.k) {
      case K::Undef: return true;
      case K::List: out = v.l().items; return true;
      case K::Dict:
        out.reserve(v.d().items.size());
        for (const auto& [k, x] : v.d().items) out.push_back(k);
        return true;
      case K::Str: {
        const Str& s = v.s();
        size_t i = 0;
        while (i < s.s.size()) {
          const size_t b = i;
          utf8Next(s.s, i);
          Str c;
          c.appendRange(s, b, i - b);
          out.push_back(strVal(std::move(c)));
        }
        return true;
      }
      default: fail(at, std::string("'") + typeName(v) + "' object is not iterable"); return false;
    }
  }
  bool bind(const Node& n, Frame& f, const Val& item) {
    if (!n.tupleTarget) {
      f.set(n.targets[0], item);
      return true;
    }
    std::vector<Val> parts;
    static const Expr kNoExpr;
    if (!iterate(n.expr ? *n.expr : kNoExpr, item, parts)) return false;
    if (parts.size() != n.targets.size()) {
      fail(n, parts.size() > n.targets.size() ? "too many values to unpack (expected " + std::to_string(n.targets.size()) + ")"
                                             : "not enough values to unpack (expected " + std::to_string(n.targets.size()) +
                                                   ", got " + std::to_string(parts.size()) + ")");
      return false;
    }
    for (size_t k = 0; k < parts.size(); ++k) f.set(n.targets[k], parts[k]);
    return true;
  }

  // ---- calls
  bool evalArgs(const Expr& e, size_t first, Frame& f, Args& a) {
    const size_t nkw = e.kwnames.size(), npos = e.kids.size() - first - nkw;
    for (size_t k = 0; k < npos; ++k) {
      a.pos.push_back(eval(*e.kids[first + k], f));
      if (failed) return false;
    }
    for (size_t k = 0; k < nkw; ++k) {
      a.kw.emplace_back(e.kwnames[k], eval(*e.kids[first + npos + k], f));
      if (failed) return false;
    }
    return true;
  }
  Val call(const Expr& e, Frame& f) {
    Val callee = eval(*e.kids[0], f);
    if (failed) return {};
    Args a;
    if (!evalArgs(e, 1, f, a)) return {};
    if (callee.k == K::Macro) return callMacro(e, callee.macro(), a);
    if (callee.k == K::Func) return callFunc(e, callee.fn(), a);
    if (callee.isUndef()) return undefErr(e, *e.kids[0]);
    return fail(e, std::string("'") + typeName(callee) + "' object is not callable");
  }
  Val callMacro(const Expr& e, const MacroNode& m, Args& a) {
    if (depth > 200) return fail(e, "maximum recursion depth exceeded");
    if (a.pos.size() > m.params.size())
      return fail(e, "macro '" + m.name + "' takes not more than " + std::to_string(m.params.size()) + " argument(s)");
    Frame fr;
    fr.parent = &root;
    for (const auto& [k, v] : a.kw) {
      bool known = false;
      for (size_t p = 0; p < m.params.size(); ++p)
        if (m.params[p] == k) {
          if (p < a.pos.size()) return fail(e, "macro '" + m.name + "' got multiple values for argument '" + k + "'");
          known = true;
        }
      if (!known) return fail(e, "macro '" + m.name + "' takes no keyword argument '" + k + "'");
    }
    for (size_t p = 0; p < m.params.size(); ++p) {
      if (const Val* v = a.get(p, m.params[p])) {
        fr.set(m.params[p], *v);
      } else if (m.defaults[p]) {
        Val d = eval(*m.defaults[p], fr);
        if (failed) return {};
        fr.set(m.params[p], std::move(d));
      } else {
        fr.set(m.params[p], Val{});
      }
    }
    Str buf;
    Str* saved = out;
    out = &buf;
    ++depth;
    execBody(m.body, fr);
    --depth;
    out = saved;
    if (failed) return {};
    return strVal(std::move(buf));
  }

  Val callFunc(const Expr& e, const Func& fn, Args& a) {
    const std::string& n = fn.name;
    if (!fn.method) {
      if (n == "raise_exception") {
        const Val* m = a.get(0, "message");
        return raise(m ? toStr(*m).s : std::string());
      }
      if (n == "strftime_now") {
        const Val* fmt = a.get(0, "format");
        if (!fmt || fmt->k != K::Str) return fail(e, "strftime_now() argument must be str");
        return Val::str(strftimeNow(fmt->s().s));
      }
      if (n == "range") {
        int64_t start = 0, stop = 0, step = 1;
        for (const Val& v : a.pos)
          if (v.k != K::Int && v.k != K::Bool) return fail(e, std::string("'") + typeName(v) + "' object cannot be interpreted as an integer");
        if (a.pos.size() == 1) stop = intOf(a.pos[0]);
        else if (a.pos.size() >= 2) start = intOf(a.pos[0]), stop = intOf(a.pos[1]);
        if (a.pos.size() >= 3) step = intOf(a.pos[2]);
        if (a.pos.empty() || a.pos.size() > 3) return fail(e, "range expected 1 to 3 arguments");
        if (step == 0) return fail(e, "range() arg 3 must not be zero");
        std::vector<Val> items;
        for (int64_t k = start; step > 0 ? k < stop : k > stop; k += step) {
          if (items.size() >= 100000) return fail(e, "Range too big. The sandbox blocks ranges larger than MAX_RANGE (100000).");
          items.push_back(Val::integer(k));
        }
        return listOf(std::move(items));
      }
      if (n == "namespace" || n == "dict") {
        auto d = std::make_shared<Dict>();
        for (const Val& v : a.pos) {
          if (v.k == K::Dict || v.k == K::NS) {
            for (const auto& [k, x] : v.d().items) d->set(k, x);
          } else if (v.k == K::List) {
            for (const Val& pr : v.l().items) {
              if (pr.k != K::List || pr.l().items.size() != 2) return fail(e, "dictionary update sequence element has wrong length");
              d->set(pr.l().items[0], pr.l().items[1]);
            }
          } else {
            return fail(e, std::string("'") + typeName(v) + "' object is not iterable");
          }
        }
        for (const auto& [k, x] : a.kw) d->set(Val::str(k), x);
        return Val::dict(std::move(d), n == "namespace");
      }
      return fail(e, "'" + n + "' is not callable");
    }
    const Val& self = fn.self;
    if (n.rfind("unsafe:", 0) == 0)
      return fail(e, "access to attribute '" + n.substr(7) + "' of '" + typeName(self) + "' object is unsafe.");
    if (self.k == K::Dict) return dictMethod(e, self, n, a);
    if (self.k == K::Str) return strMethod(e, self, n, a);
    if (n == "list.index" || n == "list.count") {
      const Val* x = a.get(0, "value");
      if (!x) return fail(e, "missing argument");
      int64_t cnt = 0;
      const auto& items = self.l().items;
      for (size_t k = 0; k < items.size(); ++k)
        if (pyEq(items[k], *x)) {
          if (n == "list.index") return Val::integer(static_cast<int64_t>(k));
          ++cnt;
        }
      if (n == "list.index") return fail(e, "value is not in list");
      return Val::integer(cnt);
    }
    if (n == "loop.cycle") {
      if (a.pos.empty()) return fail(e, "no items for cycling given");
      return a.pos[self.loop().idx % a.pos.size()];
    }
    return fail(e, "unsupported method '" + n + "'");
  }

  std::string strftimeNow(const std::string& fmt) {
    const time_t t = opt.nowUnixSeconds != 0 ? static_cast<time_t>(opt.nowUnixSeconds) : std::time(nullptr);
    struct tm tmv;
    localtime_r(&t, &tmv);
    static locale_t c = newlocale(LC_ALL_MASK, "C", nullptr);
    std::string buf(256 + fmt.size() * 8, '\0');
    const size_t len = strftime_l(buf.data(), buf.size(), fmt.c_str(), &tmv, c);
    buf.resize(len);
    return buf;
  }

  Val dictMethod(const Expr& e, const Val& self, const std::string& n, Args& a) {
    const Dict& d = self.d();
    if (n == "get") {
      const Val* k = a.get(0, "key");
      if (!k) return fail(e, "get expected at least 1 argument, got 0");
      if (const Val* v = d.find(*k)) return *v;
      if (const Val* def = a.get(1, "default")) return *def;
      return Val::none();
    }
    if (n == "items") {
      std::vector<Val> items;
      items.reserve(d.items.size());
      for (const auto& [k, v] : d.items) items.push_back(tuple({k, v}));
      return listOf(std::move(items));
    }
    if (n == "keys" || n == "values") {
      std::vector<Val> items;
      for (const auto& [k, v] : d.items) items.push_back(n == "keys" ? k : v);
      return listOf(std::move(items));
    }
    if (n == "copy") {
      auto c = std::make_shared<Dict>(d);
      return Val::dict(std::move(c));
    }
    return fail(e, "unsupported dict method '" + n + "'");
  }

  // ---- str methods
  static bool inChars(uint32_t c, const std::vector<uint32_t>* chars) {
    if (!chars) return pyIsSpace(c);
    return std::find(chars->begin(), chars->end(), c) != chars->end();
  }
  static Str strip(const Str& s, bool left, bool right, const std::vector<uint32_t>* chars) {
    const std::string& t = s.s;
    size_t b = 0, en = t.size();
    if (left)
      while (b < en) {
        size_t j = b;
        if (!inChars(utf8Next(t, j), chars)) break;
        b = j;
      }
    if (right)
      while (en > b) {
        size_t st = en - 1;
        while (st > b && (static_cast<unsigned char>(t[st]) & 0xC0) == 0x80) --st;
        size_t j = st;
        if (!inChars(utf8Next(t, j), chars) || j != en) break;
        en = st;
      }
    Str r;
    r.appendRange(s, b, en - b);
    return r;
  }
  bool charsArg(const Expr& e, const Val* v, std::vector<uint32_t>& out, bool& present) {
    present = v && v->k != K::None;
    if (!present) return true;
    if (v->k != K::Str) return fail(e, "strip arg must be None or str"), false;
    size_t i = 0;
    while (i < v->s().s.size()) out.push_back(utf8Next(v->s().s, i));
    return true;
  }
  std::vector<Val> split(const Expr& e, const Str& s, const Val* sepV, int64_t maxsplit, bool fromRight) {
    std::vector<Val> out;
    const bool user = s.allUser();
    const std::string& t = s.s;
    auto piece = [&](size_t b, size_t en) { return Val::str(t.substr(b, en - b), user); };
    if (!sepV || sepV->k == K::None) {
      // whitespace runs, no empty strings
      std::vector<std::pair<size_t, size_t>> words;
      size_t i = 0;
      while (i < t.size()) {
        size_t j = i;
        if (pyIsSpace(utf8Next(t, j))) {
          i = j;
          continue;
        }
        const size_t b = i;
        while (i < t.size()) {
          j = i;
          if (pyIsSpace(utf8Next(t, j))) break;
          i = j;
        }
        words.emplace_back(b, i);
      }
      if (maxsplit < 0 || static_cast<size_t>(maxsplit) >= words.size()) {
        for (auto [b, en] : words) out.push_back(piece(b, en));
        return out;
      }
      if (!fromRight) {
        for (int64_t k = 0; k < maxsplit; ++k) out.push_back(piece(words[static_cast<size_t>(k)].first, words[static_cast<size_t>(k)].second));
        // the rest: from the next word to the end, right-stripped? Python keeps trailing whitespace of the remainder
        const size_t b = words[static_cast<size_t>(maxsplit)].first;
        out.push_back(Val::str(std::string(strip(Str{t.substr(b), {}}, false, true, nullptr).s), user));
        return out;
      }
      const size_t cut = words.size() - static_cast<size_t>(maxsplit);
      const size_t en = words[cut - 1].second;
      out.push_back(Val::str(strip(Str{t.substr(0, en), {}}, true, false, nullptr).s, user));
      for (size_t k = cut; k < words.size(); ++k) out.push_back(piece(words[k].first, words[k].second));
      return out;
    }
    if (sepV->k != K::Str) {
      fail(e, std::string("must be str or None, not ") + typeName(*sepV));
      return out;
    }
    const std::string& sep = sepV->s().s;
    if (sep.empty()) {
      fail(e, "empty separator");
      return out;
    }
    std::vector<size_t> hits;
    for (size_t p = t.find(sep); p != std::string::npos; p = t.find(sep, p + sep.size())) hits.push_back(p);
    if (maxsplit >= 0 && static_cast<size_t>(maxsplit) < hits.size()) {
      if (fromRight) {
        // rsplit: rescan from the right so overlapping separators match like Python
        hits.clear();
        size_t endPos = t.size();
        while (static_cast<int64_t>(hits.size()) < maxsplit) {
          if (endPos < sep.size()) break;
          const size_t p = t.rfind(sep, endPos - sep.size());
          if (p == std::string::npos) break;
          hits.push_back(p);
          endPos = p;
        }
        std::reverse(hits.begin(), hits.end());
      } else {
        hits.resize(static_cast<size_t>(maxsplit));
      }
    }
    size_t b = 0;
    for (size_t h : hits) out.push_back(piece(b, h)), b = h + sep.size();
    out.push_back(piece(b, t.size()));
    return out;
  }
  Str replace(const Str& s, const std::string& old, const Str& nw, int64_t count) {
    Str r;
    const bool newUser = s.allUser() || (nw.allUser());
    if (old.empty()) {  // Python inserts `new` between every character
      size_t i = 0;
      int64_t done = 0;
      while (true) {
        if (count < 0 || done < count) r.append(nw.s, newUser), ++done;
        if (i >= s.s.size()) break;
        const size_t b = i;
        utf8Next(s.s, i);
        r.appendRange(s, b, i - b);
      }
      return r;
    }
    size_t b = 0;
    int64_t done = 0;
    for (size_t p = s.s.find(old); p != std::string::npos && (count < 0 || done < count); p = s.s.find(old, p + old.size())) {
      r.appendRange(s, b, p - b);
      r.append(nw.s, newUser);
      b = p + old.size();
      ++done;
    }
    r.appendRange(s, b, s.s.size() - b);
    return r;
  }
  Val strMethod(const Expr& e, const Val& self, const std::string& n, Args& a) {
    const Str& s = self.s();
    const std::string& t = s.s;
    if (n == "strip" || n == "lstrip" || n == "rstrip") {
      std::vector<uint32_t> chars;
      bool has;
      if (!charsArg(e, a.get(0, "chars"), chars, has)) return {};
      return strVal(strip(s, n != "rstrip", n != "lstrip", has ? &chars : nullptr));
    }
    if (n == "split" || n == "rsplit") {
      const Val* ms = a.get(1, "maxsplit");
      std::vector<Val> parts = split(e, s, a.get(0, "sep"), ms ? intOf(*ms) : -1, n == "rsplit");
      if (failed) return {};
      return listOf(std::move(parts));
    }
    if (n == "splitlines") {
      std::vector<Val> out;
      const Val* ke = a.get(0, "keepends");
      const bool keep = ke && truthy(*ke);
      size_t b = 0, i = 0;
      while (i < t.size()) {
        const size_t st = i;
        const uint32_t c = utf8Next(t, i);
        if (c == '\n' || c == '\r' || c == 0x0B || c == 0x0C || c == 0x1C || c == 0x1D || c == 0x1E || c == 0x85 ||
            c == 0x2028 || c == 0x2029) {
          if (c == '\r' && i < t.size() && t[i] == '\n') ++i;
          Str p;
          p.appendRange(s, b, (keep ? i : st) - b);
          out.push_back(strVal(std::move(p)));
          b = i;
        }
      }
      if (b < t.size()) {
        Str p;
        p.appendRange(s, b, t.size() - b);
        out.push_back(strVal(std::move(p)));
      }
      return listOf(std::move(out));
    }
    if (n == "startswith" || n == "endswith") {
      const Val* x = a.get(0, "prefix");
      if (!x) return fail(e, n + " takes at least 1 argument");
      std::vector<Val> cands;
      if (x->k == K::List && x->l().tuple) cands = x->l().items;
      else cands.push_back(*x);
      for (const Val& c : cands) {
        if (c.k != K::Str) return fail(e, n + " first arg must be str or a tuple of str, not " + typeName(c));
        const std::string& p = c.s().s;
        if (p.size() <= t.size() && (n == "startswith" ? t.compare(0, p.size(), p) == 0 : t.compare(t.size() - p.size(), p.size(), p) == 0))
          return Val::boolean(true);
      }
      return Val::boolean(false);
    }
    if (n == "upper") return strVal(mapChars(s, cpUpper));
    if (n == "lower" || n == "casefold") return strVal(mapChars(s, cpLower));
    if (n == "swapcase") return strVal(mapChars(s, [](uint32_t c) { return cpIsUpper(c) ? cpLower(c) : cpUpper(c); }));
    if (n == "capitalize" || n == "title") {
      bool start = true;
      const bool title = n == "title";
      return strVal(mapChars(s, [&](uint32_t c) {
        uint32_t r;
        if (start) r = cpUpper(c);
        else r = cpLower(c);
        if (title) start = !cpIsAlpha(c);
        else start = false;
        return r;
      }));
    }
    if (n == "replace") {
      const Val* o = a.get(0, "old");
      const Val* w = a.get(1, "new");
      const Val* c = a.get(2, "count");
      if (!o || !w || o->k != K::Str || w->k != K::Str) return fail(e, "replace() arguments must be str");
      return strVal(replace(s, o->s().s, w->s(), c ? intOf(*c) : -1));
    }
    if (n == "find" || n == "rfind" || n == "index" || n == "rindex" || n == "count") {
      const Val* x = a.get(0, "sub");
      if (!x || x->k != K::Str) return fail(e, n + "() argument must be str");
      const std::string& sub = x->s().s;
      if (n == "count") {
        if (sub.empty()) return Val::integer(static_cast<int64_t>(cpCount(t) + 1));
        int64_t cnt = 0;
        for (size_t p = t.find(sub); p != std::string::npos; p = t.find(sub, p + sub.size())) ++cnt;
        return Val::integer(cnt);
      }
      const size_t p = (n == "find" || n == "index") ? t.find(sub) : t.rfind(sub);
      if (p == std::string::npos) {
        if (n == "index" || n == "rindex") return fail(e, "substring not found");
        return Val::integer(-1);
      }
      return Val::integer(static_cast<int64_t>(cpCount(std::string_view(t).substr(0, p))));
    }
    if (n == "join") {
      const Val* it = a.get(0, "iterable");
      if (!it) return fail(e, "join() takes exactly one argument");
      std::vector<Val> items;
      if (!iterate(e, *it, items)) return {};
      Str r;
      for (size_t k = 0; k < items.size(); ++k) {
        if (items[k].k != K::Str) return fail(e, "sequence item " + std::to_string(k) + ": expected str instance, " + typeName(items[k]) + " found");
        if (k) r.append(s);
        r.append(items[k].s());
      }
      return strVal(std::move(r));
    }
    if (n == "format") return strFormat(e, s, a);
    if (n.rfind("is", 0) == 0) {
      if (t.empty()) return Val::boolean(false);
      bool all = true, anyCased = false;
      size_t i = 0;
      while (i < t.size()) {
        const uint32_t c = utf8Next(t, i);
        if (n == "isdigit" || n == "isnumeric" || n == "isdecimal") all = all && cpIsDigit(c);
        else if (n == "isalpha") all = all && cpIsAlpha(c);
        else if (n == "isalnum") all = all && (cpIsAlpha(c) || cpIsDigit(c));
        else if (n == "isspace") all = all && pyIsSpace(c);
        else if (n == "isupper") all = all && !cpIsLower(c), anyCased = anyCased || cpIsUpper(c);
        else if (n == "islower") all = all && !cpIsUpper(c), anyCased = anyCased || cpIsLower(c);
        else return fail(e, "unsupported str method '" + n + "'");
      }
      if (n == "isupper" || n == "islower") return Val::boolean(all && anyCased);
      return Val::boolean(all);
    }
    if (n == "removeprefix" || n == "removesuffix") {
      const Val* x = a.get(0, "prefix");
      if (!x || x->k != K::Str) return fail(e, n + "() argument must be str");
      const std::string& p = x->s().s;
      Str r;
      if (n == "removeprefix" && t.compare(0, p.size(), p) == 0 && p.size() <= t.size()) r.appendRange(s, p.size(), t.size() - p.size());
      else if (n == "removesuffix" && p.size() <= t.size() && !p.empty() && t.compare(t.size() - p.size(), p.size(), p) == 0) r.appendRange(s, 0, t.size() - p.size());
      else r = s;
      return strVal(std::move(r));
    }
    if (n == "partition" || n == "rpartition") {
      const Val* x = a.get(0, "sep");
      if (!x || x->k != K::Str || x->s().s.empty()) return fail(e, "partition() needs a non-empty str separator");
      const std::string& sep = x->s().s;
      const size_t p = n == "partition" ? t.find(sep) : t.rfind(sep);
      Str l, m, r;
      if (p == std::string::npos) {
        if (n == "partition") l = s;
        else r = s;
      } else {
        l.appendRange(s, 0, p), m.appendRange(s, p, sep.size()), r.appendRange(s, p + sep.size(), t.size() - p - sep.size());
      }
      return tuple({strVal(std::move(l)), strVal(std::move(m)), strVal(std::move(r))});
    }
    if (n == "zfill" || n == "center" || n == "ljust" || n == "rjust") {
      const Val* w = a.get(0, "width");
      if (!w || !w->isNumber()) return fail(e, n + "() needs an integer width");
      const int64_t width = intOf(*w), len = static_cast<int64_t>(cpCount(t));
      if (width <= len) return self;
      const Val* fc = a.get(1, "fillchar");
      const std::string fill = n == "zfill" ? "0" : (fc && fc->k == K::Str ? fc->s().s : " ");
      const int64_t pad = width - len;
      int64_t left = n == "rjust" || n == "zfill" ? pad : n == "ljust" ? 0 : pad / 2 + (pad & width & 1);
      Str r;
      std::string lp, rp;
      for (int64_t k = 0; k < left; ++k) lp += fill;
      for (int64_t k = 0; k < pad - left; ++k) rp += fill;
      if (n == "zfill" && !t.empty() && (t[0] == '-' || t[0] == '+')) {
        r.appendRange(s, 0, 1), r.append(lp, false), r.appendRange(s, 1, t.size() - 1);
        return strVal(std::move(r));
      }
      r.append(lp, false), r.append(s), r.append(rp, false);
      return strVal(std::move(r));
    }
    return fail(e, "unsupported str method '" + n + "'");
  }
  Val strFormat(const Expr& e, const Str& fmt, Args& a) {
    Str r;
    const std::string& t = fmt.s;
    size_t auto_ = 0, lit = 0;
    for (size_t i = 0; i < t.size(); ++i) {
      if (t[i] == '}' && i + 1 < t.size() && t[i + 1] == '}') {
        r.appendRange(fmt, lit, i + 1 - lit);
        lit = ++i + 1;
        continue;
      }
      if (t[i] != '{') continue;
      r.appendRange(fmt, lit, i - lit);
      if (i + 1 < t.size() && t[i + 1] == '{') {
        r.append("{", false);
        lit = ++i + 1;
        continue;
      }
      const size_t close = t.find('}', i);
      if (close == std::string::npos) return fail(e, "Single '{' encountered in format string");
      const std::string field = t.substr(i + 1, close - i - 1);
      if (field.find_first_of(":!") != std::string::npos) return fail(e, "format specs are not supported");
      const Val* v = nullptr;
      if (field.empty()) {
        if (auto_ >= a.pos.size()) return fail(e, "Replacement index out of range");
        v = &a.pos[auto_++];
      } else if (std::isdigit(static_cast<unsigned char>(field[0]))) {
        const size_t k = static_cast<size_t>(std::atoi(field.c_str()));
        if (k >= a.pos.size()) return fail(e, "Replacement index out of range");
        v = &a.pos[k];
      } else {
        for (const auto& [k, x] : a.kw)
          if (k == field) v = &x;
        if (!v) return fail(e, "KeyError: '" + field + "'");
      }
      pyStr(r, *v, false);
      i = close;
      lit = close + 1;
    }
    r.appendRange(fmt, lit, t.size() - lit);
    return strVal(std::move(r));
  }

  // ---- tojson (json.dumps with HF's defaults)
  struct JsonOpts {
    bool ensureAscii = false;
    bool indented = false;
    std::string indent;
    std::string itemSep = ", ", keySep = ": ";
    bool sortKeys = false;
  };
  static void jsonStr(Str& out, const Str& s, bool ensureAscii) {
    out.append("\"", false);
    s.forEachRun([&](std::string_view t, bool user) {
      std::string o;
      o.reserve(t.size() + 2);
      size_t i = 0;
      while (i < t.size()) {
        const unsigned char c0 = static_cast<unsigned char>(t[i]);
        if (c0 >= 0x20 && c0 < 0x7F && c0 != '"' && c0 != '\\') {
          o += static_cast<char>(c0), ++i;
          continue;
        }
        const uint32_t c = utf8Next(t, i);
        char b[16];
        switch (c) {
          case '"': o += "\\\""; break;
          case '\\': o += "\\\\"; break;
          case '\n': o += "\\n"; break;
          case '\r': o += "\\r"; break;
          case '\t': o += "\\t"; break;
          case '\b': o += "\\b"; break;
          case '\f': o += "\\f"; break;
          default:
            if (c < 0x20 || (ensureAscii && c >= 0x7F)) {
              if (c >= 0x10000) {
                const uint32_t v = c - 0x10000;
                std::snprintf(b, sizeof b, "\\u%04x\\u%04x", 0xD800 + (v >> 10), 0xDC00 + (v & 0x3FF));
              } else {
                std::snprintf(b, sizeof b, "\\u%04x", c);
              }
              o += b;
            } else {
              utf8Append(o, c);
            }
        }
      }
      out.append(o, user);
    });
    out.append("\"", false);
  }
  bool jsonKey(const Expr& e, const Val& k, Str& out) {
    switch (k.k) {
      case K::Str: out = k.s(); return true;
      case K::Int: out.append(std::to_string(k.i), false); return true;
      case K::Float: out.append(jsonFloat(k.f), false); return true;
      case K::Bool: out.append(k.b ? "true" : "false", false); return true;
      case K::None: out.append("null", false); return true;
      default: fail(e, std::string("keys must be str, int, float, bool or None, not ") + typeName(k)); return false;
    }
  }
  static std::string jsonFloat(double v) {
    if (std::isnan(v)) return "NaN";
    if (std::isinf(v)) return v < 0 ? "-Infinity" : "Infinity";
    return pyFloatRepr(v);
  }
  bool toJson(const Expr& e, const Val& v, const JsonOpts& o, Str& out, int level) {
    if (level > 200) return fail(e, "maximum recursion depth exceeded while encoding a JSON object"), false;
    auto nl = [&](int lv) {
      if (!o.indented) return;
      std::string s = "\n";
      for (int k = 0; k < lv; ++k) s += o.indent;
      out.append(s, false);
    };
    switch (v.k) {
      case K::None: out.append("null", false); return true;
      case K::Bool: out.append(v.b ? "true" : "false", false); return true;
      case K::Int: out.append(std::to_string(v.i), false); return true;
      case K::Float: out.append(jsonFloat(v.f), false); return true;
      case K::Str: jsonStr(out, v.s(), o.ensureAscii); return true;
      case K::List: {
        const auto& items = v.l().items;
        if (items.empty()) return out.append("[]", false), true;
        out.append("[", false);
        nl(level + 1);
        for (size_t k = 0; k < items.size(); ++k) {
          if (k) out.append(o.itemSep, false), nl(level + 1);
          if (!toJson(e, items[k], o, out, level + 1)) return false;
        }
        nl(level);
        out.append("]", false);
        return true;
      }
      case K::Dict: {
        const auto& items = v.d().items;
        if (items.empty()) return out.append("{}", false), true;
        std::vector<size_t> ord(items.size());
        for (size_t k = 0; k < ord.size(); ++k) ord[k] = k;
        if (o.sortKeys) {
          bool ok = true;
          std::stable_sort(ord.begin(), ord.end(), [&](size_t x, size_t y) {
            int r = 0;
            if (!order(items[x].first, items[y].first, r)) ok = false;
            return r < 0;
          });
          if (!ok) return fail(e, "'<' not supported between dict keys of different types"), false;
        }
        out.append("{", false);
        nl(level + 1);
        bool first = true;
        for (size_t k : ord) {
          if (!first) out.append(o.itemSep, false), nl(level + 1);
          first = false;
          Str key;
          if (!jsonKey(e, items[k].first, key)) return false;
          jsonStr(out, key, o.ensureAscii);
          out.append(o.keySep, false);
          if (!toJson(e, items[k].second, o, out, level + 1)) return false;
        }
        nl(level);
        out.append("}", false);
        return true;
      }
      default: fail(e, std::string("Object of type ") + typeName(v) + " is not JSON serializable"); return false;
    }
  }

  // ---- filters
  Val applyTestByName(const Expr& e, const std::string& name, const Val& x, const std::vector<Val>& args) {
    Args a;
    a.pos = args;
    return runTest(e, name, x, a);
  }
  Val filter(const Expr& e, Frame& f) {
    Val x = eval(*e.kids[0], f);
    if (failed) return {};
    Args a;
    if (!evalArgs(e, 1, f, a)) return {};
    return runFilter(e, e.name, x, a);
  }
  std::vector<std::string> attrPath(const Val& v) {
    std::vector<std::string> p;
    const std::string s = toStr(v).s;
    size_t b = 0;
    while (true) {
      const size_t d = s.find('.', b);
      p.push_back(s.substr(b, d == std::string::npos ? std::string::npos : d - b));
      if (d == std::string::npos) break;
      b = d + 1;
    }
    return p;
  }
  Val getPath(const Val& o, const std::vector<std::string>& path) {
    Val cur = o;
    for (const std::string& part : path) {
      if (cur.isUndef()) return {};
      if (!part.empty() && std::all_of(part.begin(), part.end(), [](char c) { return std::isdigit(static_cast<unsigned char>(c)); }))
        cur = getItem(cur, Val::integer(std::atoll(part.c_str())));
      else
        cur = getItem(cur, Val::str(part));
    }
    return cur;
  }
  Val runFilter(const Expr& e, const std::string& name, const Val& x, Args& a) {
    auto needStr = [&]() { return toStr(x); };
    if (name == "safe" || name == "forceescape" || name == "e" || name == "escape") {
      if (name == "safe") return x;
      Str s = toStr(x), r;
      s.forEachRun([&](std::string_view t, bool user) {
        std::string o;
        for (char c : t) {
          if (c == '&') o += "&amp;";
          else if (c == '<') o += "&lt;";
          else if (c == '>') o += "&gt;";
          else if (c == '"') o += "&#34;";
          else if (c == '\'') o += "&#39;";
          else o += c;
        }
        r.append(o, user);
      });
      return strVal(std::move(r));
    }
    if (name == "string") return x.k == K::Str ? x : strVal(toStr(x));
    if (name == "trim") {
      std::vector<uint32_t> chars;
      bool has;
      if (!charsArg(e, a.get(0, "chars"), chars, has)) return {};
      return strVal(strip(needStr(), true, true, has ? &chars : nullptr));
    }
    if (name == "upper") return strVal(mapChars(needStr(), cpUpper));
    if (name == "lower") return strVal(mapChars(needStr(), cpLower));
    if (name == "capitalize") {
      bool first = true;
      return strVal(mapChars(needStr(), [&](uint32_t c) {
        const uint32_t r = first ? cpUpper(c) : cpLower(c);
        first = false;
        return r;
      }));
    }
    if (name == "title") {  // jinja's do_title: words split on [-\s({\[<]+, first char upper, rest lower
      bool start = true;
      return strVal(mapChars(needStr(), [&](uint32_t c) {
        const bool sep = pyIsSpace(c) || c == '-' || c == '(' || c == '{' || c == '[' || c == '<';
        const uint32_t r = sep ? c : start ? cpUpper(c) : cpLower(c);
        start = sep;
        return r;
      }));
    }
    if (name == "length" || name == "count") {
      switch (x.k) {
        case K::Undef: return Val::integer(0);
        case K::Str: return Val::integer(static_cast<int64_t>(cpCount(x.s().s)));
        case K::List: return Val::integer(static_cast<int64_t>(x.l().items.size()));
        case K::Dict: return Val::integer(static_cast<int64_t>(x.d().items.size()));
        default: return fail(e, std::string("object of type '") + typeName(x) + "' has no len()");
      }
    }
    if (name == "default" || name == "d") {
      const Val* b = a.get(1, "boolean");
      const bool boolean = b && truthy(*b);
      if (x.isUndef() || (boolean && !truthy(x))) {
        const Val* d = a.get(0, "default_value");
        return d ? *d : Val::str("");
      }
      return x;
    }
    if (name == "tojson") {
      JsonOpts o;
      if (const Val* v = a.get(0, "ensure_ascii")) o.ensureAscii = truthy(*v);
      if (const Val* v = a.get(1, "indent"); v && v->k != K::None) {
        o.indented = true;
        if (v->k == K::Str) o.indent = v->s().s;
        else o.indent = std::string(static_cast<size_t>(std::max<int64_t>(0, intOf(*v))), ' ');
        o.itemSep = ",";
      }
      if (const Val* v = a.get(2, "separators"); v && v->k != K::None) {
        if (v->k != K::List || v->l().items.size() != 2 || v->l().items[0].k != K::Str || v->l().items[1].k != K::Str)
          return fail(e, "separators must be a (item_separator, key_separator) pair of strings");
        o.itemSep = v->l().items[0].s().s, o.keySep = v->l().items[1].s().s;
      }
      if (const Val* v = a.get(3, "sort_keys")) o.sortKeys = truthy(*v);
      Str out;
      if (!toJson(e, x, o, out, 0)) return {};
      return strVal(std::move(out));
    }
    if (name == "items") {
      if (x.isUndef()) return listOf({});
      if (x.k != K::Dict) return fail(e, "Can only get item pairs from a mapping.");
      Args none;
      return dictMethod(e, x, "items", none);
    }
    if (name == "dictsort") {
      if (x.k != K::Dict) return fail(e, "You can only sort by either \"key\" or \"value\"");
      const Val* cs = a.get(0, "case_sensitive");
      const Val* by = a.get(1, "by");
      const Val* rev = a.get(2, "reverse");
      const bool caseSens = cs && truthy(*cs);
      const bool byValue = by && by->k == K::Str && by->s().s == "value";
      if (by && !(by->k == K::Str && (by->s().s == "key" || by->s().s == "value")))
        return fail(e, "You can only sort by either \"key\" or \"value\"");
      std::vector<Val> items;
      for (const auto& [k, v] : x.d().items) items.push_back(tuple({k, v}));
      if (!sortVals(e, items, [&](const Val& it) { return sortKey(it.l().items[byValue ? 1 : 0], caseSens); }, rev && truthy(*rev)))
        return {};
      return listOf(std::move(items));
    }
    if (name == "sort") {
      std::vector<Val> items;
      if (!iterate(e, x, items)) return {};
      const Val* rev = a.get(0, "reverse");
      const Val* cs = a.get(1, "case_sensitive");
      const Val* attr = a.get(2, "attribute");
      std::vector<std::string> path;
      if (attr && attr->k != K::None) path = attrPath(*attr);
      const bool caseSens = cs && truthy(*cs);
      if (!sortVals(e, items, [&](const Val& it) { return sortKey(path.empty() ? it : getPath(it, path), caseSens); }, rev && truthy(*rev)))
        return {};
      return listOf(std::move(items));
    }
    if (name == "list") {
      std::vector<Val> items;
      if (!iterate(e, x, items)) return {};
      return listOf(std::move(items));
    }
    if (name == "first" || name == "last") {
      std::vector<Val> items;
      if (!iterate(e, x, items)) return {};
      if (items.empty()) return {};
      return name == "first" ? items.front() : items.back();
    }
    if (name == "reverse") {
      if (x.k == K::Str) {
        Str r;
        const std::vector<size_t> off = cpOffsets(x.s().s);
        for (size_t k = off.size() - 1; k > 0; --k) r.appendRange(x.s(), off[k - 1], off[k] - off[k - 1]);
        return strVal(std::move(r));
      }
      std::vector<Val> items;
      if (!iterate(e, x, items)) return {};
      std::reverse(items.begin(), items.end());
      return listOf(std::move(items));
    }
    if (name == "join") {
      std::vector<Val> items;
      if (!iterate(e, x, items)) return {};
      const Val* d = a.get(0, "d");
      const Val* attr = a.get(1, "attribute");
      std::vector<std::string> path;
      if (attr && attr->k != K::None) path = attrPath(*attr);
      Str sep = d ? toStr(*d) : Str{};
      Str r;
      for (size_t k = 0; k < items.size(); ++k) {
        if (k) r.append(sep);
        pyStr(r, path.empty() ? items[k] : getPath(items[k], path), false);
      }
      return strVal(std::move(r));
    }
    if (name == "map") {
      std::vector<Val> items;
      if (!iterate(e, x, items)) return {};
      const Val* attr = nullptr;
      const Val* def = nullptr;
      for (const auto& [k, v] : a.kw) {
        if (k == "attribute") attr = &v;
        else if (k == "default") def = &v;
      }
      std::vector<Val> out;
      if (attr) {
        const auto path = attrPath(*attr);
        for (const Val& it : items) {
          Val r = getPath(it, path);
          out.push_back(r.isUndef() && def ? *def : r);
        }
        return listOf(std::move(out));
      }
      if (a.pos.empty() || a.pos[0].k != K::Str) return fail(e, "map requires a filter name or attribute=");
      const std::string fname = a.pos[0].s().s;
      Args rest;
      rest.pos.assign(a.pos.begin() + 1, a.pos.end());
      rest.kw = a.kw;
      for (const Val& it : items) {
        out.push_back(runFilter(e, fname, it, rest));
        if (failed) return {};
      }
      return listOf(std::move(out));
    }
    if (name == "select" || name == "reject" || name == "selectattr" || name == "rejectattr") {
      std::vector<Val> items;
      if (!iterate(e, x, items)) return {};
      const bool attrMode = name == "selectattr" || name == "rejectattr";
      const bool want = name == "select" || name == "selectattr";
      size_t k0 = 0;
      std::vector<std::string> path;
      if (attrMode) {
        if (a.pos.empty()) return fail(e, "Missing parameter for attribute name");
        path = attrPath(a.pos[0]);
        k0 = 1;
      }
      std::string tname;
      if (a.pos.size() > k0) {
        if (a.pos[k0].k != K::Str) return fail(e, "test name must be a string");
        tname = a.pos[k0].s().s;
      }
      std::vector<Val> targs(a.pos.begin() + static_cast<long>(std::min(a.pos.size(), k0 + 1)), a.pos.end());
      std::vector<Val> out;
      for (const Val& it : items) {
        const Val subject = attrMode ? getPath(it, path) : it;
        bool ok;
        if (tname.empty()) {
          ok = truthy(subject);
        } else {
          const Val r = applyTestByName(e, tname, subject, targs);
          if (failed) return {};
          ok = r.b;
        }
        if (ok == want) out.push_back(it);
      }
      return listOf(std::move(out));
    }
    if (name == "unique") {
      std::vector<Val> items, out;
      if (!iterate(e, x, items)) return {};
      const Val* cs = a.get(0, "case_sensitive");
      const bool caseSens = cs && truthy(*cs);
      std::vector<Val> seen;
      for (const Val& it : items) {
        const Val key = sortKey(it, caseSens);
        bool dup = false;
        for (const Val& s : seen)
          if (pyEq(s, key)) dup = true;
        if (!dup) seen.push_back(key), out.push_back(it);
      }
      return listOf(std::move(out));
    }
    if (name == "min" || name == "max") {
      std::vector<Val> items;
      if (!iterate(e, x, items)) return {};
      if (items.empty()) return {};
      const Val* cs = a.get(0, "case_sensitive");
      const bool caseSens = cs && truthy(*cs);
      size_t best = 0;
      for (size_t k = 1; k < items.size(); ++k) {
        int r = 0;
        if (!order(sortKey(items[k], caseSens), sortKey(items[best], caseSens), r)) return fail(e, "values are not comparable");
        if (name == "min" ? r < 0 : r > 0) best = k;
      }
      return items[best];
    }
    if (name == "sum") {
      std::vector<Val> items;
      if (!iterate(e, x, items)) return {};
      const Val* attr = a.get(0, "attribute");
      const Val* start = a.get(1, "start");
      Val acc = start ? *start : Val::integer(0);
      std::vector<std::string> path;
      if (attr && attr->k != K::None) path = attrPath(*attr);
      for (const Val& it : items) {
        acc = arith(e, Op::Add, acc, path.empty() ? it : getPath(it, path));
        if (failed) return {};
      }
      return acc;
    }
    if (name == "int") {
      const Val* d = a.get(0, "default");
      const Val def = d ? *d : Val::integer(0);
      if (x.k == K::Int) return x;
      if (x.k == K::Bool) return Val::integer(x.b);
      if (x.k == K::Float) return std::isfinite(x.f) ? Val::integer(static_cast<int64_t>(x.f)) : def;
      if (x.k == K::Str) {
        const std::string t = strip(x.s(), true, true, nullptr).s;
        char* end = nullptr;
        const long long v = std::strtoll(t.c_str(), &end, 10);
        if (!t.empty() && end == t.c_str() + t.size()) return Val::integer(v);
        const double fv = std::strtod(t.c_str(), &end);
        if (!t.empty() && end == t.c_str() + t.size() && std::isfinite(fv)) return Val::integer(static_cast<int64_t>(fv));
      }
      return def;
    }
    if (name == "float") {
      const Val* d = a.get(0, "default");
      const Val def = d ? *d : Val::flt(0.0);
      if (x.isNumber()) return Val::flt(numOf(x));
      if (x.k == K::Str) {
        const std::string t = strip(x.s(), true, true, nullptr).s;
        char* end = nullptr;
        const double fv = std::strtod(t.c_str(), &end);
        if (!t.empty() && end == t.c_str() + t.size()) return Val::flt(fv);
      }
      return def;
    }
    if (name == "abs") {
      if (x.k == K::Float) return Val::flt(std::fabs(x.f));
      if (x.k == K::Int || x.k == K::Bool) return Val::integer(std::llabs(intOf(x)));
      return fail(e, std::string("bad operand type for abs(): '") + typeName(x) + "'");
    }
    if (name == "round") {
      const Val* p = a.get(0, "precision");
      const Val* m = a.get(1, "method");
      const int64_t prec = p ? intOf(*p) : 0;
      const std::string method = m && m->k == K::Str ? m->s().s : "common";
      if (!x.isNumber()) return fail(e, "round requires a number");
      const double scale = std::pow(10.0, static_cast<double>(prec));
      double v = numOf(x) * scale;
      if (method == "common") v = std::round(v);
      else if (method == "ceil") v = std::ceil(v);
      else if (method == "floor") v = std::floor(v);
      else return fail(e, "method must be common, ceil or floor");
      return Val::flt(v / scale);
    }
    if (name == "replace") {
      const Val* o = a.get(0, "old");
      const Val* w = a.get(1, "new");
      const Val* c = a.get(2, "count");
      if (!o || !w) return fail(e, "replace() needs old and new");
      return strVal(replace(toStr(x), toStr(*o).s, toStr(*w), c && c->k != K::None ? intOf(*c) : -1));
    }
    if (name == "indent") {
      const Val* w = a.get(0, "width");
      const Val* fst = a.get(1, "first");
      const Val* blank = a.get(2, "blank");
      std::string pad = w ? (w->k == K::Str ? w->s().s : std::string(static_cast<size_t>(std::max<int64_t>(0, intOf(*w))), ' ')) : "    ";
      Str s = toStr(x);
      // jinja: s += "\n"; lines = s.splitlines(); first line, then "\n".join(pad + line if line or blank) ; rv[:-1]? (no: it joins with newline)
      Args none;
      Val lines = strMethod(e, strVal(s), "splitlines", none);
      if (failed) return {};
      const auto& L = lines.l().items;
      Str r;
      for (size_t k = 0; k < L.size(); ++k) {
        if (k) r.append("\n", false);
        const bool doPad = (k == 0) ? (fst && truthy(*fst)) : (!L[k].s().s.empty() || (blank && truthy(*blank)));
        if (doPad && (k > 0 || !L[k].s().s.empty() || (blank && truthy(*blank)))) r.append(pad, false);
        r.append(L[k].s());
      }
      if (!s.s.empty() && (s.s.back() == '\n')) r.append("\n", false);
      return strVal(std::move(r));
    }
    if (name == "format") {
      Val fmtArgs = a.kw.empty() ? tuple(a.pos) : Val{};
      if (!a.kw.empty()) return fail(e, "format filter with keyword arguments is not supported");
      if (x.k != K::Str) return fail(e, "format filter needs a string");
      return percentFormat(e, x, fmtArgs);
    }
    if (name == "attr") {
      const Val* n = a.get(0, "name");
      if (!n || n->k != K::Str) return fail(e, "attr needs a name");
      return getAttr(x, n->s().s);
    }
    if (name == "wordcount") {
      Args none;
      Val words = strMethod(e, strVal(toStr(x)), "split", none);
      if (failed) return {};
      return Val::integer(static_cast<int64_t>(words.l().items.size()));
    }
    if (name == "batch" || name == "slice") {
      std::vector<Val> items;
      if (!iterate(e, x, items)) return {};
      const Val* nv = a.get(0, name == "batch" ? "linecount" : "slices");
      if (!nv || !nv->isNumber() || intOf(*nv) <= 0) return fail(e, name + " needs a positive count");
      const size_t n = static_cast<size_t>(intOf(*nv));
      const Val* fill = a.get(1, "fill_with");
      std::vector<Val> out;
      if (name == "batch") {
        for (size_t k = 0; k < items.size(); k += n) {
          std::vector<Val> b(items.begin() + static_cast<long>(k), items.begin() + static_cast<long>(std::min(items.size(), k + n)));
          if (fill && b.size() < n) b.resize(n, *fill);
          out.push_back(listOf(std::move(b)));
        }
      } else {
        const size_t per = items.size() / n, extra = items.size() % n;
        size_t off = 0;
        for (size_t k = 0; k < n; ++k) {
          const size_t len = per + (k < extra ? 1 : 0);
          std::vector<Val> b(items.begin() + static_cast<long>(off), items.begin() + static_cast<long>(off + len));
          off += len;
          if (fill && k >= extra && extra) b.push_back(*fill);
          out.push_back(listOf(std::move(b)));
        }
      }
      return listOf(std::move(out));
    }
    return fail(e, "No filter named '" + name + "'.");
  }
  Val sortKey(const Val& v, bool caseSensitive) {
    if (!caseSensitive && v.k == K::Str) return strVal(mapChars(v.s(), cpLower));
    return v;
  }
  template <typename KeyF>
  bool sortVals(const Expr& e, std::vector<Val>& items, KeyF&& key, bool reverse) {
    std::vector<std::pair<Val, size_t>> keyed;
    keyed.reserve(items.size());
    for (size_t k = 0; k < items.size(); ++k) keyed.emplace_back(key(items[k]), k);
    bool ok = true;
    std::stable_sort(keyed.begin(), keyed.end(), [&](const auto& x, const auto& y) {
      int r = 0;
      if (!order(reverse ? y.first : x.first, reverse ? x.first : y.first, r)) ok = false;
      return r < 0;
    });
    if (!ok) return fail(e, "'<' not supported between the sorted values"), false;
    std::vector<Val> out;
    out.reserve(items.size());
    for (auto& [k, idx] : keyed) out.push_back(items[idx]);
    items = std::move(out);
    return true;
  }

  // ---- tests
  Val test(const Expr& e, Frame& f) {
    Val x = eval(*e.kids[0], f);
    if (failed) return {};
    Args a;
    if (!evalArgs(e, 1, f, a)) return {};
    Val r = runTest(e, e.name, x, a);
    if (failed) return {};
    return e.negated ? Val::boolean(!r.b) : r;
  }
  Val runTest(const Expr& e, const std::string& n, const Val& x, Args& a) {
    auto B = [](bool v) { return Val::boolean(v); };
    if (n == "defined") return B(!x.isUndef());
    if (n == "undefined") return B(x.isUndef());
    if (n == "none") return B(x.k == K::None);
    if (n == "boolean") return B(x.k == K::Bool);
    if (n == "false") return B(x.k == K::Bool && !x.b);
    if (n == "true") return B(x.k == K::Bool && x.b);
    if (n == "integer") return B(x.k == K::Int);
    if (n == "float") return B(x.k == K::Float);
    if (n == "number") return B(x.isNumber());
    if (n == "string") return B(x.k == K::Str);
    if (n == "mapping") return B(x.k == K::Dict);
    if (n == "iterable") return B(x.k == K::Undef || x.k == K::Str || x.k == K::List || x.k == K::Dict);
    if (n == "sequence") return B(x.k == K::Undef || x.k == K::Str || x.k == K::List || x.k == K::Dict);
    if (n == "callable") return B(x.k == K::Macro || x.k == K::Func);
    if (n == "escaped") return B(false);
    if (n == "filter" || n == "test") return B(x.k == K::Str);  // approximation: names are not checked
    if (n == "lower" || n == "upper") {
      if (x.k != K::Str) return B(false);
      Args none;
      return strMethod(e, x, n == "lower" ? "islower" : "isupper", none);
    }
    const Val* arg = a.get(0, "other");
    if (n == "sameas") {
      if (!arg) return fail(e, "sameas needs an argument");
      if (x.k != arg->k) return B(false);
      if (x.k == K::None || x.k == K::Undef) return B(true);
      if (x.k == K::Bool) return B(x.b == arg->b);
      if (x.k == K::Int) return B(x.i == arg->i);
      return B(x.p == arg->p);
    }
    if (n == "odd" || n == "even" || n == "divisibleby") {
      if (!x.isNumber()) return fail(e, "number required");
      if (n == "divisibleby") {
        if (!arg || !arg->isNumber() || numOf(*arg) == 0) return fail(e, "divisibleby needs a non-zero number");
        return B(std::fmod(numOf(x), numOf(*arg)) == 0);
      }
      const int64_t v = intOf(x);
      return B((v % 2 != 0) == (n == "odd"));
    }
    if (n == "in") {
      if (!arg) return fail(e, "in needs an argument");
      const Val r = contains(e, *arg, x);
      return r;
    }
    struct C {
      const char* name;
      Cmp c;
    };
    static const C cmps[] = {{"eq", Cmp::Eq},  {"equalto", Cmp::Eq},     {"==", Cmp::Eq}, {"ne", Cmp::Ne},
                             {"!=", Cmp::Ne},  {"gt", Cmp::Gt},          {">", Cmp::Gt},  {"greaterthan", Cmp::Gt},
                             {"ge", Cmp::Ge},  {">=", Cmp::Ge},          {"lt", Cmp::Lt}, {"<", Cmp::Lt},
                             {"lessthan", Cmp::Lt}, {"le", Cmp::Le},     {"<=", Cmp::Le}};
    for (const C& c : cmps)
      if (n == c.name) {
        if (!arg) return fail(e, "test '" + n + "' needs an argument");
        return compare(e, c.c, x, *arg);
      }
    return fail(e, "No test named '" + n + "'.");
  }

  // ---- statements
  Flow execBody(const Body& b, Frame& f) {
    for (const NodeP& n : b) {
      const Flow fl = exec(*n, f);
      if (fl != Flow::Ok) return fl;
    }
    return Flow::Ok;
  }
  Flow exec(const Node& n, Frame& f) {
    if (failed) return Flow::Err;
    switch (n.t) {
      case NodeT::Text: out->append(n.text, false); return Flow::Ok;
      case NodeT::Output: {
        const Val v = eval(*n.expr, f);
        if (failed) return Flow::Err;
        pyStr(*out, v, false);
        return Flow::Ok;
      }
      case NodeT::If: {
        for (const auto& [c, body] : n.branches) {
          const Val v = eval(*c, f);
          if (failed) return Flow::Err;
          if (truthy(v)) return execBody(body, f);
        }
        return execBody(n.elseBody, f);
      }
      case NodeT::For: return execFor(n, f);
      case NodeT::Set: {
        Val v = eval(*n.expr, f);
        if (failed) return Flow::Err;
        return assign(n, f, std::move(v)) ? Flow::Ok : Flow::Err;
      }
      case NodeT::SetBlock:
      case NodeT::FilterBlock: {
        Str buf;
        Str* saved = out;
        out = &buf;
        const Flow fl = execBody(n.body, f);
        out = saved;
        if (fl == Flow::Err || failed) return Flow::Err;
        Val v = strVal(std::move(buf));
        if (n.expr) {
          placeholder = &v;
          Val r = eval(*n.expr, f);
          placeholder = nullptr;
          if (failed) return Flow::Err;
          v = std::move(r);
        }
        if (n.t == NodeT::FilterBlock) {
          pyStr(*out, v, false);
          return Flow::Ok;
        }
        return assign(n, f, std::move(v)) ? Flow::Ok : Flow::Err;
      }
      case NodeT::Macro: {
        Val v;
        v.k = K::Macro;
        v.p = std::const_pointer_cast<MacroNode>(std::shared_ptr<const MacroNode>(n.macro));
        f.set(n.macro->name, std::move(v));
        return Flow::Ok;
      }
      case NodeT::Break: return Flow::Break;
      case NodeT::Continue: return Flow::Continue;
      case NodeT::Body: return execBody(n.body, f);
      case NodeT::With: {
        Frame inner;
        inner.parent = &f;
        for (const auto& [names, ex] : n.withAssigns) {
          Val v = eval(*ex, f);
          if (failed) return Flow::Err;
          inner.set(names[0], std::move(v));
        }
        return execBody(n.body, inner);
      }
    }
    return Flow::Ok;
  }
  bool assign(const Node& n, Frame& f, Val v) {
    if (n.nsAttr) {
      Val* ns = f.find(n.targets[0]);
      if (!ns || ns->k != K::NS) {
        fail(n, "cannot assign attribute on non-namespace object");
        return false;
      }
      ns->d().set(Val::str(n.targets[1]), std::move(v));
      return true;
    }
    if (n.tupleTarget) return bind(n, f, v);
    f.set(n.targets[0], std::move(v));
    return true;
  }
  Flow execFor(const Node& n, Frame& f) {
    const Val it = eval(*n.expr, f);
    if (failed) return Flow::Err;
    auto st = std::make_shared<LoopState>();
    std::vector<Val> items;
    if (!iterate(*n.expr, it, items)) return Flow::Err;
    if (n.cond) {
      for (Val& v : items) {
        Frame tmp;
        tmp.parent = &f;
        if (!bind(n, tmp, v)) return Flow::Err;
        const Val c = eval(*n.cond, tmp);
        if (failed) return Flow::Err;
        if (truthy(c)) st->items.push_back(std::move(v));
      }
    } else {
      st->items = std::move(items);
    }
    if (st->items.empty()) return execBody(n.elseBody, f);
    Val loopVal;
    loopVal.k = K::Loop;
    loopVal.p = st;
    for (size_t k = 0; k < st->items.size(); ++k) {
      st->idx = k;
      Frame fr;
      fr.parent = &f;
      fr.vars.reserve(4);
      fr.vars.emplace_back("loop", loopVal);
      if (!bind(n, fr, st->items[k])) return Flow::Err;
      const Flow fl = execBody(n.body, fr);
      if (fl == Flow::Err) return fl;
      if (fl == Flow::Break) break;
    }
    return Flow::Ok;
  }
};

Val fromJson(const json::Value& j, bool user) {
  switch (j.kind) {
    case json::Value::Kind::Null: return Val::none();
    case json::Value::Kind::Bool: return Val::boolean(j.boolean);
    case json::Value::Kind::Number: return j.integral ? Val::integer(j.integer) : Val::flt(j.number);
    case json::Value::Kind::String: return Val::str(j.string, user);
    case json::Value::Kind::Array: {
      auto l = std::make_shared<List>();
      l->items.reserve(j.array.size());
      for (const auto& x : j.array) l->items.push_back(fromJson(x, user));
      return Val::list(std::move(l));
    }
    case json::Value::Kind::Object: {
      auto d = std::make_shared<Dict>();
      const auto keys = j.keys();
      d->items.reserve(keys.size());
      for (const std::string* k : keys) d->items.emplace_back(Val::str(*k), fromJson(j.object.at(*k), user));
      return Val::dict(std::move(d));
    }
  }
  return {};
}

}  // namespace

Expected<Str> renderProgram(const Program& prog, const json::Value& messages, const TemplateOptions& o) {
  Interp I(o);
  for (const char* g : {"raise_exception", "strftime_now", "range", "namespace", "dict"}) I.globals.set(g, Interp::func(g));
  Frame& r = I.root;
  r.vars.reserve(16);
  if (!o.bosToken.empty()) r.set("bos_token", Val::str(o.bosToken));
  if (!o.eosToken.empty()) r.set("eos_token", Val::str(o.eosToken));
  r.set("messages", fromJson(messages, true));
  r.set("tools", Val::none());
  r.set("documents", Val::none());
  r.set("add_generation_prompt", Val::boolean(o.addGenerationPrompt));
  if (o.kwargs.isObject())
    for (const std::string* k : o.kwargs.keys()) {
      const bool user = *k == "tools" || *k == "documents";
      r.set(*k, fromJson(o.kwargs.object.at(*k), user));
    }
  Str out;
  out.s.reserve(4096);
  I.out = &out;
  I.execBody(prog.body, r);
  if (I.failed) return Status::error(I.err);
  return out;
}

}  // namespace lk::text::jinja_detail
