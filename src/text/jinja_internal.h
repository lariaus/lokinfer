// Chat-template interpreter internals shared by jinja.cpp (lexer, parser, API) and jinja_eval.cpp (values, evaluator,
// filters, methods). Not a public header.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "lokinfer/text/jinja.h"

namespace lk::text::jinja_detail {

// ---------------------------------------------------------------------------------------------------------------------
// Strings with input marking: `spans` are consecutive runs [previous end, end) with a user flag. Empty `spans` means the
// whole string is template text. Invariant: when non-empty, spans.back().end == s.size() and neighbours differ in flag.
struct Span {
  uint32_t end;
  bool user;
};
struct Str {
  std::string s;
  std::vector<Span> spans;

  bool anyUser() const {
    for (const Span& x : spans)
      if (x.user) return true;
    return false;
  }
  bool allUser() const { return !s.empty() && spans.size() == 1 && spans[0].user; }
  void append(std::string_view t, bool user);
  void append(const Str& o);
  void appendRange(const Str& o, size_t pos, size_t len);  // o.s[pos, pos+len) with its flags
  // Visits the runs: f(string_view text, bool user).
  template <typename F>
  void forEachRun(F&& f) const {
    if (spans.empty()) {
      if (!s.empty()) f(std::string_view(s), false);
      return;
    }
    uint32_t b = 0;
    for (const Span& x : spans) {
      if (x.end > b) f(std::string_view(s).substr(b, x.end - b), x.user);
      b = x.end;
    }
  }
};

// ---------------------------------------------------------------------------------------------------------------------
// Values (Python semantics). Heap kinds share their payload (values are immutable except namespaces).
enum class K : uint8_t { Undef, None, Bool, Int, Float, Str, List, Dict, NS, Macro, Func, Loop };

struct Val;
struct List;
struct Dict;
struct MacroNode;
struct LoopState;
struct Func;

struct Val {
  K k = K::Undef;
  bool b = false;
  int64_t i = 0;
  double f = 0.0;
  std::shared_ptr<void> p;

  static Val undef() { return Val{}; }
  static Val none() {
    Val v;
    v.k = K::None;
    return v;
  }
  static Val boolean(bool x) {
    Val v;
    v.k = K::Bool;
    v.b = x;
    return v;
  }
  static Val integer(int64_t x) {
    Val v;
    v.k = K::Int;
    v.i = x;
    return v;
  }
  static Val flt(double x) {
    Val v;
    v.k = K::Float;
    v.f = x;
    return v;
  }
  static Val str(std::shared_ptr<const Str> s) {
    Val v;
    v.k = K::Str;
    v.p = std::const_pointer_cast<Str>(std::move(s));
    return v;
  }
  static Val str(std::string s, bool user = false);
  static Val list(std::shared_ptr<List> l);
  static Val dict(std::shared_ptr<Dict> d, bool ns = false);

  const Str& s() const { return *static_cast<const Str*>(p.get()); }
  List& l() const { return *static_cast<List*>(p.get()); }
  Dict& d() const { return *static_cast<Dict*>(p.get()); }
  const MacroNode& macro() const { return *static_cast<const MacroNode*>(p.get()); }
  LoopState& loop() const { return *static_cast<LoopState*>(p.get()); }
  const Func& fn() const { return *static_cast<const Func*>(p.get()); }

  bool isUndef() const { return k == K::Undef; }
  bool isStr() const { return k == K::Str; }
  bool isNumber() const { return k == K::Int || k == K::Float || k == K::Bool; }
};

struct List {
  std::vector<Val> items;
  bool tuple = false;
};

struct Dict {  // insertion-ordered; linear lookup (template dicts are small)
  std::vector<std::pair<Val, Val>> items;
  const Val* find(std::string_view key) const;
  const Val* find(const Val& key) const;
  void set(const Val& key, Val v);
};

struct LoopState {  // the `loop` variable of a for loop
  std::vector<Val> items;
  size_t idx = 0;
};

// A builtin function or a bound method (self + name).
struct Func {
  std::string name;
  Val self;
  bool method = false;
};

// ---------------------------------------------------------------------------------------------------------------------
// AST
enum class Op : uint8_t {
  // expressions
  Const, Name, GetAttr, GetItem, Slice, Call, Filter, Test, Not, Neg, Pos, Add, Sub, Mul, Div, FloorDiv, Mod, Pow,
  Concat, And, Or, Compare, CondExpr, ListLit, TupleLit, DictLit, Placeholder,
};
enum class Cmp : uint8_t { Eq, Ne, Lt, Le, Gt, Ge, In, NotIn };

struct Expr {
  Op op = Op::Const;
  int line = 0, col = 0;
  Val value;                                // Const
  std::string name;                         // Name / GetAttr attribute / Filter / Test / kwarg-less call target name
  std::vector<std::unique_ptr<Expr>> kids;  // operands; Call: callee, args...; Filter/Test: input, args...
  std::vector<std::string> kwnames;         // Call / Filter / Test: the trailing kids.size()-kwnames.size().. are kwargs
  std::vector<Cmp> cmps;                    // Compare: kids[0] cmps[0] kids[1] cmps[1] kids[2] ...
  bool negated = false;                     // Test: `is not`
  bool hasStep = false;                     // Slice: kids = start, stop, step (nullptr when absent)
};
using ExprP = std::unique_ptr<Expr>;

enum class NodeT : uint8_t { Text, Output, If, For, Set, SetBlock, Macro, Break, Continue, Body, FilterBlock, With };

struct Node;
using NodeP = std::unique_ptr<Node>;
using Body = std::vector<NodeP>;

struct Node {
  NodeT t = NodeT::Text;
  int line = 0, col = 0;
  std::string text;                  // Text
  ExprP expr;                        // Output / Set value / For iterable / FilterBlock + SetBlock filter chain
  ExprP cond;                        // For filter
  std::vector<std::pair<ExprP, Body>> branches;  // If: (cond, body)...
  Body body, elseBody;               // For / Body / SetBlock / With / If else
  std::vector<std::string> targets;  // For / Set targets (names); Set on a namespace: targets = {ns, attr}, nsAttr = true
  bool nsAttr = false;
  bool tupleTarget = false;
  std::vector<std::pair<std::vector<std::string>, ExprP>> withAssigns;  // With
  std::shared_ptr<MacroNode> macro;  // Macro
};

struct MacroNode {
  std::string name;
  std::vector<std::string> params;
  std::vector<ExprP> defaults;  // aligned with params (nullptr: none)
  Body body;
  bool usesVarargs = false, usesKwargs = false;
};

struct Program {
  Body body;
  std::string source;  // normalized
};

// Python-compatible helpers shared by the evaluator and the tests of the module.
std::string pyFloatRepr(double v);
void utf8Append(std::string& o, uint32_t cp);
bool pyIsSpace(uint32_t cp);
// Decodes one UTF-8 code point at s[i] (invalid bytes decode as themselves, 1 byte).
uint32_t utf8Next(std::string_view s, size_t& i);

Expected<std::unique_ptr<Program>> parseProgram(std::string_view source);
Expected<Str> renderProgram(const Program& prog, const json::Value& messages, const TemplateOptions& o);

}  // namespace lk::text::jinja_detail
