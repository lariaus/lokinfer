// Chat-template lexer + parser: jinja2 3.1's lexer rules (lexer.py tokeniter) with trim_blocks + lstrip_blocks, and its
// recursive-descent expression grammar (parser.py). See the design note in jinja.cpp.
#include <cstring>
#include <string>

#include "jinja_internal.h"

namespace lk::text::jinja_detail {

// ---------------------------------------------------------------------------------------------------------------------
// Unicode helpers

uint32_t utf8Next(std::string_view s, size_t& i) {
  const unsigned char c = static_cast<unsigned char>(s[i]);
  auto cont = [&](size_t k) { return i + k < s.size() && (static_cast<unsigned char>(s[i + k]) & 0xC0) == 0x80; };
  if (c < 0x80) return ++i, c;
  if ((c & 0xE0) == 0xC0 && cont(1)) {
    const uint32_t v = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
    i += 2;
    return v;
  }
  if ((c & 0xF0) == 0xE0 && cont(1) && cont(2)) {
    const uint32_t v = ((c & 0x0Fu) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                       (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
    i += 3;
    return v;
  }
  if ((c & 0xF8) == 0xF0 && cont(1) && cont(2) && cont(3)) {
    const uint32_t v = ((c & 0x07u) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                       ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) | (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
    i += 4;
    return v;
  }
  return ++i, c;
}

void utf8Append(std::string& o, uint32_t c) {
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

// Python str.isspace() (== `\s` of Python's re on str patterns).
bool pyIsSpace(uint32_t c) {
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

namespace {

// Length of s without its trailing Python whitespace.
size_t rstripLen(std::string_view s) {
  size_t end = s.size();
  while (end > 0) {
    size_t b = end - 1;
    while (b > 0 && (static_cast<unsigned char>(s[b]) & 0xC0) == 0x80) --b;
    size_t j = b;
    const uint32_t c = utf8Next(s, j);
    if (j != end || !pyIsSpace(c)) break;
    end = b;
  }
  return end;
}
// Position after the Python whitespace starting at pos.
size_t skipSpace(std::string_view s, size_t pos) {
  while (pos < s.size()) {
    size_t j = pos;
    if (!pyIsSpace(utf8Next(s, j))) break;
    pos = j;
  }
  return pos;
}

// ---------------------------------------------------------------------------------------------------------------------
// Lexer

enum class Tk : uint8_t { Data, BlockBegin, BlockEnd, VarBegin, VarEnd, Name, String, Int, Float, Op, Eof };

struct Token {
  Tk t = Tk::Eof;
  std::string v;  // Data / Name / String (decoded) / Op text
  size_t off = 0;
  int64_t i = 0;
  double f = 0;
};

struct Lexer {
  std::string_view src;
  std::vector<Token> toks;
  std::string err;
  size_t errOff = 0;

  bool fail(size_t off, std::string m) {
    if (err.empty()) err = std::move(m), errOff = off;
    return false;
  }
  void push(Tk t, std::string v, size_t off) {
    Token k;
    k.t = t;
    k.v = std::move(v);
    k.off = off;
    toks.push_back(std::move(k));
  }
  bool startsWith(size_t pos, std::string_view w) const { return src.substr(pos, w.size()) == w; }

  // Text before a tag, with jinja2's OptionalLStrip rules. tagIsVar: `{{` (never lstripped).
  void emitText(size_t from, size_t to, char sign, bool tagIsVar, bool lineStarting) {
    std::string_view text = src.substr(from, to - from);
    if (sign == '-') {
      text = text.substr(0, rstripLen(text));
    } else if (sign != '+' && !tagIsVar) {  // lstrip_blocks
      const size_t nl = text.rfind('\n');
      const size_t l = nl == std::string_view::npos ? 0 : nl + 1;
      if ((l > 0 || lineStarting) && l < text.size() && skipSpace(text, l) == text.size()) text = text.substr(0, l);
    }
    if (!text.empty()) push(Tk::Data, std::string(text), from);
  }

  // Matches a block end at pos (`+%}`, `-%}\s*`, `%}\n?`); returns the position after it or npos.
  size_t blockEnd(size_t pos, bool& lineStarting) const {
    if (startsWith(pos, "+%}")) return lineStarting = false, pos + 3;
    if (startsWith(pos, "-%}")) {
      const size_t e = skipSpace(src, pos + 3);
      lineStarting = e > pos + 3 && src[e - 1] == '\n';
      return e;
    }
    if (startsWith(pos, "%}")) {
      if (pos + 2 < src.size() && src[pos + 2] == '\n') return lineStarting = true, pos + 3;
      return lineStarting = false, pos + 2;
    }
    return std::string_view::npos;
  }

  bool string(size_t& pos) {
    const size_t start = pos;
    const char q = src[pos++];
    std::string o;
    while (true) {
      if (pos >= src.size()) return fail(start, "unexpected end of string");
      const char c = src[pos];
      if (c == q) {
        ++pos;
        break;
      }
      if (c != '\\') {
        o += c, ++pos;
        continue;
      }
      if (pos + 1 >= src.size()) return fail(start, "unexpected end of string");
      const char e = src[pos + 1];
      pos += 2;
      auto hex = [&](int n, uint32_t& v) {
        v = 0;
        for (int k = 0; k < n; ++k) {
          if (pos >= src.size()) return false;
          const char h = src[pos++];
          v <<= 4;
          if (h >= '0' && h <= '9') v |= static_cast<uint32_t>(h - '0');
          else if (h >= 'a' && h <= 'f') v |= static_cast<uint32_t>(h - 'a' + 10);
          else if (h >= 'A' && h <= 'F') v |= static_cast<uint32_t>(h - 'A' + 10);
          else return false;
        }
        return true;
      };
      switch (e) {
        case '\n': break;  // line continuation
        case '\\': o += '\\'; break;
        case '\'': o += '\''; break;
        case '"': o += '"'; break;
        case 'a': o += '\a'; break;
        case 'b': o += '\b'; break;
        case 'f': o += '\f'; break;
        case 'n': o += '\n'; break;
        case 'r': o += '\r'; break;
        case 't': o += '\t'; break;
        case 'v': o += '\v'; break;
        case 'x':
        case 'u':
        case 'U': {
          uint32_t v;
          if (!hex(e == 'x' ? 2 : e == 'u' ? 4 : 8, v) || v > 0x10FFFF) return fail(start, "bad escape in string");
          utf8Append(o, v);
          break;
        }
        default:
          if (e >= '0' && e <= '7') {
            uint32_t v = static_cast<uint32_t>(e - '0');
            for (int k = 0; k < 2 && pos < src.size() && src[pos] >= '0' && src[pos] <= '7'; ++k)
              v = v * 8 + static_cast<uint32_t>(src[pos++] - '0');
            utf8Append(o, v);
          } else {
            o += '\\', o += e;  // Python keeps unknown escapes
          }
      }
    }
    push(Tk::String, std::move(o), start);
    return true;
  }

  bool number(size_t& pos) {
    const size_t start = pos;
    auto digits = [&](size_t p) {
      const size_t s0 = p;
      while (p < src.size() && ((src[p] >= '0' && src[p] <= '9') || (src[p] == '_' && p > s0))) ++p;
      return p;
    };
    const bool afterDot = start > 0 && src[start - 1] == '.';
    // hex / octal / binary integers
    if (src[pos] == '0' && pos + 1 < src.size() && std::strchr("xXoObB", src[pos + 1])) {
      const int base = (src[pos + 1] == 'x' || src[pos + 1] == 'X') ? 16 : (src[pos + 1] == 'o' || src[pos + 1] == 'O') ? 8 : 2;
      size_t p = pos + 2;
      int64_t v = 0;
      while (p < src.size()) {
        const char c = src[p];
        int d = -1;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
        else if (c == '_') { ++p; continue; }
        if (d < 0 || d >= base) break;
        v = v * base + d, ++p;
      }
      Token k;
      k.t = Tk::Int, k.i = v, k.off = start;
      toks.push_back(k);
      pos = p;
      return true;
    }
    size_t p = digits(pos);
    bool isFloat = false;
    if (!afterDot) {
      if (p + 1 < src.size() && src[p] == '.' && src[p + 1] >= '0' && src[p + 1] <= '9') p = digits(p + 1), isFloat = true;
      if (p < src.size() && (src[p] == 'e' || src[p] == 'E')) {
        size_t q = p + 1;
        if (q < src.size() && (src[q] == '+' || src[q] == '-')) ++q;
        if (q < src.size() && src[q] >= '0' && src[q] <= '9') p = digits(q), isFloat = true;
      }
    }
    std::string lit;
    for (size_t k = start; k < p; ++k)
      if (src[k] != '_') lit += src[k];
    Token k;
    k.off = start;
    if (isFloat) {
      k.t = Tk::Float;
      k.f = std::strtod(lit.c_str(), nullptr);
    } else {
      k.t = Tk::Int;
      k.i = std::strtoll(lit.c_str(), nullptr, 10);
    }
    toks.push_back(k);
    pos = p;
    return true;
  }

  // Tokens of a `{% %}` / `{{ }}` tag starting at pos; stops after its end.
  bool tag(size_t& pos, bool block, bool& lineStarting) {
    std::vector<char> balance;
    const size_t open = pos;
    while (true) {
      if (pos >= src.size()) return fail(open, block ? "unexpected end of template (unclosed block tag)" : "unexpected end of template (unclosed variable tag)");
      if (balance.empty()) {
        if (block) {
          const size_t e = blockEnd(pos, lineStarting);
          if (e != std::string_view::npos) {
            push(Tk::BlockEnd, "", pos);
            pos = e;
            return true;
          }
        } else if (startsWith(pos, "-}}")) {
          push(Tk::VarEnd, "", pos);
          const size_t e = skipSpace(src, pos + 3);
          lineStarting = e > pos + 3 && src[e - 1] == '\n';
          pos = e;
          return true;
        } else if (startsWith(pos, "}}")) {
          push(Tk::VarEnd, "", pos);
          pos += 2;
          lineStarting = false;
          return true;
        }
      }
      const char c = src[pos];
      {
        size_t j = pos;
        if (pyIsSpace(utf8Next(src, j))) {
          pos = skipSpace(src, pos);
          continue;
        }
      }
      if (c >= '0' && c <= '9') {
        if (!number(pos)) return false;
        continue;
      }
      if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_') {
        size_t p = pos;
        while (p < src.size() && ((src[p] >= 'a' && src[p] <= 'z') || (src[p] >= 'A' && src[p] <= 'Z') ||
                                  (src[p] >= '0' && src[p] <= '9') || src[p] == '_'))
          ++p;
        push(Tk::Name, std::string(src.substr(pos, p - pos)), pos);
        pos = p;
        continue;
      }
      if (c == '\'' || c == '"') {
        if (!string(pos)) return false;
        continue;
      }
      static const char* two[] = {"//", "**", "==", "!=", ">=", "<="};
      bool matched = false;
      for (const char* o : two)
        if (startsWith(pos, o)) {
          push(Tk::Op, o, pos);
          pos += 2;
          matched = true;
          break;
        }
      if (matched) continue;
      if (std::strchr("+-/*%~[](){}><=.:|,;", c) && c != 0) {
        if (c == '(' || c == '[' || c == '{') balance.push_back(c == '(' ? ')' : c == '[' ? ']' : '}');
        if (c == ')' || c == ']' || c == '}') {
          if (balance.empty()) return fail(pos, std::string("unexpected '") + c + "'");
          if (balance.back() != c) return fail(pos, std::string("unexpected '") + c + "', expected '" + balance.back() + "'");
          balance.pop_back();
        }
        push(Tk::Op, std::string(1, c), pos);
        ++pos;
        continue;
      }
      return fail(pos, std::string("unexpected char '") + c + "'");
    }
  }

  bool run() {
    size_t pos = 0;
    bool lineStarting = true;
    const size_t n = src.size();
    while (pos < n) {
      size_t q = pos, found = std::string_view::npos;
      while ((q = src.find('{', q)) != std::string_view::npos) {
        if (q + 1 < n && (src[q + 1] == '%' || src[q + 1] == '{' || src[q + 1] == '#')) {
          found = q;
          break;
        }
        ++q;
      }
      if (found == std::string_view::npos) {
        push(Tk::Data, std::string(src.substr(pos)), pos);
        break;
      }
      const char kind = src[found + 1];
      size_t after = found + 2;
      char sign = 0;
      if (after < n && (src[after] == '-' || src[after] == '+')) sign = src[after++];
      // {% raw %}
      size_t rawBodyStart = std::string_view::npos;
      bool rawLineStarting = false;
      if (kind == '%') {
        size_t p = skipSpace(src, after);
        if (startsWith(p, "raw")) {
          p = skipSpace(src, p + 3);
          if (startsWith(p, "-%}")) {
            rawBodyStart = skipSpace(src, p + 3);
            rawLineStarting = rawBodyStart > p + 3 && src[rawBodyStart - 1] == '\n';
          } else if (startsWith(p, "%}")) {
            rawBodyStart = p + 2;
          }
        }
      }
      emitText(pos, found, sign, kind == '{', lineStarting);
      lineStarting = false;
      if (rawBodyStart != std::string_view::npos) {
        // body up to {%(-|+|)\s*endraw\s*(+%}|-%}\s*|%}\n?)
        size_t s = rawBodyStart;
        while (true) {
          const size_t t = src.find("{%", s);
          if (t == std::string_view::npos) return fail(found, "Missing end of raw directive");
          size_t p = t + 2;
          char esign = 0;
          if (p < n && (src[p] == '-' || src[p] == '+')) esign = src[p++];
          p = skipSpace(src, p);
          if (startsWith(p, "endraw")) {
            p = skipSpace(src, p + 6);
            bool ls = false;
            const size_t e = blockEnd(p, ls);
            if (e != std::string_view::npos) {
              emitText(rawBodyStart, t, esign, false, rawLineStarting);
              pos = e;
              lineStarting = ls;
              break;
            }
          }
          s = t + 2;
        }
        continue;
      }
      if (kind == '#') {
        size_t p = after;
        while (true) {
          const size_t t = src.find("#}", p);
          if (t == std::string_view::npos) return fail(found, "Missing end of comment tag");
          if (t > after && src[t - 1] == '-' && t - 1 >= after) {
            pos = skipSpace(src, t + 2);
            lineStarting = pos > t + 2 && src[pos - 1] == '\n';
          } else if (t > after && src[t - 1] == '+') {
            pos = t + 2;
            lineStarting = false;
          } else if (t + 2 < n && src[t + 2] == '\n') {
            pos = t + 3;
            lineStarting = true;
          } else {
            pos = t + 2;
            lineStarting = false;
          }
          break;
        }
        continue;
      }
      push(kind == '%' ? Tk::BlockBegin : Tk::VarBegin, "", found);
      pos = after;
      if (!tag(pos, kind == '%', lineStarting)) return false;
    }
    push(Tk::Eof, "", n);
    return true;
  }
};

// ---------------------------------------------------------------------------------------------------------------------
// Parser

struct Parser {
  std::vector<Token>& t;
  std::string_view src;
  size_t i = 0;
  std::string err;
  size_t errOff = 0;
  std::vector<size_t> lineStarts;

  Parser(std::vector<Token>& toks, std::string_view s) : t(toks), src(s) {
    lineStarts.push_back(0);
    for (size_t k = 0; k < s.size(); ++k)
      if (s[k] == '\n') lineStarts.push_back(k + 1);
  }
  void pos(size_t off, int& line, int& col) const {
    size_t lo = 0, hi = lineStarts.size();
    while (hi - lo > 1) {
      const size_t mid = (lo + hi) / 2;
      if (lineStarts[mid] <= off) lo = mid;
      else hi = mid;
    }
    line = static_cast<int>(lo + 1);
    col = static_cast<int>(off - lineStarts[lo] + 1);
  }
  const Token& cur() const { return t[i]; }
  const Token& peek(size_t k = 1) const { return t[std::min(i + k, t.size() - 1)]; }
  bool isOp(std::string_view o) const { return cur().t == Tk::Op && cur().v == o; }
  bool isName(std::string_view n) const { return cur().t == Tk::Name && cur().v == n; }
  bool failed() const { return !err.empty(); }
  std::nullptr_t fail(std::string m) {
    if (err.empty()) err = std::move(m), errOff = cur().off;
    return nullptr;
  }
  std::string describe(const Token& k) const {
    switch (k.t) {
      case Tk::Eof: return "end of template";
      case Tk::BlockEnd: return "end of statement block";
      case Tk::VarEnd: return "end of print statement";
      case Tk::BlockBegin: return "begin of statement block";
      case Tk::VarBegin: return "begin of print statement";
      case Tk::Data: return "template data";
      case Tk::Int:
      case Tk::Float: return "number";
      case Tk::String: return "string";
      default: return "'" + k.v + "'";
    }
  }
  bool expectOp(std::string_view o) {
    if (!isOp(o)) return fail("expected '" + std::string(o) + "', got " + describe(cur())), false;
    ++i;
    return true;
  }
  bool expectBlockEnd() {
    if (cur().t != Tk::BlockEnd) return fail("expected end of statement block, got " + describe(cur())), false;
    ++i;
    return true;
  }
  ExprP mk(Op op, size_t off) {
    auto e = std::make_unique<Expr>();
    e->op = op;
    pos(off, e->line, e->col);
    return e;
  }
  NodeP mkNode(NodeT nt, size_t off) {
    auto n = std::make_unique<Node>();
    n->t = nt;
    pos(off, n->line, n->col);
    return n;
  }

  // ---- expressions
  bool isTupleEnd(const std::vector<std::string_view>& extraEnd) const {
    if (cur().t == Tk::VarEnd || cur().t == Tk::BlockEnd || isOp(")")) return true;
    for (auto n : extraEnd)
      if (isName(n)) return true;
    return false;
  }
  ExprP parseTuple(bool simplified = false, bool withCondexpr = true, const std::vector<std::string_view>& extraEnd = {},
                   bool explicitParens = false) {
    const size_t off = cur().off;
    std::vector<ExprP> args;
    bool isTuple = false;
    while (true) {
      if (!args.empty() && !expectOp(",")) return nullptr;
      if (isTupleEnd(extraEnd)) break;
      ExprP e = simplified ? parsePrimary() : parseExpression(withCondexpr);
      if (!e) return nullptr;
      args.push_back(std::move(e));
      if (isOp(",")) isTuple = true;
      else break;
    }
    if (!isTuple) {
      if (!args.empty()) return std::move(args[0]);
      if (!explicitParens) return fail("Expected an expression, got " + describe(cur()));
    }
    ExprP e = mk(Op::TupleLit, off);
    e->kids = std::move(args);
    return e;
  }
  ExprP parseExpression(bool withCondexpr = true) { return withCondexpr ? parseCondExpr() : parseOr(); }
  ExprP parseCondExpr() {
    const size_t off = cur().off;
    ExprP e1 = parseOr();
    if (!e1) return nullptr;
    while (isName("if")) {
      ++i;
      ExprP e2 = parseOr();
      if (!e2) return nullptr;
      ExprP e3;
      if (isName("else")) {
        ++i;
        e3 = parseCondExpr();
        if (!e3) return nullptr;
      }
      ExprP c = mk(Op::CondExpr, off);
      c->kids.push_back(std::move(e2));  // test
      c->kids.push_back(std::move(e1));  // then
      c->kids.push_back(std::move(e3));  // else (may be null)
      e1 = std::move(c);
    }
    return e1;
  }
  ExprP parseOr() {
    ExprP l = parseAnd();
    while (l && isName("or")) {
      const size_t off = cur().off;
      ++i;
      ExprP r = parseAnd();
      if (!r) return nullptr;
      ExprP e = mk(Op::Or, off);
      e->kids.push_back(std::move(l)), e->kids.push_back(std::move(r));
      l = std::move(e);
    }
    return l;
  }
  ExprP parseAnd() {
    ExprP l = parseNot();
    while (l && isName("and")) {
      const size_t off = cur().off;
      ++i;
      ExprP r = parseNot();
      if (!r) return nullptr;
      ExprP e = mk(Op::And, off);
      e->kids.push_back(std::move(l)), e->kids.push_back(std::move(r));
      l = std::move(e);
    }
    return l;
  }
  ExprP parseNot() {
    if (isName("not")) {
      const size_t off = cur().off;
      ++i;
      ExprP x = parseNot();
      if (!x) return nullptr;
      ExprP e = mk(Op::Not, off);
      e->kids.push_back(std::move(x));
      return e;
    }
    return parseCompare();
  }
  ExprP parseCompare() {
    const size_t off = cur().off;
    ExprP first = parseMath1();
    if (!first) return nullptr;
    ExprP e;
    while (true) {
      Cmp c;
      if (isOp("==")) c = Cmp::Eq;
      else if (isOp("!=")) c = Cmp::Ne;
      else if (isOp("<")) c = Cmp::Lt;
      else if (isOp("<=")) c = Cmp::Le;
      else if (isOp(">")) c = Cmp::Gt;
      else if (isOp(">=")) c = Cmp::Ge;
      else if (isName("in")) c = Cmp::In;
      else if (isName("not") && peek().t == Tk::Name && peek().v == "in") c = Cmp::NotIn, ++i;
      else break;
      ++i;
      ExprP r = parseMath1();
      if (!r) return nullptr;
      if (!e) {
        e = mk(Op::Compare, off);
        e->kids.push_back(std::move(first));
      }
      e->cmps.push_back(c);
      e->kids.push_back(std::move(r));
    }
    return e ? std::move(e) : std::move(first);
  }
  ExprP binary(Op op, ExprP l, ExprP r, size_t off) {
    ExprP e = mk(op, off);
    e->kids.push_back(std::move(l)), e->kids.push_back(std::move(r));
    return e;
  }
  ExprP parseMath1() {
    ExprP l = parseConcat();
    while (l && (isOp("+") || isOp("-"))) {
      const Op op = isOp("+") ? Op::Add : Op::Sub;
      const size_t off = cur().off;
      ++i;
      ExprP r = parseConcat();
      if (!r) return nullptr;
      l = binary(op, std::move(l), std::move(r), off);
    }
    return l;
  }
  ExprP parseConcat() {
    const size_t off = cur().off;
    ExprP l = parseMath2();
    if (!l || !isOp("~")) return l;
    ExprP e = mk(Op::Concat, off);
    e->kids.push_back(std::move(l));
    while (isOp("~")) {
      ++i;
      ExprP r = parseMath2();
      if (!r) return nullptr;
      e->kids.push_back(std::move(r));
    }
    return e;
  }
  ExprP parseMath2() {
    ExprP l = parsePow();
    while (l && (isOp("*") || isOp("/") || isOp("//") || isOp("%"))) {
      const Op op = isOp("*") ? Op::Mul : isOp("/") ? Op::Div : isOp("//") ? Op::FloorDiv : Op::Mod;
      const size_t off = cur().off;
      ++i;
      ExprP r = parsePow();
      if (!r) return nullptr;
      l = binary(op, std::move(l), std::move(r), off);
    }
    return l;
  }
  ExprP parsePow() {
    ExprP l = parseUnary();
    while (l && isOp("**")) {
      const size_t off = cur().off;
      ++i;
      ExprP r = parseUnary();
      if (!r) return nullptr;
      l = binary(Op::Pow, std::move(l), std::move(r), off);
    }
    return l;
  }
  ExprP parseUnary(bool withFilter = true) {
    ExprP node;
    const size_t off = cur().off;
    if (isOp("-") || isOp("+")) {
      const Op op = isOp("-") ? Op::Neg : Op::Pos;
      ++i;
      ExprP x = parseUnary(false);
      if (!x) return nullptr;
      node = mk(op, off);
      node->kids.push_back(std::move(x));
    } else {
      node = parsePrimary();
    }
    if (!node) return nullptr;
    node = parsePostfix(std::move(node));
    if (node && withFilter) node = parseFilterExpr(std::move(node));
    return node;
  }
  ExprP parsePrimary() {
    const Token& k = cur();
    const size_t off = k.off;
    if (k.t == Tk::Name) {
      ExprP e;
      if (k.v == "true" || k.v == "True" || k.v == "false" || k.v == "False") {
        e = mk(Op::Const, off);
        e->value = Val::boolean(k.v[0] == 't' || k.v[0] == 'T');
      } else if (k.v == "none" || k.v == "None") {
        e = mk(Op::Const, off);
        e->value = Val::none();
      } else {
        e = mk(Op::Name, off);
        e->name = k.v;
      }
      ++i;
      return e;
    }
    if (k.t == Tk::String) {
      std::string s;
      while (cur().t == Tk::String) s += cur().v, ++i;  // adjacent literals concatenate
      ExprP e = mk(Op::Const, off);
      e->value = Val::str(std::move(s));
      return e;
    }
    if (k.t == Tk::Int || k.t == Tk::Float) {
      ExprP e = mk(Op::Const, off);
      e->value = k.t == Tk::Int ? Val::integer(k.i) : Val::flt(k.f);
      ++i;
      return e;
    }
    if (isOp("(")) {
      ++i;
      ExprP e = parseTuple(false, true, {}, true);
      if (!e || !expectOp(")")) return nullptr;
      return e;
    }
    if (isOp("[")) {
      ++i;
      ExprP e = mk(Op::ListLit, off);
      while (!isOp("]")) {
        if (!e->kids.empty() && !expectOp(",")) return nullptr;
        if (isOp("]")) break;
        ExprP x = parseExpression();
        if (!x) return nullptr;
        e->kids.push_back(std::move(x));
      }
      ++i;
      return e;
    }
    if (isOp("{")) {
      ++i;
      ExprP e = mk(Op::DictLit, off);
      while (!isOp("}")) {
        if (!e->kids.empty() && !expectOp(",")) return nullptr;
        if (isOp("}")) break;
        ExprP key = parseExpression();
        if (!key || !expectOp(":")) return nullptr;
        ExprP val = parseExpression();
        if (!val) return nullptr;
        e->kids.push_back(std::move(key)), e->kids.push_back(std::move(val));
      }
      ++i;
      return e;
    }
    return fail("unexpected " + describe(k));
  }
  ExprP parsePostfix(ExprP node) {
    while (node) {
      if (isOp(".") || isOp("[")) node = parseSubscript(std::move(node));
      else if (isOp("(")) node = parseCall(std::move(node));
      else break;
    }
    return node;
  }
  ExprP parseFilterExpr(ExprP node) {
    while (node) {
      if (isOp("|")) node = parseFilter(std::move(node));
      else if (isName("is")) node = parseTest(std::move(node));
      else if (isOp("(")) node = parseCall(std::move(node));
      else break;
    }
    return node;
  }
  ExprP parseSubscript(ExprP node) {
    const size_t off = cur().off;
    if (isOp(".")) {
      ++i;
      if (cur().t == Tk::Name) {
        ExprP e = mk(Op::GetAttr, off);
        e->name = cur().v;
        e->kids.push_back(std::move(node));
        ++i;
        return e;
      }
      if (cur().t == Tk::Int) {
        ExprP e = mk(Op::GetItem, off);
        ExprP c = mk(Op::Const, cur().off);
        c->value = Val::integer(cur().i);
        e->kids.push_back(std::move(node)), e->kids.push_back(std::move(c));
        ++i;
        return e;
      }
      return fail("expected name or number");
    }
    ++i;  // [
    std::vector<ExprP> args;
    while (!isOp("]")) {
      if (!args.empty()) {
        if (!expectOp(",")) return nullptr;
        if (isOp("]")) break;
      }
      ExprP a = parseSubscribed();
      if (!a) return nullptr;
      args.push_back(std::move(a));
    }
    ++i;
    if (args.empty()) return fail("expected subscript expression");
    ExprP idx;
    if (args.size() == 1) {
      idx = std::move(args[0]);
    } else {
      idx = mk(Op::TupleLit, off);
      idx->kids = std::move(args);
    }
    ExprP e = mk(Op::GetItem, off);
    e->kids.push_back(std::move(node)), e->kids.push_back(std::move(idx));
    return e;
  }
  ExprP parseSubscribed() {
    const size_t off = cur().off;
    std::vector<ExprP> args;
    if (isOp(":")) {
      ++i;
      args.push_back(nullptr);
    } else {
      ExprP node = parseExpression();
      if (!node) return nullptr;
      if (!isOp(":")) return node;
      ++i;
      args.push_back(std::move(node));
    }
    if (isOp(":")) {
      args.push_back(nullptr);
    } else if (!isOp("]") && !isOp(",")) {
      ExprP x = parseExpression();
      if (!x) return nullptr;
      args.push_back(std::move(x));
    } else {
      args.push_back(nullptr);
    }
    bool step = false;
    if (isOp(":")) {
      ++i;
      step = true;
      if (!isOp("]") && !isOp(",")) {
        ExprP x = parseExpression();
        if (!x) return nullptr;
        args.push_back(std::move(x));
      } else {
        args.push_back(nullptr);
      }
    } else {
      args.push_back(nullptr);
    }
    ExprP e = mk(Op::Slice, off);
    e->kids = std::move(args);
    e->hasStep = step;
    return e;
  }
  bool parseArgs(Expr& e) {  // at '('
    ++i;
    bool any = false;
    while (!isOp(")")) {
      if (any && !expectOp(",")) return false;
      if (isOp(")")) break;
      any = true;
      if (isOp("*") || isOp("**")) return fail("*args / **kwargs in calls are not supported"), false;
      if (cur().t == Tk::Name && peek().t == Tk::Op && peek().v == "=") {
        e.kwnames.push_back(cur().v);
        i += 2;
        ExprP v = parseExpression();
        if (!v) return false;
        e.kids.push_back(std::move(v));
      } else {
        if (!e.kwnames.empty()) return fail("positional argument after keyword argument"), false;
        ExprP v = parseExpression();
        if (!v) return false;
        e.kids.push_back(std::move(v));
      }
    }
    ++i;
    return true;
  }
  ExprP parseCall(ExprP node) {
    ExprP e = mk(Op::Call, cur().off);
    e->kids.push_back(std::move(node));
    if (!parseArgs(*e)) return nullptr;
    return e;
  }
  bool dottedName(std::string& out) {
    if (cur().t != Tk::Name) return fail("expected a name, got " + describe(cur())), false;
    out = cur().v;
    ++i;
    while (isOp(".") && peek().t == Tk::Name) out += "." + peek().v, i += 2;
    return true;
  }
  ExprP parseFilter(ExprP node, bool startInline = true) {
    while (isOp("|") || !startInline) {
      if (startInline || isOp("|")) ++i;
      startInline = true;
      const size_t off = cur().off;
      ExprP e = mk(Op::Filter, off);
      if (!dottedName(e->name)) return nullptr;
      e->kids.push_back(std::move(node));
      if (isOp("(") && !parseArgs(*e)) return nullptr;
      node = std::move(e);
    }
    return node;
  }
  ExprP parseTest(ExprP node) {
    const size_t off = cur().off;
    ++i;  // is
    ExprP e = mk(Op::Test, off);
    if (isName("not")) ++i, e->negated = true;
    if (!dottedName(e->name)) return nullptr;
    e->kids.push_back(std::move(node));
    const Token& k = cur();
    if (isOp("(")) {
      if (!parseArgs(*e)) return nullptr;
    } else if ((k.t == Tk::Name || k.t == Tk::String || k.t == Tk::Int || k.t == Tk::Float || isOp("(") || isOp("[") ||
                isOp("{")) &&
               !(k.t == Tk::Name && (k.v == "else" || k.v == "or" || k.v == "and"))) {
      if (k.t == Tk::Name && k.v == "is") return fail("You cannot chain multiple tests with is");
      ExprP a = parsePrimary();
      if (a) a = parsePostfix(std::move(a));
      if (!a) return nullptr;
      e->kids.push_back(std::move(a));
    }
    return e;
  }

  // ---- statements
  // Parses until a block whose first name is in `ends` (left at that name) or EOF (error when ends is non-empty).
  bool parseBody(Body& out, const std::vector<std::string_view>& ends) {
    while (true) {
      const Token& k = cur();
      if (k.t == Tk::Eof) {
        if (!ends.empty()) {
          std::string want;
          for (auto e : ends) want += (want.empty() ? "'" : " or '") + std::string(e) + "'";
          return fail("Unexpected end of template. Jinja was looking for the following tags: " + want), false;
        }
        return true;
      }
      if (k.t == Tk::Data) {
        NodeP n = mkNode(NodeT::Text, k.off);
        n->text = k.v;
        out.push_back(std::move(n));
        ++i;
        continue;
      }
      if (k.t == Tk::VarBegin) {
        NodeP n = mkNode(NodeT::Output, k.off);
        ++i;
        n->expr = parseTuple();
        if (!n->expr) return false;
        if (cur().t != Tk::VarEnd) return fail("expected end of print statement, got " + describe(cur())), false;
        ++i;
        out.push_back(std::move(n));
        continue;
      }
      if (k.t == Tk::BlockBegin) {
        ++i;
        if (cur().t != Tk::Name) return fail("tag name expected"), false;
        for (auto e : ends)
          if (cur().v == e) return true;
        NodeP n = parseStatement();
        if (!n) return false;
        out.push_back(std::move(n));
        continue;
      }
      return fail("unexpected " + describe(k)), false;
    }
  }
  bool endTag(std::string_view name) {  // at the end name
    if (!isName(name)) return fail("expected '" + std::string(name) + "'"), false;
    ++i;
    return expectBlockEnd();
  }
  bool assignTarget(Node& n, bool withNamespace, const std::vector<std::string_view>& extraEnd) {
    if (withNamespace && cur().t == Tk::Name && peek().t == Tk::Op && peek().v == ".") {
      if (peek(2).t != Tk::Name) return fail("expected attribute name"), false;
      n.targets = {cur().v, peek(2).v};
      n.nsAttr = true;
      i += 3;
      return true;
    }
    bool paren = false;
    if (isOp("(")) paren = true, ++i;
    while (true) {
      if (cur().t != Tk::Name) return fail("can't assign to " + describe(cur())), false;
      n.targets.push_back(cur().v);
      ++i;
      if (!isOp(",")) break;
      n.tupleTarget = true;
      ++i;
      bool end = paren ? isOp(")") : false;
      for (auto e : extraEnd) end = end || isName(e);
      if (end || isOp("=") || cur().t == Tk::BlockEnd) break;
    }
    if (paren && !expectOp(")")) return false;
    if (paren) n.tupleTarget = n.tupleTarget || n.targets.size() > 1;
    return true;
  }
  NodeP parseStatement() {
    const Token& k = cur();
    const size_t off = k.off;
    const std::string name = k.v;
    ++i;
    if (name == "if") {
      NodeP n = mkNode(NodeT::If, off);
      ExprP c = parseTuple(false, false);
      if (!c || !expectBlockEnd()) return nullptr;
      while (true) {
        Body b;
        if (!parseBody(b, {"elif", "else", "endif"})) return nullptr;
        n->branches.emplace_back(std::move(c), std::move(b));
        if (isName("elif")) {
          ++i;
          c = parseTuple(false, false);
          if (!c || !expectBlockEnd()) return nullptr;
          continue;
        }
        if (isName("else")) {
          ++i;
          if (!expectBlockEnd() || !parseBody(n->elseBody, {"endif"})) return nullptr;
        }
        if (!endTag("endif")) return nullptr;
        return n;
      }
    }
    if (name == "for") {
      NodeP n = mkNode(NodeT::For, off);
      if (!assignTarget(*n, false, {"in"})) return nullptr;
      if (!isName("in")) return fail("expected 'in'");
      ++i;
      n->expr = parseTuple(false, false, {"recursive"});
      if (!n->expr) return nullptr;
      if (isName("if")) {
        ++i;
        n->cond = parseExpression();
        if (!n->cond) return nullptr;
      }
      if (isName("recursive")) return fail("recursive for loops are not supported");
      if (!expectBlockEnd() || !parseBody(n->body, {"endfor", "else"})) return nullptr;
      if (isName("else")) {
        ++i;
        if (!expectBlockEnd() || !parseBody(n->elseBody, {"endfor"})) return nullptr;
      }
      if (!endTag("endfor")) return nullptr;
      return n;
    }
    if (name == "set") {
      NodeP n = mkNode(NodeT::Set, off);
      if (!assignTarget(*n, true, {})) return nullptr;
      if (isOp("=")) {
        ++i;
        n->expr = parseTuple();
        if (!n->expr || !expectBlockEnd()) return nullptr;
        return n;
      }
      n->t = NodeT::SetBlock;
      if (isOp("|")) {
        n->expr = parseFilter(mk(Op::Placeholder, cur().off));
        if (!n->expr) return nullptr;
      }
      if (!expectBlockEnd() || !parseBody(n->body, {"endset"}) || !endTag("endset")) return nullptr;
      return n;
    }
    if (name == "macro") {
      NodeP n = mkNode(NodeT::Macro, off);
      auto m = std::make_shared<MacroNode>();
      if (cur().t != Tk::Name) return fail("expected macro name");
      m->name = cur().v;
      ++i;
      if (!expectOp("(")) return nullptr;
      while (!isOp(")")) {
        if (!m->params.empty() && !expectOp(",")) return nullptr;
        if (isOp(")")) break;
        if (cur().t != Tk::Name) return fail("expected parameter name");
        m->params.push_back(cur().v);
        ++i;
        ExprP def;
        if (isOp("=")) {
          ++i;
          def = parseExpression();
          if (!def) return nullptr;
        } else if (!m->defaults.empty() && m->defaults.back()) {
          return fail("non-default argument follows default argument");
        }
        m->defaults.push_back(std::move(def));
      }
      ++i;
      if (!expectBlockEnd() || !parseBody(m->body, {"endmacro"}) || !endTag("endmacro")) return nullptr;
      n->macro = std::move(m);
      return n;
    }
    if (name == "break" || name == "continue") {
      NodeP n = mkNode(name == "break" ? NodeT::Break : NodeT::Continue, off);
      if (!expectBlockEnd()) return nullptr;
      return n;
    }
    if (name == "generation") {  // transformers' AssistantTracker: renders its body unchanged
      NodeP n = mkNode(NodeT::Body, off);
      if (!expectBlockEnd() || !parseBody(n->body, {"endgeneration"}) || !endTag("endgeneration")) return nullptr;
      return n;
    }
    if (name == "filter") {
      NodeP n = mkNode(NodeT::FilterBlock, off);
      n->expr = parseFilter(mk(Op::Placeholder, cur().off), false);
      if (!n->expr || !expectBlockEnd() || !parseBody(n->body, {"endfilter"}) || !endTag("endfilter")) return nullptr;
      return n;
    }
    if (name == "with") {
      NodeP n = mkNode(NodeT::With, off);
      while (cur().t != Tk::BlockEnd) {
        if (!n->withAssigns.empty() && !expectOp(",")) return nullptr;
        Node tgt;
        if (!assignTarget(tgt, false, {})) return nullptr;
        if (!expectOp("=")) return nullptr;
        ExprP v = parseExpression();
        if (!v) return nullptr;
        n->withAssigns.emplace_back(std::move(tgt.targets), std::move(v));
      }
      ++i;
      if (!parseBody(n->body, {"endwith"}) || !endTag("endwith")) return nullptr;
      return n;
    }
    --i;
    return fail("Encountered unknown tag '" + name + "'.");
  }
};

}  // namespace

Expected<std::unique_ptr<Program>> parseProgram(std::string_view source) {
  auto prog = std::make_unique<Program>();
  // Newlines: \r\n and \r become \n; one trailing newline is dropped (keep_trailing_newline=False).
  std::string& s = prog->source;
  s.reserve(source.size());
  for (size_t k = 0; k < source.size(); ++k) {
    if (source[k] == '\r') {
      s += '\n';
      if (k + 1 < source.size() && source[k + 1] == '\n') ++k;
    } else {
      s += source[k];
    }
  }
  if (!s.empty() && s.back() == '\n') s.pop_back();
  Lexer lx{s, {}, {}, 0};
  const bool lexOk = lx.run();
  Parser p(lx.toks, s);
  if (!lexOk) {
    int line, col;
    p.pos(lx.errOff, line, col);
    return Status::error("chat template " + std::to_string(line) + ":" + std::to_string(col) + ": " + lx.err);
  }
  if (!p.parseBody(prog->body, {}) || p.failed()) {
    int line, col;
    p.pos(p.errOff, line, col);
    return Status::error("chat template " + std::to_string(line) + ":" + std::to_string(col) + ": " + p.err);
  }
  return prog;
}

}  // namespace lk::text::jinja_detail
