// Chat templates: a Jinja2-subset interpreter that renders Hugging Face chat templates byte for byte like transformers'
// apply_chat_template(tokenize=False) (transformers 5.20.2, jinja2 3.1.6).
//
// Design note
// - Files: jinja_parse.cpp (lexer + parser -> AST, once per template), jinja_eval.cpp (tree-walking evaluator, values,
//   filters, tests, methods), jinja_internal.h (shared types). No exceptions, no regex engine, no ICU: runs on iOS.
// - Environment reproduced: ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols,
//   AssistantTracker]); globals raise_exception, strftime_now (TemplateOptions::nowUnixSeconds, local time zone, C locale),
//   range (MAX_RANGE 100000), namespace, dict; filter tojson = json.dumps(x, ensure_ascii=False, indent=None,
//   separators=None, sort_keys=False). Context: messages, tools (None unless given), documents (None unless given),
//   add_generation_prompt, bos_token / eos_token (undefined when empty), then every kwarg (kwargs override).
// - Subset: statements if/elif/else, for (tuple targets, `if` filter, else, loop.index/index0/revindex/revindex0/first/
//   last/length/previtem/nextitem/cycle), set (names, tuples, namespace attributes), set/endset block capture with an
//   optional filter chain, macro (defaults, keyword args, recursion; not caller/varargs/kwargs), break/continue, filter
//   blocks, with, raw, generation/endgeneration (body rendered as is). Not supported (parse error): include, import,
//   extends, block, call, recursive loops, *args / **kwargs at call sites.
//   Expressions: the full jinja2 operator grammar (condexpr, or/and/not, chained comparisons, in / not in, + - * / // % **,
//   ~, unary -/+, filters, `is [not]` tests incl. the single-argument form, calls with keyword args, attribute / item /
//   slice access with Python slicing, list / tuple / dict literals, adjacent string literals concatenated).
// - Whitespace control is done in the lexer, exactly as jinja2's tokeniter: the source's \r\n / \r become \n and one
//   trailing newline is dropped; `{%-` / `{{-` / `{#-` rstrip the preceding text (Python Unicode whitespace, newlines
//   included); `-%}` / `-}}` / `-#}` strip the following whitespace; trim_blocks drops exactly one '\n' after `%}` and
//   `#}` (never after `}}`); lstrip_blocks removes spaces / tabs (any Unicode whitespace) between the last newline and a
//   `{%` / `{#` tag (never `{{`) when only whitespace precedes the tag on its line; at the start of a text chunk this
//   applies only when the previous tag ended a line (jinja2's `line_starting`); `{%+` disables lstrip for that tag and
//   `+%}` disables trim_blocks.
// - Values follow Python: int / float / bool (1 == 1.0 == True), str (byte storage, code-point indexing / slicing /
//   length), list, tuple, dict (insertion order), namespace (the only mutable value). Printing uses Python str() /
//   repr() (None, True, 1.0, 1e+16, ['a', 1], {'k': 'v'}). Scoping as jinja2: each for-loop iteration and each macro call
//   gets a child frame (assignments in them never leak out); if/elif do not create scopes; macros resolve free names in
//   the template's top-level frame at call time. obj.name looks up attributes (dict / str / list methods) before keys;
//   obj[key] looks up keys before attributes. Mutating list / dict methods (append, pop, update, ...) are refused like
//   the immutable sandbox.
// - Undefined semantics (jinja2 default Undefined): a missing variable / key / attribute / out-of-range index is
//   Undefined. It prints as "", is falsy, iterates as empty, has length 0, `is defined` false, `is iterable` /
//   `is sequence` true, equals only Undefined, `x in undefined` is false; any attribute / item access on it, arithmetic,
//   ordering comparisons or a call on it is an error. Attribute access on None / numbers yields Undefined (no error).
// - tojson: Python json.dumps: insertion order (sort_keys sorts), ", " / ": " separators (",", ": " with indent), indent
//   int or string, ensure_ascii escapes \uXXXX (surrogate pairs), floats in repr form, NaN / Infinity, non-str keys
//   converted, no HTML escaping. JSON input numbers keep int vs float (json::Value::integral).
// - Segment tagging (llama.cpp PR #18462 input marking): strings from messages, tools and documents carry a `user` flag
//   per byte run (dict keys are not marked; kwargs other than tools / documents are not). Concatenation keeps each
//   operand's runs; one-to-one ops (upper / lower / title / capitalize / escaping in tojson / repr) and substring ops
//   (trim / strip / slices / indexing / partition / iteration over characters) keep the runs of the bytes they keep;
//   split() / rsplit() pieces are marked only if the whole source was; replace() keeps the untouched runs and marks the
//   inserted text if the source (or the replacement) was fully marked. Text written by the template and numbers are not
//   marked. render() returns the output as maximal runs of equal flag.
// - Errors: raise_exception(msg) -> Status::error(msg) with the exact message; other errors "line:col: message".
// - Performance: output and string operations append into a growing buffer (linear); values share heap payloads
//   (shared_ptr), so passing messages around never copies their strings.
#include "lokinfer/text/jinja.h"

#include "jinja_internal.h"

namespace lk::text {

ChatTemplate::ChatTemplate() = default;
ChatTemplate::~ChatTemplate() = default;

Expected<std::shared_ptr<const ChatTemplate>> ChatTemplate::parse(std::string_view source) {
  auto prog = jinja_detail::parseProgram(source);
  if (!prog) return prog.status();
  std::shared_ptr<ChatTemplate> t(new ChatTemplate());
  t->prog_ = prog.take();
  return std::shared_ptr<const ChatTemplate>(std::move(t));
}

Expected<std::vector<TemplateSegment>> ChatTemplate::render(const json::Value& messages, const TemplateOptions& o) const {
  auto out = jinja_detail::renderProgram(*prog_, messages, o);
  if (!out) return out.status();
  std::vector<TemplateSegment> segs;
  out->forEachRun([&](std::string_view t, bool user) {
    if (!segs.empty() && segs.back().user == user) segs.back().text.append(t);
    else segs.push_back({std::string(t), user});
  });
  return segs;
}

Expected<std::string> ChatTemplate::renderText(const json::Value& messages, const TemplateOptions& o) const {
  auto out = jinja_detail::renderProgram(*prog_, messages, o);
  if (!out) return out.status();
  return std::move(out->s);
}

}  // namespace lk::text
