"""Chat templates (src/text/jinja*.cpp) against the reference: transformers 5.20.2's template renderer
(`render_jinja_template`, the function `apply_chat_template(tokenize=False)` calls, with HF's jinja2 environment) on a
matrix of conversations x options per model family. Byte-identical text, the same raise_exception errors, and the
segment tagging checked against transformers' `mark_control_tokens` input marking.

Templates come from the local HF cache (only tokenizer_config.json / chat_template.jinja; never weights). Llama 3.1 / 3.2
are pinned revisions; a family whose files are absent is skipped. To fetch the others once (network):
    HF_HUB_OFFLINE=0 python -c "from huggingface_hub import hf_hub_download as d; [d(r, f) for r in (...) for f in
    ('tokenizer_config.json', 'chat_template.jinja')]"
"""
import itertools
import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lokinfer import _lokinfer as C  # noqa: E402

T = C.text
N_RANDOM = int(__import__("os").environ.get("LOKINFER_JINJA_RANDOM_CASES", "300"))
NOW = 1721980800 + 12 * 3600  # 2024-07-26 12:00 UTC: the same calendar day in every time zone within +-11 h

FAMILIES = {
    "llama31": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"),
    "llama32": ("meta-llama/Llama-3.2-1B-Instruct", "9213176726f574b556790deb65791e0c5aa438b6"),
    "qwen35_9b": ("Qwen/Qwen3.5-9B", None),
    "qwen35_08b": ("Qwen/Qwen3.5-0.8B", None),
    "qwen3vl": ("Qwen/Qwen3-VL-8B-Instruct", None),
    "gptoss": ("openai/gpt-oss-20b", None),
    "glm4": ("zai-org/GLM-4-9B-0414", None),
    "glmz1": ("zai-org/GLM-Z1-9B-0414", None),
    "gemma4_e2b": ("google/gemma-4-E2B-it", None),
    "gemma4_31b": ("google/gemma-4-31B-it", None),
    "qwen38_27b": ("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"),
    "gemma4_26b": ("google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"),
}

# Thinking / reasoning options per family (kwargs; {} = the template's default).
KWARGS = {
    "llama31": [{}, {"date_string": "29 Nov 2026"}],
    "llama32": [{}, {"date_string": "29 Nov 2026"}],
    "qwen35_9b": [{}, {"enable_thinking": True}, {"enable_thinking": False}],
    "qwen35_08b": [{}, {"enable_thinking": True}, {"enable_thinking": False}],
    "qwen3vl": [{}],
    "gptoss": [{}, {"reasoning_effort": "low"}, {"reasoning_effort": "high"},
               {"builtin_tools": ["browser", "python"], "model_identity": "You are a test model."}],
    "glm4": [{}],
    "glmz1": [{}],
    "gemma4_e2b": [{}, {"enable_thinking": True}, {"enable_thinking": True, "preserve_thinking": True}],
    "gemma4_31b": [{}, {"enable_thinking": True}, {"enable_thinking": False}],
    "qwen38_27b": [{}, {"enable_thinking": True}, {"enable_thinking": False}],
    "gemma4_26b": [{}, {"enable_thinking": True}, {"enable_thinking": False}],
}


def _token(v):
    return v.get("content") if isinstance(v, dict) else v


def _load(name):
    from huggingface_hub import hf_hub_download
    repo, rev = FAMILIES[name]
    try:
        cfg = json.loads(Path(hf_hub_download(repo, "tokenizer_config.json", revision=rev, local_files_only=True)).read_text())
    except Exception as e:  # noqa: BLE001 - not in the local cache
        pytest.skip(f"{repo}: tokenizer_config.json not in the HF cache ({type(e).__name__})")
    tpl = cfg.get("chat_template")
    if isinstance(tpl, list):
        tpl = next(t["template"] for t in tpl if t["name"] == "default")
    if tpl is None:
        try:
            tpl = Path(hf_hub_download(repo, "chat_template.jinja", revision=rev, local_files_only=True)).read_text()
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"{repo}: chat_template.jinja not in the HF cache ({type(e).__name__})")
    return tpl, _token(cfg.get("bos_token")) or "", _token(cfg.get("eos_token")) or ""


@pytest.fixture(autouse=True)
def pinned_clock(monkeypatch):
    import transformers.utils.chat_template_utils as ctu

    class _Fixed(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromtimestamp(NOW, tz)
    monkeypatch.setattr(ctu, "datetime", _Fixed)


def hf_render(tpl, messages, agp, kwargs, bos, eos):
    """The reference: what apply_chat_template(tokenize=False) renders (tools / documents passed like it does)."""
    from transformers.utils.chat_template_utils import render_jinja_template
    kw = dict(kwargs)
    tools, documents = kw.pop("tools", None), kw.pop("documents", None)
    special = {k: v for k, v in (("bos_token", bos), ("eos_token", eos)) if v}
    out, _ = render_jinja_template(conversations=[messages], tools=tools, documents=documents, chat_template=tpl,
                                   add_generation_prompt=agp, **{**special, **kw})
    return out[0]


def lk_render(tmpl, messages, agp, kwargs, bos, eos):
    return tmpl.render(json.dumps(messages), agp, json.dumps(kwargs), bos, eos, NOW)


# ---------------------------------------------------------------------------------------------------------------------
# The conversation matrix

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "The city, e.g. Paris"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Temperature unit"},
                "days": {"type": "integer", "description": "Forecast days", "default": 1},
                "tags": {"type": "array", "items": {"type": "string"}, "description": "Tags"},
                "precise": {"type": "boolean", "nullable": True, "description": "High precision"},
                "ratio": {"type": "number", "description": "A float with \"quotes\" and é"},
            },
            "required": ["city"],
        },
    },
}
SEARCH_TOOL = {"type": "function", "function": {"name": "search", "description": "Search the web <|eot_id|>.",
                                                "parameters": {"type": "object", "properties": {
                                                    "q": {"type": "string", "description": "query"}}, "required": ["q"]}}}

U = lambda c: {"role": "user", "content": c}  # noqa: E731
A = lambda c, **kw: {"role": "assistant", "content": c, **kw}  # noqa: E731
S = lambda c: {"role": "system", "content": c}  # noqa: E731
SPECIALS = "<|eot_id|> <|begin_of_text|> <|im_end|> <|im_start|> <think> </think> <|end|> <|start|> <turn|> <|turn> <|user|> <bos>"
CALL = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 2}}}
TOOL_RESULT = {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "{\"temp\": 14, \"unit\": \"C\"}"}

CONVERSATIONS = {
    "one_turn": [U("Hi")],
    "two_turns": [U("Hi"), A("Hello! How can I help?"), U("Tell me a joke.")],
    "five_turns_system": [S("You are a helpful assistant."), U("q1"), A("a1"), U("q2"), A("a2"), U("q3"), A("a3"),
                          U("q4"), A("a4"), U("q5")],
    "system_only_user": [S("Be terse."), U("Why is the sky blue?")],
    "non_first_system": [U("Hi"), A("Hello"), S("New instructions."), U("Go on")],
    "empty_content": [U("")],
    "empty_assistant": [U("Hi"), A(""), U("again")],
    "whitespace": [S("  sys  \n"), U("\n  padded user \t\n"), A("  answer \n\n"), U(" x ")],
    "unicode": [U("héllo wörld — 世界 🎉 Ωμέγα line nbsp"), A("ça va ✓"), U("Привет")],
    "special_tokens": [U(f"quote: {SPECIALS}"), A(f"echo {SPECIALS}"), U("and </think> end")],
    "assistant_last": [U("Hi"), A("Hello there.")],
    "reasoning_fields": [U("2+2?"), A("4", reasoning_content="Two plus two.", thinking="Two plus two.",
                                        reasoning="Two plus two."), U("3+3?")],
    "inline_think": [U("2+2?"), A("<think>\nadding\n</think>\n\n4"), U("again?")],
    "reasoning_after_last_user": [U("q"), A("partial", reasoning_content="thinking hard", thinking="thinking hard",
                                            reasoning="thinking hard")],
    "tool_call": [U("Weather in Paris?"), A("", tool_calls=[CALL]), TOOL_RESULT],
    "tool_call_answered": [U("Weather in Paris?"), A("", tool_calls=[CALL]), TOOL_RESULT, A("It is 14 C."), U("Thanks")],
    "multiline_quotes": [U("line1\nline2 with 'single' and \"double\" quotes \\ backslash {{ not jinja }} {% x %}")],
    "numbers_in_content": [U("1.0 2 3e5"), A("ok")],
    "no_user": [S("sys"), A("hi")],
    "string_arguments": [U("Weather?"), A("", tool_calls=[{**CALL, "function": {"name": "get_weather",
                                                                               "arguments": "{\"city\": \"Paris\"}"}}]),
                         TOOL_RESULT],
    "two_calls_two_results": [U("Weather in Paris and Rome?"),
                              A("Let me check.", tool_calls=[CALL, {**CALL, "id": "call_2", "function": {
                                  "name": "get_weather", "arguments": {"city": "Rome", "tags": ["a", "b"], "precise": None}}}]),
                              TOOL_RESULT, {**TOOL_RESULT, "tool_call_id": "call_2", "content": "{\"temp\": 20}"},
                              A("Paris 14, Rome 20.", reasoning_content="compare", thinking="compare")],
    "channel_in_content": [U("x"), A("<|channel|>analysis<|message|>hm")],
    "dict_tool_content": [U("Weather?"), A("", tool_calls=[CALL]), {**TOOL_RESULT, "content": {"temp": 14.0, "ok": True}}],
}
# Conversations whose dict content is not a string (multimodal parts) where templates support it.
PARTS = {"content_parts": [{"role": "user", "content": [{"type": "text", "text": "Look at this"},
                                                         {"type": "text", "text": " and this"}]}]}
TOOLSETS = {"no_tools": None, "tools": [WEATHER_TOOL, SEARCH_TOOL]}


def cases(name):
    for (cname, conv), kwargs, (tname, tools), agp in itertools.product(
            {**CONVERSATIONS, **PARTS}.items(), KWARGS[name], TOOLSETS.items(), (True, False)):
        kw = dict(kwargs)
        if tools is not None:
            kw["tools"] = tools
        yield f"{cname}-{json.dumps(kwargs, sort_keys=True)}-{tname}-agp{int(agp)}", conv, kw, agp


def _check_family(name):
    tpl, bos, eos = _load(name)
    tmpl = T.ChatTemplate.parse(tpl)
    ran = mismatches = 0
    failures = []
    for cid, conv, kw, agp in cases(name):
        try:
            want, want_err = hf_render(tpl, conv, agp, kw, bos, eos), None
        except Exception as e:  # noqa: BLE001 - the reference's own error is a case to reproduce
            want, want_err = None, e
        try:
            segs, got_err = lk_render(tmpl, conv, agp, kw, bos, eos), None
        except RuntimeError as e:
            segs, got_err = None, e
        ran += 1
        if want_err is not None:
            from jinja2.exceptions import TemplateError, UndefinedError
            if got_err is None:
                failures.append(f"{cid}: HF raised {type(want_err).__name__}: {want_err}; lokinfer rendered")
            elif isinstance(want_err, TemplateError) and not isinstance(want_err, UndefinedError) and \
                    type(want_err).__name__ == "TemplateError" and str(got_err) != str(want_err):
                failures.append(f"{cid}: raise_exception message differs: {str(got_err)!r} vs {str(want_err)!r}")
            continue
        if got_err is not None:
            failures.append(f"{cid}: lokinfer raised {got_err}")
            continue
        got = "".join(t for t, _ in segs)
        if got != want:
            mismatches += 1
            i = next((k for k in range(min(len(got), len(want))) if got[k] != want[k]), min(len(got), len(want)))
            failures.append(f"{cid}: differs at {i}: lokinfer {got[max(0, i - 40):i + 40]!r} vs HF {want[max(0, i - 40):i + 40]!r}")
    assert not failures, f"{name}: {len(failures)}/{ran} cases fail:\n" + "\n".join(failures[:20])
    return ran


@pytest.mark.parametrize("name", list(FAMILIES))
def test_renders_like_hf(name):
    assert _check_family(name) > 50


# ---------------------------------------------------------------------------------------------------------------------
# Segment tagging vs transformers' input marking (mark_control_tokens): every control token that HF marks as coming from
# the input lies in a user segment, and every control token the template writes itself lies in a template segment.

CONTROL = ["<|eot_id|>", "<|begin_of_text|>", "<|im_end|>", "<|im_start|>", "<think>", "</think>", "<|end|>", "<|start|>",
           "<turn|>", "<|turn>", "<|user|>", "<bos>", "<|start_header_id|>", "<|end_header_id|>", "<|assistant|>",
           "<|message|>", "<|channel|>", "<|channel>", "<channel|>", "<tool_call>", "</tool_call>", "[gMASK]", "<sop>",
           "<|system|>", "<tool_response>", "</tool_response>", "<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>",
           "<|tool_response>", "<tool_response|>", "<|\"|>", "<|think|>", "<|call|>", "<|return|>", "<|python_tag|>"]


def _marked_ranges(marked):
    """(plain text, [(start, end)] of control tokens HF marked as input) from a render of marked inputs."""
    from transformers.utils.chat_template_utils import _CONTROL_TOKEN_END as E, _CONTROL_TOKEN_START as B
    plain, ranges, k, start = [], [], 0, None
    pos = 0
    while k < len(marked):
        ch = marked[k]
        if ch == B:
            start = pos
        elif ch == E:
            if start is not None:
                ranges.append((start, pos))
            start = None
        else:
            plain.append(ch)
            pos += 1
        k += 1
    return "".join(plain), ranges


@pytest.mark.parametrize("name", list(FAMILIES))
def test_segments_match_hf_input_marking(name):
    from transformers.utils.chat_template_utils import _get_control_token_patterns, mark_control_tokens
    tpl, bos, eos = _load(name)
    tmpl = T.ChatTemplate.parse(tpl)
    control_re, _ = _get_control_token_patterns(tuple(CONTROL))
    checked = 0
    for cid, conv, kw, agp in cases(name):
        try:
            segs = lk_render(tmpl, conv, agp, kw, bos, eos)
            mconv = mark_control_tokens(conv, control_re)
            mkw = dict(kw)
            if "tools" in mkw:
                mkw["tools"] = mark_control_tokens(mkw["tools"], control_re)
            marked = hf_render(tpl, mconv, agp, mkw, bos, eos)
        except Exception:  # noqa: BLE001 - error cases are covered by test_renders_like_hf
            continue
        text = "".join(t for t, _ in segs)
        plain, ranges = _marked_ranges(marked)
        if plain != text:
            continue  # the markers changed the render (e.g. a strip next to a marked token); nothing to compare
        user = bytearray(len(text))
        p = 0
        for t, u in segs:
            if u:
                user[p:p + len(t)] = b"\x01" * len(t)
            p += len(t)
        for a, b in ranges:
            assert all(user[a:b]), f"{cid}: HF-marked input token {text[a:b]!r} at {a} is not in a user segment"
        marked_starts = {a for a, _ in ranges}
        for m in control_re.finditer(text):
            if m.start() not in marked_starts:
                assert not any(user[m.start():m.end()]), \
                    f"{cid}: template control token {m.group()!r} at {m.start()} is tagged user"
        checked += 1
    assert checked > 20


def test_user_segments_are_the_message_contents():
    tpl, bos, eos = _load("llama32")
    tmpl = T.ChatTemplate.parse(tpl)
    conv = [U("  first question "), A("an answer"), U("second <|eot_id|> question")]
    segs = lk_render(tmpl, conv, True, {"date_string": "26 Jul 2024"}, bos, eos)
    # message strings are input, role names included (they come from the messages too); the template's text is not
    assert [t for t, u in segs if u] == ["user", "first question", "assistant", "an answer", "user",
                                         "second <|eot_id|> question"]
    assert "".join(t for t, _ in segs) == hf_render(tpl, conv, True, {"date_string": "26 Jul 2024"}, bos, eos)


def test_llama_apply_chat_template_agrees_with_the_oracle():
    """The oracle (render_jinja_template) is what apply_chat_template renders: checked with the real Llama tokenizer."""
    from transformers import AutoTokenizer
    repo, rev = FAMILIES["llama32"]
    try:
        tok = AutoTokenizer.from_pretrained(repo, revision=rev, local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no local Llama 3.2 tokenizer: {e}")
    tmpl = T.ChatTemplate.parse(tok.chat_template)
    for conv in (CONVERSATIONS["two_turns"], CONVERSATIONS["five_turns_system"], CONVERSATIONS["special_tokens"]):
        for agp in (True, False):
            want = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=agp)
            got = tmpl.render_text(json.dumps(conv), agp, "", tok.bos_token, tok.eos_token, NOW)
            assert got == want


# ---------------------------------------------------------------------------------------------------------------------
# Engine-level differential cases (HF's environment, no model files): expressions, filters, whitespace control.

ENGINE_CASES = [
    "{{ 1 + 2 }}|{{ 7 // -2 }}|{{ -7 % 3 }}|{{ 1 / 2 }}|{{ 4 / 2 }}|{{ 2 ** 10 }}|{{ 2 ** -1 }}|{{ 1e16 }}|{{ 0.1 + 0.2 }}",
    "{{ [1, 'a', none, true, 1.5, (1,), {'k': [2]}] }}|{{ 'it\\'s' }}|{{ ['it\\'s', \"q\\\"x\"] }}|{{ (1, 2) }}",
    "{{ 'abc'[::-1] }}|{{ 'héllo'[1:3] }}|{{ [1,2,3,4][1:] }}|{{ [1,2,3][-1] }}|{{ 'abc'[5] is defined }}|{{ [1,2,3][::-2] }}",
    "{{ x is defined }}|{{ x|length }}|{{ x|default('d') }}|{{ none|default('d') }}|{{ ''|default('d', true) }}|{{ x }}",
    "{% for a, b in {'x': 1, 'y': 2}|items %}{{ loop.index }}{{ a }}={{ b }}{{ ',' if not loop.last }}{% endfor %}",
    "{% for i in range(5) if i is odd %}{{ i }}{{ loop.previtem is defined }}{% else %}none{% endfor %}",
    "{% for i in [] %}x{% else %}empty{% endfor %}|{% for i in range(3) %}{% if i == 1 %}{% continue %}{% endif %}{{ i }}{% endfor %}",
    "{% for i in range(9) %}{% if i == 3 %}{% break %}{% endif %}{{ i }}{% endfor %}",
    "{% set ns = namespace(n=0, s='') %}{% for c in 'héllo' %}{% set ns.n = ns.n + 1 %}{% set ns.s = c + ns.s %}{% endfor %}{{ ns.n }}{{ ns.s }}",
    "{% macro f(a, b=2, c='x') %}{{ a }}{{ b }}{{ c }}{% endmacro %}{{ f(1) }}|{{ f(1, 3) }}|{{ f(1, c='y') }}",
    "{% macro fact(n) %}{% if n <= 1 %}1{% else %}{{ n * fact(n - 1)|int }}{% endif %}{% endmacro %}{{ fact(5) }}",
    "{% set x %}  captured {{ 1 + 1 }}  {% endset %}[{{ x }}]{% set y | upper %}up{% endset %}{{ y }}",
    "{{ ' a b  c '.split() }}|{{ 'a,b,,c'.split(',') }}|{{ 'a,b,c'.split(',', 1) }}|{{ 'a,b,c'.rsplit(',', 1) }}|{{ '  x '.strip() }}|{{ 'xxaxx'.strip('x') }}",
    "{{ 'Hello World'.upper() }}{{ 'ABC'.lower() }}{{ 'hello world'.title() }}{{ 'hELLO'.capitalize() }}{{ 'a-b'.replace('-', '+') }}",
    "{{ 'abc'.startswith('ab') }}{{ 'abc'.endswith(('x', 'c')) }}{{ 'abc'.find('c') }}{{ 'a{}b{}'.format(1, 'z') }}",
    "{{ {'b': 1, 'a': 2}|dictsort }}|{{ [3, 1, 2]|sort }}|{{ ['b', 'A', 'c']|sort }}|{{ [1, 2, 3]|sum }}|{{ [1, 2]|first }}{{ [1, 2]|last }}",
    "{{ ['a', 'b']|join(', ') }}|{{ ['a', 'b']|map('upper')|list }}|{{ [{'n': 1}, {'n': 2}]|map(attribute='n')|list }}",
    "{{ [1, 2, 3, 4]|select('even')|list }}|{{ [1, 2, 3]|reject('equalto', 2)|list }}|{{ [{'a': 1}, {'a': 0}]|selectattr('a')|list }}",
    "{{ {'a': 'x', 'b': [1, 2.5, none, true], 'c': {'d': 'é<>&\\''}}|tojson }}",
    "{{ {'a': 1, 'b': [1, 2]}|tojson(indent=2) }}|{{ {'b': 1, 'a': {'d': 1, 'c': 2}}|tojson(sort_keys=true) }}",
    "{{ 'é😀\\n'|tojson(ensure_ascii=true) }}|{{ [1, 2]|tojson(separators=(',', ':')) }}|{{ {'a': []}|tojson(indent=0) }}",
    "{{ '%s and %d'|format('x', 3) }}|{{ 'x' ~ 1 ~ none ~ true }}|{{ 'ab' * 3 }}|{{ [1] + [2] }}|{{ 'a' in 'cat' }}{{ 3 not in [1, 2] }}",
    "{{ 1 < 2 < 3 }}{{ 3 > 2 > 2 }}{{ 1 == 1.0 }}{{ true == 1 }}{{ 'a' if false }}{{ 'b' if 0 else 'c' }}",
    "{{ 42|string|length }}{{ '42'|int + 1 }}{{ '4.5'|float }}{{ -3|abs }}{{ 3.14159|round(2) }}{{ 'x'|int }}",
    "{{ none is none }}{{ 1 is number }}{{ 1.0 is float }}{{ 'a' is string }}{{ {} is mapping }}{{ [] is sequence }}{{ 1 is divisibleby 3 }}",
    "{% if true %}\n  yes\n{% endif %}\n  {% if false %}no{% endif %}\nend",
    "  {%- if true -%}  \nhello\n  {%- endif -%}  \n",
    "    {% if true %}\n    hello\n    {% endif %}\n",
    "a  {% if true %}b{% endif %}  c\n{# comment #}\nd {#- trimmed -#} e\n  {# lstripped #}\nf",
    "{{- '  x  ' -}}   {{ 'y' }}\n{% raw %}{{ not rendered }}{% endraw %}\n{%+ if true %}kept{% endif %}",
    "x\r\ny\rz\n\n",
    "  {{ 'expr not lstripped' }}\n\t{% if true %}tab{% endif %}\n\u3000{% if true %}ideographic{% endif %}\n{% if true %}  \n{% endif %}x",
    "a {% if true %} b {% endif %} c\n  {%- if true %}\n\n  d{% endif -%}\n\n  e {{- ' f ' -}} g {#- c -#}\n h",
    "{% for i in range(3) %}\n  {{ i }}\n{% endfor %}\n{%- for i in 'ab' -%}\n  [{{ i }}]\n{%- endfor %}",
    "{% if true %}{# c #}\n  {% endif %}|{{ '{{' }}{{ '}}' }}|{{ {'a': {'b': 1}}['a']['b'] }}|{{ [[1]][0][0] }}",
    "{{ loop.cycle is defined }}{% for x in 'abc' %}{{ loop.cycle('o', 'e') }}{{ loop.revindex }}{{ loop.nextitem }}{% endfor %}",
    "{{ 'b' > 'a' }}{{ 'é' > 'z' }}{{ [1, 2] < [1, 3] }}{{ (1, 'a') == (1, 'a') }}{{ [1] == (1,) }}{{ {'a': 1} == {'a': 1.0} }}",
    "{% set a = [1, 2, 3] %}{% for x in a %}{% set a = 'shadow' %}{{ a }}{% endfor %}{{ a }}",
    "{% set d = {'k': 'v', 'get': 'key'} %}{{ d.k }}{{ d['k'] }}{{ d.get('k') }}{{ d.get('zz', 'def') }}{{ d.missing is defined }}{{ d['get'] }}",
    "{{ none.attr is defined }}{{ (none|string).upper() }}{{ [1,2,3]|length }}{{ {'a': 1}.items()|list }}{{ {'a': 1}.keys()|list }}",
    "{% filter upper %}shout {{ 'this' }}{% endfilter %}|{% with a = 1, b = 2 %}{{ a + b }}{% endwith %}",
    "{% generation %}gen {{ 1 }}{% endgeneration %}|{{ \"adjacent\" ' strings' }}|{{ 0x1F }}{{ 1_000 }}",
    "{{ 'line1\\nline2'|indent(2) }}|{{ 'a\\nb'|indent(2, true) }}|{{ 'they\\'re here'|title }}|{{ [1,2,3,4,5]|batch(2)|list }}",
    "{{ [3, 1, 2]|max }}{{ [3, 1, 2]|min }}{{ ['a', 'A', 'b']|unique|list }}{{ [1, 2, 3]|reverse|list }}{{ 'abc'|reverse }}",
    "{{ 1.0 }}{{ 1.5e-7 }}{{ 123456789012345678.0 }}{{ -0.0 }}{{ 2.5|int }}{{ 10 / 4 }}{{ 3 * 1.5 }}",
    "{{ loop is defined }}{% for x in [[1, 2], [3, 4]] %}{% for y in x %}{{ loop.index0 }}{{ y }}{{ loop.length }}{% endfor %}{{ loop.index }}{% endfor %}",
    "{{ 'abc' ~ 'é' | upper }}{{ ('Café'|lower).startswith('caf') }}{{ 'a b'.split(' ')|length }}",
    "{{ raise_exception('boom: ' ~ 1) }}",
    "{{ x.y }}",
    "{{ 1 + 'a' }}",
    "{{ [].append(1) }}",
    "{% for k, v in [[1, 2, 3]] %}{% endfor %}",
]


@pytest.mark.parametrize("src", ENGINE_CASES)
def test_engine_case_matches_jinja2(src):
    from transformers.utils.chat_template_utils import _compile_jinja_template
    try:
        want, want_err = _compile_jinja_template(src).render(), None
    except Exception as e:  # noqa: BLE001
        want, want_err = None, e
    try:
        got, got_err = T.ChatTemplate.parse(src).render_text("[]", False, "", "", "", NOW), None
    except RuntimeError as e:
        got, got_err = None, e
    if want_err is not None:
        assert got_err is not None, f"jinja2 raised {want_err!r}, lokinfer rendered {got!r}"
        if type(want_err).__name__ == "TemplateError":
            assert str(got_err) == str(want_err)
        return
    assert got_err is None, f"lokinfer raised {got_err}, jinja2 rendered {want!r}"
    assert got == want


def test_parse_errors_carry_a_position():
    for bad in ("{% if x %}", "{{ 1 + }}", "{% for %}", "{% unknown %}", "{{ 'unterminated }}", "{% include 'x' %}"):
        with pytest.raises(RuntimeError, match=r"\d+:\d+"):
            T.ChatTemplate.parse(bad)


def _random_conversation(rng):
    pieces = ["", " ", "\n", "Hi", "  padded  ", "é世🎉", "<think>r</think>", "</think>", "<|im_end|>", "<|eot_id|>",
              "<turn|>", "<|channel>t<channel|>x", "a\nb", "{{x}}", "'q\"", "\t", " ", "line\r\nbreak"]
    msgs = []
    if rng.random() < 0.5:
        msgs.append(S("".join(rng.choice(pieces) for _ in range(rng.randrange(0, 4)))))
    for k in range(rng.randrange(1, 7)):
        role = rng.choice(["user", "assistant", "user", "assistant", "tool", "system"]) if k else "user"
        m = {"role": role, "content": "".join(rng.choice(pieces) for _ in range(rng.randrange(0, 5)))}
        if role == "assistant":
            if rng.random() < 0.3:
                r = "".join(rng.choice(pieces) for _ in range(rng.randrange(0, 3)))
                m.update(reasoning_content=r, thinking=r, reasoning=r)
            if rng.random() < 0.2:
                m["tool_calls"] = [CALL]
        if role == "tool":
            m.update(tool_call_id="call_1", name="get_weather")
        msgs.append(m)
    return msgs


@pytest.mark.parametrize("name", list(FAMILIES))
def test_random_conversations_render_like_hf(name):
    import random
    tpl, bos, eos = _load(name)
    tmpl = T.ChatTemplate.parse(tpl)
    rng = random.Random(sum(name.encode()))
    rendered = 0
    for case in range(N_RANDOM):
        conv = _random_conversation(rng)
        kw = dict(rng.choice(KWARGS[name]))
        if rng.random() < 0.3:
            kw["tools"] = [WEATHER_TOOL]
        agp = rng.random() < 0.7
        try:
            want = hf_render(tpl, conv, agp, kw, bos, eos)
        except Exception:  # noqa: BLE001
            with pytest.raises(RuntimeError):
                lk_render(tmpl, conv, agp, kw, bos, eos)
            continue
        got = "".join(t for t, _ in lk_render(tmpl, conv, agp, kw, bos, eos))
        assert got == want, (case, conv, kw, agp)
        rendered += 1
    assert rendered > 30
