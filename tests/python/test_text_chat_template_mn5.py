"""Mistral 5 Nano chat template (the GGUF's tokenizer.chat_template: [SYSTEM_PROMPT], [MODEL_SETTINGS] with
reasoning_effort low / high / max, [INST], [THINK] parts, [TOOL_CALLS] / [TOOL_RESULTS]) rendered by lokinfer's Jinja
engine vs transformers' render_jinja_template (docs/todo.md MN5.16). Byte-identical text and the same raise_exception
messages over the shared conversation matrix of test_text_jinja.py plus MN5-specific conversations. Skips when the
MN5 GGUF is not on disk.
"""
import itertools
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from test_text_jinja import CONVERSATIONS, PARTS, TOOLSETS, hf_render, lk_render, pinned_clock  # noqa: E402,F401

CALL = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
CALL2 = {"id": "c2", "type": "function", "function": {"name": "search", "arguments": "{\"q\": \"é\"}"}}
MN5_CONVERSATIONS = {
    "reasoning_content": [{"role": "user", "content": "2+2?"},
                          {"role": "assistant", "content": "4", "reasoning_content": "add"},
                          {"role": "user", "content": "and 3+3?"}],
    "thinking_parts": [{"role": "user", "content": "Hi"},
                       {"role": "assistant", "content": [{"type": "thinking", "thinking": "plan"},
                                                         {"type": "text", "text": "Hello"}]},
                       {"role": "user", "content": "Again"}],
    "thinking_open": [{"role": "user", "content": "Hi"},
                      {"role": "assistant", "prefix": True,
                       "content": [{"type": "thinking", "thinking": "partial", "closed": False}]}],
    "tool_round": [{"role": "system", "content": "Use tools."}, {"role": "user", "content": "Weather in Paris?"},
                   {"role": "assistant", "content": "", "tool_calls": [CALL, CALL2]},
                   {"role": "tool", "tool_call_id": "c2", "content": "found"},
                   {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
                   {"role": "tool", "content": "orphan"},
                   {"role": "assistant", "content": "It is sunny."}],
    "same_role_runs": [{"role": "user", "content": "one"}, {"role": "user", "content": "two"},
                       {"role": "assistant", "content": "a"}, {"role": "assistant", "content": "b"},
                       {"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "text", "text": ""},
                                                    {"type": "text", "text": "y"}]}],
    "prefix": [{"role": "user", "content": "Start"}, {"role": "assistant", "content": "Once upon", "prefix": True}],
    "bad_role": [{"role": "narrator", "content": "x"}],
    "image_user": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "what is it?"}]}],
}
KWARGS = [{}, {"reasoning_effort": "low"}, {"reasoning_effort": "high"}, {"reasoning_effort": "max"},
          {"reasoning_effort": "medium"}, {"reasoning_effort": None},
          {"json_schema": {"type": "object", "properties": {"a": {"type": "integer"}}}}]


@pytest.fixture(scope="module")
def template():
    sys.path.insert(0, str(ROOT))
    from models.mn5 import reference_gguf as R
    try:
        p = R.path()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"MN5 GGUF not on disk: {e}")
    if not os.path.exists(p):
        pytest.skip("MN5 GGUF not on disk")
    from models.llama3 import gguf
    g = gguf.read(p)
    toks = g.meta["tokenizer.ggml.tokens"]
    return (g.meta["tokenizer.chat_template"], toks[g.meta["tokenizer.ggml.bos_token_id"]],
            toks[g.meta["tokenizer.ggml.eos_token_id"]])


def test_renders_like_hf(template):
    from jinja2.exceptions import TemplateError, UndefinedError
    from lokinfer import _lokinfer as C
    tpl, bos, eos = template
    assert (bos, eos) == ("<s>", "</s>")
    tmpl = C.text.ChatTemplate.parse(tpl)
    failures, ran = [], 0
    convs = {**CONVERSATIONS, **PARTS, **MN5_CONVERSATIONS}
    for (cname, conv), kwargs, (tname, tools), agp in itertools.product(convs.items(), KWARGS, TOOLSETS.items(),
                                                                         (True, False)):
        kw = dict(kwargs)
        if tools is not None:
            kw["tools"] = tools
        cid = f"{cname}-{json.dumps(kwargs, sort_keys=True)}-{tname}-agp{int(agp)}"
        try:
            want, want_err = hf_render(tpl, conv, agp, kw, bos, eos), None
        except Exception as e:  # noqa: BLE001 - the reference's own error is a case to reproduce
            want, want_err = None, e
        try:
            got, got_err = "".join(t for t, _ in lk_render(tmpl, conv, agp, kw, bos, eos)), None
        except RuntimeError as e:
            got, got_err = None, e
        ran += 1
        if want_err is not None:
            if got_err is None:
                failures.append(f"{cid}: HF raised {type(want_err).__name__}: {want_err}; lokinfer rendered")
            elif isinstance(want_err, TemplateError) and not isinstance(want_err, UndefinedError) and \
                    type(want_err).__name__ == "TemplateError" and str(got_err) != str(want_err):
                failures.append(f"{cid}: raise_exception message differs: {got_err!r} vs {want_err!r}")
        elif got_err is not None:
            failures.append(f"{cid}: lokinfer raised {got_err}")
        elif got != want:
            i = next((k for k in range(min(len(got), len(want))) if got[k] != want[k]), min(len(got), len(want)))
            failures.append(f"{cid}: differs at {i}: lokinfer {got[max(0, i - 40):i + 40]!r} vs HF {want[max(0, i - 40):i + 40]!r}")
    assert not failures, f"{len(failures)}/{ran} cases fail:\n" + "\n".join(failures[:20])
    assert ran > 300
