"""Llama 3 E2E text pipeline (docs/impl-notes/llama3-e2e-plan.md L2; method docs/how-to-port-transformer-model-details.md
"General guidelines for writing tests", oracle O1).

O1, greedy golden with near-tie continuation: the pipeline (model folder from models/llama3/export_text.py, C++
TextModel / Session) generates greedily from the golden's prompt; its ids must equal the torch f16 golden's until a
first difference, which is allowed only where the f64 top-2 gap is < TAU (and our token must be the f64 argmax or
within the tie); from there the golden ids are teacher-forced (prompt + golden[:k], one token each: the KV prefix is
reused, so each check costs one decode step) and every position must give the f64 argmax or a near-tie.

Tiers: default = the 1B "short" case (32 tokens); slow = every 1B case + the 8B short case; long = every 8B case.
The model folders are built on first use (export: ~1 min for the 1B, ~4 min for the 8B).
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data" / "text" / "llama3"
TAU = 0.05  # correctness-testing.md: the f16 near-tie threshold on the f64 top-2 logit gap
MODELS = {"1b": "llama-3.2-1b-instruct", "8b": "llama-3.1-8b-instruct"}


def _folder(size: str) -> str:
    d = Path.home() / ".cache" / "lokinfer" / "models" / MODELS[size]
    if not (d / ".complete").exists():
        from models.llama3 import export_text
        export_text.export(size)
    return str(d)


_models: dict = {}


def _model(size: str):
    if size not in _models:
        from lokinfer import _lokinfer as C
        _models.clear()  # one big model in memory at a time
        import gc
        gc.collect()
        _models[size] = C.text.TextModel.load(_folder(size))
    return _models[size]


def _case(size: str, name: str) -> dict:
    g = json.loads((DATA / f"greedy_{size}.json").read_text())
    return next(c for c in g["cases"] if c["case"] == name)


def _o1(size: str, name: str, n: int | None = None):
    from lokinfer import _lokinfer as C
    c = _case(size, name)
    npz = Path(os.path.expanduser(c["npz"]))
    if not npz.exists():
        pytest.skip(f"forward-pass golden {npz} missing (models/llama3/goldens.py {size})")
    ref = np.load(npz)
    gap, f64 = ref["g_true_margin"], ref["g_true_argmax"]
    gold = c["gen_ids"][:n] if n else c["gen_ids"]
    m = _model(size)
    s = C.text.Session(m)
    deltas = []
    r = s.generate(raw_text=c["rendered"], raw=True, max_output_tokens=len(gold), on_delta=deltas.append)
    assert r["prompt_ids"] == c["prompt_ids"], "the pipeline's tokenizer disagrees with HF on the golden prompt"
    assert "".join(deltas) == r["text"], "streamed deltas must concatenate to the final text"
    out = r["output_ids"]
    assert len(s.cached_ids) >= len(c["prompt_ids"]) + len(out) - 1, "every fed token must be recorded"
    assert s.cached_ids == r["prompt_ids"] + out[:len(s.cached_ids) - len(r["prompt_ids"])], "KV id record wrong"
    assert len(out) == len(gold) and r["finish"] == "length"
    first = next((i for i, (a, b) in enumerate(zip(out, gold)) if a != b), None)
    if first is None:
        want = c["gen_text"] if not n else C.text.Tokenizer.decode(m.tokenizer, gold, True)
        assert r["text"] == want, "ids match but the text differs: detokenizer bug"
        return
    assert gap[first] < TAU, f"token {first}: {out[first]} vs golden {gold[first]} at f64 gap {gap[first]:.4f} >= {TAU}"
    # teacher-force the golden from the first difference: each step reuses the cached prefix (one prefill token)
    for k in range(first, len(gold)):
        prompt = c["prompt_ids"] + gold[:k]
        rk = s.generate(prompt_ids=prompt, max_output_tokens=1)
        got = rk["output_ids"][0]
        assert got == f64[k] or gap[k] < TAU, f"teacher-forced position {k}: {got} vs f64 argmax {f64[k]} (gap {gap[k]:.4f})"
        assert rk["stats"]["cached_tokens"] >= len(prompt) - 2, "the teacher-forced steps must reuse the KV prefix"


def test_1b_short_greedy_golden():
    _o1("1b", "short", n=32)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["short", "medium", "long", "xlong"])
def test_1b_greedy_golden(name):
    _o1("1b", name)


@pytest.mark.slow
def test_8b_short_greedy_golden():
    _o1("8b", "short")


@pytest.mark.slow
@pytest.mark.long
@pytest.mark.parametrize("name", ["medium", "long", "xlong"])
def test_8b_greedy_golden(name):
    _o1("8b", name)


def test_1b_pipelined_equals_synchronous():
    """O2 'bit-exact' class: the pipelined loop (one step in flight) and the synchronous loop produce the same ids."""
    from lokinfer import _lokinfer as C
    c = _case("1b", "medium")
    m1 = _model("1b")
    r1 = C.text.Session(m1).generate(raw_text=c["rendered"], raw=True, max_output_tokens=48, ignore_eos=True)
    _models.clear()
    m0 = C.text.TextModel.load(_folder("1b"), pipeline_depth=0)
    r0 = C.text.Session(m0).generate(raw_text=c["rendered"], raw=True, max_output_tokens=48, ignore_eos=True)
    assert r1["stats"]["pipelined_steps"] > 0 and r0["stats"]["pipelined_steps"] == 0
    assert r1["output_ids"] == r0["output_ids"]
    del m0


def test_1b_prefix_reuse_equals_cold():
    """O2 'near-tie' class, warm vs cold: a second request extending the first reuses its KV (LCP) and gives the same
    tokens as a cold run of the same prompt."""
    from lokinfer import _lokinfer as C
    c = _case("1b", "short")
    m = _model("1b")
    s = C.text.Session(m)
    a = s.generate(raw_text=c["rendered"], raw=True, max_output_tokens=8)
    ext = c["rendered"] + C.text.Tokenizer.decode(m.tokenizer, a["output_ids"], False)
    warm = s.generate(raw_text=ext, raw=True, max_output_tokens=16)
    assert warm["stats"]["cached_tokens"] >= len(c["prompt_ids"]) + 6
    s.reset()
    cold = s.generate(raw_text=ext, raw=True, max_output_tokens=16)
    assert cold["stats"]["cached_tokens"] == 0
    assert warm["output_ids"] == cold["output_ids"]


def test_1b_stop_and_context():
    """Stop ids end the request (finish eos, no stop-id text); max_output_tokens gives finish length; a context that
    fills gives finish context."""
    from lokinfer import _lokinfer as C
    m = _model("1b")
    s = C.text.Session(m)
    r = s.generate(raw_text=_case("1b", "short")["rendered"], raw=True, max_output_tokens=400)
    assert r["finish"] == "eos" and r["stop_id"] in m.stop_ids and r["output_ids"][-1] == r["stop_id"]
    assert "<|eot_id|>" not in r["text"]
    small = C.text.TextModel.load(_folder("1b"), ctx_size=64, warmup=False)
    r = C.text.Session(small).generate(raw_text=_case("1b", "short")["rendered"], raw=True, ignore_eos=True)
    assert r["finish"] == "context" and r["stats"]["prompt_tokens"] + r["stats"]["output_tokens"] == 64 + 1


@pytest.mark.parametrize("size", ["1b", pytest.param("8b", marks=pytest.mark.slow)])
def test_chat_template_goldens(size):
    """The model folder's chat template rendered by the C++ engine: text, ids (special tokens parsed) and chat-mode ids
    (control tokens in user text sanitized: transformers' sanitize_control_tokens=True) all equal HF's."""
    from lokinfer import _lokinfer as C
    m = C.text.TextModel.load(_folder(size), warmup=False)
    for c in json.loads((DATA / f"template_{size}.json").read_text())["cases"]:
        msgs, kw, agp = json.dumps(c["messages"]), json.dumps({"date_string": c["date"]}), c["add_generation_prompt"]
        assert m.render(msgs, kw, agp) == c["text"], c["name"]
        assert m.render_ids(msgs, kw, agp, True) == c["ids"], c["name"]
        assert m.render_ids(msgs, kw, agp, False) == c["ids_sanitized"], c["name"]


def test_1b_chat_mode_generate():
    """messages in, through the C++ template + tokenizer: the golden prompt ids and the golden greedy tokens."""
    from lokinfer import _lokinfer as C
    c = _case("1b", "short")
    s = C.text.Session(_model("1b"))
    r = s.generate(messages=json.dumps(c["messages"]), kwargs=json.dumps({"date_string": c["date"]}), max_output_tokens=32)
    assert r["prompt_ids"] == c["prompt_ids"]
    assert r["output_ids"] == c["gen_ids"][:32]
