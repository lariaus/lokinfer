"""Qwen3.8 27B UD-Q5_K_M E2E text pipeline (docs/impl-notes/qwen38-27b-e2e-plan.md Q38E.7; method
docs/how-to-port-transformer-model-details.md "General guidelines for writing tests", oracles O1 / O2 / O5), Mac GPU.

The model folder (models/qwen38/export_text.py) references the fold's weights in place; it is built on first use.
O1, greedy golden with near-tie continuation (as tests/models/test_gemma4_31b_e2e.py); goldens: models/qwen38/goldens.py
(the GGUF's arithmetic in f64; the "long" prompt, 2104 tokens, spans two prefill chunks). The recurrent state (Gated
DeltaNet conv + ssm, kv_groups "kind": "state") cannot rewind: reuse is an exact continuation or a restore of the one
snapshot taken after the prompt's last <|im_start|>assistant\n; every reuse path must equal a cold run.

Every test loads the 27B (~19 GB mapped, one model at a time): all slow, Mac only.
"""
import gc
import json
import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data" / "text" / "qwen38"
TAU = 0.05
MODEL = "qwen3.8-27b-q5_k_m"
THINK_OPEN, THINK_CLOSE = 248068, 248069

pytestmark = [pytest.mark.slow, pytest.mark.local_only]


_FRESH: set = set()


def _folder() -> str:
    d = Path.home() / ".cache" / "lokinfer" / "models" / MODEL
    if MODEL not in _FRESH:  # re-export once per process: the package bakes the runtime options of its export time
        from bench.e2e import package  # (a stale package runs old options silently; 2026-12-20 a slow tier passed on one)
        package.reexport(MODEL)
        _FRESH.add(MODEL)
    return str(d)


def _need_weights():
    from models.qwen38 import model as M
    if not os.path.isdir(M.WEIGHTS_DIR):
        pytest.skip(f"Qwen3.8 27B fold {M.WEIGHTS_DIR} missing (models/qwen38/model.py fold_checkpoint)")


class _Local:
    def __init__(self, **opts):
        from lokinfer import _lokinfer as C
        self.m = C.text.TextModel.load(_folder(), **opts)
        self.s = C.text.Session(self.m)
        self.stop_ids = list(self.m.stop_ids)

    def generate(self, messages=None, kwargs=None, on_delta=None, **kw):
        if messages is not None:
            kw["messages"] = json.dumps(messages)
        if kwargs is not None:
            kw["kwargs"] = json.dumps(kwargs)
        return self.s.generate(on_delta=on_delta, **kw)

    def reset(self):
        self.s.reset()

    @property
    def cached_ids(self):
        return list(self.s.cached_ids)

    def close(self):
        del self.s, self.m


_cache: dict = {}


def _pipe(**opts):
    _need_weights()
    if opts:
        return _Local(**opts)
    if "p" not in _cache:
        gc.collect()
        _cache["p"] = _Local()
    return _cache["p"]


def _case(name: str) -> dict:
    return next(c for c in json.loads((DATA / "greedy_27b.json").read_text())["cases"] if c["case"] == name)


def _ref(c):
    npz = Path(os.path.expanduser(c["npz"]))
    if not npz.exists():
        pytest.skip(f"forward-pass golden {npz} missing (models/qwen38/goldens.py)")
    return np.load(npz)


def _tok():
    from lokinfer import _lokinfer as C
    return C.text.Tokenizer.load(str(Path(_folder()) / "tokenizer.lktok"))


@pytest.mark.parametrize("name", ["short", "medium", "long"])
def test_greedy_golden(name):
    c = _case(name)
    ref = _ref(c)
    gap, f64 = ref["g_true_margin"], ref["g_true_argmax"]
    gold = c["gen_ids"]
    p = _pipe()
    p.reset()
    deltas = []
    r = p.generate(raw_text=c["rendered"], raw=True, max_output_tokens=len(gold), ignore_eos=True,
                   on_delta=deltas.append)
    assert r["prompt_ids"] == c["prompt_ids"], "the pipeline's tokenizer disagrees with HF on the golden prompt"
    assert "".join(deltas) == r["text"], "streamed deltas must concatenate to the final text"
    out = r["output_ids"]
    assert len(out) == len(gold)
    first = next((i for i, (a, b) in enumerate(zip(out, gold)) if a != b), None)
    print(f"\n{name}: first difference {first}, TTFT {r['stats'].get('ttft_ms')}")
    if first is None:
        assert r["text"] == c["gen_text"], "ids match but the text differs: detokenizer bug"
        return
    assert gap[first] < TAU, f"token {first}: {out[first]} vs golden {gold[first]} at f64 gap {gap[first]:.4f} >= {TAU}"
    for k in range(first, len(gold)):
        prompt = c["prompt_ids"] + gold[:k]
        rk = p.generate(prompt_ids=prompt, max_output_tokens=1)
        got = rk["output_ids"][0]
        assert got == f64[k] or gap[k] < TAU, f"teacher-forced position {k}: {got} vs {f64[k]} (gap {gap[k]:.4f})"
        assert rk["stats"]["cached_tokens"] >= len(prompt) - 2, "the teacher-forced steps must reuse the KV prefix"


def test_chat_mode_messages_and_template_goldens():
    """Messages in, through the folder's C++ template + tokenizer: the golden prompt ids and greedy tokens; every
    template golden (tools, thinking default / on / off, history) renders to HF's text and ids."""
    c = _case("short")
    p = _pipe()
    p.reset()
    r = p.generate(messages=c["messages"], kwargs={"enable_thinking": False}, max_output_tokens=16)
    assert r["prompt_ids"] == c["prompt_ids"] and r["output_ids"] == c["gen_ids"][:16]
    for t in json.loads((DATA / "template_27b.json").read_text())["cases"]:
        kw = {} if t["enable_thinking"] is None else {"enable_thinking": t["enable_thinking"]}
        if t.get("tools"):
            kw["tools"] = t["tools"]
        msgs, kws = json.dumps(t["messages"]), json.dumps(kw)
        assert p.m.render(msgs, kws, t["add_generation_prompt"]) == t["text"], t["name"]
        assert p.m.render_ids(msgs, kws, t["add_generation_prompt"], True) == t["ids"], t["name"]


def test_pipelined_equals_synchronous():
    """O2 bit-exact class: one decode step in flight vs none give the same ids."""
    c = _case("medium")
    p1 = _pipe()
    p1.reset()
    r1 = p1.generate(prompt_ids=c["prompt_ids"], max_output_tokens=32, ignore_eos=True)
    p0 = _pipe(pipeline_depth=0, warmup=False)
    try:
        r0 = p0.generate(prompt_ids=c["prompt_ids"], max_output_tokens=32, ignore_eos=True)
    finally:
        p0.close()
    assert r1["stats"]["pipelined_steps"] > 0 and r0["stats"]["pipelined_steps"] == 0
    assert r1["output_ids"] == r0["output_ids"]


def test_split_prefill_equals_cold():
    """Chunk boundaries elsewhere: 700 tokens then the rest (an exact continuation of the state: 1404 more, one chunk)
    vs the 2104-token prompt cold (2048 + 56): same tokens."""
    c = _case("long")
    ids = c["prompt_ids"]
    p = _pipe()
    p.reset()
    p.generate(prompt_ids=ids[:700], max_output_tokens=1)
    warm = p.generate(prompt_ids=ids, max_output_tokens=16, ignore_eos=True)
    assert warm["stats"]["cached_tokens"] >= 700 and warm["stats"]["state_restores"] == 0
    p.reset()
    cold = p.generate(prompt_ids=ids, max_output_tokens=16, ignore_eos=True)
    assert cold["stats"]["cached_tokens"] == 0
    assert warm["output_ids"] == cold["output_ids"]


def test_state_reuse_rules():
    """The recurrent state cannot rewind: an extension (exact continuation) reuses everything and equals cold; a
    branch from an earlier point with no snapshot there starts over (cached 0) and equals cold; a resubmitted prompt
    (lcp capped at P - 1) restores the snapshot taken after the assistant header and equals cold."""
    c = _case("medium")
    ids = c["prompt_ids"]
    p = _pipe()
    p.reset()
    a = p.generate(prompt_ids=ids, max_output_tokens=8, ignore_eos=True)
    assert a["stats"]["state_snapshots"] == 1
    ext = ids + a["output_ids"]
    warm = p.generate(prompt_ids=ext, max_output_tokens=8, ignore_eos=True)
    assert warm["stats"]["cached_tokens"] >= len(ext) - 2 and warm["stats"]["state_restores"] == 0
    p.reset()
    cold = p.generate(prompt_ids=ext, max_output_tokens=8, ignore_eos=True)
    assert warm["output_ids"] == cold["output_ids"]
    # resubmit the original prompt: the cache holds more than it, lcp = P - 1 is not a continuation -> the snapshot
    snap = len(ids) - 4  # the prompt ends <|im_start|>assistant\n + <think>\n\n</think>\n\n (4 ids)
    again = p.generate(prompt_ids=ids, max_output_tokens=8, ignore_eos=True)
    assert again["stats"]["state_restores"] == 1 and again["stats"]["cached_tokens"] == snap
    assert again["output_ids"] == a["output_ids"]
    # a branch at 300 tokens (no snapshot before it): start over
    branch = ids[:300] + _tok().encode(" Summarize the text above in one sentence.", False)
    r = p.generate(prompt_ids=branch, max_output_tokens=8, ignore_eos=True)
    assert r["stats"]["cached_tokens"] == 0
    p.reset()
    assert p.generate(prompt_ids=branch, max_output_tokens=8, ignore_eos=True)["output_ids"] == r["output_ids"]


def test_multi_turn_reuse_thinking_off():
    """Chat, thinking off: Qwen3.8's template keeps the empty <think>\n\n</think>\n\n on history turns, so turn 2
    re-renders turn 1 exactly: an exact continuation through turn 1's answer (no snapshot restore), equal to cold."""
    p = _pipe()
    p.reset()
    kw = {"enable_thinking": False}
    msgs = [{"role": "user", "content": "Name three primary colors. Answer in one short line."}]
    r1 = p.generate(messages=msgs, kwargs=kw, max_output_tokens=400)
    assert r1["finish"] == "eos" and r1["text"].strip()
    msgs += [{"role": "assistant", "content": r1["text"]}, {"role": "user", "content": "And three secondary ones?"}]
    r2 = p.generate(messages=msgs, kwargs=kw, max_output_tokens=64)
    prev = len(r1["prompt_ids"]) + len(r1["output_ids"])
    print(f"\nturn 2: cached {r2['stats']['cached_tokens']} of {prev} (prompt {len(r2['prompt_ids'])})")
    assert r2["stats"]["state_restores"] == 0 and r2["stats"]["cached_tokens"] >= prev - 1
    p.reset()
    assert p.generate(messages=msgs, kwargs=kw, max_output_tokens=64)["output_ids"] == r2["output_ids"]


def test_thinking_on_split_and_snapshot_restore():
    """Thinking on: the think block goes to result.reasoning, the answer to text, no marker leaks. Turn 2 (the
    template drops turn 1's reasoning) restores the snapshot taken after turn 1's assistant header and equals cold."""
    p = _pipe()
    p.reset()
    kw = {"enable_thinking": True}
    msgs = [{"role": "user", "content": "What is 17 * 23? Answer with the number."}]
    r1 = p.generate(messages=msgs, kwargs=kw, max_output_tokens=2048)
    print(f"\nreasoning {len(r1['reasoning'])} chars, answer {r1['text']!r}, finish {r1['finish']}")
    assert r1["finish"] == "eos" and "391" in r1["text"]
    assert r1["prompt_ids"][-2:] == [THINK_OPEN, 198]
    for t in (r1["text"], r1["reasoning"]):
        assert "<think>" not in t and "</think>" not in t
    assert r1["reasoning"].strip()
    msgs += [{"role": "assistant", "content": r1["text"]}, {"role": "user", "content": "And 18 * 23?"}]
    r2 = p.generate(messages=msgs, kwargs=kw, max_output_tokens=2048)
    st = r2["stats"]
    assert st["state_restores"] == 1 and st["cached_tokens"] == len(r1["prompt_ids"]) - 2
    assert "414" in r2["text"]
    p.reset()
    assert p.generate(messages=msgs, kwargs=kw, max_output_tokens=2048)["output_ids"] == r2["output_ids"]


def test_stop_and_context():
    """A stop id ends the request (finish eos, no marker text); a filling context gives finish context."""
    c = _case("short")
    p = _pipe()
    p.reset()
    r = p.generate(prompt_ids=c["prompt_ids"], max_output_tokens=400)
    assert r["finish"] == "eos" and r["stop_id"] in p.stop_ids and r["output_ids"][-1] == r["stop_id"]
    assert "<|im_end|>" not in r["text"]
    small = _pipe(ctx_size=64, warmup=False)
    try:
        r = small.generate(prompt_ids=c["prompt_ids"], ignore_eos=True)
    finally:
        small.close()
    assert r["finish"] == "context" and r["stats"]["prompt_tokens"] + r["stats"]["output_tokens"] == 64 + 1


def test_sampled_seeded():
    """The model's sampling defaults path (T 1.0, top-k 20, top-p 0.95): same seed same tokens, another seed others."""
    c = _case("short")
    p = _pipe()
    runs = []
    for seed in (7, 7, 8):
        p.reset()
        runs.append(p.generate(prompt_ids=c["prompt_ids"], max_output_tokens=24, ignore_eos=True, temperature=1.0,
                               top_k=20, top_p=0.95, seed=seed))
    assert runs[0]["output_ids"] == runs[1]["output_ids"] != runs[2]["output_ids"]
    assert all(0 <= t < 248320 for t in runs[0]["output_ids"])


def test_cancel():
    c = _case("short")
    p = _pipe()
    p.reset()
    r = p.generate(prompt_ids=c["prompt_ids"], max_output_tokens=2000, ignore_eos=True, cancel_after_deltas=5)
    assert r["finish"] == "interrupt" and 1 <= len(r["output_ids"]) < 2000
    after = p.generate(prompt_ids=c["prompt_ids"], max_output_tokens=8)
    assert after["output_ids"] == c["gen_ids"][:len(after["output_ids"])]


def _lumped_kl(p_ref, top_ids, top_lp) -> float:
    q = np.exp(np.asarray(top_lp, np.float64))
    ids = np.asarray(top_ids)
    pr = p_ref[ids]
    kl = float(np.sum(np.where(pr > 0, pr * (np.log(np.maximum(pr, 1e-300)) - np.log(q)), 0.0)))
    p_rest, q_rest = max(1.0 - pr.sum(), 0.0), max(1.0 - q.sum(), 1e-12)
    return kl + (p_rest * (np.log(p_rest) - np.log(q_rest)) if p_rest > 0 else 0.0)


def _softmax64(x):
    x = np.asarray(x, np.float64)
    e = np.exp(x - x.max())
    return e / e.sum()


def _kl_rows(s_or_p, c, ref, n, reset_each=False):
    rows, seq = ref["rows"], list(c["prompt_ids"]) + list(c["gen_ids"])
    dec = np.nonzero(rows >= len(c["prompt_ids"]) - 1)[0][:n]
    ours, t16s, flips = [], [], 0
    for i in dec:
        r = int(rows[i])
        if reset_each:
            s_or_p.reset()
        out = s_or_p.generate(prompt_ids=seq[:r + 1], max_output_tokens=1, top_logprobs=64)
        top = out["top_logprobs"]
        p_ref = _softmax64(ref["g_true_logits"][i])
        ours.append(_lumped_kl(p_ref, [t[0] for t in top], [t[1] for t in top]))
        t16 = np.asarray(ref["torch16_logits"][i], np.float64)
        lp = t16 - (t16.max() + np.log(np.exp(t16 - t16.max()).sum()))
        k = np.argsort(-t16)[:64]
        t16s.append(_lumped_kl(p_ref, k, lp[k]))
        j = r - (len(c["prompt_ids"]) - 1)
        if top[0][0] != int(ref["g_true_argmax"][j]) and ref["g_true_margin"][j] >= TAU:
            flips += 1
    return ours, t16s, flips


@pytest.mark.parametrize("name", ["short", "long"])
def test_teacher_forced_kl_gate(name):
    """O5: teacher-forced golden prefixes (one-token extensions on the cached KV), our top-64 vs the f64 reference.
    Gate: mean KL <= 4 x torch f16's own (+ 1e-5), no top-1 flip outside a near-tie."""
    c = _case(name)
    ref = _ref(c)
    p = _pipe()
    p.reset()
    ours, t16, flips = _kl_rows(p, c, ref, 32)
    m_ours, m_t16 = float(np.mean(ours)), float(np.mean(t16))
    print(f"\n{name}: mean KL ours {m_ours:.3e}, torch f16 {m_t16:.3e}, max ours {max(ours):.3e}, flips {flips}")
    assert flips == 0
    assert m_ours <= 4 * m_t16 + 1e-5, (m_ours, m_t16)


def test_gates_fail_on_injected_fault(monkeypatch):
    """Break it on purpose: the prefill's RoPE positions shifted by one must fail O1 and the KL gate."""
    _need_weights()
    from lokinfer import _lokinfer as C
    for p in _cache.values():
        p.close()
    _cache.clear()
    gc.collect()
    monkeypatch.setenv("LOKINFER_TEXT_FAULT", "pos+1")
    m = C.text.TextModel.load(_folder(), warmup=False)
    s = C.text.Session(m)
    c = _case("short")
    ref = _ref(c)
    r = s.generate(prompt_ids=c["prompt_ids"], max_output_tokens=16)
    first = next((i for i, (a, b) in enumerate(zip(r["output_ids"], c["gen_ids"])) if a != b), None)
    o1_fails = first is not None and ref["g_true_margin"][first] >= TAU
    ours, _, _ = _kl_rows(s, c, ref, 8, reset_each=True)
    print(f"\ninjected fault: O1 first divergence {first}, mean KL {np.mean(ours):.3e}")
    assert o1_fails, "O1 did not catch the position fault"
    assert np.mean(ours) > 1e-3, "the KL gate did not catch the position fault"


def test_bench_config_from_the_model_folder():
    """e2e_options.json (Q38E.6): bench mode = greedy, ignore EOS, thinking off; the model's sampling defaults and the
    Mac context size come from the folder (no weights loaded: --print-config exits first)."""
    import subprocess
    exe = ROOT / "build" / "lokinfer-decode"
    if not exe.exists():
        pytest.skip("lokinfer-decode not built")
    out = subprocess.run([str(exe), "-m", _folder(), "-p", "x", "--mode", "bench", "--print-config"],
                         capture_output=True, text=True, check=True).stdout
    cfg = json.loads(out)["config"]
    assert cfg["template.thinking"]["value"] == "off" and cfg["sampler.temperature"]["value"] == "0"
    assert cfg["stop.ignore_eos"]["value"] == "true" and cfg["ctx.size"]["value"] == "8448"
    assert cfg["sampler.top_k"]["value"] == "20" and cfg["sampler.top_p"]["value"] == "0.95"
