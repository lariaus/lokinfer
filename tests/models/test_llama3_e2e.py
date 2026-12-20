"""Llama 3 E2E text pipeline (docs/impl-notes/llama3-e2e-plan.md L2 / L4; method docs/how-to-port-transformer-model-
details.md "General guidelines for writing tests", oracles O1 / O2).

Backends: in-process (the C++ TextModel / Session through the Python extension), or with --device=iphone / serve the
whole pipeline on the device (LOAD_PIPELINE + GENERATE: template, tokenizer, prefill, decode loop, detokenizer and
stamps all run in LokiHost; the Mac only sends requests and checks results).

O1, greedy golden with near-tie continuation: the pipeline generates greedily from the golden's prompt; its ids must
equal the torch f16 golden's until a first difference, which is allowed only where the f64 top-2 gap is < TAU; from
there the golden ids are teacher-forced (prompt + golden[:k] as ids, one token each: the KV prefix is reused, so each
check costs one decode step) and every position must give the f64 argmax or a near-tie.

Tiers: default = the 1B "short" case (32 tokens) + the cheap equivalence / stop / template checks; slow = every 1B case
+ the 8B short case; long = every 8B case. Model folders are built on first use (models/llama3/export_text.py).
"""
import gc
import json
import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data" / "text" / "llama3"
TAU = 0.05  # correctness-testing.md: the f16 near-tie threshold on the f64 top-2 logit gap
MODELS = {"1b": "llama-3.2-1b-instruct", "8b": "llama-3.1-8b-instruct"}
REMOTE = ("iphone", "serve")


_FRESH: set = set()


def _folder(size: str) -> str:
    d = Path.home() / ".cache" / "lokinfer" / "models" / MODELS[size]
    if MODELS[size] not in _FRESH:  # re-export once per process: the package bakes the runtime options of its export time
        from bench.e2e import package  # (a stale package runs old options silently; 2026-12-20 a slow tier passed on one)
        package.reexport(MODELS[size])
        _FRESH.add(MODELS[size])
    return str(d)


class _Local:
    def __init__(self, size, **opts):
        from lokinfer import _lokinfer as C
        self.m = C.text.TextModel.load(_folder(size), **opts)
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


def _count_remote_run(config):
    """Tell the suite's guard that this test ran on the device (tests/conftest.py: a passing test that ran nothing
    there is reported as skipped)."""
    for plugin in config.pluginmanager.get_plugins():
        st = getattr(plugin, "_state", None)
        if isinstance(st, dict) and "remote_runs" in st:
            st["remote_runs"] += 1
            return


class _Remote:
    def __init__(self, dev, size, config=None, **opts):
        self.dev = dev
        self.config = config
        self.pid, _ = dev.load_pipeline(_folder(size), **opts)
        self.stop_ids = json.loads((Path(_folder(size)) / "manifest.json").read_text())["stop_ids"]
        self.cached_ids = None  # not exposed by the device protocol
        self._reset = False

    SAMPLING = ("temperature", "top_k", "top_p", "min_p", "repetition_penalty", "presence_penalty",
                "frequency_penalty", "seed", "logit_bias")

    def generate(self, messages=None, kwargs=None, on_delta=None, raw_text="", raw=False, prompt_ids=None, **kw):
        sampling = {k: kw.pop(k) for k in self.SAMPLING if k in kw}
        r = self.dev.generate(self.pid, messages=messages, raw_text=raw_text if raw else None, prompt_ids=prompt_ids,
                              kwargs=kwargs, reset=self._reset, sampling=sampling, **kw)
        self._reset = False
        if self.config is not None:
            _count_remote_run(self.config)
        for _, t in r["deltas"]:
            if on_delta:
                on_delta(t)
        return r

    def reset(self):
        self._reset = True  # applied by the next GENERATE (the device drops the session's cache first)

    def close(self):
        self.dev.free_pipeline(self.pid)


_cache: dict = {}


def _pipe(request, size, **opts):
    """The pipeline backend for the selected device; the default-options one is cached (one big model at a time)."""
    if opts:
        return _make(request, size, **opts)
    key = (request.config.getoption("--device"), size)
    if key not in _cache:
        for p in _cache.values():
            p.close()
        _cache.clear()
        gc.collect()
        _cache[key] = _make(request, size)
    return _cache[key]


def _make(request, size, **opts):
    if request.config.getoption("--device") in REMOTE:
        return _Remote(request.getfixturevalue("remote_device"), size, request.config, **opts)
    return _Local(size, **opts)


def _tok(size):
    from lokinfer import _lokinfer as C
    return C.text.Tokenizer.load(str(Path(_folder(size)) / "tokenizer.lktok"))


def _case(size: str, name: str) -> dict:
    g = json.loads((DATA / f"greedy_{size}.json").read_text())
    return next(c for c in g["cases"] if c["case"] == name)


def _o1(request, size: str, name: str, n: int | None = None):
    c = _case(size, name)
    npz = Path(os.path.expanduser(c["npz"]))
    if not npz.exists():
        pytest.skip(f"forward-pass golden {npz} missing (models/llama3/goldens.py {size})")
    ref = np.load(npz)
    gap, f64 = ref["g_true_margin"], ref["g_true_argmax"]
    gold = c["gen_ids"][:n] if n else c["gen_ids"]
    p = _pipe(request, size)
    p.reset()
    deltas = []
    r = p.generate(raw_text=c["rendered"], raw=True, max_output_tokens=len(gold), on_delta=deltas.append)
    assert r["prompt_ids"] == c["prompt_ids"], "the pipeline's tokenizer disagrees with HF on the golden prompt"
    assert "".join(deltas) == r["text"], "streamed deltas must concatenate to the final text"
    out = r["output_ids"]
    if p.cached_ids is not None:
        assert len(p.cached_ids) >= len(c["prompt_ids"]) + len(out) - 1, "every fed token must be recorded"
        assert p.cached_ids == r["prompt_ids"] + out[:len(p.cached_ids) - len(r["prompt_ids"])], "KV id record wrong"
    assert len(out) == len(gold) and r["finish"] == "length"
    first = next((i for i, (a, b) in enumerate(zip(out, gold)) if a != b), None)
    if first is None:
        want = c["gen_text"] if not n else _tok(size).decode(gold, True)
        assert r["text"] == want, "ids match but the text differs: detokenizer bug"
        return
    assert gap[first] < TAU, f"token {first}: {out[first]} vs golden {gold[first]} at f64 gap {gap[first]:.4f} >= {TAU}"
    for k in range(first, len(gold)):  # teacher-force the golden from the first difference
        prompt = c["prompt_ids"] + gold[:k]
        rk = p.generate(prompt_ids=prompt, max_output_tokens=1)
        got = rk["output_ids"][0]
        assert got == f64[k] or gap[k] < TAU, f"teacher-forced position {k}: {got} vs f64 argmax {f64[k]} (gap {gap[k]:.4f})"
        assert rk["stats"]["cached_tokens"] >= len(prompt) - 2, "the teacher-forced steps must reuse the KV prefix"


def test_1b_short_greedy_golden(request):
    _o1(request, "1b", "short", n=32)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["short", "medium", "long", "xlong"])
def test_1b_greedy_golden(request, name):
    _o1(request, "1b", name)


@pytest.mark.slow
@pytest.mark.local_only  # the 8B is the Mac target (the phone holds the 1B)
def test_8b_short_greedy_golden(request):
    _o1(request, "8b", "short")


@pytest.mark.long
@pytest.mark.local_only
@pytest.mark.parametrize("name", ["medium", "long", "xlong"])
def test_8b_greedy_golden(request, name):
    _o1(request, "8b", name)


def test_1b_pipelined_equals_synchronous(request):
    """O2 'bit-exact' class: the pipelined loop (one step in flight) and the synchronous loop produce the same ids."""
    c = _case("1b", "medium")
    p1 = _pipe(request, "1b")
    p1.reset()
    r1 = p1.generate(raw_text=c["rendered"], raw=True, max_output_tokens=48, ignore_eos=True)
    p0 = _pipe(request, "1b", pipeline_depth=0, warmup=False)
    try:
        r0 = p0.generate(raw_text=c["rendered"], raw=True, max_output_tokens=48, ignore_eos=True)
    finally:
        p0.close()
    assert r1["stats"]["pipelined_steps"] > 0 and r0["stats"]["pipelined_steps"] == 0
    assert r1["output_ids"] == r0["output_ids"]


def test_1b_prefix_reuse_equals_cold(request):
    """O2 'near-tie' class, warm vs cold: a request extending the previous one reuses its KV (LCP) and gives the same
    tokens as a cold run of the same prompt."""
    c = _case("1b", "short")
    p = _pipe(request, "1b")
    p.reset()
    a = p.generate(prompt_ids=c["prompt_ids"], max_output_tokens=8)
    ext = c["prompt_ids"] + a["output_ids"]
    warm = p.generate(prompt_ids=ext, max_output_tokens=16)
    assert warm["stats"]["cached_tokens"] >= len(ext) - 2
    p.reset()
    cold = p.generate(prompt_ids=ext, max_output_tokens=16)
    assert cold["stats"]["cached_tokens"] == 0
    assert warm["output_ids"] == cold["output_ids"]


def test_1b_stop_and_context(request):
    """Stop ids end the request (finish eos, no stop-id text); a context that fills gives finish context."""
    p = _pipe(request, "1b")
    p.reset()
    r = p.generate(raw_text=_case("1b", "short")["rendered"], raw=True, max_output_tokens=400)
    assert r["finish"] == "eos" and r["stop_id"] in p.stop_ids and r["output_ids"][-1] == r["stop_id"]
    assert "<|eot_id|>" not in r["text"]
    small = _pipe(request, "1b", ctx_size=64, warmup=False)
    try:
        r = small.generate(raw_text=_case("1b", "short")["rendered"], raw=True, ignore_eos=True)
    finally:
        small.close()
    assert r["finish"] == "context" and r["stats"]["prompt_tokens"] + r["stats"]["output_tokens"] == 64 + 1


@pytest.mark.parametrize("size", ["1b", pytest.param("8b", marks=pytest.mark.slow)])
@pytest.mark.local_only  # the C++ template + tokenizer are the same code on the device: covered by the chat test below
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


def test_1b_chat_mode_generate(request):
    """Messages in, through the C++ template + tokenizer (on the device with --device=iphone): the golden prompt ids
    and the golden greedy tokens; a message quoting control tokens gives HF's sanitized ids."""
    c = _case("1b", "short")
    p = _pipe(request, "1b")
    p.reset()
    r = p.generate(messages=c["messages"], kwargs={"date_string": c["date"]}, max_output_tokens=32)
    assert r["prompt_ids"] == c["prompt_ids"]
    assert r["output_ids"] == c["gen_ids"][:32]
    q = next(x for x in json.loads((DATA / "template_1b.json").read_text())["cases"]
             if x["name"] == "quotes_specials" and x["add_generation_prompt"])
    r = p.generate(messages=q["messages"], kwargs={"date_string": q["date"]}, max_output_tokens=1)
    assert r["prompt_ids"] == q["ids_sanitized"]


def test_1b_sampled_seeded(request):
    """Sampled decoding (temperature 0.7, top-p 0.9, on the logits path): the same seed gives the same tokens (the
    counter RNG is keyed by position and token id), another seed other tokens; every token is a real vocabulary id."""
    c = _case("1b", "short")
    p = _pipe(request, "1b")
    runs = []
    for seed in (7, 7, 8):
        p.reset()
        runs.append(p.generate(prompt_ids=c["prompt_ids"], max_output_tokens=48, ignore_eos=True, temperature=0.7,
                               top_p=0.9, seed=seed))
    assert runs[0]["output_ids"] == runs[1]["output_ids"] and runs[0]["output_ids"] != runs[2]["output_ids"]
    assert runs[0]["stats"]["sampled_steps"] == 47 and all(0 <= t < 128256 for t in runs[0]["output_ids"])


def test_1b_logits_path_greedy_equals_gpu_greedy(request):
    """O2: greedy through the logits path (forced by a no-op logit bias: the prefill graph at T = 1 + CPU argmax) gives
    the GPU certified-argmax decode's tokens (near-tie class: different head kernels; exact here)."""
    c = _case("1b", "short")
    p = _pipe(request, "1b")
    p.reset()
    gpu = p.generate(prompt_ids=c["prompt_ids"], max_output_tokens=32, ignore_eos=True)
    p.reset()
    cpu = p.generate(prompt_ids=c["prompt_ids"], max_output_tokens=32, ignore_eos=True, logit_bias=[(0, 0.0)])
    assert cpu["stats"]["sampled_steps"] == 31 and gpu["stats"]["sampled_steps"] == 0
    assert cpu["output_ids"] == gpu["output_ids"]


def test_1b_stop_string(request):
    """A stop string ends the request (finish stop), the text before it is emitted, the match is not; the streamed
    deltas still concatenate to the final text."""
    c = _case("1b", "short")
    p = _pipe(request, "1b")
    p.reset()
    full = p.generate(prompt_ids=c["prompt_ids"], max_output_tokens=64)["text"]
    word = " stays upright"
    assert word in full
    p.reset()
    deltas = []
    r = p.generate(prompt_ids=c["prompt_ids"], max_output_tokens=64, stop=[word, "never-appears"], on_delta=deltas.append)
    assert r["finish"] == "stop" and r["stop_string"] == 0
    assert r["text"] == full[:full.index(word)] and "".join(deltas) == r["text"]


def _lumped_kl(p_ref: np.ndarray, top_ids, top_lp) -> float:
    """KL(ref || ours) on our top-k support plus one lumped tail bucket (ours: top-k log-probs; ref: a full row)."""
    q = np.exp(np.asarray(top_lp, np.float64))
    ids = np.asarray(top_ids)
    p = p_ref[ids]
    kl = float(np.sum(np.where(p > 0, p * (np.log(np.maximum(p, 1e-300)) - np.log(q)), 0.0)))
    p_rest, q_rest = max(1.0 - p.sum(), 0.0), max(1.0 - q.sum(), 1e-12)
    return kl + (p_rest * (np.log(p_rest) - np.log(q_rest)) if p_rest > 0 else 0.0)


def _softmax64(x):
    x = np.asarray(x, np.float64)
    e = np.exp(x - x.max())
    return e / e.sum()


@pytest.mark.parametrize("size_case", ["1b:short", pytest.param("1b:medium", marks=pytest.mark.slow),
                                       pytest.param("8b:short", marks=[pytest.mark.slow, pytest.mark.local_only])])
def test_teacher_forced_kl_gate(request, size_case):
    """O5: at every decode row of the golden, teacher-force the golden prefix (one-token extensions on the cached KV,
    the real pipeline path) and compare our next-token distribution with the f64 reference (top-64 + a lumped tail).
    Gate: mean KL <= 4 x torch f16's own mean KL vs f64 (+ 1e-5), and top-1 = f64's argmax except at near-ties."""
    size, name = size_case.split(":")
    c = _case(size, name)
    npz = Path(os.path.expanduser(c["npz"]))
    if not npz.exists():
        pytest.skip(f"{npz} missing")
    ref = np.load(npz)
    rows, seq = ref["rows"], list(c["prompt_ids"]) + list(c["gen_ids"])
    dec = np.nonzero(rows >= len(c["prompt_ids"]) - 1)[0][:32]
    p = _pipe(request, size)
    p.reset()
    ours, torch16, flips = [], [], 0
    for i in dec:
        r = int(rows[i])
        out = p.generate(prompt_ids=seq[:r + 1], max_output_tokens=1, top_logprobs=64)
        top = out["top_logprobs"]
        p_ref = _softmax64(ref["g_true_logits"][i])
        ours.append(_lumped_kl(p_ref, [t[0] for t in top], [t[1] for t in top]))
        t16 = np.asarray(ref["torch16_logits"][i], np.float64)
        t16_lp = t16 - (t16.max() + np.log(np.exp(t16 - t16.max()).sum()))
        k = np.argsort(-t16)[:64]
        torch16.append(_lumped_kl(p_ref, k, t16_lp[k]))
        j = r - (len(c["prompt_ids"]) - 1)
        if top[0][0] != int(ref["g_true_argmax"][j]) and ref["g_true_margin"][j] >= TAU:
            flips += 1
    m_ours, m_t16 = float(np.mean(ours)), float(np.mean(torch16))
    print(f"\n{size_case}: mean KL ours {m_ours:.3e}, torch f16 {m_t16:.3e}, max ours {max(ours):.3e}, flips {flips}")
    assert flips == 0, "top-1 differs from the f64 argmax outside a near-tie"
    assert m_ours <= 4 * m_t16 + 1e-5, (m_ours, m_t16)


@pytest.mark.slow
@pytest.mark.local_only
def test_gates_fail_on_injected_fault(monkeypatch):
    """Break it on purpose (details doc "Break it on purpose"): with the prefill's RoPE positions shifted by one
    (LOKINFER_TEXT_FAULT=pos+1) the O1 greedy check and the O5 KL gate must both fail; a gate never shown to fail
    proves nothing."""
    from lokinfer import _lokinfer as C
    monkeypatch.setenv("LOKINFER_TEXT_FAULT", "pos+1")
    m = C.text.TextModel.load(_folder("1b"), warmup=False)
    s = C.text.Session(m)
    c = _case("1b", "short")
    ref = np.load(Path(os.path.expanduser(c["npz"])))
    r = s.generate(prompt_ids=c["prompt_ids"], max_output_tokens=16)
    first = next((i for i, (a, b) in enumerate(zip(r["output_ids"], c["gen_ids"])) if a != b), None)
    o1_fails = first is not None and ref["g_true_margin"][first] >= TAU
    rows, seq = ref["rows"], list(c["prompt_ids"]) + list(c["gen_ids"])
    dec = np.nonzero(rows >= len(c["prompt_ids"]) - 1)[0][:8]
    kls = []
    for i in dec:
        s.reset()
        out = s.generate(prompt_ids=seq[:int(rows[i]) + 1], max_output_tokens=1, top_logprobs=64)
        kls.append(_lumped_kl(_softmax64(ref["g_true_logits"][i]), [t[0] for t in out["top_logprobs"]],
                              [t[1] for t in out["top_logprobs"]]))
    print(f"\ninjected fault: O1 first divergence {first}, mean KL {np.mean(kls):.3e}")
    assert o1_fails, "O1 did not catch the position fault"
    assert np.mean(kls) > 1e-3, "the KL gate did not catch the position fault"


def test_1b_cancel(request):
    """Cancellation stops at a token boundary (finish interrupt), keeps what was generated, and the session stays usable.
    Locally: the request's cancel flag set from the stream callback; on the device: a CANCEL frame sent from another
    thread while GENERATE runs (LokiHost's watcher)."""
    import threading
    c = _case("1b", "short")
    p = _pipe(request, "1b")
    p.reset()
    if isinstance(p, _Remote):
        if not p.dev.supports("text_pipeline"):
            pytest.skip("device without the pipeline")
        threading.Timer(0.5, p.dev.send_cancel).start()
        r = p.generate(prompt_ids=c["prompt_ids"], max_output_tokens=2000, ignore_eos=True)
    else:
        r = p.generate(prompt_ids=c["prompt_ids"], max_output_tokens=2000, ignore_eos=True, cancel_after_deltas=5)
    assert r["finish"] == "interrupt" and 1 <= len(r["output_ids"]) < 2000
    after = p.generate(prompt_ids=c["prompt_ids"], max_output_tokens=8)
    assert after["finish"] in ("length", "eos") and after["output_ids"] == c["gen_ids"][:len(after["output_ids"])]
