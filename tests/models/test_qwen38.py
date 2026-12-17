"""Qwen3.8 27B UD-Q5_K_M GGUF port (docs/impl-notes/qwen38-27b-port-plan.md): the model through its caller contract vs
the golden data (`python -m models.qwen38.goldens`: float64 on the exact dequantized weights = G-true, torch f16 on the
f16-rounded dequant). The rules of docs/correctness-testing.md "Model-level 8-bit rules" (a pre-quantized checkpoint is
its exactly dequantized weights): greedy tokens = the reference sequence, or the first difference at a G-true near-tie
(top-2 gap < 0.05); logits RMS error <= 4x torch f16's per sampled row (+ 2e-4 floor), argmax = G-true's unless a
near-tie or torch f16 takes the same other token. Mac GPU only (~19.6 GB of weights). One weight set alive at a time.
The state (attention KV + GDN conv / recurrent state) is sequential: every forward advances it, so each check builds
its own state."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.qwen38 import model as M  # noqa: E402

pytestmark = [pytest.mark.local_only, pytest.mark.slow]

REF = Path.home() / ".cache" / "lokinfer" / "qwen38" / "ref"
NEAR_TIE = 0.05
LOGIT_RMS_X = 4.0
FLOOR = 2e-4


def _golden(case):
    p = REF / f"q5km_27b_{case}.npz"
    if not p.exists():
        pytest.skip(f"no golden data {p} (python -m models.qwen38.goldens)")
    return dict(np.load(p))


def _check_tokens(toks, g, what):
    gold = g["tokens"].tolist()
    if toks == gold:
        return
    i = next((k for k, (a, b) in enumerate(zip(toks, gold)) if a != b), min(len(toks), len(gold)))
    margin = float(g["g_true_margin"][i]) if i < len(g["g_true_margin"]) else float("inf")
    assert margin < NEAR_TIE, f"{what}: first difference at token {i} where the f64 top-2 gap is {margin:.3f}"


def _errs(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    assert np.isfinite(a).all(), "non-finite values in the lokinfer output"
    d = a - b
    return float(np.sqrt(np.mean(d * d)) / (np.sqrt(np.mean(b * b)) + 1e-30))


def _decode_row_logits(gen, g):
    """lokinfer's logits at the last prompt row and every generated row (teacher-forced on the golden tokens)."""
    ids, seq = g["prompt"], np.concatenate([g["prompt"], g["tokens"]]).astype(np.int64)
    st = M.state(len(seq) + 1)
    out = {}
    for s in range(0, len(ids), M.PREFILL_CHUNK):
        lg = M.forward_logits(gen, seq[s:min(len(ids), s + M.PREFILL_CHUNK)], s, st)
    out[len(ids) - 1] = lg.reshape(-1).copy()
    for p in range(len(ids), len(seq) - 1):
        out[p] = M.forward_logits(gen, seq[p:p + 1], p, st).reshape(-1).copy()
    return out


@pytest.fixture(scope="module", params=M.VARIANTS)
def gen(request):
    try:
        sd = M.load_weights()
    except Exception as e:
        pytest.skip(f"no Qwen3.8 GGUF fold: {e}")
    opts = M.runtime_options("mac-gpu") if request.param == "opt" and hasattr(M, "runtime_options") else None
    g = M.build_generate(sd, request.param, options=opts)
    yield request.param, g
    del g, sd
    import gc
    gc.collect()


def _skip_basic(variant, case):
    # the basic graph dequantizes all 19.6 GB of weights per forward (~seconds per token): short case only
    if variant == "basic" and case != "short":
        pytest.skip("basic variant: short case only")


@pytest.mark.own_process
@pytest.mark.parametrize("case", ["short", "medium", "long"])
def test_greedy(gen, case):
    variant, gen_ = gen
    _skip_basic(variant, case)
    g = _golden(case)
    ids = g["prompt"]
    toks = M.greedy(gen_, ids, len(g["tokens"]), M.state(len(ids) + len(g["tokens"]) + 1))
    _check_tokens(toks, g, f"{variant} {case}")


@pytest.mark.own_process
@pytest.mark.parametrize("case", ["short", "long"])
def test_logit_bounds(gen, case):
    variant, gen_ = gen
    _skip_basic(variant, case)
    g = _golden(case)
    ours = _decode_row_logits(gen_, g)
    rows = [int(r) for r in g["rows"]]
    bad, worst = [], 0.0
    for j, r in enumerate(rows):
        if r not in ours:
            continue
        ref, t16 = g["g_true_logits"][j], g["torch16_logits"][j]
        o, t = _errs(ours[r], ref), _errs(t16, ref)
        worst = max(worst, o / (t + 1e-30))
        if o > LOGIT_RMS_X * t + FLOOR:
            bad.append(f"row {r}: logits rms {o:.2e} > {LOGIT_RMS_X:g}x torch {t:.2e}")
        top2 = np.sort(ref)[-2:]
        a = int(np.argmax(ours[r]))
        if a != int(np.argmax(ref)) and float(top2[1] - top2[0]) >= NEAR_TIE and a != int(np.argmax(t16)):
            bad.append(f"row {r}: argmax {a} != {int(np.argmax(ref))}")
    print(f"{variant} {case}: worst logits rms / torch f16's = {worst:.2f}")
    assert not bad, "; ".join(bad[:10])
