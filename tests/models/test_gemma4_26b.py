"""Gemma 4 26B-A4B QAT Q4_0 GGUF port (docs/impl-notes/gemma4-26b-port-plan.md G26.8): the model through its caller
contract vs the golden data (`python -m models.gemma4moe.goldens`: float64 on the exact dequantized weights = G-true,
torch f16 on the f16-rounded dequant). The rules of tests/models/test_gemma4.py (docs/correctness-testing.md
"Model-level 8-bit rules"): greedy tokens = the reference sequence, or the first difference at a G-true near-tie (top-2
gap < 0.05, or for this MoE model below torch f16's own measured top-2 gap perturbation on the case: router flips
make it 0.31-0.52 here); logits RMS error <= 4x torch f16's per sampled row (+ 2e-4 floor), argmax = G-true's unless a near-tie or
torch f16 takes the same other token. MoE: where G-true's router has a near-tie (gap between the 8th and the 9th router
logit < ROUTER_TIE in some layer: golden g_true_router_gap, at the row or up to ROUTER_REACH positions before it) an
f16 run may select another expert, a discrete jump in that row's logits (torch f16 itself jumps 3-30x at such rows); such a row may exceed the 4x bound up to ROUTER_FLIP_RMS,
for at most ROUTER_FLIP_FRAC of the sampled rows, and the median RMS ratio must stay <= MEDIAN_X (a systematic
error still fails). Mac GPU only (14.6 GB of weights). One weight set alive at a time."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.gemma4moe import model as M  # noqa: E402

pytestmark = [pytest.mark.local_only, pytest.mark.slow]

REF = Path.home() / ".cache" / "lokinfer" / "gemma4moe" / "ref"
NEAR_TIE = 0.05
LOGIT_RMS_X = 4.0
FLOOR = 2e-4
ROUTER_TIE = 2e-3        # router logit units (G-true gaps at the observed f16 flips: 1e-5 - 1.1e-3)
ROUTER_FLIP_RMS = 0.05   # torch f16's own error at its flips reaches 5.0e-2
ROUTER_FLIP_FRAC = 0.10
ROUTER_REACH = 2         # a flip at position p also moves rows p + 1, p + 2 (they attend to p's changed K / V rows):
                         # opt short row 38 (gap 9.7e-3) follows 37 (7e-4), medium 543 (5.2e-3) follows 541 (6.1e-4)
MEDIAN_X = 1.5           # median over the sampled rows of our RMS / torch f16's (basic: short 0.7, medium 0.91)


def _golden(case):
    p = REF / f"q4_0_26b_{case}.npz"
    if not p.exists():
        pytest.skip(f"no golden data {p} (python -m models.gemma4moe.goldens)")
    return dict(np.load(p))


def _f16_gap_noise(g):
    """torch f16's own perturbation of G-true's top-2 gap over the sampled decode rows (max |change|, logit units).
    MoE: router flips move logits ~10x more than a dense model's f16 noise (0.31-0.52 here vs the 0.05 dense rule)."""
    dec = g["rows"] >= len(g["prompt"]) - 1
    ref, t16 = g["g_true_logits"][dec].astype(np.float64), g["torch16_logits"][dec].astype(np.float64)
    ix, top, i2 = np.arange(len(ref)), ref.argmax(1), np.argsort(ref, 1)[:, -2]
    return float(np.abs((t16[ix, top] - t16[ix, i2]) - (ref[ix, top] - ref[ix, i2])).max())


def _check_tokens(toks, g, what):
    gold = g["tokens"].tolist()
    if toks == gold:
        return
    i = next((k for k, (a, b) in enumerate(zip(toks, gold)) if a != b), min(len(toks), len(gold)))
    margin = float(g["g_true_margin"][i]) if i < len(g["g_true_margin"]) else float("inf")
    tie = max(NEAR_TIE, _f16_gap_noise(g))
    assert margin < tie, (f"{what}: first difference at token {i} where the f64 top-2 gap is {margin:.3f} "
                          f"(near-tie bound {tie:.3f} = torch f16's own top-2 gap noise)")


def _errs(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    assert np.isfinite(a).all(), "non-finite values in the lokinfer output"
    d = a - b
    return float(np.sqrt(np.mean(d * d)) / (np.sqrt(np.mean(b * b)) + 1e-30))


def _decode_row_logits(gen, g, variant):
    """lokinfer's logits at the last prompt row and every generated row (teacher-forced on the golden tokens)."""
    ids, seq = g["prompt"], np.concatenate([g["prompt"], g["tokens"]]).astype(np.int64)
    kv = M.kv_cache(len(seq) + 1, variant)
    out = {}
    for s in range(0, len(ids), M.PREFILL_CHUNK):
        lg = M.forward_logits(gen, seq[s:min(len(ids), s + M.PREFILL_CHUNK)], s, kv)
    out[len(ids) - 1] = lg.reshape(-1).copy()
    for p in range(len(ids), len(seq) - 1):
        out[p] = M.forward_logits(gen, seq[p:p + 1], p, kv).reshape(-1).copy()
    return out


@pytest.fixture(scope="module", params=M.VARIANTS)
def gen(request):
    try:
        sd = M.load_weights()
    except Exception as e:
        pytest.skip(f"no Gemma 4 26B GGUF fold: {e}")
    g = M.build_generate(sd, request.param, options=M.runtime_options("mac-gpu") if request.param == "opt" else None)
    yield request.param, g
    del g, sd
    import gc
    gc.collect()


@pytest.mark.own_process
@pytest.mark.parametrize("case", ["short", "medium", "long"])
def test_greedy(gen, case):
    variant, gen_ = gen
    g = _golden(case)
    ids = g["prompt"]
    toks = M.greedy(gen_, ids, len(g["tokens"]), kv=M.kv_cache(len(ids) + len(g["tokens"]), variant))
    _check_tokens(toks, g, f"{variant} {case}")


@pytest.mark.own_process
@pytest.mark.parametrize("case", ["short", "medium", "long"])
def test_logit_bounds(gen, case):
    variant, gen_ = gen
    g = _golden(case)
    ours = _decode_row_logits(gen_, g, variant)
    rows = [int(r) for r in g["rows"]]
    bad, worst, flips, ratios = [], 0.0, [], []
    tie = max(NEAR_TIE, _f16_gap_noise(g))
    gaps = g.get("g_true_router_gap")
    if gaps is None:
        pytest.skip("golden data without g_true_router_gap (python -m models.gemma4moe.goldens --router-gaps)")
    for j, r in enumerate(rows):
        if r not in ours:
            continue
        ref, t16 = g["g_true_logits"][j], g["torch16_logits"][j]
        o, t = _errs(ours[r], ref), _errs(t16, ref)
        worst = max(worst, o / (t + 1e-30))
        ratios.append(o / (t + 1e-30))
        near = min(gaps[k] for k, rk in enumerate(rows) if r - ROUTER_REACH <= rk <= r)
        if o > LOGIT_RMS_X * t + FLOOR and near < ROUTER_TIE and o <= ROUTER_FLIP_RMS:
            flips.append(f"row {r} (rms {o:.1e}, torch {t:.1e}, router gap {near:.1e})")
        elif o > LOGIT_RMS_X * t + FLOOR:
            bad.append(f"row {r}: logits rms {o:.2e} > {LOGIT_RMS_X:g}x torch {t:.2e}")
        top2 = np.sort(ref)[-2:]
        a = int(np.argmax(ours[r]))
        if a != int(np.argmax(ref)) and float(top2[1] - top2[0]) >= tie and a != int(np.argmax(t16)):
            bad.append(f"row {r}: argmax {a} != {int(np.argmax(ref))}")
    print(f"{variant} {case}: worst logits rms / torch f16's = {worst:.2f}; router near-tie rows over 4x: {flips}")
    med = float(np.median(ratios))
    print(f"{variant} {case}: median logits rms / torch f16's = {med:.2f}")
    if med > MEDIAN_X:
        bad.append(f"median logits rms ratio {med:.2f} > {MEDIAN_X}")
    if len(flips) > ROUTER_FLIP_FRAC * len(rows):
        bad.append(f"{len(flips)} router near-tie rows over the 4x bound (> {ROUTER_FLIP_FRAC:.0%} of {len(rows)})")
    assert not bad, "; ".join(bad[:10])
