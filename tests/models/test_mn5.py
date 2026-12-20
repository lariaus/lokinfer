"""Mistral 5 Nano (NemoChonk-Nano-95B-A7B MXFP4 GGUF) port (docs/impl-notes/mn5-port-plan.md MN5.9): the model through
its caller contract (models/mn5/model.py: chunked prefill, then teacher-forced one-token decode steps over the golden
tokens, experts streamed from the SSD) vs the golden data (`python -m models.mn5.goldens`: float64 on the exact
dequantized GGUF weights, run block by block; greedy tokens from llama.cpp on the same file).

Rules (docs/correctness-testing.md "Model-level 8-bit rules", adapted to a 512-expert sigmoid router where nearly every
row has a router near-tie in some layer: the goldens' g_true_router_gap is < 1e-3 at most rows, so router flips are
the normal noise of any f16 run, not an exception):
- argmax at every sampled decode row = the f64 argmax, unless the f64 top-2 gap there is < NEAR_TIE. NEAR_TIE = 0.3:
  llama.cpp (an independent f16 engine on the same file) itself takes another token at a gap of 0.216 (medium, row 29).
- routing: >= ROUTE_AGREE of all expert picks (prompt + decode rows, every MoE block) equal the f64 picks (goldens'
  `routes`). Calibration run (2026-12-20, medium): 98.7 % agree; every flipped pick sits at a near-tie.
- per-row RMS of the logit error: rows whose routes all equal the f64 routes ("clean" rows) <= RMS_CLEAN, every row
  <= RMS_MAX, median over the rows <= MEDIAN_RMS (a systematic error fails). Calibration: the large-RMS rows are exactly
  the rows with flipped picks (medium: RMS 0.45 at 7 flipped picks, clean rows 0.01-0.07; median 0.009 / 0.061 / 0.054
  for short / medium / long, max 0.09 / 0.45 / 0.22). The prompt's flipped picks also move the GDP / DSA states, so
  clean rows of a long context sit above the short case. Recalibrated 2026-12-20 (grouped prefill experts): the grouped
  and the decode expert kernels agree to 3e-5 relative per row on real weights at T = 1024 (kernel test
  test_moe_experts_grouped_matches_decode), yet the clean-row max moves 0.095 / 0.068 -> 0.121 / 0.186 (medium / long)
  with the medians unchanged (0.065 / 0.055): any 1e-6 change re-rolls which prompt picks flip and the flips reach the
  later "clean" rows through the states, so RMS_CLEAN = 0.25 bounds that noise and the median gate catches drift.
Mac GPU only; the expert file + the default slot pool (models/mn5/model.py GPU_BUDGET_GB). Slow (minutes): one Mn5 instance for every case."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

pytestmark = [pytest.mark.local_only, pytest.mark.slow]

REF = Path.home() / ".cache" / "lokinfer" / "mn5" / "ref"
NEAR_TIE = 0.3
RMS_MAX = 0.6
RMS_CLEAN = 0.25
MEDIAN_RMS = 0.08
ROUTE_AGREE = 0.97
CHUNK = 1024


@pytest.fixture(scope="module")
def model():
    from models.mn5 import fold
    if not (fold.ROOT / "DONE").exists():
        pytest.skip("no MN5 fold (python -m models.mn5.fold)")
    from models.mn5 import model as M
    return M.Mn5(capacity=4096)


def _golden(case):
    p = REF / f"{case}.npz"
    if not p.exists():
        pytest.skip(f"no golden data {p} (python -m models.mn5.goldens)")
    return dict(np.load(p))


@pytest.mark.parametrize("case", ["short", "medium", "long"])
def test_mn5_teacher_forced(model, case):
    g = _golden(case)
    model.reset()
    ids, toks, rows = g["prompt"], g["tokens"], g["rows"]
    n = len(ids)
    ref = g["g_true_logits"].astype(np.float64)
    got = {}
    picks = {}  # first row of the forward call -> {MoE block: expert ids i32[T, 10]}
    begin, cur = model.cache.begin, [0]

    def record(mi, e):
        picks.setdefault(cur[0], {})[mi] = e.copy()
        return begin(mi, e)

    model.cache.begin = record
    try:
        lg = None
        for s in range(0, n, CHUNK):
            cur[0] = s
            lg = model.forward(ids[s:s + CHUNK], s)
        got[n - 1] = lg[0]
        for i, t in enumerate(toks[:-1]):
            cur[0] = n + i
            got[n + i] = model.forward(np.array([t]), n + i)[0]
    finally:
        model.cache.begin = begin
    R = g["routes"]
    flips = np.zeros(R.shape[1], np.int64)  # flipped picks per row
    for a, d in picks.items():
        for mi, e in d.items():
            for k in range(len(e)):
                flips[a + k] += len(set(e[k].tolist()) - set(R[mi, a + k].tolist()))
    agree = 1 - flips.sum() / (R.shape[0] * (n + len(toks) - 1) * R.shape[2])  # last token never fed
    sel = [j for j, r in enumerate(rows) if r in got]
    err = np.stack([got[rows[j]] - ref[j] for j in sel])
    rms = np.sqrt((err ** 2).mean(1))
    am = np.array([int(got[rows[j]].argmax()) for j in sel])
    ram = ref[sel].argmax(1)
    margin = g["g_true_margin"][:len(sel)]
    bad = [(int(rows[sel[k]]), int(am[k]), int(ram[k]), float(margin[k])) for k in range(len(sel))
           if am[k] != ram[k] and margin[k] >= NEAR_TIE]
    clean = np.array([flips[rows[j]] == 0 for j in sel])
    print(f"\n{case}: route agreement {agree:.4f}, clean rows {int(clean.sum())} RMS max "
          f"{rms[clean].max() if clean.any() else 0:.4f}")
    print(f"{case}: {len(sel)} rows, RMS median {np.median(rms):.4f} max {rms.max():.4f}, max |d| "
          f"{np.abs(err).max():.3f}, argmax differs at {int((am != ram).sum())} (margins "
          f"{margin[am != ram].round(3).tolist()}); expert cache hits {model.cache.hits} misses {model.cache.misses}")
    assert not bad, f"{case}: argmax differs beyond the near-tie bound: {bad}"
    assert agree >= ROUTE_AGREE, f"{case}: route agreement {agree:.4f} < {ROUTE_AGREE}"
    assert not clean.any() or rms[clean].max() <= RMS_CLEAN, f"{case}: clean-row RMS {rms[clean].max():.4f}"
    assert rms.max() <= RMS_MAX, f"{case}: row RMS {rms.max():.4f} > {RMS_MAX}"
    assert np.median(rms) <= MEDIAN_RMS, f"{case}: median RMS {np.median(rms):.4f} > {MEDIAN_RMS}"
