"""Shared helpers of the wav2vec2-base-960h reference-framework baselines (bench/models/wav2vec2_*.py).

numpy only, so every baseline's own interpreter can import it (lokinfer .venv for torch, the baselines' .venv-mlx
for MLX, ...). It provides:
  - the clips: verification clips s10 / s30 and the 5 timing cases (first 1 / 5 / 10 / 20 / 30 s of s60), all
    normalized exactly like Wav2Vec2Processor (zero mean, unit variance, eps 1e-7, f32): every baseline takes the
    processor's input_values (normalization is not timed, for every baseline alike);
  - the float64 truth logits of s10 / s30 (models/wav2vec2/reference.py forward(x, "float64")), computed once with the
    lokinfer .venv in a subprocess and cached in WORK/ref/;
  - verify(): logits max abs diff, rel L2 and frame-argmax agreement vs the truth;
  - bench(): time-based warm-up (>= 2 s), then >= 30 runs and >= 2 s of runs -> median / p95 ms.
Timing runs go under the Mac bench lock: scripts/lk-lock /tmp/lokinfer-macbench.lock <command>.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

LOKINFER = Path(__file__).resolve().parents[2]
WORK = Path.home() / "i" / "lokinfer-baselines" / "wav2vec2"  # exported models, harness, cached truth
SNAPSHOT = (Path.home() / ".cache/huggingface/hub/models--facebook--wav2vec2-base-960h/snapshots"
            / "22aad52d435eb6dbaf354bdad9b0da84ce7d6156")
SR = 16000
CASES = (1, 5, 10, 20, 30)  # seconds: the first SR * s samples of clips.load("s60") (exactly s seconds)
VERIFY = ("s10", "s30")
VOCAB = ["<pad>", "<s>", "</s>", "<unk>", "|", "E", "T", "A", "O", "N", "I", "H", "S", "R", "D", "L", "U", "M", "W",
         "C", "F", "G", "Y", "P", "B", "V", "K", "'", "X", "J", "Q", "Z"]


def frames(n: int) -> int:
    return 1 + (n - 400) // 320


def normalize(x: np.ndarray) -> np.ndarray:
    """Wav2Vec2FeatureExtractor.zero_mean_unit_var_norm for one unpadded waveform (f32 out)."""
    x = np.asarray(x, np.float32)
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float32)


def raw_clip(name: str) -> np.ndarray:
    if str(LOKINFER) not in sys.path:
        sys.path.insert(0, str(LOKINFER))
    from models.qwen3_asr import clips
    return np.asarray(clips.load(name), np.float32)


def case_input(seconds: int) -> np.ndarray:
    x = raw_clip("s60")[: SR * seconds]  # s30 is 29.5 s: the 30 s case must be the full 30 s (1499 frames)
    assert x.size == SR * seconds
    return normalize(x)


def _ref_path(clip: str) -> Path:
    return WORK / "ref" / f"ref_{clip}.npz"


def truth(clip: str) -> tuple[np.ndarray, np.ndarray]:
    """(input_values f32[N], float64-model logits f32[T, 32]) of a verification clip (cached)."""
    p = _ref_path(clip)
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(LOKINFER / ".venv/bin/python"), __file__, "--make-ref", clip], check=True, cwd=LOKINFER)
    z = np.load(p)
    return z["x"], z["logits"]


def _make_ref(clip: str) -> None:
    sys.path.insert(0, str(LOKINFER))
    from models.wav2vec2 import reference as R
    raw = raw_clip(clip)
    x = R.normalize(raw)
    mine = normalize(raw)
    assert np.abs(x - mine).max() < 1e-5, "numpy normalize differs from the processor"
    logits = R.forward(raw, "float64")
    _ref_path(clip).parent.mkdir(parents=True, exist_ok=True)
    np.savez(_ref_path(clip), x=x.astype(np.float32), logits=logits.astype(np.float32))
    print(f"truth {clip}: N={raw.size} T={logits.shape[0]} -> {_ref_path(clip)}")


def verify(logits: np.ndarray, ref: np.ndarray, columns: list[int] | None = None) -> dict:
    """Metrics of `logits` vs the truth. `columns`: ref column of each logits column (a different head layout);
    then only argmax agreement over the shared tokens is meaningful (diffs are over the mapped columns)."""
    a = np.asarray(logits, np.float64)
    r = np.asarray(ref, np.float64)
    if a.shape[0] != r.shape[0]:
        return {"ok": False, "error": f"frames {a.shape[0]} != {r.shape[0]}"}
    if columns is not None:
        r = r[:, columns]
    d = a - r
    out = {"T": int(a.shape[0]), "max_abs": float(np.abs(d).max()),
           "rel_l2": float(np.linalg.norm(d) / np.linalg.norm(r)),
           "argmax_agree": float((a.argmax(-1) == r.argmax(-1)).mean())}
    out["ok"] = bool(np.isfinite(a).all() and out["argmax_agree"] >= 0.99 and out["rel_l2"] < 5e-2)
    return out


def ctc_text(logits: np.ndarray, vocab: list[str] = VOCAB, blank: int = 0) -> str:
    ids = np.asarray(logits).argmax(-1)
    out, prev = [], -1
    for i in ids:
        if i != prev and i != blank:
            out.append(vocab[i])
        prev = i
    return "".join(t for t in out if not t.startswith("<")).replace("|", " ").strip()


def bench(fn, warmup_s: float = 2.0, min_runs: int = 30, min_s: float = 2.0, max_runs: int = 2000) -> dict:
    """fn() must run one forward AND wait for the GPU / materialize the output. Returns median / p95 / runs (ms)."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < warmup_s:
        fn()
    ts = []
    t0 = time.perf_counter()
    while len(ts) < max_runs and (len(ts) < min_runs or time.perf_counter() - t0 < min_s):
        a = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - a) * 1e3)
    ts = np.asarray(ts)
    return {"median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)), "runs": int(ts.size)}


def report(impl: str, kind: str, **kw) -> None:
    print(json.dumps({"impl": impl, "kind": kind, **kw}), flush=True)


MODEL = "wav2vec2-base-960h"


def record_best(impl: str, timed: list[tuple[str, int, dict]], script: str) -> None:
    """Records, per case, the fastest timed variant's median on the results page (perf/results.json, Mac GPU)."""
    sys.path.insert(0, str(LOKINFER / "bench"))
    import perfdb
    state = perfdb.machine_state()
    for s in sorted({c for _, c, _ in timed}):
        v, _, r = min((t for t in timed if t[1] == s), key=lambda t: t[2]["median_ms"])
        perfdb.record(MODEL, "Mac GPU", f"{s}s", impl, r["median_ms"], state=state,
                      notes=f"{script} --variant {v} (best of the timed variants); p95 {r['p95_ms']:.1f} ms")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--make-ref":
        _make_ref(sys.argv[2])
    else:
        sys.exit("usage: wav2vec2_common.py --make-ref s10|s30   (lokinfer .venv; normally called by truth())")
