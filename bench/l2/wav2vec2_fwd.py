"""wav2vec2-base-960h Level 2: forward passes, lokinfer vs the two fastest references, balanced rounds.

The fastest reference differs per case (MLX fp16-compiled at 1 / 30 s, torch MPS sdpa-fp16 at 5-20 s on the first
record), so both run. One round = one process per engine, in the order ours, MLX, torch, torch, MLX, ours (a drift in
the machine state hits every engine equally); each process loads the model once and times every case with the shared
protocol (wav2vec2_common.bench). A case's ratio = median over runs of ours / the faster reference's median.

    scripts/lk-lock /tmp/lokinfer-macbench.lock .venv/bin/python bench/l2/wav2vec2_fwd.py [--rounds 1] [--record]
        [--case 1 30] [--opts '{"key": "value"}']

One round takes ~3 min (6 processes, ~25 s each).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
MLX_PY = os.environ.get("LOKINFER_MLX_PYTHON", str(Path.home() / "i/lokinfer-baselines/.venv-mlx/bin/python"))
ENGINES = {
    "lokinfer": lambda cases, opts: [PY, "-u", "bench/models/bench_wav2vec2.py", "--case", *cases]
    + (["--opts", opts] if opts else []),
    "MLX": lambda cases, opts: [MLX_PY, "-u", "bench/models/wav2vec2_mlx.py", "--variant", "fp16-compiled",
                                *sum((["--case", c] for c in cases), [])],
    "torch MPS": lambda cases, opts: [PY, "-u", "bench/models/wav2vec2_torch_mps.py", "--variant", "sdpa-fp16",
                                      *sum((["--case", c] for c in cases), [])],
}
ORDER = ("lokinfer", "MLX", "torch MPS", "torch MPS", "MLX", "lokinfer")


def run(engine, cases, opts):
    p = subprocess.run(ENGINES[engine](cases, opts), cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit(f"{engine} failed (exit {p.returncode}):\n{p.stderr[-3000:]}")
    res = {}
    for line in p.stdout.splitlines():
        if line.startswith("{"):
            r = json.loads(line)
            if r.get("kind") == "time":
                res[r["case"]] = r["median_ms"]
    if not res:
        sys.exit(f"{engine}: no timing in its output:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", nargs="+", default=["1", "5", "10", "20", "30"])
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--opts", default="")
    ap.add_argument("--record", action="store_true", help="record every engine's median (perf/results.json)")
    a = ap.parse_args()
    cases = [f"{c}s" for c in a.case]
    t = {e: {c: [] for c in cases} for e in ENGINES}
    sys.path.insert(0, str(ROOT))
    from bench.e2e.run import pause_daemons
    paused = pause_daemons()
    try:
        for r in range(a.rounds):
            for e in ORDER:
                res = run(e, a.case, a.opts)
                for c, v in res.items():
                    t[e][c].append(v)
                print(f"round {r} {e}: " + ", ".join(f"{c} {v:.2f}" for c, v in res.items()), flush=True)
    finally:
        for pid in paused:
            subprocess.run(["kill", "-CONT", str(pid)])
    med = {e: {c: statistics.median(v) for c, v in t[e].items() if v} for e in ENGINES}
    print("\ncase   lokinfer ms   MLX ms   torch MPS ms   ours / fastest ref")
    for c in cases:
        ref = min(("MLX", "torch MPS"), key=lambda e: med[e][c])
        print(f"{c:5s} {med['lokinfer'][c]:10.2f} {med['MLX'][c]:9.2f} {med['torch MPS'][c]:12.2f}   "
              f"{med['lokinfer'][c] / med[ref][c]:.3f} ({ref})", flush=True)
    print(json.dumps({"runs": t, "opts": a.opts}))
    if a.record:
        sys.path.insert(0, str(ROOT / "bench"))
        import perfdb
        state = perfdb.machine_state()
        note = (f"bench/l2/wav2vec2_fwd.py: median of {a.rounds} balanced round(s) (lokinfer / MLX / torch MPS / "
                f"torch MPS / MLX / lokinfer, one process each); MLX fp16-compiled, torch MPS sdpa-fp16")
        for e in ENGINES:
            for c in cases:
                perfdb.record("wav2vec2-base-960h", "Mac GPU", c, e, med[e][c], state=state, notes=note)
        print("recorded", flush=True)


if __name__ == "__main__":
    main()
