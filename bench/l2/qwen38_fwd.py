"""Qwen3.8 27B (and --model gemma4moe) Level 2 (2026-12-18): forward passes, lokinfer vs a reference engine, balanced rounds.

Why: one engine's wall time drifts by tens of percent within minutes on the M2 Max (decode C=1024: 56 ms for 60 calls
in a row, then a phase of ~80 ms calls with the GPU busy time itself higher, no thermal pressure), so a single
measurement per engine, minutes apart, does not compare them. Both 20 GB models cannot share this 32 GB machine, so
each round is one process per engine (weights loaded once, every case in turn), in the order ours, REF, REF, ours
(ABBA: a drift hits both equally). A case's ratio = median over rounds of ours / median over rounds of REF.

  ours = bench/models/bench_qwen38.py --drop-host (each case: its timeit protocol, >= 1 s warm-up, >= 30 runs / 2 s)
  REF  = bench/models/bench_qwen38_baselines.py --impl MLX | llama.cpp (the same cases and protocol)

    scripts/lk-lock /tmp/lokinfer-bigmodel.lock .venv/bin/python bench/l2/qwen38_fwd.py \\
        [--case "decode C=128" "decode C=16384"] [--ref MLX] [--rounds 1] [--opts '{"key": "value"}']

One round (4 processes) of two decode cases takes ~12 min (each process loads 20 GB).

LOKINFER_BENCH_WARM_S=6 (2026-12-18; both engines' timeit): 6 s of back-to-back calls before timing. The GPU clock drops
~1 s into sustained work, so the default 1 s warm-up + 2 s window timed the transition (decode C=16384 +-10 % between
runs of one engine: ours / MLX 1.015 one round, 0.80 in the sustained state with +-2 %).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
MODEL = "Qwen3.8-27B-UD-Q5_K_M"
# --model (2026-12-19, G26X.6): the same balanced rounds for Gemma 4 26B-A4B (bench_gemma4*.py --model gemma4moe)
MODELS = {"qwen38": ("Qwen3.8-27B-UD-Q5_K_M", ["bench/models/bench_qwen38.py", "--drop-host"],
                     ["bench/models/bench_qwen38_baselines.py"]),
          "gemma4moe": ("Gemma-4-26B-A4B-it-QAT-Q4_0", ["bench/models/bench_gemma4.py", "--model", "gemma4moe"],
                        ["bench/models/bench_gemma4_baselines.py", "--model", "gemma4moe"]),
          # MN5.14 (2026-12-21): the 8-block Mistral 5 Nano file, one script for both engines (bench_mn5.py --impl -> ref)
          "mn5": ("NemoChonk-Nano-95B-A7B-MXFP4 (8 blocks)", ["bench/models/bench_mn5.py"],
                  ["bench/models/bench_mn5.py"])}
OURS, REFS = MODELS["qwen38"][1], MODELS["qwen38"][2]


def _run(cmd):
    """One engine process; a process that prints no result fails loudly (2026-12-18: after a reboot the rebuild hook
    could not find cmake and every process died silently, leaving an empty table)."""
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit(f"{cmd[2]} failed (exit {p.returncode}):\n{p.stderr[-3000:]}")
    return p.stdout


def run_ours(cases, opts):
    cmd = [PY, "-u", str(ROOT / OURS[0]), *OURS[1:], "--case", *cases]
    if opts:
        cmd += ["--opts", opts]
    out = _run(cmd)
    return {m.group(1): float(m.group(2)) for m in re.finditer(r"lokinfer \S+ (.+?): ([0-9.]+) ms", out)}


def run_ref(cases, ref):
    cmd = [PY, "-u", str(ROOT / REFS[0]), *REFS[1:], "--impl", ref, "--case", *cases]
    out = _run(cmd)
    res = {}  # llama.cpp prints one line per ubatch ("case ub 512: x ms"): keep each case's best
    for m in re.finditer(rf"^\s+{re.escape(ref)} (.+?)(?: ub \d+)?: ([0-9.]+) ms", out, re.M):
        res[m.group(1)] = min(res.get(m.group(1), float("inf")), float(m.group(2)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen38", choices=list(MODELS))
    ap.add_argument("--case", nargs="+", default=["decode C=128", "decode C=16384"])
    ap.add_argument("--ref", default="MLX", choices=["MLX", "llama.cpp"])
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--opts", default="")
    ap.add_argument("--record", action="store_true",
                    help="record both engines' medians (perf/results.json): the same session, the same machine state")
    a = ap.parse_args()
    global MODEL, OURS, REFS
    MODEL, OURS, REFS = MODELS[a.model]
    ours, refs = {c: [] for c in a.case}, {c: [] for c in a.case}
    # 2026-12-20: mediaanalysisd at 110 % CPU slowed both engines ~1.3x in a round: pause the user's background ML
    # daemons for the round, as the E2E harness does
    sys.path.insert(0, str(ROOT))
    from bench.e2e.run import pause_daemons
    paused = pause_daemons()
    try:
        _rounds(a, ours, refs)
    finally:
        for pid in paused:
            subprocess.run(["kill", "-CONT", str(pid)])
    _report(a, ours, refs)


def _rounds(a, ours, refs):
    for r in range(a.rounds):
        for who in ("ours", "ref", "ref", "ours"):
            res = run_ours(a.case, a.opts) if who == "ours" else run_ref(a.case, a.ref)
            for c, v in res.items():
                (ours if who == "ours" else refs)[c].append(v)
            print(f"round {r} {who}: " + ", ".join(f"{c} {v:.2f} ms" for c, v in res.items()), flush=True)


def _report(a, ours, refs):
    print(f"\ncase               ours ms    {a.ref} ms   ours / {a.ref}")
    for c in a.case:
        if ours[c] and refs[c]:
            o, f = statistics.median(ours[c]), statistics.median(refs[c])
            print(f"{c:16s} {o:9.2f} {f:10.2f}   {o / f:.3f}   (ours {', '.join(f'{v:.1f}' for v in ours[c])}; "
                  f"ref {', '.join(f'{v:.1f}' for v in refs[c])})", flush=True)
    print(json.dumps({"ours": ours, "ref": refs, "opts": a.opts}))
    if a.record:  # 2026-12-18: references recorded alongside ours (a reference row from another day, another clock
        # state, is not comparable: MLX decode C=1024 67.3 ms recorded vs 87-98 ms in today's sessions)
        sys.path.insert(0, str(ROOT / "bench"))
        import perfdb
        state = perfdb.machine_state()
        note = (f"bench/l2/qwen38_fwd.py: median of {a.rounds} balanced round(s) (ours / {a.ref} / {a.ref} / ours, one "
                f"process each)" + (f"; warm-up {os.environ['LOKINFER_BENCH_WARM_S']} s of back-to-back calls (the sustained "
                f"GPU clock)" if os.environ.get("LOKINFER_BENCH_WARM_S") else ""))
        for c in a.case:
            if ours[c] and refs[c]:
                perfdb.record(MODEL, "Mac GPU", c, "lokinfer", statistics.median(ours[c]), state=state, notes=note)
                perfdb.record(MODEL, "Mac GPU", c, a.ref, statistics.median(refs[c]), state=state, notes=note)
        print("recorded", flush=True)


if __name__ == "__main__":
    main()
