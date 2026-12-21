"""MN5 Level 1 status: every cell (kernel x shape of the current model graph) against its FASTEST available reference.

    .venv/bin/python bench/models/mn5_l1_summary.py

The one L1 number: per cell, ratio = our time / the fastest reference's time (the larger of our / llama.cpp and
our / MLX where both exist); prints faster N / total, <= 0.90 N / total and every cell above 0.90. Reads the latest
non-excluded row per (cell, T) of perf/l1/mn5-mac-l1.jsonl (llama.cpp) and perf/l1/mn5-mac-l1-mlx.jsonl (MLX); the
record files also keep retired cells (kernels the graph no longer runs, e.g. before the packed projections), so the
cell set is CURRENT below, kept in step with bench/models/mn5_l1.py cells().
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CURRENT = ["gdp_qkv|ba|gate", "gdp_out", "dsa_q|k|v|idx_k", "dsa_o|shexp_down", "shexp_up+relu2c", "latent_down",
           "latent_up", "idx_qb", "dense_up+relu2c", "dense_down", "lm_head", "emb", "router", "experts", "gdp_conv",
           "gdp_rec", "gated_norm", "hc_read", "hc_write", "dsa_attn", "indexer", "kv_write"]
SHAPES = {"lm_head": (1,)}  # the rest: T 1 / 512 / 1024
GATE = 0.90


def latest(path: Path) -> dict:
    d = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if not r.get("excluded"):
                d[(r["cell"], r["t"])] = r["ratio"]
    return d


def summary() -> tuple[list, dict]:
    lc, mx = latest(ROOT / "perf/l1/mn5-mac-l1.jsonl"), latest(ROOT / "perf/l1/mn5-mac-l1-mlx.jsonl")
    rows = []
    for c in CURRENT:
        for t in SHAPES.get(c, (1, 512, 1024)):
            refs = {"llama.cpp": lc.get((c, t)), "MLX": mx.get((c, t))}
            refs = {k: v for k, v in refs.items() if v is not None}
            if not refs:
                rows.append((c, t, None, "unmeasured"))
                continue
            ref = max(refs, key=refs.get)  # the fastest reference = the largest ratio
            rows.append((c, t, refs[ref], ref))
    n = len(rows)
    meas = [r for r in rows if r[2] is not None]
    return rows, {"cells": n, "measured": len(meas), "faster": sum(r[2] < 1 for r in meas),
                  "tie": sum(r[2] == 1 for r in meas), "slower": sum(r[2] > 1 for r in meas),
                  "gate": sum(r[2] <= GATE for r in meas)}


def main() -> int:
    rows, s = summary()
    print(f"MN5 L1: {len(CURRENT)} kernels, {s['cells']} cells, each vs its fastest reference: faster {s['faster']} / "
          f"{s['cells']}, <= {GATE:.2f} {s['gate']} / {s['cells']} (tie {s['tie']}, slower {s['slower']}, unmeasured "
          f"{s['cells'] - s['measured']})")
    for c, t, b, ref in sorted((r for r in rows if r[2] is None or r[2] > GATE), key=lambda r: -(r[2] or 9)):
        print(f"  {c} T{t}: " + ("unmeasured" if b is None else f"{b:.3f} (fastest ref {ref})"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
