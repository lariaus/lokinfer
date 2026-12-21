"""MN5 Level 1, the MLX reference (2026-12-21): every Q8_0 projection cell of bench/models/mn5_l1.py against MLX's
quantized_matmul (8-bit, group 32) over the same shapes, through the Level 1 tool bench/external/ab_gpu_time.py
(MODEL=mn5: our arm compiled with the model's MN5_OPTIONS; CHAIN dependent links, MLX in its own interleaved
process arm; GPU time per call). The packed cells (gdp_qkv|ba|gate, dsa_q|k|v|idx_k) run MLX on the same packed matrix
(the strongest MLX form: one matmul); +relu2c cells add the activation through mx.compile.

usage: .venv/bin/python bench/models/mn5_l1_mlx.py [--cells a,b] [--t 1,512,1024] [--out perf/l1/mn5-mac-l1-mlx.jsonl]
Run under scripts/lk-lock /tmp/lokinfer-macbench.lock (each cell is one ab_gpu_time process, ~30 s)."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# cell -> ab_gpu_time CASE (MODEL=mn5)
CASES = {
    "gdp_qkv|ba|gate": "q80:nk18560_3072",
    "gdp_out": "q80:nk3072_1536", "dsa_q|k|v|idx_k": "q80:nk4736_3072", "shexp_up+relu2c": "q80:nk4096_3072r2",
    "dsa_o|shexp_down": "q80:nk3072_4096", "latent_down": "q80:nk768_3072", "latent_up": "q80:nk3072_768",
    "idx_qb": "q80:nk512_3072", "dense_up+relu2c": "q80:nk12288_3072r2", "dense_down": "q80:nk3072_12288",
}


def run(case: str, ts: str) -> dict:
    # decode rows (T 1) chain 48 links (12-21 07:25: at CHAIN 16 a ~0.45 ms evaluation left the GPU at low clocks and
    # MLX's gdp_out T 1 read 26-43 us between blocks, ci95 > 10 %; at 48: 23-26 us, as the Qwen3.8 decode records)
    env = dict(os.environ, MODEL="mn5", CHAIN=os.environ.get("CHAIN", "48" if ts == "1" else "16"))
    out = subprocess.run([sys.executable, "-u", str(ROOT / "bench/external/ab_gpu_time.py"), case, ts], env=env,
                         capture_output=True, text=True, cwd=ROOT).stdout
    rows = {}
    for line in out.splitlines():
        f = line.split()
        if len(f) >= 5 and f[0] == case:  # CASE T ours_us mlx_us ratio ...
            rows[int(f[1])] = (float(f[2]), float(f[3]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="")
    ap.add_argument("--t", default="1,512,1024")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    cells = [c for c in a.cells.split(",") if c] or list(CASES)
    print(f"{'cell':20} {'T':>5} {'ours us':>10} {'MLX us':>10} {'ratio':>7}", flush=True)
    for c in cells:
        rows = run(CASES[c], a.t)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        for t, (ours, mlx) in sorted(rows.items()):
            print(f"{c:20} {t:>5} {ours:>10.1f} {mlx:>10.1f} {ours / mlx:>7.3f}", flush=True)
            if a.out:
                with open(a.out, "a") as f:
                    f.write(json.dumps({"cell": c, "t": t, "ours_us": ours, "mlx_us": mlx, "ratio": ours / mlx,
                                        "time": stamp}) + "\n")
        if not rows:
            print(f"{c:20} (no rows: ab_gpu_time {CASES[c]} failed)", flush=True)


if __name__ == "__main__":
    main()
