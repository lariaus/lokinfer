"""Race option arms over several rounds with the arm order rotated (2026-12-21).

One ab_gpu_time.py recording runs its arms row-major in a fixed order; after hours of GPU load the clock drifts down
inside a recording and the first arm reads fastest whatever it is (MN5 K-slice sweep: 1680 us first vs 1819-1865 us
later). This driver runs the same CASE / ROWS once per round, rotating the arm list by one each round, and prints per
arm the median ours / MLX ratio over the rounds (the paired ratio cancels most of the drift; the rotation cancels
the position bias), the spread and the median of ours alone.

usage: MODEL=mn5 ARMS='[{}, {...}]' python bench/external/ab_arms_rounds.py CASE ROWS [ROUNDS]
Run under scripts/lk-lock /tmp/lokinfer-macbench.lock; every other ab_gpu_time variable (CHAIN, ...) passes through."""
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LINE = re.compile(r"^(\S+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)")


def main():
    case, rows = sys.argv[1], sys.argv[2]
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    arms = json.loads(os.environ["ARMS"])
    res = {(i, r): [] for i in range(len(arms)) for r in rows.split(",")}  # (arm, row) -> [(ours, ratio)]
    for k in range(rounds):
        order = list(range(len(arms)))
        order = order[k % len(arms):] + order[:k % len(arms)]
        env = dict(os.environ, ARMS=json.dumps([arms[i] for i in order]))
        out = subprocess.run([sys.executable, "-u", str(ROOT / "bench/external/ab_gpu_time.py"), case, rows], env=env,
                             capture_output=True, text=True, cwd=ROOT).stdout
        pos = {}  # row -> next arm position in this round (arms are adjacent per row)
        for line in out.splitlines():
            m = LINE.match(line)
            if not m or m.group(1) != case:
                continue
            row = m.group(2)
            p = pos.get(row, 0)
            pos[row] = p + 1
            if p < len(order):
                res[(order[p], row)].append((float(m.group(3)), float(m.group(5))))
        print(f"round {k + 1}/{rounds} done (order {order})", file=sys.stderr, flush=True)
    for r in rows.split(","):
        for i, a in enumerate(arms):
            v = res[(i, r)]
            if not v:
                print(f"{case} {r} arm {i}: no rows {json.dumps(a)}")
                continue
            rat = [x for _, x in v]
            print(f"{case} {r} arm {i}: ratio med {statistics.median(rat):.3f} (min {min(rat):.3f} max {max(rat):.3f}, "
                  f"n {len(v)}) ours med {statistics.median(o for o, _ in v):.1f} us  {json.dumps(a)}", flush=True)


if __name__ == "__main__":
    main()
