"""Summary of an L1 race record (bench/external/ab_gpu_time.py RESULTS= jsonl): the latest row per (case, row) with
the default options (opts ""), counted as won (ratio < 1) / lost, with the ratio min / geomean / max and the losers.

Usage: python bench/external/l1_summary.py perf/l1/qwen38-mac-l1.jsonl [--all]   (--all: every cell, not just losers)
Ratio = ours / reference GPU time (lower is better)."""
import json
import math
import sys


def main():
    path = sys.argv[1]
    latest = {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("opts", ""):
            continue  # option arms are experiments, not the recorded default
        latest[(r["case"], str(r["row"]))] = r["ratio"]
    ratios = list(latest.values())
    lost = sorted(((k, v) for k, v in latest.items() if v >= 1.0), key=lambda kv: -kv[1])
    print(f"{path}: {len(ratios) - len(lost)} / {len(ratios)} won, {len(lost)} lost; ratio min {min(ratios):.3f} / "
          f"geomean {math.exp(sum(map(math.log, ratios)) / len(ratios)):.3f} / max {max(ratios):.3f} (ours / ref)")
    for (c, row), v in lost:
        print(f"  LOST {c:16s} {row:>8s} {v:.3f}")
    if "--all" in sys.argv:
        for (c, row), v in sorted(latest.items()):
            print(f"  {c:16s} {row:>8s} {v:.3f}")


if __name__ == "__main__":
    main()
