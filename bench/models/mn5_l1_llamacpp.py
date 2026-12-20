"""MN5.6 / MN5.13: llama.cpp per-op L1 reference times at the exact MN5 graph shapes.

1. test-export-graph-ops on the truncated GGUF (bench/models/mn5_truncate_gguf.py) writes every unique op of the
   prefill (ubatch) and decode graphs; 2. test-backend-ops perf -b MTL0 --test-file times each one; 3. this script
   parses the console lines into JSON: [{op, name, params, us}].
Usage: python bench/models/mn5_l1_llamacpp.py --ops ~/.cache/lokinfer/mn5/l1/ops-ub512.txt --out <json>"""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path

BIN = Path(os.environ.get("LOKINFER_MN5_LLAMACPP_BIN",
                          Path.home() / "i" / "lokinfer-baselines" / "llama.cpp-mn5" / "build" / "bin"))
LINE = re.compile(r"^\s+([A-Z_0-9]+)\((.*)\):\s+(\d+) runs -\s+([\d.]+) us/run")


def parse(text: str) -> list[dict]:
    out = []
    for ln in re.sub(r"\x1b\[[0-9;]*m", "", text).splitlines():
        m = LINE.match(ln)
        if m:
            name = re.search(r"name=([^,]+)", m.group(2))
            out.append({"op": m.group(1), "name": name.group(1) if name else "", "params": m.group(2),
                        "runs": int(m.group(3)), "us": float(m.group(4))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = subprocess.run([str(BIN / "test-backend-ops"), "perf", "-b", "MTL0", "--test-file", a.ops],
                       capture_output=True, text=True, check=True)
    rows = parse(r.stdout)
    Path(a.out).write_text(json.dumps(rows, indent=1))
    tot = {}
    for x in rows:
        tot[x["op"]] = tot.get(x["op"], 0) + 1
    print(f"{len(rows)} op cases timed: {tot}")


if __name__ == "__main__":
    main()
