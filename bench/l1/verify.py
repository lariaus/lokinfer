"""Final verification pass: every loser and every marginal cell (ratio 0.97-1.03) re-run REPEATS times in small
batches (few rows per process: the per-cb cost grows with what a process keeps alive, 2026-12-09), results appended
to OUT; score with score.py RESULTS,OUT (median of the clean rows per cell).
Usage: verify.py RESULTS[,RESULTS...] OUT [repeats=3] [rows_per_process=4]"""
import json, os, subprocess, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from qwen_cells import cells, ROOT

res_paths, out = [Path(x) for x in sys.argv[1].split(",")], Path(sys.argv[2])  # RESULTS: comma list, oldest first
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 3
per = int(sys.argv[4]) if len(sys.argv) > 4 else 4
PY = os.environ.get("MLX_PY", sys.executable)
lab = lambda c: c["row"].replace(":", "@") if c["case"] in ("lmattn", "scatter") else c["row"]
last = {}
for res_path in res_paths:
    for line in (res_path.read_text().splitlines() if res_path.exists() else []):
        r = json.loads(line)
        if r["opts"] in ("", "{}"):
            last[(r["case"], r["row"], r["model"])] = r
groups = defaultdict(list)
for c in cells():
    r = last.get((c["case"], lab(c), c["model"]))
    if r is None or r["ratio"] >= 0.97:
        groups[(c["case"], c["model"], c["env"])].append(c["row"])
n = sum(len(v) for v in groups.values())
print(f"{n} cells x {reps} repeats", flush=True)
for rep in range(reps):
    for (case, model, env), rows in groups.items():
        for i in range(0, len(rows), per):
            e = dict(os.environ, PYTHONPATH="python:.", MODEL=model, CHAIN="16", RESULTS=str(out), RETRY="1")
            for kv in filter(None, env.split()):
                k, v = kv.split("="); e[k] = v
            if case in ("lmattn",) and rows[i].startswith("1:") or case in ("certhead", "rmshead", "rms", "embdev"):
                e.update(MAX_CALLS="100000", BLOCK_S="0.25")  # tiny decode ops: long samples
            if case == "certhead":  # a real decode-step row (a random row = the screen's fallback, not what decode sees)
                e["HIDDEN"] = str(Path.home() / ".cache/lokinfer/qwen3asr/bench/hidden/s30_last.npy")
            p = subprocess.run([PY, "-u", "bench/external/ab_gpu_time.py", case, ",".join(rows[i:i + per]), "6"],
                               cwd=ROOT, env=e, capture_output=True, text=True)
            print(f"rep {rep} {case} {model} {rows[i:i + per]} rc {p.returncode}", flush=True)
print("verify done", flush=True)
