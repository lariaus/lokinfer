"""Run every L1 cell not yet scored clean (results.jsonl), pipelined: up to J race processes, one recording at a time
(ab_gpu_time.py's flock), the others save / export / set up. Usage: run_cells.py RESULTS.jsonl [J] [BATCH] [case,...]"""
import json, os, subprocess, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from qwen_cells import cells, ROOT

res_path = Path(sys.argv[1]); j = int(sys.argv[2]) if len(sys.argv) > 2 else 1  # xctrace processes must not overlap (concurrent ones corrupt each other's documents, 2026-12-09)
batch = int(sys.argv[3]) if len(sys.argv) > 3 else 8
only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None
PY = os.environ.get("MLX_PY", sys.executable)


def done():
    """clean default-options rows of RESULTS + of DONE_FROM (comma-separated earlier result files, 2026-12-10)"""
    ok = set()
    for f in [res_path] + [Path(x) for x in filter(None, os.environ.get("DONE_FROM", "").split(","))]:
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if (r["clean"] or r.get("self_check", 0) > 1.02) and not r["opts"]:
                ok.add((r["case"], r["row"], r["model"]))
    return ok


def label(c):
    return c["row"].replace(":", "@") if c["case"] in ("lmattn", "scatter") else c["row"]


ok = done()
groups = defaultdict(list)
for c in cells():
    if only and c["case"] not in only:
        continue
    if (c["case"], label(c), c["model"]) not in ok:
        groups[(c["case"], c["model"], c["env"])].append(c["row"])
jobs = []
for (case, model, env), rows in groups.items():
    rows.sort(key=lambda r: [int(x) for x in r.split(":")])
    for i in range(0, len(rows), batch):
        jobs.append((case, model, env, rows[i:i + batch]))
print(f"{sum(len(r) for *_, r in jobs)} cells to run in {len(jobs)} batches, {j} processes", flush=True)


def run(job):
    case, model, env, rows = job
    e = dict(os.environ, PYTHONPATH="python:.", MODEL=model, CHAIN="16", RESULTS=str(res_path), RETRY="1")
    for kv in filter(None, env.split()):
        k, v = kv.split("="); e[k] = v
    t = time.time()
    try:  # 2026-12-10: a hung xctrace left a batch asleep for 10 min (no timeout): kill after BATCH_TIMEOUT_S (900)
        p = subprocess.run([PY, "-u", "bench/external/ab_gpu_time.py", case, ",".join(rows), "6"], cwd=ROOT, env=e,
                           capture_output=True, text=True, timeout=float(os.environ.get("BATCH_TIMEOUT_S", "900")))
    except subprocess.TimeoutExpired as te:
        subprocess.run(["pkill", "-f", "xctrace record --template Metal System Trace"])  # its attached xctrace too
        p = subprocess.CompletedProcess(te.cmd, -9, (te.stdout or b"").decode() if isinstance(te.stdout, bytes) else (te.stdout or ""),
                                        "TIMEOUT " + ((te.stderr or b"").decode() if isinstance(te.stderr, bytes) else (te.stderr or "")))
    logd = res_path.parent / "batches"; logd.mkdir(exist_ok=True)
    (logd / f"{time.strftime('%H%M%S')}_{case}_{model}_{rows[0]}.log").write_text(p.stdout + p.stderr)
    tim = " ".join(l.strip() for l in p.stderr.splitlines() if l.strip().startswith("(") and "s" in l)[:160]
    bad = [l for l in (p.stdout + p.stderr).splitlines() if "Traceback" in l or "rror" in l or "no intervals" in l]
    print(f"{time.strftime('%T')} {case} {model} {len(rows)} rows {time.time() - t:.0f} s rc {p.returncode} {tim}"
          + (f"  !! {(bad[-1] if bad else "rc " + str(p.returncode))[:200]}" if bad or p.returncode else ""), flush=True)


with ThreadPoolExecutor(j) as ex:
    list(ex.map(run, jobs))
print("done", flush=True)
