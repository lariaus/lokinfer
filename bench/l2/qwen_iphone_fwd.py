"""S11 Level 2 on the iPhone GPU: Qwen3-ASR forward passes, lokinfer vs the fastest iPhone GPU reference per shape.

Per clip (s2 .. s300; the iPhone KV cap is 5 min): the encoder pass, the prefill (sum of <= 2048-id chunks on our side,
one pass in MLX Swift), and one decode step at the first context (C = T + 1) and at the last (the clip's final greedy
step). Ours = bench/models/bench_qwen3asr_iphone.py (on-device times, the E2E LM graph); MLX = the MLX Swift baseline
app (lokinfer-baselines/qwen3asr-mlx-swift, Bench.swift: same cases, same golden inputs). Both on the phone's clock.

Method (docs/benchmarking.md 'How Mac GPU benchmarks are done for real'; iPhone throttles within a few iterations,
arXiv 2603.23640): per clip one MLX app launch and one lokinfer run back to back, the order alternating per clip, each
after the same 30 s idle (ios_run_app's settle); thermal state recorded per row, no waiting for nominal. Ratio = ours /
best reference (< 1 = win). References per cell = the recorded fastest ones (perf/results.json, iPhone GPU): encoder
and short prefill MLX Swift; prefill >= 1000 rows MLX Swift + Core ML + Core AI (LM-only harness, T random ids: a tail
of R rows at position 9 is raced as a prefill of R rows, the cheaper work); decode llama.cpp Metal + MLX Swift (a ctx
decode at C = the clip's decode at C: same work). Resumable: (cell, pass) rows already in OUT are skipped.

    scripts/lk-lock /tmp/lokinfer-phone.lock .venv/bin/python bench/l2/qwen_iphone_fwd.py OUT [clips=s2,s5,...] [pass=1]
    .venv/bin/python bench/l2/qwen_iphone_fwd.py OUT --score
"""
from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "bench" / "models"), str(ROOT / "python")]
APP = ROOT.parent / "lokinfer-baselines/qwen3asr-mlx-swift/build/dd/Build/Products/Release-iphoneos/MlxQwen3Asr.app"
PY = str(ROOT / ".venv/bin/python")
CLIPS = ["s2", "s5", "s10", "s30", "s111", "s300"]
SETTLE = 30.0
os.environ.setdefault("LOKINFER_WAIT_ACCEPT", "nominal,fair")  # = bench/l1/run_iphone.py: no cool-down waits for LokiHost restarts


def all_cells():
    """The 38 iPhone L2 cells (user-approved 2026-12-12): bench/l2/qwen_fwd.py's Mac list without clip-20min."""
    sys.path.insert(0, str(ROOT / "bench" / "l2"))
    import qwen_fwd
    return qwen_fwd.cells(CLIPS + ["ctx-short", "ctx-long", "live"])


def group(cell):
    """The block a cell runs in: its clip (ctx / live cells: 'ctx' / 'live')."""
    rest = cell.split(":")[1]
    return "live" if "@" in rest and cell.startswith("prefill") else ("ctx" if "~" in rest else rest.split("@")[0])


def ours_name(cell):
    kind, rest = cell.split(":")
    return f"{kind} {rest[1:].replace('~', 's~', 1) if '~' in rest else rest[1:].replace('@', 's@', 1) if '@' in rest else rest[1:] + 's'}"


LLAMA = ROOT.parent / "lokinfer-baselines/llamacpp-ios/build/dd/Build/Products/Release-iphoneos/LlamaAsr.app"
COREAI = ROOT.parent / "lokinfer-baselines/qwen3asr-coreai/build/dd/Build/Products/Release-iphoneos/CoreAIQwen3Asr.app"
CORE_PATH = {"coreml": "qwen3asr-coreml/cml5k.mlmodelc", "coreai": "qwen3asr-coreai/qfull.aimodel"}


def prefill_rows(cell):
    """Rows a prefill cell computes: 'prefill:s10~160@9' -> 151, 'prefill:s111' -> 1473."""
    from bench_qwen3asr import Clip
    kind, rest = cell.split(":")
    rest, _, at = rest.partition("@")
    base, _, tl = rest.partition("~")
    t = int(tl) if tl else len(Clip(base).ids)
    return t - (int(at) if at else 0)


def refs(cell):
    kind = cell.split(":")[0]
    if kind == "enc":
        return ["mlx"]
    if kind == "decode":
        return ["llama", "mlx"]
    return ["mlx", "coreml", "coreai"] if prefill_rows(cell) >= 1000 else ["mlx"]


def plain(cell):
    """The ref-side name for harnesses without '~T' (llama.cpp decode: same C = same work)."""
    kind, rest = cell.split(":")
    rest, _, at = rest.partition("@")
    return f"{kind}:{rest.split('~')[0]}" + (f"@{at}" if at else "")


def app_results(app, args, log, key="case"):
    cmd = [PY, "scripts/ios_run_app.py", "--app", str(app), "--log", str(log), *args]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout
    res = {}
    for ln in out.splitlines():
        m = re.search(r"RESULT (\{.*\})", ln)
        if m:
            try:
                j = json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
            if "median_ms" in j:
                res[j[key]] = (j["median_ms"], (j.get("state_after") or j.get("state") or {}).get("thermal"))
        m = re.match(r".*RESULT (coreai|coreml) (prefill:\d+) ([\d.]+)", ln)
        if m:
            res[m.group(2)] = (float(m.group(3)), None)
    return res


def run_llama(clip, cells_, log):
    names = sorted({plain(c) for c in cells_})
    nctx = "7168" if clip in ("s111", "s300") else "4096"
    r = app_results(LLAMA, ["--", "--llama-asr", "metal", "0", "2", "7", nctx, *names], log)
    return {c: r[plain(c)] for c in cells_ if plain(c) in r}


def run_core(engine, cells_, log):
    names = {c: f"prefill:{prefill_rows(c)}" for c in cells_}
    r = app_results(COREAI, ["--", "--coreai-qwen3asr", engine, CORE_PATH[engine], "2", "5", *sorted(set(names.values()))], log)
    return {c: r[n] for c, n in names.items() if n in r}


def run_mlx(cells_, log):
    return app_results(APP, ["--env", "MLX_MEMLIMIT_MB=5500", "MLX_CACHE_MB=1024", "--", "--mlx-qwen3asr", "2", "7",
                             *cells_], log)


def run_ours(cells_, log):
    time.sleep(SETTLE)  # the same idle the reference apps get before their launch
    cmd = [PY, "bench/models/bench_qwen3asr_iphone.py", "--device", "gpu", "--cool-to", "fair", "--cool-max-wait", "0",
           "--case", *[ours_name(c) for c in cells_]]
    p = subprocess.run(["scripts/lk-lock", "/tmp/lokinfer-bigmodel.lock", *cmd], cwd=ROOT, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, env={**os.environ, "PYTHONPATH": "python:."})
    out = p.stdout
    Path(log).write_text(out)
    back = {ours_name(c): c for c in cells_}
    res = {}
    for ln in out.splitlines():
        m = re.search(r"iPhone GPU (\S+ \S+): ([\d.]+) ms .*thermal \S+ -> (\S+?)\)", ln)
        if m and m.group(1) in back:
            res[back[m.group(1)]] = (float(m.group(2)), m.group(3))
    return res


def run_side(side, blk, cells_, log):
    if side == "ours":
        return run_ours(cells_, log)
    if side == "mlx":
        return run_mlx(cells_, log)
    if side == "llama":
        return run_llama(blk, cells_, log)
    return run_core(side, cells_, log)


def score(path):
    by = {}
    for ln in Path(path).read_text().splitlines():
        r = json.loads(ln)
        by.setdefault(r["cell"], []).append(r["ratio"])
    rs = {k: statistics.median(v) for k, v in by.items()}
    for k, v in sorted(rs.items(), key=lambda kv: -kv[1]):
        print(f"{k:24s} {v:.3f}{'  LOST' if v >= 1 else ''}")
    w = sum(v < 1 for v in rs.values())
    sp = [1 / v for v in rs.values()]
    if sp:
        g = statistics.geometric_mean(sp)
        print(f"L2 iPhone {w} / {len(rs)} won, {len(rs) - w} lost | speedup vs best ref min {min(sp):.3f} / avg "
              f"{statistics.mean(sp):.2f} / geomean {g:.2f} / max {max(sp):.2f}")


def main():
    out = sys.argv[1]
    if "--score" in sys.argv:
        return score(out)
    groups = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    pas = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    done = set()
    if Path(out).exists():
        done = {(json.loads(l)["cell"], json.loads(l)["pass"]) for l in Path(out).read_text().splitlines()}
    logd = Path(out).with_suffix(".logs")
    logd.mkdir(exist_ok=True)
    blocks = {}
    for c in all_cells():
        if (c, pas) not in done and (groups is None or group(c) in groups):
            blocks.setdefault(group(c), []).append(c)
    for i, (blk, cl) in enumerate(blocks.items()):
        sides = ["ours"] + sorted({r for c in cl for r in refs(c)})
        k = (i + pas) % len(sides)
        sides = sides[k:] + sides[:k]  # rotated per block: every side starts some blocks
        res = {}
        for side in sides:
            want = cl if side == "ours" else [c for c in cl if side in refs(c)]
            t0 = time.time()
            res[side] = run_side(side, blk, want, logd / f"{blk}-{side}-p{pas}.log")
            print(f"{time.strftime('%T')} {blk} {side}: {len(res[side])} / {len(want)} rows in {time.time() - t0:.0f} s",
                  flush=True)
        with open(out, "a") as f:
            for c in cl:
                o = res["ours"].get(c)
                rv = {r: res[r][c][0] for r in refs(c) if c in res.get(r, {})}
                if not o or not rv:
                    print(f"   MISSING {c}: ours {o} refs {rv}", flush=True)
                    continue
                best = min(rv, key=rv.get)
                row = {"cell": c, "pass": pas, "ours_ms": o[0], "refs_ms": rv, "best_ref": best, "ratio": o[0] / rv[best],
                       "thermal_ours": o[1], "order": "-".join(sides), "time": time.strftime("%FT%T")}
                f.write(json.dumps(row) + "\n")
                print(f"   {c:24s} ours {o[0]:9.2f}  {best} {rv[best]:9.2f}  x{row['ratio']:.3f}  ({rv})", flush=True)


if __name__ == "__main__":
    main()
