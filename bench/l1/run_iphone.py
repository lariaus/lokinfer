"""Qwen3-ASR iPhone L1 sweep: every iPhone cell (bench/l1/iphone_cells.py) raced MLX Swift (KernelBench.swift) vs
lokinfer (bench/external/iphone_kernel_race.py), the same case names, both timed on the phone's clock.

Per chunk of cases: one MLX app launch (scripts/ios_run_app.py) + one lokinfer run, back to back, the order alternating
per chunk (on-device timings drift across sessions; adjacent runs keep the pair comparable). Resumable: cases already in
OUT are skipped. Ratio = ours / MLX (< 1 = win). One row per (case, pass); a cell's score = median ratio of its rows.

    scripts/lk-lock /tmp/lokinfer-phone.lock .venv/bin/python bench/l1/run_iphone.py OUT [chunk=40] [kinds=qlm,qemb,...]
    LK_PASS=2 ... run_iphone.py OUT [chunk]   another pass on losers + wins by < 5 % (rows per cell < N)
    .venv/bin/python bench/l1/run_iphone.py OUT --score [--losers]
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
sys.path.insert(0, str(ROOT))
from bench.l1.iphone_cells import cells  # noqa: E402

APP = ROOT.parent / "lokinfer-baselines/llama3-mlx-swift/build/dd/Build/Products/Release-iphoneos/MlxLlama3.app"
PY = str(ROOT / ".venv/bin/python")


os.environ.setdefault("LOKINFER_WAIT_ACCEPT", "nominal,fair")  # ios_run_app's LokiHost restart (iphone_wait_nominal):
# 2026-12-10 it waited 5 min per chunk for "nominal" on a charging phone; rows are gated on their own thermal state


def run_mlx(cases, log):
    cmd = [PY, str(ROOT / "scripts/ios_run_app.py"), "--app", str(APP), "--log", str(log), "--", "--mlx-kernels", "3", "30", *cases]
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
                res[j["case"]] = (j["median_ms"], (j.get("state_before") or {}).get("thermal"))
    return res


OURS_SETTLE = 30.0  # = scripts/ios_run_app.py --settle default (the MLX side idles this long before every launch)


def run_ours(cases, log):
    # 2026-12-11: the same idle settle as the MLX side's app launch. Without it, an "ours-mlx" chunk ran ours right after
    # the previous chunk's ours (~2 min of GPU load, clocks dropped): qlmattn 312-515 lost 1.1-2.0 there and won 0.71-0.76
    # in the "mlx-ours" chunks around them (MLX always started after a 30 s idle).
    time.sleep(OURS_SETTLE)
    out = subprocess.run([PY, str(ROOT / "bench/external/iphone_kernel_race.py"), *cases], cwd=ROOT, capture_output=True,
                         text=True, env={**__import__("os").environ, "PYTHONPATH": "python:."})
    Path(log).write_text(out.stdout + out.stderr)
    res = {}
    for ln in out.stdout.splitlines():
        m = re.match(r"lokinfer (\S+)\s+([\d.]+) ms.*?(?:thermal (\w+))?\)?$", ln)
        if m:
            res[m.group(1)] = (float(m.group(2)), m.group(3))
    return res


OK_THERMAL = ("nominal", "fair")  # 2026-12-10: a 40-case chunk heated the phone to "serious" on both sides (throttled,
# noisy, unfair): rows count only when both sides ran nominal / fair; both sides start from a cool phone (wait_nominal)


def ok(r):
    return bool(r.get("ratio")) and all(t in OK_THERMAL for t in (r.get("thermal") or [None, None]))


def wait_cool(max_s=900):
    """until the phone reports nominal / fair (polls LokiHost's own state; a charging phone can sit at "fair" for many
    minutes, and rows count at fair anyway). Falls back to iphone_wait_nominal (which also restarts LokiHost) if the
    host is not reachable."""
    from lokinfer import localconfig
    from lokinfer.remote import RemoteDevice
    t0 = time.time()
    while time.time() - t0 < max_s:
        try:
            dev = RemoteDevice.connect(f"{localconfig.require('iphone_udid')}.coredevice.local", timeout=20, retries=1)
            th = dev.state().get("thermal")
            dev.close() if hasattr(dev, "close") else None
            if th in OK_THERMAL:
                return th
        except Exception:  # noqa: BLE001 - host down (after an MLX app run): let wait_nominal restart it
            subprocess.run([PY, str(ROOT / "scripts/iphone_wait_nominal.py")], cwd=ROOT, capture_output=True, text=True)
            continue
        time.sleep(15)
    return None


def score(out_path, losers=False):
    rows = [json.loads(l) for l in Path(out_path).read_text().splitlines() if l.strip()]
    by, sus = {}, {}
    for r in rows:
        if ok(r):
            (sus if r.get("suspect") else by).setdefault(r["icase"], []).append(r["ratio"])
    for ic, v in sus.items():  # transient-guard rows count only when the cell has no clean row
        by.setdefault(ic, v)
    cs = cells()
    win = lose = 0
    lst = []
    for c in cs:
        v = by.get(c["icase"])
        if not v:
            continue
        med = statistics.median(v)
        if med < 1:
            win += 1
        else:
            lose += 1
            lst.append((med, c["cell"], c["icase"]))
    print(f"S10 iPhone: {win} / {len(cs)} cells won ({win + lose} measured, {lose} losers, {len(cs) - win - lose} unmeasured)")
    if losers:
        for med, cell, ic in sorted(lst, reverse=True):
            print(f"  {med:.3f}  {cell:24s} {ic}")


def main():
    out_path = Path(sys.argv[1])
    if "--score" in sys.argv:
        return score(out_path, "--losers" in sys.argv)
    chunk = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    kinds = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
    done = set()
    rows = [r for r in map(json.loads, filter(str.strip, out_path.read_text().splitlines())) if ok(r)] if out_path.exists() else []
    if os.environ.get("LK_PASS"):  # LK_PASS=N (2026-12-10): another pass on cells that lose or win by < 5 % (median ratio
        # > 0.95) and have fewer than N ok rows -- one pass per cell is not trustworthy on a warm phone (thermal noise)
        need = int(os.environ["LK_PASS"])
        by = {}
        for r in rows:
            by.setdefault(r["icase"], []).append(r["ratio"])
        done = {ic for ic, v in by.items() if len(v) >= need or statistics.median(v) <= 0.95}
    else:
        done = {r["icase"] for r in rows}
    todo, seen = [], set()
    # LK_ONLY=<file> (2026-12-11): race only the icases listed in the file (one per line; e.g. the current losers)
    only = set(Path(os.environ["LK_ONLY"]).read_text().split()) if os.environ.get("LK_ONLY") else None
    for c in cells():
        ic = c["icase"]
        if only is not None and ic not in only:
            continue
        # kinds: "qlmattn" (case prefix) or "qenc:fc2" (prefix + op, the case's last field; 2026-12-11)
        if ic and ic not in done and ic not in seen and (not kinds or ic.split(":")[0] in kinds
                                                         or ic.split(":")[0] + ":" + ic.split(":")[-1] in kinds):
            todo.append(c)
            seen.add(ic)
    logdir = out_path.parent / "iphone-logs"
    logdir.mkdir(exist_ok=True)
    print(f"{len(todo)} iPhone cases to run in chunks of {chunk}", flush=True)
    # 2026-12-11 transient guard (S10 iPhone: a GPU slowdown of up to +70 %, decaying over ~1 min, hit random cases --
    # qkv 388 11.3 -> 8.0 ms over one tune case while 384 / 386 / 387 ran 5.7-6.5; qkv 387 was recorded at 1.72 / 1.95
    # from such races): after the chunks, a case whose side (EITHER side: an MLX transient fakes a win, e.g. down 200 MLX
    # 8.47 vs 5.3 ms) ran > 15 % above that side's best time in this directory's earlier races is raced once more
    # (LK_RETRY=0: off). The row is kept marked "suspect"; it scores only when the cell has no clean row.
    best = {}
    for f in out_path.parent.glob("*.jsonl"):
        for ln in f.open():
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            for side in ("ours", "mlx"):
                v = r.get(f"{side}_ms")
                if v and ok(r):
                    best[(r.get("icase"), side)] = min(v, best.get((r.get("icase"), side), v))
            if r.get("ratio") and ok(r) and not r.get("suspect"):
                best[(r.get("icase"), "ratio")] = min(r["ratio"], best.get((r.get("icase"), "ratio"), r["ratio"]))
    retry = []
    ci, nxt = -1, 0
    while nxt < len(todo):  # a while: the transient guard appends re-race cases to todo (a new chunk after the last)
        ci, part = ci + 1, todo[nxt:nxt + chunk]
        nxt += len(part)
        cases = [c["icase"] for c in part]
        t0 = time.time()
        order = ("mlx", "ours") if ci % 2 == 0 else ("ours", "mlx")
        res = {}
        for side in order:
            wait_cool()
            log = logdir / f"{side}-{ci:03d}.log"
            res[side] = run_mlx(cases, log) if side == "mlx" else run_ours(cases, log)
        with out_path.open("a") as f:
            for c in part:
                ic = c["icase"]
                (a, ta), (b, tb) = res["ours"].get(ic, (None, None)), res["mlx"].get(ic, (None, None))
                suspect = bool(a and b and not c.get("_retry") and any(
                    v and (ic, side) in best and v > 1.15 * best[(ic, side)] for side, v in (("ours", a), ("mlx", b))))
                # regression guard (2026-12-11, user: "you need to go up, not down"): a speedup more than 2 % below the
                # cell's best clean recorded ratio is raced again after a cool-down before it can lower the scorecard
                # (enc proj2 3902 was recorded 1.14 on a heating phone; the A/B the same minute measured it at 0.93)
                regressed = bool(a and b and not c.get("_retry") and (ic, "ratio") in best and
                                 a / b > 1.02 * best[(ic, "ratio")])
                suspect = suspect or regressed
                row = {"cell": c["cell"], "icase": ic, "ours_ms": a, "mlx_ms": b, "order": "-".join(order),
                       "ratio": round(a / b, 4) if a and b else None, "thermal": [ta, tb], "t": time.strftime("%H:%M:%S")}
                if suspect:  # scored only if its re-race brings no clean row
                    row["suspect"] = True
                    retry.append({**c, "_retry": True})
                f.write(json.dumps(row) + "\n")
        miss = [ic for ic in cases if ic not in res["ours"] or ic not in res["mlx"]]
        print(f"{time.strftime('%H:%M:%S')} chunk {ci}: {len(part)} cases {time.time() - t0:.0f} s, "
              f"ours {len(res['ours'])} mlx {len(res['mlx'])}" + (f" MISSING {miss[:6]}" if miss else ""), flush=True)
        if nxt >= len(todo) and retry and os.environ.get("LK_RETRY", "1") != "0":
            print(f"transient / regression guard: re-racing {len(retry)} case(s) (> 15 % above a side's best, or > 2 % "
                  f"below the cell's best speedup): {[c['icase'] for c in retry][:8]}", flush=True)
            time.sleep(int(os.environ.get("LK_RETRY_COOL_S", "60")))  # let the phone shed heat before the re-race
            todo.extend(retry)
            retry = []


if __name__ == "__main__":
    main()
