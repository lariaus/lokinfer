"""Core AI E2E on the iPhone: the harness app (<baselines>/llama3-coreai-e2e, same bundle id as LokiHost) runs the
whole bench/e2e session ON the phone (load, identical-ids check, warm-up, rounds; stamps are the phone's
CLOCK_UPTIME_RAW) and prints one `E2E_RUN {json}` line per timed request on the devicectl console; this script copies
the bundle + scenarios, launches the app, parses the lines into the same raw records as run.py and gates the tokens
against lokinfer's greedy output (computed on the Mac by the lokinfer worker; coreai-models #124 / #312: rows whose
tokens diverge before index 5 are rejected; rerun those scenarios with --variant coreai-sequential, labelled).

    scripts/lk-lock /tmp/lokinfer-phone.lock .venv/bin/python -m bench.e2e.workers.coreai_iphone \\
        --model llama-3.2-1b-instruct [--scenarios a,b] [--variant coreai-pipelined] [--rounds 1 --repeats 2] \\
        [--app <path>.app] [--skip-copy] [--record]

Afterwards relaunch LokiHost: `LOKINFER_DEPLOY_FAST=1 scripts/ios_deploy.sh`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))
from bench.e2e import run as R  # noqa: E402
from bench.e2e import scenarios as S  # noqa: E402
from lokinfer import localconfig  # noqa: E402

TOKEN_GATE = 5
DEV_DIR = "Documents/baselines"


def sh(*a, check=True, **k):
    return subprocess.run(list(a), check=check, text=True, **k)


def lokinfer_refs(model: str, scen: list[dict]) -> dict:
    """lokinfer's greedy output ids per scenario on the Mac (cached in the work dir)."""
    cache = Path(localconfig.require("work_dir")) / "e2e-refs" / f"{model}.json"
    refs = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [s for s in scen if len(refs.get(s["id"], [])) < s["osl"]]
    if todo:
        w = R.start_worker("lokinfer", "mac-gpu")
        try:
            w.call(cmd="load", model=model, knobs=R.knobs_for("lokinfer", model, "mac-gpu"))
            for s in todo:
                if s["id"] == "multiturn-warm":
                    w.call(cmd="prime", messages=s["messages"][:-1], kwargs=s["kwargs"])
                refs[s["id"]] = w.call(cmd="run", messages=s["messages"], kwargs=s["kwargs"], osl=s["osl"],
                                       cold=s["id"] != "multiturn-warm")["output_ids"]
        finally:
            w.close()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(refs))
    return refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama-3.2-1b-instruct")
    ap.add_argument("--scenarios", default="")
    ap.add_argument("--variant", default="coreai-pipelined")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--app", default="")
    ap.add_argument("--skip-copy", action="store_true", help="the bundle is already on the phone")
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    base = Path(localconfig.require("baselines_dir"))
    udid, bundle_id = localconfig.require("iphone_udid"), localconfig.require("ios_bundle_id")
    knobs = R.knobs_for("coreai", a.model, "iphone-gpu")
    knobs["variant"] = a.variant
    scen = [s for s in S.load(a.model) if (not a.scenarios or s["id"] in a.scenarios.split(","))
            and (s["devices"] == "all" or "iphone-gpu" in s["devices"])]
    refs = lokinfer_refs(a.model, scen)
    src = base / "models" / "llama3" / "coreai" / knobs["bundle"]
    app = Path(a.app) if a.app else base / "llama3-coreai-e2e" / "build" / "dd" / "Build" / "Products" / \
        "Release-iphoneos" / "CoreAIE2E.app"

    def copy(local: Path, remote: str):
        for attempt in range(3):  # a long copy can lose the CoreDevice tunnel ("Connection reset by peer"): retry
            r = sh("xcrun", "devicectl", "device", "copy", "to", "--device", udid, "--domain-type", "appDataContainer",
                   "--domain-identifier", bundle_id, "--source", str(local), "--destination", remote, check=False,
                   stdout=subprocess.DEVNULL)
            if r.returncode == 0:
                return
            print(f"copy {local.name} failed (attempt {attempt + 1}), retrying", flush=True)
            time.sleep(10)
        raise RuntimeError(f"copy {local} -> {remote} failed 3 times")

    sh(str(ROOT / "scripts" / "ios_stop_host.sh"))
    sh("xcrun", "devicectl", "device", "install", "app", "--device", udid, str(app), stdout=subprocess.DEVNULL)
    # A --console session of the (idle) harness app holds a CoreDevice usage assertion while the files copy (without
    # one the tunnel can drop); the real launch below terminates it.
    keep = subprocess.Popen(["xcrun", "devicectl", "device", "process", "launch", "--device", udid, "--console",
                             "--terminate-existing", bundle_id], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(5)
    if not a.skip_copy:
        for f in sorted(src.rglob("*")):
            if f.is_file():
                copy(f, f"{DEV_DIR}/coreai-e2e/{knobs['bundle']}/{f.relative_to(src)}")
    for s in scen:
        copy(ROOT / "bench" / "e2e" / "scenarios" / a.model / f"{s['id']}.json",
             f"{DEV_DIR}/coreai-e2e/scenarios/{a.model}/{s['id']}.json")
    dev_knobs = {k: v for k, v in knobs.items() if k != "bundle"}
    cmd = ["xcrun", "devicectl", "device", "process", "launch", "--device", udid, "--console", "--terminate-existing",
           bundle_id, "--", "--coreai-e2e", f"coreai-e2e/{knobs['bundle']}", json.dumps(dev_knobs), str(a.rounds),
           str(a.repeats)] + [f"coreai-e2e/scenarios/{a.model}/{s['id']}.json" for s in scen]
    session = dt.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    R.RAW.mkdir(parents=True, exist_ok=True)
    raw_path = R.RAW / f"{session}_{a.model}_iphone-gpu_coreai.jsonl"
    log_path = R.RAW / f"{session}_{a.model}_iphone-gpu_coreai.console.log"
    print(f"launching ({len(scen)} scenarios, {a.rounds} x {a.repeats}, {a.variant}); console {log_path.name}", flush=True)
    t0 = time.time()
    data: dict = {}
    info: dict = {}
    rc = None
    with open(log_path, "w") as log, open(raw_path, "a") as raw:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            log.write(line)
            log.flush()
            tag, _, body = line.strip().partition(" ")
            if tag == "E2E_PROGRESS" and not line.rstrip().endswith(": tick"):
                print(line.strip()[:200], flush=True)
            if tag in ("E2E_LOAD", "E2E_IDS", "E2E_WARMUP", "E2E_ERROR", "E2E_STATE"):
                print(line.strip()[:300], flush=True)
                if tag == "E2E_LOAD":
                    info = json.loads(body)
            elif tag.startswith("E2E_EXIT_CODE="):
                rc = int(tag.split("=")[1])
            elif tag == "E2E_RUN":
                r = json.loads(body)
                s = next(x for x in scen if x["id"] == r["scenario"])
                warm = s["id"] == "multiturn-warm"
                problems = []
                if r["n_out"] != s["osl"]:
                    problems.append(f"n_out {r['n_out']} != OSL {s['osl']}")
                if not warm and r.get("cached_tokens"):
                    problems.append(f"cold run reused {r['cached_tokens']} cached tokens")
                if warm and r["cached_tokens"] < s["expected_cached"] - 4:
                    problems.append(f"warm run cached {r['cached_tokens']} < {s['expected_cached']}")
                ref = refs.get(s["id"])
                div = next((k for k, (x, y) in enumerate(zip(r["output_ids"], ref)) if x != y), None) if ref else None
                if div is not None and div < TOKEN_GATE:
                    problems.append(f"tokens diverge from lokinfer at {div} (< {TOKEN_GATE}: coreai-models #124/#312?)")
                ttft = (r["t_first_emit"] - r["t_submit"]) / 1e6 if r["t_first_emit"] else None
                tpot = ((r["t_last_emit"] - r["t_first_emit"]) / 1e6 / (r["n_out"] - 1)
                        if r["n_out"] > 1 and r["t_first_emit"] else None)
                rec = {"session": session, "model": a.model, "device": "iphone-gpu", "engine": "coreai",
                       "variant": r["variant"], "version": None, "scenario": s["id"], "round": r["round"],
                       "rep": r["rep"], "ttft_ms": ttft, "tpot_ms": tpot, "n_out": r["n_out"],
                       "cached_tokens": r["cached_tokens"], "first_divergence": div, "problems": problems,
                       "stamps": {k: r[k] for k in ("t_submit", "t_first_emit", "t_last_emit")},
                       "state_before": r["state_before"], "state_after": r["state_after"]}
                raw.write(json.dumps(rec) + "\n")
                raw.flush()
                d = data.setdefault(s["id"], {"ttft": [[] for _ in range(a.rounds)], "tpot": [[] for _ in range(a.rounds)],
                                              "problems": [], "div": []})
                if problems:
                    d["problems"] += problems
                    print(f"  coreai {s['id']}: REJECTED ({'; '.join(problems)})", flush=True)
                    continue
                d["ttft"][r["round"]].append(ttft)
                d["tpot"][r["round"]].append(tpot)
                d["div"].append(div)
                print(f"  coreai {s['id']:15s} r{r['round']} TTFT {ttft:8.1f} ms  TPOT {tpot:7.2f} ms  div {div} "
                      f"thermal {r['state_after']['thermal']}", flush=True)
        p.wait()
    print(f"session {session}: {time.time() - t0:.0f} s, app exit {rc}; raw {raw_path.relative_to(ROOT)}")
    if rc != 0:  # the console can die with the tunnel: the app's own progress file says how far it got
        prog = R.RAW / f"{session}_{a.model}_iphone-gpu_coreai.progress.log"
        sh("xcrun", "devicectl", "device", "copy", "from", "--device", udid, "--domain-type", "appDataContainer",
           "--domain-identifier", bundle_id, "--source", f"{DEV_DIR}/coreai-e2e/progress.log", "--destination",
           str(prog), check=False, stdout=subprocess.DEVNULL)
        if prog.exists():
            lines = prog.read_text().splitlines()
            print(f"device progress ({prog.name}, {len(lines)} lines), last:\n  " + "\n  ".join(lines[-12:]))
    sha = subprocess.run(["git", "-C", str(base / "coreai-models"), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    rows = []
    for sid, d in data.items():
        s = next(x for x in scen if x["id"] == sid)
        impl = "coreai" if a.variant == "coreai-pipelined" else f"coreai ({a.variant.removeprefix('coreai-')})"
        row = {"section": "e2e", "model": R.MODEL_NAMES.get(a.model, a.model), "model_id": a.model,
               "device": R.DEVICE_NAMES["iphone-gpu"], "case": sid, "impl": impl, "unit": "ms",
               "ttft": R.summarize(d["ttft"]), "tpot": R.summarize(d["tpot"]), "isl": s["isl"], "osl": s["osl"],
               "problems": sorted(set(d["problems"])),
               "first_divergence_index": min((x for x in d["div"] if x is not None), default=None),
               "engine_version": f"coreai-models {sha}, iOS {info.get('state', {}).get('os')} {a.variant}",
               "knobs": info.get("knobs"), "rounds": a.rounds, "repeats": a.repeats, "order": "single engine",
               "session": session, "measured_at": dt.datetime.now().isoformat(timespec="seconds"),
               "raw": str(raw_path.relative_to(ROOT))}
        rows.append(row)
        if row["ttft"]:
            print(f"{impl:10s} {sid:15s} TTFT {row['ttft']['value']:8.1f} ± {row['ttft']['spread']:.1f} ms   "
                  f"TPOT {row['tpot']['value']:7.2f} ± {row['tpot']['spread']:.2f} ms")
    if a.record:
        R.record(rows)
    restore_lokihost()
    sys.exit(0 if rc == 0 else 1)


def restore_lokihost():
    """The Core AI app installs over LokiHost (same bundle id): put LokiHost back so the next lokinfer session's host
    launch does not start this app (2026-12-01: iphone_wait_nominal then relaunched a killed app for 10+ min)."""
    env = {**os.environ, "LOKINFER_DEPLOY_FAST": "1", "LOKINFER_PHONE_LOCK_HELD": "1"}
    for attempt in range(3):
        r = subprocess.run([str(ROOT / "scripts" / "ios_deploy.sh")], cwd=ROOT, env=env, capture_output=True, text=True,
                           timeout=900)
        if r.returncode == 0:
            print("LokiHost restored", flush=True)
            return
        print(f"LokiHost restore failed (attempt {attempt + 1}): {r.stderr[-300:]}", flush=True)
        time.sleep(10)


if __name__ == "__main__":
    main()
