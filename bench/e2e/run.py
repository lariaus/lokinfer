"""E2E benchmark orchestrator (bench/e2e/README.md; details doc "E2E Text Models results Dashboard": protocol per card).

    .venv/bin/python -m bench.e2e.run --model llama-3.1-8b-instruct --device mac-gpu [--engines lokinfer,llamacpp]
        [--scenarios chat-short,...] [--rounds 3] [--repeats 3] [--record] [--quick]

One worker process per engine (bench/e2e/workers/engines.json), alive only during its turn (never two big models in
memory). Per round the engine order rotates; each engine: load, identical-ids check (first round), warm-up (every
scenario once: engines that compile per shape must not pay it in the timed runs, then the shortest scenario until >= 3
requests and >= 1 s), then `repeats` timed runs per scenario. iPhone: lokinfer runs through LokiHost (GENERATE, device
stamps); a cool-down to thermal "nominal" before each round. Mac: a die-temperature cool-down before every engine
block (scripts/mac_wait_cool.py); --record needs rounds = a multiple of the engine count (balanced rotation); the whole
session holds the macbench lock.
Raw records: perf/e2e-raw/<session>.jsonl; with --record the aggregated rows go to perf/e2e-results.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import statistics
import subprocess
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
RAW = ROOT / "perf" / "e2e-raw"
RESULTS = ROOT / "perf" / "e2e-results.json"
DEVICE_NAMES = {"mac-gpu": "Mac GPU", "iphone-gpu": "iPhone GPU"}
MODEL_NAMES = {"llama-3.1-8b-instruct": "Llama-3.1-8B-Instruct f16", "llama-3.2-1b-instruct": "Llama-3.2-1B-Instruct f16"}


def now_ns() -> int:
    return time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)


class ProcWorker:
    """A worker process speaking the JSON-lines protocol."""

    def __init__(self, name: str, cmd: list[str], env: dict | None = None):
        self.name = name
        self.p = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                  env={**os.environ, **(env or {})}, bufsize=1)

    def call(self, **q) -> dict:
        self.p.stdin.write(json.dumps(q) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"{self.name}: worker exited (code {self.p.poll()})")
        r = json.loads(line)
        if "error" in r:
            raise RuntimeError(f"{self.name}: {r['error']}")
        return r

    def close(self):
        try:
            self.p.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            self.p.stdin.flush()
            self.p.wait(timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            self.p.kill()


class DeviceLokinfer:
    """lokinfer on the iPhone: the whole pipeline in LokiHost (LOAD_PIPELINE + GENERATE); every stamp is the device's."""

    def __init__(self, dev):
        self.dev, self.pid, self.name = dev, None, "lokinfer"

    def call(self, **q) -> dict:
        cmd = q["cmd"]
        if cmd == "load":
            k = q.get("knobs", {})
            t0 = time.perf_counter()
            self.pid, ms = self.dev.load_pipeline(Path.home() / ".cache" / "lokinfer" / "models" / q["model"],
                                                  ctx_size=int(k.get("ctx_size", 0)),
                                                  pipeline_depth=int(k.get("pipeline_depth", 1)),
                                                  settings=k.get("settings"))
            return {"ok": True, "engine": "lokinfer", "version": _git_version(), "knobs": k, "load_ms": ms,
                    "total_ms": (time.perf_counter() - t0) * 1e3}
        if cmd == "ids":
            r = self.dev.generate(self.pid, messages=q["messages"], kwargs=q.get("kwargs"), max_output_tokens=0,
                                  reset=True)
            return {"ids": r["prompt_ids"]}
        if cmd == "prime":
            r = self.dev.generate(self.pid, messages=q["messages"], kwargs=q.get("kwargs"), max_output_tokens=1,
                                  reset=True, add_generation_prompt=False)
            return {"ok": True, "cached_tokens": None}
        if cmd == "run":
            r = self.dev.generate(self.pid, messages=q["messages"], kwargs=q.get("kwargs"),
                                  max_output_tokens=int(q["osl"]), ignore_eos=True, reset=bool(q.get("cold", True)))
            st, t = r["stats"], r["stamps_ns"]
            return {"t_submit": t["submit"], "t_first_emit": t["first_emit"], "t_last_emit": t["last_emit"],
                    "n_out": st["output_tokens"], "output_ids": r["output_ids"], "cached_tokens": st["cached_tokens"],
                    "prefilled_tokens": st["prefilled_tokens"], "text": r["text"], "finish": r["finish"]}
        raise RuntimeError(f"unknown cmd {cmd}")

    def close(self):
        if self.pid is not None:
            self.dev.free_pipeline(self.pid)


def _git_version() -> str:
    try:
        sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except OSError:
        return "unknown"


def engines_registry() -> dict:
    return json.loads((HERE / "workers" / "engines.json").read_text())


def start_worker(engine: str, device: str, dev=None):
    if device == "iphone-gpu":
        if engine != "lokinfer":
            raise RuntimeError(f"{engine}: iPhone baselines run in their harness apps (not wired into run.py yet)")
        return DeviceLokinfer(dev)
    reg = engines_registry()[engine]
    cmd = [c.replace("{python}", sys.executable) for c in reg["cmd"]]
    return ProcWorker(engine, cmd, reg.get("env"))


def knobs_for(engine: str, model: str, device: str) -> dict:
    p = HERE / "workers" / f"{engine}.knobs.json"
    if not p.exists():
        return {}
    k = json.loads(p.read_text())
    out = dict(k.get("*", {}))
    out.update(k.get(device, {}))
    out.update(k.get(f"{device}/{model}", {}))
    return {a: b for a, b in out.items() if not a.startswith("_")}


def pageins_mb() -> float | None:
    """macOS page-ins so far (MB; vm_stat), to log per timed request: a slow round with page-ins = weight pages read
    back from the SSD (2026-12-01: lokinfer's round 0 ran 10-20 % slow in several sessions, cause open)."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        page = int(out.split("page size of ")[1].split()[0])
        n = next(int(l.split(":")[1].strip().rstrip(".")) for l in out.splitlines() if l.startswith("Pageins"))
        return n * page / 1048576
    except Exception:  # noqa: BLE001
        return None


def summarize(vals: list[list[float]]) -> dict | None:
    """vals: per round, the timed runs' values -> value (median of round medians), spread (max - min of them)."""
    meds = [statistics.median(v) for v in vals if v]
    if not meds:
        return None
    flat = sorted(x for v in vals for x in v)
    return {"value": statistics.median(meds), "spread": max(meds) - min(meds), "round_medians": meds,
            "p10": flat[int(0.1 * (len(flat) - 1))], "p90": flat[int(0.9 * (len(flat) - 1))], "n": len(flat)}


def main():
    from bench.e2e import scenarios as S
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="mac-gpu", choices=sorted(DEVICE_NAMES))
    ap.add_argument("--engines", default="lokinfer")
    ap.add_argument("--scenarios", default="")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="1 round x 2 repeats (iteration runs; never --record)")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--lk-settings", default="", help="runtime settings for lokinfer, k=v,k=v (A/B arms; never recorded)")
    a = ap.parse_args()
    if a.lk_settings and a.record:
        sys.exit("--lk-settings arms are experiments: not recorded")
    if a.quick:
        a.rounds, a.repeats = 1, 2
        if a.record:
            sys.exit("--quick runs are not recorded")
    engines = a.engines.split(",")
    if a.record and a.rounds % len(engines):
        # rotation is only balanced when every engine runs in every slot equally often (2026-11-30: 2 rounds x 3
        # engines put lokinfer first then last, after ~50 min of the others' load)
        sys.exit(f"--record needs --rounds as a multiple of the {len(engines)} engines (balanced rotation)")
    scen = [s for s in S.load(a.model) if (not a.scenarios or s["id"] in a.scenarios.split(","))
            and (s["devices"] == "all" or a.device in s["devices"])]
    session = dt.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    RAW.mkdir(parents=True, exist_ok=True)
    raw_path = RAW / f"{session}_{a.model}_{a.device}.jsonl"
    lock_path = "/tmp/lokinfer-phone.lock" if a.device == "iphone-gpu" else "/tmp/lokinfer-macbench.lock"
    lock = open(lock_path, "a")
    # skip when an ancestor (scripts/lk-lock) already holds it: a second flock from another fd deadlocks (2026-12-01)
    if os.path.realpath(lock_path) not in os.environ.get("LOKINFER_HELD_LOCKS", "").split(":"):
        fcntl.flock(lock, fcntl.LOCK_EX)
    # SIGTERM (timeout, TaskStop, pkill) must still resume the paused daemons: raise SystemExit so `finally` runs
    # (2026-11-29: a killed session left mediaanalysisd / photoanalysisd stopped).
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    paused = pause_daemons() if a.device == "mac-gpu" else []
    try:
        _session(a, scen, session, raw_path, paused)
    finally:
        for pid in paused:  # always resumed, whatever happened
            subprocess.run(["kill", "-CONT", str(pid)])


PAUSABLE = ("mediaanalysisd", "photoanalysisd")  # the user's background Photos ML: GPU contention for Mac timing


def pause_daemons() -> list[int]:
    """SIGSTOP the user's background ML daemons for the session (resumed in a finally). Every engine of a session
    runs under the same condition."""
    out = []
    for name in PAUSABLE:
        r = subprocess.run(["pgrep", "-x", "-u", str(os.getuid()), name], capture_output=True, text=True)
        for pid in r.stdout.split():
            if subprocess.run(["kill", "-STOP", pid]).returncode == 0:
                out.append(int(pid))
    if out:
        print(f"paused for the session: {', '.join(PAUSABLE)} (pids {out})", flush=True)
    return out


def _session(a, scen, session, raw_path, paused):
    engines = a.engines.split(",")
    dev = None
    if a.device == "iphone-gpu":
        from lokinfer.remote import RemoteDevice
        # other phone users (harness apps, deploys) may have backgrounded or replaced LokiHost: relaunch it first
        subprocess.run([str(ROOT / "scripts" / "ios_deploy.sh")], cwd=ROOT, stdout=subprocess.DEVNULL,
                       env={**os.environ, "LOKINFER_DEPLOY_FAST": "1", "LOKINFER_PHONE_LOCK_HELD": "1"})
        udid = subprocess.run([str(ROOT / "scripts" / "lk-config"), "iphone_udid"], capture_output=True,
                              text=True).stdout.strip()
        dev = RemoteDevice.connect(f"{udid}.coredevice.local", timeout=900.0)
    data = {}   # (engine, scenario) -> {"ttft": [[...] per round], "tpot": [...], ...}
    meta = {}
    ref_ids = {}  # scenario -> lokinfer's output ids (token sanity)
    t_start = time.time()
    def run_engine_block(eng, rnd, attempt):
        w = start_worker(eng, a.device, dev)
        try:
            kn = knobs_for(eng, a.model, a.device)
            if eng == "lokinfer" and a.lk_settings:  # A/B arms (2026-11-30: were parsed but never applied)
                kn = {**kn, "settings": {**kn.get("settings", {}), **dict(
                    kv.split("=", 1) for kv in a.lk_settings.split(",") if kv)}}
            info = w.call(cmd="load", model=a.model, knobs=kn)
            meta[eng] = info
            print(f"[round {rnd + 1}/{a.rounds}] {eng} {info.get('version')} loaded "
                  f"({info.get('load_ms', 0):.0f} ms) knobs {kn}", flush=True)
            if rnd == 0:  # assertion 1: identical input ids
                for s in scen:
                    ids = w.call(cmd="ids", messages=s["messages"], kwargs=s["kwargs"])["ids"]
                    if ids != s["prompt_ids"]:
                        i = next((k for k, (x, y) in enumerate(zip(ids, s["prompt_ids"])) if x != y),
                                 min(len(ids), len(s["prompt_ids"])))
                        raise RuntimeError(f"{eng} {s['id']}: prompt ids differ from the scenario at {i} "
                                           f"({len(ids)} vs {len(s['prompt_ids'])} tokens)")
            warm_t0, n_warm = time.perf_counter(), 0
            for s in scen:  # every shape once
                w.call(cmd="run", messages=s["messages"], kwargs=s["kwargs"], osl=min(s["osl"], 8), cold=True)
                n_warm += 1
            for s in scen:  # the warm scenario's own shapes: a prime + the warm suffix (compile-per-shape engines)
                if s["id"] == "multiturn-warm":
                    w.call(cmd="prime", messages=s["messages"][:-1], kwargs=s["kwargs"])
                    w.call(cmd="run", messages=s["messages"], kwargs=s["kwargs"], osl=min(s["osl"], 8), cold=False)
            short = min(scen, key=lambda s: s["isl"] + s["osl"])
            while n_warm < 3 or time.perf_counter() - warm_t0 < 1.0:
                w.call(cmd="run", messages=short["messages"], kwargs=short["kwargs"], osl=short["osl"],
                       cold=True)
                n_warm += 1
            for s in scen:
                warm = s["id"] == "multiturn-warm"
                for rep in range(a.repeats):
                    if warm:
                        w.call(cmd="prime", messages=s["messages"][:-1], kwargs=s["kwargs"])
                    pi0 = pageins_mb()
                    r = w.call(cmd="run", messages=s["messages"], kwargs=s["kwargs"], osl=s["osl"], cold=not warm)
                    pi1 = pageins_mb()
                    pagein = round(pi1 - pi0, 1) if pi0 is not None and pi1 is not None else None
                    problems = []
                    if r["n_out"] != s["osl"]:
                        problems.append(f"n_out {r['n_out']} != OSL {s['osl']}")
                    if not warm and r.get("cached_tokens"):
                        problems.append(f"cold run reused {r['cached_tokens']} cached tokens")
                    if warm and r.get("cached_tokens") is not None and r["cached_tokens"] < s["expected_cached"] - 4:
                        problems.append(f"warm run cached {r['cached_tokens']} < {s['expected_cached']}")
                    if eng == "lokinfer":
                        ref_ids.setdefault(s["id"], r["output_ids"])
                    ref = ref_ids.get(s["id"])
                    div = None
                    if ref is not None and eng != "lokinfer":
                        div = next((k for k, (x, y) in enumerate(zip(r["output_ids"], ref)) if x != y), None)
                    gate = engines_registry().get(eng, {}).get("token_gate")  # engines that can stream garbage
                    if gate and div is not None and div < gate:
                        problems.append(f"tokens diverge from lokinfer at {div} (< token_gate {gate})")
                    ttft =(r["t_first_emit"] - r["t_submit"]) / 1e6 if r["t_first_emit"] else None
                    tpot = ((r["t_last_emit"] - r["t_first_emit"]) / 1e6 / (r["n_out"] - 1)
                            if r["n_out"] > 1 and r["t_first_emit"] else None)
                    rec = {"session": session, "model": a.model, "device": a.device, "engine": eng,
                           "version": info.get("version"), "scenario": s["id"], "round": rnd, "rep": rep,
                           "ttft_ms": ttft, "tpot_ms": tpot, "n_out": r["n_out"],
                           "cached_tokens": r.get("cached_tokens"), "first_divergence": div,
                           "problems": problems, "stamps": {k: r[k] for k in ("t_submit", "t_first_emit", "t_last_emit")},
                           "pagein_mb": pagein}
                    raw.write(json.dumps(rec) + "\n")
                    raw.flush()
                    d = data.setdefault((eng, s["id"]), {"ttft": [[] for _ in range(a.rounds)],
                                                         "tpot": [[] for _ in range(a.rounds)],
                                                         "problems": [], "div": []})
                    if problems:
                        d["problems"] += problems
                        print(f"  {eng} {s['id']}: REJECTED ({'; '.join(problems)})", flush=True)
                        continue
                    d["ttft"][rnd].append(ttft)
                    d["tpot"][rnd].append(tpot)
                    d["div"].append(div)
                dd = data.get((eng, s["id"]))
                if dd and dd["ttft"][rnd]:
                    print(f"  {eng:10s} {s['id']:15s} TTFT {statistics.median(dd['ttft'][rnd]):8.1f} ms  "
                          f"TPOT {statistics.median(dd['tpot'][rnd]):7.2f} ms", flush=True)
        finally:
            w.close()

    with open(raw_path, "a") as raw:
        for rnd in range(a.rounds):
            if a.device == "iphone-gpu":
                subprocess.run(["timeout", "300", sys.executable, str(ROOT / "scripts" / "iphone_wait_nominal.py")])
                # the wait script talks to LokiHost itself, and the server keeps only the newest client: reconnect
                dev.reconnect()
            order = engines[rnd % len(engines):] + engines[:rnd % len(engines)]
            for eng in order:
                if a.device == "mac-gpu":  # every engine block starts cool (no engine inherits another's heat)
                    subprocess.run([sys.executable, str(ROOT / "scripts" / "mac_wait_cool.py")])
                for attempt in range(3):
                    try:
                        run_engine_block(eng, rnd, attempt)
                        break
                    except Exception as e:  # noqa: BLE001
                        if a.device != "iphone-gpu" or attempt == 2 or "connection" not in str(e).lower():
                            raise
                        print(f"  {eng}: {e}; relaunching LokiHost and redoing this block", flush=True)
                        for (e, _), d in data.items():  # drop this engine's partial round
                            if e == eng:
                                d["ttft"][rnd].clear()
                                d["tpot"][rnd].clear()
                        subprocess.run([str(ROOT / "scripts" / "ios_deploy.sh")], cwd=ROOT,
                                       env={**os.environ, "LOKINFER_DEPLOY_FAST": "1", "LOKINFER_PHONE_LOCK_HELD": "1"})
                        dev.reconnect()
    print(f"session {session}: {time.time() - t_start:.0f} s; raw {raw_path.relative_to(ROOT)}")
    rows = []
    for (eng, sid), d in data.items():
        s = next(x for x in scen if x["id"] == sid)
        row = {"section": "e2e", "model": MODEL_NAMES.get(a.model, a.model), "model_id": a.model,
               "device": DEVICE_NAMES[a.device], "case": sid, "impl": eng, "unit": "ms",
               "ttft": summarize(d["ttft"]), "tpot": summarize(d["tpot"]), "isl": s["isl"], "osl": s["osl"],
               "problems": sorted(set(d["problems"])), "first_divergence_index": min((x for x in d["div"] if x is not None), default=None),
               "engine_version": meta.get(eng, {}).get("version"), "knobs": meta.get(eng, {}).get("knobs"),
               "rounds": a.rounds, "repeats": a.repeats, "order": "rotated" if a.device != "mac-gpu" else "rotated, cool-down per block", "session": session,
               "measured_at": dt.datetime.now().isoformat(timespec="seconds"), "raw": str(raw_path.relative_to(ROOT))}
        rows.append(row)
        if row["ttft"]:
            print(f"{eng:10s} {sid:15s} TTFT {row['ttft']['value']:8.1f} ± {row['ttft']['spread']:.1f} ms   "
                  f"TPOT {row['tpot']['value']:7.2f} ± {row['tpot']['spread']:.2f} ms")
    if a.record:
        record(rows)


def record(rows: list[dict]) -> None:
    """Merge rows into perf/e2e-results.json (same key replaces; the perfdb lock serializes writers)."""
    with open("/tmp/lokinfer-perfdb.lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        db = json.loads(RESULTS.read_text()) if RESULTS.exists() else {"schema": "lokinfer.e2e.results/1", "rows": []}
        key = lambda r: (r["model"], r["device"], r["case"], r["impl"])  # noqa: E731
        keep = {key(r): r for r in db["rows"]}
        for r in rows:
            if r["ttft"] and not r["problems"]:
                keep[key(r)] = r
        db["rows"] = sorted(keep.values(), key=key)
        db["updated"] = dt.datetime.now().isoformat(timespec="seconds")
        tmp = RESULTS.with_suffix(".tmp")
        tmp.write_text(json.dumps(db, indent=1) + "\n")
        os.replace(tmp, RESULTS)
    print(f"recorded {len(rows)} rows -> {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
