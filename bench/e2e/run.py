"""E2E benchmark orchestrator (bench/e2e/README.md; details doc "E2E Text Models results Dashboard": protocol per card).

    .venv/bin/python -m bench.e2e.run --model llama-3.1-8b-instruct --device mac-gpu [--engines lokinfer,llamacpp]
        [--scenarios chat-short,...] [--rounds 3] [--repeats 3] [--record] [--quick]

One worker process per engine (bench/e2e/workers/engines.json), alive only during its turn (never two big models in
memory). Per round the engine order rotates; each engine: load, identical-ids check (first round), warm-up (every
scenario once: engines that compile per shape must not pay it in the timed runs, then the shortest scenario until >= 3
requests and >= 1 s), then `repeats` timed runs per scenario. iPhone: lokinfer runs through LokiHost (GENERATE, device
stamps); a cool-down to thermal "nominal" (capped 280 s) before every engine block, the
thermal state recorded per timed run; lokinfer + lokinfer-megakernel: one block per round with both pipelines loaded,
every request an A/B pair (run_paired_block). Mac: a die-temperature cool-down before every engine
block (scripts/mac_wait_cool.py); --record needs rounds = a multiple of the engine count (balanced rotation); the whole
session holds the macbench lock.
Raw records: perf/e2e-raw/<session>.jsonl; with --record the aggregated rows go to perf/e2e-results.json.
"""
from __future__ import annotations

import argparse
import contextlib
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
RESULTS_DEFAULT = RESULTS
# live streaming profiles (bench/e2e/live.py = run.py --live): their own file, never on the ranked results page
LIVE_RESULTS = ROOT / "perf" / "e2e-live.json"
DEVICE_NAMES = {"mac-gpu": "Mac GPU", "iphone-gpu": "iPhone GPU"}
MODEL_NAMES = {"llama-3.1-8b-instruct": "Llama-3.1-8B-Instruct f16", "llama-3.2-1b-instruct": "Llama-3.2-1B-Instruct f16",
               "qwen3-asr-1.7b": "Qwen3-ASR-1.7B f16", "gemma-4-31b-it-qat-q4_0": "Gemma-4-31B-it QAT Q4_0",
               "qwen3.8-27b-q5_k_m": "Qwen3.8-27B UD-Q5_K_M",
               "gemma-4-26b-a4b-it-qat-q4_0": "Gemma-4-26B-A4B-it QAT Q4_0",
               "mn5": "NemoChonk-Nano-95B-A7B MXFP4 (experts from SSD)"}
# the decode megakernel engine (experimental): a session with it records every row under "<model name> MegaKernel" (its
# own card next to lokinfer's per-op graph measured in the same session); its output ids must equal lokinfer's
MK_ENGINE, MK_CARD = "lokinfer-megakernel", " MegaKernel"
THERMAL_ORDER = ["nominal", "fair", "serious", "critical", "unknown"]  # ProcessInfo.ThermalState, worst last
# on that card lokinfer's per-op graph is the reference (e2e.html counts impls starting with "lokinfer" as ours)
MK_GRAPH_IMPL = "per-op-graph"
NEAR_TIE = 0.05  # audio scenarios: ids equal to the reference's or first differing at a reference near-tie (S5 rule)

from bench.e2e.footprint import PeakSampler  # noqa: E402
from bench.e2e import package as P  # noqa: E402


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
    """lokinfer on the iPhone: the whole pipeline in LokiHost (LOAD_PIPELINE + GENERATE); every stamp is the device's.
    folder_suffix "-mk" = engine lokinfer-megakernel: the model folder whose decode graph is the 1B decode megakernel
    (models/llama3/export_text.py --megakernel; experimental, docs/megakernels/)."""

    def __init__(self, dev, name: str = "lokinfer", folder_suffix: str = ""):
        self.dev, self.pid, self.name, self.suffix = dev, None, name, folder_suffix

    def call(self, **q) -> dict:
        cmd = q["cmd"]
        if cmd == "load":
            k = q.get("knobs", {})
            t0 = time.perf_counter()
            self.pid, ms = self.dev.load_pipeline(Path.home() / ".cache" / "lokinfer" / "models" / (q["model"] + self.suffix),
                                                  ctx_size=int(k.get("ctx_size", 0)),
                                                  pipeline_depth=int(k.get("pipeline_depth", 1)),
                                                  settings=k.get("settings"))
            return {"ok": True, "engine": self.name, "version": _git_version(), "knobs": k, "load_ms": ms,
                    "total_ms": (time.perf_counter() - t0) * 1e3}
        if cmd == "ids" and q.get("audio"):
            r = self.dev.generate(self.pid, messages=q["messages"], audio=[(_pcm(q["audio"]), 16000, 1)],
                                  assistant_prefix=q.get("assistant_prefix", ""), max_output_tokens=0, reset=True,
                                  keep_cache=False, media_cache=False)
            return {"ids": r["prompt_ids"]}
        if cmd == "run" and q.get("audio"):  # the PCM blob is stored on the device first (untimed: put_blob)
            r = self.dev.generate(self.pid, messages=q["messages"], audio=[(_pcm(q["audio"]), 16000, 1)],
                                  assistant_prefix=q.get("assistant_prefix", ""), max_output_tokens=int(q["max_new"]),
                                  reset=True, keep_cache=False, media_cache=False)
            st, t = r["stats"], r["stamps_ns"]
            return {"t_submit": t["submit"], "t_first_emit": t["first_emit"], "t_last_emit": t["last_emit"],
                    "t_done": t["done"], "stages": {k: t[k] for k in ("features", "encoded", "prefill_done",
                                                                       "first_token")},
                    "n_out": st["output_tokens"], "output_ids": r["output_ids"], "cached_tokens": st["cached_tokens"],
                    "prefilled_tokens": st["prefilled_tokens"], "text": r["output"], "language": r["language"],
                    "finish": r["finish"]}
        if cmd == "live":  # S8 live scenarios on the device: STT_STREAM paces the PCM there (device timings)
            speed = float(q.get("speed", 1.0))
            r = self.dev.stt_stream(self.pid, _pcm(q["audio"]), speed=speed, block_ms=float(q.get("block_ms", 100)),
                                    chunk_s=float(q["chunk_s"]), unfixed_chunks=int(q["unfixed_chunks"]),
                                    unfixed_tokens=int(q["unfixed_tokens"]), language=q.get("language") or "auto",
                                    context=q.get("context", ""), max_new_tokens=int(q.get("max_new", 4096)),
                                    keep_token_ids=True, incremental_mel=bool(q.get("incremental_mel", True)),
                                    window_reuse=bool(q.get("window_reuse", True)))
            for u in r["updates"]:
                u["ids"] = u.pop("tokens", [])
            # the last block's due time = the end of the audio (paced); unpaced: when the last block was pushed
            end = r["audio_ms"] / speed if speed > 0 else r["updates"][-1]["arrived_ms"]
            return {"updates": r["updates"], "text": r["text"], "language": r["language"], "audio_end_ms": end}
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


_PCM_CACHE = {}


def _pcm(path):
    if path not in _PCM_CACHE:
        import numpy as np
        _PCM_CACHE.clear()
        _PCM_CACHE[path] = np.fromfile(path, "<f4")
    return _PCM_CACHE[path]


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


def start_worker(engine: str, device: str, dev=None, model: str | None = None):
    if device == "iphone-gpu":
        if engine == "lokinfer-megakernel":  # experimental (docs/megakernels/): its own card, see MK_ENGINE
            return DeviceLokinfer(dev, engine, "-mk")
        if engine != "lokinfer":
            raise RuntimeError(f"{engine}: iPhone baselines run in their harness apps (not wired into run.py yet)")
        return DeviceLokinfer(dev)
    reg = engines_registry()[engine]
    cmd = [c.replace("{python}", sys.executable) for c in reg["cmd"]]
    env = {**reg.get("env", {}), **reg.get("env_by_model", {}).get(model or "", {})}
    return ProcWorker(engine, cmd, env)


def audio_problems(s: dict, r: dict) -> tuple[list[str], int | None]:
    """Audio scenario gates on one timed run (shared with iphone_baselines.py): output ids equal to the reference's or
    first different at a reference near-tie (S5 rule); cold = no cached tokens. -> (problems, first divergence)."""
    problems = []
    ids, gold, m = r["output_ids"], s["ref_output_ids"], s["ref_margins"]
    div = None
    if ids != gold:
        div = next((k for k, (x, y) in enumerate(zip(ids, gold)) if x != y), min(len(ids), len(gold)))
        if not (div < len(m) and m[div] < NEAR_TIE):
            problems.append(f"ids diverge from the reference at {div} (margin "
                            f"{m[div] if div < len(m) else 'n/a'} >= {NEAR_TIE})")
    if r.get("cached_tokens"):
        problems.append(f"cold run reused {r['cached_tokens']} cached tokens")
    if not r.get("t_first_emit"):
        problems.append("no non-empty text emitted")
    return problems, div


def live_problems(s: dict, r: dict) -> tuple[list[str], int | None]:
    """Live scenario gates (S8): the update count and, per update, the fed-back prefix, the prompt ids and the output
    ids (near-tie rule) equal to the S1 trace; after a near-tie divergence the later updates depend on the tied token
    and are not compared. -> (problems, index of the first update that diverged at a near-tie)."""
    import hashlib
    problems, ref = [], s["ref_updates"]
    ups = r.get("updates") or []
    if len(ups) != len(ref):
        return [f"{len(ups)} updates, the trace has {len(ref)}"], None
    for i, (u, g) in enumerate(zip(ups, ref)):
        if (u["samples"], u["final"]) != (g["samples"], g["final"]):
            return [f"update {i}: audio {u['samples']} / final {u['final']} differ from the trace"], None
        if u["prefix"] != g["prefix"]:
            return [f"update {i}: fed-back prefix differs from the trace"], None
        if hashlib.sha256(json.dumps(u["prompt_ids"]).encode()).hexdigest() != g["prompt_ids_sha256"]:
            return [f"update {i}: prompt ids differ from the trace ({len(u['prompt_ids'])} vs {g['isl']})"], None
        if u["ids"] != g["ids"]:
            k = next((j for j, (x, y) in enumerate(zip(u["ids"], g["ids"])) if x != y), min(len(u["ids"]), len(g["ids"])))
            if not (k < len(g["margins"]) and g["margins"][k] < NEAR_TIE):
                problems.append(f"update {i}: ids diverge at {k} (margin {g['margins'][k] if k < len(g['margins']) else 'n/a'})")
            return problems, i
    if not r.get("text"):
        problems.append("empty final text")
    return problems, None


def live_metrics(s: dict, r: dict) -> dict:
    """Per run: update latency p50 / p90 / max (device ms of one update: chunk in -> text out), the real-time margin
    (max update / chunk duration: < 1 keeps up), the worst lag (update end - arrival of its audio) and the
    finalization latency (end of the audio -> final text)."""
    ms = sorted(u["ms"] for u in r["updates"])
    q = lambda p: ms[min(len(ms) - 1, int(p * (len(ms) - 1) + 0.5))]  # noqa: E731
    fin = [u for u in r["updates"] if u["final"]]
    return {"update_p50": q(0.5), "update_p90": q(0.9), "update_max": ms[-1],
            "rt_margin": ms[-1] / (s["chunk_s"] * 1000.0),
            "lag_max": max(max(0.0, u["done_ms"] - u["arrived_ms"]) for u in r["updates"]),
            "finalize": (fin[-1]["done_ms"] - r["audio_end_ms"]) if fin else r["updates"][-1]["done_ms"] - r["audio_end_ms"]}


def audio_metrics(s: dict, r: dict):
    """-> (ttft_ms, tpot_ms, final_ms, rtfx, stages_ms) from a run reply's device stamps (shared with the iPhone)."""
    t0 = r["t_submit"]
    ttft = (r["t_first_emit"] - t0) / 1e6 if r.get("t_first_emit") else None
    tpot = ((r["t_last_emit"] - r["t_first_emit"]) / 1e6 / (r["n_out"] - 1)
            if r["n_out"] > 1 and r.get("t_first_emit") else None)
    final = (r.get("t_done") or r["t_last_emit"]) - t0
    final = final / 1e6 if final > 0 else None
    rtfx = s["seconds"] * 1000.0 / final if final else None
    st = r.get("stages") or {}
    stages = {}
    if st.get("features") and st.get("encoded") and st.get("prefill_done"):
        stages = {"front_end": (st["features"] - t0) / 1e6, "encoder": (st["encoded"] - st["features"]) / 1e6,
                  "prefill": (st["prefill_done"] - st["encoded"]) / 1e6}
    return ttft, tpot, final, rtfx, stages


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
    ap.add_argument("--paired", action="store_true",
                    help="Mac: every engine loaded at once, each timed request rotated across them (run_paired_block; "
                         "small models only: lokinfer-server S4, server engines whose state drifts between blocks)")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--live", action="store_true", help="live streaming scenarios only (profiling; --record writes "
                    "perf/e2e-live.json, not the results page). Use bench/e2e/live.py")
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
    if "lokinfer" in engines and a.device == "mac-gpu":
        P.reexport(a.model)  # the package freezes the runtime options of its export time (bench/e2e/package.py)
    scen = [s for s in S.load(a.model) if (not a.scenarios or s["id"] in a.scenarios.split(","))
            and (s["devices"] == "all" or a.device in s["devices"]) and (s.get("kind") == "live") == a.live]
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


PAUSABLE = ("mediaanalysisd", "photoanalysisd", "spotlightknowledged.updater")
# the user's background ML: Photos analysis + the Spotlight knowledge indexer (2026-12-19: ~150 % CPU in the middle of
# a Gemma 31B session; docs/benchmarking.md "is the machine healthy?"): GPU / CPU contention for Mac timing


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
    mk_ids = {}   # scenario -> the megakernel engine's output ids of every timed run (checked against ref_ids)
    t_start = time.time()
    audio = any(s.get("kind") in ("audio", "live") for s in scen)
    if audio:
        for s in scen:
            from bench.e2e import scenarios as S
            s["_audio_path"] = str(S.audio_file(a.model, s))
            for st in s.get("steps", []):  # dictation-growing: one cached f32 file per prefix
                st["_audio_path"] = str(S.audio_file(a.model, {"id": s["id"], "audio": s["audio"], **st}))

    bad_audio_ids = {}

    def live_block(w, eng, rnd, info, lscen):
        """Live scenarios (S8): the clip pushed at 1x through the engine's streaming API, gated update by update."""
        for s in lscen:
            reps = a.repeats if s["seconds"] <= 60 else 1
            for rep in range(reps):
                r = w.call(cmd="live", audio=s["_audio_path"], chunk_s=s["chunk_s"], unfixed_chunks=s["unfixed_chunks"],
                           unfixed_tokens=s["unfixed_tokens"], language=s["language"], context=s["context"],
                           max_new=s["max_new"], block_ms=s["block_ms"], speed=1.0, **live_opts)
                d = data.setdefault((eng, s["id"]), {k: [[] for _ in range(a.rounds)] for k in
                                                     ("ttft", "tpot", "final", "update_p90", "update_max", "rt_margin",
                                                      "lag_max")} | {"problems": [], "div": []})
                if "error" in r:
                    d["problems"].append(f"no live API: {r['error'][:80]}")
                    print(f"  {eng} {s['id']}: no live run ({r['error'][:80]})", flush=True)
                    return
                problems, div = live_problems(s, r)
                lm = live_metrics(s, r) if r.get("updates") else {}
                raw.write(json.dumps({"session": session, "model": a.model, "device": a.device, "engine": eng,
                                      "version": info.get("version"), "scenario": s["id"], "round": rnd, "rep": rep,
                                      "kind": "live", **lm, "first_divergence": div, "problems": problems,
                                      "text": r.get("text"),
                                      "updates": [{k: u[k] for k in ("samples", "final", "ms", "mel_ms", "windows",
                                                                     "encoded_windows", "cached_tokens", "arrived_ms",
                                                                     "done_ms")} for u in r.get("updates", [])]}) + "\n")
                raw.flush()
                if problems:
                    d["problems"] += problems
                    print(f"  {eng} {s['id']}: REJECTED ({'; '.join(problems)})", flush=True)
                    continue
                # chart fields: "ttft" = median update latency, "final" = finalization latency
                d["ttft"][rnd].append(lm["update_p50"])
                d["final"][rnd].append(lm["finalize"])
                for k in ("update_p90", "update_max", "rt_margin", "lag_max"):
                    d[k][rnd].append(lm[k])
                d["div"].append(div)
            dd = data.get((eng, s["id"]))
            if dd and dd["ttft"][rnd]:
                print(f"  {eng:10s} {s['id']:14s} update p50 {statistics.median(dd['ttft'][rnd]):7.1f} ms  "
                      f"max {max(dd['update_max'][rnd]):7.1f} ms  margin {max(dd['rt_margin'][rnd]):.2f}  "
                      f"finalize {statistics.median(dd['final'][rnd]):7.1f} ms", flush=True)

    def audio_block(w, eng, rnd, info):
        """Audio scenarios (S7): cold requests to EOS, ids checked against the reference (near-tie rule)."""
        lscen = [s for s in scen if s.get("kind") == "live"]
        if lscen:
            live_block(w, eng, rnd, info, lscen)
        offline = [s for s in scen if s.get("kind") != "live"]
        if not offline:
            return
        audio_offline(w, eng, rnd, info, offline)

    def audio_offline(w, eng, rnd, info, scen):
        def run(s, max_new=None):
            return w.call(cmd="run", audio=s["_audio_path"], messages=s["messages"],
                          assistant_prefix=s["assistant_prefix"], max_new=max_new or s["max_new"], cold=True)

        def steps_of(s):  # a growing scenario's steps as full requests; a plain scenario is its own one step
            return [{**s, **st} for st in s["steps"]] if s.get("steps") else [s]
        if rnd == 0:  # assertion 1: identical prompt ids (template + audio placeholders expanded)
            for s in scen:
                for q in steps_of(s):
                    ids = w.call(cmd="ids", audio=q["_audio_path"], messages=q["messages"],
                                 assistant_prefix=q["assistant_prefix"])["ids"]
                    if ids != q["prompt_ids"]:
                        k = next((i for i, (x, y) in enumerate(zip(ids, q["prompt_ids"])) if x != y),
                                 min(len(ids), len(q["prompt_ids"])))
                        bad_audio_ids[(eng, s["id"])] = (f"prompt ids differ from the scenario at {q['seconds']} s "
                                                         f"({len(ids)} vs {len(q['prompt_ids'])} tokens, first at {k})")
                        print(f"  {eng} {s['id']}: {bad_audio_ids[(eng, s['id'])]} -> not timed", flush=True)
                        break
        todo = [s for s in scen if (eng, s["id"]) not in bad_audio_ids]
        for s in scen:  # a scenario with other prompt ids is a different request: listed, never timed
            if (eng, s["id"]) in bad_audio_ids:
                d = data.setdefault((eng, s["id"]), {k: [[] for _ in range(a.rounds)] for k in
                                                     ("ttft", "tpot", "final", "rtfx", "front_end", "encoder", "prefill")}
                                     | {"problems": [], "div": []})
                if bad_audio_ids[(eng, s["id"])] not in d["problems"]:
                    d["problems"].append(bad_audio_ids[(eng, s["id"])])
        if not todo:
            return
        warm_t0, n_warm = time.perf_counter(), 0
        for s in todo:  # every shape once (short output)
            for q in steps_of(s):
                run(q, 8)
                n_warm += 1
        short = min(todo, key=lambda s: s["seconds"])
        warm_new = 64 if short["seconds"] > 60 else None  # long cards: full prefill, short decode (2026-12-10: two full
        while n_warm < 3 or time.perf_counter() - warm_t0 < 1.0:  # 20-min decodes per round only heated the Mac)
            run(short, warm_new)
            n_warm += 1
        for s in todo:
            reps = a.repeats if s["seconds"] <= 300 else 1
            for rep in range(reps):
                pi0 = pageins_mb()
                per = []  # (step, reply): growing scenarios send every prefix back to back, cold, in order
                with PeakSampler(w.p.pid) if isinstance(w, ProcWorker) else contextlib.nullcontext() as ps:
                    for q in steps_of(s):
                        per.append((q, run(q)))
                pi1 = pageins_mb()
                q, r = per[-1]
                peak_mb = ps.peak_mb if ps else max((x.get("peak_footprint_mb") or 0 for _, x in per), default=None)
                peak_res = ps.peak_resident_mb if ps else max((x.get("peak_resident_mb") or 0 for _, x in per),
                                                              default=None)
                problems, div, sm = [], None, []
                for q, x in per:
                    pq, dq = audio_problems(q, x)
                    problems += [f"{q['seconds']} s: {m}" for m in pq] if s.get("steps") else pq
                    div = dq if div is None else div
                    sm.append(audio_metrics(q, x))
                ttft, tpot, final, rtfx, stages = sm[-1]
                if s.get("steps"):  # card: median step TTFT / TPOT; time to final and RTFx of the last (whole) step
                    ttft = statistics.median([m[0] for m in sm if m[0] is not None]) if all(m[0] for m in sm) else None
                    tps = [m[1] for m in sm if m[1] is not None]
                    tpot = statistics.median(tps) if tps else None
                rec = {"session": session, "model": a.model, "device": a.device, "engine": eng,
                       "version": info.get("version"), "scenario": s["id"], "round": rnd, "rep": rep,
                       "ttft_ms": ttft, "tpot_ms": tpot, "final_ms": final, "rtfx": rtfx, "stages_ms": stages,
                       "n_out": r["n_out"], "first_divergence": div, "problems": problems,
                       "text": r.get("text"), "peak_footprint_mb": peak_mb,
                       "peak_resident_mb": peak_res,
                       "pagein_mb": round(pi1 - pi0, 1) if pi0 is not None and pi1 is not None else None,
                       **({"steps": [{"seconds": q["seconds"], "ttft_ms": m[0], "tpot_ms": m[1], "final_ms": m[2],
                                      "n_out": x["n_out"]} for (q, x), m in zip(per, sm)]} if s.get("steps") else {})}
                raw.write(json.dumps(rec) + "\n")
                raw.flush()
                d = data.setdefault((eng, s["id"]), {k: [[] for _ in range(a.rounds)] for k in
                                                     ("ttft", "tpot", "final", "rtfx", "front_end", "encoder", "prefill")}
                                     | {"problems": [], "div": []})
                if problems:
                    d["problems"] += problems
                    print(f"  {eng} {s['id']}: REJECTED ({'; '.join(problems)})", flush=True)
                    continue
                for k, v in (("ttft", ttft), ("tpot", tpot), ("final", final), ("rtfx", rtfx), *stages.items()):
                    if v is not None:
                        d[k][rnd].append(v)
                if peak_mb is not None:
                    d.setdefault("mem", []).append(peak_mb)
                if peak_res is not None:
                    d.setdefault("res", []).append(peak_res)
                d["div"].append(div)
            dd = data.get((eng, s["id"]))
            if dd and dd["final"][rnd]:
                print(f"  {eng:10s} {s['id']:14s} TTFT {statistics.median(dd['ttft'][rnd]):8.1f} ms  "
                      f"TPOT {statistics.median(dd['tpot'][rnd]) if dd['tpot'][rnd] else float('nan'):6.2f} ms  "
                      f"final {statistics.median(dd['final'][rnd]):8.1f} ms  "
                      f"RTFx {statistics.median(dd['rtfx'][rnd]):6.1f}", flush=True)

    live_opts: dict = {}  # S8 lever arms: incremental_mel / window_reuse for the live calls (--lk-settings stream.*)

    def timed_run(w, eng, info, s, rnd, rep):
        """One timed request of scenario s (assertions, ids vs lokinfer's, thermal state, raw record, data)."""
        warm = s["id"] == "multiturn-warm"
        if warm:
            w.call(cmd="prime", messages=s["messages"][:-1], kwargs=s["kwargs"])
        th = dev.state().get("thermal") if a.device == "iphone-gpu" and isinstance(w, DeviceLokinfer) else None
        pi0 = pageins_mb()
        r = w.call(cmd="run", messages=s["messages"], kwargs=s["kwargs"], osl=s["osl"], cold=not warm)
        pi1 = pageins_mb()
        pagein = round(pi1 - pi0, 1) if pi0 is not None and pi1 is not None else None
        problems = []
        if r["n_out"] != s["osl"]:
            problems.append(f"n_out {r['n_out']} != OSL {s['osl']}")
        if r.get("resent"):  # an HTTP engine resent the request (the first copy may still run on the server)
            problems.append("request resent after a dead kept-alive connection")
        if not warm and r.get("cached_tokens"):
            problems.append(f"cold run reused {r['cached_tokens']} cached tokens")
        if warm and r.get("cached_tokens") is not None and r["cached_tokens"] < s["expected_cached"] - 4:
            problems.append(f"warm run cached {r['cached_tokens']} < {s['expected_cached']}")
        if eng == "lokinfer":
            ref_ids.setdefault(s["id"], r["output_ids"])
        if eng == MK_ENGINE:
            mk_ids.setdefault(s["id"], []).append(r["output_ids"])
        ref = ref_ids.get(s["id"])
        div = None
        if ref is not None and eng != "lokinfer" and r.get("output_ids") is not None:  # http-mlx: no output ids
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
               "pagein_mb": pagein, "state": {"thermal": th} if th else None}
        raw.write(json.dumps(rec) + "\n")
        raw.flush()
        d = data.setdefault((eng, s["id"]), {"ttft": [[] for _ in range(a.rounds)],
                                             "tpot": [[] for _ in range(a.rounds)],
                                             "problems": [], "div": []})
        if th:
            d.setdefault("thermal", []).append(th)
        if problems:
            d["problems"] += problems
            print(f"  {eng} {s['id']}: REJECTED ({'; '.join(problems)})", flush=True)
            return
        d["ttft"][rnd].append(ttft)
        d["tpot"][rnd].append(tpot)
        d["div"].append(div)

    def print_scenario(eng, s, rnd):
        dd = data.get((eng, s["id"]))
        if dd and dd["ttft"][rnd]:
            print(f"  {eng:10s} {s['id']:15s} TTFT {statistics.median(dd['ttft'][rnd]):8.1f} ms  "
                  f"TPOT {statistics.median(dd['tpot'][rnd]):7.2f} ms", flush=True)

    def prepare(w, eng, rnd):
        """Load + (round 0) identical-ids assertion + warm-up; returns the load info (None: audio block done)."""
        kn = knobs_for(eng, a.model, a.device)
        if eng == "lokinfer" and a.lk_settings:  # A/B arms (2026-11-30: were parsed but never applied)
            arm = dict(kv.split("=", 1) for kv in a.lk_settings.split(",") if kv)
            # S8 lever arms (2026-12-09): bench-level keys, not model settings: pipeline_depth = the load knob,
            # stream.* = StreamingTranscriber options of the live calls
            if "pipeline_depth" in arm:
                kn = {**kn, "pipeline_depth": int(arm.pop("pipeline_depth"))}
            live_opts.update({k[len("stream."):]: arm.pop(k) not in ("0", "false", "off")
                              for k in [k for k in arm if k.startswith("stream.")]})
            kn = {**kn, "settings": {**kn.get("settings", {}), **arm}}
        info = w.call(cmd="load", model=a.model, knobs=kn)
        meta[eng] = info
        print(f"[round {rnd + 1}/{a.rounds}] {eng} {info.get('version')} loaded "
              f"({info.get('load_ms', 0):.0f} ms) knobs {kn}", flush=True)
        if audio:
            audio_block(w, eng, rnd, info)
            return None
        if rnd == 0:  # assertion 1: identical input ids
            for s in scen:
                ids = w.call(cmd="ids", messages=s["messages"], kwargs=s["kwargs"])["ids"]
                if ids is None:  # a server that exposes no prompt ids (http-mlx: mlx_lm.server)
                    print(f"  {eng} {s['id']}: prompt ids not exposed (gate skipped)", flush=True)
                    continue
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
        return info

    def run_engine_block(eng, rnd, attempt):
        w = start_worker(eng, a.device, dev, a.model)
        try:
            info = prepare(w, eng, rnd)
            if info is None:
                return
            for s in scen:
                for rep in range(a.repeats):
                    timed_run(w, eng, info, s, rnd, rep)
                print_scenario(eng, s, rnd)
        finally:
            w.close()

    def run_paired_block(rnd, attempt):
        """Paired blocks (automatic for lokinfer + the megakernel on the iPhone; 2026-12-14, K5 megakernel vs graph, ~0.5 % apart): both LokiHost pipelines loaded at once (same
        blob files, mmapped: no second weight copy) and every timed request run as an A/B pair, the pair order
        alternating per repeat and per round, so both engines see the same heat (one block per engine let the
        second block run throttled: identical prefill 13-57 % slower, TPOT up to +40 %)."""
        ws = {eng: start_worker(eng, a.device, dev, a.model) for eng in engines}
        try:
            infos = {eng: prepare(ws[eng], eng, rnd) for eng in engines}
            for s in scen:
                for rep in range(a.repeats):
                    k = (rnd + rep) % len(engines)
                    for eng in engines[k:] + engines[:k]:
                        timed_run(ws[eng], eng, infos[eng], s, rnd, rep)
                for eng in engines:
                    print_scenario(eng, s, rnd)
        finally:
            for w in ws.values():
                w.close()

    paired = (a.device == "iphone-gpu" and sorted(engines) == sorted(["lokinfer", MK_ENGINE]) and not audio) or a.paired
    with open(raw_path, "a") as raw:
        for rnd in range(a.rounds):
            order = engines[rnd % len(engines):] + engines[:rnd % len(engines)]
            if paired:
                order = ["+".join(engines)]  # one block per round: both engines, A/B per request (run_paired_block)
            for eng in order:
                if a.device == "mac-gpu":  # every engine block starts cool (no engine inherits another's heat)
                    subprocess.run([sys.executable, str(ROOT / "scripts" / "mac_wait_cool.py")])
                if a.device == "iphone-gpu":
                    # before EACH engine block, as bench/e2e/iphone_baselines.py does (2026-12-14: one wait per round
                    # let the round's second engine run throttled: identical prefill 13-57 % slower, K5 megakernel)
                    # the script's own deadline ends the wait cleanly; `timeout 300` is only the backstop. 2026-12-14:
                    # a wait killed by it took LokiHost down (console log: "App terminated due to signal 15": timeout
                    # signals the process group, incl. the devicectl --console session that keeps the host alive);
                    # 240 s leaves room for the 30 s poll sleep after the last deadline check (280 s did not)
                    subprocess.run(["timeout", "300", sys.executable, str(ROOT / "scripts" / "iphone_wait_nominal.py")],
                                   env={**os.environ, "LOKINFER_WAIT_MAX_S": "240"})
                    # the wait script talks to LokiHost itself, and the server keeps only the newest client: reconnect
                    try:
                        dev.reconnect(retries=20)
                    except Exception as e:  # noqa: BLE001
                        # 2026-12-14: the wait script was killed by its 300 s limit mid-poll and LokiHost refused every
                        # connection afterwards (the session then died here): relaunch the host as the engine retry does
                        print(f"  reconnect after the cool-down failed ({e}); relaunching LokiHost", flush=True)
                        subprocess.run([str(ROOT / "scripts" / "ios_deploy.sh")], cwd=ROOT,
                                       env={**os.environ, "LOKINFER_DEPLOY_FAST": "1", "LOKINFER_PHONE_LOCK_HELD": "1"})
                        dev.reconnect()
                for attempt in range(3):
                    try:
                        (run_paired_block(rnd, attempt) if paired else run_engine_block(eng, rnd, attempt))
                        break
                    except Exception as e:  # noqa: BLE001
                        if a.device != "iphone-gpu" or attempt == 2 or "connection" not in str(e).lower():
                            raise
                        print(f"  {eng}: {e}; relaunching LokiHost and redoing this block", flush=True)
                        for (e, _), d in data.items():  # drop this engine's partial round (paired: both engines')
                            if e == eng or (paired and e in engines):
                                d["ttft"][rnd].clear()
                                d["tpot"][rnd].clear()
                                for k in ("final", "rtfx", "front_end", "encoder", "prefill"):
                                    if k in d:
                                        d[k][rnd].clear()
                        subprocess.run([str(ROOT / "scripts" / "ios_deploy.sh")], cwd=ROOT,
                                       env={**os.environ, "LOKINFER_DEPLOY_FAST": "1", "LOKINFER_PHONE_LOCK_HELD": "1"})
                        dev.reconnect()
    print(f"session {session}: {time.time() - t_start:.0f} s; raw {raw_path.relative_to(ROOT)}")
    card = MODEL_NAMES.get(a.model, a.model) + (MK_CARD if MK_ENGINE in engines else "")
    if MK_ENGINE in engines:  # the megakernel is bit for bit the per-op decode: every output id must match
        for sid, ids in mk_ids.items():
            ref = ref_ids.get(sid)
            bad = [i for i, x in enumerate(ids) if ref is None or x != ref]
            if bad:
                (data[(MK_ENGINE, sid)]["problems"]).append(
                    "no lokinfer reference ids" if ref is None else f"{len(bad)} runs' ids differ from lokinfer's")
    rows = []
    for (eng, sid), d in data.items():
        s = next(x for x in scen if x["id"] == sid)
        row = {"section": "e2e", "model": card, "model_id": a.model,
               "device": DEVICE_NAMES[a.device], "case": sid,
               "impl": MK_GRAPH_IMPL if MK_ENGINE in engines and eng == "lokinfer" else eng, "unit": "ms",
               "ttft": summarize(d["ttft"]), "tpot": summarize(d["tpot"]), "isl": s["isl"], "osl": s["osl"],
               **({"kind": "live", "model": MODEL_NAMES.get(a.model, a.model) + " (live)",
                   "audio_seconds": s["seconds"], "chunk_s": s["chunk_s"], "finalize": summarize(d["final"]),
                   
                   **{k: summarize(d[k]) for k in ("update_p90", "update_max", "rt_margin", "lag_max")}}
                  if s.get("kind") == "live" else {}),
               **({"kind": "audio", "audio_seconds": s["seconds"],
                   "rtfx": summarize(d["rtfx"]),
                   "stages_ms": {k: statistics.median([x for v in d[k] for x in v]) for k in ("front_end", "encoder", "prefill")
                                 if any(d[k])},
                   # max over the timed runs of the worker tree's sampled phys_footprint (incl. GPU memory; footprint.py)
                   "peak_footprint_mb": max(d["mem"]) if d.get("mem") else None,
                   "peak_resident_mb": max(d["res"]) if d.get("res") else None} if s.get("kind") == "audio" else {}),
               **({"state": {"thermal": max(d["thermal"], key=THERMAL_ORDER.index)},
                   "thermal_mix": {t: d["thermal"].count(t) for t in THERMAL_ORDER if t in d["thermal"]}}
                  if d.get("thermal") else {}),
               "problems": sorted(set(d["problems"])), "first_divergence_index": min((x for x in d["div"] if x is not None), default=None),
               "engine_version": meta.get(eng, {}).get("version"), "knobs": meta.get(eng, {}).get("knobs"),
               "rounds": a.rounds, "repeats": a.repeats, "order": ("paired A/B per request, alternating" if paired else
                         "rotated" if a.device != "mac-gpu" else "rotated, cool-down per block"), "session": session,
               "measured_at": dt.datetime.now().isoformat(timespec="seconds"), "raw": str(raw_path.relative_to(ROOT))}
        rows.append(row)
        if row["ttft"]:
            print(f"{eng:10s} {sid:15s} TTFT {row['ttft']['value']:8.1f} ± {row['ttft']['spread']:.1f} ms   "
                  + (f"TPOT {row['tpot']['value']:7.2f} ± {row['tpot']['spread']:.2f} ms" if row["tpot"] else "")
                  + (f"   final {row['final']['value']:8.1f} ms" if row.get("final") else "")
                  + (f"  RTFx {row['rtfx']['value']:.1f}" if row.get("rtfx") else ""))
        else:
            print(f"{eng:10s} {sid:15s} REJECTED: {'; '.join(row['problems']) or 'no timed run'}")
    if a.record:
        record(rows, LIVE_RESULTS if a.live else RESULTS)


def record(rows: list[dict], path: Path = RESULTS) -> None:
    """Merge rows into perf/e2e-results.json, or perf/e2e-live.json for --live (same key replaces; the perfdb lock
    serializes writers)."""
    RESULTS = path  # noqa: N806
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
    if path == RESULTS_DEFAULT:  # the E2E page's data: refresh docs/results/e2e-results.md (bench/perfdb.py)
        from bench.perfdb import write_results_md

        write_results_md()


if __name__ == "__main__":
    main()
