"""iPhone E2E baselines driver (bench/e2e/README.md; details doc "E2E Text Models results Dashboard").

    .venv/bin/python -m bench.e2e.iphone_baselines --model llama-3.2-1b-instruct [--engines llamacpp,mlx-swift,lokinfer]
        [--scenarios chat-short,...] [--rounds 3] [--repeats 3] [--quick] [--record]

The baseline engines run ON THE PHONE in their own harness apps (`<baselines>/llamacpp-e2e-ios`,
`<baselines>/mlx-swift-e2e-ios`; same bundle id as LokiHost, installed over it per block). Each app reads a plan
(the scenarios with their messages, kwargs, OSL and expected prompt ids; knobs; repeats) and runs the same protocol
as run.py inside one launch: identical-ids check (assertion 1, untimed), warm-up (every scenario shape once at
OSL <= 8, multiturn-warm primed so its suffix-prefill shape is warmed too, then the shortest scenario until >= 3 requests and >= 1 s), then `repeats` timed requests per scenario
(multiturn-warm: an untimed prime of the conversation so far before each). Every stamp is the device's
(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)); records come back as `E2E {json}` console lines of the launch.
`lokinfer` in --engines runs through LokiHost (run.py's DeviceLokinfer) in the same rotation; its output ids are the
token-sanity reference (saved as perf/e2e-raw/<session>_..._ref.json; without lokinfer in the session the latest
ref file of the model is used).

Per card: rounds with rotated engine order; before each engine's block a cool-down to thermal nominal
(scripts/iphone_wait_nominal.py under `timeout 300`; it needs LokiHost, so a block starts with LokiHost installed);
the phone lock is held per block (released in between). At the end LokiHost is redeployed (LOKINFER_DEPLOY_FAST=1).
Raw records: perf/e2e-raw/<session>_<model>_iphone-gpu.jsonl (run.py's format + device state); console logs of every
launch next to it (<session>_<engine>_r<round>.log); --record merges the aggregated rows into perf/e2e-results.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import plistlib
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bench.e2e import run as R  # noqa: E402

RAW = R.RAW
DEVICE = "iphone-gpu"
LOCK = "/tmp/lokinfer-phone.lock"


def _held(path):  # an ancestor (scripts/lk-lock) holds it: flock from another fd would deadlock (2026-12-01)
    return os.path.realpath(path) in os.environ.get("LOKINFER_HELD_LOCKS", "").split(":")

# Harness apps under <baselines> (lk-config baselines_dir). files: phone path (under Documents/baselines/) -> local
# path (under <baselines>); model_arg: the app's model argument (relative to Documents/baselines/).
APPS = {
    "llamacpp": {
        "project": "llamacpp-e2e-ios", "app": "build/dd/Build/Products/Release-iphoneos/LlamaE2E.app",
        "flag": "--llama-e2e",
        "models": {"llama-3.2-1b-instruct": {
            "model_arg": "llama3", "model_file": "Llama-3.2-1B-Instruct-f16.gguf",
            "files": {"llama3/Llama-3.2-1B-Instruct-f16.gguf": "models/llama3/Llama-3.2-1B-Instruct-f16.gguf"}},
            "qwen3-asr-1.7b": {  # S7: libmtmd audio path in the harness (core/e2e_llama.cpp), F16 GGUF + F16 mmproj
                "model_arg": "qwen3asr", "model_file": "Qwen3-ASR-1.7B-F16.gguf",
                "mmproj_file": "mmproj-Qwen3-ASR-1.7B-F16.gguf",
                "files": {"qwen3asr/Qwen3-ASR-1.7B-F16.gguf": "models/qwen3-asr/Qwen3-ASR-1.7B-F16.gguf",
                          "qwen3asr/mmproj-Qwen3-ASR-1.7B-F16.gguf": "models/qwen3-asr/mmproj-Qwen3-ASR-1.7B-F16.gguf"}}},
        "knobs": {"n_gpu_layers": 999, "n_ctx": 8448, "n_batch": 2048, "n_ubatch": 512, "flash_attn": "on"},  # defaults; workers/llamacpp.knobs.json wins
    },
    "mlx-swift": {
        "project": "mlx-swift-e2e-ios", "app": "build/dd/Build/Products/Release-iphoneos/MlxE2E.app",
        "flag": "--mlx-e2e",
        "models": {"llama-3.2-1b-instruct": {
            "model_arg": "mlx-llama3-1b",
            "files": {f"mlx-llama3-1b/{f}": f"models/llama3/mlx-Llama-3.2-1B-Instruct-f16/{f}"
                      for f in ("config.json", "generation_config.json", "model.safetensors",
                                "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
                                "chat_template.jinja")}}},
        "knobs": {"prefill_step_size": 512, "prefill_chunking": "balanced"},
    },
    # transcribe.cpp (S7): <baselines>/transcribecpp-e2e-ios (core/e2e_transcribe.cpp = the Mac worker's transcribe_run
    # request in this plan protocol; static iOS libs of the same pinned, trace-patched checkout); its own F16 GGUF
    # (handy-computer/Qwen3-ASR-1.7B-gguf, the Mac rows' file, linked under <baselines>/models/qwen3-asr-transcribecpp).
    # Run it on the <= 17.6 s scenarios only (full-attention encoder: longer clips fail the ids gate on the Mac too).
    "transcribecpp": {
        "project": "transcribecpp-e2e-ios", "app": "build/dd/Build/Products/Release-iphoneos/TranscribeE2E.app",
        "flag": "--transcribe-e2e",
        "models": {"qwen3-asr-1.7b": {
            "model_arg": "qwen3asr-tcpp", "model_file": "Qwen3-ASR-1.7B-F16.gguf",
            "files": {"qwen3asr-tcpp/Qwen3-ASR-1.7B-F16.gguf": "models/qwen3-asr-transcribecpp/Qwen3-ASR-1.7B-F16.gguf"}}},
        "knobs": {},
    },
    # Audio models (Qwen3-ASR E2E plan S7): the harness <baselines>/qwen3asr-mlx-swift in --asr-e2e plan mode
    # (App/E2EWorker.swift: mlx-audio-swift's generateSingleChunk steps with stamps); f16 weights = lokinfer's values.
    "mlx-audio-swift": {
        "project": "qwen3asr-mlx-swift", "app": "build/dd/Build/Products/Release-iphoneos/MlxQwen3Asr.app",
        "flag": "--asr-e2e",
        "models": {"qwen3-asr-1.7b": {
            "model_arg": "qwen3asr-mlx", "model_file": "model.safetensors",
            "files": {f"qwen3asr-mlx/{f}": f"models/qwen3-asr-mlx-f16/{f}"
                      for f in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")}}},
        "knobs": {},
    },
}


def lk(key: str) -> str:
    return subprocess.run([str(ROOT / "scripts" / "lk-config"), key], capture_output=True, text=True,
                          check=True).stdout.strip()


def sha256(path: Path) -> str:
    """sha256 of a local file, cached by (path, size, mtime) in ~/.cache/lokinfer/e2e-sha256.json."""
    cache_p = Path.home() / ".cache" / "lokinfer" / "e2e-sha256.json"
    cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    st = path.stat()
    key = f"{path}:{st.st_size}:{int(st.st_mtime)}"
    if key not in cache:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while b := f.read(16 << 20):
                h.update(b)
        cache[key] = h.hexdigest()
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(json.dumps(cache, indent=1))
    return cache[key]


def engine_version(engine: str, base: Path) -> str:
    if engine == "llamacpp":
        pin = (base / "llama.cpp-e2e" / "LOKINFER_PIN.txt").read_text().split()
        return f"llama.cpp {pin[2]} ({pin[4][:8]})"  # "llama.cpp release bNNNNN commit <sha> ..."
    if engine == "transcribecpp":
        pin = (base / "transcribe.cpp" / "LOKINFER_PIN.txt").read_text().split()
        return f"transcribe.cpp {pin[3]} (lk-trace patch)"  # "transcribe.cpp main commit <sha> ..."
    if engine == "mlx-audio-swift":
        import re
        sha = re.search(r"\b[0-9a-f]{40}\b", (base / "mlx-audio-swift" / "LOKINFER_PIN.txt").read_text())
        return f"mlx-audio-swift {sha.group(0)[:7] if sha else '?'} (mlx-swift 0.33.0)"
    ws = base / APPS[engine]["project"] / "build" / "spm" / "workspace-state.json"
    deps = {d["packageRef"]["identity"]: d["state"].get("checkoutState", {}).get("version")
            for d in json.loads(ws.read_text())["object"]["dependencies"]}
    return (f"mlx-swift-lm {deps.get('mlx-swift-lm')} (mlx-swift {deps.get('mlx-swift')}, "
            f"swift-transformers {deps.get('swift-transformers')})")


class Phone:
    """devicectl helpers for the shared bundle id (one app on the phone at a time)."""

    def __init__(self):
        self.udid, self.bundle = lk("iphone_udid"), lk("ios_bundle_id")
        self.host_installed = False  # LokiHost (vs a baseline app) is the installed app

    def dc(self, *args, timeout=600, check=True) -> subprocess.CompletedProcess:
        return subprocess.run(["xcrun", "devicectl", *args], capture_output=True, text=True, timeout=timeout,
                              check=check)

    def files(self, sub: str) -> set[str]:
        r = self.dc("device", "info", "files", "--device", self.udid, "--domain-type", "appDataContainer",
                    "--domain-identifier", self.bundle, "--subdirectory", f"Documents/baselines/{sub}", check=False)
        return {ln.split()[0] for ln in r.stdout.splitlines() if ln.strip() and not ln.startswith(("Name", "-"))}

    def copy(self, src: Path, dst: str):
        self.dc("device", "copy", "to", "--device", self.udid, "--domain-type", "appDataContainer",
                "--domain-identifier", self.bundle, "--source", str(src), "--destination", f"Documents/baselines/{dst}",
                timeout=1800)

    def stop_host(self):
        subprocess.run([str(ROOT / "scripts" / "ios_stop_host.sh")], cwd=ROOT, check=False)

    def deploy_host(self):
        print("  deploying LokiHost (fast)", flush=True)
        env = {**os.environ, "LOKINFER_DEPLOY_FAST": "1", "LOKINFER_PHONE_LOCK_HELD": "1"}
        for attempt in range(4):  # 2026-11-29: "CoreDeviceService was unable to locate a device" (idle tunnel) once
            self.dc("device", "info", "details", "--device", self.udid, check=False)  # wakes the tunnel
            r = subprocess.run([str(ROOT / "scripts" / "ios_deploy.sh")], cwd=ROOT, env=env, capture_output=True,
                               text=True, timeout=900)
            if r.returncode == 0:
                break
            print(f"  ios_deploy.sh failed (attempt {attempt + 1}): {(r.stdout + r.stderr)[-300:]}", flush=True)
            time.sleep(10)
        else:
            raise RuntimeError(f"ios_deploy.sh failed: {r.stdout[-2000:]} {r.stderr[-2000:]}")
        self.host_installed = True

    def cool_down(self):
        if not self.host_installed:
            self.deploy_host()
        t0 = time.time()
        try:  # 2026-11-29: `timeout 300` alone once let it hang 43 min (launch failures): a hard cap here too
            subprocess.run(["timeout", "300", sys.executable, str(ROOT / "scripts" / "iphone_wait_nominal.py")],
                           cwd=ROOT, timeout=330, env={**os.environ, "LOKINFER_WAIT_MAX_S": "240"})  # clean exit before the cap (run.py note)
        except subprocess.TimeoutExpired:
            subprocess.run(["pkill", "-f", "iphone_wait_nominal.py"], check=False)
            print("  cool-down: capped at 330 s", flush=True)
        print(f"  cool-down {time.time() - t0:.0f} s", flush=True)

    def install(self, app: Path):
        self.stop_host()
        self.dc("device", "info", "details", "--device", self.udid, check=False)  # wakes an idle tunnel
        self.dc("device", "install", "app", "--device", self.udid, str(app))
        self.host_installed = False

    def stop_bundle(self):
        """SIGTERM the installed bundle's process (whichever harness app holds the bundle id now), if running."""
        with tempfile.TemporaryDirectory() as td:
            ja, jp = Path(td) / "a.json", Path(td) / "p.json"
            self.dc("device", "info", "apps", "--device", self.udid, "--bundle-id", self.bundle, "--json-output",
                    str(ja), check=False, timeout=120)
            self.dc("device", "info", "processes", "--device", self.udid, "--json-output", str(jp), check=False,
                    timeout=120)
            try:
                url = json.loads(ja.read_text())["result"]["apps"][0]["url"].removeprefix("file://").rstrip("/")
                procs = json.loads(jp.read_text())["result"]["runningProcesses"]
            except (OSError, KeyError, IndexError, ValueError):
                return
            for pr in procs:
                if str(pr.get("executable", "")).removeprefix("file://").startswith(url + "/"):
                    self.dc("device", "process", "signal", "--device", self.udid, "--pid", str(pr["processIdentifier"]),
                            "--signal", "SIGTERM", check=False, timeout=60)

    def launch(self, args: list[str], log: Path, timeout: float = 3600):
        """Run the installed app with --console; yields the parsed `E2E {json}` lines (the log keeps everything)."""
        cmd = ["xcrun", "devicectl", "device", "process", "launch", "--device", self.udid, "--console",
               "--terminate-existing", self.bundle, "--", *args]
        t_end = time.time() + timeout
        with open(log, "w") as lf:
          for attempt in range(3):
            # 2026-12-09: cold console launches failed CoreDeviceError 10002 "Invalid argument" 3 blocks in a row
            # (a record aborted); a plain launch (no --console) first is the known kick, then the console launch.
            if attempt:
                print(f"  console launch failed (10002); plain-launch kick, retry {attempt}", flush=True)
                self.dc("device", "process", "launch", "--device", self.udid, self.bundle, check=False, timeout=120)
                time.sleep(5)
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            events, cold = 0, False
            try:
                for line in p.stdout:
                    lf.write(line)
                    lf.flush()
                    cold |= "error 10002" in line
                    events += line.startswith("E2E ")
                    if line.startswith("E2E "):
                        try:
                            yield json.loads(line[4:])
                        except json.JSONDecodeError:  # another stream interleaved into the console line
                            yield {"type": "garbled"}
                    if time.time() > t_end:
                        raise TimeoutError(f"launch exceeded {timeout} s")
            finally:
                if p.poll() is None:
                    p.kill()
                p.wait()
            if not (cold and events == 0):
                return
          # 2026-12-09 11:05: every console launch failed 10002 and the last kick had plain-launched the app WITHOUT the
          # plan arguments: it idled on its home screen, app_block then waited up to 1 h for it to exit (a record
          # stalled 25 min). Stop the idle app and fail the block so the caller redoes it.
          self.stop_bundle()
          raise RuntimeError("console launch failed (CoreDeviceError 10002) on every attempt")


def copy_audio(phone: "Phone", scen: list[dict]):
    """Audio scenarios: their raw 16 kHz f32 PCM to Documents/baselines/e2e-audio/<sha>.f32 (once; read untimed)."""
    from bench.e2e import scenarios as S
    have = None
    for s in scen:
        if s.get("kind") != "audio":
            continue
        local = Path(s["_audio_path"])
        s["audio"] = f"e2e-audio/{local.name}"
        have = phone.files("e2e-audio") if have is None else have
        if local.name not in have:
            print(f"  copying {local.name} -> phone e2e-audio/", flush=True)
            phone.copy(local, s["audio"])
            have.add(local.name)


def plan_for(engine: str, model: str, scen: list[dict], repeats: int, knobs: dict, version: str,
             hash_weights: bool) -> dict:
    keep = ("id", "isl", "osl", "messages", "kwargs", "prompt_ids", "history_ids", "expected_cached",
            "audio", "assistant_prefix", "max_new", "seconds", "kind")  # audio: the phone path of its f32 PCM
    return {"engine": engine, "version": version, "model": model, "knobs": knobs, "repeats": repeats,
            "warmup": True, "check_ids": True, "hash_weights": hash_weights,
            "model_file": APPS[engine]["models"][model].get("model_file", ""),
            "mmproj_file": APPS[engine]["models"][model].get("mmproj_file", ""),
            "scenarios": [{k: s[k] for k in keep if k in s} for s in scen]}


def app_block(phone: Phone, engine: str, model: str, scen, repeats, base: Path, session: str, rnd: int,
              hash_weights: bool, overrides: dict | None = None):
    """Install + launch one baseline app; yields its E2E events (load, ids, warmup, run, done | error)."""
    a, m = APPS[engine], APPS[engine]["models"][model]
    knobs = {**a["knobs"], **R.knobs_for(engine, model, DEVICE), **(overrides or {})}
    version = engine_version(engine, base)
    phone.install(base / a["project"] / a["app"])
    for dst, src in m["files"].items():  # model files: copied once, they stay in the container
        sub, name = dst.rsplit("/", 1)
        if name not in phone.files(sub):
            print(f"  copying {src} -> phone {dst}", flush=True)
            phone.copy((base / src).resolve(), dst)  # a symlink (e.g. into the HF cache): copy its target
    copy_audio(phone, scen)
    plan = plan_for(engine, model, scen, repeats, knobs, version, hash_weights)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(plan, f)
    phone.copy(Path(f.name), f"e2e/{engine}.plan.json")
    os.unlink(f.name)
    # 2026-12-01: empty the previous run's output first. A failed launch ("Invalid argument") used to read back an OLD
    # <plan>.out.jsonl and yield its records as this block's (a re-record replayed earlier numbers in 9 s).
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        pass
    phone.copy(Path(f.name), f"e2e/{engine}.plan.json.out.jsonl")
    os.unlink(f.name)
    log = RAW / f"{session}_{engine}_r{rnd}.log"
    # The records come from the app's own file (<plan>.out.jsonl, the same lines as the console), read back after the
    # app exits: the console session can drop mid-run (CoreDevice "connection was invalidated") and another stream can
    # interleave into a console line (2026-11-29). The console is the live progress view and the log.
    n, done = 0, False
    for ev in phone.launch([a["flag"], f"e2e/{engine}.plan.json", m["model_arg"]], log):
        n += 1
        done |= ev.get("type") in ("done", "error")
        if ev.get("type") == "run":
            print(f"  ... {ev['scenario']} rep {ev['rep']}", flush=True)
    if not done:
        print(f"  console session ended early after {n} events; waiting for the app to finish", flush=True)
    exe = Path(a["app"]).stem
    t_end = time.time() + 3600
    while time.time() < t_end:
        r = phone.dc("device", "info", "processes", "--device", phone.udid, check=False, timeout=120)
        if r.returncode == 0 and f"{exe}.app/{exe}" not in r.stdout:
            break
        time.sleep(15)
    with tempfile.TemporaryDirectory() as td:
        local = Path(td) / "out.jsonl"
        phone.dc("device", "copy", "from", "--device", phone.udid, "--domain-type", "appDataContainer",
                 "--domain-identifier", phone.bundle, "--source", f"Documents/baselines/e2e/{engine}.plan.json.out.jsonl",
                 "--destination", str(local))
        lines = local.read_text().splitlines() if local.exists() else []
    if not lines:
        raise RuntimeError(f"{engine}: no records from the device (the launch failed: connection / launch error; "
                           f"{n} console events) -> redo the block")
    with open(log, "a") as lf:
        lf.write(f"# records read from the device file: {len(lines)} lines ({n} came through the console)\n")
        lf.writelines(f"E2E {ln}\n" for ln in lines)
    for ln in lines:
        yield json.loads(ln)


def lokinfer_block(phone: Phone, model: str, scen, repeats):
    """lokinfer through LokiHost (DeviceLokinfer), the same events as the apps."""
    from lokinfer.remote import RemoteDevice
    if not phone.host_installed:
        phone.deploy_host()
    # 180 s per socket wait (2026-12-01: a silently dropped USB tunnel left recv() blocked; a scenario takes <= ~25 s,
    # the cached model load a few s): the timeout raises and the block is redone
    try:
        dev = RemoteDevice.connect(f"{phone.udid}.coredevice.local", timeout=180.0, retries=6)
    except Exception as e:  # noqa: BLE001 - 2026-12-08: LokiHost got SIGTERM during a thermal cool-down (and its
        # watchdog stopped): nothing listened and the block waited. Redeploy the host once, then connect again.
        print(f"  LokiHost unreachable ({e}): redeploying", flush=True)
        phone.deploy_host()
        dev = RemoteDevice.connect(f"{phone.udid}.coredevice.local", timeout=180.0)
    w = R.DeviceLokinfer(dev)
    try:
        info = w.call(cmd="load", model=model, knobs=R.knobs_for("lokinfer", model, DEVICE))
        yield {"type": "load", **info}
        if any(s.get("kind") == "audio" for s in scen):
            yield from lokinfer_audio(w, dev, scen, repeats)
            return
        for s in scen:
            ids = w.call(cmd="ids", messages=s["messages"], kwargs=s["kwargs"])["ids"]
            yield {"type": "ids", "scenario": s["id"], "ok": ids == s["prompt_ids"], "n": len(ids)}
        w0, n = time.perf_counter(), 0
        for s in scen:  # the warm scenario warms its own shape: prime + the suffix prefill (as the apps do)
            warm = "history_ids" in s
            if warm:
                w.call(cmd="prime", messages=s["messages"][:-1], kwargs=s["kwargs"])
            yield {"type": "warmup", "scenario": s["id"], "rep": n,
                   **w.call(cmd="run", messages=s["messages"], kwargs=s["kwargs"], osl=min(s["osl"], 8), cold=not warm)}
            n += 1
        short = min(scen, key=lambda s: s["isl"] + s["osl"])
        while n < 3 or time.perf_counter() - w0 < 1.0:
            yield {"type": "warmup", "scenario": short["id"], "rep": n,
                   **w.call(cmd="run", messages=short["messages"], kwargs=short["kwargs"], osl=short["osl"], cold=True)}
            n += 1
        for s in scen:
            warm = "history_ids" in s
            for rep in range(repeats):
                if warm:
                    w.call(cmd="prime", messages=s["messages"][:-1], kwargs=s["kwargs"])
                r = w.call(cmd="run", messages=s["messages"], kwargs=s["kwargs"], osl=s["osl"], cold=not warm)
                yield {"type": "run", "scenario": s["id"], "rep": rep, "state": {"thermal": dev.state().get("thermal")},
                       **r}
        yield {"type": "done"}
    finally:  # a dead connection (USB link reset) must not turn the cleanup into the error
        for f in (w.close, dev.close):
            try:
                f()
            except Exception:  # noqa: BLE001
                pass


def lokinfer_audio(w, dev, scen, repeats):
    """Audio scenarios through LokiHost (GENERATE with the PCM blob): the apps' plan protocol."""
    def run(s, max_new):
        return w.call(cmd="run", audio=s["_audio_path"], messages=s["messages"], assistant_prefix=s["assistant_prefix"],
                      max_new=max_new, cold=True)
    for s in scen:
        ids = w.call(cmd="ids", audio=s["_audio_path"], messages=s["messages"], assistant_prefix=s["assistant_prefix"])["ids"]
        yield {"type": "ids", "scenario": s["id"], "ok": ids == s["prompt_ids"], "n": len(ids)}
    w0, n = time.perf_counter(), 0
    for s in scen:
        yield {"type": "warmup", "scenario": s["id"], "rep": n, **run(s, 8)}
        n += 1
    short = min(scen, key=lambda s: s["seconds"])
    while n < 3 or time.perf_counter() - w0 < 1.0:
        yield {"type": "warmup", "scenario": short["id"], "rep": n, **run(short, short["max_new"])}
        n += 1
    for s in scen:
        for rep in range(repeats if s["seconds"] <= 300 else 1):
            yield {"type": "run", "scenario": s["id"], "rep": rep, "state": {"thermal": dev.state().get("thermal")},
                   **run(s, s["max_new"])}
    yield {"type": "done"}


def latest_ref(model: str) -> dict:
    refs = sorted(RAW.glob(f"*_{model}_{DEVICE}_ref.json"))
    return json.loads(refs[-1].read_text()) if refs else {}


from lokinfer.remote import RemoteError  # noqa: E402


def main():
    from bench.e2e import scenarios as S
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--engines", default="llamacpp,mlx-swift")
    ap.add_argument("--scenarios", default="")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="1 round x 2 repeats (iteration runs; never --record)")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--no-cooldown", action="store_true", help="debug only: skip the per-block cool-down")
    ap.add_argument("--knobs", default="", help='knob sweeps: JSON overrides per engine, e.g. {"llamacpp": {"n_ubatch": 1024}}')
    a = ap.parse_args()
    if a.quick:
        a.rounds, a.repeats = 1, 2
        if a.record:
            sys.exit("--quick runs are not recorded")
    if os.path.exists("/tmp/lokinfer-phone-disabled"):
        sys.exit("iPhone disabled (/tmp/lokinfer-phone-disabled)")
    engines = a.engines.split(",")
    for e in engines:
        if e != "lokinfer" and a.model not in APPS.get(e, {}).get("models", {}):
            sys.exit(f"{e}: no iPhone harness for {a.model}")
    # Pre-flight (2026-12-07): an app whose embedded provisioning profile expires before the session ends fails to
    # install mid-session (0xe8008011) and throws away every round already run. Free-account profiles last 7 days:
    # rebuild with -allowProvisioningUpdates (docs/impl-notes/iphone-baselines.md).
    pre_base = Path(lk("baselines_dir")).expanduser()
    for e in engines:
        if e == "lokinfer":
            continue
        app = pre_base / APPS[e]["project"] / APPS[e]["app"]
        plist = subprocess.run(["security", "cms", "-D", "-i", str(app / "embedded.mobileprovision")],
                               capture_output=True).stdout
        exp = plistlib.loads(plist)["ExpirationDate"] if plist else None
        if exp is None or exp.replace(tzinfo=dt.timezone.utc) < dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=2):
            sys.exit(f"{e}: provisioning profile of {app.name} expires {exp} (< 2 h): rebuild it with "
                     f"-allowProvisioningUpdates first")
    if "lokinfer" in engines:
        # Re-export the text model folder first (~5 s): the exported graphs carry the tuned runtime options of the
        # export time, and LOAD_PIPELINE runs those, not models/llama3/runtime_options.json (2026-12-10: a 12-03
        # export missed every iPhone option adopted since; chat-short TTFT 69 ms instead of 31.5).
        from models.llama3.export_text import MODEL_IDS
        size = {v: k for k, v in MODEL_IDS.items()}.get(a.model)
        if size:
            subprocess.run([sys.executable, "-m", "models.llama3.export_text", size], check=True,
                           stdout=subprocess.DEVNULL)
            print(f"re-exported {a.model} (current runtime options)", flush=True)
        elif a.model == "qwen3-asr-1.7b":  # same reason (2026-12-12): the tuned iPhone options ride in the export
            subprocess.run([sys.executable, "-m", "models.qwen3_asr.export"], check=True, stdout=subprocess.DEVNULL,
                           env={**os.environ, "PYTHONPATH": f"{ROOT / 'python'}:{ROOT}"})
            print(f"re-exported {a.model} (current runtime options)", flush=True)
    scen = [s for s in S.load(a.model) if (not a.scenarios or s["id"] in a.scenarios.split(","))
            and (s["devices"] == "all" or DEVICE in s["devices"])
            and s.get("kind") != "live"]  # live-* cards: no iPhone harness mode (2026-12-12 crash on '_audio_path')
    # dictation-growing: the apps' plan protocol knows plain audio requests only, so each prefix is sent as its own
    # scenario "<id>@<seconds>" (cold, every rep of a step before the next step) and merged into one card below
    growing = {s["id"]: s for s in scen if s.get("steps")}
    scen = [x for s in scen for x in ([{**s, **st, "id": f"{s['id']}@{st['seconds']}", "_parent": s["id"]}
                                       for st in s["steps"]] if s.get("steps") else [s])]
    for s in scen:
        s.pop("steps", None)
        if s.get("kind") == "audio":
            s["_audio_path"] = str(S.audio_file(a.model, s))
    base = Path(lk("baselines_dir")).expanduser()
    want_sha = {e: {dst.rsplit("/", 1)[1]: sha256(base / src) for dst, src in APPS[e]["models"][a.model]["files"].items()
                    if src.endswith((".gguf", ".safetensors"))} for e in engines if e != "lokinfer"}
    session = dt.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    RAW.mkdir(parents=True, exist_ok=True)
    raw_path = RAW / f"{session}_{a.model}_{DEVICE}.jsonl"
    ref = latest_ref(a.model)
    phone = Phone()
    data, meta, bad_ids, bad_weights = {}, {}, {}, {}
    t_start = time.time()
    raw = open(raw_path, "a")

    def consume(eng: str, rnd: int, events) -> tuple[int, bool]:
        """Handles one block's events (assertions, raw records, progress); returns (timed runs, done)."""
        n_run, done = 0, False
        for ev in events:
            t = ev.get("type")
            if t == "error":
                raise RuntimeError(f"{eng}: {ev.get('error')}")
            if t == "load":
                meta[eng] = ev
                print(f"[round {rnd + 1}/{a.rounds}] {eng} {ev.get('version')} loaded "
                      f"({ev.get('load_ms', 0):.0f} ms) knobs {ev.get('knobs')}", flush=True)
                if "weights_sha256" in ev:  # assertion 6 on the device's copy
                    got = ev["weights_sha256"]
                    got = got if isinstance(got, dict) else {APPS[eng]["models"][a.model]["model_file"]: got}
                    if got != want_sha[eng]:
                        bad_weights[eng] = f"weights sha256 on the phone {got} != local {want_sha[eng]}"
                    print(f"  weights sha256 {'OK' if eng not in bad_weights else 'MISMATCH'} "
                          f"({ev.get('hash_ms', 0):.0f} ms)", flush=True)
                elif rnd == 0 and eng != "lokinfer":  # 2026-12-09: an app without hashing skipped assertion 6 silently
                    bad_weights[eng] = "the device sent no weights sha256 (assertion 6 not checked)"
                    print("  weights sha256 MISSING", flush=True)
            elif t == "ids":
                ok = ev["ok"] and ev.get("prime_ok", True)
                if not ok:
                    bad_ids[(eng, ev["scenario"])] = ev
                print(f"  ids {ev['scenario']}: {'OK' if ok else 'DIFFER ' + json.dumps(ev)}", flush=True)
            elif t == "run" and next(x for x in scen if x["id"] == ev["scenario"]).get("kind") == "audio":
                s = next(x for x in scen if x["id"] == ev["scenario"])
                problems, div = R.audio_problems(s, ev)
                if (eng, s["id"]) in bad_ids:
                    problems.append("prompt ids differ from the scenario")
                if eng in bad_weights:
                    problems.append(bad_weights[eng])
                ttft, tpot, final, rtfx, stages = R.audio_metrics(s, ev)
                rec = {"session": session, "model": a.model, "device": DEVICE, "engine": eng,
                       "version": meta.get(eng, {}).get("version"), "scenario": s["id"], "round": rnd,
                       "rep": ev["rep"], "ttft_ms": ttft, "tpot_ms": tpot, "final_ms": final, "rtfx": rtfx,
                       "stages_ms": stages, "n_out": ev["n_out"], "first_divergence": div, "problems": problems,
                       "text": ev.get("text"), "state": ev.get("state")}
                raw.write(json.dumps(rec) + "\n")
                raw.flush()
                n_run += 1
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
                d["div"].append(div)
                print(f"  {eng:15s} {s['id']:14s} rep {ev['rep']} TTFT {ttft:8.1f} ms  TPOT {tpot or float('nan'):6.2f} ms"
                      f"  final {final:8.1f} ms  RTFx {rtfx:5.1f}  thermal {(ev.get('state') or {}).get('thermal')}",
                      flush=True)
            elif t == "run":
                s = next(x for x in scen if x["id"] == ev["scenario"])
                warm = "history_ids" in s
                problems = []
                if (eng, s["id"]) in bad_ids:
                    problems.append("prompt ids differ from the scenario")
                if eng in bad_weights:
                    problems.append(bad_weights[eng])
                if ev["n_out"] != s["osl"]:
                    problems.append(f"n_out {ev['n_out']} != OSL {s['osl']}")
                if not ev.get("t_first_emit"):
                    problems.append("no non-empty text emitted")
                if not warm and ev.get("cached_tokens"):
                    problems.append(f"cold run reused {ev['cached_tokens']} cached tokens")
                if warm and ev.get("cached_tokens") is not None and ev["cached_tokens"] < s["expected_cached"] - 4:
                    problems.append(f"warm run cached {ev['cached_tokens']} < {s['expected_cached']}")
                if eng == "lokinfer" and s["id"] not in ref.get("_session", {}):
                    ref[s["id"]] = ev["output_ids"]
                    ref.setdefault("_session", {})[s["id"]] = session
                div = None
                if eng != "lokinfer" and s["id"] in ref:
                    div = next((k for k, (x, y) in enumerate(zip(ev["output_ids"], ref[s["id"]])) if x != y), None)
                ttft = (ev["t_first_emit"] - ev["t_submit"]) / 1e6 if ev.get("t_first_emit") else None
                tpot = ((ev["t_last_emit"] - ev["t_first_emit"]) / 1e6 / (ev["n_out"] - 1)
                        if ev["n_out"] > 1 and ev.get("t_first_emit") else None)
                rec = {"session": session, "model": a.model, "device": DEVICE, "engine": eng,
                       "version": meta.get(eng, {}).get("version"), "scenario": s["id"], "round": rnd,
                       "rep": ev["rep"], "ttft_ms": ttft, "tpot_ms": tpot, "n_out": ev["n_out"],
                       "cached_tokens": ev.get("cached_tokens"), "first_divergence": div,
                       "problems": problems,
                       "stamps": {k: ev[k] for k in ("t_submit", "t_first_emit", "t_last_emit")},
                       "prefilled_tokens": ev.get("prefilled_tokens"), "state": ev.get("state")}
                raw.write(json.dumps(rec) + "\n")
                raw.flush()
                n_run += 1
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
                print(f"  {eng:10s} {s['id']:15s} rep {ev['rep']} TTFT {ttft:8.1f} ms  TPOT {tpot:7.2f} ms"
                      f"  div {div}  thermal {(ev.get('state') or {}).get('thermal')}", flush=True)
            elif t == "done":
                done = True
        return n_run, done

    for rnd in range(a.rounds):
        order = engines[rnd % len(engines):] + engines[:rnd % len(engines)]
        for eng in order:
            with open(LOCK, "a") as lock:
                _held(LOCK) or fcntl.flock(lock, fcntl.LOCK_EX)  # one block per hold: other phone users interleave between
                if not a.no_cooldown:
                    phone.cool_down()
                t_block = time.time()
                for attempt in range(6):  # 2026-12-01: app launches failed in streaks of minutes
                    events = (lokinfer_block(phone, a.model, scen, a.repeats) if eng == "lokinfer" else
                              app_block(phone, eng, a.model, scen, a.repeats, base, session, rnd, hash_weights=rnd == 0,
                                        overrides=json.loads(a.knobs or "{}").get(eng)))
                    try:
                        n_run, done = consume(eng, rnd, events)
                        if not done:  # 2026-12-01: an app died mid-block (console ended early): redo, don't abort the run
                            raise RuntimeError("the launch ended without its done line")
                        break
                    except (OSError, TimeoutError, RemoteError, RuntimeError) as e:
                        # USB link resets drop the CoreDevice tunnel mid-GENERATE (2026-11-30: two in 25 min, seen as
                        # the kernel releasing its "USB" assertion); an app launch can fail at once ("Invalid
                        # argument", 2026-12-01: app_block raises "no records"): drop the partial round, wake the
                        # tunnel, redo the block (lokinfer: relaunch LokiHost; apps: app_block reinstalls).
                        if attempt == 5 or (eng != "lokinfer" and not isinstance(e, RuntimeError)):
                            raise
                        print(f"  {eng}: {e}; redoing this block", flush=True)
                        for (e2, _), d in data.items():
                            if e2 == eng:
                                for k in ("ttft", "tpot", "final", "rtfx", "front_end", "encoder", "prefill"):
                                    if k in d:
                                        d[k][rnd].clear()
                        # 2026-12-01 root cause of the failed-launch streaks: stale Mac CoreDeviceService -> reset it
                        subprocess.run(["pkill", "-f", "CoreDeviceService.xpc"], capture_output=True)
                        time.sleep(3)
                        phone.dc("device", "info", "details", "--device", phone.udid, check=False)
                        time.sleep(30)
                        if eng == "lokinfer":
                            phone.deploy_host()
                    finally:  # never release the phone without LokiHost on it (other sessions use it)
                        if not phone.host_installed:
                            phone.deploy_host()
                if not done:
                    raise RuntimeError(f"{eng}: the launch ended without its done line (see the console log)")
                print(f"  {eng} block {time.time() - t_block:.0f} s, {n_run} timed runs", flush=True)
    raw.close()
    if "lokinfer" in engines:
        (RAW / f"{session}_{a.model}_{DEVICE}_ref.json").write_text(json.dumps(ref) + "\n")
    with open(LOCK, "a") as lock:  # leave the phone to lokinfer
        _held(LOCK) or fcntl.flock(lock, fcntl.LOCK_EX)
        if not phone.host_installed:
            phone.deploy_host()
    print(f"session {session}: {time.time() - t_start:.0f} s; raw {raw_path.relative_to(ROOT)}")
    for gid, g in growing.items():  # merge the steps: per rep, the median step TTFT / TPOT; final / RTFx of the last step
        subs = [x["id"] for x in scen if x.get("_parent") == gid]
        for eng in engines:
            ds = [data.pop((eng, sid)) for sid in subs if (eng, sid) in data]
            if not ds:
                continue
            m = {"problems": [p for d in ds for p in d["problems"]], "div": [x for d in ds for x in d["div"]]}
            for k in ("ttft", "tpot", "final", "rtfx", "front_end", "encoder", "prefill"):
                m[k] = []
                for rnd in range(a.rounds):
                    if len(ds) < len(subs) or not all(d[k][rnd] for d in ds):
                        m[k].append([])
                    elif k in ("ttft", "tpot"):
                        n = min(len(d[k][rnd]) for d in ds)
                        m[k].append([R.statistics.median([d[k][rnd][i] for d in ds]) for i in range(n)])
                    else:
                        m[k].append(list(ds[-1][k][rnd]))
            if len(ds) < len(subs):
                m["problems"].append(f"{len(subs) - len(ds)} of {len(subs)} steps not timed")
            data[(eng, gid)] = m
    scen = [s for s in scen if not s.get("_parent")] + list(growing.values())
    rows = []
    for (eng, sid), d in data.items():
        s = next(x for x in scen if x["id"] == sid)
        m = meta.get(eng, {})
        row = {"section": "e2e", "model": R.MODEL_NAMES.get(a.model, a.model), "model_id": a.model,
               "device": R.DEVICE_NAMES[DEVICE], "case": sid, "impl": eng, "unit": "ms",
               "ttft": R.summarize(d["ttft"]), "tpot": R.summarize(d["tpot"]), "isl": s["isl"], "osl": s["osl"],
               **({"kind": "audio", "audio_seconds": s["seconds"], 
                   "rtfx": R.summarize(d["rtfx"]),
                   "stages_ms": {k: R.statistics.median([x for v in d[k] for x in v])
                                 for k in ("front_end", "encoder", "prefill") if any(d[k])}}
                  if s.get("kind") == "audio" else {}),
               "problems": sorted(set(d["problems"])),
               "first_divergence_index": min((x for x in d["div"] if x is not None), default=None),
               "engine_version": m.get("version"), "knobs": m.get("knobs"), "rounds": a.rounds,
               "repeats": a.repeats, "order": "rotated", "session": session,
               "measured_at": dt.datetime.now().isoformat(timespec="seconds"), "raw": str(raw_path.relative_to(ROOT))}
        rows.append(row)
    print(f"\n{'scenario':15s} " + " ".join(f"{e + ' TTFT':>16s} {e + ' TPOT':>16s}" for e in engines))
    for s in scen:
        cells = []
        for e in engines:
            r = next((x for x in rows if x["impl"] == e and x["case"] == s["id"]), None)
            cells.append(f"{r['ttft']['value']:16.1f} {r['tpot']['value']:16.2f}" if r and r["ttft"] else f"{'-':>16s} {'-':>16s}")
        print(f"{s['id']:15s} " + " ".join(cells))
    if a.record:
        R.record(rows)


if __name__ == "__main__":
    main()
