#!/usr/bin/env python3
"""Run a baseline iOS app on the test iPhone, robustly, with its console streamed live (2026-12-01).

    scripts/ios_run_app.py --app <path>.app [--env K=V ...] [--log FILE] [--retries 6] [--no-restore] -- <app args...>

What it does, in order (every step learned the hard way on 2026-12-01):
1. Takes /tmp/lokinfer-phone.lock (re-entrant: skipped when an ancestor scripts/lk-lock holds it).
2. Stops LokiHost (scripts/ios_stop_host.sh) and installs the app (the baseline apps share LokiHost's bundle id).
3. Waits --settle seconds (default 30) before the first launch: a `launch --console --terminate-existing` sent ~20 s
   after an install failed with CoreDeviceError 10002 "Invalid argument", and once one launch failed, retries kept
   failing for minutes (two 8-attempt loops, 15 s apart, both all-failed); 30 s after the install it launched first try.
4. Launches with --console and streams every console line to stdout (flushed) and to --log as it arrives, so results
   can be watched live (a monitor on the log) instead of collected when the app exits. A failed launch backs off
   --backoff seconds (default 60), wakes the tunnel (`devicectl device info details`) and retries, up to --retries.
5. Always reinstalls LokiHost at the end (install only: NO ios_deploy.sh, whose watchdog relaunches the shared bundle and
   raced the next launch -- the root cause of the "Invalid argument" windows), also on failure / Ctrl-C, unless
   --no-restore. Step 2 also kills any leftover watchdog / devicectl console session first.
Exit code: the app's BASELINE_EXIT_CODE when printed, else 1 if no launch succeeded.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = "/tmp/lokinfer-phone.lock"


def cfg(key: str) -> str:
    return subprocess.run([str(ROOT / "scripts" / "lk-config"), key], capture_output=True, text=True).stdout.strip()


def log(msg: str, f=None) -> None:
    line = f"[ios_run_app {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if f:
        f.write(line + "\n")
        f.flush()


def reset_coredevice() -> None:
    """2026-12-01 ROOT CAUSE of the CoreDeviceError 10002 "Invalid argument" launch windows (minutes of failed console
    launches after installs): stale state in the Mac's per-user CoreDeviceService (it had run ~3 days). Killing it
    (launchd respawns it on the next devicectl call) made the very next launch succeed."""
    subprocess.run(["pkill", "-f", "CoreDeviceService.xpc"], capture_output=True)
    time.sleep(3)
    subprocess.run(["xcrun", "devicectl", "list", "devices"], capture_output=True, timeout=60)


def held(path: str) -> bool:
    return os.path.realpath(path) in os.environ.get("LOKINFER_HELD_LOCKS", "").split(":")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", required=True)
    ap.add_argument("--env", nargs="*", default=[], help="K=V environment variables for the app")
    ap.add_argument("--log", default=None)
    ap.add_argument("--settle", type=float, default=30.0)
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--backoff", type=float, default=60.0)
    ap.add_argument("--no-restore", action="store_true")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    app_args = a.args[1:] if a.args[:1] == ["--"] else a.args
    udid, bundle = cfg("iphone_udid"), cfg("ios_bundle_id")
    out = open(a.log, "w") if a.log else None

    lockf = open(LOCK, "a")
    if not held(LOCK):
        fcntl.flock(lockf, fcntl.LOCK_EX)
    env_held = {**os.environ, "LOKINFER_PHONE_LOCK_HELD": "1",
                "LOKINFER_HELD_LOCKS": ":".join(filter(None, [os.environ.get("LOKINFER_HELD_LOCKS", ""),
                                                              os.path.realpath(LOCK)]))}
    rc = 1
    try:
        # ROOT CAUSE of the 2026-12-01 launch failures (CoreDeviceError 10002 "Invalid argument" for minutes, apps
        # restarting on the phone): scripts/ios_deploy.sh leaves a watchdog that relaunches the shared bundle id with an
        # attached console whenever it exits, so it raced every baseline-app launch. Kill it and any console session.
        subprocess.run(["pkill", "-f", "lokinfer-ios-watchdog"], capture_output=True)
        subprocess.run(["pkill", "-f", "devicectl device process launch"], capture_output=True)
        subprocess.run([str(ROOT / "scripts" / "ios_stop_host.sh")], capture_output=True)
        log(f"installing {Path(a.app).name}", out)
        r = subprocess.run(["xcrun", "devicectl", "device", "install", "app", "--device", udid, a.app],
                           capture_output=True, text=True)
        if r.returncode:
            log(f"install failed: {r.stderr.strip()[-300:]}", out)
            return 1
        log(f"installed; settling {a.settle:.0f} s before the first launch", out)
        time.sleep(a.settle)
        cmd = ["xcrun", "devicectl", "device", "process", "launch", "--device", udid, "--console", "--terminate-existing"]
        if a.env:
            cmd += ["--environment-variables", json.dumps(dict(e.split("=", 1) for e in a.env))]
        cmd += [bundle, "--", *app_args]
        for attempt in range(1, a.retries + 1):
            # 2026-12-07 ROOT CAUSE (reproduced by hand): `launch --console --terminate-existing` fails with CoreDeviceError
            # 10002 "Invalid argument" when the bundle is NOT running (cold, e.g. right after an install or a stop),
            # and succeeds every time when a plain launch has started it first. Always warm the app with a plain launch
            # (no --console), let it come up, then the console launch replaces the live process.
            # 2026-12-07: the warm-up itself broke the console launch (2 / 2 failed with it, cold console launches
            # worked): warm up only before a retry.
            if attempt > 1:
                subprocess.run(["xcrun", "devicectl", "device", "process", "launch", "--device", udid,
                                "--terminate-existing", bundle], capture_output=True, timeout=90)
                time.sleep(3)
            log(f"launch attempt {attempt}: {' '.join(app_args)[:200]}", out)
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            launched, failed = False, False
            for line in p.stdout:  # live: every console line as it arrives
                sys.stdout.write(line)
                sys.stdout.flush()
                if out:
                    out.write(line)
                    out.flush()
                if "Launched application" in line:
                    launched = True
                if "failed to launch" in line or "Invalid argument" in line:
                    failed = True
                m = re.search(r"BASELINE_EXIT_CODE=(\d+)", line)
                if m:
                    rc = int(m.group(1))
            p.wait()
            if launched and not failed:
                log(f"app finished (exit code {rc})", out)
                return rc
            # the warm-up above handles the cold-app case; a failure here is something else: reset the Mac's
            # CoreDeviceService (2026-12-01: ~3-day-old service state) and back off. Never stop the app here (that made
            # the next attempt cold again: the 2026-12-07 repeated-failure loop)
            log(f"launch failed; resetting CoreDeviceService, backing off {a.backoff:.0f} s", out)
            reset_coredevice()
            subprocess.run(["xcrun", "devicectl", "device", "info", "details", "--device", udid], capture_output=True)
            time.sleep(a.backoff)
        log(f"no launch succeeded after {a.retries} attempts", out)
        return 1
    finally:
        if not a.no_restore:
            # reinstall only: no ios_deploy.sh (its watchdog would race the next app launch), no launch (whoever needs
            # LokiHost next starts it: scripts/iphone_wait_nominal.py, the E2E harness)
            log("reinstalling LokiHost (install only, no watchdog, no launch)", out)
            r = subprocess.run(["xcrun", "devicectl", "device", "install", "app", "--device", udid,
                                str(ROOT / "build" / "ios-xcode" / "Release-iphoneos" / "LokiHost.app")],
                               capture_output=True, text=True)
            log("LokiHost reinstalled" if r.returncode == 0 else f"LokiHost reinstall FAILED: {r.stderr[-300:]}", out)
            # the same settle as before a launch: the next tool launches LokiHost at once, and a launch too soon after an
            # install failed (10002 "Invalid argument") and kept failing for minutes (2026-12-01)
            # 2026-12-07: then START it (warm plain launch + console launch, scripts/iphone_wait_nominal.py): leaving the
            # phone without a running host made the next LokiHost client hang in connect (user: "iphone must be running")
            log("starting LokiHost (scripts/iphone_wait_nominal.py)", out)
            r = subprocess.run([sys.executable, str(ROOT / "scripts" / "iphone_wait_nominal.py")], cwd=ROOT,
                               capture_output=True, text=True)
            log("LokiHost running" if r.returncode == 0 else f"LokiHost start FAILED: {(r.stdout + r.stderr)[-300:]}", out)
        if out:
            out.close()


if __name__ == "__main__":
    sys.exit(main())
