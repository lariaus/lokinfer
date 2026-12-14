#!/usr/bin/env python3
"""Block until the iPhone host reports thermal "nominal" (polls the device's own state every POLL s; prints each
reading). For benchmark runs: measure on a cool phone instead of sleeping a fixed time (2026-11-28)."""
import sys
import time

from lokinfer import localconfig
from lokinfer.remote import RemoteDevice

poll = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
# The host serves one client at a time and keeps running a killed client's request (2026-11-28: a bench killed mid-run
# left the server busy, so the next client blocked in recv and the phone kept heating): restart the host first.
import os
import subprocess
def reset_coredevice() -> None:
    """2026-12-01 ROOT CAUSE of the CoreDeviceError 10002 "Invalid argument" launch windows (minutes of failed console
    launches after installs): stale state in the Mac's per-user CoreDeviceService (it had run ~3 days). Killing it
    (launchd respawns it on the next devicectl call) made the very next launch succeed."""
    subprocess.run(["pkill", "-f", "CoreDeviceService.xpc"], capture_output=True)
    time.sleep(3)
    subprocess.run(["xcrun", "devicectl", "list", "devices"], capture_output=True, timeout=60)


# 2026-12-02: the phone was disconnected overnight ("unavailable" in devicectl; launches failed with CoreDeviceError
# 4016) and this script retried silently for 8.5 h, holding the phone lock. Now: an overall deadline
# (LOKINFER_WAIT_MAX_S, default 1800 s) and a loud "unavailable" line, then exit 3 so callers stop.
_T_START = time.time()
_MAX_S = float(os.environ.get("LOKINFER_WAIT_MAX_S", "1800"))


def check_deadline_and_device(quiet: bool = False) -> None:
    # 2026-12-03: the deadline is checked on EVERY wait step (it used to run only after a failed launch / state read,
    # so a hang elsewhere -- the phone going "unavailable" mid-wait -- blocked the A/B for 6.5 h overnight)
    if time.time() - _T_START > _MAX_S:
        print(f"iphone_wait_nominal: giving up after {_MAX_S:.0f} s (phone not ready) -- exit 3", flush=True)
        sys.exit(3)
    if quiet:
        return
    udid = localconfig.require("iphone_udid")
    r = subprocess.run(["xcrun", "devicectl", "list", "devices"], capture_output=True, text=True, timeout=60)
    line = next((l for l in r.stdout.splitlines() if udid in l), "")
    if "unavailable" in line or not line:
        print(f"{time.strftime('%H:%M:%S')} iPhone {udid} UNAVAILABLE in devicectl (disconnected / taken?)", flush=True)
    if time.time() - _T_START > _MAX_S:
        print(f"iphone_wait_nominal: giving up after {_MAX_S:.0f} s (phone not ready) -- exit 3", flush=True)
        sys.exit(3)


def restart_host():
    # ROOT CAUSE of the 2026-11-28 tunnel drops (macOS log, remotepairingd): "Canceling connection, errorMessage: 'No
    # active usage assertions'": CoreDevice tears the USB tunnel down ~10-15 s after the last devicectl session holding a
    # usage assertion ends; our benches' plain TCP connections hold none. A `devicectl ... launch --console` session
    # holds one for as long as it runs: launch the host WITH --console, leave it running (log: build/ios-console.log),
    # never signal it (ios_stop_host.sh terminates the app on the device and the session then exits by itself).
    udid, bundle = localconfig.require("iphone_udid"), localconfig.require("ios_bundle_id")
    subprocess.run(["scripts/ios_stop_host.sh"], check=False, timeout=120)
    time.sleep(5)  # 2026-12-07 02:58: a console launch right after the stop failed 10002 x3; 5 s later, by hand: listening
    # 2026-12-01: right after a stop (or with the tunnel just back) the launch can fail at once with "Invalid argument"
    # (CoreDeviceError 10002): retry it a few times instead of waiting 60 s for a "listening" that cannot come.
    for attempt in range(10):  # 2026-12-01: launch failures came in streaks of 5-7 min (phone-side state): outlast them
        # 2026-12-07 ROOT CAUSE (reproduced by hand): the console launch fails with 10002 "Invalid argument" when the
        # bundle is not running (cold: right after the stop above); a plain launch first makes it succeed every time
        # 2026-12-07 02:20 (reproduced): the reverse also happens. With the plain warm-up first, 3 console launches in a
        # row failed; a cold console launch right after ios_stop_host.sh listened at once. So try the console launch
        # first and warm up only before a retry.
        if attempt > 0 and attempt % 2 == 0:  # alternate: cold (stop + 5 s) on odd retries, plain warm-up on even ones
            subprocess.run(["xcrun", "devicectl", "device", "process", "launch", "--device", udid, "--terminate-existing",
                            bundle, "--", "--serve"], capture_output=True, timeout=90, check=False)
            time.sleep(3)
        elif attempt > 0:
            subprocess.run(["scripts/ios_stop_host.sh"], check=False, timeout=120)
            time.sleep(5)
        # keep the previous host session's console (2026-12-14: hosts that refused connections after a wait could
        # not be diagnosed: the relaunch overwrote their log)
        if os.path.exists("build/ios-console.log"):
            os.replace("build/ios-console.log", "build/ios-console.prev.log")
        log = open("build/ios-console.log", "w")
        subprocess.Popen(["xcrun", "devicectl", "device", "process", "launch", "--device", udid, "--console",
                          "--terminate-existing", bundle, "--", "--serve"], stdout=log, stderr=subprocess.STDOUT)
        for _ in range(60):  # until the host listens, or the launch failed
            time.sleep(1)
            check_deadline_and_device(quiet=True)
            text = open("build/ios-console.log").read()
            if "listening" in text or "failed to launch" in text:
                break
        if "listening" in text:
            break
        print(f"  host launch failed (attempt {attempt + 1}); resetting CoreDeviceService, retrying in 60 s", flush=True)
        # 2026-12-11: a killed baseline run (scripts/ios_run_app.py stopped before its finally) left the MLX app installed
        # under LokiHost's shared bundle id: every launch "succeeded" but started MlxLlama3, which never listens (8 min
        # stall). Reinstalling LokiHost fixed it at once, so do it on every failed attempt (install is ~10 s).
        subprocess.run(["xcrun", "devicectl", "device", "install", "app", "--device", udid,
                        "build/ios-xcode/Release-iphoneos/LokiHost.app"], capture_output=True, timeout=180, check=False)
        check_deadline_and_device()
        reset_coredevice()
        # 2026-12-01 15:12-15:19: 4 console launches failed in a row (10002 "Invalid argument"; each left a LokiHost
        # process on the phone that never listened, despite a CoreDeviceService reset per attempt). A plain launch
        # (no --console) then succeeded at once, and the console launch right after it listened. So: kick the app with a
        # plain launch, stop it, and only then retry the console launch (the host itself always runs under --console:
        # a plain-launched host holds no usage assertion and the tunnel drops, see the comment above).
        # (2026-12-07: the plain warm launch now runs before every attempt; never stop the app between: a stop made the
        # next attempt cold again)
        subprocess.run(["xcrun", "devicectl", "device", "info", "details", "--device", udid],
                       capture_output=True, timeout=60, check=False)  # wakes an idle tunnel
        time.sleep(60)


if os.environ.get("LOKINFER_WAIT_NO_RESTART") != "1":
    restart_host()
host = f"{localconfig.require('iphone_udid')}.coredevice.local"
t0 = time.time()
while True:  # a fresh connection per reading: an idle connection held across the sleep timed out (2026-11-28)
    dev = None
    try:
        dev = RemoteDevice.connect(host, timeout=20.0, retries=3)
        st = dev.state()
    except Exception as e:  # noqa: BLE001 - keep polling through a transient tunnel hiccup
        print(f"{time.strftime('%H:%M:%S')} state failed: {e}; relaunching the host", flush=True)
        check_deadline_and_device()
        restart_host()  # 2026-11-28: iOS killed LokiHost while hot (or a tunnel reset did): bring it back
        continue
    finally:  # always release the host's single client slot (a leaked socket made every later connect reset)
        if dev is not None:
            try:
                dev.close()
            except Exception:  # noqa: BLE001
                pass
    print(f"{time.strftime('%H:%M:%S')} thermal {st.get('thermal')}", flush=True)
    # LOKINFER_WAIT_ACCEPT (2026-12-10): states that count as cool enough (default "nominal"); the L1 sweep
    # (bench/l1/run_iphone.py) accepts "nominal,fair" and gates each timed row on its own recorded state instead
    if st.get("thermal") in os.environ.get("LOKINFER_WAIT_ACCEPT", "nominal").split(","):
        break
    check_deadline_and_device(quiet=True)
    time.sleep(poll)
print(f"{st.get('thermal')} after {time.time() - t0:.0f} s", flush=True)
