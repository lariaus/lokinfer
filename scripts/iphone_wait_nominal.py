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
def restart_host():
    # ROOT CAUSE of the 2026-11-28 tunnel drops (macOS log, remotepairingd): "Canceling connection, errorMessage: 'No
    # active usage assertions'": CoreDevice tears the USB tunnel down ~10-15 s after the last devicectl session holding a
    # usage assertion ends; our benches' plain TCP connections hold none. A `devicectl ... launch --console` session
    # holds one for as long as it runs: launch the host WITH --console, leave it running (log: build/ios-console.log),
    # never signal it (ios_stop_host.sh terminates the app on the device and the session then exits by itself).
    udid, bundle = localconfig.require("iphone_udid"), localconfig.require("ios_bundle_id")
    subprocess.run(["scripts/ios_stop_host.sh"], check=False)
    # 2026-12-01: right after a stop (or with the tunnel just back) the launch can fail at once with "Invalid argument"
    # (CoreDeviceError 10002): retry it a few times instead of waiting 60 s for a "listening" that cannot come.
    for attempt in range(8):  # 2026-12-01: launch failures came in streaks of minutes (phone-side state): be patient
        log = open("build/ios-console.log", "w")
        subprocess.Popen(["xcrun", "devicectl", "device", "process", "launch", "--device", udid, "--console",
                          "--terminate-existing", bundle, "--", "--serve"], stdout=log, stderr=subprocess.STDOUT)
        for _ in range(60):  # until the host listens, or the launch failed
            time.sleep(1)
            text = open("build/ios-console.log").read()
            if "listening" in text or "failed to launch" in text:
                break
        if "listening" in text:
            break
        print(f"  host launch failed (attempt {attempt + 1}); retrying in 15 s", flush=True)
        subprocess.run(["xcrun", "devicectl", "device", "info", "details", "--device", udid],
                       capture_output=True, timeout=60, check=False)  # wakes an idle tunnel
        time.sleep(15)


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
        restart_host()  # 2026-11-28: iOS killed LokiHost while hot (or a tunnel reset did): bring it back
        continue
    finally:  # always release the host's single client slot (a leaked socket made every later connect reset)
        if dev is not None:
            try:
                dev.close()
            except Exception:  # noqa: BLE001
                pass
    print(f"{time.strftime('%H:%M:%S')} thermal {st.get('thermal')}", flush=True)
    if st.get("thermal") == "nominal":
        break
    time.sleep(poll)
print(f"nominal after {time.time() - t0:.0f} s", flush=True)
