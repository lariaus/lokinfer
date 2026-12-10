#!/usr/bin/env python3
"""Block until the Mac's die temperature has settled (E2E sessions run this before EVERY engine block, so no engine
inherits the previous engine's heat: 2026-11-30, the recorded 8B session ran lokinfer's round 2 last, right after
~50 min of llama.cpp + MLX load, and every TTFT came out 30-50 % above its round 1; MLX also degraded in its late slot).
Settled = at least MIN_S idle, the system thermal state nominal (NSProcessInfo.thermalState == 0: 2026-12-01, the die
cooled to 51 C while macOS still reported "Heavy" pressure, and the next heavy block throttled from ~2 min in), then die
max <= TARGET C or no more than 0.5 C drop over the last 15 s; capped at CAP_S. Also the kernel pressure level 0
(notifyutil thermalpressurelevel; 2026-12-10: thermalState read 0 while the pressure level read 1-2 and a whole
E2E record ran 1.5-2.5x slow from its first card).
MIN_S = 90 s by default (2026-12-01): the die reaches TARGET in ~20 s while the chassis is still warm, so the first
block of a session (after other work) got 20 s of idle vs 91-102 s for every later block and throttled sooner; an
equal idle floor equalizes the start state. Prints each reading. Usage: mac_wait_cool.py [TARGET_C=52] [MIN_S=90]
[CAP_S=600]"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mac_soc_temp import die_max, pressure_level, thermal_state  # noqa: E402

target = float(sys.argv[1]) if len(sys.argv) > 1 else 52.0
min_s = float(sys.argv[2]) if len(sys.argv) > 2 else float(__import__("os").environ.get("LOKINFER_COOL_MIN_S", "90"))  # env: short-card records (2026-12-10: 3 x 92 s idle per 20 s card)
cap_s = float(sys.argv[3]) if len(sys.argv) > 3 else float(__import__("os").environ.get("LOKINFER_COOL_CAP_S", "600"))  # env: interleaved records (both engines see the same heat)
t0, hist = time.time(), []
while True:
    el, t, ts, pr = time.time() - t0, die_max(), thermal_state(), pressure_level()
    hist.append((el, t))
    old = [x for e, x in hist if e <= el - 15.0]
    plateau = bool(old) and old[-1] - t <= 0.5
    print(f"  mac cool-down {el:5.0f} s: die max {t:5.1f} C, thermal state {ts}, pressure {pr}", flush=True)
    if el >= min_s and ts == 0 and pr == 0 and (t <= target or plateau):
        print(f"  mac cool-down done after {el:.0f} s (die max {t:.1f} C, thermal state {ts})", flush=True)
        break
    if el >= cap_s:
        print(f"  mac cool-down cap {cap_s:.0f} s reached (die max {t:.1f} C)", flush=True)
        break
    time.sleep(5.0)
