#!/usr/bin/env python3
"""Block until the Mac's die temperature has settled (E2E sessions run this before EVERY engine block, so no engine
inherits the previous engine's heat: 2026-11-30, the recorded 8B session ran lokinfer's round 2 last, right after
~50 min of llama.cpp + MLX load, and every TTFT came out 30-50 % above its round 1; MLX also degraded in its late slot).
Settled = at least MIN_S idle, then die max <= TARGET C or no more than 0.5 C drop over the last 15 s; capped at CAP_S.
Prints each reading. Usage: mac_wait_cool.py [TARGET_C=52] [MIN_S=20] [CAP_S=240]"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mac_soc_temp import die_max  # noqa: E402

target = float(sys.argv[1]) if len(sys.argv) > 1 else 52.0
min_s = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
cap_s = float(sys.argv[3]) if len(sys.argv) > 3 else 240.0
t0, hist = time.time(), []
while True:
    el, t = time.time() - t0, die_max()
    hist.append((el, t))
    old = [x for e, x in hist if e <= el - 15.0]
    plateau = bool(old) and old[-1] - t <= 0.5
    print(f"  mac cool-down {el:5.0f} s: die max {t:5.1f} C", flush=True)
    if el >= min_s and (t <= target or plateau):
        print(f"  mac cool-down done after {el:.0f} s (die max {t:.1f} C)", flush=True)
        break
    if el >= cap_s:
        print(f"  mac cool-down cap {cap_s:.0f} s reached (die max {t:.1f} C)", flush=True)
        break
    time.sleep(5.0)
