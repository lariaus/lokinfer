"""(EXPERIMENTAL, 2026-12-17) Is the Mac quiet enough to measure? One-line stamp of the machine state, for benches.

Why: on the 32 GB M2 Max a 20 GB model leaves the rest of the system in swap. A measurement taken while pages are
being swapped back in reads slower for reasons that have nothing to do with the code (Qwen3.8 baselines, 2026-12-17:
MLX prefill 16 read 202 ms quiet and 261 ms at 150-330 MB/s swap-in). Swap *used* says nothing (it stays high for
hours with no traffic); the swap-in *rate* during the window does. Thermal pressure and a second busy process are the
other two silent slowdowns. Stamp every recorded row with the state seen during ITS window, and refuse (or flag) rows
measured on a noisy box.

    from mac_box_state import Window, snapshot
    with Window() as w:      # samples every 0.5 s in a thread
        run_the_measurement()
    w.stamp  -> {"swapin_mb_s_max": .., "swapin_mb_s_med": .., "die_c_max": .., "pressure": .., "busy": [...], ...}
    w.noisy  -> list of reasons (empty = quiet)

CLI: python scripts/mac_box_state.py [--watch SECONDS] [--gate]  (--gate: exit 1 when the box is noisy right now)
"""
import os, re, statistics, subprocess, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SWAPIN_MAX_MB_S = 20.0      # above this during a window: the row is swap-affected
BUSY_CPU_PCT = 50.0         # another process above this %CPU: competing load


def _vm():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", out).group(1))
    v = {m.group(1).strip(): int(m.group(2)) for m in re.finditer(r"^([^:]+):\s+(\d+)\.", out, re.M)}
    return page, v


def _swapusage():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    g = {k: float(x) / 1024 for k, x in re.findall(r"(\w+) = ([\d.]+)M", out)}
    return g.get("used", 0.0), g.get("free", 0.0)


def _busy(skip=()):
    """Other processes above BUSY_CPU_PCT (ps %CPU is a decaying average: good enough to catch a second job)."""
    out = subprocess.run(["ps", "-Ao", "pid=,pcpu=,comm="], capture_output=True, text=True).stdout
    me = {os.getpid(), os.getppid(), *skip}
    res = []
    for line in out.splitlines():
        p = line.split(None, 2)
        if len(p) == 3 and int(p[0]) not in me and float(p[1]) >= BUSY_CPU_PCT:
            res.append(f"{os.path.basename(p[2])}:{p[0]}:{float(p[1]):.0f}%")
    return res


def snapshot():
    page, v = _vm()
    gb = page / 2**30
    used, free = _swapusage()
    st = {"free_gb": round(v.get("Pages free", 0) * gb, 2),
          "free_purgeable_inactive_gb": round((v.get("Pages free", 0) + v.get("Pages purgeable", 0)
                                               + v.get("Pages inactive", 0)) * gb, 2),
          "swap_used_gb": round(used, 2), "swap_free_gb": round(free, 2)}
    try:
        import mac_soc_temp as T
        st.update(die_c=round(T.die_max(), 1), thermal_state=T.thermal_state(), pressure=T.pressure_level())
    except Exception as e:  # never break a bench over a sensor
        st["sensor_error"] = str(e)[:80]
    return st


class Window:
    """Samples swap-in / swap-out rate (and die temperature) every `dt` s while the block runs."""

    def __init__(self, dt=0.5, skip_pids=()):
        self.dt, self.skip = dt, skip_pids
        self.rates_in, self.rates_out, self.die = [], [], []
        self._stop = threading.Event()

    def _run(self):
        page, v0 = _vm(); t0 = time.time()
        while not self._stop.wait(self.dt):
            _, v1 = _vm(); t1 = time.time()
            mb = page / 2**20 / max(t1 - t0, 1e-3)
            self.rates_in.append((v1.get("Swapins", 0) - v0.get("Swapins", 0)) * mb)
            self.rates_out.append((v1.get("Swapouts", 0) - v0.get("Swapouts", 0)) * mb)
            try:
                import mac_soc_temp as T
                self.die.append(T.die_max())
            except Exception:
                pass
            v0, t0 = v1, t1

    def __enter__(self):
        self.before = snapshot()
        self._th = threading.Thread(target=self._run, daemon=True); self._th.start()
        return self

    def __exit__(self, *a):
        self._stop.set(); self._th.join()
        after = snapshot()
        ri = self.rates_in or [0.0]
        self.stamp = {"swapin_mb_s_max": round(max(ri), 1), "swapin_mb_s_med": round(statistics.median(ri), 1),
                      "swapout_mb_s_max": round(max(self.rates_out or [0.0]), 1),
                      "die_c_max": round(max(self.die), 1) if self.die else after.get("die_c"),
                      "pressure": max(self.before.get("pressure", 0), after.get("pressure", 0)),
                      "thermal_state": max(self.before.get("thermal_state", 0), after.get("thermal_state", 0)),
                      "free_purgeable_inactive_gb": after["free_purgeable_inactive_gb"],
                      "busy": _busy(self.skip), "samples": len(self.rates_in)}
        self.noisy = reasons(self.stamp)
        return False


def reasons(st):
    r = []
    if st.get("swapin_mb_s_max", 0) > SWAPIN_MAX_MB_S:
        r.append(f"swap-in {st['swapin_mb_s_max']:.0f} MB/s")
    if st.get("pressure", 0) > 0:
        r.append(f"thermal pressure {st['pressure']}")
    if st.get("busy"):
        r.append("busy: " + ",".join(st["busy"][:3]))
    return r


def line(st):
    keys = ("swapin_mb_s_max", "swapin_mb_s_med", "free_purgeable_inactive_gb", "swap_used_gb", "die_c", "die_c_max",
            "pressure", "thermal_state")
    s = " ".join(f"{k}={st[k]}" for k in keys if k in st)
    n = reasons(st)
    return s + ("  NOISY: " + "; ".join(n) if n else "  quiet")


if __name__ == "__main__":
    watch = float(sys.argv[sys.argv.index("--watch") + 1]) if "--watch" in sys.argv else 2.0
    with Window() as w:
        time.sleep(watch)
    st = {**w.before, **w.stamp}
    print(time.strftime("%H:%M:%S"), line(st), flush=True)
    if "--gate" in sys.argv and w.noisy:
        sys.exit(1)
