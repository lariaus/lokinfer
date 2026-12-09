"""Peak memory footprint of a worker process tree, sampled from the orchestrator (Qwen3-ASR E2E plan S7, memory column).

phys_footprint is the macOS memory metric (dirty + compressed memory a process owns). On Apple silicon it includes the
process's Metal / GPU allocations (unified memory; WWDC22 session 10106 "Profile and optimize your game's memory").
proc_pid_rusage(RUSAGE_INFO_V4) reads it for any process of the same user, with no help from the worker, so every
engine is measured the same way. The kernel's lifetime max cannot be reset per scenario (proc_reset_footprint_interval
is private), so a background thread samples ri_phys_footprint every 100 ms (the method of the openquack Mac
whisper bench, which samples RSS at 100 ms) and keeps the max over the worker and its descendants (shell wrappers that
do not exec). A sample costs one syscall per process in the orchestrator, which is blocked on the worker's reply.
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
import threading

_U64 = ctypes.c_uint64


class _RusageV4(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(n, _U64) for n in (
        "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins", "ri_wired_size",
        "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime", "ri_proc_exit_abstime", "ri_child_user_time",
        "ri_child_system_time", "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups", "ri_child_pageins",
        "ri_child_elapsed_abstime", "ri_diskio_bytesread", "ri_diskio_byteswritten", "ri_cpu_time_qos_default",
        "ri_cpu_time_qos_maintenance", "ri_cpu_time_qos_background", "ri_cpu_time_qos_utility",
        "ri_cpu_time_qos_legacy", "ri_cpu_time_qos_user_initiated", "ri_cpu_time_qos_user_interactive",
        "ri_billed_system_time", "ri_serviced_system_time", "ri_logical_writes", "ri_lifetime_max_phys_footprint",
        "ri_instructions", "ri_cycles", "ri_billed_energy", "ri_serviced_energy", "ri_interval_max_phys_footprint",
        "ri_runnable_time")]


_RUSAGE_INFO_V4 = 4
_libproc = ctypes.CDLL("/usr/lib/libproc.dylib") if sys.platform == "darwin" else None


def footprint_bytes(pid: int) -> tuple[int, int, int] | None:
    """(current phys_footprint, its lifetime max, current resident size) of pid in bytes, or None (not macOS / gone)."""
    if _libproc is None:
        return None
    ri = _RusageV4()
    if _libproc.proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(_RUSAGE_INFO_V4), ctypes.byref(ri)) != 0:
        return None
    return ri.ri_phys_footprint, ri.ri_lifetime_max_phys_footprint, ri.ri_resident_size


def process_tree(pid: int) -> list[int]:
    """pid and all its descendants (pgrep -P, breadth first)."""
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        r = subprocess.run(["pgrep", "-P", str(p)], capture_output=True, text=True)
        todo += [int(x) for x in r.stdout.split()]
    return out


class PeakSampler:
    """with PeakSampler(pid) as ps: ...; ps.peak_mb = max total phys_footprint of the tree while inside (MB),
    ps.peak_resident_mb = the same for the resident size. Both are needed: an engine that maps its weights from the
    file (lokinfer) holds them as clean file-backed pages, resident but outside phys_footprint; an engine that copies
    them into its own buffers has them in phys_footprint. phys_footprint is what iOS enforces (jetsam limits)."""

    def __init__(self, pid: int, interval_s: float = 0.1):
        self.pids = process_tree(pid) if _libproc is not None else []
        self.interval_s, self.peak, self.peak_res = interval_s, 0, 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _sample(self):
        tot = res = 0
        for p in self.pids:
            f = footprint_bytes(p)
            if f:
                tot += f[0]
                res += f[2]
        self.peak, self.peak_res = max(self.peak, tot), max(self.peak_res, res)

    def _loop(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval_s)

    def __enter__(self):
        if self.pids:
            self._t.start()
        return self

    def __exit__(self, *exc):
        if self.pids:
            self._stop.set()
            self._t.join()
            self._sample()

    @property
    def peak_mb(self) -> float | None:
        return round(self.peak / 1048576, 1) if self.peak else None

    @property
    def peak_resident_mb(self) -> float | None:
        return round(self.peak_res / 1048576, 1) if self.peak_res else None
