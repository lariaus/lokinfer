"""bench/e2e/footprint.py: the orchestrator-side peak footprint sampler (S7 memory column)."""
import subprocess
import sys
import time

import pytest

from bench.e2e.footprint import PeakSampler, footprint_bytes, process_tree

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="proc_pid_rusage is macOS")

CHILD = "import sys, time; b = bytearray(300 << 20); b[::4096] = b'x' * len(b[::4096]); print('ok', flush=True); sys.stdin.readline()"


def _spawn(cmd):
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "ok"
    return p


def test_footprint_of_self():
    cur, peak, res = footprint_bytes(__import__("os").getpid())
    assert 0 < cur <= peak and res > 0


def test_peak_sees_child_allocation():
    p = _spawn([sys.executable, "-c", CHILD])
    try:
        with PeakSampler(p.pid) as ps:
            time.sleep(0.3)
        assert ps.peak_mb >= 300 and ps.peak_resident_mb >= 300
    finally:
        p.communicate("\n")


def test_peak_follows_shell_wrapper_children():
    # a wrapper that does not exec: the allocation lives in the grandchild
    p = _spawn(["/bin/sh", "-c", f'"{sys.executable}" -c "{CHILD}"; true'])
    try:
        assert len(process_tree(p.pid)) == 2
        with PeakSampler(p.pid) as ps:
            time.sleep(0.3)
        assert ps.peak_mb >= 300
    finally:
        p.communicate("\n")


def test_gone_process_is_none():
    p = subprocess.Popen(["true"])
    p.wait()
    time.sleep(0.1)
    assert footprint_bytes(p.pid) is None
