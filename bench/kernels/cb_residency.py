"""S11 lead (2026-12-10): does a command buffer's GPU start latency / gaps grow with the number of allocations the
process keeps alive (all in lokinfer's one queue residency set, src/runtime/gpu.cpp)? The 2026-12-09 L1 races saw
our command buffers on big rows hold GPU idle their kernels do not, more so in processes holding more buffers.

Method: one small fixed call (an RMSNorm over ROWS x 2048, a single dispatch) timed with prof-lokinfer overhead's own
instrument (lokinfer.prof.overhead.measure: per call host window + command-buffer GPU start / end from Metal commit
feedback, no per-kernel timestamps) while the process holds N extra GPU allocations of SIZE bytes each, N stepping
up and back down (0, 100, 1000, 4000, 1000, 100, 0) so drift shows as asymmetry. Reports the medians of start
(host submit -> first GPU start), busy, gaps, tail, residency commits per call.

Research: Apple "Simplifying GPU resource management with residency sets" (residency work at commit can delay the
GPU start; per-resource cost scales with count), mlx-native's arena buffer pool (few big allocations, one set).

    PYTHONPATH=python:. .venv/bin/python bench/kernels/cb_residency.py [--rows 1] [--size 65536] [--calls 400]
Mac GPU; not during a recorded run.
"""
from __future__ import annotations

import argparse

import numpy as np

import lokinfer as lk
from lokinfer import _lokinfer as C
from lokinfer.ops import f16_gpu as F
from lokinfer.prof.overhead import measure, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1)
    ap.add_argument("--size", type=int, default=65536, help="bytes per extra allocation")
    ap.add_argument("--calls", type=int, default=400)
    ap.add_argument("--steps", default="0,100,1000,4000,1000,100,0")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    x = lk.from_numpy((rng.standard_normal((a.rows, 2048)) * 0.5).astype(np.float16), device="gpu")
    g = lk.from_numpy(np.ones(2048, np.float16), device="gpu")
    T = lambda v: lk.TensorType(lk.f16, list(v.shape))
    mod = lk.compile(lambda x_, g_: F.rmsnorm_f16_gpu(x_, g_, 1e-6), input_types=[T(x), T(g)])
    call = lambda: (mod(x, g), C.gpu_sync())
    for _ in range(200):  # warm-up: pipelines, clocks
        call()
    extra = []
    blob = np.zeros(a.size // 2, np.float16)
    print(f"rows {a.rows}, extra allocations of {a.size} B, {a.calls} calls per step")
    print(f"{'allocs':>7} {'start_us':>9} {'busy_us':>8} {'gaps_us':>8} {'tail_us':>8} {'e2e_us':>8} {'res_commits':>11}")
    for n in map(int, a.steps.split(",")):
        while len(extra) < n:
            extra.append(lk.from_numpy(blob, device="gpu"))
        del extra[n:]
        for _ in range(50):
            call()
        rows = measure(call, a.calls, C.host_time, C.gpu_record_cb_times, C.gpu_take_cb_times)
        s = summarize(rows)
        us = lambda k: f"{s.get(k, float('nan')) * 1e6:8.1f}"
        print(f"{n:7d} {us('start'):>9} {us('busy')} {us('gaps')} {us('tail')} {us('e2e')} "
              f"{s.get('residency_commits', float('nan')):11.2f}", flush=True)


if __name__ == "__main__":
    main()
