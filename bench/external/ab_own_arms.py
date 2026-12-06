"""In-process A/B of runtime-setting arms on lokinfer's own fused prefill GEMMs (Llama 3.1 8B shapes, Mac GPU).

Each arm = a dict of runtime settings added to the llama3 mac-gpu defaults; the same op is compiled once per arm and the
arms alternate in 1 s blocks (rotated order per round) inside ONE process: both sides share host overhead, so the median
wall time per call compares lokinfer variants fairly (not lokinfer vs another engine).

    .venv/bin/python bench/external/ab_own_arms.py CASES ROWS ROUNDS 'ARM_JSON' ['ARM_JSON' ...]
    e.g. ... qkv,o,down 256,512 8 '{}' '{"f16.steel_big_min_rows": "1024"}'
CASES: qkv (rms + GEMM) | o (+ res) | down (+ res) | gateup (rms + GEMM + SwiGLU).
"""
from __future__ import annotations

import json
import statistics
import sys
import time

import numpy as np

import lokinfer as lk
from lokinfer import _lokinfer as C
from lokinfer.ops import f16_gpu as F

BASE = {k: v for k, v in lk.runtime_options("llama3", "mac-gpu").items() if not k.startswith("model.")}
D, FF = 4096, 14336
SH = {"qkv": (6144, D), "o": (D, D), "down": (D, FF), "gateup": (2 * FF, D)}
T = lambda v: lk.TensorType(lk.f16, list(v.shape))


def make(case, m, arm):
    n, k = SH[case]
    rng = np.random.default_rng(m)
    x = lk.from_numpy((rng.standard_normal((m, k)) * .5).astype(np.float16), device="gpu")
    w = lk.from_numpy((rng.standard_normal((n, k)) / np.sqrt(k)).astype(np.float16), device="gpu")
    g = lk.from_numpy((1 + .1 * rng.standard_normal(k)).astype(np.float16), device="gpu")
    h = lk.from_numpy((rng.standard_normal((m, n)) * .5).astype(np.float16), device="gpu")
    if case == "qkv":
        fn, a = (lambda x_, g_, w_: F.rmsnorm_gemm_nk_opt_f16_gpu(x_, g_, w_, 1e-5)), [x, g, w]
    elif case == "gateup":
        fn, a = (lambda x_, g_, w_: F.rmsnorm_gemm_swiglu_nk_opt_f16_gpu(x_, g_, w_, 1e-5)), [x, g, w]
    else:
        fn, a = (lambda x_, w_, h_: F.gemm_add_nk_opt_f16_gpu(x_, w_, h_)), [x, w, h]
    mod = lk.compile(fn, input_types=[T(v) for v in a], options=dict(BASE, **arm))

    def f():
        mod(*a)
        C.gpu_sync()
    return f


def main():
    cases, rows, rounds = sys.argv[1].split(","), [int(v) for v in sys.argv[2].split(",")], int(sys.argv[3])
    arms = [json.loads(a) for a in sys.argv[4:]]
    for case in cases:
        for m in rows:
            fs = [make(case, m, a) for a in arms]
            for f in fs:  # warm-up
                e = time.time() + 1
                while time.time() < e:
                    f()
            ts = [[] for _ in arms]
            for r in range(rounds):
                order = list(range(len(arms)))
                order = order[r % len(order):] + order[:r % len(order)]
                for i in order:
                    e = time.time() + 1.0
                    while time.time() < e:
                        t = time.perf_counter()
                        fs[i]()
                        ts[i].append(time.perf_counter() - t)
            med = [statistics.median(t) * 1e6 for t in ts]
            cells = "  ".join(f"arm{i} {v:8.1f} us x{med[0] / v:.3f}" for i, v in enumerate(med))
            print(f"{case:6s} {m:5d}  {cells}", flush=True)


if __name__ == "__main__":
    main()
