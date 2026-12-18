"""Qwen3.8 27B UD-Q5_K_M on lokinfer (docs/impl-notes/qwen38-27b-port-plan.md): the dashboard cases of
bench_qwen38_baselines.py CASES, the same timing protocol (bench_qwen3asr_baselines.timeit). Level 2 (forward pass).

  prefill T     one call: a T-token prompt (the long golden prompt's ids, repeated) at position 0 into fresh state,
                the last row's logits
  decode C=n    one step at context n: the state holds n tokens (prefilled in PREFILL_CHUNK chunks, untimed); every
                timed call writes attention row n again, so the context stays n (the Gated DeltaNet state keeps
                evolving: its cost does not depend on the values)

    scripts/lk-lock /tmp/lokinfer-bigmodel.lock .venv/bin/python bench/models/bench_qwen38.py [--variant opt]
        [--case "decode C=128" ...] [--opts '{"key": "value"}'] [--record]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "bench" / "models"))
import perfdb  # noqa: E402
from bench_qwen38_baselines import CASES, MODEL, golden  # noqa: E402
from bench_qwen3asr_baselines import timeit  # noqa: E402

IMPL = {"opt": "lokinfer", "basic": "lokinfer basic"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="opt", choices=["opt", "basic"])
    ap.add_argument("--case", nargs="+", default=None)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--drop-host", action="store_true", help="release the host weight arrays after the build")
    ap.add_argument("--opts", default="{}", help="JSON runtime settings over models/qwen38/runtime_options.json (A/B)")
    a = ap.parse_args()
    from models.qwen38 import model as M
    long_ids = golden("long")["prompt"].astype(np.int64)
    ids_of = lambda n: np.ascontiguousarray(np.resize(long_ids, n))  # as the MLX worker's ids_of
    sd = M.load_weights()
    opts = {**M.runtime_options("mac-gpu"), **json.loads(a.opts)}
    gen = M.build_generate(sd, a.variant, options=opts)
    if a.drop_host:  # 2026-12-18: the graph holds the GPU copies; drop the memory-mapped host arrays (no second copy)
        import gc
        sd.clear()
        gc.collect()
    state = perfdb.machine_state()
    for c in a.case or CASES:
        kind, arg = c.split(" ")
        if kind == "prefill":
            ids = ids_of(int(arg))
            st = M.state(len(ids))
            res = timeit(lambda: M.forward_logits(gen, ids, 0, st))
        else:
            n = int(arg.split("=")[1])
            ids = ids_of(n)
            st = M.state(n + 1)
            for s in range(0, n, M.PREFILL_CHUNK):
                M.forward_logits(gen, ids[s:s + M.PREFILL_CHUNK], s, st)
            tok = np.array([1234], np.int64)
            res = timeit(lambda: M.forward_logits(gen, tok, n, st))
        print(f"  {IMPL[a.variant]} {MODEL} {c}: {res['median_ms']:.2f} ms", flush=True)
        if a.record:
            perfdb.record(MODEL, "Mac GPU", c, IMPL[a.variant], res["median_ms"], state=state,
                          notes="bench/models/bench_qwen38.py")
        del st


if __name__ == "__main__":
    main()
