"""Gemma 4 QAT Q4_0 on lokinfer: 31B (--model gemma4, default; docs/impl-notes/gemma4-31b-port-plan.md) or 26B-A4B MoE
(--model gemma4moe; gemma4-26b-port-plan.md): the dashboard cases of
bench_gemma4_baselines.py CASES, the same timing protocol (bench_qwen3asr_baselines.timeit).

  prefill T     one call: a T-token prompt (the long golden prompt's ids, repeated) at position 0 into fresh caches,
                the last row's logits
  prefill T@P   a T-token chunk over P cached tokens (prefilled in PREFILL_CHUNK chunks, untimed); every timed call
                rewrites rows P .. P + T - 1 with the same tokens ("--case e2e" = the 26B E2E shapes, G26X.6)
  decode C=n    one step at context n: the caches hold n tokens (prefilled in PREFILL_CHUNK chunks, untimed); every
                timed call writes row n again, so the context stays n

    scripts/lk-lock /tmp/lokinfer-bigmodel.lock .venv/bin/python bench/models/bench_gemma4.py [--model gemma4moe] [--variant opt]
        [--case "decode C=128" ...] [--opts '{"key": "value"}'] [--record]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "bench" / "models"))
import perfdb  # noqa: E402
import bench_gemma4_baselines as B  # noqa: E402
from bench_gemma4_baselines import CASES  # noqa: E402
from bench_qwen3asr_baselines import timeit  # noqa: E402

IMPL = {"opt": "lokinfer", "basic": "lokinfer basic"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma4", choices=list(B.MODELS))
    ap.add_argument("--variant", default="opt", choices=["opt", "basic"])
    ap.add_argument("--case", nargs="+", default=None)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--opts", default="{}", help="JSON runtime settings over models/<model>/runtime_options.json (A/B)")
    a = ap.parse_args()
    import importlib
    import json
    M = importlib.import_module(f"models.{a.model}.model")
    MODEL, B.GOLD = B.MODELS[a.model][0], B.MODELS[a.model][3]
    B.REF = B.REF_ROOT / a.model / "ref"
    long_ids = B.golden("long")["prompt"].astype(np.int64)
    ids_of = lambda n: np.ascontiguousarray(np.resize(long_ids, n))  # as the MLX worker's ids_of
    sd = M.load_weights()
    opts = {**M.runtime_options("mac-gpu"), **json.loads(a.opts)}
    gen = M.build_generate(sd, a.variant, options=opts)
    state = perfdb.machine_state()
    for c in (B.E2E_CASES if a.case == ["e2e"] else a.case or CASES):
        kind, arg = c.split(" ")
        if kind == "prefill" and "@" in arg:  # T@P: a T-token chunk over P cached tokens (rows P.. rewritten each call)
            T, P = map(int, arg.split("@"))
            ids = ids_of(P + T)
            kv = M.kv_cache(P + T, a.variant)
            for s in range(0, P, M.PREFILL_CHUNK):
                M.forward_logits(gen, ids[s:min(s + M.PREFILL_CHUNK, P)], s, kv)
            res = timeit(lambda: M.forward_logits(gen, ids[P:], P, kv))
        elif kind == "prefill":
            ids = ids_of(int(arg))
            kv = M.kv_cache(len(ids), a.variant)
            res = timeit(lambda: M.forward_logits(gen, ids, 0, kv))
        else:
            n = int(arg.split("=")[1])
            ids = ids_of(n)
            kv = M.kv_cache(n + 1, a.variant)
            for s in range(0, n, M.PREFILL_CHUNK):
                M.forward_logits(gen, ids[s:s + M.PREFILL_CHUNK], s, kv)
            tok = np.array([1234], np.int64)
            res = timeit(lambda: M.forward_logits(gen, tok, n, kv))
        print(f"  {IMPL[a.variant]} {MODEL} {c}: {res['median_ms']:.2f} ms", flush=True)
        if a.record:
            perfdb.record(MODEL, "Mac GPU", c, IMPL[a.variant], res["median_ms"], state=state,
                          notes="bench/models/bench_gemma4.py")
        del kv


if __name__ == "__main__":
    main()
