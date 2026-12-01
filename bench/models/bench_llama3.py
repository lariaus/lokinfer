"""Llama 3 f16 on lokinfer (docs/impl-notes/llama3-f16-port-plan.md): the dashboard cases of bench/perfdb.py
DEFAULT_META ("prefill T", "decode C=n"), the same timing protocol as the baselines (bench_llama3_baselines.py).

  prefill T     one call: a T-token prompt (real text ids) at position 0 into a fresh KV cache, the last row's logits
  prefill T@P   one call: a T-token chunk at position P over a P-token cache (filled untimed), the last row's logits
  decode C=n    one step at context n: the cache holds n tokens (prefilled in 2048-token chunks, untimed); every timed
                call writes row n again, so the context stays n

    scripts/lk-lock /tmp/lokinfer-bigmodel.lock scripts/lk-lock /tmp/lokinfer-macbench.lock \\
        .venv/bin/python bench/models/bench_llama3.py --size 8b|1b|8b-q8|8b-q4 [--variant opt] [--case "decode C=128" ...] [--token-io]
        [--record]

--token-io: decode cases on the token-in / token-out step (build_generate(token_io=True): the certified LM head).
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
from bench_llama3_baselines import MODELS, _ids  # noqa: E402
from bench_qwen3asr_baselines import timeit  # noqa: E402

IMPL = {"opt": "lokinfer", "basic": "lokinfer basic"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True, choices=["8b", "1b", "8b-q8", "8b-q4", "8b-q8_0", "8b-q4_k_m"])
    ap.add_argument("--variant", default="opt", choices=["opt", "basic"])
    ap.add_argument("--case", nargs="+", default=None)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--token-io", action="store_true")
    a = ap.parse_args()
    from models.llama3 import model as M
    cases = a.case or perfdb.DEFAULT_META["models"][MODELS[a.size]]["cases"]
    # weights copied into GPU-allocated memory (load_weights + build): 2026-11-15, the 8B decodes in 41 ms this way vs
    # 51-63 ms with the .lkm's mmapped no-copy weights (16 KB file pages for the GPU; see the plan doc, L12)
    if a.size in M.GGUF:  # the GGUF ports: the fold (+ row views for the basic graph)
        sd = M.load_weights_gguf(a.size)
    elif a.size in M.Q8:  # the 8-bit / 4-bit ports: the folded checkpoint for opt, the raw planes for basic
        sd = M.load_weights_q8_opt(a.size) if a.variant == "opt" else M.load_weights_q8(a.size)
    else:
        sd = M.load_weights(a.size)
    gen = M.build_generate(sd, a.size, "gpu", variant=a.variant, options=M.runtime_options("mac-gpu"))
    dec = M.build_generate(sd, a.size, "gpu", "opt", options=M.runtime_options("mac-gpu"), token_io=True) if a.token_io else None
    state = perfdb.machine_state()
    pos0 = np.array([0], np.int64)
    for c in cases:
        kind, arg = c.split(" ")
        if kind == "prefill" and "@" in arg:  # "prefill T@P": a T-token chunk at position P over a P-token cache (E2E
            # shapes: prompt-xl's later chunks, multiturn's new tokens; 2026-12-01). The cache is filled untimed; every
            # timed call rewrites rows P..P+T, so the context stays P
            t, p0 = (int(v) for v in arg.split("@"))
            ids = _ids(p0 + t)
            kv = M.kv_cache(a.size, p0 + t, "gpu")
            for s in range(0, p0, M.PREFILL_CHUNK):
                gen(np.ascontiguousarray(ids[s:min(p0, s + M.PREFILL_CHUNK)]), np.array([s], np.int64), kv).numpy()
            chunk, pp = np.ascontiguousarray(ids[p0:p0 + t]), np.array([p0], np.int64)
            res = timeit(lambda: gen(chunk, pp, kv).numpy())
        elif kind == "prefill":
            ids = _ids(int(arg))
            kv = M.kv_cache(a.size, len(ids), "gpu")
            res = timeit(lambda: gen(ids, pos0, kv).numpy())
        else:
            n = int(arg.split("=")[1])
            ids = _ids(n)
            kv = M.kv_cache(a.size, n + 1, "gpu")
            for s in range(0, n, M.PREFILL_CHUNK):
                gen(np.ascontiguousarray(ids[s:s + M.PREFILL_CHUNK]), np.array([s], np.int64), kv).numpy()
            tok, pos = np.array([1234], np.int64), np.array([n], np.int64)
            step = dec if dec is not None else gen
            res = timeit(lambda: step(tok, pos, kv).numpy())
        print(f"  {IMPL[a.variant]} {MODELS[a.size]} {c}: {res['median_ms']:.2f} ms", flush=True)
        if a.record:
            perfdb.record(MODELS[a.size], "Mac GPU", c, IMPL[a.variant], res["median_ms"], state=state,
                          notes="bench/models/bench_llama3.py" + (" --token-io (decode: the token-in / token-out step, certified LM head)" if dec is not None and kind == "decode" else ""))


if __name__ == "__main__":
    main()
