"""Llama 3.2 1B f16 on the iPhone GPU (docs/impl-notes/llama3-f16-port-plan.md): the optimized graph through LokiHost's
remote executor, the KV cache a device tensor on the phone.

1. verify: the golden cases' greedy tokens (prefill chunks + one run per decode step) = the reference sequence, or the
   first difference at a float64 near-tie (the rule of tests/models/test_llama3.py).
2. time: the dashboard cases, timed on the device (RUN2 warm-up + iterations: no cable in the measurement):
   prefill T = one call at position 0 (fresh rows every time), prefill T@P = a T-token chunk at position P over a
   P-token cache (E2E chunk shapes), decode C=n = one step at position n (the cache holds n
   tokens; every iteration rewrites row n).

    scripts/lk-lock /tmp/lokinfer-phone.lock .venv/bin/python bench/models/bench_llama3_iphone.py [--verify short medium]
        [--case "decode C=128" ...] [--token-io] [--record]

--token-io: decode steps (verify and the decode cases) on the token-in / token-out graph (build_generate(token_io=True):
the certified LM head, P11 of Qwen3-ASR: the same token as the dense head, docs/impl-notes/llama3-f16-port-plan.md).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "bench" / "models"))
import perfdb  # noqa: E402
from bench_llama3_baselines import MODELS, REF, _ids, golden_of  # noqa: E402

NEAR_TIE = 0.05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="1b", choices=["1b", "3b-q8", "3b-q4", "3b-q8_0", "3b-q4_k_m", "3b-mxfp8", "3b-mxfp4"])
    ap.add_argument("--verify", nargs="*", default=["short", "medium"])
    ap.add_argument("--case", nargs="+", default=None)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--token-io", action="store_true")
    ap.add_argument("--opt", nargs="*", default=[], help="runtime option overrides key=value (A/B runs)")
    ap.add_argument("--cool-each", action="store_true",
                    help="wait (idle, <= 300 s) until the phone is at thermal 'nominal' before EVERY case (2026-12-07: "
                         "without it the 3B sweeps reached 'fair' after ~3 cases and perfdb kept the older nominal rows)")
    a = ap.parse_args()
    if os.path.exists("/tmp/lokinfer-phone-disabled"):
        raise SystemExit("iPhone disabled by the user: " + open("/tmp/lokinfer-phone-disabled").read().strip())
    from lokinfer import localconfig
    from lokinfer.remote import RemoteDevice
    from models.llama3 import model as M
    size = a.size
    cfg = M.CONFIGS[size]
    # The Mac-heavy setup (fold / load the weights, build the graphs, upload them) under the Mac bench lock, released
    # before the device-timed loop (2026-11-28, user: run the iPhone and Mac benches in parallel). The timing loop is
    # device-side (RUN2 timestamps) and only sends small RPCs, so Mac timing runs can go on meanwhile. Callers take
    # only the phone lock now (LOKINFER_MACBENCH_LOCK_HELD=1: a caller still holding the macbench lock).
    mb = None
    if os.environ.get("LOKINFER_MACBENCH_LOCK_HELD") != "1":
        import fcntl
        mb = open("/tmp/lokinfer-macbench.lock", "a")
        fcntl.flock(mb, fcntl.LOCK_EX)
    sd = M.load_weights_mx(size) if size in M.MX else M.load_weights_gguf(size) if size in M.GGUF else M.load_weights_q8_opt(size) if size in M.Q8 else M.load_weights(size)
    opts = dict(M.runtime_options("iphone-gpu"), **dict(o.split("=", 1) for o in a.opt))
    gen = M.build_generate(sd, size, "gpu", "opt", options=opts)
    dev = RemoteDevice.connect(f"{localconfig.require('iphone_udid')}.coredevice.local", timeout=900.0)
    print("device:", dev.state(), flush=True)
    t0 = time.time()
    mid = dev.load(gen)
    did = dev.load(M.build_generate(sd, size, "gpu", "opt", options=opts, token_io=True)) if a.token_io else None
    print(f"model loaded on the phone ({time.time() - t0:.0f} s)", flush=True)
    del gen, sd  # the Mac-side weights / graphs are on the phone now: free them (a Mac big-model job may run in parallel)
    import gc
    gc.collect()
    if mb is not None:
        mb.close()  # releases the Mac bench lock: the rest is device-timed
    W = cfg.kv_heads * cfg.head_dim

    def kv(cap):
        return dev.alloc_tensor(np.float16, (cfg.layers, 2, cap, W))

    def run(ids, pos, kvt, **kw):
        return dev.run2(mid, [np.ascontiguousarray(ids, np.int64), np.array([pos], np.int64), kvt], **kw)

    for case in a.verify:
        g = golden_of(size, case)
        ids, gold = g["prompt"], g["tokens"].tolist()
        kvt = kv(len(ids) + len(gold))
        for s in range(0, len(ids), M.PREFILL_CHUNK):
            logits = np.asarray(run(ids[s:s + M.PREFILL_CHUNK], s, kvt)[0][0]).reshape(-1)
        toks, pos = [], len(ids)
        while True:
            t = int(logits.argmax())
            toks.append(t)
            if t in M.EOS or len(toks) >= len(gold):
                break
            if did is not None:
                t2 = int(np.asarray(dev.run2(did, [np.array([t], np.int64), np.array([pos], np.int64), kvt])[0][0]).reshape(-1)[0])
                logits = np.zeros(cfg.vocab, np.float32)
                logits[t2] = 1.0
            else:
                logits = np.asarray(run(np.array([t]), pos, kvt)[0][0]).reshape(-1)
            pos += 1
        dev.free_tensor(kvt)
        if toks != gold:
            i = next((k for k, (x, y) in enumerate(zip(toks, gold)) if x != y), min(len(toks), len(gold)))
            m = float(g["g_true_margin"][i]) if i < len(g["g_true_margin"]) else float("inf")
            assert m < NEAR_TIE, f"iPhone {case}: first difference at token {i}, f64 gap {m:.3f}"
            print(f"verify {case}: OK (first difference at token {i}, a near-tie: gap {m:.4f})", flush=True)
        else:
            print(f"verify {case}: OK ({len(toks)} tokens identical)", flush=True)

    cases = a.case or perfdb.DEFAULT_META["models"][MODELS[size]]["cases"]
    state = {"thermal": dev.state().get("thermal"), "low_power_mode": dev.state().get("low_power_mode")}
    for c in cases:
        if a.cool_each:
            t0 = time.time()
            while dev.state().get("thermal") != "nominal" and time.time() - t0 < 300:
                time.sleep(15)
            state = {"thermal": dev.state().get("thermal"), "low_power_mode": dev.state().get("low_power_mode")}
            print(f"  cooled {time.time() - t0:.0f} s -> {state['thermal']}", flush=True)
        kind, arg = c.split(" ")
        if kind == "prefill" and "@" in arg:  # "prefill T@P": a T-token chunk over a P-token cache (filled untimed)
            T, p0 = (int(v) for v in arg.split("@"))
            kvt = kv(p0 + T)
            allids = _ids(p0 + T)
            for s in range(0, p0, M.PREFILL_CHUNK):
                run(allids[s:min(p0, s + M.PREFILL_CHUNK)], s, kvt, return_outputs=False)
            ids, pos = allids[p0:p0 + T], p0
        elif kind == "prefill":
            T = int(arg)
            kvt = kv(T)
            ids, pos = _ids(T), 0
        else:
            n = int(arg.split("=")[1])
            kvt = kv(n + 1)
            pre = _ids(n)
            for s in range(0, n, M.PREFILL_CHUNK):
                run(pre[s:s + M.PREFILL_CHUNK], s, kvt, return_outputs=False)
            ids, pos = np.array([1234]), n
        # 2026-11-28: >= 30 runs and >= ~2 s of timed work per median, >= ~1 s of warm-up (the benchmarking rule; 20
        # decode runs after 3 warm-ups scattered C=8192 over 28.07-29.30 ms while the profiler's 71-call median was 27.70)
        if kind == "prefill":
            iters, warm = (5, 2) if T >= 2048 else (30, 5)
        else:
            iters, warm = 80, 40
        if kind == "decode" and did is not None:
            _, _, times = dev.run2(did, [ids.astype(np.int64), np.array([pos], np.int64), kvt], return_outputs=False,
                                   warmup=warm, iters=iters)
        else:
            _, _, times = run(ids, pos, kvt, return_outputs=False, warmup=warm, iters=iters)
        ms = float(np.median(np.asarray(times) / 1e6))
        dev.free_tensor(kvt)
        st = dev.state()
        print(f"  lokinfer iPhone GPU {c}: {ms:.2f} ms (thermal {st.get('thermal')})", flush=True)
        if a.record:
            perfdb.record(MODELS[size], "iPhone GPU", c, "lokinfer", ms,
                          state={"thermal": st.get("thermal"), "low_power_mode": st.get("low_power_mode")},
                          notes="bench/models/bench_llama3_iphone.py (device-timed RUN2" +
                                ("; decode: the token-in / token-out step, certified LM head)" if did is not None and kind == "decode" else ")"))
    dev.free_model(mid)
    if did is not None:
        dev.free_model(did)
    dev.close()


if __name__ == "__main__":
    main()
