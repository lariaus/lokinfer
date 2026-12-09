"""lokinfer side of the iPhone Level 1 kernel scorecard (Llama 3.2 1B shapes), device-timed through LokiHost.

The reference side is MLX Swift's KernelBench (lokinfer-baselines/llama3-mlx-swift/App/KernelBench.swift, run with
scripts/ios_run_app.py ... -- --mlx-kernels W R case...); the case names here are the same, so the two outputs line up:
    gemm:M:op        one prefill GEMM with M rows: op = qkv (rms + GEMM) | o (+ res) | gateup (rms + GEMM + SwiGLU) |
                     down (+ res)
    attn:T:pos       causal attention, T new rows after pos cached keys (32 q heads, 8 kv heads, head dim 64)
    attnchain:pos:N  N dependent decode attentions at pos cached keys (output -> next query)
    chain:mlp        4 dependent decode steps rms + gate|up + SwiGLU -> down + res (distinct weights per step)
    chain:attn       4 dependent decode steps rms + qkv -> o + res (distinct weights per step)
    qlm:M:op / qenc:M:op / qattn:T:pos:N / qwattn:M:N   Qwen3-ASR-1.7B LM / encoder GEMMs (8 dependent calls), LM
                     attention (N dependent), encoder window attention (N repeats): see build_qwen
    chainm:op:M      the chain on M prefill rows (op mlp | attn; attn's o step has K = 3072 as MLX KernelBench's chain):
                     per-call overhead amortized over 8 GEMMs (2026-12-07: single few-row GEMM calls were overhead-bound)
Timing: the phone's own clock (RUN2: warm-up + iterations, no cable in the measurement), median ms per call; the
iPhone runtime options of models/llama3/runtime_options.json (lokinfer's own kernels only).

    scripts/lk-lock /tmp/lokinfer-phone.lock .venv/bin/python bench/external/iphone_kernel_race.py case [case ...]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lokinfer import localconfig  # noqa: E402
import lokinfer as lk  # noqa: E402,F811
from lokinfer.graph import current_graph  # noqa: E402
from lokinfer.ops import f16_gpu as F  # noqa: E402
from lokinfer.remote import RemoteDevice  # noqa: E402

D, FF, QKV, QH, KVH, HD = 2048, 8192, 3072, 32, 8, 64
W = KVH * HD
OPTS = {k: v for k, v in lk.runtime_options("llama3", "iphone-gpu").items() if not k.startswith("model.")}
OPTS.update(json.loads(os.environ.get("LK_OPTS", "{}")))  # A/B arms: LK_OPTS='{"key": "value"}' (never a record)
T = lambda a: lk.TensorType(lk.f16 if a.dtype == np.float16 else lk.i64, list(a.shape))
rng = np.random.default_rng(0)
h16 = lambda *s, sc=0.5: (rng.standard_normal(s) * sc).astype(np.float16)


def weights(n, k):
    return (rng.standard_normal((n, k)) / np.sqrt(k)).astype(np.float16)


def build(case):
    """-> (fn, numpy inputs, warmup, iters)"""
    p = case.split(":")
    g = (1 + 0.1 * rng.standard_normal(D)).astype(np.float16)
    if p[0] == "gemm":
        m, op = int(p[1]), p[2]
        it = (30, 5) if m >= 1024 else (60, 10)
        if op == "qkv":
            return (lambda x, g_, w: F.rmsnorm_gemm_nk_opt_f16_gpu(x, g_, w, 1e-5)), [h16(m, D), g, weights(QKV, D)], *it
        if op == "gateup":
            return (lambda x, g_, w: F.rmsnorm_gemm_swiglu_nk_opt_f16_gpu(x, g_, w, 1e-5)), [h16(m, D), g, weights(2 * FF, D)], *it
        k = FF if op == "down" else D
        return (lambda x, w, r: F.gemm_add_nk_opt_f16_gpu(x, w, r)), [h16(m, k), weights(D, k), h16(m, D)], *it
    if p[0] == "attn":
        t, pos = int(p[1]), int(p[2])
        it = (20, 4) if t >= 1024 else (60, 10)
        return (lambda q, kc, vc, ps: F.attention_gqa_opt_f16_gpu(q, kc, vc, ps, QH, KVH)), \
            [h16(t, QH * HD), h16(pos + t, W), h16(pos + t, W), np.array([pos], np.int64)], *it

    if p[0] == "attnchain":
        pos, n = int(p[1]), int(p[2]) if len(p) > 2 else 8

        def fn(q, kc, vc, ps):
            o = q
            for _ in range(n):
                o = F.attention_gqa_opt_f16_gpu(o, kc, vc, ps, QH, KVH)
            return o
        return fn, [h16(1, QH * HD), h16(pos + 1, W), h16(pos + 1, W), np.array([pos], np.int64)], 80, 20
    if p[0] == "chainm":  # chainm:mlp|attn:M (2026-12-07): MLX KernelBench's chain on M rows (o step K = 3072, as MLX's)
        steps, m = 4, int(p[2])
        if p[1] == "mlp":
            ws = [w for _ in range(steps) for w in (weights(2 * FF, D), weights(D, FF))]
        else:
            ws = [w for _ in range(steps) for w in (weights(QKV, D), weights(D, QKV))]
        sw = p[1] == "mlp"

        def fn(x, g_, *w):
            o = x
            for s in range(steps):
                h = (F.rmsnorm_gemm_swiglu_nk_opt_f16_gpu if sw else F.rmsnorm_gemm_nk_opt_f16_gpu)(o, g_, w[2 * s], 1e-5)
                o = F.gemm_add_nk_opt_f16_gpu(h, w[2 * s + 1], o)
            return o
        it = (20, 4) if m >= 1024 else (40, 8)
        return fn, [h16(m, D), g, *ws], *it
    if p[0] == "chain":
        steps = 4
        view = lambda v: current_graph().view(v, lk.TensorType(lk.f16, [1, D]))
        if p[1] == "mlp":
            ws = [w for _ in range(steps) for w in (weights(2 * FF, D), weights(D, FF))]

            def fn(x, g_, *w):
                o = x
                for s in range(steps):
                    h = F.rmsnorm_gemm_swiglu_nk_opt_f16_gpu(o, g_, w[2 * s], 1e-5)
                    o = F.gemm_add_nk_opt_f16_gpu(h, w[2 * s + 1], o)
                return o
        else:
            ws = [w for _ in range(steps) for w in (weights(QKV, D), weights(D, D))]

            def fn(x, g_, *w):
                o = x
                for s in range(steps):
                    q = view(F.rmsnorm_gemm_nk_opt_f16_gpu(o, g_, w[2 * s], 1e-5))  # the first D columns (q) feed o
                    o = F.gemm_add_nk_opt_f16_gpu(q, w[2 * s + 1], o)
                return o
        return fn, [h16(1, D), g, *ws], 80, 20
    if p[0] in ("qlm", "qenc"):  # Qwen3-ASR-1.7B (2026-12-09, S10 iPhone L1), 8 dependent calls (KernelBench: same)
        return build_qwen(p)
    if p[0] == "qattn":  # qattn:T:pos:N LM attention 16 q / 8 kv heads x 128, N dependent calls (output -> next q)
        t, pos, n = int(p[1]), int(p[2]), int(p[3])

        def fn(q, kc, vc, ps):
            o = q
            for _ in range(n):
                o = F.attention_gqa_opt_f16_gpu(o, kc, vc, ps, 16, 8)
            return o
        return fn, [h16(t, 2048), h16(pos + t, 1024), h16(pos + t, 1024), np.array([pos], np.int64)], 20, 4
    if p[0] == "qwattn":  # qwattn:M:N encoder window attention (16 heads x 64, 104-row windows), N repeats
        m, n = int(p[1]), int(p[2])
        return (lambda q: tuple(F.attention_window_qkv_opt_f16_gpu(q, 16, 104) for _ in range(n))), [h16(m, 3072)], 20, 4
    raise SystemExit(f"unknown case {case}")


def build_qwen(p):
    """qlm:M:op (LM: D 2048, FF 6144, qkv 4096; op qkv | o | gateup | down) / qenc:M:op (encoder: D 1024, FF 4096; op
    qkv | o | fc1 | fc2 | proj1 | proj2, LayerNorm merged into qkv / fc1 / proj1 as in the encoder graph): 8 dependent
    calls, o / down / fc2 feed their output back as the next residual, the others a zero-cost view of their output's
    first M x K elements as the next input."""
    m, op, enc, nch = int(p[1]), p[2], p[0] == "qenc", 8
    d, ff = (1024, 4096) if enc else (2048, 6144)
    n, k = ({"qkv": (3 * d, d), "o": (d, d), "fc1": (ff, d), "fc2": (d, ff), "proj1": (d, d), "proj2": (2048, d)} if enc
            else {"qkv": (4096, d), "o": (d, d), "gateup": (2 * ff, d), "down": (d, ff)})[op]
    view = lambda v: current_graph().view(v, lk.TensorType(lk.f16, [m, k]))
    res = op in ("o", "down", "fc2")
    x, h = h16(m, k), h16(m, n)
    gk = (1 + 0.1 * rng.standard_normal(k)).astype(np.float16)
    if not enc:
        wnk = weights(n, k)
        if res:
            def fn(x_, w_, h_):
                for _ in range(nch):
                    h_ = F.gemm_add_nk_opt_f16_gpu(x_, w_, h_)
                return h_
            return fn, [x, wnk, h], 20, 4
        f = F.rmsnorm_gemm_nk_opt_f16_gpu if op == "qkv" else F.rmsnorm_gemm_swiglu_nk_opt_f16_gpu

        def fn(x_, g_, w_):
            for _ in range(nch):
                x_ = view(f(x_, g_, w_, 1e-6))
            return x_
        return fn, [x, gk, wnk], 20, 4
    wkn = np.ascontiguousarray(weights(n, k).T)
    b = (0.1 * rng.standard_normal(n)).astype(np.float16)
    be = (0.1 * rng.standard_normal(k)).astype(np.float16)
    if res:
        f = F.gemm_bias_add_opt_f16_gpu if op == "o" else F.gemm_bias_add_clamp_opt_f16_gpu

        def fn(x_, w_, b_, h_):
            for _ in range(nch):
                h_ = f(x_, w_, b_, h_)
            return h_
        return fn, [x, wkn, b, h], 20, 4
    if op in ("qkv", "fc1", "proj1"):
        f = F.layernorm_gemm_bias_opt_f16_gpu if op == "qkv" else F.layernorm_gemm_bias_gelu_opt_f16_gpu

        def fn(x_, g_, be_, w_, b_):
            for _ in range(nch):
                x_ = view(f(x_, g_, be_, w_, b_, 1e-5))
            return x_
        return fn, [x, gk, be, wkn, b], 20, 4

    def fn(x_, w_, b_):
        for _ in range(nch):
            x_ = view(F.gemm_bias_opt_f16_gpu(x_, w_, b_))
        return x_
    return fn, [x, wkn, b], 20, 4


def options_for(case):
    """llama3 cases: OPTS; Qwen cases: qwen3_asr iphone-gpu options (encoder cases with the encoder graph's scoped keys)."""
    if not case.startswith("q"):
        return OPTS
    allo = lk.runtime_options("qwen3_asr", "iphone-gpu")
    o = {k: v for k, v in allo.items() if not k.startswith("model.") and ":" not in k}
    if case.startswith(("qenc", "qwattn")):
        o.update({k.split(":", 1)[1]: v for k, v in allo.items() if k.startswith("encoder:")})
    o.update(json.loads(os.environ.get("LK_OPTS", "{}")))
    return o


def main():
    host = f"{localconfig.require('iphone_udid')}.coredevice.local"
    try:
        dev = RemoteDevice.connect(host, timeout=600.0, retries=1)  # one attempt (refused at once if no host); the timeout is also the I/O timeout for big uploads
    except Exception as e:  # noqa: BLE001 - 2026-12-07: LokiHost not running (ios_run_app reinstalls it WITHOUT a launch):
        print(f"LokiHost not reachable ({e}); starting it (scripts/iphone_wait_nominal.py)", flush=True)  # start it
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "scripts" / "iphone_wait_nominal.py")], cwd=ROOT, check=True)
        dev = RemoteDevice.connect(host, timeout=600.0)
    print("device:", dev.state(), flush=True)
    for case in sys.argv[1:]:
        fn, a, warm, iters = build(case)
        mod = lk.compile(fn, input_types=[T(v) for v in a], options=options_for(case))
        mid = dev.load(mod)
        ins = [np.ascontiguousarray(v) for v in a]
        dts = []
        if os.environ.get("LK_DEVICE_INPUTS") == "1":  # inputs resident on the phone (as MLX's arrays), not sent per call
            for v in ins:
                t = dev.alloc_tensor(v.dtype, v.shape)
                dev.write_tensor(t, v)
                dts.append(t)
            ins = dts
        # 2026-12-07: time-based warm-up + iterations (the standard protocol: >= 1 s warm-up, >= 30 runs and >= 2 s);
        # the fixed counts (e.g. 20 + 4 calls for 1024-row attention) timed a GPU that had not clocked up (attn 1024@0
        # 1.27 ms here vs 0.58 ms under prof-lokinfer). warm / iters from build() are now only the probe.
        _, _, probe = dev.run2(mid, ins, return_outputs=False, warmup=2, iters=3)
        t = max(float(np.median(np.asarray(probe) / 1e9)), 1e-5)
        warm, iters = max(warm, int(np.ceil(1.0 / t))), max(30, int(np.ceil(2.0 / t)))
        print(f"  probe {t * 1e3:.4f} ms -> warm-up {warm}, iters {iters}", flush=True)
        _, _, times = dev.run2(mid, ins, return_outputs=False, warmup=warm, iters=iters)
        for t in dts:
            dev.free_tensor(t)
        ms = float(np.median(np.asarray(times) / 1e6))
        print(f"lokinfer {case:22s} {ms:8.3f} ms  (thermal {dev.state().get('thermal')})", flush=True)
        dev.free_model(mid)


if __name__ == "__main__":
    main()
