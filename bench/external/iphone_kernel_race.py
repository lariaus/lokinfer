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
from lokinfer.remote import Generated, RemoteDevice  # noqa: E402

D, FF, QKV, QH, KVH, HD = 2048, 8192, 3072, 32, 8, 64
W = KVH * HD
OPTS = {k: v for k, v in lk.runtime_options("llama3", "iphone-gpu").items() if not k.startswith("model.")}
OPTS.update(json.loads(os.environ.get("LK_OPTS", "{}")))  # A/B arms: LK_OPTS='{"key": "value"}' (never a record)
T = lambda a: lk.TensorType({np.dtype(np.float16): lk.f16, np.dtype(np.float32): lk.f32, np.dtype(np.int32): lk.i32}.get(a.dtype, lk.i64), list(a.shape))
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
    if p[0] in ("qlm", "qenc", "qenk"):  # Qwen3-ASR-1.7B (2026-12-09, S10 iPhone L1), 8 dependent calls (KernelBench: same)
        return build_qwen(p)
    if p[0] in ("qlmg", "qlmr"):  # 2026-12-11 split of qlm:M:qkv (ours only, for iphone_tune): qlmg:M = its GEMM alone
        m, d = int(p[1]), 2048  # (zero bias, no rmsnorm), qlmr:M = its rmsnorm alone; 8 dependent calls like qlm
        view = lambda v: current_graph().view(v, lk.TensorType(lk.f16, [m, d]))
        gk = (1 + 0.1 * rng.standard_normal(d)).astype(np.float16)
        if p[0] == "qlmr":
            def fn(x_, g_):
                for _ in range(8):
                    x_ = F.rmsnorm_f16_gpu(x_, g_, 1e-6)
                return x_
            return fn, [h16(m, d), gk], 20, 4
        b0 = np.zeros(4096, np.float16)

        def fn(x_, w_, b_):
            for _ in range(8):
                y = F.gemm_bias_nk_opt_f16_gpu(x_, w_, b_)
                x_ = view(y)
            return y
        return fn, [h16(m, d), weights(4096, d), b0], 20, 4
    if p[0] == "qattn":  # qattn:T:pos:N LM attention 16 q / 8 kv heads x 128, N dependent calls (output -> next q)
        t, pos, n = int(p[1]), int(p[2]), int(p[3])

        def fn(q, kc, vc, ps):
            o = q
            for _ in range(n):
                o = F.attention_gqa_opt_f16_gpu(o, kc, vc, ps, 16, 8)
            return o
        return fn, [h16(t, 2048), h16(pos + t, 1024), h16(pos + t, 1024), np.array([pos], np.int64)], 20, 4
    if p[0] in ("gnt", "gnn"):  # gnt|gnn:M:N:K (2026-12-11) 8 chained residual GEMMs, B [N, K] (nt) vs [K, N] (nn, + bias):
        # is the encoder's [K, N] weight layout slower than the transposed-B path at big M? (ours only, no MLX twin)
        m, n, k = int(p[1]), int(p[2]), int(p[3])
        x, h = h16(m, k), h16(m, n)
        if p[0] == "gnt":
            def fn(x_, w_, h_):
                for _ in range(8):
                    h_ = F.gemm_add_nk_opt_f16_gpu(x_, w_, h_)
                return h_
            return fn, [x, weights(n, k), h], 20, 4
        b_ = np.zeros(n, np.float16)

        def fn(x_, w_, b2, h_):
            for _ in range(8):
                h_ = F.gemm_bias_add_opt_f16_gpu(x_, w_, b2, h_)
            return h_
        return fn, [x, np.ascontiguousarray(weights(n, k).T), b_, h], 20, 4
    if p[0] == "qwattnc":  # qwattnc:M:N (2026-12-10) the window attention as a CHAIN: repeat i + 1's q = repeat i's output
        # (concat(out, kv) -- the same copy on both sides; KernelBench's qwattn repeats were independent and MLX overlaps
        # them on the GPU, while the model runs them layer after layer)
        m, n = int(p[1]), int(p[2])

        def fn(q_, kv_):
            x = F.concat_cols_f16_gpu(q_, kv_)
            for i in range(n):
                y = F.attention_window_qkv_opt_f16_gpu(x, 16, 104)
                if i + 1 < n:  # MLX evaluates y only: no trailing concat
                    x = F.concat_cols_f16_gpu(y, kv_)
            return y
        return fn, [h16(m, 1024), h16(m, 2048)], 20, 4
    if p[0] == "qwattn":  # qwattn:M:N encoder window attention (16 heads x 64, 104-row windows), N repeats
        m, n = int(p[1]), int(p[2])
        return (lambda q: tuple(F.attention_window_qkv_opt_f16_gpu(q, 16, 104) for _ in range(n))), [h16(m, 3072)], 20, 4
    if p[0] in ("qlmattnc", "qlmattnd"):  # qlmattnd = the MLX side with one cache per call (fairness audit); ours: one
        # in-place cache either way (the model's per-layer caches are written in place too)
        # qlmattnc:T:pos:N (2026-12-11) qlmattn as a CHAIN (call i + 1's q = call i's output,
        # concatenated with k | v: the same copy on both sides; KernelBench's qlmattn calls were independent and MLX's
        # concurrent encoder overlapped them). Cache rows to pos + T rounded to 256 (the model's cache / mlx-lm steps)
        t, pos, n = int(p[1]), int(p[2]), int(p[3])
        cap = (pos + t + 255) // 256 * 256

        def fn(q_, kv_, qg, kg, ps, kc, vc):
            x = F.concat_cols_f16_gpu(q_, kv_)
            for i in range(n):
                y = F.attention_qkv_opt_f16_gpu(x, qg, kg, ps, kc, vc)
                if i + 1 < n:
                    x = F.concat_cols_f16_gpu(y, kv_)
            return y
        a = [h16(t, 2048), h16(t, 2048), (1 + 0.1 * rng.standard_normal(128)).astype(np.float16),
             (1 + 0.1 * rng.standard_normal(128)).astype(np.float16), np.array([pos], np.int64), h16(cap, 1024),
             h16(cap, 1024)]
        return fn, a, 20, 4, [None] * 5 + [lk.MutableType(lk.f16, [cap, 1024]), lk.MutableType(lk.f16, [cap, 1024])]
    if p[0] == "qlmattn":  # qlmattn:T:pos:N (2026-12-10) the LM attention op the graph runs: attention_qkv_opt (QK-norm +
        # RoPE + K / V written at pos.. + GQA attention), N calls through the cache (KernelBench: mlx-qwen3-asr's)
        t, pos, n = int(p[1]), int(p[2]), int(p[3])
        cap = (pos + t + 255) // 256 * 256  # the model's cache holds rows past pos + t (MLX KVCache: steps of 256)
        fn = lambda q, qg, kg, ps, kc, vc: tuple(F.attention_qkv_opt_f16_gpu(q, qg, kg, ps, kc, vc) for _ in range(n))
        a = [h16(t, 4096), (1 + 0.1 * rng.standard_normal(128)).astype(np.float16),
             (1 + 0.1 * rng.standard_normal(128)).astype(np.float16), np.array([pos], np.int64), h16(cap, 1024), h16(cap, 1024)]
        return fn, a, 20, 4, [None, None, None, None, lk.MutableType(lk.f16, [cap, 1024]), lk.MutableType(lk.f16, [cap, 1024])]
    if p[0] in ("qemb", "qembdev"):  # qemb:T:N N independent lookups in the 151936 x 2048 table (KernelBench: tab[ids])
        t, n = int(p[1]), int(p[2])
        f = F.embedding_f16_gpu if p[0] == "qemb" else F.embedding_dev_f16_gpu
        global _qtab
        if "_qtab" not in globals():  # one table per run (fixed seed): resident on the phone once (main's _resident)
            _qtab = (np.random.default_rng(0).standard_normal((151936, 2048)) * 0.02).astype(np.float16)
        tab = _qtab
        return (lambda i_, t_: tuple(f(i_, t_) for _ in range(n))), [rng.integers(0, 151936, t).astype(np.int64), tab], 20, 4
    if p[0] == "qscatter":  # qscatter:T:NA:N audio rows into the prompt embeddings, N dependent calls
        t, na, n = int(p[1]), int(p[2]), int(p[3])
        ids = np.full(t, 100, np.int64)
        ids[3:3 + na] = 151676

        def fn(x_, i_, a_):
            for _ in range(n):
                x_ = F.scatter_audio_f16_gpu(x_, i_, a_, 151676)
            return x_
        return fn, [h16(t, 2048), ids, h16(na, 2048)], 20, 4
    if p[0] == "qaddpos":  # qaddpos:n:N encoder positional add (n chunks x 13 tokens), N dependent calls through a view
        n, nc = int(p[1]), int(p[2])

        def fn(x_, p_):
            for _ in range(nc):
                y = F.add_pos_prefix_f16_gpu(x_, p_, n * 13)
                x_ = current_graph().view(y, lk.TensorType(lk.f16, [n, 13, 1024]))
            return y
        return fn, [h16(n, 13, 1024), h16(13, 1024)], 20, 4
    if p[0] == "qcnn":  # qcnn:n conv stem on n 100-frame chunks (features f32[n, 128, 100])
        n, co = int(p[1]), 480
        a = [rng.standard_normal((n, 128, 100)).astype(np.float32), (rng.standard_normal((co, 3, 3, 1)) / 3).astype(np.float16),
             (0.1 * rng.standard_normal(co)).astype(np.float16)]
        for _ in range(2):
            a += [(rng.standard_normal((co, 3, 3, co)) / np.sqrt(9 * co)).astype(np.float16), (0.1 * rng.standard_normal(co)).astype(np.float16)]
        a.append((rng.standard_normal((16 * co, 1024)) / np.sqrt(16 * co)).astype(np.float16))
        return (lambda *xs: F.audio_cnn_opt_f16_gpu(*xs)), a, 20, 4
    if p[0] == "qrms":  # qrms:M:N standalone RMSNorm (LM width), N dependent calls (1 row: the graph's rmsnorm_row_opt)
        m, n = int(p[1]), int(p[2])
        norm = F.rmsnorm_row_opt_f16_gpu if m == 1 else F.rmsnorm_f16_gpu

        def fn(x_, g_):
            for _ in range(n):
                x_ = norm(x_, g_, 1e-6)
            return x_
        return fn, [h16(m, 2048), (1 + 0.1 * rng.standard_normal(2048)).astype(np.float16)], 20, 4
    if p[0] in ("qhead", "qrmshead"):  # qhead:N / qrmshead:N the LM head on one row + argmax, N independent calls, on the
        # REAL tied head + cert tables and a real final hidden row (s30's last prompt row; the certified screen's cost
        # depends on the data): qhead = the prefill head lm_head_last_opt + argmax_f32, qrmshead = the decode's fused
        # rmsnorm_lm_head_argmax_cert_opt fed the raw row (normed row / gamma: same direction), as the Mac race
        n = int(p[1])
        qd = Path.home() / ".cache/lokinfer/qwen3asr"
        global _qhead
        if "_qhead" not in globals():
            _qhead = [np.ascontiguousarray(np.load(qd / "weights_f16/embed.npy"))] + [
                np.ascontiguousarray(np.load(qd / f"weights_f16_cert/embed.cert.{k}.npy")) for k in ("codes", "scales", "norms")]
        tab, codes, scales, norms = _qhead
        xn = np.load(qd / "bench/hidden/s30_last.npy").astype(np.float16).reshape(1, 2048)
        if p[0] == "qhead":
            return (lambda x_, t_: tuple(F.argmax_f32_gpu(F.lm_head_last_opt_f16_gpu(x_, t_)) for _ in range(n))), [xn, tab], 20, 4
        g = np.load(qd / "weights_f16/lm.norm.g.npy").astype(np.float16)
        xr = (xn.astype(np.float32) / np.where(g == 0, 1, g).astype(np.float32)).astype(np.float16)
        fn = lambda x_, g_, t_, c_, s_, n_: tuple(F.rmsnorm_lm_head_argmax_cert_opt_f16_gpu(x_, g_, t_, c_, s_, n_, eps=1e-6)
                                                  for _ in range(n))
        return fn, [xr, g, tab, codes, scales, norms], 20, 4
    raise SystemExit(f"unknown case {case}")


def build_qwen(p):
    """qlm:M:op (LM: D 2048, FF 6144, qkv 4096; op qkv | o | gateup | down) / qenc:M:op (encoder: D 1024, FF 4096; op
    qkv | o | fc1 | fc2 | proj1 | proj2, LayerNorm merged into qkv / fc1 / proj1 as in the encoder graph): 8 dependent
    calls, o / down / fc2 feed their output back as the next residual, the others a zero-cost view of their output's
    first M x K elements as the next input."""
    m, op, enc, nch = int(p[1]), p[2], p[0] in ("qenc", "qenk"), 8
    # [N, K] encoder weights + *_nk_opt ops (2026-12-11): qenk always, qenc when the model runs them (model.enc_weights)
    enk = p[0] == "qenk" or (enc and dict(lk.runtime_options("qwen3_asr", "iphone-gpu"),
                                          **json.loads(os.environ.get("LK_OPTS", "{}"))).get("model.enc_weights") == "nk")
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

        def fn(x_, g_, w_):  # the graph returns the last call's own output (a view cannot be a remote output)
            for _ in range(nch):
                y = f(x_, g_, w_, 1e-6)
                x_ = view(y)
            return y
        return fn, [x, gk, wnk], 20, 4
    wkn = weights(n, k) if enk else np.ascontiguousarray(weights(n, k).T)
    sx = "_nk" if enk else ""
    b = (0.1 * rng.standard_normal(n)).astype(np.float16)
    be = (0.1 * rng.standard_normal(k)).astype(np.float16)
    if res:
        f = getattr(F, f"gemm_bias_add{sx}_opt_f16_gpu" if op == "o" else f"gemm_bias_add_clamp{sx}_opt_f16_gpu")

        def fn(x_, w_, b_, h_):
            for _ in range(nch):
                h_ = f(x_, w_, b_, h_)
            return h_
        return fn, [x, wkn, b, h], 20, 4
    if op in ("qkv", "fc1", "proj1"):
        f = getattr(F, f"layernorm_gemm_bias{sx}_opt_f16_gpu" if op == "qkv" else f"layernorm_gemm_bias_gelu{sx}_opt_f16_gpu")

        def fn(x_, g_, be_, w_, b_):
            for _ in range(nch):
                y = f(x_, g_, be_, w_, b_, 1e-5)
                x_ = view(y)
            return y
        return fn, [x, gk, be, wkn, b], 20, 4

    def fn(x_, w_, b_):
        for _ in range(nch):
            y = getattr(F, f"gemm_bias{sx}_opt_f16_gpu")(x_, w_, b_)
            x_ = view(y)
        return y
    return fn, [x, wkn, b], 20, 4


def options_for(case):
    """llama3 cases: OPTS; Qwen cases: qwen3_asr iphone-gpu options (each case with its graph's scoped keys)."""
    if not case.startswith("q"):
        return OPTS
    allo = lk.runtime_options("qwen3_asr", "iphone-gpu")
    o = {k: v for k, v in allo.items() if not k.startswith("model.") and ":" not in k}
    g = "encoder:" if case.startswith(("qenc", "qenk", "qwattn")) else "generate:"  # the LM graph's scope (model.py)
    o.update({k.split(":", 1)[1]: v for k, v in allo.items() if k.startswith(g)})
    o.update(json.loads(os.environ.get("LK_OPTS", "{}")))
    return {k: v for k, v in o.items() if not k.startswith("model.")}  # model.* = graph-build choices (LK_OPTS too)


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
    for case in sys.argv[1:]:  # 2026-12-10: one failing case (e.g. a kernel the installed LokiHost lacks) no longer ends the run
        try:
            race_one(dev, case)
        except Exception as e:  # noqa: BLE001
            print(f"lokinfer-error {case} {type(e).__name__}: {str(e)[:200]}", flush=True)


def gen_input(v, j):
    """random float input -> made ON the phone (remote.Generated): normal with v's mean / std; big ones (weights,
    tables) uniform with the same mean / std (one hash per element: cheap on the phone CPU) (2026-12-10)"""
    x = v.astype(np.float32)
    m, sd = float(x.mean()), float(x.std())
    if v.size < (1 << 22):
        return Generated(v.shape, seed=1000 + j, dtype=v.dtype, dist="normal", a=m, b=sd)
    return Generated(v.shape, seed=1000 + j, dtype=v.dtype, dist="uniform", a=m - 1.7320508 * sd, b=m + 1.7320508 * sd)


_resident = {}  # big inputs (>= 64 MB, e.g. the 622 MB Qwen embedding table) uploaded once, shared by every case of a run


def race_one(dev, case):
    if True:
        fn, a, warm, iters, *ty = build(case)  # optional 5th: per-input type overrides (mutable caches), None = T(v)
        ty = ty[0] if ty else [None] * len(a)
        mod = lk.compile(fn, input_types=[t_ or T(v) for v, t_ in zip(a, ty)], options=options_for(case))
        mid = dev.load(mod)
        ins = [np.ascontiguousarray(v) for v in a]
        muts = []  # mutable inputs (KV caches) must be device tensors on the remote
        for j, (v, t_) in enumerate(zip(list(ins), ty)):
            if isinstance(t_, lk.MutableType):
                dt = dev.alloc_tensor(v.dtype, v.shape)
                dev.write_tensor(dt, v)
                ins[j] = dt
                muts.append(dt)
        # 2026-12-10: float inputs are random data -> generate them ON the phone from a seed (remote.Generated, same
        # mean / std as the Mac-side array): nothing crosses the cable (was 27-55 MB per GEMM case sent twice, and the
        # 622 MB embedding table re-sent every chunk). Ints (ids, positions) stay as sent (tiny, must be valid).
        # LK_UPLOAD_INPUTS=1 = the old upload path.
        for j, v in enumerate(ins):
            if not isinstance(v, np.ndarray):
                continue
            if v.dtype.kind == "f" and v.size >= 4096 and not os.environ.get("LK_UPLOAD_INPUTS") and not os.environ.get("LK_DEVICE_INPUTS"):
                x = v.astype(np.float32)
                ins[j] = gen_input(v, j)
                continue
            if v.nbytes >= 64 << 20 and not os.environ.get("LK_DEVICE_INPUTS"):
                key = (v.dtype.str, v.shape, hash(v[:4].tobytes()))
                if key not in _resident:
                    _resident[key] = dev.alloc_tensor(v.dtype, v.shape)
                    dev.write_tensor(_resident[key], v)
                ins[j] = _resident[key]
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
        # 2026-12-10 (Qwen L1 sweep): heavy cases heated the phone to "serious" mid-run (throttled rows): wait (max 300 s)
        # for nominal / fair before timing each case; KernelBench waits the same way (ProcessInfo.thermalState)
        import time as _t
        tw = _t.time()
        while dev.state().get("thermal") not in ("nominal", "fair") and _t.time() - tw < 60:  # was 300 s (2026-12-10)
            _t.sleep(2)
        _, _, probe = dev.run2(mid, ins, return_outputs=False, warmup=2, iters=3)
        t = max(float(np.median(np.asarray(probe) / 1e9)), 1e-5)
        # 2026-12-10: >= 30 runs and >= 1 s timed (was >= 2 s): MLX's KernelBench timeit stops at 30 runs, so heavy cases
        # (20 ms GEMM chains) ran ~3x the GPU work on our side and heated the phone to 'serious' (13 / 60 rows rejected)
        warm, iters = max(warm, int(np.ceil(1.0 / t))), max(30, int(np.ceil(1.0 / t)))
        print(f"  probe {t * 1e3:.4f} ms -> warm-up {warm}, iters {iters}", flush=True)
        _, _, times = dev.run2(mid, ins, return_outputs=False, warmup=warm, iters=iters)
        for t in dts + muts:
            dev.free_tensor(t)
        ms = float(np.median(np.asarray(times) / 1e6))
        print(f"lokinfer {case:22s} {ms:8.3f} ms  (thermal {dev.state().get('thermal')})", flush=True)
        dev.free_model(mid)


if __name__ == "__main__":
    main()
