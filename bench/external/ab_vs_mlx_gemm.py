"""(bench/external/ab_vs_mlx_gemm.py) Llama 3.1 8B layer GEMMs, lokinfer vs MLX IN-PROCESS interleaved (2026-12-03, after
the MLX removal: our GEMMs run on kernels/gpu/lk_mma.h). MLX is a separate library in the same Python process (never
inside lokinfer), computing the same thing the way mlx-lm does: rms_norm + matmul (qkv), matmul + residual (o, down),
rms_norm + matmul + silu(g) * u (gate|up). Ours: the fused ops the Llama model runs (rmsnorm_gemm_nk_opt,
gemm_add_nk_opt, rmsnorm_gemm_swiglu_nk_opt) with the model's mac-gpu runtime options.
Method as ab_vs_mlx_attention.py: 2 s warm-up, alternating blocks (BLOCK_S seconds), per block the median call time
(until the result is synced), reports the median over blocks and ours / MLX.
Setup: the scratch venv with mlx + our editable build (see ab_vs_mlx_attention.py).
usage: <venv>/bin/python bench/external/ab_vs_mlx_gemm.py "2048,1024,256,48" [qkv,o,gateup,down] [BLOCKS]
       MODEL=qwen3-asr ... "250,400" (Qwen3-ASR-1.7B LM: D 2048, FF 6144, qkv 4096)"""
import json, os, sys, time, statistics
from pathlib import Path
import numpy as np
import mlx.core as mx
import lokinfer as lk
from lokinfer import _lokinfer as C
from lokinfer.ops import f16_gpu as F

rows = [int(v) for v in sys.argv[1].split(",")]
ops = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] else ["qkv", "o", "gateup", "down"]
blocks = int(sys.argv[3]) if len(sys.argv) > 3 else 10
block_s = float(os.environ.get("BLOCK_S", "1.0"))
reps = int(os.environ.get("REPS", "1"))  # REPS > 1: that many independent calls per evaluation / compiled graph (host overhead amortized; times per call)
# MODEL=qwen3-asr: Qwen3-ASR-1.7B's LM shapes (S10 prefill lead, docs/impl-notes/research-asr-e2e/s10-prefill-mid-m.md)
MODEL = os.environ.get("MODEL", "llama3-8b")
opts = {k: v for k, v in lk.runtime_options("qwen3_asr" if MODEL == "qwen3-asr" else "llama3", "mac-gpu").items()
        if not k.startswith("model.")}  # model.* = Python-side
opts.update(json.loads(os.environ.get("OURS_OPTS", "{}")))  # arm overrides for tuning, e.g. OURS_OPTS='{"f16.steel_big_min_rows": "128"}'
D, FF, QKV, QO = (2048, 6144, 4096, 2048) if MODEL == "qwen3-asr" else (4096, 14336, 6144, 4096)  # QO: q / o width
rng = np.random.default_rng(0)
W = {"qkv": (QKV, D), "o": (D, QO), "gateup": (2 * FF, D), "down": (D, FF)}
wn = {k: (rng.standard_normal(s) / np.sqrt(s[1])).astype(np.float16) for k, s in W.items()}
gn = (1 + 0.1 * rng.standard_normal(D)).astype(np.float16)
mw = {k: mx.array(v) for k, v in wn.items()}
mg = mx.array(gn)
lw = {k: lk.from_numpy(v, device="gpu") for k, v in wn.items()}
lg = lk.from_numpy(gn, device="gpu")
T = lambda a: lk.TensorType(a.dtype, list(a.shape))
print(f"{'case':<16}{'ours ms':>10}{'MLX ms':>10}{'ours/MLX':>10}")
for m in rows:
    for op in ops:
        k_in = FF if op == "down" else D
        xn = (rng.standard_normal((m, k_in)) * 0.5).astype(np.float16)
        hn = (rng.standard_normal((m, D)) * 0.5).astype(np.float16)
        mxx, mh = mx.array(xn), mx.array(hn)
        mx.eval(mxx, mh, *mw.values(), mg)
        if op == "qkv":
            f_mlx = lambda: mx.eval(*[mx.fast.rms_norm(mxx, mg, 1e-5) @ mw["qkv"].T for _ in range(reps)])
            fn, args = (lambda x_, g_, w_: F.rmsnorm_gemm_nk_opt_f16_gpu(x_, g_, w_, 1e-5)), ["x", "g", "w"]
        elif op == "gateup":
            def f_mlx():
                outs = []
                for _ in range(reps):
                    y = mx.fast.rms_norm(mxx, mg, 1e-5) @ mw["gateup"].T
                    g, u = y[:, :FF], y[:, FF:]
                    outs.append(g * mx.sigmoid(g) * u)
                mx.eval(*outs)
            fn, args = (lambda x_, g_, w_: F.rmsnorm_gemm_swiglu_nk_opt_f16_gpu(x_, g_, w_, 1e-5)), ["x", "g", "w"]
        else:
            f_mlx = (lambda o=op: mx.eval(*[mxx @ mw[o].T + mh for _ in range(reps)]))
            fn, args = (lambda x_, w_, h_: F.gemm_add_nk_opt_f16_gpu(x_, w_, h_)), ["x", "w", "h"]
        lx, lh = lk.from_numpy(xn, device="gpu"), lk.from_numpy(hn, device="gpu")
        vals = {"x": lx, "g": lg, "w": lw[op], "h": lh}
        a = [vals[n] for n in args]
        fn1 = fn
        fnr = (lambda *xs: tuple(fn1(*xs) for _ in range(reps))) if reps > 1 else fn1
        mod = lk.compile(fnr, input_types=[T(v) for v in a], options=opts)
        def f_own():
            mod(*a); C.gpu_sync()
        end = time.time() + 2
        while time.time() < end:
            f_mlx(); f_own()
        res = {"mlx": [], "own": []}
        for b in range(blocks):
            for who in (("mlx", "own") if b % 2 == 0 else ("own", "mlx")):
                f = f_mlx if who == "mlx" else f_own
                ts, end = [], time.time() + block_s
                while time.time() < end:
                    t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
                res[who].append(statistics.median(ts) / reps)
        o, x = statistics.median(res["own"]) * 1e3, statistics.median(res["mlx"]) * 1e3
        print(f"{op + ' ' + str(m):<16}{o:>10.3f}{x:>10.3f}{o / x:>10.3f}", flush=True)
