"""(bench/external/ab_vs_mlx_gemm.py) Llama 3.1 8B layer GEMMs, lokinfer vs MLX IN-PROCESS interleaved (2026-12-03, after
the MLX removal: our GEMMs run on kernels/gpu/lk_mma.h). MLX is a separate library in the same Python process (never
inside lokinfer), computing the same thing the way mlx-lm does: rms_norm + matmul (qkv), matmul + residual (o, down),
rms_norm + matmul + silu(g) * u (gate|up). Ours: the fused ops the Llama model runs (rmsnorm_gemm_nk_opt,
gemm_add_nk_opt, rmsnorm_gemm_swiglu_nk_opt) with the model's mac-gpu runtime options.
Method as ab_vs_mlx_attention.py: 2 s warm-up, alternating blocks (BLOCK_S seconds), per block the median call time
(until the result is synced), reports the median over blocks and ours / MLX.
Setup: the scratch venv with mlx + our editable build (see ab_vs_mlx_attention.py).
usage: <venv>/bin/python bench/external/ab_vs_mlx_gemm.py "2048,1024,256,48" [qkv,o,gateup,down] [BLOCKS]
       MODEL=qwen3-asr ... "250,400" (Qwen3-ASR-1.7B LM: D 2048, FF 6144, qkv 4096)
       MODEL=qwen3-asr-enc ... "104,383" [qkv,o,fc1,fc2,proj1,proj2] (audio encoder D 1024 / FF 4096 + projector; ours =
       gemm_bias(_gelu|_add|_add_clamp)_opt with the model's options, MLX = mlx-qwen3-asr's Linears)"""
import json, os, sys, time, statistics
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as mnn
nn_gelu = mnn.gelu  # erf GELU, what mlx-qwen3-asr's encoder calls
import lokinfer as lk
from lokinfer import _lokinfer as C
from lokinfer.ops import f16_gpu as F

rows = [int(v) for v in sys.argv[1].split(",")]
ops = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] else (["qkv", "o", "fc1", "fc2", "proj1", "proj2"] if os.environ.get("MODEL") == "qwen3-asr-enc" else ["qkv", "o", "gateup", "down"])
blocks = int(sys.argv[3]) if len(sys.argv) > 3 else 10
block_s = float(os.environ.get("BLOCK_S", "1.0"))
reps = int(os.environ.get("REPS", "1"))  # REPS > 1: that many independent calls per evaluation / compiled graph (host overhead amortized; times per call)
# MODEL=qwen3-asr: Qwen3-ASR-1.7B's LM shapes (S10 prefill lead, docs/impl-notes/research-asr-e2e/s10-prefill-mid-m.md)
MODEL = os.environ.get("MODEL", "llama3-8b")
_all = lk.runtime_options("qwen3_asr" if MODEL.startswith("qwen3-asr") else "llama3", "mac-gpu")
opts = {k: v for k, v in _all.items() if not k.startswith("model.") and ":" not in k}  # model.* = Python-side; "encoder:" etc. = scoped to other graphs
if MODEL == "qwen3-asr-enc":  # the encoder graph's scoped keys override the unscoped ones (the model compiles it with them)
    opts.update({k.split(":", 1)[1]: v for k, v in _all.items() if k.startswith("encoder:")})
opts.update(json.loads(os.environ.get("OURS_OPTS", "{}")))  # arm overrides for tuning, e.g. OURS_OPTS='{"f16.steel_big_min_rows": "128"}'
ENC = MODEL == "qwen3-asr-enc"  # Qwen3-ASR audio encoder (D 1024, FF 4096) + projector, the way mlx-qwen3-asr runs it
D, FF, QKV, QO = (2048, 6144, 4096, 2048) if MODEL == "qwen3-asr" else (1024, 4096, 3072, 1024) if ENC else (4096, 14336, 6144, 4096)  # QO: q / o width
rng = np.random.default_rng(0)
W = ({"qkv": (QKV, D), "o": (D, D), "fc1": (FF, D), "fc2": (D, FF), "proj1": (D, D), "proj2": (2048, D)} if ENC else
     {"qkv": (QKV, D), "o": (D, QO), "gateup": (2 * FF, D), "down": (D, FF)})
wn = {k: (rng.standard_normal(s) / np.sqrt(s[1])).astype(np.float16) for k, s in W.items()}
gn = (1 + 0.1 * rng.standard_normal(D)).astype(np.float16)
bn = {k: (0.1 * rng.standard_normal(sh[0])).astype(np.float16) for k, sh in W.items()}  # encoder biases
mb = {k: mx.array(v) for k, v in bn.items()}
lb = {k: lk.from_numpy(v, device="gpu") for k, v in bn.items()}
lwt = {k: lk.from_numpy(np.ascontiguousarray(v.T), device="gpu") for k, v in wn.items()} if ENC else {}  # encoder ops: w [K, N]
mw = {k: mx.array(v) for k, v in wn.items()}
mg = mx.array(gn)
lw = {k: lk.from_numpy(v, device="gpu") for k, v in wn.items()}
lg = lk.from_numpy(gn, device="gpu")
T = lambda a: lk.TensorType(a.dtype, list(a.shape))
print(f"{'case':<16}{'ours ms':>10}{'MLX ms':>10}{'ours/MLX':>10}")
for m in rows:
    for op in ops:
        k_in = FF if op in ("down", "fc2") else D
        xn = (rng.standard_normal((m, k_in)) * 0.5).astype(np.float16)
        hn = (rng.standard_normal((m, D)) * 0.5).astype(np.float16)
        mxx, mh = mx.array(xn), mx.array(hn)
        mx.eval(mxx, mh, *mw.values(), mg)
        if ENC:  # mlx-qwen3-asr: nn.Linear(bias) = addmm; separate q/k/v Linears; nn.gelu (erf); fc2 + residual + clip
            def f_mlx(op=op):
                outs = []
                for _ in range(reps):
                    if op == "qkv":
                        w = mw["qkv"]; b = mb["qkv"]
                        outs += [mx.addmm(b[i * D:(i + 1) * D], mxx, w[i * D:(i + 1) * D].T) for i in range(3)]
                    elif op in ("fc1", "proj1"):
                        outs.append(nn_gelu(mx.addmm(mb[op], mxx, mw[op].T)))
                    elif op == "o":
                        outs.append(mh + mx.addmm(mb[op], mxx, mw[op].T))
                    elif op == "fc2":
                        outs.append(mx.clip(mh + mx.addmm(mb[op], mxx, mw[op].T), -64504.0, 64504.0))
                    else:
                        outs.append(mx.addmm(mb[op], mxx, mw[op].T))
                mx.eval(*outs)
            fn, args = {"qkv": (lambda x_, w_, b_: F.gemm_bias_opt_f16_gpu(x_, w_, b_)), "proj2": (lambda x_, w_, b_: F.gemm_bias_opt_f16_gpu(x_, w_, b_)),
                        "fc1": (lambda x_, w_, b_: F.gemm_bias_gelu_opt_f16_gpu(x_, w_, b_)), "proj1": (lambda x_, w_, b_: F.gemm_bias_gelu_opt_f16_gpu(x_, w_, b_)),
                        "o": (lambda x_, w_, b_, h_: F.gemm_bias_add_opt_f16_gpu(x_, w_, b_, h_)),
                        "fc2": (lambda x_, w_, b_, h_: F.gemm_bias_add_clamp_opt_f16_gpu(x_, w_, b_, h_))}[op], (["x", "w", "b", "h"] if op in ("o", "fc2") else ["x", "w", "b"])
        elif op == "qkv":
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
        vals = {"x": lx, "g": lg, "w": lwt[op] if ENC else lw[op], "h": lh, "b": lb[op]}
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
