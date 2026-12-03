"""(bench/external/ab_vs_mlx_attention.py) Mac attention parity reference, IN-PROCESS interleaved (2026-12-03): MLX's own mx.fast.scaled_dot_product_attention
(a separate library in the same Python process, never inside lokinfer) vs our kernel, alternating 1 s blocks after a
2 s warm-up; per call: wall time until the result is synced (mx.eval / gpu_sync); per block the median; reports the
median over blocks and ours / MLX.
Setup (once): a scratch venv with BOTH mlx and our editable build -- `uv venv --python .venv/bin/python <dir>`;
`uv pip install --python <dir>/bin/python mlx==0.32.5 numpy scikit-build-core`; copy .venv's
_editable_skbc_lokinfer.{pth,py} into <dir>'s site-packages. MLX stays a separate library: nothing of it runs inside
lokinfer.  usage: <dir>/bin/python bench/external/ab_vs_mlx_attention.py "512:0,2048:6144" sg8_lzflf [BLOCKS]
Long shapes (2048 @ 6144: ~28 calls per 1 s block) need longer blocks (BLOCK_S=3) and >= 12 blocks."""
import os, sys, time, statistics
import numpy as np
import mlx.core as mx
import lokinfer as lk
from lokinfer import _lokinfer as C
from lokinfer.ops import f16_gpu as F
shapes, variant = sys.argv[1], sys.argv[2]
blocks = int(sys.argv[3]) if len(sys.argv) > 3 else 10
block_s = float(os.environ.get("BLOCK_S", "1.0"))  # seconds per block (long shapes: 3 s for ~80 calls per block)
for sh in shapes.split(","):
    t, pos = (int(v) for v in sh.split(":")); cap = pos + t
    rng = np.random.default_rng(0)
    qn = (rng.standard_normal((t, 4096)) * 0.5).astype(np.float16)
    kn = (rng.standard_normal((cap, 1024)) * 0.5).astype(np.float16)
    vn = (rng.standard_normal((cap, 1024)) * 0.5).astype(np.float16)
    # MLX layout [1, heads, seq, hd]
    mq = mx.array(qn.reshape(t, 32, 128).transpose(1, 0, 2)[None])
    mk = mx.array(kn.reshape(cap, 8, 128).transpose(1, 0, 2)[None])
    mv = mx.array(vn.reshape(cap, 8, 128).transpose(1, 0, 2)[None]); mx.eval(mq, mk, mv)
    f_mlx = lambda: mx.eval(mx.fast.scaled_dot_product_attention(mq, mk, mv, scale=128 ** -0.5, mask="causal"))
    q = lk.from_numpy(qn, device="gpu"); kc = lk.from_numpy(kn, device="gpu"); vc = lk.from_numpy(vn, device="gpu")
    P = lk.from_numpy(np.array([pos], np.int64)); T = lambda a: lk.TensorType(a.dtype, list(a.shape))
    m = lk.compile(lambda q_, k_, v_, p_: F.attention_gqa_opt_f16_gpu(q_, k_, v_, p_, 32, 8),
                   input_types=[T(q), T(kc), T(vc), T(P)], options={"f16.attn_own": variant})
    def f_own():
        m(q, kc, vc, P); C.gpu_sync()
    end = time.time() + 2
    while time.time() < end: f_mlx(); f_own()
    res = {"mlx": [], "own": []}
    for b in range(blocks):
        for who in (("mlx", "own") if b % 2 == 0 else ("own", "mlx")):
            f = f_mlx if who == "mlx" else f_own
            ts = []; end = time.time() + block_s
            while time.time() < end:
                t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
            res[who].append(statistics.median(ts) * 1e3)
    a, o = statistics.median(res["mlx"]), statistics.median(res["own"])
    rat = sorted(x / y for x, y in zip(res["own"], res["mlx"]))
    print(f"{t}@{pos}: MLX {a:.3f} ms  own[{variant}] {o:.3f} ms  ours/MLX {o / a:.3f}  (per-block {rat[0]:.3f}..{rat[-1]:.3f})", flush=True)
