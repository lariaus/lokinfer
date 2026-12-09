"""(bench/external/ab_vs_mlx_attention.py) Mac attention parity reference, IN-PROCESS interleaved (2026-12-03): MLX's own mx.fast.scaled_dot_product_attention
(a separate library in the same Python process, never inside lokinfer) vs our kernel, alternating 1 s blocks after a
2 s warm-up; per call: wall time until the result is synced (mx.eval / gpu_sync); per block the median; reports the
median over blocks and ours / MLX.
Setup (once): a scratch venv with BOTH mlx and our editable build -- `uv venv --python .venv/bin/python <dir>`;
`uv pip install --python <dir>/bin/python mlx==0.32.5 numpy scikit-build-core`; copy .venv's
_editable_skbc_lokinfer.{pth,py} into <dir>'s site-packages. MLX stays a separate library: nothing of it runs inside
lokinfer.  usage: <dir>/bin/python bench/external/ab_vs_mlx_attention.py "512:0,2048:6144" sg8_lzflf [BLOCKS]
Qwen3-ASR LM (16 q / 8 kv heads, shipped options): MODEL=qwen3_asr HQ=16 HKV=8 ... "247:0,1:2000" model
Long shapes (2048 @ 6144: ~28 calls per 1 s block) need longer blocks (BLOCK_S=3) and >= 12 blocks.
Short shapes (<= 256 rows): CHAIN=32 (dependent calls in one evaluation / one compiled graph) so per-call host overhead
(~0.1 ms) does not dominate the kernel time; reported times are per call."""
import os, sys, time, statistics
import numpy as np
import mlx.core as mx
import lokinfer as lk
from lokinfer import _lokinfer as C
from lokinfer.ops import f16_gpu as F
shapes, variant = sys.argv[1], sys.argv[2]
blocks = int(sys.argv[3]) if len(sys.argv) > 3 else 10
block_s = float(os.environ.get("BLOCK_S", "1.0"))
HQ, HKV = int(os.environ.get("HQ", "32")), int(os.environ.get("HKV", "8"))  # heads (Llama 3 8B 32/8; Qwen3-ASR LM 16/8), head dim 128
# variant "model": the model's shipped runtime options (MODEL=qwen3_asr | llama3; scoped "encoder:" keys and model.* dropped)
model_opts = {k: v for k, v in lk.runtime_options(os.environ.get("MODEL", "llama3"), "mac-gpu").items()
              if not k.startswith("model.") and ":" not in k} if variant == "model" else {}
chain = int(os.environ.get("CHAIN", "1"))  # dependent calls per timed call (host overhead amortized; times are per call)  # seconds per block (long shapes: 3 s for ~80 calls per block)
for sh in shapes.split(","):
    t, pos = (int(v) for v in sh.split(":")); cap = pos + t
    rng = np.random.default_rng(0)
    qn = (rng.standard_normal((t, HQ * 128)) * 0.5).astype(np.float16)
    kn = (rng.standard_normal((cap, HKV * 128)) * 0.5).astype(np.float16)
    vn = (rng.standard_normal((cap, HKV * 128)) * 0.5).astype(np.float16)
    # MLX layout [1, heads, seq, hd]
    mq = mx.array(qn.reshape(t, HQ, 128).transpose(1, 0, 2)[None])
    mk = mx.array(kn.reshape(cap, HKV, 128).transpose(1, 0, 2)[None])
    mv = mx.array(vn.reshape(cap, HKV, 128).transpose(1, 0, 2)[None]); mx.eval(mq, mk, mv)
    def f_mlx():
        o = mq
        for _ in range(chain):  # CHAIN > 1: dependent calls (out -> next q) in one evaluation: per-call kernel time
            o = mx.fast.scaled_dot_product_attention(o, mk, mv, scale=128 ** -0.5, mask="causal")
        mx.eval(o)
    q = lk.from_numpy(qn, device="gpu"); kc = lk.from_numpy(kn, device="gpu"); vc = lk.from_numpy(vn, device="gpu")
    P = lk.from_numpy(np.array([pos], np.int64)); T = lambda a: lk.TensorType(a.dtype, list(a.shape))
    def chained(q_, k_, v_, p_):
        o = q_
        for _ in range(chain):
            o = F.attention_gqa_opt_f16_gpu(o, k_, v_, p_, HQ, HKV)
        return o
    m = lk.compile(chained,
                   input_types=[T(q), T(kc), T(vc), T(P)], options=(model_opts if variant == "model" else {"f16.attn_own": variant, **({"f16.attn_own_rows": os.environ["OWN_ROWS"]} if os.environ.get("OWN_ROWS") else {})}))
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
            res[who].append(statistics.median(ts) * 1e3 / chain)
    a, o = statistics.median(res["mlx"]), statistics.median(res["own"])
    rat = sorted(x / y for x, y in zip(res["own"], res["mlx"]))
    print(f"{t}@{pos}: MLX {a:.3f} ms  own[{variant}] {o:.3f} ms  ours/MLX {o / a:.3f}  (per-block {rat[0]:.3f}..{rat[-1]:.3f})", flush=True)
