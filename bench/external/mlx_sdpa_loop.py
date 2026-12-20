"""MLX's own causal SDPA in an open-ended loop, OUTSIDE lokinfer (2026-12-03, user: external engines' kernels may be
run for testing / profiling / investigation, never inside lokinfer). Prints "ready" after a 1 s warm-up, then loops
until killed -- the protocol of `prof-lokinfer trace ext:mlx_sdpa:...` (the same GPU-counter recording as our own
kernels, so both can be compared side by side). Run with an interpreter that has the `mlx` package
(LOKINFER_MLX_PYTHON).

    python mlx_sdpa_loop.py T POS QH KVH HD

Env LOKINFER_MLX_SDPA_MASK=none: full (non-causal) attention, e.g. an encoder (wav2vec2).
"""
import os
import sys
import time

import mlx.core as mx

t, pos, qh, kvh, hd = (int(v) for v in sys.argv[1:6])
cap = pos + t
q = mx.random.normal((1, qh, t, hd)).astype(mx.float16) * 0.5
k = mx.random.normal((1, kvh, cap, hd)).astype(mx.float16) * 0.5
v = mx.random.normal((1, kvh, cap, hd)).astype(mx.float16) * 0.5
mx.eval(q, k, v)
scale = hd ** -0.5
# causal over the cache: query row i (position pos + i) sees keys 0 .. pos + i -> mlx's "causal" mask aligns the
# last query with the last key, which is exactly this when the cache holds pos + t keys


MASK = None if os.environ.get("LOKINFER_MLX_SDPA_MASK") == "none" else "causal"


def call():
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=MASK)
    mx.eval(o)


t_end = time.time() + 1.0
while time.time() < t_end:
    call()
print("ready", flush=True)
while True:
    call()
