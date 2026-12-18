"""MLX's own f16 matmul C = A @ W^T in an open-ended loop, OUTSIDE lokinfer (2026-12-03; external kernels for testing /
profiling only). Prints "ready" after a 1 s warm-up, then loops until killed (`prof-lokinfer trace
ext:mlx_matmul:M:N:K ...`). Run with an interpreter that has `mlx` (LOKINFER_MLX_PYTHON).

    python mlx_matmul_loop.py M N K [BITS]

BITS (2026-12-18, ext:mlx_matmul:M:N:K:BITS): MLX's quantized_matmul instead (affine, group 32, W^T), the reference
of the L1 quantized cells (bench/external/ab_gpu_time.py MODEL=qwen38).
"""
import sys
import time

import mlx.core as mx

m, n, k = (int(v) for v in sys.argv[1:4])
bits = int(sys.argv[4]) if len(sys.argv) > 4 else 0
a = (mx.random.normal((m, k)) * 0.5).astype(mx.float16)
w = (mx.random.normal((n, k)) / (k ** 0.5)).astype(mx.float16)
mx.eval(a, w)
if bits:
    wq = mx.quantize(w, group_size=32, bits=bits)
    mx.eval(*wq)


def call():
    if bits:
        mx.eval(mx.quantized_matmul(a, *wq, transpose=True, group_size=32, bits=bits))
    else:
        mx.eval(a @ w.T)


t_end = time.time() + 1.0
while time.time() < t_end:
    call()
print("ready", flush=True)
while True:
    call()
