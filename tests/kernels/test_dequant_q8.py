"""dequant_q8 (MLX 8-bit affine, group 64; the Llama 3 8-bit port, docs/impl-notes/llama3-q8-port-plan.md) on the CPU
and the GPU vs the exact value: f16(scale * q + bias computed in float64), which is what mx.dequantize returns
(checked bit for bit on 600 M weights of the real checkpoint, B2). The kernels compute one f32 fma and round to f16:
the only possible difference is a rare double rounding (f32, then f16) of exactly 1 ulp."""
import numpy as np
import pytest

import lokinfer as lk
from lokinfer.ops import f16 as C
from lokinfer.ops import f16_gpu as G

SHAPES = [(1, 64), (3, 128), (7, 4096), (130, 192), (5, 14336)]


def _data(n, k, seed):
    r = np.random.default_rng(seed)
    q = r.integers(0, 256, size=(n, k), dtype=np.uint8)
    q[0, :8] = [0, 255, 0, 255, 1, 254, 128, 127]  # the range edges
    scales = (r.standard_normal((n, k // 64)) * 0.01).astype(np.float16)
    biases = (r.standard_normal((n, k // 64)) * 0.5).astype(np.float16)
    scales[0, 0], biases[0, 0] = np.float16(65504 / 255 / 2), np.float16(-1000.0)  # a large group: no overflow
    return q, scales, biases


def _exact(q, scales, biases):
    n, k = q.shape
    w = q.astype(np.float64).reshape(n, k // 64, 64) * scales.astype(np.float64)[:, :, None] \
        + biases.astype(np.float64)[:, :, None]
    return w.reshape(n, k).astype(np.float16)


def _types(*a):
    return [lk.TensorType(lk.u8 if x.dtype == np.uint8 else lk.f16, list(x.shape)) for x in a]


def _check(got, want, what):
    gi, wi = got.view(np.int16).astype(np.int32), want.view(np.int16).astype(np.int32)
    ulps = np.abs(gi - wi)
    assert ulps.max() <= 1, f"{what}: max {ulps.max()} ulps"
    assert (ulps > 0).mean() < 1e-4, f"{what}: {(ulps > 0).sum()} of {ulps.size} differ by 1 ulp"


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("n,k", SHAPES)
def test_dequant_q8_cpu(n, k, transpose):
    q, s, b = _data(n, k, n + k)
    f = lk.compile(lambda q_, s_, b_: C.dequant_q8(q_, s_, b_, transpose=transpose), input_types=_types(q, s, b))
    want = _exact(q, s, b)
    _check(f(q, s, b).numpy(), want.T.copy() if transpose else want, f"cpu {n}x{k} transpose={transpose}")


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("n,k", SHAPES)
def test_dequant_q8_gpu(n, k, transpose, device_name):
    q, s, b = _data(n, k, n + 2 * k)

    def fn(q_, s_, b_):
        return lk.ops.to_cpu(G.dequant_q8_f16_gpu(lk.ops.to_gpu(q_), lk.ops.to_gpu(s_), lk.ops.to_gpu(b_),
                                                  transpose=transpose))
    want = _exact(q, s, b)
    got = lk.compile(fn, input_types=_types(q, s, b))(q, s, b).numpy()
    _check(got, want.T.copy() if transpose else want, f"gpu {n}x{k} transpose={transpose}")


def test_dequant_q8_bad_k():
    q = np.zeros((2, 100), np.uint8)
    s = np.zeros((2, 2), np.float16)
    with pytest.raises(Exception):
        lk.compile(lambda q_, s_, b_: C.dequant_q8(q_, s_, b_), input_types=_types(q, s, s))
