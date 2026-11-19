"""dequant_q4 (MLX 4-bit affine, group 64; the Llama 3 4-bit port, docs/impl-notes/llama3-q4-port-plan.md) on the CPU
and the GPU vs the exact value: f16(scale * q + bias computed in float64), what mx.dequantize(bits=4) returns (checked
bit for bit on the real checkpoint, C2). q is u8[N, K / 2], value j = nibble j % 2 of byte j / 2 (low first)."""
import numpy as np
import pytest

import lokinfer as lk
from lokinfer.ops import f16 as C
from lokinfer.ops import f16_gpu as G

SHAPES = [(1, 64), (3, 128), (7, 4096), (130, 192), (5, 14336)]


def pack4(v):
    """uint8 values 0..15 [N, K] -> packed u8[N, K / 2] (low nibble = even value)."""
    return (v[:, 0::2] | (v[:, 1::2] << 4)).astype(np.uint8)


def _data(n, k, seed):
    r = np.random.default_rng(seed)
    v = r.integers(0, 16, size=(n, k), dtype=np.uint8)
    v[0, :8] = [0, 15, 0, 15, 1, 14, 8, 7]  # the range edges, both nibbles
    scales = (r.standard_normal((n, k // 64)) * 0.1).astype(np.float16)
    biases = (r.standard_normal((n, k // 64)) * 0.5).astype(np.float16)
    scales[0, 0], biases[0, 0] = np.float16(65504 / 15 / 2), np.float16(-1000.0)  # a large group: no overflow
    return v, pack4(v), scales, biases


def _exact(v, scales, biases):
    n, k = v.shape
    w = v.astype(np.float64).reshape(n, k // 64, 64) * scales.astype(np.float64)[:, :, None] \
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
def test_dequant_q4_cpu(n, k, transpose):
    v, q, s, b = _data(n, k, n + k)
    f = lk.compile(lambda q_, s_, b_: C.dequant_q4(q_, s_, b_, transpose=transpose), input_types=_types(q, s, b))
    want = _exact(v, s, b)
    _check(f(q, s, b).numpy(), want.T.copy() if transpose else want, f"cpu {n}x{k} transpose={transpose}")


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("n,k", SHAPES)
def test_dequant_q4_gpu(n, k, transpose, device_name):
    v, q, s, b = _data(n, k, n + 2 * k)

    def fn(q_, s_, b_):
        return lk.ops.to_cpu(G.dequant_q4_f16_gpu(lk.ops.to_gpu(q_), lk.ops.to_gpu(s_), lk.ops.to_gpu(b_),
                                                  transpose=transpose))
    want = _exact(v, s, b)
    got = lk.compile(fn, input_types=_types(q, s, b))(q, s, b).numpy()
    _check(got, want.T.copy() if transpose else want, f"gpu {n}x{k} transpose={transpose}")


def test_dequant_q4_bad_k():
    q = np.zeros((2, 50), np.uint8)  # K = 100: not a multiple of 64
    s = np.zeros((2, 2), np.float16)
    with pytest.raises(Exception):
        lk.compile(lambda q_, s_, b_: C.dequant_q4(q_, s_, b_), input_types=_types(q, s, s))
