"""Every steel GEMM tile variant (settings f16.steel_small / f16.steel_big = BMxBNxBK_WMxWN; docs/kernels/gemm.md)
on the four steel kernels: plain GEMM + epilogue ([K, N] weights), transposed B (gemm_add_nk), SwiGLU, transposed
SwiGLU — vs float64 with the one-rounding GEMM bound (test_f16_nk_gpu.py). Small tiles: M < 1024 rows; big tiles:
M >= 1024 and >= 128 64x64 tiles (the Mac's rule). Odd M / N / K exercise the edge tiles and K tails. Mac only (the
setting is forced in-process; the iPhone runs the tensor-op kernels)."""
import numpy as np
import pytest

import lokinfer as lk
from lokinfer.ops import f16_gpu as F
from test_f16_nk_gpu import SUB, U, _check, _gemm_ref, _types

TILES = ["32x32x32_2x2", "32x32x16_2x2", "32x64x16_1x2", "32x64x32_2x2", "64x32x32_2x2", "64x64x16_2x2",
         "64x64x16_1x2", "64x64x32_2x2", "32x128x32_1x4", "32x128x16_1x4", "32x64x32_1x2", "64x128x32_2x4",
         "64x128x16_2x4"]
SHAPES = {"small": (150, 520, 333), "big": (1100, 264, 1030)}  # (M, K, N): odd N and M, K % 16 != 0 for BK 16 / 32


def _opts(slot, tile):
    return {"f16.steel_small" if slot == "small" else "f16.steel_big": tile, "f16.gemm": "steel"}


@pytest.fixture(autouse=True)
def _mac_only(device_name):
    if device_name != "mac":
        pytest.skip("tile variants are forced in-process on the Mac")


@pytest.mark.parametrize("slot", ["small", "big"])
@pytest.mark.parametrize("tile", TILES)
def test_gemm_bias_gelu_tile(slot, tile):
    m, k, n = SHAPES[slot]
    r = np.random.default_rng(m + n)
    x = (r.standard_normal((m, k))).astype(np.float16)
    w = (r.standard_normal((k, n)) / np.sqrt(k)).astype(np.float16)
    b = r.standard_normal(n).astype(np.float16)
    got = lk.compile(lambda x_, w_, b_: lk.ops.to_cpu(F.gemm_bias_opt_f16_gpu(*(lk.ops.to_gpu(t) for t in (x_, w_, b_)))),
                     input_types=_types(x, w, b), options=_opts(slot, tile))(x, w, b).numpy()
    ref, term = _gemm_ref(x, w.T)
    ref = ref + b.astype(np.float64)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"gemm_bias {slot} {tile}")


@pytest.mark.parametrize("slot", ["small", "big"])
@pytest.mark.parametrize("tile", TILES)
def test_gemm_add_nk_tile(slot, tile):
    m, k, n = SHAPES[slot]
    r = np.random.default_rng(m + 3 * n)
    x = (r.standard_normal((m, k))).astype(np.float16)
    w = (r.standard_normal((n, k)) / np.sqrt(k)).astype(np.float16)
    res = r.standard_normal((m, n)).astype(np.float16)
    got = lk.compile(lambda x_, w_, r_: lk.ops.to_cpu(F.gemm_add_nk_opt_f16_gpu(*(lk.ops.to_gpu(t) for t in (x_, w_, r_)))),
                     input_types=_types(x, w, res), options=_opts(slot, tile))(x, w, res).numpy()
    ref, term = _gemm_ref(x, w)
    ref = ref + res.astype(np.float64)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"gemm_add_nk {slot} {tile}")


@pytest.mark.parametrize("nk", [False, True])
@pytest.mark.parametrize("slot", ["small", "big"])
@pytest.mark.parametrize("tile", TILES)
def test_swiglu_tile(slot, tile, nk):
    m, k, n = SHAPES[slot]
    r = np.random.default_rng(m + 5 * n + nk)
    x = (r.standard_normal((m, k))).astype(np.float16)
    w = (r.standard_normal((2 * n, k)) / np.sqrt(k)).astype(np.float16)  # [gate ; up] rows
    wa = np.ascontiguousarray(w if nk else w.T)
    op = (lambda x_, w_: F.gemm_swiglu_opt_f16_gpu(x_, w_)) if not nk else None
    if nk:
        g = np.ones(k, np.float16)

        def fn(x_, g_, w_):  # rmsnorm with unit gains: the reference input is the normalized rows (returned too)
            xs, gs, ws = (lk.ops.to_gpu(t) for t in (x_, g_, w_))
            return (lk.ops.to_cpu(F.rmsnorm_gemm_swiglu_nk_opt_f16_gpu(xs, gs, ws, 1e-6)),
                    lk.ops.to_cpu(F.rmsnorm_f16_gpu(xs, gs, 1e-6)))
        got, h = lk.compile(fn, input_types=_types(x, g, wa), options=_opts(slot, tile))(x, g, wa)
        got, xin = got.numpy(), h.numpy()
    else:
        got = lk.compile(lambda x_, w_: lk.ops.to_cpu(op(lk.ops.to_gpu(x_), lk.ops.to_gpu(w_))),
                         input_types=_types(x, wa), options=_opts(slot, tile))(x, wa).numpy()
        xin = x
    ref2, term2 = _gemm_ref(xin, w)
    gt, ut, eg, eu = ref2[:, :n], ref2[:, n:], term2[:, :n], term2[:, n:]
    silu = gt / (1 + np.exp(-gt))
    ref = silu * ut
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + 1.1 * np.abs(ut) * eg + np.abs(silu) * eu + 1e-30,
           f"swiglu{' nt' if nk else ''} {slot} {tile}")
