"""8-bit weight GPU ops (MLX affine int8, group 64; the Llama 3 8-bit port, docs/impl-notes/llama3-q8-port-plan.md):
gemm_add_q8_opt, rmsnorm_gemm_q8_opt, rmsnorm_gemm_swiglu_q8_opt vs float64.

Two arithmetic paths, two references:
- M = 1 (lk_q8_gemv_ks): the weight is never rounded: float sum over groups of s * sum(x q) + b * sum(x) per
  16-value lane slice. Reference: the exact dequantized weight (s * q + b in float64). Bound: f16 output rounding
  U (1 + 2^-10) |ref| + SUB, plus the float terms 2^-22 * sum_g (|s_g sum(x q)| + |b_g sum(x)|) (the two products
  of a group can be much larger than their sum) and 2^-22 sqrt(K) rss(x_k w_k).
- M > 1: the weight dequantized to f16 (lk_q8_gemm's B loader, or the dequant_q8 scratch + the f16 GEMM), then the
  steel MMA: reference x @ f16(w)^T in float64,
  the one-rounding GEMM bound of test_f16_nk_gpu.py.
rmsnorm variants: checked against the rmsnorm kernel's own f16 output (as test_f16_nk_gpu.py), so only the GEMM is
under test. Every shape on every GEMV shape (f16.q8_gemv)."""
import numpy as np
import pytest

import lokinfer as lk
from lokinfer.ops import f16_gpu as F

U = 2.0 ** -11
SUB = 2.0 ** -25
SHAPES = [(1, 4096, 4096), (1, 4096, 1000), (1, 14336, 4096), (1, 64, 8), (2, 4096, 512), (16, 1024, 6144),
          (5, 4096, 1024), (12, 14336, 4096), (16, 4096, 28672),
          (40, 4096, 1024), (300, 2048, 384), (128, 4096, 1024), (64, 1024, 4096)]  # last two: aligned (function constant 40)
SWIGLU = [(1, 4096, 2048), (1, 64, 24), (9, 1024, 512), (100, 2048, 640),
          (640, 1024, 8192), (128, 1024, 512)]  # 640 x 2 x 8192 floats > the 36 MB split buffer: the split SwiGLU runs in row chunks
GEMVS = [{}, {"f16.q8_gemv": "4x1"}, {"f16.q8_gemv": "4x2"}, {"f16.q8_gemv": "8x2"}, {"f16.q8_gemv": "2x4"},
         {"f16.q8_gemv": "4x4"}]
# M > 1: the direct GEMM's tiles (lk_q8_gemm) and the dequant + f16 GEMM path (direct off)
GEMMS = [{"f16.q8_few_max_rows": "0"}, {"f16.q8_few_max_rows": "0", "f16.q8_direct_max_rows": "1"}, {"f16.q8_tile_small": "64x32"}, {"f16.q8_bk": "64"},
         {"f16.q8_big_min_rows": "2"}, {"f16.q8_half_dequant": "1"}, {"f16.q8_half_dequant": "1", "f16.q8_big_min_rows": "2"},
         {"f16.q8_half_dequant": "1", "f16.q8_bk": "64"}, {"f16.q8_tile_big": "128x64", "f16.q8_big_min_rows": "2"},
         {"f16.q8_tile_big": "128x32", "f16.q8_big_min_rows": "2"}, {"f16.q8_splitk": "512"}, {"f16.q8_swiglu_split": "0"},
         {"f16.q8_swiglu_split": "1024", "f16.q8_big_min_rows": "2"},
         {"f16.q8_splitk": "4096", "f16.q8_big_min_rows": "2"}, {"f16.q8_big_min_rows": "2", "f16.q8_bk": "64"}]
# M = 1 with the rmsnorm folded into the GEMV (the reference: the exact normalized row, no half rounding)
# Apple10+ only (the phone: pytest --device=iphone): the tensor-op q8 GEMM vs the steel paths (on the Mac both run steel)
TENSOR = [{"f16.q8_tensor_max_rows": "16"}, {"f16.q8_tensor_max_rows": "4096"},
          {"f16.q8_tensor_max_rows": "4096", "f16.q8_tensor_shared_min_rows": "17"}]
RMSI = [{"f16.q8_rms_gemv_fused": "1"}, {"f16.q8_rms_gemv_fused": "1", "f16.q8_gemv": "4x2"},
        {"f16.q8_rms_gemv_fused": "1", "f16.q8_gemv": "2x4"}, {"f16.q8_rms_gemv_fused": "2"}]
VARIANTS = GEMVS + GEMMS + RMSI + TENSOR


def _data(m, k, n, seed):
    r = np.random.default_rng(seed)
    x = (r.standard_normal((m, k)) * 2).astype(np.float16)
    g = (1 + 0.3 * r.standard_normal(k)).astype(np.float16)
    q = r.integers(0, 256, size=(n, k), dtype=np.uint8)
    sc = (np.abs(r.standard_normal((n, k // 64))) * 0.02 / np.sqrt(k / 64) + 1e-4).astype(np.float16)
    bi = (-sc.astype(np.float32) * 128 + r.standard_normal((n, k // 64)) * 0.01).astype(np.float16)  # ~centered
    res = r.standard_normal((m, n)).astype(np.float16)
    return x, g, q, sc, bi, res


def _w(q, sc, bi, f16w):
    n, k = q.shape
    w = (q.astype(np.float64).reshape(n, k // 64, 64) * sc.astype(np.float64)[:, :, None]
         + bi.astype(np.float64)[:, :, None]).reshape(n, k)
    return w.astype(np.float16).astype(np.float64) if f16w else w


def _ref(x, q, sc, bi):
    """(reference [M, N], float term [M, N]) for the path the op takes at this M."""
    m, k = x.shape
    n = q.shape[0]
    x64 = x.astype(np.float64)
    w = _w(q, sc, bi, f16w=m > 1)
    ref = x64 @ w.T
    term = 2.0 ** -22 * np.sqrt(k) * np.sqrt((x64 ** 2) @ (w ** 2).T)
    if m == 1:  # the GEMV's per-group products
        xg = x64.reshape(m, k // 64, 64)
        qx = np.einsum("mgj,ngj->mng", xg, q.astype(np.float64).reshape(n, k // 64, 64))
        xs = xg.sum(-1)  # [m, groups]
        mag = np.abs(qx * sc.astype(np.float64)[None]).sum(-1) + np.abs(xs[:, None, :] * bi.astype(np.float64)[None]).sum(-1)
        term = term + 2.0 ** -21 * mag
    return ref, term


def _check(got, ref, tol, what):
    err = np.abs(got.astype(np.float64) - ref)
    bad = err > tol
    assert not bad.any(), f"{what}: {bad.sum()} elements out of bound, worst err/tol {np.max(err / tol):.3g}"


def _types(*a):
    return [lk.TensorType(lk.u8 if t.dtype == np.uint8 else lk.f16, list(t.shape)) for t in a]


def _exact_h(x, g, eps=1e-5):
    xd = x.astype(np.float64)
    return xd / np.sqrt((xd * xd).mean(-1, keepdims=True) + eps) * g.astype(np.float64)


def _skip(o, m):
    if o in RMSI and m > 1:
        pytest.skip("rmsnorm-folded GEMV: M = 1 only")
    if o in GEMVS[1:] and m > 1:
        pytest.skip("GEMV shapes: M = 1 only")
    if (o in GEMMS or o in TENSOR) and m == 1:
        pytest.skip("GEMM paths: M > 1 only")


def _opts(o, m):
    return o


@pytest.mark.parametrize("opts", VARIANTS, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default")
@pytest.mark.parametrize("m,k,n", SHAPES)
def test_gemm_add_q8(m, k, n, opts):
    _skip(opts, m)
    x, _, q, sc, bi, res = _data(m, k, n, m + 3 * k + n)

    def fn(x_, q_, s_, b_, r_):
        return lk.ops.to_cpu(F.gemm_add_q8_opt_f16_gpu(*(lk.ops.to_gpu(t) for t in (x_, q_, s_, b_, r_))))
    got = lk.compile(fn, input_types=_types(x, q, sc, bi, res), options=_opts(opts, m))(x, q, sc, bi, res).numpy()
    ref, term = _ref(x, q, sc, bi)
    ref = ref + res.astype(np.float64)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"gemm_add_q8 {m}x{k}x{n} {opts}")


def _rms_run(swiglu, x, g, q, sc, bi, opts):
    op = F.rmsnorm_gemm_swiglu_q8_opt_f16_gpu if swiglu else F.rmsnorm_gemm_q8_opt_f16_gpu

    def fn(x_, g_, q_, s_, b_):
        xs, gs = lk.ops.to_gpu(x_), lk.ops.to_gpu(g_)
        y = op(xs, gs, lk.ops.to_gpu(q_), lk.ops.to_gpu(s_), lk.ops.to_gpu(b_), 1e-5)
        return lk.ops.to_cpu(y), lk.ops.to_cpu(F.rmsnorm_f16_gpu(xs, gs, 1e-5))
    a, h = lk.compile(fn, input_types=_types(x, g, q, sc, bi), options=opts)(x, g, q, sc, bi)
    return a.numpy(), h.numpy()


@pytest.mark.parametrize("opts", VARIANTS, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default")
@pytest.mark.parametrize("m,k,n", SHAPES)
def test_rmsnorm_gemm_q8(m, k, n, opts):
    _skip(opts, m)
    x, g, q, sc, bi, _ = _data(m, k, n, m + 5 * k + n)
    got, h = _rms_run(False, x, g, q, sc, bi, _opts(opts, m))
    if opts in RMSI:
        h = _exact_h(x, g)
    ref, term = _ref(h, q, sc, bi)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"rmsnorm_gemm_q8 {m}x{k}x{n} {opts}")


@pytest.mark.parametrize("opts", VARIANTS, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default")
@pytest.mark.parametrize("m,k,n", SWIGLU)
def test_rmsnorm_gemm_swiglu_q8(m, k, n, opts):
    _skip(opts, m)
    x, g, q, sc, bi, _ = _data(m, k, 2 * n, m + 7 * k + n)
    got, h = _rms_run(True, x, g, q, sc, bi, _opts(opts, m))
    if opts in RMSI and opts.get("f16.q8_rms_gemv_fused") == "1":
        h = _exact_h(x, g)
    ref2, term2 = _ref(h, q, sc, bi)
    gt, up = ref2[:, :n], ref2[:, n:]
    silu = gt / (1 + np.exp(-gt))
    ref = silu * up
    # the float terms of gate / up through the product (as test_f16_nk_gpu.py's SwiGLU bound)
    term = 1.1 * (term2[:, :n] * np.abs(up) + term2[:, n:] * np.abs(silu))
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"rmsnorm_gemm_swiglu_q8 {m}x{k}x{n} {opts}")


@pytest.mark.parametrize("m,k,n", [(40, 4096, 1024), (300, 2048, 384), (128, 14336, 512)])
def test_half_dequant_bit_exact(m, k, n):
    """The half-precision dequant (f16.q8_half_dequant) forms the same f16 weights as the float one: same GEMM, same
    K order -> bit-identical outputs (checks that the GPU's half fma rounds once)."""
    x, _, q, sc, bi, res = _data(m, k, n, 11 * m + k + n)

    def run(o):
        def fn(x_, q_, s_, b_, r_):
            return lk.ops.to_cpu(F.gemm_add_q8_opt_f16_gpu(*(lk.ops.to_gpu(t) for t in (x_, q_, s_, b_, r_))))
        return lk.compile(fn, input_types=_types(x, q, sc, bi, res), options=o)(x, q, sc, bi, res).numpy()
    a = run({"f16.q8_half_dequant": "0"})
    b = run({"f16.q8_half_dequant": "1"})
    assert np.array_equal(a.view(np.uint16), b.view(np.uint16)), f"{np.sum(a != b)} elements differ"


def _cert_run(x, q, sc, bi):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from models.llama3.model import cert_tables_q8
    codes, cs, norms = cert_tables_q8(q, sc, bi)

    def fn(x_, q_, s_, b_, c_, cs_, n_):
        g = [lk.ops.to_gpu(t) for t in (x_, q_, s_, b_, c_, cs_, n_)]
        tok = F.lm_head_argmax_cert_q8_opt_f16_gpu(*g)
        dense = F.lm_head_last_q8_opt_f16_gpu(*g[:4])
        return lk.ops.to_cpu(tok), lk.ops.to_cpu(dense)
    ins = (x, q, sc, bi, codes, cs, norms)
    types = [lk.TensorType({np.uint8: lk.u8, np.float16: lk.f16, np.int32: lk.i32, np.float32: lk.f32}[t.dtype.type],
                           list(t.shape)) for t in ins]
    tok, dense = lk.compile(fn, input_types=types)(*ins)
    return int(tok.numpy()[0]), dense.numpy()[0]


@pytest.mark.parametrize("t,v,d,case", [(1, 4099, 1024, "random"), (3, 20000, 2048, "random"), (1, 1000, 512, "dup"),
                                        (1, 3000, 256, "flat"), (2, 128256, 3072, "random")])
def test_lm_head_argmax_cert_q8(t, v, d, case):
    """The certified 8-bit head = the dense q8 head + argmax (torch's rule: ties -> the smallest row), incl. exact
    duplicates of the best row and a near-flat head (more survivors than the select can hold: the fallback)."""
    x, _, q, sc, bi, _ = _data(t, d, v, t + v + d)
    if case == "dup":
        dense0 = None
        _, dn = _cert_run(x, q, sc, bi)
        best = int(np.argmax(dn))
        for r in (best + 7, best + 13):
            q[r % v], sc[r % v], bi[r % v] = q[best], sc[best], bi[best]
    if case == "flat":
        q[:] = q[0]
        sc[:] = sc[0]
        bi[:] = bi[0]
    tok, dense = _cert_run(x, q, sc, bi)
    assert tok == int(np.argmax(dense)), f"{case}: cert {tok} vs dense argmax {int(np.argmax(dense))}"
