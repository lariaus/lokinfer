"""MX weight GPU ops (MLX mxfp8 / mxfp4: blocks of 32, one E8M0 scale, FP8 E4M3 / FP4 E2M1 elements, no bias; the
MX ports G / H, docs/impl-notes/llama3-mx-port-plan.md): gemm_add_mx*_opt, rmsnorm_gemm[_swiglu]_mx*_opt,
embedding_mx*_opt, lm_head_last_mx*_opt, dequant_mx* (CPU + GPU) vs float64 (models/llama3/mx.py, = mx.dequantize
bit for bit).

The kernels are the q8 family with BITS 88 / 84 (lk_mx.h decoders). M = 1 never rounds the weight (float sum of
x * raw per 16- / 32-value lane slice times the exact power of two of the group); M > 1 computes x @ f16(w)^T (the
reference on the f16-rounded weight). The tensor-op variants (Apple10+) run with pytest --device=iphone; on the Mac
the same options fall back to dequant + the f16 GEMM."""
import sys
from pathlib import Path

import numpy as np
import pytest

import lokinfer as lk
from lokinfer.ops import f16 as C
from lokinfer.ops import f16_gpu as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.llama3 import mx as MX  # noqa: E402

U = 2.0 ** -11
SUB = 2.0 ** -25
FMTS = ["mx8", "mx4"]
SHAPES = [(1, 3072, 3072), (1, 8192, 3072), (1, 3072, 1000), (1, 64, 8), (1, 4096, 4096), (2, 3072, 512),
          (16, 1024, 3072), (5, 3072, 1024), (40, 3072, 1024), (300, 2048, 384), (128, 3072, 1024), (1100, 512, 256)]
SWIGLU = [(1, 3072, 2048), (1, 64, 24), (9, 1024, 512), (100, 2048, 640), (1, 3072, 8192), (1100, 256, 128)]
GEMVS = {"mx8": [{}] + [{"f16.mx8_gemv": v} for v in ("8x1", "4x1", "4x2", "8x2", "2x4", "4x4", "3x4")],
         "mx4": [{}] + [{"f16.mx4_gemv": v} for v in ("4x4", "4x2", "8x2", "2x4", "8x1", "3x4",
                                                       "4x4v32", "4x2v32", "8x2v32", "3x4v32")]}
GEMMS = [{"f16.q8_few_max_rows": "0"},  # no few-row MMA: 2-16 rows through the tensor tiles / dequant
         {"f16.q8_tensor_max_rows": "16"}, {"f16.q8_tensor_max_rows": "4096"},
         {"f16.q8_tensor_max_rows": "4096", "f16.mx_swiglu_gu": "0"},
         {"f16.q8_tensor_max_rows": "4096", "f16.mx_swiglu_gu": "4096"},
         {"f16.q8_tensor_max_rows": "4096", "f16.mx_tensor_tile": "64x64"},
         {"f16.mx_tensor_small_rows": "16"},
         # the few-row tensor GEMV (lk_f16t_gemv[_gu]_mx*_nax[_v32]; Apple10: --device=iphone; the Mac falls back)
         {"f16.mx_gemv_nax_rows": "16"}, {"f16.mx_gemv_nax_rows": "16", "f16.mx_gemv_nax_vl": "32"},
         # the staged tensor GEMM (lk_f16t_gemm[_gu]_mx*st_nax_m16 / _m64; Apple10)
         {"f16.mx_staged_max_rows": "1024"}, {"f16.mx_staged_max_rows": "1024", "f16.mx_staged_m16_max_rows": "0"},
         {"f16.mx_staged_max_rows": "16", "f16.q8_few_max_rows": "0"}]
RMSI = {"mx8": [{"f16.mx_rms_gemv_fused": "1"}, {"f16.mx_rms_gemv_fused": "2"},
                {"f16.mx_rms_gemv_fused": "1", "f16.mx8_gemv": "4x2"}],
        "mx4": [{"f16.mx_rms_gemv_fused": "1"}, {"f16.mx_rms_gemv_fused": "2"},
                {"f16.mx_rms_gemv_fused": "1", "f16.mx4_gemv": "8x2"}]}
IDS = lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default"  # noqa: E731


def _variants(fmt):
    return [(fmt, o) for o in GEMVS[fmt]] + [(fmt, o) for o in GEMMS] + [(fmt, o) for o in RMSI[fmt]]


VARIANTS = _variants("mx8") + _variants("mx4")
VIDS = [f"{f}:{IDS(o)}" for f, o in VARIANTS]


def _codes(fmt, n, k, r):
    if fmt == "mx8":
        c = r.integers(0, 256, size=(n, k)).astype(np.uint8)
        return np.where((c & 0x7F) == 0x7F, c & 0xFE, c).astype(np.uint8)  # no NaN codes (never produced)
    return r.integers(0, 16, size=(n, k)).astype(np.uint8)


def _pack(fmt, c):
    return c if fmt == "mx8" else (c[:, 0::2] | (c[:, 1::2] << 4)).astype(np.uint8)


def _weights(fmt, n, k, r, lo=None, hi=None):
    """(q packed u8, scales u8, codes) with realistic magnitudes (|w| ~ 1e-2 for the GEMM tests)."""
    c = _codes(fmt, n, k, r)
    base = 113 if fmt == "mx8" else 120  # E4M3 up to 448, E2M1 up to 6
    s = r.integers(base - 3 if lo is None else lo, base + 1 if hi is None else hi, size=(n, k // 32)).astype(np.uint8)
    return _pack(fmt, c), s, c


def _w(fmt, q, s, f16w):
    w = MX.dequant(_words(q), s, "mxfp8" if fmt == "mx8" else "mxfp4", np.float64)
    return w.astype(np.float16).astype(np.float64) if f16w else w


def _words(q):
    """MX.dequant takes the uint32 words (any byte stream reinterpreted: rows are whole words for K % 8 == 0)."""
    return np.ascontiguousarray(q).view(np.uint32)


def _data(fmt, m, k, n, seed):
    r = np.random.default_rng(seed)
    x = (r.standard_normal((m, k)) * 2).astype(np.float16)
    g = (1 + 0.3 * r.standard_normal(k)).astype(np.float16)
    q, s, _ = _weights(fmt, n, k, r)
    res = r.standard_normal((m, n)).astype(np.float16)
    return x, g, q, s, res


def _ref(fmt, x, q, s):
    m, k = x.shape
    x64 = x.astype(np.float64)
    w = _w(fmt, q, s, f16w=m > 1)
    ref = x64 @ w.T
    term = 2.0 ** -22 * np.sqrt(k) * np.sqrt((x64 ** 2) @ (w ** 2).T)
    if m == 1:
        term = term + 2.0 ** -20 * (np.abs(x64) @ np.abs(_w(fmt, q, s, False)).T)
    return ref, term


def _check(got, ref, tol, what):
    err = np.abs(got.astype(np.float64) - ref)
    bad = err > tol
    assert not bad.any(), f"{what}: {bad.sum()} elements out of bound, worst err/tol {np.max(err / tol):.3g}"


def _types(*a):
    return [lk.TensorType({np.uint8: lk.u8, np.float16: lk.f16, np.int64: lk.i64}[t.dtype.type], list(t.shape))
            for t in a]


def _exact_h(x, g, eps=1e-5):
    xd = x.astype(np.float64)
    return xd / np.sqrt((xd * xd).mean(-1, keepdims=True) + eps) * g.astype(np.float64)


def _skip(fmt, o, m):
    if o in RMSI[fmt] and m > 1:
        pytest.skip("rmsnorm-folded GEMV: M = 1 only")
    if o in GEMVS[fmt][1:] and m > 1:
        pytest.skip("GEMV shapes: M = 1 only")
    if o in GEMMS and m == 1:
        pytest.skip("GEMM paths: M > 1 only")


def _op(name, fmt):
    return getattr(F, f"{name}_{fmt}_opt_f16_gpu")


@pytest.mark.parametrize("fmt,opts", VARIANTS, ids=VIDS)
@pytest.mark.parametrize("m,k,n", SHAPES)
def test_gemm_add_mx(fmt, opts, m, k, n):
    _skip(fmt, opts, m)
    x, _, q, s, res = _data(fmt, m, k, n, m + 3 * k + n)
    op = _op("gemm_add", fmt)

    def fn(x_, q_, s_, r_):
        return lk.ops.to_cpu(op(*(lk.ops.to_gpu(t) for t in (x_, q_, s_, r_))))
    got = lk.compile(fn, input_types=_types(x, q, s, res), options=opts)(x, q, s, res).numpy()
    ref, term = _ref(fmt, x, q, s)
    ref = ref + res.astype(np.float64)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"gemm_add_{fmt} {m}x{k}x{n} {opts}")


def _rms_run(fmt, swiglu, x, g, q, s, opts):
    op = _op("rmsnorm_gemm_swiglu" if swiglu else "rmsnorm_gemm", fmt)

    def fn(x_, g_, q_, s_):
        xs, gs = lk.ops.to_gpu(x_), lk.ops.to_gpu(g_)
        y = op(xs, gs, lk.ops.to_gpu(q_), lk.ops.to_gpu(s_), 1e-5)
        return lk.ops.to_cpu(y), lk.ops.to_cpu(F.rmsnorm_f16_gpu(xs, gs, 1e-5))
    a, h = lk.compile(fn, input_types=_types(x, g, q, s), options=opts)(x, g, q, s)
    return a.numpy(), h.numpy()


@pytest.mark.parametrize("fmt,opts", VARIANTS, ids=VIDS)
@pytest.mark.parametrize("m,k,n", SHAPES)
def test_rmsnorm_gemm_mx(fmt, opts, m, k, n):
    _skip(fmt, opts, m)
    x, g, q, s, _ = _data(fmt, m, k, n, m + 5 * k + n)
    got, h = _rms_run(fmt, False, x, g, q, s, opts)
    if opts in RMSI[fmt]:
        h = _exact_h(x, g)
    ref, term = _ref(fmt, h, q, s)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"rmsnorm_gemm_{fmt} {m}x{k}x{n} {opts}")


@pytest.mark.parametrize("fmt,opts", VARIANTS, ids=VIDS)
@pytest.mark.parametrize("m,k,n", SWIGLU)
def test_rmsnorm_gemm_swiglu_mx(fmt, opts, m, k, n):
    _skip(fmt, opts, m)
    x, g, q, s, _ = _data(fmt, m, k, 2 * n, m + 7 * k + n)
    got, h = _rms_run(fmt, True, x, g, q, s, opts)
    if opts in RMSI[fmt] and opts.get("f16.mx_rms_gemv_fused") == "1":
        h = _exact_h(x, g)
    ref2, term2 = _ref(fmt, h, q, s)
    gt, up = ref2[:, :n], ref2[:, n:]
    silu = gt / (1 + np.exp(-gt))
    ref = silu * up
    term = 1.1 * (term2[:, :n] * np.abs(up) + term2[:, n:] * np.abs(silu))
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"rmsnorm_gemm_swiglu_{fmt} {m}x{k}x{n} {opts}")


def _every_code_weights(fmt, n, k, lo, hi, seed):
    """Every element code in every row, scale exponents spread over [lo, hi]."""
    r = np.random.default_rng(seed)
    ncode = 256 if fmt == "mx8" else 16
    c = np.tile(np.arange(ncode, dtype=np.uint8), (n, k // ncode + 1))[:, :k]
    if fmt == "mx8":
        c = np.where((c & 0x7F) == 0x7F, c & 0xFE, c).astype(np.uint8)
    c = np.ascontiguousarray(r.permuted(c, axis=1))
    s = r.integers(lo, hi + 1, size=(n, k // 32)).astype(np.uint8)
    return _pack(fmt, c), s


@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("dev", ["cpu", "gpu"])
@pytest.mark.parametrize("n,k,tr,lo,hi", [(8, 256, False, 100, 132), (100, 3072, False, 110, 125),
                                          (300, 1024, True, 103, 135), (5, 64, True, 120, 120)])
def test_dequant_mx(fmt, dev, n, k, tr, lo, hi):
    """Every code, scale exponents from f16 subnormal products to large weights: = f16(exact w) bit for bit."""
    q, s = _every_code_weights(fmt, n, k, lo, hi, n + k)
    want = _w(fmt, q, s, f16w=True).astype(np.float16)
    want = want.T if tr else want
    if dev == "cpu":
        fn = C.dequant_mx8 if fmt == "mx8" else C.dequant_mx4
        got = lk.compile(lambda q_, s_: fn(q_, s_, transpose=tr), input_types=_types(q, s))(q, s).numpy()
    else:
        fn = F.dequant_mx8_f16_gpu if fmt == "mx8" else F.dequant_mx4_f16_gpu
        got = lk.compile(lambda q_, s_: lk.ops.to_cpu(fn(lk.ops.to_gpu(q_), lk.ops.to_gpu(s_), transpose=tr)),
                         input_types=_types(q, s))(q, s).numpy()
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16)), f"{np.sum(got.view(np.uint16) != want.view(np.uint16))} differ"


@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("t,v,d", [(1, 1000, 64), (5, 3000, 3072), (3, 128256, 3072)])
def test_embedding_mx(fmt, t, v, d):
    q, s = _every_code_weights(fmt, v, d, 105, 130, t + v + d)
    ids = np.random.default_rng(t).integers(0, v, size=t).astype(np.int64)
    ids[0] = v - 1
    op = _op("embedding", fmt)

    def fn(i_, q_, s_):
        return lk.ops.to_cpu(op(*(lk.ops.to_gpu(a) for a in (i_, q_, s_))))
    got = lk.compile(fn, input_types=_types(ids, q, s))(ids, q, s).numpy()
    want = _w(fmt, q[ids], s[ids], f16w=True).astype(np.float16)
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))


@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("t,v,d", [(1, 4099, 1024), (2, 128256, 3072)])
def test_lm_head_last_mx(fmt, t, v, d):
    x, _, q, s, _ = _data(fmt, t, d, v, 2 * t + v + d)
    op = _op("lm_head_last", fmt)

    def fn(x_, q_, s_):
        return lk.ops.to_cpu(op(*(lk.ops.to_gpu(a) for a in (x_, q_, s_))))
    got = lk.compile(fn, input_types=_types(x, q, s))(x, q, s).numpy()
    ref, term = _ref(fmt, x[-1:], q, s)
    _check(got.astype(np.float64), ref, 2.0 ** -23 * np.abs(ref) + SUB + term, f"lm_head_last_{fmt} {t}x{d}x{v}")
