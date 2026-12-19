"""Q4_0 weight GPU ops (llama.cpp GGUF Q4_0: blocks of 32, w = d (q - 8), q 0..15 in pair-order nibbles, no bias plane;
the Gemma 4 31B port, docs/impl-notes/gemma4-31b-port-plan.md): gemm_q40_opt, gemm_add_q40_opt,
rmsnorm_gemm[_geglu]_q40_opt, lm_head_last_q40_opt vs float64.

The kernels are the 4-bit ones with BITS = 40, so the bounds are tests/kernels/test_q80_gpu.py's: M = 1 never rounds
the weight (float d * (sum(x q) - 8 sum(x)) per lane slice; reference = the exact dequantized weight); M > 1 computes
x @ f16(w)^T (reference in float64 on the f16-rounded weight). The rmsnorm ops: Gemma's norm half(x r g) (one rounding;
rmsnorm_g4) at M > 1, the norm folded into the GEMV at M = 1 (exact normalized row). Gated ops: GeGLU (gelu_tanh)."""
import numpy as np
import pytest

import lokinfer as lk
from lokinfer.ops import f16_gpu as F

U = 2.0 ** -11
SUB = 2.0 ** -25
# Gemma 4 31B shapes (K 5376 / 21504; N 8192 + 2 x 4096 qkv, 8192 + 2048 global qk, 5376, 2 x 21504) + odd ones
SHAPES = [(1, 5376, 16384), (1, 21504, 5376), (1, 8192, 5376), (1, 64, 8), (2, 5376, 512), (16, 5376, 1024),
          (5, 3072, 1024), (12, 21504, 512), (1, 5376, 10240), (40, 5376, 1024), (300, 2048, 384), (128, 5376, 640)]
GATED = [(1, 5376, 2048), (1, 64, 24), (9, 1024, 512), (100, 2048, 640), (640, 1024, 8192), (1, 5376, 21504)]
GEMVS = [{}] + [{"f16.q40_gemv": v} for v in ("4x4", "4x2", "2x4", "8x1", "4x2v32", "8x2v32", "4x4v32", "2x4v32",
                                               "4x8v32")]
GEMMS = [{"f16.q8_few_max_rows": "0"}, {"f16.q8_few_max_rows": "0", "f16.q8_direct_max_rows": "1"},
         {"f16.q8_tile_small": "64x32"}, {"f16.q8_big_min_rows": "2"},
         {"f16.q40_half_dequant": "0"}, {"f16.q40_half_dequant": "0", "f16.q8_big_min_rows": "2"},
         {"f16.q8_tile_big": "128x64", "f16.q8_big_min_rows": "2"},
         {"f16.q8_tile_big": "128x32", "f16.q8_big_min_rows": "2"}, {"f16.q8_splitk": "512"},
         {"f16.q8_swiglu_split": "0"}, {"f16.q8_swiglu_split": "1024", "f16.q8_big_min_rows": "2"},
         {"f16.q8_splitk": "4096", "f16.q8_big_min_rows": "2"},
         {"f16.q40_geglu_gu": "2"}, {"f16.q40_geglu_gu": "2", "f16.q8_few_max_rows": "0"}, {"f16.q40_geglu_gu": "0"},
         {"f16.q40_big2_rows": "2,100000", "f16.q8_few_max_rows": "0", "f16.q8_big_min_rows": "2"}]
RMSI = [{"f16.q40_rms_gemv_fused": "0"}, {"f16.q40_rms_gemv_fused": "2"},
        {"f16.q40_rms_gemv_fused": "1", "f16.q40_gemv": "4x2v32", "f16.q40_gemv_geglu": "4x2v32"}]
VARIANTS = GEMVS + GEMMS + RMSI


def _data(m, k, n, seed):
    r = np.random.default_rng(seed)
    x = (r.standard_normal((m, k)) * 2).astype(np.float16)
    g = (1 + 0.3 * r.standard_normal(k)).astype(np.float16)
    q = r.integers(0, 16, size=(n, k), dtype=np.uint8)
    d = (r.standard_normal((n, k // 32)) * 0.02 / np.sqrt(k / 64)).astype(np.float16)
    res = r.standard_normal((m, n)).astype(np.float16)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
    return x, g, q, d, res, packed


def _w(q, d, f16w):
    n, k = q.shape
    w = ((q.astype(np.float64) - 8).reshape(n, k // 32, 32) * d.astype(np.float64)[:, :, None]).reshape(n, k)
    return w.astype(np.float16).astype(np.float64) if f16w else w


def _ref(x, q, d, gemv):
    """(reference [M, N], float term [M, N]) for the path the op takes (test_q80_gpu.py's bound)."""
    m, k = x.shape
    n = q.shape[0]
    x64 = x.astype(np.float64)
    w = _w(q, d, f16w=not gemv)
    ref = x64 @ w.T
    term = 2.0 ** -22 * np.sqrt(k) * np.sqrt((x64 ** 2) @ (w ** 2).T)
    if gemv:  # float sum(x q) and 8 sum(x) per block (magnitudes up to 15 |x|), then d *
        xg = np.abs(x64).reshape(m, k // 32, 32)
        qx = np.einsum("mgj,ngj->mng", xg, (q.astype(np.float64) + 8).reshape(n, k // 32, 32))
        term = term + 2.0 ** -21 * np.abs(qx * d.astype(np.float64)[None]).sum(-1)
    return ref, term


def _check(got, ref, tol, what):
    err = np.abs(got.astype(np.float64) - ref)
    bad = err > tol
    assert not bad.any(), f"{what}: {bad.sum()} elements out of bound, worst err/tol {np.max(err / tol):.3g}"


def _types(*a):
    return [lk.TensorType({np.uint8: lk.u8, np.float16: lk.f16, np.int64: lk.i64}[t.dtype.type], list(t.shape))
            for t in a]


def _exact_h(x, g, eps=1e-6):
    xd = x.astype(np.float64)
    return xd / np.sqrt((xd * xd).mean(-1, keepdims=True) + eps) * g.astype(np.float64)


def _skip(o, m):
    if o in RMSI[1:] and m > 1:
        pytest.skip("rmsnorm-folded GEMV: M = 1 only")
    if o in GEMVS[1:] and m > 1:
        pytest.skip("GEMV shapes: M = 1 only")
    if o in GEMMS and m == 1:
        pytest.skip("GEMM paths: M > 1 only")


IDS = lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default"  # noqa: E731


@pytest.mark.parametrize("opts", GEMVS + GEMMS, ids=IDS)
@pytest.mark.parametrize("m,k,n", SHAPES)
@pytest.mark.parametrize("res", [False, True])
def test_gemm_q40(m, k, n, opts, res):
    _skip(opts, m)
    x, _, q, d, r_, p = _data(m, k, n, m + 3 * k + n)
    if res:
        def fn(x_, q_, d_, rr):
            return lk.ops.to_cpu(F.gemm_add_q40_opt_f16_gpu(*(lk.ops.to_gpu(t) for t in (x_, q_, d_, rr))))
        got = lk.compile(fn, input_types=_types(x, p, d, r_), options=opts)(x, p, d, r_).numpy()
    else:
        def fn(x_, q_, d_):
            return lk.ops.to_cpu(F.gemm_q40_opt_f16_gpu(*(lk.ops.to_gpu(t) for t in (x_, q_, d_))))
        got = lk.compile(fn, input_types=_types(x, p, d), options=opts)(x, p, d).numpy()
    ref, term = _ref(x, q, d, gemv=m == 1)
    if res:
        ref = ref + r_.astype(np.float64)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"gemm_q40 {m}x{k}x{n} {opts} res={res}")


def _rms_run(gated, x, g, p, d, opts):
    op = F.rmsnorm_gemm_geglu_q40_opt_f16_gpu if gated else F.rmsnorm_gemm_q40_opt_f16_gpu

    def fn(x_, g_, q_, d_):
        xs, gs = lk.ops.to_gpu(x_), lk.ops.to_gpu(g_)
        y = op(xs, gs, lk.ops.to_gpu(q_), lk.ops.to_gpu(d_), 1e-6)
        return lk.ops.to_cpu(y), lk.ops.to_cpu(F.rmsnorm_g4_f16_gpu(xs, gs, 1e-6))
    a, h = lk.compile(fn, input_types=_types(x, g, p, d), options=opts)(x, g, p, d)
    return a.numpy(), h.numpy()


def _fused(opts, m, gated):
    """True when the op runs the norm folded into the GEMV (exact normalized row)."""
    v = opts.get("f16.q40_rms_gemv_fused", "1")
    return m == 1 and (v == "1" or (v == "2" and not gated))


@pytest.mark.parametrize("opts", VARIANTS, ids=IDS)
@pytest.mark.parametrize("m,k,n", SHAPES)
def test_rmsnorm_gemm_q40(m, k, n, opts):
    _skip(opts, m)
    x, g, q, d, _, p = _data(m, k, n, m + 5 * k + n)
    got, h = _rms_run(False, x, g, p, d, opts)
    if _fused(opts, m, False):
        h = _exact_h(x, g)
    ref, term = _ref(h, q, d, gemv=m == 1)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"rmsnorm_gemm_q40 {m}x{k}x{n} {opts}")


def _gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


@pytest.mark.parametrize("opts", VARIANTS, ids=IDS)
@pytest.mark.parametrize("m,k,n", GATED)
def test_rmsnorm_gemm_geglu_q40(m, k, n, opts):
    _skip(opts, m)
    x, g, q, d, _, p = _data(m, k, 2 * n, m + 7 * k + n)
    got, h = _rms_run(True, x, g, p, d, opts)
    if _fused(opts, m, True):
        h = _exact_h(x, g)
    ref2, term2 = _ref(h, q, d, gemv=m == 1)
    gt, up = ref2[:, :n], ref2[:, n:]
    ge = _gelu(gt)
    ref = ge * up
    # d gelu / dx <= 1.13; the float gelu itself: a few ulp of float
    term = 1.2 * (term2[:, :n] * np.abs(up) + term2[:, n:] * np.abs(ge)) + 2.0 ** -20 * np.abs(ref)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"rmsnorm_gemm_geglu_q40 {m}x{k}x{n} {opts}")


@pytest.mark.parametrize("opts", GEMVS + GEMMS, ids=IDS)
@pytest.mark.parametrize("m,k,n", GATED)
def test_gemm_geglu_q40(m, k, n, opts):
    """The pre-normed GeGLU op (input = postnorm_add_rms_g4's y): as rmsnorm_gemm_geglu on an f16 row."""
    _skip(opts, m)
    x, _, q, d, _, p = _data(m, k, 2 * n, m + 11 * k + n)

    def fn(x_, q_, d_):
        return lk.ops.to_cpu(F.gemm_geglu_q40_opt_f16_gpu(*(lk.ops.to_gpu(t) for t in (x_, q_, d_))))
    got = lk.compile(fn, input_types=_types(x, p, d), options=opts)(x, p, d).numpy()
    ref2, term2 = _ref(x, q, d, gemv=m == 1)
    gt, up = ref2[:, :n], ref2[:, n:]
    ge = _gelu(gt)
    ref = ge * up
    term = 1.2 * (term2[:, :n] * np.abs(up) + term2[:, n:] * np.abs(ge)) + 2.0 ** -20 * np.abs(ref)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"gemm_geglu_q40 {m}x{k}x{n} {opts}")


@pytest.mark.parametrize("t,v,d", [(1, 1000, 64), (5, 3000, 5376), (3, 262144, 5376)])
def test_lm_head_last_q40(t, v, d):
    x, _, q, sc, _, p = _data(t, d, v, t + v + d)

    def fn(x_, q_, s_):
        return lk.ops.to_cpu(F.lm_head_last_q40_opt_f16_gpu(*(lk.ops.to_gpu(a) for a in (x_, q_, s_))))
    got = lk.compile(fn, input_types=_types(x, p, sc))(x, p, sc).numpy()
    ref, term = _ref(x[-1:], q, sc, gemv=True)
    _check(got, ref, 2.0 ** -23 * np.abs(ref) + SUB + term, f"lm_head_last_q40 {t}x{v}x{d}")


@pytest.mark.parametrize("t,v,d", [(1, 1000, 64), (5, 3000, 5376), (3, 262144, 5376)])
def test_embedding_q40_scaled(t, v, d):
    _, _, q, sc, _, p = _data(1, d, v, t + v + d)
    ids = np.random.default_rng(t).integers(0, v, size=t).astype(np.int64)
    ids[0] = v - 1
    s = float(np.float32(np.sqrt(5376.0)))

    def fn(i_, q_, s_):
        return lk.ops.to_cpu(F.embedding_q40_scaled_f16_gpu(*(lk.ops.to_gpu(a) for a in (i_, q_, s_)), s))
    got = lk.compile(fn, input_types=_types(ids, p, sc))(ids, p, sc).numpy()
    w = ((q[ids].astype(np.float32) - 8).reshape(t, d // 32, 32) * sc[ids].astype(np.float32)[:, :, None]).reshape(t, d)
    want = (w * np.float32(s)).astype(np.float16)
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))
