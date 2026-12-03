"""4-bit weight GPU ops (MLX affine 4-bit, group 64; the Llama 3 4-bit port, docs/impl-notes/llama3-q4-port-plan.md):
gemm_add_q4_opt, rmsnorm_gemm[_swiglu]_q4_opt, embedding_q4_opt, lm_head_last_q4_opt, lm_head_argmax_cert_q4_opt vs
float64. q is packed u8[N, K / 2] (byte i = values 2i (low nibble), 2i + 1 (high)).

The same two arithmetic paths and bounds as tests/kernels/test_q8_gpu.py (the kernels are the 8-bit ones with a 4-bit
unpack): M = 1 never rounds the weight (float s * sum(x q) + b * sum(x) per 16-value lane slice; reference the exact
dequantized weight); M > 1 computes x @ f16(w)^T (reference in float64 on the f16-rounded weight). Every GEMV shape,
every M > 1 path / tile option; the tensor-op variants run on Apple10+ only (pytest --device=iphone)."""
import numpy as np
import pytest

import lokinfer as lk
from lokinfer.ops import f16_gpu as F

U = 2.0 ** -11
SUB = 2.0 ** -25
SHAPES = [(1, 4096, 4096), (1, 4096, 1000), (1, 14336, 4096), (1, 64, 8), (2, 4096, 512), (16, 1024, 6144),
          (5, 3072, 1024), (12, 14336, 4096), (16, 4096, 28672), (1, 3072, 3072), (1, 8192, 3072),
          (40, 4096, 1024), (300, 2048, 384), (128, 3072, 1024), (64, 1024, 4096)]
SWIGLU = [(1, 4096, 2048), (1, 64, 24), (9, 1024, 512), (100, 2048, 640), (1, 3072, 8192),
          (640, 1024, 8192), (128, 1024, 512)]  # 640 x 2 x 8192 floats > the 36 MB split buffer: the split SwiGLU runs in row chunks
GEMVS = [{}] + [{"f16.q4_gemv": v} for v in ("8x1", "4x1", "4x2", "8x2", "2x4", "8x4", "4x8", "2x8", "3x4",
                                              "4x4v32", "4x2v32", "2x4v32", "8x2v32", "3x4v32")] + \
        [{"f16.q4_gemv_swiglu": v} for v in ("8x1", "4x2", "2x4", "4x2v32", "4x4v32", "8x2v32")]
GEMMS = [{"f16.q8_few_max_rows": "0"}, {"f16.q8_few_max_rows": "0", "f16.q8_direct_max_rows": "1"},
         {"f16.q8_tile_small": "64x32"}, {"f16.q8_bk": "64"}, {"f16.q8_big_min_rows": "2"},
         {"f16.q4_half_dequant": "0"}, {"f16.q4_half_dequant": "0", "f16.q8_big_min_rows": "2"},
         {"f16.q4_half_dequant": "0", "f16.q8_bk": "64"}, {"f16.q8_tile_big": "128x64", "f16.q8_big_min_rows": "2"},
         {"f16.q8_tile_big": "128x32", "f16.q8_big_min_rows": "2"}, {"f16.q8_splitk": "512"},
         {"f16.q8_swiglu_split": "0"}, {"f16.q8_swiglu_split": "1024", "f16.q8_big_min_rows": "2"},
         {"f16.q8_splitk": "4096", "f16.q8_big_min_rows": "2"}, {"f16.q8_big_min_rows": "2", "f16.q8_bk": "64"}]
TENSOR = [{"f16.q8_tensor_max_rows": "16"}, {"f16.q8_tensor_max_rows": "4096"},
          {"f16.q8_tensor_max_rows": "4096", "f16.q4_half_dequant": "0"},
          # the shared-B-tile kernels (lk_f16t_gemm[_swiglu]_q4s_nax[_f32], one dequant per 128 rows; 2026-11-18)
          {"f16.q8_tensor_max_rows": "4096", "f16.q8_tensor_shared_min_rows": "17"},
          {"f16.q8_tensor_max_rows": "4096", "f16.q8_tensor_shared_min_rows": "17", "f16.q4_half_dequant": "0"},
          # the gate-up paired SwiGLU tensor kernel (lk_f16t_gemm_gu_q4_nax[_hd]; 2026-11-18)
          {"f16.q8_tensor_max_rows": "4096", "f16.q4_swiglu_gu": "4096"},
          {"f16.q8_tensor_max_rows": "4096", "f16.q4_swiglu_gu": "4096", "f16.q4_half_dequant": "0"},
          {"f16.q8_tensor_max_rows": "4096", "f16.q4_tensor_tile": "64x64", "f16.q4_swiglu_gu": "4096"},
          # 16-row tensor tiles for 2-16 rows (lk_f16t_gemm_q4_nax_16x64, lk_f16t_gemm_gu_q4_nax_16; 2026-11-18)
          {"f16.q4_tensor_small_rows": "16"}, {"f16.q4_tensor_small_rows": "16", "f16.q4_half_dequant": "0"},
          {"f16.q4_tensor_small_rows": "16", "f16.q4_tensor_small_bn": "32"},
          # the staged kernels (lk_f16t_gemm[_gu]_q4st_nax_m16 / _m64; 2026-11-18)
          {"f16.q4_staged_max_rows": "4096"}, {"f16.q4_staged_max_rows": "4096", "f16.q4_half_dequant": "0"},
          {"f16.q4_staged_max_rows": "4096", "f16.q4_staged_m16_max_rows": "0"},
          {"f16.q4_staged_max_rows": "1024", "f16.q4_staged_min_rows": "17", "f16.q4_tensor_small_rows": "16"},
          # the few-row tensor "GEMV" (lk_f16t_gemv[_gu]_q4_nax[_hd]; 2026-11-19)
          {"f16.q4_gemv_nax_rows": "16"}, {"f16.q4_gemv_nax_rows": "16", "f16.q4_half_dequant": "0"}]
# M = 1 with the rmsnorm folded into the GEMV (reference: the exact normalized row, no half rounding)
RMSI = [{"f16.q4_rms_gemv_fused": "1"}, {"f16.q4_rms_gemv_fused": "2"},
        {"f16.q4_rms_gemv_fused": "1", "f16.q4_gemv": "4x2v32", "f16.q4_gemv_swiglu": "4x2v32"},
        {"f16.q4_rms_gemv_fused": "1", "f16.q4_gemv": "2x4", "f16.q4_gemv_swiglu": "4x2"}]
VARIANTS = GEMVS + GEMMS + TENSOR + RMSI


def pack4(v):
    """values 0..15 [N, K] -> packed u8[N, K / 2] (low nibble = the even value)."""
    return (v[:, 0::2] | (v[:, 1::2] << 4)).astype(np.uint8)


def _data(m, k, n, seed):
    r = np.random.default_rng(seed)
    x = (r.standard_normal((m, k)) * 2).astype(np.float16)
    g = (1 + 0.3 * r.standard_normal(k)).astype(np.float16)
    v = r.integers(0, 16, size=(n, k), dtype=np.uint8)
    sc = (np.abs(r.standard_normal((n, k // 64))) * 0.3 / np.sqrt(k / 64) + 1e-3).astype(np.float16)
    bi = (-sc.astype(np.float32) * 8 + r.standard_normal((n, k // 64)) * 0.01).astype(np.float16)  # ~centered
    res = r.standard_normal((m, n)).astype(np.float16)
    return x, g, v, pack4(v), sc, bi, res


def _w(v, sc, bi, f16w):
    n, k = v.shape
    w = (v.astype(np.float64).reshape(n, k // 64, 64) * sc.astype(np.float64)[:, :, None]
         + bi.astype(np.float64)[:, :, None]).reshape(n, k)
    return w.astype(np.float16).astype(np.float64) if f16w else w


def _ref(x, v, sc, bi):
    """(reference [M, N], float term [M, N]) for the path the op takes at this M (test_q8_gpu.py's bound)."""
    m, k = x.shape
    n = v.shape[0]
    x64 = x.astype(np.float64)
    w = _w(v, sc, bi, f16w=m > 1)
    ref = x64 @ w.T
    term = 2.0 ** -22 * np.sqrt(k) * np.sqrt((x64 ** 2) @ (w ** 2).T)
    if m == 1:
        xg = x64.reshape(m, k // 64, 64)
        qx = np.einsum("mgj,ngj->mng", xg, v.astype(np.float64).reshape(n, k // 64, 64))
        xs = xg.sum(-1)
        mag = np.abs(qx * sc.astype(np.float64)[None]).sum(-1) + np.abs(xs[:, None, :] * bi.astype(np.float64)[None]).sum(-1)
        term = term + 2.0 ** -21 * mag
    return ref, term


def _check(got, ref, tol, what):
    err = np.abs(got.astype(np.float64) - ref)
    bad = err > tol
    assert not bad.any(), f"{what}: {bad.sum()} elements out of bound, worst err/tol {np.max(err / tol):.3g}"


def _types(*a):
    return [lk.TensorType({np.uint8: lk.u8, np.float16: lk.f16, np.int32: lk.i32, np.float32: lk.f32,
                           np.int64: lk.i64}[t.dtype.type], list(t.shape)) for t in a]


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


IDS = lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default"  # noqa: E731


@pytest.mark.parametrize("opts", VARIANTS, ids=IDS)
@pytest.mark.parametrize("m,k,n", SHAPES)
def test_gemm_add_q4(m, k, n, opts):
    _skip(opts, m)
    x, _, v, q, sc, bi, res = _data(m, k, n, m + 3 * k + n)

    def fn(x_, q_, s_, b_, r_):
        return lk.ops.to_cpu(F.gemm_add_q4_opt_f16_gpu(*(lk.ops.to_gpu(t) for t in (x_, q_, s_, b_, r_))))
    got = lk.compile(fn, input_types=_types(x, q, sc, bi, res), options=opts)(x, q, sc, bi, res).numpy()
    ref, term = _ref(x, v, sc, bi)
    ref = ref + res.astype(np.float64)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"gemm_add_q4 {m}x{k}x{n} {opts}")


def _rms_run(swiglu, x, g, q, sc, bi, opts):
    op = F.rmsnorm_gemm_swiglu_q4_opt_f16_gpu if swiglu else F.rmsnorm_gemm_q4_opt_f16_gpu

    def fn(x_, g_, q_, s_, b_):
        xs, gs = lk.ops.to_gpu(x_), lk.ops.to_gpu(g_)
        y = op(xs, gs, lk.ops.to_gpu(q_), lk.ops.to_gpu(s_), lk.ops.to_gpu(b_), 1e-5)
        return lk.ops.to_cpu(y), lk.ops.to_cpu(F.rmsnorm_f16_gpu(xs, gs, 1e-5))
    a, h = lk.compile(fn, input_types=_types(x, g, q, sc, bi), options=opts)(x, g, q, sc, bi)
    return a.numpy(), h.numpy()


@pytest.mark.parametrize("opts", VARIANTS, ids=IDS)
@pytest.mark.parametrize("m,k,n", SHAPES)
def test_rmsnorm_gemm_q4(m, k, n, opts):
    _skip(opts, m)
    x, g, v, q, sc, bi, _ = _data(m, k, n, m + 5 * k + n)
    got, h = _rms_run(False, x, g, q, sc, bi, opts)
    if opts in RMSI:
        h = _exact_h(x, g)
    ref, term = _ref(h, v, sc, bi)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"rmsnorm_gemm_q4 {m}x{k}x{n} {opts}")


@pytest.mark.parametrize("opts", VARIANTS, ids=IDS)
@pytest.mark.parametrize("m,k,n", SWIGLU)
def test_rmsnorm_gemm_swiglu_q4(m, k, n, opts):
    _skip(opts, m)
    x, g, v, q, sc, bi, _ = _data(m, k, 2 * n, m + 7 * k + n)
    got, h = _rms_run(True, x, g, q, sc, bi, opts)
    if opts in RMSI and opts.get("f16.q4_rms_gemv_fused") == "1":
        h = _exact_h(x, g)
    ref2, term2 = _ref(h, v, sc, bi)
    gt, up = ref2[:, :n], ref2[:, n:]
    silu = gt / (1 + np.exp(-gt))
    ref = silu * up
    term = 1.1 * (term2[:, :n] * np.abs(up) + term2[:, n:] * np.abs(silu))
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"rmsnorm_gemm_swiglu_q4 {m}x{k}x{n} {opts}")


@pytest.mark.parametrize("m,k,n", [(40, 4096, 1024), (300, 2048, 384), (128, 14336, 512), (5, 4096, 1024),
                                   (16, 14336, 512)])  # 5 / 16 rows: the few-row kernel
def test_half_dequant_bit_exact_q4(m, k, n):
    """The half-precision nibble dequant (f16.q8_half_dequant) forms the same f16 weights as the float one."""
    x, _, _, q, sc, bi, res = _data(m, k, n, 11 * m + k + n)

    def run(o):
        def fn(x_, q_, s_, b_, r_):
            return lk.ops.to_cpu(F.gemm_add_q4_opt_f16_gpu(*(lk.ops.to_gpu(t) for t in (x_, q_, s_, b_, r_))))
        return lk.compile(fn, input_types=_types(x, q, sc, bi, res), options=o)(x, q, sc, bi, res).numpy()
    a = run({"f16.q4_half_dequant": "0"})
    b = run({"f16.q4_half_dequant": "1"})
    assert np.array_equal(a.view(np.uint16), b.view(np.uint16)), f"{np.sum(a != b)} elements differ"


@pytest.mark.parametrize("t,v,d", [(1, 1000, 64), (5, 3000, 3072), (3, 128256, 4096)])
def test_embedding_q4(t, v, d):
    _, _, vals, q, sc, bi, _ = _data(1, d, v, t + v + d)
    ids = np.random.default_rng(t).integers(0, v, size=t).astype(np.int64)
    ids[0] = v - 1

    def fn(i_, q_, s_, b_):
        return lk.ops.to_cpu(F.embedding_q4_opt_f16_gpu(*(lk.ops.to_gpu(a) for a in (i_, q_, s_, b_))))
    got = lk.compile(fn, input_types=_types(ids, q, sc, bi))(ids, q, sc, bi).numpy()
    want = _w(vals[ids], sc[ids], bi[ids], f16w=True).astype(np.float16)
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))


def _cert_run(x, q, sc, bi):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from models.llama3.model import cert_tables_q8
    codes, cs, norms = cert_tables_q8(q, sc, bi)

    def fn(x_, q_, s_, b_, c_, cs_, n_):
        g = [lk.ops.to_gpu(t) for t in (x_, q_, s_, b_, c_, cs_, n_)]
        tok = F.lm_head_argmax_cert_q4_opt_f16_gpu(*g)
        dense = F.lm_head_last_q4_opt_f16_gpu(*g[:4])
        return lk.ops.to_cpu(tok), lk.ops.to_cpu(dense)
    ins = (x, q, sc, bi, codes, cs, norms)
    tok, dense = lk.compile(fn, input_types=_types(*ins))(*ins)
    return int(tok.numpy()[0]), dense.numpy()[0]


@pytest.mark.parametrize("t,v,d", [(1, 4099, 1024), (2, 128256, 3072)])
def test_lm_head_last_q4(t, v, d):
    x, _, vals, q, sc, bi, _ = _data(t, d, v, 2 * t + v + d)
    _, dense = _cert_run(x, q, sc, bi)
    ref, term = _ref(x[-1:], vals, sc, bi)
    _check(dense[None].astype(np.float64), ref, 2.0 ** -23 * np.abs(ref) + SUB + term, f"lm_head_last_q4 {t}x{d}x{v}")


@pytest.mark.parametrize("t,v,d,case", [(1, 4099, 1024, "random"), (3, 20000, 2048, "random"), (1, 1000, 512, "dup"),
                                        (1, 3000, 256, "flat"), (2, 128256, 3072, "random")])
def test_lm_head_argmax_cert_q4(t, v, d, case):
    """The certified 4-bit head = the dense q4 head + argmax (ties -> the smallest row), incl. exact duplicates of the
    best row and a near-flat head (the fallback)."""
    x, _, _, q, sc, bi, _ = _data(t, d, v, t + v + d)
    if case == "dup":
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
