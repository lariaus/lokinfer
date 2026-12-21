"""Q8_0 weight GPU ops (llama.cpp GGUF: blocks of 32, w = d * q, q int8, no bias; the GGUF ports,
docs/impl-notes/llama3-gguf-port-plan.md): gemm_add_q80_opt, rmsnorm_gemm[_swiglu]_q80_opt, embedding_q80_opt,
lm_head_last_q80_opt, lm_head_argmax_cert_q80_opt, dequant_q80 (CPU + GPU) vs float64.

The kernels are the 8-bit ones with BITS = 80 (signed bytes, one scale per 32, no bias term), so the bounds are
tests/kernels/test_q8_gpu.py's: M = 1 never rounds the weight (float d * sum(x q) per 16-value lane slice; reference
the exact dequantized weight); M > 1 computes x @ f16(w)^T (reference in float64 on the f16-rounded weight). Every
GEMV shape, every M > 1 path / tile option; the tensor-op variants run on Apple10+ only (pytest --device=iphone)."""
import numpy as np
import pytest

import lokinfer as lk
from lokinfer.ops import f16 as C
from lokinfer.ops import f16_gpu as F

U = 2.0 ** -11
SUB = 2.0 ** -25
SHAPES = [(1, 4096, 4096), (1, 4096, 1000), (1, 14336, 4096), (1, 64, 8), (2, 4096, 512), (16, 1024, 6144),
          (5, 3072, 1024), (12, 14336, 4096), (16, 4096, 28672), (1, 3072, 3072), (1, 8192, 3072),
          (40, 4096, 1024), (300, 2048, 384), (128, 3072, 1024), (128, 5120, 48), (1, 5120, 96)]
SWIGLU = [(1, 4096, 2048), (1, 64, 24), (9, 1024, 512), (100, 2048, 640), (1, 3072, 8192),
          (640, 1024, 8192)]  # 640 x 2 x 8192 floats > the 36 MB split buffer: the split SwiGLU runs in row chunks
GEMVS = [{}] + [{"f16.q80_gemv": v} for v in ("8x1", "4x1", "4x2", "8x2", "2x4", "4x4")] + \
    [{"f16.q8_gemv_small": "4x4:128"}] + \
    [{"f16.q80_gemv": "8x1s", "f16.q8_gemv_small": "4x4:8192", "f16.q8_gemv_short": v} for v in ("2x4:4096", "2x2:64")] + \
    [{"f16.q80_gemv": "8x1s", "f16.q8_gemv_small": "4x4:8192", "f16.q8_gemv_long": v} for v in ("8x1:2048", "4x2:64")] + \
    [{"f16.q80_gemv": "8x1s", "f16.q8_gemv_small": "4x4:8192"}]  # N <= 128 on 4x4 (Qwen3.8's packed beta | alpha N 96); MN5
GEMMS = [{"f16.q8_few_max_rows": "0"}, {"f16.q8_few_max_rows": "0", "f16.q8_direct_max_rows": "1"},
         {"f16.q8_tile_small": "64x32"}, {"f16.q8_bk": "64"}, {"f16.q8_big_min_rows": "2"},
         {"f16.q80_half_dequant": "1"}, {"f16.q80_half_dequant": "1", "f16.q8_big_min_rows": "2"},
         {"f16.q80_half_dequant": "1", "f16.q8_bk": "64"}, {"f16.q8_tile_big": "128x64", "f16.q8_big_min_rows": "2"},
         {"f16.q8_tile_big": "128x32", "f16.q8_big_min_rows": "2"}, {"f16.q8_splitk": "512"}, {"f16.q8_splitk": "4096", "f16.q8_splitk_smax": "64", "f16.q8_splitk_small_n": "64"},
         {"f16.q8_swiglu_split": "0"}, {"f16.q8_swiglu_split": "1024", "f16.q8_big_min_rows": "2"},
         {"f16.q8_splitk": "4096", "f16.q8_big_min_rows": "2"},
         # 2026-12-18: no split for narrow GEMMs + idle scratch (overlap)
         {"f16.q8_splitk": "768", "f16.q8_overlap": "1", "f16.q8_splitk_direct": "1024:2"},
         # 2026-12-20: the prefetching 64x64 split-K tile (full tiles; edge tiles keep the plain one)
         {"f16.q8_splitk": "4096", "f16.q80_sk_pf": "1", "f16.q8_splitk_smax": "6"}, {"f16.q8_splitk": "4096", "f16.q80_sk_pf": "2", "f16.q8_splitk_smax": "6"}, {"f16.q80_pt": "1"}, {"f16.q80_pt": "1", "f16.q8_splitk": "1024", "f16.q80_sk_pf": "2"}, {"f16.q80_pt32": "1", "f16.q8_tile_small": "64x32"}, {"f16.q80_pt32": "1", "f16.q8_splitk": "1024", "f16.q8_tile_small": "64x32@512", "f16.q8_t64x32": "128x1024x3072,128x1000x3072"}, {"f16.q80_pt": "2", "f16.q8_splitk": "1024", "f16.q80_sk_pf": "3"},
         *({"f16.q8_splitk": "4096", "f16.q80_sk_pf": "2", "f16.q80_sk_s": v} for v in ("128x1024x3072:5,64x128x4096:7", "128x1024x3072:11")),
         # 2026-12-21: the DP + split-K hybrid on (128, 3072, 1024): 1 whole-K tile row + 1 in 3 K slices
         {"f16.q8_splitk": "4096", "f16.q80_sk_pf": "2", "f16.q80_pt": "1", "f16.q80_hy": "128x1024x3072:1:3"},
         # 2026-12-21: an explicit q80_sk_s shape entry wins over q8_splitk_direct (128x1024x3072 split, the rest direct)
         {"f16.q8_splitk": "4096", "f16.q80_sk_pf": "2", "f16.q80_sk_s": "128x1024x3072:5", "f16.q8_overlap": "1",
          "f16.q8_splitk_direct": "1024:2"},
         {"f16.q8_splitk": "1024", "f16.q8_tile_small": "64x32@512", "f16.q8_t64x32": "128x1024x3072,128x1000x3072"}]
TENSOR = [{"f16.q8_tensor_max_rows": "16"}, {"f16.q8_tensor_max_rows": "4096"},
          {"f16.q8_tensor_max_rows": "4096", "f16.q80_half_dequant": "1"},
          {"f16.q8_tensor_max_rows": "4096", "f16.q8_tensor_shared_min_rows": "17"},
          {"f16.q8_tensor_max_rows": "4096", "f16.q80_swiglu_gu": "4096"},
          {"f16.q8_tensor_max_rows": "4096", "f16.q80_swiglu_gu": "4096", "f16.q80_half_dequant": "1"},
          {"f16.q8_tensor_max_rows": "4096", "f16.q80_tensor_tile": "64x64", "f16.q80_swiglu_gu": "4096"},
          {"f16.q80_tensor_small_rows": "16"}, {"f16.q80_tensor_small_rows": "16", "f16.q80_half_dequant": "1"},
          # the few-row tensor GEMV (lk_f16t_gemv[_gu]_q80_nax[_v32][_hd]; 2026-11-19)
          {"f16.q80_gemv_nax_rows": "16"}, {"f16.q80_gemv_nax_rows": "16", "f16.q80_half_dequant": "1"},
          {"f16.q80_gemv_nax_rows": "16", "f16.q80_gemv_nax_vl": "32"},
          {"f16.q80_gemv_nax_rows": "16", "f16.q80_gemv_nax_vl": "32", "f16.q80_half_dequant": "1"}]
RMSI = [{"f16.q80_rms_gemv_fused": "1"}, {"f16.q80_rms_gemv_fused": "2"},
        {"f16.q80_rms_gemv_fused": "1", "f16.q80_gemv": "4x2"}]
VARIANTS = GEMVS + GEMMS + TENSOR + RMSI


def _data(m, k, n, seed):
    r = np.random.default_rng(seed)
    x = (r.standard_normal((m, k)) * 2).astype(np.float16)
    g = (1 + 0.3 * r.standard_normal(k)).astype(np.float16)
    q = r.integers(-128, 128, size=(n, k), dtype=np.int16).astype(np.int8)
    d = (np.abs(r.standard_normal((n, k // 32))) * 0.02 / np.sqrt(k / 64) + 1e-4).astype(np.float16)
    res = r.standard_normal((m, n)).astype(np.float16)
    return x, g, q, d, res


def _w(q, d, f16w):
    n, k = q.shape
    w = (q.astype(np.float64).reshape(n, k // 32, 32) * d.astype(np.float64)[:, :, None]).reshape(n, k)
    return w.astype(np.float16).astype(np.float64) if f16w else w


def _ref(x, q, d):
    """(reference [M, N], float term [M, N]) for the path the op takes at this M (test_q8_gpu.py's bound)."""
    m, k = x.shape
    n = q.shape[0]
    x64 = x.astype(np.float64)
    w = _w(q, d, f16w=m > 1)
    ref = x64 @ w.T
    term = 2.0 ** -22 * np.sqrt(k) * np.sqrt((x64 ** 2) @ (w ** 2).T)
    if m == 1:
        xg = x64.reshape(m, k // 32, 32)
        qx = np.einsum("mgj,ngj->mng", xg, q.astype(np.float64).reshape(n, k // 32, 32))
        term = term + 2.0 ** -21 * np.abs(qx * d.astype(np.float64)[None]).sum(-1)
    return ref, term


def _check(got, ref, tol, what):
    err = np.abs(got.astype(np.float64) - ref)
    bad = err > tol
    assert not bad.any(), f"{what}: {bad.sum()} elements out of bound, worst err/tol {np.max(err / tol):.3g}"


def _types(*a):
    return [lk.TensorType({np.int8: lk.i8, np.uint8: lk.u8, np.float16: lk.f16, np.int32: lk.i32, np.float32: lk.f32,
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
def test_gemm_add_q80(m, k, n, opts):
    _skip(opts, m)
    x, _, q, d, res = _data(m, k, n, m + 3 * k + n)

    def fn(x_, q_, d_, r_):
        return lk.ops.to_cpu(F.gemm_add_q80_opt_f16_gpu(*(lk.ops.to_gpu(t) for t in (x_, q_, d_, r_))))
    got = lk.compile(fn, input_types=_types(x, q, d, res), options=opts)(x, q, d, res).numpy()
    ref, term = _ref(x, q, d)
    ref = ref + res.astype(np.float64)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"gemm_add_q80 {m}x{k}x{n} {opts}")


@pytest.mark.parametrize("opts", VARIANTS, ids=IDS)
@pytest.mark.parametrize("m,k,n", SHAPES)
def test_gemm_q80_nores(m, k, n, opts):
    """gemm_q80_opt: x @ w^T with no residual (the Qwen3.8 projections)."""
    _skip(opts, m)
    if opts in RMSI:
        pytest.skip("rmsnorm-folded GEMV: not this op")
    x, _, q, d, _res = _data(m, k, n, 2 * m + 3 * k + n)

    def fn(x_, q_, d_):
        return lk.ops.to_cpu(F.gemm_q80_opt_f16_gpu(*(lk.ops.to_gpu(t) for t in (x_, q_, d_))))
    got = lk.compile(fn, input_types=_types(x, q, d), options=opts)(x, q, d).numpy()
    ref, term = _ref(x, q, d)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"gemm_q80 {m}x{k}x{n} {opts}")


def _rms_run(swiglu, x, g, q, d, opts):
    op = F.rmsnorm_gemm_swiglu_q80_opt_f16_gpu if swiglu else F.rmsnorm_gemm_q80_opt_f16_gpu

    def fn(x_, g_, q_, d_):
        xs, gs = lk.ops.to_gpu(x_), lk.ops.to_gpu(g_)
        y = op(xs, gs, lk.ops.to_gpu(q_), lk.ops.to_gpu(d_), 1e-5)
        return lk.ops.to_cpu(y), lk.ops.to_cpu(F.rmsnorm_f16_gpu(xs, gs, 1e-5))
    a, h = lk.compile(fn, input_types=_types(x, g, q, d), options=opts)(x, g, q, d)
    return a.numpy(), h.numpy()


@pytest.mark.parametrize("opts", VARIANTS, ids=IDS)
@pytest.mark.parametrize("m,k,n", SHAPES)
def test_rmsnorm_gemm_q80(m, k, n, opts):
    _skip(opts, m)
    x, g, q, d, _ = _data(m, k, n, m + 5 * k + n)
    got, h = _rms_run(False, x, g, q, d, opts)
    if opts in RMSI:
        h = _exact_h(x, g)
    ref, term = _ref(h, q, d)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"rmsnorm_gemm_q80 {m}x{k}x{n} {opts}")


@pytest.mark.parametrize("opts", VARIANTS, ids=IDS)
@pytest.mark.parametrize("m,k,n", SWIGLU)
def test_rmsnorm_gemm_swiglu_q80(m, k, n, opts):
    _skip(opts, m)
    x, g, q, d, _ = _data(m, k, 2 * n, m + 7 * k + n)
    got, h = _rms_run(True, x, g, q, d, opts)
    if opts in RMSI and opts.get("f16.q80_rms_gemv_fused") == "1":
        h = _exact_h(x, g)
    ref2, term2 = _ref(h, q, d)
    gt, up = ref2[:, :n], ref2[:, n:]
    silu = gt / (1 + np.exp(-gt))
    ref = silu * up
    term = 1.1 * (term2[:, :n] * np.abs(up) + term2[:, n:] * np.abs(silu))
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"rmsnorm_gemm_swiglu_q80 {m}x{k}x{n} {opts}")


@pytest.mark.parametrize("m,k,n", [(40, 4096, 1024), (300, 2048, 384), (128, 14336, 512)])
def test_half_dequant_bit_exact_q80(m, k, n):
    """The half-precision signed-byte dequant (f16.q80_half_dequant) forms the same f16 weights as the float one."""
    x, _, q, d, res = _data(m, k, n, 11 * m + k + n)

    def run(o):
        def fn(x_, q_, d_, r_):
            return lk.ops.to_cpu(F.gemm_add_q80_opt_f16_gpu(*(lk.ops.to_gpu(t) for t in (x_, q_, d_, r_))))
        return lk.compile(fn, input_types=_types(x, q, d, res), options=o)(x, q, d, res).numpy()
    for extra in ({}, {"f16.q8_big_min_rows": "2"}, {"f16.q8_tensor_max_rows": "4096"}):
        a = run({"f16.q80_half_dequant": "0", **extra})
        b = run({"f16.q80_half_dequant": "1", **extra})
        assert np.array_equal(a.view(np.uint16), b.view(np.uint16)), f"{extra}: {np.sum(a != b)} elements differ"


QWEN38_SPLIT = {"f16.q8_splitk": "768", "f16.q8_splitk_smax": "64", "f16.q8_splitk_small_n": "64"}


@pytest.mark.parametrize("extra", [{}, {"f16.q8_direct_max_rows": "256"}], ids=IDS)
def test_overlap_mixed_paths_q80(extra):
    """f16.q8_overlap: independent q8_0 GEMMs on every path in one graph (split-K with the shared partial buffer,
    direct tiles without a barrier, few rows, the dequantize + f16 GEMM scratch path, a dependent link) give the
    same bits as with a barrier before every GEMM (overlap off)."""
    r = np.random.default_rng(7)
    shapes = [(512, 1024), (512, 5120), (512, 96), (128, 1024), (512, 1024), (8, 1024), (300, 512), (512, 5120)]
    k = 1024
    xs = {m: (r.standard_normal((m, k)) * 2).astype(np.float16) for m in sorted({m for m, _ in shapes})}
    ws = []
    for _, n in shapes:
        ws.append(r.integers(-128, 128, size=(n, k), dtype=np.int16).astype(np.int8))
        ws.append((np.abs(r.standard_normal((n, k // 32))) * 0.02 / np.sqrt(k / 64) + 1e-4).astype(np.float16))
    ms = sorted(xs)
    args = [xs[m] for m in ms] + ws

    def fn(*a):
        g = {m: lk.ops.to_gpu(a[i]) for i, m in enumerate(ms)}
        w = [lk.ops.to_gpu(t) for t in a[len(ms):]]
        outs = []
        for j, (m, n) in enumerate(shapes):
            outs.append(F.gemm_q80_opt_f16_gpu(g[m], w[2 * j], w[2 * j + 1]))
        # a dependent link: the first output (512 x 1024 = 512 x K) feeds another GEMM
        outs.append(F.gemm_q80_opt_f16_gpu(outs[0], w[0], w[1]))
        return tuple(lk.ops.to_cpu(o) for o in outs)

    def run(o):
        return [t.numpy() for t in lk.compile(fn, input_types=_types(*args), options={**QWEN38_SPLIT, **extra, **o})(*args)]
    a = run({})
    b = run({"f16.q8_overlap": "1", "f16.q8_splitk_direct": "1024:512"})
    c = run({"f16.q8_overlap": "1", "f16.q8_splitk_direct": "1024:512", "f16.q8_splitk": "0"})
    ref_b = run({"f16.q8_splitk_direct": "1024:512"})
    for i, (u, v) in enumerate(zip(ref_b, b)):
        assert np.array_equal(u.view(np.uint16), v.view(np.uint16)), f"output {i} {shapes[i] if i < len(shapes) else 'dep'}"
    ref_c = run({"f16.q8_splitk_direct": "1024:512", "f16.q8_splitk": "0"})
    for i, (u, v) in enumerate(zip(ref_c, c)):
        assert np.array_equal(u.view(np.uint16), v.view(np.uint16)), f"no-split output {i}"
    assert len(a) == len(b)  # split vs no split: each path's bound is test_gemm_q80_nores's (VARIANTS)


@pytest.mark.parametrize("dev", ["cpu", "gpu"])
@pytest.mark.parametrize("n,k,tr", [(8, 32, False), (100, 3072, False), (300, 4096, True), (5, 64, True)])
def test_dequant_q80(dev, n, k, tr):
    _, _, q, d, _ = _data(1, k, n, n + k)
    q[0, :32] = np.arange(-128, 128, 8)  # the extremes
    want = _w(q, d, f16w=True).astype(np.float16)
    want = want.T if tr else want
    if dev == "cpu":
        got = lk.compile(lambda q_, d_: C.dequant_q80(q_, d_, transpose=tr), input_types=_types(q, d))(q, d).numpy()
    else:
        got = lk.compile(lambda q_, d_: lk.ops.to_cpu(F.dequant_q80_f16_gpu(lk.ops.to_gpu(q_), lk.ops.to_gpu(d_),
                                                                            transpose=tr)),
                         input_types=_types(q, d))(q, d).numpy()
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))


@pytest.mark.parametrize("t,v,d", [(1, 1000, 64), (5, 3000, 3072), (3, 128256, 4096)])
def test_embedding_q80(t, v, d):
    _, _, q, sc, _ = _data(1, d, v, t + v + d)
    ids = np.random.default_rng(t).integers(0, v, size=t).astype(np.int64)
    ids[0] = v - 1

    def fn(i_, q_, s_):
        return lk.ops.to_cpu(F.embedding_q80_opt_f16_gpu(*(lk.ops.to_gpu(a) for a in (i_, q_, s_))))
    got = lk.compile(fn, input_types=_types(ids, q, sc))(ids, q, sc).numpy()
    want = _w(q[ids], sc[ids], f16w=True).astype(np.float16)
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))


def _cert_run(x, q, sc):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from models.llama3.model import cert_tables_q8
    codes, cs, norms = cert_tables_q8(q, sc, None)

    def fn(x_, q_, s_, c_, cs_, n_):
        g = [lk.ops.to_gpu(t) for t in (x_, q_, s_, c_, cs_, n_)]
        tok = F.lm_head_argmax_cert_q80_opt_f16_gpu(*g)
        dense = F.lm_head_last_q80_opt_f16_gpu(*g[:3])
        return lk.ops.to_cpu(tok), lk.ops.to_cpu(dense)
    ins = (x, q, sc, codes, cs, norms)
    tok, dense = lk.compile(fn, input_types=_types(*ins))(*ins)
    return int(tok.numpy()[0]), dense.numpy()[0]


@pytest.mark.parametrize("t,v,d", [(1, 4099, 1024), (2, 128256, 3072)])
def test_lm_head_last_q80(t, v, d):
    x, _, q, sc, _ = _data(t, d, v, 2 * t + v + d)
    _, dense = _cert_run(x, q, sc)
    ref, term = _ref(x[-1:], q, sc)
    _check(dense[None].astype(np.float64), ref, 2.0 ** -23 * np.abs(ref) + SUB + term, f"lm_head_last_q80 {t}x{d}x{v}")


@pytest.mark.parametrize("t,v,d,case", [(1, 4099, 1024, "random"), (3, 20000, 2048, "random"), (1, 1000, 512, "dup"),
                                        (1, 3000, 256, "flat"), (2, 128256, 3072, "random")])
def test_lm_head_argmax_cert_q80(t, v, d, case):
    """The certified Q8_0 head = the dense Q8_0 head + argmax (ties -> the smallest row), incl. exact duplicates of
    the best row and a near-flat head (the fallback)."""
    x, _, q, sc, _ = _data(t, d, v, t + v + d)
    if case == "dup":
        _, dn = _cert_run(x, q, sc)
        best = int(np.argmax(dn))
        for r in (best + 7, best + 13):
            q[r % v], sc[r % v] = q[best], sc[best]
    if case == "flat":
        q[:] = q[0]
        sc[:] = sc[0]
    tok, dense = _cert_run(x, q, sc)
    assert tok == int(np.argmax(dense)), f"{case}: cert {tok} vs dense argmax {int(np.argmax(dense))}"
