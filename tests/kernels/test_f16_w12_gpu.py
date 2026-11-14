"""12-bit weights (w12; docs/kernels/gemm.md "12-bit weights"): lokinfer.w12_pack is lossless (bit-exact round trip,
including subnormals whose low mantissa bits need the correction list) and refuses what 12 bits can't hold; the
gemm_add / rmsnorm_gemm[_swiglu] w12 ops match float64 with the one-rounding GEMM bound (test_f16_nk_gpu.py) for
M = 1 (the 12-bit GEMV + corrections), M > 1 (the steel GEMM unpacking 12-bit tiles, 32x32 and 64x64 tiles, edge
tiles in M and N), for every GEMV shape."""
import numpy as np
import pytest

import lokinfer as lk
from lokinfer.ops import f16_gpu as F
from test_f16_nk_gpu import SUB, U, _check, _gemm_ref, _types


def _bf16_like(shape, seed, scale=1.0, subnormals=0.01):
    """f16 weights the way a bf16 checkpoint converts: low 3 mantissa bits zero, except some subnormals (which keep
    all 10 bits, as the bf16 -> f16 conversion fills them)."""
    r = np.random.default_rng(seed)
    w = (r.standard_normal(shape) * scale).astype(np.float16)
    u = w.view(np.uint16) & np.uint16(0xFFF8)
    sub = r.random(shape) < subnormals
    u[sub] = (r.integers(1, 1024, size=int(sub.sum())) | (r.integers(0, 2, size=int(sub.sum())) << 15)).astype(np.uint16)
    return u.view(np.float16)


def test_pack_roundtrip_and_refusals():
    w = _bf16_like((64, 96), 1, scale=0.05, subnormals=0.05)
    p = lk.w12_pack(w)
    assert p["exceptions"] > 0
    assert np.array_equal(lk.w12_unpack(p, 96).view(np.uint16), w.view(np.uint16))
    clean = (w.view(np.uint16) & np.uint16(0xFFF8)).view(np.float16)
    pc = lk.w12_pack(clean)
    assert pc["exceptions"] == 0 and len(pc["cols"]) == 1 and pc["rowptr"][-1] == 0
    assert np.array_equal(lk.w12_unpack(pc, 96).view(np.uint16), clean.view(np.uint16))
    big = clean.copy()
    big[3, 5] = np.float16(2.5)
    with pytest.raises(lk.w12.W12Error, match=">= 2"):
        lk.w12_pack(big)
    with pytest.raises(lk.w12.W12Error, match="K % 32"):
        lk.w12_pack(clean[:, :40])


def _planes(w):
    p = lk.w12_pack(w)
    return [p[k] for k in ("hi", "lo", "rowptr", "cols", "delta")]


SHAPES = [(1, 2048, 4096), (1, 2048, 2048), (1, 6144, 2048), (1, 64, 96), (1, 32, 7), (3, 64, 50), (44, 2048, 4096),
          (150, 2048, 2048), (1100, 256, 1030), (37, 96, 33), (1, 1536, 100), (1, 544, 40)]  # M > 1: the 12-bit steel GEMM (32x32 / 64x64 tiles)
SWIGLU = [(1, 2048, 6144), (1, 1536, 24), (1, 64, 48), (44, 2048, 640), (1100, 256, 520), (5, 32, 9)]
VARIANTS = [{}, {"f16.gemv_nk": "8x2"}, {"f16.gemv_nk": "4x4"}, {"f16.rms_gemv_fused": "1"},
            {"f16.rms_gemv_fused": "1", "f16.gemv_nk_rms": "4x2"}, {"f16.w12_path": "unpack"},
            {"f16.w12_path": "rows<=64:direct; *:unpack"},
            {"f16.w12_path": "direct", "f16.w12_corr_after": "1"}, {"f16.w12_path": "direct", "f16.w12_bk": "64"},
            {"f16.w12_path": "direct", "f16.w12_corr_after": "1", "f16.w12_bk": "64", "f16.w12_big_min_rows": "1"},
            {"f16.w12_path": "direct", "f16.w12_corr_after": "1", "f16.w12_tile_small": "64x32"},
            {"f16.w12_path": "direct", "f16.w12_tile_small": "64x32", "f16.w12_bk": "64"},
            {"f16.w12_path": "unpack", "f16.steel_splitk": "256"}, {"f16.w12_path": "unpack", "f16.steel_splitk": "4096"},
            {"f16.w12_path": "unpack", "f16.mm_nt": "llama"},
            {"f16.w12_path": "direct", "f16.w12_corr_after": "1", "f16.w12_bk": "64", "f16.swiglu_split": "split"},
            {"f16.w12_path": "unpack", "f16.swiglu_split": "split"}]


@pytest.fixture(autouse=True)
def _variants_mac_only(request, device_name):
    opts = request.node.callspec.params.get("opts") if hasattr(request.node, "callspec") else None
    if opts and device_name != "mac":
        pytest.skip("kernel variants are forced in-process on the Mac")


@pytest.mark.parametrize("opts", VARIANTS, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default")
@pytest.mark.parametrize("m,k,n", SHAPES)
def test_gemm_add_w12(m, k, n, opts):
    r = np.random.default_rng(m + k + n)
    x = (r.standard_normal((m, k)) * 3).astype(np.float16)
    w = _bf16_like((n, k), m + 2 * k + n, scale=1 / np.sqrt(k), subnormals=0.002)
    res = r.standard_normal((m, n)).astype(np.float16)
    planes = _planes(w)

    def fn(x_, hi, lo, rp, cs, d, r_):
        a = [lk.ops.to_gpu(t) for t in (x_, hi, lo, rp, cs, d, r_)]
        return lk.ops.to_cpu(F.gemm_add_w12_opt_f16_gpu(*a))
    args = [x, *planes, res]
    types = [lk.TensorType(lk.dtypes.from_numpy_dtype(a.dtype), list(a.shape)) for a in args]
    got = lk.compile(fn, input_types=types, options=opts)(*args).numpy()
    ref, term = _gemm_ref(x, w)
    ref = ref + res.astype(np.float64)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"gemm_add_w12 {m}x{k}x{n} {opts}")


def _rms_w12(swiglu, x, g, w, opts):
    op = F.rmsnorm_gemm_swiglu_w12_opt_f16_gpu if swiglu else F.rmsnorm_gemm_w12_opt_f16_gpu
    planes = _planes(w)

    def fn(x_, g_, hi, lo, rp, cs, d):
        a = [lk.ops.to_gpu(t) for t in (x_, g_, hi, lo, rp, cs, d)]
        return lk.ops.to_cpu(op(*a, 1e-6)), lk.ops.to_cpu(F.rmsnorm_f16_gpu(a[0], a[1], 1e-6))
    args = [x, g, *planes]
    types = [lk.TensorType(lk.dtypes.from_numpy_dtype(a.dtype), list(a.shape)) for a in args]
    y, h = lk.compile(fn, input_types=types, options=opts)(*args)
    return y.numpy(), h.numpy()


@pytest.mark.parametrize("opts", VARIANTS, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default")
@pytest.mark.parametrize("m,k,n", SHAPES)
def test_rmsnorm_gemm_w12(m, k, n, opts):
    r = np.random.default_rng(7 * m + k + n)
    x = (r.standard_normal((m, k)) * 3).astype(np.float16)
    g = (1 + 0.3 * r.standard_normal(k)).astype(np.float16)
    w = _bf16_like((n, k), m + 5 * k + n, scale=1 / np.sqrt(k), subnormals=0.002)
    got, h = _rms_w12(False, x, g, w, opts)
    ref, term = _gemm_ref(h, w)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term + _fused_term(opts, m, h, w),
           f"rmsnorm_gemm_w12 {m}x{k}x{n} {opts}")


def _fused_term(opts, m, h, w):
    """The fused-rms GEMV (f16.rms_gemv_fused = 1, M = 1) never rounds the normalized activation to f16: vs a reference
    built on the rounded h it may differ by h's two roundings (x * r, then * g): 2^-10 |h| . |w| per output."""
    if opts.get("f16.rms_gemv_fused") != "1" or m != 1:
        return 0.0
    return 2.0 ** -10 * (np.abs(h.astype(np.float64)) @ np.abs(w.astype(np.float64)).T)


@pytest.mark.parametrize("opts", VARIANTS, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default")
@pytest.mark.parametrize("m,k,n", SWIGLU)
def test_rmsnorm_gemm_swiglu_w12(m, k, n, opts):
    r = np.random.default_rng(11 * m + k + n)
    x = (r.standard_normal((m, k)) * 3).astype(np.float16)
    g = (1 + 0.3 * r.standard_normal(k)).astype(np.float16)
    w = _bf16_like((2 * n, k), m + 13 * k + n, scale=1 / np.sqrt(k), subnormals=0.002)
    got, h = _rms_w12(True, x, g, w, opts)
    ref2, term2 = _gemm_ref(h, w)
    term2 = term2 + _fused_term(opts, m, h, w)
    gt, ut, eg, eu = ref2[:, :n], ref2[:, n:], term2[:, :n], term2[:, n:]
    silu = gt / (1 + np.exp(-gt))
    ref = silu * ut
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + 1.1 * np.abs(ut) * eg + np.abs(silu) * eu + 1e-30,
           f"rmsnorm_gemm_swiglu_w12 {m}x{k}x{n} {opts}")


@pytest.mark.parametrize("opts", [{}, {"f16.lm_head_w12": "4x2"}, {"f16.lm_head_w12": "8x2"}, {"f16.lm_head_w12": "4x4"}],
                         ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default")
@pytest.mark.parametrize("t,d,v", [(1, 2048, 1000), (3, 64, 37), (5, 96, 1031)])
def test_lm_head_last_w12(t, d, v, opts):
    """The tied LM head on w12 planes: x[T-1] @ table^T in f32 (no output rounding: only the f32 dot's error)."""
    r = np.random.default_rng(t + d + v)
    x = (r.standard_normal((t, d)) * 3).astype(np.float16)
    w = _bf16_like((v, d), t + 2 * d + v, scale=1 / np.sqrt(d), subnormals=0.002)

    def fn(x_, hi, lo, rp, cs, dl):
        a = [lk.ops.to_gpu(q) for q in (x_, hi, lo, rp, cs, dl)]
        return lk.ops.to_cpu(F.lm_head_last_w12_opt_f16_gpu(*a))
    args = [x, *_planes(w)]
    types = [lk.TensorType(lk.dtypes.from_numpy_dtype(a.dtype), list(a.shape)) for a in args]
    got = lk.compile(fn, input_types=types, options=opts)(*args).numpy()
    assert got.dtype == np.float32 and got.shape == (1, v)
    ref, term = _gemm_ref(x[-1:], w)
    _check(got, ref, term + 1e-6, f"lm_head_last_w12 {t}x{d}x{v} {opts}")


@pytest.mark.parametrize("t,d,v", [(1, 2048, 300), (7, 64, 50), (20, 96, 1031)])
def test_embedding_w12(t, d, v):
    """Embedding gather on w12 planes: bit-exact rows (corrections included); out-of-range ids are an error."""
    r = np.random.default_rng(t + d + v)
    w = _bf16_like((v, d), 3 * t + d + v, scale=0.05, subnormals=0.02)
    ids = r.integers(0, v, size=t).astype(np.int64)
    ids[0] = v - 1

    def fn(i_, hi, lo, rp, cs, dl):
        a = [i_] + [lk.ops.to_gpu(q) for q in (hi, lo, rp, cs, dl)]
        return lk.ops.to_cpu(F.embedding_w12_opt_f16_gpu(*a))
    args = [ids, *_planes(w)]
    types = [lk.TensorType(lk.dtypes.from_numpy_dtype(a.dtype), list(a.shape)) for a in args]
    m = lk.compile(fn, input_types=types)
    got = m(*args).numpy()
    assert np.array_equal(got.view(np.uint16), w[ids].view(np.uint16))
    bad = ids.copy()
    bad[-1] = v
    with pytest.raises(RuntimeError, match="out of range"):
        m(bad, *args[1:])


@pytest.mark.parametrize("swiglu", [False, True])
@pytest.mark.parametrize("m", [150, 401, 517])
def test_w12_tensor_shared_tile(m, swiglu, device_name):
    """The shared-B-tile 12-bit tensor-op GEMM (f16.w12_tensor_shared, Apple10+: the iPhone) above 112 rows, vs float64
    with the one-rounding GEMM bound."""
    if device_name != "iphone":
        pytest.skip("Apple10+ kernel (the _nax layout): the iPhone")
    k, n = 2048, 512
    r = np.random.default_rng(m + int(swiglu))
    x = (r.standard_normal((m, k)) * 3).astype(np.float16)
    w = _bf16_like(((2 if swiglu else 1) * n, k), m + 7, scale=1 / np.sqrt(k), subnormals=0.002)
    planes = _planes(w)
    opts = {"f16.w12_tensor_shared": "1"}
    if swiglu:
        g = np.ones(k, np.float16)
        y, h = _rms_w12(True, x, g, w, opts)
        ref2, term2 = _gemm_ref(h, w)
        gt, ut, eg, eu = ref2[:, :n], ref2[:, n:], term2[:, :n], term2[:, n:]
        silu = gt / (1 + np.exp(-gt))
        _check(y, silu * ut, U * (1 + 2.0 ** -10) * np.abs(silu * ut) + SUB + 1.1 * np.abs(ut) * eg + np.abs(silu) * eu
               + 1e-30, f"swiglu w12 shared {m}")
    else:
        res = r.standard_normal((m, n)).astype(np.float16)

        def fn(x_, hi, lo, rp, cs, d, r_):
            a = [lk.ops.to_gpu(t) for t in (x_, hi, lo, rp, cs, d, r_)]
            return lk.ops.to_cpu(F.gemm_add_w12_opt_f16_gpu(*a))
        args = [x, *planes, res]
        types = [lk.TensorType(lk.dtypes.from_numpy_dtype(a.dtype), list(a.shape)) for a in args]
        got = lk.compile(fn, input_types=types, options=opts)(*args).numpy()
        ref, term = _gemm_ref(x, w)
        ref = ref + res.astype(np.float64)
        _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"gemm_add w12 shared {m}")


SS_VARIANTS = [{"f16.rms_ss": "1"}, {}, {"f16.rms_ss": "2"}, {"f16.rms_ss": "2", "f16.gemv_nk": "16x4"},
               {"f16.rms_ss": "1", "f16.gemv_nk": "8x2"}, {"f16.rms_ss": "1", "f16.gemv_nk": "16x4"},
               {"f16.rms_ss": "1", "f16.gemv_w12_rmsop": "8x2"}]


@pytest.mark.parametrize("opts", SS_VARIANTS, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default")
@pytest.mark.parametrize("swiglu", [False, True])
@pytest.mark.parametrize("m,k,d,n", [(1, 2048, 2048, 4096), (1, 6144, 2048, 3072), (1, 96, 64, 40), (1, 64, 224, 24),
                                     (5, 96, 64, 40)])
def test_rms_sum_of_squares_chain(m, k, d, n, swiglu, opts):
    """gemm_add_w12_ss -> rmsnorm_gemm[_swiglu]_w12_ss (the decode rmsnorm without its own dispatch, I3.7): the
    producer's y is bit-identical to gemm_add_w12, ss[0] is the sum of its f16 squares, and the consumer matches
    float64 on the f16-rounded rmsnorm of y within the fused term (it never rounds the normalized activation). Three
    calls per model: the producer's last-arrival counter must reset every call."""
    r = np.random.default_rng(m + k + d + n + swiglu)
    x = (r.standard_normal((m, k)) * 3).astype(np.float16)
    res = r.standard_normal((m, d)).astype(np.float16)
    wo = _bf16_like((d, k), k + d, scale=1 / np.sqrt(k), subnormals=0.002)
    g = (1 + 0.3 * r.standard_normal(d)).astype(np.float16)
    w2 = _bf16_like(((2 * n) if swiglu else n, d), d + n, scale=1 / np.sqrt(d), subnormals=0.002)
    cons = F.rmsnorm_gemm_swiglu_w12_ss_opt_f16_gpu if swiglu else F.rmsnorm_gemm_w12_ss_opt_f16_gpu
    plain = F.rmsnorm_gemm_swiglu_w12_opt_f16_gpu if swiglu else F.rmsnorm_gemm_w12_opt_f16_gpu

    def fn(x_, r_, g_, *pl):
        a = [lk.ops.to_gpu(t) for t in (x_, r_, g_, *pl)]
        po, p2 = a[3:8], a[8:13]
        y, ss = F.gemm_add_w12_ss_opt_f16_gpu(a[0], *po, a[1])
        z = cons(y, ss, a[2], *p2, 1e-6)
        y0 = F.gemm_add_w12_opt_f16_gpu(a[0], *po, a[1])
        z0 = plain(y0, a[2], *p2, 1e-6)
        h = F.rmsnorm_f16_gpu(y0, a[2], 1e-6)
        return tuple(lk.ops.to_cpu(t) for t in (y, ss, z, y0, z0, h))
    args = [x, res, g, *_planes(wo), *_planes(w2)]
    types = [lk.TensorType(lk.dtypes.from_numpy_dtype(a.dtype), list(a.shape)) for a in args]
    model = lk.compile(fn, input_types=types, options=opts)
    first = None
    for call in range(3):
        y, ss, z, y0, z0, h = [t.numpy() for t in model(*args)]
        assert np.array_equal(y.view(np.uint16), y0.view(np.uint16)), "producer output differs from gemm_add_w12"
        if m == 1 and opts.get("f16.rms_ss", "0") == "1":  # mode 2 leaves partials only
            want = float(np.sum(y.astype(np.float64) ** 2))
            assert abs(float(ss[0]) - want) <= 1e-5 * want + 1e-6, (float(ss[0]), want)
        if swiglu:
            hg = h.astype(np.float64) @ w2.astype(np.float64).T
            gt, up = hg[:, :n], hg[:, n:]
            ref = gt / (1 + np.exp(-gt)) * up
            # silu * up of two dot products: each carries the fused term; bound it through |up| and |silu(g)| <= |g|
            ft = 2.0 ** -10 * (np.abs(h.astype(np.float64)) @ np.abs(w2.astype(np.float64)).T)
            tol = 2.0 ** -9 * np.abs(ref) + SUB + 4 * (ft[:, :n] * np.abs(up) + np.abs(gt) * ft[:, n:] + ft[:, :n] * ft[:, n:])
            if m != 1 or opts.get("f16.rms_ss", "0") == "0":
                assert np.array_equal(z.view(np.uint16), z0.view(np.uint16))
            else:
                _check(z, ref, tol, f"rmsss swiglu {m}x{k}x{d}x{n} {opts}")
        else:
            ref, term = _gemm_ref(h, w2)
            if m != 1 or opts.get("f16.rms_ss", "0") == "0":
                assert np.array_equal(z.view(np.uint16), z0.view(np.uint16))
            else:
                _check(z, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term +
                       2.0 ** -10 * (np.abs(h.astype(np.float64)) @ np.abs(w2.astype(np.float64)).T),
                       f"rmsss {m}x{k}x{d}x{n} {opts}")
        if first is None:
            first = (y.copy(), ss[:1].copy(), z.copy())
        else:  # deterministic across calls (fixed-order reduction)
            assert np.array_equal(first[2].view(np.uint16), z.view(np.uint16))
            if m == 1 and opts.get("f16.rms_ss", "0") == "1":  # else ss[0] is not written
                assert first[1][0] == ss[0]
