"""Q4_K / Q6_K weight GPU ops (llama.cpp K-quants on lokinfer's planar repack; the GGUF Q4_K_M port,
docs/impl-notes/llama3-gguf-port-plan.md "Q4_K_M (F)"): gemm_add / rmsnorm_gemm[_swiglu] / embedding / lm_head_last /
dequant for fmt "q4k" (w = (q, meta)) and "q6k" (w = (q, h, meta)) vs float64 on the exact weights.

Data: random raw GGUF blocks (positive f16 d / dmin incl. subnormals, random 6-bit scales / mins, random int8 Q6_K
scales, random quants) through models/llama3/gguf.py planar_q4_k / planar_q6_k; the reference is gguf.dequant of the
raw rows (= llama.cpp's CPU dequant). M = 1 never rounds the weight (float s * sum(x q) - o * sum(x) per sub-block);
M > 1 computes x @ f16(w)^T with w rounded once from its exact value."""
import sys
from pathlib import Path

import numpy as np
import pytest

import lokinfer as lk
from lokinfer.ops import f16_gpu as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.llama3 import gguf  # noqa: E402

U = 2.0 ** -11
SUB = 2.0 ** -25
SHAPES = [(1, 4096, 1024), (1, 5120, 333), (1, 6144, 136), (1, 3072, 3072), (1, 14336, 512), (1, 256, 8), (2, 4096, 512), (5, 3072, 1024),
          (16, 1024, 640), (40, 4096, 256), (128, 3072, 384),
          (4, 4096, 4096)]  # few-row NSG 16 x NT 4: the register-limited thread cap (q6k fr 4x1 hd: 448 threads)
SWIGLU = [(1, 4096, 1024), (1, 5120, 40), (1, 6144, 24), (1, 256, 24), (9, 1024, 512), (100, 2048, 256)]
FMTS = ["q4k", "q6k", "q5k"]
FMTS_HEAD = ["q4k", "q6k", "q6h"]  # q6h: the certified Q6_K head layout (embedding / head / dequant only); q5k has no head ops


def _raw(fmt, n, k, r):
    nb = k // 256
    if fmt in ("q4k", "q5k"):
        b = r.integers(0, 256, size=(n, nb, 144 if fmt == "q4k" else 176), dtype=np.uint8)
        d = (np.abs(r.standard_normal((n, nb))) * 4e-4 + 1e-6).astype(np.float16)  # often f16-subnormal, like the files
        dm = (np.abs(r.standard_normal((n, nb))) * 3e-3 + 1e-6).astype(np.float16)
        b[:, :, 0:2] = d.reshape(n, nb, 1).view(np.uint8)
        b[:, :, 2:4] = dm.reshape(n, nb, 1).view(np.uint8)
    else:
        b = r.integers(0, 256, size=(n, nb, 210), dtype=np.uint8)
        d = (r.standard_normal((n, nb)) * 3e-5).astype(np.float16)
        b[:, :, 208:210] = d.reshape(n, nb, 1).view(np.uint8)
    return b.reshape(n, -1)


def _w(fmt, n, k, seed):
    r = np.random.default_rng(seed)
    raw = _raw(fmt, n, k, r)
    t = {"q4k": "Q4_K", "q5k": "Q5_K"}.get(fmt, "Q6_K")
    planes = {"q4k": gguf.planar_q4_k, "q5k": gguf.planar_q5_k, "q6h": gguf.planar_q6h}.get(fmt, gguf.planar_q6_k)(raw)
    w = gguf.dequant(t, raw)
    if fmt != "q5k":
        assert np.array_equal(gguf.dequant_planar("Q6H" if fmt == "q6h" else t, *planes), w)
    return planes, w, raw


def _x(m, k, seed):
    return (np.random.default_rng(seed).standard_normal((m, k)) * 2).astype(np.float16)


def _types(*a):
    return [lk.TensorType({np.uint8: lk.u8, np.float16: lk.f16, np.int64: lk.i64, np.float32: lk.f32}[t.dtype.type], list(t.shape))
            for t in a]


def _ref(x, w, terms):
    """(reference, error term): M = 1 exact weights + the per-sub-block float term; M > 1 the f16-rounded weights."""
    m, k = x.shape
    x64 = x.astype(np.float64)
    wr = w if m == 1 else w.astype(np.float16).astype(np.float64)
    ref = x64 @ wr.T
    term = 2.0 ** -22 * np.sqrt(k) * np.sqrt((x64 ** 2) @ (wr ** 2).T)
    if m == 1:
        term = term + 2.0 ** -21 * (np.abs(x64) @ terms.T)
    return ref, term


def _check(got, ref, tol, what):
    err = np.abs(got.astype(np.float64) - ref)
    bad = err > tol
    assert not bad.any(), f"{what}: {bad.sum()} out of bound, worst err/tol {np.max(err / tol):.3g}"


def _mag(fmt, raw):
    """|s q| + |o| per weight (the M = 1 float term's magnitudes)."""
    if fmt in ("q4k", "q5k"):
        q, d, dm, sc, mn = (gguf.q4_k_parts if fmt == "q4k" else gguf.q5_k_parts)(raw)
        n, k = q.shape
        s = np.repeat(np.repeat(d.astype(np.float64), 8, 1) * sc, 32, 1)
        o = np.repeat(np.repeat(dm.astype(np.float64), 8, 1) * mn, 32, 1)
        return np.abs(s * q) + o
    q, sc, d = gguf.q6_k_parts(raw)
    s = np.repeat(np.repeat(d.astype(np.float64), 16, 1) * sc, 16, 1)
    return np.abs(s) * (np.abs(q.astype(np.float64)) + 32)


PATHS = [{}, {"f16.qk_fr_sn": "0"}, {"f16.q8_few_max_rows": "0"}, {"f16.q8_few_max_rows": "0", "f16.q8_direct_max_rows": "1"},
         {"f16.q8_big_min_rows": "2"}, {"f16.q8_tile_big": "128x64", "f16.q8_big_min_rows": "2"},
         {"f16.q8_tile_small": "64x32"}, {"f16.q8_tile_small": "64x32@512"}, {"f16.q8_splitk": "512"}, {"f16.q8_splitk": "4096", "f16.q8_splitk_smax": "64", "f16.q8_splitk_small_n": "64"}, {"f16.q8_swiglu_split": "0"},
         # Apple10+ tensor-op loaders (pytest --device=iphone)
         {"f16.q8_tensor_max_rows": "4096"}, {"f16.q8_tensor_max_rows": "4096", "f16.qk_tensor_tile": "64x64"},
         {"f16.q8_tensor_max_rows": "4096", "f16.qk_swiglu_gu": "4096"}, {"f16.qk_tensor_small_rows": "16"}]
# the steel loader's subnormal decode (f16.qk_steel_sn) on every direct tile
SN_PATHS = [{"f16.qk_steel_sn": "1"}, {"f16.qk_steel_sn": "1", "f16.q8_big_min_rows": "2"},
            {"f16.qk_steel_sn": "1", "f16.q8_tile_big": "128x64", "f16.q8_big_min_rows": "2"},
            {"f16.qk_steel_sn": "1", "f16.q8_tile_big": "128x32", "f16.q8_big_min_rows": "2"},
            {"f16.qk_steel_sn": "1", "f16.q8_tile_small": "64x32"},
            {"f16.qk_steel_sn": "1", "f16.q8_few_max_rows": "0", "f16.q8_swiglu_split": "0"},
            {"f16.qk_steel_sn": "0"}, {"f16.qk_big2_min_rows": "2", "f16.q8_big_min_rows": "2"},
            {"f16.qk_big2_min_rows": "2", "f16.q8_big_min_rows": "2", "f16.qk_steel_sn": "0"}, {"f16.qk_fr_nt2": "1"},
            {"f16.qk_steel_sn": "0", "f16.q8_splitk": "512"}]  # split-K: _hd (PATHS) and plain loaders
PATHS += SN_PATHS
IDS = lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default"  # noqa: E731


@pytest.mark.parametrize("opts", PATHS, ids=IDS)
@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("m,k,n", SHAPES)
def test_gemm_add_qk(fmt, m, k, n, opts):
    if m == 1 and opts:
        pytest.skip("M = 1: the GEMV only")
    planes, w, raw = _w(fmt, n, k, m + k + n)
    x = _x(m, k, m * k)
    res = np.random.default_rng(n).standard_normal((m, n)).astype(np.float16)

    def fn(x_, *a):
        g = [lk.ops.to_gpu(t) for t in (x_, *a)]
        return lk.ops.to_cpu(F.gemm_add_qk_opt_f16_gpu(fmt, g[0], g[1:-1], g[-1]))
    ins = (x, *planes, res)
    got = lk.compile(fn, input_types=_types(*ins), options=opts)(*ins).numpy()
    ref, term = _ref(x, w, _mag(fmt, raw))
    ref = ref + res.astype(np.float64)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"gemm_add_{fmt} {m}x{k}x{n}")


@pytest.mark.parametrize("opts", PATHS[:8] + SN_PATHS, ids=IDS)
@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("m,k,n", [(1, 4096, 1024), (1, 256, 8), (5, 3072, 1024), (40, 4096, 256), (128, 3072, 384)])
def test_gemm_qk_nores(fmt, m, k, n, opts):
    """gemm_{fmt}_opt: x @ w^T with no residual (the Qwen3.8 projections)."""
    if m == 1 and opts:
        pytest.skip("M = 1: the GEMV only")
    planes, w, raw = _w(fmt, n, k, 3 * m + k + n)
    x = _x(m, k, 5 * m * k)

    def fn(x_, *a):
        g = [lk.ops.to_gpu(t) for t in (x_, *a)]
        wq = (g[1], g[2]) if fmt == "q4k" else tuple(g[1:])
        return lk.ops.to_cpu(F.gemm_qk_opt_f16_gpu(fmt, g[0], wq))
    ins = (x, *planes)
    got = lk.compile(fn, input_types=_types(*ins), options=opts)(*ins).numpy()
    ref, term = _ref(x, w, _mag(fmt, raw))
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"gemm_{fmt} {m}x{k}x{n}")


Q5K_GEMVS = ["4x4", "4x4s", "4x2s", "8x1s", "2x4s", "8x2s", "4x1s"]  # also run for q6k


@pytest.mark.parametrize("fmt", ["q4k", "q5k", "q6k"])
@pytest.mark.parametrize("v", Q5K_GEMVS)
@pytest.mark.parametrize("k,n", [(4096, 1024), (256, 8), (17408, 64), (5120, 333)])
@pytest.mark.parametrize("op", ["gemm", "gemm_add", "swiglu"])
def test_gemv_qk_variants(op, k, n, v, fmt):
    """f16.q5k_gemv / f16.q6k_gemv variants at M = 1 (s = the subnormal decode), all three GEMV ops."""
    rows = 2 * n if op == "swiglu" else n
    planes, w, raw = _w(fmt, rows, k, 11 * k + n)
    x = _x(1, k, 7 * k + n)
    res = np.random.default_rng(k).standard_normal((1, n)).astype(np.float16)
    g = (1 + 0.3 * np.random.default_rng(n).standard_normal(k)).astype(np.float16)

    def fn(x_, g_, r_, *a):
        xs, ws = lk.ops.to_gpu(x_), tuple(lk.ops.to_gpu(t) for t in a)
        if op == "gemm":
            return lk.ops.to_cpu(F.gemm_qk_opt_f16_gpu(fmt, xs, ws)), lk.ops.to_cpu(xs)
        if op == "gemm_add":
            return lk.ops.to_cpu(F.gemm_add_qk_opt_f16_gpu(fmt, xs, ws, lk.ops.to_gpu(r_))), lk.ops.to_cpu(xs)
        gs = lk.ops.to_gpu(g_)
        return (lk.ops.to_cpu(F.rmsnorm_gemm_swiglu_qk_opt_f16_gpu(fmt, xs, gs, ws, 1e-5)),
                lk.ops.to_cpu(F.rmsnorm_f16_gpu(xs, gs, 1e-5)))
    ins = (x, g, res, *planes)
    got, h = lk.compile(fn, input_types=_types(*ins), options={f"f16.{fmt}_gemv": v})(*ins)
    got, h = got.numpy(), h.numpy()
    ref2, term2 = _ref(h, w, _mag(fmt, raw))
    if op == "swiglu":
        gt, up = ref2[:, :n], ref2[:, n:]
        silu = gt / (1 + np.exp(-gt))
        ref, term = silu * up, 1.1 * (term2[:, :n] * np.abs(up) + term2[:, n:] * np.abs(silu))
    else:
        ref, term = ref2 + (res.astype(np.float64) if op == "gemm_add" else 0), term2
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"{op} {fmt} gemv {v} {k}x{n}")


def _exact_h(x, g, eps=1e-5):
    xd = x.astype(np.float64)
    return xd / np.sqrt((xd * xd).mean(-1, keepdims=True) + eps) * g.astype(np.float64)


@pytest.mark.parametrize("opts", PATHS, ids=IDS)
@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("m,k,n", SWIGLU)
def test_rmsnorm_gemm_swiglu_qk(fmt, m, k, n, opts):
    if m == 1 and opts:
        pytest.skip("M = 1: the GEMV only")
    planes, w, raw = _w(fmt, 2 * n, k, 7 * m + k + n)
    x = _x(m, k, k + m)
    g = (1 + 0.3 * np.random.default_rng(m).standard_normal(k)).astype(np.float16)

    def fn(x_, g_, *a):
        xs, gs = lk.ops.to_gpu(x_), lk.ops.to_gpu(g_)
        y = F.rmsnorm_gemm_swiglu_qk_opt_f16_gpu(fmt, xs, gs, [lk.ops.to_gpu(t) for t in a], 1e-5)
        return lk.ops.to_cpu(y), lk.ops.to_cpu(F.rmsnorm_f16_gpu(xs, gs, 1e-5))
    ins = (x, g, *planes)
    got, h = lk.compile(fn, input_types=_types(*ins), options=opts)(*ins)
    ref2, term2 = _ref(h.numpy(), w, _mag(fmt, raw))
    gt, up = ref2[:, :n], ref2[:, n:]
    silu = gt / (1 + np.exp(-gt))
    ref = silu * up
    term = 1.1 * (term2[:, :n] * np.abs(up) + term2[:, n:] * np.abs(silu))
    _check(got.numpy(), ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"swiglu_{fmt} {m}x{k}x{n}")


@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("m,k,n", [(1, 3072, 1024), (5, 4096, 512), (40, 1024, 256)])
def test_rmsnorm_gemm_qk(fmt, m, k, n):
    planes, w, raw = _w(fmt, n, k, 5 * m + k + n)
    x = _x(m, k, 3 * k + m)
    g = (1 + 0.3 * np.random.default_rng(k).standard_normal(k)).astype(np.float16)

    def fn(x_, g_, *a):
        xs, gs = lk.ops.to_gpu(x_), lk.ops.to_gpu(g_)
        y = F.rmsnorm_gemm_qk_opt_f16_gpu(fmt, xs, gs, [lk.ops.to_gpu(t) for t in a], 1e-5)
        return lk.ops.to_cpu(y), lk.ops.to_cpu(F.rmsnorm_f16_gpu(xs, gs, 1e-5))
    ins = (x, g, *planes)
    got, h = lk.compile(fn, input_types=_types(*ins))(*ins)
    ref, term = _ref(h.numpy(), w, _mag(fmt, raw))
    _check(got.numpy(), ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"rmsnorm_gemm_{fmt} {m}x{k}x{n}")


@pytest.mark.parametrize("fmt", FMTS_HEAD)
@pytest.mark.parametrize("n,k,tr", [(8, 256, False), (100, 3072, False), (64, 4096, True)])
def test_dequant_qk(fmt, n, k, tr):
    planes, w, _ = _w(fmt, n, k, n + k)
    want = w.astype(np.float16)
    want = want.T if tr else want
    got = lk.compile(lambda *a: lk.ops.to_cpu(F.dequant_qk_f16_gpu(fmt, [lk.ops.to_gpu(t) for t in a], transpose=tr)),
                     input_types=_types(*planes))(*planes).numpy()
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))


@pytest.mark.parametrize("fmt", FMTS_HEAD)
@pytest.mark.parametrize("t,v,d", [(1, 1000, 256), (5, 3000, 3072)])
@pytest.mark.parametrize("ev", [None, "8"])  # f16.qk_emb_v (8: lk_q4k_embedding8, q4k only; others ignore it)
def test_embedding_qk(fmt, t, v, d, ev):
    planes, w, _ = _w(fmt, v, d, t + v + d)
    ids = np.random.default_rng(t).integers(0, v, size=t).astype(np.int64)
    ids[0] = v - 1
    ins = (ids, *planes)
    got = lk.compile(lambda i_, *a: lk.ops.to_cpu(F.embedding_qk_opt_f16_gpu(fmt, lk.ops.to_gpu(i_),
                                                                            [lk.ops.to_gpu(x) for x in a])),
                     input_types=_types(*ins), options={"f16.qk_emb_v": ev} if ev else None)(*ins).numpy()
    assert np.array_equal(got.view(np.uint16), w[ids].astype(np.float16).view(np.uint16))


@pytest.mark.parametrize("fmt", FMTS_HEAD)
@pytest.mark.parametrize("t,v,d", [(1, 4099, 1024), (2, 20000, 3072)])
@pytest.mark.parametrize("hv", ["", "4x4s", "8x2s"])  # f16.qk_head_gemv ("" = default; s = the subnormal decode)
def test_lm_head_last_qk(fmt, t, v, d, hv):
    if hv and fmt not in ("q4k", "q6k") or hv == "8x2s" and fmt != "q6k":
        pytest.skip("subnormal head GEMVs: q6k (4x4s, 8x2s, ...) and q4k 4x4s")
    planes, w, raw = _w(fmt, v, d, 2 * t + v + d)
    x = _x(t, d, v)
    ins = (x, *planes)
    got = lk.compile(lambda x_, *a: lk.ops.to_cpu(F.lm_head_last_qk_opt_f16_gpu(fmt, lk.ops.to_gpu(x_),
                                                                               [lk.ops.to_gpu(y) for y in a])),
                     input_types=_types(*ins), options={"f16.qk_head_gemv": hv} if hv else None)(*ins).numpy()
    ref, term = _ref(x[-1:], w, _mag(fmt, raw))
    _check(got.astype(np.float64), ref, 2.0 ** -23 * np.abs(ref) + SUB + term, f"lm_head_{fmt} {t}x{d}x{v}")


@pytest.mark.parametrize("t,n1,n2", [(1, 4096, 1024), (7, 3072, 2048), (2048, 64, 8), (72, 1024, 2048), (5, 12, 4), (3, 8, 6)])
def test_concat_cols(t, n1, n2):
    r = np.random.default_rng(t)
    a, b = (r.standard_normal((t, n)).astype(np.float16) for n in (n1, n2))
    got = lk.compile(lambda a_, b_: lk.ops.to_cpu(F.concat_cols_f16_gpu(lk.ops.to_gpu(a_), lk.ops.to_gpu(b_))),
                     input_types=_types(a, b))(a, b).numpy()
    assert np.array_equal(got, np.concatenate([a, b], 1))


@pytest.mark.parametrize("fmt", FMTS_HEAD)
@pytest.mark.parametrize("n,k,tr", [(8, 256, False), (100, 3072, True)])
def test_dequant_qk_cpu(fmt, n, k, tr):
    from lokinfer.ops import f16 as C
    planes, w, _ = _w(fmt, n, k, 3 * n + k)
    want = w.astype(np.float16)
    want = want.T if tr else want
    got = lk.compile(lambda *a: C.dequant_qk(fmt, list(a), transpose=tr), input_types=_types(*planes))(*planes).numpy()
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))


@pytest.mark.parametrize("opts", [{}, {"f16.qkv_rmsi": "4x2"}, {"f16.qkv_rmsi": "8x2"}], ids=IDS)
@pytest.mark.parametrize("fmt2", [None, "q4k", "q6k"])
@pytest.mark.parametrize("k,n1,n2", [(3072, 4096, 1024), (4096, 512, 256), (1024, 64, 8)])
def test_rmsnorm_gemv_qkv(fmt2, k, n1, n2, opts):
    """Decode qkv in one dispatch (lk_qkv_rmsi_gemv): rmsnorm folded, Q4_K rows then the second weight's rows."""
    p1, w1, r1 = _w("q4k", n1, k, 7 * k + n1)
    ins2, w, mag = (), w1, _mag("q4k", r1)
    if fmt2 is not None:
        p2, w2, r2 = _w(fmt2, n2, k, 11 * k + n2)
        ins2, w, mag = tuple(p2), np.concatenate([w1, w2]), np.concatenate([mag, _mag(fmt2, r2)])
    x = _x(1, k, 5 * k)
    g = (1 + 0.3 * np.random.default_rng(k + 1).standard_normal(k)).astype(np.float16)

    def fn(x_, g_, *a):
        w2_ = [lk.ops.to_gpu(t) for t in a[2:]] or None
        return lk.ops.to_cpu(F.rmsnorm_gemv_qkv_qk_opt_f16_gpu(lk.ops.to_gpu(x_), lk.ops.to_gpu(g_),
                                                                [lk.ops.to_gpu(t) for t in a[:2]], w2_, fmt2, 1e-5))
    ins = (x, g, *p1, *ins2)
    got = lk.compile(fn, input_types=_types(*ins), options=opts)(*ins)
    x64, g64 = x.astype(np.float64), g.astype(np.float64)
    r = 1.0 / np.sqrt((x64 ** 2).mean() + 1e-5)
    xg = x64 * g64 * r
    ref, term = _ref(xg, w, mag)
    _check(got.numpy(), ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term + 2.0 ** -20 * np.abs(xg) @ np.abs(w).T,
           f"rmsnorm_gemv_qkv q4k+{fmt2} {k}x{n1}+{n2}")


def _argmax_first(v):  # torch.argmax over a 1-D float32 array (no NaN here): the first maximum
    return int(np.flatnonzero(v == v.max())[0])


@pytest.mark.parametrize("mode", ["random", "near", "dups", "fallback", "swap"])
@pytest.mark.parametrize("v,d", [(4099, 1024), (20000, 3072)])
def test_lm_head_argmax_cert_q6h(v, d, mode):
    """Certified Q6_K head (lm_head_argmax_cert_q6h_opt: 5-bit screen, exact rescore) = argmax of the dense q6h head,
    on random rows, adversarial near-ties (copies of the best row with flipped low bits: logit gaps of a few |s x|),
    exact duplicates (< the 512 cap: the smallest index) and the fallback (> 512 tying rows: every row rescored)."""
    from models.llama3 import model as M
    r = np.random.default_rng(v + d + len(mode))
    (t5, rb, meta), w, _ = _w("q6h", v, d, v + 3 * d)
    t5, rb, meta = t5.copy(), rb.copy(), meta.copy()
    base = int(r.integers(0, v))
    x = _x(1, d, d + v)
    if mode != "random":  # make the base row the winner, then crowd it
        x = (w[base] / np.abs(w[base]).max() * 4).astype(np.float16)[None, :]
        n = {"near": 300, "dups": 40, "fallback": 700, "swap": 200}[mode]
        rows = r.choice(np.setdiff1d(np.arange(v), [base]), size=n, replace=False)
        t5[rows], meta[rows], rb[rows] = t5[base], meta[base], rb[base]
        if mode == "swap":  # exact mathematical ties, different f32 sums: q6 of two weights with equal x swapped
            q6b = gguf.q6h_values(t5[base:base + 1], rb[base:base + 1])[0]
            for row in rows:
                blk = int(r.integers(0, d // 16)) * 16
                i, j = blk + int(r.integers(0, 8)), blk + 8 + int(r.integers(0, 8))
                x[0, j] = x[0, i]
                q6 = q6b.copy()
                q6[i], q6[j] = q6b[j], q6b[i]
                t = q6 >> 1
                a = gguf.pack_pairs((t & 15)[None, :]).reshape(-1, 128)
                cbits = np.packbits((t >> 4).astype(np.uint8).reshape(-1, 8), axis=-1, bitorder="little").reshape(-1, 32)
                t5[row] = np.concatenate([a, cbits], axis=1).reshape(-1)
                rb[row] = np.packbits((q6 & 1).astype(np.uint8).reshape(-1, 8), axis=-1, bitorder="little").reshape(-1)
        if mode == "near":
            for row in rows:  # flip 1-3 low bits: w changes by +-s at those weights
                for b in r.integers(0, d, size=int(r.integers(1, 4))):
                    rb[row, b // 8] ^= np.uint8(1 << (b % 8))
    norms = M.cert_norms_q6h(t5, rb, meta)
    ins = (x, t5, rb, meta, norms)

    def fn(x_, a, b, c, nm):
        xg, wg = lk.ops.to_gpu(x_), [lk.ops.to_gpu(y) for y in (a, b, c)]
        dense = F.lm_head_last_qk_opt_f16_gpu("q6h", xg, wg)
        tok = F.lm_head_argmax_cert_qk_opt_f16_gpu("q6h", xg, wg, lk.ops.to_gpu(nm))
        return lk.ops.to_cpu(dense), lk.ops.to_cpu(tok)
    dense, tok = lk.compile(fn, input_types=_types(*ins))(*ins)
    dense, tok = dense.numpy().reshape(-1), int(tok.numpy().reshape(-1)[0])
    assert tok == _argmax_first(dense), (mode, tok, _argmax_first(dense), dense[tok], dense.max())
    if mode == "dups":
        assert tok == min([base] + list(rows)) or dense[tok] > dense[base]
