"""Gemma 4 MoE basic GPU ops (the 26B-A4B QAT Q4_0 GGUF port, docs/impl-notes/gemma4-26b-port-plan.md G26.7):
moe_router_g4, moe_gemm_q40, moe_wsum vs float64 references. Expert counts / top k / rows / K spread as llama.cpp's
mul_mat_id / topk_moe tests (1 - 128 experts, k 1 - 8, 1 - 33 rows, K 32 - 2816), the model's shapes (D 2816, 128
experts, top 8, expert width 704, stacked gate_up 1408), shared and per-slot inputs, row ranges, tied logits."""
import numpy as np
import pytest

from lokinfer.ops import f16_gpu as F
from test_f16_basic_gpu import G, check_f16, h16, rng
from test_gemma4_gpu import _q40


def _with_opts(op, arrays, static, opts):
    """op(*gpu inputs, *static) compiled with runtime options (eager calls cache the first prepared kernel, so the
    options of a parametrized test must go through lk.compile)."""
    import lokinfer as lk
    dt = {np.float16: lk.f16, np.float32: lk.f32, np.int32: lk.i32, np.uint8: lk.u8}
    tt = [lk.TensorType(dt[a.dtype.type], list(a.shape)) for a in arrays]
    m = lk.compile(lambda *xs: lk.ops.to_cpu(op(*[lk.ops.to_gpu(x) for x in xs], *static)), input_types=tt,
                   options=opts)
    return m(*[lk.from_numpy(np.ascontiguousarray(a)) for a in arrays]).numpy()


def _router_ref(h, w, scale, pes, k, eps=1e-6):
    hd = h.astype(np.float64)
    x = hd / np.sqrt((hd * hd).mean(-1, keepdims=True) + eps) * scale.astype(np.float64) / np.sqrt(h.shape[1])
    logits = x @ w.astype(np.float64).T
    ids = np.argsort(-logits, axis=-1, kind="stable")[:, :k]
    top = np.take_along_axis(logits, ids, -1)
    e = np.exp(top - top[:, :1])
    return ids, e / e.sum(-1, keepdims=True) * pes.astype(np.float64)[ids], logits


ROUTER_CASES = [(1, 2816, 128, 8), (7, 2816, 128, 8), (33, 2816, 128, 8), (3, 96, 4, 2), (5, 64, 8, 1),
                (2, 4096, 1024, 8), (4, 100, 16, 16)]
ROUTER_OPT_CASES = [(1, 2816, 128, 8), (1, 2816, 64, 4), (1, 1408, 32, 2), (8, 2816, 128, 8), (33, 2816, 128, 8), (130, 2816, 128, 8), (3, 128, 32, 2),
                    (9, 256, 64, 1), (2, 4096, 256, 8), (4, 128, 32, 32)]


def _router_path(monkeypatch, variant):
    """opt = one simdgroup per (expert, 8 rows) at every T; opt_mma = the tiled MMA logits + top-k RMS at every T."""
    if variant.startswith("opt"):
        monkeypatch.setenv("LOKINFER_MOE_ROUTER_MMA_MIN_T", "1" if variant == "opt_mma" else "0")
    if variant.startswith("opt_ks"):  # one-row K-split logits (opt_ks4 -> moe.router_ks 4; other T: the opt path)
        monkeypatch.setenv("LOKINFER_MOE_ROUTER_KS", variant[len("opt_ks"):])


@pytest.mark.parametrize("variant,t,d,e,k", [("basic",) + c for c in ROUTER_CASES]
                         + [(v,) + c for v in ("opt", "opt_mma", "opt_ks4")
                            for c in ROUTER_OPT_CASES])
def test_moe_router(variant, t, d, e, k, monkeypatch):
    _router_path(monkeypatch, variant)
    r = rng(t + d + e + k)
    h = h16(r, t, d, scale=4)
    w = (r.standard_normal((e, d)) * 0.05).astype(np.float32)
    scale = np.full(d, 31.25, np.float32) * (1 + 0.1 * r.standard_normal(d)).astype(np.float32)
    pes = (1 + 0.02 * r.standard_normal(e)).astype(np.float32)
    fn = F.moe_router_g4_f32_gpu if variant == "basic" else F.moe_router_opt_g4_f32_gpu
    ids, wts = fn(G(h), G(w), G(scale), G(pes), k)
    ids, wts = ids.numpy(), wts.numpy()
    rid, rw, logits = _router_ref(h, w, scale, pes, k)
    srt = np.sort(logits, -1)[:, ::-1]
    for i in range(t):  # a gap below float32 accuracy may swap two neighbours: only compare clear selections
        gaps = np.abs(np.diff(srt[i, :k + 1])) if k < e else np.abs(np.diff(srt[i, :k]))
        if gaps.size and gaps.min() < 1e-4 * np.abs(srt[i]).max():
            continue
        np.testing.assert_array_equal(ids[i], rid[i])
        np.testing.assert_allclose(wts[i], rw[i], rtol=2e-5, atol=1e-7)
    assert ids.dtype == np.int32 and wts.shape == (t, k)


@pytest.mark.parametrize("variant", ["basic", "opt", "opt_mma"])
def test_moe_router_ties_lowest_index(variant, monkeypatch):
    _router_path(monkeypatch, variant)
    r = rng(11)
    d, e, k = (64, 8, 3) if variant == "basic" else (128, 32, 3)
    h = h16(r, 2, d)
    w = (r.standard_normal((e, d)) * 0.1).astype(np.float32)
    w[2] = w[5] = w[6] = np.sign(h[0].astype(np.float32)) * 0.5  # identical experts: equal f32 logits, on top
    fn = F.moe_router_g4_f32_gpu if variant == "basic" else F.moe_router_opt_g4_f32_gpu
    ids, wts = fn(G(h), G(w), G(np.ones(d, np.float32)), G(np.ones(e, np.float32)), k)
    np.testing.assert_array_equal(ids.numpy()[0], [2, 5, 6])
    np.testing.assert_allclose(wts.numpy()[0], [1 / 3] * 3, rtol=1e-6)


def _gemm_ref(x, q, d, ids, experts, row0, rows, shared):
    ent, kdim = q.shape
    nt = ent // experts
    wd = ((q.astype(np.float64) - 8).reshape(ent, kdim // 32, 32) * d.astype(np.float64)[:, :, None]).reshape(ent, kdim)
    t, kk = ids.shape
    out = np.zeros((t * kk, rows))
    bound = np.zeros((t * kk, rows))
    for ti in range(t):
        for j in range(kk):
            xr = x[ti if shared else ti * kk + j].astype(np.float64)
            wr = wd[ids[ti, j] * nt + row0: ids[ti, j] * nt + row0 + rows]
            out[ti * kk + j] = wr @ xr
            bound[ti * kk + j] = np.abs(wr) @ np.abs(xr)
    return out, bound


@pytest.mark.parametrize("t,kdim,experts,kk,nt,row0,rows,shared", [
    (1, 2816, 128, 8, 1408, 0, 704, True),     # decode gate half
    (1, 2816, 128, 8, 1408, 704, 704, True),   # decode up half
    (1, 704, 128, 8, 2816, 0, 2816, False),    # decode down (per-slot inputs)
    (9, 2816, 128, 8, 1408, 704, 704, True),
    (5, 704, 128, 8, 2816, 0, 2816, False),
    (3, 32, 4, 2, 32, 0, 32, True),
    (9, 96, 4, 2, 16, 3, 7, False),
    (33, 64, 8, 4, 72, 10, 50, True),
    (4, 256, 1, 1, 9, 0, 9, True),
])
def test_moe_gemm_q40(t, kdim, experts, kk, nt, row0, rows, shared):
    r = rng(t * 31 + kdim + experts + nt + row0)
    q, d, packed = _q40(r, experts * nt, kdim)
    x = h16(r, t if shared else t * kk, kdim)
    ids = np.stack([r.choice(experts, kk, replace=False) for _ in range(t)]).astype(np.int32)
    got = F.moe_gemm_q40_f16_gpu(G(x), G(packed), G(d), G(ids), experts, row0, rows)
    ref, bound = _gemm_ref(x, q, d, ids, experts, row0, rows, shared)
    check_f16(got, ref, extra=kdim * 2.0 ** -23 * bound, what="moe_gemm_q40")


@pytest.mark.parametrize("t,kk,n", [(1, 8, 2816), (7, 8, 2816), (3, 2, 33), (64, 1, 100), (2, 16, 5)])
def test_moe_wsum(t, kk, n):
    r = rng(t + kk + n)
    y = h16(r, t * kk, n, scale=3)
    wts = r.random((t, kk)).astype(np.float32)
    got = F.moe_wsum_f16_gpu(G(y), G(wts))
    yd = y.astype(np.float64).reshape(t, kk, n)
    ref = (yd * wts.astype(np.float64)[:, :, None]).sum(1)
    bound = (np.abs(yd) * wts.astype(np.float64)[:, :, None]).sum(1)
    check_f16(got, ref, extra=kk * 2.0 ** -23 * bound, what="moe_wsum")


def _gelu_tanh(g):
    return 0.5 * g * (1 + np.tanh(np.sqrt(2 / np.pi) * (g + 0.044715 * g ** 3)))


@pytest.mark.parametrize("hx", ["0", "1"])
@pytest.mark.parametrize("nr", ["1", "2"])
@pytest.mark.parametrize("t,kdim,experts,kk,f,shared", [
    (1, 2816, 128, 8, 704, True),   # decode
    (3, 2816, 128, 8, 704, True),
    (2, 96, 4, 2, 7, False),        # F not a multiple of 4 NR
    (5, 64, 8, 4, 33, True),
    (1, 32, 1, 1, 1, True),
])
def test_moe_gateup_geglu_q40(hx, nr, t, kdim, experts, kk, f, shared):
    r = rng(t * 17 + kdim + experts + f)
    q, d, packed = _q40(r, experts * 2 * f, kdim)
    x = h16(r, t if shared else t * kk, kdim)
    ids = np.stack([r.choice(experts, kk, replace=False) for _ in range(t)]).astype(np.int32)
    got = _with_opts(F.moe_gateup_geglu_q40_f16_gpu, [x, packed, d, ids], [experts], {"moe.gu_nr": nr, "moe.gemv_hx": hx})
    g, gb = _gemm_ref(x, q, d, ids, experts, 0, f, shared)
    u, ub = _gemm_ref(x, q, d, ids, experts, f, f, shared)
    eg, eu = kdim * 2.0 ** -23 * gb, kdim * 2.0 ** -23 * ub
    ref = _gelu_tanh(g) * u
    extra = 1.2 * eg * np.abs(u) + np.abs(_gelu_tanh(g)) * eu + 1e-6 * np.abs(ref)
    check_f16(got, ref, extra=extra, what=f"moe_gateup_geglu nr {nr}")


@pytest.mark.parametrize("hx", ["0", "1"])
@pytest.mark.parametrize("nr", ["1", "2"])
@pytest.mark.parametrize("t,fdim,experts,kk,n", [
    (1, 704, 128, 8, 2816),  # decode
    (3, 704, 128, 8, 2816),
    (2, 96, 4, 2, 7),        # N not a multiple of 4 NR
    (5, 64, 8, 4, 33),
    (1, 32, 1, 1, 1),
])
def test_moe_down_combine_q40(hx, nr, t, fdim, experts, kk, n):
    r = rng(t * 13 + fdim + experts + n)
    q, d, packed = _q40(r, experts * n, fdim)
    e = h16(r, t * kk, fdim)
    ids = np.stack([r.choice(experts, kk, replace=False) for _ in range(t)]).astype(np.int32)
    wts = r.random((t, kk)).astype(np.float32)
    got = _with_opts(F.moe_down_combine_q40_f16_gpu, [e, packed, d, ids, wts], [experts], {"moe.dn_nr": nr, "moe.gemv_hx": hx})
    y, yb = _gemm_ref(e, q, d, ids, experts, 0, n, False)
    w = wts.astype(np.float64).reshape(t * kk, 1)
    ref = (y * w).reshape(t, kk, n).sum(1)
    bound = (yb * w).reshape(t, kk, n).sum(1)
    check_f16(got, ref, extra=(kk * fdim + kk) * 2.0 ** -23 * bound, what=f"moe_down_combine nr {nr}")


@pytest.mark.parametrize("rows,cols,s", [(1, 2816, 0.37), (5, 2816, 1.0), (3, 64, 2.5), (2, 8192, 0.5), (1, 4, 1.0)])
@pytest.mark.parametrize("hoist", ["0", "1"])
def test_moe_postnorm3_add_rms_bit_identical(rows, cols, s, hoist, monkeypatch):
    monkeypatch.setenv("LOKINFER_MOE_POST_HOIST", hoist)  # moe.post_hoist: the hoisted-load twin, also bit-identical
    r = rng(rows + cols)
    a, b, res = h16(r, rows, cols, scale=30), h16(r, rows, cols, scale=0.2), h16(r, rows, cols, scale=5)
    g1, g2, g, gn = (h16(r, 1, cols)[0] for _ in range(4))
    h, y = F.moe_postnorm3_add_rms_g4_f16_gpu(G(a), G(g1), G(b), G(g2), G(g), G(res), G(gn), 1e-6, s)
    m = F.add_f16_gpu(F.rmsnorm_g4_f16_gpu(G(a), G(g1), 1e-6), F.rmsnorm_g4_f16_gpu(G(b), G(g2), 1e-6))
    h2, y2 = F.postnorm_add_rms_g4_f16_gpu(m, G(g), G(res), G(gn), 1e-6, s)
    np.testing.assert_array_equal(h.numpy(), h2.numpy())
    np.testing.assert_array_equal(y.numpy(), y2.numpy())


EXPERTS_CASES = [  # t, K, E, k, F, N
    (1, 2816, 128, 8, 704, 2816),
    (16, 2816, 128, 8, 704, 2816),
    (200, 256, 8, 2, 64, 128),   # ~50 rows per expert: several tiles per expert
    (300, 256, 4, 2, 64, 128),   # ~150 rows per expert: 64-row tiles + a remainder (moe.grouped_big)
    (37, 96, 4, 4, 32, 64),      # k = E: every expert takes every row
    (5, 64, 16, 3, 96, 192),
]


@pytest.mark.parametrize("path", ["gemv", "gemv_hx", "g16", "g32", "g64", "gauto", "gbig", "gs1", "gs2", "fr", "fr1", "fr4"])
@pytest.mark.parametrize("t,kdim,experts,kk,f,n", EXPERTS_CASES)
def test_moe_experts_q40(path, t, kdim, experts, kk, f, n):
    opts = {"moe.grouped_min_t": "100000" if path.startswith("gemv") else "1", "moe.gemv_hx": "1" if path == "gemv_hx" else "0",
            "moe.grouped_bm": {"g16": "16", "g32": "32", "g64": "64"}.get(path, "0")}
    if path.startswith("g"):  # the tiled grouped GEMMs (the few-row kernels are the default)
        opts["moe.fr_max_t"] = "0"
    if path in ("gs1", "gs2"):  # experts with <= 1 / 2 rows: GEMVs per row beside the tiles (moe.single_max)
        opts["moe.single_max"] = path[2]
    if path == "gbig":  # 64-row tiles for each expert's whole 64-row blocks (FULL kernels) + 16-row tiles for the rest
        opts["moe.grouped_big"] = "64:1"
    if path.startswith("fr"):  # few-row grouped MMA kernels (moe.fr = gu_nt,gu_nsg,dn_nt,dn_nsg)
        opts.update({"moe.fr_max_t": "100000", "moe.fr_min_t": "1", "moe.fr": {"fr": "2,1,2,1", "fr1": "1,2,1,4", "fr4": "4,2,4,1"}[path]})
    r = rng(t * 7 + kdim + experts + f + n)
    gq, gd, gpk = _q40(r, experts * 2 * f, kdim)
    dq, dd, dpk = _q40(r, experts * n, f)
    x = h16(r, t, kdim)
    ids = np.stack([r.choice(experts, kk, replace=False) for _ in range(t)]).astype(np.int32)
    wts = r.random((t, kk)).astype(np.float32)
    got = _with_opts(F.moe_experts_q40_f16_gpu, [x, gpk, gd, dpk, dd, ids, wts], [experts], opts)
    g, gb = _gemm_ref(x, gq, gd, ids, experts, 0, f, True)
    u, ub = _gemm_ref(x, gq, gd, ids, experts, f, f, True)
    e = _gelu_tanh(g) * u
    eb = (1.2 * kdim * 2.0 ** -23 * gb * np.abs(u) + np.abs(_gelu_tanh(g)) * kdim * 2.0 ** -23 * ub
          + 2.0 ** -10 * np.abs(e))  # GEMM error + the f16 rounding of e
    wd = ((dq.astype(np.float64) - 8).reshape(experts * n, f // 32, 32) * dd.astype(np.float64)[:, :, None]
          ).reshape(experts * n, f)
    ref = np.zeros((t, n))
    err = np.zeros((t, n))
    for ti in range(t):
        for j in range(kk):
            s = ti * kk + j
            w = wd[ids[ti, j] * n:(ids[ti, j] + 1) * n]
            y = w @ e[s]
            wj = float(wts[ti, j])
            ref[ti] += wj * y
            err[ti] += wj * (np.abs(w) @ eb[s] + f * 2.0 ** -23 * (np.abs(w) @ np.abs(e[s])) + 2.0 ** -10 * np.abs(y))
    check_f16(got, ref, extra=err, what=f"moe_experts {path}")


@pytest.mark.parametrize("hx", ["0", "1"])
@pytest.mark.parametrize("nr", ["1", "2"])
@pytest.mark.parametrize("t,kdim,experts,kk,f,fd", [(1, 2816, 128, 8, 704, 2112), (3, 64, 8, 2, 33, 40),
                                                    (2, 96, 4, 4, 7, 32)])
def test_moe_dense_gateup_geglu_q40(hx, nr, t, kdim, experts, kk, f, fd):
    r = rng(t * 5 + kdim + f + fd)
    q, d, packed = _q40(r, experts * 2 * f, kdim)
    dq, dd, dpk = _q40(r, 2 * fd, kdim)
    xd, xe = h16(r, t, kdim), h16(r, t, kdim)
    ids = np.stack([r.choice(experts, kk, replace=False) for _ in range(t)]).astype(np.int32)
    import lokinfer as lk
    dt = {np.float16: lk.f16, np.int32: lk.i32, np.uint8: lk.u8}
    arrs = [xd, xe, packed, d, ids, dpk, dd]
    m = lk.compile(lambda *a: tuple(lk.ops.to_cpu(o) for o in F.moe_dense_gateup_geglu_q40_f16_gpu(
        *[lk.ops.to_gpu(v) for v in a], experts)), input_types=[lk.TensorType(dt[v.dtype.type], list(v.shape)) for v in arrs],
        options={"moe.gu_nr": nr, "moe.gemv_hx": hx})
    gm, ge = (o.numpy() for o in m(*[lk.from_numpy(np.ascontiguousarray(v)) for v in arrs]))
    want_e = _with_opts(F.moe_gateup_geglu_q40_f16_gpu, [xe, packed, d, ids], [experts], {"moe.gu_nr": nr, "moe.gemv_hx": hx})
    np.testing.assert_array_equal(ge.view(np.uint16), want_e.view(np.uint16))  # the experts' half: the same loop
    ones = np.zeros((t, 1), np.int32)
    g, gb = _gemm_ref(xd, dq, dd, ones, 1, 0, fd, True)
    u, ub = _gemm_ref(xd, dq, dd, ones, 1, fd, fd, True)
    extra = (1.2 * kdim * 2.0 ** -23 * gb * np.abs(u) + np.abs(_gelu_tanh(g)) * kdim * 2.0 ** -23 * ub
             + 1e-6 * np.abs(_gelu_tanh(g) * u))
    check_f16(gm, _gelu_tanh(g) * u, extra=extra, what=f"dense gateup nr {nr}")


@pytest.mark.parametrize("hx", ["0", "1"])
@pytest.mark.parametrize("nr", ["1", "2", "3"])
@pytest.mark.parametrize("t,fdim,experts,kk,n,fd", [(1, 704, 128, 8, 2816, 2112), (3, 64, 8, 2, 33, 96),
                                                    (2, 32, 4, 4, 7, 32)])
def test_moe_dense_down_combine_q40(hx, nr, t, fdim, experts, kk, n, fd):
    r = rng(t * 3 + fdim + n + fd)
    q, d, packed = _q40(r, experts * n, fdim)
    dq, dd, dpk = _q40(r, n, fd)
    e, md = h16(r, t * kk, fdim), h16(r, t, fd)
    ids = np.stack([r.choice(experts, kk, replace=False) for _ in range(t)]).astype(np.int32)
    wts = r.random((t, kk)).astype(np.float32)
    import lokinfer as lk
    dt = {np.float16: lk.f16, np.float32: lk.f32, np.int32: lk.i32, np.uint8: lk.u8}
    arrs = [e, packed, d, ids, wts, md, dpk, dd]
    m = lk.compile(lambda *a: tuple(lk.ops.to_cpu(o) for o in F.moe_dense_down_combine_q40_f16_gpu(
        *[lk.ops.to_gpu(v) for v in a], experts)), input_types=[lk.TensorType(dt[v.dtype.type], list(v.shape)) for v in arrs],
        options={"moe.dense_dn_nr": nr, "moe.gemv_hx": hx})
    ge, gd = (o.numpy() for o in m(*[lk.from_numpy(np.ascontiguousarray(v)) for v in arrs]))
    want_e = _with_opts(F.moe_down_combine_q40_f16_gpu, [e, packed, d, ids, wts], [experts],
                        {"moe.dn_nr": "2" if nr == "3" else nr, "moe.gemv_hx": hx})  # same per-row sum order
    np.testing.assert_array_equal(ge.view(np.uint16), want_e.view(np.uint16))
    y, yb = _gemm_ref(md, dq, dd, np.zeros((t, 1), np.int32), 1, 0, n, True)
    check_f16(gd, y, extra=fd * 2.0 ** -23 * yb, what=f"dense down nr {nr}")


@pytest.mark.parametrize("rows,cols", [(1, 2816), (3, 64), (2, 8192)])
def test_moe_postnorm_add_rms2_bit_identical(rows, cols):
    r = rng(rows * 11 + cols)
    x, res = h16(r, rows, cols, scale=30), h16(r, rows, cols, scale=5)
    g, g1, g2 = (h16(r, 1, cols)[0] for _ in range(3))
    h, y1, y2 = F.moe_postnorm_add_rms2_g4_f16_gpu(G(x), G(g), G(res), G(g1), G(g2), 1e-6)
    h2, y1b = F.postnorm_add_rms_g4_f16_gpu(G(x), G(g), G(res), G(g1), 1e-6)
    np.testing.assert_array_equal(h.numpy(), h2.numpy())
    np.testing.assert_array_equal(y1.numpy(), y1b.numpy())
    np.testing.assert_array_equal(y2.numpy(), F.rmsnorm_g4_f16_gpu(h2, G(g2), 1e-6).numpy())


@pytest.mark.parametrize("d,e,k,tie", [(2816, 128, 8, False), (2816, 128, 8, True), (1408, 64, 4, False),
                                       (128, 32, 32, False), (256, 256, 8, False)])
def test_moe_router_fuse_topk_bit_identical(d, e, k, tie, monkeypatch):
    """moe.router_fuse_topk (one-row router, the top k in the logits kernel's last threadgroup) == the logits + top-k
    dispatches, bit for bit, over 200 calls with fresh inputs (the last-arrival counter is reused across calls)."""
    monkeypatch.setenv("LOKINFER_MOE_ROUTER_KS", "4")
    import lokinfer as lk
    r = rng(d + e + k + tie)
    w = (r.standard_normal((e, d)) * 0.05).astype(np.float32)
    scale = (31.25 * (1 + 0.1 * r.standard_normal(d))).astype(np.float32)
    pes = (1 + 0.02 * r.standard_normal(e)).astype(np.float32)
    mods = []
    for fuse in ("0", "1"):
        mods.append(lk.compile(lambda h_, w_, s_, p_: tuple(lk.ops.to_cpu(o) for o in F.moe_router_opt_g4_f32_gpu(
            lk.ops.to_gpu(h_), lk.ops.to_gpu(w_), lk.ops.to_gpu(s_), lk.ops.to_gpu(p_), k)),
            input_types=[lk.TensorType(lk.f16, [1, d]), lk.TensorType(lk.f32, [e, d]), lk.TensorType(lk.f32, [d]),
                         lk.TensorType(lk.f32, [e])], options={"moe.router_fuse_topk": fuse}))
    wl, sl, pl = lk.from_numpy(w), lk.from_numpy(scale), lk.from_numpy(pes)
    for i in range(200):
        h = h16(r, 1, d, scale=4)
        if tie and i % 2:
            w2 = w.copy()
            w2[3] = w2[9] = w2[17] = np.sign(h[0].astype(np.float32)) * 0.5
            wl = lk.from_numpy(w2)
        got, want = [[o.numpy() for o in m(lk.from_numpy(h), wl, sl, pl)] for m in mods]
        for a_, b_ in zip(got, want):
            np.testing.assert_array_equal(a_.view(np.uint32), b_.view(np.uint32), err_msg=f"call {i}")
