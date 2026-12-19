"""Gemma 4 MoE basic GPU ops (the 26B-A4B QAT Q4_0 GGUF port, docs/impl-notes/gemma4-26b-port-plan.md G26.7):
moe_router_g4, moe_gemm_q40, moe_wsum vs float64 references. Expert counts / top k / rows / K spread as llama.cpp's
mul_mat_id / topk_moe tests (1 - 128 experts, k 1 - 8, 1 - 33 rows, K 32 - 2816), the model's shapes (D 2816, 128
experts, top 8, expert width 704, stacked gate_up 1408), shared and per-slot inputs, row ranges, tied logits."""
import numpy as np
import pytest

from lokinfer.ops import f16_gpu as F
from test_f16_basic_gpu import G, check_f16, h16, rng
from test_gemma4_gpu import _q40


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
ROUTER_OPT_CASES = [(1, 2816, 128, 8), (8, 2816, 128, 8), (33, 2816, 128, 8), (130, 2816, 128, 8), (3, 128, 32, 2),
                    (9, 256, 64, 1), (2, 4096, 256, 8), (4, 128, 32, 32)]


@pytest.mark.parametrize("variant,t,d,e,k", [("basic",) + c for c in ROUTER_CASES] + [("opt",) + c for c in ROUTER_OPT_CASES])
def test_moe_router(variant, t, d, e, k):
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


@pytest.mark.parametrize("variant", ["basic", "opt"])
def test_moe_router_ties_lowest_index(variant):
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


@pytest.mark.parametrize("nr", ["1", "2", "4"])
@pytest.mark.parametrize("t,kdim,experts,kk,f,shared", [
    (1, 2816, 128, 8, 704, True),   # decode
    (3, 2816, 128, 8, 704, True),
    (2, 96, 4, 2, 7, False),        # F not a multiple of 4 NR
    (5, 64, 8, 4, 33, True),
    (1, 32, 1, 1, 1, True),
])
def test_moe_gateup_geglu_q40(monkeypatch, nr, t, kdim, experts, kk, f, shared):
    monkeypatch.setenv("LOKINFER_MOE_GU_NR", nr)
    r = rng(t * 17 + kdim + experts + f)
    q, d, packed = _q40(r, experts * 2 * f, kdim)
    x = h16(r, t if shared else t * kk, kdim)
    ids = np.stack([r.choice(experts, kk, replace=False) for _ in range(t)]).astype(np.int32)
    got = F.moe_gateup_geglu_q40_f16_gpu(G(x), G(packed), G(d), G(ids), experts)
    g, gb = _gemm_ref(x, q, d, ids, experts, 0, f, shared)
    u, ub = _gemm_ref(x, q, d, ids, experts, f, f, shared)
    eg, eu = kdim * 2.0 ** -23 * gb, kdim * 2.0 ** -23 * ub
    ref = _gelu_tanh(g) * u
    extra = 1.2 * eg * np.abs(u) + np.abs(_gelu_tanh(g)) * eu + 1e-6 * np.abs(ref)
    check_f16(got, ref, extra=extra, what=f"moe_gateup_geglu nr {nr}")


@pytest.mark.parametrize("nr", ["1", "2", "4"])
@pytest.mark.parametrize("t,fdim,experts,kk,n", [
    (1, 704, 128, 8, 2816),  # decode
    (3, 704, 128, 8, 2816),
    (2, 96, 4, 2, 7),        # N not a multiple of 4 NR
    (5, 64, 8, 4, 33),
    (1, 32, 1, 1, 1),
])
def test_moe_down_combine_q40(monkeypatch, nr, t, fdim, experts, kk, n):
    monkeypatch.setenv("LOKINFER_MOE_DN_NR", nr)
    r = rng(t * 13 + fdim + experts + n)
    q, d, packed = _q40(r, experts * n, fdim)
    e = h16(r, t * kk, fdim)
    ids = np.stack([r.choice(experts, kk, replace=False) for _ in range(t)]).astype(np.int32)
    wts = r.random((t, kk)).astype(np.float32)
    got = F.moe_down_combine_q40_f16_gpu(G(e), G(packed), G(d), G(ids), G(wts), experts)
    y, yb = _gemm_ref(e, q, d, ids, experts, 0, n, False)
    w = wts.astype(np.float64).reshape(t * kk, 1)
    ref = (y * w).reshape(t, kk, n).sum(1)
    bound = (yb * w).reshape(t, kk, n).sum(1)
    check_f16(got, ref, extra=(kk * fdim + kk) * 2.0 ** -23 * bound, what=f"moe_down_combine nr {nr}")


@pytest.mark.parametrize("rows,cols,s", [(1, 2816, 0.37), (5, 2816, 1.0), (3, 64, 2.5), (2, 8192, 0.5), (1, 4, 1.0)])
def test_moe_postnorm3_add_rms_bit_identical(rows, cols, s):
    r = rng(rows + cols)
    a, b, res = h16(r, rows, cols, scale=30), h16(r, rows, cols, scale=0.2), h16(r, rows, cols, scale=5)
    g1, g2, g, gn = (h16(r, 1, cols)[0] for _ in range(4))
    h, y = F.moe_postnorm3_add_rms_g4_f16_gpu(G(a), G(g1), G(b), G(g2), G(g), G(res), G(gn), 1e-6, s)
    m = F.add_f16_gpu(F.rmsnorm_g4_f16_gpu(G(a), G(g1), 1e-6), F.rmsnorm_g4_f16_gpu(G(b), G(g2), 1e-6))
    h2, y2 = F.postnorm_add_rms_g4_f16_gpu(m, G(g), G(res), G(gn), 1e-6, s)
    np.testing.assert_array_equal(h.numpy(), h2.numpy())
    np.testing.assert_array_equal(y.numpy(), y2.numpy())
