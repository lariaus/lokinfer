"""Mistral 5 Nano (NemoChonk MXFP4 GGUF) basic GPU ops (the MN5 port, docs/impl-notes/mn5-port-plan.md MN5.8) vs
float64 references built from models/mn5/reference_gguf.py's functions: wide-residual read / write / init, the Gated
DeltaProduct recurrence (fresh + continued state, T = 1 and chunks), the 64-wide gated norm, the clamped squared ReLU,
f32-input RMSNorm, LayerNorm, the sigmoid router (top 10 with the score-space bias), the MXFP4 expert up / down over a
slot pool (random slots in models/mn5/fold.py's layout), rows write, the lightning indexer top-k (below and above 2048
keys) and the sparse MQA attention. Tolerances: one f16 rounding of the exact result (check_f16) + an op-specific
float32 accumulation term."""
import numpy as np
import pytest
import torch

from lokinfer.ops import f16_gpu as F
from models.mn5 import reference_gguf as R
from test_f16_basic_gpu import G, check_f16, h16, rng, t64

SLOT = F.MN5_SLOT
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])


def _run(fn, args, muts=()):
    """fn(*args) through a compiled graph; args[i] for i in muts are mutable GPU inputs (in place), int64 stays on the
    CPU, the rest move to the GPU. Returns (outputs as numpy, the mutable tensors)."""
    import lokinfer as lk
    dt = {np.float16: lk.f16, np.float32: lk.f32, np.int64: lk.i64, np.int32: lk.i32, np.uint8: lk.u8}
    types = [(lk.MutableType if i in muts else lk.TensorType)(dt[a.dtype.type], list(a.shape)) for i, a in enumerate(args)]

    def wrap(*xs):
        ins = [x if (i in muts or args[i].dtype == np.int64) else lk.ops.to_gpu(x) for i, x in enumerate(xs)]
        out = fn(*ins)
        if out is None:
            return ()
        return tuple(lk.ops.to_cpu(o) for o in out) if isinstance(out, tuple) else lk.ops.to_cpu(out)

    mt = {i: G(args[i]) for i in muts}
    vals = [mt.get(i, a) for i, a in enumerate(args)]
    out = lk.compile(wrap, input_types=types)(*vals)
    if isinstance(out, (tuple, list)):
        out = tuple(o.numpy() for o in out)
    elif out is not None:
        out = out.numpy()
    return out, {i: t.numpy() for i, t in mt.items()}


def _f32(r, *shape, scale=1.0, mean=0.0):
    return (mean + scale * r.standard_normal(shape)).astype(np.float32)


def _close(got, ref, rtol, what):
    got, ref = np.asarray(got, np.float64), np.asarray(ref, np.float64)
    err = np.abs(got - ref) / (np.abs(ref).max() + 1e-30)
    assert np.isfinite(got).all() and err.max() < rtol, f"{what}: max err {err.max():.3g} (rtol {rtol})"


# --- wide residual ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("t", [1, 5, 130])
def test_hc_read(t):
    r = rng(t)
    s, rr, w = _f32(r, 3, t, 3072), _f32(r, 3, scale=0.3, mean=0.5), _f32(r, 3072, scale=0.2, mean=1)
    ref = R.hc_read(t64(s), t64(rr), t64(w))
    got, _ = _run(lambda a, b, c: F.mn5_hc_read_f32_gpu(a, b, c), [s, rr, w])
    check_f16(got, ref, extra=2.0 ** -18 * np.abs(ref.numpy()), what="hc_read")


@pytest.mark.parametrize("t", [1, 9, 200])
def test_hc_write_init(t):
    r = rng(t + 1)
    x, u = h16(r, t, 3072), h16(r, t, 3072)
    a, w = _f32(r, 3, scale=0.01, mean=0.95), _f32(r, 3, scale=0.3, mean=1)
    s, _ = _run(lambda x_: F.mn5_hc_init_f32_gpu(x_), [x])
    assert np.array_equal(s, np.broadcast_to(x.astype(np.float32), (3, t, 3072)))
    got, _ = _run(lambda s_, a_, w_, u_: F.mn5_hc_write_f32_gpu(s_, a_, w_, u_), [s, a, w, u])
    ref = R.hc_write(t64(s), torch.diag(t64(a)), t64(w), t64(u)).numpy()
    _close(got, ref, 1e-6, "hc_write")


# --- GDP ----------------------------------------------------------------------------------------------------------------

def _gdp_ref(y, b, a, ssm_a, dt, S0):
    """The reference recurrence (reference_gguf.gdp's core) from the conv output y, in float64."""
    T = y.shape[0]
    y, b, a = t64(y), t64(b), t64(a)
    q = R.l2_norm(y[:, :3072].reshape(T, 24, 128))
    k = R.l2_norm(y[:, 3072:12288].reshape(T, 3, 24, 128))
    v = y[:, 12288:].reshape(T, 3, 24, 64)
    beta = torch.sigmoid(b).reshape(T, 3, 24)
    g = torch.nn.functional.softplus(a + t64(dt)) * t64(ssm_a)
    S = S0.clone()
    out = torch.empty(T, 24, 64, dtype=torch.float64)
    for t in range(T):
        S = S * torch.exp(g[t])[:, None, None]
        for r in range(3):
            pred = torch.einsum("hvk,hk->hv", S, k[t, r])
            S = S + torch.einsum("hv,hk->hvk", beta[t, r][:, None] * (v[t, r] - pred), k[t, r])
        out[t] = torch.einsum("hvk,hk->hv", S, q[t]) / 128 ** 0.5
    return out.reshape(T, 1536), S


@pytest.mark.parametrize("t,pos", [(1, 0), (6, 0), (1, 9), (40, 3), (300, 2)])
def test_gdp_rec(t, pos):
    """batched form: prepass scalars (norms, Gram terms, beta, decay) + 4 reductions per row and token."""
    r = rng(t * 7 + pos)
    y, b, a = h16(r, t, 16896), h16(r, t, 72, scale=2), h16(r, t, 24, scale=2)
    ssm_a, dt = -np.exp(_f32(r, 24, scale=0.5)), _f32(r, 24, scale=0.5)
    st = (_f32(r, 1536, 128, scale=0.1) if pos else np.zeros((1536, 128), np.float32))
    S0 = t64(st).reshape(24, 64, 128)
    ref, Sref = _gdp_ref(y, b, a, ssm_a, dt, S0)
    p = np.array([pos], np.int64)
    got, m = _run(lambda *xs: F.mn5_gdp_rec_f16_gpu(*xs), [y, b, a, ssm_a, dt, st, p], muts=(5,))
    _close(got, ref.numpy(), 2e-5, "gdp_rec out")
    _close(m[5], Sref.reshape(1536, 128).numpy(), 2e-5, "gdp_rec state")
    # packed [beta | alpha] f16[T, 96] passed as both b and a: bit-identical to the separate inputs
    ba = np.ascontiguousarray(np.concatenate([b, a], axis=1))
    got2, m2 = _run(lambda y_, ba_, *xs: F.mn5_gdp_rec_f16_gpu(y_, ba_, ba_, *xs), [y, ba, ssm_a, dt, st, p], muts=(4,))
    assert np.array_equal(got2, got) and np.array_equal(m2[4], m[5]), "packed beta | alpha differs"
    # the whole packed projection f16[T, 18560] [qkv | beta | alpha | pad 32 | gate] as b and a: bit-identical too
    full = np.ascontiguousarray(np.concatenate([h16(r, t, 16896), b, a, h16(r, t, 32 + 1536)], axis=1))
    got3, m3 = _run(lambda y_, f_, *xs: F.mn5_gdp_rec_f16_gpu(y_, f_, f_, *xs), [y, full, ssm_a, dt, st, p], muts=(4,))
    assert np.array_equal(got3, got) and np.array_equal(m3[4], m[5]), "packed qkv | beta | alpha | gate differs"


@pytest.mark.parametrize("t,pos", [(1, 0), (5, 4), (70, 0)])
def test_gdn_conv_packed(t, pos):
    """the conv over the first 16896 columns of the packed f16[T, 18560] projection == the conv over the narrow x."""
    r = rng(t + 5 * pos)
    x, w = h16(r, t, 16896, scale=2), _f32(r, 16896, 4, scale=0.5)
    st = h16(r, 3, 16896) if pos else np.zeros((3, 16896), np.float16)
    full = np.ascontiguousarray(np.concatenate([x, h16(r, t, 1664)], axis=1))
    pp = np.array([pos], np.int64)
    got, m = _run(lambda *xs: F.gdn_conv_f16_gpu(*xs), [x, w, st, pp], muts=(2,))
    got2, m2 = _run(lambda *xs: F.gdn_conv_f16_gpu(*xs), [full, w, st, pp], muts=(2,))
    assert got2.shape == (t, 16896) and np.array_equal(got2, got) and np.array_equal(m2[2], m[2]), "packed conv"


@pytest.mark.parametrize("rows", [1, 3, 64])
def test_gated_norm64(rows):
    r = rng(rows + 3)
    o, z, w = _f32(r, rows, 1536), h16(r, rows, 1536, scale=2), _f32(r, 1536, scale=0.3, mean=1)
    zz = t64(z)
    ref = (R.rms_norm((t64(o) * torch.nn.functional.silu(zz)).reshape(rows, 24, 64)).reshape(rows, 1536) * t64(w))
    got, _ = _run(lambda *xs: F.mn5_gated_norm64_f16_gpu(*xs), [o, z, w])
    check_f16(got, ref, extra=2.0 ** -18 * np.abs(ref.numpy()), what="gated_norm64")
    # z = the last 1536 columns of the packed f16[R, 18560] projection: bit-identical
    full = np.ascontiguousarray(np.concatenate([h16(r, rows, 17024), z], axis=1))
    got2, _ = _run(lambda *xs: F.mn5_gated_norm64_f16_gpu(*xs), [o, full, w])
    assert np.array_equal(got2, got), "packed gate differs"


def test_relu2c_norms():
    r = rng(11)
    x = h16(r, 7, 4096, scale=8)
    got, _ = _run(lambda x_: F.mn5_relu2c_f16_gpu(x_), [x])
    ref = R.relu_clamp_sq(t64(x))
    check_f16(got, ref, extra=2.0 ** -18 * np.abs(ref.numpy()), what="relu2c")
    xf, w = _f32(r, 5, 768, scale=3), _f32(r, 768, scale=0.2, mean=1)
    got, _ = _run(lambda *xs: F.mn5_rmsnorm_f32in_gpu(*xs), [xf, w])
    ref = R.rms_norm(t64(xf), t64(w))
    check_f16(got, ref, extra=2.0 ** -18 * np.abs(ref.numpy()), what="rmsnorm_f32in")
    xh, b = h16(r, 6, 3072, scale=2, mean=0.3), _f32(r, 3072, scale=0.1)
    w2 = _f32(r, 3072, scale=0.2, mean=1)
    got, _ = _run(lambda *xs: F.mn5_layernorm_f16_gpu(*xs), [xh, w2, b])
    ref = R.layer_norm(t64(xh), t64(w2), t64(b))
    check_f16(got, ref, extra=2.0 ** -17 * np.abs(ref.numpy()) + 1e-5, what="layernorm")


# --- MoE ------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("t", [1, 13])
def test_router(t):
    r = rng(t + 20)
    x, w, bias = h16(r, t, 3072), _f32(r, 512, 3072, scale=0.02), _f32(r, 512, scale=0.05)
    (ids, wts), _ = _run(lambda *xs: F.mn5_router_f32_gpu(*xs), [x, w, bias])
    probs = torch.sigmoid(t64(x) @ t64(w).T)
    sel = probs + t64(bias)
    for i in range(t):
        srt = torch.sort(sel[i], descending=True)
        gap = float(srt.values[9] - srt.values[10])
        assert gap < (1e-5 if t <= 8 else 1e-3) or set(ids[i].tolist()) == set(srt.indices[:10].tolist()), i
        p = probs[i, torch.from_numpy(ids[i].astype(np.int64))]
        # T > 8: half tiles (f32 accumulate), the reference's f32 x f32 tile precision
        _close(wts[i], (p / p.sum() * 3.16).numpy(), 1e-5 if t <= 8 else 2e-4, "router weights")



@pytest.mark.parametrize("t", [1, 9, 300, 1024])
def test_router_opt(t):
    """logits (GEMV at T <= 8, split-K MMA tiles above: slices summed by the top-k) + top-k vs float64."""
    r = rng(t + 21)
    x, w, bias = _f32(r, t, 3072), _f32(r, 512, 3072, scale=0.02), _f32(r, 512, scale=0.05)
    (ids, wts), _ = _run(lambda *xs: F.mn5_router_opt_f32_gpu(*xs), [x, w, bias])
    probs = torch.sigmoid(t64(x) @ t64(w).T)
    sel = probs + t64(bias)
    for i in range(t):
        srt = torch.sort(sel[i], descending=True)
        gap = float(srt.values[9] - srt.values[10])
        assert gap < (1e-5 if t <= 8 else 1e-3) or set(ids[i].tolist()) == set(srt.indices[:10].tolist()), i
        p = probs[i, torch.from_numpy(ids[i].astype(np.int64))]
        # T > 8: half tiles (f32 accumulate), the reference's f32 x f32 tile precision
        _close(wts[i], (p / p.sum() * 3.16).numpy(), 1e-5 if t <= 8 else 2e-4, "router weights")

def _pool(r, n, up_e=(118, 124)):
    """Random expert slots: q bytes uniform, E8M0 exponents around 2^-6 (realistic magnitudes). up_e = the up
    projection's exponent range (the real model has up blocks down to 2^-65, below half's range)."""
    pool = r.integers(0, 256, size=(n, SLOT), dtype=np.uint8)
    o = F.MN5_SLOT - 768 * 4096 // 32
    for (lo, n_s), (e0, e1) in zip(((4096 * 768 // 2, 4096 * 768 // 32), (o, 768 * 4096 // 32)), (up_e, (118, 124))):
        pool[:, lo:lo + n_s] = r.integers(e0, e1, size=(n, n_s), dtype=np.uint8)
    return pool


def _slot_w(pool, s):
    a = pool[s]
    uq, us = a[:1572864].reshape(4096, 384), a[1572864:1671168].reshape(4096, 24)
    dq, ds = a[1671168:3244032].reshape(768, 2048), a[3244032:].reshape(768, 128)

    def dec(q, sc, n, k):
        codes = np.stack([q & 15, q >> 4], axis=-1).reshape(n, k)
        return (E2M1[codes].reshape(n, k // 32, 32) * np.ldexp(1.0, sc.astype(np.int64) - 127)[:, :, None]).reshape(n, k)

    return torch.from_numpy(dec(uq, us, 4096, 768)), torch.from_numpy(dec(dq, ds, 768, 4096))


@pytest.mark.parametrize("t", [1, 3, 8, 9])
@pytest.mark.parametrize("opt", [False, True])
def test_moe_up_down(t, opt):
    """basic ops, and the _opt ones (decode kernels at T <= 8, the basic kernels above)."""
    up, down = ((F.mn5_moe_up_opt_f16_gpu, F.mn5_moe_down_opt_f16_gpu) if opt else
                (F.mn5_moe_up_f16_gpu, F.mn5_moe_down_f16_gpu))
    r = rng(t + 30)
    pool = _pool(r, 12)
    z = h16(r, t, 768)
    slots = r.integers(0, 12, size=(t, 10), dtype=np.int32)
    wts = _f32(r, t, 10, scale=0.1, mean=0.3)
    h, _ = _run(lambda *xs: up(*xs), [z, pool, slots])
    ws = {s: _slot_w(pool, s) for s in np.unique(slots)}
    ref_h = torch.stack([torch.stack([R.relu_clamp_sq(t64(z[i]) @ ws[int(slots[i, k])][0].T) for k in range(10)])
                         for i in range(t)]).reshape(t, 40960)
    check_f16(h, ref_h, extra=2.0 ** -16 * np.abs(ref_h.numpy()).max(), what="moe_up")
    y, _ = _run(lambda *xs: down(*xs), [h, pool, slots, wts])
    hh = t64(h).reshape(t, 10, 4096)
    ref_y = torch.stack([sum(float(wts[i, k]) * (ws[int(slots[i, k])][1] @ hh[i, k]) for k in range(10))
                         for i in range(t)])
    _close(y, ref_y.numpy(), 1e-5, "moe_down")


# --- DSA ------------------------------------------------------------------------------------------------------------------

def test_gemm_f32w():
    r = rng(41)
    x, w = h16(r, 9, 3072), _f32(r, 4, 3072, scale=0.05)
    got, _ = _run(lambda *xs: F.mn5_gemm_f32w_gpu(*xs), [x, w])
    _close(got, (t64(x) @ t64(w).T).numpy(), 1e-6, "gemm_f32w")


def test_rows_write():
    r = rng(40)
    x, cache = h16(r, 5, 128), np.zeros((32, 128), np.float16)
    _, m = _run(lambda x_, c_, p_: F.mn5_rows_write_f16_gpu(x_, c_, p_), [x, cache, np.array([7], np.int64)], muts=(1,))
    exp = cache.copy()
    exp[7:12] = x
    assert np.array_equal(m[1], exp)


@pytest.mark.parametrize("t,pos,cap", [(4, 0, 64), (3, 2045, 2560), (2, 2600, 3000), (40, 2100, 2200), (1, 4000, 4096), (40, 2100, 2208), (100, 3900, 4096), (13, 3000, 4096), (2, 7000, 8192)])
def test_indexer_topk_attn(t, pos, cap):
    r = rng(t + pos)
    qi, w = h16(r, t, 512), _f32(r, t, 4, scale=0.3)
    kc = h16(r, cap, 128)
    p = np.array([pos], np.int64)
    sel, _ = _run(lambda *xs: F.mn5_indexer_topk_f16_gpu(*xs, topk=2048), [qi, w, kc, p])
    sel2, _ = _run(lambda *xs: F.mn5_indexer_topk_opt_f16_gpu(*xs, topk=2048), [qi, w, kc, p])
    q = t64(qi).reshape(t, 4, 128)
    ww = t64(w) / 512 ** 0.5
    for i, sl in [(i, s_) for s_ in (sel, sel2) for i in range(t)]:
        n = pos + i + 1
        got = sl[i][sl[i] >= 0]
        if n <= 2048:
            assert np.array_equal(got, np.arange(n)) and (sl[i][n:] == -1).all()
            continue
        sc = (ww[i][None] * torch.relu(t64(kc[:n]) @ q[i].T)).sum(1)
        thr = torch.sort(sc, descending=True).values[2047]
        assert len(got) == 2048 and np.all(np.diff(got) > 0)
        # every selected key scores >= the 2048th best, every left-out key <= it (f32 vs f64 ties: 1e-5 slack)
        keep = np.zeros(n, bool)
        keep[got] = True
        assert (sc[keep] >= thr - 1e-5).all() and (sc[~keep] <= thr + 1e-5).all()
    # sparse attention over the selection vs float64
    qa = h16(r, t, 4096)
    kc2, vc2 = h16(r, cap, 256), h16(r, cap, 256)
    o, _ = _run(lambda *xs: F.mn5_dsa_attn_f16_gpu(*xs), [qa, kc2, vc2, sel])
    ref = torch.empty(t, 4096, dtype=torch.float64)
    for i in range(t):
        idx = torch.from_numpy(sel[i][sel[i] >= 0].astype(np.int64))
        s = t64(qa[i]).reshape(16, 256) @ t64(kc2)[idx].T / 16
        ref[i] = (torch.softmax(s, -1) @ t64(vc2)[idx]).reshape(4096)
    check_f16(o, ref, extra=2e-4 * np.abs(ref.numpy()).max(), what="dsa_attn")
    # the MMA kernel (16 heads per gathered key block; P in f16 for the P V MMA): splits at few rows, direct above
    o2, _ = _run(lambda *xs: F.mn5_dsa_attn_opt_f16_gpu(*xs), [qa, kc2, vc2, sel])
    check_f16(o2, ref, extra=2e-3 * np.abs(ref.numpy()).max(), what="dsa_attn_opt")
    # q = the first 4096 columns of the packed [q | k | v | ik] f16[T, 4736]: bit-identical
    full = np.ascontiguousarray(np.concatenate([qa, h16(r, t, 640)], axis=1))
    o3, _ = _run(lambda *xs: F.mn5_dsa_attn_opt_f16_gpu(*xs), [full, kc2, vc2, sel])
    assert o3.shape == (t, 4096) and np.array_equal(o3, o2), "packed q differs"


# --- optimized ops (kernels/gpu/mn5_opt.metal) -------------------------------------------------------------------------

@pytest.mark.parametrize("t", [1, 7, 130])
def test_hc_read2(t):
    """f16 output bit-equal to the basic read's; the f32 copy within f32 accumulation of the exact row."""
    r = rng(t + 40)
    s, rr, w = _f32(r, 3, t, 3072), _f32(r, 3, scale=0.3, mean=0.5), _f32(r, 3072, scale=0.2, mean=1)
    (y16, y32), _ = _run(lambda *xs: F.mn5_hc_read2_f32_gpu(*xs), [s, rr, w])
    base, _ = _run(lambda *xs: F.mn5_hc_read_f32_gpu(*xs), [s, rr, w])
    ref = R.hc_read(t64(s), t64(rr), t64(w)).numpy()
    _close(y32, ref, 1e-5, "hc_read2 f32")
    check_f16(y16, ref, 1e-5 * np.abs(ref).max(), what="hc_read2 f16")
    assert np.abs(y16.astype(np.float32) - base.astype(np.float32)).max() <= np.abs(ref).max() * 2e-3


@pytest.mark.parametrize("t", [1, 3, 8, 9, 40, 1024])
def test_router_logits(t):
    """GEMV path (T <= 8) and MMA tiles (partial last tile at 9 / 40)."""
    r = rng(t + 60)
    x, w = _f32(r, t, 3072), _f32(r, 512, 3072, scale=0.02)
    l, _ = _run(lambda *xs: F.mn5_router_logits_f32_gpu(*xs), [x, w])
    # T > 8: half tiles, f32 accumulate (the reference's f32 x f32 tile precision): ~2^-11 per product
    _close(l, (t64(x) @ t64(w).T).numpy(), 2e-6 * 3072 ** 0.5 if t <= 8 else 1e-3, "router logits")


@pytest.mark.parametrize("t", [1, 5, 33])
def test_router_topk(t):
    r = rng(t + 80)
    l, bias = _f32(r, t, 512, scale=2.0), _f32(r, 512, scale=0.05)
    l[0, 7] = l[0, 300]  # an exact tie: the lower id must win
    bias[7] = bias[300]
    (ids, wts), _ = _run(lambda *xs: F.mn5_router_topk_f32_gpu(*xs), [l, bias])
    probs = torch.sigmoid(t64(l))
    sel = (probs + t64(bias)).numpy()
    for i in range(t):
        order = sorted(range(512), key=lambda e: (-sel[i, e], e))[:10]
        assert ids[i].tolist() == order, (i, ids[i].tolist(), order)
        p = probs[i, torch.from_numpy(ids[i].astype(np.int64))]
        _close(wts[i], (p / p.sum() * 3.16).numpy(), 1e-5, "topk weights")


@pytest.mark.parametrize("t,up_e", [(1, None), (8, None), (32, None), (33, None), (40, None), (300, None), (800, None),
                                    (8, (96, 104)), (32, (96, 104)), (40, (96, 104))])
def test_moe_experts_opt(t, up_e):
    """One op: decode kernels at T <= 8, rows grouped by expert (16-row MXFP4 MMA tiles) above. Experts drawn from 24
    of the 512 ids (many rows per expert, partial tiles), each with its own pool slot. up_e: tiny up scales (2^-31 ..
    2^-23, as in the real checkpoint) that underflow half unless the grouped kernel pre-scales its B tiles; z is
    scaled up so these rows still matter."""
    r = rng(t + 90)
    pool = _pool(r, 24) if up_e is None else _pool(r, 24, up_e)
    z = h16(r, t, 768) if up_e is None else (h16(r, t, 768).astype(np.float32) * 2.0 ** 13).astype(np.float16)
    experts = r.choice(512, size=24, replace=False)
    slot_of = {int(e): i for i, e in enumerate(experts)}
    ids = np.stack([r.choice(experts, size=10, replace=False) for _ in range(t)]).astype(np.int32)
    slots = np.vectorize(lambda e: slot_of[int(e)])(ids).astype(np.int32)
    wts = _f32(r, t, 10, scale=0.1, mean=0.3)
    y, _ = _run(lambda *xs: F.mn5_moe_experts_opt_f16_gpu(*xs), [z, pool, ids, slots, wts])
    ws = {s: _slot_w(pool, s) for s in range(24)}
    ref = []
    for i in range(t):
        acc = 0
        for k in range(10):
            up, dn = ws[int(slots[i, k])]
            h = R.relu_clamp_sq(t64(z[i]) @ up.T).to(torch.float16).to(torch.float64)  # the kernels' f16 h
            acc = acc + float(wts[i, k]) * (dn @ h)
        ref.append(acc)
    _close(y, torch.stack(ref).numpy(), 2e-3, "moe experts opt")


def test_moe_experts_grouped_matches_decode():
    """The grouped prefill path (T > 8) against the decode kernels (8-row slices) on the same inputs, per-row relative
    RMS: both accumulate in f32 on exact f16 / MXFP4 operands, so they must agree to rounding (the model test's
    router near-tie flips amplify any 1e-6 difference, so equivalence is checked here, not end to end)."""
    r = rng(7)
    ns, t = 48, 160
    pool = _pool(r, ns, (96, 124))
    z = h16(r, t, 768)
    ids = np.stack([r.choice(ns, size=10, replace=False) for _ in range(t)]).astype(np.int32)
    wts = _f32(r, t, 10, scale=0.1, mean=0.3)
    f = lambda *xs: F.mn5_moe_experts_opt_f16_gpu(*xs)
    yg = np.asarray(_run(f, [z, pool, ids, ids, wts])[0], np.float64).reshape(t, 768)
    yd = np.concatenate([np.asarray(_run(f, [z[s:s + 8], pool, ids[s:s + 8], ids[s:s + 8], wts[s:s + 8]])[0],
                                    np.float64).reshape(-1, 768) for s in range(0, t, 8)])
    rel = np.sqrt(((yg - yd) ** 2).mean(1) / (yd ** 2).mean(1))
    assert rel.max() < 1e-4, f"grouped vs decode: row rel RMS {rel.max():.3g}"


@pytest.mark.parametrize("t,pos", [(1, 0), (1, 37), (9, 5), (300, 100)])
def test_kvi_write(t, pos):
    """fused DSA cache write == kv_write + LayerNorm + rows_write on the slices of the packed projection."""
    r = rng(t + pos)
    P = 512
    kvi = h16(r, t, 640, scale=3)
    w, b = _f32(r, 128, scale=0.3, mean=1), _f32(r, 128, scale=0.2)
    caches = [h16(r, P, 256), h16(r, P, 256), h16(r, P, 128)]
    p = np.array([pos], np.int64)
    k, v, ik = (np.ascontiguousarray(kvi[:, a:b_]) for a, b_ in ((0, 256), (256, 512), (512, 640)))

    def sep(k_, v_, ik_, w_, b_, kc, vc, ikc, p_):
        F.kv_write_f16_gpu(kc, vc, k_, v_, p_)
        F.mn5_rows_write_f16_gpu(F.mn5_layernorm_f16_gpu(ik_, w_, b_, 1e-6), ikc, p_)
    _, ms = _run(sep, [k, v, ik, w, b, *[c.copy() for c in caches], p], muts=(5, 6, 7))
    _, mf = _run(lambda *xs: F.mn5_kvi_write_f16_gpu(*xs), [kvi, w, b, *[c.copy() for c in caches], p], muts=(3, 4, 5))
    assert np.array_equal(mf[3], ms[5]) and np.array_equal(mf[4], ms[6]), "k / v caches differ"
    d = np.abs(mf[5].astype(np.float32) - ms[7].astype(np.float32))
    assert d.max() <= 2.0 ** -10 * np.abs(ms[7].astype(np.float32)).max(), f"indexer k cache: max diff {d.max()}"
    assert np.array_equal(mf[5][:pos], caches[2][:pos]) and np.array_equal(mf[5][pos + t:], caches[2][pos + t:])
    # kvi = the last 640 columns of the packed [q | k | v | ik] f16[T, 4736]: bit-identical
    full = np.ascontiguousarray(np.concatenate([h16(r, t, 4096), kvi], axis=1))
    _, mp = _run(lambda *xs: F.mn5_kvi_write_f16_gpu(*xs), [full, w, b, *[c.copy() for c in caches], p], muts=(3, 4, 5))
    assert all(np.array_equal(mp[i], mf[i]) for i in (3, 4, 5)), "packed kvi differs"


@pytest.mark.parametrize("m,n", [(1, 4096), (5, 4096), (100, 4096), (512, 4096), (1024, 4096), (512, 12288),
                                 (1024, 12288)])
def test_gemm_relu2c_q80_opt(m, n):
    """gemm_relu2c_q80_opt == relu2c (float64) of gemm_q80_opt's f16 output under the model's options (split-K
    reduce at 512 x 4096, the aligned pt epilogue at 1024 / 12288, the in-place activation on the GEMV / few-row
    paths): one f16 rounding + the exp's float32 error."""
    import lokinfer as lk
    from models.mn5.model import MN5_OPTIONS
    r = rng(m + n)
    k = 3072
    x = h16(r, m, k)
    q = r.integers(-127, 128, (n, k)).astype(np.int8)
    s = (np.abs(r.standard_normal((n, k // 32))) * 0.02).astype(np.float16)
    types = [lk.TensorType(lk.f16, [m, k]), lk.TensorType(lk.i8, [n, k]), lk.TensorType(lk.f16, [n, k // 32])]

    def run(fn):
        g = lambda x_, q_, s_: lk.ops.to_cpu(fn(*(lk.ops.to_gpu(v) for v in (x_, q_, s_))))  # noqa: E731
        return lk.compile(g, input_types=types, options=dict(MN5_OPTIONS))(x, q, s).numpy()
    y = torch.from_numpy(run(F.gemm_q80_opt_f16_gpu).astype(np.float64))
    ref = torch.clamp(16 * torch.tanh(y / 16), min=0) ** 2
    got = run(F.gemm_relu2c_q80_opt_f16_gpu)
    check_f16(got, ref, extra=2.0 ** -20 * np.abs(ref.numpy()), what="gemm_relu2c")


@pytest.mark.parametrize("m,n,k,sl", [(512, 768, 3072, 5), (512, 768, 3072, 2), (1024, 512, 3072, 4)])
@pytest.mark.parametrize("op", ["plain", "res"])
def test_gemm_q80_sk_serial(m, n, k, sl, op):
    """f16.q80_sk_serial: the call after a barrier splits K (sl slices + reduce), an independent call beside it runs
    direct tiles; both against float64."""
    import lokinfer as lk
    from models.mn5.model import MN5_OPTIONS
    r = rng(m + n + k + sl + 11)
    x = h16(r, m, k)
    q = r.integers(-127, 128, (n, k)).astype(np.int8)
    s = (np.abs(r.standard_normal((n, k // 32))) * 0.02).astype(np.float16)
    res = h16(r, m, n)
    opts = dict(MN5_OPTIONS, **{"f16.q80_sk_serial": f"{m}x{n}x{k}:{sl}"})
    types = [lk.TensorType(lk.f16, [m, k]), lk.TensorType(lk.i8, [n, k]), lk.TensorType(lk.f16, [n, k // 32]),
             lk.TensorType(lk.f16, [m, n])]
    one = {"plain": lambda x_, q_, s_, r_: F.gemm_q80_opt_f16_gpu(x_, q_, s_),
           "res": lambda x_, q_, s_, r_: F.gemm_add_q80_opt_f16_gpu(x_, q_, s_, r_)}[op]

    def g(*a):
        a = [lk.ops.to_gpu(v) for v in a]
        return lk.ops.to_cpu(one(*a)), lk.ops.to_cpu(one(*a))  # the 2nd is independent of the 1st: no barrier
    got = [o.numpy() for o in lk.compile(g, input_types=types, options=opts)(x, q, s, res)]
    w = (q.astype(np.float32) * np.repeat(s.astype(np.float32), 32, axis=1)).astype(np.float16).astype(np.float64)
    x64 = x.astype(np.float64)
    y = x64 @ w.T
    term = 2.0 ** -22 * np.sqrt(k) * np.sqrt((x64 ** 2) @ (w ** 2).T)
    if op == "res":
        y = y + res.astype(np.float64)
    tol = np.abs(y) * 2.0 ** -10 + term * 8 + 1e-3
    for o in got:
        err = np.abs(o.astype(np.float64) - y)
        assert (err <= tol).all(), f"max err {err.max()} (sk_serial {m}x{n}x{k}:{sl} {op})"


@pytest.mark.parametrize("m,n,k,f,sl", [(1024, 3072, 1536, 15, 5), (1024, 3072, 1536, 0, 2), (512, 4096, 3072, 7, 3),
                                         (1024, 3072, 768, 12, 2)])
@pytest.mark.parametrize("op", ["plain", "res", "relu2c"])
@pytest.mark.parametrize("hy2", ["0", "1"])  # f16.q80_hy2: two barrier-free dispatches
def test_gemm_q80_hybrid(m, n, k, f, sl, op, hy2):
    """f16.q80_hy (DP + split-K hybrid): F whole-K tile rows straight to half, the rest in SL K slices + the tail
    reduce; plain / residual / relu2c against float64 (one f16 rounding of the float sum)."""
    import lokinfer as lk
    from models.mn5.model import MN5_OPTIONS
    r = rng(m + n + k + f)
    x = h16(r, m, k)
    q = r.integers(-127, 128, (n, k)).astype(np.int8)
    s = (np.abs(r.standard_normal((n, k // 32))) * 0.02).astype(np.float16)
    res = h16(r, m, n)
    opts = dict(MN5_OPTIONS, **{"f16.q80_hy": f"{m}x{n}x{k}:{f}:{sl}", "f16.q80_hy2": hy2})
    types = [lk.TensorType(lk.f16, [m, k]), lk.TensorType(lk.i8, [n, k]), lk.TensorType(lk.f16, [n, k // 32]),
             lk.TensorType(lk.f16, [m, n])]
    fn = {"plain": lambda x_, q_, s_, r_: F.gemm_q80_opt_f16_gpu(x_, q_, s_),
          "res": lambda x_, q_, s_, r_: F.gemm_add_q80_opt_f16_gpu(x_, q_, s_, r_),
          "relu2c": lambda x_, q_, s_, r_: F.gemm_relu2c_q80_opt_f16_gpu(x_, q_, s_)}[op]
    g = lambda *a: lk.ops.to_cpu(fn(*(lk.ops.to_gpu(v) for v in a)))  # noqa: E731
    got = lk.compile(g, input_types=types, options=opts)(x, q, s, res).numpy()
    # every M > 1 Q8_0 path multiplies by half(d * q) (docs/kernels/gemm.md): f16 weights
    w = (q.astype(np.float32) * np.repeat(s.astype(np.float32), 32, axis=1)).astype(np.float16).astype(np.float64)
    x64 = x.astype(np.float64)
    y = x64 @ w.T
    term = 2.0 ** -22 * np.sqrt(k) * np.sqrt((x64 ** 2) @ (w ** 2).T)  # float accumulation (test_q80_gpu.py's bound)
    if op == "res":
        y = y + res.astype(np.float64)
    if op == "relu2c":  # y may be rounded to f16 before the activation (half an ulp), then the slope and exp error
        h = 16 * np.tanh(y / 16)
        slope = np.where(h > 0, 2 * h * (1 - np.tanh(y / 16) ** 2), 0.0)
        ulp = np.exp2(np.floor(np.log2(np.maximum(np.abs(y), 2.0 ** -14))) - 10)
        term = slope * (term + ulp / 2) + 2.0 ** -20 * h ** 2
        y = np.maximum(h, 0) ** 2
    check_f16(got, torch.from_numpy(y), extra=term, what=f"q80 hybrid {op}")


@pytest.mark.parametrize("n", [512, 768, 3072])
def test_gemm_q80_decode_mn5_options(n):
    """Decode GEMV (1 row) under the model's options (the 4x4s small-N shape, f16.q8_gemv_small) against a float64
    product of the dequantized Q8_0 weights."""
    import lokinfer as lk
    from models.mn5.model import MN5_OPTIONS
    r = rng(n)
    k = 3072
    x = h16(r, 1, k)
    q = r.integers(-127, 128, (n, k)).astype(np.int8)
    s = (np.abs(r.standard_normal((n, k // 32))) * 0.02).astype(np.float16)
    types = [lk.TensorType(lk.f16, [1, k]), lk.TensorType(lk.i8, [n, k]), lk.TensorType(lk.f16, [n, k // 32])]
    g = lambda x_, q_, s_: lk.ops.to_cpu(F.gemm_q80_opt_f16_gpu(*(lk.ops.to_gpu(v) for v in (x_, q_, s_))))  # noqa: E731
    got = lk.compile(g, input_types=types, options=dict(MN5_OPTIONS))(x, q, s).numpy()
    w = q.astype(np.float64) * np.repeat(s.astype(np.float64), 32, axis=1)
    ref = torch.from_numpy(x.astype(np.float64) @ w.T)
    check_f16(got, ref, what=f"q80 decode n={n}")
