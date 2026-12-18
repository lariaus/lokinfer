"""Qwen3.8 27B basic GPU ops (the UD-Q5_K_M GGUF port, docs/impl-notes/qwen38-27b-port-plan.md Q38.7): rmsnorm_q38,
dequant_q5k / dequant_iq4 (the fold's planar layouts, from random GGUF blocks of Q5_K / Q4_K / IQ4_XS / IQ4_NL),
gdn_conv, gdn_rec, gdn_gated_norm, sigmoid_mul vs float64 references; tolerances as test_f16_basic_gpu.py (one f16
rounding of the exact result + an op-specific float32 term). Model shapes (5120, 10240 channels, 48 / 16 heads of
128, head dim 256) + odd sizes + T = 1 / chunked continuation."""
import numpy as np
import pytest
import torch

from lokinfer.ops import f16_gpu as F
from models.llama3 import gguf
from models.qwen38 import model as M
from test_f16_basic_gpu import G, check_f16, h16, rng, t64


def _inout(op, args, mut, options=None, **kw):
    """op(*args, **kw) through a compiled graph: args[mut] is a mutable GPU input (written in place), the others CPU
    inputs moved to the GPU (pos stays on the CPU). Returns (output numpy, the mutable tensor)."""
    import lokinfer as lk
    dt = {np.float16: lk.f16, np.float32: lk.f32, np.int64: lk.i64}
    types = [(lk.MutableType if i == mut else lk.TensorType)(dt[a.dtype.type], list(a.shape)) for i, a in enumerate(args)]

    def fn(*xs):
        ins = [x if (i == mut or args[i].dtype == np.int64) else lk.ops.to_gpu(x) for i, x in enumerate(xs)]
        return lk.ops.to_cpu(op(*ins, **kw))
    st = G(args[mut])
    vals = [st if i == mut else a for i, a in enumerate(args)]
    out = lk.compile(fn, input_types=types, options=options or {})(*vals).numpy()
    return out, st


def _f32(r, *shape, scale=1.0, mean=0.0):
    return (mean + scale * r.standard_normal(shape)).astype(np.float32)


@pytest.mark.parametrize("rows,c,w", [(1, 5120, 5120), (7, 5120, 5120), (3, 6144, 256), (2, 1024, 256),
                                      (33, 100, 100), (130, 5120, 5120)])
def test_rmsnorm_q38(rows, c, w):
    r = rng(rows + c + w)
    x, g = h16(r, rows, c, scale=3), _f32(r, w, scale=0.5, mean=1)
    xd = t64(x).reshape(rows, c // w, w)
    ref = (xd / torch.sqrt((xd * xd).mean(-1, keepdim=True) + 1e-6) * t64(g)).reshape(rows, c)
    check_f16(F.rmsnorm_q38_f16_gpu(G(x), G(g), 1e-6), ref, extra=2.0 ** -20 * np.abs(ref.numpy()), what="rmsnorm_q38")


RMS_OPTS = [{"q38.rmsnorm": "basic"}, {"q38.rmsnorm": "opt", "q38.rmsnorm_v": "1"},
            {"q38.rmsnorm": "opt", "q38.rmsnorm_v": "2"}, {"q38.rmsnorm": "opt", "q38.rmsnorm_v": "4"}]


def _compiled(fn, args, options):
    import lokinfer as lk
    dt = {np.float16: lk.f16, np.float32: lk.f32, np.int64: lk.i64}
    types = [lk.TensorType(dt[a.dtype.type], list(a.shape)) for a in args]
    return lk.compile(fn, input_types=types, options=options)(*args).numpy()


@pytest.mark.parametrize("opts", RMS_OPTS, ids=["basic", "v1", "v2", "v4"])
@pytest.mark.parametrize("rows,c,w", [(1, 5120, 5120), (16, 5120, 5120), (3, 6144, 256), (2, 1024, 256),
                                      (33, 100, 100), (5, 2560, 2560), (4, 4096, 4096)])
def test_rmsnorm_q38_variants(rows, c, w, opts):
    """q38.rmsnorm basic / opt (each half4-per-thread count; widths it cannot tile fall back to basic) vs float64."""
    import lokinfer as lk
    r = rng(rows + c + w + 1)
    x, g = h16(r, rows, c, scale=3), _f32(r, w, scale=0.5, mean=1)
    xd = t64(x).reshape(rows, c // w, w)
    ref = (xd / torch.sqrt((xd * xd).mean(-1, keepdim=True) + 1e-6) * t64(g)).reshape(rows, c)
    got = _compiled(lambda x_, g_: lk.ops.to_cpu(F.rmsnorm_q38_f16_gpu(lk.ops.to_gpu(x_), lk.ops.to_gpu(g_), 1e-6)),
                    [x, g], opts)
    check_f16(torch.from_numpy(got), ref, extra=2.0 ** -20 * np.abs(ref.numpy()), what=f"rmsnorm_q38 {opts}")


@pytest.mark.parametrize("t,heads,pos", [(1, 24, 0), (1, 24, 4095), (7, 4, 100), (128, 24, 3), (300, 4, 70000)])
def test_rmsnorm_rope_q38(t, heads, pos):
    """rmsnorm_rope_q38 == rope_tab(rmsnorm_q38) bit for bit with the opt norm (same sum order), and within the
    norm's tolerance of the basic-norm chain."""
    import lokinfer as lk
    r = rng(t * heads + pos)
    x, g = h16(r, t, heads * 256, scale=3), _f32(r, 256, scale=0.5, mean=1)
    inv, p = M.rope_table(), np.array([pos], np.int64)
    G2 = lk.ops.to_gpu

    def fused(x_, g_, p_, i_):
        return lk.ops.to_cpu(F.rmsnorm_rope_q38_f16_gpu(G2(x_), G2(g_), G2(p_), G2(i_), 1e-6))

    def chain(x_, g_, p_, i_):
        return lk.ops.to_cpu(F.rope_tab_f16_gpu(F.rmsnorm_q38_f16_gpu(G2(x_), G2(g_), 1e-6), G2(p_), G2(i_)))
    got = _compiled(fused, [x, g, p, inv], {})
    want = _compiled(chain, [x, g, p, inv], {"q38.rmsnorm": "opt"})
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))
    base = _compiled(chain, [x, g, p, inv], {"q38.rmsnorm": "basic"}).astype(np.float64)
    assert np.max(np.abs(got.astype(np.float64) - base) / (np.abs(base) + 1e-3)) < 2.0 ** -9


def _raw_blocks(r, n, k, fmt):
    """Random GGUF rows of fmt (valid f16 scales, random quant bytes)."""
    bs, bb = {"Q5_K": (256, 176), "Q4_K": (256, 144), "IQ4_XS": (256, 136), "IQ4_NL": (32, 18)}[fmt]
    raw = r.integers(0, 256, size=(n, k // bs, bb), dtype=np.uint8)
    d = (np.abs(r.standard_normal((n, k // bs))) * 1e-3 + 1e-5).astype(np.float16)
    raw[:, :, 0:2] = d.view(np.uint8).reshape(n, k // bs, 2)
    if fmt in ("Q5_K", "Q4_K"):
        dmin = (np.abs(r.standard_normal((n, k // bs))) * 1e-3).astype(np.float16)
        raw[:, :, 2:4] = dmin.view(np.uint8).reshape(n, k // bs, 2)
    return raw.reshape(n, -1)


@pytest.mark.parametrize("fmt", ["Q5_K", "Q4_K"])
@pytest.mark.parametrize("n,k", [(8, 256), (5, 5120), (48, 5120), (3, 17408), (300, 512)])
@pytest.mark.parametrize("transpose", [False, True])
def test_dequant_q5k(fmt, n, k, transpose):
    r = rng(n * 7 + k + len(fmt))
    raw = _raw_blocks(r, n, k, fmt)
    f, p = M._planar(fmt, raw)
    assert f == {"Q5_K": "q5k", "Q4_K": "q4k"}[fmt]  # fold v2: Q4_K native
    ref = torch.from_numpy(gguf.dequant(fmt, raw))
    if f == "q5k":
        got = F.dequant_q5k_f16_gpu(G(p["q"]), G(p["h"]), G(p["m"]), transpose=transpose)
    else:
        got = F.dequant_qk_f16_gpu("q4k", (G(p["q"]), G(p["m"])), transpose=transpose)
    # float: fma(d sc, q, -(dmin m)) (products exact in float, one fma rounding), then half
    e = 2.0 ** -23 * (np.abs(ref.numpy()) + 1e-3)
    check_f16(got, ref.T if transpose else ref, extra=e.T if transpose else e, what="dequant_q5k")


@pytest.mark.parametrize("fmt", ["IQ4_XS", "IQ4_NL"])
@pytest.mark.parametrize("n,k", [(8, 256), (5, 5120), (3, 17408), (300, 512)])
@pytest.mark.parametrize("transpose", [False, True])
def test_dequant_iq4(fmt, n, k, transpose):
    r = rng(n * 5 + k + len(fmt))
    raw = _raw_blocks(r, n, k, fmt)
    f, p = M._planar(fmt, raw)
    assert f == "iq4"
    ref = gguf.dequant(fmt, raw).astype(np.float16)  # exact in float: one rounding
    got = F.dequant_iq4_f16_gpu(G(p["q"]), G(p["s"]), transpose=transpose).numpy()
    np.testing.assert_array_equal(got, ref.T if transpose else ref)


IQ4_GEMVS = ["4x4", "4x2", "8x2", "8x1", "2x4", "4x8"]


@pytest.mark.parametrize("fmt", ["IQ4_XS", "IQ4_NL"])
@pytest.mark.parametrize("n,k", [(17408, 5120), (5120, 17408), (6144, 5120), (7, 512), (13, 256), (33, 768)])
@pytest.mark.parametrize("variant", IQ4_GEMVS)
@pytest.mark.parametrize("add", [False, True])
def test_gemm_iq4_gemv(fmt, n, k, variant, add):
    """The IQ4 decode GEMV (f16.iq4_gemv variants) vs x @ w^T in float64 on the exact weights (+ res)."""
    _iq4_case(fmt, n, k, variant, add, 1)


@pytest.mark.parametrize("fmt", ["IQ4_XS"])
@pytest.mark.parametrize("n,k", [(6144, 5120), (33, 768)])
@pytest.mark.parametrize("m", [2, 5, 9, 16, 17, 64, 130, 512])
@pytest.mark.parametrize("add", [False, True])
@pytest.mark.parametrize("fr", ["1", "0", "dq"])
def test_gemm_iq4_rows(fmt, n, k, m, add, fr):
    """M > 1: the few-row kernel (2..16 rows, f16.iq4_fr 1), the steel tiles with the IQ4 B loader (17+ rows,
    f16.iq4_steel_max_rows) or dequant to f16 + the f16 GEMM ("dq": both off); all use the weights rounded to f16 once
    (dequant_iq4's exact rounding)."""
    if fr == "dq" and m in (17, 64):
        pytest.skip("the dequant arm: 130 / 512 rows cover it")
    _iq4_case(fmt, n, k, "4x4", add, m, fr)


def _iq4_case(fmt, n, k, variant, add, m, fr="1"):
    import lokinfer as lk
    r = rng(n + 3 * k + len(fmt) + len(variant) + m)
    raw = _raw_blocks(r, n, k, fmt)
    f, p = M._planar(fmt, raw)
    w = gguf.dequant(fmt, raw)  # exact in float64
    if m > 1:
        w = w.astype(np.float16).astype(np.float64)
    x = h16(r, m, k)
    res = h16(r, m, n)
    ref = x.astype(np.float64) @ w.T + (res.astype(np.float64) if add else 0.0)
    ins = [x, p["q"], p["s"]] + ([res] if add else [])
    dt = {np.float16: lk.f16, np.float32: lk.f32, np.uint8: lk.u8}

    def fn(*xs):
        g = [lk.ops.to_gpu(v) for v in xs]
        return lk.ops.to_cpu(F.gemm_add_iq4_opt_f16_gpu(*g) if add else F.gemm_iq4_opt_f16_gpu(*g))
    types = [lk.TensorType(dt[a.dtype.type], list(a.shape)) for a in ins]
    opts = {"f16.iq4_gemv": variant, "f16.iq4_fr": "0" if fr == "dq" else fr}
    if fr == "dq":
        opts["f16.iq4_steel_max_rows"] = "0"
    got = lk.compile(fn, input_types=types, options=opts)(*[lk.from_numpy(a) for a in ins]).numpy()
    # f32 accumulation over K terms: ~K u32 relative to sum |x w|
    e = 2.0 ** -23 * 4 * np.sqrt(k) * (np.abs(x.astype(np.float64)) @ np.abs(w.T))
    check_f16(got, torch.from_numpy(ref), extra=e, what=f"gemm_iq4 {variant}")


def _conv_ref(x, w, hist):
    full = np.concatenate([hist, x]).astype(np.float64)
    t = x.shape[0]
    s = sum(full[k:k + t] * w[:, k].astype(np.float64) for k in range(4))
    return torch.from_numpy(s / (1 + np.exp(-s))), full[-3:]


@pytest.mark.parametrize("t,c,pos", [(1, 10240, 5), (5, 10240, 0), (70, 10240, 0), (2, 10240, 9), (37, 96, 3),
                                     (1, 96, 0)])
def test_gdn_conv(t, c, pos):
    r = rng(t * 3 + c + pos)
    x = h16(r, t, c, scale=2)
    w = _f32(r, c, 4, scale=0.3)
    w[:, 0] *= 1e-6  # tiny taps (the file's are down to 5e-9)
    st0 = h16(r, 3, c)
    got, st = _inout(F.gdn_conv_f16_gpu, [x, w, st0, np.array([pos], np.int64)], 2)
    hist = np.zeros((3, c), np.float16) if pos == 0 else st0
    ref, last = _conv_ref(x, w, hist)
    check_f16(got, ref, extra=2.0 ** -21 * (np.abs(ref.numpy()) + 1), what="gdn_conv")
    np.testing.assert_array_equal(st.numpy(), last.astype(np.float16))


def _rec_ref(y, b, a, ssm_a, dt, S, hk, hv):
    """float64 recurrence (models/qwen38/reference_gguf.py's arithmetic). S [hv, 128 (k), 128 (v)]."""
    t = y.shape[0]
    y = y.astype(np.float64)
    q = y[:, :hk * 128].reshape(t, hk, 128)
    k = y[:, hk * 128:2 * hk * 128].reshape(t, hk, 128)
    v = y[:, 2 * hk * 128:].reshape(t, hv, 128)
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) / np.sqrt(128)
    k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
    q, k = np.tile(q, (1, hv // hk, 1)), np.tile(k, (1, hv // hk, 1))
    beta = 1 / (1 + np.exp(-b.astype(np.float64)))
    decay = np.exp(np.log1p(np.exp(a.astype(np.float64) + dt)) * ssm_a)
    o = np.empty((t, hv, 128))
    S = S.copy()
    for i in range(t):
        S *= decay[i][:, None, None]
        kv = np.einsum("hkv,hk->hv", S, k[i])
        S += k[i][:, :, None] * ((v[i] - kv) * beta[i][:, None])[:, None, :]
        o[i] = np.einsum("hkv,hk->hv", S, q[i])
    return o.reshape(t, hv * 128), S


@pytest.mark.parametrize("t,hk,hv,pos", [(1, 16, 48, 7), (37, 16, 48, 0), (70, 16, 48, 0), (3, 16, 48, 70),
                                         (9, 2, 6, 0), (1, 1, 1, 2), (8, 16, 48, 3), (16, 2, 6, 0), (17, 2, 6, 5),
                                         (200, 1, 3, 0)])
@pytest.mark.parametrize("kern", ["basic", "v3_1", "v3_2", "v3_4"])
def test_gdn_rec(t, hk, hv, pos, kern):
    r = rng(t * 11 + hv + pos)
    y = h16(r, t, (2 * hk + hv) * 128)
    b, a = h16(r, t, hv, scale=2), h16(r, t, hv, scale=2)
    ssm_a = -np.abs(_f32(r, hv, scale=0.1)) - 0.004
    dt = _f32(r, hv, scale=1.0)
    S0 = _f32(r, hv, 128, 128, scale=0.05)                         # [h, k, v]
    st0 = np.ascontiguousarray(S0.transpose(0, 2, 1)).reshape(hv * 128, 128)  # rows (h, j): column j of S_h
    op = F.gdn_rec_f16_gpu if kern == "basic" else F.gdn_rec_opt_f16_gpu
    got, st = _inout(op, [y, b, a, ssm_a, dt, st0, np.array([pos], np.int64)], 5,
                     options=None if kern == "basic" else {"q38.gdn_rec": kern}, hk=hk)
    got = got.astype(np.float64)
    ref, S = _rec_ref(y, b, a, ssm_a.astype(np.float64), dt.astype(np.float64),
                      np.zeros_like(S0, np.float64) if pos == 0 else S0.astype(np.float64), hk, hv)
    # float32 sums of 128 terms per step, the state carried over T steps
    scale = np.abs(ref).max() + 1e-3
    assert np.abs(got - ref).max() <= 1e-5 * scale * np.sqrt(t + 1), np.abs(got - ref).max() / scale
    s_got = st.numpy().reshape(hv, 128, 128).transpose(0, 2, 1).astype(np.float64)
    assert np.abs(s_got - S).max() <= 1e-5 * (np.abs(S).max() + 1e-3) * np.sqrt(t + 1)


@pytest.mark.parametrize("rows,heads", [(1, 48), (7, 48), (130, 48), (3, 1)])
def test_gdn_gated_norm(rows, heads):
    r = rng(rows + heads)
    o = _f32(r, rows, heads * 128, scale=0.3)
    z = h16(r, rows, heads * 128, scale=2)
    w = _f32(r, 128, scale=0.3, mean=0.9)
    od = t64(o).reshape(rows, heads, 128)
    zd = t64(z).reshape(rows, heads, 128)
    ref = (od / torch.sqrt((od * od).mean(-1, keepdim=True) + 1e-6) * t64(w) * zd * torch.sigmoid(zd)).reshape(rows, -1)
    check_f16(F.gdn_gated_norm_f16_gpu(G(o), G(z), G(w), 1e-6), ref, extra=2.0 ** -19 * np.abs(ref.numpy()),
              what="gdn_gated_norm")


@pytest.mark.parametrize("shape", [(1, 1), (3, 6144), (130, 6144), (7, 33)])
def test_sigmoid_mul(shape):
    r = rng(sum(shape))
    x, g = h16(r, *shape, scale=2), h16(r, *shape, scale=4)
    ref = t64(x) * torch.sigmoid(t64(g))
    check_f16(F.sigmoid_mul_f16_gpu(G(x), G(g)), ref, extra=2.0 ** -20 * np.abs(ref.numpy()), what="sigmoid_mul")


@pytest.mark.parametrize("v", ["4", "8"])
@pytest.mark.parametrize("shape", [(1, 6144), (171, 6144), (3, 12), (7, 33)])  # 171 x 6144 >= 2^20: vector path
def test_sigmoid_mul_vec(shape, v):
    """q38.sigmoid_mul_v 4 / 8: bit-identical to the one-element-per-thread kernel (sizes it cannot tile fall back)."""
    import lokinfer as lk
    r = rng(sum(shape) + int(v))
    x, g = h16(r, *shape, scale=2), h16(r, *shape, scale=8)

    def fn(x_, g_):
        return lk.ops.to_cpu(F.sigmoid_mul_f16_gpu(lk.ops.to_gpu(x_), lk.ops.to_gpu(g_)))
    want = _compiled(fn, [x, g], {"q38.sigmoid_mul_v": "1"})
    got = _compiled(fn, [x, g], {"q38.sigmoid_mul_v": v})
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))


@pytest.mark.parametrize("t,hk,hv,pos", [(1, 16, 48, 0), (1, 16, 48, 9), (1, 2, 6, 3), (2, 16, 48, 5), (5, 2, 6, 0),
                                         (40, 16, 48, 0), (17, 2, 6, 11)])
@pytest.mark.parametrize("dec", ["0", "ring", "ring3"])
def test_gdn_core_opt(t, hk, hv, pos, dec):
    """gdn_core_opt (one op: conv -> v3 scan -> gated norm; T = 1 fused in two dispatches, or one on the ring conv
    state) vs the basic ops' chain on copies of the same states: out, conv state, ssm state."""
    import lokinfer as lk
    r = rng(t * 7 + hv + pos + len(dec))
    c = (2 * hk + hv) * 128
    x = h16(r, t, c, scale=2)
    cw = _f32(r, c, 4, scale=0.3)
    cs0 = h16(r, 3, c)
    # ring: input row q (position q) in slot q % 4 = the linear history's row i (position pos - 3 + i); the 4th slot and
    # slots of negative positions hold junk the kernels must ignore
    csr = h16(r, 4, c)
    for i in range(3):
        if pos - 3 + i >= 0:
            csr[(pos - 3 + i) % 4] = cs0[i]
    cs1 = csr if dec == "ring" else cs0
    b, a = h16(r, t, hv, scale=2), h16(r, t, hv, scale=2)
    ssm_a = -np.abs(_f32(r, hv, scale=0.1)) - 0.004
    dt = _f32(r, hv, scale=1.0)
    ss0 = _f32(r, hv * 128, 128, scale=0.05)
    z = h16(r, t, hv * 128, scale=2)
    nw = _f32(r, 128, scale=0.5, mean=1.0)
    ins = [x, cw, b, a, ssm_a, dt, z, nw, np.array([pos], np.int64)]
    dt_ = {np.float16: lk.f16, np.float32: lk.f32, np.int64: lk.i64}
    types = [lk.TensorType(dt_[v.dtype.type], list(v.shape)) for v in ins] + \
        [lk.MutableType(dt_[v.dtype.type], list(v.shape)) for v in (cs1, ss0, cs0, ss0)]

    def fn(x_, cw_, b_, a_, A_, dt__, z_, nw_, p_, cs1, ss1, cs2, ss2):
        g = lk.ops.to_gpu
        o1 = F.gdn_core_opt_f16_gpu(g(x_), g(cw_), cs1, g(b_), g(a_), g(A_), g(dt__), ss1, g(z_), g(nw_), p_, hk=hk)
        y = F.gdn_conv_f16_gpu(g(x_), g(cw_), cs2, p_)
        o2 = F.gdn_gated_norm_f16_gpu(F.gdn_rec_f16_gpu(y, g(b_), g(a_), g(A_), g(dt__), ss2, p_, hk=hk), g(z_), g(nw_))
        return lk.ops.to_cpu(o1), lk.ops.to_cpu(o2)
    if dec == "ring" and pos in (1, 2):
        pytest.skip("the linear basic state holds history rows at negative positions; the ring reads them as zero")
    muts = [G(cs1), G(ss0), G(cs0), G(ss0)]
    cf = lk.compile(fn, input_types=types, options={"q38.gdn_dec": dec[:4] if dec != "0" else "0"})
    o1, o2 = cf(*[lk.from_numpy(v) for v in ins], *muts)
    o1, o2 = o1.numpy().astype(np.float64), o2.numpy().astype(np.float64)
    # the same math in other float summation orders. The conv output y is rounded to f16: a value on a rounding
    # boundary can land one ulp apart in two kernels (seen: one v of 6144 at T 1 -> that state row's delta moves by
    # ulp(v) beta), so: >= 99 % of the rows at float-rounding distance, every row within a loose bound
    tol = 4 * np.spacing(np.abs(o2).astype(np.float16)).astype(np.float64) + 1e-4 * (np.abs(o2).max() + 1e-3)
    ok = np.abs(o1 - o2) <= tol
    assert ok.mean() >= 0.99 and np.abs(o1 - o2).max() <= 0.05 * (np.abs(o2).max() + 1e-3), \
        f"out: {np.sum(~ok)} differ, worst {np.max(np.abs(o1 - o2) / tol):.2f}"
    if dec == "ring":
        ring, lin = muts[0].numpy(), muts[2].numpy()
        for i in range(3):  # the linear row i = position pos + t - 3 + i
            q = pos + t - 3 + i
            if q >= 0:
                np.testing.assert_array_equal(ring[q % 4], lin[i])
    else:
        np.testing.assert_array_equal(muts[0].numpy(), muts[2].numpy())
    s1, s2 = muts[1].numpy().astype(np.float64), muts[3].numpy().astype(np.float64)
    d, sc = np.abs(s1 - s2), np.abs(s2).max() + 1e-3
    rows_ok = (d <= 1e-5 * sc * np.sqrt(t + 1)).all(axis=1)
    assert rows_ok.mean() >= 0.99 and d.max() <= 2e-3 * sc * np.sqrt(t + 1), (np.sum(~rows_ok), d.max(), sc)


@pytest.mark.parametrize("t,pos", [(1, 0), (1, 9), (5, 0), (40, 3)])
@pytest.mark.parametrize("dec", ["0", "ring"])
def test_gdn_core_opt_packed_ba(t, pos, dec):
    """gdn_core_opt with the packed [beta | alpha] projection f16[T, 2 HV] passed as b and a (the model's one N = 96
    GEMM) == the same op on separate b, a f16[T, HV]: bit-identical out and states."""
    import lokinfer as lk
    hk, hv = 16, 48
    r = rng(t * 11 + pos + len(dec))
    c = (2 * hk + hv) * 128
    x, cw = h16(r, t, c, scale=2), _f32(r, c, 4, scale=0.3)
    cs = h16(r, 4 if dec == "ring" else 3, c)
    ba = h16(r, t, 2 * hv, scale=2)
    b, a = np.ascontiguousarray(ba[:, :hv]), np.ascontiguousarray(ba[:, hv:])
    ssm_a, dt = -np.abs(_f32(r, hv, scale=0.1)) - 0.004, _f32(r, hv, scale=1.0)
    ss = _f32(r, hv * 128, 128, scale=0.05)
    z, nw = h16(r, t, hv * 128, scale=2), _f32(r, 128, scale=0.5, mean=1.0)
    ins = [x, cw, ba, b, a, ssm_a, dt, z, nw, np.array([pos], np.int64)]
    dt_ = {np.float16: lk.f16, np.float32: lk.f32, np.int64: lk.i64}
    types = [lk.TensorType(dt_[v.dtype.type], list(v.shape)) for v in ins] + \
        [lk.MutableType(dt_[v.dtype.type], list(v.shape)) for v in (cs, ss, cs, ss)]

    def fn(x_, cw_, ba_, b_, a_, A_, dt__, z_, nw_, p_, cs1, ss1, cs2, ss2):
        g = lk.ops.to_gpu
        gba = g(ba_)
        o1 = F.gdn_core_opt_f16_gpu(g(x_), g(cw_), cs1, gba, gba, g(A_), g(dt__), ss1, g(z_), g(nw_), p_, hk=hk)
        o2 = F.gdn_core_opt_f16_gpu(g(x_), g(cw_), cs2, g(b_), g(a_), g(A_), g(dt__), ss2, g(z_), g(nw_), p_, hk=hk)
        return lk.ops.to_cpu(o1), lk.ops.to_cpu(o2)
    muts = [G(cs), G(ss), G(cs), G(ss)]
    cf = lk.compile(fn, input_types=types, options={"q38.gdn_dec": dec})
    o1, o2 = cf(*[lk.from_numpy(v) for v in ins], *muts)
    assert np.array_equal(o1.numpy().view(np.uint16), o2.numpy().view(np.uint16))
    np.testing.assert_array_equal(muts[0].numpy(), muts[2].numpy())
    np.testing.assert_array_equal(muts[1].numpy(), muts[3].numpy())
