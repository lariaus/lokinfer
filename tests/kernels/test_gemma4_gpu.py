"""Gemma 4 basic GPU ops (the 31B QAT Q4_0 GGUF port, docs/impl-notes/gemma4-31b-port-plan.md G4.7): dequant_q40,
gelu_tanh_mul, scale, softcap, rmsnorm_g4, attention_g4 vs float64 references; tolerances as test_f16_basic_gpu.py
(one f16 rounding of the exact result + an op-specific float32 term). Real model shapes (head dims 256 / 512, GQA 2 / 8,
window 1024, widths 5376 / 21504) + odd sizes + window / chunk boundaries."""
import numpy as np
import pytest
import torch

from lokinfer.ops import f16_gpu as F
from test_f16_basic_gpu import G, P, U, _attn_extra, check_f16, h16, rng, t64



def _q40(r, n, k):
    q = r.integers(0, 16, size=(n, k), dtype=np.uint8)
    d = (r.standard_normal((n, k // 32)) * 0.01).astype(np.float16)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
    return q, d, packed


@pytest.mark.parametrize("n,k", [(8, 32), (5, 96), (64, 5376), (3, 21504), (300, 64)])
@pytest.mark.parametrize("transpose", [False, True])
def test_dequant_q40(n, k, transpose):
    r = rng(n * 7 + k)
    q, d, packed = _q40(r, n, k)
    ref = (q.astype(np.float64) - 8).reshape(n, k // 32, 32) * d.astype(np.float64)[:, :, None]
    ref = ref.reshape(n, k).astype(np.float16)  # exact product, one rounding
    got = F.dequant_q40_f16_gpu(G(packed), G(d), transpose=transpose).numpy()
    np.testing.assert_array_equal(got, ref.T if transpose else ref)


@pytest.mark.parametrize("shape", [(1, 1), (3, 21504), (7, 33), (64, 5376)])
def test_gelu_tanh_mul(shape):
    r = rng(sum(shape))
    g, u = h16(r, *shape, scale=3), h16(r, *shape)
    ref = torch.nn.functional.gelu(t64(g), approximate="tanh") * t64(u)
    check_f16(F.gelu_tanh_mul_f16_gpu(G(g), G(u)), ref, extra=2.0 ** -19 * np.abs(ref.numpy()) + 2.0 ** -24,
              what="gelu_tanh_mul")


@pytest.mark.parametrize("s", [73.32121, 0.0986328125, 1.0])
def test_scale(s):
    x = h16(rng(3), 17, 5376, scale=4)
    ref = t64(x) * np.float64(np.float32(s))
    check_f16(F.scale_f16_gpu(G(x), s), ref, extra=2.0 ** -22 * np.abs(ref.numpy()), what="scale")


def test_softcap():
    x = (rng(4).standard_normal((2, 262144)) * 40).astype(np.float32)
    got = F.softcap_f32_gpu(G(x), 30.0).numpy().astype(np.float64)
    ref = 30.0 * np.tanh(x.astype(np.float64) / 30.0)
    assert np.abs(got - ref).max() <= 2.0 ** -20 * 30, np.abs(got - ref).max()


@pytest.mark.parametrize("rows,c,w", [(1, 5376, 5376), (7, 5376, 5376), (3, 8192, 256), (2, 16384, 512),
                                      (5, 2048, 512), (1, 96, 32), (33, 100, 100)])
def test_rmsnorm_g4(rows, c, w):
    r = rng(rows + c + w)
    x, g = h16(r, rows, c, scale=3), h16(r, w, scale=2, mean=1)
    xd = t64(x).reshape(rows, c // w, w)
    ref = (xd / torch.sqrt((xd * xd).mean(-1, keepdim=True) + 1e-6) * t64(g)).reshape(rows, c)
    check_f16(F.rmsnorm_g4_f16_gpu(G(x), G(g), 1e-6), ref, extra=2.0 ** -20 * np.abs(ref.numpy()), what="rmsnorm_g4")


def _ref(q, kc, vc, pos, q_heads, kv_heads, window, scale):
    t, cq = q.shape
    hd = cq // q_heads
    keys = pos + t
    kd = t64(kc[:keys]).reshape(keys, kv_heads, hd)
    vd = t64(vc[:keys]).reshape(keys, kv_heads, hd)
    qd = t64(q).reshape(t, q_heads, hd)
    qp = (pos + torch.arange(t))[:, None]
    kp = torch.arange(keys)[None, :]
    mask = (kp > qp) | ((kp <= qp - window) if window else torch.zeros_like(kp > qp))
    out = torch.empty(t, q_heads, hd, dtype=torch.float64)
    for h in range(q_heads):
        gi = h // (q_heads // kv_heads)
        sc = (qd[:, h] @ kd[:, gi].T) * np.float64(np.float32(scale))
        sc[mask] = -torch.inf
        out[:, h] = torch.softmax(sc, -1) @ vd[:, gi]
    return out.reshape(t, cq)


@pytest.mark.parametrize("cap,pos,t,q_heads,kv_heads,hd,window", [
    (64, 0, 1, 32, 16, 256, 1024), (64, 0, 37, 32, 16, 256, 1024), (64, 0, 37, 32, 4, 512, 0),
    (2200, 0, 2100, 32, 16, 256, 1024),  # the long golden's prefill: crosses the window
    (2200, 2099, 1, 32, 16, 256, 1024), (2200, 2099, 1, 32, 4, 512, 0),  # decode past the window / global
    (5000, 1023, 1, 8, 4, 256, 1024), (5000, 1024, 1, 8, 4, 256, 1024), (5000, 1025, 1, 8, 4, 256, 1024),  # edge
    (5000, 3000, 300, 8, 4, 256, 1024), (5000, 3000, 300, 8, 1, 512, 0),
    (40, 5, 3, 4, 1, 32, 2), (17, 16, 1, 6, 3, 96, 5),  # odd: MQA hd 32 window 2, hd 96
])
def test_attention_g4(cap, pos, t, q_heads, kv_heads, hd, window):
    r = rng(cap + pos + t + hd)
    q = h16(r, t, q_heads * hd, scale=0.15)  # QK-normed rows (|q|, |k| ~ sqrt(hd)) at scale 1: logits ~ N(0, 2)
    kc = np.full((cap, kv_heads * hd), np.nan, np.float16)
    vc = np.full((cap, kv_heads * hd), np.nan, np.float16)
    kc[:pos + t], vc[:pos + t] = h16(r, pos + t, kv_heads * hd, scale=0.6), h16(r, pos + t, kv_heads * hd)
    if window:  # rows outside every query's window: never read
        lo = max(0, pos - window + 1)
        kc[:lo] = np.nan
        vc[:lo] = np.nan
    got = F.attention_g4_f16_gpu(G(q), G(kc), G(vc), P(pos), q_heads=q_heads, kv_heads=kv_heads, window=window,
                                 scale=1.0)
    keys = min(pos + t, window) if window else pos + t
    check_f16(got, _ref(np.nan_to_num(q), np.nan_to_num(kc), np.nan_to_num(vc), pos, q_heads, kv_heads, window, 1.0),
              extra=4 * _attn_extra(vc[max(0, pos - window + 1) if window else 0:pos + t], keys), what="attention_g4")


def test_attention_g4_rejects_overflow():
    r = rng(5)
    q, kc = h16(r, 4, 512), h16(r, 16, 256)
    with pytest.raises(RuntimeError, match="exceeds the cache"):
        F.attention_g4_f16_gpu(G(q), G(kc), G(kc), P(13), q_heads=2, kv_heads=1, window=0)


@pytest.mark.parametrize("t,pos,hd,qh,kvh,has_v", [(1, 0, 256, 32, 16, True), (1, 1500, 512, 32, 4, False),
                                                   (7, 100, 256, 32, 16, True), (33, 1000, 512, 32, 4, False),
                                                   (3, 5, 64, 4, 2, True), (300, 0, 256, 8, 2, True)])
def test_qkv_norm_rope_kv_g4(t, pos, hd, qh, kvh, has_v):
    """= rmsnorm_g4 (q, k with gains; v without) + rope_tab + kv_write (one graph, persistent caches): the same
    roundings; only the per-head sum of squares runs in another order, so rare 1-ulp flips of y (<= 2 ulp out)."""
    import lokinfer as lk
    r = rng(t + pos + hd)
    w = kvh * hd
    qkv = h16(r, t, qh * hd + w * (2 if has_v else 1), scale=3)
    qkv[0, :hd] *= np.float16(0.01)  # a head of a very different scale
    qg, kg = h16(r, hd, scale=0.5, mean=1), h16(r, hd, scale=0.5, mean=1)
    inv = (1e4 ** (-np.arange(hd // 2) * 2 / hd)).astype(np.float32)
    if hd == 512:
        inv[64:] = 0  # the proportional table
    cap = pos + t + 3
    q, k = qkv[:, :qh * hd], qkv[:, qh * hd:qh * hd + w]
    v = np.ascontiguousarray(qkv[:, qh * hd + w:] if has_v else k)
    q, k = np.ascontiguousarray(q), np.ascontiguousarray(k)
    ones = np.ones(hd, np.float16)

    def fn(qkv_, q_, k_, v_, qg_, kg_, inv_, ones_, p_):
        kc_o, vc_o, kc_r, vc_r = (lk.persistent_buffer(lk.f16, [cap, w], device="gpu") for _ in range(4))
        g = lambda a: lk.ops.to_gpu(a)
        qo = F.qkv_norm_rope_kv_g4_f16_gpu(g(qkv_), g(qg_), g(kg_), g(inv_), p_, kc_o, vc_o, q_heads=qh, kv_heads=kvh)
        qr = F.rope_tab_f16_gpu(F.rmsnorm_g4_f16_gpu(g(q_), g(qg_), 1e-6), p_, g(inv_))
        kr = F.rope_tab_f16_gpu(F.rmsnorm_g4_f16_gpu(g(k_), g(kg_), 1e-6), p_, g(inv_))
        F.kv_write_f16_gpu(kc_r, vc_r, kr, F.rmsnorm_g4_f16_gpu(g(v_), g(ones_), 1e-6), p_)
        rows = lk.ops.to_gpu(lk.ops.arange_offset_i64_cpu(p_, t))
        return tuple(lk.ops.to_cpu(x) for x in (qo, qr) + tuple(F.embedding_f16_gpu(rows, c) for c in (kc_o, kc_r, vc_o, vc_r)))
    args = [qkv, q, k, v, qg, kg, inv, ones, np.array([pos], np.int64)]
    T = lambda a: lk.TensorType({np.float16: lk.f16, np.float32: lk.f32, np.int64: lk.i64}[a.dtype.type], list(a.shape))
    out = [o.numpy() for o in lk.compile(fn, input_types=[T(a) for a in args])(*args)]
    for (a, b), what in zip(((out[0], out[1]), (out[2], out[3]), (out[4], out[5])), ("q", "kc", "vc")):
        a64, b64 = a.astype(np.float64), b.astype(np.float64)
        # a 1-ulp flip of y0 or y1 moves y0 c - y1 s by <= 2^-11 (|y0| + |y1|) ~ 2^-11 (|out| + |partner out|)
        h = b64.reshape(b64.shape[0], -1, 2, hd // 2)
        pair = (np.abs(h) + np.abs(h[:, :, ::-1])).reshape(b64.shape)
        d = np.abs(a64 - b64)
        tol = np.spacing(np.abs(b).astype(np.float16)).astype(np.float64) + 2.0 ** -10 * pair
        assert (d <= tol).all() and (d > 0).mean() < 0.01, f"{what}: {np.sum(d > 0)} differ, worst {np.max(d / tol):.2f} tol"


@pytest.mark.parametrize("rows,c,s", [(1, 5376, 1.0), (1, 5376, 0.0986), (37, 5376, 0.5), (3, 100, 1.0)])
def test_postnorm_add_g4(rows, c, s):
    r = rng(rows + c)
    x, res, g = h16(r, rows, c, scale=40), h16(r, rows, c, scale=5), h16(r, c, scale=0.5, mean=1)
    got = F.postnorm_add_g4_f16_gpu(G(x), G(g), G(res), 1e-6, s).numpy()
    want = F.add_f16_gpu(G(res), F.rmsnorm_g4_f16_gpu(G(x), G(g), 1e-6))
    if s != 1.0:
        want = F.scale_f16_gpu(want, s)
    want = want.numpy()
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16)), f"{np.sum(got != want)} differ"


@pytest.mark.parametrize("rows,c,s", [(1, 5376, 1.0), (3, 5376, 0.37), (17, 4096, 1.0), (2, 64, 2.5)])
def test_postnorm_add_rms_g4(rows, c, s):
    """(h, y) bit-identical to postnorm_add_g4 then rmsnorm_g4(h, g2)."""
    r = rng(rows + c + 7)
    x, res = h16(r, rows, c, scale=40), h16(r, rows, c, scale=5)
    g, g2 = h16(r, c, scale=0.5, mean=1), h16(r, c, scale=0.5, mean=1)
    h, y = F.postnorm_add_rms_g4_f16_gpu(G(x), G(g), G(res), G(g2), 1e-6, s)
    hw = F.postnorm_add_g4_f16_gpu(G(x), G(g), G(res), 1e-6, s)
    yw = F.rmsnorm_g4_f16_gpu(hw, G(g2), 1e-6).numpy()
    hw = hw.numpy()
    h, y = h.numpy(), y.numpy()
    assert np.array_equal(h.view(np.uint16), hw.view(np.uint16)), f"h: {np.sum(h != hw)} differ"
    assert np.array_equal(y.view(np.uint16), yw.view(np.uint16)), f"y: {np.sum(y != yw)} differ"


@pytest.mark.parametrize("t,pos,hd,qh,kvh,window,ring_cap", [
    (1, 0, 256, 4, 2, 1024, 0), (1, 1500, 256, 32, 16, 1024, 0), (1, 1023, 256, 4, 2, 1024, 0),
    (1, 1024, 256, 4, 2, 1024, 0), (1, 5000, 512, 16, 2, 0, 0), (1, 127, 512, 8, 1, 0, 0),
    (5, 2040, 256, 4, 2, 1024, 0), (40, 700, 512, 8, 1, 0, 0), (17, 300, 256, 4, 2, 1024, 0),
    (1, 5000, 256, 4, 2, 1024, 2048), (1, 1030, 256, 4, 2, 1024, 1040), (16, 3000, 256, 4, 2, 1024, 1040),
    (3, 10, 256, 4, 2, 1024, 2048),
    # >= 8 rows: the flash prefill kernel (ring caps a multiple of its key block)
    (100, 0, 256, 32, 16, 1024, 0), (200, 1900, 256, 4, 2, 1024, 0), (300, 0, 512, 32, 4, 0, 0),
    (33, 1500, 512, 16, 2, 0, 0), (8, 7, 512, 8, 1, 0, 0), (64, 3000, 256, 4, 2, 1024, 2048),
    (1024, 1500, 256, 4, 2, 1024, 2048), (1025, 0, 256, 4, 2, 1024, 2048), (30, 2000, 256, 4, 2, 1024, 1056),
    # g4.pf_blocked256 (LOKINFER_G4_PF_BLOCKED256 = 64 in the env): window edges inside tiles, ring rows not wrapping
    (1024, 1024, 256, 4, 2, 1024, 2048), (512, 700, 256, 4, 2, 1024, 0), (2048, 0, 256, 4, 2, 1024, 2048)])
def test_attention_g4_dec(t, pos, hd, qh, kvh, window, ring_cap):
    """vs the float64 reference (linear caches); ring: the same sequence rows stored at row j % cap."""
    r = rng(t + pos + hd + ring_cap)
    q = h16(r, t, qh * hd)
    kc, vc = h16(r, pos + t, kvh * hd), h16(r, pos + t, kvh * hd)
    if ring_cap:
        kr, vr = np.full((ring_cap, kvh * hd), np.nan, np.float16), np.full((ring_cap, kvh * hd), np.nan, np.float16)
        lo = max(0, pos - window + 1)  # rows older than the window are overwritten in a ring
        for j in range(lo, pos + t):
            kr[j % ring_cap], vr[j % ring_cap] = kc[j], vc[j]
        got = F.attention_g4_dec_f16_gpu(G(q), G(kr), G(vr), P(pos), q_heads=qh, kv_heads=kvh, window=window,
                                         ring=True)
    else:
        got = F.attention_g4_dec_f16_gpu(G(q), G(kc), G(vc), P(pos), q_heads=qh, kv_heads=kvh, window=window)
    keys = min(pos + t, window) if window else pos + t
    check_f16(got, _ref(q, kc, vc, pos, qh, kvh, window, 1.0),
              extra=4 * _attn_extra(vc[max(0, pos - window + 1) if window else 0:pos + t], keys),
              what="attention_g4_dec")


@pytest.mark.parametrize("var", range(7))
@pytest.mark.parametrize("t,pos,splits", [(1, 0, 15), (1, 127, 15), (1, 1023, 15), (1, 4097, 15), (1, 300, 1),
                                          (3, 900, 15), (16, 40, 15), (17, 500, 15), (40, 2000, 4)])
def test_attention_g4_dec_g6(var, t, pos, splits):
    _g6_case(var, t, pos, splits, {"g4.pf6_min_rows": "0"})


@pytest.mark.parametrize("bk", ["16", "32", "16:0", "16:1", "32:0"])
@pytest.mark.parametrize("t,pos", [(8, 0), (9, 5), (16, 40), (17, 500), (40, 2000), (64, 0), (100, 37), (513, 1000)])
def test_attention_g4_pf_g6(bk, t, pos):
    """hd 256 G 6 flash prefill (packed (row, head) matrix rows: threadgroups straddle query rows); bk "16:ML" picks the
    fragment-load variant (g4.pf6_ml: default 1, 0 = simdgroup_load, kp = pair-interleaved K)."""
    bk, _, ml = bk.partition(":")
    _g6_case(3, t, pos, 15, {"g4.pf6_bk": bk, "g4.pf6_min_rows": "8", "g4.pf6_bk32_min_rows": "0" if ml else "64",
                             **({"g4.pf6_ml": ml} if ml else {})})


@pytest.mark.parametrize("ml,bk32", [("0", "0"), ("1", "0"), ("kp", "0"), ("kp", "8"), ("kp:2", "0"), ("kp:4", "0"),
                                     ("kp:7", "0")])
@pytest.mark.parametrize("t,pos,cap", [(8, 0, 0), (100, 37, 0), (128, 0, 0), (513, 1000, 0), (64, 3000, 2048),
                                       (1024, 1500, 2048), (30, 2000, 1056), (16, 2000, 1040), (2048, 0, 2048), (51, 1180, 0), (51, 1180, 1088)])
def test_attention_g4_pf_g2(ml, bk32, t, pos, cap):
    """hd 256 G 2 (Gemma 4 sliding: window 1024) flash prefill on every fragment-load variant (g4.pf_ml256) and the bk 32
    kp kernel (g4.pf_bk32_min_rows256; ring caps not a multiple of 32 keep bk 16); the blocked path off."""
    import lokinfer as lk
    qh, kvh, hd, window = 4, 2, 256, 1024
    r = rng(t + pos + cap + 3)
    q = h16(r, t, qh * hd)
    kc, vc = h16(r, pos + t, kvh * hd), h16(r, pos + t, kvh * hd)
    if cap:
        kr, vr = np.full((cap, kvh * hd), np.nan, np.float16), np.full((cap, kvh * hd), np.nan, np.float16)
        for j in range(max(0, pos - window + 1), pos + t):
            kr[j % cap], vr[j % cap] = kc[j], vc[j]
    else:
        kr, vr = kc, vc
    T = lambda a: lk.TensorType({np.float16: lk.f16, np.int64: lk.i64}[a.dtype.type], list(a.shape))
    args = [q, kr, vr, np.array([pos], np.int64)]

    def fn(q_, k_, v_, p_):
        g = lambda a: lk.ops.to_gpu(a)
        return lk.ops.to_cpu(F.attention_g4_dec_f16_gpu(g(q_), g(k_), g(v_), p_, q_heads=qh, kv_heads=kvh,
                                                        window=window, ring=bool(cap)))
    ml, _, spl = ml.partition(":")  # kp:S = S key splits + the combine (g4.pf_splits256)
    opts = {"g4.pf_ml256": ml, "g4.pf_bk32_min_rows256": bk32, "g4.pf_blocked256": "0", "g4.pf_min_rows": "8",
            "g4.pf_splits256": f"{spl},100000" if spl else "0"}
    got = lk.compile(fn, input_types=[T(a) for a in args], options=opts)(*[lk.from_numpy(a) for a in args]).numpy()
    keys = min(pos + t, window)
    check_f16(torch.from_numpy(got.astype(np.float32)), _ref(q, kc, vc, pos, qh, kvh, window, 1.0),
              extra=4 * _attn_extra(vc[max(0, pos - window + 1):pos + t], keys), what=f"attention_g4 pf g2 {ml} {bk32}")


@pytest.mark.parametrize("pv,overlap,chunk", [("64", "0", "256"), ("t256", "0", "256"), ("t256", "2", "256"),
                                               ("t256", "1", "1"), ("t256", "2", "1"), ("64", "2", "1")])
@pytest.mark.parametrize("t,pos", [(48, 0), (100, 1200), (600, 0), (300, 1700)])
def test_attention_g4_pf_blocked512(pv, overlap, chunk, t, pos):
    """hd 512 G 8 (Gemma 4 26B global layers) on the blocked score + P V path (lk_g4_gqk_hm + lk_g4_gpv / lk_g4_gpv8),
    every P V kernel (g4.pf_bq_bn_long from key 1), overlap mode (g4.pf_bq_overlap) and multi-chunk scratch (1 MB
    chunks). The default attention cases stay below its 512-row threshold (2026-12-19: no kernel test reached it)."""
    import lokinfer as lk
    qh, kvh, hd = 16, 2, 512
    r = rng(t + pos + 5)
    q = h16(r, t, qh * hd, scale=0.15)
    kc, vc = h16(r, pos + t, kvh * hd, scale=0.6), h16(r, pos + t, kvh * hd)
    T = lambda a: lk.TensorType({np.float16: lk.f16, np.int64: lk.i64}[a.dtype.type], list(a.shape))
    args = [q, kc, vc, np.array([pos], np.int64)]

    def fn(q_, k_, v_, p_):
        g = lambda a: lk.ops.to_gpu(a)
        return lk.ops.to_cpu(F.attention_g4_dec_f16_gpu(g(q_), g(k_), g(v_), p_, q_heads=qh, kv_heads=kvh))
    opts = {"g4.pf_blocked512": "48", "g4.pf_bq_bn": pv, "g4.pf_bq_bn_long": pv, "g4.pf_bq_long_keys": "1",
            "g4.pf_bq_overlap": overlap, "g4.pf_bq_chunk_mb": chunk}
    got = lk.compile(fn, input_types=[T(a) for a in args], options=opts)(*[lk.from_numpy(a) for a in args]).numpy()
    check_f16(torch.from_numpy(got.astype(np.float32)), _ref(q, kc, vc, pos, qh, kvh, 0, 1.0),
              extra=4 * _attn_extra(vc, pos + t), what=f"attention_g4 blocked512 {pv} {overlap} {chunk}")


def _ref_f16_plain(q, kc, vc, pos, q_heads, kv_heads):
    """A plain fp16 causal attention (FlashAttention-2's test baseline, attention_ref upcast=False): fp16 scores,
    softmax rounded to fp16, fp16 P V."""
    t, cq = q.shape
    hd = cq // q_heads
    keys = pos + t
    kd = torch.from_numpy(kc[:keys]).reshape(keys, kv_heads, hd)
    vd = torch.from_numpy(vc[:keys]).reshape(keys, kv_heads, hd)
    qd = torch.from_numpy(q).reshape(t, q_heads, hd)
    mask = torch.arange(keys)[None, :] > (pos + torch.arange(t))[:, None]
    out = torch.empty(t, q_heads, hd, dtype=torch.float16)
    for h in range(q_heads):
        gi = h // (q_heads // kv_heads)
        sc = qd[:, h] @ kd[:, gi].T
        sc[mask] = -torch.inf
        out[:, h] = torch.softmax(sc.float(), -1).to(torch.float16) @ vd[:, gi]
    return out.reshape(t, cq)


@pytest.mark.parametrize("pv,overlap,chunk", [("h128", "2", "256"), ("h128", "1", "1"), ("h128", "0", "1"),
                                               ("h128:e16", "2", "256"), ("h128:e16", "0", "1")])
@pytest.mark.parametrize("t,pos", [(48, 0), (100, 1200), (600, 0), (300, 1700)])
def test_attention_g4_pf_blocked512_half(pv, overlap, chunk, t, pos):
    """The half-P P V kernels (lk_g4_gpv_h128, g4.pf_bq_bn_long h128; :e16 = half E scratch, g4.pf_bq_e16) on FlashAttention-2's accuracy bar: max error
    vs float64 <= 2 x the max error of a plain fp16 implementation (fp16 scores / P / P V), + one fp16 ulp of the
    output (FlashAttention-3's absolute floor). Half P fails the stricter float-P bound of the other attention tests."""
    import lokinfer as lk
    qh, kvh, hd = 16, 2, 512
    r = rng(t + pos + 5)
    q = h16(r, t, qh * hd, scale=0.15)
    kc, vc = h16(r, pos + t, kvh * hd, scale=0.6), h16(r, pos + t, kvh * hd)
    T = lambda a: lk.TensorType({np.float16: lk.f16, np.int64: lk.i64}[a.dtype.type], list(a.shape))
    args = [q, kc, vc, np.array([pos], np.int64)]

    def fn(q_, k_, v_, p_):
        g = lambda a: lk.ops.to_gpu(a)
        return lk.ops.to_cpu(F.attention_g4_dec_f16_gpu(g(q_), g(k_), g(v_), p_, q_heads=qh, kv_heads=kvh))
    pv, _, e16 = pv.partition(":")
    opts = {"g4.pf_blocked512": "48", "g4.pf_bq_bn": pv, "g4.pf_bq_bn_long": pv, "g4.pf_bq_long_keys": "1",
            "g4.pf_bq_overlap": overlap, "g4.pf_bq_chunk_mb": chunk, "g4.pf_bq_e16": "1" if e16 else "0"}
    got = lk.compile(fn, input_types=[T(a) for a in args], options=opts)(*[lk.from_numpy(a) for a in args]).numpy()
    ref = _ref(q, kc, vc, pos, qh, kvh, 0, 1.0).numpy()
    plain = _ref_f16_plain(q, kc, vc, pos, qh, kvh).numpy().astype(np.float64)
    err = np.abs(got.astype(np.float64) - ref).max()
    base = np.abs(plain - ref).max()
    ulp = np.spacing(np.abs(ref).max().astype(np.float16)).astype(np.float64)
    assert np.isfinite(got).all() and err <= 2 * base + ulp, f"{pv}: err {err:.3g} vs plain fp16 {base:.3g}"


def _g6_case(var, t, pos, splits, extra):
    """hd 256, G 6 (Qwen3.8 27B: 24 q / 4 kv heads, scale 1/16) on every g4.dec_g6 variant; one split = the
    direct-write path."""
    import lokinfer as lk
    qh, kvh, hd = 24, 4, 256
    r = rng(t + pos + var)
    q = h16(r, t, qh * hd)
    kc, vc = h16(r, pos + t, kvh * hd), h16(r, pos + t, kvh * hd)
    T = lambda a: lk.TensorType({np.float16: lk.f16, np.int64: lk.i64}[a.dtype.type], list(a.shape))
    args = [q, kc, vc, np.array([pos], np.int64)]

    def fn(q_, k_, v_, p_):
        g = lambda a: lk.ops.to_gpu(a)
        return lk.ops.to_cpu(F.attention_g4_dec_f16_gpu(g(q_), g(k_), g(v_), p_, q_heads=qh, kv_heads=kvh,
                                                        scale=1 / 16))
    got = lk.compile(fn, input_types=[T(a) for a in args], options={"g4.dec_g6": f"{var},{splits},0", **extra})(
        *[lk.from_numpy(a) for a in args]).numpy()
    check_f16(torch.from_numpy(got.astype(np.float32)), _ref(q, kc, vc, pos, qh, kvh, 0, 1 / 16),
              extra=4 * _attn_extra(vc, pos + t), what=f"attention_g4_dec g6 var {var}")


@pytest.mark.parametrize("t,pos,hd,qh,kvh,has_v,window,cap,ring", [
    (1, 0, 256, 32, 16, True, 1024, 2048, True), (1, 1500, 256, 32, 16, True, 1024, 2048, True),
    (1, 3000, 256, 4, 2, True, 1024, 2048, True), (1, 1030, 256, 4, 2, True, 1024, 1040, True),
    (1, 127, 512, 32, 4, False, 0, 200, False), (1, 1023, 512, 32, 4, False, 0, 1100, False),
    (1, 4095, 512, 8, 1, False, 0, 4100, False), (1, 16, 512, 8, 1, False, 0, 40, False),
    (3, 100, 256, 4, 2, True, 1024, 2048, True), (20, 300, 512, 8, 1, False, 0, 400, False)])
def test_attention_qkv_g4_dec(t, pos, hd, qh, kvh, has_v, window, cap, ring):
    """qkv_norm_rope_kv_g4(skip_t1) + attention_qkv_g4_dec (T = 1: one fused kernel) = qkv_norm_rope_kv_g4 +
    attention_g4_dec on the same caches: the same roundings, the per-head sums of squares in another order (rare
    1-ulp flips of q / the new K row -> small output differences)."""
    import lokinfer as lk
    r = rng(t + pos + hd + cap)
    w = kvh * hd
    qkv = h16(r, t, qh * hd + w * (2 if has_v else 1), scale=3)
    qg, kg = h16(r, hd, scale=0.5, mean=1), h16(r, hd, scale=0.5, mean=1)
    inv = (1e4 ** (-np.arange(hd // 2) * 2 / hd)).astype(np.float32)
    if hd == 512:
        inv[64:] = 0
    hk, hv = h16(r, cap, w), h16(r, cap, w)  # history: every cache row

    def fn(qkv_, qg_, kg_, inv_, hk_, hv_, z_, p_):
        g = lambda a: lk.ops.to_gpu(a)
        res = []
        for fused in (True, False):
            kc, vc = (lk.persistent_buffer(lk.f16, [cap, w], device="gpu") for _ in range(2))
            F.kv_write_f16_gpu(kc, vc, g(hk_), g(hv_), z_)
            q = F.qkv_norm_rope_kv_g4_f16_gpu(g(qkv_), g(qg_), g(kg_), g(inv_), p_, kc, vc, q_heads=qh, kv_heads=kvh,
                                              ring=ring, skip_t1=fused)
            if fused:
                o = F.attention_qkv_g4_dec_f16_gpu(q, kc, vc, p_, g(qkv_), g(qg_), g(kg_), g(inv_), q_heads=qh,
                                                   kv_heads=kvh, window=window, ring=ring)
            else:
                o = F.attention_g4_dec_f16_gpu(q, kc, vc, p_, q_heads=qh, kv_heads=kvh, window=window, ring=ring)
            rows = lk.ops.to_gpu(lk.ops.arange_offset_i64_cpu(z_, cap))
            res += [lk.ops.to_cpu(o), lk.ops.to_cpu(F.embedding_f16_gpu(rows, kc)),
                    lk.ops.to_cpu(F.embedding_f16_gpu(rows, vc))]
        return tuple(res)
    args = [qkv, qg, kg, inv, hk, hv, np.array([0], np.int64), np.array([pos], np.int64)]
    T = lambda a: lk.TensorType({np.float16: lk.f16, np.float32: lk.f32, np.int64: lk.i64}[a.dtype.type], list(a.shape))
    out = [o.numpy().astype(np.float64) for o in lk.compile(fn, input_types=[T(a) for a in args])(*args)]
    for i, what in enumerate(("out", "kc", "vc")):
        a, b = out[i], out[3 + i]
        d = np.abs(a - b)
        tol = 4 * np.spacing(np.abs(b).astype(np.float16)).astype(np.float64)
        assert (d <= tol).all() and (d > 0).mean() < 0.02, f"{what}: {np.sum(d > 0)} differ, worst {np.max(d / tol):.2f}"


@pytest.mark.parametrize("pos,qh,kvh,splits", [
    (127, 8, 1, "8,15,136,60"), (1023, 32, 4, "512,15,136,60"), (5000, 16, 2, "512,15,136,60"),
    (5000, 16, 2, "8,1,100000,1"), (4095, 32, 4, "8,30,136,30"), (300, 8, 1, "8,7,8,7"), (9, 8, 1, "8,3,8,3"),
    (16383, 8, 1, "512,15,136,60")])
def test_attention_g4_dec_mma(monkeypatch, pos, qh, kvh, splits):
    """g4.dec_mma: the hd 512 one-row MMA decode kernel (8 heads = 8 matrix rows), splits / tails / direct."""
    monkeypatch.setenv("LOKINFER_G4_DEC_MMA", "1")
    monkeypatch.setenv("LOKINFER_G4_DEC_MMA_SPLITS", splits)
    test_attention_g4_dec(1, pos, 512, qh, kvh, 0, 0)


@pytest.mark.parametrize("pos,qh,kvh,cap", [(127, 32, 4, 200), (1023, 32, 4, 1100), (4095, 8, 1, 4100), (16, 8, 1, 40),
                                             (8, 8, 1, 16)])
def test_attention_qkv_g4_dec_mma(monkeypatch, pos, qh, kvh, cap):
    monkeypatch.setenv("LOKINFER_G4_DEC_MMA_SPLITS", "8,15,136,60")
    test_attention_qkv_g4_dec(1, pos, 512, qh, kvh, False, 0, cap, False)


@pytest.mark.parametrize("pos,hd,qh,kvh,window,opts", [
    (1023, 256, 16, 8, 1024, {}), (383, 256, 16, 8, 1024, {}), (1023, 512, 16, 2, 0, {}), (8319, 512, 16, 2, 0, {}),
    (5000, 512, 16, 2, 0, {"g4.dec_mma": "0"}), (300, 512, 8, 1, 0, {"g4.dec_mma_splits": "8,7,8,7"})])
def test_attention_g4_dec_comb_vec_bit_identical(pos, hd, qh, kvh, window, opts):
    """g4.dec_comb_vec: the float4-per-thread split merge == the one-simdgroup merge, bit for bit (decode splits, the
    hd 512 MMA decode)."""
    import lokinfer as lk
    t = 1
    r = rng(pos + hd + qh)
    q = h16(r, t, qh * hd)
    kc, vc = h16(r, pos + t, kvh * hd), h16(r, pos + t, kvh * hd)
    outs = []
    for v in ("0", "1"):
        m = lk.compile(lambda q_, k_, v_, p_: lk.ops.to_cpu(F.attention_g4_dec_f16_gpu(
            lk.ops.to_gpu(q_), lk.ops.to_gpu(k_), lk.ops.to_gpu(v_), p_, q_heads=qh, kv_heads=kvh, window=window)),
            input_types=[lk.TensorType(lk.f16, list(a.shape)) for a in (q, kc, vc)] + [lk.TensorType(lk.i64, [1])],
            options={**opts, "g4.dec_comb_vec": v})
        outs.append(m(*[lk.from_numpy(a) for a in (q, kc, vc)], lk.from_numpy(np.array([pos], np.int64))).numpy())
    np.testing.assert_array_equal(outs[0].view(np.uint16), outs[1].view(np.uint16))
