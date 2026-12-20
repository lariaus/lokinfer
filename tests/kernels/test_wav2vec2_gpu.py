"""wav2vec2 basic GPU ops (the wav2vec2-base-960h CTC port, docs/impl-notes/wav2vec2-port-plan.md W2V.7) vs float64
references: w2v_normalize, w2v_conv1d, w2v_groupnorm_time, w2v_layernorm, w2v_gelu, w2v_gemm_bias, w2v_attention,
w2v_ctc_head. Every activation is f32, weights f16. Tolerances: a float32 dot product of length K errs by at most
~K 2^-24 sum |x_i w_i| (plus the bias add); normalizations / GELU / softmax by a few float32 ulps of the result.
Shapes: the model's (1 / 49 / 1499 frames, 512 / 768 / 3072 channels, conv kernels 10 / 3 / 2 with strides 5 / 2,
the grouped positional conv) + odd sizes."""
import math

import numpy as np
import pytest
import torch

from lokinfer.ops import f16_gpu as F
from test_f16_basic_gpu import G, h16, rng, t64

EPS = 2.0 ** -24


def f32(r, *shape, scale=1.0, mean=0.0):
    return (mean + scale * r.standard_normal(shape)).astype(np.float32)


def np64(t):
    return np.asarray(t.numpy() if hasattr(t, "numpy") else t, np.float64)


def check(got, ref, tol, what):
    got, ref = np64(got), np.asarray(ref, np.float64)
    assert got.shape == ref.shape, (what, got.shape, ref.shape)
    assert np.isfinite(got).all(), f"{what}: non-finite output"
    err = np.abs(got - ref)
    tol = np.broadcast_to(np.asarray(tol, np.float64), err.shape)
    bad = err > tol
    if bad.any():
        i = np.unravel_index(np.argmax(err - tol), err.shape)
        raise AssertionError(f"{what}: {bad.sum()} / {bad.size} beyond tolerance; worst at {i}: got {got[i]!r} "
                             f"ref {ref[i]!r} err {err[i]:.3g} tol {tol[i]:.3g}")


@pytest.mark.parametrize("n,mean,scale", [(400, 0.0, 0.1), (1001, 0.3, 1e-3), (16000, -0.01, 0.5),
                                          (480000, 0.02, 0.2), (719, 0.0, 0.0)])
def test_normalize(n, mean, scale):
    """(x - mean) / sqrt(var + 1e-7), population variance; a constant input gives exactly 0."""
    r = rng(n)
    x = f32(r, n, scale=scale, mean=mean)
    xd = x.astype(np.float64)
    ref = (xd - xd.mean()) / np.sqrt(xd.var() + 1e-7)
    check(F.w2v_normalize_f32_gpu(G(x), 1e-7), ref, 64 * EPS * (np.abs(ref) + 1) + 4e-6 * (np.abs(ref) + 1), "normalize")


def _conv_ref(x, w, b, stride, pad, groups, trim):
    xt = t64(x).T[None]
    y = torch.nn.functional.conv1d(xt, t64(w), t64(b), stride=stride, padding=pad, groups=groups)[0].T
    a = torch.nn.functional.conv1d(xt.abs(), t64(w).abs(), None, stride=stride, padding=pad, groups=groups)[0].T
    if trim:
        y, a = y[:-trim], a[:-trim]
    return y.numpy(), a.numpy()


@pytest.mark.parametrize("l,ci,co,k,stride,pad,groups,trim", [
    (16000, 1, 512, 10, 5, 0, 1, 0),      # conv0, 1 s
    (3199, 512, 512, 3, 2, 0, 1, 0),      # conv1, 1 s
    (199, 512, 512, 2, 2, 0, 1, 0),       # conv5 / 6
    (49, 768, 768, 128, 1, 64, 16, 1),    # the positional conv (48 channels / group, SamePad trim)
    (5, 96, 96, 16, 1, 8, 4, 1),          # positional-style, fewer frames than the kernel
    (7, 3, 5, 3, 1, 1, 1, 0),             # odd sizes
    (11, 4, 6, 4, 3, 2, 2, 0),            # stride 3, groups 2
    (10, 1, 8, 10, 5, 0, 1, 0),           # exactly one output frame
])
def test_conv1d(l, ci, co, k, stride, pad, groups, trim):
    r = rng(l + ci * 3 + co * 5 + k)
    x = f32(r, l, ci)
    w = h16(r, co, ci // groups, k, scale=1 / math.sqrt(ci // groups * k))
    b = h16(r, co, scale=0.1)
    ref, a = _conv_ref(x, w, b, stride, pad, groups, trim)
    got = F.w2v_conv1d_f32_gpu(G(x), G(w), G(b), stride=stride, pad=pad, groups=groups, trim=trim)
    check(got, ref, (ci // groups * k + 4) * EPS * (a + np.abs(b.astype(np.float64))), f"conv1d {l}x{ci}->{co} k{k}")


@pytest.mark.parametrize("t,c", [(1, 5), (7, 512), (3199, 512), (96000, 8)])
def test_groupnorm_time(t, c):
    """Per channel over time; T = 1 gives var 0 -> exactly the bias."""
    r = rng(t + c)
    x = f32(r, t, c, scale=4, mean=1.5)
    g, b = h16(r, c, scale=0.5, mean=1), h16(r, c, scale=0.2)
    xd = x.astype(np.float64)
    m, v = xd.mean(0), xd.var(0)
    ref = (xd - m) / np.sqrt(v + 1e-5) * g.astype(np.float64) + b.astype(np.float64)
    n = np.abs((xd - m) / np.sqrt(v + 1e-5) * g.astype(np.float64))
    check(F.w2v_groupnorm_time_f32_gpu(G(x), G(g), G(b), 1e-5), ref, 2e-6 * (n + np.abs(ref)) + 1e-6 * n.max(0) + 1e-7,
          "groupnorm_time")


@pytest.mark.parametrize("t,c", [(1, 768), (49, 512), (1499, 768), (3, 37)])
def test_layernorm(t, c):
    r = rng(t * 7 + c)
    x = f32(r, t, c, scale=3, mean=0.5)
    x[0, : min(4, c)] = 60.0  # an outlier channel like the encoder's
    g, b = h16(r, c, scale=0.5, mean=1), h16(r, c, scale=0.2)
    xd = x.astype(np.float64)
    m, v = xd.mean(-1, keepdims=True), xd.var(-1, keepdims=True)
    nrm = (xd - m) / np.sqrt(v + 1e-5) * g.astype(np.float64)
    ref = nrm + b.astype(np.float64)
    check(F.w2v_layernorm_f32_gpu(G(x), G(g), G(b), 1e-5), ref, 4e-6 * (np.abs(nrm) + np.abs(ref)) + 1e-7, "layernorm")


@pytest.mark.parametrize("shape", [(1,), (49, 3072), (5, 7)])
def test_gelu(shape):
    r = rng(sum(shape))
    x = f32(r, *shape, scale=4)
    x.reshape(-1)[:3] = [-30.0, -9.0, 30.0][: x.size]  # the deep negative tail, where 1 + erf would cancel
    xd = x.astype(np.float64)
    ref = 0.5 * xd * np.vectorize(math.erfc)(-xd / math.sqrt(2))
    # the erfc fit (1.2e-7) + exp(-x^2 / 2 + ...) amplifying x^2's own float32 rounding in the tail
    check(F.w2v_gelu_f32_gpu(G(x)), ref, (2e-6 + 8 * EPS * xd * xd) * np.abs(ref) + 1e-36, "gelu")  # GPU flushes subnormals


@pytest.mark.parametrize("m,k,n", [(1, 768, 768), (49, 768, 3072), (1499, 3072, 768), (5, 512, 768), (3, 7, 5)])
def test_gemm_bias(m, k, n):
    r = rng(m + k + n)
    x = f32(r, m, k, scale=2)
    w, b = h16(r, k, n, scale=1 / math.sqrt(k)), h16(r, n, scale=0.1)
    xd, wd, bd = (a.astype(np.float64) for a in (x, w, b))
    ref = xd @ wd + bd
    check(F.w2v_gemm_bias_f32_gpu(G(x), G(w), G(b)), ref, (k + 4) * EPS * (np.abs(xd) @ np.abs(wd) + np.abs(bd)),
          f"gemm_bias {m}x{k}x{n}")


def _attn_ref(q, k, v, heads):
    t, c = q.shape
    hd = c // heads
    qd, kd, vd = (t64(a).view(t, heads, hd).transpose(0, 1) for a in (q, k, v))
    p = torch.softmax(qd @ kd.transpose(1, 2) / math.sqrt(hd), -1)
    return (p @ vd).transpose(0, 1).reshape(t, c).numpy()


@pytest.mark.parametrize("t,heads,hd,qscale", [(1, 12, 64, 1.0), (2, 12, 64, 1.0), (49, 12, 64, 1.0),
                                                (300, 12, 64, 4.0), (37, 2, 128, 1.0), (5, 3, 7, 1.0)])
def test_attention(t, heads, hd, qscale):
    """Full bidirectional attention (no mask); qscale 4 puts scores in the hundreds (peaked rows: the online softmax's
    max tracking)."""
    r = rng(t * heads + hd)
    c = heads * hd
    q, k, v = f32(r, t, c, scale=qscale * 2), f32(r, t, c, scale=2), f32(r, t, c)
    ref = _attn_ref(q, k, v, heads)
    qd, kd = (q.astype(np.float64).reshape(t, heads, hd), k.astype(np.float64).reshape(t, heads, hd))
    smax = np.einsum("thd,jhd->htj", np.abs(qd), np.abs(kd)).max() / math.sqrt(hd)
    vmax = np.abs(v).max()
    # score error ~ hd eps |q||k| scale -> relative weight error; plus the f32 sums over T keys
    tol = (2 * (hd + 4) * EPS * smax + (t + hd + 8) * EPS) * vmax * 4
    check(F.w2v_attention_f32_gpu(G(q), G(k), G(v), heads=heads), ref, tol, f"attention t{t} h{heads}x{hd}")


@pytest.mark.parametrize("t,k,v", [(1, 768, 32), (49, 768, 32), (1499, 768, 32), (4, 9, 5)])
def test_ctc_head(t, k, v):
    """logits f32 and log_softmax over the classes; class order = column order of w (a permuted w permutes the
    output: the vocabulary-order regression)."""
    r = rng(t + k + v)
    h = f32(r, t, k, scale=2)
    w, b = h16(r, k, v, scale=3 / math.sqrt(k)), h16(r, v, scale=0.5)
    hd, wd, bd = (a.astype(np.float64) for a in (h, w, b))
    lg = hd @ wd + bd
    lp = lg - (lg.max(-1, keepdims=True) + np.log(np.exp(lg - lg.max(-1, keepdims=True)).sum(-1, keepdims=True)))
    a = np.abs(hd) @ np.abs(wd) + np.abs(bd)
    got_lg, got_lp = F.w2v_ctc_head_f32_gpu(G(h), G(w), G(b))
    tl = (k + 4) * EPS * a
    check(got_lg, lg, tl, "ctc logits")
    check(got_lp, lp, 2 * tl.max(-1, keepdims=True) + 64 * EPS * (np.abs(lp) + np.abs(lg).max(-1, keepdims=True)),
          "ctc log_probs")
    perm = r.permutation(v)
    lg2, lp2 = F.w2v_ctc_head_f32_gpu(G(h), G(np.ascontiguousarray(w[:, perm])), G(b[perm]))
    np.testing.assert_array_equal(np64(lg2), np64(got_lg)[:, perm])  # per class: the same k-order sum
    check(lp2, np64(got_lp)[:, perm], 8 * EPS * (np.abs(lg).max(-1, keepdims=True) + 1), "permuted log_probs")


def test_ctc_head_rejects_more_than_32_classes():
    r = rng(0)
    with pytest.raises(Exception, match="V <= 32"):
        F.w2v_ctc_head_f32_gpu(G(f32(r, 2, 8)), G(h16(r, 8, 33)), G(h16(r, 33)))
