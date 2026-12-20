"""wav2vec2 optimized GPU ops (the "opt" graph of models/wav2vec2/model.py) vs float64 references, every runtime
variant the options can force: w2v_gemm_f32_gpu / w2v_conv_gemm_f32_gpu (f16 weights, every tile, shifted last row
tile on / off, plain / GELU / residual epilogues, f16 output), w2v_flash_attn_gpu (fused f16 QKV input, f16 fragments
with f32 accumulation and softmax, every attention variant),
w2v_ctc_head_mma_f32_gpu, w2v_ln_rows_f32_gpu (simdgroup rows on / off), w2v_pos_ln_f32_gpu (positional conv split-K
1 / 2 / 4 + the fused bias / GELU / residual / LayerNorm reduce). Shapes: the model's (T = 1 / 49 / 249 / 999 / 1499
frames, i.e. 20 ms .. 30 s of audio) plus tile and simdgroup edges (T = 7 / 8 / 50 / 131)."""
import math

import numpy as np
import pytest

import lokinfer as lk
from lokinfer.ops import f16_gpu as F

_erf = np.vectorize(math.erf)


def gelu(x):
    return 0.5 * x * (1 + _erf(x / math.sqrt(2)))


def f32t(*s):
    return lk.TensorType(lk.f32, list(s))


def f16t(*s):
    return lk.TensorType(lk.f16, list(s))


def rel_err(got, want):
    got = np.asarray(got, np.float64)
    assert got.shape == want.shape, (got.shape, want.shape)
    assert np.isfinite(got).all()
    return np.abs(got - want).max() / max(np.abs(want).max(), 1e-30)


GPU = lk.ops.to_gpu
TILES = ["", "64x64x16_2x2", "32x64x16_2x2", "32x32x32_2x2", "16x32x32_1x2", "32x64x32_2x2"]


@pytest.mark.parametrize("m,k,n", [(49, 768, 2304), (1499, 3072, 768), (131, 512, 768), (64, 768, 768),
                                   (20, 768, 3072), (999, 768, 3072)])
@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("shift", ["1", "0"])
def test_gemm(m, k, n, tile, shift):
    r = np.random.default_rng(m + k + n)
    x = r.standard_normal((m, k)).astype(np.float32)
    w = (r.standard_normal((k, n)) / math.sqrt(k)).astype(np.float16)
    b = r.standard_normal(n).astype(np.float32)
    res = r.standard_normal((m, n)).astype(np.float32)
    ref = x.astype(np.float64) @ w.astype(np.float64) + b
    o = {"w2v.gemm_shift": shift} | ({"w2v.gemm": tile} if tile else {})
    plain = lk.compile(lambda x_, w_, b_: F.w2v_gemm_f32_gpu(GPU(x_), GPU(w_), GPU(b_)),
                       input_types=[f32t(m, k), f16t(k, n), f32t(n)], options=o)
    act = lk.compile(lambda x_, w_, b_: F.w2v_gemm_f32_gpu(GPU(x_), GPU(w_), GPU(b_), act="gelu_erf"),
                     input_types=[f32t(m, k), f16t(k, n), f32t(n)], options=o)
    resm = lk.compile(lambda x_, w_, b_, r_: F.w2v_gemm_f32_gpu(GPU(x_), GPU(w_), GPU(b_), residual=GPU(r_)),
                      input_types=[f32t(m, k), f16t(k, n), f32t(n), f32t(m, n)], options=o)
    assert rel_err(plain(x, w, b), ref) < 1e-5
    assert rel_err(act(x, w, b), gelu(ref)) < 1e-5
    assert rel_err(resm(x, w, b, res), ref + res) < 1e-5
    ho = lk.compile(lambda x_, w_, b_: F.w2v_gemm_f32_gpu(GPU(x_), GPU(w_), GPU(b_), out_f16=True),
                    input_types=[f32t(m, k), f16t(k, n), f32t(n)], options=o)
    got = ho(x, w, b)
    assert np.asarray(got).dtype == np.float16
    assert rel_err(got, ref) < 1e-3  # f16 rounding of the result


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("shift", ["1", "0"])
def test_conv_gemm(tile, shift):
    """A feature-encoder conv (k 3, stride 2, 512 -> 512) as an implicit GEMM with the GELU epilogue."""
    L, ci, co, k, s = 3199, 512, 512, 3, 2
    r = np.random.default_rng(7)
    x = r.standard_normal((L, ci)).astype(np.float32)
    w = (r.standard_normal((k * ci, co)) / 40).astype(np.float16)
    lo = (L - k) // s + 1
    win = np.stack([x[t * s:t * s + k].reshape(-1) for t in range(lo)]).astype(np.float64)
    want = gelu(win @ w.astype(np.float64))
    o = {"w2v.gemm_shift": shift} | ({"w2v.gemm": tile} if tile else {})
    m = lk.compile(lambda x_, w_: F.w2v_conv_gemm_f32_gpu(GPU(x_), GPU(w_), k=k, stride=s),
                   input_types=[f32t(L, ci), f16t(k * ci, co)], options=o)
    assert rel_err(m(x, w), want) < 1e-5


ATTN = ["", "s8_k32_t1", "s4_k16_t1"]


@pytest.mark.parametrize("t", [1, 49, 50, 249, 1499])
@pytest.mark.parametrize("var", ATTN)
def test_flash_attn(t, var):
    """Bidirectional attention over a fused f16 [T, 3 * 768] QKV row (12 heads x 64), every variant incl. partial last
    key / query tiles; scale 2 inputs give peaked softmax rows. Reference: float64 on the same f16 inputs; the error
    is the f16 rounding of the scaled Q and of P (~1e-3 relative)."""
    r = np.random.default_rng(t)
    qkv = (r.standard_normal((t, 2304)) * 2).astype(np.float16)
    x = qkv.astype(np.float64).reshape(t, 3, 12, 64)
    q, k, v = (x[:, i].transpose(1, 0, 2) for i in range(3))
    s = q @ k.transpose(0, 2, 1) / 8
    s = np.exp(s - s.max(-1, keepdims=True))
    s /= s.sum(-1, keepdims=True)
    want = (s @ v).transpose(1, 0, 2).reshape(t, 768)
    m = lk.compile(lambda a: F.w2v_flash_attn_gpu(GPU(a), 12), input_types=[f16t(t, 2304)],
                   options={"w2v.attn": var} if var else {})
    assert rel_err(m(qkv), want) < 3e-3


@pytest.mark.parametrize("t", [1, 7, 8, 49, 1499])
def test_ctc_head_mma(t):
    r = np.random.default_rng(t + 100)
    h = r.standard_normal((t, 768)).astype(np.float32)
    w = (r.standard_normal((768, 32)) / 20).astype(np.float16)
    b = r.standard_normal(32).astype(np.float16)
    lg = h.astype(np.float64) @ w.astype(np.float64) + b.astype(np.float64)
    lp = lg - lg.max(1, keepdims=True)
    lp -= np.log(np.exp(lp).sum(1, keepdims=True))
    m = lk.compile(lambda a, w_, b_: F.w2v_ctc_head_mma_f32_gpu(GPU(a), GPU(w_), GPU(b_)),
                   input_types=[f32t(t, 768), f16t(768, 32), f16t(32)])
    got_lg, got_lp = m(h, w, b)
    assert rel_err(got_lg, lg) < 1e-5
    assert rel_err(got_lp, lp) < 1e-5


@pytest.mark.parametrize("c", [512, 768])
@pytest.mark.parametrize("t", [1, 3, 4, 49, 1499])
@pytest.mark.parametrize("simd", ["1", "0"])
def test_ln_rows(c, t, simd):
    r = np.random.default_rng(c + t)
    x = (r.standard_normal((t, c)) * 3 + 1).astype(np.float32)
    x[0, :4] = 60.0  # an outlier channel like the encoder's
    g, b = r.standard_normal(c).astype(np.float32), r.standard_normal(c).astype(np.float32)
    xd = x.astype(np.float64)
    want = (xd - xd.mean(1, keepdims=True)) / np.sqrt(xd.var(1, keepdims=True) + 1e-5) * g + b
    m = lk.compile(lambda a, g_, b_: F.w2v_ln_rows_f32_gpu(GPU(a), GPU(g_), GPU(b_), 1e-5),
                   input_types=[f32t(t, c), f32t(c), f32t(c)], options={"w2v.ln_simd": simd})
    assert rel_err(m(x, g, b), want) < 1e-5


@pytest.mark.parametrize("t", [1, 20, 49, 249, 999])
@pytest.mark.parametrize("splits", ["", "1", "2", "4"])
def test_pos_ln(t, splits):
    """Positional conv (k 128, 16 groups of 48, weight-norm as f16 v + f32 per-tap scale) + bias + GELU + residual +
    LayerNorm, vs the float64 conv; T = 1 / 20 are shorter than the kernel."""
    G, cg, k = 16, 48, 128
    r = np.random.default_rng(3)
    v = (r.standard_normal((G, k * cg, cg)) * 0.05).astype(np.float16)
    sc = (r.random(k) + 0.5).astype(np.float32)
    pb = (r.standard_normal(768) * 0.1).astype(np.float32)
    lg, lb = r.standard_normal(768).astype(np.float32), r.standard_normal(768).astype(np.float32)
    h = np.random.default_rng(t).standard_normal((t, 768)).astype(np.float32)
    wv = v.astype(np.float64).reshape(G, k, cg, cg) * sc.astype(np.float64)[None, :, None, None]
    xp = np.zeros((t + k, 768))
    xp[k // 2:k // 2 + t] = h
    conv = np.zeros((t, 768))
    for g in range(G):
        xg = xp[:, g * cg:(g + 1) * cg]
        for kk in range(k):
            conv[:, g * cg:(g + 1) * cg] += xg[kk:kk + t] @ wv[g, kk]
    y = h + gelu(conv + pb)
    y = (y - y.mean(1, keepdims=True)) / np.sqrt(y.var(1, keepdims=True) + 1e-5) * lg + lb
    m = lk.compile(lambda h_, v_, s_, b_, g_, bb_: F.w2v_pos_ln_f32_gpu(
        F.w2v_group_pad_f32_gpu(GPU(h_), G, k // 2), GPU(v_), GPU(s_), GPU(b_), GPU(h_), GPU(g_), GPU(bb_), k, 1e-5),
        input_types=[f32t(t, 768), f16t(G, k * cg, cg), f32t(k), f32t(768), f32t(768), f32t(768)],
        options={"w2v.pos_splits": splits} if splits else {})
    assert rel_err(m(h, v, sc, pb, lg, lb), y) < 2e-5


@pytest.mark.parametrize("n", [400, 2047, 2049, 16000, 160000, 480000, 600000])
def test_normalize_mt(n):
    """The many-threadgroup normalization (1 to 256 threadgroups; > 256 x 2048 samples: grid-stride) vs float64."""
    r = np.random.default_rng(n)
    x = (r.standard_normal(n) * 0.05 + 0.01).astype(np.float32)
    xd = x.astype(np.float64)
    want = (xd - xd.mean()) / np.sqrt(xd.var() + 1e-7)
    m = lk.compile(lambda a: lk.ops.to_cpu(F.w2v_normalize_mt_f32_gpu(GPU(a), 1e-7)), input_types=[f32t(n)])
    assert rel_err(m(x), want) < 1e-5
