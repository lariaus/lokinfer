"""f16 optimized GPU kernels (Qwen3-ASR Q5, docs/impl-notes/qwen3-asr-f16-opt-kernels.md) vs (a) the composition of
the basic f16 GPU kernels (the oracle, docs/impl-notes/qwen3-asr-f16-kernels.md) and (b) the float64 torch
composition of the contract's semantics. Each case is one compiled graph computing the optimized op and its oracle on
the same inputs (one upload with `--device=iphone`, where the oracle runs on the phone too). Real model shapes (M = 1,
44, 401, 2048; encoder S up to 15,600; caches up to 25,600 rows at pos ~20,000) + odd sizes + length 1. Very long
cases are `@pytest.mark.slow` (`--run-slow`).

Tolerances (per element; U = 2^-11, SUB = 2^-25, the float terms are test_f16_basic_gpu's, see its docstring):
- vs float64: the optimized op rounds once, so its bound is the basic one-rounding bound U (1 + 2^-10) |ref| + SUB +
  the op's float32 term (GEMM 2^-22 sqrt(K) rss(x_k w_k); attention 2^-24 4 (8 + sqrt(keys)) max|v|; LM head
  2^-22 sqrt(D) rss + 2^-23 |ref| (float output, no rounding); qknorm_rope_kv: the basic composition's roundings
  are part of the semantics, so the reference reproduces them (r16) and the bound adds one f16 ulp of the normalized
  value h, which float vs float64 statistics may round the other way: 2^-9 (|y_j| + |y_j+64|) on the RoPE output;
  audio_cnn: one conv-layer ulp flip, 2^-9 rms(ref)).
- the oracle vs float64: the same terms plus the oracle's own intermediate roundings, each <= U |intermediate| times
  the downstream op's Lipschitz bound: gelu (|gelu'| <= 1.13) of a rounded x @ w + b; the residual add of a rounded
  x @ w (+ b) (1); clamp (1); silu_mul of rounded gate and up (|d silu(g) u / dg| <= 1.1 |u|, |silu(g)|).
- optimized vs oracle: the sum of the two bounds above (triangle inequality through the float64 value). The two are
  also checked against float64 separately, so a wrong oracle cannot hide a wrong optimized kernel.
Measured worst ratios err / tol are printed by `-s` runs (`LOKINFER_F16O_REPORT=1`).

M > 1 GEMMs run on one of two kernel families (kernels/gpu/f16_gpu.cpp): steel (simdgroup matrices; the M2 Max) or
Metal 4 tensor ops (f16_tensor.metal; GPUs with neural accelerators, the iPhone 18 Pro Max). The GEMM-family tests
(`gemm_path`) run each case on the device's own choice and, on the Mac (in-process), again with the tensor-op kernels
forced (LOKINFER_F16_GEMM=tensor, read when the model is loaded), so both families are tested on every device that
can run them.

Speedups vs the basic composition: docs/models/qwen3-asr.md, "Q5 GPU kernels" (measured with
`bench/kernels/bench_f16_fused_gpu.py`)."""
import os

import numpy as np
import pytest
import torch

import lokinfer as lk
from lokinfer.ops import f16_gpu as F
from test_f16_basic_gpu import _cnn_ref, _cnn_weights, _rope_ref, _window_ref, h16, r16, rng, t64

U = 2.0 ** -11
SUB = 2.0 ** -25
REPORT = bool(os.environ.get("LOKINFER_F16O_REPORT"))


def C(a):
    return lk.from_numpy(np.ascontiguousarray(a))


def _np(x):
    if isinstance(x, torch.Tensor):
        return x.numpy()
    if isinstance(x, np.ndarray):
        return x
    return x.numpy()


def check(got, ref, tol, what):
    """|got - ref| <= tol elementwise (tol already includes every term)."""
    got = np.asarray(_np(got), np.float64)
    ref = np.asarray(_np(ref), np.float64)
    assert got.shape == ref.shape, (what, got.shape, ref.shape)
    assert np.isfinite(got).all(), f"{what}: non-finite output"
    tol = np.broadcast_to(np.asarray(tol, np.float64), got.shape)
    err = np.abs(got - ref)
    ratio = float((err / tol).max()) if err.size else 0.0
    if REPORT:
        print(f"  {what}: max err/tol {ratio:.3f}")
    bad = err > tol
    if bad.any():
        i = np.unravel_index(np.argmax(err - tol), err.shape)
        raise AssertionError(f"{what}: {bad.sum()} / {bad.size} beyond tolerance; worst at {i}: got {got[i]!r} "
                             f"ref {ref[i]!r} err {err[i]:.3g} tol {tol[i]:.3g}")


def round_tol(ref):
    """The one-rounding bound of an f16 output."""
    return U * (1 + 2.0 ** -10) * np.abs(np.asarray(_np(ref), np.float64)) + SUB


def triple(opt, orc, ref, tol_opt, tol_orc, what):
    """opt vs float64 (tol_opt), oracle vs float64 (tol_orc), opt vs oracle (their sum)."""
    check(opt, ref, tol_opt, what + " opt vs f64")
    check(orc, ref, tol_orc, what + " oracle vs f64")
    check(opt, orc, np.asarray(tol_opt) + np.asarray(tol_orc), what + " opt vs oracle")


def _type(a):
    return lk.TensorType({np.float16: lk.f16, np.float32: lk.f32, np.int64: lk.i64}[a.dtype.type], list(a.shape))


def pair(fn, *arrays, options=None):
    """Compiles fn(*gpu_inputs) -> tuple of GPU tensors as one graph (f16 / f32 inputs moved to the GPU, i64 kept on
    the CPU: the kernels read pos at encode time) and runs it once on the arrays (options: compile options). Returns
    numpy outputs."""

    def wrapped(*xs):
        gx = [x if a.dtype == np.int64 else lk.ops.to_gpu(x) for x, a in zip(xs, arrays)]
        outs = fn(*gx)
        return tuple(lk.ops.to_cpu(o) for o in outs)

    model = lk.compile(wrapped, input_types=[_type(a) for a in arrays], **({"options": options} if options else {}))
    return [o.numpy() for o in model(*[C(a) for a in arrays])]


def P(p):
    return np.array([p], np.int64)


@pytest.fixture(params=["auto", "tensor", "splitk_epi"])
def gemm_path(request, monkeypatch, device_name):
    """The M > 1 GEMM kernels: the device's own choice, or (Mac in-process only: the env is read by this process's
    runtime) the tensor-op kernels forced, or the steel split-K for [K, N] weights with the epilogue in the reduce
    (f16.steel_splitk_epi, 2026-12-07)."""
    if request.param != "auto" and device_name != "mac":
        pytest.skip("forcing the GEMM kernels needs the in-process runtime (the phone runs tensor ops anyway)")
    if request.param == "tensor":
        monkeypatch.setenv("LOKINFER_F16_GEMM", "tensor")
    if request.param == "splitk_epi":
        monkeypatch.setenv("LOKINFER_F16_STEEL_SPLITK", "512")
        monkeypatch.setenv("LOKINFER_F16_STEEL_SPLITK_EPI", "1")
    return request.param


# --- GEMMs ----------------------------------------------------------------------------------------------------------

GEMM_SHAPES = [
    (1, 2048, 4096), (44, 2048, 4096), (401, 2048, 2048), (1, 6144, 2048), (44, 6144, 2048),  # LM qkv / o / down
    (1, 1024, 3072), (300, 1024, 3072), (37, 4096, 1024), (2, 1024, 2048), (13, 7680, 1024),  # encoder, proj, conv_out
    (1, 1, 1), (1, 15, 1), (3, 17, 5), (2, 7, 9), (33, 31, 65), (65, 129, 67), (64, 64, 64), (100, 7, 300),
    (1, 33, 7), (1, 64, 6),  # odd sizes, tile edges, the GEMV's scalar column path (N % 4 != 0)
    (130, 1031, 260), (100, 640, 2050), (520, 1056, 1030),  # tensor-op tiles 64x64 / 64x128 / 128x128, K tails
]
GEMM_SLOW = [(2048, 2048, 4096), (2048, 6144, 2048), (15_600, 1024, 3072), (15_600, 4096, 1024)]


def _gemm_data(m, k, n, seed):
    r = rng(seed)
    x, w = h16(r, m, k), h16(r, k, n, scale=1 / np.sqrt(k))
    xd, wd = t64(x), t64(w)
    y = xd @ wd
    fterm = (2.0 ** -22 * np.sqrt(k) * torch.sqrt((xd * xd) @ (wd * wd))).numpy()
    return r, x, w, y, fterm


def _gemm_cases(fast, slow):
    return [pytest.param(*s) for s in fast] + [pytest.param(*s, marks=pytest.mark.slow) for s in slow]


@pytest.mark.parametrize("m,k,n", _gemm_cases(GEMM_SHAPES, GEMM_SLOW))
def test_gemm_opt(m, k, n, gemm_path):
    _, x, w, y, ft = _gemm_data(m, k, n, m * 7 + k + n)
    opt, orc = pair(lambda x_, w_: (F.gemm_opt_f16_gpu(x_, w_), F.gemm_f16_gpu(x_, w_)), x, w)
    tol = round_tol(y) + ft
    triple(opt, orc, y, tol, tol, "gemm_opt")


EPI_SHAPES = [(1, 2048, 2048), (44, 1024, 4096), (401, 4096, 1024), (1, 4096, 1024), (300, 1024, 1024),
              (26, 4096, 1024), (26, 1024, 1024), (70, 2048, 520),  # Qwen encoder 2 s fc2 / out_proj; split-K tails
              (1, 1, 1), (3, 17, 5), (33, 31, 65), (1, 33, 7)]
EPI_SLOW = [(2048, 1024, 4096), (15_600, 4096, 1024)]


@pytest.mark.parametrize("m,k,n", _gemm_cases(EPI_SHAPES, EPI_SLOW))
def test_gemm_bias_opt(m, k, n, gemm_path):
    r, x, w, y, ft = _gemm_data(m, k, n, m + 3 * k + n)
    b = h16(r, n)
    ref = y + t64(b)
    opt, orc = pair(lambda x_, w_, b_: (F.gemm_bias_opt_f16_gpu(x_, w_, b_), F.gemm_bias_f16_gpu(x_, w_, b_)), x, w, b)
    tol = round_tol(ref) + ft + 2.0 ** -23 * ref.abs().numpy()
    triple(opt, orc, ref, tol, tol, "gemm_bias_opt")


@pytest.mark.parametrize("sk_shift", ["0", "1", "half"])  # f16.tensor_sk_shift (2026-12-11)
@pytest.mark.parametrize("splits", ["2", "4", "8", "rows<=40:4; rows<=64:2; *:4"])  # rule: 2026-12-11
@pytest.mark.parametrize("m,k,n", [(26, 4096, 1024), (52, 4096, 1024), (103, 4096, 1024), (300, 1024, 1024),
                                   (401, 4096, 1024), (70, 2048, 520), (33, 31, 65)])
def test_gemm_bias_tensor_splitk(m, k, n, splits, sk_shift):
    """Tensor-op split-K from 1 row (2026-12-10: [K, N] weights + bias / residual epilogues through the reduce; MLX's
    split-K NAX for K >= 3 max(M, N)); options per compile, so the phone runs it too (ignored without tensor ops)."""
    r, x, w, y, ft = _gemm_data(m, k, n, m + 13 * k + n)
    b, res = h16(r, n), h16(r, m, n, scale=2)
    ref_b, ref_a = y + t64(b), t64(res) + y
    o = {"f16.tensor_splitk": splits, "f16.tensor_splitk_min_rows": "1", "f16.tensor_thin": "off",
         "f16.tensor_sk_shift": sk_shift}
    opt_b, opt_a = pair(lambda x_, w_, b_, r_: (F.gemm_bias_opt_f16_gpu(x_, w_, b_), F.gemm_add_opt_f16_gpu(x_, w_, r_)),
                        x, w, b, res, options=o)
    check(opt_b, ref_b, round_tol(ref_b) + ft + 2.0 ** -23 * ref_b.abs().numpy(), "gemm_bias_opt split-K " + splits)
    check(opt_a, ref_a, round_tol(ref_a) + ft + 2.0 ** -23 * ref_a.abs().numpy(), "gemm_add_opt split-K " + splits)


@pytest.mark.parametrize("tile", ["", "128x128", "64x64"])
@pytest.mark.parametrize("m,k,n", [(26, 4096, 1024), (130, 1031, 260), (300, 1024, 3072), (401, 4096, 1024),
                                   (520, 1056, 1030), (100, 640, 2050), (33, 31, 65), (1455, 4096, 1024)])
def test_gemm_bias_tensor_trb(m, k, n, tile):
    """f16.tensor_trb (2026-12-11): [K, N] weights read as [N, K] fragments into the transposed-B matmul2d (bias and
    residual epilogues); options per compile, so the phone runs it too (ignored without tensor ops)."""
    r, x, w, y, ft = _gemm_data(m, k, n, m + 17 * k + n)
    b, res = h16(r, n), h16(r, m, n, scale=2)
    ref_b, ref_a = y + t64(b), t64(res) + y
    o = {"f16.tensor_trb": "1", "f16.tensor_thin": "off", "f16.tensor_splitk": "0", **({"f16.tensor_tile": tile} if tile else {})}
    opt_b, opt_a = pair(lambda x_, w_, b_, r_: (F.gemm_bias_opt_f16_gpu(x_, w_, b_), F.gemm_add_opt_f16_gpu(x_, w_, r_)),
                        x, w, b, res, options=o)
    check(opt_b, ref_b, round_tol(ref_b) + ft + 2.0 ** -23 * ref_b.abs().numpy(), "gemm_bias_opt trb " + tile)
    check(opt_a, ref_a, round_tol(ref_a) + ft + 2.0 ** -23 * ref_a.abs().numpy(), "gemm_add_opt trb " + tile)


@pytest.mark.parametrize("shift", ["0", "1"])
@pytest.mark.parametrize("tile", ["64x64", "64x128", "128x128"])
@pytest.mark.parametrize("m,k,n", [(383, 4096, 1024), (130, 1024, 1024), (401, 2048, 2048), (1455, 1024, 4096),
                                   (65, 512, 256), (130, 1031, 260), (33, 512, 256), (161, 512, 128)])
def test_gemm_tensor_fastm_epi(m, k, n, tile, shift):
    """f16.tensor_fastm_epi (2026-12-11): the compile-time specialized any-M GEMM's epilogue twins on [K, N] weights
    (bias, residual, bias + residual, + clamp, bias + GELU); K % 512 != 0 falls back to the general kernel."""
    r, x, w, y, ft = _gemm_data(m, k, n, m + 19 * k + n)
    b, res = h16(r, n), h16(r, m, n, scale=2)
    o = {"f16.tensor_fastm": "1", "f16.tensor_fastm_epi": "1", "f16.tensor_fastm_rows": "1-100000",
         "f16.tensor_fastm_tile": tile, "f16.tensor_thin": "off", "f16.tensor_splitk": "0", "f16.tensor_fastm_shift": shift}
    ob, oa, oba, obac, obg = pair(
        lambda x_, w_, b_, r_: (F.gemm_bias_opt_f16_gpu(x_, w_, b_), F.gemm_add_opt_f16_gpu(x_, w_, r_),
                                F.gemm_bias_add_opt_f16_gpu(x_, w_, b_, r_),
                                F.gemm_bias_add_clamp_opt_f16_gpu(x_, w_, b_, r_, 1.0),
                                F.gemm_bias_gelu_opt_f16_gpu(x_, w_, b_)), x, w, b, res, options=o)
    z = y + t64(b)
    for got, ref, name in ((ob, z, "bias"), (oa, t64(res) + y, "add"), (oba, t64(res) + z, "bias_add")):
        check(got, ref, round_tol(ref) + ft + 2.0 ** -23 * (z.abs() + ref.abs()).numpy(), "fastm " + name + " " + tile)
    refc = torch.clamp(t64(res) + z, -1.0, 1.0)
    check(obac, refc, round_tol(refc) + ft + 2.0 ** -23 * (z.abs() + (t64(res) + z).abs()).numpy(), "fastm clamp " + tile)
    refg = torch.nn.functional.gelu(z)
    check(obg, refg, round_tol(refg) + 1.13 * (ft + 2.0 ** -23 * z.abs().numpy()) + 2.0 ** -20 * refg.abs().numpy(),
          "fastm gelu " + tile)


@pytest.mark.parametrize("m,k,n", [(1, 1024, 3072), (26, 1024, 3072), (130, 1031, 260), (383, 4096, 1024),
                                   (1455, 1024, 4096), (33, 31, 65), (520, 1024, 2048)])
@pytest.mark.parametrize("mps", ["", "mps", "mpskn"])  # mpskn: the [K, N] twins on MPS (2026-12-11)
def test_encoder_nk_ops(m, k, n, mps):
    """The [N, K] encoder ops (2026-12-11: gemm_bias / gemm_bias_add / gemm_bias_add_clamp / layernorm_gemm_bias[_gelu]
    _nk_opt) vs their [K, N] twins on the same weights transposed: two roundings of the same exact value apart, plus
    both float accumulation errors (the GELU's slope <= 1.13 on the LayerNorm ones)."""
    r, x, w, y, ft = _gemm_data(m, k, n, m + 19 * k + n)
    wt = np.ascontiguousarray(w.T)
    b, res, g, be = h16(r, n), h16(r, m, n, scale=2), h16(r, k, scale=0.2, mean=1.0), h16(r, k, scale=0.1)
    xd = t64(x)
    ln = (xd - xd.mean(1, keepdim=True)) / torch.sqrt(xd.var(1, unbiased=False, keepdim=True) + 1e-5) * t64(g) + t64(be)
    wd = t64(w)
    ft_ln = (2.0 ** -22 * np.sqrt(k) * torch.sqrt((ln * ln) @ (wd * wd))).numpy()

    def ops(sx, wgt):
        def fn(x_, w_, b_, r_, g_, be_):
            return (getattr(F, f"gemm_bias{sx}_opt_f16_gpu")(x_, w_, b_),
                    getattr(F, f"gemm_bias_add{sx}_opt_f16_gpu")(x_, w_, b_, r_),
                    getattr(F, f"gemm_bias_add_clamp{sx}_opt_f16_gpu")(x_, w_, b_, r_, 4.0),
                    getattr(F, f"layernorm_gemm_bias{sx}_opt_f16_gpu")(x_, g_, be_, w_, b_),
                    getattr(F, f"layernorm_gemm_bias_gelu{sx}_opt_f16_gpu")(x_, g_, be_, w_, b_))
        o = {"gpu.native_apple_kernels": "1", "f16.mps_gemm_min_rows": "1", "f16.mps_gemm_epi": "2"} if (mps == "mps" and sx) or (mps == "mpskn" and not sx) else None
        return pair(fn, x, wgt, b, res, g, be, options=o)

    # mps: the [N, K] ops on MPS + lk_f16_bias_epi4 (f16.mps_gemm_epi): res + x w^T is rounded once more before the bias
    nk, kn = ops("_nk", wt), ops("", w)
    for i, name in enumerate(("gemm_bias", "gemm_bias_add", "gemm_bias_add_clamp", "layernorm_gemm_bias",
                              "layernorm_gemm_bias_gelu")):
        f = ft if i < 3 else 1.13 * ft_ln
        # mps: + the rounding of MPS's own output (res +) x w^T before the bias pass (cancellation against the bias
        # exposes it: bounded by that intermediate, not the final value; x 1.13 through the GELU)
        inter = [y, y + t64(res), y + t64(res), ln @ wd, ln @ wd][i]
        extra = (1.13 if i == 4 else 1.0) * round_tol(inter) if mps else 0.0
        check(nk[i], kn[i], 2 * round_tol(kn[i]) + 2 * f + extra, name + "_nk_opt vs [K, N] " + mps)


@pytest.mark.parametrize("m,k,n", _gemm_cases(EPI_SHAPES, EPI_SLOW))
def test_gemm_bias_gelu_opt(m, k, n, gemm_path):
    r, x, w, y, ft = _gemm_data(m, k, n, m + 5 * k + n)
    b = h16(r, n)
    z = y + t64(b)
    ref = torch.nn.functional.gelu(z)  # exact erf
    opt, orc = pair(lambda x_, w_, b_: (F.gemm_bias_gelu_opt_f16_gpu(x_, w_, b_),
                                        F.gelu_erf_f16_gpu(F.gemm_bias_f16_gpu(x_, w_, b_))), x, w, b)
    zt = ft + 2.0 ** -23 * z.abs().numpy()  # float error of z (GEMM + bias)
    tol_opt = round_tol(ref) + 1.13 * zt + 2.0 ** -20 * ref.abs().numpy()
    tol_orc = tol_opt + 1.13 * round_tol(z)  # the oracle rounds z before the GELU
    triple(opt, orc, ref, tol_opt, tol_orc, "gemm_bias_gelu_opt")


@pytest.mark.parametrize("m,k,n", _gemm_cases(EPI_SHAPES, EPI_SLOW))
def test_gemm_add_opt(m, k, n, gemm_path):
    r, x, w, y, ft = _gemm_data(m, k, n, m + 7 * k + n)
    res = h16(r, m, n, scale=2)
    ref = t64(res) + y
    opt, orc = pair(lambda x_, w_, r_: (F.gemm_add_opt_f16_gpu(x_, w_, r_), F.add_f16_gpu(r_, F.gemm_f16_gpu(x_, w_))),
                    x, w, res)
    tol_opt = round_tol(ref) + ft + 2.0 ** -23 * ref.abs().numpy()
    triple(opt, orc, ref, tol_opt, tol_opt + round_tol(y), "gemm_add_opt")


@pytest.mark.parametrize("m,k,n", _gemm_cases(EPI_SHAPES, EPI_SLOW))
def test_gemm_bias_add_opt(m, k, n, gemm_path):
    r, x, w, y, ft = _gemm_data(m, k, n, m + 11 * k + n)
    b, res = h16(r, n), h16(r, m, n, scale=2)
    z = y + t64(b)
    ref = t64(res) + z
    opt, orc = pair(lambda x_, w_, b_, r_: (F.gemm_bias_add_opt_f16_gpu(x_, w_, b_, r_),
                                            F.add_f16_gpu(r_, F.gemm_bias_f16_gpu(x_, w_, b_))), x, w, b, res)
    tol_opt = round_tol(ref) + ft + 2.0 ** -23 * (z.abs() + ref.abs()).numpy()
    triple(opt, orc, ref, tol_opt, tol_opt + round_tol(z), "gemm_bias_add_opt")


@pytest.mark.parametrize("m,k,n", _gemm_cases(EPI_SHAPES, EPI_SLOW))
def test_gemm_bias_add_clamp_opt(m, k, n, gemm_path):
    """Residuals near the f16 limit: sums beyond +-64504 are clamped (to f16(64504) = 64512, as torch's clamp)."""
    r, x, w, y, ft = _gemm_data(m, k, n, m + 13 * k + n)
    b = h16(r, n)
    res = np.clip(64000 * r.standard_normal((m, n)), -65000, 65000).astype(np.float16)
    z = y + t64(b)
    ref = torch.clamp(t64(res) + z, -64504, 64504)
    opt, orc = pair(lambda x_, w_, b_, r_: (F.gemm_bias_add_clamp_opt_f16_gpu(x_, w_, b_, r_, 64504.0),
                                            F.add_clamp_f16_gpu(r_, F.gemm_bias_f16_gpu(x_, w_, b_), lim=64504.0)),
                    x, w, b, res)
    tol_opt = round_tol(ref) + ft + 2.0 ** -23 * (z.abs() + (t64(res) + z).abs()).numpy()
    triple(opt, orc, ref, tol_opt, tol_opt + round_tol(z), "gemm_bias_add_clamp_opt")
    assert np.abs(opt.astype(np.float64)).max() <= 64512


SWIGLU_SHAPES = [(1, 2048, 6144), (44, 2048, 6144), (401, 2048, 6144), (1, 1, 1), (3, 17, 5), (33, 31, 65),
                 (1, 7, 3), (70, 64, 96), (100, 1056, 2050), (300, 576, 1030)]
SWIGLU_SLOW = [(2048, 2048, 6144)]


@pytest.mark.parametrize("m,k,n", _gemm_cases(SWIGLU_SHAPES, SWIGLU_SLOW))
def test_gemm_swiglu_opt(m, k, n, gemm_path):
    """w = [gate | up] f16[K, 2N]; the oracle runs two GEMMs (the halves as separate inputs) + silu_mul."""
    r = rng(m + 17 * k + n)
    x, wg, wu = h16(r, m, k, scale=2), h16(r, k, n, scale=1 / np.sqrt(k)), h16(r, k, n, scale=1 / np.sqrt(k))
    w = np.ascontiguousarray(np.concatenate([wg, wu], 1))
    xd = t64(x)
    g, u = xd @ t64(wg), xd @ t64(wu)
    ref = torch.nn.functional.silu(g) * u
    fg = (2.0 ** -22 * np.sqrt(k) * torch.sqrt((xd * xd) @ (t64(wg) ** 2))).numpy()
    fu = (2.0 ** -22 * np.sqrt(k) * torch.sqrt((xd * xd) @ (t64(wu) ** 2))).numpy()
    sg, au, ag = torch.nn.functional.silu(g).abs().numpy(), u.abs().numpy(), g.abs().numpy()
    opt, orc = pair(lambda x_, w_, wg_, wu_: (F.gemm_swiglu_opt_f16_gpu(x_, w_),
                                              F.silu_mul_f16_gpu(F.gemm_f16_gpu(x_, wg_), F.gemm_f16_gpu(x_, wu_))),
                    x, w, wg, wu)
    tol_opt = round_tol(ref) + 1.1 * au * fg + sg * fu + 2.0 ** -20 * ref.abs().numpy()
    tol_orc = tol_opt + 1.1 * au * round_tol(g) + sg * round_tol(u) + 1.1 * round_tol(g) * round_tol(u)
    triple(opt, orc, ref, tol_opt, tol_orc, "gemm_swiglu_opt")
    assert opt.shape == (m, n)


# --- LM head --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("t,d,v", [(1, 2048, 151_936), (44, 2048, 4099), (3, 64, 1000), (1, 33, 7), (2, 1, 1),
                                    (1, 8, 5)])
def test_lm_head_last_opt(t, d, v):
    r = rng(t + d + v)
    x, table = h16(r, t, d), h16(r, v, d, scale=0.05)
    opt, orc = pair(lambda x_, t_: (F.lm_head_last_opt_f16_gpu(x_, t_), F.lm_head_last_f16_gpu(x_, t_)), x, table)
    assert opt.dtype == np.float32 and opt.shape == (1, v)
    xl = t64(x[-1])
    ref, tol = np.empty((1, v)), np.empty((1, v))
    for i in range(0, v, 16384):  # float64 in blocks (the full table in float64 would be 2.5 GB)
        tb = t64(table[i:i + 16384])
        ref[0, i:i + 16384] = (tb @ xl).numpy()
        tol[0, i:i + 16384] = (2.0 ** -22 * np.sqrt(d) * torch.sqrt((tb * tb) @ (xl * xl))).numpy()
    tol = tol + 2.0 ** -23 * np.abs(ref) + 1e-30
    triple(opt, orc, ref, tol, tol, "lm_head_last_opt")


# --- QK-norm + RoPE + KV write --------------------------------------------------------------------------------------


def _qkr_ref(x, g, pos, eps=1e-6, theta=1e6):
    """rope(r16(g * r16(rmsnorm(x)))) per 128-wide head, float64; tolerance (one rounding + rope's float term + one
    ulp flip of the normalized value)."""
    t, c = x.shape
    xd = t64(x).reshape(t, -1, 128)
    hh = r16(xd * torch.rsqrt((xd * xd).mean(-1, keepdim=True) + eps))
    y = r16(t64(g) * hh).reshape(t, c)
    ref, extra = _rope_ref(y.numpy().astype(np.float16), pos, theta)
    ya = y.abs().reshape(t, -1, 2, 64)
    flip = 2.0 ** -9 * (ya[:, :, 0] + ya[:, :, 1]).repeat(1, 1, 2).reshape(t, c).numpy()
    return ref, round_tol(ref) + extra + flip


def _qkr_graph(t, qh, kvh, cap, pos):
    """One graph: qknorm_rope_kv_opt into persistent caches, the oracle (rmsnorm_heads, rope, kv_write) into another
    pair; returns q (both) and the written cache rows pos .. pos + T - 1 (both, read back by a row gather)."""
    W = kvh * 128

    def fn(qkv, qpart, kpart, vpart, qg, kg, p):
        kc_o, vc_o, kc_r, vc_r = (lk.persistent_buffer(lk.f16, [cap, W], device="gpu") for _ in range(4))
        q_o = F.qknorm_rope_kv_opt_f16_gpu(qkv, qg, kg, p, kc_o, vc_o, 1e-6, 1e6)
        q_r = F.rope_f16_gpu(F.rmsnorm_heads_f16_gpu(qpart, qg, eps=1e-6), p, theta=1e6)
        k_r = F.rope_f16_gpu(F.rmsnorm_heads_f16_gpu(kpart, kg, eps=1e-6), p, theta=1e6)
        F.kv_write_f16_gpu(kc_r, vc_r, k_r, vpart, p)
        rows = lk.ops.to_gpu(lk.ops.arange_offset_i64_cpu(p, t))
        return (q_o, q_r) + tuple(F.embedding_f16_gpu(rows, c) for c in (kc_o, kc_r, vc_o, vc_r))

    return fn


@pytest.mark.parametrize("t,qh,kvh,cap,pos", [
    (1, 16, 8, 64, 0), (44, 16, 8, 64, 0), (401, 16, 8, 2048, 1000), (2048, 16, 8, 2048, 0),
    (1, 16, 8, 25_600, 20_000), (64, 16, 8, 20_064, 19_999), (1, 16, 8, 25_600, 25_599),  # long contexts, last row
    (3, 2, 1, 10, 7), (5, 1, 1, 5, 0),  # odd head counts; T fills the cache exactly
])
def test_qknorm_rope_kv_opt(t, qh, kvh, cap, pos):
    r = rng(t + qh + cap + pos)
    qkv = h16(r, t, (qh + 2 * kvh) * 128, scale=3)
    qkv[0, :128] *= np.float16(0.01)  # a head of a very different scale
    qg, kg = h16(r, 128, scale=0.5, mean=1), h16(r, 128, scale=0.5, mean=1)
    qp, kp, vp = (np.ascontiguousarray(a) for a in np.split(qkv, [qh * 128, (qh + kvh) * 128], 1))
    q_o, q_r, k_o, k_r, v_o, v_r = pair(_qkr_graph(t, qh, kvh, cap, pos), qkv, qp, kp, vp, qg, kg, P(pos))
    ref, tol = _qkr_ref(qp, qg, pos)
    triple(q_o, q_r, ref, tol, tol, "qknorm_rope_kv_opt q")
    ref, tol = _qkr_ref(kp, kg, pos)
    triple(k_o, k_r, ref, tol, tol, "qknorm_rope_kv_opt k (cache rows)")
    np.testing.assert_array_equal(v_o.view(np.uint16), vp.view(np.uint16))
    np.testing.assert_array_equal(v_r.view(np.uint16), vp.view(np.uint16))


def test_qknorm_rope_kv_opt_rejects_overflow():
    cap = 16

    def fn(qkv, qg, kg, p):
        kc, vc = (lk.persistent_buffer(lk.f16, [cap, 1024], device="gpu") for _ in range(2))
        return lk.ops.to_cpu(F.qknorm_rope_kv_opt_f16_gpu(lk.ops.to_gpu(qkv), lk.ops.to_gpu(qg), lk.ops.to_gpu(kg), p,
                                                          kc, vc))

    r = rng(3)
    qkv, g = h16(r, 4, 4096), h16(r, 128)
    model = lk.compile(fn, input_types=[_type(qkv), _type(g), _type(g), lk.TensorType(lk.i64, [1])])
    model(C(qkv), C(g), C(g), C(P(12)))  # ends exactly at the cache end: fine
    for p in (13, -1):
        with pytest.raises(RuntimeError, match="exceeds the cache"):
            model(C(qkv), C(g), C(g), C(P(p)))


# --- attention ------------------------------------------------------------------------------------------------------


def _attn_tol(ref, v, keys):
    return round_tol(ref) + 2.0 ** -24 * 4 * (8 + np.sqrt(keys)) * float(np.abs(v.astype(np.float64)).max())


def _tensor_attn_term(device_name, t, v):
    """The iPhone's default prefill attention (T > 1) is the tensor-op kernel (f16.attn_tensor, Apple10+), which rounds
    P to half before P V: at most 2^-11 max|v| more per output (test_attention_gqa_tensor_ops); 0 elsewhere."""
    if device_name != "iphone" or t <= 1:
        return 0.0
    return 2.0 ** -11 * float(np.abs(v.astype(np.float64)).max())


def _gqa_ref(q, kc, vc, pos, q_heads, kv_heads):
    """float64 causal GQA, query rows in blocks of 256 (bounded memory at T = 2048, 22k keys)."""
    t, cq = q.shape
    hd = cq // q_heads
    keys = pos + t
    kd = t64(kc[:keys]).reshape(keys, kv_heads, hd)
    vd = t64(vc[:keys]).reshape(keys, kv_heads, hd)
    qd = t64(q).reshape(t, q_heads, hd)
    out = torch.empty(t, q_heads, hd, dtype=torch.float64)
    for i0 in range(0, t, 256):
        i1 = min(t, i0 + 256)
        mask = torch.arange(keys)[None, :] > (pos + torch.arange(i0, i1))[:, None]
        for h in range(q_heads):
            g = h // (q_heads // kv_heads)
            sc = (qd[i0:i1, h] @ kd[:, g].T) / np.sqrt(hd)
            sc[mask] = -torch.inf
            out[i0:i1, h] = torch.softmax(sc, -1) @ vd[:, g]
    return out.reshape(t, cq)


def _gqa_data(cap, pos, t, q_heads, kv_heads, hd, seed):
    r = rng(seed)
    q = h16(r, t, q_heads * hd, scale=2)
    kc = np.full((cap, kv_heads * hd), np.nan, np.float16)  # rows past pos + T: never read (NaN would show)
    vc = np.full((cap, kv_heads * hd), np.nan, np.float16)
    kc[:pos + t], vc[:pos + t] = h16(r, pos + t, kv_heads * hd, scale=2), h16(r, pos + t, kv_heads * hd)
    return q, kc, vc


GQA_CASES = [
    (64, 0, 1, 16, 8, 128), (64, 0, 44, 16, 8, 128), (300, 7, 33, 16, 8, 128), (64, 63, 1, 16, 8, 128),
    (2048, 0, 2048, 16, 8, 128), (4196, 100, 2048, 16, 8, 128), (2048, 1000, 401, 16, 8, 128),  # prefill chunks
    (25_600, 20_000, 1, 16, 8, 128), (25_600, 20_000, 64, 16, 8, 128), (25_600, 25_599, 1, 16, 8, 128),  # long
    (25_600, 25_536, 64, 16, 8, 128),  # the chunk ends at the cache's last row
    (1000, 700, 1, 16, 8, 128), (300, 255, 1, 16, 8, 128), (300, 256, 1, 16, 8, 128),  # split boundaries (256 keys)
    (40, 5, 3, 4, 1, 64), (40, 0, 9, 2, 2, 128), (17, 16, 1, 6, 3, 128), (33, 32, 1, 3, 1, 64),  # odd: G 4 / 1 / 2 / 3
    (100, 50, 1, 4, 1, 128), (40, 30, 2, 8, 8, 64), (12, 0, 12, 2, 1, 64),
    (8300, 8191, 1, 24, 8, 128), (2100, 1500, 1, 32, 8, 64), (5000, 4096, 1, 32, 8, 128),  # Llama 3B / 1B / 8B decode
    (2600, 512, 2048, 32, 8, 64),  # Llama 1B prefill chunk (iPhone)
]
GQA_SLOW = [(22_048, 20_000, 2048, 16, 8, 128), (25_600, 13_570, 2048, 16, 8, 128), (8448, 6144, 2048, 32, 8, 64)]


@pytest.mark.parametrize("cap,pos,t,q_heads,kv_heads,hd",
                         [pytest.param(*c) for c in GQA_CASES] + [pytest.param(*c, marks=pytest.mark.slow)
                                                                  for c in GQA_SLOW])
def test_attention_gqa_opt(cap, pos, t, q_heads, kv_heads, hd, device_name):
    q, kc, vc = _gqa_data(cap, pos, t, q_heads, kv_heads, hd, cap + pos + t + hd)
    if t * (pos + t) <= 2 ** 24:
        opt, orc = pair(lambda q_, k_, v_, p_: (F.attention_gqa_opt_f16_gpu(q_, k_, v_, p_, q_heads, kv_heads),
                                                F.attention_gqa_f16_gpu(q_, k_, v_, p_, q_heads, kv_heads)),
                        q, kc, vc, P(pos))
    else:
        # The basic kernel is one dispatch of > 1 s here, which intermittently comes back as zeros (a GPU watchdog
        # kill the runtime does not report): the oracle runs on chunks of query rows (rows i0.. at pos + i0, the same
        # semantics). 64 rows (2026-11-13): 256-row chunks (~138 ms each at pos 20000) still hit "GPU timeout" in 2 of
        # 15 and 1 of 6 runs of the 22048 / 20000 / 2048 case; 64 rows (~47 ms) passed 15 / 15.
        (opt,) = pair(lambda q_, k_, v_, p_: (F.attention_gqa_opt_f16_gpu(q_, k_, v_, p_, q_heads, kv_heads),),
                      q, kc, vc, P(pos))
        orc = np.concatenate([pair(lambda q_, k_, v_, p_: (F.attention_gqa_f16_gpu(q_, k_, v_, p_, q_heads, kv_heads),),
                                   np.ascontiguousarray(q[i0:i0 + 64]), kc, vc, P(pos + i0))[0]
                              for i0 in range(0, t, 64)])
    ref = _gqa_ref(q, kc, vc, pos, q_heads, kv_heads)
    tol = _attn_tol(ref, vc[:pos + t], pos + t)
    triple(opt, orc, ref, tol + _tensor_attn_term(device_name, t, vc[:pos + t]), tol, "attention_gqa_opt")


SMALL_T_CASES = [c for c in GQA_CASES if 2 <= c[2] <= 32] + [
    (8448, 8000, 16, 32, 8, 128), (8448, 4096, 4, 32, 8, 64), (2100, 1500, 17, 32, 8, 64), (64, 0, 2, 4, 1, 64),
    (5000, 4000, 32, 32, 8, 128), (130, 100, 30, 32, 8, 128)]


SPLIT_FLASH_CASES = SMALL_T_CASES + [(8448, 8000, 48, 32, 8, 128), (8448, 1202, 48, 32, 8, 128), (5000, 4096, 128, 32, 8, 64),
                                     (2100, 1500, 101, 32, 8, 64), (300, 7, 33, 16, 8, 128), (1000, 700, 200, 4, 1, 64)]


@pytest.mark.parametrize("mode", ["rows", "ksplit"])
@pytest.mark.parametrize("cap,pos,t,q_heads,kv_heads,hd", SPLIT_FLASH_CASES)
def test_attention_gqa_small_t_rows(cap, pos, t, q_heads, kv_heads, hd, mode, device_name):
    """Small T on a long cache (2026-11-29): rows = f16.attn_small_t_rows (T <= 32 rows of the key-split decode kernel,
    row r at pos + r); ksplit = f16.attn_split_flash_max_t (the flash kernel with a key split + the combine). Same
    float64 bound as the decode path."""
    if mode == "rows" and t > 32:
        pytest.skip("the rows path takes T <= 32")
    q, kc, vc = _gqa_data(cap, pos, t, q_heads, kv_heads, hd, cap + pos + t + hd)

    def fn(q_, k_, v_, p_):
        return lk.ops.to_cpu(F.attention_gqa_opt_f16_gpu(lk.ops.to_gpu(q_), lk.ops.to_gpu(k_), lk.ops.to_gpu(v_), p_,
                                                         q_heads, kv_heads))
    o = ({"f16.attn_small_t_rows": "32", "f16.attn_split_flash_max_t": "0"} if mode == "rows" else
         {"f16.attn_small_t_rows": "0", "f16.attn_split_flash_max_t": "512"})
    m = lk.compile(fn, input_types=[_type(a) for a in (q, kc, vc, P(pos))], options=o)
    got = m(C(q), C(kc), C(vc), C(P(pos))).numpy()
    ref = _gqa_ref(q, kc, vc, pos, q_heads, kv_heads)
    # below the key-split gate (keys < 32 T + 1024) the op falls through to the default T > 1 kernel: the iPhone's
    # tensor-op attention, with its P-to-half term (2026-11-30: 11 ksplit cases failed on the phone without it)
    extra = _tensor_attn_term(device_name, t, vc[:pos + t]) if mode == "ksplit" else 0.0
    check(got, ref, _attn_tol(ref, vc[:pos + t], pos + t) + extra, "attention_gqa small-T rows")


def test_attention_gqa_opt_rejects_overflow():
    q, kc, vc = _gqa_data(16, 0, 4, 16, 8, 128, 1)
    model = lk.compile(lambda q_, k_, v_, p_: lk.ops.to_cpu(F.attention_gqa_opt_f16_gpu(
        lk.ops.to_gpu(q_), lk.ops.to_gpu(k_), lk.ops.to_gpu(v_), p_)),
        input_types=[lk.TensorType(lk.f16, [lk.Sym("T"), 2048]), _type(kc), _type(vc), lk.TensorType(lk.i64, [1])])
    model(C(q), C(kc), C(vc), C(P(12)))
    for pos in (13, -1):
        with pytest.raises(RuntimeError, match="exceeds the cache"):
            model(C(q), C(kc), C(vc), C(P(pos)))
    model(C(q[:1]), C(kc), C(vc), C(P(15)))  # the decode path: the last row
    for pos in (16, -1):
        with pytest.raises(RuntimeError, match="exceeds the cache"):
            model(C(q[:1]), C(kc), C(vc), C(P(pos)))


WINDOW_CASES = [
    (1, 16, 1024, 104), (5, 16, 1024, 104), (104, 16, 1024, 104), (105, 16, 1024, 104), (207, 16, 1024, 104),
    (208, 16, 1024, 104), (209, 16, 1024, 104), (1000, 16, 1024, 104), (15_600, 16, 1024, 104),  # real N_a 1200 s
    (9, 2, 128, 1), (33, 2, 128, 7), (20, 4, 512, 8), (300, 2, 128, 250), (50, 1, 64, 50),  # hd 128, windows 1..250
]


@pytest.mark.parametrize("s,heads,c,window", WINDOW_CASES)
def test_attention_window_qkv_opt(s, heads, c, window, device_name):
    r = rng(s + heads + window)
    q, k, v = h16(r, s, c, scale=2), h16(r, s, c, scale=2), h16(r, s, c)
    qkv = np.ascontiguousarray(np.concatenate([q, k, v], 1))
    opt, orc = pair(lambda a_, q_, k_, v_: (F.attention_window_qkv_opt_f16_gpu(a_, heads, window),
                                            F.attention_window_f16_gpu(q_, k_, v_, heads=heads, window=window)),
                    qkv, q, k, v)
    ref = _window_ref(q, k, v, heads, window)
    tol = _attn_tol(ref, v, min(window, s))
    # the iPhone's default is the tensor-op window kernel (P rounded to half; t > 1 there)
    triple(opt, orc, ref, tol + _tensor_attn_term(device_name, 2, v), tol, "attention_window_qkv_opt")


@pytest.mark.parametrize("sg", ["4", "2", "v16", "v24", "v48", "v56", "v56s4", "v80", "v208", "v240", "v272", "v304", "v312"])  # v80 / v208 / v240: lazy + folded (+ ptr; + half4) 2026-12-11; v272 / v304 / v312: two-phase short window (+ half4; + relaxed)
@pytest.mark.parametrize("s", [5, 103, 104, 208, 209, 1000])
def test_attention_window_qkv_opt_sg(s, sg, device_name):
    """f16.attn_window_sg (2026-12-10): fewer simdgroups per threadgroup (more threadgroups per window) on the tensor-op
    window kernel; ignored without tensor ops. vN = f16.attn_window_variant N (2026-12-11), vNsM = with sg M."""
    if sg.startswith("v"):
        vv, _, ss = sg[1:].partition("s")
        o = {"f16.attn_window_variant": vv, **({"f16.attn_window_sg": ss} if ss else {})}
    else:
        o = {"f16.attn_window_sg": sg}
    heads, c, window = 16, 1024, 104
    r = rng(s + 7)
    q, k, v = h16(r, s, c, scale=2), h16(r, s, c, scale=2), h16(r, s, c)
    qkv = np.ascontiguousarray(np.concatenate([q, k, v], 1))
    opt, orc = pair(lambda a_, q_, k_, v_: (F.attention_window_qkv_opt_f16_gpu(a_, heads, window),
                                            F.attention_window_f16_gpu(q_, k_, v_, heads=heads, window=window)),
                    qkv, q, k, v, options=o)
    ref = _window_ref(q, k, v, heads, window)
    tol = _attn_tol(ref, v, min(window, s))
    triple(opt, orc, ref, tol + _tensor_attn_term(device_name, 2, v), tol, "attention_window_qkv_opt sg " + sg)


def test_prefill_then_decode_mutable_cache(device_name):
    """The generate graph's pattern on the opt ops with a caller-owned mutable cache (decision 12): kv f16[2, P, W]
    (k and v caches are views of it) written by qknorm_rope_kv_opt, read by attention_gqa_opt; prefill chunks then
    decode steps through one compiled graph (T symbolic), each step vs the basic composition on the same caches."""
    from lokinfer.graph import current_graph
    from lokinfer.ops._def import _as_value

    cap, qh, kvh = 96, 16, 8
    W = kvh * 128
    T = lk.Sym("T")

    def fn(qkv, qg, kg, pos, kv):
        g = current_graph()
        kc = g.view(_as_value(g, kv), lk.MutableType(lk.f16, [cap, W]), 0)
        vc = g.view(_as_value(g, kv), lk.MutableType(lk.f16, [cap, W]), cap * W)
        q = F.qknorm_rope_kv_opt_f16_gpu(lk.ops.to_gpu(qkv), lk.ops.to_gpu(qg), lk.ops.to_gpu(kg), pos, kc, vc)
        return (lk.ops.to_cpu(F.attention_gqa_opt_f16_gpu(q, kc, vc, pos, qh, kvh)),
                lk.ops.to_cpu(F.attention_gqa_f16_gpu(q, kc, vc, pos, qh, kvh)), lk.ops.to_cpu(q))

    model = lk.compile(fn, input_types=[lk.TensorType(lk.f16, [T, (qh + 2 * kvh) * 128]),
                                        lk.TensorType(lk.f16, [128]), lk.TensorType(lk.f16, [128]),
                                        lk.TensorType(lk.i64, [1]), lk.MutableType(lk.f16, [2, cap, W])])
    r = rng(3)
    qg, kg = h16(r, 128, scale=0.5, mean=1), h16(r, 128, scale=0.5, mean=1)
    kv = np.zeros((2, cap, W), np.float16)
    kv_t = lk.from_numpy(kv)  # the caller's buffer: written in place by every call
    pos = 0
    for t in (40, 33, 1, 1, 1):
        qkv = h16(r, t, (qh + 2 * kvh) * 128, scale=3)
        opt, orc, q = (o.numpy() for o in model(C(qkv), C(qg), C(kg), C(P(pos)), kv_t))
        kvn = kv_t.numpy()
        ref = _gqa_ref(q, kvn[0], kvn[1], pos, qh, kvh)
        tol = _attn_tol(ref, kvn[1][:pos + t], pos + t)
        triple(opt, orc, ref, tol + _tensor_attn_term(device_name, t, kvn[1][:pos + t]), tol, f"prefill/decode at {pos}")
        kref, ktol = _qkr_ref(np.ascontiguousarray(qkv[:, qh * 128:(qh + kvh) * 128]), kg, pos)
        check(kvn[0][pos:pos + t], kref, ktol, "cache k rows")
        np.testing.assert_array_equal(kvn[1][pos:pos + t].view(np.uint16), qkv[:, (qh + kvh) * 128:].view(np.uint16))
        pos += t



@pytest.mark.parametrize("tensor", ["0", "1"])
def test_attention_qkv_pad_keys(tensor, device_name):
    """f16.attn_pad_keys (2026-12-11): prefill chunks ending mid-block zero the cache rows up to the next 32 keys and run
    the aligned attention; the cache starts as NaN (unwritten rows) so a load past the written keys poisons the output.
    Pad on vs off: same output (both kernels' bound vs each other), same written rows, pad rows zero."""
    from lokinfer.graph import current_graph
    from lokinfer.ops._def import _as_value

    if tensor == "1" and device_name != "iphone":
        pytest.skip("tensor-op attention needs an Apple10+ GPU")
    cap, qh, kvh = 256, 16, 8
    W = kvh * 128
    T = lk.Sym("T")

    def fn(qkv, qg, kg, pos, kv):
        g = current_graph()
        kc = g.view(_as_value(g, kv), lk.MutableType(lk.f16, [cap, W]), 0)
        vc = g.view(_as_value(g, kv), lk.MutableType(lk.f16, [cap, W]), cap * W)
        return lk.ops.to_cpu(F.attention_qkv_opt_f16_gpu(lk.ops.to_gpu(qkv), lk.ops.to_gpu(qg), lk.ops.to_gpu(kg), pos,
                                                         kc, vc, q_heads=qh, kv_heads=kvh))

    types = [lk.TensorType(lk.f16, [T, (qh + 2 * kvh) * 128]), lk.TensorType(lk.f16, [128]),
             lk.TensorType(lk.f16, [128]), lk.TensorType(lk.i64, [1]), lk.MutableType(lk.f16, [2, cap, W])]
    base = {"f16.attn_tensor": tensor}
    models = [lk.compile(fn, input_types=types, options={**base, "f16.attn_pad_keys": pad}) for pad in ("0", "1")]
    r = rng(11)
    qg, kg = h16(r, 128, scale=0.5, mean=1), h16(r, 128, scale=0.5, mean=1)
    kvs = [lk.from_numpy(np.full((2, cap, W), np.nan, np.float16)) for _ in models]
    pos = 0
    for t in (40, 33, 55, 1, 96, 30):  # ends 40, 73, 128 (aligned), 129, 225, 255 (pad 1 to 256 = cap)
        qkv = h16(r, t, (qh + 2 * kvh) * 128, scale=3)
        outs = [m(C(qkv), C(qg), C(kg), C(P(pos)), kv).numpy() for m, kv in zip(models, kvs)]
        kvn = [kv.numpy() for kv in kvs]
        e = pos + t
        vmax = float(np.abs(kvn[1][1][:e].astype(np.float32)).max())
        assert np.isfinite(outs[1]).all(), f"pad on: non-finite output at pos {pos} t {t}"
        np.testing.assert_allclose(outs[1].astype(np.float32), outs[0].astype(np.float32), rtol=0,
                                   atol=2.0 ** -8 * vmax, err_msg=f"pad on vs off at pos {pos} t {t}")
        np.testing.assert_array_equal(kvn[1][:, :e].view(np.uint16), kvn[0][:, :e].view(np.uint16))
        pe = min(cap, (e + 31) // 32 * 32)
        if t > 1:
            assert (kvn[1][:, e:pe] == 0).all(), f"pad rows {e}..{pe} not zero"
        pos = e


# --- audio_cnn ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n,co,d,f,tm,chunks", [
    (1, 480, 1024, 128, 100, None), (3, 480, 1024, 128, 100, None),  # real shapes: [n, 128, 100] -> [n, 13, 1024]
    (9, 480, 1024, 128, 100, [0, 3, 4, 7, 8]),  # several batches (8 per batch on the Mac, 4 on the iPhone) + a tail
    pytest.param(300, 480, 1024, 128, 100, [0, 1, 150, 299], marks=pytest.mark.slow),  # iPhone capacity
    (2, 8, 7, 9, 5, None), (1, 4, 3, 1, 1, None), (4, 32, 40, 17, 12, None), (5, 12, 9, 6, 30, None),  # odd sizes
])
def test_audio_cnn_opt(n, co, d, f, tm, chunks, gemm_path):
    ws, bs, w_out = _cnn_weights(co, d, f, tm, n + co + f)
    features = (0.8 * rng(n + tm).standard_normal((n, f, tm))).astype(np.float32)
    wts = (ws[0], bs[0], ws[1], bs[1], ws[2], bs[2], w_out)
    if chunks is None:
        chunks = list(range(n))
        opt, orc = pair(lambda *a: (F.audio_cnn_opt_f16_gpu(*a), F.audio_cnn_f16_gpu(*a)), features, *wts)
    else:
        # Chunks are independent: the oracle runs on the checked chunks only (the basic kernel over all 300 chunks
        # after the opt op is a command buffer long enough to come back as zeros on the iPhone, the GPU watchdog).
        (opt,) = pair(lambda *a: (F.audio_cnn_opt_f16_gpu(*a),), features, *wts)
        (orc,) = pair(lambda *a: (F.audio_cnn_f16_gpu(*a),), np.ascontiguousarray(features[chunks]), *wts)
        opt = opt[chunks]
    ref, extra = _cnn_ref(features, ws, bs, w_out, chunks)
    rms = float(torch.sqrt((ref * ref).mean()))
    tol = round_tol(ref) + extra + 2.0 ** -9 * rms
    triple(opt, orc, ref, tol, tol, "audio_cnn_opt")


def test_audio_cnn_opt_repeated_calls():
    """The per-op scratch is reused across calls and batches: calls with different n give independent results."""
    co, d, f, tm = 16, 24, 20, 14
    ws, bs, w_out = _cnn_weights(co, d, f, tm, 7)
    consts = [lk.from_numpy(a, device="gpu", copy=True) for a in (ws[0], bs[0], ws[1], bs[1], ws[2], bs[2], w_out)]
    model = lk.compile(lambda x: lk.ops.to_cpu(F.audio_cnn_opt_f16_gpu(lk.ops.to_gpu(x), *consts)),
                       input_types=[lk.TensorType(lk.f32, [lk.Sym("n"), f, tm])])
    r = rng(8)
    for n in (11, 2, 7):
        feats = (0.8 * r.standard_normal((n, f, tm))).astype(np.float32)
        ref, extra = _cnn_ref(feats, ws, bs, w_out, range(n))
        rms = float(torch.sqrt((ref * ref).mean()))
        check(model(C(feats)), ref, round_tol(ref) + extra + 2.0 ** -9 * rms, f"audio_cnn_opt n={n}")


@pytest.mark.parametrize("kps", [0, 1, 7, 32, 64, 256])
@pytest.mark.parametrize("cap,pos", [(64, 52, ), (480, 479), (2048, 1849), (25_600, 20_000)])
def test_attention_gqa_decode_split_sizes(cap, pos, kps, monkeypatch, device_name):
    """Decode (T = 1) with other key-split sizes (setting f16.attn_keys_per_split, read when the model is created):
    up to 32 splits of `kps` keys, uneven chunks, the combine over many partials."""
    if device_name != "mac":
        pytest.skip("the setting is forced in-process on the Mac")
    monkeypatch.setenv("LOKINFER_F16_ATTN_KPS", str(kps))
    q, kc, vc = _gqa_data(cap, pos, 1, 16, 8, 128, cap + pos + kps)
    opt, orc = pair(lambda q_, k_, v_, p_: (F.attention_gqa_opt_f16_gpu(q_, k_, v_, p_, 16, 8),
                                            F.attention_gqa_f16_gpu(q_, k_, v_, p_, 16, 8)), q, kc, vc, P(pos))
    ref = _gqa_ref(q, kc, vc, pos, 16, 8)
    tol = _attn_tol(ref, vc[:pos + 1], pos + 1)
    triple(opt, orc, ref, tol, tol, f"attention_gqa_opt decode kps={kps}")


# gqa2: both q heads of a kv head per simdgroup (I4.60d); v1 / v2 / v3: f16.attn_tensor_variant (pointer advance / lazy
# rescale / both; v4 folded scale, v7 all, 2026-11-29): lazy rescale keeps P <= 2^8, whose half rounding is still relative, so the same bound holds
@pytest.mark.parametrize("kb", ["32", "64", "gqa2", "v1", "v2", "v3", "v4", "v7", "xp4", "qr", "g2r", "g2v7", "v15", "xp4v15", "v23", "v39", "v103", "v71", "v519", "vblkpqf", "v2097159", "v65543", "v2055", "u1", "s4u1"])  # s4u1: f16.attn_tensor_sg_short 200:4 + unaligned 1 (2026-12-11); u1: f16.attn_tensor_variant_unaligned = 1 (2026-12-10); xp4: f16.attn_tensor_xpack (L8.23); vblkpqf: block-uniform kernel (hd 64 + 128, 2026-12-10)
@pytest.mark.parametrize("cap,pos,t,q_heads,kv_heads,hd",
                         [c for c in GQA_CASES if c[2] > 1] + [pytest.param(*c, marks=pytest.mark.slow)
                                                               for c in GQA_SLOW])
def test_attention_gqa_tensor_ops(cap, pos, t, q_heads, kv_heads, hd, kb, device_name):
    """Prefill attention on tensor ops (f16.attn_tensor = 1; the _nax fragment layout: Apple10+ GPUs only, so the
    iPhone): vs float64 with the kernel's extra rounding, P = exp2(S - m) rounded to half before P V: at most
    2^-11 max|v| per output (the weights sum to 1 after the division by l)."""
    if device_name != "iphone":
        pytest.skip("tensor-op attention needs an Apple10+ GPU (the setting is ignored elsewhere)")
    if kb in ("xp4", "xp4v15") and q_heads % 4:
        pytest.skip("f16.attn_tensor_xpack packs 4 q heads per threadgroup")
    q, kc, vc = _gqa_data(cap, pos, t, q_heads, kv_heads, hd, cap + pos + t + hd)

    def fn(q_, k_, v_, p_):
        return lk.ops.to_cpu(F.attention_gqa_opt_f16_gpu(lk.ops.to_gpu(q_), lk.ops.to_gpu(k_), lk.ops.to_gpu(v_), p_,
                                                         q_heads, kv_heads))
    m = lk.compile(fn, input_types=[_type(a) for a in (q, kc, vc, P(pos))],
                   options={"f16.attn_tensor": "1", **({"f16.attn_tensor_xpack": "4", "f16.attn_tensor_sg": "8"} if kb == "xp4" else
                                                       {"f16.attn_tensor_gqa2": "1"} if kb == "gqa2" else
                                                       {"f16.attn_tensor_variant": "15"} if kb == "v15" else
                                                       {"f16.attn_tensor_variant": "23"} if kb == "v23" else
                                                       {"f16.attn_tensor_variant": kb[1:]} if kb in ("v39", "v103", "v71", "v519", "vblkpqf", "v2097159", "v65543", "v2055") else
                                                       {"f16.attn_tensor_variant_unaligned": "1"} if kb == "u1" else
                                                       {"f16.attn_tensor_sg_short": "200:4", "f16.attn_tensor_variant_unaligned": "1"} if kb == "s4u1" else
                                                       {"f16.attn_tensor_xpack": "4", "f16.attn_tensor_sg": "8", "f16.attn_tensor_variant": "15"} if kb == "xp4v15" else
                                                       {"f16.attn_tensor_qr": "1"} if kb == "qr" else
                                                       {"f16.attn_tensor_gqa2": "r"} if kb == "g2r" else
                                                       {"f16.attn_tensor_gqa2": "v7"} if kb == "g2v7" else
                                                       {"f16.attn_tensor_variant": kb[1]} if kb[0] == "v" else
                                                       {"f16.attn_tensor_kb": kb})})
    got = m(C(q), C(kc), C(vc), C(P(pos))).numpy()
    if kb == "v23":  # vector K / V loads: bit-identical to variant 7
        m7 = lk.compile(fn, input_types=[_type(a) for a in (q, kc, vc, P(pos))],
                        options={"f16.attn_tensor": "1", "f16.attn_tensor_variant": "7"})
        b7 = m7(C(q), C(kc), C(vc), C(P(pos))).numpy()
        assert np.array_equal(got.view(np.uint16), b7.view(np.uint16)), "variant 23 not bit-identical to 7"
    if kb == "v1":  # pointer advance only: bit-identical to the default kernel
        m0 = lk.compile(fn, input_types=[_type(a) for a in (q, kc, vc, P(pos))],
                        options={"f16.attn_tensor": "1", "f16.attn_tensor_variant": "0"})  # the original (default is 7)
        base = m0(C(q), C(kc), C(vc), C(P(pos))).numpy()
        assert np.array_equal(got.view(np.uint16), base.view(np.uint16)), "f16.attn_tensor_variant=1 not bit-identical"
    ref = _gqa_ref(q, kc, vc, pos, q_heads, kv_heads)
    vmax = float(np.abs(vc[:pos + t].astype(np.float64)).max())
    check(got, ref, _attn_tol(ref, vc[:pos + t], pos + t) + 2.0 ** -11 * vmax, "attention_gqa tensor ops")


FLASH2 = ([f"bk{b}_q{q}_f{f}" for b in (16, 32) for q in (0, 1) for f in (0, 1)]
          + ["bk8_q0_f0", "bk8_q0_f1", "bk8_q1_f1", "off", "keys<=1000:bk16_q1_f1; *:bk16_q0_f0"])


@pytest.mark.parametrize("variant", FLASH2)
@pytest.mark.parametrize("cap,pos,t,q_heads,kv_heads,hd", [c for c in GQA_CASES if c[2] > 1])
def test_attention_gqa_flash2(cap, pos, t, q_heads, kv_heads, hd, variant, device_name):
    """f16.attn_flash2 (lko_flash2, the MLX-derived variants of the simdgroup prefill flash; hd 64 has bk32_q0_f0 and
    bk32_q1_f1 only, other names fall back to lko_flash there): same tolerance as the default kernel vs float64."""
    if device_name == "iphone":
        pytest.skip("the iPhone prefill uses the tensor-op attention")
    q, kc, vc = _gqa_data(cap, pos, t, q_heads, kv_heads, hd, cap + pos + t + hd)

    def fn(q_, k_, v_, p_):
        return lk.ops.to_cpu(F.attention_gqa_opt_f16_gpu(lk.ops.to_gpu(q_), lk.ops.to_gpu(k_), lk.ops.to_gpu(v_), p_,
                                                         q_heads, kv_heads))
    m = lk.compile(fn, input_types=[_type(a) for a in (q, kc, vc, P(pos))], options={"f16.attn_flash2": variant})
    got = m(C(q), C(kc), C(vc), C(P(pos))).numpy()
    ref = _gqa_ref(q, kc, vc, pos, q_heads, kv_heads)
    check(got, ref, _attn_tol(ref, vc[:pos + t], pos + t), f"attention_gqa flash2 {variant}")


@pytest.mark.parametrize("variant", ["sg4", "sg8", "sg16", "g1_sg4", "g2_sg8", "sg8_bk16", "db", "v3_sg8_sa4", "v3_sg8_sa2", "v3_sg4_sa4",
                                     "sg4_bk16", "sg4_bk32_skv", "sg8_bk32_skv", "sg4_bk16_skv",
                                     "sg8_sgb", "sg8_qtg", "sg8_qtg_o2", "sg8_qtg_s4", "sg4_qtg", "sg4_qtg_o2", "sg8_lz", "sd_p4", "sg8_lzpi", "sg8_lzkt", "sg8_lzlb", "sg8_lzts", "sg8_lzkt16", "sg4_lzkt16", "sg8_lzkt16f", "sg4_lzkt16f", "sg8_lzktlb32", "sg8_lzktlb16", "sg8_lzf", "sg8_lzflf", "sg8_lzflf_skv64", "sg8_lzflf_skv32", "sg4_lzflf", "sg4_lzflf_skv32", "sg8_lzflf_nopf", "sg8_lzflf_spl1", "sg8_lzflf_pvo1", "sg8_lzflf_pvo2", "rep", "rep2", "rep2hl", "rep2hlv", "sg8_lzflfhv", "sg8_lzlfkthv", "keys<=4096:sg8_lzflfhv; *:rep2hlv", "rep3", "rep2bk32", "rep2qr", "rep4", "rep2vd", "rep2sf", "rep2mh"])
@pytest.mark.parametrize("cap,pos,t,q_heads,kv_heads,hd", [c for c in GQA_CASES if c[2] > 1 and c[3] == 4 * c[4]]
                         + [(4096, 2048, 64, 32, 8, 128), (4096, 0, 96, 32, 8, 128), (512, 32, 48, 4, 1, 64),
                            (4096, 1202, 48, 32, 8, 128), (8192, 6144, 200, 32, 8, 128), (256, 7, 5, 8, 2, 128),
                            (2048, 0, 104, 16, 8, 128), (2048, 1049, 131, 16, 8, 128), (512, 32, 48, 4, 2, 128)])
def test_attention_gqa_own(cap, pos, t, q_heads, kv_heads, hd, variant, device_name):
    """f16.attn_own (lk_f16g_attn_gqa: lokinfer's own GQA-packed prefill attention, no MLX code, 2026-12-01 L8.23):
    the default kernel's tolerance vs float64, incl. partial token blocks, chunks over a KV prefix and key tails."""
    if device_name == "iphone":
        pytest.skip("the iPhone prefill uses the tensor-op attention")
    q, kc, vc = _gqa_data(cap, pos, t, q_heads, kv_heads, hd, cap + pos + t + hd + 7)

    def fn(q_, k_, v_, p_):
        return lk.ops.to_cpu(F.attention_gqa_opt_f16_gpu(lk.ops.to_gpu(q_), lk.ops.to_gpu(k_), lk.ops.to_gpu(v_), p_,
                                                         q_heads, kv_heads))
    m = lk.compile(fn, input_types=[_type(a) for a in (q, kc, vc, P(pos))], options={"f16.attn_own": variant})
    got = m(C(q), C(kc), C(vc), C(P(pos))).numpy()
    ref = _gqa_ref(q, kc, vc, pos, q_heads, kv_heads)
    check(got, ref, _attn_tol(ref, vc[:pos + t], pos + t), f"attention_gqa own {variant}")


@pytest.mark.parametrize("cap,pos,t,q_heads,kv_heads,hd", [(4096, 1202, 48, 32, 8, 128), (256, 7, 5, 8, 2, 128),
                                                        (4096, 0, 128, 32, 8, 128), (512, 32, 48, 4, 1, 64),
                                                        (8192, 6144, 200, 32, 8, 128), (4096, 2048, 64, 32, 8, 128)])
def test_attention_gqa_own_rows_rule(cap, pos, t, q_heads, kv_heads, hd, device_name):
    """f16.attn_own_rows (2026-12-03): a rows rule checked before the keys rule (few new rows over a long cache -> sg4)."""
    if device_name == "iphone":
        pytest.skip("the iPhone prefill uses the tensor-op attention")
    q, kc, vc = _gqa_data(cap, pos, t, q_heads, kv_heads, hd, cap + pos + t + hd + 11)

    def fn(q_, k_, v_, p_):
        return lk.ops.to_cpu(F.attention_gqa_opt_f16_gpu(lk.ops.to_gpu(q_), lk.ops.to_gpu(k_), lk.ops.to_gpu(v_), p_,
                                                         q_heads, kv_heads))
    m = lk.compile(fn, input_types=[_type(a) for a in (q, kc, vc, P(pos))],
                   options={"f16.attn_own": "keys<=3072:sg8_lzflfhv; *:rep2hlv", "f16.attn_own_rows": "rows<=64:sg4_lzflf; *:keys"})
    got = m(C(q), C(kc), C(vc), C(P(pos))).numpy()
    ref = _gqa_ref(q, kc, vc, pos, q_heads, kv_heads)
    check(got, ref, _attn_tol(ref, vc[:pos + t], pos + t), "attention_gqa own rows rule")


@pytest.mark.parametrize("nsg", ["1", "2", "8", "rows<=64:1; rows<=256:2; *:4"])
@pytest.mark.parametrize("cap,pos,t,q_heads,kv_heads,hd", [c for c in GQA_CASES if c[2] > 1])
def test_attention_gqa_prefill_nsg(cap, pos, t, q_heads, kv_heads, hd, nsg, monkeypatch, device_name):
    """Prefill (T > 1) attention with other query-block sizes (f16.attn_prefill_nsg: simdgroups per threadgroup, 8
    query rows each; I4.48): same bound as test_attention_gqa_opt."""
    if device_name != "mac":
        pytest.skip("the setting is forced in-process on the Mac")
    monkeypatch.setenv("LOKINFER_F16_ATTN_PREFILL_NSG", nsg)
    q, kc, vc = _gqa_data(cap, pos, t, q_heads, kv_heads, hd, cap + pos + t + hd)
    opt, orc = pair(lambda q_, k_, v_, p_: (F.attention_gqa_opt_f16_gpu(q_, k_, v_, p_, q_heads, kv_heads),
                                            F.attention_gqa_f16_gpu(q_, k_, v_, p_, q_heads, kv_heads)),
                    q, kc, vc, P(pos))
    ref = _gqa_ref(q, kc, vc, pos, q_heads, kv_heads)
    tol = _attn_tol(ref, vc[:pos + t], pos + t)
    triple(opt, orc, ref, tol + _tensor_attn_term(device_name, t, vc[:pos + t]), tol, f"attention_gqa_opt nsg={nsg}")


@pytest.mark.parametrize("nsg,kps,pf", [("4", "0", "0"), ("4", "64", "0"), ("8", "64", "0"),
                                        # splits sized from the capacity, split size from pos on the GPU (I4.54)
                                        ("8", "0", "1"), ("4", "0", "1"), ("8", "64", "1")])
@pytest.mark.parametrize("cap,pos,t,q_heads,kv_heads,hd", [c for c in GQA_CASES if c[2] == 1])
def test_attention_gqa_decode_nsg(cap, pos, t, q_heads, kv_heads, hd, nsg, kps, pf, monkeypatch, device_name):
    """Decode (T = 1) attention with 4 simdgroups per threadgroup (f16.attn_decode_nsg, I4.52; MLX's small decode
    threadgroups) and smaller key splits: same bound as test_attention_gqa_opt."""
    if device_name != "mac":
        pytest.skip("the setting is forced in-process on the Mac")
    monkeypatch.setenv("LOKINFER_F16_ATTN_DECODE_NSG", nsg)
    monkeypatch.setenv("LOKINFER_F16_ATTN_KPS", kps)
    monkeypatch.setenv("LOKINFER_F16_ATTN_DECODE_POS_FREE", pf)
    q, kc, vc = _gqa_data(cap, pos, t, q_heads, kv_heads, hd, cap + pos + t + hd)
    opt, orc = pair(lambda q_, k_, v_, p_: (F.attention_gqa_opt_f16_gpu(q_, k_, v_, p_, q_heads, kv_heads),
                                            F.attention_gqa_f16_gpu(q_, k_, v_, p_, q_heads, kv_heads)),
                    q, kc, vc, P(pos))
    ref = _gqa_ref(q, kc, vc, pos, q_heads, kv_heads)
    tol = _attn_tol(ref, vc[:pos + t], pos + t)
    triple(opt, orc, ref, tol, tol, f"attention_gqa_opt decode nsg={nsg} kps={kps}")


@pytest.mark.parametrize("tr,nsg,kps,pf", [("1", "8", "0", "0"), ("1", "4", "0", "0"), ("1", "8", "7", "0"),
                                           ("1", "8", "64", "0"), ("1", "8", "1024", "0"), ("1", "8", "0", "1"),
                                           ("1", "4", "64", "1"), ("2048", "8", "768", "0")])
@pytest.mark.parametrize("cap,pos,t,q_heads,kv_heads,hd",
                         [c for c in GQA_CASES if c[2] == 1] + [(8, 0, 1, 32, 8, 128), (16, 9, 1, 24, 8, 128),
                                                                (20_000, 16_383, 1, 32, 8, 128),
                                                                (20_480, 19_582, 1, 16, 8, 128),  # Qwen3-ASR 1200s
                                                                (9000, 8319, 1, 32, 8, 64)])
def test_attention_gqa_decode_tr(cap, pos, t, q_heads, kv_heads, hd, tr, nsg, kps, pf, monkeypatch, device_name):
    """Decode (T = 1) with the transpose-reduce kernel (f16.attn_decode_tr, 2026-12-07: 8 keys per simdgroup step,
    shuffle halving instead of a simd_sum per key and head): key counts not a multiple of 8 (masked, clamped rows),
    odd / tiny splits, 4 / 8 simdgroups, splits from the capacity (pf), and the key threshold (2048): same bound as
    test_attention_gqa_opt."""
    if device_name != "mac":
        pytest.skip("the setting is forced in-process on the Mac")
    monkeypatch.setenv("LOKINFER_F16_ATTN_DECODE_TR", tr)
    monkeypatch.setenv("LOKINFER_F16_ATTN_DECODE_NSG", nsg)
    monkeypatch.setenv("LOKINFER_F16_ATTN_KPS", kps)
    monkeypatch.setenv("LOKINFER_F16_ATTN_DECODE_POS_FREE", pf)
    q, kc, vc = _gqa_data(cap, pos, t, q_heads, kv_heads, hd, cap + pos + t + hd)
    opt, orc = pair(lambda q_, k_, v_, p_: (F.attention_gqa_opt_f16_gpu(q_, k_, v_, p_, q_heads, kv_heads),
                                            F.attention_gqa_f16_gpu(q_, k_, v_, p_, q_heads, kv_heads)),
                    q, kc, vc, P(pos))
    ref = _gqa_ref(q, kc, vc, pos, q_heads, kv_heads)
    tol = _attn_tol(ref, vc[:pos + t], pos + t)
    triple(opt, orc, ref, tol, tol, f"attention_gqa_opt decode tr={tr} nsg={nsg} kps={kps} pf={pf}")


@pytest.mark.parametrize("pf", ["0", "1"])
@pytest.mark.parametrize("nsg", ["8", "4"])
@pytest.mark.parametrize("fuse", ["1", "0"])
@pytest.mark.parametrize("t,cap,pos", [(1, 64, 0), (1, 64, 37), (1, 600, 479), (1, 3000, 2900), (7, 64, 20),
                                       (50, 128, 0)])
def test_attention_qkv_opt(t, cap, pos, fuse, nsg, pf, monkeypatch, device_name):
    """attention_qkv_opt (qknorm_rope_kv + attention_gqa as one op; at T = 1 the QK-norm, RoPE and KV write run in the
    decode attention prologue, f16.attn_fuse_qkr, I4.48) vs the two ops: bit-identical output and caches."""
    if device_name != "mac":
        pytest.skip("the caches are local GPU tensors (Mac in-process runtime)")
    monkeypatch.setenv("LOKINFER_F16_ATTN_FUSE_QKR", fuse)
    monkeypatch.setenv("LOKINFER_F16_ATTN_DECODE_NSG", nsg)
    monkeypatch.setenv("LOKINFER_F16_ATTN_DECODE_POS_FREE", pf)
    qh, kvh = 16, 8
    r = rng(t * 7 + cap + pos)
    qkv = h16(r, t, (qh + 2 * kvh) * 128, scale=3)
    qg, kg = h16(r, 128, scale=0.5, mean=1), h16(r, 128, scale=0.5, mean=1)
    k0, v0 = h16(r, cap, kvh * 128), h16(r, cap, kvh * 128)
    types = [_type(qkv), _type(qg), _type(kg), lk.TensorType(lk.i64, [1]), lk.MutableType(lk.f16, [cap, kvh * 128]),
             lk.MutableType(lk.f16, [cap, kvh * 128])]

    def fused(x, a, b, p, kc, vc):
        return lk.ops.to_cpu(F.attention_qkv_opt_f16_gpu(lk.ops.to_gpu(x), lk.ops.to_gpu(a), lk.ops.to_gpu(b), p, kc, vc,
                                                         q_heads=qh, kv_heads=kvh))

    def split(x, a, b, p, kc, vc):
        q = F.qknorm_rope_kv_opt_f16_gpu(lk.ops.to_gpu(x), lk.ops.to_gpu(a), lk.ops.to_gpu(b), p, kc, vc)
        return lk.ops.to_cpu(F.attention_gqa_opt_f16_gpu(q, kc, vc, p, q_heads=qh, kv_heads=kvh))

    outs = []
    for fn in (fused, split):
        kc, vc = lk.from_numpy(k0.copy(), device="gpu"), lk.from_numpy(v0.copy(), device="gpu")
        o = lk.compile(fn, input_types=types)(C(qkv), C(qg), C(kg), C(P(pos)), kc, vc).numpy()
        outs.append((o, kc.numpy(), vc.numpy()))
    for (a, b), what in zip(zip(outs[0], outs[1]), ("out", "k cache", "v cache")):
        np.testing.assert_array_equal(a.view(np.uint16), b.view(np.uint16), err_msg=f"{what} T={t} pos={pos} fuse={fuse}")


# ---- rope_kv_opt (Llama 3: RoPE from an f32 table + KV write, no QK-norm) ---------------------------------------------

@pytest.mark.parametrize("hd,qh,kvh,t,pos,cap", [(128, 32, 8, 1, 0, 64), (128, 32, 8, 300, 1000, 1400), (128, 32, 8, 1, 16_000, 16_384),
                                                 (64, 32, 8, 1, 5, 64), (64, 32, 8, 257, 4000, 4300), (64, 32, 8, 1, 8191, 8192)])
def test_rope_kv_opt_equals_basic(hd, qh, kvh, t, pos, cap):
    r = rng(hd + t + pos)
    inv = (500000.0 ** (-np.arange(0, hd, 2) / hd) / np.where(np.arange(hd // 2) > hd // 4, 8.0, 1.0)).astype(np.float32)
    w = kvh * hd
    qkv = h16(r, t, qh * hd + 2 * w, scale=2)
    qp, kp, vp = (np.ascontiguousarray(a) for a in np.split(qkv, [qh * hd, qh * hd + w], 1))

    def fn(qkv_, qp_, kp_, vp_, inv_, p):
        kc_o, vc_o, kc_r, vc_r = (lk.persistent_buffer(lk.f16, [cap, w], device="gpu") for _ in range(4))
        q_o = F.rope_kv_opt_f16_gpu(qkv_, inv_, p, kc_o, vc_o)
        q_r = F.rope_tab_f16_gpu(qp_, p, inv_)
        F.kv_write_f16_gpu(kc_r, vc_r, F.rope_tab_f16_gpu(kp_, p, inv_), vp_, p)
        rows = lk.ops.to_gpu(lk.ops.arange_offset_i64_cpu(p, t))
        return (q_o, q_r) + tuple(F.embedding_f16_gpu(rows, c) for c in (kc_o, kc_r, vc_o, vc_r))

    q_o, q_r, k_o, k_r, v_o, v_r = pair(fn, qkv, qp, kp, vp, inv, P(pos))
    for a, b in ((q_o, q_r), (k_o, k_r), (v_o, v_r)):
        np.testing.assert_array_equal(a.view(np.uint16), b.view(np.uint16))
    np.testing.assert_array_equal(v_o.view(np.uint16), vp.view(np.uint16))


# --- LayerNorm fused into the following GEMM (Qwen3-ASR encoder ln1 -> qkv, ln2 -> fc1; 2026-12-09) ------------------
# Shapes: the fused tiles 32x32 / 64x32 / 64x64 (picked by rows and the tile options), partial M / N tiles, K = 1024
# (the encoder) and K = 64 with f16.ln_gemm_fused = 1; the default (and the fused op's fallback: GEMV at M = 1, K % 32 != 0)
# runs the standalone LayerNorm + the GEMM.
LN_GEMM_SHAPES = [(26, 1024, 3072), (104, 1024, 4096), (383, 1024, 3072), (130, 1024, 3072), (33, 64, 96),
                  (1, 1024, 3072), (5, 48, 40)]
LN_GEMM_SLOW = [(1455, 1024, 4096), (3902, 1024, 3072)]
LN_GEMM_ENVS = {"default": {}, "fused": {"LOKINFER_F16_LN_GEMM_FUSED": "1"},
                "fused_big64": {"LOKINFER_F16_LN_GEMM_FUSED": "1", "LOKINFER_F16_STEEL_BIG_MIN_ROWS": "64"},
                "fused_mid": {"LOKINFER_F16_LN_GEMM_FUSED": "1", "LOKINFER_F16_STEEL_BIG_MIN_ROWS": "64",
                              "LOKINFER_F16_STEEL_MID_MAX_ROWS": "8192"}}


def _ln_gemm_data(m, k, n, seed):
    """x with a per-row offset (the residual stream's mean is not 0), gamma / beta like trained LayerNorms. The float64
    reference rounds the normalized rows to f16 like the model (the LayerNorm output is an f16 tensor)."""
    r = rng(seed)
    x = (h16(r, m, k, scale=3).astype(np.float32) + 20 * r.standard_normal((m, 1)).astype(np.float32)).astype(np.float16)
    g = (1 + 0.2 * r.standard_normal(k)).astype(np.float16)
    be = (0.1 * r.standard_normal(k)).astype(np.float16)
    w, bias = h16(r, k, n, scale=1 / np.sqrt(k)), h16(r, n)
    xd = t64(x)
    mu = xd.mean(1, keepdim=True)
    var = ((xd - mu) ** 2).mean(1, keepdim=True)
    a = r16((xd - mu) / torch.sqrt(var + 1e-5) * t64(g) + t64(be))
    wd = t64(w)
    z = a @ wd + t64(bias)
    # float terms: the GEMM's float32 sum + one f16 ulp flip of any normalized element (float vs float64 statistics may
    # round a_k the other way): 2^-10 sum_k |a_k| |w_kn|
    ft = (2.0 ** -22 * np.sqrt(k) * torch.sqrt((a * a) @ (wd * wd))).numpy() + 2.0 ** -10 * (a.abs() @ wd.abs()).numpy()
    return x, g, be, w, bias, z, ft


@pytest.mark.parametrize("env", list(LN_GEMM_ENVS))
@pytest.mark.parametrize("gelu", [False, True], ids=["bias", "gelu"])
@pytest.mark.parametrize("m,k,n", _gemm_cases(LN_GEMM_SHAPES, LN_GEMM_SLOW))
def test_layernorm_gemm_bias_opt(m, k, n, gelu, env, monkeypatch, device_name):
    if env != "default" and device_name != "mac":
        pytest.skip("the tile options are read from this process's environment")
    for key, v in LN_GEMM_ENVS[env].items():
        monkeypatch.setenv(key, v)
    x, g, be, w, bias, z, ft = _ln_gemm_data(m, k, n, m + 11 * k + n + gelu)
    fused = F.layernorm_gemm_bias_gelu_opt_f16_gpu if gelu else F.layernorm_gemm_bias_opt_f16_gpu
    plain = F.gemm_bias_gelu_opt_f16_gpu if gelu else F.gemm_bias_opt_f16_gpu
    opt, orc = pair(lambda x_, g_, b_, w_, c_: (fused(x_, g_, b_, w_, c_, 1e-5),
                                                plain(F.layernorm_f16_gpu(x_, g_, b_, 1e-5), w_, c_)), x, g, be, w, bias)
    if gelu:
        ref = torch.nn.functional.gelu(z)
        tol = round_tol(ref) + 1.13 * (ft + 2.0 ** -23 * z.abs().numpy()) + 2.0 ** -20 * ref.abs().numpy()
    else:
        ref = z
        tol = round_tol(ref) + ft + 2.0 ** -23 * ref.abs().numpy()
    triple(opt, orc, ref, tol, tol, "layernorm_gemm_bias" + ("_gelu" if gelu else "") + "_opt")
