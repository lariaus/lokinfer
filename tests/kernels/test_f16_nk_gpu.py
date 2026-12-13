"""[N, K]-weight GPU ops (gemm_add_nk_opt, rmsnorm_gemm[_swiglu]_nk_opt: HF Linear's layout; docs/kernels/gemm.md)
vs float64. M = 1 runs the new GEMV (lk_f16o_[rms_]gemv_nk: contiguous weight rows, simd_sum), M > 1 the steel /
tensor-op GEMMs with B transposed (incl. the new transposed SwiGLU GEMMs); each case runs on the device's own GEMM
family and, on the Mac, with the tensor-op kernels forced (option f16.gemm=tensor) too, and with every GEMV shape
(f16.gemv_nk). The summation order differs from the [K, N] ops, so the bound is the one-rounding GEMM bound of
test_f16_fused_gpu.py: U (1 + 2^-10) |ref| + SUB + 2^-22 sqrt(K) rss(x_k w_k) (SwiGLU: silu(g) u of float64 g, u,
plus the float terms of g and u times 1.1 |u| and |silu(g)|). The rmsnorm variants are checked against the rmsnorm
kernel's own f16 output (the fused prologue reproduces it bit for bit), so only the GEMM is under test."""
import numpy as np
import pytest

import lokinfer as lk
from lokinfer.ops import f16_gpu as F

U = 2.0 ** -11
SUB = 2.0 ** -25

SHAPES = [(1, 2048, 4096), (1, 2048, 2048), (1, 6144, 2048), (2, 2048, 4096), (44, 2048, 4096), (150, 2048, 2048),
          (150, 6144, 2048), (401, 1536, 256),  # K >= 3 max(M, N): the tensor split-K (f16.tensor_splitk)
          (1, 64, 96), (1, 40, 7), (3, 17, 5), (1, 5000, 64), (7, 5000, 64), (1, 1, 1), (1, 2048, 9),
          # few rows (f16.gemm_few_max_rows): N not a multiple of 8, M in both RT tilings, K = 64 (one chunk)
          (9, 4096, 1000), (16, 1024, 6144), (13, 14336, 136), (4, 64, 300),
          # few rows up to 48 (RT 3-6, 2026-12-01): every RT tiling, partial last block
          (24, 2048, 3072), (33, 8192, 2048), (48, 2048, 2048), (47, 2048, 300),
          # full tensor tiles, K % 512 == 0 (f16.tensor_fast, 2026-12-01)
          (128, 2048, 3072), (256, 8192, 2048)]
SWIGLU = [(1, 2048, 6144), (44, 2048, 6144), (150, 2048, 640), (1, 64, 48), (1, 33, 7), (5, 31, 9), (1, 5000, 32),
          (16, 4096, 1000), (3, 512, 72), (11, 2048, 14336),
          (48, 2048, 8192), (29, 2048, 640), (128, 1024, 3072), (97, 1024, 1000)]
VARIANTS = [{}, {"f16.gemm": "tensor"}, {"f16.gemv_nk": "8x2"}, {"f16.gemv_nk": "4x4"}, {"f16.gemv_nk": "2x4"},
            # K split across simdgroups (lk_f16o_gemv_ks, I4.48), plain and with the fused rmsnorm prologue
            {"f16.gemv_nk": "ks8x1"}, {"f16.gemv_nk": "ks4x1"}, {"f16.gemv_nk": "ks4x2"}, {"f16.gemv_nk": "ks2x2"},
            {"f16.gemv_nk": "ks8x1", "f16.gemv_nk_rms": "ks4x2", "f16.rms_gemv_fused": "1"},
            # the split SwiGLU
            {"f16.swiglu_split": "rows<=64:split; *:fused"},
            # the Qwen3-ASR iphone-gpu default (v0.0.3 T4): split SwiGLU to 128 rows on the thin tensor GEMM, float output
            {"f16.gemm": "tensor", "f16.tensor_thin": "2-128", "f16.tensor_thin_shift": "1",
             "f16.swiglu_split": "rows<=128:split; *:fused"},
            *[{"f16.gemm": "tensor", "f16.tensor_thin": "2-128", "f16.tensor_thin_shift": "1", "f16.tensor_thin_f32_ks": ks,
               "f16.swiglu_split": "rows<=128:split; *:fused"} for ks in ("1", "4", "rows<=64:4; *:1")],
            {"f16.gemm": "tensor", "f16.tensor_thin": "2-128", "f16.tensor_thin_shift": "1", "f16.tensor_thin_ks_n": "n<=2048:2; *:4"},
            {"f16.gemm": "tensor", "f16.tensor_thin": "2-128", "f16.tensor_thin_shift": "1", "f16.tensor_thin_ks_n": "n<=2048:4; *:1"},
            {"f16.gemm": "tensor", "f16.tensor_thin": "2-128", "f16.tensor_thin_shift": "1", "f16.tensor_thin_ks_n": "n<=2048:2; *:off"},
            {"f16.gemm": "tensor", "f16.tensor_thin": "2-128", "f16.tensor_thin_shift": "1",
             "f16.tensor_thin_rows": "rows<=40:on; rows<=80:off; *:on", "f16.tensor_thin_rows_bigk": "rows<=24:on; *:off"},
            # MLX-style specialized GEMM for any M (f16.tensor_fastm, 2026-12-11; NAX devices only), each tile
            *[{"f16.gemm": "tensor", "f16.tensor_fastm": "1", "f16.tensor_tile": t} for t in ("64x64", "64x128", "128x128")],
            {"f16.gemm": "tensor", "f16.tensor_fastm": "1", "f16.tensor_fastm_rows": "5-100000", "f16.tensor_fastm_tile": "64x128"},
            {"f16.gemm": "tensor", "f16.tensor_fastm": "1", "f16.tensor_fastm_epi": "1", "f16.tensor_fastm_rows": "5-100000", "f16.tensor_fastm_tile": "64x128"},
            *[{"f16.gemm": "tensor", "f16.tensor_fastm": "1", "f16.tensor_fastm_vb": "1", "f16.tensor_fastm_rows": "5-100000", "f16.tensor_fastm_tile": t} for t in ("64x64", "64x128", "128x128")],
            *[{"f16.gemm": "tensor", "f16.tensor_fastm": "1", "f16.tensor_fastm_epi": "1", "f16.tensor_fastm_rows": "5-100000", "f16.tensor_fastm_shift": "1", "f16.tensor_fastm_tile": t} for t in ("64x64", "64x128")],
            {"f16.gemm": "tensor", "f16.tensor_fastm": "1", "f16.tensor_fastm_rows": "380-100000", "f16.tensor_fastm_shift": "half", "f16.tensor_fastm_tile": "64x128"},
            {"f16.gemm": "tensor", "f16.tensor_fastm": "1", "f16.tensor_fastm_rows": "1-100000", "f16.tensor_fastm_shift": "1", "f16.tensor_fastm_tile": "64x128", "f16.tensor_fastm_tile_rows": "1-150:64x64; 300-600:128x128"},
            # the v4 tiles with 64-deep K steps (f16.tensor_v4_k64, 2026-12-11; NAX devices only, elsewhere the plain tiles)
            *[{"f16.gemm": "tensor", "f16.tensor_v4": "1", "f16.tensor_v4_k64": "1", "f16.tensor_tile": t} for t in ("64x64", "64x128", "128x128")],
            # rmsnorm deferred to the GEMM's output rows (f16.rms_gemm_epi, 2026-12-11, iPhone LM qkv), each tensor tile
            *[{"f16.gemm": "tensor", "f16.rms_gemm_epi": "2-100000", "f16.tensor_tile": t} for t in ("64x64", "64x128", "128x128")],
            *[{"f16.gemm": "tensor", "f16.rms_gemm_epi": "2-100000", "f16.rms_gemm_epi_spec": "1", "f16.rms_gemm_epi_tile": t} for t in ("64x64", "64x128", "128x128")],
            *[{"f16.gemm": "tensor", "f16.rms_gemm_epi": "2-100000", "f16.rms_gemm_shift": "1-100000", "f16.rms_gemm_epi_tile": t} for t in ("64x64", "64x128", "128x128")],
            # rmsnorm folded into one pass of the K-split GEMV (f16.rms_gemv_fused = 2)
            {"f16.gemv_nk": "ks8x1", "f16.rms_gemv_fused": "2"},
            # the Mac Llama 3 f16 default since 2026-11-30 (E2E L8.9): ks8x2, plain and with the folded rmsnorm
            {"f16.gemv_nk": "ks8x2"}, {"f16.gemv_nk": "ks8x2", "f16.rms_gemv_fused": "2"},
            # more rows per x load (2026-11-30, E2E L8.11: decode energy per token), plain + folded rmsnorm
            {"f16.gemv_nk": "ks8x4", "f16.gemv_nk_rms": "ks8x4", "f16.rms_gemv_fused": "2"}, {"f16.gemv_nk": "ks8x4"},
            {"f16.gemv_nk": "ks4x8", "f16.gemv_nk_rms": "ks4x8", "f16.rms_gemv_fused": "2"},
            {"f16.gemv_nk": "ks4x4", "f16.gemv_nk_rms": "ks4x4", "f16.rms_gemv_fused": "2"},
            # 8 halves per lane per K step (_v8, 2026-11-30 L8.15: fewer registers, more steps), plain + folded rmsnorm
            {"f16.gemv_nk": "ks8x2v8"}, {"f16.gemv_nk": "ks8x2v8", "f16.gemv_nk_rms": "ks8x2v8", "f16.rms_gemv_fused": "2"},
            {"f16.gemv_nk": "ks2x4v8", "f16.gemv_nk_rms": "ks2x4v8", "f16.rms_gemv_fused": "2"},
            {"f16.gemv_nk": "ks4x4v8", "f16.gemv_nk_rms": "ks4x4v8", "f16.rms_gemv_fused": "2"},
            # one-loop SwiGLU GEMM (2026-11-30, E2E L8.10 K1: A staged once per K step for gate and up)
            {"f16.swiglu_one_loop": "1"}, {"f16.swiglu_one_loop": "1", "f16.steel_big_min_rows": "64"},
            # 128x64 big tiles incl. their SwiGLU twins (2026-11-30, L8.10 S2), forced from 64 rows
            {"f16.steel_big": "128x64x32_4x2", "f16.steel_big_min_rows": "64"},
            {"f16.steel_big": "128x64x16_4x2", "f16.steel_big_min_rows": "64"},
            {"f16.gemv_nk": "ks8x1", "f16.gemv_nk_rms": "ks4x2", "f16.rms_gemv_fused": "2"},
            # the partial last M tile moved up to end at row M (aligned loads, sliced store; f16.steel_shift_m)
            {"f16.steel_shift_m": "1"}, {"f16.steel_shift_m": "1", "f16.swiglu_split": "rows<=64:split; *:fused"},
            {"f16.steel_shift_m": "1", "f16.steel_splitk": "512"},
            # MPS's NDArray matmul for [N, K] GEMMs from 2 rows (plain and residual via its third source; I4.60d)
            {"gpu.native_apple_kernels": "1", "f16.mps_gemm_min_rows": "2"},
            {"gpu.native_apple_kernels": "1", "f16.mps_gemm_min_rows": "2", "f16.steel_big_min_rows": "0"},
            # Apple10+ tensor-op split-K for K >= 3 max(M, N) (I4.57; ignored without tensor ops)
            {"f16.tensor_splitk": "2"}, {"f16.tensor_splitk": "4"}, {"f16.tensor_splitk": "2", "f16.tensor_splitk_bk": "256"}, {"f16.tensor_splitk": "2", "f16.tensor_splitk_grid1d": "1"}, {"f16.tensor_splitk": "4", "f16.tensor_splitk_grid1d": "1", "f16.tensor_sk_shift": "1"}, {"f16.tensor_splitk": "2", "f16.tensor_sk_shift": "1"}, {"f16.tensor_splitk": "4", "f16.tensor_splitk_grid1d": "1", "f16.tensor_sk_vb": "1"}, {"f16.tensor_splitk": "4", "f16.tensor_splitk_grid1d": "1", "f16.tensor_sk_spec": "1"}, {"f16.tensor_splitk": "2", "f16.tensor_splitk_grid1d": "1", "f16.tensor_sk_spec": "1", "f16.tensor_sk_shift": "1"}, {"f16.tensor_splitk": "2", "f16.tensor_splitk_grid1d": "1", "f16.tensor_sk_spec": "1", "f16.tensor_sk_shift": "half"}, {"f16.tensor_splitk": "4", "f16.tensor_splitk_grid1d": "1", "f16.tensor_sk_spec": "shift", "f16.tensor_sk_shift": "half"}, {"f16.tensor_splitk": "4", "f16.tensor_splitk_grid1d": "1", "f16.tensor_splitk_bk": "256"},
            # llama.cpp's few-row MMA structure for 2 <= M <= 16 (lk_f16o_gemm_fr, L14)
            {"f16.gemm_few_max_rows": "16"}, {"f16.gemm_few_max_rows": "48"}, {"f16.gemm_few2_max_rows": "48"}, {"f16.tensor_kernel": "naxr"}, {"f16.tensor_fast": "1"},
            # one MPP op per threadgroup, A / B device views (lk_f16t_gemm_mpp, f16.tensor_mpp, 2026-12-10; Apple10+ only)
            *[{"f16.gemm": "tensor", "f16.tensor_mpp": "2-4096", "f16.tensor_mpp_tile": t, "f16.tensor_mpp_bk": bk, "f16.tensor_mpp_sg": sg}
              for t, bk, sg in (("64x64", "64", "4"), ("128x64", "64", "4"), ("32x64", "64", "1"), ("128x128", "64", "4"),
                                ("64x64", "128", "4"), ("64x64", "64", "2"))],
            {"f16.gemm": "tensor", "f16.tensor_vb": "1"}, {"f16.gemm": "tensor", "f16.tensor_vb": "1", "f16.tensor_tile": "128x128"},
            # half4 fragment loads + half4 full-tile epilogue (f16.tensor_v4, 2026-12-11; Apple10+ only)
            {"f16.gemm": "tensor", "f16.tensor_v4": "1"}, {"f16.gemm": "tensor", "f16.tensor_v4": "1", "f16.tensor_tile": "128x128"},
            {"f16.gemm": "tensor", "f16.tensor_v4": "1", "f16.tensor_tile": "64x64"},
            # NAX tiles with BK 256 (MLX's small-device K step; 2026-12-10)
            {"f16.tensor_bk": "256"}, {"f16.tensor_bk": "256", "f16.tensor_tile": "64x64"},
            {"f16.gemm_own": "1"}, {"f16.gemm_own": "1", "f16.steel_big_min_rows": "256"},
            # half A / B fragments, float accumulators (own core lkm::HalfFrag, 2026-12-03)
            {"f16.gemm_frag16": "1"}, {"f16.gemm_frag16": "1", "f16.steel_big_min_rows": "64"},
            # fused SwiGLU on the loader-interleaved [gate ; up] view (f16.swiglu_il, 2026-12-03), every tile
            *[{"f16.swiglu_il": t, "f16.swiglu_split": "off"} for t in ("64x64x16_1x2", "64x64x32_2x2", "32x64x32_2x2", "32x32x32_2x2")],
            {"f16.gemm_own": "1", "f16.gemm_own_tile": "48x48", "f16.steel_big_min_rows": "64"}, {"f16.gemm_own": "1", "f16.gemm_own_tile": "64x32", "f16.steel_big_min_rows": "64"}, {"f16.gemm_own": "1", "f16.gemm_own_tile": "32x64", "f16.steel_big_min_rows": "64"},
            {"f16.gemm_own": "1", "f16.gemm_own_tile": "direct_64x64_k1", "f16.steel_big_min_rows": "64"},
            {"f16.gemm_own": "1", "f16.gemm_own_tile": "db_64x64", "f16.steel_big_min_rows": "64"},
            {"f16.gemm_own": "1", "f16.gemm_own_tile": "direct_64x128_k1", "f16.steel_big_min_rows": "64"},
            {"f16.gemm_own": "1", "f16.gemm_own_tile": "direct_32x32_k2", "f16.steel_big_min_rows": "32"},
            {"f16.gemm_own": "1", "f16.gemm_own_swiglu1": "1"}, {"f16.gemm_own": "1", "f16.gemm_own_swiglu1": "1", "f16.steel_big_min_rows": "64"}]


def _data(m, k, n, seed):
    r = np.random.default_rng(seed)
    x = (r.standard_normal((m, k)) * 3).astype(np.float16)
    g = (1 + 0.3 * r.standard_normal(k)).astype(np.float16)
    w = (r.standard_normal((n, k)) / np.sqrt(k)).astype(np.float16)  # [N, K]
    res = r.standard_normal((m, n)).astype(np.float16)
    return x, g, w, res


def _gemm_ref(x, w):
    """float64 x @ w^T and the float accumulation term 2^-22 sqrt(K) rss(x_k w_k) per element."""
    x64, w64 = x.astype(np.float64), w.astype(np.float64)
    ref = x64 @ w64.T
    rss = np.sqrt((x64 ** 2) @ (w64 ** 2).T)
    return ref, 2.0 ** -22 * np.sqrt(x.shape[1]) * rss


def _rms_epi_term(h, w):
    """f16.rms_gemm_epi rounds x * g to half (A load) and scales the float sum by rstd, instead of the two-step
    half(g * half(x * rstd)): the GEMM input differs from the exact normalized row by <= 2 half ulps per element."""
    h64 = np.abs(h.astype(np.float64))
    ulp = np.exp2(np.floor(np.log2(np.maximum(h64, 2.0 ** -14))) - 10)
    return (2 * ulp) @ np.abs(w.astype(np.float64)).T


def _check(got, ref, tol, what):
    err = np.abs(got.astype(np.float64) - ref)
    bad = err > tol
    assert not bad.any(), f"{what}: {bad.sum()} elements out of bound, worst err/tol {np.max(err / tol):.3g}"


def _types(*a):
    return [lk.TensorType(lk.f16, list(t.shape)) for t in a]


@pytest.mark.parametrize("opts", VARIANTS, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default")
@pytest.mark.parametrize("m,k,n", SHAPES)
def test_gemm_add_nk(m, k, n, opts, device_name):
    if opts and device_name not in ("mac", "iphone"):  # the options travel with the model to the phone (I4.50)
        pytest.skip("kernel variants: Mac in-process or the phone's runtime_options")
    x, _, w, res = _data(m, k, n, m + 3 * k + n)

    def fn(x_, w_, r_):
        return lk.ops.to_cpu(F.gemm_add_nk_opt_f16_gpu(lk.ops.to_gpu(x_), lk.ops.to_gpu(w_), lk.ops.to_gpu(r_)))
    got = lk.compile(fn, input_types=_types(x, w, res), options=opts)(x, w, res).numpy()
    ref, term = _gemm_ref(x, w)
    ref = ref + res.astype(np.float64)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"gemm_add_nk {m}x{k}x{n} {opts}")


def _exact_h(x, g, eps=1e-6):
    """The normalized row without intermediate rounding (f16.rms_gemv_fused = 2 folds rmsnorm into the GEMV's single
    pass: no half-rounded normalized row; its error vs exact math is below the two-step path's)."""
    xd = x.astype(np.float64)
    return xd / np.sqrt((xd * xd).mean(-1, keepdims=True) + eps) * g.astype(np.float64)


def _rms_run(swiglu, x, g, w, opts):
    op = F.rmsnorm_gemm_swiglu_nk_opt_f16_gpu if swiglu else F.rmsnorm_gemm_nk_opt_f16_gpu

    def fn(x_, g_, w_):
        xs, gs, ws = (lk.ops.to_gpu(t) for t in (x_, g_, w_))
        y = op(xs, gs, ws, 1e-6)  # the workspace is a scratch buffer (not returned)
        return lk.ops.to_cpu(y), lk.ops.to_cpu(F.rmsnorm_f16_gpu(xs, gs, 1e-6))
    a, h = lk.compile(fn, input_types=_types(x, g, w), options=opts)(x, g, w)
    return a.numpy(), h.numpy()


@pytest.mark.parametrize("opts", VARIANTS, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default")
@pytest.mark.parametrize("m,k,n", SHAPES)
def test_rmsnorm_gemm_nk(m, k, n, opts, device_name):
    if opts and device_name not in ("mac", "iphone"):  # the options travel with the model to the phone (I4.50)
        pytest.skip("kernel variants: Mac in-process or the phone's runtime_options")
    x, g, w, _ = _data(m, k, n, m + 5 * k + n)
    got, h = _rms_run(False, x, g, w, opts)
    if opts.get("f16.rms_gemv_fused") == "2" and m == 1 and k % 16 == 0:  # else the two-step fallback
        h = _exact_h(x, g)
    ref, term = _gemm_ref(h, w)
    if opts.get("f16.rms_gemm_epi") and m > 1:
        h = _exact_h(x, g)
        term = term + _rms_epi_term(h, w)
    _check(got, ref, U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + term, f"rmsnorm_gemm_nk {m}x{k}x{n} {opts}")


@pytest.mark.parametrize("opts", VARIANTS, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default")
@pytest.mark.parametrize("m,k,n", SWIGLU)
def test_rmsnorm_gemm_swiglu_nk(m, k, n, opts, device_name):
    if opts and device_name not in ("mac", "iphone"):  # the options travel with the model to the phone (I4.50)
        pytest.skip("kernel variants: Mac in-process or the phone's runtime_options")
    x, g, w, _ = _data(m, k, 2 * n, m + 13 * k + n)
    got, h = _rms_run(True, x, g, w, opts)
    if opts.get("f16.rms_gemv_fused") == "2" and m == 1 and k % 16 == 0:  # else the two-step fallback
        h = _exact_h(x, g)
    ref2, term2 = _gemm_ref(h, w)
    gt, ut = ref2[:, :n], ref2[:, n:]
    eg, eu = term2[:, :n], term2[:, n:]
    silu = gt / (1 + np.exp(-gt))
    ref = silu * ut
    tol = U * (1 + 2.0 ** -10) * np.abs(ref) + SUB + 1.1 * np.abs(ut) * eg + np.abs(silu) * eu + 1e-30
    _check(got, ref, tol, f"rmsnorm_gemm_swiglu_nk {m}x{k}x{n} {opts}")
