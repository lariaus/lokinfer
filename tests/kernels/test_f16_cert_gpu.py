"""Phase 3 P11: lm_head_argmax_cert_opt_f16_gpu (certified 6-bit screen + exact rescore) must return exactly the dense
LM head's argmax (lm_head_last_opt_f16_gpu + torch.argmax), for both dense kernel variants (f16.lm_head_ks), including
ties, NaN and the forced fallback (every row survives). docs/impl-notes/phase3-perf-ideas.md P11."""
import numpy as np
import pytest
import torch

import lokinfer as lk
from lokinfer.ops import f16_gpu as F
from models.qwen3_asr.model import cert_tables

KS = [None, "4x2", "8x1"]


def _models(V, D, ks):
    opts = {"f16.lm_head_ks": ks} if ks else None
    gpu = lk.ops.to_gpu
    dense = lk.compile(lambda x, t: lk.ops.to_cpu(F.lm_head_last_opt_f16_gpu(gpu(x), gpu(t))),
                       input_types=[lk.TensorType(lk.f16, [1, D]), lk.TensorType(lk.f16, [V, D])], options=opts)
    cert = lk.compile(lambda x, t, c, s, n: lk.ops.to_cpu(F.lm_head_argmax_cert_opt_f16_gpu(gpu(x), gpu(t), gpu(c), gpu(s), gpu(n))),
                      input_types=[lk.TensorType(lk.f16, [1, D]), lk.TensorType(lk.f16, [V, D]),
                                   lk.TensorType(lk.i32, [V, D * 3 // 16]), lk.TensorType(lk.f16, [V, D // 64]),
                                   lk.TensorType(lk.f32, [V, 2])], options=opts)
    return dense, cert


def C(a):
    return lk.from_numpy(np.ascontiguousarray(a))


def _check(table, xs, ks):
    V, D = table.shape
    dense, cert = _models(V, D, ks)
    codes, scales, norms = cert_tables(table)
    for x in xs:
        logits = dense(C(x), C(table)).numpy()
        want = int(torch.argmax(torch.from_numpy(logits.reshape(-1))))
        got = int(cert(C(x), C(table), C(codes), C(scales), C(norms)).numpy()[0])
        assert got == want, (got, want, logits.reshape(-1)[[got, want]])


def test_unpack_roundtrip():
    r = np.random.default_rng(0)
    t = (r.standard_normal((37, 128)) * 0.05).astype(np.float16)
    t[3, :64] = 0  # an all-zero group (scale 1)
    codes, scales, norms = cert_tables(t)
    w = codes.view(np.uint32).reshape(37, 2, 12)
    q = np.empty((37, 2, 64))
    for k in range(64):
        b = 6 * k
        u = w[:, :, b // 32] >> np.uint32(b % 32)
        if b % 32 > 26:
            u = u | (w[:, :, b // 32 + 1] << np.uint32(32 - b % 32))
        q[:, :, k] = (u & 63).astype(np.int64) - 32
    deq = (q * scales.astype(np.float64)[:, :, None]).reshape(37, 128)
    e = t.astype(np.float64) - deq
    assert np.all(np.abs(q) <= 31)
    assert np.all(np.linalg.norm(e, axis=1) <= norms[:, 1])
    assert np.all(np.linalg.norm(t.astype(np.float64), axis=1) <= norms[:, 0])
    assert np.all(np.abs(e) <= scales.astype(np.float64).repeat(64, 1) / 2 + 1e-12)


@pytest.mark.parametrize("ks", KS)
def test_random_tables(ks):
    r = np.random.default_rng(1)
    table = (r.standard_normal((5000, 2048)) * 0.03).astype(np.float16)
    xs = [(r.standard_normal((1, 2048)) * s).astype(np.float16) for s in (0.5, 2.0, 8.0) for _ in range(4)]
    _check(table, xs, ks)


@pytest.mark.parametrize("ks", KS)
def test_ties_nan_and_fallback(ks):
    r = np.random.default_rng(2)
    table = (r.standard_normal((3000, 2048)) * 0.03).astype(np.float16)
    table[2000] = table[17]  # an exact tie with a lower row: the first row must win
    x = table[17:18].astype(np.float32).astype(np.float16) * np.float16(40)
    xs = [x, np.zeros((1, 2048), np.float16),  # all scores 0: every row survives -> fallback, row 0 wins
          np.full((1, 2048), np.nan, np.float16)]  # NaN: torch picks the first NaN (row 0)
    table2 = table.copy()
    table2[[5, 900]] = table2[2999]  # three equal best rows when x = table[2999] direction
    _check(table, xs, ks)
    _check(table2, [table2[2999:3000] * np.float16(30)], ks)


@pytest.mark.parametrize("ks", ["4x2"])
def test_real_lm_head(ks):
    from pathlib import Path
    from models.qwen3_asr import model as M
    if not Path(M.CERT_DIR, "DONE").exists():
        pytest.skip("no cert tables (models.qwen3_asr.model.fold_cert)")
    sd = M.load_weights_opt()
    table = np.asarray(sd["embed"])
    V, D = table.shape
    dense, cert = _models(V, D, ks)
    codes, scales, norms = (np.asarray(sd[f"embed.cert.{n}"]) for n in ("codes", "scales", "norms"))
    r = np.random.default_rng(3)
    for i in range(12):  # rows near the table's own directions (realistic winners) and random ones
        x = (table[r.integers(V)] * 60 + r.standard_normal(D) * (0.2 if i % 2 else 2.0)).astype(np.float16)[None]
        logits = dense(C(x), C(table)).numpy()
        want = int(torch.argmax(torch.from_numpy(logits.reshape(-1))))
        assert int(cert(C(x), C(table), C(codes), C(scales), C(norms)).numpy()[0]) == want


@pytest.mark.parametrize("ks", KS)
def test_rmsnorm_cert_equals_rmsnorm_then_cert(ks):
    """rmsnorm_lm_head_argmax_cert_opt (S10, 2026-12-09) == rmsnorm_f16_gpu + the dense head's argmax, on hidden rows
    at the model's scale (|x| ~ 160 before the norm), incl. the last of several rows and a near-tie."""
    V, D = 4099, 2048
    r = np.random.default_rng(11)
    table = (r.standard_normal((V, D)) * 0.02).astype(np.float16)
    g = (1 + 0.2 * r.standard_normal(D)).astype(np.float16)
    opts = {"f16.lm_head_ks": ks} if ks else None
    gpu = lk.ops.to_gpu
    ref = lk.compile(lambda x, g_, t: lk.ops.to_cpu(F.lm_head_last_opt_f16_gpu(F.rmsnorm_f16_gpu(gpu(x), gpu(g_), 1e-6), gpu(t))),
                     input_types=[lk.TensorType(lk.f16, [3, D]), lk.TensorType(lk.f16, [D]), lk.TensorType(lk.f16, [V, D])],
                     options=opts)
    fused = lk.compile(lambda x, g_, t, c, s, n: lk.ops.to_cpu(F.rmsnorm_lm_head_argmax_cert_opt_f16_gpu(
        gpu(x), gpu(g_), gpu(t), gpu(c), gpu(s), gpu(n), 1e-6)),
        input_types=[lk.TensorType(lk.f16, [3, D]), lk.TensorType(lk.f16, [D]), lk.TensorType(lk.f16, [V, D]),
                     lk.TensorType(lk.i32, [V, D * 3 // 16]), lk.TensorType(lk.f16, [V, D // 64]),
                     lk.TensorType(lk.f32, [V, 2])], options=opts)
    codes, scales, norms = cert_tables(table)
    for i in range(6):
        x = (r.standard_normal((3, D)) * 3.5).astype(np.float16)
        if i >= 3:  # a clear winner: the hidden row close to a table row (the real decode regime)
            x[-1] = (table[17 * i] * 300 + r.standard_normal(D) * 0.5).astype(np.float16)
        logits = ref(C(x), C(g), C(table)).numpy().reshape(-1)
        want = int(torch.argmax(torch.from_numpy(logits)))
        got = int(fused(C(x), C(g), C(table), C(codes), C(scales), C(norms)).numpy()[0])
        assert got == want, (i, got, want, logits[[got, want]])


@pytest.mark.parametrize("ks", ["4x1", "4x2", "4x4", "8x1", "8x2", "4x4v8", "8x2v8", "4x8v8"])
def test_rmsnorm_dense_head_equals_rmsnorm_then_dense(ks):
    """f16.cert_dense on the fused rmsnorm + head op (lk_f16o_lm_head_ks_rms, 2026-12-09): the same token as
    rmsnorm_f16_gpu + the dense head's argmax, for every K-split shape with NSG * 512 >= D."""
    V, D = 4099, 2048
    r = np.random.default_rng(13)
    table = (r.standard_normal((V, D)) * 0.02).astype(np.float16)
    g = (1 + 0.2 * r.standard_normal(D)).astype(np.float16)
    opts = {"f16.lm_head_ks": ks, "f16.cert_dense": "1"}
    gpu = lk.ops.to_gpu
    ref = lk.compile(lambda x, g_, t: lk.ops.to_cpu(F.lm_head_last_opt_f16_gpu(F.rmsnorm_f16_gpu(gpu(x), gpu(g_), 1e-6), gpu(t))),
                     input_types=[lk.TensorType(lk.f16, [3, D]), lk.TensorType(lk.f16, [D]), lk.TensorType(lk.f16, [V, D])],
                     options={"f16.lm_head_ks": ks})
    fused = lk.compile(lambda x, g_, t, c, s, n: lk.ops.to_cpu(F.rmsnorm_lm_head_argmax_cert_opt_f16_gpu(
        gpu(x), gpu(g_), gpu(t), gpu(c), gpu(s), gpu(n), 1e-6)),
        input_types=[lk.TensorType(lk.f16, [3, D]), lk.TensorType(lk.f16, [D]), lk.TensorType(lk.f16, [V, D]),
                     lk.TensorType(lk.i32, [V, D * 3 // 16]), lk.TensorType(lk.f16, [V, D // 64]),
                     lk.TensorType(lk.f32, [V, 2])], options=opts)
    codes, scales, norms = cert_tables(table)
    for i in range(6):
        x = (r.standard_normal((3, D)) * 3.5).astype(np.float16)
        if i >= 3:
            x[-1] = (table[17 * i] * 300 + r.standard_normal(D) * 0.5).astype(np.float16)
        logits = ref(C(x), C(g), C(table)).numpy().reshape(-1)
        want = int(torch.argmax(torch.from_numpy(logits)))
        got = int(fused(C(x), C(g), C(table), C(codes), C(scales), C(norms)).numpy()[0])
        assert got == want, (ks, i, got, want, logits[[got, want]])
