"""rmsnorm_row_opt_f16_gpu (S10, 2026-12-10): rmsnorm_f16_gpu's math on one row on the 256-thread kernel: the same
rounding y = f16(g * f16(x * r)) with its own sum order -> within 1 f16 ulp of rmsnorm_f16_gpu, and exact vs a float64
reference up to that one rounding step."""
import numpy as np
import pytest

import lokinfer as lk
from lokinfer.ops import f16_gpu as F


@pytest.mark.parametrize("d", [2048, 1024, 4096, 64])
@pytest.mark.parametrize("scale", [0.02, 3.5, 160.0])
def test_rms_row_matches_rmsnorm(d, scale):
    r = np.random.default_rng(d + int(scale))
    x = (r.standard_normal((1, d)) * scale).astype(np.float16)
    g = (1 + 0.2 * r.standard_normal(d)).astype(np.float16)
    T = lambda a: lk.TensorType(lk.f16, list(a.shape))
    gpu = lk.ops.to_gpu
    row = lk.compile(lambda x_, g_: lk.ops.to_cpu(F.rmsnorm_row_opt_f16_gpu(gpu(x_), gpu(g_), 1e-6)), input_types=[T(x), T(g)])
    ref = lk.compile(lambda x_, g_: lk.ops.to_cpu(F.rmsnorm_f16_gpu(gpu(x_), gpu(g_), 1e-6)), input_types=[T(x), T(g)])
    a = row(lk.from_numpy(x), lk.from_numpy(g)).numpy().astype(np.float32)
    b = ref(lk.from_numpy(x), lk.from_numpy(g)).numpy().astype(np.float32)
    ulp = np.abs(np.spacing(b.astype(np.float16)).astype(np.float32))
    assert np.all(np.abs(a - b) <= ulp + 1e-12), float(np.max(np.abs(a - b) / np.maximum(ulp, 1e-30)))
    x64 = x.astype(np.float64)
    want = (g.astype(np.float64) * (x64 / np.sqrt((x64 ** 2).mean() + 1e-6))).astype(np.float32)
    assert np.allclose(a, want, rtol=2e-3, atol=1e-3)


def test_rms_row_rejects_several_rows():
    with pytest.raises(Exception):
        lk.compile(lambda x_, g_: F.rmsnorm_row_opt_f16_gpu(lk.ops.to_gpu(x_), lk.ops.to_gpu(g_)),
                   input_types=[lk.TensorType(lk.f16, [2, 64]), lk.TensorType(lk.f16, [64])])
