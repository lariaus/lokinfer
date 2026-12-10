"""rmsnorm_lm_head_last_opt_f16_gpu (S10, 2026-12-10): the prefill head with the final RMSNorm folded in (one dispatch).
Same token as rmsnorm_f16_gpu + lm_head_last_opt (argmax), logits within the norm's 1-ulp rounding difference."""
import numpy as np
import pytest

import lokinfer as lk
from lokinfer.ops import f16_gpu as F


@pytest.mark.parametrize("ks", ["4x2", "4x4", "4x4v8", "4x8v8", "8x2v8", "2x8v8"])
def test_rms_head_matches_norm_then_head(ks):
    V, D = 4099, 2048
    r = np.random.default_rng(29)
    table = (r.standard_normal((V, D)) * 0.02).astype(np.float16)
    g = (1 + 0.2 * r.standard_normal(D)).astype(np.float16)
    gpu, cpu = lk.ops.to_gpu, lk.ops.to_cpu
    T = lambda *s: lk.TensorType(lk.f16, list(s))
    opts = {"f16.lm_head_ks": ks}
    fused = lk.compile(lambda x, g_, t: cpu(F.rmsnorm_lm_head_last_opt_f16_gpu(gpu(x), gpu(g_), gpu(t), 1e-6)),
                       input_types=[T(3, D), T(D), T(V, D)], options=opts)
    ref = lk.compile(lambda x, g_, t: cpu(F.lm_head_last_opt_f16_gpu(F.rmsnorm_f16_gpu(gpu(x), gpu(g_), 1e-6), gpu(t))),
                     input_types=[T(3, D), T(D), T(V, D)], options=opts)
    for i in range(4):
        x = (r.standard_normal((3, D)) * 3.5).astype(np.float16)
        if i >= 2:
            x[-1] = (table[31 * i] * 300 + r.standard_normal(D) * 0.5).astype(np.float16)
        a = fused(*(lk.from_numpy(v) for v in (x, g, table))).numpy().reshape(-1)
        b = ref(*(lk.from_numpy(v) for v in (x, g, table))).numpy().reshape(-1)
        assert np.allclose(a, b, rtol=2e-3, atol=2e-3 * float(np.abs(b).max())), (ks, i, float(np.abs(a - b).max()))
        if i >= 2:
            assert int(np.argmax(a)) == int(np.argmax(b)), (ks, i)

