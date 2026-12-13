"""Llama-3.2-1B decode megakernel, pyramid levels 1-2 (docs/megakernels/llama3-1b-iphone-plan.md, K3): every task body
against the graph kernel it replaces, BIT FOR BIT, on the same inputs, at the plan's decode contexts.

Weights: random f16 at the real shapes (one layer, reused for every layer slot), so no checkpoint is needed. The graph
reference and the megakernel use the same runtime settings (the iPhone's, so the same graph kernels on the Mac too).
Run: pytest tests/megakernels --run-megakernels [--device=iphone] on a LOKINFER_BUILD_MEGAKERNELS=ON build."""
import numpy as np
import pytest

import lokinfer as lk
from lokinfer import megakernels as MK
from lokinfer.graph import current_graph
from lokinfer.ops._def import _as_value

pytestmark = pytest.mark.megakernels

F = lk.ops.f16_gpu
D, QKV, FF, V, W, EPS = 2048, 3072, 8192, 1000, 512, 1e-5
CONTEXTS = [128, 1024, 1536, 4096, 8320]  # plan section 5 fast loop: short, TR from 1024, 12 / 16 / 17 splits
OPTS = {k: v for k, v in lk.runtime_options("llama3", "iphone-gpu").items() if not k.startswith("model.")}
OPTS["mk.attn_splits"] = "0"  # the graph's split rule: tasks bit for bit against the unchanged graph


def _weights():
    r = np.random.default_rng(7)

    def h(*shape, s):
        return (r.standard_normal(shape, dtype=np.float32) * s).astype(np.float16)
    w = {"ln1": (1 + 0.1 * r.standard_normal(D)).astype(np.float16), "qkv": h(QKV, D, s=0.03),
         "o": h(D, D, s=0.03), "ln2": (1 + 0.1 * r.standard_normal(D)).astype(np.float16),
         "gateup": h(2 * FF, D, s=0.03), "down": h(D, FF, s=0.015), "embed": h(V, D, s=1.0),
         "norm": (1 + 0.1 * r.standard_normal(D)).astype(np.float16)}
    from models.llama3.model import rope_inv_freq
    w["inv"] = np.ascontiguousarray(rope_inv_freq("1b"), np.float32)
    return {k: lk.from_numpy(np.ascontiguousarray(v), device="gpu") for k, v in w.items()}


@pytest.fixture(scope="module")
def wts():
    return _weights()


def _kv(c, seed):
    """f16[16, 2, c + 1, 512]: layers 0-1 rows 0 .. c-1 random (the context), the rest zero."""
    a = np.zeros((16, 2, c + 1, W), np.float16)
    r = np.random.default_rng(seed)
    a[:2, :, :c] = (r.standard_normal((2, 2, c, W), dtype=np.float32) * 0.5).astype(np.float16)
    return a


def _view(kv, layer, which):
    g = current_graph()
    p = lk.Sym("P")
    return g.view(_as_value(g, kv), lk.MutableType(lk.f16, [p, W]), (2 * layer + which) * p * W)


def _layer(wt, h, pos, kv, i):
    qkv = F.rmsnorm_gemm_nk_opt_f16_gpu(h, wt["ln1"], wt["qkv"], EPS)
    att = F.attention_rope_kv_opt_f16_gpu(qkv, wt["inv"], pos, _view(kv, i, 0), _view(kv, i, 1), q_heads=32, kv_heads=8)
    h = F.gemm_add_nk_opt_f16_gpu(att, wt["o"], h)
    mlp = F.rmsnorm_gemm_swiglu_nk_opt_f16_gpu(h, wt["ln2"], wt["gateup"], EPS)
    return qkv, att, mlp, F.gemm_add_nk_opt_f16_gpu(mlp, wt["down"], h)


def _types():
    return [lk.TensorType(lk.i64, [1]), lk.TensorType(lk.i64, [1]), lk.MutableType(lk.f16, [16, 2, lk.Sym("P"), W])]


def _layer_args(wt):
    return [wt[k] for _ in range(16) for k in ("ln1", "qkv", "o", "ln2", "gateup", "down")]


def _bits(x):
    return np.ascontiguousarray(x).view(np.uint16)


def _first_diff(a, b, what):
    a, b = _bits(a).ravel(), _bits(b).ravel()
    bad = np.flatnonzero(a != b)
    if bad.size:
        i = bad[0]
        pytest.fail(f"{what}: {bad.size} / {a.size} elements differ, first at {i}: "
                    f"{a[i:i+1].view(np.float16)} vs {b[i:i+1].view(np.float16)}")


@pytest.mark.parametrize("c", CONTEXTS)
def test_layer0_tasks_bitwise(wts, c):
    """One layer at position c: the scratch after phase 5 holds qkv, the attention output, mlp and the residual; plus
    the KV rows written at c. Each must equal the graph kernel's output bit for bit."""
    ids = lk.from_numpy(np.array([417], np.int64))
    pos = lk.from_numpy(np.array([c], np.int64))
    kv0 = _kv(c, c)

    def ref(i, p, kv):
        h = F.embedding_dev_f16_gpu(i, wts["embed"])
        return tuple(lk.ops.to_cpu(t) for t in _layer(wts, h, p, kv, 0))
    rm = lk.compile(lambda i, p, kv: ref(i, p, kv), input_types=_types(), options=OPTS)
    kv_ref = lk.from_numpy(kv0.copy(), device="gpu")
    qkv, att, mlp, h = (t.numpy() for t in rm(ids, pos, kv_ref))

    mm = lk.compile(lambda i, p, kv: lk.ops.to_cpu(MK.llama3_1b_layers_mk_debug_gpu(
        lk.ops.to_gpu(i), lk.ops.to_gpu(p), kv, wts["embed"], wts["inv"], wts["norm"], *_layer_args(wts), eps=EPS,
        layers=1, stop_layer=0, stop_phase=MK.L1B_PHASES["down"])), input_types=_types(), options=OPTS)
    kv_mk = lk.from_numpy(kv0.copy(), device="gpu")
    s = mm(ids, pos, kv_mk).numpy()
    _first_diff(s[D:D + QKV], qkv.ravel(), f"qkv C={c}")
    _first_diff(s[D + QKV:D + QKV + D], att.ravel(), f"attention C={c}")
    _first_diff(s[D + QKV + D:], mlp.ravel(), f"gate/up+SwiGLU C={c}")
    _first_diff(s[:D], h.ravel(), f"down+residual (after O+residual) C={c}")
    a, b = kv_ref.numpy(), kv_mk.numpy()
    _first_diff(b[0, :, c], a[0, :, c], f"KV row written at C={c}")
    np.testing.assert_array_equal(_bits(b), _bits(a))  # nothing else written


def test_full_step_two_layers_bitwise(wts):
    """A full step through 2 layers + the final RMSNorm (the op's real output) vs the graph, at C = 1536."""
    c = 1536
    ids = lk.from_numpy(np.array([5], np.int64))
    pos = lk.from_numpy(np.array([c], np.int64))
    kv0 = _kv(c, 3)

    def ref(i, p, kv):
        h = F.embedding_dev_f16_gpu(i, wts["embed"])
        for li in range(2):
            h = _layer(wts, h, p, kv, li)[3]
        return lk.ops.to_cpu(F.rmsnorm_f16_gpu(h, wts["norm"], EPS))
    rm = lk.compile(ref, input_types=_types(), options=OPTS)
    kv_ref = lk.from_numpy(kv0.copy(), device="gpu")
    want = rm(ids, pos, kv_ref).numpy()
    mm = lk.compile(lambda i, p, kv: lk.ops.to_cpu(MK.llama3_1b_layers_mk_debug_gpu(
        lk.ops.to_gpu(i), lk.ops.to_gpu(p), kv, wts["embed"], wts["inv"], wts["norm"], *_layer_args(wts), eps=EPS,
        layers=2, stop_layer=-1, stop_phase=0)), input_types=_types(), options=OPTS)
    kv_mk = lk.from_numpy(kv0.copy(), device="gpu")
    got = mm(ids, pos, kv_mk).numpy()[:D]
    _first_diff(got, want.ravel(), "final normed row (2 layers)")
    np.testing.assert_array_equal(_bits(kv_mk.numpy()), _bits(kv_ref.numpy()))
