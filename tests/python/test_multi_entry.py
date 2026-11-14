"""Multi-entry models (lk.compile_multi; docs/compiler.md "Multiple entry points"): several exec regions over the same
weights, init (hoisted weight transforms) run once and shared."""
import numpy as np
import pytest

import lokinfer as lk
from lokinfer import ops
from lokinfer.types import TensorType


def _ops(dev):
    return {k: getattr(ops, f"{k}_f32_{dev}") for k in ("gemm", "add", "transpose")}


@pytest.mark.parametrize("dev", ["cpu", "gpu"])
def test_two_entries_share_weights_and_init(dev):
    o = _ops(dev)
    w = lk.randn(8, 16, seed=3, device=dev)  # used transposed: transpose(w) is weight-only work, hoisted into init
    b = lk.randn(4, 8, seed=4, device=dev)

    def main(x):  # [4, 16] -> [4, 8]
        return o["add"](o["gemm"](x, o["transpose"](w)), b)

    def step(x):  # [1, 16] -> ([1, 8], [1, 8]): a second entry, other shapes, same weights
        y = o["gemm"](x, o["transpose"](w))
        return y, o["add"](y, y)

    m = lk.compile_multi({"main": (main, [TensorType(lk.f32, [4, 16])]),
                          "step": (step, [TensorType(lk.f32, [1, 16])])})
    assert m.entry_names == ["step"]
    assert m.num_external_constants == 2  # w and b, bound once although both entries capture w
    ir = m.ir_text()
    assert "exec @step(" in ir
    assert ir.count('kernel "transpose_f32') == 1, ir  # the shared weight transform runs once, in init

    x4, x1 = lk.randn(4, 16, seed=5), lk.randn(1, 16, seed=6)
    wn, bn = w.numpy(), b.numpy()
    np.testing.assert_allclose(m(x4).numpy(), x4.numpy() @ wn.T + bn, rtol=1e-5, atol=1e-5)
    s = m.entry("step")
    y, y2 = s(x1)
    np.testing.assert_allclose(y.numpy(), x1.numpy() @ wn.T, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(y2.numpy(), 2 * (x1.numpy() @ wn.T), rtol=1e-5, atol=1e-5)
    # interleaved calls (shared arena pools) stay correct
    for _ in range(3):
        np.testing.assert_allclose(m(x4).numpy(), x4.numpy() @ wn.T + bn, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(s(x1)[0].numpy(), x1.numpy() @ wn.T, rtol=1e-5, atol=1e-5)
    # submit() of an entry goes through the main model's worker (calls of one model never overlap)
    p1, p2 = m.submit(x4), s.submit(x1)
    np.testing.assert_allclose(p1.wait().numpy(), x4.numpy() @ wn.T + bn, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(p2.wait()[0].numpy(), x1.numpy() @ wn.T, rtol=1e-5, atol=1e-5)


def test_entry_errors():
    o = _ops("cpu")
    w = lk.randn(8, 16, seed=3)
    m = lk.compile_multi({"a": (lambda x: o["gemm"](x, o["transpose"](w)), [TensorType(lk.f32, [2, 16])]),
                          "b": (lambda x: o["gemm"](x, o["transpose"](w)), [TensorType(lk.f32, [3, 16])])})
    with pytest.raises(KeyError, match="no entry point"):
        m.entry("nope")
    with pytest.raises(RuntimeError, match="whole model"):
        m.entry("b").bake_init()
    with pytest.raises(ValueError, match="identifier"):
        lk.compile_multi({"a": (lambda x: x, [TensorType(lk.f32, [2])]), "b-c": (lambda x: x, [TensorType(lk.f32, [2])])})
    single = lk.compile(lambda x: o["gemm"](x, o["transpose"](w)), input_types=[TensorType(lk.f32, [2, 16])])
    assert single.entry_names == []


def test_multi_entry_save_load(tmp_path):
    o = _ops("cpu")
    w = lk.randn(8, 16, seed=3)
    m = lk.compile_multi({"a": (lambda x: o["gemm"](x, o["transpose"](w)), [TensorType(lk.f32, [2, 16])]),
                          "b": (lambda x: o["gemm"](x, o["transpose"](w)), [TensorType(lk.f32, [3, 16])])})
    x2, x3 = lk.randn(2, 16, seed=1), lk.randn(3, 16, seed=2)
    ra, rb = m(x2).numpy().copy(), m.entry("b")(x3).numpy().copy()
    path = tmp_path / "multi.lkm"
    m.save(path)
    del m, w
    loaded = lk.load(path)
    assert loaded.entry_names == ["b"]
    np.testing.assert_array_equal(loaded(x2).numpy(), ra)
    np.testing.assert_array_equal(loaded.entry("b")(x3).numpy(), rb)
