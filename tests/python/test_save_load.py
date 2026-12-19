"""Export (.lkm, internalized weights) and reload."""
import numpy as np
import pytest

import lokinfer as lk
from lokinfer import ops


@pytest.mark.parametrize("dev", ["cpu", "gpu"])
def test_save_load_with_captured_weights(tmp_path, dev):
    w = lk.randn(16, 8, seed=3, device=dev)  # constants live on the device that uses them
    b = lk.randn(4, 8, seed=4, device=dev)
    gemm = ops.gemm_f32_cpu if dev == "cpu" else ops.gemm_f32_gpu
    add = ops.add_f32_cpu if dev == "cpu" else ops.add_f32_gpu

    def fn(x):
        return add(gemm(x, w), b)

    x = lk.randn(4, 16, seed=5)
    model = lk.compile(fn, inputs=[x])
    ref = model(x).numpy().copy()
    path = tmp_path / "m.lkm"
    model.save(path)
    del model, w, b  # the file must be self-contained
    loaded = lk.load(path)
    np.testing.assert_array_equal(loaded(x).numpy(), ref)
    assert "const.internal" in loaded.ir_text()
    assert "const.external" not in loaded.ir_text()


def test_load_rejects_garbage(tmp_path):
    p = tmp_path / "bad.lkm"
    p.write_bytes(b"not a model")
    with pytest.raises(RuntimeError, match="lkm"):
        lk.load(p)


def test_gpu_alias_constants_run_and_split_in_place(tmp_path):
    """from_numpy(device="gpu", alias=True): a GPU constant over the array's own memory (here a memory-mapped .npy, as
    a model fold): the graph runs as with a GPU copy, and lkm_split's views point into the mapping (no copy)."""
    from lokinfer import _lokinfer as _C

    rng = np.random.default_rng(0)
    np.save(tmp_path / "w.npy", rng.standard_normal((16, 8)).astype(np.float32))
    wm = np.load(tmp_path / "w.npy", mmap_mode="r")
    x = lk.randn(4, 16, seed=5)
    wa = lk.from_numpy(wm, device="gpu", alias=True)
    assert wa.device == "gpu"
    aliased = lk.compile(lambda x: ops.gemm_f32_gpu(x, wa), inputs=[x])
    copied = lk.compile(lambda x: ops.gemm_f32_gpu(x, lk.from_numpy(np.array(wm), device="gpu")), inputs=[x])
    np.testing.assert_array_equal(aliased(x).numpy(), copied(x).numpy())
    _, views = _C.lkm_split(aliased._model, aliased._externals)
    assert [v.__array_interface__["data"][0] for v in views] == [wm.__array_interface__["data"][0]]
    with pytest.raises(ValueError, match="alias"):
        lk.from_numpy(wm, alias=True)  # CPU: a plain from_numpy is already zero-copy
    with pytest.raises(ValueError, match="alias"):
        lk.from_numpy(np.asarray(wm)[:, ::2], device="gpu", alias=True)  # strided
