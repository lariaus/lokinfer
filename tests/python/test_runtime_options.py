"""Runtime options (docs/runtime.md "Runtime options"): settings through compile / load / set_options / the remote
executor, validation, and the per-model / device config file."""
import json

import numpy as np
import pytest

import lokinfer as lk
from lokinfer import ops
from lokinfer.remote import RemoteError


def _gpu_model(**kw):
    w = lk.randn(32, 16, seed=3, device="gpu")
    return lk.compile(lambda x: ops.add_f32_gpu(ops.gemm_f32_gpu(x, w), ops.gemm_f32_gpu(x, w)),
                      inputs=[lk.randn(8, 32, seed=4)], **kw)


def test_settings_are_known_and_documented():
    keys = {s["key"]: s for s in lk.runtime_settings()}
    for k in ("gpu.replay", "gpu.early_commit", "gpu.work_budget_gflop", "gpu.inflight", "f16.gemm",
              "f16.tensor_kernel", "f16.tensor_tile"):
        assert k in keys and keys[k]["env"].startswith("LOKINFER_") and keys[k]["help"]
    assert keys["gpu.inflight"]["scope"] == "process"


def test_compile_with_options_same_results():
    x = np.random.default_rng(0).standard_normal((8, 32)).astype(np.float32)
    ref = _gpu_model()(x).numpy()
    for opts in ({"gpu.early_commit": 0}, {"gpu.early_commit": 1, "gpu.work_budget_gflop": "0.000001"},
                 {"gpu.replay": 1}):
        m = _gpu_model(options=opts)
        assert m.options == {k: str(v) for k, v in opts.items()}
        np.testing.assert_array_equal(m(x).numpy(), ref)


def test_set_options_and_unknown_key():
    m = _gpu_model()
    x = np.ones((8, 32), np.float32)
    ref = m(x).numpy()
    m.set_options({"gpu.early_commit": 0})
    assert m.options == {"gpu.early_commit": "0"}
    np.testing.assert_array_equal(m(x).numpy(), ref)
    with pytest.raises(Exception, match="unknown runtime setting 'gpu.bogus'"):
        m.set_options({"gpu.bogus": 1})
    with pytest.raises(Exception, match="unknown runtime setting"):
        _gpu_model(options={"nope": 1})


def test_runtime_options_file(tmp_path):
    p = tmp_path / "runtime_options.json"
    p.write_text(json.dumps({"_comment": "x", "mac-gpu": {"gpu.early_commit": 4, "_why": "A/B 2026-11-09"}}))
    assert lk.runtime_options("any", "mac-gpu", path=p) == {"gpu.early_commit": "4"}
    assert lk.runtime_options("any", "iphone-gpu", path=p) == {}
    assert lk.runtime_options("no_such_model", "mac-gpu") == {}


def test_remote_load_with_options(remote_device):
    if not remote_device.supports("runtime_options"):
        pytest.skip("server predates runtime_options")
    x = np.random.default_rng(1).standard_normal((8, 32)).astype(np.float32)
    m = _gpu_model(options={"gpu.early_commit": 0})
    mid = remote_device.load(m)  # the model's own options travel with it
    (out,), _ = remote_device.run(mid, [x])
    np.testing.assert_allclose(out, m(x).numpy(), rtol=1e-6, atol=1e-6)
    with pytest.raises(RemoteError, match="unknown runtime setting"):
        remote_device.load(_gpu_model(), options={"gpu.bogus": "1"})


def test_model_file_runtime_options(tmp_path, monkeypatch):
    """runtime_options stored in the .lkm (save(runtime_options=...)) apply on the device they name, under the
    caller's settings; other devices' entries are ignored; unknown keys are refused at save."""
    import pytest
    from lokinfer import _lokinfer as _C

    monkeypatch.delenv("LOKINFER_GPU_EARLY_COMMIT", raising=False)
    monkeypatch.delenv("LOKINFER_GPU_COMMIT_GROWTH", raising=False)
    m = lk.compile(lambda x: ops.add_f32_cpu(x, x), input_types=[lk.TensorType(lk.f32, [2, 16])])
    here = _C.runtime_device_key(False)  # a CPU-only model
    other = "iphone-cpu" if here == "mac-cpu" else "mac-cpu"
    opts = {"_comment": "x", here: {"gpu.early_commit": "7", "_why_gpu.early_commit": "test"},
            other: {"gpu.early_commit": "9", "gpu.commit_growth": "3"}}
    path = tmp_path / "m.lkm"
    m.save(path, runtime_options=opts)
    loaded = lk.load(path)
    assert loaded.metadata() == {f"runtime_options.{here}.gpu.early_commit": "7",
                                 f"runtime_options.{other}.gpu.early_commit": "9",
                                 f"runtime_options.{other}.gpu.commit_growth": "3"}
    assert loaded._exe.setting("gpu.early_commit") == "7"
    assert loaded._exe.setting("gpu.commit_growth") == ""  # the other device's entry is not applied
    caller = lk.load(path, options={"gpu.early_commit": "2"})
    assert caller._exe.setting("gpu.early_commit") == "2"  # the caller's value wins
    x = lk.randn(2, 16, seed=1)
    np.testing.assert_array_equal(loaded(x).numpy(), m(x).numpy())
    with pytest.raises(ValueError, match="unknown setting"):
        m.save(tmp_path / "bad.lkm", runtime_options={here: {"no.such": "1"}})


def test_encode_qos_sets_calling_thread_qos():
    """gpu.encode_qos (I4.53): the thread that runs a GPU model gets the QoS class; 'keep' leaves it; bad values are
    refused at create."""
    import ctypes
    import threading

    libc = ctypes.CDLL("/usr/lib/libSystem.dylib")
    libc.qos_class_self.restype = ctypes.c_uint
    QOS_USER_INTERACTIVE, QOS_UTILITY = 0x21, 0x11
    x = np.ones((8, 32), np.float32)
    ref = _gpu_model()(x).numpy()
    seen = {}

    def run(name, opts):
        libc.pthread_set_qos_class_self_np(QOS_UTILITY, 0)
        np.testing.assert_array_equal(_gpu_model(options=opts)(x).numpy(), ref)
        seen[name] = libc.qos_class_self()

    for name, opts in (("ui", {"gpu.encode_qos": "user-interactive"}), ("keep", {"gpu.encode_qos": "keep"})):
        t = threading.Thread(target=run, args=(name, opts))
        t.start()
        t.join()
    assert seen == {"ui": QOS_USER_INTERACTIVE, "keep": QOS_UTILITY}
    with pytest.raises(Exception, match="gpu.encode_qos"):
        _gpu_model(options={"gpu.encode_qos": "fastest"})


def test_model_runtime_option_files_known_keys():
    """Every models/*/runtime_options.json key is a known setting, also behind a "<graph>:" scope (I4.56)."""
    from pathlib import Path
    known = {s["key"] for s in lk.runtime_settings()}
    for f in (Path(__file__).resolve().parents[2] / "models").glob("*/runtime_options.json"):
        for dev, kv in json.loads(f.read_text()).items():
            if dev.startswith("_"):
                continue
            for k in kv:
                if not k.startswith("_") and not k.startswith("model."):  # model.*: model-level (the graph builder's)
                    assert k.split(":", 1)[-1] in known, f"{f}: {dev}: unknown setting {k!r}"


def test_qwen_graph_scoped_options():
    from models.qwen3_asr import model as M
    o = {"f16.a": "1", "f16.b": "2", "encoder:f16.b": "3", "encoder:f16.c": "4", "generate:f16.a": "5"}
    assert M.graph_options(o, "encoder") == {"f16.a": "1", "f16.b": "3", "f16.c": "4"}
    assert M.graph_options(o, "generate") == {"f16.a": "5", "f16.b": "2"}
    assert M.graph_options(None, "encoder") is None
