"""Bug X1 (docs/impl-notes/bug-x1-large-weights.md): GPU memory past the OS wire limit is never made resident, and
the GPU then read zeros with no error (an 8B 8-bit basic graph + opt graph, 33.5 GB on a 32 GB Mac). The runtime now
refuses an allocation past the GPU working-set limit with an error instead. The limit is lowered here through
$LOKINFER_GPU_WORKING_SET_LIMIT_MB (read once per process: each case runs in a subprocess)."""
import os
import subprocess
import sys
import textwrap

import pytest

CHILD = textwrap.dedent("""
    import numpy as np, lokinfer as lk
    from lokinfer import ops
    w = lk.from_numpy(np.ones((2048, 4096), np.float32), device="gpu")   # 32 MiB: fits
    x = lk.from_numpy(np.full((3, 4096), 1 / 1024, np.float32))
    try:  # the hoisted GPU transpose (init) needs 32 MiB more: past the limit
        m = lk.compile(lambda a: ops.gemm_f32_gpu(a, ops.transpose_f32_gpu(w)), inputs=[x])
        out = m(x).numpy()
        print("RAN", float(np.abs(out).max()))
    except RuntimeError as e:
        print("ERROR", e)
    try:
        lk.from_numpy(np.ones(48 << 20, np.uint8), device="gpu")
        print("ALLOC OK")
    except RuntimeError as e:
        print("ALLOC ERROR", e)
""")


def run_child(limit_mb):
    env = dict(os.environ)
    if limit_mb is None:
        env.pop("LOKINFER_GPU_WORKING_SET_LIMIT_MB", None)
    else:
        env["LOKINFER_GPU_WORKING_SET_LIMIT_MB"] = str(limit_mb)
    r = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.mark.skipif(sys.platform != "darwin", reason="Metal")
def test_past_working_set_limit_is_an_error_not_zeros():
    out = run_child(48)
    assert "ERROR GPU memory exhausted" in out and "working-set limit" in out, out
    assert "ALLOC ERROR GPU memory exhausted" in out, out


@pytest.mark.skipif(sys.platform != "darwin", reason="Metal")
def test_default_limit_allows_normal_models():
    out = run_child(None)
    assert "RAN 4" in out and "ALLOC OK" in out, out


FREED = textwrap.dedent("""
    import gc, numpy as np, lokinfer as lk
    from lokinfer import ops
    def build():  # a model over 32 MiB of GPU weights; load commits them into the residency set
        w = lk.from_numpy(np.ones((2048, 4096), np.float32), device="gpu")
        x = lk.from_numpy(np.ones((3, 4096), np.float32))
        return lk.compile(lambda a: ops.add_f32_gpu(w, w), inputs=[x])
    m = build()
    del m; gc.collect()
    # no GPU call since: the freed weights are only pending removal from the residency set, which keeps them
    # allocated; the next 32 MiB must still fit under a 48 MiB limit
    try:
        build()
        print("SECOND OK")
    except RuntimeError as e:
        print("SECOND ERROR", e)
""")


@pytest.mark.skipif(sys.platform != "darwin", reason="Metal")
def test_freed_model_memory_counts_as_free_before_the_next_gpu_call():
    env = dict(os.environ, LOKINFER_GPU_WORKING_SET_LIMIT_MB="48")
    r = subprocess.run([sys.executable, "-c", FREED], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert "SECOND OK" in r.stdout, r.stdout + r.stderr
