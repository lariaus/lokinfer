"""The memory-system probe kernels (probe_read_gpu, probe_rows_gpu: prof-lokinfer `peaks` / `access-pattern`) build,
run and validate their arguments. They read their input and store nothing (the sink is written only under an
impossible condition), so the check is that a call completes and every shape rule holds."""
import numpy as np
import pytest

import lokinfer as lk
from lokinfer.ops import f16_gpu as G


def _run(op, x, **attrs):
    m = lk.compile(lambda a: lk.ops.to_cpu(op(lk.ops.to_gpu(a), **attrs)),
                   input_types=[lk.TensorType(lk.i32, list(x.shape))])
    return np.asarray(m(x))


@pytest.mark.parametrize("n,threads", [(4, 32), (4096, 1024), (1 << 20, 65536), (12, 1024)])
def test_probe_read_runs(n, threads):
    out = _run(G.probe_read_gpu, np.arange(n, dtype=np.int32), threads=threads)
    assert out.shape == (1,)


@pytest.mark.parametrize("rows,cols,step,tiled", [(32, 4, 1, 0), (32, 4, 1, 1), (64, 640, 8, 0), (64, 640, 8, 1),
                                                  (96, 64, 2, 1)])
def test_probe_rows_runs(rows, cols, step, tiled):
    out = _run(G.probe_rows_gpu, np.ones((rows, cols), np.int32), step=step, tiled=tiled)
    assert out.shape == (1,)


def test_probe_shape_rules():
    with pytest.raises(Exception, match="multiple of 4"):
        _run(G.probe_read_gpu, np.zeros(6, np.int32), threads=32)
    with pytest.raises(Exception, match="multiple of 32"):
        _run(G.probe_read_gpu, np.zeros(8, np.int32), threads=48)
    with pytest.raises(Exception, match="R must be a multiple of 32"):
        _run(G.probe_rows_gpu, np.zeros((33, 4), np.int32), step=1, tiled=0)
    with pytest.raises(Exception, match="row bytes"):
        _run(G.probe_rows_gpu, np.zeros((32, 4), np.int32), step=2, tiled=1)
