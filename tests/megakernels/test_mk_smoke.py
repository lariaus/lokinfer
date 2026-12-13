"""K1 smoke megakernel (docs/megakernels/llama3-1b-iphone-plan.md): a persistent grid through 128 grid barriers.
Run: pytest tests/megakernels --run-megakernels [--device=iphone] on a LOKINFER_BUILD_MEGAKERNELS=ON build."""
import numpy as np
import pytest

import lokinfer as lk
from lokinfer import megakernels as MK

pytestmark = pytest.mark.megakernels

ROUNDS = 64
N_RUNS = 200


def _check(got, x, what):
    total, groups, mismatches, timeouts = (int(v) for v in got)
    assert timeouts == 0, f"{what}: grid barrier timed out (G={groups}: threadgroups not co-resident?)"
    assert mismatches == 0, f"{what}: {mismatches} slot sums wrong (cross-threadgroup visibility)"
    assert groups >= 1
    assert total == x + ROUNDS * groups * (groups + 1) // 2, what
    return groups


def test_smoke_eager_repeated():
    # back to back: every run must start from a clean sync buffer (the last threadgroup resets it)
    seen = set()
    for i in range(N_RUNS):
        x = 1000 * i + 7
        got = MK.mk_smoke_gpu(lk.from_numpy(np.array([x], np.int64), device="gpu", copy=True)).numpy()
        seen.add(_check(got, x, f"run {i}"))
    assert len(seen) == 1
    print(f"mk_smoke: G={seen.pop()} threadgroups x 1024 threads, {N_RUNS} runs x {2 * ROUNDS} grid barriers")


def test_smoke_compiled_chain():
    # several megakernel dispatches in one graph, each consuming the previous one's output
    def f(x):
        y = lk.ops.to_gpu(x)
        for _ in range(4):
            y = MK.mk_smoke_gpu(y)
        return lk.ops.to_cpu(y)
    model = lk.compile(f, input_types=[lk.TensorType(lk.i64, [1])])
    got = model(lk.from_numpy(np.array([5], np.int64))).numpy()
    groups = int(got[1])
    assert int(got[2]) == 0 and int(got[3]) == 0
    # each run adds ROUNDS * G (G + 1) / 2 to element 0
    assert int(got[0]) == 5 + 4 * ROUNDS * groups * (groups + 1) // 2
