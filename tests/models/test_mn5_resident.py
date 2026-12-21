"""MN5 resident mode (MN5.14, models/mn5/model.py Mn5(resident=True)): every expert in GPU memory, one pool per MoE
block in the expert file's order, the whole forward pass as one graph with the router ids indexing the pools on the GPU.
It must compute what the streaming path computes (slot cache, host slot lookup, 9 graphs per token) on the same
layer-truncated model: same kernels on the same inputs, so the logits agree to f16 noise and the argmax is equal.

The two models run one after the other (closed in between: never two copies of the experts in memory).
Needs the expert file + the trunk (models/mn5/fold.py). Mac GPU; ~1 min."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

pytestmark = [pytest.mark.local_only, pytest.mark.slow]

N_BLOCKS = 8
PROMPT = 300
STEPS = 6


def _run(resident: bool):
    from models.mn5.model import Mn5
    m = Mn5(n_blocks=N_BLOCKS, resident=resident)
    assert m.resident == resident
    m.preload_experts()
    rng = np.random.default_rng(0)
    ids = rng.integers(1000, 100000, PROMPT).astype(np.int64)
    m.reset()
    out = [m.forward(ids, 0)]
    for k in range(STEPS):
        out.append(m.forward(np.array([int(out[-1].argmax())], np.int64), PROMPT + k))
    if not resident:
        assert m.cache.misses == 0
    m.close()
    return np.concatenate(out)


def test_resident_matches_streaming():
    a = _run(False)
    b = _run(True)
    assert (a.argmax(-1) == b.argmax(-1)).all()
    err = np.sqrt(((a - b) ** 2).mean(-1))
    assert err.max() < 0.02, err
