"""Llama 3.2 3B in MLX's microscaling modes (the MX ports, docs/impl-notes/llama3-mx-port-plan.md): the basic and opt
graphs (prefill + the token-io decode) on the Mac GPU against the float64-checked goldens (models.llama3.goldens
--format mxfp8 / mxfp4). The iPhone runs the same graphs through bench/models/bench_llama3_iphone.py's verify.

Slow tier (--run-slow): folds the checkpoint once (~3 / 1.6 GB) and builds 3B graphs."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "bench" / "models"))

pytestmark = pytest.mark.slow  # conftest: runs with --run-slow
GPU_TARGET = os.environ.get("LOKINFER_TEST_GPU_TARGET", "mac-gpu")  # conftest: the device under test
NEAR_TIE = 0.05  # a first difference is accepted only where the float64 top-2 margin is below this


def _check(toks, g, what):
    gold = g["tokens"].tolist()
    d = next((i for i, (a, b) in enumerate(zip(toks, gold)) if a != b), None)
    if d is not None:
        m = float(g["g_true_margin"][d])
        assert m < NEAR_TIE, f"{what}: first difference at token {d}, float64 margin {m:.4f}"


@pytest.fixture(scope="module", params=["3b-mxfp8", "3b-mxfp4"])
def size_sd(request):
    from models.llama3 import model as M
    try:
        return request.param, M.load_weights_mx(request.param)
    except FileNotFoundError as e:
        pytest.skip(f"no MX checkpoint: {e}")


@pytest.mark.parametrize("case", ["short", "medium"])
def test_opt_token_io_matches_goldens(size_sd, case):
    from models.llama3 import model as M
    import bench_llama3_baselines as B
    size, sd = size_sd
    g = B.golden_of(size, case)
    opts = M.runtime_options(GPU_TARGET)
    gen = M.build_generate(sd, size, "gpu", "opt", options=opts)
    dec = M.build_generate(sd, size, "gpu", "opt", options=opts, token_io=True)
    toks = M.greedy_dec(gen, dec, g["prompt"], len(g["tokens"]), kv=M.kv_cache(size, len(g["prompt"]) + len(g["tokens"]), "gpu"))
    _check(toks, g, f"{size} opt {case}")


# Mac only: the basic graph dequantizes every weight to f16 at init (~6.4 GB for the 3B), more than the iPhone's
# ~6.1 GB process budget (2026-12-07 v0.0.3 T1: 'init: GPU timeout' there); the iPhone runs the opt graph's tests
@pytest.mark.local_only
def test_basic_matches_goldens(size_sd):
    from models.llama3 import model as M
    import bench_llama3_baselines as B
    size, sd = size_sd
    g = B.golden_of(size, "short")
    gen = M.build_generate(sd, size, "gpu", "basic", options=M.runtime_options(GPU_TARGET))
    toks = M.greedy(gen, g["prompt"], len(g["tokens"]), kv=M.kv_cache(size, len(g["prompt"]) + len(g["tokens"]), "gpu"))
    _check(toks, g, f"{size} basic short")


def test_fold_is_lossless(size_sd):
    """The folded q / s arrays are the checkpoint's bytes (rows concatenated): dequant(fold) == mx.dequant(checkpoint)."""
    from models.llama3 import mx, reference_mx
    size, sd = size_sd
    a, _ = mx.read(reference_mx.path(size))
    mode = reference_mx.MODELS[size][1]
    name = "model.layers.5.self_attn.k_proj"
    want = mx.dequant(a[name + ".weight"], a[name + ".scales"], mode, np.float64)
    bits = mx.MODES[mode]
    q, s = np.asarray(sd["layer.5.k.q"]), np.asarray(sd["layer.5.k.s"])
    got = mx.dequant(q.view(np.uint32) if bits == 8 else np.ascontiguousarray(q).view(np.uint32), s, mode, np.float64)
    assert np.array_equal(got, want)
