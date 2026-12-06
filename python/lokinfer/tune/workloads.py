"""What the tuner measures (docs/autotuning.md "Workloads"): a name + shape parameters -> (make_model, inputs).

- "model:<target>" with shape {"case": "..."}: a whole prof-lokinfer target (any model, any case); the real thing,
  slowest to measure.
- "qwen3asr_w12_layer" with shape {"rows": T}: one Qwen3-ASR LM layer's four w12 GEMM ops (rmsnorm + qkv, o + residual,
  rmsnorm + gate|up SwiGLU, down + residual) at T rows on the real layer-0 planes: the prefill GEMM path at any
  prompt length, fast to sweep.
Add a workload with @workload("name").
"""
from __future__ import annotations

from typing import Callable

import numpy as np

REGISTRY: dict[str, Callable] = {}


def workload(name: str):
    def deco(fn):
        REGISTRY[name] = fn
        return fn
    return deco


def get(name: str, device: str, shape: dict):
    """-> (make_model, inputs). `device` is mac-gpu / iphone-gpu / ..."""
    if name.startswith("model:"):
        return _model_target(name[len("model:"):], device, shape)
    if name not in REGISTRY:
        raise SystemExit(f"unknown workload {name} (known: model:<target>, {', '.join(sorted(REGISTRY))})")
    return REGISTRY[name](device, **shape)


def _model_target(target: str, device: str, shape: dict):
    from ..prof import targets as T

    T.HOST = "iphone" if device.startswith("iphone") else "mac"
    tgt = T.target_for(target, None)
    case = shape.get("case") or tgt.default_case
    backend = device.split("-")[1] if "-" in device else "gpu"
    model = tgt.build(backend)  # first: some targets' inputs depend on the build (e.g. KV caches on its device)
    inputs = tgt.remote_inputs(case) if device.startswith("iphone") else tgt.inputs(case)
    return (lambda: model), inputs


@workload("qwen3asr_w12_layer")
def _qwen_w12_layer(device: str, rows: int):
    import os
    import sys

    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    import lokinfer as lk
    from models.qwen3_asr import model as M

    rows = int(rows)

    def make():
        sd = M.load_weights_opt()
        O, c = M._GpuOps(), M._consts(sd, "gpu")
        p = "lm.0."

        def planes(name):
            return [c(f"{p}{name}.w12.{pl}") for pl in M.W12_PLANES]

        def fn(x):
            h = lk.ops.to_gpu(x)
            qkv = O.rmsnorm_gemm_w12_opt(h, c(p + "ln1.g"), *planes("qkv"), M.RMS_EPS)
            o = O.gemm_add_w12_opt(h, *planes("o"), h)
            ff = O.rmsnorm_gemm_swiglu_w12_opt(o, c(p + "ln2.g"), *planes("gateup"), M.RMS_EPS)
            down = O.gemm_add_w12_opt(ff, *planes("down"), o)
            return lk.ops.to_cpu(qkv), lk.ops.to_cpu(down)
        opts = M.runtime_options(("iphone" if device.startswith("iphone") else "mac") + "-gpu")
        return lk.compile(fn, input_types=[lk.TensorType(lk.f16, [rows, M.LM_D])], options=opts)
    x = (np.random.default_rng(rows).standard_normal((rows, 2048)) * 0.5).astype(np.float16)
    return make, [x]


@workload("qwen3asr_attn_prefill")
def _qwen_attn_prefill(device: str, t: int, pos: int = 0):
    """The LM's causal GQA prefill attention alone (16 q heads, 8 kv heads, head dim 128): T query rows at cache
    position pos (a 30 s clip's prompt: T ~ 400 at pos 0; long-context chunks: T 2048 at pos > 0)."""
    import lokinfer as lk
    from lokinfer.ops import f16_gpu as F

    t, pos = int(t), int(pos)
    qh, kvh, hd = 16, 8, 128
    cap = pos + t
    rng = np.random.default_rng(t + pos)
    q = (rng.standard_normal((t, qh * hd)) * 0.5).astype(np.float16)
    kc = (rng.standard_normal((cap, kvh * hd)) * 0.5).astype(np.float16)
    vc = (rng.standard_normal((cap, kvh * hd)) * 0.5).astype(np.float16)
    p = np.array([pos], dtype=np.int64)
    opts = None

    def make():
        def fn(q_, k_, v_, p_):
            return lk.ops.to_cpu(F.attention_gqa_opt_f16_gpu(lk.ops.to_gpu(q_), lk.ops.to_gpu(k_), lk.ops.to_gpu(v_),
                                                             p_, qh, kvh))
        types = [lk.TensorType(lk.f16, list(a.shape)) for a in (q, kc, vc)] + [lk.TensorType(lk.i64, [1])]
        return lk.compile(fn, input_types=types, options=opts)
    return make, [q, kc, vc, p]


def _gqa_attn_prefill(qh: int, kvh: int, hd: int, t: int, pos: int, device: str = "mac-gpu"):
    """Causal GQA prefill attention alone: T query rows at cache position pos (shared by the Llama workloads)."""
    import lokinfer as lk
    from lokinfer.ops import f16_gpu as F

    t, pos = int(t), int(pos)
    cap = pos + t
    rng = np.random.default_rng(t + pos)
    q = (rng.standard_normal((t, qh * hd)) * 0.5).astype(np.float16)
    kc = (rng.standard_normal((cap, kvh * hd)) * 0.5).astype(np.float16)
    vc = (rng.standard_normal((cap, kvh * hd)) * 0.5).astype(np.float16)
    p = np.array([pos], dtype=np.int64)

    def make():
        def fn(q_, k_, v_, p_):  # the GPU op alone: inputs resident on the GPU (Mac), output left on the GPU
            return F.attention_gqa_opt_f16_gpu(q_, k_, v_, p_, qh, kvh)
        types = [lk.TensorType(lk.f16, list(a.shape)) for a in (q, kc, vc)] + [lk.TensorType(lk.i64, [1])]
        return lk.compile(fn, input_types=types)
    if device.startswith("mac"):  # 2026-12-03: no per-call host <-> GPU copies in the timed call
        q, kc, vc = (lk.from_numpy(a, device="gpu") for a in (q, kc, vc))
        p = lk.from_numpy(p)
    return make, [q, kc, vc, p]


@workload("llama1b_attn_prefill")
def _llama1b_attn_prefill(device: str, t: int, pos: int = 0):
    """Llama 3.2 1B prefill attention (32 q heads, 8 kv heads, head dim 64) at T rows / cache position pos (2026-12-03:
    iPhone Level 1 own attention; E2E chunks 2048 @ 0 / 2048 / 4096 / 6144, 48 @ 1199, 128 / 256 @ 0)."""
    return _gqa_attn_prefill(32, 8, 64, t, pos, device)


@workload("llama8b_attn_prefill")
def _llama8b_attn_prefill(device: str, t: int, pos: int = 0):
    """Llama 3.1 8B prefill attention (32 q heads, 8 kv heads, head dim 128) at T rows / cache position pos (Mac)."""
    return _gqa_attn_prefill(32, 8, 128, t, pos, device)


@workload("llama8b_attn_decode_chain")
def _llama8b_attn_decode_chain(device: str, keys: int, n: int = 8):
    """Llama 3.1 8B decode attention (1 query row, 32 q / 8 kv heads, head dim 128) at `keys` cached keys, n dependent
    calls (output -> next query) so the GPU stays busy as in a forward pass (a single ~0.1 ms call measures launch
    latency); 2026-12-07, the Mac decode C=4096 cell (llama.cpp tunes its fa-vec per chip)."""
    import lokinfer as lk
    from lokinfer.ops import f16_gpu as F

    keys, n = int(keys), int(n)
    rng = np.random.default_rng(keys)
    q = (rng.standard_normal((1, 32 * 128)) * 0.5).astype(np.float16)
    kc = (rng.standard_normal((keys + 1, 8 * 128)) * 0.5).astype(np.float16)
    vc = (rng.standard_normal((keys + 1, 8 * 128)) * 0.5).astype(np.float16)
    p = np.array([keys], dtype=np.int64)

    def make():
        def fn(q_, k_, v_, p_):
            o = q_
            for _ in range(n):
                o = F.attention_gqa_opt_f16_gpu(o, k_, v_, p_, 32, 8)
            return o
        types = [lk.TensorType(lk.f16, list(a.shape)) for a in (q, kc, vc)] + [lk.TensorType(lk.i64, [1])]
        return lk.compile(fn, input_types=types)
    if device.startswith("mac"):
        q, kc, vc = (lk.from_numpy(a, device="gpu") for a in (q, kc, vc))
        p = lk.from_numpy(p)
    return make, [q, kc, vc, p]


@workload("qwen3asr_w12_op")
def _qwen_w12_op(device: str, rows: int, op: str = "gateup"):
    """One of the LM layer's w12 GEMM ops alone (op = qkv | o | gateup | down) at T rows on the real layer-0 planes:
    whether a path choice depends on the op's shape (N, K), not only on the row count."""
    import os
    import sys

    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    import lokinfer as lk
    from models.qwen3_asr import model as M

    rows = int(rows)
    k = {"qkv": M.LM_D, "o": M.LM_D, "gateup": M.LM_D, "down": 6144}[op]

    def make():
        sd = M.load_weights_opt()
        O, c = M._GpuOps(), M._consts(sd, "gpu")
        planes = [c(f"lm.0.{op}.w12.{pl}") for pl in M.W12_PLANES]

        def fn(x):
            h = lk.ops.to_gpu(x)
            if op == "qkv":
                y = O.rmsnorm_gemm_w12_opt(h, c("lm.0.ln1.g"), *planes, M.RMS_EPS)
            elif op == "gateup":
                y = O.rmsnorm_gemm_swiglu_w12_opt(h, c("lm.0.ln2.g"), *planes, M.RMS_EPS)
            else:
                res = lk.ops.to_gpu(lk.from_numpy(np.zeros((rows, M.LM_D), np.float16)))
                y = O.gemm_add_w12_opt(h, *planes, res)
            return lk.ops.to_cpu(y)
        opts = M.runtime_options(("iphone" if device.startswith("iphone") else "mac") + "-gpu")
        return lk.compile(fn, input_types=[lk.TensorType(lk.f16, [rows, k])], options=opts)
    x = (np.random.default_rng(rows).standard_normal((rows, k)) * 0.5).astype(np.float16)
    return make, [x]
