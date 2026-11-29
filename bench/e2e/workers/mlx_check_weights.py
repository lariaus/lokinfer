"""Assertion 6 (same weights) for the MLX E2E worker: bit-compare an mlx-lm fp16 model dir with lokinfer's folded f16
arrays, every tensor (as uint16). Run under the MLX venv (needs numpy + safetensors):

    <mlx_python> bench/e2e/workers/mlx_check_weights.py <baselines>/models-e2e/llama-3.1-8b-instruct \
        ~/.cache/lokinfer/llama3/weights_8b_f16

lokinfer stores fused / transposed arrays: qkv.wt = concat(q, k, v) rows, gateup.wt = concat(gate, up) rows (or
interleaved), *.wt = HF [out, in], *.w = [in, out]; 1-D gains as is. Prints one JSON line; exit 1 on any mismatch.
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np
from safetensors import safe_open

mlx_dir, lk_dir = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(os.path.join(mlx_dir, "*.safetensors")))
idx = {}
for f in files:
    with safe_open(f, framework="numpy") as h:
        for k in h.keys():
            idx[k] = f
handles = {f: safe_open(f, framework="numpy") for f in files}


def T(name):
    a = handles[idx[name]].get_tensor(name)
    assert a.dtype == np.float16, (name, a.dtype)
    return a


def L(name):
    p = os.path.join(lk_dir, name + ".npy")
    return np.load(p, mmap_mode="r") if os.path.exists(p) else None


def eq(a, b):
    return a.shape == b.shape and np.array_equal(np.asarray(a).view(np.uint16), np.asarray(b).view(np.uint16))


ok = bad = 0
fails = []
dtypes = set()
for f in files:
    with safe_open(f, framework="numpy") as h:
        for k in h.keys():
            dtypes.add(str(h.get_slice(k).get_dtype()))


def check(label, cond):
    global ok, bad
    if cond:
        ok += 1
    else:
        bad += 1
        fails.append(label)


check("embed", eq(T("model.embed_tokens.weight"), L("embed")))
check("norm", eq(T("model.norm.weight"), L("norm.g")))
if "lm_head.weight" in idx:
    check("lm_head", eq(T("lm_head.weight"), L("head")))
else:
    print("lm_head: tied (MLX uses embed_tokens; lokinfer head.npy present:", L("head") is not None, ")")
n_layers = len({k.split(".")[2] for k in idx if k.startswith("model.layers.")})
h_ = hashlib.sha256()
for i in range(n_layers):
    p = f"model.layers.{i}."
    q, k, v = T(p + "self_attn.q_proj.weight"), T(p + "self_attn.k_proj.weight"), T(p + "self_attn.v_proj.weight")
    o = T(p + "self_attn.o_proj.weight")
    g, u, d = T(p + "mlp.gate_proj.weight"), T(p + "mlp.up_proj.weight"), T(p + "mlp.down_proj.weight")
    check(f"{i}.ln1", eq(T(p + "input_layernorm.weight"), L(f"layer.{i}.ln1.g")))
    check(f"{i}.ln2", eq(T(p + "post_attention_layernorm.weight"), L(f"layer.{i}.ln2.g")))
    qkv = L(f"layer.{i}.qkv.wt")
    check(f"{i}.qkv.wt", eq(np.concatenate([q, k, v], 0), qkv))
    check(f"{i}.o.wt", eq(o, L(f"layer.{i}.o.wt")))
    gu = L(f"layer.{i}.gateup.wt")
    if gu is not None:
        cat = np.concatenate([g, u], 0)
        inter = np.stack([g, u], 1).reshape(-1, g.shape[1])
        check(f"{i}.gateup.wt", eq(cat, gu) or eq(inter, gu))
    check(f"{i}.down.wt", eq(d, L(f"layer.{i}.down.wt")))
    for nm, a in (("q", q), ("k", k), ("v", v), ("o", o), ("gate", g), ("up", u), ("down", d)):
        lw = L(f"layer.{i}.{nm}.w")
        if lw is not None:
            check(f"{i}.{nm}.w(T)", eq(a.T, lw))
print(json.dumps({"mlx_dir": mlx_dir, "tensors": len(idx), "layers": n_layers, "dtypes": sorted(dtypes),
                  "checks_ok": ok, "checks_failed": bad, "fails": fails[:20]}))
sys.exit(1 if bad else 0)
