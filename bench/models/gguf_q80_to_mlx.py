"""A llama.cpp GGUF Q8_0 Llama file -> an MLX 8-bit checkpoint holding exactly the same weights (the MLX / MLX Swift
baselines of the GGUF Q8_0 port, docs/impl-notes/llama3-gguf-port-plan.md "Baselines").

    .venv/bin/python bench/models/gguf_q80_to_mlx.py 8b-q8_0|3b-q8_0 OUT_DIR

Q8_0 (w = d * q, q int8, blocks of 32) is MLX affine 8-bit with group 32: q_u = q + 128 (= q ^ 0x80, uint8), scale = d,
bias = -128 d (exact in f16: a power-of-two multiple of d), so w = scale * q_u + bias = d * q exactly (mlx/io/
gguf_quants.cpp maps Q8_0 the same way). The Q / K rows are un-permuted (llama.cpp's RoPE row order -> HF's), norms
F32 -> f16 (as the mlx-community checkpoints). config.json / tokenizer files come from the mlx-community 8-bit
checkpoint of the same model with "quantization" = {"group_size": 32, "bits": 8}. Written in ~2 GB shards (never the
whole model in memory)."""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.llama3 import gguf, reference_gguf, reference_q8  # noqa: E402


def main():
    size, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    src = Path(reference_q8.snapshot(reference_gguf.MODELS[size][3]))
    for f in src.iterdir():
        if f.suffix != ".safetensors" and f.name != "model.safetensors.index.json":
            shutil.copy(f, out / f.name)
    cfg = json.loads((src / "config.json").read_text())
    cfg["quantization"] = {"group_size": 32, "bits": 8}
    if "quantization_config" in cfg:
        cfg["quantization_config"] = {"group_size": 32, "bits": 8}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    g = gguf.read(reference_gguf.path(size))
    heads, kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    lin = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
           "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
           "ffn_down": "mlp.down_proj"}
    from safetensors.numpy import save_file
    shard, nbytes, n, index = {}, 0, 0, {}

    def flush():
        nonlocal shard, nbytes, n
        if shard:
            name = f"model-{n:05d}.safetensors"
            save_file(shard, str(out / name), metadata={"format": "mlx"})
            index.update({k: name for k in shard})
            shard, nbytes, n = {}, 0, n + 1

    def put(k, a):
        nonlocal nbytes
        shard[k] = np.ascontiguousarray(a)
        nbytes += a.nbytes
        if nbytes > 2 << 30:
            flush()

    def quant(prefix, raw):
        q, d = gguf.split_q8_0(np.asarray(raw))
        put(prefix + ".weight", (q.view(np.uint8) ^ 0x80).view(np.uint32))  # 4 values per word, natural order
        put(prefix + ".scales", d)
        put(prefix + ".biases", (d.astype(np.float32) * -128).astype(np.float16))

    for name, ti in g.tensors.items():
        if name == "rope_freqs.weight":
            continue
        if name == "token_embd.weight":
            quant("model.embed_tokens", g.raw(name))
        elif name == "output.weight":
            quant("lm_head", g.raw(name))
        elif name == "output_norm.weight":
            put("model.norm.weight", g.f32(name).astype(np.float16))
        else:
            _, i, mod, _ = name.split(".")
            p = f"model.layers.{i}."
            if mod == "attn_norm":
                put(p + "input_layernorm.weight", g.f32(name).astype(np.float16))
            elif mod == "ffn_norm":
                put(p + "post_attention_layernorm.weight", g.f32(name).astype(np.float16))
            else:
                raw = g.raw(name)
                if mod in ("attn_q", "attn_k"):
                    raw = gguf.unpermute_qk(np.asarray(raw), heads if mod == "attn_q" else kv)
                quant(p + lin[mod], raw)
    flush()
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}, indent=1))
    print(f"{size}: {n} shards in {out}")


if __name__ == "__main__":
    main()
