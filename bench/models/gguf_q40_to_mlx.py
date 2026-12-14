"""unsloth's Gemma 4 31B QAT GGUF (every matrix Q4_0) -> an MLX 4-bit checkpoint holding exactly the same weights (the
MLX baseline of the Gemma 4 port, docs/impl-notes/gemma4-31b-port-plan.md "Baselines").

    .venv/bin/python bench/models/gguf_q40_to_mlx.py OUT_DIR

Q4_0 (w = d (q - 8), q 0..15, blocks of 32) is MLX affine 4-bit with group 32: q unchanged, scale = d, bias = -8 d
(exact in f16: a power-of-two multiple of d), so w = scale q + bias = d (q - 8) exactly. Norms / layer scalars F32 ->
f16 (the checkpoint's dtype is f16 so the f16 scales stay exact; bf16 would round d). config.json / tokenizer files
come from mlx-community/gemma-4-31B-it-qat-4bit with "quantization" = {"group_size": 32, "bits": 4} and no per-layer
overrides. Written in ~2 GB shards (never the whole model in memory). The embedding is the tied head too."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.llama3 import gguf  # noqa: E402
from models.gemma4 import reference_gguf  # noqa: E402

MLX_REPO = "mlx-community/gemma-4-31B-it-qat-4bit"


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download
    src = Path(snapshot_download(MLX_REPO, allow_patterns=["*.json", "*.jinja", "tokenizer*"]))
    for f in src.iterdir():
        if f.name != "model.safetensors.index.json":
            shutil.copy(f, out / f.name)
    cfg = json.loads((src / "config.json").read_text())
    for k in ("quantization", "quantization_config"):
        if k in cfg:
            cfg[k] = {"group_size": 32, "bits": 4, "mode": "affine"}
    cfg["dtype"] = cfg["text_config"]["dtype"] = "float16"
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    g = gguf.read(reference_gguf.path())
    lin = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
           "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
           "ffn_down": "mlp.down_proj"}
    norms = {"attn_norm": "input_layernorm", "post_attention_norm": "post_attention_layernorm",
             "ffn_norm": "pre_feedforward_layernorm", "post_ffw_norm": "post_feedforward_layernorm",
             "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm"}
    from safetensors.numpy import save_file
    shard, nbytes, n, index = {}, 0, 0, {}
    P = "language_model.model."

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

    def pack(raw):
        """Q4_0 rows -> (MLX words uint32 [R, K / 8]: 8 nibbles each, value j at bits 4 j; d f16 [R, K / 32])."""
        q, d = gguf.split_q4_0(np.asarray(raw))
        q8 = q.reshape(q.shape[0], -1, 8).astype(np.uint32)
        w = np.zeros(q8.shape[:2], np.uint32)
        for j in range(8):
            w |= q8[:, :, j] << np.uint32(4 * j)
        return w, d

    def quant(prefix, raw):
        parts = [pack(raw[s:s + 8192]) for s in range(0, raw.shape[0], 8192)]  # row slices: bounded temporaries
        w, d = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        put(prefix + ".weight", w)
        put(prefix + ".scales", d)
        put(prefix + ".biases", (d.astype(np.float32) * -8).astype(np.float16))

    for name, ti in g.tensors.items():
        if name == "rope_freqs.weight":
            continue
        if name == "token_embd.weight":
            quant(P + "embed_tokens", g.raw(name))  # 262144 x 5376: packed in row slices
        elif name == "output_norm.weight":
            put(P + "norm.weight", g.f32(name).astype(np.float16))
        else:
            _, i, mod, _ = name.split(".")
            p = f"{P}layers.{i}."
            if mod == "layer_output_scale":
                put(p + "layer_scalar", g.f32(name).astype(np.float16))
            elif mod in norms:
                put(p + norms[mod] + ".weight", g.f32(name).astype(np.float16))
            else:
                quant(p + lin[mod], g.raw(name))
    flush()
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}, indent=1))
    print(f"{n} shards in {out}")


if __name__ == "__main__":
    main()
