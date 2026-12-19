"""unsloth's Gemma 4 QAT GGUFs (every matrix Q4_0) -> an MLX 4-bit checkpoint holding exactly the same weights (the
MLX baseline of the Gemma 4 ports, docs/impl-notes/gemma4-31b-port-plan.md / gemma4-26b-port-plan.md "Baselines").

    .venv/bin/python bench/models/gguf_q40_to_mlx.py OUT_DIR [gemma4 | gemma4moe]

gemma4 = 31B dense (default), gemma4moe = 26B-A4B MoE: the stacked experts (ffn_gate_up_exps [E, 2 F, K] -> switch_glu
gate_proj rows 0..F-1 / up_proj rows F..2F-1, ffn_down_exps -> down_proj) are packed the same way; the router
(ffn_gate_inp F32 -> router.proj, its .scale -> router.scale, ffn_down_exps.scale -> router.per_expert_scale) stays F32
(unquantized, as in mlx-community's 26B q4_0 checkpoint), so routing is computed on the same numbers as the GGUF.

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

MLX_REPOS = {"gemma4": "mlx-community/gemma-4-31B-it-qat-4bit",
             "gemma4moe": "mlx-community/gemma-4-26B-A4B-it-qat-q4_0-mlx-aligned"}


def main():
    out = Path(sys.argv[1])
    model = sys.argv[2] if len(sys.argv) > 2 else "gemma4"
    import importlib
    reference_gguf = importlib.import_module(f"models.{model}.reference_gguf")
    out.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download
    src = Path(snapshot_download(MLX_REPOS[model], allow_patterns=["*.json", "*.jinja", "tokenizer*"]))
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
             "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
             "post_ffw_norm_1": "post_feedforward_layernorm_1", "post_ffw_norm_2": "post_feedforward_layernorm_2",
             "pre_ffw_norm_2": "pre_feedforward_layernorm_2"}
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

    def packed(raw):
        parts = [pack(raw[s:s + 8192]) for s in range(0, raw.shape[0], 8192)]  # row slices: bounded temporaries
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    def put_q(prefix, w, d):
        put(prefix + ".weight", w)
        put(prefix + ".scales", d)
        put(prefix + ".biases", (d.astype(np.float32) * -8).astype(np.float16))

    def quant(prefix, raw):
        put_q(prefix, *packed(raw))

    def quant_experts(prefix, name, split):
        e = g.tensors[name].shape[0]
        w, d = packed(g.raw(name))
        w, d = w.reshape(e, -1, w.shape[-1]), d.reshape(e, -1, d.shape[-1])
        if split:
            f = w.shape[1] // 2
            put_q(prefix + "gate_proj", w[:, :f], d[:, :f])
            put_q(prefix + "up_proj", w[:, f:], d[:, f:])
        else:
            put_q(prefix + "down_proj", w, d)

    for name, ti in g.tensors.items():
        if name == "rope_freqs.weight":
            continue
        if name == "token_embd.weight":
            quant(P + "embed_tokens", g.raw(name))  # 262144 x 5376: packed in row slices
        elif name == "output_norm.weight":
            put(P + "norm.weight", g.f32(name).astype(np.float16))
        else:
            _, i, mod, kind = name.split(".")
            p = f"{P}layers.{i}."
            if mod == "ffn_gate_inp":
                put(p + ("router.proj.weight" if kind == "weight" else "router.scale"), g.f32(name))
            elif mod == "ffn_down_exps" and kind == "scale":
                put(p + "router.per_expert_scale", g.f32(name))
            elif mod in ("ffn_gate_up_exps", "ffn_down_exps"):
                quant_experts(p + "experts.switch_glu.", name, mod == "ffn_gate_up_exps")
            elif mod == "layer_output_scale":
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
