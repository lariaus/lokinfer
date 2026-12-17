"""unsloth's Qwen3.8 27B UD-Q5_K_M GGUF -> an MLX checkpoint with the same bits per matrix (the MLX baseline of the
Qwen3.8 port, docs/impl-notes/qwen38-27b-port-plan.md "Q38.6"; docs/baselines.md).

    <baselines>/.venv-mlx/bin/python bench/models/gguf_qwen38_to_mlx.py OUT_DIR

MLX affine quantization has group sizes 32 / 64 / 128 and w = scale q + bias (f16 scale / bias); per matrix:
- Q8_0 -> 8-bit g32: q + 128, scale d, bias -128 d (exact);
- Q5_K / Q4_K -> 5-bit / 4-bit g32: q, scale f16(d sc), bias f16(-dmin m) (the products rounded once to f16);
- Q6_K (scales per 16 values) and IQ4_XS / IQ4_NL (a non-linear codebook) have no MLX form: requantized by
  mx.quantize at 6 / 4 bits g32 from the exact values (same bits per weight, approximate values).
So MLX runs the same bytes per matrix with close (not identical) weights: its text is checked against the goldens'
first words, not token for token. The GGUF's tiled value-head order (value head j reads key head j % 16) is undone to
HF's grouped order (MLX's kernel reads key head j / 3): v rows of in_proj_qkv, the conv's V channels, in_proj_z /
in_proj_b / in_proj_a rows, A_log / dt_bias, out_proj columns (whole 32-groups move: exact). Norm gains stay as the
file has them (1 + w: mlx-lm's sanitize adds the 1 only to unconverted HF checkpoints, detected by the conv1d
shape); A_log = log(-ssm_a) in float32. MLX checkpoint dtype f16. Written in ~2 GB shards. The MTP layer is dropped.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.llama3 import gguf  # noqa: E402
from models.qwen38 import files as R  # noqa: E402

HK, HV, D = 16, 48, 128
HV_SRC = np.array([(j % 3) * HK + j // 3 for j in range(HV)])               # HF head j <- GGUF head
VCH = (HV_SRC[:, None] * D + np.arange(D)[None, :]).reshape(-1)              # HF V channel <- GGUF channel


def _pack(q: np.ndarray, bits: int) -> np.ndarray:
    """Values [R, K] (< 2^bits) -> MLX words uint32 [R, K * bits / 32] (LSB-first bitstream, checked by mx.dequantize)."""
    n, k = q.shape
    b = ((q[:, :, None].astype(np.uint32) >> np.arange(bits, dtype=np.uint32)) & 1).astype(np.uint8)
    return np.packbits(b.reshape(n, k * bits), axis=1, bitorder="little").view(np.uint32)


def convert(t: str, raw: np.ndarray, rows=None, cols32=None):
    """GGUF rows of type t -> (words, scales f16, biases f16, bits). rows: a row permutation; cols32: a permutation of
    the 32-column groups (whole groups move: exact for the per-32 formats)."""
    raw = np.asarray(raw if rows is None else raw[rows])
    if t in ("Q8_0", "Q5_K", "Q4_K"):
        if t == "Q8_0":
            qi, d = gguf.split_q8_0(raw)
            q = (qi.astype(np.int16) + 128).astype(np.uint32)
            s = d.astype(np.float32)
            o = -128 * s
            bits = 8
        else:
            q, d, dmin, sc, m = (gguf.q5_k_parts if t == "Q5_K" else gguf.q4_k_parts)(raw)
            s = np.repeat(d.astype(np.float32), 8, axis=1) * sc
            o = -np.repeat(dmin.astype(np.float32), 8, axis=1) * m
            bits = 5 if t == "Q5_K" else 4
        if cols32 is not None:
            n = q.shape[0]
            q = q.reshape(n, -1, 32)[:, cols32].reshape(n, -1)
            s, o = s[:, cols32], o[:, cols32]
        return _pack(q, bits), s.astype(np.float16), o.astype(np.float16), bits
    import mlx.core as mx
    w = gguf.dequant(t, raw).astype(np.float32)
    if cols32 is not None:
        n = w.shape[0]
        w = w.reshape(n, -1, 32)[:, cols32].reshape(n, -1)
    bits = 6 if t == "Q6_K" else 4
    wq, s, o = mx.quantize(mx.array(w.astype(np.float16)), group_size=32, bits=bits)
    return np.array(wq), np.array(s), np.array(o), bits


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    src = Path(R.snapshot())
    for f in src.iterdir():
        if f.name.startswith("tokenizer") or f.name in ("chat_template.jinja", "generation_config.json", "vocab.json",
                                                        "merges.txt"):
            shutil.copy(f, out / f.name)
    cfg = json.loads((src / "config.json").read_text())
    g = gguf.read(R.path())
    from safetensors.numpy import save_file
    shard, nbytes, n, index, qcfg = {}, 0, 0, {}, {"group_size": 32, "bits": 5, "mode": "affine"}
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

    def quant(path, name, rows=None, cols32=None):
        t = g.tensors[name].type
        raw = g.raw(name)
        idx = np.arange(raw.shape[0]) if rows is None else rows
        parts = [convert(t, raw, idx[s:s + 4096], cols32) for s in range(0, len(idx), 4096)]
        put(path + ".weight", np.concatenate([p[0] for p in parts]))
        put(path + ".scales", np.concatenate([p[1] for p in parts]))
        put(path + ".biases", np.concatenate([p[2] for p in parts]))
        qcfg[path] = {"group_size": 32, "bits": parts[0][3]}

    def vec(path, name, idx=None, dtype=np.float16):
        a = np.array(g.f32(name), np.float32)
        put(path, (a if idx is None else a[idx]).astype(dtype))

    key = 2 * HK * D
    qkv_rows = np.concatenate([np.arange(key), key + VCH])
    out_cols32 = (HV_SRC[:, None] * (D // 32) + np.arange(D // 32)[None, :]).reshape(-1)
    for i in range(R.LAYERS):
        b, p = f"blk.{i}.", f"{P}layers.{i}."
        vec(p + "input_layernorm.weight", b + "attn_norm.weight")
        vec(p + "post_attention_layernorm.weight", b + "post_attention_norm.weight")
        for m, s in (("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"), ("down_proj", "ffn_down")):
            quant(p + "mlp." + m, b + s + ".weight")
        if R.is_attention(i):
            a = p + "self_attn."
            for m, s in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")):
                quant(a + m, b + s + ".weight")
            vec(a + "q_norm.weight", b + "attn_q_norm.weight")
            vec(a + "k_norm.weight", b + "attn_k_norm.weight")
        else:
            a = p + "linear_attn."
            quant(a + "in_proj_qkv", b + "attn_qkv.weight", rows=qkv_rows)
            quant(a + "in_proj_z", b + "attn_gate.weight", rows=VCH)
            quant(a + "in_proj_b", b + "ssm_beta.weight", rows=HV_SRC)
            quant(a + "in_proj_a", b + "ssm_alpha.weight", rows=HV_SRC)
            quant(a + "out_proj", b + "ssm_out.weight", cols32=out_cols32)
            conv = np.array(g.f32(b + "ssm_conv1d.weight"), np.float32)[qkv_rows]   # [10240, 4]
            put(a + "conv1d.weight", conv[:, :, None].astype(np.float16))           # MLX [C, kernel, 1]
            put(a + "A_log", np.log(-np.array(g.f32(b + "ssm_a"), np.float64))[HV_SRC].astype(np.float32))
            vec(a + "dt_bias", b + "ssm_dt.bias", HV_SRC)
            vec(a + "norm.weight", b + "ssm_norm.weight")
        print(f"layer {i} done", flush=True)
    vec(P + "norm.weight", "output_norm.weight")
    quant(P + "embed_tokens", "token_embd.weight")
    quant("language_model.lm_head", "output.weight")
    flush()
    cfg["quantization"] = qcfg
    cfg["quantization_config"] = qcfg
    cfg["dtype"] = "float16"
    cfg.setdefault("text_config", {})["dtype"] = "float16"
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}, indent=1))
    print(f"{n} shards in {out}")


if __name__ == "__main__":
    main()
