"""Llama 3.x in MLX's 8-bit / 4-bit affine formats (the 8-bit port, docs/impl-notes/llama3-q8-port-plan.md; the 4-bit
port, docs/impl-notes/llama3-q4-port-plan.md: sizes "8b-q4" / "3b-q4"): the checkpoint's
own arithmetic in torch, for golden data and as a torch reference. The format's own implementation is mlx-lm (used for
its greedy tokens); this module is the same model computed exactly (float64) or in f16.

    from models.llama3 import reference as R, reference_q8 as Q
    model = Q.load_model("8b", torch.float64)          # CPU, float64 on the dequantized weights
    toks = R.greedy(model, ids, max_new=64)            # R.forward / R.greedy / R.embed / R.logits all work

Format (B1): every Linear and the embedding hold `weight` U32 [out, in / 4] (4 uint8 per word, natural order on
little-endian), `scales` / `biases` F16 [out, in / 64]; w = scale * q + bias per group of 64 (q unsigned 0..255).
Norm gains F16, unquantized. The 8B has its own quantized lm_head, the 3B ties the head to the embedding. 4-bit: `weight`
U32 [out, in / 8], value j of a word in bits 4 * (j % 8) (byte i of a row = values 2i (low nibble), 2i + 1 (high)),
kept packed as uint8 [out, in / 2] and unpacked by dequantize (the width follows from the shapes).

Weights stay quantized in memory (~8 GB for the 8B); each layer dequantizes on the fly in the compute dtype (float64
on the CPU: exact, the dequantized value of the format; f16 on MPS: rounded like MLX's qmm path). Does not import
lokinfer.
"""
from __future__ import annotations

import json
import os
import struct

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")

MODELS = {
    "8b": ("mlx-community/Meta-Llama-3.1-8B-Instruct-8bit", "142d428004044c37c441272c91316251d9aecc58"),
    "3b": ("mlx-community/Llama-3.2-3B-Instruct-8bit", "ff054899609078569493def2823f9acd2780c0c9"),
    "8b-q4": ("mlx-community/Meta-Llama-3.1-8B-Instruct-4bit", "241a666dad6cb93c8ff213d39a7f34a36bf26db4"),
    "3b-q4": ("mlx-community/Llama-3.2-3B-Instruct-4bit", "7f0dc925e0d0afb0322d96f9255cfddf2ba5636e"),
}
GROUP = 64


def snapshot(size: str) -> str:
    from huggingface_hub import snapshot_download

    hf_id, rev = MODELS[size]
    return snapshot_download(hf_id, revision=rev)


def read_tensors(path: str) -> dict[str, np.ndarray]:
    """All tensors of the checkpoint as numpy arrays (U32 weights viewed as uint8 [out, in] at 8 bits, the packed
    uint8 [out, in / 2] at 4 bits: 4 bytes per word either way; F16 as float16)."""
    import glob

    out = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
        base = 8 + n
        mm = np.memmap(f, dtype=np.uint8, mode="r")
        for k, v in header.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            raw = mm[base + a: base + b]
            if v["dtype"] == "U32":  # 4 bytes per word: 8 bits = value j is byte j; 4 bits = 2 values per byte
                out[k] = np.asarray(raw).reshape(v["shape"][0], v["shape"][1] * 4)
            elif v["dtype"] == "F16":
                out[k] = np.asarray(raw).view(np.float16).reshape(v["shape"])
            else:
                raise ValueError(f"{k}: unexpected dtype {v['dtype']}")
    return out


def unpack4(q: torch.Tensor) -> torch.Tensor:
    """Packed 4-bit uint8 [R, K / 2] -> uint8 [R, K] (byte i = values 2i (low nibble), 2i + 1 (high nibble))."""
    return torch.stack((q & 0x0F, q >> 4), dim=-1).reshape(q.shape[0], q.shape[1] * 2)


def dequantize(q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, dtype, f16w: bool = False) -> torch.Tensor:
    """w = scale * q + bias per group of 64 (q uint8 [R, K], or packed 4-bit [R, K / 2]; scales / biases [R, K / 64]),
    returned in dtype.
    f16w=False: computed in dtype (exact in float64). f16w=True: the exact value rounded once to f16 (what
    mx.dequantize and MLX's qmm path produce), then cast to dtype."""
    if q.shape[1] * 2 == scales.shape[1] * GROUP:  # 4-bit, packed
        q = unpack4(q)
    r, k = q.shape
    ct = torch.float32 if f16w and dtype == torch.float16 else (torch.float64 if f16w else dtype)
    w = q.to(ct).view(r, k // GROUP, GROUP)
    w = (w * scales.to(ct)[:, :, None] + biases.to(ct)[:, :, None]).view(r, k)
    return w.to(torch.float16).to(dtype) if f16w else w


class QLinear(torch.nn.Module):
    def __init__(self, q, scales, biases):
        super().__init__()
        self.register_buffer("q", q, persistent=False)
        self.register_buffer("scales", scales, persistent=False)
        self.register_buffer("biases", biases, persistent=False)

    f16w = False

    def forward(self, x):
        return x @ dequantize(self.q, self.scales, self.biases, x.dtype, self.f16w).t()


def load_model(size: str, dtype=torch.float64, device: str = "cpu", weights: str = "true"):
    """The model with quantized storage and on-the-fly dequantization in `dtype` (float64 / float32: CPU only;
    float16: any device, e.g. "mps"). weights="true": the exact dequantized weights; "f16w": rounded to f16 once."""
    from transformers import AutoConfig, LlamaForCausalLM
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    if weights not in ("true", "f16w"):
        raise ValueError("weights must be 'true' or 'f16w'")
    QLinear.f16w = weights == "f16w"
    if dtype in (torch.float32, torch.float64) and device != "cpu":
        raise ValueError("f32 / f64 reference runs are CPU only")
    path = snapshot(size)
    cfg = AutoConfig.from_pretrained(path)
    t = read_tensors(path)
    with torch.device("meta"):
        m = LlamaForCausalLM(cfg)
    m.eval()

    def ql(prefix):
        return QLinear(torch.from_numpy(t[prefix + ".weight"]), torch.from_numpy(t[prefix + ".scales"]),
                       torch.from_numpy(t[prefix + ".biases"]))

    for i, layer in enumerate(m.model.layers):
        p = f"model.layers.{i}."
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(layer.self_attn, name, ql(p + "self_attn." + name))
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(layer.mlp, name, ql(p + "mlp." + name))
        layer.input_layernorm.weight = torch.nn.Parameter(torch.from_numpy(t[p + "input_layernorm.weight"]).to(dtype),
                                                          requires_grad=False)
        layer.post_attention_layernorm.weight = torch.nn.Parameter(
            torch.from_numpy(t[p + "post_attention_layernorm.weight"]).to(dtype), requires_grad=False)
    m.model.norm.weight = torch.nn.Parameter(torch.from_numpy(t["model.norm.weight"]).to(dtype), requires_grad=False)
    m.model.embed_tokens = ql("model.embed_tokens")  # gathered row by row (embed() below)
    m.lm_head = ql("lm_head") if "lm_head.weight" in t else m.model.embed_tokens  # 3B: tied
    m.model.rotary_emb = LlamaRotaryEmbedding(config=cfg)  # rebuilt on the CPU: exact f32 llama3 inv_freq
    m._compute_dtype = dtype
    m._q8 = True
    for mod in m.modules():  # rotary inv_freq f32 -> compute dtype exactly
        for n, b in mod.named_buffers(recurse=False):
            if b.is_floating_point() and n == "inv_freq":
                setattr(mod, n, b.to(torch.float64 if dtype == torch.float64 else torch.float32))
    return m.to(device)


@torch.no_grad()
def embed(model, ids: torch.Tensor) -> torch.Tensor:
    e = model.model.embed_tokens
    flat = ids.reshape(-1)
    rows = dequantize(e.q[flat], e.scales[flat], e.biases[flat], model._compute_dtype, QLinear.f16w)
    return rows.reshape(*ids.shape, -1)


@torch.no_grad()
def logits(model, h: torch.Tensor, block: int = 8192) -> torch.Tensor:
    """Logits (f32) of normed rows h [R, D] through the quantized head, dequantized in slices of rows."""
    w = model.lm_head
    dt = h.dtype
    return torch.cat([h @ dequantize(w.q[i:i + block], w.scales[i:i + block], w.biases[i:i + block], dt, QLinear.f16w).t()
                      for i in range(0, w.q.shape[0], block)], dim=-1).float()
