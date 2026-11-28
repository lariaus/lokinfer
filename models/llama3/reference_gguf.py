"""Llama 3.x from llama.cpp GGUF files (the GGUF ports, docs/impl-notes/llama3-gguf-port-plan.md): the file's own
arithmetic in torch, for golden data and as a torch reference. The format's own implementation is llama.cpp (used
for its greedy tokens); this module is the same model computed exactly (float64) or in f16.

    from models.llama3 import reference as R, reference_gguf as G
    model = G.load_model("3b-q8_0", torch.float64)    # CPU, float64 on the exactly dequantized weights
    toks = R.greedy(model, ids, max_new=64)            # R.forward / R.greedy / R.embed / R.logits all work

Sizes: "8b-q8_0" / "3b-q8_0" (Q8_0: blocks of 32, w = d * q, d f16, q int8); "8b-q4_k_m" / "3b-q4_k_m" (Q4_K_M:
per tensor Q4_K (w = d sc q - dmin m per 32-value sub-block) or Q6_K (w = d sc (q - 32) per 16); models/llama3/gguf.py). Every matrix (embedding and head
included) is quantized; norm gains are F32 in the file; the 3B ties its head to token_embd. The Q / K rows are stored
permuted for llama.cpp's adjacent-pair RoPE (convert_hf_to_gguf); they are un-permuted here (rows only: exact), so
HF's rotate-half RoPE applies. RoPE: the llama3 inv_freq of transformers' config (= base / rope_freqs.weight within
1.4e-7: the file's table is that config's factors).

Weights stay quantized in memory; each layer dequantizes on the fly in the compute dtype (float64: exact; f16:
the exact value rounded once to f16 with weights="f16w", like the GPU paths). Does not import lokinfer.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from models.llama3 import gguf

os.environ.setdefault("HF_HUB_OFFLINE", "1")

# size -> (HF repo, revision, file, the HF config repo for transformers' LlamaConfig / rope)
MODELS = {
    "8b-q8_0": ("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "bf5b95e96dac0462e2a09145ec66cae9a3f12067",
                "Meta-Llama-3.1-8B-Instruct-Q8_0.gguf", "8b"),
    "3b-q8_0": ("bartowski/Llama-3.2-3B-Instruct-GGUF", "5ab33fa94d1d04e903623ae72c95d1696f09f9e8",
                "Llama-3.2-3B-Instruct-Q8_0.gguf", "3b"),
    # Q4_K_M (the F port): Q4_K / Q6_K per tensor (read from the file)
    "8b-q4_k_m": ("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "bf5b95e96dac0462e2a09145ec66cae9a3f12067",
                  "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf", "8b"),
    "3b-q4_k_m": ("bartowski/Llama-3.2-3B-Instruct-GGUF", "5ab33fa94d1d04e903623ae72c95d1696f09f9e8",
                  "Llama-3.2-3B-Instruct-Q4_K_M.gguf", "3b"),
}
LOCAL_DIR = os.path.expanduser(os.environ.get("LOKINFER_GGUF_DIR", "~/.cache/lokinfer/llama3/gguf"))


def path(size: str) -> str:
    """The GGUF file (downloaded once from the pinned revision; LOKINFER_GGUF_DIR may hold it already)."""
    repo, rev, f, _ = MODELS[size]
    p = os.path.join(LOCAL_DIR, f)
    if os.path.exists(p):
        return p
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, f, revision=rev)


def hf_config(size: str):
    """transformers' LlamaConfig for the size (the MLX 8-bit checkpoints' config.json: the same architecture)."""
    from transformers import AutoConfig

    from models.llama3 import reference_q8
    return AutoConfig.from_pretrained(reference_q8.snapshot(MODELS[size][3]))


def matrices(g: gguf.GGUF, heads: int, kv_heads: int) -> dict[str, tuple[str, np.ndarray]]:
    """HF name -> (ggml type, raw rows uint8 [N, row_bytes]) with the Q / K rows un-permuted; norms -> F32 arrays."""
    out = {}
    lin = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
           "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
           "ffn_down": "mlp.down_proj"}
    for n, ti in g.tensors.items():
        if n == "rope_freqs.weight":
            continue
        if n == "token_embd.weight":
            out["model.embed_tokens"] = (ti.type, g.raw(n))
        elif n == "output.weight":
            out["lm_head"] = (ti.type, g.raw(n))
        elif n == "output_norm.weight":
            out["model.norm.weight"] = ("F32", g.f32(n))
        else:
            _, i, mod, _ = n.split(".")  # blk.<i>.<mod>.weight
            p = f"model.layers.{i}."
            if mod == "attn_norm":
                out[p + "input_layernorm.weight"] = ("F32", g.f32(n))
            elif mod == "ffn_norm":
                out[p + "post_attention_layernorm.weight"] = ("F32", g.f32(n))
            else:
                raw = g.raw(n)
                if mod in ("attn_q", "attn_k"):
                    raw = gguf.unpermute_qk(np.asarray(raw), heads if mod == "attn_q" else kv_heads)
                out[p + lin[mod]] = (ti.type, raw)
    return out


def dequantize(t: str, raw: torch.Tensor, dtype, f16w: bool = False) -> torch.Tensor:
    """Raw rows uint8 [R, row_bytes] of ggml type t -> weights [R, K] in dtype. f16w=False: computed in dtype (exact
    in float64). f16w=True: the exact value rounded once to f16, then cast to dtype."""
    r = raw.shape[0]
    if t == "Q8_0":
        b = raw.reshape(r, -1, 34)
        d = b[:, :, :2].contiguous().view(torch.float16)             # [R, K / 32, 1]
        q = b[:, :, 2:].contiguous().view(torch.int8)                # [R, K / 32, 32]
        ct = torch.float32 if f16w and dtype == torch.float16 else (torch.float64 if f16w else dtype)
        w = (q.to(ct) * d.to(ct)).reshape(r, -1)  # exact in float32 too (11 x 8 significant bits)
    elif t in ("Q4_K", "Q6_K"):  # exact float64 values from the numpy dequant (exact in f32 too)
        w = torch.from_numpy(gguf.dequant(t, raw.cpu().numpy()).astype(np.float32))  # exact in f32 (MPS has no f64)
        return (w.to(torch.float16).to(dtype) if f16w else w.to(dtype)).to(raw.device)
    else:
        raise ValueError(f"unsupported ggml type {t}")
    return w.to(torch.float16).to(dtype) if f16w else w


class GLinear(torch.nn.Module):
    f16w = False

    def __init__(self, t: str, raw: np.ndarray):
        super().__init__()
        self.t = t
        self.register_buffer("raw", torch.from_numpy(np.ascontiguousarray(raw)), persistent=False)
        self._kq = None  # K-quants: (values u8 [N, K], s, o per sub-block) on the device, built on first use

    def _kparts(self, device, dtype):
        """Unpacked K-quant values (1 byte per weight) + per-sub-block scales s (and offsets o) in the compute precision
        (float64 on the CPU, float32 elsewhere: both exact), cached: the forward then costs one fused multiply-add per
        weight instead of a numpy unpack of the whole matrix per call."""
        if self._kq is None:
            raw = self.raw.cpu().numpy()
            ct = torch.float64 if device.type == "cpu" else torch.float32
            if self.t == "Q4_K":
                q, d, dmin, sc, m = gguf.q4_k_parts(raw)
                s = np.repeat(d.astype(np.float64), 8, 1) * sc
                o = np.repeat(dmin.astype(np.float64), 8, 1) * m
                parts = (torch.from_numpy(q), torch.from_numpy(s).to(ct), torch.from_numpy(o).to(ct), 32)
            else:
                q, sc, d = gguf.q6_k_parts(raw)
                s = np.repeat(d.astype(np.float64), 16, 1) * sc
                parts = (torch.from_numpy(q), torch.from_numpy(s).to(ct), None, 16)
            self._kq = tuple(p.to(device) if isinstance(p, torch.Tensor) else p for p in parts)
        return self._kq

    def weight_of(self, rows, dtype, device):
        """Dequantized rows (a slice or an index tensor) in dtype."""
        if self.t not in ("Q4_K", "Q6_K"):
            return dequantize(self.t, self.raw[rows], dtype, self.f16w)
        q, s, o, gsz = self._kparts(device, dtype)
        q, s = q[rows], s[rows]
        n, k = q.shape
        v = q.to(s.dtype).view(n, k // gsz, gsz)
        w = (v * s[:, :, None] - o[rows][:, :, None]) if o is not None else (v - 32) * s[:, :, None]
        w = w.reshape(n, k)
        return w.to(torch.float16).to(dtype) if self.f16w else w.to(dtype)

    def forward(self, x):
        if self.t in ("Q4_K", "Q6_K"):
            return x @ self.weight_of(slice(None), x.dtype, x.device).t()
        return x @ dequantize(self.t, self.raw, x.dtype, self.f16w).t()


def load_model(size: str, dtype=torch.float64, device: str = "cpu", weights: str = "true"):
    """The model with quantized storage and on-the-fly dequantization in `dtype` (float64 / float32: CPU only;
    float16: any device, e.g. "mps"). weights="true": the exact dequantized weights; "f16w": rounded to f16 once."""
    import warnings

    from transformers import LlamaForCausalLM
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    if weights not in ("true", "f16w"):
        raise ValueError("weights must be 'true' or 'f16w'")
    GLinear.f16w = weights == "f16w"
    if dtype in (torch.float32, torch.float64) and device != "cpu":
        raise ValueError("f32 / f64 reference runs are CPU only")
    cfg = hf_config(size)
    g = gguf.read(path(size))
    assert g.meta["llama.block_count"] == cfg.num_hidden_layers and g.meta["llama.embedding_length"] == cfg.hidden_size
    t = matrices(g, cfg.num_attention_heads, cfg.num_key_value_heads)
    with torch.device("meta"):
        m = LlamaForCausalLM(cfg)
    m.eval()

    def norm(name):  # F32 gains, kept exact in float64 (the f16 run rounds them like the GPU ops do)
        return torch.nn.Parameter(torch.from_numpy(np.array(t[name][1])).to(dtype), requires_grad=False)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # torch.from_numpy on read-only memmaps (never written)
        for i, layer in enumerate(m.model.layers):
            p = f"model.layers.{i}."
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(layer.self_attn, name, GLinear(*t[p + "self_attn." + name]))
            for name in ("gate_proj", "up_proj", "down_proj"):
                setattr(layer.mlp, name, GLinear(*t[p + "mlp." + name]))
            layer.input_layernorm.weight = norm(p + "input_layernorm.weight")
            layer.post_attention_layernorm.weight = norm(p + "post_attention_layernorm.weight")
        m.model.norm.weight = norm("model.norm.weight")
        m.model.embed_tokens = GLinear(*t["model.embed_tokens"])  # gathered row by row (embed() below)
        m.lm_head = GLinear(*t["lm_head"]) if "lm_head" in t else m.model.embed_tokens  # 3B: tied
    m.model.rotary_emb = LlamaRotaryEmbedding(config=cfg)  # rebuilt on the CPU: exact f32 llama3 inv_freq
    m._compute_dtype = dtype
    m._gguf = True
    for mod in m.modules():
        for n, b in mod.named_buffers(recurse=False):
            if b.is_floating_point() and n == "inv_freq":
                setattr(mod, n, b.to(torch.float64 if dtype == torch.float64 else torch.float32))
    return m.to(device)


@torch.no_grad()
def embed(model, ids: torch.Tensor) -> torch.Tensor:
    e = model.model.embed_tokens
    flat = ids.reshape(-1)
    rows = e.weight_of(flat, model._compute_dtype, e.raw.device)
    return rows.reshape(*ids.shape, -1)


@torch.no_grad()
def logits(model, h: torch.Tensor, block: int = 8192) -> torch.Tensor:
    """Logits (f32) of normed rows h [R, D] through the quantized head, dequantized in slices of rows."""
    w = model.lm_head
    return torch.cat([h @ w.weight_of(slice(i, i + block), h.dtype, h.device).t()
                      for i in range(0, w.raw.shape[0], block)], dim=-1).float()
