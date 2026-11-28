"""Llama 3.2 3B in MLX's microscaling modes (the MX ports G / H, docs/impl-notes/llama3-mx-port-plan.md): the
checkpoint's exact arithmetic in torch, for golden data and as a torch reference. The format's own engine is MLX
(mlx-lm, used for its greedy tokens); this module is the same model computed exactly (float64) or in f16.

    from models.llama3 import reference as R, reference_mx as X
    model = X.load_model("3b-mxfp8", torch.float64)   # CPU, float64 on the exactly dequantized weights
    toks = R.greedy(model, ids, max_new=64)            # R.forward / R.greedy / R.embed / R.logits all work

Weights stay packed (uint32 + E8M0 uint8 scales) and each layer dequantizes on the fly through a 256 / 16-entry table
(models/llama3/mx.py: = mx.dequantize bit for bit). Every weight is exact in f32; "f16w" rounds once to f16 (exact for
MXFP4, all but one MXFP8 weight). The embedding is the tied head. Does not import lokinfer.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from models.llama3 import mx

# size -> (checkpoint dir under the baselines models dir, mode, the HF config size of reference_q8)
MODELS = {
    "3b-mxfp8": ("mlx-3b-mxfp8", "mxfp8", "3b"),
    "3b-mxfp4": ("mlx-3b-mxfp4", "mxfp4", "3b"),
}
def _base_dir() -> str:
    """<baselines>/models/llama3 (lokinfer.local.json "baselines_dir"; LOKINFER_MX_DIR overrides the whole path)."""
    if os.environ.get("LOKINFER_MX_DIR"):
        return os.path.expanduser(os.environ["LOKINFER_MX_DIR"])
    from lokinfer import localconfig
    return os.path.join(localconfig.get("baselines_dir") or ".", "models", "llama3")


def path(size: str) -> str:
    """The converted MLX checkpoint dir (mlx_lm.convert -q --q-mode <mode>; docs/impl-notes/llama3-mx-port-plan.md)."""
    p = os.path.join(_base_dir(), MODELS[size][0])
    if not os.path.exists(os.path.join(p, "config.json")):
        raise FileNotFoundError(f"{p}: convert it first (mlx_lm.convert -q --q-mode {MODELS[size][1]}, see the plan)")
    return p


def hf_config(size: str):
    from transformers import AutoConfig

    from models.llama3 import reference_q8
    return AutoConfig.from_pretrained(reference_q8.snapshot(MODELS[size][2]))


class MLinear(torch.nn.Module):
    """A packed MX matrix; `raw` (rows first) keeps reference_gguf's embed / logits helpers working."""
    f16w = False

    def __init__(self, w: np.ndarray, s: np.ndarray, mode: str):
        super().__init__()
        self.mode = mode
        self.register_buffer("raw", torch.from_numpy(np.ascontiguousarray(w).view(np.int32)), persistent=False)
        self.register_buffer("sc", torch.from_numpy(np.ascontiguousarray(s)), persistent=False)
        self._lut = {}

    def _table(self, device, ct):
        k = (device, ct)
        if k not in self._lut:
            t = mx.E4M3 if self.mode == "mxfp8" else mx.E2M1
            self._lut[k] = torch.from_numpy(np.nan_to_num(t)).to(ct).to(device)
        return self._lut[k]

    def weight_of(self, rows, dtype, device):
        """Exact dequantized rows (a slice or an index tensor) in dtype (via f32 / f64: exact; f16w: rounded once)."""
        w = self.raw[rows].to(device)
        s = self.sc[rows].to(device)
        ct = torch.float64 if device.type == "cpu" else torch.float32
        b = w.contiguous().view(torch.uint8)  # little-endian bytes of the uint32 words
        if self.mode == "mxfp8":
            c = b.long()
        else:
            c = torch.stack([b & 0xF, b >> 4], dim=-1).reshape(b.shape[0], -1).long()
        v = self._table(device, ct)[c]
        n, k = v.shape
        scale = torch.ldexp(torch.ones((), dtype=ct, device=device), s.long() - 127)  # E8M0 (255 = NaN: not present)
        out = (v.view(n, k // 32, 32) * scale[:, :, None]).reshape(n, k)
        return out.to(torch.float16).to(dtype) if self.f16w else out.to(dtype)

    def forward(self, x):
        return x @ self.weight_of(slice(None), x.dtype, x.device).t()


def load_model(size: str, dtype=torch.float64, device: str = "cpu", weights: str = "true"):
    """As reference_gguf.load_model, on the MX checkpoint."""
    import warnings

    from transformers import LlamaForCausalLM
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    if weights not in ("true", "f16w"):
        raise ValueError("weights must be 'true' or 'f16w'")
    MLinear.f16w = weights == "f16w"
    if dtype in (torch.float32, torch.float64) and device != "cpu":
        raise ValueError("f32 / f64 reference runs are CPU only")
    cfg = hf_config(size)
    a, mcfg = mx.read(path(size))
    mode = MODELS[size][1]
    assert mcfg["quantization"]["mode"] == mode and mcfg["quantization"]["group_size"] == 32
    with torch.device("meta"):
        m = LlamaForCausalLM(cfg)
    m.eval()

    def lin(name):
        return MLinear(a[name + ".weight"], a[name + ".scales"], mode)

    def norm(name):  # bf16 gains (exact in f32 / f64; the f16 run rounds them like the GPU ops do)
        return torch.nn.Parameter(torch.from_numpy(np.array(a[name])).to(dtype), requires_grad=False)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, layer in enumerate(m.model.layers):
            p = f"model.layers.{i}."
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(layer.self_attn, name, lin(p + "self_attn." + name))
            for name in ("gate_proj", "up_proj", "down_proj"):
                setattr(layer.mlp, name, lin(p + "mlp." + name))
            layer.input_layernorm.weight = norm(p + "input_layernorm.weight")
            layer.post_attention_layernorm.weight = norm(p + "post_attention_layernorm.weight")
        m.model.norm.weight = norm("model.norm.weight")
        m.model.embed_tokens = lin("model.embed_tokens")
        m.lm_head = lin("lm_head") if "lm_head.weight" in a else m.model.embed_tokens  # 3B: tied
    m.model.rotary_emb = LlamaRotaryEmbedding(config=cfg)
    m._compute_dtype = dtype
    m._gguf = True  # reference.embed / reference.logits: the row-wise helpers of reference_gguf (MLinear has raw)
    for mod in m.modules():
        for n, b in mod.named_buffers(recurse=False):
            if b.is_floating_point() and n == "inv_freq":
                setattr(mod, n, b.to(torch.float64 if dtype == torch.float64 else torch.float32))
    return m.to(device)
