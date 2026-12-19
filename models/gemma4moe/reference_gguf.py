"""Gemma 4 26B-A4B (MoE) from unsloth's QAT GGUF (gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf: every matrix Q4_0, norms
and the router F32): the file's arithmetic in torch through transformers' own Gemma 4 text model, for golden data and
as a torch reference (docs/impl-notes/gemma4-26b-port-plan.md).

    from models.gemma4moe import reference_gguf as G
    model = G.load_model(torch.float32)          # CPU, f32 on the exactly dequantized weights
    h = G.forward(model, ids)                    # final normed rows [L, D]
    toks = G.greedy(model, ids, max_new=32)

Same layer as the 31B (models/gemma4/reference_gguf.py: Q4_0 = f16 d + 32 nibbles, w = d (q - 8); k_eq_v global layers;
proportional RoPE from the file's rope_freqs; embedding x sqrt(D) in f32) plus, per layer, a MoE block beside the dense
GeGLU MLP (transformers Gemma4TextRouter / Gemma4TextExperts):

    router:  p = softmax(W_r (rms(h) * s_r / sqrt(D)))  (f32, 128 experts; rms without gain; s_r = the file's
             ffn_gate_inp.scale = transformers' router.scale, 31.25 in every layer: the 1/sqrt(D) is NOT folded in)
             top 8 of p, renormalized to sum 1, times per_expert_scale[e] (ffn_down_exps.scale)
    expert:  down_e(gelu_tanh(gate_e x) * up_e x), x = pre_ffw_norm_2(h); gate | up = ffn_gate_up_exps rows [0, 704) |
             [704, 1408)
    out:     post_ffw_norm(post_ffw_norm_1(mlp(ffn_norm(h))) + post_ffw_norm_2(sum_k w_k expert_k(x)))

Experts stay quantized in the mmapped file: only the selected experts are dequantized, per call. Does not import lokinfer.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch

from models.gemma4.reference_gguf import QLinear, dequant_q4_0, embed, forward, greedy, logits  # noqa: F401
from models.llama3 import gguf

os.environ.setdefault("HF_HUB_OFFLINE", "1")

REPO, FILE = "unsloth/gemma-4-26B-A4B-it-qat-GGUF", "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"
CONFIG_REPO = "google/gemma-4-26B-A4B-it"  # config.json + tokenizer (the same model)
EOS = (1, 106, 50)
PREFILL_CHUNK = 256
# the file's ffn_gate_inp.scale (31.25 in every layer) vs transformers' router: h * scale * D^-0.5. False (checked
# 2026-12-19): the file holds transformers' scale, D^-0.5 still applies ("Paris" vs a wrong answer with True).
ROUTER_SCALE_FOLDED = False


def path() -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, FILE)


def snapshot() -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(CONFIG_REPO, allow_patterns=["config.json", "tokenizer*", "chat_template.jinja", "generation_config.json"])


def text_config():
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(snapshot()).text_config
    cfg._attn_implementation = "eager"
    return cfg


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(snapshot())


def prompt_ids(user: str) -> np.ndarray:
    tok = tokenizer()
    ids = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, tokenize=True)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    return np.asarray(ids, np.int64)


class QExperts(torch.nn.Module):
    """ffn_gate_up_exps [E, 2F, D] + ffn_down_exps [E, D, F], Q4_0, kept as the file's bytes; only the experts a call
    selects are dequantized (in the compute dtype)."""
    f16w = False

    def __init__(self, gate_up: np.ndarray, down: np.ndarray, act):
        super().__init__()
        self.register_buffer("gu", torch.from_numpy(np.asarray(gate_up)), persistent=False)   # [E, 2F, D/32*18]
        self.register_buffer("dn", torch.from_numpy(np.asarray(down)), persistent=False)      # [E, D, F/32*18]
        self.act = act

    def _w(self, raw, dtype):
        if self.f16w:
            return dequant_q4_0(raw, torch.float32).to(torch.float16).to(dtype)
        return dequant_q4_0(raw, dtype)

    def forward(self, x, top_k_index, top_k_weights):
        out = torch.zeros_like(x)
        for e in torch.unique(top_k_index).tolist():
            tok, pos = torch.where(top_k_index == e)
            xe = x[tok]
            gu = xe @ self._w(self.gu[e], x.dtype).t()
            f = gu.shape[-1] // 2
            h = self.act(gu[:, :f]) * gu[:, f:]
            y = h @ self._w(self.dn[e], x.dtype).t()
            out.index_add_(0, tok, y * top_k_weights[tok, pos, None].to(x.dtype))
        return out


def load_model(dtype=torch.float32, device: str = "cpu", weights: str = "true"):
    """dtype float64 / float32: CPU; float16: "mps" too. weights="true": the exact dequantized weights; "f16w": each
    weight rounded once to f16."""
    import warnings

    from transformers.activations import ACT2FN
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM, Gemma4TextRotaryEmbedding

    if weights not in ("true", "f16w"):
        raise ValueError("weights must be 'true' or 'f16w'")
    QLinear.f16w = QExperts.f16w = weights == "f16w"
    cfg = text_config()
    g = gguf.read(path())
    assert g.meta["gemma4.block_count"] == cfg.num_hidden_layers and g.meta["gemma4.embedding_length"] == cfg.hidden_size
    assert g.meta["gemma4.expert_count"] == cfg.num_experts and g.meta["gemma4.expert_used_count"] == cfg.top_k_experts
    with torch.device("meta"):
        m = Gemma4ForCausalLM(cfg)
    m.eval()

    def t32(name):
        return torch.from_numpy(np.array(g.f32(name))).to(dtype)

    def f32(name):
        return torch.nn.Parameter(t32(name), requires_grad=False)

    def q(name):
        assert g.tensors[name].type == "Q4_0", (name, g.tensors[name].type)
        return QLinear(g.raw(name))

    def q3(name, e):
        assert g.tensors[name].type == "Q4_0", (name, g.tensors[name].type)
        r = g.raw(name)
        return r.reshape(e, -1, r.shape[-1]) if r.ndim == 2 else r

    D, E = cfg.hidden_size, cfg.num_experts
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # torch.from_numpy on the read-only memmap (never written)
        for i, layer in enumerate(m.model.layers):
            p = f"blk.{i}."
            a = layer.self_attn
            a.q_proj, a.k_proj, a.o_proj = q(p + "attn_q.weight"), q(p + "attn_k.weight"), q(p + "attn_output.weight")
            has_v = (p + "attn_v.weight") in g.tensors
            assert has_v == (a.v_proj is not None), i
            if has_v:
                a.v_proj = q(p + "attn_v.weight")
            a.q_norm.weight, a.k_norm.weight = f32(p + "attn_q_norm.weight"), f32(p + "attn_k_norm.weight")
            a.v_norm = a.v_norm.to_empty(device="cpu")
            layer.mlp.gate_proj, layer.mlp.up_proj = q(p + "ffn_gate.weight"), q(p + "ffn_up.weight")
            layer.mlp.down_proj = q(p + "ffn_down.weight")
            layer.input_layernorm.weight = f32(p + "attn_norm.weight")
            layer.post_attention_layernorm.weight = f32(p + "post_attention_norm.weight")
            layer.pre_feedforward_layernorm.weight = f32(p + "ffn_norm.weight")
            layer.post_feedforward_layernorm.weight = f32(p + "post_ffw_norm.weight")
            layer.post_feedforward_layernorm_1.weight = f32(p + "post_ffw_norm_1.weight")
            layer.post_feedforward_layernorm_2.weight = f32(p + "post_ffw_norm_2.weight")
            layer.pre_feedforward_layernorm_2.weight = f32(p + "pre_ffw_norm_2.weight")
            r = layer.router
            r.norm = r.norm.to_empty(device="cpu")  # no parameters (with_scale=False)
            r.proj.weight = f32(p + "ffn_gate_inp.weight")
            s = t32(p + "ffn_gate_inp.scale")
            if ROUTER_SCALE_FOLDED:  # transformers multiplies by scale and D^-0.5: undo the latter
                s = s / r.scalar_root_size
            r.scale = torch.nn.Parameter(s, requires_grad=False)
            r.per_expert_scale = f32(p + "ffn_down_exps.scale")
            layer.experts = QExperts(q3(p + "ffn_gate_up_exps.weight", E), q3(p + "ffn_down_exps.weight", E),
                                     ACT2FN[cfg.hidden_activation])
            layer.layer_scalar = t32(p + "layer_output_scale.weight")
        m.model.norm.weight = f32("output_norm.weight")
        m.model.embed_tokens = q("token_embd.weight")
        m.lm_head = m.model.embed_tokens
    m.model.rotary_emb = Gemma4TextRotaryEmbedding(cfg)
    rf = np.array(g.f32("rope_freqs.weight"))
    ct = torch.float64 if dtype == torch.float64 else torch.float32
    for mod in m.model.rotary_emb.modules():
        for n, b in list(mod.named_buffers(recurse=False)):
            if b.is_floating_point():
                setattr(mod, n, b.to(ct))
    bad = [n for n, t in list(m.named_parameters()) + list(m.named_buffers()) if t.is_meta]
    assert not bad, bad[:5]
    m._compute_dtype = dtype
    m._rope_freqs = rf
    m._embed_scale = float(np.float32(math.sqrt(D)))
    return m.to(device)
