"""Gemma 4 31B from unsloth's QAT GGUF (gemma-4-31B-it-qat-UD-Q4_K_XL.gguf: every matrix Q4_0, norms F32): the file's
arithmetic in torch through transformers' own Gemma 4 text model, for golden data and as a torch reference
(docs/impl-notes/gemma4-31b-port-plan.md). The format's own implementation is llama.cpp (src/models/gemma4.cpp): where
the two differ, this module follows llama.cpp (embedding scale sqrt(5376) in f32, not transformers' bf16-rounded 73.5).

    from models.gemma4 import reference_gguf as G
    model = G.load_model(torch.float32)          # CPU, f32 on the exactly dequantized weights (exact: d f16 x (q - 8))
    h = G.forward(model, ids)                    # final normed rows [L, D]
    toks = G.greedy(model, ids, max_new=32)

Q4_0: blocks of 32 = f16 d + 16 bytes of nibbles, w = d (q - 8) (models/llama3/gguf.py). No Q / K row permutation
(Gemma uses NeoX rotate-half RoPE in llama.cpp too). Global layers: no v_proj (attention_k_eq_v: V = rms(Wk x) before
k_norm / RoPE), proportional RoPE = the file's rope_freqs (64 x 1, then 1e30: identity pairs). Weights stay quantized
(the mmapped file: never a second copy); each matrix dequantizes on the fly in the compute dtype. Does not import
lokinfer.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch

from models.llama3 import gguf

os.environ.setdefault("HF_HUB_OFFLINE", "1")

REPO, FILE = "unsloth/gemma-4-31B-it-qat-GGUF", "gemma-4-31B-it-qat-UD-Q4_K_XL.gguf"
CONFIG_REPO = "google/gemma-4-31B-it"  # config.json + tokenizer (the same model)
LOCAL_DIR = os.path.expanduser(os.environ.get("LOKINFER_GEMMA4_DIR", "~/i/lokinfer-baselines/models/gemma4"))
EOS = (1, 106, 50)  # generation_config.json eos_token_id (<eos>, <turn|>, ...)
PREFILL_CHUNK = 256


def path() -> str:
    p = os.path.join(LOCAL_DIR, FILE)
    if os.path.exists(p):
        return p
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
    """The chat template's ids for one user turn + the model turn header (generation prompt)."""
    tok = tokenizer()
    ids = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, tokenize=True)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    return np.asarray(ids, np.int64)


def dequant_q4_0(raw: torch.Tensor, dtype) -> torch.Tensor:
    """Q4_0 rows uint8 [R, K / 32 * 18] -> [R, K] in dtype (exact in f32 / f64: 11-bit d times a 4-bit integer)."""
    r = raw.shape[0]
    b = raw.reshape(r, -1, 18)
    ct = torch.float64 if dtype == torch.float64 else torch.float32
    d = b[:, :, :2].contiguous().view(torch.float16).to(ct)            # [R, G, 1]
    qs = b[:, :, 2:]
    q = torch.cat([qs & 0xF, qs >> 4], dim=2).to(ct) - 8.0             # [R, G, 32]
    return (q * d).reshape(r, -1).to(dtype)


class QLinear(torch.nn.Module):
    """A Q4_0 matrix kept as the file's bytes; y = x W^T with W dequantized on the fly."""
    f16w = False  # True: weights rounded once to f16 (d (q - 8) needs up to 14 significant bits: not always f16-exact)

    def __init__(self, raw: np.ndarray):
        super().__init__()
        self.register_buffer("raw", torch.from_numpy(np.asarray(raw)), persistent=False)

    def _w(self, raw, dtype):
        if self.f16w:  # the exact value rounded once to f16 (an f16 dequant: half(d) * half(q - 8) rounded)
            return dequant_q4_0(raw, torch.float32).to(torch.float16).to(dtype)
        return dequant_q4_0(raw, dtype)

    def weight_of(self, rows, dtype):
        return self._w(self.raw[rows], dtype)

    def forward(self, x):
        return x @ self._w(self.raw, x.dtype).t()


def load_model(dtype=torch.float32, device: str = "cpu", weights: str = "true"):
    """dtype float64 / float32: CPU; float16: "mps" too (the raw Q4_0 bytes move to the GPU, ~17.3 GB).
    weights="true": the exact dequantized weights; "f16w": rounded once to f16."""
    import warnings

    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

    if weights not in ("true", "f16w"):
        raise ValueError("weights must be 'true' or 'f16w'")
    QLinear.f16w = weights == "f16w"
    cfg = text_config()
    g = gguf.read(path())
    assert g.meta["gemma4.block_count"] == cfg.num_hidden_layers and g.meta["gemma4.embedding_length"] == cfg.hidden_size
    with torch.device("meta"):
        m = Gemma4ForCausalLM(cfg)
    m.eval()

    def f32(name):
        return torch.nn.Parameter(torch.from_numpy(np.array(g.f32(name))).to(dtype), requires_grad=False)

    def q(name):
        assert g.tensors[name].type == "Q4_0", (name, g.tensors[name].type)
        return QLinear(g.raw(name))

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
            a.v_norm = a.v_norm.to_empty(device="cpu")  # no parameters (with_scale=False)
            layer.mlp.gate_proj, layer.mlp.up_proj = q(p + "ffn_gate.weight"), q(p + "ffn_up.weight")
            layer.mlp.down_proj = q(p + "ffn_down.weight")
            layer.input_layernorm.weight = f32(p + "attn_norm.weight")
            layer.post_attention_layernorm.weight = f32(p + "post_attention_norm.weight")
            layer.pre_feedforward_layernorm.weight = f32(p + "ffn_norm.weight")
            layer.post_feedforward_layernorm.weight = f32(p + "post_ffw_norm.weight")
            layer.layer_scalar = torch.from_numpy(np.array(g.f32(p + "layer_output_scale.weight"))).to(dtype)
        m.model.norm.weight = f32("output_norm.weight")
        m.model.embed_tokens = q("token_embd.weight")  # gathered row by row (embed() below); also the tied head
        m.lm_head = m.model.embed_tokens
    # the rotary tables, rebuilt on the CPU in f32 / f64 (meta buffers otherwise)
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding
    m.model.rotary_emb = Gemma4TextRotaryEmbedding(cfg)
    rf = np.array(g.f32("rope_freqs.weight"))  # proportional RoPE of the global layers: the file's divisors
    ct = torch.float64 if dtype == torch.float64 else torch.float32
    for mod in m.model.rotary_emb.modules():
        for n, b in list(mod.named_buffers(recurse=False)):
            if b.is_floating_point():
                setattr(mod, n, b.to(ct))
    bad = [n for n, t in list(m.named_parameters()) + list(m.named_buffers()) if t.is_meta]
    assert not bad, bad[:5]
    m._compute_dtype = dtype
    m._rope_freqs = rf
    m._embed_scale = float(np.float32(math.sqrt(cfg.hidden_size)))  # llama.cpp: sqrtf(n_embd)
    return m.to(device)


@torch.no_grad()
def embed(model, ids: torch.Tensor) -> torch.Tensor:
    e = model.model.embed_tokens
    rows = e.weight_of(ids.reshape(-1).to(e.raw.device), model._compute_dtype)
    return (rows * model._embed_scale).reshape(*ids.shape, -1)


@torch.no_grad()
def logits(model, h: torch.Tensor, block: int = 16384) -> torch.Tensor:
    """Soft-capped f32 logits of final normed rows h [R, D] through the tied Q4_0 head (dequantized in row slices)."""
    w = model.model.embed_tokens
    z = torch.cat([h @ w.weight_of(slice(i, i + block), h.dtype).t() for i in range(0, w.raw.shape[0], block)], -1)
    c = model.config.final_logit_softcapping
    return (torch.tanh(z.double() / c) * c).float() if z.dtype == torch.float64 else (torch.tanh(z.float() / c) * c)


@torch.no_grad()
def forward(model, ids: np.ndarray, on_rows=None) -> torch.Tensor:
    """The whole sequence in chunks on one KV cache; returns the final normed rows [L, D]."""
    from transformers import DynamicCache

    dev = model.model.norm.weight.device
    t = torch.from_numpy(np.asarray(ids, np.int64)).to(dev)[None]
    cache = DynamicCache(config=model.config)
    out = []
    for s in range(0, t.shape[1], PREFILL_CHUNK):
        e = min(t.shape[1], s + PREFILL_CHUNK)
        h = model.model(inputs_embeds=embed(model, t[:, s:e]), past_key_values=cache, use_cache=True,
                        position_ids=torch.arange(s, e, device=dev)[None]).last_hidden_state[0]
        if on_rows is not None:
            on_rows(s, e, h)
        out.append(h)
    return torch.cat(out)


@torch.no_grad()
def greedy(model, ids: np.ndarray, max_new: int) -> list[int]:
    from transformers import DynamicCache

    dev = model.model.norm.weight.device
    t = torch.from_numpy(np.asarray(ids, np.int64)).to(dev)[None]
    cache = DynamicCache(config=model.config)
    for s in range(0, t.shape[1], PREFILL_CHUNK):
        e = min(t.shape[1], s + PREFILL_CHUNK)
        h = model.model(inputs_embeds=embed(model, t[:, s:e]), past_key_values=cache, use_cache=True,
                        position_ids=torch.arange(s, e, device=dev)[None]).last_hidden_state[0]
    toks, pos = [], t.shape[1]
    while True:
        tok = int(logits(model, h[-1:]).argmax(-1))
        toks.append(tok)
        if tok in EOS or len(toks) >= max_new:
            return toks
        h = model.model(inputs_embeds=embed(model, torch.tensor([[tok]], device=dev)), past_key_values=cache,
                        use_cache=True, position_ids=torch.tensor([[pos]], device=dev)).last_hidden_state[0]
        pos += 1
