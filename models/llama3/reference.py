"""Llama 3.x reference (the f16 port, docs/impl-notes/llama3-f16-port-plan.md): transformers' LlamaForCausalLM at
pinned revisions, the caller contract (chunked prefill + greedy decode on a KV cache) and the golden data.

    from models.llama3 import reference as R
    model = R.load_model("1b", torch.float16, "mps")
    ids = R.prompt_ids("1b", "Explain how a bicycle works.")
    toks = R.greedy(model, ids, max_new=64)

Sizes: "8b" = meta-llama/Llama-3.1-8B-Instruct (the Mac target), "1b" = meta-llama/Llama-3.2-1B-Instruct (the iPhone
target). Weights ship bf16. Does not import lokinfer.
"""
from __future__ import annotations

import os

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")

MODELS = {
    "8b": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"),
    "1b": ("meta-llama/Llama-3.2-1B-Instruct", "9213176726f574b556790deb65791e0c5aa438b6"),
    "3b": ("meta-llama/Llama-3.2-3B-Instruct", "0cb88a4f764b7a12671c53f0838cd831a0843b95"),  # the 8-bit port's tokenizer + GGUF source
}
EOS = (128001, 128008, 128009)  # <|end_of_text|>, <|eom_id|>, <|eot_id|>
PREFILL_CHUNK = 2048  # the caller contract's chunk size (one generate call takes T <= 2048 new tokens)

_tokenizers: dict = {}


def tokenizer(size: str):
    if size not in _tokenizers:
        from transformers import AutoTokenizer
        hf_id, rev = MODELS[size]
        _tokenizers[size] = AutoTokenizer.from_pretrained(hf_id, revision=rev)
    return _tokenizers[size]


def prompt_ids(size: str, user: str, system: str | None = None) -> np.ndarray:
    """The chat-template ids of one user turn + the assistant header (what a chat app feeds the model)."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    ids = tokenizer(size).apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    return np.asarray(ids, np.int64)


def load_model(size: str, dtype=torch.float32, device: str = "cpu", weights: str = "true"):
    """weights="true": the bf16 checkpoint; "f16w": rounded to f16 (isolates compute error from weight rounding).
    Parameters are stored in their 2-byte form; f32 / f64 runs are CPU-only and upcast one leaf module at a time
    (_streamed_upcast: peak = the 2-byte model + one layer in f64, never a whole f64 copy: 64 GB for the 8B).
    Buffers (RoPE inv_freq, f32 at init) stay exact: rounding them to f16 would move long-context angles."""
    from transformers import AutoModelForCausalLM

    if weights not in ("true", "f16w"):
        raise ValueError("weights must be 'true' or 'f16w'")
    hf_id, rev = MODELS[size]
    m = AutoModelForCausalLM.from_pretrained(hf_id, revision=rev, dtype=torch.bfloat16,
                                             attn_implementation="eager").eval()
    exact = {(mod, n): b.detach().clone() for mod in m.modules()
             for n, b in mod.named_buffers(recurse=False) if b.is_floating_point()}

    def restore(model):
        dev = next(model.parameters()).device
        for (mod, n), b in exact.items():
            setattr(mod, n, b.to(dev))
        return model

    if weights == "f16w":
        m = restore(m.to(torch.float16))
    if dtype in (torch.float16, torch.bfloat16):
        return restore(m.to(device=device, dtype=dtype))
    if device != "cpu":
        raise ValueError("f32 / f64 reference runs are CPU only")
    return _streamed_upcast(restore(m), dtype)


def _streamed_upcast(m, dtype):
    """Leaf modules get their parameters upcast just before they run and restored after. The embedding is gathered
    from the 2-byte table (embed()), the head is applied by slices (logits())."""
    m._compute_dtype = dtype

    def pre(mod, args):
        mod._stored = {n: p.data for n, p in mod.named_parameters(recurse=False)}
        for n, p in mod.named_parameters(recurse=False):
            p.data = p.data.to(dtype)

    def post(mod, args, out):
        for n, p in mod.named_parameters(recurse=False):
            p.data = mod._stored[n]
        del mod._stored

    skip = {m.model.embed_tokens, m.lm_head}
    for mod in m.modules():
        if mod not in skip and any(True for _ in mod.parameters(recurse=False)):
            mod.register_forward_pre_hook(pre)
            mod.register_forward_hook(post)
    for mod in m.modules():  # rotary inv_freq: upcast f32 -> f64 exactly (no rounding)
        for n, b in mod.named_buffers(recurse=False):
            if b.is_floating_point():
                setattr(mod, n, b.to(dtype))
    return m


def model_dtype(model):
    return getattr(model, "_compute_dtype", next(model.parameters()).dtype)


@torch.no_grad()
def embed(model, ids: torch.Tensor) -> torch.Tensor:
    if getattr(model, "_gguf", False):  # llama.cpp GGUF file (reference_gguf)
        from models.llama3 import reference_gguf

        return reference_gguf.embed(model, ids)
    if getattr(model, "_q8", False):  # MLX 8-bit checkpoint (reference_q8)
        from models.llama3 import reference_q8

        return reference_q8.embed(model, ids)
    return torch.nn.functional.embedding(ids, model.model.embed_tokens.weight).to(model_dtype(model))


@torch.no_grad()
def logits(model, h: torch.Tensor, block: int = 16384) -> torch.Tensor:
    """f32 logits of final normed rows h [R, D] (the head: untied for the 8B, tied for the 1B)."""
    if getattr(model, "_gguf", False):
        from models.llama3 import reference_gguf

        return reference_gguf.logits(model, h)
    if getattr(model, "_q8", False):
        from models.llama3 import reference_q8

        return reference_q8.logits(model, h)
    dt = model_dtype(model)
    w = model.lm_head.weight
    if w.dtype == dt:
        return model.lm_head(h).float()
    return torch.cat([h @ w[i:i + block].to(dt).t() for i in range(0, w.shape[0], block)], dim=-1).float()


def _chunk_for(model) -> int:
    return PREFILL_CHUNK if model_dtype(model) in (torch.float16, torch.bfloat16) else 256


@torch.no_grad()
def forward(model, ids: np.ndarray, on_rows=None) -> torch.Tensor:
    """The whole sequence through the model in chunks on one KV cache (the caller contract's prefill). Returns the
    final normed hidden rows [L, D] (model.model's output, before the head); on_rows(s, e, rows) per chunk."""
    from transformers import DynamicCache

    dev = next(model.parameters()).device
    t = torch.from_numpy(np.asarray(ids, np.int64)).to(dev)[None]
    cache = DynamicCache(config=model.config)
    out = []
    chunk = _chunk_for(model)
    for s in range(0, t.shape[1], chunk):
        e = min(t.shape[1], s + chunk)
        pos = torch.arange(s, e, device=dev)[None]
        h = model.model(inputs_embeds=embed(model, t[:, s:e]), past_key_values=cache, use_cache=True,
                        position_ids=pos).last_hidden_state[0]
        if on_rows is not None:
            on_rows(s, e, h)
        out.append(h)
    return torch.cat(out)


@torch.no_grad()
def greedy(model, ids: np.ndarray, max_new: int) -> list[int]:
    """Chunked prefill, then greedy decode (argmax, the first index on ties) until an EOS or max_new tokens."""
    from transformers import DynamicCache

    dev = next(model.parameters()).device
    t = torch.from_numpy(np.asarray(ids, np.int64)).to(dev)[None]
    cache = DynamicCache(config=model.config)
    chunk = _chunk_for(model)
    for s in range(0, t.shape[1], chunk):
        e = min(t.shape[1], s + chunk)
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
