"""Qwen3.8 27B: models/qwen38/reference_gguf.py (the file's arithmetic, GGUF head order) against transformers' own
Qwen3_5 modules (HF head order) on the real weights of the first 4 layers (3 Gated DeltaNet + 1 attention), float32:
a prefill of 70 tokens (crosses HF's 64-token GDN chunk) then 3 cached decode steps. Proves the conversion rules of
the plan doc ("Exact math"): norm gains +1, the tiled value-head order, ssm_a = -exp(A_log), the q | gate interleave.

Needs the GGUF (~20 GB, LOKINFER_QWEN38_DIR) and ~12 GB of RAM: marked big (run with --run-long)."""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.long

R = pytest.importorskip("models.qwen38.reference_gguf")
NL = 4


def _have_file():
    return os.path.exists(os.path.join(R.LOCAL_DIR, R.FILE))


def _hf_model(m):
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel, Qwen3_5TextRotaryEmbedding

    cfg = AutoConfig.from_pretrained(R.snapshot()).text_config
    cfg.num_hidden_layers = NL
    cfg.layer_types = cfg.layer_types[:NL]
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        hf = Qwen3_5TextModel(cfg)
    hf.rotary_emb = Qwen3_5TextRotaryEmbedding(cfg)
    f = torch.float32

    def P(t):
        return torch.nn.Parameter(t.to(f).contiguous(), requires_grad=False)

    # GGUF value head j' = r * 16 + kh  <->  HF head j = kh * 3 + r
    hv_src = torch.tensor([(j % 3) * R.HK + j // 3 for j in range(R.HV)])
    vch = (hv_src[:, None] * R.DV + torch.arange(R.DV)[None, :]).reshape(-1)          # HF V channel -> GGUF
    for i in range(NL):
        L, lay = m.layers[i], hf.layers[i]
        lay.input_layernorm.weight = P(L["attn_norm"] - 1)
        lay.post_attention_layernorm.weight = P(L["post_norm"] - 1)
        lay.mlp.gate_proj.weight = P(L["gate"].w(f))
        lay.mlp.up_proj.weight = P(L["up"].w(f))
        lay.mlp.down_proj.weight = P(L["down"].w(f))
        if R.is_attention(i):
            a = lay.self_attn
            a.q_proj.weight, a.k_proj.weight = P(L["q"].w(f)), P(L["k"].w(f))
            a.v_proj.weight, a.o_proj.weight = P(L["v"].w(f)), P(L["output"].w(f))
            a.q_norm.weight, a.k_norm.weight = P(L["q_norm"] - 1), P(L["k_norm"] - 1)
        else:
            g = lay.linear_attn
            qkv = L["qkv"].w(f)
            g.in_proj_qkv.weight = P(torch.cat([qkv[:2 * R.KEY_DIM], qkv[2 * R.KEY_DIM:][vch]]))
            conv = L["conv"]
            g.conv1d.weight = P(torch.cat([conv[:2 * R.KEY_DIM], conv[2 * R.KEY_DIM:][vch]])[:, None, :])
            g.in_proj_z.weight = P(L["z"].w(f)[vch])
            g.in_proj_b.weight = P(L["beta"].w(f)[hv_src])
            g.in_proj_a.weight = P(L["alpha"].w(f)[hv_src])
            g.A_log = P(torch.log(-L["a"].double())[hv_src])
            g.dt_bias = P(L["dt"][hv_src])
            g.norm.weight = P(L["ssm_norm"])
            g.out_proj.weight = P(L["out"].w(f)[:, vch])
    hf.norm.weight = P(m.out_norm - 1)
    hf.eval()
    return hf


@pytest.mark.skipif(not _have_file(), reason="Qwen3.8 GGUF not downloaded")
def test_reference_matches_transformers_4_layers():
    from transformers import DynamicCache

    torch.manual_seed(0)
    m = R.load_model(torch.float32)
    m.layers = m.layers[:NL]
    hf = _hf_model(m)
    ids = np.random.default_rng(0).integers(0, R.VOCAB, 73)
    pre, dec = ids[:70], ids[70:]
    st = R.State(m)
    with torch.no_grad():
        mine = [R.forward(m, pre, st)] + [R.forward(m, [t], st) for t in dec]
        cache = DynamicCache(config=hf.config)
        theirs = [hf(inputs_embeds=R.embed(m, pre)[None], past_key_values=cache, use_cache=True).last_hidden_state[0]]
        for t in dec:
            theirs.append(hf(inputs_embeds=R.embed(m, [t])[None], past_key_values=cache,
                             use_cache=True).last_hidden_state[0])
    for a, b in zip(mine, theirs):
        err = (a - b).abs().max() / b.abs().max()
        print("rel err", float(err))
        assert err < 2e-4, float(err)
