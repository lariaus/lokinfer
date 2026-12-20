"""PyTorch reference of the exact NemoChonk-Nano-95B-A7B MXFP4 GGUF model (MN5), run piece by piece on the CPU.

The model (53 GB) does not fit in the 32 GB Mac's RAM, so the reference never holds it: `run()` walks the 40 blocks
in order, dequantizes ONE block's weights from the memory-mapped GGUF (only the routed experts that some prompt
actually selects), pushes every prompt's 3 residual streams through it, and frees the weights before the next block.
All prompts advance together, so each block is read once. Math in float64 by default (the golden gate), float32 for
quick checks.

Forward pass (docs/impl-notes/mn5-port-plan.md, "Forward pass"); every op is written plainly, no fused kernels:
- wide residual: 3 streams start as the token embedding; read = RMSNorm(sum_s r[s] x_s) * w;
  write: x_i <- sum_k mix[i, k] x_k + w[i] * update.
- block: a = read_attn; MoE blocks also sc = read_moe (pre-mixer streams); mixer (GDP or DSA) writes;
  f = read_ffn; dense FFN(f) or shared(f) + latent routed MoE(sc); FFN writes.
- GDP: conv k=4 + SiLU over [q | k | v]; L2-normalised q, k; per token one decay exp(g) then 3 Householder delta
  steps; o = 128^-0.5 S q; RMSNorm per 64-wide head of o * silu(gate); * ssm_norm; attn_output.
- DSA: 16 x 256 query heads, 1 KV head, no RoPE, scale 1/16; above 2048 visible keys the lightning indexer keeps the
  top 2048 (4 x 128 heads, LayerNorms with bias, relu scores weighted by indexer.proj / sqrt(512)).
- MoE: sigmoid router, selection on sigmoid + bias, weights = sigmoid / sum(top 10) * 3.16; experts in the 768-wide
  latent: down(relu(16 tanh(up z / 16))^2); RMSNorm(768); latent_up; plus the shared expert on f.
"""
from __future__ import annotations

import glob
import math
import os

import numpy as np
import torch

from models.llama3 import gguf

REPO = "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF"
FILE = "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"

DIM = 3072
N_STREAM = 3
RMS_EPS = 1e-5
LN_EPS = 1e-6
# GDP
GH, GDK, GDV, GR, GCONV = 24, 128, 64, 3, 4
# DSA
AH, AD, IH, ID, TOPK = 16, 256, 4, 128, 2048
# MoE
N_EXPERT, N_USED, EXP_SCALE, RELU_CLAMP = 512, 10, 3.16, 16.0


def path() -> str:
    env = os.environ.get("LOKINFER_MN5_GGUF")
    if env:
        return env
    hub = os.path.expanduser("~/.cache/huggingface/hub/models--" + REPO.replace("/", "--"))
    hits = sorted(glob.glob(os.path.join(hub, "snapshots", "*", FILE)))
    if not hits:
        raise FileNotFoundError(f"{FILE} not found (set LOKINFER_MN5_GGUF or download {REPO})")
    return hits[-1]


class Weights:
    """Dequantizing accessor over the memory-mapped GGUF (nothing is cached: callers drop the tensors)."""

    def __init__(self, file: str | None = None, dtype=torch.float64):
        self.g = gguf.read(file or path())
        self.dtype = dtype
        m = self.g.meta
        self.n_layer = int(m["nemochonk.block_count"])
        self.head_kv = list(m["nemochonk.attention.head_count_kv"])
        self.n_ff = list(m["nemochonk.feed_forward_length"])
        self.n_ff_exp = list(m["nemochonk.expert_feed_forward_length"])

    def has(self, name: str) -> bool:
        return name in self.g.tensors

    def get(self, name: str) -> torch.Tensor:
        ti = self.g.tensors[name]
        a = gguf.dequant(ti.type, self.g.raw(name))
        shape = list(ti.shape)
        while len(shape) > 1 and shape[0] == 1:  # the file pads dims with leading 1s
            shape.pop(0)
        return torch.from_numpy(a.reshape(-1)).to(self.dtype).reshape(shape)

    def rows(self, name: str, lo: int, hi: int) -> torch.Tensor:
        """Rows [lo, hi) of a matrix tensor (flattened over every leading dim), dequantized."""
        ti = self.g.tensors[name]
        raw = self.g.raw(name)[lo:hi]
        return torch.from_numpy(gguf.dequant(ti.type, raw).reshape(hi - lo, -1)).to(self.dtype)

    def expert(self, name: str, e: int) -> torch.Tensor:
        """Expert e of a stacked expert tensor [n_expert, out, in] -> [out, in]."""
        ti = self.g.tensors[name]
        out = ti.shape[-2]
        return self.rows(name, e * out, (e + 1) * out)

    def kind(self, il: int) -> str:
        mixer = "gdp" if self.head_kv[il] == 0 else "dsa"
        ffn = "moe" if self.n_ff_exp[il] else ("dense" if self.n_ff[il] else "none")
        return f"{mixer}+{ffn}"


# --- plain ops -----------------------------------------------------------------------------------------------------------

def rms_norm(x, w=None, eps=RMS_EPS):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y * w if w is not None else y


def layer_norm(x, w, b, eps=LN_EPS):
    mu = x.mean(-1, keepdim=True)
    var = (x - mu).pow(2).mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(var + eps) * w + b


def l2_norm(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


def relu_clamp_sq(x):
    return torch.relu(RELU_CLAMP * torch.tanh(x / RELU_CLAMP)).pow(2)


def ffn_relu2(x, up, down):
    return relu_clamp_sq(x @ up.T) @ down.T


def hc_read(streams, r, norm):
    """streams [3, T, D], r [3] -> RMSNorm(sum_s r[s] x_s) * norm."""
    return rms_norm(torch.einsum("s,std->td", r, streams), norm)


def hc_write(streams, mix, w, update):
    return torch.einsum("ik,ktd->itd", mix, streams) + w[:, None, None] * update[None]


# --- mixers --------------------------------------------------------------------------------------------------------------

def gdp(W: Weights, il: int, x: torch.Tensor) -> torch.Tensor:
    """Gated DeltaProduct linear attention over one prompt x [T, D] from a zero state."""
    p = f"blk.{il}."
    T = x.shape[0]
    qkv = torch.cat([x @ W.get(p + "attn_q.weight").T, x @ W.get(p + "attn_k.weight").T,
                     x @ W.get(p + "attn_v.weight").T], dim=1)                       # [T, 16896]
    cw = W.get(p + "ssm_conv1d.weight")                                               # [16896, 4]
    pad = torch.cat([qkv.new_zeros(GCONV - 1, qkv.shape[1]), qkv], dim=0)
    conv = sum(pad[j:j + T] * cw[:, j] for j in range(GCONV))
    mixed = torch.nn.functional.silu(conv)
    q = l2_norm(mixed[:, :GH * GDK].reshape(T, GH, GDK))
    k = l2_norm(mixed[:, GH * GDK:GH * GDK * (1 + GR)].reshape(T, GR, GH, GDK))
    v = mixed[:, GH * GDK * (1 + GR):].reshape(T, GR, GH, GDV)
    beta = torch.sigmoid(x @ W.get(p + "ssm_beta.weight").T).reshape(T, GR, GH)
    g = torch.nn.functional.softplus(x @ W.get(p + "ssm_alpha.weight").T + W.get(p + "ssm_dt.bias")) \
        * W.get(p + "ssm_a.weight")                                                           # [T, 24], <= 0
    S = x.new_zeros(GH, GDV, GDK)
    scale = 1.0 / math.sqrt(GDK)
    out = x.new_empty(T, GH, GDV)
    for t in range(T):
        S = S * torch.exp(g[t])[:, None, None]
        for r in range(GR):
            kr = k[t, r]                                                               # [24, 128]
            pred = torch.einsum("hvk,hk->hv", S, kr)
            S = S + torch.einsum("hv,hk->hvk", beta[t, r][:, None] * (v[t, r] - pred), kr)
        out[t] = scale * torch.einsum("hvk,hk->hv", S, q[t])
    gate = torch.nn.functional.silu(x @ W.get(p + "attn_gate.weight").T).reshape(T, GH, GDV)
    y = rms_norm(out * gate).reshape(T, GH * GDV) * W.get(p + "ssm_norm.weight")
    return y @ W.get(p + "attn_output.weight").T


def indexer_keep(W: Weights, il: int, x: torch.Tensor) -> torch.Tensor | None:
    """Boolean [T, T] keep-mask from the lightning indexer (None when every query sees <= TOPK keys)."""
    T = x.shape[0]
    if T <= TOPK:
        return None
    p = f"blk.{il}.indexer."
    k = layer_norm(x @ W.get(p + "attn_k.weight").T, W.get(p + "k_norm.weight"), W.get(p + "k_norm.bias"))
    q = (layer_norm(x, W.get(p + "q_norm.weight"), W.get(p + "q_norm.bias")) @ W.get(p + "attn_q_b.weight").T)
    q = q.reshape(T, IH, ID)
    w = (x @ W.get(p + "proj.weight").T) / math.sqrt(IH * ID)                         # [T, 4]
    score = torch.einsum("th,tsh->ts", w, torch.relu(torch.einsum("thd,sd->tsh", q, k)))
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    score = score.masked_fill(~causal, float("-inf"))
    idx = score.topk(TOPK, dim=1).indices
    keep = torch.zeros(T, T, dtype=torch.bool)
    keep.scatter_(1, idx, True)
    return keep & causal


def dsa(W: Weights, il: int, x: torch.Tensor) -> torch.Tensor:
    p = f"blk.{il}."
    T = x.shape[0]
    q = (x @ W.get(p + "attn_q.weight").T).reshape(T, AH, AD)
    k = x @ W.get(p + "attn_k.weight").T                                               # [T, 256]
    v = x @ W.get(p + "attn_v.weight").T
    keep = indexer_keep(W, il, x)
    if keep is None:
        keep = torch.ones(T, T, dtype=torch.bool).tril()
    s = torch.einsum("thd,sd->hts", q, k) / math.sqrt(AD)
    s = s.masked_fill(~keep[None], float("-inf"))
    o = torch.einsum("hts,sd->thd", torch.softmax(s, dim=-1), v).reshape(T, AH * AD)
    return o @ W.get(p + "attn_output.weight").T


# --- MoE -----------------------------------------------------------------------------------------------------------------

def route(W: Weights, il: int, sc: torch.Tensor):
    """sc [T, D] -> (ids [T, 10], weights [T, 10], gap [T]); selection on sigmoid + bias, weights from the plain
    sigmoid; gap = 10th - 11th selection score (a near-tie: another engine's rounding may pick the other expert)."""
    p = f"blk.{il}."
    probs = torch.sigmoid(sc @ W.get(p + "ffn_gate_inp.weight").T)                    # [T, 512]
    sel = probs + W.get(p + "exp_probs_b.bias")
    top = sel.topk(N_USED + 1, dim=1)
    ids = top.indices[:, :N_USED]
    w = probs.gather(1, ids)
    return ids, w / w.sum(1, keepdim=True) * EXP_SCALE, top.values[:, N_USED - 1] - top.values[:, N_USED]


def routed_moe_all(W: Weights, il: int, scs: list, routes: list) -> list:
    """The latent routed MoE for every prompt, one expert resident at a time (each expert's tokens as one GEMM)."""
    p = f"blk.{il}."
    down_w, up_w = W.get(p + "ffn_latent_down.weight"), W.get(p + "ffn_latent_up.weight")
    zs = [sc @ down_w.T for sc in scs]                                                  # [T, 768] each
    accs = [z.new_zeros(z.shape) for z in zs]
    need = sorted({int(e) for ids, _, _ in routes for e in ids.flatten()})
    for e in need:
        up, down = W.expert(p + "ffn_up_exps.weight", e), W.expert(p + "ffn_down_exps.weight", e)
        for z, acc, (ids, wts, _) in zip(zs, accs, routes):
            t, j = (ids == e).nonzero(as_tuple=True)
            if len(t):
                acc.index_add_(0, t, wts[t, j][:, None] * ffn_relu2(z[t], up, down))
    norm = W.get(p + "ffn_routed_norm.weight")
    return [rms_norm(acc, norm) @ up_w.T for acc in accs]


# --- the piece-by-piece driver ---------------------------------------------------------------------------------------------

def embed(W: Weights, tokens: np.ndarray) -> torch.Tensor:
    return torch.stack([W.rows("token_embd.weight", int(t), int(t) + 1)[0] for t in tokens])


def run(prompts: list[np.ndarray], W: Weights | None = None, n_layer: int | None = None, logits_last: int = 1,
        keep_blocks: tuple = (), log=print):
    """Run every prompt through blocks [0, n_layer) one block at a time.

    Returns per prompt: dict(logits=[logits_last, vocab] for the last positions, routes={il: ids [T, 10]},
    route_gaps={il: [T]} (10th - 11th selection score),
    blocks={il: streams [3, T, D]} for il in keep_blocks, final=normed hidden [T, D]).
    """
    W = W or Weights()
    n_layer = n_layer if n_layer is not None else W.n_layer
    streams = [embed(W, p)[None].repeat(N_STREAM, 1, 1) for p in prompts]
    out = [dict(routes={}, route_gaps={}, blocks={}) for _ in prompts]
    for il in range(n_layer):
        p = f"blk.{il}."
        kind = W.kind(il)
        attn_r, attn_n = W.get(p + "hc_attn_read.weight"), W.get(p + "attn_norm.weight")
        attn_mix, attn_w = W.get(p + "hc_attn_mix.weight"), W.get(p + "hc_attn_write.weight")
        is_moe = kind.endswith("moe")
        sc = []
        for i, S in enumerate(streams):
            a = hc_read(S, attn_r, attn_n)
            if is_moe:
                sc.append(hc_read(S, W.get(p + "hc_moe_read.weight"), W.get(p + "ffn_pre_exp_norm.weight")))
            upd = gdp(W, il, a) if kind.startswith("gdp") else dsa(W, il, a)
            streams[i] = hc_write(S, attn_mix, attn_w, upd)
        if not kind.endswith("none"):
            ffn_r, ffn_n = W.get(p + "hc_ffn_read.weight"), W.get(p + "ffn_norm.weight")
            ffn_mix, ffn_w = W.get(p + "hc_ffn_mix.weight"), W.get(p + "hc_ffn_write.weight")
            if is_moe:
                routes = [route(W, il, x) for x in sc]
                routed = routed_moe_all(W, il, sc, routes)
                sh_up, sh_down = W.get(p + "ffn_up_shexp.weight"), W.get(p + "ffn_down_shexp.weight")
            else:
                up, down = W.get(p + "ffn_up.weight"), W.get(p + "ffn_down.weight")
            for i, S in enumerate(streams):
                f = hc_read(S, ffn_r, ffn_n)
                if is_moe:
                    upd = ffn_relu2(f, sh_up, sh_down) + routed[i]
                    out[i]["routes"][il] = routes[i][0].numpy()
                    out[i]["route_gaps"][il] = routes[i][2].numpy()
                else:
                    upd = ffn_relu2(f, up, down)
                streams[i] = hc_write(S, ffn_mix, ffn_w, upd)
        for i in range(len(prompts)):
            if il in keep_blocks:
                out[i]["blocks"][il] = streams[i].clone()
        if log:
            log(f"block {il:2d} {kind:10s} done")
    if n_layer == W.n_layer:
        head_r, head_n = W.get("hc_head_read.weight"), W.get("output_norm.weight")
        for i, S in enumerate(streams):
            h = hc_read(S, head_r, head_n)
            out[i]["final"] = h
            if logits_last:
                out[i]["logits"] = lm_head(W, h[-logits_last:])
    else:
        for i, S in enumerate(streams):
            out[i]["streams"] = S
    return out


def lm_head(W: Weights, h: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
    vocab = W.g.tensors["output.weight"].shape[-2]
    parts = [h @ W.rows("output.weight", lo, min(lo + chunk, vocab)).T for lo in range(0, vocab, chunk)]
    return torch.cat(parts, dim=1)
