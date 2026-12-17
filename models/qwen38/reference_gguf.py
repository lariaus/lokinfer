"""Qwen3.8 27B from unsloth's GGUF (Qwen3.8-27B-UD-Q5_K_M.gguf: a per-matrix mix of Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_XS
/ IQ4_NL, norms and GDN scalars F32): the file's arithmetic in plain torch, any dtype (float64 = the golden truth,
float32, float16 on MPS = the "torch f16" reference), for golden data and as the torch reference
(docs/impl-notes/qwen38-27b-port-plan.md "Exact math").

    from models.qwen38 import reference_gguf as R
    m = R.load_model(torch.float64)             # CPU; float16: device="mps"
    st = R.State(m)
    h = R.forward(m, ids, st)                   # final normed rows [T, D]; st now holds the caches after ids
    z = R.logits(m, h[-1:])
    toks = R.greedy(m, ids, max_new=32)

Why not transformers' Qwen3_5 modules: they hardcode float32 inside the Gated DeltaNet (no float64 truth) and use HF's
grouped value-head order, while the file stores the converter's tiled order (value head j reads key head j % 16) and
`ssm_a` = -exp(A_log). This module follows the file and llama.cpp's graph (src/models/qwen35.cpp); its layers are
checked against transformers' modules (HF order, weights converted back) by tests/models/test_qwen38_reference.py.

Forward is layer-major over the given tokens (each matrix dequantized once per call, on the fly: the mmapped file is the
only copy of the weights). The Gated DeltaNet runs its exact recurrence token by token (the chunked form is an
algebraic rewrite of it). Does not import lokinfer.
"""
from __future__ import annotations

import math
import os
import warnings

import numpy as np
import torch

from models.llama3 import gguf

os.environ.setdefault("HF_HUB_OFFLINE", "1")

REPO, FILE = "unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-Q5_K_M.gguf"
REVISION = "4af51b3542f775b0a8e4b310bfb3f17e01c306c9"
CONFIG_REPO, CONFIG_REVISION = "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"  # config + tokenizer
LOCAL_DIR = os.path.expanduser(os.environ.get("LOKINFER_QWEN38_DIR", "~/i/lokinfer-baselines/models/qwen38"))
EOS = (248046, 248044)  # <|im_end|>, <|endoftext|>

D, LAYERS, FF, VOCAB, EPS = 5120, 64, 17408, 248320, 1e-6
HQ, HKV, HD, ROT, THETA = 24, 4, 256, 64, 1e7          # full attention
HK, HV, DK, DV, CONV = 16, 48, 128, 128, 4              # Gated DeltaNet
KEY_DIM, VAL_DIM = HK * DK, HV * DV                     # 2048, 6144
CONV_DIM = 2 * KEY_DIM + VAL_DIM                        # 10240


def is_attention(i: int) -> bool:
    return (i + 1) % 4 == 0


def path() -> str:
    p = os.path.join(LOCAL_DIR, FILE)
    if os.path.exists(p):
        return p
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, FILE, revision=REVISION, local_dir=LOCAL_DIR)


def snapshot() -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(CONFIG_REPO, revision=CONFIG_REVISION,
                             allow_patterns=["config.json", "tokenizer*", "chat_template.jinja", "generation_config.json",
                                             "merges.txt", "vocab.json"])


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(snapshot())


def prompt_ids(user: str, thinking: bool = False) -> np.ndarray:
    """The chat template's ids for one user turn + the assistant header (generation prompt)."""
    tok = tokenizer()
    ids = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, tokenize=True,
                                  enable_thinking=thinking)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    return np.asarray(ids, np.int64)


# --- dequantization in torch (the same arithmetic as models/llama3/gguf.py's numpy decoders, which are bit-equal to
# gguf-py; checked against them by the reference test) --------------------------------------------------------------

_KV = torch.tensor(gguf.KVALUES_IQ4NL.astype(np.int64))


def _f16(b: torch.Tensor) -> torch.Tensor:
    """Two bytes per row of b [..., 2] -> f16 [...]."""
    return b.contiguous().view(torch.float16).squeeze(-1)


def _scale_min_k4(s: torch.Tensor):
    """Q4_K / Q5_K packed 6-bit scales / mins s [R, nb, 12] -> (sc, m) [R, nb, 8] (get_scale_min_k4)."""
    sc = torch.cat([s[..., 0:4] & 63, (s[..., 8:12] & 15) | ((s[..., 0:4] >> 6) << 4)], -1)
    m = torch.cat([s[..., 4:8] & 63, (s[..., 8:12] >> 4) | ((s[..., 4:8] >> 6) << 4)], -1)
    return sc, m


def dequant(t: str, raw: torch.Tensor, ct: torch.dtype) -> torch.Tensor:
    """uint8 rows [R, row_bytes] of type t -> [R, K] in ct (float64: exact; float32: d * scale products rounded)."""
    r = raw.shape[0]
    if t == "Q8_0":
        b = raw.reshape(r, -1, 34)
        return (b[..., 2:].contiguous().view(torch.int8).to(ct) * _f16(b[..., :2]).to(ct)[..., None]).reshape(r, -1)
    if t in ("Q4_0", "IQ4_NL"):
        b = raw.reshape(r, -1, 18)
        q = torch.cat([b[..., 2:] & 15, b[..., 2:] >> 4], -1).long()
        v = (q - 8).to(ct) if t == "Q4_0" else _KV.to(raw.device)[q].to(ct)
        return (v * _f16(b[..., :2]).to(ct)[..., None]).reshape(r, -1)
    if t in ("Q4_K", "Q5_K"):
        bs = 144 if t == "Q4_K" else 176
        b = raw.reshape(r, -1, bs)
        nb = b.shape[1]
        d, dmin = _f16(b[..., 0:2]).to(ct), _f16(b[..., 2:4]).to(ct)
        sc, m = _scale_min_k4(b[..., 4:16])
        qs = b[..., bs - 128:].reshape(r, nb, 4, 1, 32)
        q = torch.cat([qs & 15, qs >> 4], 3).reshape(r, nb, 8, 32).to(torch.int32)    # sub-block 2c | 2c + 1
        if t == "Q5_K":
            qh = b[..., 16:48].to(torch.int32)                                          # [R, nb, 32]
            q = q + (torch.stack([(qh >> s) & 1 for s in range(8)], 2) << 4)
        s = (d[..., None] * sc.to(ct))[..., None]
        o = (dmin[..., None] * m.to(ct))[..., None]
        return (q.to(ct) * s - o).reshape(r, -1)
    if t == "Q6_K":
        b = raw.reshape(r, -1, 210)
        nb = b.shape[1]
        ql = b[..., 0:128].reshape(r, nb, 2, 64).to(torch.int32)
        qh = b[..., 128:192].reshape(r, nb, 2, 32).to(torch.int32)
        sc = b[..., 192:208].contiguous().view(torch.int8).to(ct)                       # [R, nb, 16]
        d = _f16(b[..., 208:210]).to(ct)
        lo0, lo1 = ql[..., :32], ql[..., 32:]
        q = torch.stack([(lo0 & 15) | ((qh & 3) << 4), (lo1 & 15) | (((qh >> 2) & 3) << 4),
                         (lo0 >> 4) | (((qh >> 4) & 3) << 4), (lo1 >> 4) | (((qh >> 6) & 3) << 4)], 3)
        s = (d[..., None] * sc).reshape(r, nb * 16, 1)
        return ((q.reshape(r, nb * 16, 16) - 32).to(ct) * s).reshape(r, -1)
    if t == "IQ4_XS":
        b = raw.reshape(r, -1, 136)
        nb = b.shape[1]
        d = _f16(b[..., 0:2]).to(ct)
        sh = b[..., 2:4].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF       # [R, nb, 1]
        sl = b[..., 4:8].to(torch.int32)
        ib = torch.arange(8, device=raw.device)
        ls = ((sl[..., ib // 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4)  # [R, nb, 8]
        qs = b[..., 8:].reshape(r, nb, 8, 16)
        q = torch.cat([qs & 15, qs >> 4], -1).long()                                    # [R, nb, 8, 32]
        s = (d[..., None] * (ls - 32).to(ct))[..., None]
        return (_KV.to(raw.device)[q].to(ct) * s).reshape(r, -1)
    if t == "F32":
        return raw.contiguous().view(torch.float32).reshape(r, -1).to(ct)
    raise ValueError(t)


class QMat:
    """One weight matrix kept as the file's bytes (mmapped; on MPS one device copy of the bytes, no float copy)."""

    def __init__(self, g, name: str, device: str):
        ti = g.tensors[name]
        self.name, self.type, self.shape = name, ti.type, ti.shape
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # torch.from_numpy on the read-only memmap (never written)
            self.raw = torch.from_numpy(g.raw(name)).to(device)

    def w(self, dtype, f16w: bool = False, rows=None) -> torch.Tensor:
        raw = self.raw if rows is None else self.raw[rows]
        ct = torch.float64 if dtype == torch.float64 else torch.float32
        w = dequant(self.type, raw, ct)
        if f16w:
            w = w.to(torch.float16)
        return w.to(dtype)


class Model:
    pass


def load_model(dtype=torch.float64, device: str = "cpu", weights: str = "true") -> Model:
    """dtype float64 / float32: CPU; float16: "mps" (the raw bytes move to the GPU, ~19.6 GB).
    weights="true": the exact dequantized weights; "f16w": rounded once to f16 (separates compute error from weight
    rounding)."""
    if weights not in ("true", "f16w"):
        raise ValueError("weights must be 'true' or 'f16w'")
    g = gguf.read(path())
    meta = g.meta
    assert meta["general.architecture"] == "qwen35" and meta["qwen35.block_count"] == LAYERS + 1
    assert meta["qwen35.embedding_length"] == D and meta["qwen35.ssm.group_count"] == HK
    assert meta["qwen35.ssm.time_step_rank"] == HV and meta["qwen35.rope.dimension_count"] == ROT
    m = Model()
    m.dtype, m.device, m.f16w, m.g = dtype, device, weights == "f16w", g
    nd = torch.float32 if dtype == torch.float16 else dtype  # norms / GDN / softmax dtype

    def vec(name):
        return torch.from_numpy(np.array(g.f32(name))).to(nd).to(device)

    m.layers = []
    for i in range(LAYERS):
        p = f"blk.{i}."
        L = {"attn_norm": vec(p + "attn_norm.weight"), "post_norm": vec(p + "post_attention_norm.weight"),
             "gate": QMat(g, p + "ffn_gate.weight", device), "up": QMat(g, p + "ffn_up.weight", device),
             "down": QMat(g, p + "ffn_down.weight", device)}
        if is_attention(i):
            for k in ("q", "k", "v", "output"):
                L[k] = QMat(g, p + f"attn_{k}.weight", device)
            L["q_norm"], L["k_norm"] = vec(p + "attn_q_norm.weight"), vec(p + "attn_k_norm.weight")
        else:
            for k, n in (("qkv", "attn_qkv"), ("z", "attn_gate"), ("beta", "ssm_beta"), ("alpha", "ssm_alpha"),
                         ("out", "ssm_out")):
                L[k] = QMat(g, p + n + ".weight", device)
            L["conv"] = vec(p + "ssm_conv1d.weight")      # [10240, 4]; tap 3 = the current token
            L["a"] = vec(p + "ssm_a")                     # -exp(A_log) [48]
            L["dt"] = vec(p + "ssm_dt.bias")              # [48]
            L["ssm_norm"] = vec(p + "ssm_norm.weight")    # [128], shared by the heads
        m.layers.append(L)
    m.out_norm = vec("output_norm.weight")
    m.embd = QMat(g, "token_embd.weight", device)
    m.head = QMat(g, "output.weight", device)
    inv = 1.0 / (THETA ** (np.arange(0, ROT, 2, dtype=np.float64) / ROT))  # [32]
    m.inv_freq = torch.from_numpy(inv)  # float64; angles in float64 then rounded (exact tables, docs: keep buffers exact)
    return m


class State:
    """Per-layer caches: attention K / V (after norm + RoPE) [HKV, C, HD]; GDN conv history [3, 10240] (pre-conv) and
    state S [HV, DK, DV] (float32 when the model runs in f16, like every engine)."""

    def __init__(self, m: Model):
        nd = torch.float32 if m.dtype == torch.float16 else m.dtype
        self.pos = 0
        self.k, self.v, self.conv, self.S = {}, {}, {}, {}
        for i in range(LAYERS):
            if is_attention(i):
                self.k[i] = torch.zeros(HKV, 0, HD, dtype=m.dtype, device=m.device)
                self.v[i] = torch.zeros(HKV, 0, HD, dtype=m.dtype, device=m.device)
            else:
                self.conv[i] = torch.zeros(CONV - 1, CONV_DIM, dtype=m.dtype, device=m.device)
                self.S[i] = torch.zeros(HV, DK, DV, dtype=nd, device=m.device)


def _mm(m: Model, x: torch.Tensor, w: QMat) -> torch.Tensor:
    return x @ w.w(m.dtype, m.f16w).t()


def _rms(x: torch.Tensor, w: torch.Tensor, out_dtype) -> torch.Tensor:
    xf = x.to(w.dtype)
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * w).to(out_dtype)


def _rope(x: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    """NeoX RoPE on dims 0..63 of x [H, T, 256]: pairs (d, d + 32); dims 64.. unrotated."""
    ang = pos.double()[:, None] * inv[None, :]                    # [T, 32] float64
    cd = x.dtype
    cos = torch.cos(ang).to(cd).to(x.device)
    sin = torch.sin(ang).to(cd).to(x.device)
    a, b, rest = x[..., :ROT // 2], x[..., ROT // 2:ROT], x[..., ROT:]
    return torch.cat([a * cos - b * sin, b * cos + a * sin, rest], -1)


def _attention(m: Model, L: dict, x: torch.Tensor, st: State, i: int) -> torch.Tensor:
    T = x.shape[0]
    cd = m.dtype
    nd = L["q_norm"].dtype
    qg = _mm(m, x, L["q"]).reshape(T, HQ, 2 * HD)
    q, gate = qg[..., :HD], qg[..., HD:]
    k = _mm(m, x, L["k"]).reshape(T, HKV, HD)
    v = _mm(m, x, L["v"]).reshape(T, HKV, HD)
    q = _rms(q, L["q_norm"], cd).transpose(0, 1)                  # [HQ, T, HD]
    k = _rms(k, L["k_norm"], cd).transpose(0, 1)
    pos = torch.arange(st.pos, st.pos + T)
    q, k = _rope(q, pos, m.inv_freq), _rope(k, pos, m.inv_freq)
    st.k[i] = torch.cat([st.k[i], k], 1)
    st.v[i] = torch.cat([st.v[i], v.transpose(0, 1)], 1)
    K, V = st.k[i], st.v[i]
    C = K.shape[1]
    out = torch.empty(HQ, T, HD, dtype=cd, device=x.device)
    qi = torch.arange(st.pos, st.pos + T, device=x.device)[:, None]
    kj = torch.arange(C, device=x.device)[None, :]
    mask = kj > qi                                                # causal
    for h in range(HQ):
        s = (q[h] @ K[h // (HQ // HKV)].t()).to(nd) * (1.0 / math.sqrt(HD))
        s = s.masked_fill(mask, float("-inf"))
        p = torch.softmax(s, -1).to(cd)
        out[h] = p @ V[h // (HQ // HKV)]
    o = out.transpose(0, 1) * torch.sigmoid(gate.to(nd)).to(cd)  # [T, HQ, HD]
    return _mm(m, o.reshape(T, HQ * HD), L["output"])


def _gdn(m: Model, L: dict, x: torch.Tensor, st: State, i: int) -> torch.Tensor:
    T = x.shape[0]
    cd = m.dtype
    nd = L["a"].dtype
    qkv = _mm(m, x, L["qkv"])                                     # [T, 10240]
    z = _mm(m, x, L["z"]).reshape(T, HV, DV)
    b = _mm(m, x, L["beta"]).to(nd)
    a = _mm(m, x, L["alpha"]).to(nd)
    hist = torch.cat([st.conv[i], qkv], 0)                        # [3 + T, 10240]
    st.conv[i] = hist[-(CONV - 1):].clone()
    w = L["conv"].to(cd)                                          # [10240, 4]
    y = sum(hist[k:k + T] * w[:, k] for k in range(CONV))         # tap 3 = token t
    y = torch.nn.functional.silu(y.to(nd))                        # f32 / f64
    q = y[:, :KEY_DIM].reshape(T, HK, DK)
    k = y[:, KEY_DIM:2 * KEY_DIM].reshape(T, HK, DK)
    v = y[:, 2 * KEY_DIM:].reshape(T, HV, DV)
    q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * (1.0 / math.sqrt(DK))
    k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
    q, k = q.repeat(1, HV // HK, 1), k.repeat(1, HV // HK, 1)    # tiled: value head j reads key head j % 16
    beta = torch.sigmoid(b)                                       # [T, 48]
    decay = torch.exp(torch.nn.functional.softplus(a + L["dt"]) * L["a"])
    S = st.S[i]
    o = torch.empty(T, HV, DV, dtype=nd, device=x.device)
    for t in range(T):
        S = S * decay[t][:, None, None]
        kv = torch.einsum("hkv,hk->hv", S, k[t])
        delta = (v[t] - kv) * beta[t][:, None]
        S = S + k[t][:, :, None] * delta[:, None, :]
        o[t] = torch.einsum("hkv,hk->hv", S, q[t])
    st.S[i] = S
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + EPS) * L["ssm_norm"]
    o = (o * torch.nn.functional.silu(z.to(nd))).to(cd)
    return _mm(m, o.reshape(T, VAL_DIM), L["out"])


def embed(m: Model, ids) -> torch.Tensor:
    ids = torch.as_tensor(np.asarray(ids, np.int64))
    return m.embd.w(m.dtype, m.f16w, rows=ids.to(m.embd.raw.device))


@torch.no_grad()
def forward(m: Model, ids, st: State | None = None, on_layer=None) -> torch.Tensor:
    """Run the tokens ids (positions st.pos ..) through the model, layer-major; returns the final normed rows
    [T, D] in the compute dtype and advances st (a fresh State when None: a prefill at position 0)."""
    st = st if st is not None else State(m)
    h = embed(m, ids)
    cd = m.dtype
    for i, L in enumerate(m.layers):
        x = _rms(h, L["attn_norm"], cd)
        h = h + (_attention(m, L, x, st, i) if is_attention(i) else _gdn(m, L, x, st, i))
        x = _rms(h, L["post_norm"], cd)
        gu = torch.nn.functional.silu(_mm(m, x, L["gate"]).to(L["post_norm"].dtype)).to(cd) * _mm(m, x, L["up"])
        h = h + _mm(m, gu, L["down"])
        if on_layer is not None:
            on_layer(i, h)
    st.pos += h.shape[0]
    return _rms(h, m.out_norm, cd)


@torch.no_grad()
def logits(m: Model, h: torch.Tensor, block: int = 16384) -> torch.Tensor:
    """Logits [R, VOCAB] of final normed rows h through the Q6_K head (dequantized in row slices); float64 for a
    float64 model, else float32."""
    out = [h @ m.head.w(h.dtype, m.f16w, rows=slice(s, s + block)).t() for s in range(0, VOCAB, block)]
    z = torch.cat(out, -1)
    return z if z.dtype == torch.float64 else z.float()


@torch.no_grad()
def greedy(m: Model, ids, max_new: int, chunk: int = 512) -> list[int]:
    st = State(m)
    ids = np.asarray(ids, np.int64)
    for s in range(0, len(ids), chunk):
        h = forward(m, ids[s:s + chunk], st)
    toks = []
    while True:
        tok = int(logits(m, h[-1:]).argmax(-1))
        toks.append(tok)
        if tok in EOS or len(toks) >= max_new:
            return toks
        h = forward(m, [tok], st)
