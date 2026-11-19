"""Llama 3.x on lokinfer, f16 (docs/impl-notes/llama3-f16-port-plan.md; method: docs/how-to-port-model.txt).

    from models.llama3 import model as M
    sd = M.load_weights("8b")                          # folded f16 arrays, memory-mapped
    gen = M.build_generate(sd, "8b", "gpu")            # ids i64[T], pos i64[1], kv (mutable) -> logits f32[1, V]
    toks = M.greedy(gen, ids, max_new=64, kv=M.kv_cache("8b", len(ids) + 64, "gpu"))

Sizes: "8b" (Llama-3.1-8B-Instruct, the Mac target), "1b" (Llama-3.2-1B-Instruct, the iPhone target); the 8-bit port
(docs/impl-notes/llama3-q8-port-plan.md): "8b-q8" (mlx-community/Meta-Llama-3.1-8B-Instruct-8bit, Mac) and "3b-q8"
(mlx-community/Llama-3.2-3B-Instruct-8bit, iPhone): sd = load_weights_q8(size), the same build_generate.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    layers: int
    d: int
    q_heads: int
    kv_heads: int
    head_dim: int
    ffn: int
    tied: bool
    vocab: int = 128256
    eps: float = 1e-5


CONFIGS = {"8b": Config(32, 4096, 32, 8, 128, 14336, tied=False),
           "1b": Config(16, 2048, 32, 8, 64, 8192, tied=True)}
Q8 = {"8b-q8": "8b", "3b-q8": "3b",  # quantized (MLX affine) sizes -> models.llama3.reference_q8 sizes
      "8b-q4": "8b-q4", "3b-q4": "3b-q4"}  # the 4-bit port (docs/impl-notes/llama3-q4-port-plan.md)
BITS = {"8b-q4": 4, "3b-q4": 4}  # quantized sizes not listed: 8 bits
CONFIGS["8b-q8"] = CONFIGS["8b-q4"] = CONFIGS["8b"]
CONFIGS["3b-q8"] = CONFIGS["3b-q4"] = Config(28, 3072, 24, 8, 128, 8192, tied=True)
EOS = (128001, 128008, 128009)
PREFILL_CHUNK = 2048
VARIANTS = ("basic", "opt")
LAYOUTS = {"8b": ("nk",), "1b": ("kn", "nk")}  # the 8B: optimized ([N, K]) weights only (16 GB per layout)
WEIGHTS_DIR = os.path.expanduser("~/.cache/lokinfer/llama3/weights_{size}_f16")


# --- weights -------------------------------------------------------------------------------------------------------

def _snapshot(size: str) -> str:
    from huggingface_hub import snapshot_download
    from models.llama3 import reference as R
    hf_id, rev = R.MODELS[size]
    return snapshot_download(hf_id, revision=rev, allow_patterns=["*.json", "*.safetensors"])


def rope_inv_freq(size: str) -> np.ndarray:
    """The reference's exact RoPE table: transformers' llama3 rope init on the model's config (f32 [head_dim / 2])."""
    from transformers import AutoConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    if size in Q8:
        from models.llama3 import reference_q8
        cfg = AutoConfig.from_pretrained(reference_q8.snapshot(Q8[size]))
    else:
        cfg = AutoConfig.from_pretrained(_snapshot(size))
    inv, _ = ROPE_INIT_FUNCTIONS["llama3"](cfg, "cpu")
    return inv.numpy().astype(np.float32)


def fold_checkpoint(size: str) -> str:
    """bf16 safetensors -> f16 .npy in lokinfer layouts, one tensor at a time (RNE bf16 -> f16 via torch):
    embed [V, D]; head [V, D] (8B only, untied); norm.g [D]; rope.inv_freq f32 [hd / 2]; per layer i: ln1.g, ln2.g [D];
    layout "kn" (the basic GEMMs: Linear [out, in] -> [in, out]): q.w [D, Hq·hd], k.w / v.w [D, Hkv·hd], o.w
    [Hq·hd, D], gate.w / up.w [D, F], down.w [F, D]; layout "nk" (the optimized GPU ops, HF's own [out, in]):
    qkv.wt [(Hq + 2 Hkv)·hd, D] = [q ; k ; v], gateup.wt [2F, D] = [gate ; up], o.wt, down.wt."""
    import glob

    import torch
    from safetensors import safe_open
    out = WEIGHTS_DIR.format(size=size)
    if os.path.exists(os.path.join(out, "DONE")):
        return out
    os.makedirs(out, exist_ok=True)
    c = CONFIGS[size]

    def save(name, t):
        a = t.to(torch.float16).numpy() if isinstance(t, torch.Tensor) else t
        tmp = os.path.join(out, name + ".tmp.npy")
        np.save(tmp, np.ascontiguousarray(a))
        os.replace(tmp, os.path.join(out, name + ".npy"))

    names = {"model.embed_tokens.weight": "embed", "model.norm.weight": "norm.g", "lm_head.weight": "head"}
    lin = {"self_attn.q_proj": "q.w", "self_attn.k_proj": "k.w", "self_attn.v_proj": "v.w", "self_attn.o_proj": "o.w",
           "mlp.gate_proj": "gate.w", "mlp.up_proj": "up.w", "mlp.down_proj": "down.w"}
    layouts = LAYOUTS[size]
    pend: dict = {}  # per layer: the [N, K] parts until a fused weight is complete

    def nk(i, name, t):
        d = pend.setdefault(i, {})
        d[name] = t
        if all(k in d for k in ("q", "k", "v")):
            save(f"layer.{i}.qkv.wt", torch.cat([d.pop("q"), d.pop("k"), d.pop("v")], 0))
        if all(k in d for k in ("gate", "up")):
            save(f"layer.{i}.gateup.wt", torch.cat([d.pop("gate"), d.pop("up")], 0))

    for f in sorted(glob.glob(os.path.join(_snapshot(size), "*.safetensors"))):
        with safe_open(f, framework="pt") as st:
            for k in st.keys():
                t = st.get_tensor(k)
                if k in names:
                    save(names[k], t)
                    continue
                parts = k.split(".")  # model.layers.<i>.<mod>.<sub>.weight
                i, rest = int(parts[2]), ".".join(parts[3:-1])
                if rest == "input_layernorm":
                    save(f"layer.{i}.ln1.g", t)
                elif rest == "post_attention_layernorm":
                    save(f"layer.{i}.ln2.g", t)
                elif rest in lin:
                    if "kn" in layouts:
                        save(f"layer.{i}.{lin[rest]}", t.t().contiguous())
                    if "nk" in layouts:
                        short = lin[rest][:-2]
                        if short in ("o", "down"):
                            save(f"layer.{i}.{short}.wt", t)
                        else:
                            nk(i, short, t)
                else:
                    raise ValueError(f"unexpected tensor {k}")
    assert not any(pend.values()), "incomplete fused weights"
    # the certified LM head's 6-bit screening tables (Qwen3-ASR P11: the same token, ~0.39x the head bytes per step)
    from models.qwen3_asr.model import cert_tables
    head = np.load(os.path.join(out, ("embed" if c.tied else "head") + ".npy"), mmap_mode="r")
    for name, arr in zip(("codes", "scales", "norms"), cert_tables(head)):
        save(f"head.cert.{name}", arr)
    save("rope.inv_freq", rope_inv_freq(size))
    open(os.path.join(out, "DONE"), "w").close()
    return out


def _fold_cert(size: str, d: str) -> None:
    """Adds the certified head's screening tables to a fold made before they existed."""
    if os.path.exists(os.path.join(d, "head.cert.codes.npy")):
        return
    from models.qwen3_asr.model import cert_tables
    head = np.load(os.path.join(d, ("embed" if CONFIGS[size].tied else "head") + ".npy"), mmap_mode="r")
    for name, arr in zip(("codes", "scales", "norms"), cert_tables(head)):
        np.save(os.path.join(d, f"head.cert.{name}.tmp.npy"), arr)
        os.replace(os.path.join(d, f"head.cert.{name}.tmp.npy"), os.path.join(d, f"head.cert.{name}.npy"))


def load_weights(size: str) -> dict[str, np.ndarray]:
    d = fold_checkpoint(size)
    _fold_cert(size, d)
    return {f[:-4]: np.load(os.path.join(d, f), mmap_mode="r") for f in os.listdir(d)
            if f.endswith(".npy") and not f.endswith(".tmp.npy")}


def load_weights_q8(size: str) -> dict[str, np.ndarray]:
    """The MLX 8-bit (or 4-bit: sizes *-q4) checkpoint's tensors under lokinfer names, memory-mapped from the
    safetensors (no fold): per quantized matrix `<name>.q` u8 [N, K] (4-bit: packed u8 [N, K / 2], low nibble
    first), `<name>.s` / `<name>.b` f16 [N, K / 64] (scale / bias per group of 64);
    names embed, head (8B; the 3B's head is the embedding), layer.<i>.{q,k,v,o,gate,up,down}; norms norm.g,
    layer.<i>.ln1.g / ln2.g f16 [D]; rope.inv_freq f32."""
    from models.llama3 import reference_q8
    t = reference_q8.read_tensors(reference_q8.snapshot(Q8[size]))
    out = {"rope.inv_freq": rope_inv_freq(size), "norm.g": t["model.norm.weight"]}
    lin = {"self_attn.q_proj": "q", "self_attn.k_proj": "k", "self_attn.v_proj": "v", "self_attn.o_proj": "o",
           "mlp.gate_proj": "gate", "mlp.up_proj": "up", "mlp.down_proj": "down"}

    def quant(src, dst):
        out[dst + ".q"], out[dst + ".s"], out[dst + ".b"] = t[src + ".weight"], t[src + ".scales"], t[src + ".biases"]

    quant("model.embed_tokens", "embed")
    if "lm_head.weight" in t:
        quant("lm_head", "head")
    for i in range(CONFIGS[size].layers):
        p = f"model.layers.{i}."
        out[f"layer.{i}.ln1.g"] = t[p + "input_layernorm.weight"]
        out[f"layer.{i}.ln2.g"] = t[p + "post_attention_layernorm.weight"]
        for src, dst in lin.items():
            quant(p + src, f"layer.{i}.{dst}")
    return out


def fold_checkpoint_q8(size: str) -> str:
    """The 8-bit checkpoint in the opt graph's layout (once, ~ the checkpoint's size): per layer qkv.{q,s,b} = rows
    [q ; k ; v], gateup.{q,s,b} = [gate ; up], o.*, down.* (groups run along K, so stacking rows is exact), ln1.g /
    ln2.g; embed.*, head.* (8B), norm.g, rope.inv_freq. `.q` u8 [N, K], `.s` / `.b` f16 [N, K / 64]."""
    out = WEIGHTS_DIR.replace("_f16", "").format(size=size)  # ~/.cache/lokinfer/llama3/weights_<size>
    if os.path.exists(os.path.join(out, "DONE")):
        return out
    os.makedirs(out, exist_ok=True)
    src = load_weights_q8(size)

    def save(name, a):
        tmp = os.path.join(out, name + ".tmp.npy")
        np.save(tmp, np.ascontiguousarray(a))
        os.replace(tmp, os.path.join(out, name + ".npy"))

    for key in ("norm.g", "rope.inv_freq"):
        save(key, src[key])
    for name in ("embed", "head"):
        for part in ("q", "s", "b"):
            if f"{name}.{part}" in src:
                save(f"{name}.{part}", src[f"{name}.{part}"])
    for i in range(CONFIGS[size].layers):
        p = f"layer.{i}."
        save(p + "ln1.g", src[p + "ln1.g"])
        save(p + "ln2.g", src[p + "ln2.g"])
        for part in ("q", "s", "b"):
            save(f"{p}qkv.{part}", np.concatenate([src[f"{p}{n}.{part}"] for n in ("q", "k", "v")]))
            save(f"{p}gateup.{part}", np.concatenate([src[f"{p}{n}.{part}"] for n in ("gate", "up")]))
            save(f"{p}o.{part}", src[f"{p}o.{part}"])
            save(f"{p}down.{part}", src[f"{p}down.{part}"])
    open(os.path.join(out, "DONE"), "w").close()
    return out


def cert_tables_q8(q: np.ndarray, sc: np.ndarray, bi: np.ndarray, rows: int = 4096):
    """The certified LM head's screening tables for an 8-bit head (B12, lm_head_argmax_cert_q8_opt): the 6-bit codes /
    scales of models/qwen3_asr cert_tables, built from the EXACT dequantized weights w = s q + b (float64: w 2^24 is an
    integer, s and b being f16), and norms f32[V, 2] = (||A_row||, ||w_row - codes s'||) with A_k = |s q_k| + |b|: the
    screen's dense-rounding term 128 u ||x|| norms[0] then bounds the 8-bit kernel's rounding (s sum(x q) + b sum(x)
    cancel: their magnitudes, not w's, set the error), and ||A|| >= ||w|| keeps the screen's own term rigorous.
    Exact integer sums of squares (order-free), rounded up to f32. -> (codes i32[V, D*3/16], scales f16[V, D/64],
    norms f32[V, 2])."""
    from models.qwen3_asr.model import CERT_BITS, CERT_GROUP
    V, D = sc.shape[0], sc.shape[1] * 64  # q u8 [V, D], or a packed 4-bit head u8 [V, D / 2] (the 4-bit port)
    q4 = q.shape[1] * 2 == D
    G = D // CERT_GROUP
    qmax = 2 ** (CERT_BITS - 1) - 1
    codes = np.empty((V, G * 12), np.uint32)
    scales = np.empty((V, G), np.float16)
    norms = np.empty((V, 2), np.float32)
    shifts = np.arange(64, dtype=np.uint64) * 6

    def up32(ss):  # sqrt of an exact integer sum (units 2^-48) rounded up to f32
        n = np.sqrt(ss.astype(np.float64)) * 2.0 ** -24
        f = n.astype(np.float32)
        return np.where(f.astype(np.float64) < n, np.nextafter(f, np.float32(np.inf)), f)

    for a in range(0, V, rows):
        qa = np.asarray(q[a:a + rows])
        if q4:  # byte i = values 2i (low nibble), 2i + 1 (high)
            qa = np.stack((qa & 0x0F, qa >> 4), axis=-1).reshape(len(qa), D)
        qq = qa.astype(np.int64).reshape(-1, G, CERT_GROUP)
        si = np.rint(np.asarray(sc[a:a + rows]).astype(np.float64) * 2.0 ** 24).astype(np.int64)[:, :, None]
        bi_ = np.rint(np.asarray(bi[a:a + rows]).astype(np.float64) * 2.0 ** 24).astype(np.int64)[:, :, None]
        wi = si * qq + bi_                                                  # exact w 2^24
        wd = wi.astype(np.float64) * 2.0 ** -24
        s = (np.abs(wd).max(2) / qmax).astype(np.float16)
        s[s == 0] = 1.0
        sd = s.astype(np.float64)[:, :, None]
        c = np.clip(np.rint(wd / sd), -qmax, qmax)
        u = (c + 32).astype(np.uint64)
        low = (u << (shifts % 32)[None, None, :])
        word = (shifts // 32).astype(np.int64)
        out = np.zeros((u.shape[0], G, 12), np.uint64)
        for k in range(64):
            out[:, :, word[k]] |= low[:, :, k] & 0xFFFFFFFF
            if shifts[k] % 32 > 26:
                out[:, :, word[k] + 1] |= u[:, :, k] >> np.uint64(32 - shifts[k] % 32)
        codes[a:a + rows] = (out & 0xFFFFFFFF).astype(np.uint32).reshape(-1, G * 12)
        scales[a:a + rows] = s
        ei = wi - np.rint(c * sd * 2.0 ** 24).astype(np.int64)             # exact (c s' is a multiple of 2^-24)
        ai = np.abs(si * qq) + np.abs(bi_)                                  # exact
        norms[a:a + rows, 0] = up32((ai * ai).reshape(len(ai), -1).sum(1))
        norms[a:a + rows, 1] = up32((ei * ei).reshape(len(ei), -1).sum(1))
    return codes.view(np.int32), scales, norms


def _fold_cert_q8(size: str, d: str) -> None:
    """head.cert.* (cert_tables_q8 of the 8-bit LM head: the tied embedding on the 3B) next to the q8 fold, once."""
    if os.path.exists(os.path.join(d, "head.cert.codes.npy")):
        return
    t = "embed" if CONFIGS[size].tied else "head"
    src = {k: np.load(os.path.join(d, f"{t}.{k}.npy"), mmap_mode="r") for k in ("q", "s", "b")}
    for name, arr in zip(("codes", "scales", "norms"), cert_tables_q8(src["q"], src["s"], src["b"])):
        np.save(os.path.join(d, f"head.cert.{name}.tmp.npy"), arr)
        os.replace(os.path.join(d, f"head.cert.{name}.tmp.npy"), os.path.join(d, f"head.cert.{name}.npy"))


def load_weights_q8_opt(size: str) -> dict[str, np.ndarray]:
    d = fold_checkpoint_q8(size)
    _fold_cert_q8(size, d)
    return {f[:-4]: np.load(os.path.join(d, f), mmap_mode="r") for f in os.listdir(d)
            if f.endswith(".npy") and not f.endswith(".tmp.npy")}


# --- graphs ----------------------------------------------------------------------------------------------------------

class _GpuOps:
    def __getattr__(self, name):
        import lokinfer as lk
        return getattr(lk.ops.f16_gpu, f"{name}_f16_gpu")


def _ops(device):
    import lokinfer as lk
    return lk.ops.f16 if device == "cpu" else _GpuOps()


def _consts(sd: dict, device: str):
    """One device copy per weight array, shared by every graph built over the same arrays (cached on the array)."""
    import lokinfer as lk
    cache: dict = {}

    def c(key):
        if key not in cache:
            arr = sd[key]
            if device == "cpu":
                cache[key] = lk.from_numpy(arr)
            else:
                t = getattr(arr, "_lk_dev_tensor", None)
                if t is None:
                    t = lk.from_numpy(arr, device=device)
                    try:
                        arr._lk_dev_tensor = t
                    except AttributeError:
                        pass
                cache[key] = t
        return cache[key]
    return c


def build_generate(sd: dict, size: str, device: str = "gpu", variant: str = "basic", options: dict | None = None,
                   token_io: bool = False):
    """The caller contract's model call: ids i64[T] (T <= 2048 new tokens) at positions pos .. pos + T - 1, kv
    f16[layers, 2, P, Hkv·hd] (mutable: K / V rows written in place; P = the caller's capacity) -> f32[1, V] logits
    of the last row. Basic variant: one op per step of the reference (no fusion).
    token_io=True (GPU opt; the decode step): ids i64[1] read by the GPU only (the previous step's output), the head
    + argmax as the certified LM head (lm_head_argmax_cert_opt: a 6-bit screen, then the dense head's own arithmetic
    on the survivors; the same token) -> i64[1] on the GPU."""
    import lokinfer as lk
    from lokinfer.graph import current_graph
    from lokinfer.ops._def import _as_value

    assert variant in VARIANTS
    cfg = CONFIGS[size]
    q8 = size in Q8  # a quantized MLX checkpoint (8 or 4 bits)
    qb = f"q{BITS.get(size, 8)}"  # its op family: *_q8_opt / *_q4_opt, dequant_q8 / dequant_q4
    O, c = _ops(device), _consts(sd, device)

    def qop(name):  # e.g. qop("gemm_add") -> O.gemm_add_q4_opt for a 4-bit size
        return getattr(O, f"{name}_{qb}_opt")
    to_cpu = (lambda x: x) if device == "cpu" else lk.ops.to_cpu
    T, P = (1 if token_io else lk.Sym("T")), lk.Sym("P")
    W = cfg.kv_heads * cfg.head_dim
    table = "embed" if cfg.tied else "head"

    def cache_view(kv, layer, which):
        g = current_graph()
        return g.view(_as_value(g, kv), lk.MutableType(lk.f16, [P, W]), (2 * layer + which) * P * W)

    def tail_row(x):  # the last row of a [T, D] activation (a view): only it goes past the last layer's attention
        g = current_graph()
        return g.view(_as_value(g, x), lk.TensorType(lk.f16, [1, cfg.d]), (T - 1) * cfg.d)

    def qw(name):  # an 8-bit weight's three constants
        return c(name + ".q"), c(name + ".s"), c(name + ".b")

    def layer_q8(i, h, pos, kc, vc, inv, last):  # layer_opt with 8-bit weights (docs/impl-notes/llama3-q8-port-plan.md B9)
        p = f"layer.{i}."
        qkv = qop("rmsnorm_gemm")(h, c(p + "ln1.g"), *qw(p + "qkv"), cfg.eps)
        if qb == "q4":  # RoPE + the KV write in the decode attention's prologue (bit-identical; C12)
            att = O.attention_rope_kv_opt(qkv, inv, pos, kc, vc, q_heads=cfg.q_heads, kv_heads=cfg.kv_heads)
        else:
            q = O.rope_kv_opt(qkv, inv, pos, kc, vc)
            att = O.attention_gqa_opt(q, kc, vc, pos, q_heads=cfg.q_heads, kv_heads=cfg.kv_heads)
        if last:
            att, h = tail_row(att), tail_row(h)
        h = qop("gemm_add")(att, *qw(p + "o"), h)
        mlp = qop("rmsnorm_gemm_swiglu")(h, c(p + "ln2.g"), *qw(p + "gateup"), cfg.eps)
        return qop("gemm_add")(mlp, *qw(p + "down"), h)

    def layer_opt(i, h, pos, kc, vc, inv, last):
        p = f"layer.{i}."
        qkv = O.rmsnorm_gemm_nk_opt(h, c(p + "ln1.g"), c(p + "qkv.wt"), cfg.eps)
        q = O.rope_kv_opt(qkv, inv, pos, kc, vc)
        att = O.attention_gqa_opt(q, kc, vc, pos, q_heads=cfg.q_heads, kv_heads=cfg.kv_heads)
        if last:  # only the last row's logits are used (llama.cpp / MLX do the same)
            att, h = tail_row(att), tail_row(h)
        h = O.gemm_add_nk_opt(att, c(p + "o.wt"), h)
        mlp = O.rmsnorm_gemm_swiglu_nk_opt(h, c(p + "ln2.g"), c(p + "gateup.wt"), cfg.eps)
        return O.gemm_add_nk_opt(mlp, c(p + "down.wt"), h)

    def fn(ids, pos, kv):
        inv = c("rope.inv_freq")
        if variant == "opt" and q8:
            h = qop("embedding")(ids if token_io else lk.ops.to_gpu(ids), *qw("embed"))
            for i in range(cfg.layers):
                h = layer_q8(i, h, pos, cache_view(kv, i, 0), cache_view(kv, i, 1), inv, i == cfg.layers - 1)
            normed = O.rmsnorm(h, c("norm.g"), cfg.eps)
            # token_io: the certified head on the 8-bit table (B12: the dense q8 head's token, fewer bytes); at 4 bits
            # the 6-bit screen tables (0.30 GB on the 3B) outweigh the 4-bit head itself (0.22 GB): the dense head +
            # argmax (C12). LLAMA3_Q4_CERT_HEAD=1 / 0 overrides (A/B).
            cert = os.environ.get("LLAMA3_Q4_CERT_HEAD", "0") == "1" if qb == "q4" else True
            if token_io and cert:
                return getattr(lk.ops.f16_gpu, f"lm_head_argmax_cert_{qb}_opt_f16_gpu")(
                    normed, *qw(table), c("head.cert.codes"), c("head.cert.scales"), c("head.cert.norms"))
            if token_io:
                return lk.ops.f16_gpu.argmax_f32_gpu(qop("lm_head_last")(normed, *qw(table)))
            return to_cpu(qop("lm_head_last")(normed, *qw(table)))
        if variant == "opt":
            h = O.embedding_dev(ids, c("embed")) if token_io else O.embedding(ids, c("embed"))
            for i in range(cfg.layers):
                h = layer_opt(i, h, pos, cache_view(kv, i, 0), cache_view(kv, i, 1), inv, i == cfg.layers - 1)
            normed = O.rmsnorm(h, c("norm.g"), cfg.eps)
            if token_io:
                return lk.ops.f16_gpu.lm_head_argmax_cert_opt_f16_gpu(
                    normed, c(table), c("head.cert.codes"), c("head.cert.scales"), c("head.cert.norms"))
            return to_cpu(O.lm_head_last_opt(normed, c(table)))
        def w(name, kn=True):  # a weight: f16 as folded, or the 8-bit one dequantized ([K, N] for gemm, [V, D] tables)
            if not q8:
                return c(name + ".w") if kn else c(name)
            return getattr(O, f"dequant_{qb}")(c(name + ".q"), c(name + ".s"), c(name + ".b"), transpose=kn)

        h = O.embedding(ids, w("embed", kn=False))
        for i in range(cfg.layers):
            p = f"layer.{i}."
            kc, vc = cache_view(kv, i, 0), cache_view(kv, i, 1)
            a = O.rmsnorm(h, c(p + "ln1.g"), cfg.eps)
            q = O.rope_tab(O.gemm(a, w(p + "q")), pos, inv)
            k = O.rope_tab(O.gemm(a, w(p + "k")), pos, inv)
            O.kv_write(kc, vc, k, O.gemm(a, w(p + "v")), pos)
            att = O.attention_gqa(q, kc, vc, pos, q_heads=cfg.q_heads, kv_heads=cfg.kv_heads)
            h = O.add(h, O.gemm(att, w(p + "o")))
            a = O.rmsnorm(h, c(p + "ln2.g"), cfg.eps)
            h = O.add(h, O.gemm(O.silu_mul(O.gemm(a, w(p + "gate")), O.gemm(a, w(p + "up"))), w(p + "down")))
        normed = O.rmsnorm(h, c("norm.g"), cfg.eps)
        return to_cpu(O.lm_head_last(normed, w(table, kn=False)))

    assert not token_io or (variant == "opt" and device == "gpu"), "token_io: the GPU opt graph"
    return lk.compile(fn, input_types=[lk.TensorType(lk.i64, [T]), lk.TensorType(lk.i64, [1]),
                                       lk.MutableType(lk.f16, [cfg.layers, 2, P, W])], options=options)


LKM = os.path.expanduser("~/.cache/lokinfer/llama3/llama3-{size}-{variant}.lkm")


def load_model(size: str, variant: str = "opt", options: dict | None = None):
    """The GPU generate graph from its saved .lkm (written once from the folded weights): the weights are mmapped and
    handed to the GPU without a copy, so an 8B costs 16 GB once, shared by every graph loaded from the same file.
    Building from load_weights() instead copies the weights to GPU memory (another 16 GB: the 8B on a 32 GB Mac then
    swaps). options: runtime settings overriding the ones stored in the file (models/llama3/runtime_options.json)."""
    import lokinfer as lk
    path = LKM.format(size=size, variant=variant)
    if not os.path.exists(path):
        gen = build_generate(load_weights(size), size, "gpu", variant=variant)
        gen.save(path + ".tmp", runtime_options=os.path.join(os.path.dirname(__file__), "runtime_options.json"))
        del gen
        os.replace(path + ".tmp", path)
    return lk.load(path, options=options)


def runtime_options(target: str) -> dict:
    """Tuned runtime settings for a target ("mac-gpu", "iphone-gpu", ...): models/llama3/runtime_options.json."""
    import lokinfer as lk
    return lk.runtime_options("llama3", target)


def kv_cache(size: str, capacity: int, device: str = "gpu"):
    import lokinfer as lk
    cfg = CONFIGS[size]
    shape = (cfg.layers, 2, capacity, cfg.kv_heads * cfg.head_dim)
    return np.zeros(shape, np.float16) if device == "cpu" else lk.zeros(*shape, dtype=lk.f16, device="gpu")


def greedy(gen, ids: np.ndarray, max_new: int, kv, chunk: int = PREFILL_CHUNK) -> list[int]:
    """The caller contract: prefill in chunks of <= 2048, then one token per call until an EOS or max_new tokens."""
    T = len(ids)
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        logits = gen(np.ascontiguousarray(ids[s:e], np.int64), np.array([s], np.int64), kv).numpy()
    toks, pos = [], T
    while True:
        tok = int(logits.argmax())
        toks.append(tok)
        if tok in EOS or len(toks) >= max_new:
            return toks
        logits = gen(np.array([tok], np.int64), np.array([pos], np.int64), kv).numpy()
        pos += 1


def greedy_dec(gen, dec, ids: np.ndarray, max_new: int, kv, chunk: int = PREFILL_CHUNK) -> list[int]:
    """greedy() with every decode step on the token-in / token-out graph (build_generate(token_io=True): the
    certified LM head): the prefill's last logits pick token 0, then dec(token, pos, kv) -> the next token."""
    T = len(ids)
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        logits = gen(np.ascontiguousarray(ids[s:e], np.int64), np.array([s], np.int64), kv).numpy()
    tok, toks, pos = int(logits.argmax()), [], T
    while True:
        toks.append(tok)
        if tok in EOS or len(toks) >= max_new:
            return toks
        tok = int(np.asarray(dec(np.array([tok], np.int64), np.array([pos], np.int64), kv).numpy()).reshape(-1)[0])
        pos += 1
