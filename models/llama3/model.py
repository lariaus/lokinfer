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
# The GGUF ports (docs/impl-notes/llama3-gguf-port-plan.md): llama.cpp files, size -> the MLX config size (same model)
GGUF = {"8b-q8_0": "8b", "3b-q8_0": "3b", "8b-q4_k_m": "8b", "3b-q4_k_m": "3b"}
KQUANT = ("8b-q4_k_m", "3b-q4_k_m")  # per-matrix Q4_K / Q6_K (formats.json in the fold)
# The Q6_K LM head in the q6h layout (5-bit + 1-bit planes, certified decode head) only where that head is used: the
# iPhone 3B (decode -0.5 ms). On the Mac the q6h dense head is slower than q6k (2026-11-28: 1.73-1.98 vs 1.33 ms), so
# the 8B keeps q6k (fold version 4 = that refold).
CERT_HEAD_SIZES = ("3b-q4_k_m",)
# The MX ports (G / H, docs/impl-notes/llama3-mx-port-plan.md): mlx_lm.convert -q --q-mode mxfp8 / mxfp4 checkpoints of
# the 3B (iPhone only); size -> the MLX config size, and the op family suffix (*_mx8_opt / *_mx4_opt, dequant_mx8 / mx4)
MX = {"3b-mxfp8": "3b", "3b-mxfp4": "3b"}
MX_QB = {"3b-mxfp8": "mx8", "3b-mxfp4": "mx4"}
FOLD_VERSION = {"8b-q4_k_m": "4", "3b-q4_k_m": "3"}
CONFIGS["8b-q8"] = CONFIGS["8b-q4"] = CONFIGS["8b-q8_0"] = CONFIGS["8b-q4_k_m"] = CONFIGS["8b"]
CONFIGS["3b-q8"] = CONFIGS["3b-q4"] = CONFIGS["3b-q8_0"] = CONFIGS["3b-q4_k_m"] = Config(28, 3072, 24, 8, 128, 8192, tied=True)
CONFIGS["3b-mxfp8"] = CONFIGS["3b-mxfp4"] = CONFIGS["3b-q8"]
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
    if size in Q8 or size in GGUF or size in MX:
        from models.llama3 import reference_q8
        cfg = AutoConfig.from_pretrained(reference_q8.snapshot(Q8.get(size) or GGUF.get(size) or MX[size]))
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


def fold_checkpoint_gguf(size: str) -> str:
    """A GGUF Q8_0 file in the opt graph's layout (once, ~ the file's size; docs/impl-notes/llama3-gguf-port-plan.md):
    each matrix repacked planar (lossless): `.q` i8 [N, K] + `.s` f16 [N, K / 32] (d); the Q / K rows un-permuted
    (convert_hf_to_gguf's RoPE permutation: rows only, exact), per layer qkv.{q,s} = rows [q ; k ; v], gateup.{q,s} =
    [gate ; up], o.*, down.*; ln1.g / ln2.g / norm.g F32 -> f16 (9 of the 3B's gains are below f16's normal range and
    round: documented in the plan); embed.*, head.* (8B; the 3B's head is the embedding); rope.inv_freq."""
    from models.llama3 import gguf, reference_gguf
    out = WEIGHTS_DIR.replace("_f16", "").format(size=size)  # ~/.cache/lokinfer/llama3/weights_<size>
    # DONE holds the fold version: 2 = Q4_K meta with unpacked scales / mins (2026-11-28); 3 = the Q6_K LM head (and
    # the 3B's tied embedding) in the q6h layout + its certified-head norms (F11 2026-11-28); older folds are redone
    done = os.path.join(out, "DONE")
    if os.path.exists(done) and (size not in KQUANT or open(done).read().strip() == FOLD_VERSION.get(size, "3")):
        return out
    os.makedirs(out, exist_ok=True)
    import fcntl  # one fold at a time across processes (a parallel bench would otherwise refold the same files)
    lock = open(out + ".fold.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    if os.path.exists(done) and (size not in KQUANT or open(done).read().strip() == FOLD_VERSION.get(size, "3")):
        lock.close()
        return out
    c = CONFIGS[size]
    g = gguf.read(reference_gguf.path(size))

    def save(name, a):
        tmp = os.path.join(out, name + ".tmp.npy")
        np.save(tmp, np.ascontiguousarray(a))
        os.replace(tmp, os.path.join(out, name + ".npy"))

    fmts: dict = {}  # K-quant sizes: matrix -> "q4k" / "q6k" (formats.json)

    head_name = "token_embd.weight" if c.tied else "output.weight"

    def mat(name, heads=0):
        ti = g.tensors[name]
        raw = np.asarray(g.raw(name))
        if heads:
            raw = gguf.unpermute_qk(raw, heads)
        if ti.type == "Q8_0":
            return "q80", gguf.split_q8_0(raw)
        if ti.type == "Q4_K":
            return "q4k", gguf.planar_q4_k(raw)
        if ti.type == "Q6_K" and name == head_name and size in CERT_HEAD_SIZES:  # the certified decode head: q6h
            return "q6h", gguf.planar_q6h(raw)
        if ti.type == "Q6_K":
            return "q6k", gguf.planar_q6_k(raw)
        raise ValueError(f"{name}: unsupported type {ti.type}")

    def save_mat(dst, parts):
        f = parts[0][0]
        assert all(p[0] == f for p in parts), (dst, [p[0] for p in parts])
        names = (".q", ".s") if f == "q80" else (".q", ".a", ".b")
        for j in range(len(parts[0][1])):
            save(dst + names[j], np.concatenate([p[1][j] for p in parts]) if len(parts) > 1 else parts[0][1][j])
        if f != "q80":
            fmts[dst] = f

    save("norm.g", g.f32("output_norm.weight").astype(np.float16))
    save("rope.inv_freq", rope_inv_freq(size))
    save_mat("embed", [mat("token_embd.weight")])
    if "output.weight" in g.tensors:
        save_mat("head", [mat("output.weight")])
    for i in range(c.layers):
        b, p = f"blk.{i}.", f"layer.{i}."
        save(p + "ln1.g", g.f32(b + "attn_norm.weight").astype(np.float16))
        save(p + "ln2.g", g.f32(b + "ffn_norm.weight").astype(np.float16))
        qkv = [mat(b + "attn_q.weight", c.q_heads), mat(b + "attn_k.weight", c.kv_heads), mat(b + "attn_v.weight")]
        if len({m[0] for m in qkv}) == 1:
            save_mat(p + "qkv", qkv)
        else:  # Q4_K_M: v in Q6_K where q / k are Q4_K -> q|k fused, v alone
            save_mat(p + "qk", qkv[:2])
            save_mat(p + "v", qkv[2:])
        save_mat(p + "gateup", [mat(b + "ffn_gate.weight"), mat(b + "ffn_up.weight")])
        save_mat(p + "o", [mat(b + "attn_output.weight")])
        save_mat(p + "down", [mat(b + "ffn_down.weight")])
    t = "embed" if c.tied else "head"
    if fmts:  # K-quants: formats.json; a q6h head gets its certified-head norms
        import json
        with open(os.path.join(out, "formats.json"), "w") as fh:
            json.dump(fmts, fh, indent=1)
        if fmts.get(t) == "q6h":
            save("head.cert.norms", cert_norms_q6h(*(np.load(os.path.join(out, f"{t}.{x}.npy"), mmap_mode="r")
                                                     for x in ("q", "a", "b"))))
    else:
        q, sc = (np.load(os.path.join(out, f"{t}.{k}.npy"), mmap_mode="r") for k in ("q", "s"))
        for name, arr in zip(("codes", "scales", "norms"), cert_tables_q8(q, sc, None)):
            save(f"head.cert.{name}", arr)
    with open(done, "w") as fh:
        fh.write(FOLD_VERSION.get(size, "3"))
    lock.close()
    return out


def cert_norms_q6h(t5: np.ndarray, rb: np.ndarray, meta: np.ndarray, rows: int = 4096) -> np.ndarray:
    """The certified Q6_K head's per-row norms f32 [V, 2] (lk_q6h_cert_screen), both rounded up:
    [||w_row|| + 95 ||s_row||, ||e_row||] with w = s (q6 - 32) exact, s the per-weight scale d sc, e = w - w_t =
    s (r - 0.5) so ||e_row|| = 0.5 ||s_row|| exactly; the 95 ||s_row|| term bounds the |x| (q6 + 32) |s| magnitudes
    both passes' f32 sums round (q6 - 32 cancels between their two terms)."""
    v = t5.shape[0]
    out = np.empty((v, 2), np.float32)
    for r0 in range(0, v, rows):
        r1 = min(v, r0 + rows)
        m = np.asarray(meta[r0:r1]).reshape(r1 - r0, -1, 20)
        sc = np.ascontiguousarray(m[:, :, :16]).view(np.int8).astype(np.float64)
        d = np.ascontiguousarray(m[:, :, 16:18]).view(np.float16).astype(np.float64)
        s = (d * sc).reshape(r1 - r0, -1)  # one scale per 16 values
        q6 = gguf_q6h_values(np.asarray(t5[r0:r1]), np.asarray(rb[r0:r1]))
        wsq = (((q6 - 32).reshape(r1 - r0, -1, 16) ** 2) * (s ** 2)[:, :, None]).sum(axis=(1, 2))
        snorm = np.sqrt(16.0 * (s ** 2).sum(axis=1))
        up = lambda a: np.nextafter(a.astype(np.float32), np.float32(np.inf))  # noqa: E731
        out[r0:r1, 0] = up(np.sqrt(wsq) + 95.0 * snorm)
        out[r0:r1, 1] = up(0.5 * snorm)
    return out


def gguf_q6h_values(t5, rb):
    from models.llama3 import gguf
    return gguf.q6h_values(t5, rb)


def fold_checkpoint_mx(size: str) -> str:
    """An MLX MX checkpoint (mlx_lm.convert -q --q-mode mxfp8 | mxfp4) in the opt graph's layout (once, ~ the
    checkpoint's size; docs/impl-notes/llama3-mx-port-plan.md): weights used as stored (no re-encoding): per matrix
    `.q` u8 [N, K] (mxfp8: the E4M3 codes = the uint32 words' bytes) or [N, K / 2] (mxfp4: E2M1 nibbles, byte i =
    elements 2i (low) / 2i + 1 (high)) and `.s` u8 [N, K / 32] (E8M0 scales); per layer qkv = rows [q ; k ; v],
    gateup = [gate ; up], o, down; embed (= the tied head); ln1.g / ln2.g / norm.g bf16 -> f16 (exact for these gains:
    checked); rope.inv_freq. The MLX checkpoint keeps HF's rotate-half Q / K layout: no permutation."""
    from models.llama3 import mx, reference_mx
    out = WEIGHTS_DIR.replace("_f16", "").format(size=size)
    done = os.path.join(out, "DONE")
    if os.path.exists(done) and open(done).read().strip() == "1":
        return out
    os.makedirs(out, exist_ok=True)
    c = CONFIGS[size]
    a, mcfg = mx.read(reference_mx.path(size))
    assert mcfg["quantization"]["mode"] == reference_mx.MODELS[size][1]

    def save(name, arr):
        tmp = os.path.join(out, name + ".tmp.npy")
        np.save(tmp, np.ascontiguousarray(arr))
        os.replace(tmp, os.path.join(out, name + ".npy"))

    def q_of(name):  # uint32 words -> the u8 element bytes (little-endian order = element order)
        return np.ascontiguousarray(a[name + ".weight"]).view(np.uint8)

    def save_mat(dst, names):
        save(dst + ".q", np.concatenate([q_of(n) for n in names]))
        save(dst + ".s", np.concatenate([a[n + ".scales"] for n in names]))

    rounded = []  # bf16 gains that f16 can't hold exactly (rmsnorm takes f16 gains): counted, like the Q8_0 3B's

    def gain(name):
        g = np.asarray(a[name], np.float32)
        h = g.astype(np.float16)
        bad = h.astype(np.float32) != g
        if bad.any():
            rounded.append((name, int(bad.sum()), float(np.abs(h.astype(np.float32) - g).max())))
        return h

    save("rope.inv_freq", rope_inv_freq(size))
    save("norm.g", gain("model.norm.weight"))
    save_mat("embed", ["model.embed_tokens"])
    for i in range(c.layers):
        b, p = f"model.layers.{i}.", f"layer.{i}."
        save(p + "ln1.g", gain(b + "input_layernorm.weight"))
        save(p + "ln2.g", gain(b + "post_attention_layernorm.weight"))
        save_mat(p + "qkv", [b + "self_attn.q_proj", b + "self_attn.k_proj", b + "self_attn.v_proj"])
        save_mat(p + "gateup", [b + "mlp.gate_proj", b + "mlp.up_proj"])
        save_mat(p + "o", [b + "self_attn.o_proj"])
        save_mat(p + "down", [b + "mlp.down_proj"])
    import json
    with open(os.path.join(out, "rounded_gains.json"), "w") as fh:  # documented in the plan doc
        json.dump(rounded, fh, indent=1)
    with open(done, "w") as fh:
        fh.write("1")
    return out


def load_weights_mx(size: str) -> dict[str, np.ndarray]:
    """The MX fold's arrays (memory-mapped) + the basic graph's per-projection row views (no copies)."""
    d = fold_checkpoint_mx(size)
    sd = {f[:-4]: np.load(os.path.join(d, f), mmap_mode="r") for f in os.listdir(d)
          if f.endswith(".npy") and not f.endswith(".tmp.npy")}
    c = CONFIGS[size]
    nq, nkv = c.q_heads * c.head_dim, c.kv_heads * c.head_dim
    for i in range(c.layers):
        p = f"layer.{i}."
        for part in ("q", "s"):
            a, gu = sd[f"{p}qkv.{part}"], sd[f"{p}gateup.{part}"]
            sd[f"{p}q.{part}"], sd[f"{p}k.{part}"], sd[f"{p}v.{part}"] = a[:nq], a[nq:nq + nkv], a[nq + nkv:]
            sd[f"{p}gate.{part}"], sd[f"{p}up.{part}"] = gu[:c.ffn], gu[c.ffn:]
    return sd


def load_weights_gguf(size: str) -> dict[str, np.ndarray]:
    """The fold's arrays (memory-mapped), plus the basic graph's per-projection weights layer.<i>.{q,k,v,gate,up}.{q,s}
    as row views of the fused qkv / gateup arrays (no copies)."""
    d = fold_checkpoint_gguf(size)
    sd = {f[:-4]: np.load(os.path.join(d, f), mmap_mode="r") for f in os.listdir(d)
          if f.endswith(".npy") and not f.endswith(".tmp.npy")}
    c = CONFIGS[size]
    nq, nkv = c.q_heads * c.head_dim, c.kv_heads * c.head_dim
    fmts = {}
    if os.path.exists(os.path.join(d, "formats.json")):
        import json
        fmts = json.load(open(os.path.join(d, "formats.json")))
    sd["_formats"] = fmts
    for i in range(c.layers):
        p = f"layer.{i}."
        fused = f"{p}qkv" if f"{p}qkv.q" in sd else f"{p}qk"
        if fmts:
            fmts[f"{p}q"] = fmts[f"{p}k"] = fmts[fused]
            fmts[f"{p}v"] = fmts.get(f"{p}v", fmts[fused])
            fmts[f"{p}gate"] = fmts[f"{p}up"] = fmts[f"{p}gateup"]
        for part in (("q", "a", "b") if fmts else ("q", "s")):
            if f"{fused}.{part}" not in sd:
                continue
            a, gu = sd[f"{fused}.{part}"], sd[f"{p}gateup.{part}"]
            sd[f"{p}q.{part}"], sd[f"{p}k.{part}"] = a[:nq], a[nq:nq + nkv]
            if fused.endswith("qkv"):
                sd[f"{p}v.{part}"] = a[nq + nkv:]
            sd[f"{p}gate.{part}"], sd[f"{p}up.{part}"] = gu[:c.ffn], gu[c.ffn:]
    return sd


def cert_tables_q8(q: np.ndarray, sc: np.ndarray, bi: np.ndarray, rows: int = 4096):
    """The certified LM head's screening tables for an 8-bit head (B12, lm_head_argmax_cert_q8_opt): the 6-bit codes /
    scales of models/qwen3_asr cert_tables, built from the EXACT dequantized weights w = s q + b (float64: w 2^24 is an
    integer, s and b being f16), and norms f32[V, 2] = (||A_row||, ||w_row - codes s'||) with A_k = |s q_k| + |b|: the
    screen's dense-rounding term 128 u ||x|| norms[0] then bounds the 8-bit kernel's rounding (s sum(x q) + b sum(x)
    cancel: their magnitudes, not w's, set the error), and ||A|| >= ||w|| keeps the screen's own term rigorous.
    Exact integer sums of squares (order-free), rounded up to f32. -> (codes i32[V, D*3/16], scales f16[V, D/64],
    norms f32[V, 2])."""
    from models.qwen3_asr.model import CERT_BITS, CERT_GROUP
    q80 = q.dtype == np.int8  # Q8_0 (the GGUF ports): q i8 [V, D], sc f16 [V, D / 32] = d, no bias (bi ignored)
    V, D = sc.shape[0], sc.shape[1] * (32 if q80 else 64)  # q u8 [V, D], or a packed 4-bit head u8 [V, D / 2]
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
        if q80:  # one d per 32 values: expanded to the 64-value screen groups; A_k = |d q_k|
            si = np.repeat(np.rint(np.asarray(sc[a:a + rows]).astype(np.float64) * 2.0 ** 24).astype(np.int64), 32,
                           axis=1).reshape(-1, G, CERT_GROUP)
            bi_ = np.zeros((len(qq), G, 1), np.int64)
        else:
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
    # model-level settings (runtime_options.json keys "model.*"): read here, never passed to the runtime
    model_opts = {k: v for k, v in (options or {}).items() if k.startswith("model.")}
    options = {k: v for k, v in (options or {}).items() if not k.startswith("model.")} if options else options
    cfg = CONFIGS[size]
    q8 = size in Q8 or size in GGUF or size in MX  # a quantized checkpoint (MLX 8 / 4 bits, GGUF, MLX MX)
    # its op family: *_q8_opt / *_q4_opt / *_q80_opt (GGUF Q8_0: weights q + scales, no bias), dequant_q8 / q4 / q80
    qb = MX_QB[size] if size in MX else "q80" if size in GGUF else f"q{BITS.get(size, 8)}"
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

    def qw(name):  # an 8-bit weight's three constants (Q8_0: two, q and the scales)
        if qb in ("q80", "mx8", "mx4"):  # two arrays: q + scales (no bias)
            return c(name + ".q"), c(name + ".s")
        return c(name + ".q"), c(name + ".s"), c(name + ".b")

    kq = size in KQUANT  # Q4_K_M: per-matrix Q4_K / Q6_K (sd["_formats"]), the *_qk_opt ops
    fm = sd.get("_formats", {})
    G = lk.ops.f16_gpu

    def kw(name):  # (format, planes) of a K-quant matrix
        f = fm[name]
        return f, [c(name + ".q"), c(name + ".a")] + ([c(name + ".b")] if f in ("q6k", "q6h") else [])

    def k_rms(name, h, g, swiglu=False):
        f, w = kw(name)
        op = G.rmsnorm_gemm_swiglu_qk_opt_f16_gpu if swiglu else G.rmsnorm_gemm_qk_opt_f16_gpu
        return op(f, h, g, w, cfg.eps)

    def k_add(name, x, res):
        f, w = kw(name)
        return G.gemm_add_qk_opt_f16_gpu(f, x, w, res)

    # model.qk_qkv_fused (default 1): the token-io decode's qkv through rmsnorm_gemv_qkv_qk_opt (one dispatch)
    qkv_fused = kq and token_io and os.environ.get("LLAMA3_QK_QKV_FUSED", model_opts.get("model.qk_qkv_fused", "1")) == "1"

    def layer_qk(i, h, pos, kc, vc, inv, last):  # layer_q8 with per-matrix K-quant formats (the GGUF Q4_K_M port)
        p = f"layer.{i}."
        g1 = c(p + "ln1.g")
        if qkv_fused:  # decode: rmsnorm + q|k (Q4_K) + v (any) in one dispatch, written as qkv (F11 2026-11-28)
            if p + "qkv" in fm and fm[p + "qkv"] == "q4k":
                qkv = G.rmsnorm_gemv_qkv_qk_opt_f16_gpu(h, g1, kw(p + "qkv")[1], eps=cfg.eps)
            else:
                f2, w2 = kw(p + "v")
                qkv = G.rmsnorm_gemv_qkv_qk_opt_f16_gpu(h, g1, kw(p + "qk")[1], w2, f2, eps=cfg.eps)
        elif p + "qkv" in fm:
            qkv = k_rms(p + "qkv", h, g1)
        else:  # v in another format than q / k: two GEMMs joined for the attention op
            qkv = G.concat_cols_f16_gpu(k_rms(p + "qk", h, g1), k_rms(p + "v", h, g1))
        att = O.attention_rope_kv_opt(qkv, inv, pos, kc, vc, q_heads=cfg.q_heads, kv_heads=cfg.kv_heads)
        if last:
            att, h = tail_row(att), tail_row(h)
        h = k_add(p + "o", att, h)
        mlp = k_rms(p + "gateup", h, c(p + "ln2.g"), swiglu=True)
        return k_add(p + "down", mlp, h)

    def layer_q8(i, h, pos, kc, vc, inv, last):  # layer_opt with 8-bit weights (docs/impl-notes/llama3-q8-port-plan.md B9)
        if kq:
            return layer_qk(i, h, pos, kc, vc, inv, last)
        p = f"layer.{i}."
        qkv = qop("rmsnorm_gemm")(h, c(p + "ln1.g"), *qw(p + "qkv"), cfg.eps)
        if qb in ("q4", "q80", "mx8", "mx4"):  # RoPE + the KV write in the decode attention's prologue (bit-identical; C12)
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
        if model_opts.get("model.f16_fused_rope_attn", "1") == "1":
            # RoPE + the KV write in the decode attention's prologue at T = 1, head dim 128 (bit-identical; the
            # quantized graphs' path since C12; the E2E research pass found the f16 graph never took it, 2026-11-29);
            # other shapes: the same two kernels as below
            att = O.attention_rope_kv_opt(qkv, inv, pos, kc, vc, q_heads=cfg.q_heads, kv_heads=cfg.kv_heads)
        else:
            q = O.rope_kv_opt(qkv, inv, pos, kc, vc)
            att = O.attention_gqa_opt(q, kc, vc, pos, q_heads=cfg.q_heads, kv_heads=cfg.kv_heads)
        if last:  # only the last row's logits are used (llama.cpp / MLX do the same)
            att, h = tail_row(att), tail_row(h)
        h = O.gemm_add_nk_opt(att, c(p + "o.wt"), h)
        mlp = O.rmsnorm_gemm_swiglu_nk_opt(h, c(p + "ln2.g"), c(p + "gateup.wt"), cfg.eps)
        return O.gemm_add_nk_opt(mlp, c(p + "down.wt"), h)

    def fn(ids, pos, kv):
        inv = c("rope.inv_freq")
        if variant == "opt" and kq:
            f, w = kw("embed")
            h = G.embedding_qk_opt_f16_gpu(f, ids if token_io else lk.ops.to_gpu(ids), w)
            for i in range(cfg.layers):
                h = layer_qk(i, h, pos, cache_view(kv, i, 0), cache_view(kv, i, 1), inv, i == cfg.layers - 1)
            normed = O.rmsnorm(h, c("norm.g"), cfg.eps)
            f, w = kw(table)
            # model.qk_cert_head (F11 2026-11-28): the token-io decode's Q6_K head certified (5-bit screen, exact rescore:
            # the dense head's token bit for bit); LLAMA3_QK_CERT_HEAD overrides
            if token_io and f == "q6h" and os.environ.get(
                    "LLAMA3_QK_CERT_HEAD", model_opts.get("model.qk_cert_head", "0")) == "1":
                return G.lm_head_argmax_cert_qk_opt_f16_gpu(f, normed, w, c("head.cert.norms"))
            logits = G.lm_head_last_qk_opt_f16_gpu(f, normed, w)
            return G.argmax_f32_gpu(logits) if token_io else to_cpu(logits)
        if variant == "opt" and q8:
            h = qop("embedding")(ids if token_io else lk.ops.to_gpu(ids), *qw("embed"))
            for i in range(cfg.layers):
                h = layer_q8(i, h, pos, cache_view(kv, i, 0), cache_view(kv, i, 1), inv, i == cfg.layers - 1)
            normed = O.rmsnorm(h, c("norm.g"), cfg.eps)
            # token_io: the certified head on the 8-bit table (B12: the dense q8 head's token, fewer bytes); at 4 bits
            # the 6-bit screen tables (0.30 GB on the 3B) outweigh the 4-bit head itself (0.22 GB): the dense head +
            # argmax (C12). LLAMA3_Q4_CERT_HEAD=1 / 0 overrides (A/B).
            cert = (os.environ.get("LLAMA3_Q4_CERT_HEAD", "0") == "1" if qb == "q4"
                    else os.environ.get("LLAMA3_Q80_CERT_HEAD", model_opts.get("model.q80_cert_head", "0")) == "1"
                    if qb == "q80" else qb not in ("mx8", "mx4"))  # MX: the dense head + argmax for now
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
            if model_opts.get("model.no_head") == "1":
                # a non-final prefill chunk (the E2E pipeline's prefill_kv graph): only the KV writes matter; skip the
                # final norm + LM head (the last row's hidden state is the output, never read)
                return h
            normed = O.rmsnorm(h, c("norm.g"), cfg.eps)
            if token_io:
                return lk.ops.f16_gpu.lm_head_argmax_cert_opt_f16_gpu(
                    normed, c(table), c("head.cert.codes"), c("head.cert.scales"), c("head.cert.norms"))
            return to_cpu(O.lm_head_last_opt(normed, c(table)))
        def w(name, kn=True):  # a weight: f16 as folded, or the 8-bit one dequantized ([K, N] for gemm, [V, D] tables)
            if not q8:
                return c(name + ".w") if kn else c(name)
            if kq:
                f, w_ = kw(name)
                return G.dequant_qk_f16_gpu(f, w_, transpose=kn)
            return getattr(O, f"dequant_{qb}")(*qw(name), transpose=kn)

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


def build_decode_batch(sd: dict, size: str, batch: int = 2, options: dict | None = None):
    """The token-io decode step of `batch` conversations as one forward (lokinfer-server S5.4: one read of the weights
    for every decoding slot, as llama.cpp / vLLM batch their decode tokens). Inputs: id_0..id_{B-1} i64[1] (each the
    previous step's output, read on the GPU), pos_0..pos_{B-1} i64[1], kv_0..kv_{B-1} f16[layers, 2, P, W] (each
    conversation's own cache, written in place) -> tok_0..tok_{B-1} i64[1]. The projections / MLP run on the B rows at
    once (the few-row GEMMs, f16.gemm_few_max_rows); RoPE + KV write + attention per row on its own cache (the decode
    attention, T = 1); the certified LM head per row (the same token as the dense head, as the 1-row decode). GPU f16
    opt only. Rows differ from the 1-row graph's by the GEMM summation order (as any batched server's)."""
    import lokinfer as lk
    from lokinfer.graph import current_graph
    from lokinfer.ops._def import _as_value

    assert size in CONFIGS and size not in Q8 and size not in GGUF and size not in MX and size not in KQUANT, \
        "the batched decode is built for the f16 weights"
    model_opts = {k: v for k, v in (options or {}).items() if k.startswith("model.")}
    options = {k: v for k, v in (options or {}).items() if not k.startswith("model.")} or None
    cfg = CONFIGS[size]
    O, c = _GpuOps(), _consts(sd, "gpu")
    G = lk.ops.f16_gpu
    B, P = batch, lk.Sym("P")
    W = cfg.kv_heads * cfg.head_dim
    table = "embed" if cfg.tied else "head"

    def gv(x, type_, off):
        g = current_graph()
        return g.view(_as_value(g, x), type_, off)

    def cache_view(kv, layer, which):
        return gv(kv, lk.MutableType(lk.f16, [P, W]), (2 * layer + which) * P * W)

    def row(x, r, width):  # row r of an f16[B, width] activation (a view)
        return gv(x, lk.TensorType(lk.f16, [1, width]), r * width)

    def stack(rows, width):  # B rows f16[1, width] -> f16[B, width] (concat along columns = the same bytes)
        x = rows[0]
        for r in rows[1:]:
            x = G.concat_cols_f16_gpu(x, r)
        return gv(x, lk.TensorType(lk.f16, [B, width]), 0) if B > 1 else x

    def fn(*args):
        ids, pos, kvs = args[:B], args[B:2 * B], args[2 * B:]
        inv = c("rope.inv_freq")
        h = stack([O.embedding_dev(ids[r], c("embed")) for r in range(B)], cfg.d)
        for i in range(cfg.layers):
            p = f"layer.{i}."
            qkv = O.rmsnorm_gemm_nk_opt(h, c(p + "ln1.g"), c(p + "qkv.wt"), cfg.eps)
            qw = (cfg.q_heads + 2 * cfg.kv_heads) * cfg.head_dim
            att = stack([O.attention_rope_kv_opt(row(qkv, r, qw), inv, pos[r], cache_view(kvs[r], i, 0),
                                                 cache_view(kvs[r], i, 1), q_heads=cfg.q_heads, kv_heads=cfg.kv_heads)
                         for r in range(B)], cfg.q_heads * cfg.head_dim)
            h = O.gemm_add_nk_opt(att, c(p + "o.wt"), h)
            mlp = O.rmsnorm_gemm_swiglu_nk_opt(h, c(p + "ln2.g"), c(p + "gateup.wt"), cfg.eps)
            h = O.gemm_add_nk_opt(mlp, c(p + "down.wt"), h)
        normed = O.rmsnorm(h, c("norm.g"), cfg.eps)
        return tuple(G.lm_head_argmax_cert_opt_f16_gpu(row(normed, r, cfg.d), c(table), c("head.cert.codes"),
                                                       c("head.cert.scales"), c("head.cert.norms")) for r in range(B))

    types = ([lk.TensorType(lk.i64, [1])] * B + [lk.TensorType(lk.i64, [1])] * B +
             [lk.MutableType(lk.f16, [cfg.layers, 2, P, W])] * B)
    return lk.compile(fn, input_types=types, options=options)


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
