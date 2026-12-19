"""Gemma 4 31B QAT Q4_0 GGUF on lokinfer (docs/impl-notes/gemma4-31b-port-plan.md). Mac GPU.

    sd = load_weights()                         # the fold (memory-mapped .npy), built once from the GGUF
    gen = build_generate(sd, variant="basic")   # (ids i64[T], pos i64[1], kv_s, kv_g) -> f32[1, V] soft-capped logits
    kv = kv_cache(capacity)                     # (kv_s, kv_g) persistent GPU caches
    toks = greedy(gen, ids, max_new, kv)

The model call (the caller contract of the Llama ports, two caches): ids at positions pos .. pos + T - 1; kv_s
f16[50, 2, P, 16 * 256] (the sliding layers' K / V rows), kv_g f16[10, 2, P, 4 * 512] (the global layers': K after
k_norm + RoPE, V = rms(the raw k_proj rows), attention_k_eq_v) -> the last row's logits (30 tanh(z / 30)).

Basic variant (G4.7): one op per reference step, every Q4_0 matrix through dequant_q40 (no fusion): embedding (the
dequantized table, x sqrt(5376)), per layer rmsnorm_g4 -> q / k / v GEMMs -> per-head q_norm / k_norm / v_norm
(rmsnorm_g4 at the head width; v: gain ones) -> rope_tab (sliding: theta 1e4 over 256; global: the proportional table,
64 rotating pairs of 256) -> kv_write -> attention_g4 (scale 1; window 1024 on sliding layers) -> o GEMM ->
post-attention norm -> + residual -> pre-FFN norm -> gate / up GEMMs -> gelu_tanh_mul -> down -> post-FFN norm ->
+ residual -> x layer_scalar; final norm, the tied head (lm_head_last), softcap.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

WEIGHTS_DIR = os.path.expanduser("~/.cache/lokinfer/gemma4/weights_31b_q4_0")
FOLD_VERSION = "1"
PREFILL_CHUNK = 1024


@dataclass(frozen=True)
class Config:
    layers: int = 60
    d: int = 5376
    ffn: int = 21504
    vocab: int = 262144
    q_heads: int = 32
    kv_s: int = 16      # sliding layers: 16 KV heads of 256
    hd_s: int = 256
    kv_g: int = 4       # global layers: 4 KV heads of 512 (no v_proj)
    hd_g: int = 512
    window: int = 1024
    eps: float = 1e-6
    softcap: float = 30.0
    theta_s: float = 1e4
    theta_g: float = 1e6
    rot_g: int = 64     # rotating frequency pairs of the global layers (partial_rotary_factor 0.25 of 512 / 2)

    def is_global(self, i: int) -> bool:
        return i % 6 == 5

    @property
    def n_global(self) -> int:
        return sum(self.is_global(i) for i in range(self.layers))


CFG = Config()


def rope_tables(cfg: Config = CFG) -> tuple[np.ndarray, np.ndarray]:
    """(sliding f32[128], global f32[256]) inverse frequencies, as transformers computes them (float32): sliding
    1 / theta^(2i / 256); global (proportional): 1 / theta^(2i / 512) for i < 64, then 0 (identity pairs; the GGUF's
    rope_freqs divisors 1e30)."""
    s = 1.0 / (np.float32(cfg.theta_s) ** (np.arange(0, cfg.hd_s, 2, dtype=np.float32) / np.float32(cfg.hd_s)))
    g = np.zeros(cfg.hd_g // 2, np.float32)
    g[:cfg.rot_g] = 1.0 / (np.float32(cfg.theta_g) ** (np.arange(0, 2 * cfg.rot_g, 2, dtype=np.float32)
                                                        / np.float32(cfg.hd_g)))
    return s.astype(np.float32), g


def fold_checkpoint() -> str:
    """The GGUF in lokinfer's layout (once; ~17.3 GB, lossless): every Q4_0 matrix planar, `.q` u8 [N, K / 2] (value 2i
    in the low nibble of byte i) + `.s` f16 [N, K / 32] (d); per layer qkv = rows [q ; k ; v] (global layers: qk =
    [q ; k], no v), gateup = [gate ; up], o, down; norms F32 -> f16 (all exactly representable, checked); embed (the
    tied head); layer scalars (scalars.npy f32[60]); rope tables."""
    from models.gemma4 import reference_gguf
    from models.llama3 import gguf
    out = WEIGHTS_DIR
    done = os.path.join(out, "DONE")
    if os.path.exists(done) and open(done).read().strip() == FOLD_VERSION:
        return out
    os.makedirs(out, exist_ok=True)
    import fcntl
    lock = open(out + ".fold.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    if os.path.exists(done) and open(done).read().strip() == FOLD_VERSION:
        lock.close()
        return out
    g = gguf.read(reference_gguf.path())
    cfg = CFG

    def save(name, a):
        tmp = os.path.join(out, name + ".tmp.npy")
        np.save(tmp, np.ascontiguousarray(a))
        os.replace(tmp, os.path.join(out, name + ".npy"))

    def planar(names):
        qs, ds = [], []
        for n in names:
            assert g.tensors[n].type == "Q4_0", (n, g.tensors[n].type)
            raw = g.raw(n)
            for s in range(0, raw.shape[0], 8192):  # row slices: bounded temporaries
                q, d = gguf.split_q4_0(np.asarray(raw[s:s + 8192]))
                qs.append(gguf.pack_pairs(q))
                ds.append(d)
        return np.concatenate(qs), np.concatenate(ds)

    def save_mat(dst, names):
        q, d = planar(names)
        save(dst + ".q", q)
        save(dst + ".s", d)

    def norm(n):
        a = g.f32(n)
        h = a.astype(np.float16)
        assert np.array_equal(h.astype(np.float32), a), f"{n}: not exact in f16"
        return h

    s_tab, g_tab = rope_tables(cfg)
    save("rope.inv_s", s_tab)
    save("rope.inv_g", g_tab)
    save("norm.g", norm("output_norm.weight"))
    save("scalars", np.array([g.f32(f"blk.{i}.layer_output_scale.weight")[0] for i in range(cfg.layers)], np.float32))
    for i in range(cfg.layers):
        b, p = f"blk.{i}.", f"layer.{i}."
        att = [b + "attn_q.weight", b + "attn_k.weight"] + ([] if cfg.is_global(i) else [b + "attn_v.weight"])
        save_mat(p + ("qk" if cfg.is_global(i) else "qkv"), att)
        save_mat(p + "o", [b + "attn_output.weight"])
        save_mat(p + "gateup", [b + "ffn_gate.weight", b + "ffn_up.weight"])
        save_mat(p + "down", [b + "ffn_down.weight"])
        for src, dst in (("attn_norm", "ln1"), ("post_attention_norm", "post_attn"), ("ffn_norm", "ln2"),
                         ("post_ffw_norm", "post_ffn"), ("attn_q_norm", "q_norm"), ("attn_k_norm", "k_norm")):
            save(p + dst + ".g", norm(b + src + ".weight"))
    save_mat("embed", ["token_embd.weight"])
    with open(done, "w") as f:
        f.write(FOLD_VERSION)
    lock.close()
    return out


def load_weights() -> dict[str, np.ndarray]:
    """The fold's arrays (memory-mapped) + per-projection row views layer.<i>.{q,k,v,gate,up}.{q,s} (no copies)."""
    d = fold_checkpoint()
    sd = {f[:-4]: np.load(os.path.join(d, f), mmap_mode="r") for f in os.listdir(d)
          if f.endswith(".npy") and not f.endswith(".tmp.npy")}
    cfg = CFG
    for i in range(cfg.layers):
        p = f"layer.{i}."
        gl = cfg.is_global(i)
        nq = cfg.q_heads * (cfg.hd_g if gl else cfg.hd_s)
        nk = cfg.kv_g * cfg.hd_g if gl else cfg.kv_s * cfg.hd_s
        for part in ("q", "s"):
            a, gu = sd[f"{p}{'qk' if gl else 'qkv'}.{part}"], sd[f"{p}gateup.{part}"]
            sd[f"{p}q.{part}"], sd[f"{p}k.{part}"] = a[:nq], a[nq:nq + nk]
            if not gl:
                sd[f"{p}v.{part}"] = a[nq + nk:]
            sd[f"{p}gate.{part}"], sd[f"{p}up.{part}"] = gu[:cfg.ffn], gu[cfg.ffn:]
    sd["ones.256"] = np.ones(256, np.float16)
    sd["ones.512"] = np.ones(512, np.float16)
    return sd


def _consts(sd: dict):
    """One GPU copy per weight array, shared by every graph built over the same arrays (cached on the array)."""
    import lokinfer as lk
    cache: dict = {}

    def c(key):
        if key not in cache:
            arr = sd[key]
            t = getattr(arr, "_lk_dev_tensor", None)
            if t is None:
                t = lk.from_numpy(arr, device="gpu")
                try:
                    arr._lk_dev_tensor = t
                except AttributeError:
                    pass
            cache[key] = t
        return cache[key]
    return c


# basic: dequantize every matrix to f16 + the plain f16 ops (G4.7); opt: the Q4_0 kernels (lk_q40_*, bits 40 of the
# 4-bit family: the norm folded into the decode GEMV, GeGLU fused, no f16 weight copy) + the Gemma kernels
VARIANTS = ("basic", "opt")


def runtime_options(target: str) -> dict:
    """Tuned runtime settings for a target ("mac-gpu"): models/gemma4/runtime_options.json."""
    import lokinfer as lk
    return lk.runtime_options("gemma4", target)


def build_generate(sd: dict, variant: str = "basic", options: dict | None = None, token_io: bool = False):
    import lokinfer as lk
    from lokinfer.graph import current_graph
    from lokinfer.ops._def import _as_value

    assert variant in VARIANTS, variant
    cfg = CFG
    F = lk.ops.f16_gpu
    c = _consts(sd)
    T, P = lk.Sym("T"), lk.Sym("P")
    Ws, Wg = cfg.kv_s * cfg.hd_s, cfg.kv_g * cfg.hd_g
    scalars = [float(v) for v in np.asarray(sd["scalars"])]

    def cache_view(kv, layer, which, w):
        g = current_graph()
        return g.view(_as_value(g, kv), lk.MutableType(lk.f16, [P, w]), (2 * layer + which) * P * w)

    def w(name):  # a Q4_0 matrix dequantized for gemm: f16[K, N]
        return F.dequant_q40_f16_gpu(c(name + ".q"), c(name + ".s"), transpose=True)

    if variant == "opt":
        return _build_opt(sd, options, token_io)
    assert not token_io, "token_io: the opt graph"

    def fn(ids, pos, kv_s, kv_g):
        inv_s, inv_g = c("rope.inv_s"), c("rope.inv_g")
        table = F.dequant_q40_f16_gpu(c("embed.q"), c("embed.s"))
        h = F.scale_f16_gpu(F.embedding_f16_gpu(lk.ops.to_gpu(ids), table), float(np.float32(math.sqrt(cfg.d))))
        si = gi = 0
        for i in range(cfg.layers):
            p = f"layer.{i}."
            gl = cfg.is_global(i)
            hd, kvh = (cfg.hd_g, cfg.kv_g) if gl else (cfg.hd_s, cfg.kv_s)
            if gl:
                kc, vc = cache_view(kv_g, gi, 0, Wg), cache_view(kv_g, gi, 1, Wg)
                gi += 1
            else:
                kc, vc = cache_view(kv_s, si, 0, Ws), cache_view(kv_s, si, 1, Ws)
                si += 1
            inv = inv_g if gl else inv_s
            a = F.rmsnorm_g4_f16_gpu(h, c(p + "ln1.g"), cfg.eps)
            q = F.rope_tab_f16_gpu(F.rmsnorm_g4_f16_gpu(F.gemm_f16_gpu(a, w(p + "q")), c(p + "q_norm.g"), cfg.eps),
                                   pos, inv)
            kr = F.gemm_f16_gpu(a, w(p + "k"))
            k = F.rope_tab_f16_gpu(F.rmsnorm_g4_f16_gpu(kr, c(p + "k_norm.g"), cfg.eps), pos, inv)
            v = F.rmsnorm_g4_f16_gpu(kr if gl else F.gemm_f16_gpu(a, w(p + "v")), c(f"ones.{hd}"), cfg.eps)
            F.kv_write_f16_gpu(kc, vc, k, v, pos)
            att = F.attention_g4_f16_gpu(q, kc, vc, pos, q_heads=cfg.q_heads, kv_heads=kvh,
                                         window=0 if gl else cfg.window, scale=1.0)
            o = F.rmsnorm_g4_f16_gpu(F.gemm_f16_gpu(att, w(p + "o")), c(p + "post_attn.g"), cfg.eps)
            h = F.add_f16_gpu(h, o)
            a = F.rmsnorm_g4_f16_gpu(h, c(p + "ln2.g"), cfg.eps)
            m = F.gelu_tanh_mul_f16_gpu(F.gemm_f16_gpu(a, w(p + "gate")), F.gemm_f16_gpu(a, w(p + "up")))
            m = F.rmsnorm_g4_f16_gpu(F.gemm_f16_gpu(m, w(p + "down")), c(p + "post_ffn.g"), cfg.eps)
            h = F.scale_f16_gpu(F.add_f16_gpu(h, m), scalars[i])
        normed = F.rmsnorm_g4_f16_gpu(h, c("norm.g"), cfg.eps)
        table2 = F.dequant_q40_f16_gpu(c("embed.q"), c("embed.s"))  # again: the first is freed after the embedding
        return lk.ops.to_cpu(F.softcap_f32_gpu(F.lm_head_last_f16_gpu(normed, table2), cfg.softcap))

    return lk.compile(fn, input_types=[lk.TensorType(lk.i64, [T]), lk.TensorType(lk.i64, [1]),
                                       lk.MutableType(lk.f16, [cfg.layers - cfg.n_global, 2, P, Ws]),
                                       lk.MutableType(lk.f16, [cfg.n_global, 2, P, Wg])], options=options)


def _build_opt(sd: dict, options: dict | None, token_io: bool = False):
    """The opt graph. E2E variants (models/gemma4/export_text.py): token_io = the decode step of the text pipeline
    (ids i64[1] read on the GPU only: the previous step's output; -> i64[1], the argmax of the soft-capped logits, ties
    to the first index like the prefill path's host argmax); options model.no_head = "1": a non-final prefill chunk
    (only the KV writes matter: no final norm / LM head, the last hidden rows are the unread output)."""
    import lokinfer as lk
    from lokinfer.graph import current_graph
    from lokinfer.ops._def import _as_value

    cfg = CFG
    F = lk.ops.f16_gpu
    c = _consts(sd)
    options = dict(options or {})
    # model.next_norm (default 1; 2026-12-14, L1 qg 1 loser): the post-norm kernels also write the next block's RMSNorm,
    # the projections are plain GEMVs / GEMMs; 0 = the rms-folded GEMVs
    nn = options.pop("model.next_norm", "1") != "0"
    # model.fuse_qkv (default 1; 2026-12-16): decode rows run the q / k / v norms + RoPE + cache row inside the attention
    # kernel (attention_qkv_g4_dec; one dependent dispatch less per layer); 0 = qkv_norm_rope_kv_g4 + attention_g4_dec
    fq = options.pop("model.fuse_qkv", "1") != "0"
    no_head = options.pop("model.no_head", "0") == "1"
    T, P, R = (1 if token_io else lk.Sym("T")), lk.Sym("P"), lk.Sym("R")  # R: the sliding layers' ring rows (kv_cache_opt)
    Ws, Wg = cfg.kv_s * cfg.hd_s, cfg.kv_g * cfg.hd_g
    scalars = [float(v) for v in np.asarray(sd["scalars"])]

    def cache_view(kv, layer, which, w, rows):
        g = current_graph()
        return g.view(_as_value(g, kv), lk.MutableType(lk.f16, [rows, w]), (2 * layer + which) * rows * w)

    def qw(name):
        return c(name + ".q"), c(name + ".s")

    def fn(ids, pos, kv_s, kv_g):
        inv_s, inv_g = c("rope.inv_s"), c("rope.inv_g")
        h = F.embedding_q40_scaled_f16_gpu(ids if token_io else lk.ops.to_gpu(ids), *qw("embed"),
                                           float(np.float32(math.sqrt(cfg.d))))
        si = gi = 0
        y = F.rmsnorm_g4_f16_gpu(h, c("layer.0.ln1.g"), cfg.eps) if nn else None
        for i in range(cfg.layers):
            p = f"layer.{i}."
            gl = cfg.is_global(i)
            hd, kvh = (cfg.hd_g, cfg.kv_g) if gl else (cfg.hd_s, cfg.kv_s)
            if gl:
                kc, vc = cache_view(kv_g, gi, 0, Wg, P), cache_view(kv_g, gi, 1, Wg, P)
                gi += 1
            else:
                kc, vc = cache_view(kv_s, si, 0, Ws, R), cache_view(kv_s, si, 1, Ws, R)
                si += 1
            inv = inv_g if gl else inv_s
            # one rms-GEMV over [q ; k (; v)] + q / k / v norms, RoPE and the KV write in one dispatch
            if nn:
                qkv = F.gemm_q40_opt_f16_gpu(y, *qw(p + ("qk" if gl else "qkv")))
            else:
                qkv = F.rmsnorm_gemm_q40_opt_f16_gpu(h, c(p + "ln1.g"), *qw(p + ("qk" if gl else "qkv")), cfg.eps)
            # decode (T = 1): the attention kernel does the norms, RoPE and the new cache row (skip_t1)
            q = F.qkv_norm_rope_kv_g4_f16_gpu(qkv, c(p + "q_norm.g"), c(p + "k_norm.g"), inv, pos, kc, vc,
                                              q_heads=cfg.q_heads, kv_heads=kvh, eps=cfg.eps, ring=not gl, skip_t1=fq)
            if fq:
                att = F.attention_qkv_g4_dec_f16_gpu(q, kc, vc, pos, qkv, c(p + "q_norm.g"), c(p + "k_norm.g"), inv,
                                                     q_heads=cfg.q_heads, kv_heads=kvh, window=0 if gl else cfg.window,
                                                     ring=not gl, scale=1.0, eps=cfg.eps)
            else:
                att = F.attention_g4_dec_f16_gpu(q, kc, vc, pos, q_heads=cfg.q_heads, kv_heads=kvh,
                                                 window=0 if gl else cfg.window, ring=not gl, scale=1.0)
            o = F.gemm_q40_opt_f16_gpu(att, *qw(p + "o"))
            if nn:
                h, y2 = F.postnorm_add_rms_g4_f16_gpu(o, c(p + "post_attn.g"), h, c(p + "ln2.g"), cfg.eps)
                m = F.gemm_geglu_q40_opt_f16_gpu(y2, *qw(p + "gateup"))
                nxt = c(f"layer.{i + 1}.ln1.g") if i + 1 < cfg.layers else c("norm.g")
                h, y = F.postnorm_add_rms_g4_f16_gpu(F.gemm_q40_opt_f16_gpu(m, *qw(p + "down")), c(p + "post_ffn.g"), h,
                                                     nxt, cfg.eps, scalars[i])
            else:
                h = F.postnorm_add_g4_f16_gpu(o, c(p + "post_attn.g"), h, cfg.eps)
                m = F.rmsnorm_gemm_geglu_q40_opt_f16_gpu(h, c(p + "ln2.g"), *qw(p + "gateup"), cfg.eps)
                h = F.postnorm_add_g4_f16_gpu(F.gemm_q40_opt_f16_gpu(m, *qw(p + "down")), c(p + "post_ffn.g"), h,
                                              cfg.eps, scalars[i])
        if no_head:
            return h
        normed = y if nn else F.rmsnorm_g4_f16_gpu(h, c("norm.g"), cfg.eps)
        logits = F.softcap_f32_gpu(F.lm_head_last_q40_opt_f16_gpu(normed, *qw("embed")), cfg.softcap)
        if token_io:
            return lk.ops.f16_gpu.argmax_f32_gpu(logits)
        return lk.ops.to_cpu(logits)

    return lk.compile(fn, input_types=[lk.TensorType(lk.i64, [T]), lk.TensorType(lk.i64, [1]),
                                       lk.MutableType(lk.f16, [cfg.layers - cfg.n_global, 2, R, Ws]),
                                       lk.MutableType(lk.f16, [cfg.n_global, 2, P, Wg])], options=options)


RING = 2048  # sliding layers' ring rows: window 1024 + a prefill chunk of up to 1024 rows


def kv_cache_opt(capacity: int):
    """(kv_s, kv_g) for the opt graph: the sliding layers' cache is a ring of min(capacity, RING) rows (1.7 GB at
    2048), the global layers' a linear cache of `capacity` rows."""
    import lokinfer as lk
    cfg = CFG
    r = min(capacity, RING)
    kv_s = lk.from_numpy(np.zeros((cfg.layers - cfg.n_global, 2, r, cfg.kv_s * cfg.hd_s), np.float16), device="gpu",
                         copy=True)
    kv_g = lk.from_numpy(np.zeros((cfg.n_global, 2, capacity, cfg.kv_g * cfg.hd_g), np.float16), device="gpu",
                         copy=True)
    return kv_s, kv_g


def kv_cache(capacity: int, variant: str = "basic"):
    """(kv_s, kv_g) zeroed GPU caches for `capacity` positions (the opt variant's sliding cache is a ring)."""
    if variant == "opt":
        return kv_cache_opt(capacity)
    import lokinfer as lk
    cfg = CFG
    kv_s = lk.from_numpy(np.zeros((cfg.layers - cfg.n_global, 2, capacity, cfg.kv_s * cfg.hd_s), np.float16),
                         device="gpu", copy=True)
    kv_g = lk.from_numpy(np.zeros((cfg.n_global, 2, capacity, cfg.kv_g * cfg.hd_g), np.float16), device="gpu",
                         copy=True)
    return kv_s, kv_g


def forward_logits(gen, ids: np.ndarray, pos: int, kv) -> np.ndarray:
    import lokinfer as lk
    return gen(lk.from_numpy(np.asarray(ids, np.int64)), lk.from_numpy(np.array([pos], np.int64)), *kv).numpy()


def greedy(gen, ids: np.ndarray, max_new: int, kv, chunk: int = PREFILL_CHUNK, eos=(1, 106, 50)) -> list[int]:
    ids = np.asarray(ids, np.int64)
    logits = None
    for s in range(0, len(ids), chunk):
        logits = forward_logits(gen, ids[s:s + chunk], s, kv)
    toks, pos = [], len(ids)
    while True:
        tok = int(np.argmax(logits[-1]))
        toks.append(tok)
        if tok in eos or len(toks) >= max_new:
            return toks
        logits = forward_logits(gen, np.array([tok]), pos, kv)
        pos += 1
