"""Qwen3.8 27B UD-Q5_K_M GGUF on lokinfer (docs/impl-notes/qwen38-27b-port-plan.md). Mac GPU.

    sd = load_weights()                         # the fold (memory-mapped .npy), built once from the GGUF
    gen = build_generate(sd, variant="basic")   # (ids i64[T], pos i64[1], kv, conv, ssm) -> f32[1, V] last-row logits
    st = state(capacity)                        # (kv, conv, ssm) persistent GPU state
    toks = greedy(gen, ids, max_new, st)

The caller contract: ids at positions pos .. pos + T - 1; kv f16[16, 2, P, 1024] (the attention layers' K after
k_norm + RoPE, V), conv f16[48, 3, 10240] (each GDN layer's last 3 pre-conv rows), ssm f32[48, 48 * 128, 128] (each
GDN layer's state, row (h, j) = column j of S_h) -> the last row's logits. pos = 0 starts a sequence: the GDN ops read
zero history / state then, so a prefill at position 0 needs no reset.

Basic variant (Q38.7): one op per reference step, every matrix dequantized to f16 then gemm_f16_gpu (no fusion):
embedding (Q4_K gather), per layer rmsnorm_q38 -> mixer -> + residual -> rmsnorm_q38 -> gate / up GEMMs -> silu_mul
-> down -> + residual; final norm, the Q6_K head (lm_head_last). Mixers: GDN = qkv / z / beta / alpha GEMMs ->
gdn_conv -> gdn_rec -> gdn_gated_norm -> out GEMM; attention = q / gate / k / v GEMMs -> per-head rmsnorm_q38 ->
rope_tab (q, k) -> kv_write -> attention_g4 (scale 1/16) -> sigmoid_mul (gate) -> o GEMM.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

WEIGHTS_DIR = os.path.expanduser("~/.cache/lokinfer/qwen38/weights_27b_q5km")
FOLD_VERSION = "2"  # 2: Q4_K matrices native (q4k), not q5k with zero 5th bits
PREFILL_CHUNK = 2048
EOS = (248046, 248044)


@dataclass(frozen=True)
class Config:
    layers: int = 64
    d: int = 5120
    ffn: int = 17408
    vocab: int = 248320
    q_heads: int = 24
    kv_heads: int = 4
    hd: int = 256
    rot: int = 64          # rotated dims per head (partial_rotary_factor 0.25)
    theta: float = 1e7
    hk: int = 16           # GDN key heads
    hv: int = 48           # GDN value heads
    dk: int = 128
    dv: int = 128
    eps: float = 1e-6

    def is_attention(self, i: int) -> bool:
        return (i + 1) % 4 == 0

    @property
    def n_attn(self) -> int:
        return sum(self.is_attention(i) for i in range(self.layers))

    @property
    def conv_dim(self) -> int:
        return 2 * self.hk * self.dk + self.hv * self.dv


CFG = Config()


def head_perm(cfg: Config = CFG) -> np.ndarray:
    """new head dim -> original: [0..31, 64..159, 32..63, 160..255]. The reference rotates pairs (d, d + 32), d < 32;
    rope_tab over 256 rotates (j, j + 128): after this permutation of q and k (and their norm gains) the pairs are
    (j, j + 128), j < 32, and the 192 unrotated dims sit on identity pairs (zero frequency). q . k and the per-head
    RMSNorm are invariant under the same permutation of q and k; v is untouched."""
    h = cfg.rot // 2
    return np.concatenate([np.arange(0, h), np.arange(cfg.rot, cfg.rot + cfg.hd // 2 - h), np.arange(h, cfg.rot),
                           np.arange(cfg.rot + cfg.hd // 2 - h, cfg.hd)])


def rope_table(cfg: Config = CFG) -> np.ndarray:
    """f32[hd / 2]: the 32 inverse frequencies 1 / theta^(2i / 64) as transformers computes them (float32), then 96
    zeros (identity pairs)."""
    inv = np.zeros(cfg.hd // 2, np.float32)
    inv[:cfg.rot // 2] = 1.0 / (np.float32(cfg.theta) ** (np.arange(0, cfg.rot, 2, dtype=np.float32) / np.float32(cfg.rot)))
    return inv


# --- the fold: every GGUF matrix repacked planar, lossless. Formats (formats.json): "q5k" (Q5_K): .q nibbles
# u8[N, K / 2], .h 5th bits u8[N, K / 8], .m planar Q4_K meta u8[N, K / 256 * 20]; "q4k" (Q4_K): .q, .m; "q6k": .q, .h
# (2-bit highs u8[N, K / 4]), .m (u8[N, K / 256 * 20]); "q80": .q i8[N, K], .s f16[N, K / 32]; "iq4" (IQ4_NL and
# IQ4_XS): .q indices u8[N, K / 2], .s f32[N, K / 32] (d, or d (ls - 32): exact) -------------------------------------

def _planar(fmt_gguf: str, raw: np.ndarray):
    from models.llama3 import gguf
    if fmt_gguf == "Q4_K":  # native (fold v2): lokinfer's q4k kernels, no zero 5th-bit plane
        q, m = gguf.planar_q4_k(raw)
        return "q4k", {"q": q, "m": m}
    if fmt_gguf == "Q5_K":
        q, h, meta = gguf.planar_q5_k(raw)
        return "q5k", {"q": q, "h": h, "m": meta}
    if fmt_gguf == "Q6_K":
        q, h, m = gguf.planar_q6_k(raw)
        return "q6k", {"q": q, "h": h, "m": m}
    if fmt_gguf == "Q8_0":
        q, d = gguf.split_q8_0(raw)
        return "q80", {"q": q, "s": d}
    if fmt_gguf == "IQ4_NL":
        q, d = gguf.iq4_nl_parts(raw)
        return "iq4", {"q": gguf.pack_pairs(q), "s": d.astype(np.float32)}
    if fmt_gguf == "IQ4_XS":
        q, d, ls = gguf.iq4_xs_parts(raw)
        s = np.repeat(d.astype(np.float32), 8, axis=1) * (ls.astype(np.float32) - 32)
        return "iq4", {"q": gguf.pack_pairs(q), "s": s}
    raise ValueError(fmt_gguf)


def fold_checkpoint() -> str:
    """The GGUF in lokinfer's layout (once; ~19.6 GB): per layer the matrices (GDN: qkv, z, beta, alpha, out;
    attention: q, gate (row views of attn_q: per head [q | gate] interleaved), k, v, o; MLP: gate, up, down), f32
    vectors (ln1, ln2, q_norm, k_norm, conv [10240, 4], ssm_a, dt, ssm_norm), the Q4_K embedding (planar Q4_K: .q,
    .m), the Q6_K head, the final norm, the RoPE table; formats.json maps each matrix to its format. q / k rows and
    q_norm / k_norm in head_perm order."""
    from models.llama3 import gguf
    from models.qwen38 import files as reference_gguf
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
    perm = head_perm(cfg)
    formats = {}

    def save(name, a):
        tmp = os.path.join(out, name + ".tmp.npy")
        np.save(tmp, np.ascontiguousarray(a))
        os.replace(tmp, os.path.join(out, name + ".npy"))

    def save_mat(dst, src, rows=None):
        ti = g.tensors[src]
        raw = g.raw(src)
        idx = np.arange(raw.shape[0]) if rows is None else rows
        parts = {}
        fmt = None
        for s in range(0, len(idx), 4096):  # row slices: bounded temporaries
            fmt, p = _planar(ti.type, np.asarray(raw[idx[s:s + 4096]]))
            for k, v in p.items():
                parts.setdefault(k, []).append(v)
        for k, v in parts.items():
            save(f"{dst}.{k}", np.concatenate(v))
        formats[dst] = fmt

    def vec(dst, src, rows=None):
        a = np.array(g.f32(src), np.float32)
        save(dst, a if rows is None else a[rows])

    save("rope.inv", rope_table(cfg))
    vec("norm.g", "output_norm.weight")
    for i in range(cfg.layers):
        b, p = f"blk.{i}.", f"layer.{i}."
        vec(p + "ln1.g", b + "attn_norm.weight")
        vec(p + "ln2.g", b + "post_attention_norm.weight")
        save_mat(p + "gate", b + "ffn_gate.weight")
        save_mat(p + "up", b + "ffn_up.weight")
        save_mat(p + "down", b + "ffn_down.weight")
        if cfg.is_attention(i):
            qrows = np.concatenate([h * 2 * cfg.hd + perm for h in range(cfg.q_heads)])
            grows = np.concatenate([h * 2 * cfg.hd + cfg.hd + np.arange(cfg.hd) for h in range(cfg.q_heads)])
            krows = np.concatenate([h * cfg.hd + perm for h in range(cfg.kv_heads)])
            save_mat(p + "q", b + "attn_q.weight", qrows)
            save_mat(p + "qgate", b + "attn_q.weight", grows)
            save_mat(p + "k", b + "attn_k.weight", krows)
            save_mat(p + "v", b + "attn_v.weight")
            save_mat(p + "o", b + "attn_output.weight")
            vec(p + "q_norm.g", b + "attn_q_norm.weight", perm)
            vec(p + "k_norm.g", b + "attn_k_norm.weight", perm)
        else:
            save_mat(p + "qkv", b + "attn_qkv.weight")
            save_mat(p + "z", b + "attn_gate.weight")
            save_mat(p + "beta", b + "ssm_beta.weight")
            save_mat(p + "alpha", b + "ssm_alpha.weight")
            save_mat(p + "out", b + "ssm_out.weight")
            vec(p + "conv", b + "ssm_conv1d.weight")
            vec(p + "ssm_a", b + "ssm_a")
            vec(p + "dt", b + "ssm_dt.bias")
            vec(p + "ssm_norm.g", b + "ssm_norm.weight")
    assert g.tensors["token_embd.weight"].type == "Q4_K" and g.tensors["output.weight"].type == "Q6_K"
    raw = g.raw("token_embd.weight")
    qs, ms = [], []
    for s in range(0, raw.shape[0], 8192):
        q, m = gguf.planar_q4_k(np.asarray(raw[s:s + 8192]))
        qs.append(q)
        ms.append(m)
    save("embed.q", np.concatenate(qs))
    save("embed.m", np.concatenate(ms))
    save_mat("head", "output.weight")
    with open(os.path.join(out, "formats.json"), "w") as f:
        json.dump(formats, f, indent=0, sort_keys=True)
    with open(done, "w") as f:
        f.write(FOLD_VERSION)
    lock.close()
    return out


def load_weights() -> dict:
    """The fold's arrays (memory-mapped) + "formats" (matrix name -> format)."""
    d = fold_checkpoint()
    sd = {f[:-4]: np.load(os.path.join(d, f), mmap_mode="r") for f in os.listdir(d)
          if f.endswith(".npy") and not f.endswith(".tmp.npy")}
    sd["formats"] = json.load(open(os.path.join(d, "formats.json")))
    return sd


def _read_nocache(arr):
    """A memory-mapped .npy array read into a fresh host array through an uncached file descriptor (F_NOCACHE), else
    `arr` itself. 2026-12-18: copying 20 GB of weights out of memory maps filled the page cache next to the 20 GB of
    GPU copies on a 32 GB Mac; the kernel then compressed other processes' memory (desktop sluggish, pressure "warn").
    Read uncached, each array costs one transient host buffer, released after its GPU copy."""
    import fcntl
    path, off = getattr(arr, "filename", None), getattr(arr, "offset", None)
    if (path is None or off is None or not hasattr(fcntl, "F_NOCACHE") or not arr.flags.c_contiguous
            or os.path.getsize(path) - off != arr.nbytes):  # a whole-file map only (a view's offset is not its own)
        return arr
    out = np.empty(arr.shape, arr.dtype)
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        mv, done = memoryview(out.reshape(-1).view(np.uint8)), 0
        while done < out.nbytes:
            n = os.preadv(fd, [mv[done:]], off + done)
            if n <= 0:
                raise OSError(f"short read: {path}")
            done += n
    finally:
        os.close(fd)
    return out


def _consts(sd: dict):
    """One GPU copy per weight array, shared by every graph built over the same arrays (cached on the array)."""
    import lokinfer as lk
    cache: dict = {}

    def c(key):
        if key not in cache:
            arr = sd[key]
            t = getattr(arr, "_lk_dev_tensor", None)
            if t is None:
                t = lk.from_numpy(_read_nocache(arr), device="gpu")
                try:
                    arr._lk_dev_tensor = t
                except AttributeError:
                    pass
            cache[key] = t
        return cache[key]
    return c


VARIANTS = ("basic", "opt")


def runtime_options(target: str) -> dict:
    """Tuned runtime settings for a target ("mac-gpu"): models/qwen38/runtime_options.json."""
    import lokinfer as lk
    return lk.runtime_options("qwen38", target)


def build_generate(sd: dict, variant: str = "basic", options: dict | None = None, token_io: bool = False):
    """The forward graph fn(ids, pos, kv, conv, ssm) -> last-row logits f32[1, vocab] (host). E2E variants
    (models/qwen38/export_text.py, opt only): token_io = the text pipeline's decode step (ids i64[1] read on the GPU
    only: the previous step's output; -> i64[1], the argmax of the logits, ties to the first index like the prefill
    path's host argmax); options model.no_head = "1": a non-final prefill chunk (KV / state writes only, no LM head)."""
    import lokinfer as lk
    from lokinfer.graph import current_graph
    from lokinfer.ops._def import _as_value

    assert variant in VARIANTS, variant
    assert not token_io or variant == "opt", "token_io: the opt graph"
    options = dict(options or {})
    no_head = options.pop("model.no_head", "0") == "1"
    cfg = CFG
    F = lk.ops.f16_gpu
    c = _consts(sd)
    fmts = sd["formats"]
    T, P = (1 if token_io else lk.Sym("T")), lk.Sym("P")
    W = cfg.kv_heads * cfg.hd
    n_gdn = cfg.layers - cfg.n_attn
    C = cfg.conv_dim
    SR = cfg.hv * cfg.dv

    def view(x, dtype, shape, offset):
        g = current_graph()
        return g.view(_as_value(g, x), lk.MutableType(dtype, shape), offset)

    def w(name):  # a matrix dequantized for gemm: f16[K, N], per call (nohoist: 52 GB of f16 weights never fit)
        f = fmts[name]
        if f == "q5k":
            return F.dequant_q5k_f16_gpu(c(name + ".q"), c(name + ".h"), c(name + ".m"), transpose=True)
        if f == "q4k":
            return F.dequant_qk_f16_gpu("q4k", (c(name + ".q"), c(name + ".m")), transpose=True, nohoist=True)
        if f == "q6k":
            return F.dequant_qk_f16_gpu("q6k", (c(name + ".q"), c(name + ".h"), c(name + ".m")), transpose=True,
                                        nohoist=True)
        if f == "q80":
            return F.dequant_q80_f16_gpu(c(name + ".q"), c(name + ".s"), transpose=True, nohoist=True)
        assert f == "iq4", f
        return F.dequant_iq4_f16_gpu(c(name + ".q"), c(name + ".s"), transpose=True)

    def packed_ba(p):  # opt: one [beta | alpha] projection f16[T, 2 HV] (vLLM's in_proj_ba; 2026-12-18 L1: one GEMV
        # of N 96 instead of two of N 48 at decode); the rows concatenated once in host memory (2 x 0.25 MB per layer)
        if variant != "opt" or not fmts[p + "beta"] == fmts[p + "alpha"] == "q80":
            return None
        if p + "ba.q" not in sd:
            for e in (".q", ".s"):
                sd[p + "ba" + e] = np.concatenate([sd[p + "beta" + e], sd[p + "alpha" + e]])
            fmts[p + "ba"] = "q80"
        return p + "ba"

    def planes(name):
        f = fmts[name]
        return f, {"q4k": (".q", ".m"), "q5k": (".q", ".h", ".m"), "q6k": (".q", ".h", ".m"),
                   "q80": (".q", ".s")}.get(f, ())

    def mm(x, name):
        f, pl = planes(name)
        if variant == "opt" and f in ("q4k", "q5k", "q6k"):  # quantized GEMV / few-row / steel kernels, no dequant pass
            return F.gemm_qk_opt_f16_gpu(f, x, tuple(c(name + e) for e in pl))
        if variant == "opt" and f == "q80":
            return F.gemm_q80_opt_f16_gpu(x, c(name + ".q"), c(name + ".s"))
        if variant == "opt" and f == "iq4":  # M = 1: the IQ4 GEMV; 2-16: few-row MMA; 17+: steel tiles + IQ4 B loader
            return F.gemm_iq4_opt_f16_gpu(x, c(name + ".q"), c(name + ".s"))
        return F.gemm_f16_gpu(x, w(name))

    def mm_add(x, name, res):  # res + x @ w^T (the opt graph folds the residual add into the GEMM epilogue)
        f, pl = planes(name)
        if variant == "opt" and f in ("q4k", "q5k", "q6k"):
            return F.gemm_add_qk_opt_f16_gpu(f, x, tuple(c(name + e) for e in pl), res)
        if variant == "opt" and f == "q80":
            return F.gemm_add_q80_opt_f16_gpu(x, c(name + ".q"), c(name + ".s"), res)
        if variant == "opt" and f == "iq4":
            return F.gemm_add_iq4_opt_f16_gpu(x, c(name + ".q"), c(name + ".s"), res)
        return F.add_f16_gpu(res, mm(x, name))

    def fn(ids, pos, kv, conv, ssm):
        inv = c("rope.inv")
        h = F.embedding_qk_opt_f16_gpu("q4k", ids if token_io else lk.ops.to_gpu(ids), (c("embed.q"), c("embed.m")))
        ai = gi = 0
        for i in range(cfg.layers):
            p = f"layer.{i}."
            x = F.rmsnorm_q38_f16_gpu(h, c(p + "ln1.g"), cfg.eps)
            if cfg.is_attention(i):
                kc = view(kv, lk.f16, [P, W], (2 * ai) * P * W)
                vc = view(kv, lk.f16, [P, W], (2 * ai + 1) * P * W)
                ai += 1
                if variant == "opt":  # head norm + RoPE in one kernel (same values as the two ops with the opt norm)
                    q = F.rmsnorm_rope_q38_f16_gpu(mm(x, p + "q"), c(p + "q_norm.g"), pos, inv, cfg.eps)
                    k = F.rmsnorm_rope_q38_f16_gpu(mm(x, p + "k"), c(p + "k_norm.g"), pos, inv, cfg.eps)
                else:
                    q = F.rope_tab_f16_gpu(F.rmsnorm_q38_f16_gpu(mm(x, p + "q"), c(p + "q_norm.g"), cfg.eps), pos, inv)
                    k = F.rope_tab_f16_gpu(F.rmsnorm_q38_f16_gpu(mm(x, p + "k"), c(p + "k_norm.g"), cfg.eps), pos, inv)
                F.kv_write_f16_gpu(kc, vc, k, mm(x, p + "v"), pos)
                # opt: the key-split decode kernel (hd 256, G 6 variants; every row count until a G 6 prefill kernel)
                attn = F.attention_g4_dec_f16_gpu if variant == "opt" else F.attention_g4_f16_gpu
                att = attn(q, kc, vc, pos, q_heads=cfg.q_heads, kv_heads=cfg.kv_heads, window=0, scale=1.0 / 16.0)
                h = mm_add(F.sigmoid_mul_f16_gpu(att, mm(x, p + "qgate")), p + "o", h)
            else:
                # conv state f16[4, C] per layer: opt = the ring (input row q in slot q % 4, one T = 1 dispatch:
                # lk_q38_gdn_dec_r); basic = rows 0-2 as the linear history (slot 3 unused)
                cs = view(conv, lk.f16, [4 if variant == "opt" else 3, C], gi * 4 * C)
                ss = view(ssm, lk.f32, [SR, cfg.dk], gi * SR * cfg.dk)
                gi += 1
                if variant == "opt":  # conv -> v3 scan -> gated norm in one op (T = 1: one dispatch on the ring)
                    ba = packed_ba(p)
                    bb, aa = (mm(x, ba),) * 2 if ba else (mm(x, p + "beta"), mm(x, p + "alpha"))
                    gn = F.gdn_core_opt_f16_gpu(mm(x, p + "qkv"), c(p + "conv"), cs, bb, aa, c(p + "ssm_a"),
                                                c(p + "dt"), ss, mm(x, p + "z"), c(p + "ssm_norm.g"), pos, hk=cfg.hk,
                                                eps=cfg.eps)
                else:
                    y = F.gdn_conv_f16_gpu(mm(x, p + "qkv"), c(p + "conv"), cs, pos)
                    r = F.gdn_rec_f16_gpu(y, mm(x, p + "beta"), mm(x, p + "alpha"), c(p + "ssm_a"), c(p + "dt"), ss,
                                          pos, hk=cfg.hk)
                    gn = F.gdn_gated_norm_f16_gpu(r, mm(x, p + "z"), c(p + "ssm_norm.g"), cfg.eps)
                h = mm_add(gn, p + "out", h)
            x = F.rmsnorm_q38_f16_gpu(h, c(p + "ln2.g"), cfg.eps)
            m = F.silu_mul_f16_gpu(mm(x, p + "gate"), mm(x, p + "up"))
            h = mm_add(m, p + "down", h)
        if no_head:
            return h
        normed = F.rmsnorm_q38_f16_gpu(h, c("norm.g"), cfg.eps)
        assert fmts["head"] == "q6k"
        logits = F.lm_head_last_qk_opt_f16_gpu("q6k", normed, (c("head.q"), c("head.h"), c("head.m")))
        if token_io:
            return lk.ops.f16_gpu.argmax_f32_gpu(logits)
        return lk.ops.to_cpu(logits)

    return lk.compile(fn, input_types=[lk.TensorType(lk.i64, [T]), lk.TensorType(lk.i64, [1]),
                                       lk.MutableType(lk.f16, [cfg.n_attn, 2, P, W]),
                                       lk.MutableType(lk.f16, [n_gdn, 4, C]),
                                       lk.MutableType(lk.f32, [n_gdn, SR, cfg.dk])], options=options)


def state(capacity: int):
    """(kv, conv, ssm) zeroed GPU state for `capacity` positions (ssm: 48 x 3 MB f32)."""
    import lokinfer as lk
    cfg = CFG
    n_gdn = cfg.layers - cfg.n_attn
    kv = lk.from_numpy(np.zeros((cfg.n_attn, 2, capacity, cfg.kv_heads * cfg.hd), np.float16), device="gpu", copy=True)
    conv = lk.from_numpy(np.zeros((n_gdn, 4, cfg.conv_dim), np.float16), device="gpu", copy=True)
    ssm = lk.from_numpy(np.zeros((n_gdn, cfg.hv * cfg.dv, cfg.dk), np.float32), device="gpu", copy=True)
    return kv, conv, ssm


def forward_logits(gen, ids: np.ndarray, pos: int, st) -> np.ndarray:
    import lokinfer as lk
    return gen(lk.from_numpy(np.asarray(ids, np.int64)), lk.from_numpy(np.array([pos], np.int64)), *st).numpy()


def greedy(gen, ids: np.ndarray, max_new: int, st, chunk: int = PREFILL_CHUNK, eos=EOS) -> list[int]:
    ids = np.asarray(ids, np.int64)
    logits = None
    for s in range(0, len(ids), chunk):
        logits = forward_logits(gen, ids[s:s + chunk], s, st)
    toks, pos = [], len(ids)
    while True:
        tok = int(np.argmax(logits[-1]))
        toks.append(tok)
        if tok in eos or len(toks) >= max_new:
            return toks
        logits = forward_logits(gen, np.array([tok]), pos, st)
        pos += 1
