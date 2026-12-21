"""Gemma 4 26B-A4B QAT Q4_0 GGUF (mixture of experts) on lokinfer (docs/impl-notes/gemma4-26b-port-plan.md). Mac GPU.

    sd = load_weights()                         # the fold (memory-mapped .npy), built once from the GGUF
    gen = build_generate(sd, variant="basic")   # (ids i64[T], pos i64[1], kv_s, kv_g) -> f32[1, V] soft-capped logits
    kv = kv_cache(capacity)                     # (kv_s, kv_g) persistent GPU caches
    toks = greedy(gen, ids, max_new, kv)

The caller contract of the 31B port (models/gemma4/model.py): kv_s f16[25, 2, P, 8 * 256] (sliding layers), kv_g
f16[5, 2, P, 2 * 512] (global layers: K after k_norm + RoPE, V = rms(the raw k_proj rows)).

Basic variant (G26.7): the 31B basic graph at this model's shapes (every dense Q4_0 matrix through dequant_q40 +
gemm) plus, per layer, the MoE block next to the dense GeGLU MLP:

    m1 = rms(down(gelu_mul(gate(a), up(a))), post_ffn1)          a = rms(h, ln2)
    ids, wts = moe_router_g4(h, router.w, router.scale, router.pes, 8)   (on the residual h)
    x2 = rms(h, ln2b); e = gelu_mul(moe_gemm(x2, exps_gu, rows 0..703), moe_gemm(x2, exps_gu, rows 704..1407))
    m2 = rms(moe_wsum(moe_gemm(e, exps_dn), wts), post_ffn2)
    h = (h + rms(m1 + m2, post_ffn)) * layer_scalar
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from models.gemma4.model import _consts, forward_logits, greedy, rope_tables  # noqa: F401 (re-exported)

WEIGHTS_DIR = os.path.expanduser("~/.cache/lokinfer/gemma4moe/weights_26b_q4_0")
FOLD_VERSION = "1"
PREFILL_CHUNK = 1024


@dataclass(frozen=True)
class Config:
    layers: int = 30
    d: int = 2816
    ffn: int = 2112
    vocab: int = 262144
    q_heads: int = 16
    kv_s: int = 8       # sliding layers: 8 KV heads of 256
    hd_s: int = 256
    kv_g: int = 2       # global layers: 2 KV heads of 512 (no v_proj)
    hd_g: int = 512
    window: int = 1024
    eps: float = 1e-6
    softcap: float = 30.0
    theta_s: float = 1e4
    theta_g: float = 1e6
    rot_g: int = 64     # rotating frequency pairs of the global layers (partial_rotary_factor 0.25 of 512 / 2)
    experts: int = 128
    top_k: int = 8
    eff: int = 704      # expert GeGLU width

    def is_global(self, i: int) -> bool:
        return i % 6 == 5

    @property
    def n_global(self) -> int:
        return sum(self.is_global(i) for i in range(self.layers))


CFG = Config()


def fold_checkpoint() -> str:
    """The GGUF in lokinfer's layout (once; ~14.6 GB, lossless): every Q4_0 matrix planar (`.q` u8 [N, K / 2], `.s` f16
    [N, K / 32]) as the 31B fold; per layer qkv / qk, o, gateup, down (dense), exps_gu (the stacked experts' gate_up:
    128 x 1408 rows, expert e = rows 1408 e .. 1408 e + 1407, gate rows first), exps_dn (128 x 2816 rows); router.w f32
    [128, 2816], router.scale f32 [2816], router.pes f32 [128] (the per-expert scale); norms -> f16 (exact, checked);
    embed (the tied head); scalars f32 [30]; rope tables."""
    from models.gemma4moe import reference_gguf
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

    def save_mat(dst, names):
        qs, ds = [], []
        for n in names:
            assert g.tensors[n].type == "Q4_0", (n, g.tensors[n].type)
            raw = g.raw(n)
            for s in range(0, raw.shape[0], 8192):  # row slices: bounded temporaries
                q, d = gguf.split_q4_0(np.asarray(raw[s:s + 8192]))
                qs.append(gguf.pack_pairs(q))
                ds.append(d)
        save(dst + ".q", np.concatenate(qs))
        save(dst + ".s", np.concatenate(ds))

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
        save_mat(p + "exps_gu", [b + "ffn_gate_up_exps.weight"])
        save_mat(p + "exps_dn", [b + "ffn_down_exps.weight"])
        save(p + "router.w", g.f32(b + "ffn_gate_inp.weight"))
        save(p + "router.scale", g.f32(b + "ffn_gate_inp.scale"))
        save(p + "router.pes", g.f32(b + "ffn_down_exps.scale"))
        for src, dst in (("attn_norm", "ln1"), ("post_attention_norm", "post_attn"), ("ffn_norm", "ln2"),
                         ("post_ffw_norm", "post_ffn"), ("attn_q_norm", "q_norm"), ("attn_k_norm", "k_norm"),
                         ("post_ffw_norm_1", "post_ffn1"), ("post_ffw_norm_2", "post_ffn2"),
                         ("pre_ffw_norm_2", "ln2b")):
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


# basic: dequantize the dense matrices + the basic MoE ops (G26.7); opt: the 31B opt graph's kernels at this model's
# shapes (Q4_0 GEMV / GEMM, fused norms, decode / prefill attention) + the MoE block (G26.10)
VARIANTS = ("basic", "opt")


def runtime_options(target: str) -> dict:
    """Tuned runtime settings for a target ("mac-gpu"): models/gemma4moe/runtime_options.json."""
    import lokinfer as lk
    return lk.runtime_options("gemma4moe", target)


def build_generate(sd: dict, variant: str = "basic", options: dict | None = None):
    import lokinfer as lk
    from lokinfer.graph import current_graph
    from lokinfer.ops._def import _as_value

    assert variant in VARIANTS, variant
    if variant == "opt":
        return _build_opt(sd, options)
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
            m1 = F.rmsnorm_g4_f16_gpu(F.gemm_f16_gpu(m, w(p + "down")), c(p + "post_ffn1.g"), cfg.eps)
            m = F.rmsnorm_g4_f16_gpu(F.add_f16_gpu(m1, _moe_basic(F, c, cfg, h, p)), c(p + "post_ffn.g"), cfg.eps)
            h = F.scale_f16_gpu(F.add_f16_gpu(h, m), scalars[i])
        normed = F.rmsnorm_g4_f16_gpu(h, c("norm.g"), cfg.eps)
        table2 = F.dequant_q40_f16_gpu(c("embed.q"), c("embed.s"))  # again: the first is freed after the embedding
        return lk.ops.to_cpu(F.softcap_f32_gpu(F.lm_head_last_f16_gpu(normed, table2), cfg.softcap))

    return lk.compile(fn, input_types=[lk.TensorType(lk.i64, [T]), lk.TensorType(lk.i64, [1]),
                                       lk.MutableType(lk.f16, [cfg.layers - cfg.n_global, 2, P, Ws]),
                                       lk.MutableType(lk.f16, [cfg.n_global, 2, P, Wg])], options=options)


def _moe_basic(F, c, cfg, h, p, router=None):
    """The MoE block on the basic ops: (router on h, experts on rms(h, ln2b)) -> rms(sum, post_ffn2). router: the op
    computing (ids, wts) (default moe_router_g4_f32_gpu)."""
    ids, wts = (router or F.moe_router_g4_f32_gpu)(h, c(p + "router.w"), c(p + "router.scale"), c(p + "router.pes"),
                                       cfg.top_k, cfg.eps)
    x2 = F.rmsnorm_g4_f16_gpu(h, c(p + "ln2b.g"), cfg.eps)
    gu_q, gu_s = c(p + "exps_gu.q"), c(p + "exps_gu.s")
    e = F.gelu_tanh_mul_f16_gpu(F.moe_gemm_q40_f16_gpu(x2, gu_q, gu_s, ids, cfg.experts, 0, cfg.eff),
                                F.moe_gemm_q40_f16_gpu(x2, gu_q, gu_s, ids, cfg.experts, cfg.eff, cfg.eff))
    y = F.moe_gemm_q40_f16_gpu(e, c(p + "exps_dn.q"), c(p + "exps_dn.s"), ids, cfg.experts, 0, cfg.d)
    return F.rmsnorm_g4_f16_gpu(F.moe_wsum_f16_gpu(y, wts), c(p + "post_ffn2.g"), cfg.eps)


class _OptGen:
    """The opt variant's two graphs over one copy of the weights (_consts): `dec` (T = 1: the dense MLP fused into the
    experts' grids) and `pre` (any T); a call picks by the token count. `_exe` = the last-called graph's executable
    (profilers)."""

    def __init__(self, pre, dec):
        self.pre, self.dec, self._last = pre, dec, pre

    def __call__(self, ids, *rest):
        m = self.dec if self.dec is not None and ids.shape[0] == 1 else self.pre
        self._last = m
        return m(ids, *rest)

    @property
    def _exe(self):
        return self._last._exe


def _build_opt(sd: dict, options: dict | None):
    """model.dec_graph 1 (default): a T = 1 decode graph next to the general one (_OptGen); 0: one graph."""
    options = dict(options or {})
    dec = options.pop("model.dec_graph", "1") != "0"
    pre = _build_opt_graph(sd, options, decode=False)
    return _OptGen(pre, _build_opt_graph(sd, options, decode=True) if dec else None)


def _build_opt_graph(sd: dict, options: dict | None, decode: bool, token_io: bool = False, no_head: bool = False):
    """The 31B opt graph (models/gemma4/model.py _build_opt: model.next_norm 1, model.fuse_qkv 1) at this model's
    shapes, the dense MLP as there (gemm_geglu_q40_opt + gemm_q40_opt), the MoE block on the opt MoE ops (router, expert
    gate_up + GeGLU, expert down + weighted combine), then the layer tail in one kernel (moe_postnorm3_add_rms_g4:
    rms(d1, post_ffn1) + rms(d2, post_ffn2), postnorm with the layer scalar, the next ln1).
    decode (T = 1, G26.14): the post-attention norm writes both MLP inputs (moe_postnorm_add_rms2_g4), the dense
    gate_up rides in the experts' gate_up grid (moe_dense_gateup_geglu_q40) and the dense down in the experts' down /
    combine grid (moe_dense_down_combine_q40): 9 dispatches per layer instead of 12.
    E2E variants (models/gemma4moe/export_text.py): token_io (decode only) = the text pipeline's decode step (ids i64[1]
    read on the GPU only: the previous step's output; -> i64[1], the argmax of the soft-capped logits, ties to the first
    index like the prefill path's host argmax); no_head = a non-final prefill chunk (KV writes only, no LM head)."""
    import lokinfer as lk
    from lokinfer.graph import current_graph
    from lokinfer.ops._def import _as_value

    assert not token_io or decode, "token_io: the T = 1 decode graph"
    cfg = CFG
    F = lk.ops.f16_gpu
    c = _consts(sd)
    options = dict(options or {})
    T, P, R = lk.Sym("T"), lk.Sym("P"), lk.Sym("R")  # R: the sliding layers' ring rows (kv_cache_opt)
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
        y = F.rmsnorm_g4_f16_gpu(h, c("layer.0.ln1.g"), cfg.eps)
        for i in range(cfg.layers):
            p = f"layer.{i}."
            gl = cfg.is_global(i)
            kvh = cfg.kv_g if gl else cfg.kv_s
            if gl:
                kc, vc = cache_view(kv_g, gi, 0, Wg, P), cache_view(kv_g, gi, 1, Wg, P)
                gi += 1
            else:
                kc, vc = cache_view(kv_s, si, 0, Ws, R), cache_view(kv_s, si, 1, Ws, R)
                si += 1
            inv = inv_g if gl else inv_s
            qkv = F.gemm_q40_opt_f16_gpu(y, *qw(p + ("qk" if gl else "qkv")))
            q = F.qkv_norm_rope_kv_g4_f16_gpu(qkv, c(p + "q_norm.g"), c(p + "k_norm.g"), inv, pos, kc, vc,
                                              q_heads=cfg.q_heads, kv_heads=kvh, eps=cfg.eps, ring=not gl,
                                              skip_t1=True)
            att = F.attention_qkv_g4_dec_f16_gpu(q, kc, vc, pos, qkv, c(p + "q_norm.g"), c(p + "k_norm.g"), inv,
                                                 q_heads=cfg.q_heads, kv_heads=kvh, window=0 if gl else cfg.window,
                                                 ring=not gl, scale=1.0, eps=cfg.eps)
            o = F.gemm_q40_opt_f16_gpu(att, *qw(p + "o"))
            if decode:
                h, y2, x2 = F.moe_postnorm_add_rms2_g4_f16_gpu(o, c(p + "post_attn.g"), h, c(p + "ln2.g"),
                                                               c(p + "ln2b.g"), cfg.eps)
                ids, wts = F.moe_router_opt_g4_f32_gpu(h, c(p + "router.w"), c(p + "router.scale"),
                                                       c(p + "router.pes"), cfg.top_k, cfg.eps)
                m, e = F.moe_dense_gateup_geglu_q40_f16_gpu(y2, x2, c(p + "exps_gu.q"), c(p + "exps_gu.s"), ids,
                                                            *qw(p + "gateup"), cfg.experts)
                d2, d1 = F.moe_dense_down_combine_q40_f16_gpu(e, c(p + "exps_dn.q"), c(p + "exps_dn.s"), ids, wts, m,
                                                              *qw(p + "down"), cfg.experts)
                nxt = c(f"layer.{i + 1}.ln1.g") if i + 1 < cfg.layers else c("norm.g")
                h, y = F.moe_postnorm3_add_rms_g4_f16_gpu(d1, c(p + "post_ffn1.g"), d2, c(p + "post_ffn2.g"),
                                                          c(p + "post_ffn.g"), h, nxt, cfg.eps, scalars[i])
                continue
            h, y2 = F.postnorm_add_rms_g4_f16_gpu(o, c(p + "post_attn.g"), h, c(p + "ln2.g"), cfg.eps)
            m = F.gemm_geglu_q40_opt_f16_gpu(y2, *qw(p + "gateup"))
            d1 = F.gemm_q40_opt_f16_gpu(m, *qw(p + "down"))
            ids, wts = F.moe_router_opt_g4_f32_gpu(h, c(p + "router.w"), c(p + "router.scale"), c(p + "router.pes"),
                                                   cfg.top_k, cfg.eps)
            x2 = F.rmsnorm_g4_f16_gpu(h, c(p + "ln2b.g"), cfg.eps)
            d2 = F.moe_experts_q40_f16_gpu(x2, c(p + "exps_gu.q"), c(p + "exps_gu.s"), c(p + "exps_dn.q"),
                                           c(p + "exps_dn.s"), ids, wts, cfg.experts)
            nxt = c(f"layer.{i + 1}.ln1.g") if i + 1 < cfg.layers else c("norm.g")
            h, y = F.moe_postnorm3_add_rms_g4_f16_gpu(d1, c(p + "post_ffn1.g"), d2, c(p + "post_ffn2.g"),
                                                      c(p + "post_ffn.g"), h, nxt, cfg.eps, scalars[i])
        if no_head:
            return h
        logits = F.softcap_f32_gpu(F.lm_head_last_q40_opt_f16_gpu(y, *qw("embed")), cfg.softcap)
        if token_io:
            return lk.ops.f16_gpu.argmax_f32_gpu(logits)
        return lk.ops.to_cpu(logits)

    return lk.compile(fn, input_types=[lk.TensorType(lk.i64, [1 if decode else T]), lk.TensorType(lk.i64, [1]),
                                       lk.MutableType(lk.f16, [cfg.layers - cfg.n_global, 2, R, Ws]),
                                       lk.MutableType(lk.f16, [cfg.n_global, 2, P, Wg])], options=options)


def build_decode_batch(sd: dict, batch: int = 2, options: dict | None = None):
    """The token-io decode step of `batch` conversations as one forward (lokinfer-server S6, as the Llama one in
    models/llama3/model.py build_decode_batch). Inputs: id_0..id_{B-1} i64[1] (each the previous step's output, read on
    the GPU), pos_0..pos_{B-1} i64[1], then per conversation its (kv_s ring, kv_g) caches, written in place ->
    tok_0..tok_{B-1} i64[1]. The decode graph's ops on the B rows at once (the Q4_0 projections, the MoE block with
    its fused dense MLP: each dense weight read once per step; the experts of each row), the attention per row on its
    own caches (the T = 1 fused kernel), the LM head per row (lm_head_last on that row: the same f32 logits, softcap and
    argmax as the 1-row graph). Not batch-invariant: the few-row Q4_0 GEMM and the MoE kernels at T = 2 sum in another
    order than the 1-row GEMV (a greedy stream may split from the same request alone at a near-tie; GEMVs per row for
    the projections did not change that and were slower: the MoE grids differ too)."""
    import lokinfer as lk
    from lokinfer.graph import current_graph
    from lokinfer.ops._def import _as_value

    cfg = CFG
    F = lk.ops.f16_gpu
    c = _consts(sd)
    options = dict(options or {})
    options.pop("model.dec_graph", None)
    B, P, R = batch, lk.Sym("P"), lk.Sym("R")
    Ws, Wg = cfg.kv_s * cfg.hd_s, cfg.kv_g * cfg.hd_g
    scalars = [float(v) for v in np.asarray(sd["scalars"])]

    def gv(x, type_, off):
        g = current_graph()
        return g.view(_as_value(g, x), type_, off)

    def cache_view(kv, layer, which, w, rows):
        return gv(kv, lk.MutableType(lk.f16, [rows, w]), (2 * layer + which) * rows * w)

    def row(x, r, width):  # row r of an f16[B, width] activation (a view)
        return gv(x, lk.TensorType(lk.f16, [1, width]), r * width)

    def stack(rows, width):  # B rows f16[1, width] -> f16[B, width] (concat along columns = the same bytes)
        x = rows[0]
        for r in rows[1:]:
            x = F.concat_cols_f16_gpu(x, r)
        return gv(x, lk.TensorType(lk.f16, [B, width]), 0) if B > 1 else x

    def qw(name):
        return c(name + ".q"), c(name + ".s")

    def fn(*args):
        ids, pos, kvs = args[:B], args[B:2 * B], args[2 * B:]
        kv_s, kv_g = kvs[0::2], kvs[1::2]
        inv_s, inv_g = c("rope.inv_s"), c("rope.inv_g")
        scale = float(np.float32(math.sqrt(cfg.d)))
        h = stack([F.embedding_q40_scaled_f16_gpu(ids[r], *qw("embed"), scale) for r in range(B)], cfg.d)
        si = gi = 0
        y = F.rmsnorm_g4_f16_gpu(h, c("layer.0.ln1.g"), cfg.eps)
        for i in range(cfg.layers):
            p = f"layer.{i}."
            gl = cfg.is_global(i)
            kvh = cfg.kv_g if gl else cfg.kv_s
            inv = inv_g if gl else inv_s
            qkvw = cfg.q_heads * (cfg.hd_g if gl else cfg.hd_s) + (Wg if gl else 2 * Ws)
            qkv = F.gemm_q40_opt_f16_gpu(y, *qw(p + ("qk" if gl else "qkv")))
            qwid = cfg.q_heads * (cfg.hd_g if gl else cfg.hd_s)
            atts = []
            for r in range(B):
                if gl:
                    kc, vc = cache_view(kv_g[r], gi, 0, Wg, P), cache_view(kv_g[r], gi, 1, Wg, P)
                else:
                    kc, vc = cache_view(kv_s[r], si, 0, Ws, R), cache_view(kv_s[r], si, 1, Ws, R)
                x = row(qkv, r, qkvw)
                q = F.qkv_norm_rope_kv_g4_f16_gpu(x, c(p + "q_norm.g"), c(p + "k_norm.g"), inv, pos[r], kc, vc,
                                                  q_heads=cfg.q_heads, kv_heads=kvh, eps=cfg.eps, ring=not gl,
                                                  skip_t1=True)
                atts.append(F.attention_qkv_g4_dec_f16_gpu(q, kc, vc, pos[r], x, c(p + "q_norm.g"),
                                                           c(p + "k_norm.g"), inv, q_heads=cfg.q_heads, kv_heads=kvh,
                                                           window=0 if gl else cfg.window, ring=not gl, scale=1.0,
                                                           eps=cfg.eps))
            if gl:
                gi += 1
            else:
                si += 1
            o = F.gemm_q40_opt_f16_gpu(stack(atts, qwid), *qw(p + "o"))
            h, y2, x2 = F.moe_postnorm_add_rms2_g4_f16_gpu(o, c(p + "post_attn.g"), h, c(p + "ln2.g"),
                                                           c(p + "ln2b.g"), cfg.eps)
            eids, wts = F.moe_router_opt_g4_f32_gpu(h, c(p + "router.w"), c(p + "router.scale"),
                                                    c(p + "router.pes"), cfg.top_k, cfg.eps)
            m, e = F.moe_dense_gateup_geglu_q40_f16_gpu(y2, x2, c(p + "exps_gu.q"), c(p + "exps_gu.s"), eids,
                                                        *qw(p + "gateup"), cfg.experts)
            d2, d1 = F.moe_dense_down_combine_q40_f16_gpu(e, c(p + "exps_dn.q"), c(p + "exps_dn.s"), eids, wts, m,
                                                          *qw(p + "down"), cfg.experts)
            nxt = c(f"layer.{i + 1}.ln1.g") if i + 1 < cfg.layers else c("norm.g")
            h, y = F.moe_postnorm3_add_rms_g4_f16_gpu(d1, c(p + "post_ffn1.g"), d2, c(p + "post_ffn2.g"),
                                                      c(p + "post_ffn.g"), h, nxt, cfg.eps, scalars[i])
        return tuple(F.argmax_f32_gpu(F.softcap_f32_gpu(F.lm_head_last_q40_opt_f16_gpu(row(y, r, cfg.d), *qw("embed")),
                                                        cfg.softcap)) for r in range(B))

    types = [lk.TensorType(lk.i64, [1])] * (2 * B)
    for _ in range(B):
        types += [lk.MutableType(lk.f16, [cfg.layers - cfg.n_global, 2, R, Ws]),
                  lk.MutableType(lk.f16, [cfg.n_global, 2, P, Wg])]
    return lk.compile(fn, input_types=types, options=options)


RING = 2048  # sliding layers' ring rows: window 1024 + a prefill chunk of up to 1024 rows


def kv_cache(capacity: int, variant: str = "basic"):
    """(kv_s, kv_g) zeroed GPU caches for `capacity` positions (opt: the sliding layers' cache is a ring of
    min(capacity, RING) rows)."""
    import lokinfer as lk
    cfg = CFG
    rows = min(capacity, RING) if variant == "opt" else capacity
    kv_s = lk.from_numpy(np.zeros((cfg.layers - cfg.n_global, 2, rows, cfg.kv_s * cfg.hd_s), np.float16),
                         device="gpu", copy=True)
    kv_g = lk.from_numpy(np.zeros((cfg.n_global, 2, capacity, cfg.kv_g * cfg.hd_g), np.float16), device="gpu",
                         copy=True)
    return kv_s, kv_g
