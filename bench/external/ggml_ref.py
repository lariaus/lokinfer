"""llama.cpp's own kernels as a Level 1 reference (G26X.3, 2026-12-19): ggml graphs built through the C API (ctypes)
and run on llama.cpp's Metal backend INSIDE the race process, so bench/external/ab_gpu_time.py times them exactly like
its MLX side (alternating blocks, the reference's GPU time from the Metal System Trace intervals of this process).

Why: llama.cpp is the fastest reference on this model's E2E decode (and the forward pass), and its kernels had never
been raced one by one. Its `test-backend-ops perf` reports CPU wall time per graph with the weights reused from cache,
which is not comparable to a real decode; nothing in its Metal backend reports per-op GPU time.

Each builder mirrors llama.cpp's model graph for the op (src/models/gemma4.cpp, llm_graph_context::build_moe_ffn /
build_ffn / build_norm of the pinned checkout): the same ggml ops in the same order, so its Metal backend applies the
same fusions (rms_norm + mul, the fused MoE routing / expert sum of #28948, mul_mat_id_ext with the per-expert scale).
Activations are f32 as in llama.cpp; weights Q4_0 blocks (random nibbles, scale d ~ N(0, 0.02)), routers f32 as in the
GGUF. Chains: a link's output is the next link's input; NW weight copies rotated over the links (DRAM reads).

Library: LLAMACPP_LIB (default ~/i/lokinfer-baselines/llama.cpp-master/build/bin). Never linked into lokinfer: this is
a benchmark-only reference, loaded by the race script.
"""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path

import numpy as np

LIB = Path(os.environ.get("LLAMACPP_LIB", str(Path.home() / "i/lokinfer-baselines/llama.cpp-master/build/bin")))
F32, F16, Q4_0, I32, I64 = 0, 1, 2, 26, 27
ROPE_NEOX = 2
P = ct.c_void_p
C_I64 = ct.c_int64


class _InitParams(ct.Structure):
    _fields_ = [("mem_size", ct.c_size_t), ("mem_buffer", P), ("no_alloc", ct.c_bool)]


_g = None


def lib():
    """The ggml libraries (base + metal + the umbrella), with the signatures used here."""
    global _g
    if _g is not None:
        return _g
    for name in ("libggml-base.dylib", "libggml-blas.dylib", "libggml-metal.dylib", "libggml.dylib"):
        p = LIB / name
        if p.exists():
            ct.CDLL(str(p), mode=ct.RTLD_GLOBAL)
    g = ct.CDLL(str(LIB / "libggml.dylib"), mode=ct.RTLD_GLOBAL)
    mt = ct.CDLL(str(LIB / "libggml-metal.dylib"), mode=ct.RTLD_GLOBAL)
    sig = {
        "ggml_init": (P, [_InitParams]),
        "ggml_free": (None, [P]),
        "ggml_new_tensor_1d": (P, [P, ct.c_int, C_I64]),
        "ggml_new_tensor_2d": (P, [P, ct.c_int, C_I64, C_I64]),
        "ggml_new_tensor_3d": (P, [P, ct.c_int, C_I64, C_I64, C_I64]),
        "ggml_rms_norm": (P, [P, P, ct.c_float]),
        "ggml_scale": (P, [P, P, ct.c_float]),
        "ggml_mul": (P, [P, P, P]),
        "ggml_add": (P, [P, P, P]),
        "ggml_div": (P, [P, P, P]),
        "ggml_clamp": (P, [P, P, ct.c_float, ct.c_float]),
        "ggml_mul_mat": (P, [P, P, P]),
        "ggml_mul_mat_id_ext": (P, [P, P, P, P, P, P]),
        "ggml_soft_max": (P, [P, P]),
        "ggml_argsort_top_k": (P, [P, P, ct.c_int]),
        "ggml_get_rows": (P, [P, P, P]),
        "ggml_sum_rows": (P, [P, P]),
        "ggml_reshape_2d": (P, [P, P, C_I64, C_I64]),
        "ggml_reshape_3d": (P, [P, P, C_I64, C_I64, C_I64]),
        "ggml_view_2d": (P, [P, P, C_I64, C_I64, ct.c_size_t, ct.c_size_t]),
        "ggml_view_3d": (P, [P, P, C_I64, C_I64, C_I64, ct.c_size_t, ct.c_size_t, ct.c_size_t]),
        "ggml_geglu_split": (P, [P, P, P]),
        "ggml_cont": (P, [P, P]),
        "ggml_tanh": (P, [P, P]),
        "ggml_argmax": (P, [P, P]),
        "ggml_new_tensor_4d": (P, [P, ct.c_int, C_I64, C_I64, C_I64, C_I64]),
        "ggml_view_1d": (P, [P, P, C_I64, ct.c_size_t]),
        "ggml_permute": (P, [P, P, ct.c_int, ct.c_int, ct.c_int, ct.c_int]),
        "ggml_rope_ext": (P, [P, P, P, P, ct.c_int, ct.c_int, ct.c_int, ct.c_float, ct.c_float, ct.c_float,
                              ct.c_float, ct.c_float, ct.c_float]),
        "ggml_set_rows": (P, [P, P, P, P]),
        "ggml_flash_attn_ext": (P, [P, P, P, P, P, ct.c_float, ct.c_float, ct.c_float]),
        "ggml_prec_set_acc": (ct.c_bool, [P, ct.c_int]),
        "ggml_concat": (P, [P, P, P, ct.c_int]),
        "ggml_new_graph_custom": (P, [P, ct.c_size_t, ct.c_bool]),
        "ggml_build_forward_expand": (None, [P, P]),
        "ggml_tensor_overhead": (ct.c_size_t, []),
        "ggml_graph_overhead_custom": (ct.c_size_t, [ct.c_size_t, ct.c_bool]),
        "ggml_backend_alloc_ctx_tensors": (P, [P, P]),
        "ggml_backend_tensor_set": (None, [P, P, ct.c_size_t, ct.c_size_t]),
        "ggml_backend_graph_compute": (ct.c_int, [P, P]),
        "ggml_backend_get_default_buffer_type": (P, [P]),
        "ggml_gallocr_new": (P, [P]),
        "ggml_gallocr_alloc_graph": (ct.c_bool, [P, P]),
        "ggml_nbytes": (ct.c_size_t, [P]),
        "ggml_backend_buffer_free": (None, [P]),
        "ggml_gallocr_free": (None, [P]),
        "ggml_backend_free": (None, [P]),
    }
    for n, (res, args) in sig.items():
        f = getattr(g, n)
        f.restype, f.argtypes = res, args
    mt.ggml_backend_metal_init.restype = P
    mt.ggml_backend_metal_init.argtypes = []
    g._backend = mt.ggml_backend_metal_init()
    assert g._backend, "ggml Metal backend init failed"
    _g = g
    import atexit
    atexit.register(_free_all)  # ggml's Metal device asserts at exit if buffers are still resident
    return g


_graphs = []


def _free_all():
    g = _g
    for G in _graphs:
        if getattr(G, "galloc", None):
            g.ggml_gallocr_free(G.galloc)
        if getattr(G, "wbuf", None):
            g.ggml_backend_buffer_free(G.wbuf)
        g.ggml_free(G.cctx)
        g.ggml_free(G.wctx)
    _graphs.clear()
    g.ggml_backend_free(g._backend)


def q40_blocks(rows: int, k: int, rng) -> np.ndarray:
    """rows x k Q4_0 values as ggml block_q4_0 bytes (2-byte f16 scale + 16 bytes of nibbles per 32 values)."""
    nb = rows * k // 32
    out = np.empty((nb, 18), np.uint8)
    d = (np.abs(rng.standard_normal(nb)) * 0.02 / np.sqrt(k / 64) + 1e-4).astype(np.float16)
    out[:, :2] = d.view(np.uint8).reshape(nb, 2)
    out[:, 2:] = rng.integers(0, 256, size=(nb, 16), dtype=np.uint8)
    return out


class Graph:
    """One weight context (allocated on the Metal backend, filled once) + one compute graph; run() = compute + sync."""

    def __init__(self, n_tensors: int = 4096, graph_size: int = 16384):
        g = lib()
        self.g = g
        self.wctx = g.ggml_init(_InitParams(n_tensors * g.ggml_tensor_overhead(), None, True))
        self.cctx = g.ggml_init(_InitParams(graph_size * g.ggml_tensor_overhead()
                                            + g.ggml_graph_overhead_custom(graph_size, False), None, True))
        self.gs = graph_size
        self.gf = g.ggml_new_graph_custom(self.cctx, graph_size, False)  # nodes appended in llama.cpp's order
        self._data = []  # (tensor, numpy array) to upload after allocation
        _graphs.append(self)

    def expand(self, t):
        """ggml_build_forward_expand at the same points as llama.cpp's graph code (its Metal fusions match node runs)."""
        self.g.ggml_build_forward_expand(self.gf, t)
        return t

    def weight(self, typ: int, ne: tuple, data: np.ndarray):
        g = self.g
        f = {1: g.ggml_new_tensor_1d, 2: g.ggml_new_tensor_2d, 3: g.ggml_new_tensor_3d, 4: g.ggml_new_tensor_4d}[len(ne)]
        t = f(self.wctx, typ, *ne)
        self._data.append((t, np.ascontiguousarray(data)))
        return t

    def build(self, out):
        """Allocate weights, upload them, build + allocate the graph ending at `out`."""
        g = self.g
        self.wbuf = g.ggml_backend_alloc_ctx_tensors(self.wctx, g._backend)
        assert self.wbuf, "weight allocation failed"
        for t, a in self._data:
            assert g.ggml_nbytes(t) == a.nbytes, (g.ggml_nbytes(t), a.nbytes)
            g.ggml_backend_tensor_set(t, a.ctypes.data, 0, a.nbytes)
        self._data = []
        g.ggml_build_forward_expand(self.gf, out)
        self.galloc = g.ggml_gallocr_new(g.ggml_backend_get_default_buffer_type(g._backend))
        assert g.ggml_gallocr_alloc_graph(self.galloc, self.gf), "graph allocation failed"
        return self

    def run(self):
        assert self.g.ggml_backend_graph_compute(self.g._backend, self.gf) == 0


def rms_mul(G: Graph, x, w, eps: float):
    """llama.cpp build_norm(LLM_NORM_RMS): rms_norm then mul by the gain (fused by its Metal backend)."""
    return G.g.ggml_mul(G.cctx, G.g.ggml_rms_norm(G.cctx, x, eps), w)


def moe_block(G: Graph, h, W, D: int, E: int, K: int, F_: int, m: int, eps: float):
    """llama.cpp gemma4.cpp MoE branch on attn_out = h [D, m] f32 -> moe_out [D, m] (before ffn_post_norm_2):
    router (rms_norm, scale 1/sqrt(D), mul gate_inp.scale, mul_mat f32 gate_inp), cur_moe = build_norm(h,
    pre_ffw_norm_2), build_moe_ffn(GELU, norm_w, softmax gating, merged gate_up_exps, down_exps.scale)."""
    g, c = G.g, G.cctx
    gate_inp, gate_inp_s, pre2, gate_up, down, down_s = W
    tmp = g.ggml_scale(c, g.ggml_rms_norm(c, h, eps), 1.0 / float(np.sqrt(D)))
    tmp = g.ggml_mul(c, tmp, gate_inp_s)
    logits = g.ggml_mul_mat(c, gate_inp, tmp)                         # [E, m]
    cur = rms_mul(G, h, pre2, eps)                                     # [D, m]
    probs = g.ggml_soft_max(c, logits)                                 # [E, m]
    sel = g.ggml_argsort_top_k(c, probs, K)                            # [K, m] i32
    probs3 = g.ggml_reshape_3d(c, probs, 1, E, m)
    wts = g.ggml_get_rows(c, probs3, sel)                              # [1, K, m]
    wts = g.ggml_reshape_2d(c, wts, K, m)
    wsum = g.ggml_clamp(c, g.ggml_sum_rows(c, wts), 6.103515625e-5, float("inf"))
    wts = G.expand(g.ggml_reshape_3d(c, g.ggml_div(c, wts, wsum), 1, K, m))  # build_moe_ffn expands weights,
    G.expand(cur)                                                             # then cur, before the experts
    cur = g.ggml_reshape_3d(c, cur, D, 1, m)
    gu = g.ggml_mul_mat_id_ext(c, gate_up, cur, sel, None, None)       # [2F, K, m]
    nb1, nb2 = 2 * F_ * 4, 2 * F_ * 4 * K
    gate = g.ggml_view_3d(c, gu, F_, K, m, nb1, nb2, 0)
    up = g.ggml_view_3d(c, gu, F_, K, m, nb1, nb2, F_ * 4)
    a = g.ggml_geglu_split(c, gate, up)                                # [F, K, m]
    ex = g.ggml_mul_mat_id_ext(c, down, a, sel, down_s, None)          # [D, K, m]
    ex = G.expand(g.ggml_mul(c, ex, wts))
    views = [G.expand(g.ggml_view_2d(c, ex, D, m, D * 4 * K, i * D * 4)) for i in range(K)]
    out = views[0]
    for v in views[1:]:
        out = G.expand(g.ggml_add(c, out, v))
    return out


def moe_weights(G: Graph, D: int, E: int, F_: int, rng):
    gate_inp = G.weight(F32, (D, E), (rng.standard_normal((E, D)) * 0.02).astype(np.float32))
    gate_inp_s = G.weight(F32, (D,), (1 + 0.1 * rng.standard_normal(D)).astype(np.float32))
    pre2 = G.weight(F32, (D,), (1 + 0.1 * rng.standard_normal(D)).astype(np.float32))
    gate_up = G.weight(Q4_0, (D, 2 * F_, E), q40_blocks(E * 2 * F_, D, rng))
    down = G.weight(Q4_0, (F_, D, E), q40_blocks(E * D, F_, rng))
    down_s = G.weight(F32, (E,), (1 + 0.02 * rng.standard_normal(E)).astype(np.float32))
    return gate_inp, gate_inp_s, pre2, gate_up, down, down_s


def make_moe(m: int, chain: int, nw: int, D: int, E: int = 128, K: int = 8, F_: int = 704, eps: float = 1e-6):
    """CASE moe: chain links of the MoE block on h [D, m] f32; returns run()."""
    rng = np.random.default_rng(m)
    G = Graph()
    Ws = [moe_weights(G, D, E, F_, rng) for _ in range(nw)]
    h = G.weight(F32, (D, m), (rng.standard_normal((m, D)) * 2).astype(np.float32))
    x = h
    for j in range(chain):
        x = moe_block(G, x, Ws[j % nw], D, E, K, F_, m, eps)
    G.build(x)
    return G.run


def make_moex(m: int, chain: int, nw: int, D: int, ids: np.ndarray, wts: np.ndarray, E: int = 128, K: int = 8,
              F_: int = 704):
    """CASE moex: the routed experts only (gate_up mul_mat_id -> geglu_split -> down mul_mat_id with down_s -> * weights
    -> sum of the K views, as moe_block) on FIXED routing: link j uses ids[j % L] [m, K] / wts[j % L] (a real model's
    per-layer routing), so the skew (few hot experts) is the model's, not uniform random. x [D, m] f32 chains."""
    rng = np.random.default_rng(m + 11)
    G = Graph()
    g, c = G.g, G.cctx
    Ws = [moe_weights(G, D, E, F_, rng) for _ in range(nw)]
    L = ids.shape[0]
    sels = [G.weight(I32, (K, m), ids[l].astype(np.int32)) for l in range(L)]
    wls = [G.weight(F32, (1, K, m), wts[l].astype(np.float32)) for l in range(L)]
    x = G.weight(F32, (D, m), (rng.standard_normal((m, D)) * 0.5).astype(np.float32))
    for j in range(chain):
        _, _, _, gate_up, down, down_s = Ws[j % nw]
        sel, wl = sels[j % L], wls[j % L]
        cur = g.ggml_reshape_3d(c, x, D, 1, m)
        gu = g.ggml_mul_mat_id_ext(c, gate_up, cur, sel, None, None)
        nb1, nb2 = 2 * F_ * 4, 2 * F_ * 4 * K
        a = g.ggml_geglu_split(c, g.ggml_view_3d(c, gu, F_, K, m, nb1, nb2, 0),
                               g.ggml_view_3d(c, gu, F_, K, m, nb1, nb2, F_ * 4))
        ex = G.expand(g.ggml_mul(c, g.ggml_mul_mat_id_ext(c, down, a, sel, down_s, None), wl))
        views = [G.expand(g.ggml_view_2d(c, ex, D, m, D * 4 * K, i * D * 4)) for i in range(K)]
        out = views[0]
        for v in views[1:]:
            out = G.expand(g.ggml_add(c, out, v))
        x = out
    G.build(x)
    return G.run


def make_dense(case: str, m: int, chain: int, D: int, FF: int, qh: int, kvs: int, kvg: int, eps: float = 1e-6):
    """The MODEL=gemma4 / gemma4moe projection cases in llama.cpp's graph (src/models/gemma4.cpp; this GGUF has separate
    attn_q / attn_k / attn_v and ffn_gate / ffn_up, k_eq_v global layers have no attn_v):
      q / qg / qkv / qkg: build_norm(x, attn_norm) -> mul_mat per projection (side outputs computed, next x = a view of
          the first m * D values of q);
      oq / og: o = mul_mat(wo, x); hh = add(build_norm(o, post_norm), res); next = mul_mat(wq, build_norm(hh, attn_norm));
      mlp: build_norm -> build_ffn(up, gate, down, GELU, PAR): up = mm, gate = mm, geglu_split(gate, up), down = mm;
      head: build_norm(last row, output_norm) -> mul_mat(token_embd) -> scale(1/30), tanh, scale(30) (llama.cpp keeps
          only the output rows before the final norm; the logits go to the CPU sampler).
    Weights: NW Q4_0 copies per matrix (>= 256 MB each family, as the MLX side), rotated over the links."""
    rng = np.random.default_rng(m)
    G = Graph()
    g, c = G.g, G.cctx
    qs, ks, qg, kg = qh * 256, kvs * 256, qh * 512, kvg * 512
    mats = {"q": (qs, D), "k": (ks, D), "v": (ks, D), "qg": (qg, D), "kg": (kg, D), "o": (D, qs), "og": (D, qg),
            "gate": (FF, D), "up": (FF, D), "down": (D, FF), "head": (262144, D)}
    ops = {"q": ["q"], "qg": ["qg"], "qkv": ["q", "k", "v"], "qkg": ["qg", "kg"], "oq": ["o", "q"], "og": ["og", "qg"],
           "mlp": ["up", "gate", "down"], "head": ["head"]}[case]

    def nw(name):
        n, k = mats[name]
        return 1 if name == "head" else max(1, min(chain, int(np.ceil(256e6 / (n * k * 0.5625)))))
    W = {nm: [G.weight(Q4_0, (mats[nm][1], mats[nm][0]), q40_blocks(mats[nm][0], mats[nm][1], rng))
              for _ in range(nw(nm))] for nm in ops}
    gain = G.weight(F32, (D,), (1 + 0.1 * rng.standard_normal(D)).astype(np.float32))
    k_in = mats[ops[0]][1]
    x = G.weight(F32, (k_in, m), (rng.standard_normal((m, k_in)) * 0.5).astype(np.float32))
    res = G.weight(F32, (D, m), (rng.standard_normal((m, D)) * 2).astype(np.float32))
    view = lambda t, k: g.ggml_view_2d(c, t, k, m, k * 4, 0)  # first m * k values of a contiguous [*, m] f32 output
    for j in range(chain):
        w = {nm: W[nm][j % len(W[nm])] for nm in W}
        if case in ("q", "qg", "qkv", "qkg"):
            h = rms_mul(G, x, gain, eps)
            outs = [g.ggml_mul_mat(c, w[nm], h) for nm in ops]
            for o in outs[1:]:
                G.expand(o)
            x = view(G.expand(outs[0]), D)
        elif case in ("oq", "og"):
            y = g.ggml_mul_mat(c, w[ops[0]], x)
            hh = G.expand(g.ggml_add(c, rms_mul(G, y, gain, eps), res))
            x = view(G.expand(g.ggml_mul_mat(c, w[ops[1]], rms_mul(G, hh, gain, eps))), k_in)
        elif case == "mlp":
            h = rms_mul(G, x, gain, eps)
            up = g.ggml_mul_mat(c, w["up"], h)
            gate = g.ggml_mul_mat(c, w["gate"], h)
            x = G.expand(g.ggml_mul_mat(c, w["down"], g.ggml_geglu_split(c, gate, up)))
        else:  # head on the last row; repeats (its input does not depend on its output)
            last = g.ggml_view_2d(c, x, D, 1, D * 4, (m - 1) * D * 4)
            lg = g.ggml_mul_mat(c, w["head"], rms_mul(G, last, gain, eps))
            G.expand(g.ggml_scale(c, g.ggml_tanh(c, g.ggml_scale(c, lg, 1.0 / 30.0)), 30.0))
    G.build(x)
    return G.run


def make_attn(sliding: bool, t: int, pos: int, chain: int, qh: int = 16, hkv: int = 8, hd: int = 256,
              eps: float = 1e-6, window: int = 1024):
    """llama.cpp gemma4.cpp attention of one layer on a qkv row block x [cw, t] f32 (cw = q | k | v; global layers have
    no v projection: V = rms_norm(K before its norm)) -> [the attention output | the k / v columns] (the next link's
    x). Per llama.cpp: Q = rope(rms_norm(q) * q_norm), K = rope(rms_norm(k) * k_norm), V = rms_norm(v) (no gain);
    rope NEOX over all hd dims (sliding base 1e4; global base 1e6 with rope_freqs = proportional rope: factor 1 on the
    first 64 pairs, no rotation on the rest); K / V written with set_rows into f16 caches; flash_attn_ext (scale 1,
    acc f32) over n_kv = pad(pos + t, 256) cells with an f16 mask (0 / -inf: causal, + the 1024 window on sliding
    layers). The E2E worker runs llama.cpp's default context (swa_full: sliding layers keep every cell and mask the
    window; kv_unified off: no kv_rows gather). Caches rotate over NC copies (>= 128 MB in total, DRAM reads)."""
    G = Graph(n_tensors=8192, graph_size=4096)
    g, c = G.g, G.cctx
    rng = np.random.default_rng(t * 7919 + pos)
    w = hkv * hd
    cq = qh * hd
    cw = cq + (2 * w if sliding else w)
    n_kv = -(-(pos + t) // 256) * 256
    nc = max(1, min(chain, int(np.ceil(128e6 / (2 * n_kv * w * 2)))))
    caches = []
    for _ in range(nc):
        kc = G.weight(F16, (w, n_kv), (rng.standard_normal((n_kv, w)) * 0.05).astype(np.float16))
        vc = G.weight(F16, (w, n_kv), (rng.standard_normal((n_kv, w)) * 0.5).astype(np.float16))
        caches.append((kc, vc))
    qg = G.weight(F32, (hd,), (1 + 0.1 * rng.standard_normal(hd)).astype(np.float32))
    kg = G.weight(F32, (hd,), (1 + 0.1 * rng.standard_normal(hd)).astype(np.float32))
    ff = None
    if not sliding:
        fac = np.concatenate([np.ones(64), np.full(hd // 2 - 64, 1e30)]).astype(np.float32)
        ff = G.weight(F32, (hd // 2,), fac)
    posv = G.weight(I32, (t,), np.arange(pos, pos + t, dtype=np.int32))
    idx = G.weight(I64, (t,), np.arange(pos, pos + t, dtype=np.int64))
    i_ = np.arange(t)[:, None] + pos
    j_ = np.arange(n_kv)[None, :]
    ok = j_ <= i_
    if sliding:
        ok &= j_ > i_ - window
    mask = G.weight(F16, (n_kv, t), np.where(ok, 0.0, -np.inf).astype(np.float16))
    x0 = G.weight(F32, (cw, t), (rng.standard_normal((t, cw)) * 2).astype(np.float32))
    tail = G.weight(F32, (cw - cq, t), (rng.standard_normal((t, cw - cq)) * 2).astype(np.float32))
    base = 1e4 if sliding else 1e6
    x = x0
    for link in range(chain):
        kc, vc = caches[link % nc]
        rb = cw * 4
        q = g.ggml_view_3d(c, x, hd, qh, t, hd * 4, rb, 0)
        k = g.ggml_view_3d(c, x, hd, hkv, t, hd * 4, rb, cq * 4)
        v = g.ggml_view_3d(c, x, hd, hkv, t, hd * 4, rb, (cq + w) * 4) if sliding else k
        q = g.ggml_rope_ext(c, rms_mul(G, q, qg, eps), posv, ff, hd, ROPE_NEOX, 0, base, 1.0, 0.0, 1.0, 0.0, 0.0)
        kk = g.ggml_rope_ext(c, rms_mul(G, k, kg, eps), posv, ff, hd, ROPE_NEOX, 0, base, 1.0, 0.0, 1.0, 0.0, 0.0)
        vv = g.ggml_rms_norm(c, v, eps)
        G.expand(q)
        G.expand(g.ggml_set_rows(c, kc, g.ggml_reshape_2d(c, kk, w, t), idx))   # llama.cpp cpy_k / cpy_v first
        G.expand(g.ggml_set_rows(c, vc, g.ggml_reshape_2d(c, vv, w, t), idx))
        kv = g.ggml_permute(c, g.ggml_view_3d(c, kc, hd, hkv, n_kv, hd * 2, w * 2, 0), 0, 2, 1, 3)
        vw = g.ggml_permute(c, g.ggml_view_3d(c, vc, hd, hkv, n_kv, hd * 2, w * 2, 0), 0, 2, 1, 3)
        qp = g.ggml_permute(c, q, 0, 2, 1, 3)
        o = g.ggml_flash_attn_ext(c, qp, kv, vw, mask, 1.0, 0.0, 0.0)          # [hd, qh, t]
        g.ggml_prec_set_acc(o, 10)                                             # GGML_PREC_F32 (llama.cpp)
        o = g.ggml_reshape_2d(c, o, cq, t)
        x = G.expand(g.ggml_concat(c, o, tail, 0))
    G.build(x)
    return G.run


def make_ffn(m: int, chain: int, nw: int, D: int, FF: int, E: int = 128, K: int = 8, F_: int = 704, eps: float = 1e-6):
    """llama.cpp gemma4.cpp's whole feed-forward block of a MoE layer, from the attention output o [D, m] and the
    residual h: attn_post_norm(o) + h = attn_out; MLP branch build_norm(ffn_norm) -> build_ffn(up, gate, down, GELU,
    PAR) -> ffn_post_norm_1; MoE branch (moe_block: router on attn_out, ffn_pre_norm_2, experts) -> ffn_post_norm_2;
    sum -> ffn_post_norm -> + attn_out -> * out_scale; then the next layer's attn_norm (the next link's o input, its
    residual = this block's output). NW weight copies rotated over the links."""
    rng = np.random.default_rng(m + 101)
    G = Graph()
    g, c = G.g, G.cctx
    gain = lambda: G.weight(F32, (D,), (1 + 0.1 * rng.standard_normal(D)).astype(np.float32))
    Ws = []
    for _ in range(nw):
        mw = moe_weights(G, D, E, F_, rng)
        dense = [G.weight(Q4_0, (D, FF), q40_blocks(FF, D, rng)), G.weight(Q4_0, (D, FF), q40_blocks(FF, D, rng)),
                 G.weight(Q4_0, (FF, D), q40_blocks(D, FF, rng))]
        Ws.append((mw, dense, [gain() for _ in range(5)]))
    osc = G.weight(F32, (1,), np.array([0.7], np.float32))
    x = G.weight(F32, (D, m), (rng.standard_normal((m, D)) * 0.5).astype(np.float32))
    h = G.weight(F32, (D, m), (rng.standard_normal((m, D)) * 2).astype(np.float32))
    for j in range(chain):
        mw, (up_w, gate_w, down_w), (post_attn, ffn_norm, post1, post2, post) = Ws[j % nw]
        attn_out = g.ggml_add(c, rms_mul(G, x, post_attn, eps), h)
        cm = rms_mul(G, attn_out, ffn_norm, eps)
        up = g.ggml_mul_mat(c, up_w, cm)
        gate = g.ggml_mul_mat(c, gate_w, cm)
        cm = rms_mul(G, g.ggml_mul_mat(c, down_w, g.ggml_geglu_split(c, gate, up)), post1, eps)
        ce = rms_mul(G, moe_block(G, attn_out, mw, D, E, K, F_, m, eps), post2, eps)
        cur = rms_mul(G, g.ggml_add(c, cm, ce), post, eps)
        h = G.expand(g.ggml_mul(c, g.ggml_add(c, cur, attn_out), osc))
        x = G.expand(rms_mul(G, h, ffn_norm, eps))  # the next layer's attn_norm (a gain of this copy)
    G.build(x)
    return G.run


def make_emb(q: np.ndarray, d: np.ndarray, ids: np.ndarray, scale: float, chain: int):
    """llama.cpp build_inp_embd for Gemma: ggml_get_rows(token_embd Q4_0, ids) -> f32 rows, then ggml_scale(sqrt(D)).
    q: [V, D / 2] nibbles (low nibble = even column as ggml / ours), d: [V, D / 32] f16. CHAIN independent lookups."""
    V, half = q.shape
    D = half * 2
    G = Graph()
    g, c = G.g, G.cctx
    blocks = np.empty((V * D // 32, 18), np.uint8)
    blocks[:, :2] = d.reshape(-1).view(np.uint8).reshape(-1, 2)
    # ggml block_q4_0: qs[j] = value j (low nibble) | value j + 16 (high nibble); ours: byte k = columns 2k, 2k + 1
    qq = q.reshape(V * D // 32, 16)
    lo, hi = qq & 15, qq >> 4
    vals = np.empty((qq.shape[0], 32), np.uint8)
    vals[:, 0::2], vals[:, 1::2] = lo, hi
    blocks[:, 2:] = vals[:, :16] | (vals[:, 16:] << 4)
    tab = G.weight(Q4_0, (D, V), blocks)
    it = G.weight(I32, (len(ids),), ids.astype(np.int32))
    out = None
    for _ in range(chain):
        out = G.expand(g.ggml_scale(c, g.ggml_get_rows(c, tab, it), scale))
    G.build(out)
    return G.run
