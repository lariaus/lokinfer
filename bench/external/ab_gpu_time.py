"""(bench/external/ab_gpu_time.py, 2026-12-03) lokinfer vs MLX: GPU time per call, interleaved in ONE process.

Why: wall time per call carries ~0.1 ms of host overhead (dominates sub-ms kernels); N independent calls per evaluation
let MLX overlap kernels (biased to MLX); separate GPU-time runs drift with the GPU clock (+-15 % within minutes). Here
both engines alternate in blocks (BLOCK_S seconds, GAP_S idle between blocks) inside one process, while xctrace
(Metal System Trace) records this process: our GPU time comes from lokinfer's command-buffer timestamps, MLX's from the
trace's metal-gpu-intervals, grouped into blocks by the idle gaps (block order is known). MLX runs as a separate
library in the same process -- never inside lokinfer.

usage: <venv with mlx + editable lokinfer>/bin/python bench/external/ab_gpu_time.py CASE ROWS[,ROWS...] [BLOCKS]
  CASE: qkv (rms_norm + [6144, 4096] GEMM), o / down (GEMM + residual), gateup (rms_norm + [28672, 4096] + SwiGLU),
        attn (ROWS = T:POS,... ; Llama 8B prefill attention, our mac-gpu rule)
  env: OURS_OPTS='{"key": "value"}' (extra runtime settings for our side), BLOCK_S (default 1.0), GAP_S (default 0.4)
  MODEL=qwen3-asr: Qwen3-ASR-1.7B LM (D 2048, FF 6144, qkv 4096, attn 16 q / 8 kv heads, qwen3_asr options)
  MODEL=qwen3-asr-enc: its audio encoder + projector, CASE qkv | o | fc1 | fc2 | proj1 | proj2 (D 1024, FF 4096; ours
        gemm_bias(_gelu|_add|_add_clamp)_opt with the encoder graph's scoped options; MLX as mlx-qwen3-asr: separate
        q / k / v Linears = addmm, nn.gelu (erf), fc2 + residual + clip); CASE wattn = its window attention (ROWS = M)
"""
import json, os, re, statistics, subprocess, sys, tempfile, time
from pathlib import Path

import numpy as np
import mlx.core as mx
import lokinfer as lk
from lokinfer import _lokinfer as C
from lokinfer.ops import f16_gpu as F

case = sys.argv[1]
rows = [tuple(int(x) for x in v.split(":")) if case in ("attn", "ropekv") else int(v) for v in sys.argv[2].split(",")]
blocks = int(sys.argv[3]) if len(sys.argv) > 3 else 8
block_s, gap_s = float(os.environ.get("BLOCK_S", "1.0")), float(os.environ.get("GAP_S", "0.4"))
# CHAIN > 1 (decode, rows = 1 only): that many DEPENDENT calls per evaluation / compiled graph -- the next call's input is
# a zero-cost view of the previous output (first 4096 columns; MLX: a slice): a busy GPU as inside a forward pass,
# times reported per call. CASE mlp = gate|up -> down pairs (down cannot chain alone).
chain = int(os.environ.get("CHAIN", "1"))
MODEL = os.environ.get("MODEL", "llama3")
ENC = MODEL == "qwen3-asr-enc"
_all = lk.runtime_options("qwen3_asr" if MODEL.startswith("qwen3-asr") else "llama3", "mac-gpu")
opts = {k: v for k, v in _all.items() if not k.startswith("model.") and ":" not in k}  # "encoder:" keys: another graph's
if ENC:  # the encoder graph is compiled with its scoped keys over the unscoped ones
    opts.update({k.split(":", 1)[1]: v for k, v in _all.items() if k.startswith("encoder:")})
opts.update(json.loads(os.environ.get("OURS_OPTS", "{}")))
if MODEL == "qwen3-asr":
    D, FF, HQ, HKV, EPS = 2048, 6144, 16, 8, 1e-6
    SHAPES = {"qkv": (4096, D), "o": (D, D), "gateup": (2 * FF, D), "down": (D, FF)}
elif ENC:
    D, FF, HQ, HKV, EPS = 1024, 4096, 16, 16, 1e-5
    SHAPES = {"qkv": (3 * D, D), "o": (D, D), "fc1": (FF, D), "fc2": (D, FF), "proj1": (D, D), "proj2": (2048, D)}
else:
    D, FF, HQ, HKV, EPS = 4096, 14336, 32, 8, 1e-5
    SHAPES = {"qkv": (6144, D), "o": (D, D), "gateup": (2 * FF, D), "down": (D, FF)}  # mlp (CHAIN) uses gateup + down
T = lambda a: lk.TensorType(a.dtype, list(a.shape))


def make_attn(t, pos):
    """LM prefill attention (HQ q heads, HKV kv heads, hd 128: Llama 3.1 8B 32 / 8, Qwen3-ASR 16 / 8), causal, t new
    rows after pos cached keys."""
    cap = pos + t
    rng = np.random.default_rng(t + pos)
    qn = (rng.standard_normal((t, HQ * 128)) * 0.5).astype(np.float16)
    kn = (rng.standard_normal((cap, HKV * 128)) * 0.5).astype(np.float16)
    vn = (rng.standard_normal((cap, HKV * 128)) * 0.5).astype(np.float16)
    mq = mx.array(qn.reshape(t, HQ, 128).transpose(1, 0, 2)[None])
    mk = mx.array(kn.reshape(cap, HKV, 128).transpose(1, 0, 2)[None])
    mv = mx.array(vn.reshape(cap, HKV, 128).transpose(1, 0, 2)[None])
    mx.eval(mq, mk, mv)
    # CHAIN > 1: dependent calls, the output (same shape as q) is the next call's q (single sub-0.5 ms calls on an idle
    # GPU stay at a low clock; 2026-12-09)
    mask = "causal" if t > 1 else None

    def f_mlx():
        o = mq
        for _ in range(chain):
            o = mx.fast.scaled_dot_product_attention(o, mk, mv, scale=128 ** -0.5, mask=mask)
        mx.eval(o)
    q, kc, vc = (lk.from_numpy(a, device="gpu") for a in (qn, kn, vn))
    P = lk.from_numpy(np.array([pos], np.int64))

    def own(q_, k_, v_, p_):
        o = q_
        for _ in range(chain):
            o = F.attention_gqa_opt_f16_gpu(o, k_, v_, p_, HQ, HKV)
        return o
    mod = lk.compile(own, input_types=[T(q), T(kc), T(vc), T(P)], options=opts)

    def f_own():
        mod(q, kc, vc, P)
        C.gpu_sync()
    return f_mlx, f_own


def make_chain_rows(m):
    """m > 1 prefill rows, CHAIN dependent calls of ONE layer GEMM (2026-12-09, Qwen3-ASR S10: single sub-0.3 ms calls on
    an idle GPU never reach the sustained clock, while in the model the layers run back to back in one command buffer):
    o / down feed their output back as the next residual (input fixed), qkv / gateup a zero-cost view of their output's
    first m * D elements as the next input (MLX: a contiguous slice + reshape of the same elements)."""
    rng = np.random.default_rng(m)
    n, k = SHAPES[case]
    wn = (rng.standard_normal((n, k)) / np.sqrt(k)).astype(np.float16)
    xn = (rng.standard_normal((m, k)) * 0.5).astype(np.float16)
    hn = (rng.standard_normal((m, D)) * 0.5).astype(np.float16)
    gn = (1 + 0.1 * rng.standard_normal(D)).astype(np.float16)
    mw, mxx, mh, mg = mx.array(wn), mx.array(xn), mx.array(hn), mx.array(gn)
    mx.eval(mw, mxx, mh, mg)
    lw, lx, lh, lg = (lk.from_numpy(v, device="gpu") for v in (wn, xn, hn, gn))
    from lokinfer.graph import current_graph
    res_case = case in ("o", "down")
    flat = lambda o: o.reshape(-1)[: m * D].reshape(m, D)

    def f_mlx():
        x, h = mxx, mh
        for _ in range(chain):
            if res_case:
                h = x @ mw.T + h
            elif case == "qkv":
                x = flat(mx.fast.rms_norm(x, mg, EPS) @ mw.T)
            else:
                y = mx.fast.rms_norm(x, mg, EPS) @ mw.T
                g_, u_ = y[:, :FF], y[:, FF:]
                x = flat(g_ * mx.sigmoid(g_) * u_)
        mx.eval(h if res_case else x)

    def own(x_, g_, w_, h_):
        for _ in range(chain):
            if res_case:
                h_ = F.gemm_add_nk_opt_f16_gpu(x_, w_, h_)
            else:
                y = (F.rmsnorm_gemm_nk_opt_f16_gpu if case == "qkv" else F.rmsnorm_gemm_swiglu_nk_opt_f16_gpu)(x_, g_, w_, EPS)
                x_ = current_graph().view(y, lk.TensorType(lk.f16, [m, D]))
        return h_ if res_case else x_
    a = [lx, lg, lw, lh]
    mod = lk.compile(own, input_types=[T(v) for v in a], options=opts)

    def f_own():
        mod(*a)
        C.gpu_sync()
    return f_mlx, f_own


def make_chain(m):
    """rows == 1, CHAIN dependent calls (see `chain`)."""
    if m > 1:
        return make_chain_rows(m)
    assert m == 1, "CHAIN needs rows = 1"
    rng = np.random.default_rng(7)
    W = {k_: (rng.standard_normal(SHAPES[k_]) / np.sqrt(SHAPES[k_][1])).astype(np.float16) for k_ in SHAPES}
    xn = (rng.standard_normal((1, D)) * 0.5).astype(np.float16)
    gn = (1 + 0.1 * rng.standard_normal(D)).astype(np.float16)
    mw = {k_: mx.array(v) for k_, v in W.items()}
    mxx, mg = mx.array(xn), mx.array(gn)
    mx.eval(mxx, mg, *mw.values())
    lw = {k_: lk.from_numpy(v, device="gpu") for k_, v in W.items()}
    lx, lg = lk.from_numpy(xn, device="gpu"), lk.from_numpy(gn, device="gpu")
    from lokinfer.graph import current_graph
    view4096 = lambda v: current_graph().view(v, lk.TensorType(lk.f16, [1, D]))

    def mlx_step(o):
        if case == "qkv":
            return (mx.fast.rms_norm(o, mg, EPS) @ mw["qkv"].T)[:, :D]
        if case == "o":
            return o @ mw["o"].T + mxx
        y = mx.fast.rms_norm(o, mg, EPS) @ mw["gateup"].T
        g_, u_ = y[:, :FF], y[:, FF:]
        h = g_ * mx.sigmoid(g_) * u_
        return h[:, :D] if case == "gateup" else h @ mw["down"].T + mxx

    def f_mlx():
        o = mxx
        for _ in range(chain):
            o = mlx_step(o)
        mx.eval(o)

    def own(x_, g_, wq, wo, wgu, wd):
        o = x_
        for _ in range(chain):
            if case == "qkv":
                o = view4096(F.rmsnorm_gemm_nk_opt_f16_gpu(o, g_, wq, EPS))
            elif case == "o":
                o = F.gemm_add_nk_opt_f16_gpu(o, wo, x_)
            else:
                h = F.rmsnorm_gemm_swiglu_nk_opt_f16_gpu(o, g_, wgu, EPS)
                o = view4096(h) if case == "gateup" else F.gemm_add_nk_opt_f16_gpu(h, wd, x_)
        return o
    a = [lx, lg, lw["qkv"], lw["o"], lw["gateup"], lw["down"]]
    mod = lk.compile(own, input_types=[T(v) for v in a], options=opts)

    def f_own():
        mod(*a)
        C.gpu_sync()
    return f_mlx, f_own


def make_head(m):
    """Llama 3.1 8B LM head on the last row + argmax: ours lm_head_last_opt + argmax_f32 (the dense path the certified
    decode head reproduces bit for bit), MLX matmul + argmax."""
    rng = np.random.default_rng(3)
    V = 128256
    xn = (rng.standard_normal((m, D)) * 0.5).astype(np.float16)
    tn = (rng.standard_normal((V, D)) / 64).astype(np.float16)
    mxx, mt = mx.array(xn), mx.array(tn)
    mx.eval(mxx, mt)
    f_mlx = lambda: mx.eval(mx.argmax(mxx[-1:] @ mt.T, axis=-1))
    lx, lt = lk.from_numpy(xn, device="gpu"), lk.from_numpy(tn, device="gpu")
    mod = lk.compile(lambda x_, t_: F.argmax_f32_gpu(F.lm_head_last_opt_f16_gpu(x_, t_)), input_types=[T(lx), T(lt)],
                     options=opts)

    def f_own():
        mod(lx, lt)
        C.gpu_sync()
    return f_mlx, f_own


def make_certhead(m):
    """The decode LM head as the Llama 3.1 8B token-io graph runs it: lm_head_argmax_cert_opt (6-bit screen + exact
    rescore = dense + argmax bit for bit) on the REAL folded head + cert tables, vs MLX's dense matmul + argmax on the
    same table. Input: a random hidden row (near-Gaussian logits with small top gaps: the screen's worst case)."""
    wd = Path.home() / ".cache/lokinfer/llama3/weights_8b_f16"  # the folded f16 8B (models.llama3.model.load_weights)
    sd = {k_: np.load(wd / f"{k_}.npy", mmap_mode="r") for k_ in ("head", "head.cert.codes", "head.cert.scales", "head.cert.norms")}
    rng = np.random.default_rng(5)
    xn = (rng.standard_normal((m, D))).astype(np.float16)
    if os.environ.get("HIDDEN"):  # a real final normed hidden row (.npy f16 [1, D]), e.g. Llama 8B's for BOS
        xn = np.load(os.environ["HIDDEN"]).astype(np.float16)
    tab = np.ascontiguousarray(sd["head"])
    mxx, mt = mx.array(xn), mx.array(tab)
    mx.eval(mxx, mt)
    f_mlx = lambda: mx.eval(mx.argmax(mxx[-1:] @ mt.T, axis=-1))
    a = [lk.from_numpy(xn, device="gpu"), lk.from_numpy(tab, device="gpu")] + [
        lk.from_numpy(np.ascontiguousarray(sd[f"head.cert.{k_}"]), device="gpu") for k_ in ("codes", "scales", "norms")]
    mod = lk.compile(lambda x_, t_, c_, s_, n_: F.lm_head_argmax_cert_opt_f16_gpu(x_, t_, c_, s_, n_),
                     input_types=[T(v) for v in a], options=opts)

    def f_own():
        mod(*a)
        C.gpu_sync()
    return f_mlx, f_own


def make_ropekv(t, pos):
    """Prefill RoPE: ours rope_kv_opt (q rotated + K / V rotated-and-written into the cache), MLX mx.fast.rope on q and k
    only (no cache write: conservative for us). Llama 3.1 8B heads (32 q, 8 kv, hd 128)."""
    cap = pos + t
    rng = np.random.default_rng(t)
    qkv = (rng.standard_normal((t, 6144)) * 0.5).astype(np.float16)
    inv = (500000.0 ** (-np.arange(0, 128, 2) / 128)).astype(np.float32)
    mq = mx.array(qkv[:, :4096].reshape(t, 32, 128).transpose(1, 0, 2)[None])
    mk = mx.array(qkv[:, 4096:5120].reshape(t, 8, 128).transpose(1, 0, 2)[None])
    mv = mx.array(qkv[:, 5120:].reshape(t, 8, 128).transpose(1, 0, 2)[None])
    cache = {"k": mx.zeros((1, 8, cap, 128), dtype=mx.float16), "v": mx.zeros((1, 8, cap, 128), dtype=mx.float16)}
    mx.eval(mq, mk, mv, cache["k"], cache["v"])
    full = os.environ.get("ROPE_MLX_CACHE", "1") == "1"  # mlx-lm's KVCache update (keys[..., pos:pos+T, :] = k) as in E2E

    def f_mlx():
        q_ = mx.fast.rope(mq, 128, traditional=False, base=500000.0, scale=1.0, offset=pos)
        k_ = mx.fast.rope(mk, 128, traditional=False, base=500000.0, scale=1.0, offset=pos)
        if full:
            cache["k"][..., pos:pos + t, :] = k_
            cache["v"][..., pos:pos + t, :] = mv
            mx.eval(q_, cache["k"], cache["v"])
        else:
            mx.eval(q_, k_)
    lq = lk.from_numpy(qkv, device="gpu")
    li = lk.from_numpy(inv, device="gpu")
    kc = lk.from_numpy(np.zeros((cap, 1024), np.float16), device="gpu")
    vc = lk.from_numpy(np.zeros((cap, 1024), np.float16), device="gpu")
    P = lk.from_numpy(np.array([pos], np.int64))
    mod = lk.compile(lambda q_, i_, p_, k_, v_: F.rope_kv_opt_f16_gpu(q_, i_, p_, k_, v_),
                     input_types=[T(lq), T(li), T(P), lk.MutableType(lk.f16, [cap, 1024]), lk.MutableType(lk.f16, [cap, 1024])],
                     options=opts)

    def f_own():
        mod(lq, li, P, kc, vc)
        C.gpu_sync()
    return f_mlx, f_own


def make_wattn(m):
    """Qwen3-ASR encoder window attention over m rows (16 heads x 64, 104-row windows): ours attention_window_qkv_opt on
    qkv f16[m, 3072] -> f16[m, 1024]; MLX as mlx-qwen3-asr (encoder.py): q / k / v reshaped to (1, 16, m, 64), fused SDPA
    with the block-diagonal additive mask (built once, outside the timing; None for one window) below 20 windows, else
    one unmasked SDPA per window + concatenate (its segmented path), then back to (m, 1024)."""
    C_, H_, W_ = 1024, 16, 104
    rng = np.random.default_rng(m)
    qn = (rng.standard_normal((m, 3 * C_)) * 0.5).astype(np.float16)
    mq = mx.array(qn)
    cu = list(range(0, m, W_)) + [m]
    nw = len(cu) - 1
    mask = None
    if 1 < nw < 20:
        wid = np.repeat(np.arange(nw), np.diff(cu))
        mask = mx.array(np.where(wid[:, None] == wid[None, :], 0.0, np.finfo(np.float16).min).astype(np.float16))[None, None]
    mx.eval(mq, *([mask] if mask is not None else []))
    hd = lambda a: a.reshape(1, a.shape[0], H_, 64).transpose(0, 2, 1, 3)

    # CHAIN: repeats in one evaluation / graph (the output cannot feed the qkv input); ours serialize (a barrier per
    # dispatch), MLX's may overlap: biased to MLX, conservative for us
    def mlx_one():
        if nw < 20:
            o = mx.fast.scaled_dot_product_attention(hd(mq[:, :C_]), hd(mq[:, C_:2 * C_]), hd(mq[:, 2 * C_:]), scale=0.125, mask=mask)
            return o.transpose(0, 2, 1, 3).reshape(m, C_)
        parts = []
        for a, b in zip(cu[:-1], cu[1:]):
            x = mq[a:b]
            o = mx.fast.scaled_dot_product_attention(hd(x[:, :C_]), hd(x[:, C_:2 * C_]), hd(x[:, 2 * C_:]), scale=0.125)
            parts.append(o.transpose(0, 2, 1, 3).reshape(b - a, C_))
        return mx.concatenate(parts, axis=0)
    f_mlx = lambda: mx.eval(*[mlx_one() for _ in range(chain)])
    lq = lk.from_numpy(qn, device="gpu")
    mod = lk.compile(lambda q_: tuple(F.attention_window_qkv_opt_f16_gpu(q_, H_, W_) for _ in range(chain)) if chain > 1
                     else F.attention_window_qkv_opt_f16_gpu(q_, H_, W_), input_types=[T(lq)], options=opts)

    def f_own():
        mod(lq)
        C.gpu_sync()
    return f_mlx, f_own


def make_qkvattn(m):
    """Encoder qkv projection -> window attention as a DEPENDENT pair chain (the attention output f16[m, 1024] is the
    next pair's input, as in the layer), CHAIN pairs per call: isolates window attention at few rows, where independent
    repeats let MLX run its tiny SDPAs concurrently. Window attention = this pair minus the chained qkv row. MLX as
    mlx-qwen3-asr (3 Linears, SDPA with the block mask / segmented above 20 windows)."""
    C_, H_, W_ = 1024, 16, 104
    rng = np.random.default_rng(m)
    wn = (rng.standard_normal((3 * C_, C_)) / 32).astype(np.float16)
    bn = (0.1 * rng.standard_normal(3 * C_)).astype(np.float16)
    xn = (rng.standard_normal((m, C_)) * 0.5).astype(np.float16)
    mw, mb, mxx = mx.array(wn), mx.array(bn), mx.array(xn)
    cu = list(range(0, m, W_)) + [m]
    nw = len(cu) - 1
    mask = None
    if 1 < nw < 20:
        wid = np.repeat(np.arange(nw), np.diff(cu))
        mask = mx.array(np.where(wid[:, None] == wid[None, :], 0.0, np.finfo(np.float16).min).astype(np.float16))[None, None]
    mx.eval(mw, mb, mxx, *([mask] if mask is not None else []))
    hd = lambda a: a.reshape(1, a.shape[0], H_, 64).transpose(0, 2, 1, 3)

    def mlx_pair(x):
        q, k_, v = (mx.addmm(mb[i * C_:(i + 1) * C_], x, mw[i * C_:(i + 1) * C_].T) for i in range(3))
        if nw < 20:
            o = mx.fast.scaled_dot_product_attention(hd(q), hd(k_), hd(v), scale=0.125, mask=mask)
            return o.transpose(0, 2, 1, 3).reshape(m, C_)
        parts = []
        for a, b in zip(cu[:-1], cu[1:]):
            o = mx.fast.scaled_dot_product_attention(hd(q[a:b]), hd(k_[a:b]), hd(v[a:b]), scale=0.125)
            parts.append(o.transpose(0, 2, 1, 3).reshape(b - a, C_))
        return mx.concatenate(parts, axis=0)

    def f_mlx():
        x = mxx
        for _ in range(chain):
            x = mlx_pair(x)
        mx.eval(x)
    a = [lk.from_numpy(xn, device="gpu"), lk.from_numpy(np.ascontiguousarray(wn.T), device="gpu"), lk.from_numpy(bn, device="gpu")]

    def own(x_, w_, b_):
        for _ in range(chain):
            x_ = F.attention_window_qkv_opt_f16_gpu(F.gemm_bias_opt_f16_gpu(x_, w_, b_), H_, W_)
        return x_
    mod = lk.compile(own, input_types=[T(v) for v in a], options=opts)

    def f_own():
        mod(*a)
        C.gpu_sync()
    return f_mlx, f_own


def make_add(m):
    """Dispatch-overhead probe: CHAIN dependent elementwise adds of f16[m, 1024] (ours add_f16_gpu, MLX +): separates a
    kernel's own latency from the per-dependent-dispatch cost of the runtime."""
    rng = np.random.default_rng(m)
    xn = (rng.standard_normal((m, 1024)) * 0.01).astype(np.float16)
    mxx = mx.array(xn)
    mx.eval(mxx)

    def f_mlx():
        o = mxx
        for _ in range(chain):
            o = o + mxx
        mx.eval(o)
    lx = lk.from_numpy(xn, device="gpu")

    def own(x_):
        o = x_
        for _ in range(chain):
            o = F.add_f16_gpu(o, x_)
        return o
    mod = lk.compile(own, input_types=[T(lx)], options=opts)

    def f_own():
        mod(lx)
        C.gpu_sync()
    return f_mlx, f_own


def make_ln(m):
    """Qwen3-ASR encoder LayerNorm (D 1024, eps 1e-5, weight + bias) at m rows: ours layernorm_f16_gpu, MLX
    mx.fast.layer_norm (nn.LayerNorm's fast path)."""
    rng = np.random.default_rng(m)
    xn = (rng.standard_normal((m, D)) * 0.5).astype(np.float16)
    gn = (1 + 0.1 * rng.standard_normal(D)).astype(np.float16)
    bn = (0.1 * rng.standard_normal(D)).astype(np.float16)
    mxx, mg, mb = mx.array(xn), mx.array(gn), mx.array(bn)
    mx.eval(mxx, mg, mb)
    def f_mlx():  # CHAIN: dependent (output -> next input)
        o = mxx
        for _ in range(chain):
            o = mx.fast.layer_norm(o, mg, mb, 1e-5)
        mx.eval(o)
    a = [lk.from_numpy(v, device="gpu") for v in (xn, gn, bn)]

    def own(x_, g_, b_):
        for _ in range(chain):
            x_ = F.layernorm_f16_gpu(x_, g_, b_, 1e-5)
        return x_
    mod = lk.compile(own, input_types=[T(v) for v in a], options=opts)

    def f_own():
        mod(*a)
        C.gpu_sync()
    return f_mlx, f_own


def make_enc(m):
    """Qwen3-ASR encoder / projector GEMMs at m rows (ours w f16[K, N]; MLX nn.Linear weight [N, K] = addmm)."""
    import mlx.nn as mnn
    n, k = SHAPES[case]
    rng = np.random.default_rng(m)
    xn = (rng.standard_normal((m, k)) * 0.5).astype(np.float16)
    hn = (rng.standard_normal((m, n)) * 0.5).astype(np.float16)
    wn = (rng.standard_normal((n, k)) / np.sqrt(k)).astype(np.float16)
    bn = (0.1 * rng.standard_normal(n)).astype(np.float16)
    mxx, mh, mw, mb = mx.array(xn), mx.array(hn), mx.array(wn), mx.array(bn)
    mx.eval(mxx, mh, mw, mb)
    res_case = case in ("o", "fc2")
    # LN=1 (qkv / fc1 / proj1): the LayerNorm before the GEMM is part of the case (MLX: mx.fast.layer_norm + the
    # Linears; ours: layernorm_gemm_bias[_gelu]_opt, the LayerNorm applied in the GEMM's A load)
    ln = os.environ.get("LN") == "1" and case in ("qkv", "fc1", "proj1")
    gn = (1 + 0.1 * rng.standard_normal(k)).astype(np.float16)
    ben = (0.1 * rng.standard_normal(k)).astype(np.float16)
    mg, mbe = mx.array(gn), mx.array(ben)

    def mlx_step(x, h):
        if ln:
            x = mx.fast.layer_norm(x, mg, mbe, 1e-5)
        if case == "qkv":  # 3 separate Linears (q, k, v); the chain feeds q (m x 1024 = K) to the next call
            return [mx.addmm(mb[i * D:(i + 1) * D], x, mw[i * D:(i + 1) * D].T) for i in range(3)]
        if case in ("fc1", "proj1"):
            return mnn.gelu(mx.addmm(mb, x, mw.T))
        if case == "o":
            return h + mx.addmm(mb, x, mw.T)
        if case == "fc2":
            return mx.clip(h + mx.addmm(mb, x, mw.T), -64504.0, 64504.0)
        return mx.addmm(mb, x, mw.T)

    # CHAIN > 1: dependent calls as inside the encoder's 24-layer command buffer (sub-0.3 ms single calls on an idle GPU
    # never reach the sustained clock): o / fc2 feed their output back as the next residual, the others a zero-cost
    # view of their output's first m * K elements as the next input (MLX: a contiguous slice + reshape)
    def f_mlx():
        x, h, keep = mxx, mh, []
        for _ in range(chain):
            o = mlx_step(x, h)
            if isinstance(o, list):  # qkv
                keep += o[1:]
                x = o[0]
                continue
            if res_case:
                h = o
            else:
                x = o.reshape(-1)[: m * k].reshape(m, k)
        mx.eval(*keep, x if not res_case else h)
    lx, lh, lb = (lk.from_numpy(a, device="gpu") for a in (xn, hn, bn))
    lw = lk.from_numpy(np.ascontiguousarray(wn.T), device="gpu")
    fn = {"qkv": F.gemm_bias_opt_f16_gpu, "proj2": F.gemm_bias_opt_f16_gpu, "fc1": F.gemm_bias_gelu_opt_f16_gpu,
          "proj1": F.gemm_bias_gelu_opt_f16_gpu, "o": F.gemm_bias_add_opt_f16_gpu, "fc2": F.gemm_bias_add_clamp_opt_f16_gpu}[case]
    a = [lx, lw, lb] + ([lh] if case in ("o", "fc2") else [])
    if ln:
        lfn = F.layernorm_gemm_bias_opt_f16_gpu if case == "qkv" else F.layernorm_gemm_bias_gelu_opt_f16_gpu
        fn = lambda x_, w_, b_, g_, be_: lfn(x_, g_, be_, w_, b_, 1e-5)
        a += [lk.from_numpy(gn, device="gpu"), lk.from_numpy(ben, device="gpu")]
    if os.environ.get("NK_PROBE") == "1" and case in ("o", "fc2"):  # layout probe: the [N, K] GEMM + residual, no bias / clamp
        fn, a = F.gemm_add_nk_opt_f16_gpu, [lx, lk.from_numpy(wn, device="gpu"), lh]
    from lokinfer.graph import current_graph

    def own(*xs):
        xs = list(xs)
        for i in range(chain):
            o = fn(*xs)
            if res_case:
                xs[-1] = o
            else:
                xs[0] = current_graph().view(o, lk.TensorType(lk.f16, [m, k]))
        return o
    mod = lk.compile(own, input_types=[T(v) for v in a], options=opts)

    def f_own():
        mod(*a)
        C.gpu_sync()
    return f_mlx, f_own


def make(m):
    if case == "attn":
        return make_attn(*m)
    if case == "ropekv":
        return make_ropekv(*m)
    if case == "head":
        return make_head(m)
    if case == "certhead":
        return make_certhead(m)
    if case == "wattn":
        return make_wattn(m)
    if case == "ln":
        return make_ln(m)
    if case == "add":
        return make_add(m)
    if case == "qkvattn":
        return make_qkvattn(m)
    if ENC:
        return make_enc(m)
    if chain > 1:
        return make_chain(m)
    n, k = SHAPES[case]
    rng = np.random.default_rng(m)
    xn = (rng.standard_normal((m, k)) * 0.5).astype(np.float16)
    hn = (rng.standard_normal((m, D)) * 0.5).astype(np.float16)
    gn = (1 + 0.1 * rng.standard_normal(D)).astype(np.float16)
    wn = (rng.standard_normal((n, k)) / np.sqrt(k)).astype(np.float16)
    mxx, mh, mg, mw = mx.array(xn), mx.array(hn), mx.array(gn), mx.array(wn)
    mx.eval(mxx, mh, mg, mw)
    lx, lh, lg, lw = (lk.from_numpy(a, device="gpu") for a in (xn, hn, gn, wn))
    if case == "qkv":
        f_mlx = lambda: mx.eval(mx.fast.rms_norm(mxx, mg, EPS) @ mw.T)
        fn, a = (lambda x_, g_, w_: F.rmsnorm_gemm_nk_opt_f16_gpu(x_, g_, w_, EPS)), [lx, lg, lw]
    elif case == "gateup":
        def f_mlx():
            y = mx.fast.rms_norm(mxx, mg, EPS) @ mw.T
            g, u = y[:, :FF], y[:, FF:]
            mx.eval(g * mx.sigmoid(g) * u)
        fn, a = (lambda x_, g_, w_: F.rmsnorm_gemm_swiglu_nk_opt_f16_gpu(x_, g_, w_, EPS)), [lx, lg, lw]
    else:
        f_mlx = lambda: mx.eval(mxx @ mw.T + mh)
        fn, a = (lambda x_, w_, h_: F.gemm_add_nk_opt_f16_gpu(x_, w_, h_)), [lx, lw, lh]
    mod = lk.compile(fn, input_types=[T(v) for v in a], options=opts)

    def f_own():
        mod(*a)
        C.gpu_sync()
    return f_mlx, f_own


def run_blocks(f_mlx, f_own):
    """Alternating blocks; returns [(who, calls, our GPU us per call or None)] in time order."""
    out = []
    for b in range(blocks):
        for who in (("mlx", "own") if b % 2 == 0 else ("own", "mlx")):
            f = f_mlx if who == "mlx" else f_own
            if who == "own":
                C.gpu_record_cb_times(True)
                C.gpu_take_cb_times()
            n, end = 0, time.time() + block_s
            while time.time() < end:
                f()
                n += 1
            gpu = None
            if who == "own":
                cb = C.gpu_take_cb_times()
                C.gpu_record_cb_times(False)
                gpu = sum(e - s for s, e in cb) / n * 1e6
            out.append((who, n, gpu))
            time.sleep(gap_s)
    return out


def trace_blocks(xml: str, n_blocks: int, pid: int | None = None):
    """metal-gpu-intervals -> per-block lists of interval durations (us), blocks split at the n_blocks - 1 largest gaps.
    pid: keep only that process's intervals (the table is system-wide: with the display awake, WindowServer's
    vertex / fragment intervals filled the idle gaps and broke the block split, 2026-12-06; both engines run here)."""
    ids = {m.group(1): int(m.group(2)) for m in re.finditer(r'<(?:start-time|duration) id="(\d+)" fmt="[^"]*">(\d+)<', xml)}
    procs = {m.group(1): m.group(2) for m in re.finditer(r'<process id="(\d+)" fmt="([^"]*)"', xml)}
    iv = []
    for r in re.findall(r"<row>(.*?)</row>", xml, re.S):
        if pid is not None:
            m = re.search(r'<process (?:id="\d+" fmt="([^"]*)"|ref="(\d+)")', r)
            name = (m.group(1) or procs.get(m.group(2), "")) if m else ""
            if f"({pid})" not in name:
                continue
        vals = []
        for m in re.finditer(r'<(start-time|duration) (?:id="\d+" fmt="[^"]*">(\d+)<|ref="(\d+)"/>)', r):
            vals.append(int(m.group(2)) if m.group(2) else ids.get(m.group(3), 0))
        if len(vals) >= 2:
            iv.append((vals[0], vals[1]))
    iv.sort()
    if not iv:
        return []
    gaps = sorted(range(1, len(iv)), key=lambda i: iv[i][0] - (iv[i - 1][0] + iv[i - 1][1]), reverse=True)
    cuts = sorted(gaps[: n_blocks - 1])
    out, prev = [], 0
    for c in cuts + [len(iv)]:
        out.append([d / 1000 for _, d in iv[prev:c]])
        prev = c
    return out


print(f"{'case':<14}{'ours us':>10}{'MLX us':>10}{'ours/MLX':>10}  per-pair range")
for m in rows:
    f_mlx, f_own = make(m)
    end = time.time() + 2
    while time.time() < end:  # warm-up, both engines
        f_mlx()
        f_own()
    with tempfile.TemporaryDirectory() as td:
        tr = Path(td) / "t.trace"
        ktrace_before = set(Path(tempfile.gettempdir()).glob("instruments*.ktrace"))
        rec = subprocess.Popen(["xcrun", "xctrace", "record", "--template", "Metal System Trace", "--attach",
                                str(os.getpid()), "--output", str(tr)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(4)  # xctrace attach latency
        time.sleep(gap_s * 3)
        res = run_blocks(f_mlx, f_own)
        time.sleep(gap_s)
        rec.send_signal(2)  # SIGINT: stop and save
        rec.wait(timeout=180)
        xml = subprocess.run(["xcrun", "xctrace", "export", "--input", str(tr), "--xpath",
                              '/trace-toc/run[@number="1"]/data/table[@schema="metal-gpu-intervals"]'],
                             capture_output=True, text=True).stdout
        # xctrace leaves its raw kernel-trace buffer (instruments*.ktrace, ~2 GB per recording) in the user temp dir:
        # 158 of them filled the disk on 2026-12-04; remove the ones this recording created, AFTER the export (removing
        # them before it broke the trace's block split, 2026-12-06)
        for f in Path(tempfile.gettempdir()).glob("instruments*.ktrace"):
            if f not in ktrace_before:
                f.unlink(missing_ok=True)
    tb = trace_blocks(xml, len(res), os.getpid())
    if len(tb) != len(res):
        print(f"{case} {m}: trace has {len(tb)} blocks, expected {len(res)}: increase GAP_S", flush=True)
        continue
    mlx_us, own_us, own_tr = [], [], []
    for (who, n, gpu), durs in zip(res, tb):
        if who == "mlx":
            mlx_us.append(sum(durs) / max(n, 1) / chain)  # GPU busy per call (all its intervals in the block)
        else:
            own_us.append(gpu / chain)
            own_tr.append(sum(durs) / max(n, 1) / chain)  # cross-check: our blocks measured by the same trace
    pairs = sorted(o / x for o, x in zip(own_us, mlx_us))
    o, x = statistics.median(own_us), statistics.median(mlx_us)
    label = f"{m[0]}@{m[1]}" if case in ("attn", "ropekv") else str(m)
    print(f"{case + ' ' + label:<14}{o:>10.1f}{x:>10.1f}{o / x:>10.3f}  {pairs[0]:.3f}..{pairs[-1]:.3f}"
          f"  (ours by trace {statistics.median(own_tr):.1f} us: trace/ours-cb {statistics.median(own_tr) / o:.3f})", flush=True)
