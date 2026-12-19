"""Qwen3-ASR Q5: the f16 optimized GPU ops (kernels/gpu/f16_fused.metal) vs the composition of the basic f16 GPU kernels
they replace, on real shapes. Each side is one compiled graph (inputs = activations and weights, caches as persistent
buffers where the op writes them) that runs the op R times back to back (R = 8 for short ops, fewer for long ones,
so a call is >= ~5 ms when possible: the GPU then runs at its sustained clock, as inside the model, and the runtime
overhead is amortized); the reported time is the call's time / R.

Mac: warm-up >= 1 s, then >= 30 runs and >= 2 s, median (run under /tmp/lokinfer-macbench.lock).
iPhone (`--iphone`, under /tmp/lokinfer-phone.lock, after scripts/ios_deploy.sh): the remote executor's RUN2 (inputs
stored on the phone as blobs once), 5 warm-up + N timed calls (N so that ~2 s are measured), median.

The time includes copying the R outputs back to the CPU (one graph output each), so for large outputs it is above
the kernel's own GPU time (gemm qkv M=2048: 4.71 ms here vs 4.10 ms GPU time, 2026-11-13); the GEMM cases use the f16
[K, N] ops (gemm_opt...), not the Qwen model's 12-bit [N, K] path. Kernel-only GPU times of a case:
`prof-lokinfer run "kcase:<case name>" -d mac-gpu`.

--cpu: the same cases with the CPU ops (`lokinfer.ops.f16`): the Q5 CPU kernel table (Mac / iPhone).
Usage: .venv/bin/python bench/kernels/bench_f16_fused_gpu.py [--cpu] [--iphone] [--only SUBSTRING] [--mps] [--opt-only]
  --mps: also time torch MPS f16 matmuls (MPSGraph) for the GEMM shapes (Mac only; the MPS-vs-own-kernel check).
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from bench_kokoro import machine_state, timeit  # noqa: E402

import lokinfer as lk  # noqa: E402
from lokinfer.ops import f16 as _f16_cpu  # noqa: E402
from lokinfer.ops import f16_gpu as _f16_gpu  # noqa: E402

DEV = "gpu"  # --cpu switches every op below to its CPU twin


class _Ops:
    """`F.<name>_f16_gpu` resolves to the CPU op `<name>` of lokinfer.ops.f16 when DEV is "cpu" (same signatures)."""

    def __getattr__(self, name):
        if DEV == "cpu":
            return getattr(_f16_cpu, name.removesuffix("_f16_gpu"))
        return getattr(_f16_gpu, name)


F = _Ops()

f16, f32, i64, u8 = lk.f16, lk.f32, lk.i64, lk.u8


def TT(dt, *shape):
    return lk.TensorType(dt, list(shape))


# Each case: (name, input specs [(dtype, shape, scale) or ("pos", value)], opt fn, basic fn). The fns take the GPU-side
# inputs (pos stays on the CPU) and return one GPU tensor.

def gemm_case(name, m, k, n, kind):
    sx, sw = 1.0, 1 / np.sqrt(k)
    specs = [(f16, (m, k), sx), (f16, (k, n), sw)]
    if kind == "plain":
        return name, specs, F.gemm_opt_f16_gpu, F.gemm_f16_gpu
    if kind == "add":
        specs.append((f16, (m, n), 1.0))
        return name, specs, F.gemm_add_opt_f16_gpu, lambda x, w, r: F.add_f16_gpu(r, F.gemm_f16_gpu(x, w))
    specs.append((f16, (n,), 0.1))
    if kind == "bias":
        return name, specs, F.gemm_bias_opt_f16_gpu, F.gemm_bias_f16_gpu
    if kind == "gelu":
        return name, specs, F.gemm_bias_gelu_opt_f16_gpu, lambda x, w, b: F.gelu_erf_f16_gpu(F.gemm_bias_f16_gpu(x, w, b))
    specs.append((f16, (m, n), 1.0))
    if kind == "bias_add":
        return name, specs, F.gemm_bias_add_opt_f16_gpu, lambda x, w, b, r: F.add_f16_gpu(r, F.gemm_bias_f16_gpu(x, w, b))
    if kind == "clamp":
        return (name, specs, lambda x, w, b, r: F.gemm_bias_add_clamp_opt_f16_gpu(x, w, b, r, 64504.0),
                lambda x, w, b, r: F.add_clamp_f16_gpu(r, F.gemm_bias_f16_gpu(x, w, b), lim=64504.0))
    raise ValueError(kind)


def swiglu_case(name, m, k, n):
    s = 1 / np.sqrt(k)
    specs = [(f16, (m, k), 1.0), (f16, (k, 2 * n), s), (f16, (k, n), s), (f16, (k, n), s)]
    return (name, specs, lambda x, w, wg, wu: F.gemm_swiglu_opt_f16_gpu(x, w),
            lambda x, w, wg, wu: F.silu_mul_f16_gpu(F.gemm_f16_gpu(x, wg), F.gemm_f16_gpu(x, wu)))


def qkr_case(name, t, pos):
    cap = pos + t

    def opt(qkv, qp, kp, vp, qg, kg, p):
        kc, vc = (lk.persistent_buffer(f16, [cap, 1024], device=DEV) for _ in range(2))
        return F.qknorm_rope_kv_opt_f16_gpu(qkv, qg, kg, p, kc, vc)

    def basic(qkv, qp, kp, vp, qg, kg, p):
        kc, vc = (lk.persistent_buffer(f16, [cap, 1024], device=DEV) for _ in range(2))
        k = F.rope_f16_gpu(F.rmsnorm_heads_f16_gpu(kp, kg), p)
        F.kv_write_f16_gpu(kc, vc, k, vp, p)
        return F.rope_f16_gpu(F.rmsnorm_heads_f16_gpu(qp, qg), p)

    specs = [(f16, (t, 4096), 2.0), (f16, (t, 2048), 2.0), (f16, (t, 1024), 2.0), (f16, (t, 1024), 1.0),
             (f16, (128,), 0.5), (f16, (128,), 0.5), ("pos", pos)]
    return name, specs, opt, basic


def gqa_case(name, t, pos):
    cap = pos + t
    specs = [(f16, (t, 2048), 1.0), (f16, (cap, 1024), 1.0), (f16, (cap, 1024), 1.0), ("pos", pos)]
    return name, specs, F.attention_gqa_opt_f16_gpu, F.attention_gqa_f16_gpu


def g4g_case(name, t, pos):
    cap = pos + t
    fn = lambda q, k, v, p: F.attention_g4_dec_f16_gpu(q, k, v, p, q_heads=32, kv_heads=4, scale=1.0)
    return name, [(f16, (t, 32 * 512), 0.05), (f16, (cap, 2048), 1.0), (f16, (cap, 2048), 1.0), ("pos", pos)], fn, fn


def g4g26_case(name, t, pos):
    # Gemma 4 26B-A4B global layer (hd 512, 16 q / 2 kv heads, G 8; 2026-12-19, L1 g4agq 1024@5120 at parity with MLX)
    cap = pos + t
    fn = lambda q, k, v, p: F.attention_g4_dec_f16_gpu(q, k, v, p, q_heads=16, kv_heads=2, scale=1.0)
    return name, [(f16, (t, 16 * 512), 0.05), (f16, (cap, 1024), 1.0), (f16, (cap, 1024), 1.0), ("pos", pos)], fn, fn


def q38a_case(name, t, pos):
    # Qwen3.8 27B full-attention layer (hd 256, 24 q / 4 kv heads, G 6; 2026-12-18): attention_g4_dec (G 6 flash
    # prefill rows >= g4.pf6_min_rows, LOKINFER_G4_PF6_BK picks the key tile)
    cap = pos + t
    fn = lambda q, k, v, p: F.attention_g4_dec_f16_gpu(q, k, v, p, q_heads=24, kv_heads=4, scale=1.0 / 16)
    return name, [(f16, (t, 24 * 256), 1.0), (f16, (cap, 1024), 1.0), (f16, (cap, 1024), 1.0), ("pos", pos)], fn, fn


def q40_gemv_case(name, k, n, geglu, m=1):
    # Gemma 4 31B Q4_0 GEMV (m = 1) / prefill GEMM (random nibbles, f16 scales per 32 values); geglu: [gate ; up]
    rows = 2 * n if geglu else n
    fn = F.gemm_geglu_q40_opt_f16_gpu if geglu else F.gemm_q40_opt_f16_gpu
    return name, [(f16, (m, k), 1.0), (u8, (rows, k // 2), 1.0), (f16, (rows, k // 32), 0.01)], fn, fn


def g4moe_case(name, m):
    # Gemma 4 26B-A4B routed experts (2026-12-19): moe_router_opt_g4 (ids from random h) + moe_experts_q40 (expert
    # GEMVs below moe.grouped_min_t rows, else lk_moe_map + the grouped gate_up / down GEMMs + lk_moe_wsum)
    d, e, f = 2816, 128, 704
    specs = [(f16, (m, d), 2.0), (f32, (e, d), 0.02), (f32, (d,), 1.0), (f32, (e,), 1.0),
             (u8, (e * 2 * f, d // 2), 1.0), (f16, (e * 2 * f, d // 32), 0.003), (u8, (e * d, f // 2), 1.0),
             (f16, (e * d, f // 32), 0.006)]

    def fn(h, rw, rs, pes, guq, gus, dnq, dns):
        ids, wts = F.moe_router_opt_g4_f32_gpu(h, rw, rs, pes, 8, 1e-6)
        return F.moe_experts_q40_f16_gpu(h, guq, gus, dnq, dns, ids, wts, e)
    return name, specs, fn, fn


def qk_case(name, fmt, k, n, m):
    # Qwen3.8 27B K-quant projection (random planar GGUF blocks: q nibbles [N, K / 2], q5k 5th bits [N, K / 8] / q6k
    # 2-bit highs [N, K / 4], meta per 256 values) through gemm_qk_opt (M = 1 GEMV, 2..16 few-row MMA, above: the steel
    # loader / dequant + f16 GEMM). Random meta bytes: f16 d / dmin may be inf / nan, fine for counters / timing.
    hb = {"q4k": 0, "q5k": k // 8, "q6k": k // 4}[fmt]
    mb = (20 if fmt != "q6k" else 20) * (k // 256)
    specs = [(f16, (m, k), 1.0), (u8, (n, k // 2), 1.0)] + ([(u8, (n, hb), 1.0)] if hb else []) + [(u8, (n, mb), 1.0)]
    fn = lambda x, *w: F.gemm_qk_opt_f16_gpu(fmt, x, w)
    return name, specs, fn, fn


def gqa8b_case(name, t, pos):
    """Llama 3.1 8B prefill attention (32 q heads, 8 kv heads, head dim 128): q [t, 4096], caches [cap, 1024]
    (2026-12-03, Mac own attention counters; run with LOKINFER_F16_ATTN_OWN=<variant> so the own kernel runs)."""
    cap = pos + t
    specs = [(f16, (t, 4096), 1.0), (f16, (cap, 1024), 1.0), (f16, (cap, 1024), 1.0), ("pos", pos)]
    return (name, specs, lambda q, k, v, p: F.attention_gqa_opt_f16_gpu(q, k, v, p, 32, 8),
            lambda q, k, v, p: F.attention_gqa_f16_gpu(q, k, v, p, 32, 8))


def window_case(name, s):
    specs = [(f16, (s, 3072), 1.0), (f16, (s, 1024), 1.0), (f16, (s, 1024), 1.0), (f16, (s, 1024), 1.0)]
    return (name, specs, lambda qkv, q, k, v: F.attention_window_qkv_opt_f16_gpu(qkv),
            lambda qkv, q, k, v: F.attention_window_f16_gpu(q, k, v))


def layernorm_case(name, m):
    """Encoder LayerNorm (D 1024): the opt and the basic op are the same kernel (layernorm_f16_gpu)."""
    specs = [(f16, (m, 1024), 1.0), (f16, (1024,), 0.1), (f16, (1024,), 0.1)]
    fn = lambda x, g, b: F.layernorm_f16_gpu(x, g, b, 1e-5)
    return name, specs, fn, fn


def lm_head_case(name):
    specs = [(f16, (1, 2048), 1.0), (f16, (151_936, 2048), 0.05)]
    return name, specs, F.lm_head_last_opt_f16_gpu, F.lm_head_last_f16_gpu


def cnn_case(name, n):
    co = 480
    specs = [(lk.f32, (n, 128, 100), 0.8), (f16, (co, 3, 3, 1), 0.5), (f16, (co,), 0.1),
             (f16, (co, 3, 3, co), 1.5 / np.sqrt(9 * co)), (f16, (co,), 0.1),
             (f16, (co, 3, 3, co), 1.5 / np.sqrt(9 * co)), (f16, (co,), 0.1), (f16, (16 * co, 1024), 1 / np.sqrt(7680))]
    return name, specs, F.audio_cnn_opt_f16_gpu, F.audio_cnn_f16_gpu


def iq4_case(name, k, n, m):
    # Qwen3.8 27B IQ4_XS projection (2026-12-18): planar q u8[N, K / 2] codebook indices + s f32[N, K / 32] through
    # gemm_iq4_opt (17+ rows: the steel tiles with the IQ4 B loader; LOKINFER_F16_IQ4_TILE forces a tile)
    specs = [(f16, (m, k), 1.0), (u8, (n, k // 2), 1.0), (f32, (n, k // 32), 0.01)]
    fn = lambda x, q, s: F.gemm_iq4_opt_f16_gpu(x, q, s)
    return name, specs, fn, fn


def gdn_rec_case(name, t):
    # Qwen3.8 27B Gated DeltaNet recurrence (2026-12-17): gdn_rec_opt over T tokens, 16 key / 48 value heads, fresh state
    # (pos 0); LOKINFER_Q38_GDN_REC / _CHUNK select the kernel
    hk, hv = 16, 48
    specs = [(f16, (t, (2 * hk + hv) * 128), 1.0), (f16, (t, hv), 1.0), (f16, (t, hv), 1.0), (f32, (hv,), 0.1),
             (f32, (hv,), 1.0), ("pos", 0)]

    def fn(y, b, a, A, dt, pos):
        st = lk.persistent_buffer(f32, [hv * 128, 128], device="gpu")
        return F.gdn_rec_opt_f16_gpu(y, b, a, A, dt, st, pos, hk=hk)
    return name, specs, fn, fn


def cases(iphone: bool):
    out = []
    for m in (1, 44, 401, 2048):
        out.append(gemm_case(f"gemm qkv M={m} [2048x4096]", m, 2048, 4096, "plain"))
    for m in (1, 2048):
        out.append(gemm_case(f"gemm_add o M={m} [2048x2048]", m, 2048, 2048, "add"))
        out.append(swiglu_case(f"gemm_swiglu M={m} [2048x2x6144]", m, 2048, 6144))
        out.append(gemm_case(f"gemm_add down M={m} [6144x2048]", m, 6144, 2048, "add"))
    na = 3900  # encoder rows of the 300 s clip
    out.append(gemm_case(f"gemm_bias enc qkv M={na} [1024x3072]", na, 1024, 3072, "bias"))
    out.append(gemm_case(f"gemm_bias_add enc o M={na} [1024x1024]", na, 1024, 1024, "bias_add"))
    out.append(gemm_case(f"gemm_bias_gelu enc fc1 M={na} [1024x4096]", na, 1024, 4096, "gelu"))
    out.append(gemm_case(f"gemm_bias_add_clamp enc fc2 M={na} [4096x1024]", na, 4096, 1024, "clamp"))
    out.append(lm_head_case("lm_head_last V=151936 D=2048"))
    out.append(qkr_case("qknorm_rope_kv T=1 pos=1850", 1, 1850))
    out.append(qkr_case("qknorm_rope_kv T=2048 pos=0", 2048, 0))
    for pos in (52, 1850, 4900) + (() if iphone else (20_000,)):
        out.append(gqa_case(f"attention_gqa decode pos={pos}", 1, pos))
    out.append(gqa_case("attention_gqa prefill T=2048 pos=0", 2048, 0))
    out.append(gqa_case("attention_gqa prefill T=401 pos=3517", 401, 3517))
    for pos in (0, 2048, 6144):
        out.append(gqa8b_case(f"attention_gqa llama8b T=2048 pos={pos}", 2048, pos))
    # Llama 3.1 8B decode attention at long context (2026-12-07, Mac decode C=16384 at ~61 % of DRAM bandwidth; run with
    # LOKINFER_F16_ATTN_KPS=1024 LOKINFER_F16_ATTN_DECODE_FULL_GQA=0 for the llama3 mac-gpu rule)
    for pos in (4096, 16384):
        out.append(gqa8b_case(f"attention_gqa llama8b decode pos={pos}", 1, pos))
    # Llama 3.1 8B prefill GEMMs (2026-12-03, Mac own GEMM counters; LOKINFER_F16_GEMM_OWN=1 selects the own kernels)
    out.append(gemm_case("gemm llama8b qkv M=2048 [4096x6144]", 2048, 4096, 6144, "plain"))
    out.append(gemm_case("gemm_add llama8b down M=2048 [14336x4096]", 2048, 14336, 4096, "add"))
    # Gemma 4 global (hd 512, 4 kv heads) prefill attention (2026-12-15, L1 g4ag 1024@1024 loser: blocked path counters)
    out.append(g4g_case("attention_g4 global T=1024 pos=1024", 1024, 1024))
    out.append(g4g26_case("attention_g4 26b global T=1024 pos=4096", 1024, 4096))
    # Gemma 4 26B-A4B routed experts (2026-12-19, L1 moe 512 at parity with MLX)
    for m in (1, 128, 512, 1024):
        out.append(g4moe_case(f"moe_experts g4moe M={m}", m))
    # the same gate_up shape as one dense Q4_0 GEMM (2026-12-19: the expert GEMMs' 5.9 vs the dense GEMMs' 8.5 TFLOPS)
    out.append(q40_gemv_case("gemm_q40 g26 expert-gu M=2048 [2816x1408]", 2816, 1408, False, 2048))
    out.append(q40_gemv_case("gemm_q40 g26 qkv M=51 [2816x8192]", 2816, 8192, False, 51))  # G26X.5 thinnest L1 cell
    # Gemma 4 decode Q4_0 GEMVs (2026-12-15: issue-bound at the sustained decode clock)
    out.append(q40_gemv_case("gemv_q40 g4 gateup M=1 [5376x2x21504]", 5376, 21504, True))
    out.append(q40_gemv_case("gemv_q40 g4 down M=1 [21504x5376]", 21504, 5376, False))
    for m in (128, 1024):
        out.append(q40_gemv_case(f"gemm_q40 g4 gateup M={m} [5376x2x21504]", 5376, 21504, True, m))
    # Gemma 4 prefill: Q4_0 GEMM vs a plain f16 GEMM of the same shape (2026-12-15: the dequant loader's cost)
    for m in (128, 1024):
        out.append(q40_gemv_case(f"gemm_q40 g4 gu-plain M={m} [5376x43008]", 5376, 43008, False, m))
        out.append(gemm_case(f"gemm f16 g4 gu-plain M={m} [5376x43008]", m, 5376, 43008, "plain"))
    # Qwen3.8 27B UD-Q5_K_M (2026-12-17): K-quant prefill GEMMs at 128 rows vs the f16 GEMM of the same shape
    for fmt in ("q4k", "q5k", "q6k"):
        out.append(qk_case(f"gemm_{fmt} q38 gate M=128 [5120x17408]", fmt, 5120, 17408, 128))
    out.append(gemm_case("gemm f16 q38 gate M=128 [5120x17408]", 128, 5120, 17408, "plain"))
    out.append(qk_case("gemm_q6k q38 nk12288 M=128 [5120x12288]", "q6k", 5120, 12288, 128))  # closest L1 margin (0.99)
    # Qwen3.8 decode GEMVs (2026-12-18): the largest decode costs under the sustained ~700 MHz GPU clock
    for fmt in ("q5k", "q6k"):
        out.append(qk_case(f"gemm_{fmt} q38 gate M=1 [5120x17408]", fmt, 5120, 17408, 1))
        out.append(qk_case(f"gemm_{fmt} q38 down M=1 [17408x5120]", fmt, 17408, 5120, 1))
    # Qwen3.8 prefill 16 (2026-12-19): the few-row kernel, 70 % of the 16-token forward
    for fmt in ("q5k", "q6k"):
        out.append(qk_case(f"gemm_{fmt} q38 o M=16 [6144x5120]", fmt, 6144, 5120, 16))
    for m in (32, 128):
        out.append(iq4_case(f"gemm_iq4 q38 z M={m} [5120x6144]", 5120, 6144, m))
        out.append(gemm_case(f"gemm f16 q38 z M={m} [5120x6144]", m, 5120, 6144, "plain"))
    for t in (16, 512):
        out.append(gdn_rec_case(f"gdn_rec q38 T={t}", t))
    for t in (128, 2048):
        out.append(q38a_case(f"attention q38 T={t} pos=0", t, 0))
    if not iphone:
        out.append(gqa_case("attention_gqa prefill T=2048 pos=13570", 2048, 13_570))
    for s in (3900,) + (() if iphone else (15_600,)):
        out.append(window_case(f"attention_window S={s}", s))
    for n in (5, 30):
        out.append(cnn_case(f"audio_cnn n={n}", n))
    for m in (104, 1455):  # S10 L1: encoder LayerNorm loses to MLX at <= 383 rows (latency)
        out.append(layernorm_case(f"layernorm enc M={m} [1024]", m))
    return out


def build(fn, specs, reps=1):
    types = [TT(i64, 1) if s[0] == "pos" else TT(s[0], *s[1]) for s in specs]

    def wrapped(*xs):
        if DEV == "cpu":
            return tuple(fn(*xs) for _ in range(reps))
        gx = [x if s[0] == "pos" else lk.ops.to_gpu(x) for x, s in zip(xs, specs)]
        outs = [fn(*gx) for _ in range(reps)]  # all on the GPU first: one segment
        return tuple(lk.ops.to_cpu(o) for o in outs)

    return lk.compile(wrapped, input_types=types)


def mac_arrays(specs, seed=0):
    r = np.random.default_rng(seed)
    return [np.array([s[1]], np.int64) if s[0] == "pos" else
            r.integers(0, 256, s[1], dtype=np.uint8) if s[0] is u8 else
            (s[2] * r.standard_normal(s[1])).astype(np.float16 if s[0] is f16 else np.float32) for s in specs]


def mac_inputs(specs, seed=0):
    return [lk.from_numpy(a) for a in mac_arrays(specs, seed)]


def iphone_inputs(dev, specs):
    """pos inline; f32 generated on the device; f16 (the device's generator has no f16) stored once as blobs (kept by
    the phone across sessions)."""
    from lokinfer.remote import Generated

    out = []
    for i, (s, a) in enumerate(zip(specs, mac_arrays(specs))):
        if s[0] == "pos":
            out.append(a)
        elif s[0] is f16:
            out.append(dev.put_tensor(a))
        else:
            out.append(Generated(s[1], seed=i + 1, dtype=np.float32, b=s[2]))
    return out


def connect_iphone():
    from lokinfer.remote import RemoteDevice

    from lokinfer import localconfig
    udid = os.environ.get("LOKINFER_IPHONE") or localconfig.get("iphone_udid")  # the configured test phone first
    if not udid:
        out = subprocess.run(["xcrun", "devicectl", "list", "devices"], capture_output=True, text=True).stdout
        udid = next(m.group(0) for line in out.splitlines() if "physical" in line and "unavailable" not in line
                    for m in [re.search(r"[0-9A-F]{8}-[0-9A-F]{16}", line)] if m)
    return RemoteDevice.connect(f"{udid}.coredevice.local", timeout=900.0)


def time_iphone(dev, model, inputs):
    mid = dev.load(model)
    _, _, ts = dev.run2(mid, inputs, return_outputs=False, warmup=3, iters=3)
    per = float(np.median(ts)) / 1e9
    iters = int(min(200, max(10, 2.0 / max(per, 1e-6))))
    _, _, ts = dev.run2(mid, inputs, return_outputs=False, warmup=5, iters=iters)
    return float(np.median(ts)) / 1e6


def mps_gemms():
    import torch

    print("torch MPS f16 matmul (MPSGraph), x [M, K] @ w [K, N], same timing protocol:")
    for m, k, n in [(1, 2048, 4096), (1, 6144, 2048), (44, 2048, 4096), (401, 2048, 4096), (2048, 2048, 4096),
                    (2048, 2048, 12288), (3900, 1024, 4096), (3900, 4096, 1024)]:
        x = torch.randn(m, k, dtype=torch.float16, device="mps")
        w = (torch.randn(k, n, dtype=torch.float16, device="mps") / k ** 0.5)

        def run():
            torch.mm(x, w)
            torch.mps.synchronize()

        t = timeit(run)["median_ms"]
        print(f"  M={m} K={k} N={n}: {t:.3f} ms  ({2 * m * k * n / t / 1e9:.2f} TFLOP/s)", flush=True)


def llama_attn_ab(iphone: bool, variants, rounds=3):
    """Llama 3.2 1B prefill attention (T = 2048 chunks at pos 0 / 2048 / 4096 / 6144; 32 q heads, 8 kv heads, hd 64),
    the f16.attn_tensor_variant arms interleaved per round (research 2026-11-29, docs/impl-notes/
    llama3-iphone-prefill-attention-research.md). Prints ms and the causal attention TF/s per arm (median of rounds)."""
    t, hq, hkv, hd = 2048, 32, 8, 64
    res = {}
    dev = connect_iphone() if iphone else None
    for pos in (0, 2048, 4096, 6144):
        cap = pos + t
        specs = [(f16, (t, hq * hd), 1.0), (f16, (cap, hkv * hd), 1.0), (f16, (cap, hkv * hd), 1.0), ("pos", pos)]
        ins = iphone_inputs(dev, specs) if dev else mac_inputs(specs)
        types = [TT(i64, 1) if s_[0] == "pos" else TT(s_[0], *s_[1]) for s_ in specs]
        models = {}
        for v in variants:
            def fn(q, k, vv, p, _v=v):
                return lk.ops.to_cpu(F.attention_gqa_opt_f16_gpu(lk.ops.to_gpu(q), lk.ops.to_gpu(k),
                                                                 lk.ops.to_gpu(vv), p, hq, hkv))
            models[v] = lk.compile(fn, input_types=types, options={"f16.attn_tensor_variant": v})
        # causal FLOPs: QK^T + PV over the visible keys of each row
        flops = 4.0 * hq * hd * sum(pos + i + 1 for i in range(t))
        for r in range(rounds):
            for v in (variants if r % 2 == 0 else variants[::-1]):
                ms = time_iphone(dev, models[v], ins) if dev else timeit(lambda: models[v](*ins))["median_ms"]
                res.setdefault((pos, v), []).append(ms)
        st = ""
        if dev:
            ds = dev.state()
            st = f"  [{ds.get('thermal')}{', LPM' if ds.get('low_power_mode') else ''}]"
        base = float(np.median(res[(pos, variants[0])]))
        for v in variants:
            ms = float(np.median(res[(pos, v)]))
            print(f"llama1b attn T=2048 pos={pos:5d} variant {v}: {ms:8.3f} ms  {flops / ms / 1e9:6.2f} TF/s  "
                  f"{100 * (ms / base - 1):+6.1f} %  runs {['%.3f' % x for x in res[(pos, v)]]}{st}", flush=True)
    if dev:
        dev.close()


def small_t_ab(iphone: bool, rounds=3):
    """Small T on a long cache (warm turns): attention_gqa_opt with the default T > 1 kernel vs f16.attn_small_t_rows
    (T <= 8) vs f16.attn_split_flash_max_t (key-split flash), Llama 3.2 1B heads (32 / 8, hd 64), arms interleaved
    (2026-11-29; Mac: rows -37..-74 %, key split -30..-52 % at pos 4096..8000)."""
    hq, hkv, hd = 32, 8, 64
    AO = {"base": {"f16.attn_small_t_rows": "0", "f16.attn_split_flash_max_t": "0"},
          "rows": {"f16.attn_small_t_rows": "8", "f16.attn_split_flash_max_t": "0"},
          "ksplit": {"f16.attn_small_t_rows": "0", "f16.attn_split_flash_max_t": "64"}}
    dev = connect_iphone() if iphone else None
    for pos in (1200, 4096, 8000):
        for t in (4, 8, 16, 32, 48):
            cap = pos + t
            specs = [(f16, (t, hq * hd), 1.0), (f16, (cap, hkv * hd), 1.0), (f16, (cap, hkv * hd), 1.0), ("pos", pos)]
            ins = iphone_inputs(dev, specs) if dev else mac_inputs(specs)
            types = [TT(i64, 1) if s_[0] == "pos" else TT(s_[0], *s_[1]) for s_ in specs]

            def fn(q, k, vv, p):
                return lk.ops.to_cpu(F.attention_gqa_opt_f16_gpu(lk.ops.to_gpu(q), lk.ops.to_gpu(k),
                                                                 lk.ops.to_gpu(vv), p, hq, hkv))
            arms = {k: lk.compile(fn, input_types=types, options=o) for k, o in AO.items() if not (k == "rows" and t > 8)}
            res = {k: [] for k in arms}
            for r in range(rounds):
                for k in (list(arms) if r % 2 == 0 else list(arms)[::-1]):
                    res[k].append(time_iphone(dev, arms[k], ins) if dev else timeit(lambda: arms[k](*ins))["median_ms"])
            b = float(np.median(res["base"]))
            st = ""
            if dev:
                ds = dev.state()
                st = f"  [{ds.get('thermal')}]"
            print(f"small-T pos={pos:5d} T={t:3d}: base {b:7.3f} ms  " + "  ".join(
                f"{k} {np.median(v):7.3f} ({100 * (np.median(v) / b - 1):+6.1f} %)" for k, v in res.items() if k != "base")
                + st, flush=True)
    if dev:
        dev.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small-t-ab", action="store_true", help="small-T attention arms (warm turns on a long cache)")
    ap.add_argument("--llama-attn-ab", default="", help="comma list of f16.attn_tensor_variant arms (e.g. 0,1,2,3)")
    ap.add_argument("--iphone", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="the CPU ops instead of the GPU ones")
    ap.add_argument("--only", default="")
    ap.add_argument("--mps", action="store_true")
    ap.add_argument("--opt-only", action="store_true", help="time only the optimized op (kernel A/B runs)")
    a = ap.parse_args()
    global DEV
    DEV = "cpu" if a.cpu else "gpu"
    print(machine_state(), "device:", DEV, flush=True)
    if a.small_t_ab:
        small_t_ab(a.iphone)
        return
    if a.llama_attn_ab:
        llama_attn_ab(a.iphone, a.llama_attn_ab.split(","))
        return
    dev = None
    for name, specs, opt, basic in cases(a.iphone):
        if a.only not in name:
            continue
        if a.iphone:  # a fresh session per case: its models (and their arenas) are freed with it
            if dev:
                dev.close()
            dev = connect_iphone()
        ins = iphone_inputs(dev, specs) if dev else mac_inputs(specs)

        def measure(fn):
            m = build(fn, specs)
            t1 = time_iphone(dev, m, ins) if dev else timeit(lambda: m(*ins), min_warm_s=0.3, min_run_s=0.5)["median_ms"]
            reps = int(min(8, max(1, np.ceil(5.0 / t1))))
            if reps == 1:
                return t1
            m = build(fn, specs, reps)
            t = time_iphone(dev, m, ins) if dev else timeit(lambda: m(*ins))["median_ms"]
            return t / reps

        to = measure(opt)
        tb = float("nan") if a.opt_only else measure(basic)
        st = ""
        if dev:  # the phone's state after the case (heat throttles; Low Power Mode throttles more)
            ds = dev.state()
            st = f"  [{ds.get('thermal')}{', LPM' if ds.get('low_power_mode') else ''}]"
        print(f"{name:48s} basic {tb:9.3f} ms  opt {to:9.3f} ms  {tb / to:6.2f}x{st}", flush=True)
    if a.mps and not dev:
        mps_gemms()


if __name__ == "__main__":
    main()
