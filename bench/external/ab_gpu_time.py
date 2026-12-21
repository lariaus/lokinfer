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
  MODEL=gemma4: Gemma 4 31B QAT Q4_0 (D 5376, FF 21504; Q4_0 = MLX affine 4-bit group 32 with biases -8 d: both
        engines read the SAME bytes). CASE q | qg | qkv | qkg | oq | og | gateup | mlp | head (make_g4); ROWS 1 = decode
        (dependent chains, CHAIN default 16, weights rotated over distinct copies so every link reads DRAM), ROWS > 1 =
        prefill (CHAIN default 4). MLX side = mlx-lm gemma4_text: rms_norm, quantized_matmul per Linear, gelu_approx * up.
        CASE g4as | g4ag (ROWS = T:POS,...): sliding / global attention (make_g4_attn).
  MODEL=gemma4moe: Gemma 4 26B-A4B QAT Q4_0 (D 2816, FF 2112, q 16 heads, kv 8 sliding / 2 global): the MODEL=gemma4
        cases at these shapes (gateup alone does not chain: FF < D, use mlp) + CASE moe = router + experts (make_g4moe). CASE g4asq | g4agq (ROWS =
        1:POS): the decode attention input + attention (make_g4_attnq: ours attention_qkv_g4_dec from the raw qkv row,
        MLX mlx-lm gemma4_text Attention: rms_norm q / k / v, rope, cache slice update, sdpa).
  MODEL=wav2vec2: wav2vec2-base-960h opt graph (models/wav2vec2/model.py _graph_opt, f32 activations) vs mlx-audio's
        model code (stt/models/wav2vec/wav2vec.py + mms head) in fp16 under mx.compile (the recorded fastest reference:
        fp16-compiled). ROWS = clip seconds (1 / 5 / 10 / 20 / 30 -> T = 49 / 249 / 499 / 999 / 1499 frames). Real
        checkpoint weights (layer 0) on both sides. CASE fe (conv0 + GroupNorm + GELU + conv1-6 + GELU, chained through a
        view of the output as the next wave) | fp (LayerNorm + projection) | pos (positional conv + add + LayerNorm) |
        qkv | mha (qkv -> attention pair; attention = mha minus qkv; not 'attn': the Llama row parser) | out (+ residual + LayerNorm) | fc1 (+ GELU) |
        fc2 (+ residual + LayerNorm) | head (fc2 -> head pair; head = head minus fc2).
"""
import json, os, re, shutil, signal, statistics, subprocess, sys, threading, tempfile, time
from pathlib import Path

import numpy as np
import mlx.core as mx
import lokinfer as lk
from lokinfer import _lokinfer as C
from lokinfer.ops import f16_gpu as F

case = sys.argv[1]
rows = [tuple(int(x) for x in v.split(":")) if case in ("attn", "ropekv", "scatter", "lmattn", "g4as", "g4ag", "g4asq", "g4agq", "q38a", "moex") else int(v) for v in sys.argv[2].split(",")]
blocks = int(sys.argv[3]) if len(sys.argv) > 3 else 8
max_calls = int(os.environ.get("MAX_CALLS", "20" if case in ("emb", "scatter", "addpos", "embdev", "rms") else "60"))  # tiny ops: dispatch count = xctrace save time
block_s, gap_s = float(os.environ.get("BLOCK_S", "0.2")), float(os.environ.get("GAP_S", "0.01"))  # 2026-12-09: blocks are found by CPU windows, so idle gaps are only jitter; 0.1-0.4 s idle gaps let the GPU clock drop between blocks (time stopped scaling with the work, per-pair spread 0.4..1.3)
# CHAIN > 1 (decode, rows = 1 only): that many DEPENDENT calls per evaluation / compiled graph -- the next call's input is
# a zero-cost view of the previous output (first 4096 columns; MLX: a slice): a busy GPU as inside a forward pass,
# times reported per call. CASE mlp = gate|up -> down pairs (down cannot chain alone).
chain = int(os.environ.get("CHAIN", "1"))
MODEL = os.environ.get("MODEL", "llama3")
# REF=llamacpp (G26X.3, 2026-12-19): the reference side is llama.cpp's own ggml graph for the op (bench/external/
# ggml_ref.py: the same ops as its model code, run on its Metal backend in this process; GPU time from the same trace).
# Cases with a llama.cpp builder: MODEL=gemma4 / gemma4moe q qg qkv qkg oq og mlp head moe. Default: MLX.
REF = os.environ.get("REF", "mlx")


def _mn5_options():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from models.mn5.model import MN5_OPTIONS
    return {k: str(v) for k, v in MN5_OPTIONS.items()}


ENC = MODEL == "qwen3-asr-enc"
_all = (lk.runtime_options("qwen38", "mac-gpu") if MODEL == "qwen38"  # 2026-12-18: the model's tuned settings (f16.q8_splitk)
        else lk.runtime_options("gemma4moe", "mac-gpu") if MODEL == "gemma4moe"  # 2026-12-19: early_commit 0 + work budget
        else _mn5_options() if MODEL == "mn5"  # 2026-12-20: the MN5 model's settings (models/mn5/model.py MN5_OPTIONS)
        else lk.runtime_options("qwen3_asr" if MODEL.startswith("qwen3-asr") else "llama3", "mac-gpu") if MODEL != "gemma4" else {})
opts = {k: v for k, v in _all.items() if not k.startswith("model.") and ":" not in k}  # "encoder:" keys: another graph's
# OPTS="k=v,k=v" (2026-12-20): extra / overriding runtime settings for our arm (option races on one cell)
opts.update(dict(kv.split("=", 1) for kv in os.environ.get("OPTS", "").split(",") if kv))
if ENC:  # the encoder graph is compiled with its scoped keys over the unscoped ones
    opts.update({k.split(":", 1)[1]: v for k, v in _all.items() if k.startswith("encoder:")})
# Matched command-buffer structure (2026-12-18, MODEL=qwen38 cells recorded from 05:35): our arm runs its chain in one
# command buffer, as MLX's eval does for a chain this size. The runtime's early commit (gpu.early_commit 2, growth 4:
# a 48-kernel chain = 4 command buffers) is a wall-time feature (the GPU starts while the CPU encodes the rest); in a
# GPU-time race it only adds GPU idle while the CPU encodes the next segment (q80 alpha decode: 2.9 -> 1.9 us per call
# at CHAIN 48, every kernel unchanged). Measured at Level 2. L1_EARLY_COMMIT=1 keeps the runtime's policy.
if MODEL == "qwen38" and os.environ.get("L1_EARLY_COMMIT") != "1":
    opts.setdefault("gpu.early_commit", "0")
if MODEL == "wav2vec2":  # no tuned settings yet; one command buffer per chain as MLX's eval (see the qwen38 note)
    opts = {} if os.environ.get("L1_EARLY_COMMIT") == "1" else {"gpu.early_commit": "0"}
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
if MODEL in ("gemma4", "qwen38", "gemma4moe"):
    D, FF, EPS = {"gemma4": (5376, 21504, 1e-6), "qwen38": (5120, 17408, 1e-6), "gemma4moe": (2816, 2112, 1e-6)}[MODEL]
    if "CHAIN" not in os.environ:
        chain = 16 if all((r[0] if isinstance(r, tuple) else r) == 1 for r in rows) else 4


def make_q38(m):
    """Qwen3.8 27B UD-Q5_K_M projections (models/qwen38/model.py opt graph): CASE = FMT:PROJ (FMT q4k | q5k | q6k | q80 | iq4 (MLX side: 4-bit g32),
    PROJ q | qgate | k | v | qkv | z | gate | up | alpha | ba) or FMT:PAIR for the projections whose N < K, raced as the
    model's dependent pair (zout = z -> out, gatedown = gate -> down, qo = qgate -> o; both matrices in FMT). Ours:
    gemm_qk_opt / gemm_q80_opt on lossless planar GGUF blocks (random raw blocks through models/llama3/gguf.py). MLX:
    the model's MLX conversion = quantized_matmul affine group 32 at the same bits (q6k -> 6, q80 -> 8). Chains of
    CHAIN dependent links (the next x = a view of the first m * K values of the output), weights rotated over distinct
    copies (>= 256 MB per matrix kind) so every link reads DRAM. ba (2026-12-18): ours = the model's packed beta |
    alpha projection (one N = 96 GEMM), MLX = mlx-lm qwen3_5's separate in_proj_b and in_proj_a (two N = 48)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from models.llama3 import gguf
    from lokinfer.graph import current_graph
    fmt, proj = case.split(":")
    Dq, FFq = 5120, 17408
    mats = {"q": (6144, Dq), "qgate": (6144, Dq), "k": (1024, Dq), "v": (1024, Dq), "qkv": (10240, Dq), "z": (6144, Dq),
            "out": (Dq, 6144), "gate": (FFq, Dq), "up": (FFq, Dq), "down": (Dq, FFq), "o": (Dq, 6144), "alpha": (48, Dq), "ba": (96, Dq),
            "head": (248320, Dq)}  # head (2026-12-18): ours lm_head_last_qk_opt (last row, f32 logits), MLX the last row
    mats["mn5ba"] = (96, 3072)  # MN5 packed [beta 72 | alpha 24] (2026-12-21); MLX: the two projections
    mats["mn5kvi"] = (640, 3072)  # MN5 packed [k 256 | v 256 | indexer k 128] (2026-12-21); MLX: the three
    # FMT:nkN_K = any shape (e.g. another model's projection on the same kernels); nkN_Kr2 (2026-12-21, MN5 up
    # projections): + the clamped squared ReLU relu(16 tanh(y / 16))^2: ours gemm_relu2c_q80_opt (fused), MLX
    # quantized_matmul + the activation through mx.compile (one fused elementwise kernel)
    act_r2 = proj.startswith("nk") and proj.endswith("r2")
    if proj.startswith("nk"):
        nn, kk = (int(v) for v in proj[2:].removesuffix("r2").split("_"))
        mats[proj] = (nn, kk)
    ops = {"zout": ["z", "out"], "gatedown": ["gate", "down"], "qo": ["qgate", "o"]}.get(proj, [proj])
    bits = {"q4k": 4, "q5k": 5, "q6k": 6, "q80": 8, "iq4": 4}[fmt]
    bpw = {"q4k": 4.5, "q5k": 5.5, "q6k": 6.5625, "q80": 8.5, "iq4": 4.25}[fmt]
    rng = np.random.default_rng(m)
    raw_b = {"q4k": 144, "q5k": 176, "q6k": 210}

    def planes(n, k):
        if fmt == "iq4":  # IQ4_XS blocks (136 B per 256: f16 d, 6-bit scales, indices) -> the fold's (q, s f32)
            b = rng.integers(0, 256, size=(n, k // 256, 136), dtype=np.uint8)
            b[:, :, 0:2] = (np.abs(rng.standard_normal((n, k // 256))) * 2e-5 + 1e-7).astype(np.float16).reshape(n, -1, 1).view(np.uint8)
            from models.qwen38 import model as q38m
            pl = q38m._planar("IQ4_XS", b.reshape(n, -1))[1]
            return pl["q"], pl["s"]
        if fmt == "q80":
            return (rng.integers(-127, 128, size=(n, k), dtype=np.int8),
                    (np.abs(rng.standard_normal((n, k // 32))) * 0.02 / np.sqrt(k / 64) + 1e-4).astype(np.float16))
        b = rng.integers(0, 256, size=(n, k // 256, raw_b[fmt]), dtype=np.uint8)
        if fmt == "q6k":
            b[:, :, 208:210] = (rng.standard_normal((n, k // 256)) * 3e-5).astype(np.float16).reshape(n, -1, 1).view(np.uint8)
        else:
            b[:, :, 0:2] = (np.abs(rng.standard_normal((n, k // 256))) * 4e-4 + 1e-6).astype(np.float16).reshape(n, -1, 1).view(np.uint8)
            b[:, :, 2:4] = (np.abs(rng.standard_normal((n, k // 256))) * 3e-3 + 1e-6).astype(np.float16).reshape(n, -1, 1).view(np.uint8)
        b = b.reshape(n, -1)
        return {"q4k": gguf.planar_q4_k, "q5k": gguf.planar_q5_k, "q6k": gguf.planar_q6_k}[fmt](b)

    def nw(name):
        n, k = mats[name]
        return max(1, min(chain, int(np.ceil(256e6 / (n * k * bpw / 8)))))
    LW, MW = {}, {}
    for name in ops:
        n, k = mats[name]
        LW[name], MW[name] = [], []
        for _ in range(nw(name)):
            LW[name].append(tuple(lk.from_numpy(np.ascontiguousarray(a), device="gpu") for a in planes(n, k)))
            parts = ([n // 2, n // 2] if name == "ba" else [72, 24] if name == "mn5ba" else [256, 256, 128]
                     if name == "mn5kvi" else [n])  # packed projections: MLX runs the separate ones
            MW[name].append(tuple((mx.array(rng.integers(0, 2**32, size=(nh, k * bits // 32), dtype=np.uint32)),
                                   mx.array((np.abs(rng.standard_normal((nh, k // 32))) * 1e-3).astype(np.float16)),
                                   mx.array((rng.standard_normal((nh, k // 32)) * 1e-3).astype(np.float16)))
                                  for nh in parts))
    mx.eval(*[a for v in MW.values() for t in v for w3 in t for a in w3])
    k_in = mats[ops[0]][1]
    xn = (rng.standard_normal((m, k_in)) * 0.5).astype(np.float16)
    mxx, lx = mx.array(xn), lk.from_numpy(xn, device="gpu")
    qmm0 = lambda x, w: mx.quantized_matmul(x, *w, transpose=True, group_size=32, bits=bits)
    r2 = mx.compile(lambda y: mx.square(mx.maximum(16 * mx.tanh(y / 16), 0)))
    qmm = (lambda x, w: r2(qmm0(x, w))) if act_r2 else qmm0
    flat_m = lambda o, kk: o.reshape(-1)[: m * kk].reshape(m, kk)
    side_ok = mats[ops[-1]][0] * 1 >= k_in  # the chain's next x is a view of the last output

    def f_mlx():
        x, side = mxx, []
        for j in range(chain):
            y = x
            ys = []
            for nm in ops:
                ws = MW[nm][j % len(MW[nm])]
                ys = [qmm(y[-1:] if nm == "head" else y, w3) for w3 in ws]
                y = ys[0]
            if side_ok:
                x = flat_m(y, k_in)
            else:  # alpha (N = 48) / ba: repeats on the same x (its output cannot feed the next link)
                side.extend(ys)
        mx.eval(x, *side)

    def gemm(x, w, nm=""):
        if nm == "head":
            return F.lm_head_last_qk_opt_f16_gpu(fmt, x, w)
        if fmt == "q80":
            return F.gemm_relu2c_q80_opt_f16_gpu(x, *w) if act_r2 else F.gemm_q80_opt_f16_gpu(x, *w)
        if fmt == "iq4":
            return F.gemm_iq4_opt_f16_gpu(x, *w)
        return F.gemm_qk_opt_f16_gpu(fmt, x, w)

    def own(x_, *ws):
        it = iter(ws)
        lw = {nm: [tuple(next(it) for _ in LW[nm][0]) for _ in LW[nm]] for nm in LW}
        g = current_graph()
        x, side = x_, []
        for j in range(chain):
            y = x
            for nm in ops:
                y = gemm(y, lw[nm][j % len(lw[nm])], nm)
            if side_ok:
                x = g.view(y, lk.TensorType(lk.f16, [m, k_in]))
            else:
                side.append(y)
        return (x, *side)
    a = [lx] + [t for nm in LW for tup in LW[nm] for t in tup]
    mod = lk.compile(own, input_types=[T(v) for v in a], options=opts)
    _save_lkm(mod, a)

    def f_own():
        mod(*a)
        C.gpu_sync()
    return f_mlx, f_own


def _save_lkm(mod, args):
    """SAVE_LKM=PATH (2026-12-18): also write our arm's compiled module (PATH.lkm) + its inputs (PATH.npz) for
    `prof-lokinfer trace PATH.lkm --inputs PATH.npz -d mac-gpu -t gpu-counters` (counters of the exact race cell)."""
    path = os.environ.get("SAVE_LKM")
    if not path:
        return
    # 2026-12-18 06:20: the arm's options travel in the file (the runtime applies them on load); without them the
    # trace profiled the default settings, not the raced arm (a q8_0 split-K arm traced as the unsplit 64x64 kernel)
    mod.save(path + ".lkm", runtime_options={"mac-gpu": {k: str(v) for k, v in opts.items()}})
    np.savez(path + ".npz", **{f"arg{i:03d}": v.numpy() for i, v in enumerate(args)})
    print(f"saved {path}.lkm + {path}.npz", file=sys.stderr)


def make_q38_small(m):
    """Qwen3.8 27B per-layer small ops (2026-12-18), CASE q38s:OP over m rows, CHAIN dependent calls (output -> next
    input) unless noted. Ours = the opt graph's op (models/qwen38/model.py); MLX = mlx-lm qwen3_5 / qwen3_next's:
      rms      rmsnorm_q38 over [m, 5120] (ln1 / ln2 / final) | mx.fast.rms_norm
      qnr      q: rmsnorm_rope_q38(q [m, 24 x 256], q_norm, pos) | fast.rope(dims 64)(fast.rms_norm(q heads))
               (MLX starts from the query heads: its q / gate split copy is left out)
      knr      the same for k [m, 4 x 256]
      sigmul   sigmoid_mul(att, gate) [m, 6144] | att * mx.sigmoid(gate)
      silumul  silu_mul(gate, up) [m, 17408] | mlx_lm swiglu (compiled silu(g) * u)
      kvw      kv_write of k, v [m, 1024] at pos 64 into a 4096-row cache (independent repeats) | KVCache slice update
               of [1, 4, cap, 256] keys + values
      emb      q4k embedding of m ids, vocab 248320 (independent repeats) | QuantizedEmbedding (4-bit g32 dequant)"""
    import glob
    mlp = sorted(glob.glob(str(Path.home() / "i/lokinfer-baselines/.venv-mlx/lib/python*/site-packages")))
    if mlp and mlp[-1] not in sys.path:
        sys.path.append(mlp[-1])
    from mlx_lm.models.activations import swiglu
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from models.qwen38 import model as q38m
    op = case.split(":")[1]
    rng = np.random.default_rng(m)
    Dm, eps, pos = 5120, 1e-6, 64
    fp = lambda a: lk.from_numpy(np.ascontiguousarray(a), device="gpu")
    if op in ("rms", "qnr", "knr"):
        heads = {"rms": 0, "qnr": 24, "knr": 4}[op]
        width = Dm if op == "rms" else heads * 256
        xn = (rng.standard_normal((m, width)) * 0.5).astype(np.float16)
        gw = Dm if op == "rms" else 256
        gn = (1 + 0.1 * rng.standard_normal(gw)).astype(np.float32)
        mxx, mg = mx.array(xn), mx.array(gn.astype(np.float16))
        mx.eval(mxx, mg)
        inv = q38m.rope_table()

        def f_mlx():
            o = mxx
            for _ in range(chain):
                if op == "rms":
                    o = mx.fast.rms_norm(o, mg, eps)
                else:
                    h = mx.fast.rms_norm(o.reshape(1, m, heads, 256), mg, eps).transpose(0, 2, 1, 3)
                    o = mx.fast.rope(h, 64, traditional=False, base=1e7, scale=1.0, offset=pos).reshape(m, width)
            mx.eval(o)
        lx, lg, lp, li = fp(xn), fp(gn), fp(np.array([pos], np.int64)), fp(inv)

        def own(x_, g_, p_, i_):
            for _ in range(chain):  # qnr / knr: the opt graph's fused head norm + RoPE (2026-12-18)
                x_ = F.rmsnorm_q38_f16_gpu(x_, g_, eps) if op == "rms" else F.rmsnorm_rope_q38_f16_gpu(x_, g_, p_, i_, eps)
            return x_
        args = [lx, lg, lp, li]
    elif op in ("sigmul", "silumul"):
        width = 6144 if op == "sigmul" else 17408
        an = (rng.standard_normal((m, width)) * 0.5).astype(np.float16)
        bn = (rng.standard_normal((m, width)) * 0.5).astype(np.float16)
        ma, mb = mx.array(an), mx.array(bn)
        mx.eval(ma, mb)

        def f_mlx():
            o = ma
            for _ in range(chain):
                o = o * mx.sigmoid(mb) if op == "sigmul" else swiglu(o, mb)
            mx.eval(o)
        opf = F.sigmoid_mul_f16_gpu if op == "sigmul" else F.silu_mul_f16_gpu

        def own(a_, b_):
            for _ in range(chain):
                a_ = opf(a_, b_)
            return a_
        args = [fp(an), fp(bn)]
    elif op == "kvw":
        cap = 4096
        kn = (rng.standard_normal((m, 1024)) * 0.5).astype(np.float16)
        vn = (rng.standard_normal((m, 1024)) * 0.5).astype(np.float16)
        mk = mx.array(kn).reshape(1, m, 4, 256).transpose(0, 2, 1, 3)
        mv = mx.array(vn).reshape(1, m, 4, 256).transpose(0, 2, 1, 3)
        cache = [mx.zeros((1, 4, cap, 256), mx.float16), mx.zeros((1, 4, cap, 256), mx.float16)]
        mx.eval(mk, mv, *cache)

        def f_mlx():  # mlx-lm KVCache: keys[..., prev:offset, :] = k (in place: the old array is donated)
            for _ in range(chain):
                cache[0][..., pos:pos + m, :] = mk
                cache[1][..., pos:pos + m, :] = mv
            mx.eval(*cache)
        lkc = lk.from_numpy(np.zeros((cap, 1024), np.float16), device="gpu", copy=True)
        lvc = lk.from_numpy(np.zeros((cap, 1024), np.float16), device="gpu", copy=True)

        def own(k_, v_, p_, kc_, vc_):
            for _ in range(chain):
                F.kv_write_f16_gpu(kc_, vc_, k_, v_, p_)
            return k_
        args = [fp(kn), fp(vn), fp(np.array([pos], np.int64)), lkc, lvc]
        mod = lk.compile(own, input_types=[T(a) for a in args[:3]] + [lk.MutableType(lk.f16, [cap, 1024])] * 2,
                         options=opts)

        def f_own():
            mod(*args)
            C.gpu_sync()
        return f_mlx, f_own
    elif op == "emb":
        from models.llama3 import gguf
        V = 248320
        b = rng.integers(0, 256, size=(V, Dm // 256, 144), dtype=np.uint8)
        b[:, :, 0:2] = (np.abs(rng.standard_normal((V, Dm // 256))) * 4e-4 + 1e-6).astype(np.float16).reshape(V, -1, 1).view(np.uint8)
        b[:, :, 2:4] = (np.abs(rng.standard_normal((V, Dm // 256))) * 3e-3 + 1e-6).astype(np.float16).reshape(V, -1, 1).view(np.uint8)
        pl = gguf.planar_q4_k(b.reshape(V, -1))
        del b
        ids = rng.integers(0, V, size=m).astype(np.int64)
        wq = mx.array(rng.integers(0, 2**32, size=(V, Dm * 4 // 32), dtype=np.uint32))
        ws = mx.array((np.abs(rng.standard_normal((V, Dm // 32))) * 1e-3).astype(np.float16))
        wb = mx.array((rng.standard_normal((V, Dm // 32)) * 1e-3).astype(np.float16))
        mi = mx.array(ids)
        mx.eval(wq, ws, wb, mi)

        def f_mlx():
            outs = [mx.dequantize(wq[mi], ws[mi], wb[mi], group_size=32, bits=4) for _ in range(chain)]
            mx.eval(*outs)
        lw = tuple(fp(a) for a in pl)

        def own(i_, *w_):
            return tuple(F.embedding_qk_opt_f16_gpu("q4k", i_, tuple(w_)) for _ in range(chain))
        args = [fp(ids)] + list(lw)
    else:
        raise SystemExit(f"q38s: unknown op {op}")
    mod = lk.compile(own, input_types=[T(a) for a in args], options=opts)

    def f_own():
        mod(*args)
        C.gpu_sync()
    return f_mlx, f_own


def make_q38_gdn(m):
    """Qwen3.8 Gated DeltaNet core over m tokens (after the projections, before out): ours = the opt graph's gdn_core_opt
    (conv -> v3 scan -> gated norm; T 1: one dispatch on the ring); MLX = mlx-lm qwen3_5 GatedDeltaNet's (concat state, depthwise conv1d, silu, split,
    normalize_qk, gated_delta_update (its packed Metal kernel), Qwen3NextRMSNormGated). m = 1: decode (states carried,
    pos 7); m > 1: a prefill chunk at pos 0 (fresh states). A link = one layer: its own conv / ssm state (NS copies of
    the 3 MB ssm state rotated, >= 48 MB so the states come from DRAM as in the model), z = the previous link's output
    (the dependency), qkv / b / a fixed per link copy."""
    import glob
    mlp = sorted(glob.glob(str(Path.home() / "i/lokinfer-baselines/.venv-mlx/lib/python*/site-packages")))
    if mlp and mlp[-1] not in sys.path:
        sys.path.append(mlp[-1])
    from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk
    from mlx_lm.models.activations import precise_swiglu
    import mlx.nn as nn
    HK, HV, DK, CD, ZD = 16, 48, 128, 10240, 6144
    T_, pos = m, (7 if m == 1 else 0)
    NS = 16
    rng = np.random.default_rng(m)
    qkv = [(rng.standard_normal((T_, CD)) * 0.5).astype(np.float16) for _ in range(NS)]
    bb = [(rng.standard_normal((T_, HV))).astype(np.float16) for _ in range(NS)]
    aa = [(rng.standard_normal((T_, HV))).astype(np.float16) for _ in range(NS)]
    convw = (rng.standard_normal((CD, 4)) * 0.3).astype(np.float32)
    A = rng.uniform(0.5, 8, HV).astype(np.float32)
    dt = (rng.standard_normal(HV) * 0.3).astype(np.float32)
    nw = (1 + 0.1 * rng.standard_normal(DK)).astype(np.float32)
    z0 = (rng.standard_normal((T_, ZD)) * 0.5).astype(np.float16)
    cst = [(rng.standard_normal((3, CD)) * 0.5).astype(np.float16) for _ in range(NS)]
    sst = [(rng.standard_normal((HV * DK, DK)) * 0.05).astype(np.float32) for _ in range(NS)]
    # MLX
    mq = [mx.array(v) for v in qkv]
    mb = [mx.array(v)[None] for v in bb]
    ma = [mx.array(v)[None] for v in aa]
    mcw = mx.array(convw.astype(np.float16)).reshape(CD, 4, 1)
    mA, mdt, mnw = mx.array(np.log(A)), mx.array(dt), mx.array(nw.astype(np.float16))
    mcs = [mx.array(v)[None] for v in cst]
    mss = [mx.array(v.reshape(HV, DK, DK)) for v in sst]
    mz = mx.array(z0)
    mx.eval(*mq, *mb, *ma, mcw, mA, mdt, mnw, *mcs, *mss, mz)

    def f_mlx():
        z = mz
        outs = []
        for j in range(chain):
            i = j % NS
            ci = mx.concatenate([mcs[i], mq[i][None]], axis=1)
            new_c = ci[:, -3:, :]
            co = nn.silu(mx.conv1d(ci, mcw, groups=CD))
            q, k, v = [t.reshape(1, T_, h, DK) for t, h in zip(mx.split(co, [HK * DK, 2 * HK * DK], -1), [HK, HK, HV])]
            q, k = normalize_qk(q, k, inv_scale=DK ** -0.5, eps=1e-6)
            o, st = gated_delta_update(q, k, v, ma[i], mb[i], mA, mdt, mss[i] if pos else None)
            zz = z.reshape(1, T_, HV, DK)
            y = precise_swiglu(o, zz, mx.fast.rms_norm(o, mnw, 1e-6))
            z = y.reshape(T_, ZD)
            outs += [new_c, st]
        mx.eval(z, *outs)
    # ours
    lq = [lk.from_numpy(v, device="gpu") for v in qkv]
    lb = [lk.from_numpy(v, device="gpu") for v in bb]
    la = [lk.from_numpy(v, device="gpu") for v in aa]
    lcw, lA, ldt, lnw = (lk.from_numpy(convw, device="gpu"), lk.from_numpy(-A, device="gpu"),
                         lk.from_numpy(dt, device="gpu"), lk.from_numpy(nw, device="gpu"))
    # ours: f16[4, CD] (2026-12-18): rows 0-2 = the linear history; q38.gdn_dec ring reads it as the ring (input row q
    # in slot q % 4: the same random history, another arrangement, the same work)
    lcs = [lk.from_numpy(np.concatenate([v, v[:1]]), device="gpu", copy=True) for v in cst]
    lss = [lk.from_numpy(v, device="gpu", copy=True) for v in sst]
    lz = lk.from_numpy(z0, device="gpu")
    lpos = lk.from_numpy(np.array([pos], np.int64))

    def own(z_, pos_, *xs):
        it = iter(xs)
        q_, b_, a_ = [next(it) for _ in range(NS)], [next(it) for _ in range(NS)], [next(it) for _ in range(NS)]
        cw_, A_, dt_, nw_ = next(it), next(it), next(it), next(it)
        cs_, ss_ = [next(it) for _ in range(NS)], [next(it) for _ in range(NS)]
        z = z_
        for j in range(chain):
            i = j % NS
            z = F.gdn_core_opt_f16_gpu(q_[i], cw_, cs_[i], b_[i], a_[i], A_, dt_, ss_[i], z, nw_, pos_, hk=HK)
        return z
    args = [lz, lpos] + lq + lb + la + [lcw, lA, ldt, lnw] + lcs + lss
    types = [T(lz), lk.TensorType(lk.i64, [1])] + [T(v) for v in lq + lb + la + [lcw, lA, ldt, lnw]] + \
            [lk.MutableType(lk.f16, [4, CD])] * NS + [lk.MutableType(lk.f32, [HV * DK, DK])] * NS
    mod = lk.compile(own, input_types=types, options=opts)

    def f_own():
        mod(*args)
        C.gpu_sync()
    return f_mlx, f_own


# Gemma 4 attention heads: 31B (q 32; sliding kv 16, global kv 4) / 26B-A4B (q 16; sliding kv 8, global kv 2)
G4_QH, G4_KVS, G4_KVG = (16, 8, 2) if MODEL == "gemma4moe" else (32, 16, 4)


def make_g4(m):
    """Gemma 4 31B Q4_0 projections as the opt graph runs them (models/gemma4/model.py _build_opt) vs mlx-lm's
    gemma4_text (rms_norm + one quantized_matmul per Linear + gelu_approx(gate) * up). A link of the chain = the case's
    ops on x; the next link's x = a zero-cost view of the first m * D elements of the case's main output (MLX: slice +
    reshape). Side outputs (k, v) are returned so they run (they read x as in the model). Weights: NW distinct random
    copies per matrix (>= 48 MB SLC in total), rotated over the links."""
    import mlx.nn as mnn
    from lokinfer.graph import current_graph
    rng = np.random.default_rng(m)
    qs, ks, qg, kg = G4_QH * 256, G4_KVS * 256, G4_QH * 512, G4_KVG * 512
    mats = {"q": (qs, D), "k": (ks, D), "v": (ks, D), "qg": (qg, D), "kg": (kg, D), "o": (D, qs),
            "og": (D, qg), "gateup": (2 * FF, D), "down": (D, FF), "head": (262144, D),
            "qkvf": (qs + 2 * ks, D), "qkf": (qg + kg, D)}  # ours: the model's fused [q ; k ; v] / [q ; k] (mlx-lm: separate)
    assert not (case == "gateup" and FF < D), "gateup alone chains through a view of D columns: use mlp when FF < D"
    ops = {"q": ["q"], "qg": ["qg"], "qkv": ["q", "k", "v"], "qkg": ["qg", "kg"], "oq": ["o", "q"], "og": ["og", "qg"],
           "gateup": ["gateup"], "mlp": ["gateup", "down"], "head": ["head"]}[case]
    lops = {"qkv": ["qkvf"], "qkg": ["qkf"]}.get(case, ops)  # our op list (MLX: ops)

    def nw(name):
        n, k = mats[name]
        return 1 if name == "head" else max(1, min(chain, int(np.ceil(256e6 / (n * k * 0.5625)))))
    W = {}
    for name in dict.fromkeys(ops + lops):
        n, k = mats[name]
        W[name] = []
        for _ in range(nw(name)):
            q = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
            d = (np.abs(rng.standard_normal((n, k // 32))) * 0.02 / np.sqrt(k / 64) + 1e-4).astype(np.float16)
            W[name].append((q, d))
    k_in = mats[ops[0]][1]
    xn = (rng.standard_normal((m, k_in)) * 0.5).astype(np.float16)
    gn = (1 + 0.1 * rng.standard_normal(D)).astype(np.float16)
    mtrip = lambda q, d: (mx.array(np.ascontiguousarray(q).view(np.uint32)), mx.array(np.ascontiguousarray(d)),
                          mx.array((-8 * d.astype(np.float32)).astype(np.float16)))
    # mlx-lm keeps gate_proj and up_proj as separate Linears
    MW = {nm: [((mtrip(q[:FF], d[:FF]), mtrip(q[FF:], d[FF:])) if nm == "gateup" else mtrip(q, d)) for q, d in v]
          for nm, v in W.items() if nm in ops}
    resn = (rng.standard_normal((m, D)) * 2).astype(np.float16)
    mxx, mg, mxres = mx.array(xn), mx.array(gn), mx.array(resn)
    mx.eval(mxx, mg, mxres, *[a for v in MW.values() for t in v for a in (t[0] + t[1] if isinstance(t[0], tuple) else t)])
    LW = {nm: [(lk.from_numpy(q, device="gpu"), lk.from_numpy(d, device="gpu")) for q, d in v] for nm, v in W.items()
          if nm in lops}
    lx, lg, lres = lk.from_numpy(xn, device="gpu"), lk.from_numpy(gn, device="gpu"), lk.from_numpy(resn, device="gpu")
    qmm = lambda x, w: mx.quantized_matmul(x, *w, transpose=True, group_size=32, bits=4)
    flat_m = lambda o, kk: o.reshape(-1)[: m * kk].reshape(m, kk)

    f_ref = None
    if REF == "llamacpp":
        import ggml_ref as GR
        f_ref = GR.make_dense(case, m, chain, D, FF, G4_QH, G4_KVS, G4_KVG, EPS)

    def f_mlx():
        x, side = mxx, []
        for j in range(chain):
            w = {nm: MW[nm][j % len(MW[nm])] for nm in MW}
            if case in ("q", "qg", "qkv", "qkg"):
                h = mx.fast.rms_norm(x, mg, EPS)
                outs = [qmm(h, w[nm]) for nm in ops]
                side += outs[1:]
                x = flat_m(outs[0], D)
            elif case in ("oq", "og"):  # o-proj -> post-norm + residual -> next input norm -> next q-proj
                y = qmm(x, w[ops[0]])
                hh = mxres + mx.fast.rms_norm(y, mg, EPS)
                side.append(hh)
                x = flat_m(qmm(mx.fast.rms_norm(hh, mg, EPS), w[ops[1]]), mats[ops[0]][1])
            elif case in ("gateup", "mlp"):
                h = mx.fast.rms_norm(x, mg, EPS)
                a_ = mnn.gelu_approx(qmm(h, w["gateup"][0])) * qmm(h, w["gateup"][1])
                x = flat_m(a_, D) if case == "gateup" else qmm(a_, w["down"])
            else:  # head: final norm + tied quantized head + softcap (last row)
                lg_ = qmm(mx.fast.rms_norm(x[-1:], mg, EPS), w["head"])
                side.append(mx.tanh(lg_ / 30.0) * 30.0)
                x = flat_m(x, D) if m > 1 else x + 0  # the head's input does not depend on its output: plain repeats
        mx.eval(x, *side)

    def own(x_, g_, res_, *ws):
        it = iter(ws)
        lw = {nm: [(next(it), next(it)) for _ in LW[nm]] for nm in LW}
        g = current_graph()
        x, side = x_, []
        for j in range(chain):
            w = {nm: lw[nm][j % len(lw[nm])] for nm in lw}
            # the opt graph (models/gemma4/model.py, model.next_norm): projections read the row the previous
            # post-norm kernel already normalized (plain GEMVs / GEMMs); oq / og include that post-norm kernel
            if case in ("q", "qg", "qkv", "qkg"):
                outs = [F.gemm_q40_opt_f16_gpu(x, *w[nm]) for nm in lops]
                side += outs[1:]
                x = g.view(outs[0], lk.TensorType(lk.f16, [m, D]))  # first m * D values of the (fused) output
            elif case in ("oq", "og"):
                y = F.gemm_q40_opt_f16_gpu(x, *w[ops[0]])
                hh, yn = F.postnorm_add_rms_g4_f16_gpu(y, g_, res_, g_, EPS)
                side.append(hh)
                x = g.view(F.gemm_q40_opt_f16_gpu(yn, *w[ops[1]]), lk.TensorType(lk.f16, [m, mats[ops[0]][1]]))
            elif case in ("gateup", "mlp"):
                a_ = F.gemm_geglu_q40_opt_f16_gpu(x, *w["gateup"])
                x = g.view(a_, lk.TensorType(lk.f16, [m, D])) if case == "gateup" else F.gemm_q40_opt_f16_gpu(a_, *w["down"])
            else:
                side.append(F.softcap_f32_gpu(F.lm_head_last_q40_opt_f16_gpu(F.rmsnorm_g4_f16_gpu(x, g_, EPS), *w["head"]), 30.0))
        return (x, *side)
    a = [lx, lg, lres] + [t for nm in LW for pair in LW[nm] for t in pair]
    mod = lk.compile(own, input_types=[T(v) for v in a], options=opts)
    _save_lkm(mod, a)

    def f_own():
        mod(*a)
        C.gpu_sync()
    return (f_ref or f_mlx), f_own


def make_g4moe(m):
    """Gemma 4 26B-A4B MoE block (2026-12-19, CASE moe): router + the experts' pre-norm + the routed experts + the
    weighted sum, from the residual row(s) h. Ours = the opt graph (models/gemma4moe/model.py): moe_router_opt_g4 (f32
    router) + rmsnorm_g4(ln2b) + moe_experts_q40 (expert GEMVs below moe.grouped_min_t tokens, grouped GEMMs above).
    MLX = mlx-lm gemma4_text Router + Experts (router.proj 8-bit group 64 as mlx-lm's own conversions; rms_norm,
    argpartition top 8, softmax x per_expert_scale; SwitchGLU: gather_qmm gate / up / down affine 4-bit group 32 over
    the SAME Q4_0 bytes (biases -8 d), sorted indices from 64 routed slots, gelu_approx(gate) * up; (w * y).sum).
    A link's output [m, D] is the next link's h. NW weight copies (>= 1.2 GB per engine) rotated over the links so the
    routed experts come from DRAM as in the model (one layer's 128 experts = 428 MB > the 48 MB SLC, but a chain on
    one copy could re-hit experts cached by the previous link)."""
    import mlx.nn as mnn
    E, K8, F_ = 128, 8, 704
    geglu = mx.compile(lambda g, x: mnn.gelu_approx(g) * x, shapeless=True)  # mlx-lm gemma4_text geglu
    rng = np.random.default_rng(m)
    nw = max(1, min(chain, 3))
    f_ref = None
    if REF == "llamacpp":
        import ggml_ref as GR
        f_ref = GR.make_moe(m, chain, nw, D, E, K8, F_, EPS)

    def q40(n, k):
        q = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
        d = (np.abs(rng.standard_normal((n, k // 32))) * 0.02 / np.sqrt(k / 64) + 1e-4).astype(np.float16)
        return q, d
    Wt = []
    for _ in range(nw):
        guq, gud = q40(E * 2 * F_, D)
        dnq, dnd = q40(E * D, F_)
        rw = (rng.standard_normal((E, D)) * 0.02).astype(np.float32)
        rs = (1 + 0.1 * rng.standard_normal(D)).astype(np.float32)
        pes = (1 + 0.1 * rng.standard_normal(E)).astype(np.float32)
        Wt.append((guq, gud, dnq, dnd, rw, rs, pes))
    gn = (1 + 0.1 * rng.standard_normal(D)).astype(np.float16)
    hn = (rng.standard_normal((m, D)) * 2).astype(np.float16)
    trip = lambda q, d: (mx.array(np.ascontiguousarray(q).view(np.uint32)), mx.array(np.ascontiguousarray(d)),
                         mx.array((-8 * d.astype(np.float32)).astype(np.float16)))
    MW = []
    for guq, gud, dnq, dnd, rw, rs, pes in Wt:
        gq3, gd3 = guq.reshape(E, 2 * F_, D // 2), gud.reshape(E, 2 * F_, D // 32)
        gate = trip(gq3[:, :F_].reshape(E * F_, -1), gd3[:, :F_].reshape(E * F_, -1))
        up = trip(gq3[:, F_:].reshape(E * F_, -1), gd3[:, F_:].reshape(E * F_, -1))
        down = trip(dnq, dnd)
        resh = lambda t3, rows: tuple(a.reshape(E, rows, -1) for a in t3)
        rq = mx.quantize(mx.array(rw.astype(np.float16)), group_size=64, bits=8)
        MW.append((resh(gate, F_), resh(up, F_), resh(down, D), rq, mx.array((rs * D ** -0.5).astype(np.float16)),
                   mx.array(pes.astype(np.float16))))
    mh, mg = mx.array(hn), mx.array(gn)
    if f_ref is None:
        mx.eval(mh, mg, *[a for w in MW for t in w for a in (t if isinstance(t, tuple) else (t,))])

    def gqmm(x, w, idx, srt):
        return mx.gather_qmm(x, *w, rhs_indices=idx, transpose=True, group_size=32, bits=4, sorted_indices=srt)

    def f_mlx():
        h = mh
        for j in range(chain):
            gate, up, down, rq, rsc, pes = MW[j % len(MW)]
            xr = mx.fast.rms_norm(h, rsc, EPS)
            sc = mx.quantized_matmul(xr, *rq, transpose=True, group_size=64, bits=8)
            idx = mx.stop_gradient(mx.argpartition(sc, kth=-K8, axis=-1)[..., -K8:])
            wts = mx.softmax(mx.take_along_axis(sc, idx, axis=-1), axis=-1) * pes[idx]
            x = mx.expand_dims(mx.fast.rms_norm(h, mg, EPS), (-2, -3))
            srt = idx.size >= 64
            ii, inv = idx, None
            if srt:
                fl = idx.flatten()
                order = mx.argsort(fl)
                inv = mx.argsort(order)
                x, ii = x.flatten(0, -3)[order // K8], fl[order]
            a_ = geglu(gqmm(x, gate, ii, srt), gqmm(x, up, ii, srt))
            y = gqmm(a_, down, ii, srt)
            if srt:
                y = mx.unflatten(y[inv], 0, idx.shape)
            h = (mx.expand_dims(wts, -1) * y.squeeze(-2)).sum(-2)
        mx.eval(h)

    def own(h_, g_, *ws):
        it = iter(ws)
        lw = [tuple(next(it) for _ in range(7)) for _ in Wt]
        h = h_
        for j in range(chain):
            guq, gud, dnq, dnd, rw, rs, pes = lw[j % len(lw)]
            ids, wts = F.moe_router_opt_g4_f32_gpu(h, rw, rs, pes, K8, EPS)
            x2 = F.rmsnorm_g4_f16_gpu(h, g_, EPS)
            h = F.moe_experts_q40_f16_gpu(x2, guq, gud, dnq, dnd, ids, wts, E)
        return h
    a = [lk.from_numpy(hn, device="gpu"), lk.from_numpy(gn, device="gpu")] + [
        lk.from_numpy(v, device="gpu") for w in Wt for v in w]
    mod = lk.compile(own, input_types=[T(v) for v in a], options=opts)
    _save_lkm(mod, a)

    def f_own():
        mod(*a)
        C.gpu_sync()
    return (f_ref or f_mlx), f_own


def make_g4moex(t, pos):
    """Gemma 4 26B-A4B routed experts only on the model's REAL routing (G26X.6, 2026-12-19, CASE moex, ROWS = T:POS).
    The moe / ffn cells route random rows through random router weights: uniform routing (~128 distinct experts, ~8 rows
    each). Real text routes far fewer experts with a few hot ones (128@0: 86 distinct experts per layer, up to 97 of 128
    rows on one expert); llama.cpp's tiled mul_mat_id gains from that skew. MOEX_ROUTING = an .npz (ids int [L, T, 8],
    wts float [L, T, 8]) captured from a real prompt (prefill T tokens after POS cached ones), '{T}' / '{P}' substituted;
    link j uses layer j % L's routing. Ours = moe_experts_q40 (the model's prefill experts op), MLX = SwitchGLU as CASE
    moe (gather_qmm over the same Q4_0 bytes, indices sorted at >= 64 slots), llama.cpp = ggml_ref.make_moex. The
    routing (an input, as the router's output in the model) and the expert pre-norm are outside the cell."""
    import mlx.nn as mnn
    E, K8, F_ = 128, 8, 704
    r = np.load(os.environ["MOEX_ROUTING"].replace("{T}", str(t)).replace("{P}", str(pos)))
    ids_all, wts_all = r["ids"].astype(np.int32), r["wts"].astype(np.float32)
    assert ids_all.shape[1:] == (t, K8), ids_all.shape
    L = ids_all.shape[0]
    geglu = mx.compile(lambda g, x: mnn.gelu_approx(g) * x, shapeless=True)
    rng = np.random.default_rng(t + 5)
    nw = max(1, min(chain, 3))
    f_ref = None
    if REF == "llamacpp":
        import ggml_ref as GR
        f_ref = GR.make_moex(t, chain, nw, D, ids_all, wts_all, E, K8, F_)

    def q40(n, k):
        q = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
        d = (np.abs(rng.standard_normal((n, k // 32))) * 0.02 / np.sqrt(k / 64) + 1e-4).astype(np.float16)
        return q, d
    Wt = []
    for _ in range(nw):
        guq, gud = q40(E * 2 * F_, D)
        dnq, dnd = q40(E * D, F_)
        Wt.append((guq, gud, dnq, dnd))
    xn = (rng.standard_normal((t, D)) * 0.5).astype(np.float16)
    trip = lambda q, d: (mx.array(np.ascontiguousarray(q).view(np.uint32)), mx.array(np.ascontiguousarray(d)),
                         mx.array((-8 * d.astype(np.float32)).astype(np.float16)))
    if f_ref is None:
        MW = []
        for guq, gud, dnq, dnd in Wt:
            gq3, gd3 = guq.reshape(E, 2 * F_, D // 2), gud.reshape(E, 2 * F_, D // 32)
            gate = trip(gq3[:, :F_].reshape(E * F_, -1), gd3[:, :F_].reshape(E * F_, -1))
            up = trip(gq3[:, F_:].reshape(E * F_, -1), gd3[:, F_:].reshape(E * F_, -1))
            resh = lambda t3, rows: tuple(a.reshape(E, rows, -1) for a in t3)
            MW.append((resh(gate, F_), resh(up, F_), resh(trip(dnq, dnd), D)))
        MI = [(mx.array(ids_all[l]), mx.array(wts_all[l].astype(np.float16))) for l in range(L)]
        mxx = mx.array(xn)
        mx.eval(mxx, *[a for w in MW for t3 in w for a in t3], *[a for p_ in MI for a in p_])

    def gqmm(x, w, idx, srt):
        return mx.gather_qmm(x, *w, rhs_indices=idx, transpose=True, group_size=32, bits=4, sorted_indices=srt)

    def f_mlx():
        h = mxx
        for j in range(chain):
            gate, up, down = MW[j % len(MW)]
            idx, wts = MI[j % L]
            x = mx.expand_dims(h, (-2, -3))
            srt = idx.size >= 64
            ii, inv = idx, None
            if srt:
                fl = idx.flatten()
                order = mx.argsort(fl)
                inv = mx.argsort(order)
                x, ii = x.flatten(0, -3)[order // K8], fl[order]
            a_ = geglu(gqmm(x, gate, ii, srt), gqmm(x, up, ii, srt))
            y = gqmm(a_, down, ii, srt)
            if srt:
                y = mx.unflatten(y[inv], 0, idx.shape)
            h = (mx.expand_dims(wts, -1) * y.squeeze(-2)).sum(-2)
        mx.eval(h)

    def own(x_, *ws):
        it = iter(ws)
        lw = [tuple(next(it) for _ in range(4)) for _ in Wt]
        li = [(next(it), next(it)) for _ in range(L)]
        h = x_
        for j in range(chain):
            guq, gud, dnq, dnd = lw[j % len(lw)]
            ids, wts = li[j % L]
            h = F.moe_experts_q40_f16_gpu(h, guq, gud, dnq, dnd, ids, wts, E)
        return h
    a = [lk.from_numpy(xn, device="gpu")] + [lk.from_numpy(v, device="gpu") for w in Wt for v in w] + [
        lk.from_numpy(np.ascontiguousarray(v), device="gpu") for l in range(L) for v in (ids_all[l], wts_all[l])]
    mod = lk.compile(own, input_types=[T(v) for v in a], options=opts)
    _save_lkm(mod, a)

    def f_own():
        mod(*a)
        C.gpu_sync()
    return (f_ref or f_mlx), f_own


def make_mn5x(t):
    """Mistral 5 Nano routed experts (MN5.13, 2026-12-20, MODEL=mn5 CASE experts, ROWS = T): T tokens x top-10 of 512
    MXFP4 experts (latent 768 -> 4096, clamped relu^2, 4096 -> 768, weighted sum), uniform random routing (~10 rows per
    expert at T 512). Ours = mn5_moe_experts_opt (the model's op, expert slots in the streaming pool layout of
    models/mn5/fold.py); MLX = gather_qmm mode mxfp4 over the SAME bytes (nibbles as uint32, E8M0 scales) with indices
    sorted (mlx-lm SwitchGLU's path), the activation compiled, then the weighted sum. Scale codes 118..123 as the L1
    cell (bench/models/mn5_l1.py)."""
    from models.mn5 import fold as FD
    E, K10, LAT, FFX = 512, 10, FD.LATENT, FD.EXP_FF
    rng = np.random.default_rng(t + 7)
    pool = rng.integers(0, 256, size=(E, FD.SLOT), dtype=np.uint8)
    o_dn = FD.UP_Q + FD.UP_S
    pool[:, FD.UP_Q:o_dn] = rng.integers(118, 124, (E, FD.UP_S), np.uint8)
    pool[:, o_dn + FD.DN_Q:] = rng.integers(118, 124, (E, FD.DN_S), np.uint8)
    ids = np.stack([rng.choice(E, K10, replace=False) for _ in range(t)]).astype(np.int32)
    wts = (rng.random((t, K10)) * 0.3).astype(np.float32)
    z = (rng.standard_normal((t, LAT)) * 0.5).astype(np.float16)
    a = [lk.from_numpy(v, device="gpu") for v in (z, pool, ids, ids, wts)]
    mod = lk.compile(lambda z_, p_, i_, s_, w_: F.mn5_moe_experts_opt_f16_gpu(z_, p_, i_, s_, w_),
                     input_types=[T(v) for v in a], options=opts)
    _save_lkm(mod, a)

    def f_own():
        mod(*a)
        C.gpu_sync()
    u32 = lambda b, n: mx.array(np.ascontiguousarray(b).view(np.uint32).reshape(E, n, -1))
    up = (u32(pool[:, :FD.UP_Q], FFX), mx.array(np.ascontiguousarray(pool[:, FD.UP_Q:o_dn]).reshape(E, FFX, -1)))
    dn = (u32(pool[:, o_dn:o_dn + FD.DN_Q], LAT), mx.array(np.ascontiguousarray(pool[:, o_dn + FD.DN_Q:]).reshape(E, LAT, -1)))
    del pool
    act = mx.compile(lambda v: mx.square(mx.maximum(16.0 * mx.tanh(v.astype(mx.float32) / 16.0), 0.0)).astype(mx.float16),
                     shapeless=True)
    mz, mi, mw = mx.array(z), mx.array(ids), mx.array(wts)
    mx.eval(mz, mi, mw, *up, *dn)
    gq = lambda x, w, ii: mx.gather_qmm(x, *w, rhs_indices=ii, transpose=True, group_size=32, bits=4, mode="mxfp4",
                                        sorted_indices=True)

    def f_mlx():
        fl = mi.flatten()
        order = mx.argsort(fl)
        inv = mx.argsort(order)
        x, ii = mx.expand_dims(mz, -2)[order // K10], fl[order]
        y = gq(act(gq(x, up, ii)), dn, ii)
        y = mx.unflatten(y[inv], 0, mi.shape).squeeze(-2)
        mx.eval((mx.expand_dims(mw, -1) * y.astype(mx.float32)).sum(-2))
    return f_mlx, f_own


def make_g4ffn(m):
    """Gemma 4 26B-A4B feed-forward block of one layer (G26X.3, 2026-12-19, CASE ffn): from the attention output o [m,
    D] and the residual h to the layer's output h' and the next layer's normed input y (the next link's o; h' its
    residual). Every kernel the E2E runs between the o projection and the next qkv projection is in this cell. Ours =
    models/gemma4moe/model.py: at m = 1 the decode graph (moe_postnorm_add_rms2, router, moe_dense_gateup_geglu =
    experts + dense gate_up in one grid, moe_dense_down_combine, moe_postnorm3_add_rms); at m > 1 the prefill chain
    (postnorm_add_rms, dense gemm_geglu + down, router, rmsnorm, moe_experts, postnorm3_add_rms). MLX = mlx-lm
    gemma4_text DecoderLayer's FFN half (post_attention_layernorm + residual; MLP on pre_feedforward_layernorm ->
    post_feedforward_layernorm_1; router on h, experts on pre_feedforward_layernorm_2 -> post_feedforward_layernorm_2;
    sum -> post_feedforward_layernorm + residual -> * layer_scalar; next input_layernorm), Router / SwitchGLU as CASE
    moe. llama.cpp (REF=llamacpp) = ggml_ref.make_ffn. NW weight copies rotated over the links."""
    import mlx.nn as mnn
    E, K8, F_ = 128, 8, 704
    geglu = mx.compile(lambda g, x: mnn.gelu_approx(g) * x, shapeless=True)
    rng = np.random.default_rng(m + 7)
    nw = max(1, min(chain, 3))
    f_ref = None
    if REF == "llamacpp":
        import ggml_ref as GR
        f_ref = GR.make_ffn(m, chain, nw, D, FF, E, K8, F_, EPS)

    def q40(n, k):
        q = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
        d = (np.abs(rng.standard_normal((n, k // 32))) * 0.02 / np.sqrt(k / 64) + 1e-4).astype(np.float16)
        return q, d
    gainn = lambda: (1 + 0.1 * rng.standard_normal(D)).astype(np.float16)
    Wt = []
    for _ in range(nw):
        guq, gud = q40(E * 2 * F_, D)
        dnq, dnd = q40(E * D, F_)
        rw = (rng.standard_normal((E, D)) * 0.02).astype(np.float32)
        rs = (1 + 0.1 * rng.standard_normal(D)).astype(np.float32)
        pes = (1 + 0.1 * rng.standard_normal(E)).astype(np.float32)
        dgq, dgd = q40(2 * FF, D)   # dense gate (rows 0..FF) | up (FF..2FF), the model's fused gateup
        ddq, ddd = q40(D, FF)
        Wt.append((guq, gud, dnq, dnd, rw, rs, pes, dgq, dgd, ddq, ddd) + tuple(gainn() for _ in range(6)))
    on = (rng.standard_normal((m, D)) * 0.5).astype(np.float16)
    hn = (rng.standard_normal((m, D)) * 2).astype(np.float16)
    scal = 0.7
    trip = lambda q, d: (mx.array(np.ascontiguousarray(q).view(np.uint32)), mx.array(np.ascontiguousarray(d)),
                         mx.array((-8 * d.astype(np.float32)).astype(np.float16)))
    MW = []
    if f_ref is None:
        for (guq, gud, dnq, dnd, rw, rs, pes, dgq, dgd, ddq, ddd, *gs) in Wt:
            gq3, gd3 = guq.reshape(E, 2 * F_, D // 2), gud.reshape(E, 2 * F_, D // 32)
            gate = trip(gq3[:, :F_].reshape(E * F_, -1), gd3[:, :F_].reshape(E * F_, -1))
            up = trip(gq3[:, F_:].reshape(E * F_, -1), gd3[:, F_:].reshape(E * F_, -1))
            down = trip(dnq, dnd)
            resh = lambda t3, rows: tuple(a.reshape(E, rows, -1) for a in t3)
            rq = mx.quantize(mx.array(rw.astype(np.float16)), group_size=64, bits=8)
            MW.append((resh(gate, F_), resh(up, F_), resh(down, D), rq, mx.array((rs * D ** -0.5).astype(np.float16)),
                       mx.array(pes.astype(np.float16)), trip(dgq[:FF], dgd[:FF]), trip(dgq[FF:], dgd[FF:]),
                       trip(ddq, ddd)) + tuple(mx.array(gv) for gv in gs))
        mo, mh = mx.array(on), mx.array(hn)
        flat = []

        def _add(t):
            if isinstance(t, (tuple, list)):
                for u in t:
                    _add(u)
            else:
                flat.append(t)
        _add(MW)
        mx.eval(mo, mh, *flat)

    def gqmm(x, w, idx, srt):
        return mx.gather_qmm(x, *w, rhs_indices=idx, transpose=True, group_size=32, bits=4, sorted_indices=srt)
    qmm = lambda x, w: mx.quantized_matmul(x, *w, transpose=True, group_size=32, bits=4)

    def f_mlx():
        x, h = mo, mh
        for j in range(chain):
            gate, up, down, rq, rsc, pes, dg, du, dd, g_pa, g_pf, g_p1, g_p2, g_pf2, g_pp = MW[j % len(MW)]
            h = h + mx.fast.rms_norm(x, g_pa, EPS)
            h1 = mx.fast.rms_norm(h, g_pf, EPS)
            h1 = mx.fast.rms_norm(qmm(geglu(qmm(h1, dg), qmm(h1, du)), dd), g_p1, EPS)
            xr = mx.fast.rms_norm(h, rsc, EPS)
            sc = mx.quantized_matmul(xr, *rq, transpose=True, group_size=64, bits=8)
            idx = mx.stop_gradient(mx.argpartition(sc, kth=-K8, axis=-1)[..., -K8:])
            wts = mx.softmax(mx.take_along_axis(sc, idx, axis=-1), axis=-1) * pes[idx]
            x2 = mx.expand_dims(mx.fast.rms_norm(h, g_pf2, EPS), (-2, -3))
            srt = idx.size >= 64
            ii, inv = idx, None
            if srt:
                fl = idx.flatten()
                order = mx.argsort(fl)
                inv = mx.argsort(order)
                x2, ii = x2.flatten(0, -3)[order // K8], fl[order]
            a_ = geglu(gqmm(x2, gate, ii, srt), gqmm(x2, up, ii, srt))
            y = gqmm(a_, down, ii, srt)
            if srt:
                y = mx.unflatten(y[inv], 0, idx.shape)
            h2 = mx.fast.rms_norm((mx.expand_dims(wts, -1) * y.squeeze(-2)).sum(-2), g_p2, EPS)
            h = (h + mx.fast.rms_norm(h1 + h2, g_pp, EPS)) * scal
            x = mx.fast.rms_norm(h, g_pa, EPS)  # the next layer's input_layernorm
        mx.eval(x, h)

    def own(o_, h_, *ws):
        it = iter(ws)
        lw = [tuple(next(it) for _ in range(17)) for _ in Wt]
        x, h = o_, h_
        for j in range(chain):
            (guq, gud, dnq, dnd, rw, rs, pes, dgq, dgd, ddq, ddd, g_pa, g_pf, g_p1, g_p2, g_pf2, g_pp) = lw[j % len(lw)]
            if m == 1:
                h, y2, x2 = F.moe_postnorm_add_rms2_g4_f16_gpu(x, g_pa, h, g_pf, g_pf2, EPS)
                ids, wts = F.moe_router_opt_g4_f32_gpu(h, rw, rs, pes, K8, EPS)
                mm_, e = F.moe_dense_gateup_geglu_q40_f16_gpu(y2, x2, guq, gud, ids, dgq, dgd, E)
                d2, d1 = F.moe_dense_down_combine_q40_f16_gpu(e, dnq, dnd, ids, wts, mm_, ddq, ddd, E)
            else:
                h, y2 = F.postnorm_add_rms_g4_f16_gpu(x, g_pa, h, g_pf, EPS)
                mm_ = F.gemm_geglu_q40_opt_f16_gpu(y2, dgq, dgd)
                d1 = F.gemm_q40_opt_f16_gpu(mm_, ddq, ddd)
                ids, wts = F.moe_router_opt_g4_f32_gpu(h, rw, rs, pes, K8, EPS)
                x2 = F.rmsnorm_g4_f16_gpu(h, g_pf2, EPS)
                d2 = F.moe_experts_q40_f16_gpu(x2, guq, gud, dnq, dnd, ids, wts, E)
            h, x = F.moe_postnorm3_add_rms_g4_f16_gpu(d1, g_p1, d2, g_p2, g_pp, h, g_pa, EPS, scal)
        return x, h
    a = [lk.from_numpy(on, device="gpu"), lk.from_numpy(hn, device="gpu")] + [
        lk.from_numpy(v, device="gpu") for w in Wt for v in w]
    mod = lk.compile(own, input_types=[T(v) for v in a], options=opts)
    _save_lkm(mod, a)

    def f_own():
        mod(*a)
        C.gpu_sync()
    return (f_ref or f_mlx), f_own


def make_g4emb(t):
    """Gemma 4 26B-A4B token embedding (G26X.3, 2026-12-19, CASE emb, MODEL=gemma4moe): t ids into the tied Q4_0 table
    (262144 x 2816, 415 MB) times sqrt(D). Ours = embedding_q40_scaled_f16_gpu; MLX = mlx-lm QuantizedEmbedding
    (dequantize(weight[ids], scales[ids], biases[ids]), 4-bit group 32 affine over the same Q4_0 bytes) * sqrt(D) (bf16 /
    f16 multiply as Gemma's embed_scale); llama.cpp = ggml_get_rows(token_embd) then ggml_scale. No output -> input
    dependency: CHAIN independent lookups per evaluation (the reference may overlap them: conservative for us)."""
    V = 262144
    rng = np.random.default_rng(t + 3)
    q = rng.integers(0, 256, size=(V, D // 2), dtype=np.uint8)
    d = (np.abs(rng.standard_normal((V, D // 32))) * 0.02 + 1e-4).astype(np.float16)
    ids = rng.integers(0, V, t).astype(np.int64)
    sc = float(np.float32(np.sqrt(D)))
    f_ref = None
    if REF == "llamacpp":
        import ggml_ref as GR
        f_ref = GR.make_emb(q, d, ids, sc, chain)
        f_mlx = None
    else:
        mw, ms_, mb = (mx.array(np.ascontiguousarray(q).view(np.uint32)), mx.array(d),
                       mx.array((-8 * d.astype(np.float32)).astype(np.float16)))
        mi = mx.array(ids.astype(np.int32))
        mx.eval(mw, ms_, mb, mi)

        def f_mlx():
            mx.eval(*[mx.dequantize(mw[mi], scales=ms_[mi], biases=mb[mi], group_size=32, bits=4) * sc
                      for _ in range(chain)])
    li = lk.from_numpy(ids, device="gpu")
    lq, ld = lk.from_numpy(q, device="gpu"), lk.from_numpy(d, device="gpu")
    mod = lk.compile(lambda i_, q_, d_: tuple(F.embedding_q40_scaled_f16_gpu(i_, q_, d_, sc) for _ in range(chain)),
                     input_types=[T(li), T(lq), T(ld)], options=opts)

    def f_own():
        mod(li, lq, ld)
        C.gpu_sync()
    return (f_ref or f_mlx), f_own


def make_g4_attn(t, pos):
    """Gemma 4 attention (scale 1): CASE g4as = sliding layer (hd 256, 32 q / 16 kv heads, window 1024; ours: 2048-row
    ring cache, MLX: mlx-lm's RotatingKVCache = the last window - 1 + t keys, a bool sliding mask when t > 1), g4ag =
    global layer (hd 512, 32 / 4, causal over pos + t keys). Ours = the opt graph's attention op. Chained on q; the
    links rotate over NC distinct K / V copies (>= 128 MB in total: every link reads DRAM, as every layer reads its own
    cache in the model -- one copy stays in the 48 MB SLC: 2026-12-14, sliding 1@1100 ran above DRAM bandwidth).
    CASE q38a (2026-12-17) = Qwen3.8 27B full-attention layer: hd 256, 24 q / 4 kv heads, causal, scale 1/16."""
    sl = case == "g4as"
    hd, hkv, win = (256, G4_KVS, 1024) if sl else (512, G4_KVG, 0)
    qh, sc = G4_QH, 1.0
    if case == "q38a":
        hd, hkv, win, qh, sc = 256, 4, 0, 24, 1 / 16
    cap = 2048 if sl else pos + t
    rng = np.random.default_rng(t + pos)
    qn = (rng.standard_normal((t, qh * hd)) * 0.05).astype(np.float16)
    nc = max(1, min(chain, int(np.ceil(128e6 / (2 * cap * hkv * hd * 2)))))
    lo = max(0, pos - (win - 1)) if sl else 0
    seq = np.arange(lo, pos + t)
    nk = len(seq)
    mask = None
    if t > 1:
        if sl:
            i_, j_ = np.arange(t)[:, None] + pos, seq[None, :]
            mask = mx.array((j_ <= i_) & (j_ > i_ - win))
        else:
            mask = "causal"
    LKV, MKV = [], []
    for _ in range(nc):
        kc = (rng.standard_normal((cap, hkv * hd)) * 0.05).astype(np.float16)
        vc = (rng.standard_normal((cap, hkv * hd)) * 0.5).astype(np.float16)
        mkn, mvn = (kc[seq % cap], vc[seq % cap]) if sl else (kc, vc)
        MKV.append((mx.array(mkn.reshape(nk, hkv, hd).transpose(1, 0, 2)[None]),
                    mx.array(mvn.reshape(nk, hkv, hd).transpose(1, 0, 2)[None])))
        LKV.append((lk.from_numpy(kc, device="gpu"), lk.from_numpy(vc, device="gpu")))
    mq = mx.array(qn.reshape(t, qh, hd).transpose(1, 0, 2)[None])
    mx.eval(mq, *[a for kv in MKV for a in kv])

    def f_mlx():
        o = mq
        for c in range(chain):
            mk, mv = MKV[c % nc]
            o = mx.fast.scaled_dot_product_attention(o, mk, mv, scale=sc, mask=mask)
        mx.eval(o)
    q = lk.from_numpy(qn, device="gpu")
    P = lk.from_numpy(np.array([pos], np.int64))

    def own(q_, p_, *kvs):
        o = q_
        for c in range(chain):
            kk, vv = kvs[2 * (c % nc)], kvs[2 * (c % nc) + 1]
            o = F.attention_g4_dec_f16_gpu(o, kk, vv, p_, q_heads=qh, kv_heads=hkv, window=win, ring=sl, scale=sc)
        return o
    args = [q, P] + [a for kv in LKV for a in kv]
    mod = lk.compile(own, input_types=[T(a) for a in args], options=opts)

    def f_own():
        mod(*args)
        C.gpu_sync()
    return f_mlx, f_own


def make_g4_attnq(t, pos):
    """Gemma 4 decode attention from the raw qkv row (2026-12-17; the opt graph's attention_qkv_g4_dec_f16_gpu with
    qkv_norm_rope_kv_g4 skip_t1): one row at position pos. MLX = mlx-lm gemma4_text Attention: q_norm / k_norm
    (rms_norm with gains), v_norm (no gains), rope (sliding: base 1e4 over 256 dims; global: ProportionalRoPE base
    1e6, 128 of 512 dims rotated), KVCache / RotatingKVCache slice update (in place), sdpa over the cached keys. A link
    of the chain: the next qkv row = [the attention output | constant k (v) columns] (concat on both sides). Caches
    rotate over NC copies (>= 128 MB) as make_g4_attn."""
    # REF=llamacpp (G26X.3, 2026-12-19): any T:POS (prefill chunks too; MLX side decode rows only), reference =
    # ggml_ref.make_attn (llama.cpp's own graph: norms, rope, set_rows, flash_attn_ext over pad(pos + T, 256) cells)
    # MLX at T > 1 (prefill chunk T at POS, 17:25): mlx-lm's paths -- sliding RotatingKVCache._update_concat (the last
    # window - 1 keys in temporal order + the T new ones, concatenated: a new array per call) with a bool window mask;
    # global KVCache slice update into the step-256 buffer (pre-grown here: MLX's growth copy at a step boundary is
    # left out, in its favour) + sdpa mask "causal"
    sl = case == "g4asq"
    hd, hkv, win = (256, G4_KVS, 1024) if sl else (512, G4_KVG, 0)
    w, cq = hkv * hd, G4_QH * hd
    cw = cq + (2 * w if sl else w)
    cap = 2048 if sl else pos + t
    rng = np.random.default_rng(pos + 17)
    qkvn = (rng.standard_normal((t, cw)) * 2).astype(np.float16)
    qgn, kgn = (1 + 0.1 * rng.standard_normal(hd)).astype(np.float16), (1 + 0.1 * rng.standard_normal(hd)).astype(np.float16)
    if sl:
        mfreqs = None
        invn = (10000.0 ** (-np.arange(hd // 2) * 2 / hd)).astype(np.float32)
    else:
        fr = np.concatenate([1e6 ** (np.arange(0, 128, 2) / hd), np.full((hd - 128) // 2, np.inf)]).astype(np.float32)
        mfreqs, invn = mx.array(fr), (1.0 / fr).astype(np.float32)
    nc = max(1, min(chain, int(np.ceil(128e6 / (2 * cap * w * 2)))))
    nk = min(pos + 1, win) if sl else pos + 1  # keys the attention reads
    msz = min(win, -(-(pos + 1) // 256) * 256) if sl else -(-(pos + 1) // 256) * 256  # mlx-lm buffer (step 256)
    if t > 1:
        kept = min(pos, win - 1) if sl else 0
        msz = kept if sl else -(-(pos + t) // 256) * 256
        nk = kept + t if sl else pos + t
        pmask = "causal"
        if sl:
            i_, j_ = np.arange(t)[:, None] + pos, np.arange(pos - kept, pos + t)[None, :]
            pmask = mx.array((j_ <= i_) & (j_ > i_ - win))
    idx = pos % win if sl else pos
    LKV, MKV = [], []
    for _ in range(nc):
        kc = (rng.standard_normal((cap, w)) * 0.05).astype(np.float16)
        vc = (rng.standard_normal((cap, w)) * 0.5).astype(np.float16)
        LKV.append((lk.from_numpy(kc, device="gpu"), lk.from_numpy(vc, device="gpu")))
        if REF == "llamacpp":
            continue
        if t > 1 and sl and msz == 0:
            MKV.append([None, None])
            continue
        mk = (rng.standard_normal((1, hkv, msz, hd)) * 0.05).astype(np.float16)
        mv = (rng.standard_normal((1, hkv, msz, hd)) * 0.5).astype(np.float16)
        MKV.append([mx.array(mk), mx.array(mv)])
    f_ref = None
    if REF == "llamacpp":
        sys.path.insert(0, str(Path(__file__).parent))
        import ggml_ref as GR
        f_ref = GR.make_attn(sl, t, pos, chain, G4_QH, hkv, hd, EPS)
    mqkv, mqg, mkg = mx.array(qkvn), mx.array(qgn), mx.array(kgn)
    mtail = mqkv[:, cq:]
    if f_ref is None:
        mx.eval(mqkv, mqg, mkg, mtail, *[a for kv in MKV for a in kv if a is not None])

    def rope(x):
        if sl:
            return mx.fast.rope(x, hd, traditional=False, base=10000.0, scale=1.0, offset=pos)
        return mx.fast.rope(x, hd, traditional=False, base=None, scale=1.0, offset=pos, freqs=mfreqs)

    def f_mlx_pf():
        x = mqkv
        for c in range(chain):
            kv = MKV[c % nc]
            qq = rope(mx.fast.rms_norm(x[:, :cq].reshape(1, t, G4_QH, hd), mqg, EPS).transpose(0, 2, 1, 3))
            kk = x[:, cq:cq + w].reshape(1, t, hkv, hd)
            vv = x[:, cq + w:].reshape(1, t, hkv, hd) if sl else kk
            kk = rope(mx.fast.rms_norm(kk, mkg, EPS).transpose(0, 2, 1, 3))
            vv = mx.fast.rms_norm(vv, None, EPS).transpose(0, 2, 1, 3)
            if sl:
                ks = kk if kv[0] is None else mx.concatenate([kv[0], kk], axis=2)
                vs = vv if kv[1] is None else mx.concatenate([kv[1], vv], axis=2)
            else:
                kv[0][..., pos:pos + t, :] = kk
                kv[1][..., pos:pos + t, :] = vv
                ks, vs = kv[0][..., :pos + t, :], kv[1][..., :pos + t, :]
            o = mx.fast.scaled_dot_product_attention(qq, ks, vs, scale=1.0, mask=pmask)
            x = mx.concatenate([o.transpose(0, 2, 1, 3).reshape(t, cq), mtail], axis=1)
        mx.eval(x, *[a for kv in MKV for a in kv if a is not None])

    def f_mlx():
        if t > 1:
            return f_mlx_pf()
        x = mqkv
        for c in range(chain):
            kv = MKV[c % nc]
            qq = mx.fast.rms_norm(x[:, :cq].reshape(1, 1, G4_QH, hd), mqg, EPS)
            kk = x[:, cq:cq + w].reshape(1, 1, hkv, hd)
            vv = x[:, cq + w:].reshape(1, 1, hkv, hd) if sl else kk
            kk = rope(mx.fast.rms_norm(kk, mkg, EPS).transpose(0, 2, 1, 3))
            vv = mx.fast.rms_norm(vv, None, EPS).transpose(0, 2, 1, 3)
            qq = rope(qq.transpose(0, 2, 1, 3))
            kv[0][..., idx:idx + 1, :] = kk
            kv[1][..., idx:idx + 1, :] = vv
            ks, vs = (kv[0], kv[1]) if nk == msz else (kv[0][..., :nk, :], kv[1][..., :nk, :])
            o = mx.fast.scaled_dot_product_attention(qq, ks, vs, scale=1.0)
            x = mx.concatenate([o.transpose(0, 2, 1, 3).reshape(1, cq), mtail], axis=1)
        mx.eval(x, *[a for kv in MKV for a in kv])
    lq, lqg, lkg, linv = (lk.from_numpy(a, device="gpu") for a in (qkvn, qgn, kgn, invn))
    ltail = lk.from_numpy(np.ascontiguousarray(qkvn[:, cq:]), device="gpu")
    P = lk.from_numpy(np.array([pos], np.int64))

    def own(x_, qg_, kg_, inv_, tail_, p_, *kvs):
        x = x_
        for c in range(chain):
            kk, vv = kvs[2 * (c % nc)], kvs[2 * (c % nc) + 1]
            q = F.qkv_norm_rope_kv_g4_f16_gpu(x, qg_, kg_, inv_, p_, kk, vv, q_heads=G4_QH, kv_heads=hkv, eps=EPS, ring=sl,
                                              skip_t1=True)
            o = F.attention_qkv_g4_dec_f16_gpu(q, kk, vv, p_, x, qg_, kg_, inv_, q_heads=G4_QH, kv_heads=hkv, window=win,
                                               ring=sl, scale=1.0, eps=EPS)
            x = F.concat_cols_f16_gpu(o, tail_)
        return x
    args = [lq, lqg, lkg, linv, ltail, P] + [a for kv in LKV for a in kv]
    types = [T(a) for a in args[:6]] + [lk.MutableType(a.dtype, list(a.shape)) for a in args[6:]]
    mod = lk.compile(own, input_types=types, options=opts)
    _save_lkm(mod, args)

    def f_own():
        mod(*args)
        C.gpu_sync()
    return (f_ref or f_mlx), f_own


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
    resn = (rng.standard_normal((m, D)) * 2).astype(np.float16)
    mxx, mg, mxres = mx.array(xn), mx.array(gn), mx.array(resn)
    mx.eval(mxx, mg, *mw.values())
    lw = {k_: lk.from_numpy(v, device="gpu") for k_, v in W.items()}
    lx, lg, lres = lk.from_numpy(xn, device="gpu"), lk.from_numpy(gn, device="gpu"), lk.from_numpy(resn, device="gpu")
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
    V = 151936 if MODEL == "qwen3-asr" else 128256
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
    if MODEL == "qwen3-asr":  # tied head = the embedding table; cert tables from models.qwen3_asr.model.fold_cert
        qd = Path.home() / ".cache/lokinfer/qwen3asr"
        sd = {"head": np.load(qd / "weights_f16/embed.npy", mmap_mode="r")}
        sd.update({f"head.cert.{k_}": np.load(qd / f"weights_f16_cert/embed.cert.{k_}.npy", mmap_mode="r")
                   for k_ in ("codes", "scales", "norms")})
    else:
        wd = Path.home() / ".cache/lokinfer/llama3/weights_8b_f16"  # the folded f16 8B (models.llama3.model.load_weights)
        sd = {k_: np.load(wd / f"{k_}.npy", mmap_mode="r") for k_ in ("head", "head.cert.codes", "head.cert.scales", "head.cert.norms")}
    rng = np.random.default_rng(5)
    xn = (rng.standard_normal((m, D))).astype(np.float16)
    if os.environ.get("HIDDEN"):  # a real final normed hidden row (.npy f16 [1, D]), e.g. Llama 8B's for BOS
        xn = np.load(os.environ["HIDDEN"]).astype(np.float16)
    tab = np.ascontiguousarray(sd["head"])
    if os.environ.get("RMS") == "1" and MODEL == "qwen3-asr":
        # 2026-12-09: the decode graph runs the final RMSNorm inside the cert head (rmsnorm_lm_head_argmax_cert_opt);
        # MLX = mx.fast.rms_norm + dense matmul + argmax. Input = the raw row (normed row / gamma: same direction)
        g = np.load(Path.home() / ".cache/lokinfer/qwen3asr/weights_f16/lm.norm.g.npy").astype(np.float16)
        xr = (xn.astype(np.float32) / np.where(g == 0, 1, g).astype(np.float32)).astype(np.float16)
        mxx, mt, mg = mx.array(xr), mx.array(tab), mx.array(g)
        mx.eval(mxx, mt, mg)
        f_mlx = lambda: mx.eval(mx.argmax(mx.fast.rms_norm(mxx[-1:], mg, 1e-6) @ mt.T, axis=-1))
        a = [lk.from_numpy(xr, device="gpu"), lk.from_numpy(g, device="gpu"), lk.from_numpy(tab, device="gpu")] + [
            lk.from_numpy(np.ascontiguousarray(sd[f"head.cert.{k_}"]), device="gpu") for k_ in ("codes", "scales", "norms")]
        mod = lk.compile(lambda x_, g_, t_, c_, s_, n_: F.rmsnorm_lm_head_argmax_cert_opt_f16_gpu(x_, g_, t_, c_, s_, n_, eps=1e-6),
                         input_types=[T(v) for v in a], options=opts)

        def f_own():
            mod(*a)
            C.gpu_sync()
        return f_mlx, f_own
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


def make_cnn(n):
    """Qwen3-ASR conv stem on n 100-frame chunks: ours audio_cnn_opt (features f32[n, 128, 100]); MLX = mlx-qwen3-asr's
    _apply_conv_stem (3 x nn.Conv2d 3x3 stride 2 pad 1 + nn.gelu, NHWC f16 [n, mel, time, 1]) + its channel-major
    reshape + conv_out (Linear 7680 -> 1024, no bias). >= ~0.8 ms per call at 2 chunks: no chain needed."""
    import mlx.nn as mnn
    rng = np.random.default_rng(n)
    co, f, tm, d = 480, 128, 100, 1024
    feats = rng.standard_normal((n, f, tm)).astype(np.float32)
    w1 = (rng.standard_normal((co, 3, 3, 1)) / 3).astype(np.float16)
    w2, w3 = ((rng.standard_normal((co, 3, 3, co)) / np.sqrt(9 * co)).astype(np.float16) for _ in range(2))
    b1, b2, b3 = ((0.1 * rng.standard_normal(co)).astype(np.float16) for _ in range(3))
    wo = (rng.standard_normal((16 * co, d)) / np.sqrt(16 * co)).astype(np.float16)
    mx_in = mx.array(feats.astype(np.float16)[:, :, :, None])  # NHWC (n, mel, time, 1)
    mw = [mx.array(a) for a in (w1, w2, w3)]
    mb = [mx.array(a) for a in (b1, b2, b3)]
    mwo = mx.array(np.ascontiguousarray(wo.reshape(16, co, d).transpose(1, 0, 2).reshape(16 * co, d).T))
    mx.eval(mx_in, *mw, *mb, mwo)

    def f_mlx():
        x = mx_in
        for w, b in zip(mw, mb):
            x = mnn.gelu(mx.conv2d(x, w, stride=2, padding=1) + b)
        _, fd, td, cd = x.shape
        x = x.transpose(0, 2, 3, 1).reshape(n * td, cd * fd)
        mx.eval(x @ mwo.T)
    a = [lk.from_numpy(feats, device="gpu")] + [lk.from_numpy(v, device="gpu") for v in (w1, b1, w2, b2, w3, b3, wo)]
    mod = lk.compile(lambda *xs: F.audio_cnn_opt_f16_gpu(*xs), input_types=[T(v) for v in a], options=opts)

    def f_own():
        mod(*a)
        C.gpu_sync()
    return f_mlx, f_own


def make_scatter(t, na):
    """Audio rows into the prompt embeddings (t rows, na audio placeholder rows at the end of the prompt's first part):
    ours scatter_audio (positions resolved on the host at encode time, the GPU copies), MLX = mlx-qwen3-asr's
    _merge (cumsum index map built ONCE outside the chain, per call: gather audio_features[cum_idx] + where). CHAIN
    dependent calls: the output is the next call's embeddings."""
    pad = 151676
    rng = np.random.default_rng(t + na)
    ids = np.full(t, 100, np.int64)
    ids[3:3 + na] = pad
    xn = (rng.standard_normal((t, 2048)) * 0.5).astype(np.float16)
    an = (rng.standard_normal((na, 2048)) * 0.5).astype(np.float16)
    mxx, ma = mx.array(xn), mx.array(an)
    mask = mx.array(ids == pad)
    cum = mx.maximum(mx.cumsum(mask.astype(mx.int32)) - 1, 0)
    mx.eval(mxx, ma, mask, cum)

    def f_mlx():
        o = mxx
        for _ in range(chain):
            o = mx.where(mask[:, None], ma[cum], o)
        mx.eval(o)
    lx, la = lk.from_numpy(xn, device="gpu"), lk.from_numpy(an, device="gpu")
    li = lk.from_numpy(ids)

    def own(x_, i_, a_):
        o = x_
        for _ in range(chain):
            o = F.scatter_audio_f16_gpu(o, i_, a_, pad)
        return o
    mod = lk.compile(own, input_types=[T(lx), T(li), T(la)], options=opts)

    def f_own():
        mod(lx, li, la)
        C.gpu_sync()
    return f_mlx, f_own


def make_emb(t):
    """Prompt embedding lookup (t ids, vocab 151936 x 2048): ours embedding_f16_gpu, MLX table[ids] (nn.Embedding).
    No output -> input dependency exists: CHAIN independent lookups per evaluation (MLX may overlap them: conservative
    for us). One 622 MB table per process, shared by every row of a sweep (2026-12-09: per row = ~20 GB per batch)."""
    global _emb_tab
    if "_emb_tab" not in globals():
        tab = (np.random.default_rng(0).standard_normal((151936, 2048)) * 0.02).astype(np.float16)
        _emb_tab = (mx.array(tab), lk.from_numpy(tab, device="gpu"))
        mx.eval(_emb_tab[0])
    mt, lt = _emb_tab
    ids = np.random.default_rng(t).integers(0, 151936, t).astype(np.int64)
    mi = mx.array(ids.astype(np.int32))
    mx.eval(mi)
    f_mlx = lambda: mx.eval(*[mt[mi] for _ in range(chain)])
    li = lk.from_numpy(ids)
    mod = lk.compile(lambda i_, t_: tuple(F.embedding_f16_gpu(i_, t_) for _ in range(chain)),
                     input_types=[T(li), T(lt)], options=opts)

    def f_own():
        mod(li, lt)
        C.gpu_sync()
    return f_mlx, f_own


def make_addpos(n):
    """Encoder positional add on n chunks of 13 tokens (x f16[n, 13, 1024] + pos[13, 1024]): ours add_pos_prefix, MLX x
    + pos then reshape (mlx-qwen3-asr per-chunk positions). CHAIN dependent calls through a view of the output."""
    rng = np.random.default_rng(n)
    xn = (rng.standard_normal((n, 13, 1024)) * 0.5).astype(np.float16)
    pn = (rng.standard_normal((13, 1024)) * 0.5).astype(np.float16)
    mxx, mp = mx.array(xn), mx.array(pn)
    mx.eval(mxx, mp)

    def f_mlx():
        o = mxx
        for _ in range(chain):
            o = (o + mp).reshape(n * 13, 1024).reshape(n, 13, 1024)
        mx.eval(o)
    lx, lp = lk.from_numpy(xn, device="gpu"), lk.from_numpy(pn, device="gpu")
    from lokinfer.graph import current_graph

    def own(x_, p_):
        o = x_
        for _ in range(chain):
            y = F.add_pos_prefix_f16_gpu(o, p_, n * 13)
            o = current_graph().view(y, lk.TensorType(lk.f16, [n, 13, 1024]))
        return y
    mod = lk.compile(own, input_types=[T(lx), T(lp)], options=opts)

    def f_own():
        mod(lx, lp)
        C.gpu_sync()
    return f_mlx, f_own


def make_lmattn(t, pos):
    """The Qwen3-ASR LM attention op as the model runs it (2026-12-09): ours attention_qkv_opt (QK-norm + RoPE + K / V
    written at pos..pos+t + GQA attention; at t = 1 one fused decode kernel) on qkv f16[t, 4096]; MLX as
    mlx-qwen3-asr's decoder attention with the faster mx.fast.rope (its own rope is cos / sin elementwise; text-only
    MRoPE = plain RoPE theta 1e6): rms_norm q / k per head, rope at offset pos, preallocated-cache slice writes, SDPA
    over the first pos + t keys (causal when t > 1). CHAIN calls depend through the cache (each reads what the previous
    wrote)."""
    cap = pos + t
    rng = np.random.default_rng(t + pos)
    qkvn = (rng.standard_normal((t, 4096)) * 0.5).astype(np.float16)
    qgn = (1 + 0.1 * rng.standard_normal(128)).astype(np.float16)
    kgn = (1 + 0.1 * rng.standard_normal(128)).astype(np.float16)
    kcn = (rng.standard_normal((cap, 1024)) * 0.5).astype(np.float16)
    vcn = (rng.standard_normal((cap, 1024)) * 0.5).astype(np.float16)
    mq = mx.array(qkvn[:, :2048].reshape(1, t, 16, 128))
    mk = mx.array(qkvn[:, 2048:3072].reshape(1, t, 8, 128))
    mv = mx.array(qkvn[:, 3072:].reshape(1, t, 8, 128).transpose(0, 2, 1, 3))
    mqg, mkg = mx.array(qgn), mx.array(kgn)
    cache = {"k": mx.array(kcn.reshape(cap, 8, 128).transpose(1, 0, 2)[None]),
             "v": mx.array(vcn.reshape(cap, 8, 128).transpose(1, 0, 2)[None])}
    mx.eval(mq, mk, mv, mqg, mkg, cache["k"], cache["v"])
    mask = "causal" if t > 1 else None

    def f_mlx():
        outs = []
        for _ in range(chain):
            q_ = mx.fast.rms_norm(mq, mqg, 1e-6).transpose(0, 2, 1, 3)
            k_ = mx.fast.rms_norm(mk, mkg, 1e-6).transpose(0, 2, 1, 3)
            q_ = mx.fast.rope(q_, 128, traditional=False, base=1e6, scale=1.0, offset=pos)
            k_ = mx.fast.rope(k_, 128, traditional=False, base=1e6, scale=1.0, offset=pos)
            cache["k"][..., pos:pos + t, :] = k_
            cache["v"][..., pos:pos + t, :] = mv
            outs.append(mx.fast.scaled_dot_product_attention(q_, cache["k"][:, :, :cap], cache["v"][:, :, :cap],
                                                             scale=128 ** -0.5, mask=mask))
        mx.eval(*outs, cache["k"], cache["v"])
    lq, lqg, lkg = (lk.from_numpy(a, device="gpu") for a in (qkvn, qgn, kgn))
    kc, vc = lk.from_numpy(kcn, device="gpu"), lk.from_numpy(vcn, device="gpu")
    P = lk.from_numpy(np.array([pos], np.int64))

    def own(q_, qg_, kg_, p_, k_, v_):
        return tuple(F.attention_qkv_opt_f16_gpu(q_, qg_, kg_, p_, k_, v_) for _ in range(chain))
    mod = lk.compile(own, input_types=[T(lq), T(lqg), T(lkg), T(P), lk.MutableType(lk.f16, [cap, 1024]),
                                       lk.MutableType(lk.f16, [cap, 1024])], options=opts)

    def f_own():
        mod(lq, lqg, lkg, P, kc, vc)
        C.gpu_sync()
    return f_mlx, f_own


def make_rms(m):
    """Standalone RMSNorm over m rows of the LM width (the final norm before the head): ours rmsnorm_f16_gpu, MLX
    mx.fast.rms_norm; CHAIN dependent calls (output -> next input)."""
    rng = np.random.default_rng(m)
    xn = (rng.standard_normal((m, D)) * 0.5).astype(np.float16)
    gn = (1 + 0.1 * rng.standard_normal(D)).astype(np.float16)
    resn = (rng.standard_normal((m, D)) * 2).astype(np.float16)
    mxx, mg, mxres = mx.array(xn), mx.array(gn), mx.array(resn)
    mx.eval(mxx, mg)

    def f_mlx():
        o = mxx
        for _ in range(chain):
            o = mx.fast.rms_norm(o, mg, EPS)
        mx.eval(o)
    lx, lg, lres = lk.from_numpy(xn, device="gpu"), lk.from_numpy(gn, device="gpu"), lk.from_numpy(resn, device="gpu")

    norm = F.rmsnorm_row_opt_f16_gpu if m == 1 else F.rmsnorm_f16_gpu  # 1 row: the graph's op since 2026-12-10

    def own(x_, g_):
        for _ in range(chain):
            x_ = norm(x_, g_, EPS)
        return x_
    mod = lk.compile(own, input_types=[T(lx), T(lg)], options=opts)

    def f_own():
        mod(lx, lg)
        C.gpu_sync()
    return f_mlx, f_own


def make_embdev(t):
    """Decode-step embedding with the ids on the GPU (embedding_dev_f16_gpu: ids written by the previous argmax), vs
    MLX table[ids]; CHAIN independent lookups (conservative for us)."""
    rng = np.random.default_rng(t)
    tab = (rng.standard_normal((151936, 2048)) * 0.02).astype(np.float16)
    ids = rng.integers(0, 151936, t).astype(np.int64)
    mt, mi = mx.array(tab), mx.array(ids.astype(np.int32))
    mx.eval(mt, mi)
    f_mlx = lambda: mx.eval(*[mt[mi] for _ in range(chain)])
    lt, li = lk.from_numpy(tab, device="gpu"), lk.from_numpy(ids, device="gpu")
    mod = lk.compile(lambda i_, t_: tuple(F.embedding_dev_f16_gpu(i_, t_) for _ in range(chain)),
                     input_types=[T(li), T(lt)], options=opts)

    def f_own():
        mod(li, lt)
        C.gpu_sync()
    return f_mlx, f_own


def make_w2v(sec):
    """wav2vec2-base-960h, one op of the opt graph at a clip of `sec` seconds vs mlx-audio's code for it (module doc)."""
    import mlx.nn as mnn
    from safetensors.numpy import load_file
    from lokinfer.graph import current_graph
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from models.wav2vec2 import model as W
    n_s = sec * 16000
    lens = [n_s]
    for k_, s_ in zip(W.CFG.conv_kernel, W.CFG.conv_stride):
        lens.append((lens[-1] - k_) // s_ + 1)
    t = lens[-1]
    ch = int(os.environ["CHAIN"]) if "CHAIN" in os.environ else (
        (4 if sec <= 1 else 2 if sec <= 5 else 1) if case == "fe" else 16 if t <= 249 else 4 if t <= 999 else 2)
    sd = _W2V_SD.get("sd") or _W2V_SD.setdefault("sd", W.fold_weights_opt())
    raw = _W2V_SD.get("raw") or _W2V_SD.setdefault("raw", load_file(str(W.SNAPSHOT / "model.safetensors")))
    p, q = "wav2vec2.", "wav2vec2.encoder.layers.0."
    h16 = lambda a: mx.array(np.asarray(a, np.float32).astype(np.float16))  # noqa: E731
    lin = lambda name: (h16(raw[name + ".weight"]), h16(raw[name + ".bias"]))  # noqa: E731
    rng = np.random.default_rng(sec)
    g = lambda a: lk.from_numpy(np.ascontiguousarray(a, dtype=np.float16 if a.dtype == np.float16 else np.float32), device="gpu")  # noqa: E731  (f16-exact GEMM weights stay f16)
    eps = W.CFG.eps
    hn = rng.standard_normal((t, 768)).astype(np.float32)

    def ln_m(x, name):
        return mx.fast.layer_norm(x, h16(raw[name + ".weight"]), h16(raw[name + ".bias"]), eps)
    if case == "fe":
        wave = np.load(Path(os.environ.get("W2V_WAVE", "/nonexistent"))) if "W2V_WAVE" in os.environ else None
        xn = (wave[:n_s] if wave is not None else 0.1 * rng.standard_normal(n_s)).astype(np.float32)
        xn = (xn - xn.mean()) / np.sqrt(xn.var() + 1e-7)
        convs = [h16(raw[f"{p}feature_extractor.conv_layers.{i}.conv.weight"].transpose(0, 2, 1)) for i in range(7)]
        gnm = mnn.GroupNorm(512, 512, affine=True, pytorch_compatible=True)
        gnm.weight = h16(raw[f"{p}feature_extractor.conv_layers.0.layer_norm.weight"])
        gnm.bias = h16(raw[f"{p}feature_extractor.conv_layers.0.layer_norm.bias"])
        x0 = mx.array(xn.astype(np.float16))[None, :, None]

        def mlx_link(x):
            y = mnn.gelu(gnm(mx.conv1d(x, convs[0], stride=5)))
            for i in range(1, 7):
                y = mnn.gelu(mx.conv1d(y, convs[i], stride=W.CFG.conv_stride[i]))
            return y.reshape(-1)[:n_s].reshape(1, n_s, 1)
        a = [g(xn), g(sd["conv0.w"]), g(sd["gn.g"]), g(sd["gn.b"])] + [g(sd[f"conv{i}.w"]) for i in range(1, 7)]

        def own_link(x_, w0, gg, gb, *ws):
            y, st = F.w2v_conv0_stats_f32_gpu(x_, w0, stride=5)
            y = F.w2v_gn_gelu_f32_gpu(y, F.w2v_gn_affine_f32_gpu(y, st, gg, gb, eps))
            for i in range(1, 7):
                y = F.w2v_conv_gemm_f32_gpu(y, ws[i - 1], k=W.CFG.conv_kernel[i], stride=W.CFG.conv_stride[i])
            return current_graph().view(y, lk.TensorType(lk.f32, [n_s])), y
        state = [x0]
    elif case == "fp":
        xn = rng.standard_normal((t, 512)).astype(np.float32)
        wm, bm = lin(f"{p}feature_projection.projection")

        def mlx_link(x):
            y = mx.addmm(bm, ln_m(x, f"{p}feature_projection.layer_norm"), wm.T)
            return y.reshape(-1)[: t * 512].reshape(t, 512)
        a = [g(xn), g(sd["fp.ln.g"]), g(sd["fp.ln.b"]), g(sd["fp.w"]), g(sd["fp.b"])]

        def own_link(x_, lg, lb, w_, b_):
            y = F.w2v_gemm_f32_gpu(F.w2v_ln_rows_f32_gpu(x_, lg, lb, eps), w_, b_)
            return current_graph().view(y, lk.TensorType(lk.f32, [t, 512])), y
        state = [mx.array(xn.astype(np.float16))]
    elif case == "pos":
        v = raw[f"{p}encoder.pos_conv_embed.conv.weight_v"].transpose(0, 2, 1)   # [768, k, 48] (mlx-audio sanitize)
        wv, wg = h16(v), h16(raw[f"{p}encoder.pos_conv_embed.conv.weight_g"].reshape(1, -1, 1))
        pb = h16(raw[f"{p}encoder.pos_conv_embed.conv.bias"])

        def mlx_link(x):
            w_ = wg * wv / mx.sqrt(mx.sum(mx.power(wv, 2), axis=(0, 2), keepdims=True))
            y = mx.conv1d(x[None], w_, 1, 64, 1, 16) + pb
            y = mnn.gelu(y[:, :-1, :])[0]
            return ln_m(x + y, f"{p}encoder.layer_norm")
        a = [g(hn), g(sd["pos.v"]), g(sd["pos.s"]), g(sd["pos.b"]), g(sd["enc.ln.g"]), g(sd["enc.ln.b"])]

        def own_link(h_, pv, ps, pb_, lg, lb):
            y = F.w2v_pos_ln_f32_gpu(F.w2v_group_pad_f32_gpu(h_, 16, 64), pv, ps, pb_, h_, lg, lb, 128, eps)
            return y, y
        state = [mx.array(hn.astype(np.float16))]
    else:
        wq, bq = lin(q + "attention.q_proj")
        wk, bk = lin(q + "attention.k_proj")
        wv_, bv = lin(q + "attention.v_proj")
        hd = lambda z: z.reshape(1, t, 12, 64).transpose(0, 2, 1, 3)  # noqa: E731

        def mlx_attn(x, attn=True):
            qq, kk, vv = mx.addmm(bq, x, wq.T) * 0.125, mx.addmm(bk, x, wk.T), mx.addmm(bv, x, wv_.T)
            if not attn:
                return qq, kk, vv
            o = mx.fast.scaled_dot_product_attention(hd(qq), hd(kk), hd(vv), scale=1.0)
            return o.transpose(0, 2, 1, 3).reshape(t, 768)
        if case == "qkv":
            def mlx_link(x):
                qq, kk, vv = mlx_attn(x, False)
                return qq, kk, vv
            a = [g(hn), g(sd["l0.qkv.w"]), g(sd["l0.qkv.b"])]

            def own_link(x_, w_, b_):  # f16 output (feeds the f16 attention); the next link reads its bytes as f32
                y = F.w2v_gemm_f32_gpu(x_, w_, b_, out_f16=True)
                return current_graph().view(y, lk.TensorType(lk.f32, [t, 768])), y
        elif case == "mha":
            mlx_link = mlx_attn
            a = [g(hn), g(sd["l0.qkv.w"]), g(sd["l0.qkv.b"])]

            def own_link(x_, w_, b_):  # the bias rides the qkv GEMM's epilogue
                y = F.w2v_flash_attn_gpu(F.w2v_gemm_f32_gpu(x_, w_, b_, out_f16=True), 12)
                return y, y
        elif case in ("out", "fc2", "head"):
            # Every link's GEMM input depends on the previous link (a fixed GEMM input lets mx.compile's CSE compute it
            # once: out read 2.3-5.3x, 12:15): out = LN(h + out_proj(h)); fc2 = the layer's FFN pair fc1 + GELU ->
            # fc2 + residual + LN (fc2 = this row minus the fc1 row); head = an out link -> head (head = minus out).
            wo, bo = lin(q + ("feed_forward.output_dense" if case == "fc2" else "attention.out_proj"))
            w1, b1 = lin(q + "feed_forward.intermediate_dense")
            wh, bh = lin("lm_head")
            lnn = q + ("final_layer_norm" if case == "fc2" else "layer_norm")
            kept = []

            def mlx_link(hh):
                f = mnn.gelu(mx.addmm(b1, hh, w1.T)) if case == "fc2" else hh
                y = ln_m(hh + mx.addmm(bo, f, wo.T), lnn)
                if case == "head":
                    kept.append(mx.addmm(bh, y, wh.T))
                return y
            pre, lnk = ("l0.fc2", "l0.ln2") if case == "fc2" else ("l0.out", "l0.ln1")
            a = [g(hn), g(sd[pre + ".w"]), g(sd[pre + ".b"]), g(sd[lnk + ".g"]), g(sd[lnk + ".b"]),
                 g(sd["l0.fc1.w"]), g(sd["l0.fc1.b"]), g(sd["head.w"]), g(sd["head.b"])]
            heads = []

            def own_link(h_, w_, b_, lg, lb, w1_, b1_, hw, hb):
                f_ = F.w2v_gemm_f32_gpu(h_, w1_, b1_, act="gelu_erf") if case == "fc2" else h_
                y = F.w2v_ln_rows_f32_gpu(F.w2v_gemm_f32_gpu(f_, w_, b_, residual=h_), lg, lb, eps)
                if case == "head":
                    heads.extend(F.w2v_ctc_head_mma_f32_gpu(y, hw, hb))  # (logits, log-probs)
                return y, y
        elif case == "fc1":
            w1, b1 = lin(q + "feed_forward.intermediate_dense")

            def mlx_link(x):
                y = mnn.gelu(mx.addmm(b1, x, w1.T))
                return y.reshape(-1)[: t * 768].reshape(t, 768)
            a = [g(hn), g(sd["l0.fc1.w"]), g(sd["l0.fc1.b"])]

            def own_link(x_, w_, b_):
                y = F.w2v_gemm_f32_gpu(x_, w_, b_, act="gelu_erf")
                return current_graph().view(y, lk.TensorType(lk.f32, [t, 768])), y
        else:
            raise SystemExit(f"MODEL=wav2vec2: unknown CASE {case}")
        state = [mx.array(hn.astype(np.float16))]

    def mlx_chain(x):
        outs = []
        for _ in range(ch):
            r = mlx_link(x)
            if isinstance(r, tuple):  # qkv: the chain feeds q (t x 768) to the next link
                outs += list(r[1:])
                r = r[0]
            x = r
        if case == "head":
            outs += kept[-ch:]
        return [x] + outs
    mfn = mx.compile(mlx_chain) if os.environ.get("MLX_COMPILE", "1") == "1" else mlx_chain

    def f_mlx():
        mx.eval(*mfn(state[0]))

    def own(*xs):
        xs = list(xs)
        heads.clear() if case == "head" else None
        for _ in range(ch):
            xs[0], last = own_link(*xs)
        return (last, *heads) if case == "head" else last
    mod = lk.compile(own, input_types=[T(v) for v in a], options=opts)
    _save_lkm(mod, a)
    print(f"wav2vec2 {case} {sec} s: T {t}, conv lengths {lens[1:]}, CHAIN {ch}", flush=True)

    def f_own():
        mod(*a)
        C.gpu_sync()
    return f_mlx, f_own


_W2V_SD = {}


def make(m):
    if MODEL == "wav2vec2":
        return make_w2v(m)
    if MODEL == "qwen38" and case == "gdn":
        return make_q38_gdn(m)
    if MODEL == "qwen38" and case.startswith("q38s:"):
        return make_q38_small(m)
    if case in ("g4as", "g4ag", "q38a"):
        return make_g4_attn(*m)
    if case in ("g4asq", "g4agq"):
        return make_g4_attnq(*m)
    if MODEL == "gemma4moe" and case == "moe":
        return make_g4moe(m)
    if MODEL == "gemma4moe" and case == "ffn":
        return make_g4ffn(m)
    if MODEL == "mn5" and case == "experts":
        return make_mn5x(m)
    if MODEL == "mn5" and case.startswith("q80:"):  # 2026-12-20: MN5 Q8_0 projections (q80:nkN_K) on the MN5 options
        return make_q38(m)
    if MODEL == "gemma4moe" and case == "moex":
        return make_g4moex(*m)
    if MODEL == "gemma4moe" and case == "emb":
        return make_g4emb(m)
    if MODEL in ("gemma4", "gemma4moe"):
        return make_g4(m)
    if MODEL == "qwen38":
        return make_q38(m)
    if case == "rmshead":  # 2026-12-10: the decode's fused final norm + head as its own L1 cell (certhead = the plain head)
        os.environ["RMS"] = "1"
        return make_certhead(m)
    if case == "lmattn":
        return make_lmattn(*m)
    if case == "rms":
        return make_rms(m)
    if case == "embdev":
        return make_embdev(m)
    if case == "scatter":
        return make_scatter(*m)
    if case == "emb":
        return make_emb(m)
    if case == "addpos":
        return make_addpos(m)
    if case == "cnn":
        return make_cnn(m)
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


import random as _random
_rng = _random.Random(1)


def run_blocks(f_mlx, f_own):
    """Alternating blocks; returns [(who, calls, our GPU us per call or None)] in time order."""
    out = []
    for b in range(blocks):
        for who in (("mlx", "own") if b % 2 == 0 else ("own", "mlx")):
            f = f_mlx if who == "mlx" else f_own
            if who == "own":
                C.gpu_record_cb_times(True)
                C.gpu_take_cb_times()
            t_b0 = time.perf_counter()
            n, end = 0, time.time() + block_s
            # at least 3 calls per block (big rows), at most MAX_CALLS (2026-12-09: xctrace's save time scales with the
            # number of GPU intervals; tiny ops ran thousands of calls per block and one batch's save took > 6 min)
            while (time.time() < end or n < 3) and n < max_calls:
                f()
                n += 1
            gpu = None
            if who == "own":
                cb = C.gpu_take_cb_times()
                C.gpu_record_cb_times(False)
                gpu = sum(e - s for s, e in cb) / n * 1e6
            out.append((who, n, gpu, t_b0, time.perf_counter()))
            time.sleep(gap_s * (0.6 + 0.8 * _rng.random()))  # jitter: one alignment of CPU windows to the trace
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



def own_intervals(xml: str, pid: int):
    """metal-gpu-intervals of process pid -> sorted [(start_s, dur_s)] (trace clock)."""
    ids = {m.group(1): int(m.group(2)) for m in re.finditer(r'<(?:start-time|duration) id="(\d+)" fmt="[^"]*">(\d+)<', xml)}
    procs = {m.group(1): m.group(2) for m in re.finditer(r'<process id="(\d+)" fmt="([^"]*)"', xml)}
    iv = []
    for r in re.findall(r"<row>(.*?)</row>", xml, re.S):
        m = re.search(r'<process (?:id="\d+" fmt="([^"]*)"|ref="(\d+)")', r)
        name = (m.group(1) or procs.get(m.group(2), "")) if m else ""
        if f"({pid})" not in name:
            continue
        v = [int(m.group(2)) if m.group(2) else ids.get(m.group(3), 0)
             for m in re.finditer(r'<(start-time|duration) (?:id="\d+" fmt="[^"]*">(\d+)<|ref="(\d+)"/>)', r)]
        if len(v) >= 2:
            iv.append((v[0] / 1e9, v[1] / 1e9))
    iv.sort()
    return iv


def assign(iv, windows):
    """2026-12-09 one recording per sweep: blocks are found by their CPU-side windows. The trace clock's offset to
    perf_counter is the one that puts the most GPU busy time inside the (jittered) windows; returns per-window durations
    in us and the offset."""
    import numpy as np
    st = np.array([a for a, _ in iv]); du = np.array([d for _, d in iv]); cum = np.concatenate([[0.0], np.cumsum(du)])
    w0 = np.array([a for a, _ in windows]); w1 = np.array([b for _, b in windows])
    # gaps between consecutive windows of a row must be empty at the true offset (short capped blocks made "most busy
    # time inside the windows" ambiguous: an MLX block came out empty, 2026-12-09)
    g0 = w1[:-1]; g1 = w0[1:]; keep = (g1 - g0) < 1.0  # within a row (rows are separated by warm-up + setup)
    g0, g1 = g0[keep], g1[keep]
    def score(offs):
        lo = np.searchsorted(st, w0[None, :] + offs[:, None]); hi = np.searchsorted(st, w1[None, :] + offs[:, None])
        inside = (cum[hi] - cum[lo]).sum(axis=1)
        nonempty = (hi > lo).sum(axis=1)
        glo = np.searchsorted(st, g0[None, :] + offs[:, None]); ghi = np.searchsorted(st, g1[None, :] + offs[:, None])
        ingap = (cum[ghi] - cum[glo]).sum(axis=1)
        return nonempty * 1e3 + (inside - 4 * ingap) / max(du.sum(), 1e-9)
    base = st[0] - w0[0]
    coarse = base + np.arange(-30.0, 30.0, 0.005)
    o = coarse[int(np.argmax(score(coarse)))]
    fine = o + np.arange(-0.01, 0.01, 0.0002)
    o = fine[int(np.argmax(score(fine)))]
    out = []
    for a, b in windows:
        lo, hi = np.searchsorted(st, a + o), np.searchsorted(st, b + o)
        out.append(list(du[lo:hi] * 1e6))
    return out, o


def record_sweep(items):
    """items: [(m, f_mlx, f_own)] -> {m: res} with each block's trace durations, all rows in ONE recording."""
    with tempfile.TemporaryDirectory() as td:
        tr = Path(td) / "t.trace"
        # 2026-12-09: a recording left running by a crashed earlier run kept a second Metal System Trace on the GPU and
        # corrupted later rows: refuse to start next to another recording, never leave ours behind
        # 2026-12-09: several race processes may run; only ONE xctrace lives at a time (flock, released by the kernel if
        # the holder dies). An xctrace whose --attach target is
        # dead is an orphan still recording system-wide: kill it.
        import fcntl
        lockf = open(Path(tempfile.gettempdir()) / "ab_gpu_time.rec.lock", "w")
        fcntl.flock(lockf, fcntl.LOCK_EX)
        ps = subprocess.run(["ps", "-axo", "pid=,args="], capture_output=True, text=True).stdout
        for line in ps.splitlines():
            mm = re.match(r"\s*(\d+) .*xctrace record .*--attach (\d+)", line)
            if mm:
                try:
                    os.kill(int(mm.group(2)), 0)
                except ProcessLookupError:
                    os.kill(int(mm.group(1)), 9)
                    print(f"  (killed orphan xctrace {mm.group(1)})", file=sys.stderr, flush=True)
        # 2026-12-19: a race stopped mid-recording left a 7.5 GB instruments*.ktrace that filled the disk (ENOSPC broke
        # every other process on the Mac). Under the lock no other race records: delete stale raw buffers (untouched
        # for 60 s), refuse to record with < MIN_FREE_GB free, and stop the recording if free space drops < 5 GB.
        for f in Path(tempfile.gettempdir()).glob("instruments*.ktrace"):
            try:
                if time.time() - f.stat().st_mtime > 60:
                    f.unlink()
                    print(f"  (removed stale {f.name})", file=sys.stderr, flush=True)
            except OSError:
                pass
        ktrace_before = set(Path(tempfile.gettempdir()).glob("instruments*.ktrace"))
        free_gb = shutil.disk_usage(tempfile.gettempdir()).free / 1e9
        if free_gb < float(os.environ.get("MIN_FREE_GB", "15")):
            sys.exit(f"ab_gpu_time: only {free_gb:.1f} GB free (< MIN_FREE_GB {os.environ.get('MIN_FREE_GB', '15')}): "
                     "a Metal System Trace can take several GB; free space first")
        rec = subprocess.Popen(["xcrun", "xctrace", "record", "--template", "Metal System Trace", "--attach",
                                str(os.getpid()), "--output", str(tr)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True)
        out = []
        try:
            # 2026-12-09: attach latency went 4 -> 18.8 s; wait for xctrace's own "recording" line, never a fixed sleep
            t_att = time.time()
            for line in rec.stdout:
                if "Ctrl-C to stop" in line:
                    break
            threading.Thread(target=rec.stdout.read, daemon=True).start()

            def _disk_guard():
                while rec.poll() is None:
                    if shutil.disk_usage(tempfile.gettempdir()).free < 5e9:
                        print("ab_gpu_time: < 5 GB free during the recording: stopping xctrace", file=sys.stderr, flush=True)
                        rec.send_signal(2)
                        os.kill(os.getpid(), signal.SIGTERM)
                        return
                    time.sleep(1)
            threading.Thread(target=_disk_guard, daemon=True).start()
            time.sleep(1)
            print(f"  (xctrace recording after {time.time() - t_att:.1f} s; {len(items)} rows in this recording)",
                  file=sys.stderr, flush=True)
            for m, f_mlx, f_own in items:
                end = time.time() + float(os.environ.get("WARM_S", "0.5"))
                while time.time() < end:  # warm-up, both engines (outside every window)
                    f_mlx()
                    f_own()
                time.sleep(gap_s * 3)
                out.append((m, run_blocks(f_mlx, f_own)))
            time.sleep(gap_s)
        finally:
            t_s = time.time()
            if rec.poll() is None:
                # aborted (SIGTERM / Ctrl-C / disk guard): no save, kill xctrace now (a save of a GB-size buffer takes
                # minutes and more disk); a normal end: SIGINT = stop + save
                rec.send_signal(9 if sys.exc_info()[0] is not None else 2)
            try:
                rec.wait(timeout=900)
            finally:
                for f in Path(tempfile.gettempdir()).glob("instruments*.ktrace"):  # even when the race dies here
                    if f not in ktrace_before and (rec.returncode != 0 or sys.exc_info()[0] is not None):
                        f.unlink(missing_ok=True)
            print(f"  (blocks {t_s - t_att:.0f} s, xctrace save {time.time() - t_s:.0f} s)", file=sys.stderr, flush=True)
        t_e = time.time()
        ex = subprocess.run(["xcrun", "xctrace", "export", "--input", str(tr), "--xpath",
                             '/trace-toc/run[@number="1"]/data/table[@schema="metal-gpu-intervals"]'],
                            capture_output=True, text=True)
        xml = ex.stdout
        print(f"  (export {time.time() - t_e:.0f} s, {len(xml) / 1e6:.0f} MB)", file=sys.stderr, flush=True)
        # the lock covers record + save + export: two live xctrace processes corrupt each other's documents ("Document
        # Missing Template Error", 2026-12-09); other race processes only set up meanwhile
        fcntl.flock(lockf, fcntl.LOCK_UN)
        if os.environ.get("KEEP_XML"):
            Path(os.environ["KEEP_XML"]).write_text(xml)
        # xctrace leaves its raw buffer (instruments*.ktrace, up to ~2 GB) in the temp dir: remove ours after the export
        for f in Path(tempfile.gettempdir()).glob("instruments*.ktrace"):
            if f not in ktrace_before:
                f.unlink(missing_ok=True)
    iv = own_intervals(xml, os.getpid())
    if not iv:
        print(f"trace has no intervals of this process (rc {ex.returncode}): {ex.stderr.strip()[:300]}", flush=True)
        return []
    # 1 ms padding (gaps >= 6 ms): every call syncs, so a block's GPU work lies inside its CPU window up to the fitted offset's error;
    # 20 / 50 ms padding reached into the next block once gaps were short (self-check 1.25, 2026-12-09)
    windows = [(t0 - 0.001, t1 + 0.001) for _, res in out for (_, _, _, t0, t1) in res]
    durs, off = assign(iv, windows)
    k, rows_out = 0, []
    for m, res in out:
        rows_out.append((m, [(who, n, gpu, durs[k + j]) for j, (who, n, gpu, _, _) in enumerate(res)]))
        k += len(res)
    return rows_out


def report(m, blocks_):
    mlx_us, own_us, own_tr = [], [], []
    for who, n, gpu, durs in blocks_:
        if who == "mlx":
            mlx_us.append(sum(durs) / max(n, 1) / chain)  # GPU busy per call (all its intervals in the block)
        else:
            own_us.append(gpu / chain)
            own_tr.append(sum(durs) / max(n, 1) / chain)  # self-check: our blocks measured by the same trace
    if min(mlx_us) <= 0 or min(own_tr) <= 0:
        print(f"{case} {m}: a block has no trace intervals (alignment): retry", flush=True)
        return False
    pairs = sorted(o / x for o, x in zip(own_us, mlx_us))
    o, x = statistics.median(own_us), statistics.median(mlx_us)
    ot = statistics.median(own_tr)
    label = f"{m[0]}@{m[1]}" if case in ("attn", "ropekv", "scatter", "lmattn", "g4as", "g4ag", "g4asq", "g4agq") else str(m)
    # quiet pairs: own block passes the self-check (trace / cb >= 0.98) and both engines within 5 % of their fastest block
    mo, mx_ = min(own_us), min(mlx_us)
    quiet = [ou / xu for ou, xu, tr in zip(own_us, mlx_us, own_tr) if tr / ou >= 0.98 and ou <= 1.05 * mo and xu <= 1.05 * mx_]
    qs = f"quiet {statistics.median(quiet):.3f} ({len(quiet)}/{len(pairs)})" if quiet else f"quiet - (0/{len(pairs)})"
    # EXPERIMENTAL (2026-12-17): per-pair statistics. win_frac = share of block pairs where ours is faster; ci95 = a
    # bootstrap 95 % interval of the median paired ratio. A cell is a trustworthy win only when the whole interval is
    # below 1 AND most pairs win; a median below 1 with ci95 straddling 1 is noise. Printed with AB_STATS=1.
    _r = np.random.default_rng(0); _p = np.array(pairs)
    _bs = np.median(_p[_r.integers(0, len(_p), (2000, len(_p)))], axis=1)
    ci95 = (float(np.percentile(_bs, 2.5)), float(np.percentile(_bs, 97.5)))
    win_frac = float((_p < 1.0).mean())
    if os.environ.get("AB_STATS"):
        qs += f"; ci95 {ci95[0]:.3f}..{ci95[1]:.3f}; wins {win_frac:.0%}"
    # 2026-12-09: L1 ratio = both engines' kernel time from the same trace (trace/trace). Our command buffers on big rows
    # hold GPU idle time their kernels do not (401@0: 553 us of kernels in a 1856 us buffer, nothing else running): an
    # S11 forward-pass item, recorded per row as self_check. A row is usable when every block has intervals and the self
    # check is not > 1.02 (> 1 = a window took someone else's intervals).
    clean = True
    # self check > 1.02: our trace intervals overlap (they sum to more than our command buffers' span, e.g. scatter's tiny
    # kernels, 2026-12-09): our true time is the cb span, so the row is scored ours-by-cb / MLX-by-trace (ratio_used)
    print(f"{case + ' ' + label:<14}{o:>10.1f}{x:>10.1f}{o / x:>10.3f}  {pairs[0]:.3f}..{pairs[-1]:.3f}"
          f"  (ours by trace {ot:.1f} us: trace/ours-cb {ot / o:.3f}; {qs}; trace/trace {ot / x:.3f})", flush=True)
    if os.environ.get("RESULTS"):  # one JSON line per row, for the scorer
        with open(os.environ["RESULTS"], "a") as f:
            f.write(json.dumps({"case": case, "row": label, "model": os.environ.get("MODEL", ""),
                                "opts": _cur_arm if _cur_arm not in ("{}",) else "", "ref": REF, "ours_us": float(o), "mlx_us": float(x),
                                "ratio": float(ot / x if ot / o <= 1.02 else o / x), "trace_ratio": float(ot / x), "cb_ratio": float(o / x), "trace_trace": float(ot / x), "self_check": float(ot / o),
                                "clean": bool(clean), "quiet": float(statistics.median(quiet)) if quiet else None,
                                "ci95": ci95, "win_frac": win_frac, "t": time.strftime("%F %T")}) + "\n")
    return clean


_rn = "llama.cpp" if REF == "llamacpp" else "MLX"
print(f"{'case':<14}{'ours us':>10}{_rn + ' us':>12}{'ours/' + _rn:>14}  per-pair range")
signal.signal(signal.SIGTERM, lambda *_: sys.exit("ab_gpu_time: terminated (xctrace stopped, its raw buffer removed)"))
if os.environ.get("NO_TRACE"):  # 2026-12-09: our cb time with NO xctrace attached (is the self-check gap trace overhead?)
    for m in rows:
        f_mlx, f_own = make(m)
        end = time.time() + 1.0
        while time.time() < end:
            f_mlx(); f_own()
        res = run_blocks(f_mlx, f_own)
        ou = [gpu / chain for who, n, gpu, *_ in res if who == "own"]
        print(f"notrace {case} {m}: ours cb {statistics.median(ou):.1f} us (min {min(ou):.1f})", flush=True)
    sys.exit(0)

# ARMS='[{...}, {...}]' (2026-12-09): every row x every option set compiled up front and raced in ONE recording (a
# loser group's whole option space for the price of one trace); each result line carries its arm's options
_base_opts = dict(opts)
ARMS = json.loads(os.environ.get("ARMS", "null")) or [json.loads(os.environ.get("OURS_OPTS", "{}"))]
_arm_of = {}
# row-major: a row's arms adjacent (2026-12-09: in an 84-item recording later items read 2x slower for BOTH engines and
# our self-check fell 1.00 -> 0.27: a long recording drifts, so arms must share their row's moment), and at most CHUNK
# items per recording (16 = the sweep batches that stayed clean)
todo = [(m, ai) for m in rows for ai in range(len(ARMS))]
CHUNK = int(os.environ.get("CHUNK", "16"))
for attempt in range(1 + int(os.environ.get("RETRY", "1"))):
    t_m = time.time()
    items = []
    for m, ai in todo:
        opts = dict(_base_opts); opts.update(ARMS[ai])
        items.append(((m, ai), *make(m)))
    opts = dict(_base_opts)
    print(f"  (setup {time.time() - t_m:.0f} s)", file=sys.stderr, flush=True)
    again = []
    recs = []
    for i0 in range(0, len(items), CHUNK):
        recs += record_sweep(items[i0:i0 + CHUNK])
    for (m, ai), blocks_ in recs:
        _cur_arm = json.dumps(ARMS[ai]) if os.environ.get("ARMS") else os.environ.get("OURS_OPTS", "")
        if os.environ.get("ARMS"):
            print(f"  arm {_cur_arm}", flush=True)
        if not report(m, blocks_):
            again.append((m, ai))
    if not again:
        break
    print(f"  (self-check failed on {len(again)} rows: retry {attempt + 1})", file=sys.stderr, flush=True)
    todo = again
