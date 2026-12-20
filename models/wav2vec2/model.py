"""wav2vec2-base-960h (Wav2Vec2ForCTC) on the lokinfer GPU: mono 16 kHz f32 waveform -> CTC logits + log-probs
(docs/impl-notes/wav2vec2-port-plan.md, docs/models/wav2vec2.md).

    from models.wav2vec2.model import Wav2Vec2Ctc
    m = Wav2Vec2Ctc.load()                    # fold the Hugging Face checkpoint (cached snapshot, offline)
    logits, log_probs = m(samples)            # samples f32[N] (PCM16 / 32768), N >= 400 -> 2 x f32[T, 32]

One GPU graph per call, from the raw waveform: the processor's per-waveform normalization, the 7-layer conv feature
encoder, the feature projection, the positional conv, 12 post-norm Transformer layers (full bidirectional attention
over all T frames: never split), the CTC head (f32 logits, f32 natural-log softmax). T = 1 + (N - 400) // 320.
f16 weights (the checkpoint's values are exactly f16) and activations, f32 accumulation and statistics.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.wav2vec2.reference import FIELD, SNAPSHOT, STRIDE, VOCAB, frames  # noqa: E402  (pure python, no torch)


@dataclass(frozen=True)
class Config:
    conv_dim: int = 512
    conv_kernel: tuple = (10, 3, 3, 3, 3, 2, 2)
    conv_stride: tuple = (5, 2, 2, 2, 2, 2, 2)
    hidden: int = 768
    heads: int = 12
    ffn: int = 3072
    layers: int = 12
    pos_kernel: int = 128
    pos_groups: int = 16
    vocab: int = VOCAB
    eps: float = 1e-5        # every LayerNorm / the GroupNorm
    norm_eps: float = 1e-7   # the processor's normalization


CFG = Config()


def check_config(snapshot: Path = SNAPSHOT) -> None:
    """The checkpoint's config.json / preprocessor_config.json must be the architecture this file implements."""
    c = json.loads((snapshot / "config.json").read_text())
    pp = json.loads((snapshot / "preprocessor_config.json").read_text())
    want = {"conv_dim": [CFG.conv_dim] * 7, "conv_kernel": list(CFG.conv_kernel), "conv_stride": list(CFG.conv_stride),
            "conv_bias": False, "feat_extract_norm": "group", "feat_extract_activation": "gelu", "hidden_act": "gelu",
            "do_stable_layer_norm": False, "hidden_size": CFG.hidden, "num_attention_heads": CFG.heads,
            "intermediate_size": CFG.ffn, "num_hidden_layers": CFG.layers, "num_conv_pos_embeddings": CFG.pos_kernel,
            "num_conv_pos_embedding_groups": CFG.pos_groups, "vocab_size": CFG.vocab, "layer_norm_eps": CFG.eps}
    bad = {k: (c.get(k), v) for k, v in want.items() if c.get(k) != v}
    if bad or not pp.get("do_normalize") or pp.get("sampling_rate") != 16000:
        raise ValueError(f"wav2vec2: unsupported checkpoint configuration {bad or pp}")


def fold_weights(snapshot: Path = SNAPSHOT) -> dict:
    """Checkpoint (safetensors f32) -> the f16 arrays the graph takes. Linear weights as [K, N]; conv weights in the
    PyTorch layout [Co, Ci / groups, K]; the positional conv's weight norm folded (w = g[k] v[:, :, k] / ||v[:, :, k]||,
    the norm over the output and input channels of each tap: torch weight_norm(dim=2)) in float64, rounded once."""
    from safetensors.numpy import load_file
    check_config(snapshot)
    raw = load_file(str(snapshot / "model.safetensors"))
    h = lambda a: np.ascontiguousarray(np.asarray(a, np.float32).astype(np.float16))  # noqa: E731
    p = "wav2vec2."
    sd = {}
    for i in range(7):
        sd[f"conv{i}.w"] = h(raw[f"{p}feature_extractor.conv_layers.{i}.conv.weight"])
    sd["conv.zero_b"] = np.zeros(CFG.conv_dim, np.float16)
    sd["gn.g"] = h(raw[f"{p}feature_extractor.conv_layers.0.layer_norm.weight"])
    sd["gn.b"] = h(raw[f"{p}feature_extractor.conv_layers.0.layer_norm.bias"])
    sd["fp.ln.g"] = h(raw[f"{p}feature_projection.layer_norm.weight"])
    sd["fp.ln.b"] = h(raw[f"{p}feature_projection.layer_norm.bias"])
    sd["fp.w"] = h(raw[f"{p}feature_projection.projection.weight"].T)
    sd["fp.b"] = h(raw[f"{p}feature_projection.projection.bias"])
    v = raw[f"{p}encoder.pos_conv_embed.conv.weight_v"].astype(np.float64)   # [768, 48, 128]
    g = raw[f"{p}encoder.pos_conv_embed.conv.weight_g"].astype(np.float64)   # [1, 1, 128]
    sd["pos.w"] = h(g * v / np.sqrt((v * v).sum(axis=(0, 1), keepdims=True)))
    sd["pos.b"] = h(raw[f"{p}encoder.pos_conv_embed.conv.bias"])
    sd["enc.ln.g"] = h(raw[f"{p}encoder.layer_norm.weight"])
    sd["enc.ln.b"] = h(raw[f"{p}encoder.layer_norm.bias"])
    for i in range(CFG.layers):
        q = f"{p}encoder.layers.{i}."
        for n in ("q", "k", "v", "out"):
            sd[f"l{i}.{n}.w"] = h(raw[f"{q}attention.{n}_proj.weight"].T)
            sd[f"l{i}.{n}.b"] = h(raw[f"{q}attention.{n}_proj.bias"])
        sd[f"l{i}.ln1.g"] = h(raw[f"{q}layer_norm.weight"])
        sd[f"l{i}.ln1.b"] = h(raw[f"{q}layer_norm.bias"])
        sd[f"l{i}.fc1.w"] = h(raw[f"{q}feed_forward.intermediate_dense.weight"].T)
        sd[f"l{i}.fc1.b"] = h(raw[f"{q}feed_forward.intermediate_dense.bias"])
        sd[f"l{i}.fc2.w"] = h(raw[f"{q}feed_forward.output_dense.weight"].T)
        sd[f"l{i}.fc2.b"] = h(raw[f"{q}feed_forward.output_dense.bias"])
        sd[f"l{i}.ln2.g"] = h(raw[f"{q}final_layer_norm.weight"])
        sd[f"l{i}.ln2.b"] = h(raw[f"{q}final_layer_norm.bias"])
    sd["head.w"] = h(raw["lm_head.weight"].T)
    sd["head.b"] = h(raw["lm_head.bias"])
    return sd


def fold_weights_opt(snapshot: Path = SNAPSHOT) -> dict:
    """Checkpoint -> the optimized graph's arrays (plan "Fusion plan"; GEMM weights f16, exact: every checkpoint tensor is
    f16-representable; the rest f32): conv0 [C, K]; conv1-6 as GEMM weights
    [k Ci, Co] ((k, ci) rows, the time-major window order); the positional conv per group [G, k cg, cg] ((k, c) rows,
    weight norm folded in float64, rounded to f32 once); q | k | v fused [768, 2304]; linear weights [K, N]. The head
    keeps the basic kernel's f16 (exact) arrays."""
    from safetensors.numpy import load_file
    check_config(snapshot)
    raw = load_file(str(snapshot / "model.safetensors"))
    f = lambda a: np.ascontiguousarray(np.asarray(a, np.float64).astype(np.float32))  # noqa: E731

    def h(a):  # GEMM weights: every checkpoint tensor is f16-exact (checked), so f16 storage is lossless
        a = np.ascontiguousarray(np.asarray(a, np.float32))
        o = a.astype(np.float16)
        assert np.array_equal(o.astype(np.float32), a), "wav2vec2 weight not f16-exact"
        return o
    p = "wav2vec2."
    sd = {"conv0.w": f(raw[f"{p}feature_extractor.conv_layers.0.conv.weight"][:, 0, :])}
    for i in range(1, 7):
        w = raw[f"{p}feature_extractor.conv_layers.{i}.conv.weight"]                 # [Co, Ci, k]
        sd[f"conv{i}.w"] = h(w.transpose(2, 1, 0).reshape(-1, w.shape[0]))
    sd["gn.g"] = f(raw[f"{p}feature_extractor.conv_layers.0.layer_norm.weight"])
    sd["gn.b"] = f(raw[f"{p}feature_extractor.conv_layers.0.layer_norm.bias"])
    sd["fp.ln.g"] = f(raw[f"{p}feature_projection.layer_norm.weight"])
    sd["fp.ln.b"] = f(raw[f"{p}feature_projection.layer_norm.bias"])
    sd["fp.w"] = h(raw[f"{p}feature_projection.projection.weight"].T)
    sd["fp.b"] = f(raw[f"{p}feature_projection.projection.bias"])
    v = raw[f"{p}encoder.pos_conv_embed.conv.weight_v"].astype(np.float64)   # [768, 48, 128]
    g = raw[f"{p}encoder.pos_conv_embed.conv.weight_g"].astype(np.float64)   # [1, 1, 128]
    G, cg, k = CFG.pos_groups, CFG.hidden // CFG.pos_groups, CFG.pos_kernel
    # the positional conv's weight norm, w[., ., k] = s[k] v[., ., k]: v f16 (exact) as [g, (k, c), j] + the per-tap
    # scale g / ||v|| (f32 from float64); the split-K kernel scales each tap's partial sum
    # the split-K kernel's form: v f16 (exact) in the same layout + the per-tap weight-norm scale g / ||v||
    sd["pos.v"] = h(v.reshape(G, cg, cg, k).transpose(0, 3, 2, 1).reshape(G, k * cg, cg))
    sd["pos.s"] = f((g / np.sqrt((v * v).sum(axis=(0, 1), keepdims=True))).reshape(k))
    sd["pos.b"] = f(raw[f"{p}encoder.pos_conv_embed.conv.bias"])
    sd["zero"] = np.zeros(CFG.hidden, np.float32)
    sd["enc.ln.g"] = f(raw[f"{p}encoder.layer_norm.weight"])
    sd["enc.ln.b"] = f(raw[f"{p}encoder.layer_norm.bias"])
    for i in range(CFG.layers):
        q = f"{p}encoder.layers.{i}."
        sd[f"l{i}.qkv.w"] = h(np.concatenate([raw[f"{q}attention.{n}_proj.weight"].T for n in "qkv"], 1))
        sd[f"l{i}.qkv.b"] = f(np.concatenate([raw[f"{q}attention.{n}_proj.bias"] for n in "qkv"]))
        sd[f"l{i}.out.w"] = h(raw[f"{q}attention.out_proj.weight"].T)
        sd[f"l{i}.out.b"] = f(raw[f"{q}attention.out_proj.bias"])
        sd[f"l{i}.ln1.g"] = f(raw[f"{q}layer_norm.weight"])
        sd[f"l{i}.ln1.b"] = f(raw[f"{q}layer_norm.bias"])
        sd[f"l{i}.fc1.w"] = h(raw[f"{q}feed_forward.intermediate_dense.weight"].T)
        sd[f"l{i}.fc1.b"] = f(raw[f"{q}feed_forward.intermediate_dense.bias"])
        sd[f"l{i}.fc2.w"] = h(raw[f"{q}feed_forward.output_dense.weight"].T)
        sd[f"l{i}.fc2.b"] = f(raw[f"{q}feed_forward.output_dense.bias"])
        sd[f"l{i}.ln2.g"] = f(raw[f"{q}final_layer_norm.weight"])
        sd[f"l{i}.ln2.b"] = f(raw[f"{q}final_layer_norm.bias"])
    sd["head.w"] = np.ascontiguousarray(raw["lm_head.weight"].T.astype(np.float16))
    sd["head.b"] = raw["lm_head.bias"].astype(np.float16)
    return sd


def _consts(sd: dict):
    """One GPU copy per weight array per graph build (captured as the graph's constants)."""
    import lokinfer as lk
    cache = {}

    def c(name):
        if name not in cache:
            cache[name] = lk.from_numpy(sd[name], device="gpu")
        return cache[name]
    return c


def _graph_basic(sd: dict, wave):
    """One op per reference step (W2V.7): wave f32[N] (on the GPU) -> (logits, log_probs) f32[T, 32]."""
    import lokinfer as lk
    F = lk.ops.f16_gpu
    c = _consts(sd)
    zb = c("conv.zero_b")
    x = F.w2v_normalize_f32_gpu(wave, CFG.norm_eps)
    x = lk.ops.reshape(x, [x.shape[0], 1])
    x = F.w2v_conv1d_f32_gpu(x, c("conv0.w"), zb, stride=CFG.conv_stride[0])
    x = F.w2v_gelu_f32_gpu(F.w2v_groupnorm_time_f32_gpu(x, c("gn.g"), c("gn.b"), CFG.eps))
    for i in range(1, 7):
        x = F.w2v_gelu_f32_gpu(F.w2v_conv1d_f32_gpu(x, c(f"conv{i}.w"), zb, stride=CFG.conv_stride[i]))
    # Every activation is f32 (weights stay f16): one frame of a real 30 s clip is chaotic enough that f16
    # activations anywhere (1e-3 noise, even in the conv stack) blow its logits up by > 1 (plan doc "Correctness").
    x = F.w2v_layernorm_f32_gpu(x, c("fp.ln.g"), c("fp.ln.b"), CFG.eps)
    h = F.w2v_gemm_bias_f32_gpu(x, c("fp.w"), c("fp.b"))
    pos = F.w2v_conv1d_f32_gpu(h, c("pos.w"), c("pos.b"), pad=CFG.pos_kernel // 2, groups=CFG.pos_groups, trim=1)
    h = F.w2v_layernorm_f32_gpu(lk.ops.add_f32_gpu(h, F.w2v_gelu_f32_gpu(pos)), c("enc.ln.g"), c("enc.ln.b"), CFG.eps)
    for i in range(CFG.layers):
        p = f"l{i}."
        q, k, v = (F.w2v_gemm_bias_f32_gpu(h, c(p + n + ".w"), c(p + n + ".b")) for n in ("q", "k", "v"))
        a = F.w2v_attention_f32_gpu(q, k, v, heads=CFG.heads)
        h = lk.ops.add_f32_gpu(h, F.w2v_gemm_bias_f32_gpu(a, c(p + "out.w"), c(p + "out.b")))
        h = F.w2v_layernorm_f32_gpu(h, c(p + "ln1.g"), c(p + "ln1.b"), CFG.eps)
        f = F.w2v_gelu_f32_gpu(F.w2v_gemm_bias_f32_gpu(h, c(p + "fc1.w"), c(p + "fc1.b")))
        f = F.w2v_gemm_bias_f32_gpu(f, c(p + "fc2.w"), c(p + "fc2.b"))
        h = F.w2v_layernorm_f32_gpu(lk.ops.add_f32_gpu(h, f), c(p + "ln2.g"), c(p + "ln2.b"), CFG.eps)
    return F.w2v_ctc_head_f32_gpu(h, c("head.w"), c("head.b"))


def _graph_opt(sd: dict, wave):
    """The optimized graph (plan "Fusion plan", W2V.10): conv0 + GroupNorm statistics, strided conv GEMMs, the
    positional conv as per-group GEMMs, steel GEMMs with fused epilogues, f32 flash attention. Every activation f32."""
    import lokinfer as lk
    F, T, K = lk.ops.f16_gpu, lk.ops, lk.ops.kokoro_gpu
    c = _consts(sd)
    x = F.w2v_normalize_mt_f32_gpu(wave, CFG.norm_eps)  # W2V.12: many threadgroups (the basic one: 1)
    y, st = F.w2v_conv0_stats_f32_gpu(x, c("conv0.w"), stride=CFG.conv_stride[0])
    x = F.w2v_gn_gelu_f32_gpu(y, F.w2v_gn_affine_f32_gpu(y, st, c("gn.g"), c("gn.b"), CFG.eps))
    for i in range(1, 7):
        x = F.w2v_conv_gemm_f32_gpu(x, c(f"conv{i}.w"), k=CFG.conv_kernel[i], stride=CFG.conv_stride[i])
    x = F.w2v_ln_rows_f32_gpu(x, c("fp.ln.g"), c("fp.ln.b"), CFG.eps)
    h = F.w2v_gemm_f32_gpu(x, c("fp.w"), c("fp.b"))
    xg = F.w2v_group_pad_f32_gpu(h, CFG.pos_groups, CFG.pos_kernel // 2)
    h = F.w2v_pos_ln_f32_gpu(xg, c("pos.v"), c("pos.s"), c("pos.b"), h, c("enc.ln.g"), c("enc.ln.b"), CFG.pos_kernel,
                             CFG.eps)
    for i in range(CFG.layers):
        p = f"l{i}."
        a = F.w2v_flash_attn_gpu(F.w2v_gemm_f32_gpu(h, c(p + "qkv.w"), c(p + "qkv.b"), out_f16=True), CFG.heads)
        h = F.w2v_ln_rows_f32_gpu(F.w2v_gemm_f32_gpu(a, c(p + "out.w"), c(p + "out.b"), residual=h),
                                c(p + "ln1.g"), c(p + "ln1.b"), CFG.eps)
        f = F.w2v_gemm_f32_gpu(h, c(p + "fc1.w"), c(p + "fc1.b"), act="gelu_erf")
        h = F.w2v_ln_rows_f32_gpu(F.w2v_gemm_f32_gpu(f, c(p + "fc2.w"), c(p + "fc2.b"), residual=h),
                                c(p + "ln2.g"), c(p + "ln2.b"), CFG.eps)
    return F.w2v_ctc_head_mma_f32_gpu(h, c("head.w"), c("head.b"))


GRAPHS = {"basic": _graph_basic, "opt": _graph_opt}
FOLDS = {"basic": fold_weights, "opt": fold_weights_opt}


def build(sd: dict, variant: str = "opt", options: dict | None = None):
    """The compiled model: (wave f32[N] on the CPU) -> (logits, log_probs) f32[T, 32] on the CPU."""
    import lokinfer as lk
    N = lk.Sym("N")
    fn = GRAPHS[variant]

    def graph(wave):
        logits, logp = fn(sd, lk.ops.to_gpu(wave))
        return lk.ops.to_cpu(logits), lk.ops.to_cpu(logp)
    opts = dict(options or {})
    if variant == "basic":  # one thread per output: a 30 s pass in one command buffer hits the GPU watchdog
        opts.setdefault("gpu.work_budget_gflop", "4")
    return lk.compile(graph, input_types=[lk.TensorType(lk.f32, [N])], options=opts)


def runtime_options(device: str = "mac-gpu") -> dict:
    import lokinfer as lk
    return lk.runtime_options("wav2vec2", device) or {}


MAX_SAMPLES = 30 * 16000  # one attention context; longer audio is rejected, never split silently


def validate(samples) -> np.ndarray:
    """The input contract: a 1-D float32 waveform (PCM16 / 32768 at 16 kHz), finite, 400 (one frame) to 480000
    (30 s, one attention context) samples. Longer input raises: the caller chooses how to split it."""
    x = np.asarray(samples)
    if x.ndim != 1:
        raise ValueError(f"wav2vec2: expected a 1-D mono waveform, got shape {x.shape}")
    if x.dtype != np.float32:
        raise ValueError(f"wav2vec2: expected float32 samples, got {x.dtype}")
    frames(x.shape[0])  # raises below 400 samples
    if x.shape[0] > MAX_SAMPLES:
        raise ValueError(f"wav2vec2: {x.shape[0]} samples is longer than 30 s ({MAX_SAMPLES}); split it first "
                         "(this model never splits audio itself)")
    if not np.isfinite(x).all():
        raise ValueError("wav2vec2: the waveform has NaN / inf samples")
    return np.ascontiguousarray(x)


class Wav2Vec2Ctc:
    """The reusable model: call it with one waveform, get (logits, log_probs) f32[T, 32] (contiguous, vocabulary order
    = vocab.json ids, 0 = `<pad>` = the CTC blank)."""

    def __init__(self, compiled):
        self._m = compiled

    @classmethod
    def load(cls, variant: str = "opt", options: dict | None = None, sd: dict | None = None):
        opts = runtime_options()
        opts.update(options or {})
        return cls(build(sd if sd is not None else FOLDS[variant](), variant, opts))

    @classmethod
    def from_package(cls, folder=None, options: dict | None = None):
        """The exported model folder (models/wav2vec2/export.py; default ~/.cache/lokinfer/models/wav2vec2-base-960h):
        no Hugging Face snapshot, no PyTorch; the graph's tuned runtime options come from its metadata."""
        import lokinfer as lk
        d = Path(folder) if folder else Path.home() / ".cache" / "lokinfer" / "models" / "wav2vec2-base-960h"
        if not (d / ".complete").exists():
            raise FileNotFoundError(f"{d}: no complete wav2vec2 model folder (run python -m models.wav2vec2.export)")
        g = json.loads((d / "manifest.json").read_text())["graphs"]["forward.gpu"]
        return cls(lk.load_split(d / g["skeleton"], [d / c for c in g["constants"]], options=options))

    def __call__(self, samples) -> tuple[np.ndarray, np.ndarray]:
        import lokinfer as lk
        x = validate(samples)
        logits, logp = self._m(lk.from_numpy(x))
        # copies: the outputs may be views of buffers the next call reuses
        return np.array(logits.numpy(), copy=True), np.array(logp.numpy(), copy=True)

    def log_probs(self, samples) -> np.ndarray:
        """Contiguous f32[T, 32] natural-log CTC probabilities (the forced aligner's input)."""
        return self(samples)[1]
