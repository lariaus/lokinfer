"""Qwen3-ASR-1.7B on lokinfer (docs/impl-notes/qwen3-asr-port-plan.md Q3, op contract qwen3-asr-f16-kernels.md).

    from models.qwen3_asr import model as M, reference as R
    sd = M.fold_weights(R.load_model())        # HF layouts -> lokinfer layouts, f16, once
"""
from __future__ import annotations

import numpy as np

ENC_LAYERS, ENC_D, ENC_HEADS, ENC_FFN, ENC_WINDOW = 24, 1024, 16, 4096, 104
LM_LAYERS, LM_D, LM_QH, LM_KVH, LM_HD, LM_FFN = 28, 2048, 16, 8, 128, 6144
VOCAB, ROPE_THETA, RMS_EPS, LN_EPS = 151936, 1e6, 1e-6, 1e-5
ENC_CLAMP = 65504.0 - 1000.0  # modeling_qwen3_asr.py: the encoder layer output is clamped under f16
CONV_C, CHUNK_ROWS = 480, 13  # conv channels; rows (time steps) per 1 s chunk after the 3 stride-2 convs
CNN_FREQ = 16  # freq bins after the convs (128 / 8)
VARIANTS = ("basic", "opt")  # graph variants; "opt" = basic + obvious fusions (plan Q5)
OPT_DEVICES = ("cpu", "gpu")  # devices whose optimized kernels have landed (Q5)


def _f16(t) -> np.ndarray:
    return np.ascontiguousarray(t.detach().float().cpu().numpy().astype(np.float16))


def fold_weights(hf_model) -> dict[str, np.ndarray]:
    """HF state -> lokinfer layouts, f16 (the checkpoint is bf16: converted once, here).

    Conv weights: HF [Co, Ci, kf, kt] (H = freq, W = time) -> [Co, kt, kf, Ci] (NHWC with H = time, W = freq).
    conv_out: HF Linear [1024, 7680] over (channel, freq) -> [7680, 1024] over (freq, channel) (our NHWC flatten).
    Linear weights: [out, in] -> [in, out] (GEMM [K, N]). The tied embedding is stored once ("embed").
    """
    m = hf_model.model
    enc, lm, pj = m.audio_tower, m.language_model, m.multi_modal_projector
    sd: dict[str, np.ndarray] = {}
    for i, conv in enumerate((enc.conv2d1, enc.conv2d2, enc.conv2d3), 1):
        sd[f"enc.conv{i}.w"] = _f16(conv.weight.permute(0, 3, 2, 1))
        sd[f"enc.conv{i}.b"] = _f16(conv.bias)
    w = enc.conv_out.weight  # [1024, 480 * 16], input index c * 16 + f
    sd["enc.conv_out.w"] = _f16(w.reshape(ENC_D, CONV_C, CNN_FREQ).permute(2, 1, 0).reshape(CNN_FREQ * CONV_C, ENC_D))
    sd["enc.pos"] = _f16(enc.positional_embedding.positional_embedding[:CHUNK_ROWS])
    for i, L in enumerate(enc.layers):
        p = f"enc.{i}."
        a = L.self_attn
        for n in ("q", "k", "v"):
            sd[p + n + ".w"] = _f16(getattr(a, f"{n}_proj").weight.t())
            sd[p + n + ".b"] = _f16(getattr(a, f"{n}_proj").bias)
        sd[p + "o.w"], sd[p + "o.b"] = _f16(a.out_proj.weight.t()), _f16(a.out_proj.bias)
        sd[p + "ln1.g"], sd[p + "ln1.b"] = _f16(L.self_attn_layer_norm.weight), _f16(L.self_attn_layer_norm.bias)
        sd[p + "ln2.g"], sd[p + "ln2.b"] = _f16(L.final_layer_norm.weight), _f16(L.final_layer_norm.bias)
        sd[p + "fc1.w"], sd[p + "fc1.b"] = _f16(L.fc1.weight.t()), _f16(L.fc1.bias)
        sd[p + "fc2.w"], sd[p + "fc2.b"] = _f16(L.fc2.weight.t()), _f16(L.fc2.bias)
    sd["enc.ln_post.g"], sd["enc.ln_post.b"] = _f16(enc.ln_post.weight), _f16(enc.ln_post.bias)
    sd["proj1.w"], sd["proj1.b"] = _f16(pj.linear_1.weight.t()), _f16(pj.linear_1.bias)
    sd["proj2.w"], sd["proj2.b"] = _f16(pj.linear_2.weight.t()), _f16(pj.linear_2.bias)
    sd["embed"] = _f16(lm.embed_tokens.weight)  # [V, 2048]: gather table AND the tied LM head
    for i, L in enumerate(lm.layers):
        p = f"lm.{i}."
        a, mlp = L.self_attn, L.mlp
        sd[p + "ln1.g"], sd[p + "ln2.g"] = _f16(L.input_layernorm.weight), _f16(L.post_attention_layernorm.weight)
        for n in ("q", "k", "v", "o"):
            sd[p + n + ".w"] = _f16(getattr(a, f"{n}_proj").weight.t())
        sd[p + "qn.g"], sd[p + "kn.g"] = _f16(a.q_norm.weight), _f16(a.k_norm.weight)
        sd[p + "gate.w"], sd[p + "up.w"] = _f16(mlp.gate_proj.weight.t()), _f16(mlp.up_proj.weight.t())
        sd[p + "down.w"] = _f16(mlp.down_proj.weight.t())
    sd["lm.norm.g"] = _f16(lm.norm.weight)
    return sd


# --- folded f16 weights on disk (no HF model object needed; memory = one tensor at a time) ---------------------------

import os  # noqa: E402

WEIGHTS_DIR = os.path.expanduser("~/.cache/lokinfer/qwen3asr/weights_f16")


def _sinusoids(length: int = CHUNK_ROWS, channels: int = ENC_D):
    """The encoder's per-chunk position table (SinusoidsPositionEmbedding, modeling_qwen3_asr.py; not a checkpoint
    tensor: a non-persistent buffer computed at init)."""
    import torch

    inc = np.log(10000) / (channels // 2 - 1)
    inv = torch.exp(-inc * torch.arange(channels // 2).float())
    t = torch.arange(length)[:, None] * inv[None, :]
    return torch.cat([torch.sin(t), torch.cos(t)], dim=1)


def fold_checkpoint(out_dir: str = WEIGHTS_DIR) -> str:
    """fold_weights straight from the pinned safetensors, one tensor at a time, into out_dir/<name>.npy (f16).
    Same arrays as fold_weights(R.load_model()); peak memory ~ the largest tensor. Idempotent."""
    import glob

    import torch
    from safetensors import safe_open

    if os.path.exists(os.path.join(out_dir, "DONE")):
        return out_dir
    os.makedirs(out_dir, exist_ok=True)
    snap = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--Qwen--Qwen3-ASR-1.7B-hf/snapshots/bcd2b5b7f32b480ab5790554cfa8347f246a14f3"))[0]

    def save(name, t):
        np.save(os.path.join(out_dir, name + ".npy"), _f16(t))

    def tr(t):
        return t.t()

    with safe_open(os.path.join(snap, "model.safetensors"), "pt") as f:
        for key in f.keys():
            t = f.get_tensor(key)
            k = key.removeprefix("model.")
            if k.startswith("audio_tower.conv2d") and k.endswith(".weight"):
                save(f"enc.conv{k[18]}.w", t.permute(0, 3, 2, 1))
            elif k.startswith("audio_tower.conv2d"):
                save(f"enc.conv{k[18]}.b", t)
            elif k == "audio_tower.conv_out.weight":
                save("enc.conv_out.w", t.reshape(ENC_D, CONV_C, CNN_FREQ).permute(2, 1, 0).reshape(CNN_FREQ * CONV_C, ENC_D))
            elif k.startswith("audio_tower.layers."):
                i, rest = k[len("audio_tower.layers."):].split(".", 1)
                p = f"enc.{i}."
                m = {"self_attn.q_proj": "q", "self_attn.k_proj": "k", "self_attn.v_proj": "v", "self_attn.out_proj": "o",
                     "fc1": "fc1", "fc2": "fc2", "self_attn_layer_norm": "ln1", "final_layer_norm": "ln2"}
                mod, kind = rest.rsplit(".", 1)
                if mod in ("self_attn_layer_norm", "final_layer_norm"):
                    save(p + m[mod] + (".g" if kind == "weight" else ".b"), t)
                else:
                    save(p + m[mod] + (".w" if kind == "weight" else ".b"), tr(t) if kind == "weight" else t)
            elif k.startswith("audio_tower.ln_post."):
                save("enc.ln_post." + ("g" if k.endswith("weight") else "b"), t)
            elif k.startswith("multi_modal_projector.linear_"):
                n = k[len("multi_modal_projector.linear_")]
                save(f"proj{n}." + ("w" if k.endswith("weight") else "b"), tr(t) if k.endswith("weight") else t)
            elif k == "language_model.embed_tokens.weight":
                save("embed", t)
            elif k == "language_model.norm.weight":
                save("lm.norm.g", t)
            elif k.startswith("language_model.layers."):
                i, rest = k[len("language_model.layers."):].split(".", 1)
                p = f"lm.{i}."
                names = {"input_layernorm.weight": "ln1.g", "post_attention_layernorm.weight": "ln2.g",
                         "self_attn.q_norm.weight": "qn.g", "self_attn.k_norm.weight": "kn.g"}
                if rest in names:
                    save(p + names[rest], t)
                else:
                    mod = rest.removesuffix(".weight").split(".")[-1]
                    save(p + {"q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "o", "gate_proj": "gate",
                              "up_proj": "up", "down_proj": "down"}[mod] + ".w", tr(t))
            elif k != "lm_head.weight":  # lm_head is tied to embed_tokens
                raise KeyError(f"unhandled checkpoint tensor {key}")
            del t
    save("enc.pos", _sinusoids())
    open(os.path.join(out_dir, "DONE"), "w").close()
    return out_dir


def load_weights(out_dir: str = WEIGHTS_DIR) -> dict[str, np.ndarray]:
    """The folded f16 weights, memory-mapped (file-backed pages: no extra RAM beyond what the kernels touch)."""
    fold_checkpoint(out_dir)
    return {f[:-4]: np.load(os.path.join(out_dir, f), mmap_mode="r") for f in os.listdir(out_dir) if f.endswith(".npy")}


# --- lokinfer graphs (Q3 basic) ------------------------------------------------------------------------------------

class _GpuOps:
    """lk.ops.f16_gpu under the contract's plain names (the CPU module lk.ops.f16 already uses them)."""

    def __getattr__(self, name):
        import lokinfer as lk

        return getattr(lk.ops.f16_gpu, f"{name}_f16_gpu")


def _ops(device: str):
    import lokinfer as lk

    return lk.ops.f16 if device == "cpu" else _GpuOps()


def _io(device: str):
    """(to_device, to_cpu) for the graph's float inputs / outputs: explicit boundaries on the GPU, identity on the
    CPU. ids / pos stay graph inputs on the CPU (the GPU kernels read them at encode time)."""
    import lokinfer as lk

    if device == "cpu":
        return (lambda x: x), (lambda x: x)
    return lk.ops.to_gpu, lk.ops.to_cpu


def _consts(sd: dict, device: str):
    import lokinfer as lk

    cache: dict = {}

    def c(key):
        if key not in cache:
            arr = sd[key]
            if device == "cpu":
                cache[key] = lk.from_numpy(arr)
            else:
                # one GPU copy per weight array, shared by every graph built over it (I4.49, 2026-11-13: each graph
                # copied all ~3 GB again). Cached on the array itself (np.memmap takes attributes; plain ndarrays don't
                # and keep a per-graph copy), so it lives exactly as long as the caller's weights.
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


def build_encoder(sd: dict, device: str = "cpu", variant: str = "basic", options: dict | None = None):
    """features f32[n, 128, 100] (the 1 s mel chunks) + n_audio i64[1] (N_a) -> audio f16[N_a, 2048].

    The HF encoder in lokinfer ops: the conv front end chunk by chunk (audio_cnn), per-chunk positions + the first N_a
    rows (add_pos_prefix), 24 pre-LN layers (LayerNorm eps 1e-5, windowed non-causal attention of 104 rows, GELU(erf)
    FFN, the f16 clamp after the second residual), ln_post, projector (Linear, GELU, Linear)."""
    import lokinfer as lk

    assert variant in VARIANTS and (variant != "opt" or device in OPT_DEVICES), f"{variant} not built on {device}"
    O, c = _ops(device), _consts(sd, device)
    to_dev, to_cpu = _io(device)
    n = lk.Sym("n")
    # model.enc_weights (runtime_options.json, model-level): "nk" = the [N, K] encoder GEMM weights (fold_enc_nk) and
    # the *_nk_opt ops; "kn" (default) = the [K, N] ones. Only when the folded weights are loaded.
    enc_nk = (variant == "opt" and (options or {}).get("model.enc_weights", "kn") == "nk" and "enc.0.qkv.wt" in sd)

    def fn(features, n_audio):
        A = lk.ops.dim_read(n_audio, 0, "A")
        if variant == "opt":
            return to_cpu(_encoder_opt(O, c, to_dev(features), A, enc_nk))
        x = O.audio_cnn(to_dev(features), c("enc.conv1.w"), c("enc.conv1.b"), c("enc.conv2.w"), c("enc.conv2.b"),
                        c("enc.conv3.w"), c("enc.conv3.b"), c("enc.conv_out.w"))
        h = O.add_pos_prefix(x, c("enc.pos"), A)
        for i in range(ENC_LAYERS):
            p = f"enc.{i}."
            a = O.layernorm(h, c(p + "ln1.g"), c(p + "ln1.b"), LN_EPS)
            q = O.gemm_bias(a, c(p + "q.w"), c(p + "q.b"))
            k = O.gemm_bias(a, c(p + "k.w"), c(p + "k.b"))
            v = O.gemm_bias(a, c(p + "v.w"), c(p + "v.b"))
            att = O.attention_window(q, k, v, heads=ENC_HEADS, window=ENC_WINDOW)
            h = O.add(h, O.gemm_bias(att, c(p + "o.w"), c(p + "o.b")))
            a = O.layernorm(h, c(p + "ln2.g"), c(p + "ln2.b"), LN_EPS)
            f = O.gelu_erf(O.gemm_bias(a, c(p + "fc1.w"), c(p + "fc1.b")))
            h = O.add_clamp(h, O.gemm_bias(f, c(p + "fc2.w"), c(p + "fc2.b")), ENC_CLAMP)
        h = O.layernorm(h, c("enc.ln_post.g"), c("enc.ln_post.b"), LN_EPS)
        h = O.gelu_erf(O.gemm_bias(h, c("proj1.w"), c("proj1.b")))
        return to_cpu(O.gemm_bias(h, c("proj2.w"), c("proj2.b")))

    rt = {k: v for k, v in options.items() if not k.startswith("model.")} if options is not None else None
    return lk.compile(fn, input_types=[lk.TensorType(lk.f32, [n, 128, 100]), lk.TensorType(lk.i64, [1])],
                      options=graph_options(rt, "encoder"))


def build_generate(sd: dict, device: str = "cpu", variant: str = "basic", debug_layers: bool = False,
                   debug_norm: bool = False, options: dict | None = None, nk: bool | None = None,
                   lm_weights: str | None = None, rms_ss: bool = True, prune_last: bool = True, token_io: bool = False,
                   cert: bool = True, tok_out: bool = False):
    """Prefill chunks and decode steps of the LM, the KV cache being a caller-owned MUTABLE input:
    ids i64[T] (T <= 2048 new tokens), audio f16[A, 2048] (the rows the chunk's <|audio_pad|> ids take, in order; any
    1-row tensor when there are none), pos i64[1] (tokens already in the cache), kv f16[28, 2, P, 1024] (layers x K/V
    x positions x kv width; written in place, P = the caller's capacity, e.g. kv_cache(...)) -> f32[1, 151936] logits
    of the last new token. Qwen3: RMSNorm eps 1e-6, QK-norm then RoPE (theta 1e6), causal GQA 16 / 8 heads x 128,
    SwiGLU. One compiled model serves any capacity and any number of sequences (one kv per sequence).

    token_io=True (GPU opt, phase 3 P5 pipelined decode): the decode-step graph whose token never leaves the GPU:
    ids i64[1] (the previous step's output buffer: read by the GPU only, embedding_dev), pos i64[1], kv -> i64[1] =
    argmax of the logits (torch's rule) on the GPU. No audio input (decode tokens are plain embeddings, as in the
    reference's generate), no CPU work, no GPU -> CPU sync: steps can be queued before the previous token is read.
    cert=True (with the embed.cert.* tables, fold_cert): the head + argmax is lm_head_argmax_cert_opt (phase 3 P11: a
    certified 6-bit screen, then the dense head's own arithmetic on the survivors: the same token, ~0.39x the bytes)."""
    import lokinfer as lk
    from lokinfer.graph import current_graph
    from lokinfer.ops._def import _as_value

    assert variant in VARIANTS and (variant != "opt" or device in OPT_DEVICES), f"{variant} not built on {device}"
    O, c = _ops(device), _consts(sd, device)
    to_dev, to_cpu = _io(device)
    # LM weight format of the GPU's optimized graph: "nk" (f16 [N, K], HF Linear's layout: the GPU default since
    # 2026-11-13, I4.48: with the K-split decode GEMVs (f16.gemv_nk = ks8x1) decode beats llama.cpp's f16 Metal by
    # 2.7-6.3 % on the Mac; the [K, N] GEMVs lost 5-27 % per kernel to its kernel_mul_mv_f16_f32_4), "kn" (f16 [K, N],
    # the CPU's format and the GPU default before), "w12" (lossless 12-bit LM
    # weights: OPT-IN since 2026-11-13, user: "disable them for now and put them behind an option"; it was the default
    # 2026-11-09..13 as the best E2E: decode C = 480 Mac −15 %, iPhone 33.3 -> 26.7 ms (−19.9 %); prefill +5–20 % Mac,
    # +26–56 % iPhone (the unpack); e2e Mac 5 / 30 / 300 s −6.5 / −10 / −12.6 %, iPhone 5 / 30 s −17 / −20 %; LM
    # weights 2.8 -> 2.0 GB), "nk", "w12u", "w12f" (docs/kernels/gemm.md). nk=True asks for "nk".
    # Re-enable 12-bit: lm_weights="w12", or LOKINFER_QWEN_W12=1 in the environment (default "w12" when the planes are
    # loaded, as before; docs/models/qwen3-asr.md "12-bit weights (opt-in)").
    if lm_weights is None:
        if nk:
            lm_weights = "nk"
        elif (device == "gpu" and variant == "opt" and "lm.0.qkv.w12.hi" in sd
              and os.environ.get("LOKINFER_QWEN_W12", "0") == "1"):
            lm_weights = "w12"
        elif device == "gpu" and variant == "opt" and "lm.0.qkv.wt" in sd:
            lm_weights = "nk"
        else:
            lm_weights = "kn"
    assert lm_weights == "kn" or (device == "gpu" and variant == "opt"), "[N, K] / w12 LM weights: GPU opt only"
    # The tied embedding / LM head table in w12 too when the LM is (the f16 table is then never captured: stored once;
    # 2026-11-09: head 1.70 -> 1.26 ms per decode step on the Mac). "w12-f16head": w12 LM, f16 table (A/B runs).
    f16head = lm_weights == "w12-f16head"
    wfmt = "w12" if f16head else lm_weights
    head_w12 = wfmt in ("w12", "w12u") and not f16head and "embed.w12.hi" in sd
    # rms_ss (w12 only): each layer's residual GEMVs also leave the next rmsnorm's sum of squares, so a decode step
    # runs no rmsnorm dispatch inside the LM (2026-11-11, I3.7; docs/kernels/gemm.md) when runtime f16.rms_ss = 1 / 2;
    # the default 0 runs the plain kernels (no gain resolvable yet), so the graph is ready for a quiet-machine A/B
    use_ss = rms_ss and wfmt == "w12"
    # tok_out (S10, 2026-12-10): the prefill graph (ids, audio rows, pos, kv) with the decode's certified fused head:
    # token 0 as i64[1] on the GPU (greedy requests without logprobs; lk::text's prefill_tok graph)
    assert not tok_out or (device == "gpu" and variant == "opt" and not token_io and cert and "embed.cert.codes" in sd), \
        "tok_out: GPU opt prefill graph with the cert tables"
    assert not token_io or (device == "gpu" and variant == "opt" and not head_w12 and not debug_layers
                            and not debug_norm), "token_io: GPU opt graph, f16 head, no debug outputs"
    T, A, P = (1 if token_io else lk.Sym("T")), lk.Sym("A"), lk.Sym("P")
    W = LM_KVH * LM_HD

    def cache_view(kv, layer: int, which: int):  # kv[layer, which] as a [P, 1024] buffer (a view of the caller's)
        g = current_graph()
        return g.view(_as_value(g, kv), lk.MutableType(lk.f16, [P, W]), (2 * layer + which) * P * W)

    def last_row(x):  # debug output: the last row of a [T, D] activation, as a copy on the CPU
        g = current_graph()
        return to_cpu(O.add(g.view(_as_value(g, x), lk.TensorType(lk.f16, [1, LM_D]), (T - 1) * LM_D),
                            lk.from_numpy(np.zeros((1, LM_D), np.float16), **({} if device == "cpu" else {"device": "gpu"}))))

    def tail_row(x):  # the last row of a [T, LM_D] GPU activation, as a view (no copy)
        g = current_graph()
        return g.view(_as_value(g, x), lk.TensorType(lk.f16, [1, LM_D]), (T - 1) * LM_D)

    def fn(ids, audio, pos, kv):
        nxt = {}  # w12u: the unpacked weights of the next layer
        if token_io:
            h = O.embedding_dev(ids, c("embed"))
        else:
            emb = (O.embedding_w12_opt(ids, *[c(f"embed.w12.{pl}") for pl in W12_PLANES]) if head_w12
                   else O.embedding(ids, c("embed")))
            h = O.scatter_audio(emb, ids, to_dev(audio))
        rows = []
        ss = None  # rms_ss: the sum of squares of h, from the op that produced it (None: layer 0)
        for i in range(LM_LAYERS):
            p = f"lm.{i}."
            kc, vc = cache_view(kv, i, 0), cache_view(kv, i, 1)
            if variant == "opt":
                if wfmt == "w12u":
                    if i == 0:
                        nxt["w"] = _w12_unpack_layer(O, c, h, 0)
                    cur = nxt["w"]

                    def prefetch(x, i=i):
                        if i + 1 < LM_LAYERS:
                            nxt["w"] = _w12_unpack_layer(O, c, x, i + 1)
                    h = _lm_layer_opt(O, c, i, h, pos, kc, vc, wfmt=wfmt, unpacked=cur, prefetch=prefetch)
                elif use_ss:
                    h, ss = _lm_layer_opt(O, c, i, h, pos, kc, vc, wfmt=wfmt, ss=ss)
                else:
                    # last layer: only the last row past attention (not when tests read every row's hidden state)
                    prune = prune_last and i == LM_LAYERS - 1 and not (debug_layers or debug_norm)
                    h = _lm_layer_opt(O, c, i, h, pos, kc, vc, wfmt=wfmt, tail=tail_row if prune else None)
                if debug_layers:
                    rows.append(last_row(h))
                continue
            a = O.rmsnorm(h, c(p + "ln1.g"), RMS_EPS)
            q = O.rope(O.rmsnorm_heads(O.gemm(a, c(p + "q.w")), c(p + "qn.g"), RMS_EPS), pos, ROPE_THETA)
            k = O.rope(O.rmsnorm_heads(O.gemm(a, c(p + "k.w")), c(p + "kn.g"), RMS_EPS), pos, ROPE_THETA)
            O.kv_write(kc, vc, k, O.gemm(a, c(p + "v.w")), pos)
            att = O.attention_gqa(q, kc, vc, pos, q_heads=LM_QH, kv_heads=LM_KVH)
            h = O.add(h, O.gemm(att, c(p + "o.w")))
            a = O.rmsnorm(h, c(p + "ln2.g"), RMS_EPS)
            h = O.add(h, O.gemm(O.silu_mul(O.gemm(a, c(p + "gate.w")), O.gemm(a, c(p + "up.w"))), c(p + "down.w")))
        if (token_io or tok_out) and cert and not head_w12 and "embed.cert.codes" in sd and not debug_norm:
            # P11 + S10 (2026-12-09): final RMSNorm folded into the certified head's screen (one dispatch fewer per token)
            return lk.ops.f16_gpu.rmsnorm_lm_head_argmax_cert_opt_f16_gpu(
                h, c("lm.norm.g"), c("embed"), c("embed.cert.codes"), c("embed.cert.scales"), c("embed.cert.norms"), RMS_EPS)
        if (device == "gpu" and variant == "opt" and prune_last and not (debug_layers or debug_norm) and not head_w12
                and wfmt not in ("w12", "w12u")):  # the f16 path prunes the last layer to one row
            # S10 (2026-12-10): the pruned last row's final norm on the 256-thread one-row kernel (the tree kernel: 16 us
            # vs MLX 8.5 once per request)
            if not token_io:  # the prefill head: the norm folded into the K-split head, one dispatch (2026-12-10)
                return to_cpu(lk.ops.f16_gpu.rmsnorm_lm_head_last_opt_f16_gpu(h, c("lm.norm.g"), c("embed"), RMS_EPS))
            normed = lk.ops.f16_gpu.rmsnorm_row_opt_f16_gpu(h, c("lm.norm.g"), RMS_EPS)
        else:
            normed = O.rmsnorm(h, c("lm.norm.g"), RMS_EPS)
        if head_w12:
            logits = to_cpu(O.lm_head_last_w12_opt(normed, *[c(f"embed.w12.{pl}") for pl in W12_PLANES]))
        else:
            head = O.lm_head_last_opt if variant == "opt" else O.lm_head_last
            if token_io and cert and "embed.cert.codes" in sd:  # P11: certified 6-bit screen, same token
                return lk.ops.f16_gpu.lm_head_argmax_cert_opt_f16_gpu(
                    normed, c("embed"), c("embed.cert.codes"), c("embed.cert.scales"), c("embed.cert.norms"))
            if token_io:
                return lk.ops.f16_gpu.argmax_f32_gpu(head(normed, c("embed")))
            logits = to_cpu(head(normed, c("embed")))
        extra = [to_cpu(normed)] if debug_norm else []  # tests: every row's final hidden state (golden "lm_norm")
        return (logits, *extra, *rows) if (debug_layers or debug_norm) else logits

    if token_io:
        return lk.compile(lambda ids, pos, kv: fn(ids, None, pos, kv),
                          input_types=[lk.TensorType(lk.i64, [1]), lk.TensorType(lk.i64, [1]),
                                       lk.MutableType(lk.f16, [LM_LAYERS, 2, P, W])],
                          options=graph_options(options, "generate"))
    return lk.compile(fn, input_types=[lk.TensorType(lk.i64, [T]), lk.TensorType(lk.f16, [A, LM_D]),
                                       lk.TensorType(lk.i64, [1]), lk.MutableType(lk.f16, [LM_LAYERS, 2, P, W])],
                      options=graph_options(options, "generate"))


def graph_options(options: dict | None, graph: str) -> dict | None:
    """runtime_options.json may scope a setting to one graph with a "<graph>:" prefix ("encoder:f16.steel_big_min_rows"):
    the graph's own scoped keys override the plain ones, other graphs' scoped keys are dropped (I4.56, 2026-11-14: the
    encoder wants the 32x32 steel tile at every size, the LM prefill the 64x64 tile at 2048 rows)."""
    if options is None:
        return None
    out = {k: v for k, v in options.items() if ":" not in k}
    out.update({k.split(":", 1)[1]: v for k, v in options.items() if k.startswith(graph + ":")})
    return out


def runtime_options(target: str) -> dict:
    """The tuned runtime settings of Qwen3-ASR for a target ("mac-gpu", "iphone-gpu", ...):
    models/qwen3_asr/runtime_options.json (docs/runtime.md "Runtime options")."""
    import lokinfer as lk

    return lk.runtime_options("qwen3_asr", target)


MAX_CAP = {"mac": 25_600, "iphone": 6_656}  # one 20 min pass on the Mac, one 5 min pass on the iPhone (the plan)


def kv_cache(capacity: int, device: str = "cpu"):
    """A zeroed KV cache for `capacity` positions (prompt + generated tokens): f16[28, 2, capacity, 1024], 114,688 B
    per position. CPU: a numpy array; GPU: a lokinfer GPU tensor (bound by the GPU model without a copy)."""
    import lokinfer as lk

    shape = (LM_LAYERS, 2, capacity, LM_KVH * LM_HD)
    if device == "cpu":
        return np.zeros(shape, np.float16)
    return lk.zeros(*shape, dtype=lk.f16, device="gpu")


AUDIO_START = 9  # the <|audio_pad|> run starts after the 9 prefix ids (reference.PREFIX)
EOS = (151643, 151645)


def transcribe(enc, gen, features: np.ndarray, n_audio: int, ids: np.ndarray, max_new: int, chunk: int = 2048,
               on_prefill=None, kv=None, device: str = "cpu") -> list[int]:
    """The caller contract's loop (plan "The caller contract"): encoder once, prefill in chunks of <= `chunk` ids
    (each chunk gets the audio rows its pad ids take), then greedy decode until eos or max_new tokens.
    kv: the caller's cache (kv_cache(capacity, device)); by default one sized for prompt + max_new."""
    if kv is None:
        kv = kv_cache(len(ids) + max_new, device)
    audio = enc(features, np.array([n_audio], np.int64)).numpy()
    dummy = np.zeros((1, LM_D), np.float16)
    T = len(ids)
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        k0, k1 = min(max(s - AUDIO_START, 0), n_audio), min(max(e - AUDIO_START, 0), n_audio)
        rows = audio[k0:k1] if k1 > k0 else dummy
        logits = gen(np.ascontiguousarray(ids[s:e]), np.ascontiguousarray(rows), np.array([s], np.int64), kv).numpy()
    if on_prefill is not None:
        on_prefill(logits)
    toks, pos = [], T
    while True:
        tok = int(logits.argmax())
        toks.append(tok)
        if tok in EOS or len(toks) >= max_new:
            return toks
        logits = gen(np.array([tok], np.int64), dummy, np.array([pos], np.int64), kv).numpy()
        pos += 1


# --- optimized variant (Q5, docs/impl-notes/qwen3-asr-f16-opt-kernels.md) -------------------------------------------

OPT_DIR = os.path.expanduser("~/.cache/lokinfer/qwen3asr/weights_f16_opt")


def fold_opt(out_dir: str = OPT_DIR, base: str = WEIGHTS_DIR) -> str:
    """The concatenated weights the fused GEMMs take, written once to disk (memory-mapped later, never held next to
    the separate ones in RAM): LM qkv [2048, 4096] and gate|up [2048, 12288] per layer, encoder qkv [1024, 3072] (+ its
    bias [3072]). One layer at a time."""
    if os.path.exists(os.path.join(out_dir, "DONE")):
        return out_dir
    sd = load_weights(base)
    os.makedirs(out_dir, exist_ok=True)

    def save(name, a):
        np.save(os.path.join(out_dir, name + ".npy"), np.ascontiguousarray(a, np.float16))

    for i in range(LM_LAYERS):
        p = f"lm.{i}."
        save(p + "qkv.w", np.concatenate([sd[p + "q.w"], sd[p + "k.w"], sd[p + "v.w"]], axis=1))
        save(p + "gateup.w", np.concatenate([sd[p + "gate.w"], sd[p + "up.w"]], axis=1))
    for i in range(ENC_LAYERS):
        p = f"enc.{i}."
        save(p + "qkv.w", np.concatenate([sd[p + "q.w"], sd[p + "k.w"], sd[p + "v.w"]], axis=1))
        save(p + "qkv.b", np.concatenate([sd[p + "q.b"], sd[p + "k.b"], sd[p + "v.b"]]))
    open(os.path.join(out_dir, "DONE"), "w").close()
    return out_dir


NK_DIR = os.path.expanduser("~/.cache/lokinfer/qwen3asr/weights_f16_nk")


def fold_nk(out_dir: str = NK_DIR, base: str = WEIGHTS_DIR) -> str:
    """The LM's GPU weights in [N, K] (HF Linear's own layout: each output column's K values contiguous), written once
    to disk like fold_opt: qkv.wt [4096, 2048], gateup.wt [gate ; up] [12288, 2048], o.wt [2048, 2048], down.wt
    [2048, 6144] per layer (the *_nk_opt GPU ops: decode GEMVs stream contiguous rows; docs/kernels/gemm.md)."""
    if os.path.exists(os.path.join(out_dir, "DONE")):
        return out_dir
    sd = load_weights(base)
    os.makedirs(out_dir, exist_ok=True)

    def save(name, a):
        np.save(os.path.join(out_dir, name + ".npy"), np.ascontiguousarray(a, np.float16))

    for i in range(LM_LAYERS):
        p = f"lm.{i}."
        save(p + "qkv.wt", np.concatenate([sd[p + "q.w"].T, sd[p + "k.w"].T, sd[p + "v.w"].T], axis=0))
        save(p + "gateup.wt", np.concatenate([sd[p + "gate.w"].T, sd[p + "up.w"].T], axis=0))
        save(p + "o.wt", sd[p + "o.w"].T)
        save(p + "down.wt", sd[p + "down.w"].T)
    open(os.path.join(out_dir, "DONE"), "w").close()
    return out_dir


ENC_NK_DIR = os.path.expanduser("~/.cache/lokinfer/qwen3asr/weights_f16_enc_nk")


def fold_enc_nk(out_dir: str = ENC_NK_DIR, base: str = WEIGHTS_DIR) -> str:
    """The encoder + projector GEMM weights in [N, K] (2026-12-11, S10 iPhone: the transposed-B matmul is 5-15 %
    faster than [K, N] on the A20 at the encoder's big M), written once like fold_nk: enc.<i>.{qkv, o, fc1, fc2}.wt,
    proj1.wt, proj2.wt (the model.enc_weights = "nk" graph maps only these, never the [K, N] copies)."""
    if os.path.exists(os.path.join(out_dir, "DONE")):
        return out_dir
    sd = load_weights(base)
    os.makedirs(out_dir, exist_ok=True)

    def save(name, a):
        np.save(os.path.join(out_dir, name + ".npy"), np.ascontiguousarray(a, np.float16))

    for i in range(ENC_LAYERS):
        p = f"enc.{i}."
        save(p + "qkv.wt", np.concatenate([sd[p + "q.w"].T, sd[p + "k.w"].T, sd[p + "v.w"].T], axis=0))
        for n in ("o", "fc1", "fc2"):
            save(p + n + ".wt", sd[p + n + ".w"].T)
    save("proj1.wt", sd["proj1.w"].T)
    save("proj2.wt", sd["proj2.w"].T)
    open(os.path.join(out_dir, "DONE"), "w").close()
    return out_dir


W12_DIR = os.path.expanduser("~/.cache/lokinfer/qwen3asr/weights_w12")
W12_PLANES = ("hi", "lo", "rowptr", "cols", "delta")


def fold_w12(out_dir: str = W12_DIR) -> str:
    """The LM's [N, K] weights as lossless 12-bit planes (lokinfer.w12_pack: hi / lo planes + an exact correction
    list), written once: lm.<i>.<name>.w12.<plane>.npy. Raises if a weight doesn't fit (|w| >= 2)."""
    if os.path.exists(os.path.join(out_dir, "DONE")):
        _fold_w12_embed(out_dir)
        return out_dir
    import lokinfer as lk

    fold_nk()
    os.makedirs(out_dir, exist_ok=True)
    total = 0
    for i in range(LM_LAYERS):
        for name in ("qkv", "gateup", "o", "down"):
            w = np.load(os.path.join(NK_DIR, f"lm.{i}.{name}.wt.npy"), mmap_mode="r")
            p = lk.w12_pack(np.asarray(w))
            total += p["exceptions"]
            for plane in W12_PLANES:
                np.save(os.path.join(out_dir, f"lm.{i}.{name}.w12.{plane}.npy"), p[plane])
    with open(os.path.join(out_dir, "DONE"), "w") as f:
        f.write(f"exceptions {total}\n")
    _fold_w12_embed(out_dir)
    return out_dir


def _fold_w12_embed(out_dir: str, rows_per_chunk: int = 8192) -> None:
    """The tied embedding / LM head table [151936, 2048] as w12 planes (embed.w12.<plane>.npy; 2026-11-09: 23 % of a
    decode step's bytes in f16), packed in row chunks (w12_pack's temporaries are several times its input)."""
    if os.path.exists(os.path.join(out_dir, "embed.w12.delta.npy")):
        return
    import lokinfer as lk

    table = load_weights()["embed"]
    n, k = table.shape
    hi = np.empty((n, k), np.uint8)
    lo = np.empty((n, k // 2), np.uint8)
    rowptr = np.zeros(n + 1, np.int32)
    cols, delta = [], []
    for r0 in range(0, n, rows_per_chunk):
        p = lk.w12_pack(np.asarray(table[r0:r0 + rows_per_chunk]))
        r1 = r0 + p["hi"].shape[0]
        hi[r0:r1], lo[r0:r1] = p["hi"], p["lo"]
        rowptr[r0 + 1:r1 + 1] = rowptr[r0] + p["rowptr"][1:]
        if p["exceptions"]:
            cols.append(p["cols"])
            delta.append(p["delta"])
    cols_a = np.concatenate(cols) if cols else np.zeros(1, np.int16)  # the ops need E >= 1 (see w12_pack)
    delta_a = np.concatenate(delta) if delta else np.zeros(1, np.float16)
    for name, a in (("hi", hi), ("lo", lo), ("rowptr", rowptr), ("cols", cols_a), ("delta", delta_a)):
        np.save(os.path.join(out_dir, f"embed.w12.{name}.tmp.npy"), a)
    for name in ("hi", "lo", "rowptr", "cols", "delta"):  # delta last: its presence marks a complete fold
        os.replace(os.path.join(out_dir, f"embed.w12.{name}.tmp.npy"), os.path.join(out_dir, f"embed.w12.{name}.npy"))


def load_weights_w12() -> dict[str, np.ndarray]:
    """Same as load_weights_opt() (which includes the 12-bit planes since 2026-11-09)."""
    return load_weights_opt()


CERT_DIR = os.path.expanduser("~/.cache/lokinfer/qwen3asr/weights_f16_cert")
CERT_BITS, CERT_GROUP = 6, 64


def cert_tables(table: np.ndarray, rows: int = 4096):
    """The 6-bit screening copy of the LM head (phase 3 P11, kernel lm_head_argmax_cert_opt): per 64-value group an f16
    scale s = f16(max|w| / 31) (1 when that rounds to 0), codes q = clip(rint(w / s), -31, 31) stored as q + 32 in a
    little-endian 6-bit stream (12 words per group); norms f32[V, 2] = (||w_row||, ||w_row - q s||) from EXACT integer
    sums of squares (every value is a multiple of 2^-24: order-free, so src/speech/model_store.cpp gets the same bytes),
    converted to double and rounded up to f32. -> (codes i32[V, D*3/16], scales f16[V, D/64], norms f32[V, 2])."""
    V, D = table.shape
    G = D // CERT_GROUP
    qmax = 2 ** (CERT_BITS - 1) - 1
    codes = np.empty((V, G * 12), np.uint32)
    scales = np.empty((V, G), np.float16)
    norms = np.empty((V, 2), np.float32)
    shifts = np.arange(64, dtype=np.uint64) * 6
    for a in range(0, V, rows):
        w = np.asarray(table[a:a + rows], np.float16)
        wd = w.astype(np.float64).reshape(-1, G, CERT_GROUP)
        s = (np.abs(wd).max(2) / qmax).astype(np.float16)
        s[s == 0] = 1.0
        sd = s.astype(np.float64)[:, :, None]
        q = np.clip(np.rint(wd / sd), -qmax, qmax)
        u = (q + 32).astype(np.uint64)                                     # [n, G, 64] 6-bit values
        low = (u << (shifts % 32)[None, None, :])                          # low parts
        word = (shifts // 32).astype(np.int64)
        out = np.zeros((u.shape[0], G, 12), np.uint64)
        for k in range(64):
            out[:, :, word[k]] |= low[:, :, k] & 0xFFFFFFFF
            if shifts[k] % 32 > 26:
                out[:, :, word[k] + 1] |= u[:, :, k] >> np.uint64(32 - shifts[k] % 32)
        codes[a:a + rows] = (out & 0xFFFFFFFF).astype(np.uint32).reshape(-1, G * 12)
        scales[a:a + rows] = s
        wi = np.rint(w.astype(np.float64) * 2.0 ** 24).astype(np.int64).reshape(-1, G, CERT_GROUP)   # exact
        ei = wi - np.rint(q * sd * 2.0 ** 24).astype(np.int64)                                        # exact
        for j, ii in ((0, wi), (1, ei)):
            ss = (ii * ii).reshape(len(ii), -1).sum(1)                    # exact int64 (< 2^56)
            n = np.sqrt(ss.astype(np.float64)) * 2.0 ** -24
            f = n.astype(np.float32)
            f = np.where(f.astype(np.float64) < n, np.nextafter(f, np.float32(np.inf)), f)
            norms[a:a + rows, j] = f
    return codes.view(np.int32), scales, norms


def fold_cert(out_dir: str = CERT_DIR) -> str:
    """embed.cert.codes / .scales / .norms (cert_tables of the tied embedding / LM head), written once."""
    if os.path.exists(os.path.join(out_dir, "DONE")):
        return out_dir
    sd = load_weights()
    os.makedirs(out_dir, exist_ok=True)
    for name, arr in zip(("codes", "scales", "norms"), cert_tables(sd["embed"])):
        np.save(os.path.join(out_dir, f"embed.cert.{name}.npy"), arr)
    open(os.path.join(out_dir, "DONE"), "w").close()
    return out_dir


def load_weights_opt() -> dict[str, np.ndarray]:
    """The base folded weights + the concatenated ones + the LM's [N, K] GPU weights + their lossless 12-bit planes
    (all memory-mapped: a graph only touches the ones it uses)."""
    sd = load_weights()
    fold_opt()
    fold_nk()
    fold_enc_nk()
    fold_w12()
    fold_cert()
    for d in (OPT_DIR, NK_DIR, ENC_NK_DIR, W12_DIR, CERT_DIR):
        sd.update({f[:-4]: np.load(os.path.join(d, f), mmap_mode="r") for f in os.listdir(d)
                   if f.endswith(".npy") and not f.endswith(".tmp.npy")})
    return sd


def _encoder_opt(O, c, features, A, nk=False):
    x = O.audio_cnn_opt(features, c("enc.conv1.w"), c("enc.conv1.b"), c("enc.conv2.w"), c("enc.conv2.b"),
                        c("enc.conv3.w"), c("enc.conv3.b"), c("enc.conv_out.w"))
    h = O.add_pos_prefix(x, c("enc.pos"), A)
    sx, wx = ("_nk", ".wt") if nk else ("", ".w")  # [N, K] weights + *_nk_opt ops (model.enc_weights = "nk")
    for i in range(ENC_LAYERS):
        p = f"enc.{i}."
        # LayerNorm fused into the GEMM that follows it (GPU: applied in the GEMM's A load, one dispatch; 2026-12-09)
        qkv = getattr(O, f"layernorm_gemm_bias{sx}_opt")(h, c(p + "ln1.g"), c(p + "ln1.b"), c(p + "qkv" + wx),
                                                          c(p + "qkv.b"), LN_EPS)
        att = O.attention_window_qkv_opt(qkv, heads=ENC_HEADS, window=ENC_WINDOW)
        h = getattr(O, f"gemm_bias_add{sx}_opt")(att, c(p + "o" + wx), c(p + "o.b"), h)
        f = getattr(O, f"layernorm_gemm_bias_gelu{sx}_opt")(h, c(p + "ln2.g"), c(p + "ln2.b"), c(p + "fc1" + wx),
                                                           c(p + "fc1.b"), LN_EPS)
        h = getattr(O, f"gemm_bias_add_clamp{sx}_opt")(f, c(p + "fc2" + wx), c(p + "fc2.b"), h, ENC_CLAMP)
    h = getattr(O, f"layernorm_gemm_bias_gelu{sx}_opt")(h, c("enc.ln_post.g"), c("enc.ln_post.b"), c("proj1" + wx),
                                                       c("proj1.b"), LN_EPS)
    return getattr(O, f"gemm_bias{sx}_opt")(h, c("proj2" + wx), c("proj2.b"))


def _w12_unpack_layer(O, c, x, i):
    """The f16 [N, K] weights of LM layer i from its 12-bit planes ("w12u"; nothing is written for a decode step)."""
    return {name: O.w12_unpack_opt(x, *[c(f"lm.{i}.{name}.w12.{pl}") for pl in W12_PLANES])
            for name in ("qkv", "o", "gateup", "down")}


def _lm_layer_opt(O, c, i, h, pos, kc, vc, wfmt: str = "kn", unpacked=None, prefetch=None, ss=False, tail=None):
    """wfmt: "kn" ([K, N] weights), "nk" (the GPU's [N, K] weights and *_nk_opt ops: decode GEMVs on contiguous rows),
    "w12" (lossless 12-bit planes only; prefill unpacks them inside each op), "w12f" (planes for decode + an f16 [N, K]
    copy for prefill: duplicates the weights, tests only) or "w12u" (planes only; prefill's f16 weights unpacked one
    layer ahead into transient buffers, overlapping the gate|up GEMM; 2026-11-09, phase 2 P7 / P15).
    ss (w12 only; False = off): the sum of squares of h from the op that produced it (None for the first layer: a
    plain rmsnorm); the residual GEMVs then return theirs and the layer returns (h, ss) (I3.7).
    tail (the last layer only): a function returning the last row of a [T, D] activation (a view); after attention
    only that row goes through o / the MLP (llama.cpp's qwen3 graph does the same: only the last row's logits are
    used; I4.48, 2026-11-13: 3 % of a prefill chunk's GEMM FLOPs)."""
    p = f"lm.{i}."
    sfx, wt = {"kn": ("", ".w"), "nk": ("_nk", ".wt"), "w12": ("_w12", ".wt"), "w12f": ("_w12f", ".wt"),
               "w12u": ("_w12f", ".wt")}[wfmt]

    def wargs(name):  # the weight operand(s) of a GEMM op
        if wfmt in ("kn", "nk"):
            return [c(p + name + wt)]
        planes = [c(f"{p}{name}.w12.{pl}") for pl in W12_PLANES]
        if wfmt == "w12":
            return planes  # the planes only: no f16 copy (prefill unpacks)
        if wfmt == "w12f":
            return [c(p + name + wt)] + planes  # decode on the planes, prefill on the f16 [N, K] weights
        if wfmt == "w12u":
            return [unpacked[name]] + planes  # prefill on the weights unpacked one layer ahead (no f16 copy)
        return [c(p + name + wt)]

    def gemm_add(x, name, res):
        return getattr(O, "gemm_add" + sfx + "_opt")(x, *wargs(name), res)

    # rmsnorm fused into the next GEMM (one dispatch per decode step on the GPU); the [N, K] / w12 ops return y only
    # (their workspace is a scratch buffer), the [K, N] ones (y, ws)
    def rms_gemm(kind, x, g, name):
        r = getattr(O, kind + sfx + "_opt")(x, g, *wargs(name), RMS_EPS)
        return r if wfmt != "kn" else r[0]
    if ss is not False:  # rms_ss: the sums of squares travel with h
        assert wfmt == "w12"
        qkv = (O.rmsnorm_gemm_w12_ss_opt(h, ss, c(p + "ln1.g"), *wargs("qkv"), RMS_EPS) if ss is not None
               else rms_gemm("rmsnorm_gemm", h, c(p + "ln1.g"), "qkv"))
        q = O.qknorm_rope_kv_opt(qkv, c(p + "qn.g"), c(p + "kn.g"), pos, kc, vc, RMS_EPS, ROPE_THETA)
        att = O.attention_gqa_opt(q, kc, vc, pos, q_heads=LM_QH, kv_heads=LM_KVH)
        h, s2 = O.gemm_add_w12_ss_opt(att, *wargs("o"), h)
        mlp = O.rmsnorm_gemm_swiglu_w12_ss_opt(h, s2, c(p + "ln2.g"), *wargs("gateup"), RMS_EPS)
        return O.gemm_add_w12_ss_opt(mlp, *wargs("down"), h)
    qkv = rms_gemm("rmsnorm_gemm", h, c(p + "ln1.g"), "qkv")
    # one op (I4.48): at T = 1 the QK-norm, RoPE and KV write run in the decode attention prologue (f16.attn_fuse_qkr)
    att = O.attention_qkv_opt(qkv, c(p + "qn.g"), c(p + "kn.g"), pos, kc, vc, RMS_EPS, ROPE_THETA,
                              q_heads=LM_QH, kv_heads=LM_KVH)
    if tail is not None:
        att, h = tail(att), tail(h)
    h = gemm_add(att, "o", h)
    mlp = rms_gemm("rmsnorm_gemm_swiglu", h, c(p + "ln2.g"), "gateup")
    if prefetch is not None:
        # w12u: the next layer's unpack right after the gate|up GEMM: independent of it, so no barrier between them and
        # the memory-bound unpack overlaps the compute-bound GEMM (Metal barriers wait for every earlier dispatch)
        prefetch(h)
    return gemm_add(mlp, "down", h)
