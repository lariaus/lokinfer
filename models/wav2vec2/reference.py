"""wav2vec2-base-960h (Wav2Vec2ForCTC) PyTorch reference: the oracle the lokinfer port is tested against
(docs/impl-notes/wav2vec2-port-plan.md W2V.2). Imports no lokinfer.

oracle(samples): the user's exact oracle (Wav2Vec2Processor at 16 kHz -> Wav2Vec2ForCTC eval, f32 CPU, inference_mode)
-> logits f32[T, 32] and log_softmax f32[T, 32]. forward(..., dtype, weights): the same model in float64 (truth) or with
f16-rounded weights ("f16w": separates our compute error from weight rounding), or torch f16 on MPS (the framework's own
f16 error, the yardstick of the precision rule). taps(): every intermediate (conv layers, projection, positional conv,
each encoder layer) for layer-by-layer debugging.
"""
from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

REPO = "facebook/wav2vec2-base-960h"
REVISION = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
SNAPSHOT = Path.home() / ".cache/huggingface/hub/models--facebook--wav2vec2-base-960h/snapshots" / REVISION
SR = 16000
STRIDE, FIELD = 320, 400  # frame stride / receptive field in samples (product of the conv strides; 1 + sum (k - 1) s)
VOCAB = 32


def frames(n: int) -> int:
    """Frames for n samples: 1 + floor((n - 400) / 320); n < 400 has none (the model rejects it)."""
    if n < FIELD:
        raise ValueError(f"wav2vec2 needs >= {FIELD} samples (one 25 ms frame), got {n}")
    return 1 + (n - FIELD) // STRIDE


@functools.lru_cache(maxsize=1)
def _processor():
    from transformers import Wav2Vec2Processor
    return Wav2Vec2Processor.from_pretrained(str(SNAPSHOT), local_files_only=True)


@functools.lru_cache(maxsize=4)
def load_model(dtype: str = "float32", device: str = "cpu", weights: str = "true"):
    """dtype float32 | float64 | float16; weights "true" (as shipped, f32) or "f16w" (rounded to f16 first)."""
    import torch
    from transformers import Wav2Vec2ForCTC
    m = Wav2Vec2ForCTC.from_pretrained(str(SNAPSHOT), local_files_only=True).eval()
    if weights == "f16w":
        with torch.no_grad():
            for p in m.parameters():
                p.copy_(p.to(torch.float16).to(p.dtype))
    m = m.to({"float32": torch.float32, "float64": torch.float64, "float16": torch.float16}[dtype]).to(device)
    return m


def normalize(samples: np.ndarray) -> np.ndarray:
    """The processor's input_values for one waveform (f32: zero mean, unit variance, eps 1e-7)."""
    return _processor()(np.asarray(samples, np.float32), sampling_rate=SR, return_tensors="np").input_values[0]


def oracle(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The user's oracle, verbatim: -> (logits f32[T, 32], log_probs f32[T, 32])."""
    import torch
    model = load_model()
    with torch.inference_mode():
        inputs = _processor()(np.asarray(samples, np.float32), sampling_rate=SR, return_tensors="pt")
        logits = model(inputs.input_values).logits[0]
        log_probs = torch.log_softmax(logits, dim=-1)
    return logits.numpy(), log_probs.numpy()


def forward(samples: np.ndarray, dtype: str = "float64", weights: str = "true", device: str = "cpu") -> np.ndarray:
    """Logits f32[T, 32] of the same model at `dtype` (input = the processor's f32 input_values, cast)."""
    import torch
    model = load_model(dtype, device, weights)
    x = torch.from_numpy(normalize(samples)[None])
    with torch.inference_mode():
        x = x.to(next(model.parameters()).dtype).to(device)
        out = model(x).logits[0]
        if device == "mps":
            torch.mps.synchronize()
    return out.float().cpu().numpy()


def log_softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return (x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))).astype(np.float32)


def taps(samples: np.ndarray, dtype: str = "float64", weights: str = "true") -> dict:
    """Every intermediate as f32 numpy (time-major [T, C]): conv0..conv6, proj, pos, enc_in, layer0..layer11, logits."""
    import torch
    model = load_model(dtype, "cpu", weights)
    w = model.wav2vec2
    out = {}
    x = torch.from_numpy(normalize(samples)[None]).to(next(model.parameters()).dtype)
    with torch.inference_mode():
        h = x[:, None]
        for i, layer in enumerate(w.feature_extractor.conv_layers):
            h = layer(h)
            out[f"conv{i}"] = h[0].T.float().numpy()
        h = h.transpose(1, 2)
        h, _ = w.feature_projection(h)
        out["proj"] = h[0].float().numpy()
        pos = w.encoder.pos_conv_embed(h)
        out["pos"] = pos[0].float().numpy()
        h = w.encoder.layer_norm(h + pos)
        out["enc_in"] = h[0].float().numpy()
        for i, layer in enumerate(w.encoder.layers):
            h = layer(h)[0] if isinstance(layer(h), tuple) else layer(h)
            out[f"layer{i}"] = h[0].float().numpy()
        out["logits"] = model.lm_head(h)[0].float().numpy()
    return out
