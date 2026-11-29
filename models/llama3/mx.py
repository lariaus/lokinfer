"""MLX microscaling checkpoints (mlx_lm.convert -q --q-mode mxfp8 | mxfp4; the MX ports G / H,
docs/impl-notes/llama3-mx-port-plan.md): read the safetensors and dequantize exactly. Pure numpy (no MLX needed).

Layout (MLX 0.32, checked against mx.dequantize bit for bit on q / gate / down_proj and the embedding, both modes;
tests/models/test_llama3_mx.py checks the fold against dequant):
- `<name>.weight` uint32 [N, K * bits / 32]: the elements packed little-endian, element j of a word at bits
  bits * (j % per_word) (mxfp8: 4 per word, FP8 E4M3; mxfp4: 8 per word, FP4 E2M1).
- `<name>.scales` uint8 [N, K / 32]: one E8M0 scale per 32 consecutive values of a row, 2^(e - 127). No biases.
- Every Linear and the embedding (tied to the head in the 3B) are quantized; norm gains are bf16.
w = element * scale: E4M3 has 4 significant bits and E2M1 2, the scale is a power of two, so every weight is exact in
bf16 / f32 (in f16 too unless the product underflows f16's range).
"""
from __future__ import annotations

import json
import os

import numpy as np

MODES = {"mxfp8": 8, "mxfp4": 4}


def _e4m3_table() -> np.ndarray:
    """FP8 E4M3 (OCP): 1 sign, 4 exponent (bias 7), 3 mantissa; exponent 0 = subnormals m / 8 * 2^-6; S.1111.111 = NaN;
    no infinities (max 448)."""
    t = np.empty(256, np.float64)
    for c in range(256):
        s, e, m = c >> 7, (c >> 3) & 15, c & 7
        if e == 15 and m == 7:
            v = np.nan
        elif e == 0:
            v = m / 8.0 * 2.0 ** -6
        else:
            v = (1 + m / 8.0) * 2.0 ** (e - 7)
        t[c] = -v if s else v
    return t


def _e2m1_table() -> np.ndarray:
    """FP4 E2M1 (OCP): 1 sign, 2 exponent (bias 1), 1 mantissa: magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}."""
    mag = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    return np.concatenate([mag, -mag])


E4M3 = _e4m3_table()
E2M1 = _e2m1_table()


def e8m0(s: np.ndarray) -> np.ndarray:
    """E8M0 scales (uint8) -> float64 2^(e - 127); 255 = NaN."""
    v = np.ldexp(1.0, s.astype(np.int64) - 127)
    return np.where(s == 255, np.nan, v)


def codes(w: np.ndarray, bits: int) -> np.ndarray:
    """Packed uint32 [N, K * bits / 32] -> element codes uint8 [N, K] (little-endian within each word)."""
    w = np.ascontiguousarray(w).view(np.uint8)  # little-endian bytes
    if bits == 8:
        return w
    lo, hi = w & 0xF, w >> 4
    return np.stack([lo, hi], axis=-1).reshape(w.shape[0], -1)


def dequant(w: np.ndarray, scales: np.ndarray, mode: str, dtype=np.float32) -> np.ndarray:
    """Exact weights [N, K] (float64 values; returned in dtype: float32 / float64 exact, bf16 via torch)."""
    bits = MODES[mode]
    c = codes(w, bits)
    v = (E4M3 if bits == 8 else E2M1)[c]
    n, k = v.shape
    return (v.reshape(n, k // 32, 32) * e8m0(scales)[:, :, None]).reshape(n, k).astype(dtype)


def read(path: str) -> tuple[dict, dict]:
    """(arrays, config) of an MLX checkpoint dir: uint32 / uint8 arrays as numpy (memory-mapped), bf16 gains as float32."""
    from safetensors import safe_open

    cfg = json.load(open(os.path.join(path, "config.json")))
    out = {}
    for f in sorted(os.listdir(path)):
        if not f.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(path, f), "pt") as fh:  # torch: bf16 support
            for k in fh.keys():
                t = fh.get_tensor(k)
                out[k] = t.float().numpy() if t.is_floating_point() else t.numpy()
    return out, cfg
