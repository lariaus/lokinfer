"""12-bit lossless packing of f16 weights whose values fit 12 bits (bf16-origin checkpoints: low 3 mantissa bits
zero, |w| < 2), for the w12 GPU ops (docs/kernels/gemm.md "12-bit weights").

f16 bits s eeeee mmmmmmmmmm with eeeee < 16 (|w| < 2) and mmm low bits zero  ->  hi byte s eeee mmm, lo nibble mmmm;
the decoder rebuilds s 0 eeee mmmmmmm 000. Weights whose low 3 mantissa bits are not zero (bf16 subnormals land
there) keep an exact correction w - approx in a per-row list. Unpacking hi / lo / corrections gives back w bit for bit.
"""
from __future__ import annotations

import numpy as np


class W12Error(ValueError):
    pass


def w12_pack(w) -> dict:
    """w f16[N, K] (K % 32 == 0) -> {"hi": u8[N, K], "lo": u8[N, K/2], "rowptr": i32[N+1], "cols": i16[E],
    "delta": f16[E], "exceptions": E}. Raises W12Error if a weight has |w| >= 2 (exponent >= 16) or K is not a
    multiple of 32 or exceeds 32767."""
    w = np.ascontiguousarray(w, np.float16)
    if w.ndim != 2 or w.shape[1] % 32 or w.shape[1] > 32767:
        raise W12Error(f"w12 needs f16[N, K] with K % 32 == 0 and K <= 32767, got {w.shape}")
    u = w.view(np.uint16)
    if np.any(((u >> 10) & 31) >= 16):
        raise W12Error("w12: a weight has |w| >= 2 (exponent >= 16): keep f16")
    hi = (((u >> 8) & 0x80) | ((u >> 7) & 0x7F)).astype(np.uint8)
    nib = ((u >> 3) & 0xF).astype(np.uint8)
    lo = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
    approx = (u & np.uint16(0xFFF8)).view(np.float16)
    exc = (u & 7) != 0
    rows, cols = np.nonzero(exc)
    delta = (w[rows, cols].astype(np.float64) - approx[rows, cols].astype(np.float64)).astype(np.float16)
    assert np.array_equal(approx[rows, cols].astype(np.float64) + delta.astype(np.float64),
                          w[rows, cols].astype(np.float64)), "w12: a correction is not exact"
    rowptr = np.zeros(w.shape[0] + 1, np.int32)
    np.cumsum(np.bincount(rows, minlength=w.shape[0]), out=rowptr[1:])
    if len(cols) == 0:  # the ops need E >= 1: one zero correction, outside every row's range
        cols, delta = np.zeros(1, np.int64), np.zeros(1, np.float16)
    return {"hi": hi, "lo": lo, "rowptr": rowptr, "cols": cols.astype(np.int16), "delta": delta,
            "exceptions": int(exc.sum())}


def w12_unpack(p: dict, k: int) -> np.ndarray:
    """The f16[N, K] weights back from w12_pack's planes (tests)."""
    hi = p["hi"].astype(np.uint16)
    nib = np.empty(hi.shape, np.uint16)
    nib[:, 0::2] = p["lo"] & 0xF
    nib[:, 1::2] = p["lo"] >> 4
    u = ((hi & 0x80) << 8) | ((hi & 0x7F) << 7) | (nib << 3)
    w = u.view(np.float16).copy()
    rp = p["rowptr"]
    for r in range(len(rp) - 1):
        for e in range(rp[r], rp[r + 1]):
            c = int(p["cols"][e]) & 0xFFFF
            w[r, c] = np.float16(w[r, c].astype(np.float64) + p["delta"][e].astype(np.float64))
    return w
