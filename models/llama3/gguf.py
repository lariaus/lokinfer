"""A minimal GGUF reader (llama.cpp's file format; spec: ggml docs/gguf.md), numpy only, memory-mapped (no copies).

    g = read("Llama-3.2-3B-Instruct-Q8_0.gguf")
    g.meta["llama.block_count"], g.tensors["blk.0.attn_q.weight"].type   # "Q8_0"
    raw = g.raw("blk.0.attn_q.weight")                                     # uint8 [rows, row_bytes], mmapped

Layout (version 3, little-endian): magic "GGUF", u32 version, u64 tensor count, u64 metadata count; metadata
key / value pairs (string = u64 length + bytes; arrays = u32 item type + u64 count + items); tensor infos (name,
u32 n_dims, u64 dims innermost first, u32 ggml type, u64 offset from the data start); the data starts at the next
multiple of general.alignment (default 32). A tensor with dims [K, N] is N rows of K values; quantized rows are
K / block_size blocks of type_size bytes.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

# ggml_type -> (name, values per block, bytes per block) for the types these ports read
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 8: ("Q8_0", 32, 34), 12: ("Q4_K", 256, 144),
         13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 20: ("IQ4_NL", 32, 18), 23: ("IQ4_XS", 256, 136),
         30: ("BF16", 1, 2), 39: ("MXFP4", 32, 17)}
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple  # numpy order: (rows, K) for a matrix, (K,) for a vector
    type: str
    offset: int   # absolute file offset
    nbytes: int


class GGUF:
    def __init__(self, path: str):
        self.path = path
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        buf = self.mm
        pos = 0

        def take(fmt):
            nonlocal pos
            v = struct.unpack_from(fmt, buf, pos)
            pos += struct.calcsize(fmt)
            return v[0]

        def string():
            nonlocal pos
            n = take("<Q")
            s = bytes(buf[pos:pos + n]).decode("utf-8")
            pos += n
            return s

        def value(t):
            if t == 8:
                return string()
            if t == 9:
                it, n = take("<I"), take("<Q")
                return [value(it) for _ in range(n)]
            return take(_SCALAR[t])

        if bytes(buf[:4]) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        pos = 4
        self.version = take("<I")
        if self.version != 3:
            raise ValueError(f"{path}: GGUF version {self.version} (3 expected)")
        n_tensors, n_kv = take("<Q"), take("<Q")
        self.meta: dict = {}
        for _ in range(n_kv):
            k = string()
            self.meta[k] = value(take("<I"))
        infos = []
        for _ in range(n_tensors):
            name = string()
            nd = take("<I")
            dims = [take("<Q") for _ in range(nd)]
            t, off = take("<I"), take("<Q")
            infos.append((name, tuple(reversed(dims)), t, off))
        align = int(self.meta.get("general.alignment", 32))
        data = (pos + align - 1) // align * align
        self.tensors: dict[str, TensorInfo] = {}
        for name, shape, t, off in infos:
            if t not in TYPES:
                raise ValueError(f"{name}: unsupported ggml type {t}")
            tn, bs, ts = TYPES[t]
            n = int(np.prod(shape))
            assert shape[-1] % bs == 0, (name, shape, tn)
            self.tensors[name] = TensorInfo(name, shape, tn, data + off, n // bs * ts)

    def raw(self, name: str) -> np.ndarray:
        """uint8 [rows, row_bytes] (a vector: [1, bytes]), a view of the mmapped file."""
        ti = self.tensors[name]
        rows = int(np.prod(ti.shape[:-1])) if len(ti.shape) > 1 else 1
        return self.mm[ti.offset:ti.offset + ti.nbytes].reshape(rows, ti.nbytes // rows)

    def f32(self, name: str) -> np.ndarray:
        ti = self.tensors[name]
        assert ti.type == "F32", (name, ti.type)
        return self.raw(name).view(np.float32).reshape(ti.shape)


def read(path: str) -> GGUF:
    return GGUF(path)


# --- Q8_0: blocks of 32: f16 d, 32 x int8 q; w = d * q -----------------------------------------------------------------

def split_q8_0(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Q8_0 rows uint8 [N, K / 32 * 34] -> (q int8 [N, K], d f16 [N, K / 32]) (copies: the planar layout)."""
    n = raw.shape[0]
    b = np.asarray(raw).reshape(n, -1, 34)
    d = np.ascontiguousarray(b[:, :, :2]).view(np.float16).reshape(n, -1)
    q = np.ascontiguousarray(b[:, :, 2:]).view(np.int8).reshape(n, -1)
    return q, d


def dequant_q8_0(raw: np.ndarray) -> np.ndarray:
    """Exact float64 weights [N, K] (d * q is exact in float64)."""
    q, d = split_q8_0(raw)
    return (q.astype(np.float64).reshape(q.shape[0], -1, 32) * d.astype(np.float64)[:, :, None]).reshape(q.shape)


# --- Q4_0: blocks of 32 (18 bytes): f16 d, 16 bytes of nibbles (value j < 16 in the low nibble of byte j, value
# 16 + j in the high nibble); w = d * (q - 8) ----------------------------------------------------------------------------

def split_q4_0(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Q4_0 rows uint8 [N, K / 32 * 18] -> (q uint8 [N, K] in 0..15, d f16 [N, K / 32]) (copies)."""
    n = raw.shape[0]
    b = np.asarray(raw).reshape(n, -1, 18)
    d = np.ascontiguousarray(b[:, :, :2]).view(np.float16).reshape(n, -1)
    qs = b[:, :, 2:]
    q = np.concatenate([qs & 0xF, qs >> 4], axis=2).reshape(n, -1)
    return q, d


def dequant_q4_0(raw: np.ndarray) -> np.ndarray:
    """Exact float64 weights [N, K]."""
    q, d = split_q4_0(raw)
    w = (q.astype(np.float64) - 8.0).reshape(q.shape[0], -1, 32) * d.astype(np.float64)[:, :, None]
    return w.reshape(q.shape)


def unpermute_qk(w: np.ndarray, heads: int) -> np.ndarray:
    """Undo convert_hf_to_gguf's Q / K row permutation (rows of each head interleaved for llama.cpp's adjacent-pair
    RoPE) -> HF's rotate-half row order. Rows only: quantization blocks run along K, so this is exact on raw rows."""
    n = w.shape[0]
    hd = n // heads
    return w.reshape(heads, hd // 2, 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


# --- Q4_K: super-blocks of 256 (144 bytes): f16 d, f16 dmin, 12 bytes of 6-bit scales / mins (8 sub-blocks of 32),
# 128 bytes of nibbles (32-byte chunk c: sub-block 2c in the low nibbles, 2c + 1 in the high); w = d sc q - dmin m --

def q4_k_parts(raw: np.ndarray):
    """Q4_K rows uint8 [N, K / 256 * 144] -> (q uint8 [N, K] values 0..15 in natural order, d f16 [N, K / 256],
    dmin f16 [N, K / 256], sc uint8 [N, K / 32], m uint8 [N, K / 32]) (ggml-quants.c get_scale_min_k4)."""
    n = raw.shape[0]
    b = np.asarray(raw).reshape(n, -1, 144)
    nb = b.shape[1]
    d = np.ascontiguousarray(b[:, :, 0:2]).view(np.float16).reshape(n, nb)
    dmin = np.ascontiguousarray(b[:, :, 2:4]).view(np.float16).reshape(n, nb)
    s = b[:, :, 4:16].astype(np.uint8)
    sc = np.empty((n, nb, 8), np.uint8)
    m = np.empty((n, nb, 8), np.uint8)
    sc[:, :, :4] = s[:, :, 0:4] & 63
    m[:, :, :4] = s[:, :, 4:8] & 63
    sc[:, :, 4:] = (s[:, :, 8:12] & 0xF) | ((s[:, :, 0:4] >> 6) << 4)
    m[:, :, 4:] = (s[:, :, 8:12] >> 4) | ((s[:, :, 4:8] >> 6) << 4)
    qs = b[:, :, 16:].reshape(n, nb, 4, 32)
    q = np.stack((qs & 0xF, qs >> 4), axis=3).reshape(n, nb * 256)  # chunk c: [low 32 | high 32] = sub-blocks 2c, 2c+1
    return q, d, dmin, sc.reshape(n, nb * 8), m.reshape(n, nb * 8)


def dequant_q4_k(raw: np.ndarray) -> np.ndarray:
    """Exact float64 weights [N, K] (w = d sc q - dmin m; exact in f32 too)."""
    q, d, dmin, sc, m = q4_k_parts(raw)
    n, k = q.shape
    s = (np.repeat(d.astype(np.float64), 8, axis=1) * sc)[:, :, None]
    o = (np.repeat(dmin.astype(np.float64), 8, axis=1) * m)[:, :, None]
    return (q.astype(np.float64).reshape(n, k // 32, 32) * s - o).reshape(n, k)


# --- Q6_K: super-blocks of 256 (210 bytes): ql[128] low nibbles, qh[64] 2-bit highs, i8 sc[16] (one per 16 values),
# f16 d; w = d sc (q - 32) with q = low | high << 4 (ggml-quants.c dequantize_row_q6_K) ------------------------------

def q6_k_parts(raw: np.ndarray):
    """Q6_K rows -> (q uint8 [N, K] values 0..63 in natural order, sc int8 [N, K / 16], d f16 [N, K / 256])."""
    n = raw.shape[0]
    b = np.asarray(raw).reshape(n, -1, 210)
    nb = b.shape[1]
    ql = b[:, :, 0:128].reshape(n, nb, 2, 64)
    qh = b[:, :, 128:192].reshape(n, nb, 2, 32)
    sc = np.ascontiguousarray(b[:, :, 192:208]).view(np.int8).reshape(n, nb * 16)
    d = np.ascontiguousarray(b[:, :, 208:210]).view(np.float16).reshape(n, nb)
    lo0, lo1 = ql[..., :32], ql[..., 32:]
    q = np.stack(((lo0 & 0xF) | ((qh & 3) << 4), (lo1 & 0xF) | (((qh >> 2) & 3) << 4),
                  (lo0 >> 4) | (((qh >> 4) & 3) << 4), (lo1 >> 4) | (((qh >> 6) & 3) << 4)), axis=3)
    return q.reshape(n, nb * 256).astype(np.uint8), sc, d  # [n, nb, half, quarter, 32] -> natural order


def dequant_q6_k(raw: np.ndarray) -> np.ndarray:
    """Exact float64 weights [N, K] (w = d sc (q - 32); exact in f32 too)."""
    q, sc, d = q6_k_parts(raw)
    n, k = q.shape
    s = (np.repeat(d.astype(np.float64), 16, axis=1) * sc)[:, :, None]
    return ((q.astype(np.float64) - 32).reshape(n, k // 16, 16) * s).reshape(n, k)


# --- Q5_K: super-blocks of 256 (176 bytes): f16 d, f16 dmin, 12 bytes of 6-bit scales / mins (as Q4_K), qh[32] (bit
# s of qh[l] = the 5th bit of value l of sub-block s), qs[128] low nibbles (as Q4_K); w = d sc q - dmin m, q 0..31 ----

def q5_k_parts(raw: np.ndarray):
    """Q5_K rows uint8 [N, K / 256 * 176] -> (q uint8 [N, K] values 0..31 in natural order, d, dmin f16 [N, K / 256],
    sc, m uint8 [N, K / 32]) (ggml-quants.c dequantize_row_q5_K)."""
    n = raw.shape[0]
    b = np.asarray(raw).reshape(n, -1, 176)
    nb = b.shape[1]
    q4 = np.concatenate([b[:, :, :16], b[:, :, 48:]], axis=2).reshape(n, -1)  # the Q4_K layout minus qh
    lo, d, dmin, sc, m = q4_k_parts(q4)
    qh = b[:, :, 16:48]                                                       # [n, nb, 32]
    hi = np.stack([(qh >> s) & 1 for s in range(8)], axis=2)                  # [n, nb, sub-block, 32]
    q = lo + (hi.reshape(n, nb * 256) << 4)
    return q.astype(np.uint8), d, dmin, sc, m


def planar_q5_k(raw: np.ndarray):
    """Q5_K rows -> lokinfer's q5k planes (q, h, meta): q = the low nibbles packed as Q4_K's q plane (pack_pairs), h u8
    [N, K / 8] (the 5th bit of value 8 j + t at bit t of byte j), meta = Q4_K's 20 bytes per 256 (f16 d, f16 dmin,
    then (sc, m) pairs per 32)."""
    q, d, dmin, sc, m = q5_k_parts(raw)
    n, k = q.shape
    nb = k // 256
    meta = np.empty((n, nb, 20), np.uint8)
    meta[:, :, 0:2] = d.reshape(n, nb, 1).view(np.uint8)
    meta[:, :, 2:4] = dmin.reshape(n, nb, 1).view(np.uint8)
    meta[:, :, 4::2] = sc.reshape(n, nb, 8)
    meta[:, :, 5::2] = m.reshape(n, nb, 8)
    h = np.packbits((q >> 4).astype(np.uint8).reshape(n, k // 8, 8), axis=-1, bitorder="little").reshape(n, k // 8)
    return pack_pairs(q & 15), h, meta.reshape(n, nb * 20)


def dequant_q5_k(raw: np.ndarray) -> np.ndarray:
    """Exact float64 weights [N, K] (w = d sc q - dmin m)."""
    q, d, dmin, sc, m = q5_k_parts(raw)
    n, k = q.shape
    s = (np.repeat(d.astype(np.float64), 8, axis=1) * sc)[:, :, None]
    o = (np.repeat(dmin.astype(np.float64), 8, axis=1) * m)[:, :, None]
    return (q.astype(np.float64).reshape(n, k // 32, 32) * s - o).reshape(n, k)


# --- IQ4_NL / IQ4_XS: 4-bit indices into a fixed non-linear codebook (ggml-common.h kvalues_iq4nl). IQ4_NL: blocks of
# 32 (18 bytes: f16 d, 16 bytes of nibbles in the Q4_0 order), w = d kv[q]. IQ4_XS: super-blocks of 256 (136 bytes:
# f16 d, u16 scales_h, u8 scales_l[4], 128 bytes of nibbles in the Q4_0 order per 32), w = d (ls - 32) kv[q] with the
# 6-bit ls = 4 low bits from scales_l + 2 high bits from scales_h --------------------------------------------------------

KVALUES_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.int8)


def iq4_nl_parts(raw: np.ndarray):
    """IQ4_NL rows -> (q uint8 [N, K] indices 0..15 natural order, d f16 [N, K / 32])."""
    return split_q4_0(raw)


def dequant_iq4_nl(raw: np.ndarray) -> np.ndarray:
    q, d = iq4_nl_parts(raw)
    w = KVALUES_IQ4NL[q].astype(np.float64).reshape(q.shape[0], -1, 32) * d.astype(np.float64)[:, :, None]
    return w.reshape(q.shape)


def iq4_xs_parts(raw: np.ndarray):
    """IQ4_XS rows -> (q uint8 [N, K] indices natural order, d f16 [N, K / 256], ls uint8 [N, K / 32] in 0..63)."""
    n = raw.shape[0]
    b = np.asarray(raw).reshape(n, -1, 136)
    nb = b.shape[1]
    d = np.ascontiguousarray(b[:, :, 0:2]).view(np.float16).reshape(n, nb)
    sh = np.ascontiguousarray(b[:, :, 2:4]).view(np.uint16).reshape(n, nb, 1)
    sl = b[:, :, 4:8]
    ib = np.arange(8)
    lo = (sl[:, :, ib // 2] >> (4 * (ib % 2))) & 0xF
    hi = (sh >> (2 * ib)) & 3
    ls = (lo | (hi << 4)).astype(np.uint8).reshape(n, nb * 8)
    qs = b[:, :, 8:].reshape(n, nb * 8, 16)
    q = np.concatenate([qs & 0xF, qs >> 4], axis=2).reshape(n, nb * 256)
    return q, d, ls


def dequant_iq4_xs(raw: np.ndarray) -> np.ndarray:
    q, d, ls = iq4_xs_parts(raw)
    n, k = q.shape
    s = (np.repeat(d.astype(np.float64), 8, axis=1) * (ls.astype(np.float64) - 32))[:, :, None]
    return (KVALUES_IQ4NL[q].astype(np.float64).reshape(n, k // 32, 32) * s).reshape(n, k)


# --- MXFP4: blocks of 32 (17 bytes): u8 E8M0 exponent e, 16 bytes of E2M1 nibbles (value j < 16 in the low nibble
# of byte j, value j + 16 in the high nibble); w = KVALUES_MXFP4[nibble] * 2^(e - 128) (the table holds 2 x E2M1) ------

KVALUES_MXFP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.int8)


def mxfp4_parts(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MXFP4 rows uint8 [N, K / 32 * 17] -> (nibble codes uint8 [N, K] in value order, e uint8 [N, K / 32])."""
    n = raw.shape[0]
    b = np.asarray(raw).reshape(n, -1, 17)
    e = np.ascontiguousarray(b[:, :, 0])
    qs = b[:, :, 1:]
    codes = np.concatenate([qs & 0x0F, qs >> 4], axis=2).reshape(n, -1)
    return codes, e


def dequant_mxfp4(raw: np.ndarray) -> np.ndarray:
    """Exact float64 weights [N, K]."""
    codes, e = mxfp4_parts(raw)
    n, k = codes.shape
    s = np.ldexp(1.0, e.astype(np.int64) - 128)[:, :, None]
    return (KVALUES_MXFP4[codes].astype(np.float64).reshape(n, k // 32, 32) * s).reshape(n, k)


def dequant_bf16(raw: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(raw).view(np.uint16).astype(np.uint32) << 16
    return u.view(np.float32).astype(np.float64)


def dequant(t: str, raw: np.ndarray) -> np.ndarray:
    return {"MXFP4": dequant_mxfp4, "BF16": dequant_bf16, "F32": lambda r: np.ascontiguousarray(r).view(np.float32).astype(np.float64),
            "Q4_0": dequant_q4_0, "Q8_0": dequant_q8_0, "Q4_K": dequant_q4_k, "Q5_K": dequant_q5_k, "Q6_K": dequant_q6_k,
            "IQ4_NL": dequant_iq4_nl, "IQ4_XS": dequant_iq4_xs}[t](raw)


# --- planar repacks for lokinfer's kernels (lossless, the same bytes; docs/impl-notes/llama3-gguf-port-plan.md F) ------

def pack_pairs(v: np.ndarray) -> np.ndarray:
    """Values 0..15 [N, K] -> u8 [N, K / 2], byte i = value 2i (low nibble) | value 2i + 1 (high nibble)."""
    return (v[:, 0::2] | (v[:, 1::2] << 4)).astype(np.uint8)


def planar_q4_k(raw: np.ndarray):
    """Q4_K rows -> (q u8 [N, K / 2] pair-order nibbles, meta u8 [N, K / 256 * 20] = per super-block {f16 d, f16 dmin,
    (u8 sc, u8 m) x 8}: the 6-bit scales / mins unpacked (F11 2026-11-28: the packed get_scale_min_k4 decode cost the
    8B decode ~8 of 24.8 ms; +4 bytes per 256 values, lossless)."""
    n = raw.shape[0]
    b = np.asarray(raw).reshape(n, -1, 144)
    q, _, _, sc, m = q4_k_parts(raw)
    nb = b.shape[1]
    meta = np.empty((n, nb, 20), np.uint8)
    meta[:, :, :4] = b[:, :, :4]
    meta[:, :, 4::2] = sc.reshape(n, nb, 8)
    meta[:, :, 5::2] = m.reshape(n, nb, 8)
    return pack_pairs(q), meta.reshape(n, nb * 20)


def planar_q6_k(raw: np.ndarray):
    """Q6_K rows -> (q u8 [N, K / 2] pair-order low nibbles, h u8 [N, K / 4] high 2 bits (value 4j + t at bits 2t of
    byte j), meta u8 [N, K / 256 * 20] = {i8 sc[16], f16 d, 2 zero bytes} per super-block)."""
    q, sc, d = q6_k_parts(raw)
    n, k = q.shape
    hi = (q >> 4).reshape(n, k // 4, 4)
    h = (hi[..., 0] | (hi[..., 1] << 2) | (hi[..., 2] << 4) | (hi[..., 3] << 6)).astype(np.uint8)
    nb = k // 256
    meta = np.zeros((n, nb, 20), np.uint8)
    meta[:, :, :16] = sc.view(np.uint8).reshape(n, nb, 16)
    meta[:, :, 16:18] = d.reshape(n, nb, 1).view(np.uint8)
    return pack_pairs(q & 0xF), h, meta.reshape(n, nb * 20)


def planar_q6h(raw: np.ndarray):
    """Q6_K rows -> the "q6h" layout of the certified LM head (F11 2026-11-28): q6 = 2 t + r, t = q6 >> 1 = A + 16 C.
    (t5 u8 [N, K / 256 * 160] = per super-block {A nibbles in pair order [128], C bits [32] (byte j bit b = value
    8 j + b)}, r bits u8 [N, K / 8] (same bit order), meta u8 [N, K / 256 * 20] = planar_q6_k's). Lossless; the
    screen reads t5 + meta only."""
    q, sc, d = q6_k_parts(raw)
    n, k = q.shape
    nb = k // 256
    t = q >> 1
    a = pack_pairs(t & 15).reshape(n, nb, 128)
    c = np.packbits((t >> 4).astype(np.uint8).reshape(n, k // 8, 8), axis=-1, bitorder="little").reshape(n, nb, 32)
    r = np.packbits((q & 1).astype(np.uint8).reshape(n, k // 8, 8), axis=-1, bitorder="little").reshape(n, k // 8)
    meta = np.zeros((n, nb, 20), np.uint8)
    meta[:, :, :16] = sc.view(np.uint8).reshape(n, nb, 16)
    meta[:, :, 16:18] = d.reshape(n, nb, 1).view(np.uint8)
    return np.concatenate([a, c], axis=2).reshape(n, nb * 160), r, meta.reshape(n, nb * 20)


def q6h_values(t5: np.ndarray, rb: np.ndarray) -> np.ndarray:
    """q6 values 0..63 [N, K] from the q6h planes."""
    n = t5.shape[0]
    blk = t5.reshape(n, -1, 160)
    a = np.stack((blk[:, :, :128] & 0xF, blk[:, :, :128] >> 4), axis=-1).reshape(n, -1)
    c = np.unpackbits(blk[:, :, 128:], axis=-1, bitorder="little").reshape(n, -1)
    r = np.unpackbits(rb, axis=-1, bitorder="little").reshape(n, -1)
    return (2 * (a.astype(np.int64) + 16 * c) + r).astype(np.int64)


def dequant_planar(t: str, q: np.ndarray, a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """float64 weights from the planar arrays (the kernels' view; = dequant() of the raw rows)."""
    n = q.shape[0]
    if t == "Q6H":
        q6 = q6h_values(q, a)
        k = q6.shape[1]
        meta = b.reshape(n, -1, 20)
        sc = np.ascontiguousarray(meta[:, :, :16]).view(np.int8).reshape(n, -1).astype(np.float64)
        d = np.ascontiguousarray(meta[:, :, 16:18]).view(np.float16).reshape(n, -1).astype(np.float64)
        s = np.repeat(d, 16, axis=1) * sc
        return ((q6 - 32).reshape(n, k // 16, 16) * s[:, :, None]).reshape(n, k)
    v = np.stack((q & 0xF, q >> 4), axis=-1).reshape(n, -1).astype(np.int64)
    k = v.shape[1]
    if t == "Q4_K":
        m = a.reshape(n, -1, 20)
        d = np.ascontiguousarray(m[:, :, 0:2]).view(np.float16).reshape(n, -1)
        dmin = np.ascontiguousarray(m[:, :, 2:4]).view(np.float16).reshape(n, -1)
        sc, mn = m[:, :, 4::2].reshape(n, -1), m[:, :, 5::2].reshape(n, -1)
        s = np.repeat(d.astype(np.float64), 8, axis=1) * sc
        o = np.repeat(dmin.astype(np.float64), 8, axis=1) * mn
        return (v.reshape(n, k // 32, 32) * s[:, :, None] - o[:, :, None]).reshape(n, k)
    hi = np.stack([(a >> (2 * t_)) & 3 for t_ in range(4)], axis=-1).reshape(n, k).astype(np.int64)
    meta = b.reshape(n, -1, 20)
    sc = np.ascontiguousarray(meta[:, :, :16]).view(np.int8).reshape(n, -1).astype(np.float64)
    d = np.ascontiguousarray(meta[:, :, 16:18]).view(np.float16).reshape(n, -1).astype(np.float64)
    s = np.repeat(d, 16, axis=1) * sc
    return ((v | (hi << 4)) - 32).reshape(n, k // 16, 16).astype(np.float64).__mul__(s[:, :, None]).reshape(n, k)
