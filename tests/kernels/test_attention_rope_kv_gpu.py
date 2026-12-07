"""attention_rope_kv_opt (Llama 3: rope_kv_opt + attention_gqa_opt in one op; the 4-bit port C12) vs the two-op
composition, bit for bit: the attention output and both caches. T = 1 at head dim 128 runs the fused decode kernel
(RoPE + the KV write in the attention prologue), every other case the two kernels."""
import numpy as np
import pytest

import lokinfer as lk
from lokinfer.ops import f16_gpu as F

CASES = [  # (q_heads, kv_heads, head_dim, T, pos, P)
    (32, 8, 128, 1, 0, 64), (32, 8, 128, 1, 127, 256), (32, 8, 128, 1, 255, 300), (32, 8, 128, 1, 1500, 2048), (24, 8, 128, 1, 4095, 4200),
    (16, 8, 128, 1, 300, 512), (16, 8, 128, 1, 19582, 20480), (8, 8, 128, 1, 77, 128), (32, 8, 64, 1, 900, 1024), (32, 8, 128, 5, 40, 64),
    (24, 8, 128, 17, 100, 200),
    # head dim 64 (the Llama 3.2 1B decode; fused since 2026-11-29): every split regime and group size
    (32, 8, 64, 1, 0, 64), (32, 8, 64, 1, 127, 256), (32, 8, 64, 1, 255, 300), (32, 8, 64, 1, 4095, 4200),
    (32, 8, 64, 1, 8191, 8448), (16, 8, 64, 1, 300, 512), (8, 8, 64, 1, 77, 128), (24, 8, 64, 1, 1000, 1100)]


def _inv(hd):
    j = np.arange(hd // 2, dtype=np.float64)
    inv = (500000.0 ** (-2 * j / hd)).astype(np.float32)
    inv[hd // 4:] /= 8.0  # llama3-style scaled tail
    return inv


@pytest.mark.parametrize("opts", [{}, {"f16.attn_decode_full_gqa": "0"}, {"f16.attn_fuse_qkr": "0"},
                                  {"f16.attn_keys_per_split": "keys<=256:256; *:0"},
                                  {"f16.attn_keys_per_split": "keys<=256:256; *:0", "f16.attn_decode_full_gqa": "0"},
                                  # the transpose-reduce kernels (f16.attn_decode_tr, 2026-12-07): fused rkv_tr vs gqa tr
                                  {"f16.attn_decode_tr": "1"}, {"f16.attn_decode_tr": "1", "f16.attn_decode_full_gqa": "0"},
                                  {"f16.attn_decode_tr": "2048", "f16.attn_keys_per_split": "keys<=256:256; *:768"}],
                         ids=["default", "g_half", "unfused", "one_split", "one_split_g_half", "tr", "tr_g_half",
                              "tr_from_2048"])
@pytest.mark.parametrize("hq,hkv,hd,t,pos,p", CASES)
def test_attention_rope_kv_bit_exact(hq, hkv, hd, t, pos, p, opts):
    r = np.random.default_rng(hq + hd + t + pos)
    w = hkv * hd
    qkv = (r.standard_normal((t, hq * hd + 2 * w)) * 0.7).astype(np.float16)
    kc0 = (r.standard_normal((p, w)) * 0.7).astype(np.float16)
    vc0 = (r.standard_normal((p, w)) * 0.7).astype(np.float16)
    inv = _inv(hd)
    types = [lk.TensorType(lk.f16, [t, hq * hd + 2 * w]), lk.TensorType(lk.f32, [hd // 2]), lk.TensorType(lk.i64, [1]),
             lk.MutableType(lk.f16, [p, w]), lk.MutableType(lk.f16, [p, w])]

    def fused(qkv_, inv_, pos_, kc, vc):
        return lk.ops.to_cpu(F.attention_rope_kv_opt_f16_gpu(lk.ops.to_gpu(qkv_), lk.ops.to_gpu(inv_), pos_, kc, vc,
                                                             q_heads=hq, kv_heads=hkv))

    def split(qkv_, inv_, pos_, kc, vc):
        q = F.rope_kv_opt_f16_gpu(lk.ops.to_gpu(qkv_), lk.ops.to_gpu(inv_), pos_, kc, vc)
        return lk.ops.to_cpu(F.attention_gqa_opt_f16_gpu(q, kc, vc, pos_, q_heads=hq, kv_heads=hkv))

    outs = []
    for fn, o in ((fused, opts), (split, {k: v for k, v in opts.items() if k != "f16.attn_fuse_qkr"})):
        kc = lk.from_numpy(kc0.copy(), device="gpu")
        vc = lk.from_numpy(vc0.copy(), device="gpu")
        out = lk.compile(fn, input_types=types, options=o)(qkv, inv, np.array([pos], np.int64), kc, vc).numpy()
        outs.append((out, kc.numpy(), vc.numpy()))
    for a, b, what in zip(outs[0], outs[1], ("out", "kc", "vc")):
        assert np.array_equal(a.view(np.uint16), b.view(np.uint16)), f"{what}: {np.sum(a != b)} elements differ"
