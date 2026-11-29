# Llama 3 4-bit (MLX affine 4-bit) on lokinfer

## Supported variants

The exact checkpoints lokinfer supports (model, precision lokinfer computes in, device; GPU only here, other devices in the text below):

- llama-3.1-8b-instruct MLX 4-bit on Mac GPU (mlx-community/Meta-Llama-3.1-8B-Instruct-4bit)
- llama-3.2-3b-instruct MLX 4-bit on iPhone GPU (mlx-community/Llama-3.2-3B-Instruct-4bit)

The Llama 3 port of [llama3.md](llama3.md) on MLX's 4-bit checkpoints: every matmul weight (embedding and LM head
included) is 4-bit in groups of 64 along K with an f16 scale and bias per group, `w = s * q + b` (q unsigned 0..15),
4.5 bits per weight. The checkpoints are loaded as they are; "the model" is the exactly dequantized weights. The port
reuses the 8-bit port ([llama3-8bit.md](llama3-8bit.md)) almost entirely: same graph, same op family layout, same
kernels with a 4-bit unpack.

| size | HF repo (pinned revision) | target | config |
|---|---|---|---|
| 8B | `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit` (`241a666`) | Mac GPU | as the f16 8B (untied 4-bit head) |
| 3B | `mlx-community/Llama-3.2-3B-Instruct-4bit` (`7f0dc92`) | iPhone GPU | D 3072, FFN 8192, 28 layers, 24 q / 8 kv heads, head_dim 128, tied 4-bit head |

Plan and history: [impl-notes/llama3-q4-port-plan.md](../impl-notes/llama3-q4-port-plan.md).

## Format

`<name>.weight` U32 `[out, in / 8]`: value j of a word sits in bits `4 * (j % 8)`, so on little-endian byte i of a
row holds values 2i (low nibble) and 2i + 1 (high nibble). lokinfer keeps the packed bytes as `q` u8 `[N, K / 2]`
(`models/llama3/reference_q8.py` `read_tensors`, `unpack4`), `scales` / `biases` f16 `[N, K / 64]`. Per 64-group:
32 bytes of nibbles + 4 bytes of scale / bias (the scale / bias planes are 11 % of the weight bytes).

## Using it

```python
from models.llama3 import model as M
sd = M.load_weights_q8_opt("8b-q4")    # the fold (qkv / gate|up rows) + the certified head's tables, once
gen = M.build_generate(sd, "8b-q4", "gpu", "opt", options=M.runtime_options("mac-gpu"))
dec = M.build_generate(sd, "8b-q4", "gpu", "opt", options=M.runtime_options("mac-gpu"), token_io=True)
```

`M.BITS[size]` = 4 picks the `*_q4_opt` op family and `dequant_q4` (basic graph); everything else is the 8-bit code.

## Kernels

The 8-bit kernels with a `BITS` template parameter (`kernels/gpu/f16_fused.metal`, `f16_tensor.metal`), 4-bit
instantiations named `lk_q4_*` / `lk_f16t_gemm*_q4_nax*`; host `prepareQBits` (`kernels/gpu/f16_gpu.cpp`), every
`f16.q8_*` setting applies to both widths.
- M = 1 (`lk_q8_gemv_ks<.., 4>`): each lane 16 values = 8 bytes (one `ushort4`) per step; MLX's no-shift dot: x
  pre-scaled by 1, 1/16, 1/256, 1/4096 against the nibbles masked in place (`0x000f / 0x00f0 / 0x0f00 / 0xf000`),
  exact in float; `s * sum(x q) + b * sum(x)` per lane slice.
- 2-16 rows (`lk_q8_gemm_fr<.., 4>`): each lane reads 8 bytes (the same 16 values of the group as the 8-bit kernel).
- 17-1024 rows: Mac `lk_q8_gemm<.., 4>` with `LkQ4LoaderB` (8 nibbles per 32-bit word -> `half(fma(s, q, b))`, or
  exactly via `(v & 0x000f000f) | 0x64006400` with `f16.q8_half_dequant`); iPhone `lk_f16t_gemm_q8_nax<.., 4>`
  (a `ushort` of 4 nibbles per lane fragment row), on 64 x 64 tiles (`f16.q4_tensor_tile`: twice the threadgroups of
  64 x 128 at N = 3072 / 5120; -2 % at prefill 128 / 512); the SwiGLU GEMM up to 1024 rows on the **gate-up paired
  kernel** `lk_f16t_gemm_gu_q4_nax_hd` (`f16.q4_swiglu_gu`: a 64 x 128 tile = 64 output columns, simdgroups 0-1 on the
  gate rows, 2-3 on the matching up rows, `silu(g) * u` through 16 KB of threadgroup memory: no float [M, 2N]
  intermediate, no second kernel, one accumulator set per simdgroup; -5 / -6.4 % at prefill 128 / 512).
- Embedding `lk_q4_embedding`, LM head `lk_q4_gemv_ks_8x1_f32`, certified head rescore `lk_q4_cert_rescore_ks_8`
  (tables from `cert_tables_q8`, which unpacks a 4-bit head).
Every M > 1 path computes `x @ f16(w)^T` (the weight rounded once to half, as `dequant_q4`).

## Correctness

Goldens: `python -m models.llama3.goldens 8b|3b --format q4` -> `q4_<size>_<case>.npz` (float64 on the exact
dequantized weights, torch f16 on the f16-rounded dequant). Tests: `tests/kernels/test_dequant_q4.py`,
`tests/kernels/test_q4_gpu.py` (every path / option vs float64; Apple10+ tensor variants with `--device=iphone`),
`tests/models/test_llama3_q4.py` (8B basic / opt greedy + logit bounds, token-io decode; its own module so the
4-bit and 8-bit weights are never loaded together).

## Graph-level choices (4-bit specific)

- Decode GEMV shapes: `f16.q4_gemv` / `f16.q4_gemv_swiglu` (Mac llama3: 4x2v32 both = 4 simdgroups splitting K, 2 rows,
  16 B per lane per row; iPhone: 4x4), qkv with the rmsnorm folded (`f16.q4_rms_gemv_fused` = 2, Mac).
- Exact half dequant in every M > 1 loader (`f16.q4_half_dequant`, default on).
- `attention_rope_kv_opt`: RoPE + the KV write in the decode attention prologue; at <= 256 keys one split writing its
  output directly (no combine). Mac keys-per-split rule `keys<=256:256; keys<=2048:0; keys<=8192:768; *:1024`.
- Token-io decode: the dense 4-bit head + `argmax_f32` (the certified head's 6-bit tables are bigger than a 4-bit head).

## Performance (ms, median; 2026-11-18)

| 8B, Mac GPU (M2 Max) | lokinfer | llama.cpp Q4_0 | MLX | Core AI (4-bit preset) |
|---|---|---|---|---|
| prefill 16 | 35.9 | 40.2 | 76.2 | 48.4 |
| prefill 128 | 231.9 | 240.7 | 253.5 | 284.2 |
| prefill 512 | 859.5 | 1000.5 | 932.9 | 907.9 |
| prefill 2048 | 3913.0 | 4549.8 | 4368.6 | 4196.3 |
| decode C=128 | 14.05 | 14.82 | 14.47 | 16.6 |
| decode C=1024 | 14.41 | 21.52 | 16.06 | 18.1 |
| decode C=4096 | 16.55 | 24.54 | 17.42 | 18.8 |
| decode C=16384 | 21.40 | 33.29 | 21.90 | 25.6 |

Mac rows: medians of 3 rounds alternating lokinfer / llama.cpp / MLX in separate processes (30 s cool-down; the Mac's
GPU was shared with other apps, single runs swing +-1-5 ms); lokinfer decode = the token-io step (dense head + GPU
argmax, what MLX's decode step times). Decode rows: the final settings' rounds (2026-11-18 17:00; ahead 2.3-11.5 %);
an earlier set of rounds (before the attention split rule and the qkv rmsnorm fold) was level with MLX (+-2 %): both
read ~4.3 GB per token near ~300 GB/s effective, the margins at short contexts are thin, and no published engine
does better on this chip (~70 tok/s). powermetrics: under this memory-bound loop the GPU runs at ~800-950 MHz for
both engines (the "slow" state of noisy runs is the governor's clock choice, not throttling).

| 3B, iPhone GPU | lokinfer | llama.cpp Q4_0 | MLX Swift |
|---|---|---|---|
| prefill 16 | **20.8** | 53.7 | 86.5; main 22.6 |
| prefill 128 | **80.6** | 118.9 | 116.7; main 99.6 |
| prefill 512 | **309.3** | 431.9 | 349.6; main 337.8 |
| prefill 2048 | **1350.3** | 1844.8 | 1403.0; main 1373.9 |
| decode C=128 | **17.6** | 19.7 | 18.1 |
| decode C=1024 | **18.7** | 20.6 | 19.1 |
| decode C=4096 | **22.0** | 23.5 | 22.3 |
| decode C=8192 | **26.3** | 27.7 | 26.9 |

iPhone (A20 Pro GPU), recorded 2026-11-18 (verify: tokens identical). Against MLX Swift built on MLX main (PR #4682 and the
qmv_nax / qmv_mma kernels; re-baselined 2026-11-18 21:30) lokinfer leads on all 8 again since 2026-11-19 09:40: prefill on
the staged 4-bit kernels (17-1024 rows) and the few-row k-permuted tensor GEMV (2-16 rows), both re-done after reading
MLX's source (diaries). Against the MLX releases it led on all 8 cases; decode = the token-io graph (dense 4-bit head + argmax). Prefill 512 was the last gap (373.7 vs 349.6): the
gate-up paired SwiGLU kernel and 64 x 64 plain tiles closed it (348.4 -> 344.9; MLX Swift re-measured in the same
window 348.8 / 349.2). Margins at 512 (~1 %) and decode C=4096 (~1 %) are thin. Prefill 2048: 1357.9 on a cool phone
(a run on a warm phone right after the 512 work gave 1418.4, and was what the dashboard showed until the re-record).
