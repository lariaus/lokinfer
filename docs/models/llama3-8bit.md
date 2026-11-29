# Llama 3 8-bit (MLX affine int8) on lokinfer

## Supported variants

The exact checkpoints lokinfer supports (model, precision lokinfer computes in, device; GPU only here, other devices in the text below):

- llama-3.1-8b-instruct MLX 8-bit on Mac GPU (mlx-community/Meta-Llama-3.1-8B-Instruct-8bit)
- llama-3.2-3b-instruct MLX 8-bit on iPhone GPU (mlx-community/Llama-3.2-3B-Instruct-8bit)

The Llama 3 port of [llama3.md](llama3.md) on MLX's 8-bit checkpoints: every matmul weight (including the embedding
and the LM head) is int8 in groups of 64 along K with an f16 scale and bias per group, `w = s * q + b` (q unsigned
0..255). The checkpoints are loaded as they are (no re-quantization); "the model" is the exactly dequantized weights.

| size | HF repo (pinned revision) | target | config |
|---|---|---|---|
| 8B | `mlx-community/Meta-Llama-3.1-8B-Instruct-8bit` (`142d428`) | Mac GPU | as the f16 8B (untied 8-bit head) |
| 3B | `mlx-community/Llama-3.2-3B-Instruct-8bit` (`ff05489`) | iPhone GPU | D 3072, FFN 8192, 28 layers, 24 q / 8 kv heads, head_dim 128, tied 8-bit head, RoPE llama3 factor 32 |

Plan and history: [impl-notes/llama3-q8-port-plan.md](../impl-notes/llama3-q8-port-plan.md); optimization diaries:
[llama3-q8-mac-gpu.md](../optimization-diaries/llama3-q8-mac-gpu.md),
[llama3-q8-iphone-gpu.md](../optimization-diaries/llama3-q8-iphone-gpu.md).

Status (2026-11-17): **built and tested on the Mac GPU (8B) and the iPhone GPU (3B)**; ahead of the fastest baselines
(llama.cpp Q8_0, MLX / MLX Swift on the same checkpoints; Core AI has no int8 weight preset) on the dashboard cases.

## Using it

```python
from models.llama3 import model as M
sd = M.load_weights_q8_opt("8b-q8")    # the fold (qkv / gate|up rows concatenated) + the certified head's tables, once
gen = M.build_generate(sd, "8b-q8", "gpu", "opt", options=M.runtime_options("mac-gpu"))
kv = M.kv_cache("8b-q8", capacity, "gpu")
logits = gen(ids, np.array([pos], np.int64), kv)            # the f16 port's caller contract
dec = M.build_generate(sd, "3b-q8", "gpu", "opt", options=M.runtime_options("iphone-gpu"), token_io=True)
toks = M.greedy_dec(gen, dec, prompt_ids, max_new, kv=kv)   # decode with the certified 8-bit head (the iPhone default)
```

Build every graph of a process from ONE `load_weights_q8_opt()` result: graphs share a weight's GPU copy only when
built from the same arrays (a second load = a second 8.5 GB copy; docs/big-models.md).

## Graph and kernels

The f16 opt graph with 8-bit ops (`*_q8_opt`, weights as three constants `.q` u8 [N, K], `.s` / `.b` f16 [N, K/64]):
embedding_q8_opt, rmsnorm_gemm_q8_opt (qkv), rope_kv_opt, attention_gqa_opt, gemm_add_q8_opt (o, down),
rmsnorm_gemm_swiglu_q8_opt (gate|up), lm_head_last_q8_opt (or lm_head_argmax_cert_q8_opt with `token_io`).

GEMM paths by row count:
- 1 row: `lk_q8_gemv_ks` (K split across 8 simdgroups, 16 bytes per lane per step, `s * sum(x q) + b * sum(x)` per
  group in float);
- 2-16 rows: `lk_q8_gemm_fr` (llama.cpp's few-row MMA: int8 straight into 8x8 fragments);
- 17-1024 rows: Mac `lk_q8_gemm` (steel + a B loader dequantizing int8 tiles to half; 64x64 tiles from 64 rows);
  iPhone (Apple10+) `lk_f16t_gemm_q8_nax` (tensor ops, int8 B fragments dequantized as they load);
- above 1024 rows: `dequant_q8` into an f16 scratch + the f16 GEMM;
- gate|up SwiGLU at 2-1024 rows: one float-output GEMM over the 2N rows + `lk_f16o_swiglu_rows` (f16.q8_swiglu_split;
  the fused two-K-loop kernels were 2 % (Mac) / 30 % (iPhone tensor) slower).
Every M > 1 path computes `x @ f16(w)^T` (the weight rounded once to half, as `dequant_q8`).

Decode attention: the whole GQA group per threadgroup (`f16.attn_decode_full_gqa`; the 3B's 3-head groups had read
every K / V row 3 times). Certified LM head on the iPhone decode (`token_io`): the f16 port's 6-bit screen with tables
built from the exact dequantized head (`cert_tables_q8`) and the dense q8 head's own arithmetic on the survivors: the
same token, -2.7 % per step.

## Correctness

Goldens (`python -m models.llama3.goldens 8b|3b --format q8`): float64 on the exactly dequantized weights, plus torch
f16 on the f16-rounded dequant (its tokens = the float64 argmax at every position on both sizes). Tests
(`tests/models/test_llama3.py`): 8B basic + opt greedy tokens and logit bounds (worst 1.93x torch f16's RMS), the
certified-head decode; iPhone 3B through `bench/models/bench_llama3_iphone.py --size 3b-q8` (verify: identical tokens).
Kernels: `tests/kernels/test_q8_gpu.py` (every path and option vs float64; on the phone with `--device=iphone`),
`tests/kernels/test_dequant_q8.py`.

## Performance (ms, median; recorded 2026-11-17)

| 8B, Mac GPU (M2 Max) | lokinfer | llama.cpp Q8_0 | MLX |
|---|---|---|---|
| prefill 16 | 39.2 | 52.6 | 81.1 |
| prefill 128 | 230.2 | 241.1 | 254.1 |
| prefill 512 | 849.5 | 1003.1 | 1099.0 |
| prefill 2048 | 3928.6 | 4533.8 | 4528.3 |
| decode C=128 | 22.9 | 33.5 | 24.0 |
| decode C=1024 | 23.8 | 39.3 | 24.8 |
| decode C=4096 | 24.7 | 43.2 | 26.0 |
| decode C=16384 | 30.8 | 50.3 | 31.8 |

| 3B, iPhone GPU | lokinfer | llama.cpp Q8_0 | MLX Swift |
|---|---|---|---|
| prefill 16 | 42.4 | 56.7 | 93.2 |
| prefill 128 | 106.7 | 122.1 | 125.5 |
| prefill 512 | 381.5 | 433.4 | 387.4 |
| prefill 2048 | 1415.9 | 1852.4 | 1508.0 |
| decode C=128 | 30.8 | 32.5 | 32.8 |
| decode C=1024 | 31.9 | 33.3 | 33.6 |
| decode C=4096 | 35.3 | 36.6 | 36.8 |
| decode C=8192 | 39.5 | 40.8 | (dies: phone memory) |

Notes: the Mac decode runs at ~94 % of its bandwidth bound (~8.5 GB per token); the iPhone prefill 512 margin over MLX
Swift is thin (1.5 %). Run-to-run spread on the Mac decode was ~1 ms on 2026-11-17 (other processes active): close
cases are settled with interleaved lokinfer / baseline rounds and their medians (the Mac decode rows: medians of 3
interleaved rounds with MLX).
