# Level 1 kernel scorecard -- Llama 3.1 8B f16, Mac GPU (M2 Max), lokinfer vs MLX (after the MLX removal)

Recorded 2026-12-03 / 04. lokinfer runs only its own kernels (no MLX code: docs/impl-notes/mlx-removal.md); MLX 0.32.5
runs as a separate library in the same Python process, never inside lokinfer. Ratio = ours / MLX GPU time per call
(< 1 = lokinfer faster). Shapes = every E2E scenario shape (bench/e2e/scenarios/llama-3.1-8b-instruct: prompt-xl /
prompt-long chunks of 2048 rows at keys 0 / 2048 / 4096 / 6144, balanced 1024, answer-long 256, chat-short 128,
multiturn-warm 48 new rows over 1202 cached keys, decode positions up to isl + osl) plus 512 rows.

## Method
- GEMMs, LM head, RoPE, long attention: `bench/external/ab_gpu_time.py CASE ROWS 6-8` -- both engines interleaved in
  ONE process (alternating blocks with idle gaps), our command-buffer GPU time, MLX's Metal System Trace intervals;
  self-check: our blocks measured by the trace / our command-buffer time = 1.000.
- Short / decode kernels (sub-0.2 ms): dependent chains of 32 calls (`CHAIN=32`) so the GPU is busy back to back as in
  a forward pass (single calls on an idle GPU measure launch latency, not the kernel): ab_vs_mlx_attention.py,
  ab_gpu_time.py CHAIN mode (next input = zero-cost view of the previous output; MLX: a slice).
- Not used (biased): wall time per call (~0.1 ms host overhead), N independent calls per evaluation (MLX overlaps
  them), separate runs (GPU clock drift +-15 %).

## Prefill GEMMs (fused ops as the model runs them; MLX: rms_norm / matmul / silu*mul / + residual)
| rows | qkv (rms+GEMM) | o (+res) | gate\|up + SwiGLU | down (+res) |
|---|---|---|---|---|
| 48 | 0.711 | 0.767 | 0.901 (split path) | 0.851 |
| 128 | 0.864 | 0.838 | 0.962 | 0.927 |
| 256 | 0.969 | 0.912 | 0.963 | 0.935 |
| 512 | 0.988 | 0.969 | 0.967 | 0.936 |
| 1024 | 0.994 | 0.968 | 0.960 | 0.965 |
| 2048 | 0.994-0.997 | 0.989 | 0.958 | 0.986 |
gate|up from 128 rows: f16.swiglu_il (loader-interleaved one-accumulator SwiGLU, 2026-12-03; was 1.013-1.043).

## Prefill attention (causal, 32 q / 8 kv heads, hd 128; MLX mx.fast.scaled_dot_product_attention)
| shape (rows @ cached keys) | ratio | method |
|---|---|---|
| 48 @ 1202 | 0.773 | chained (f16.attn_own_rows sg4; was 1.080) |
| 128 @ 0 | 0.686-0.691 | chained |
| 256 @ 0 | 0.790 | chained |
| 512 @ 0 | 0.833-0.857 | chained |
| 1024 @ 0 | 0.937 | chained (CHAIN=4) |
| 2048 @ 0 | 0.956-0.975 | GPU time |
| 2048 @ 2048 | 0.978 | GPU time (rep2mh; was 1.004) |
| 2048 @ 4096 | 0.978 | GPU time (rep2mh; was 1.007) |
| 2048 @ 6144 | 0.977 | GPU time (rep2mh; was 1.010) |

## Decode (rows = 1, chained)
| op | ratio |
|---|---|
| attention @ 128 / 1202 / 2048 / 4096 / 8191 keys | 0.693 / 0.755 / 0.957 / 0.944 / 0.903 |
| qkv (rms + GEMV) | 0.919 |
| o (+ res) | 0.877 |
| gate\|up + SwiGLU | 0.986 |
| gate\|up + down pair | 0.980 |
| LM head + argmax (decode token: certified head, f16.cert_k 32768; real 8B head + real BOS hidden, a hard token: ~8k survivors) | 0.704 (1.958 vs 2.780 ms) |

## Other
| op | result |
|---|---|
| dense last-row LM head + argmax (prefill logits) | 0.982-1.016 (both at the ~375 GB/s DRAM ceiling; lm_head_ks 8x1) |
| RoPE + KV write (prefill, rope_kv_v4) | ~350 GB/s = DRAM ceiling for its ~50 MB at 2048 rows; MLX not like for like (q / k rope only: 107 us; with mlx-lm's cache update 105 us at pos 0 / 388 us at pos 6144 -> ours 1.37 / 0.37) |
| sampling | benches decode greedily (`*/bench` sampler.temperature 0): the argmax above |

## Open / not decided by me
- Dense prefill LM head and RoPE are at the DRAM ceiling, not a clear lead (the user decides whether that closes them).
- The Level 1 gate is the user's: this page is the record to check against "lead at every shape".
