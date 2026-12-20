# Level 1 scorecard -- Gemma 4 26B-A4B QAT Q4_0 at the E2E shapes, Mac GPU (M2 Max) (G26X.4)

G26X of docs/impl-notes/gemma4-26b-e2e-explode-plan.md. Recorded 2026-12-19 17:26-17:43 (results:
perf/l1/gemma4-26b-e2e-mac-l1.jsonl). lokinfer runs only its own kernels; both references run in the same process:
MLX 0.32.5 (mlx-lm gemma4_text ops) and llama.cpp master 53e4a1a (its own ggml graph of src/models/gemma4.cpp on its
Metal backend, bench/external/ggml_ref.py). Ratio = ours / reference GPU time per call (< 1 = lokinfer faster). A
cell is won only when it beats the faster of the two.

## Shapes

From the six E2E scenarios (perf/gemma4-26b-e2e-shapes.json, G26X.2): decode rows (T = 1, the decode graph) at the
scenarios' positions, prefill chunks T@P (PREFILL_CHUNK 1024: 51@1180 = the multiturn suffix, 128@0, 256@0, 1024@0
.. 1024@7168), sampled at min / max / even points / kernel-switch edges. Cells (each E2E kernel in exactly one):
qkv / qkg (projections), g4asq / g4agq (q / k / v norms + RoPE + KV write + attention from the raw qkv row; sliding:
ring cache, window 1024), oq / og (o projection + postnorm + the next q), ffn (the whole FFN block: at T = 1 the
decode graph's fused MoE kernels), head (final norm + head on the last row + softcap), emb (embedding).

## Method

bench/external/ab_gpu_time.py MODEL=gemma4moe REF=mlx | llamacpp (docs/benchmarking.md: GPU time, both engines
interleaved in one process, the reference's time from the Metal System Trace, self-check trace / ours-cb = 1.000 on
every row). CHAIN 16 for decode rows, 4 for prefill rows, CHAIN 1 + BLOCK_S 1 for calls > ~10 ms (global prefill
attention at 1024@>=1024: chained evaluations > 100 ms broke the block split). Batch script: one process per case,
8 blocks per row.

## Scorecard (21:42): 52 / 52 measured, 52 won vs both references by the CI95 rule. 21:42: qkg 128 0.970 -> 0.935
(f16.q40_big2_rows 128,128,8704: the 128x64 tile); thinnest now qkg 256 0.956, qkv 256 / og 256 0.950. 21:30: qkv 51 0.972 -> 0.937
and oq 51 0.958 -> 0.940 (split-K 512 at <= 64 rows / <= 128 tiles: f16.q8_splitk_max_rows / _max_tiles); thinnest now
qkg 128 0.970 (llama.cpp), og 128 / qkv 128 (see table). 20:57: Sliding prefill attention
51@1180 widened 0.984 -> 0.682 (g4.pf_splits256 5,64,512: 5 key splits + an fp32 combine). Thinnest now (point, re-raced 21:16,
faster reference): qkv 51 0.972, qkg 128 0.970 (both llama.cpp), oq 51 0.958 (MLX). Previous header (20:40): 52 won (every cell's latest default
row: ci95 entirely below 1.0; qkv 128 vs llama.cpp re-raced 0.936 (0.924..1.014) -> 0.948 (0.947..0.949)). The global
long-key attention on half-P P V +
half E scratch (g4.pf_bq_bn_long h128 + g4.pf_bq_e16): 1024@1024 0.858, 3072 0.949, 5120 0.949, 7168 0.948 vs MLX,
all CI95 below 1.0, 88-100 % pair wins. Thin at 20:40 (CI95 upper bound >= 0.98): sliding 51@1180 (0.984 point; widened 20:57). History:
20:14 51 won, 1 loser (7168 1.012). 19:59
52 measured; 51 won, 1 tie counted as a LOSER (global attention 1024@5120, see Open; corrected
19:58: at 18:42 it read 0.992 with a 0.966..1.048 range and 75 % pair wins, a tie, and was miscounted as won). Win rule
from now: the pair-ratio CI95 entirely below 1.0 (or >= ~90 % pair wins), else tie = loser. Earlier header (18:58): thin (>= 0.975 vs the faster reference): global prefill attention 1024@3072 / 5120 / 7168 0.999 / 0.992 / 0.990, ffn 1024 0.948 (re-raced 19:11 with CHAIN=1 BLOCK_S=1, one process per arm; moe.grouped_bm 32 / 64 = 1.026 / 1.213, moe.fr_min_t 512 = 1.007, all rejected);  widened 19:05: oq / og 256 0.935 / 0.950 (f16.q40_k64_min_n 2817; og 256 had drifted 0.985 -> 1.011 -> 0.976 within the session); g4asq 51@1180 0.984. Flips this phase: qkv / qkg / og 51 (f16.q8_big_min_rows 48), oq 51 (f16.q40_k64_unaligned 40,100), global attention 51@1180 / 3072 / 5120 / 7168 (g4.pf_bq_overlap 2), oq 128 (64x32 tile for the o GEMM at 128 rows), og 128 + og 256 (f16.q8_splitk 0)

| cell | ours / MLX | ours / llama.cpp | vs the faster |
|---|---|---|---|
| qkv 1 | 0.721 | 0.755 | 0.755 |
| qkv 51 | 0.867 | 0.937 | 0.937 |
| qkv 128 | 0.876 | 0.936 | 0.936 |
| qkv 256 | 0.950 | 0.924 | 0.950 |
| qkv 1024 | 0.839 | 0.894 | 0.894 |
| qkg 1 | 0.696 | 0.801 | 0.801 |
| qkg 51 | 0.864 | 0.879 | 0.879 |
| qkg 128 | 0.910 | 0.935 | 0.935 |
| qkg 256 | 0.893 | 0.956 | 0.956 |
| qkg 1024 | 0.841 | 0.892 | 0.892 |
| g4asq 1@128 | 0.697 | 0.378 | 0.697 |
| g4asq 1@383 | 0.593 | 0.418 | 0.593 |
| g4asq 1@1023 | 0.631 | 0.609 | 0.631 |
| g4asq 1@1535 | 0.560 | 0.568 | 0.568 |
| g4asq 1@8319 | 0.653 | 0.525 | 0.653 |
| g4asq 51@1180 | 0.680 | 0.682 | 0.682 |
| g4asq 128@0 | 0.724 | 0.472 | 0.724 |
| g4asq 256@0 | 0.639 | 0.509 | 0.639 |
| g4asq 1024@0 | 0.599 | 0.571 | 0.599 |
| g4asq 1024@1024 | 0.581 | 0.630 | 0.630 |
| g4asq 1024@7168 | 0.572 | 0.587 | 0.587 |
| g4agq 1@128 | 0.457 | 0.430 | 0.457 |
| g4agq 1@1023 | 0.659 | 0.439 | 0.659 |
| g4agq 1@1535 | 0.600 | 0.438 | 0.600 |
| g4agq 1@2175 | 0.584 | 0.469 | 0.584 |
| g4agq 1@8319 | 0.349 | 0.405 | 0.405 |
| g4agq 51@1180 | 0.862 | 0.321 | 0.862 |
| g4agq 128@0 | 0.813 | 0.280 | 0.813 |
| g4agq 256@0 | 0.729 | 0.261 | 0.729 |
| g4agq 1024@0 | 0.778 | 0.182 | 0.778 |
| g4agq 1024@1024 | 0.858 | 0.169 | 0.858 |
| g4agq 1024@3072 | 0.949 | 0.192 | 0.949 |
| g4agq 1024@5120 | 0.949 | 0.212 | 0.949 |
| g4agq 1024@7168 | 0.948 | 0.181 | 0.948 |
| oq 1 | 0.849 | 0.834 | 0.849 |
| oq 51 | 0.940 | 0.852 | 0.940 |
| oq 128 | 0.907 | 0.934 | 0.934 |
| oq 256 | 0.932 | 0.935 | 0.935 |
| oq 1024 | 0.876 | 0.897 | 0.897 |
| og 1 | 0.745 | 0.884 | 0.884 |
| og 51 | 0.928 | 0.851 | 0.928 |
| og 128 | 0.906 | 0.941 | 0.941 |
| og 256 | 0.928 | 0.950 | 0.950 |
| og 1024 | 0.861 | 0.884 | 0.884 |
| ffn 1 | 0.591 | 0.716 | 0.716 |
| ffn 51 | 0.614 | 0.712 | 0.712 |
| ffn 128 | 0.773 | 0.763 | 0.773 |
| ffn 256 | 0.836 | 0.932 | 0.932 |
| ffn 1024 | 0.876 | 0.948 | 0.948 |
| head 1 | 0.501 | 0.928 | 0.928 |
| emb 1 | 0.096 | 0.125 | 0.125 |
| emb 1024 | 0.722 | 0.592 | 0.722 |

Open (G26X.5, widen): the thin cells above. 19:21-19:29 re-measurements of global attention 1024@5120 vs MLX (same
defaults, pilot races): 1.016, then 1.026 (0 % wins; 1024@3072 0.985): this cell is back to a LOSER until fixed. The global long-key attention is P V-bound: lk_g4_gpv8 runs ~7.3 TF/s
vs the score GEMM's ~9.1 (prof-lokinfer run --dispatch-times, 18:39); thin margins move by 2-4 % with the machine state
(og 256 crossed 1.0 twice), so a cell counts as safely won at <= ~0.97.

## G26X.8 surpass (2026-12-20): decode cells at CHAIN 96

The decode rows above ran CHAIN 16: a 12-40 us call chained 16 times leaves the GPU clock unramped, and the same arm
measured 19.7 and 26.3 us in one recording. CHAIN 96 gives ~1 % cells. Ours / llama.cpp, CHAIN 96, after the
G26X.8 defaults (g4.dec_split_keys 64,0 + g4.dec_min_splits 4,15; moe.router_ks 4):

| cell | ours us | llama.cpp us | ratio |
|---|---|---|---|
| g4as 1@128 | 12.1 | 14.5 | 0.836 |
| g4as 1@383 | 13.0 | 19.7 | 0.660 |
| g4as 1@1023 | 32.9 | 38.0 | 0.866 |
| g4as 1@8319 | 33.1 | 37.7 | 0.879 |
| g4ag 1@1023 | 41.7 | 61.4 | 0.679 (CHAIN 16) |
| g4ag 1@8319 | 133.8 | 255.2 | 0.524 (CHAIN 16) |
| qkv 1 | 38.2 | 48.2 | 0.791 |
| oq 1 | 50.8 | 58.4 | 0.870 |
| ffn 1 | 151.6 | 224.9 | 0.674 |

Global decode attention with the fused norms / RoPE / cache row (g4agq), CHAIN 32, after g4.dec_mma_splits
512,30,208,40 (2026-12-20 02:23; A B A B, medians of the two B runs):

| cell | before us | after us | llama.cpp us | ratio |
|---|---|---|---|---|
| g4agq 1@1023 | 38.4 | 38.4 | 91.5 | 0.419 |
| g4agq 1@1535 | 47.7 | 45.2 | 113.9 | 0.397 |
| g4agq 1@2175 | 63.0 | 56.7 | 133.4 | 0.425 |
| g4agq 1@8319 | 142.4 | 133.3 | 349.7 | 0.381 |

Routed experts on real routing ids (moex, CHAIN 2, ARMS in one recording, ours / llama.cpp; 2026-12-20 05:04-05:10)
after moe.single_max 3 (experts with <= 3 rows run row GEMVs beside the MMA tiles instead of padded 8-row fragments):

| cell | before | after |
|---|---|---|
| moex 51@1180 | 0.721 | 0.605 |
| moex 128@0 | 0.807 | 0.724 |
| moex 256@0 | 0.870 | 0.838 |
| moex 1024@0 | 0.846 | 0.838 |
| moex 1024@3072 | 0.851 | 0.842 |


06:15: moe.single_max is back to 0 (default): with it the medium greedy golden fails (token 31; router near-tie
2.05e-3), so the "before" column is the shipped one. Decode GEMV 4x4s (06:12, bit-identical): oq 1 0.866 -> 0.820,
qkv 1 0.794 -> 0.740.

06:52: moe.single_max 1 is the default (passes the gates; lowest teacher-forced KL of 0-3). Routed experts on real
routing, ARMS in one recording (2026-12-20 04:5x race), ours / llama.cpp:

| cell | single_max 0 | single_max 1 (shipped) |
|---|---|---|
| moex 51@1180 | 0.722 | 0.650 |
| moex 128@0 | 0.807 | 0.757 |
| moex 256@0 | 0.870 | 0.845 |
| moex 1024@0 | 0.844 | 0.845 (tie) |

Sliding decode attention with the fused norms / RoPE / cache row (g4asq, the model's decode op), CHAIN 32,
2026-12-20 07:55 (first measurement of this cell; ours / llama.cpp):

| cell | ours us | llama.cpp us | ratio |
|---|---|---|---|
| g4asq 1@128 | 17.7 | 56.3 | 0.314 |
| g4asq 1@1023 | 37.4 | 67.3 | 0.556 |
| g4asq 1@8319 | 38.0 | 73.1 | 0.521 |

Experts at 51-1024 rows, 07:46-07:48 (ARMS in one recording), both lost and deleted / kept off: transposed operand
order for the 16-row tiles (tie / +1.2 %), moe.grouped_big 64:1 at 51-256 rows (0.774 -> 0.781, 0.886 -> 0.899).

Decode small ops at ffn 1 (CHAIN 96, WARM_S 6, both arm orders), 08:34-08:50: hoisted end-of-layer norm adopted
(151.9 -> 149.8 / 152.1 -> 151.2 us); hoisted post-attention norms tie (deleted); router top k folded into the
gate_up grid +5..13 us (deleted). ffn 1 stays ~150 us = 0.66 vs llama.cpp.

Decode attention split merge vectorized (09:06, CHAIN 96, both arm orders, vs llama.cpp): g4agq 1@1023 0.443 -> 0.409,
1@8319 0.384 -> 0.370; g4asq 1@383 0.378 -> 0.366, 1@1023 0.590 -> 0.585.

Router top k in the logits kernel's last threadgroup (10:04): ffn 1 150.2 -> 148.9 / 152.7 -> 149.5 us (adopted).
End-of-layer norm as the dense down + combine grid's last-threadgroup tail (10:18): +14..16 us, deleted.

**Final (2026-12-20 10:20, phase closed by the user): 0 losers at every E2E shape.**
