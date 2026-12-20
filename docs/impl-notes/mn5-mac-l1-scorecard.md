# Level 1 scorecard -- Mistral 5 Nano (NemoChonk 95B-A7B MXFP4) kernels at the E2E shapes, Mac GPU (M2 Max) (MN5.13)

## Method

Reference (MN5.6): llama.cpp master's own ops at its MN5 graph shapes: `test-export-graph-ops` on the truncated GGUF
(ubatch 512 and 1024 + the decode graph), then `test-backend-ops perf -b MTL0` (bench/models/mn5_l1_llamacpp.py; each
op repeated as one graph node, time per op). Ours: bench/models/mn5_l1.py, the lokinfer kernel repeated in one compiled
graph with a barrier before every dispatch (gpu.barrier_all = 1, the same serialization as a repeated ggml node),
GPU time of the command buffer per call, median of 9 runs after a warm-up. A cell = one lokinfer kernel against every
llama.cpp op doing the same work (its unfused elementwise ops, concats and state copies included). T = 1 (decode),
512, 1024 (ours prefills 1024-row chunks); attention and indexer at the export's 4096-cell context (ours: position
4095, top-2048 keys). Ratio = ours / llama.cpp GPU time (< 1 = lokinfer faster). MLX op references: open.

## Scorecard (23:24, experts re-measured 23:47): 82 / 82 won, 81 / 82 at <= 0.90 (the gate)

Gate (user 12-20): every cell <= 0.90 before Level 2. Above it: lm_head 1 (0.955): it reads its 855 MB at ~400 GB/s,
the M2 Max DRAM ceiling (0.90 would need ~427 GB/s); the reference runs at 384 GB/s.
experts (23:47): the cell now routes every token to experts 0-9 like the reference (test-backend-ops fills an exported
MUL_MAT_ID's ids with a shuffle of i % n_expert for i < n_used, tests/test-backend-ops/main.cpp); the 23:24 row (1.039
at 512) drew 10 of the 512 experts uniformly per token, a different workload (0.8 GB of weights streamed per
projection vs 15 MB cache-resident). On uniform routing both sides (llama.cpp's harness patched to draw ids uniformly,
a side build): llama.cpp up + down 13.15 + 12.75 ms at 512, 17.57 + 16.96 at 1024 (+ its activation ops) vs ours
14.6 / 22.3 ms for the whole cell: ~0.52 / ~0.6.
Since 23:05: router split K + half tiles (0.94 / 0.96 -> 0.84 / 0.89 at 512 / 1024), gdp_rec batched form (0.91 / 0.90 ->
0.31 / 0.30), Q8_0 split-K register prefetch + 6 K slices (latent_down 0.95 / 0.92 -> 0.90 / 0.90, gdp_gate 512 0.91 ->
0.89, every Q8_0 cell -1..-3 %).
Earlier (22:23 -> 23:05): gated_norm vectorized (1024: 0.985 -> 0.17), Q8_0 split K (MN5 options f16.q8_splitk 1024 +
f16.q8_splitk_small_n 128), one-exp relu^2 in the expert kernels.

| cell | T | ours us | llama.cpp us | ours / llama.cpp |
|---|---|---|---|---|
| gdp_qkv | 1 | 129.4 | 157.6 | 0.821 |
| gdp_qkv | 512 | 5958.0 | 7770.9 | 0.767 |
| gdp_qkv | 1024 | 11864.8 | 15829.3 | 0.750 |
| gdp_beta | 1 | 2.5 | 4.0 | 0.624 |
| gdp_beta | 512 | 59.2 | 127.9 | 0.463 |
| gdp_beta | 1024 | 100.2 | 170.1 | 0.589 |
| gdp_alpha | 1 | 2.3 | 3.8 | 0.597 |
| gdp_alpha | 512 | 28.2 | 87.1 | 0.323 |
| gdp_alpha | 1024 | 37.9 | 141.4 | 0.268 |
| gdp_gate | 1 | 12.4 | 15.6 | 0.798 |
| gdp_gate | 512 | 582.7 | 655.2 | 0.889 |
| gdp_gate | 1024 | 1127.9 | 1334.3 | 0.845 |
| gdp_out | 1 | 15.6 | 19.9 | 0.785 |
| gdp_out | 512 | 584.0 | 692.0 | 0.844 |
| gdp_out | 1024 | 1134.4 | 1395.3 | 0.813 |
| dsa_q|shexp_up | 1 | 29.6 | 39.3 | 0.753 |
| dsa_q|shexp_up | 512 | 1499.7 | 1882.5 | 0.797 |
| dsa_q|shexp_up | 1024 | 2960.3 | 3746.0 | 0.790 |
| dsa_kv | 1 | 3.8 | 10.4 | 0.369 |
| dsa_kv | 512 | 113.8 | 349.5 | 0.326 |
| dsa_kv | 1024 | 216.6 | 510.8 | 0.424 |
| dsa_o|shexp_down | 1 | 28.0 | 33.3 | 0.841 |
| dsa_o|shexp_down | 512 | 1542.6 | 1847.9 | 0.835 |
| dsa_o|shexp_down | 1024 | 2940.5 | 3697.6 | 0.795 |
| latent_down | 1 | 7.3 | 9.3 | 0.781 |
| latent_down | 512 | 303.7 | 337.9 | 0.899 |
| latent_down | 1024 | 583.1 | 650.3 | 0.897 |
| latent_up | 1 | 13.6 | 17.8 | 0.763 |
| latent_up | 512 | 317.5 | 412.5 | 0.770 |
| latent_up | 1024 | 602.8 | 848.0 | 0.711 |
| idx_qb | 1 | 5.6 | 7.8 | 0.724 |
| idx_qb | 512 | 215.8 | 254.0 | 0.850 |
| idx_qb | 1024 | 407.8 | 479.2 | 0.851 |
| idx_k | 1 | 2.8 | 4.2 | 0.668 |
| idx_k | 512 | 72.3 | 132.2 | 0.547 |
| idx_k | 1024 | 129.6 | 175.8 | 0.737 |
| dense_up | 1 | 87.6 | 135.7 | 0.646 |
| dense_up | 512 | 4376.2 | 5605.4 | 0.781 |
| dense_up | 1024 | 8622.5 | 11348.5 | 0.760 |
| dense_down | 1 | 75.2 | 131.8 | 0.571 |
| dense_down | 512 | 4376.5 | 5724.4 | 0.765 |
| dense_down | 1024 | 8682.6 | 11911.5 | 0.729 |
| lm_head | 1 | 2123.5 | 2223.6 | 0.955 |
| emb | 1 | 5.8 | 9.1 | 0.632 |
| emb | 512 | 17.2 | 24.1 | 0.715 |
| emb | 1024 | 32.5 | 36.3 | 0.895 |
| router | 1 | 35.4 | 48.7 | 0.728 |
| router | 512 | 351.4 | 419.6 | 0.837 |
| router | 1024 | 668.2 | 753.1 | 0.887 |
| experts | 1 | 153.4 | 277.3 | 0.553 |
| experts | 512 | 9877.8 | 14038.5 | 0.704 |
| experts | 1024 | 17009.1 | 27798.3 | 0.612 |
| relu2_4096 | 1 | 1.6 | 12.0 | 0.137 |
| relu2_4096 | 512 | 19.9 | 128.4 | 0.155 |
| relu2_4096 | 1024 | 40.8 | 242.6 | 0.168 |
| relu2_12288 | 1 | 1.9 | 12.4 | 0.157 |
| relu2_12288 | 512 | 77.6 | 390.6 | 0.199 |
| relu2_12288 | 1024 | 132.0 | 1178.6 | 0.112 |
| gdp_conv | 1 | 2.9 | 56.6 | 0.052 |
| gdp_conv | 512 | 329.9 | 886.9 | 0.372 |
| gdp_conv | 1024 | 730.5 | 1908.0 | 0.383 |
| gdp_rec | 1 | 8.2 | 96.2 | 0.085 |
| gdp_rec | 512 | 1242.6 | 4051.2 | 0.307 |
| gdp_rec | 1024 | 2477.4 | 8287.8 | 0.299 |
| gated_norm | 1 | 1.9 | 8.8 | 0.218 |
| gated_norm | 512 | 7.8 | 70.1 | 0.111 |
| gated_norm | 1024 | 18.6 | 113.6 | 0.164 |
| hc_read | 1 | 6.1 | 8.6 | 0.716 |
| hc_read | 512 | 45.0 | 130.8 | 0.344 |
| hc_read | 1024 | 124.6 | 249.9 | 0.498 |
| hc_write | 1 | 2.3 | 16.0 | 0.142 |
| hc_write | 512 | 62.4 | 4173.1 | 0.015 |
| hc_write | 1024 | 221.5 | 8375.5 | 0.026 |
| dsa_attn | 1 | 50.8 | 62.5 | 0.813 |
| dsa_attn | 512 | 5225.3 | 7552.3 | 0.692 |
| dsa_attn | 1024 | 10112.6 | 15474.6 | 0.653 |
| indexer | 1 | 26.5 | 31.4 | 0.845 |
| indexer | 512 | 750.0 | 1344.9 | 0.558 |
| indexer | 1024 | 1472.5 | 2677.6 | 0.550 |
| kv_write | 1 | 3.3 | 7.6 | 0.435 |
| kv_write | 512 | 5.6 | 32.3 | 0.175 |
| kv_write | 1024 | 7.7 | 54.4 | 0.142 |

### Scorecard (22:23): 81 / 82 cells won vs llama.cpp

Loser: experts 512 (1.052). Flipped since 21:03: dsa_attn x3, indexer x3, emb 512 / 1024,
router 512 / 1024, latent_down 512, experts 1024. MLX experts reference (ab_gpu_time.py MODEL=mn5 CASE experts, same
MXFP4 bytes): ours / MLX 0.72 (T 1) / 0.72 (512) / 0.69 (1024).

| cell | T | ours us | llama.cpp us | ours / llama.cpp |
|---|---|---|---|---|
| gdp_qkv | 1 | 133.5 | 157.6 | 0.847 |
| gdp_qkv | 512 | 5960.5 | 7770.9 | 0.767 |
| gdp_qkv | 1024 | 11866.8 | 15829.3 | 0.750 |
| gdp_beta | 1 | 2.5 | 4.0 | 0.623 |
| gdp_beta | 512 | 104.3 | 127.9 | 0.816 |
| gdp_beta | 1024 | 139.4 | 170.1 | 0.820 |
| gdp_alpha | 1 | 2.3 | 3.8 | 0.595 |
| gdp_alpha | 512 | 82.0 | 87.1 | 0.941 |
| gdp_alpha | 1024 | 98.1 | 141.4 | 0.694 |
| gdp_gate | 1 | 12.4 | 15.6 | 0.798 |
| gdp_gate | 512 | 635.1 | 655.2 | 0.969 |
| gdp_gate | 1024 | 1212.1 | 1334.3 | 0.908 |
| gdp_out | 1 | 15.6 | 19.9 | 0.784 |
| gdp_out | 512 | 609.2 | 692.0 | 0.880 |
| gdp_out | 1024 | 1153.1 | 1395.3 | 0.826 |
| dsa_q|shexp_up | 1 | 29.5 | 39.3 | 0.752 |
| dsa_q|shexp_up | 512 | 1586.1 | 1882.5 | 0.843 |
| dsa_q|shexp_up | 1024 | 2960.2 | 3746.0 | 0.790 |
| dsa_kv | 1 | 3.8 | 10.4 | 0.369 |
| dsa_kv | 512 | 141.4 | 349.5 | 0.405 |
| dsa_kv | 1024 | 235.0 | 510.8 | 0.460 |
| dsa_o|shexp_down | 1 | 28.0 | 33.3 | 0.840 |
| dsa_o|shexp_down | 512 | 1611.1 | 1847.9 | 0.872 |
| dsa_o|shexp_down | 1024 | 3053.6 | 3697.6 | 0.826 |
| latent_down | 1 | 7.3 | 9.3 | 0.781 |
| latent_down | 512 | 328.6 | 337.9 | 0.973 |
| latent_down | 1024 | 635.7 | 650.3 | 0.978 |
| latent_up | 1 | 13.6 | 17.8 | 0.761 |
| latent_up | 512 | 311.9 | 412.5 | 0.756 |
| latent_up | 1024 | 586.6 | 848.0 | 0.692 |
| idx_qb | 1 | 5.7 | 7.8 | 0.728 |
| idx_qb | 512 | 231.9 | 254.0 | 0.913 |
| idx_qb | 1024 | 438.7 | 479.2 | 0.915 |
| idx_k | 1 | 2.8 | 4.2 | 0.665 |
| idx_k | 512 | 104.4 | 132.2 | 0.790 |
| idx_k | 1024 | 141.4 | 175.8 | 0.804 |
| dense_up | 1 | 86.5 | 135.7 | 0.637 |
| dense_up | 512 | 4376.4 | 5605.4 | 0.781 |
| dense_up | 1024 | 8625.1 | 11348.5 | 0.760 |
| dense_down | 1 | 68.3 | 131.8 | 0.518 |
| dense_down | 512 | 4824.0 | 5724.4 | 0.843 |
| dense_down | 1024 | 9165.8 | 11911.5 | 0.769 |
| lm_head | 1 | 2121.7 | 2223.6 | 0.954 |
| emb | 1 | 5.6 | 9.1 | 0.616 |
| emb | 512 | 8.7 | 24.1 | 0.361 |
| emb | 1024 | 32.1 | 36.3 | 0.886 |
| router | 1 | 37.0 | 48.7 | 0.761 |
| router | 512 | 410.6 | 419.6 | 0.978 |
| router | 1024 | 725.9 | 753.1 | 0.964 |
| experts | 1 | 154.8 | 277.3 | 0.558 |
| experts | 512 | 14763.7 | 14038.5 | 1.052 |
| experts | 1024 | 22576.3 | 27798.3 | 0.812 |
| relu2_4096 | 1 | 1.6 | 12.0 | 0.136 |
| relu2_4096 | 512 | 20.1 | 128.4 | 0.156 |
| relu2_4096 | 1024 | 41.3 | 242.6 | 0.170 |
| relu2_12288 | 1 | 1.9 | 12.4 | 0.152 |
| relu2_12288 | 512 | 62.9 | 390.6 | 0.161 |
| relu2_12288 | 1024 | 128.6 | 1178.6 | 0.109 |
| gdp_conv | 1 | 2.8 | 56.6 | 0.049 |
| gdp_conv | 512 | 330.3 | 886.9 | 0.372 |
| gdp_conv | 1024 | 733.5 | 1908.0 | 0.384 |
| gdp_rec | 1 | 9.6 | 96.2 | 0.100 |
| gdp_rec | 512 | 1243.8 | 4051.2 | 0.307 |
| gdp_rec | 1024 | 2476.6 | 8287.8 | 0.299 |
| gated_norm | 1 | 2.9 | 8.8 | 0.325 |
| gated_norm | 512 | 54.4 | 70.1 | 0.775 |
| gated_norm | 1024 | 111.9 | 113.6 | 0.985 |
| hc_read | 1 | 6.1 | 8.6 | 0.714 |
| hc_read | 512 | 45.7 | 130.8 | 0.349 |
| hc_read | 1024 | 124.5 | 249.9 | 0.498 |
| hc_write | 1 | 2.2 | 16.0 | 0.136 |
| hc_write | 512 | 68.8 | 4173.1 | 0.016 |
| hc_write | 1024 | 221.5 | 8375.5 | 0.026 |
| dsa_attn | 1 | 49.3 | 62.5 | 0.789 |
| dsa_attn | 512 | 5223.4 | 7552.3 | 0.692 |
| dsa_attn | 1024 | 10105.4 | 15474.6 | 0.653 |
| indexer | 1 | 26.5 | 31.4 | 0.846 |
| indexer | 512 | 749.7 | 1344.9 | 0.557 |
| indexer | 1024 | 1470.8 | 2677.6 | 0.549 |
| kv_write | 1 | 3.3 | 7.6 | 0.437 |
| kv_write | 512 | 5.7 | 32.3 | 0.175 |
| kv_write | 1024 | 7.7 | 54.4 | 0.142 |

## Previous record

### Scorecard (21:03): 70 / 82 cells won vs llama.cpp

Losers: latent_down 512 (1.00), emb 512 (1.32), emb 1024 (3.69), router 512 (1.11), router 1024 (1.06), experts 512 (1.15), dsa_attn 1 (24.30), dsa_attn 512 (2.29), dsa_attn 1024 (2.18), indexer 1 (6.50), indexer 512 (2.68), indexer 1024 (2.52).

| cell | T | ours us | llama.cpp us | ours / llama.cpp |
|---|---|---|---|---|
| gdp_qkv | 1 | 127.9 | 157.6 | 0.811 |
| gdp_qkv | 512 | 5959.3 | 7770.9 | 0.767 |
| gdp_qkv | 1024 | 11864.5 | 15829.3 | 0.750 |
| gdp_beta | 1 | 2.5 | 4.0 | 0.624 |
| gdp_beta | 512 | 104.4 | 127.9 | 0.817 |
| gdp_beta | 1024 | 139.1 | 170.1 | 0.818 |
| gdp_alpha | 1 | 2.3 | 3.8 | 0.596 |
| gdp_alpha | 512 | 82.1 | 87.1 | 0.943 |
| gdp_alpha | 1024 | 98.3 | 141.4 | 0.696 |
| gdp_gate | 1 | 12.4 | 15.6 | 0.797 |
| gdp_gate | 512 | 634.9 | 655.2 | 0.969 |
| gdp_gate | 1024 | 1212.0 | 1334.3 | 0.908 |
| gdp_out | 1 | 15.7 | 19.9 | 0.787 |
| gdp_out | 512 | 609.6 | 692.0 | 0.881 |
| gdp_out | 1024 | 1153.3 | 1395.3 | 0.827 |
| dsa_q|shexp_up | 1 | 29.5 | 39.3 | 0.752 |
| dsa_q|shexp_up | 512 | 1587.9 | 1882.5 | 0.843 |
| dsa_q|shexp_up | 1024 | 2960.2 | 3746.0 | 0.790 |
| dsa_kv | 1 | 3.8 | 10.4 | 0.369 |
| dsa_kv | 512 | 141.5 | 349.5 | 0.405 |
| dsa_kv | 1024 | 234.9 | 510.8 | 0.460 |
| dsa_o|shexp_down | 1 | 28.0 | 33.3 | 0.841 |
| dsa_o|shexp_down | 512 | 1611.0 | 1847.9 | 0.872 |
| dsa_o|shexp_down | 1024 | 3051.4 | 3697.6 | 0.825 |
| latent_down | 1 | 7.3 | 9.3 | 0.781 |
| latent_down | 512 | 338.2 | 337.9 | 1.001 |
| latent_down | 1024 | 635.6 | 650.3 | 0.977 |
| latent_up | 1 | 13.6 | 17.8 | 0.763 |
| latent_up | 512 | 311.4 | 412.5 | 0.755 |
| latent_up | 1024 | 586.9 | 848.0 | 0.692 |
| idx_qb | 1 | 5.7 | 7.8 | 0.729 |
| idx_qb | 512 | 235.1 | 254.0 | 0.926 |
| idx_qb | 1024 | 438.8 | 479.2 | 0.916 |
| idx_k | 1 | 2.8 | 4.2 | 0.669 |
| idx_k | 512 | 104.5 | 132.2 | 0.790 |
| idx_k | 1024 | 141.2 | 175.8 | 0.803 |
| dense_up | 1 | 86.4 | 135.7 | 0.636 |
| dense_up | 512 | 4376.8 | 5605.4 | 0.781 |
| dense_up | 1024 | 8623.0 | 11348.5 | 0.760 |
| dense_down | 1 | 67.7 | 131.8 | 0.514 |
| dense_down | 512 | 4827.4 | 5724.4 | 0.843 |
| dense_down | 1024 | 9171.3 | 11911.5 | 0.770 |
| lm_head | 1 | 2120.7 | 2223.6 | 0.954 |
| emb | 1 | 5.0 | 9.1 | 0.547 |
| emb | 512 | 31.8 | 24.1 | 1.320 |
| emb | 1024 | 133.8 | 36.3 | 3.690 |
| router | 1 | 36.9 | 48.7 | 0.758 |
| router | 512 | 467.0 | 419.6 | 1.113 |
| router | 1024 | 798.1 | 753.1 | 1.060 |
| experts | 1 | 213.6 | 277.3 | 0.770 |
| experts | 512 | 16117.1 | 14038.5 | 1.148 |
| experts | 1024 | 27522.2 | 27798.3 | 0.990 |
| relu2_4096 | 1 | 1.6 | 12.0 | 0.135 |
| relu2_4096 | 512 | 19.8 | 128.4 | 0.154 |
| relu2_4096 | 1024 | 41.2 | 242.6 | 0.170 |
| relu2_12288 | 1 | 1.9 | 12.4 | 0.157 |
| relu2_12288 | 512 | 62.2 | 390.6 | 0.159 |
| relu2_12288 | 1024 | 123.8 | 1178.6 | 0.105 |
| gdp_conv | 1 | 2.9 | 56.6 | 0.051 |
| gdp_conv | 512 | 330.2 | 886.9 | 0.372 |
| gdp_conv | 1024 | 732.9 | 1908.0 | 0.384 |
| gdp_rec | 1 | 9.6 | 96.2 | 0.100 |
| gdp_rec | 512 | 1243.8 | 4051.2 | 0.307 |
| gdp_rec | 1024 | 2476.6 | 8287.8 | 0.299 |
| gated_norm | 1 | 2.8 | 8.8 | 0.320 |
| gated_norm | 512 | 54.8 | 70.1 | 0.781 |
| gated_norm | 1024 | 112.1 | 113.6 | 0.986 |
| hc_read | 1 | 6.1 | 8.6 | 0.715 |
| hc_read | 512 | 45.7 | 130.8 | 0.349 |
| hc_read | 1024 | 124.1 | 249.9 | 0.497 |
| hc_write | 1 | 2.0 | 16.0 | 0.125 |
| hc_write | 512 | 56.6 | 4173.1 | 0.014 |
| hc_write | 1024 | 218.6 | 8375.5 | 0.026 |
| dsa_attn | 1 | 1519.1 | 62.5 | 24.300 |
| dsa_attn | 512 | 17279.8 | 7552.3 | 2.288 |
| dsa_attn | 1024 | 33673.3 | 15474.6 | 2.176 |
| indexer | 1 | 203.8 | 31.4 | 6.498 |
| indexer | 512 | 3600.6 | 1344.9 | 2.677 |
| indexer | 1024 | 6744.6 | 2677.6 | 2.519 |
| kv_write | 1 | 3.3 | 7.6 | 0.434 |
| kv_write | 512 | 5.6 | 32.3 | 0.174 |
| kv_write | 1024 | 7.6 | 54.4 | 0.140 |
