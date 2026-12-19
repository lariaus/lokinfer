# Level 1 kernel scorecard -- Gemma 4 26B-A4B QAT Q4_0, Mac GPU (M2 Max), lokinfer vs MLX

G26.11 of docs/impl-notes/gemma4-26b-port-plan.md, recorded 2026-12-19 08:34-08:42. lokinfer runs only its own kernels;
MLX 0.32.5 runs as a separate library in the same Python process. Ratio = ours / MLX GPU time per call (< 1 = lokinfer
faster).

Shapes = the E2E cells' shapes (bench_gemma4_baselines.py CASES): prefill 16 / 128 / 512 / 2048 (PREFILL_CHUNK 1024:
2048 = chunks 1024 @ 0 and 1024 @ 1024), decode at contexts 128 / 1024 / 4096 / 16384.

## Method
- bench/external/ab_gpu_time.py MODEL=gemma4moe (added 2026-12-19: the MODEL=gemma4 cases at 26B shapes, D 2816, FF
  2112, q 16 heads, kv 8 sliding / 2 global, + CASE moe): both engines interleaved in one process, our GPU time from
  command-buffer timestamps, MLX's from a Metal System Trace of the same process (self-check trace / ours-cb = 1.000 on
  every row). 6 blocks per row.
- Dependent chains: CHAIN 16 for decode rows, 4 for prefill rows (default); the 128-row attention cells re-raced at
  CHAIN 16 (at CHAIN 4 the ~150 us calls gave per-pair ranges 0.66..1.09: g4ag 128 read 1.020 / 1.034, then 0.912 with
  a tight 0.904..0.916 range at CHAIN 16).
- Ours = the opt graph's ops with models/gemma4moe/runtime_options.json; MLX side = mlx-lm gemma4_text: rms_norm,
  quantized_matmul per Linear (separate q / k / v, gate / up), compiled geglu, sdpa with the caches as mlx-lm's
  KVCache / RotatingKVCache. CASE moe: mlx-lm's Router (router.proj 8-bit group 64 as mlx-lm's own conversions,
  argpartition top 8, softmax x per_expert_scale) + SwitchGLU (gather_qmm affine 4-bit group 32 over the same Q4_0
  bytes, sorted indices from 64 routed slots) + the weighted sum; ours = moe_router_opt_g4 + rmsnorm_g4 +
  moe_experts_q40. Expert weights: 3 copies rotated over the chain links (DRAM reads as in the model).

## Scorecard: 51 / 51 E2E cells won

| op | cells | ratio range | ratios (rows 1 / 16 / 128 / 512 / 1024) |
|---|---|---|---|
| moe (router + experts) | 5 / 5 | 0.501 .. 0.884 | 0.501 / 0.599 / 0.781 / 0.850 / 0.884 (512: 11:51 router MMA; others 10:26, was 0.614 / 0.806 / 0.921 / 0.935 / 0.929: HX GEMVs, row-skipping grouped GEMMs) |
| qkv (sliding, fused [q ; k ; v]) | 5 / 5 | 0.605 .. 0.910 | 0.605 / 0.883 / 0.876 / 0.910 / 0.879 |
| qkg (global, fused [q ; k]) | 5 / 5 | 0.596 .. 0.941 | 0.596 / 0.939 / 0.941 / 0.899 / 0.890 |
| oq (o + postnorm + next q) | 5 / 5 | 0.749 .. 0.989 | 0.749 / 0.886 / 0.977 / 0.989 / 0.902 (128: 12:21 k64 tiles from 64 tiles) |
| og (global o + postnorm + next q) | 5 / 5 | 0.751 .. 0.950 | 0.751 / 0.770 / 0.961 / 0.950 / 0.866 (128: 12:21 split-K, K >= 8192) |
| mlp (dense gate_up GeGLU + down) | 5 / 5 | 0.484 .. 0.929 | 0.484 / 0.560 / 0.827 / 0.929 / 0.884 |
| head (final norm + tied head + softcap) | 1 / 1 | 0.494 | 0.494 |

| attention | cells | ratios |
|---|---|---|
| g4asq decode sliding @ 128 / 1024 / 4096 / 16384 | 4 / 4 | 0.701 / 0.618 / 0.620 / 0.615 |
| g4agq decode global @ 128 / 1024 / 4096 / 16384 | 4 / 4 | 0.569 / 0.608 / 0.412 / 0.321 |
| g4as prefill sliding 16@0 / 128@0 / 512@0 / 1024@0 / 1024@1024 | 5 / 5 | 0.242 / 0.773 / 0.635 / 0.616 / 0.592 (kp flash, 2026-12-19) |
| g4ag prefill global 16@0 / 128@0 / 512@0 / 1024@0 / 1024@1024 | 5 / 5 | 0.299 / 0.912 (CHAIN 16) / 0.680 / 0.790 / 0.943 |

Closest margins (final, 2026-12-19 16:20, optimization closed by the user): oq 512 0.989, oq 128 0.977, g4ag 1024@1024
0.943, mlp 512 0.929 (the Q4_0 prefill GEMMs are shared with the 31B port).

Off-grid (not an E2E shape, for the keep-optimizing phase): g4ag 256@0 = 1.100 (CHAIN 16, range 1.097..1.103; 64@0
0.710): the global prefill attention (hd 512, G 8, 2 kv heads) loses at 256 rows.
Fixed 10:50: models/gemma4moe/runtime_options.json `g4.pf_blocked512 160` (the blocked score GEMM + P V path from 160
rows instead of 512): 256@0 0.878, 192@0 0.946 (was 1.112), 128@0 keeps the flash kernel (0.914; blocked 1.022).
