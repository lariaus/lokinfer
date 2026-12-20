# Level 1 kernel scorecard -- wav2vec2-base-960h, Mac GPU (M2 Max), lokinfer vs MLX

W2V.11 of docs/impl-notes/wav2vec2-port-plan.md. lokinfer runs only its own kernels; MLX 0.32.5 runs as a separate
library in the same Python process (never inside lokinfer). Ratio = ours / MLX GPU time per call (< 1 = lokinfer
faster).

Shapes = the five recorded cases of results.html (1 / 5 / 10 / 20 / 30 s clips -> T = 49 / 249 / 499 / 999 / 1499
frames; conv lengths 3199..95999 rows for conv0 output). The model runs one clip per call (no batching, no padding),
so these five are the E2E shapes.

## Method
- bench/external/ab_gpu_time.py MODEL=wav2vec2 CASE 1,5,10,20,30 6: both engines interleaved in one process, our GPU
  time from command-buffer timestamps, MLX's from a Metal System Trace of the same process (self-check trace / ours
  1.000 on every row).
- Reference = mlx-audio's model code (stt/models/wav2vec/wav2vec.py + the mms CTC head) in fp16 under mx.compile:
  the variant recorded as the fastest MLX on results.html (fp16-compiled). Ours = the opt graph's ops, every
  activation f32 (the precision decision: an f16 activation path broke the 30 s clip's chaotic frame 885).
- Real checkpoint weights (layer 0) on both sides; random N(0, 1) hidden states.
- Dependent chains (16 links up to 249 frames, 4 up to 999, 2 at 1499; conv stack 4 / 2 / 1 with BLOCK_S 1):
  every link's GEMM input depends on the previous link. Pitfall found 12:15: a residual chain whose GEMM input is a
  fixed array lets mx.compile's common-subexpression elimination compute that GEMM ONCE per chain (out read 2.3-5.3x);
  out now feeds h as the attention output, fc2 is raced as the layer's FFN pair (fc1 -> fc2), head after an out link.
- Pairs: mha = qkv -> attention (attention = mha minus qkv), ffn = fc1 -> fc2 + residual + LN (fc2 = ffn minus fc1),
  head = out link -> CTC head (head = minus out).

## First pass (2026-12-20 12:14-, before any W2V GEMM work)

| op | 1 s | 5 s | 10 s | 20 s | 30 s |
|---|---|---|---|---|---|
| qkv (one GEMM vs 3 Linears) | 0.516 | 0.893 | **1.031** | **1.198** | **1.185** |
| fc1 + GELU | 0.788 | **1.406** | **1.284** | **1.355** | **1.335** |
| ffn pair (fc1 -> fc2 + res + LN) | **1.322** | **1.316** | **1.276** | **1.298** | **1.265** |
| fp (LN + projection) | 0.745 | 0.814 | **1.083** | **1.291** | **1.272** |
| pos (positional conv + add + LN) | **1.007** | **1.144** | **1.036** | 0.988 | 0.953 |
| fe (conv0 + GN + conv1-6) | 0.880 | **1.067** | **1.092** | **1.096** | **1.100** |
| out (+ res + LN) | **1.283** | 0.964 | **1.115** | **1.236** | **1.250** |
| mha pair (qkv -> attention) | 0.547 | **1.039** | **1.215** | **1.323** | **1.369** |
| attention alone (mha - qkv) | 0.72 | **1.32** | **1.39** | **1.39** | **1.44** |
| fc2 + res + LN alone (ffn - fc1) | **1.90** | **1.23** | **1.27** | **1.26** | **1.21** |
| CTC head alone (head - out) | **7.8** | **5.2** | **3.9** | **5.2** | **4.9** |

10 / 45 won (qkv 1 / 5 s, fc1 1 s, fp 1 / 5 s, pos 20 / 30 s, fe 1 s, out 5 s, attention 1 s).

Reading: every large-M GEMM loses by 20-40 %: lokinfer's generic f32 steel GEMM (64x64x16, 2x2, no swizzle, the
Kokoro-era kernel) runs ~5.4 TF/s at 30 s fc1 vs MLX fp16 ~7.3 TF/s. Research (12:20, MLX source at the baselines'
pinned commit + metal-flash-attention + metal-benchmarks): MLX uses the same 64x64x16 2x2 tile for f32 and f16 and
accumulates in f32 either way; FFMA16 / FFMA32 matrix rates are equal on M1 / M2 (102.5 / 101.7 per core-cycle); MFA's
f32 GEMM reaches ~8 TF/s on M1 Max (~10 scaled to M2 Max) with 48x48x24 blocks, padded threadgroup memory and async
copies. So the f32 GEMM has headroom; the fp16 reference only saves bytes. At 1 s the FFN pair loses through fc2
(N 768, K 3072, 12 threadgroups of 64x64: starved): split-K / small tiles.

## GEMM family (12:23)
lk_w2v_gemm<BM, BN, BK, WM, WN, DB> on lkm::Gemm, runtime setting w2v.gemm forces a tile (races), else a per-shape
table. All 12 tiles + swizzle checked vs float64 (plain / GELU / residual / strided conv, M 49..1499). fc1 arms race
(ARMS, 4 blocks): the new kernel at the old 64x64x16 tile alone: 30 s 1.335 -> 1.061 (the generic steel kernel's
epilogue / loader cost); 30 s: 64x64x16 best (swz1 1.047 ~same, db 1.26, 64x64x32 1.20, 48x48x24 1.40); 1 s: 16x32x16
0.747, 32x32x16 0.776 (64x64x16 1.17).

## Full pass 2 (2026-12-20 14:45-14:49, thermal pressure 0; current defaults)

| case | 1 s | 5 s | 10 s | 20 s | 30 s |
|---|---|---|---|---|---|
| qkv (fused GEMM + bias) | 0.421 | 0.708 | 0.786 | 0.965 | 0.962 |
| mha (qkv -> attention) | 0.412 | 0.753 | 0.878 | **1.023** | **1.091** |
| fc1 + GELU | 0.626 | 0.871 | 0.910 | 0.950 | 0.948 |
| FFN pair (fc1 -> fc2 + res + LN) | **1.031** (0.76-1.28) | 0.886 | 0.943 | 0.967 | 0.936 |
| out (+ res + LN) | 0.625 | 0.739 | 0.898 | 0.950 | **1.045** (0.94-1.15) |
| head (out -> CTC head) | 0.643 | 0.686 | 0.826 | 0.847 | 0.890 |
| fp (LN + projection) | 0.499 | 0.768 | 0.903 | 0.961 | 0.994 |
| pos (split-K conv + GELU + res + LN) | 0.393 | 0.662 | 0.652 | 0.681 | 0.680 |
| fe (conv0 + GN + conv1-6) | 0.697 | 0.851 | 0.960 | 0.979 | **1.009** |

40 / 45 won (first pass 10 / 45). Then fe's conv tile threshold (64x64x16 only from 24k rows) -> guard race
14:52: fe 10 / 20 / 30 s 0.869 / 0.892 / 0.970 (flipped 30 s). Open: attention at 20 / 30 s (alone ~1.02-1.17),
FFN pair 1 s and out 30 s (noisy small chains: re-measure).

What changed since the first pass (details: docs/optimization-diaries/wav2vec2-mac-gpu.md):
- GEMMs: lossless f16 weights (every checkpoint tensor is f16-exact), shifted last row tile (edge-free), per-shape
  tile table.
- Attention: bias in the qkv GEMM epilogue, 8 simdgroups sharing each K / V tile, per-shape variants.
- CTC head on simdgroup matrices (2-8x -> 0.64-0.89 of the out + head chain; head alone 0.32-0.61).
- Positional conv: split-K over taps with f16 v and per-tap weight-norm scale, reduce + GELU + residual +
  LayerNorm fused (one simdgroup per row).
- LayerNorm: one simdgroup per row (768 / 512 columns in registers).

## Final (2026-12-20 16:08, thermal pressure 0): 45 / 45 won

Ratio = ours / MLX fp16-compiled GPU time (below 1 = we win). qkv / mha from the 16:06 run (f16 attention inputs: the
qkv GEMM writes f16, flash attention reads f16 Q / K / V with f32 accumulation and softmax, as attention kernels do in
general; user decision 16:00); the other ops from full pass 3 (15:33-15:37; their kernels unchanged since), fp 20 s
from its 6-block re-race (pass 3's 1.060 had a 0.92-1.19 range).

| op | 1 s | 5 s | 10 s | 20 s | 30 s | avg |
|---|---|---|---|---|---|---|
| fe | 0.692 | 0.848 | 0.922 | 0.973 | 0.963 | 0.880 |
| fp | 0.482 | 0.712 | 0.970 | 0.962 | 0.979 | 0.821 |
| pos | 0.392 | 0.665 | 0.651 | 0.675 | 0.685 | 0.614 |
| qkv | 0.425 | 0.679 | 0.781 | 0.962 | 0.961 | 0.762 |
| mha | 0.444 | 0.733 | 0.807 | 0.945 | 0.964 | 0.779 |
| out | 0.791 | 0.734 | 0.913 | 0.890 | 0.960 | 0.858 |
| fc1 | 0.621 | 0.873 | 0.923 | 0.956 | 0.952 | 0.865 |
| fc2 | 0.888 | 0.890 | 0.942 | 0.968 | 0.951 | 0.928 |
| head | 0.624 | 0.707 | 0.889 | 0.847 | 0.904 | 0.794 |

All 45 cells won; average 0.811; per clip length 0.595 / 0.760 / 0.866 / 0.909 / 0.924; best 0.392 (pos 1 s), worst
0.979 (fp 30 s).
