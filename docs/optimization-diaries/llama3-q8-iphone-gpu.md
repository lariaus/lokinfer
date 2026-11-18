# Optimization diary: Llama 3.2 3B 8-bit (MLX affine int8), iPhone GPU

The Llama 3 8-bit port's iPhone model (docs/impl-notes/llama3-q8-port-plan.md). Every experiment, wins and failures,
newest last.

Current state (2026-11-17, port closed): the Mac graph with the iPhone paths: tensor-op q8 GEMM
(`lk_f16t_gemm_q8_nax`) at 17-1024 rows with the split SwiGLU on its float-output variant, few-row MMA at 2-16 rows,
dequant + f16 tensor GEMM above 1024; decode attention with the whole GQA group (G = 3); decode on the token-in /
token-out graph with the certified 8-bit head. Recorded vs the fastest: prefill 42.40 / 106.71 / 381.51 / 1415.85 ms
(llama.cpp 56.74 / 122.08, MLX Swift 387.42 / 1508.00), decode 30.80 / 31.87 / 35.30 / 39.46 (llama.cpp 32.48 / 33.33
/ 36.59 / 40.81). Thinnest: prefill 512 (1.5 %). Kernel details: kernel-q8-gemm-gemv.md, kernel-decode-attention.md.

## 2026-11-17 · baselines · recorded
- llama.cpp Q8_0 (llamacpp-ios --llama-llm, GGUF converted from meta-llama/Llama-3.2-3B-Instruct with
  `--outtype q8_0`; verify = the q8 3B golden tokens: match): prefill 16 / 128 / 512 / 2048 = 56.74 / 122.08 / 433.36 /
  1852.41 ms, decode C=128 / 1024 / 4096 / 8192 = 32.48 / 33.33 / 36.59 / 40.81 ms.
- MLX Swift (llama3-mlx-swift on the mlx-community 8-bit dir itself; verify: match): prefill 93.21 / 125.48 / 387.42 /
  1508.00, decode 32.80 / 33.57 / 36.85 ms; decode C=8192 dies (no exit line, alone too: the phone's memory limit for
  the 3B at an 8K context) -> unsupported.
- The harnesses take the verify data dir from `LLAMA3_DATA` (llama3-3b-q8); one framework on the phone at a time.

## 2026-11-17 · first lokinfer run (the Mac kernels as they are) · baseline for the iPhone work
- Verify short / medium: 64 tokens identical. Prefill 42.38 / 287.44 / 1099.59 / 1425.88, decode 36.35 / 33.13 /
  37.52 / 47.27 ms. Ahead at prefill 16 (few-row MMA) and 2048 (above f16.q8_direct_max_rows: dequant + the f16
  tensor-op GEMM); 128 / 512 far behind: the direct q8 GEMM is steel only, while the iPhone's f16 GEMMs run on the
  tensor ops (neural accelerators).
- f16.q8_direct_max_rows=1 (dequant + tensor f16 GEMM at every M > 16): 226.66 / 742.62 ms at 128 / 512: better, but
  the per-call dequant of every weight (3.2 GB of int8 -> 6.4 GB of f16 written and re-read) dominates mid sizes.

## 2026-11-17 · lk_f16t_gemm_q8_nax: tensor ops with an int8 B loader · kept
- The w12 tensor kernel (lk_f16t_gemm_w12_nax) with B fragments dequantized from int8 as they load (lane: rows n,
  n + 8, one u32 of 4 bytes, the row's group scale / bias; `half(fma(s, q, b))`, dequant_q8's value), no corrections.
  f16.q8_tensor_max_rows (default 1024). Op tests on the phone (`pytest --device=iphone`): 396 passed.
- Prefill 128 / 512 / 2048 = 123.19 / 437.79 / 1402.15 ms (was 287.44 / 1099.59 / 1425.88): 128 within 1 % of
  llama.cpp, 512 13 % behind MLX Swift. The B fragments are dequantized again by every 32-row simdgroup block (16x
  per weight at 512 rows): next, the w12 shared-B-tile structure (lk_f16t_gemm_w12s_nax: one dequant per 128 rows).

## 2026-11-17 · shared-B tile; the profile: the fused SwiGLU tensor kernel · reverted (shared) / kept (split SwiGLU)
- lk_f16t_gemm[_swiglu]_q8s_nax (the w12s structure: 128 x 128, 512 threads, the dequantized B tile shared in
  threadgroup memory, one dequant per 128 rows; f16.q8_tensor_shared_min_rows): prefill 128 155.97 vs 122.75 ms,
  512 543.19 vs 438.17: worse. Unlike w12 (an expensive unpack + corrections), the int8 dequant is cheap: the sharing
  costs (barriers, threadgroup traffic, 512-thread groups) more than it saves. Kept as an option, off.
- Profile, prefill 512 (new prof target llama3_3b_q8_prefill): 438.9 ms, speed of light 322.5 (73 %); the gate|up
  SwiGLU GEMM 245.3 ms at 5.67 TF/s (+90.7 ms over its bound) vs the plain q8 tensor GEMMs at 7.7 TF/s (o / down,
  qkv): the fused SwiGLU tensor kernel (two accumulator sets per tile) is the problem, as on the Mac's steel path ->
  the split SwiGLU (f16.q8_swiglu_split) now uses a float-output tensor kernel (lk_f16t_gemm_q8_nax_*_f32) over the
  2N rows on Apple10+ GPUs.
- Result (split SwiGLU on the tensor f32 kernel; SwiGLU op tests on the phone pass, verify OK): prefill 128 / 512 =
  106.07 / 381.21 ms (was 122.75 / 438.17): ahead of llama.cpp 122.08 (-13 %) and MLX Swift 387.42 (-1.6 %).

## 2026-11-17 · decode: GEMV shapes (noise), attention is the gap · kept (full GQA)
- f16.q8_gemv 8x1 / 4x2 / 2x4 / 4x1 / 8x2 (one process each): decode C=128 / 1024 / 8192 = 31.60-32.01 / 32.97-33.43 /
  47.14-47.55 ms: all within noise (bandwidth-bound; default 8x1 stays). The first run's 36.35 at C=128 was an
  outlier: decode C=128 31.6 vs llama.cpp 32.48 (ahead), C=1024 33.0 vs 33.33 (ahead, thin).
- Profile decode C=8192 (llama3_3b_q8_decode): 47.07 ms; attention 15.73 ms at 60 GB/s (53 %, +7.3 ms over its bound)
  while every GEMV runs at 101-111 GB/s. From C=1024 to 8192 lokinfer adds 14.2 ms, llama.cpp 7.5 (~110 GB/s over the
  extra KV). The head dim is 128 here (the f16 1B port tuned decode attention at 64). Settings A/B (ne4, key splits,
  simdgroups) running; research agent on llama.cpp flash_attn_ext_vec / MLX sdpa_vector at HD 128.
- Attention settings on the phone (decode C=4096 / 8192): ne4=1 37.29 / 46.74, keys per split 256 39.45 / 48.26,
  baseline 37.32 / 47.29 ms: nothing (the phone warmed to "fair" / "serious" during the sweep).
- The kernel: lk_f16o_attn_decode takes G q heads of one kv head per threadgroup, G = 2 if the group is even else 1
  -> the 3B's 3-head groups ran G = 1: every K / V row read 3 times (the 1B / 8B's 4-head groups: twice). Added G = 3
  / 4 instantiations, f16.attn_decode_full_gqa (default 1: the whole group, <= 4). Attention tests 314 passed (new
  3B / 1B / 8B decode shapes).
- Research agent (llama.cpp fa_vec_f16.metal / ggml-metal-ops.cpp, MLX sdpa_vector.h): llama.cpp does NOT share
  K / V across GQA heads (one q head per threadgroup, repeats from cache) and still reaches ~110 GB/s: its kernel
  keeps many loads in flight (C = 32 keys per simdgroup step, fully unrolled half4 K loads, the online softmax once per
  32 keys, nwg = 32 splits interleaved in 32-key chunks, nsg 1-4: 768 threadgroups at 8k). MLX 2-pass: the 3 heads of
  a kv head as 3 simdgroups of one threadgroup, TK = 4 K / V rows prefetched, 32 interleaved blocks. Ours: one key per
  simdgroup step (a dependent simd_sum -> exp -> V fma chain per key), 16 contiguous splits, 8-simdgroup groups.
- **Result, full GQA:** iPhone 3B decode C=4096 / 8192 = 36.10 / 40.25 ms (rep 40.21) with f16.attn_decode_full_gqa
  = 1 vs 37.39 / 47.16 with 0: ahead of llama.cpp 36.59 / 40.81. The attention's K / V traffic was the whole gap.
- Also added f16.attn_decode_un (keys per simdgroup step 4 / 8 / 16: more loads in flight, the research's #1 idea);
  attention tests pass with each (314). A/B on the phone (3B) and for G 4 vs 2 on the f16 1B / q8 8B queued.
- f16.attn_decode_un 4 / 8 / 16 on the phone (3B, full GQA): C=1024 32.71 / 32.78 / 32.91, C=8192 40.33 / 40.49 /
  40.79 ms: no gain (with K / V read once, more keys per step only adds registers): 4 stays.
- Full GQA on the f16 1B (4-head groups, G 4 vs 2): decode C=1024 23.03 vs 22.99, C=8192 25.37 vs 26.13 ms (-2.9 %):
  kept on the iPhone (the default); the Mac 8B measured G = 2 as good or better -> models/llama3/runtime_options.json
  mac-gpu f16.attn_decode_full_gqa = 0.

## 2026-11-17 · certified LM head for 8-bit (B12): -2.7 % decode on the iPhone · kept
- Study (240 real decode states from the 3B goldens, the 128256 x 3072 tied int8 head): coarse screens derived from
  the int8 codes, per-group Cauchy-Schwarz bounds: 6-bit survivors median / p99 / max 3 / 35 / 54, 5-bit 12 / 401 /
  686, 4-bit 1126 / 75763 / 86040 (useless); the winner always survived. Bytes vs the dense int8 head: 0.79 / 0.68.
- Built lm_head_argmax_cert_q8_opt: the f16 port's 6-bit screen / select / argmax kernels + lk_q8_cert_rescore_ks (the
  dense lm_head_last_q8_opt's per-row arithmetic over the survivors: bit-identical values). cert_tables_q8: codes from
  the exact dequantized weights (w 2^24 is an integer); the row-norm slot holds ||A_row||, A = |s q| + |b|, so the
  screen's dense-rounding term covers the q8 kernel's cancelling s sum(xq) / b sum(x) products. Token-in / token-out
  q8 graph (build_generate(token_io=True)). Tests: 5 kernel tests on Mac and phone (random, the full head shape,
  exact duplicates of the best row, a flat head -> fallback) = the dense argmax; 8B certified decode = goldens.
- iPhone 3B decode, dense vs certified (alternating, one process each): C=128 / 1024 / 4096 / 8192 = 31.7 / 32.7 /
  36.1 / 40.35 vs 30.81 / 31.90 / 35.21 / 39.50 ms (-0.85 ms, -2.7 %): kept for the iPhone decode (bench --token-io,
  as the f16 1B). Mac 8B: certified +1.6 / +0.5 / +2.0 / -0.1 ms (the screen pass is ALU-bound, the dense head runs
  at bandwidth): the Mac stays dense (as the f16 port).
- Test lesson: each certified test re-loaded load_weights_q8_opt(): every load = a new GPU copy of the 8.5 GB weights
  (graphs share constants only when built from the same arrays) -> 3 copies, then a GPU watchdog timeout. Fixed with
  one module-scoped weights fixture shared by the gen and dec graphs.
