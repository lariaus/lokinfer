# Optimization diary: Llama 3.2 3B Q8_0 (llama.cpp GGUF), iPhone GPU (A20 Pro)

The GGUF Q8_0 port (docs/impl-notes/llama3-gguf-port-plan.md). Every experiment, wins and failures, newest last.

Starting point (2026-11-19): the MLX 8-bit port's graph and kernels with BITS = 80 (signed int8, one f16 scale per 32
values, no bias), the weights repacked planar at fold time (q i8 [N, K] + d f16 [N, K / 32]: the same 8.5 bits per
weight as llama.cpp's 34-byte blocks), RoPE + KV write in the decode attention prologue, certified Q8_0 head on the
token-io decode. Kernel details: kernel-q8-gemm-gemv.md (the Q8_0 entries).

## 2026-11-19 · baselines
- llama.cpp b12125: the MLX 8-bit port's llama.cpp Q8_0 rows carried over (the bartowski file is byte-identical to the
  GGUF they were measured on; same build). MLX / MLX Swift on bench/models/gguf_q80_to_mlx.py's checkpoint (the same
  weights as affine 8-bit group 32, bias -128 d; mlx-lm greedy text = llama.cpp's).
- llama.cpp (carried over): prefill 16 / 128 / 512 / 2048 = 56.74 / 122.08 / 433.36 / 1852.41 ms, decode C=128 / 1024 /
  4096 / 8192 = 32.48 / 33.33 / 36.59 / 40.81 ms.

## 2026-11-19 · first lokinfer run (BITS 80 on the 8-bit port's iPhone paths, default q8 settings) · baseline
- Verify short identical (64 tokens); medium = the goldens' near-tie at token 1 (gap 0.0037). Model upload 109 s.
- Prefill 42.41 / 99.72 / 355.61 / 1366.88 ms, decode (certified head) 30.85 / 31.92 / 35.25 / 39.39 ms: ahead of
  llama.cpp on all 8 (decode by 3-5 %); vs the MLX 8-bit port's lokinfer on the same 8.5 bits / weight (42.40 /
  106.71 / 381.51 / 1415.85, 30.81 / 31.87 / 35.30 / 39.46): the same decode, prefill 128-2048 3-7 % faster (no bias
  term in the tensor loaders).

## 2026-11-19 · baseline: MLX Swift main on the converted checkpoint · recorded
- llama3-mlx-swift-main (MLX main 14dc9c6, NAX quantized kernels incl. 8-bit) on gguf_q80_to_mlx.py's checkpoint
  (verify = the goldens: match): prefill 38.37 / 100.92 / 354.52 / 1387.84 ms, decode 34.42 / 35.51 / 38.75 ms, C=8192
  killed (signal 9, memory, as with the MLX 8-bit checkpoint).
- vs the first lokinfer run: behind at prefill 16 (42.41, -10 %) and 512 (355.61, -0.3 %); ahead at 128 by 1 %, 2048
  by 1.5 %, decode by 10 % (llama.cpp stays the fastest decode baseline, 3-5 % behind us). Next: the 4-bit port's
  few-row tensor GEMV for Q8_0 (lk_f16t_gemv_q80_nax, written), gate-up paired SwiGLU, 64 x 64 tiles.

## 2026-11-19 · few-row tensor GEMV for Q8_0 + the 4-bit port's iPhone settings · kept
- lk_f16t_gemv[_gu]_q80_nax (new: lk_f16t_gemv_q4_nax's structure for int8: each lane VL contiguous int8 of its two
  rows per 4 VL-k step, k-permuted fragments, 8 simdgroups over K, no staging). First phone run: every case wrong
  (lane offset VL * sc.x; sc.x already steps by 4 -> (VL / 4) * sc.x), fixed, op tests 76 / 76.
- A/B prefill 16 / 128 / 512 (ms, nominal): default 42.11 / 98.17 / 355.56; gemv_nax 16 34.27 / - / -; v32 33.08;
  + half dequant 34.18 / 96.43 / 353.48; swiglu_gu 1024 42.11 / 94.76 / 342.64; 64x64 tiles 42.10 / 96.39 / 355.83;
  16-row tiles 39.22 / 98.40 / 359.38 (worse than the GEMV: not used). Combined (v32 + gu + hd + 64x64): 33.11 /
  92.00 / 341.50 -> iphone-gpu defaults.
- Recorded (phone at "fair" after the A/Bs): prefill 33.14 / 91.92 / 337.47 / 1473.08 (2048 warm: the cool first run
  gave 1366.88; re-record pending), decode 30.69 / 31.78 / 35.11 / 39.38. vs MLX Swift main: ahead on all but 2048.

## 2026-11-19 · decode: certified vs dense head, GEMV shapes · certified kept (iPhone only)
- Decode C=1024 / 4096 (ms, nominal): dense head + argmax 32.59 / 35.94; certified 31.79 / 35.13 -> certified on the
  iPhone (`model.q80_cert_head` = 1 in runtime_options.json iphone-gpu; the Mac keeps dense, see the Mac diary).
- f16.q80_gemv 4x2 32.66 / 36.00, 4x4 32.95 / 36.33, 2x4 33.00 / 36.31, 8x2 32.60 / 35.99 vs 8x1 (default) 32.59 /
  35.94: 8x1 kept.
- Prefill 2048 re-recorded cool: 1351.92 ms (MLX Swift main 1387.84). All 8 iPhone cases ahead.

## 2026-11-19 · speed-of-light check (prof-lokinfer, iPhone) · at the ceilings
- Decode C=1024 (token-io, certified head): e2e 31.76 ms, GPU 100 % busy; GEMVs 110-117 GB/s (the curated peak is
  112), head (screen + rescore) 2.93 ms, attention 1.47 ms at 81 GB/s (72 %: <= 0.4 ms left). Nothing else to take.
- Prefill 512: e2e 331.95 ms; the three GEMM ops 8.6-8.8 TF/s = 95-97 % of the 9.0 TF/s tensor peak; attention 8.4 ms
  (31 % SOL, +5.8 ms bound) is the only lever left (2.5 %).
