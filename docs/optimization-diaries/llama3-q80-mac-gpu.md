# Optimization diary: Llama 3.1 8B Q8_0 (llama.cpp GGUF), Mac GPU (M2 Max)

The GGUF Q8_0 port (docs/impl-notes/llama3-gguf-port-plan.md). Every experiment, wins and failures, newest last.

Starting point (2026-11-19): the MLX 8-bit port's graph and kernels with BITS = 80 (signed int8, one f16 scale per 32
values, no bias), the weights repacked planar at fold time (q i8 [N, K] + d f16 [N, K / 32]: the same 8.5 bits per
weight as llama.cpp's 34-byte blocks), RoPE + KV write in the decode attention prologue, certified Q8_0 head on the
token-io decode. Kernel details: kernel-q8-gemm-gemv.md (the Q8_0 entries).

## 2026-11-19 · baselines
- llama.cpp b12125: the MLX 8-bit port's llama.cpp Q8_0 rows carried over (the bartowski file is byte-identical to the
  GGUF they were measured on; same build). MLX / MLX Swift on bench/models/gguf_q80_to_mlx.py's checkpoint (the same
  weights as affine 8-bit group 32, bias -128 d; mlx-lm greedy text = llama.cpp's).
- Mac rows: llama.cpp (carried over) prefill 52.63 / 241.14 / 1003.11 / 4533.83, decode 33.48 / 39.26 / 43.21 /
  50.34 ms; MLX 0.32.4 prefill 95.03 / 321.08 / 1279.65 / 4786.64, decode 34.05 / 34.60 / 36.44 / 33.95 (group-32
  8-bit is much slower than MLX's own group-64 8-bit: 23.95 at C=128); MLX main prefill 74.55 / 349.53 / 1232.41 /
  5006.99, decode (3 interleaved rounds) 25.63 / 26.07 / 27.81 / 33.11.

## 2026-11-19 · first lokinfer runs: two contaminated, then clean
- Run 1 (11:25) read prefill 50.4 / 331.4 / 1027 / 4920 and decode 27.6-32.4: a research agent's numpy scan of the 8B
  GGUF ran at the same time (7.4 GB RSS, 97 % CPU, 80 MB free). Run 2 (11:35) had clean prefill 16 / 128 (37.05 /
  229.54) but decode 31.6 / 32.3: the iPhone A/B script was building graphs and uploading weights from the Mac. Clean
  single run 11:40: decode C=1024 23.18 (logits graph). Rule now in benchmarking.md: big-model iPhone benches and
  checkpoint scans take the macbench lock too.

## 2026-11-19 · certified vs dense LM head, 3 interleaved rounds with MLX main · dense kept
- Medians (ms) C=128 / 1024 / 4096 / 16384: certified 23.79 / 23.40 / 27.53 / 30.59, dense 23.62 / 23.19 / 25.72 /
  30.24, MLX main 25.63 / 26.07 / 27.81 / 33.11. The certified head loses at C=4096 by 1.8 ms (consistently): dense is
  the Mac default (`model.q80_cert_head` unset). Recorded lokinfer dense + MLX main medians.
- Prefill recorded (15 s idle before each case): 37.22 / 231.29 / 845.04 / 4092.29 (2048 read 3909.6 in the earlier
  run). Ahead of the fastest baseline on all 8 Mac cases. Decode 23.19 ms at C=1024 = 8.0 GB of weights at 345 GB/s,
  95 % of the measured 363.6 GB/s.
