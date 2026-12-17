# Qwen3.8 27B UD-Q5_K_M, Mac GPU (M2 Max): optimization diary

Port plan: [impl-notes/qwen38-27b-port-plan.md](../impl-notes/qwen38-27b-port-plan.md). Forward pass only (L1 kernels,
L2 forward pass). Every experiment, win or failure, with its research line and measured numbers.

## 2026-12-17

- 19:35 study: the GGUF is a 6-format mix (Q5_K / Q6_K / Q4_K / Q8_0 / IQ4_XS / IQ4_NL), so the kernel family needs three
  new decoders (Q5_K, IQ4_XS, IQ4_NL) and per-matrix format dispatch (as the Llama Q4_K_M port's formats.json).
  48 of 64 layers are Gated DeltaNet: no KV cache there, a fixed 128 x 128 f32 state per value head (48 heads x 64 KB =
  3 MB per layer, 144 MB in all), so decode cost barely grows with context; only 16 layers have a KV cache (64 KB per
  token in f16).
- 19:43 reference done (models/qwen38/reference_gguf.py): equals transformers' Qwen3_5 modules to 4.5e-7 on 4 real
  layers and llama.cpp's greedy "Paris". Research: every Metal engine keeps the GDN recurrent (even prefill); the
  GDN core is ~0.6 % of the FLOPs, so prefill = six-format quantized GEMMs and decode = GEMV bandwidth. The recurrence
  must still be good: per decode token it reads + writes 151 MB of f32 state (~0.8 ms at the DRAM roof).
- 19:46-19:53 first goldens run killed: the MPS f16 reference dequantized whole matrices (int32 planes of a 17408 x
  5120 matrix ~ GBs, kept by the MPS caching allocator): the process reached 27 GB next to 19.6 GB of raw weights and
  the Mac swapped at ~200 MB/s in + out. Fix: reference matmuls dequantize 2048 weight rows at a time
  (reference_gguf.MM_ROWS). Lesson for every big-model torch reference: bound the dequant temporaries, and watch the
  swap-in RATE (vm_stat Swapins over 10 s), not swap used (WindowServer keeps ~16 GB parked there on this Mac).
- 19:53 Q38.7 basic kernels (kernels/gpu/qwen38_basic.metal + qwen38_gpu.cpp): rmsnorm_q38 (f32 gain), dequant_q5k /
  dequant_iq4 (fold layouts: Q4_K stored as Q5_K with zero 5th bits; IQ4_NL + IQ4_XS as nibbles + an exact f32 scale per
  32), gdn_conv (one thread per channel owns its 3-row history), gdn_rec (one simdgroup per state row, 4 f32 per lane,
  llama.cpp / MLX's generic layout), gdn_gated_norm, sigmoid_mul. tests/kernels/test_qwen38_gpu.py: 64 pass first run
  (the recurrence vs float64 within 1e-5 x sqrt(T) of its scale, state carried across 70 tokens).
- 19:57 MLX baseline converter: MLX has no group 16 (Q6_K's scales) and no codebook (IQ4): those matrices requantize at the
  same bits; the rest is exact up to f16 scales. Converter self-check on random blocks: exact formats within f16
  output rounding, Q6_K / IQ4 requant 3-6 % on deliberately extreme random blocks. Goldens relaunched 19:53 with the
  row-sliced reference: swap-in 0-290 MB/s spikes while 19.6 GB of raw weights move to the GPU (watching).
- 19:55-19:58 second goldens run killed too: 19.6 GB of raw weights resident on MPS + WindowServer's ~16 GB = ~280 MB/s
  swap-in. Fix: QMat keeps the raw tensor as a CPU view of the GGUF mmap and copies only the rows a matmul needs to the
  device per call (the page cache keeps them hot, nothing is held twice). Greedy check: load 0.7 s, "Paris" in 26 s,
  swap-in ~0 MB/s. Lesson: a torch reference for a model near the Mac's free RAM streams weights from the mmap; never
  .to(device) the whole checkpoint. Third run started 19:58.
- 20:01 tests/models/test_qwen38.py (Q38.8) written from the Gemma 4 pattern (state = kv + conv + ssm, rebuilt per
  check since the recurrence is sequential).
- 20:14 goldens short case: torch f16 64 tokens coherent (935 s incl. teacher-forced pass, ~13 s/token streamed). Remaining estimate: medium + long torch ~15-20 min, float64 CPU pass ~15-25 min.
- 20:43 goldens done (44 min total: torch f16 MPS streamed ~13 s/token, then float64 CPU teacher-forced 1-5 min per case).
  f16 greedy = f64 argmax on all 136 decode positions; min top-2 gaps 0.055 / 0.038 / 0.097 (medium has one near-tie
  row). Fold started.
- 20:47 fold: 19 GB in 111 s. First basic build failed: "GPU memory exhausted 26.79 GB > 26.80 GB" (this Mac: 32 GB,
  GPU working-set limit 26.8 GB; weights 20.7 GB on the GPU). Cause: hoist-init moves kernels on constants into init,
  so the per-matrix dequants became 52 GB of f16 weights. Gemma 4's dequant_q40 was already nohoist; fix: dequant_q5k /
  dequant_iq4 declared nohoist, and a per-call `_nohoist` kernel_op attr (dequant_q80 / dequant_qk(q6k) nohoist=True only
  from this model; other models unchanged).
- 20:56 basic graph = golden: short greedy 64/64 tokens, logits worst 1.29x torch f16's error; 2 s / token (every matrix
  dequantized per call), prefill 23 tokens 2.8 s. Op + python tests 638 pass. Q38.7 + Q38.8 done; next Q38.6 baselines.
