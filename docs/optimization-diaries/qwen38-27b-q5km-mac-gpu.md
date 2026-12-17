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
