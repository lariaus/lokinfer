# Optimization diary: Llama 3.2 3B MXFP8 (MLX microscaling), iPhone GPU (A20 Pro)

The MX port (docs/impl-notes/llama3-mx-port-plan.md; phase G): mlx_lm.convert -q --q-mode mxfp8, iPhone only. Every
experiment, wins and failures, newest last.

## 2026-11-28 · baselines
- MLX Swift main (llama3-mlx-swift-main, re-signed 2026-11-28; the same Metal kernels as MLX Python: fp_qmv_fast /
  qmv_nax / fp_qmm_t_nax): see the dashboard rows (thermal not captured on this first run).
- prefill 33.14 / 107.22 / 377.95 / 1484.15, decode 31.91 / 32.80 / 36.08 ms; decode C=8192 died (memory, as
  MLX Swift on the Q8_0 3B). For scale: our Q8_0 port (8.5 bits) decodes 30.69 / 31.78 / 35.11 / 39.38.
- Reference check (golden short case): our f16 reference = the float64 argmax at every token; mlx-lm's greedy text
  departs at token 12 (f64 margin 0.17: MLX computes in bf16), so MLX Swift's own verify will show that split too.

## 2026-11-28 16:45 · first lokinfer run (BITS 88 kernels, defaults)
- verify short / medium identical. prefill 16 / 128 / 512 / 2048 = 61.12 / 96.27 / 348.81 (nominal) / 1519.11 (fair);
  decode 33.68 / 34.83 / 50.38 / 53.17 ms (fair -> serious: the phone heated during the run; decode not comparable).
- vs MLX Swift main: prefill 128 / 512 ahead; prefill 16 61.1 vs 33.1: the 2-16-row path is the 64-row tensor tiles
  (no MX few-row kernel yet) -> port of the Q8_0 port's lk_f16t_gemv_q80_nax (agent). Decode: re-measure cool.
- Few-row MX tensor GEMV (agent: lk_f16t_gemv[_gu]_mx8_nax, the Q8_0 port's structure with the exact decoders), prefill
  16 A/B (alternating; phone fair / serious): off 60.05 / 59.88, rows=16 VL 16 33.43, rows=16 VL 32 32.73 ms (MLX Swift
  33.14): the 2-16-row path closes the gap. Round 2 + MXFP4 interrupted: the kernel agent's half-saved Mac MMA edit
  broke the shared build that the bench's `import lokinfer` rebuilds (lesson: agents keep every saved state compiling).
- Prefill 16 few-row A/B (nominal, 2 rounds): few-row MMA 41.78 / 41.75, tensor GEMV VL 16 33.40 / 33.40, VL 32 32.75 /
  32.72 ms (MLX Swift 33.14) -> f16.mx_gemv_nax_rows = 16, f16.mx8_gemv_nax_vl = 32 (new per-format key).
- Decode GEMV shape tune (C=1024): 8x1 31.80, 4x2 31.86, 8x2 31.89, 2x4 32.51, 3x4 32.77, 4x4 33.41 ms -> 8x1 (-5 %).
- rms-fused decode GEMV tune (C=1024): f16.mx_rms_gemv_fused 2 (qkv only) 34.14, 0 34.49, 1 36.19 ms: 2 = -1 % (the
  MXFP4 tune failed to start: to debug).
- Full run with the new defaults (16:59): prefill 32.63 / 93.93 / 339.84 (nominal) / 1390.13 (fair) ms: all four ahead of
  MLX Swift (33.14 / 107.22 / 377.95 / 1484.15), recorded; decode 30.60 / 31.70 (fair) ahead, 36.42 / 52.05 (serious,
  throttled): cool decode-only rerun queued.
- Cool decode rerun (recorded, 17:08): 30.61 / 31.72 / 35.12 (nominal) / 39.23 (fair) ms vs MLX Swift 31.91 / 32.80 /
  36.08 / OOM: every comparable case ahead (decode -4.1 / -3.3 / -2.7 %; prefill 16 / 128 / 512 / 2048 -1.5 / -12.4 /
  -10.1 / -6.3 %). C=8192 has no exact baseline (MLX Swift dies, ggml has no MXFP8).
- Staged MX GEMM, prefill 512 cool A/B: off 337.66 (nominal), staged 320.35 ms (fair): -5 % even warmer; at 128
  (phone serious) 93.81 -> 85.42. Staged on for both formats (f16.mx_staged_max_rows = 1024, min 17).
