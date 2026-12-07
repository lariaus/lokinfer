# Optimization diary: Llama 3.2 3B MXFP4 (MLX microscaling), iPhone GPU (A20 Pro)

The MX port (docs/impl-notes/llama3-mx-port-plan.md; phase H): mlx_lm.convert -q --q-mode mxfp4, iPhone only. Every
experiment, wins and failures, newest last.

## 2026-11-28 · baselines
- MLX Swift main (llama3-mlx-swift-main, re-signed 2026-11-28; the same Metal kernels as MLX Python: fp_qmv_fast /
  qmv_nax / fp_qmm_t_nax): see the dashboard rows (thermal not captured on this first run).
- prefill 21.52 / 104.67 / 352.04 / 1435.47, decode 17.33 / 18.41 / 21.80 / 26.22 ms (1.6 GB of weights: decode
  ~92 GB/s). llama.cpp MXFP4 (lossless GGUF repack): pending.
- llama.cpp MXFP4 (bench/models/mx_to_gguf_mxfp4.py: the MLX codes + E8M0 scales repacked into block_mxfp4, lossless,
  255 tensors bit for bit): prefill 57.27 / 118.51 / 443.79 / 1890.76, decode 17.49 / 18.46 / 21.23 / 25.61 ms
  (nominal). Decode ~ MLX Swift main's; prefill well behind it.

## 2026-11-28 16:46 · first lokinfer run (BITS 84 kernels, defaults; thermal fair, 8192 serious)
- verify short identical, medium a near-tie at token 28 (gap 0.0093). prefill 59.59 / 97.87 / 360.05 / 1374.00,
  decode 16.46 / 17.53 / 20.89 / 27.06 ms.
- vs the best baseline: decode C=128 / 1024 / 4096 ahead even warm (MLX Swift 17.33 / 18.41 / 21.80, llama.cpp 17.49
  / 18.46 / 21.23); prefill 128 / 2048 ahead; prefill 16 (59.6 vs MLX 21.5: no MX few-row kernel yet: agent ported
  the Q8_0 few-row tensor GEMV, A/B queued), prefill 512 (+2 %) and C=8192 (serious) to redo.
- Prefill 16 few-row A/B (nominal, 2 rounds): few-row MMA 38.53 / 38.54, tensor GEMV VL 16 20.19 / 20.16, VL 32 21.05 /
  21.05 ms (MLX Swift 21.52) -> f16.mx_gemv_nax_rows = 16, f16.mx4_gemv_nax_vl = 16.
- Decode GEMV shape tune (C=1024): 4x4v32 17.562, 4x2v32 17.563, 3x4 17.574, 4x4 17.580, 4x2 17.619, 8x2 17.789,
  3x4v32 18.415, 8x2v32 18.593 ms: 4x4 kept (noise).
- Full run with the new defaults (17:03): prefill 20.31 / 97.64 / 358.95 (nominal) / 1367.70 (fair) ms: 16 / 128 / 2048
  ahead of MLX Swift (21.52 / 104.67 / 1435.47), 512 +2 % (352.04) -> the 4-bit port's staged NAX GEMM (MLX's
  qmm_t_nax_staged structure, -9 % at 512 there) being ported to MX (agent). Decode 16.48 / 17.54 / 20.82 (fair) ahead;
  C=8192 34.28 (serious, throttled): cool rerun queued.
- Cool decode rerun (recorded, 17:10): 16.56 / 17.55 / 20.90 (nominal) / 25.08 (fair) ms vs the best baseline 17.33
  (MLX Swift) / 18.41 (MLX Swift) / 21.23 (llama.cpp) / 25.61 (llama.cpp): all four best. Dashboard: 7 / 8 best, prefill
  512 near (358.95 vs 352.04): the staged MX GEMM A/B is next.
- Staged MX GEMM (agent: lk_f16t_gemm[_gu]_mx4st_nax, the 4-bit port's double-buffered staging with the exact decoders)
  A/B, rows 17-1024 (alternating): off 97.43 / 358.83 and 97.83 / 361.42 ms, staged 80.35 / 314.55 and 80.54 / 347.27
  (prefill 128 / 512; the last one at thermal serious): -17.5 % at 128, -12 % at 512 (MLX Swift 104.67 / 352.04).
- rms-fused decode GEMV tune (C=1024, after the redeploy that carries the kernels; phone warm): off 23.04, fused 1
  23.37 (+1.4 %), 2 (qkv only) 25.48 (+10.6 %) ms -> off. MXFP8's qkv-only gain was 1 % (34.14 vs 34.49): within noise,
  so f16.mx_rms_gemv_fused stays 0 (one shared key; the 16-value-per-lane fused kernel loses MXFP4's shape advantage).

## 2026-12-07 · v0.0.3 step-3 sweep: one prefill 512 'GPU timeout' (not reproduced)
- Sweep (cooled each case, host had served 3B q8 / q4 / q8_0 / q4_k_m / mxfp8 before): prefill 16 20.65, 128 80.00 ms,
  then prefill 512 'GPU timeout: a kernel ran too long' (11-28: 314.24 ms).
- Fresh host: 512 312.68 / 2048 1301.98 ms (nominal). f16.mx_staged_max_rows=128: 512 356.51 (slower: keep 1024).
- Same host after 3B q8 -> q4: 313.80 ms; host memory flat (footprint 60 MB, gpu 153 MB, available 6084 MB, pressure
  normal) -> no per-model leak. Research: MLX issue 3803 (page-in stretching a command buffer past the watchdog),
  Apple MTLCommandBufferError.timeout docs. Cooled full re-record running.
