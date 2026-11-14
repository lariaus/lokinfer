# Kernel: 12-bit weight GEMV / GEMM / unpack (`lk_f16o_*_w12_*`, kernels/gpu/f16_fused.metal)

Current state (2026-11-13): lossless 12-bit planes (`hi` u8[N, K], `lo` u8[N, K/2]) + exact per-row corrections
(docs/kernels/gemm.md "12-bit weights"). Decode GEMVs 4x2 shape (simdgroups x columns); Mac GEMVs 253-312 GB/s on the
small matrices, LM head 374 GB/s; bare GEMV 4.1 us + bytes / 392 GB/s (serial; I4.35). Prefill: direct GEMM <= 50 rows (Mac), tensor-op
33-112 (iPhone), else unpack to f16 scratch + steel GEMM.

## 2026-11-10 / 11 · GEMV shape per op · kept 4x2
- Result (Mac C = 480): 8x2 +1.1 %, 16x2 +2.6 %, 4x4 +6.1 %, 8x4 +7.6 %. The qkv gap is latency, not shape (I3.3).

## 2026-11-11 · rmsnorm sums of squares from the producing GEMV (`f16.rms_ss`) · opt-in, off
- Result: mode 1 +0.6 to +1 % (fence + atomic cost what the dispatch saved), mode 2 +2.4-4.5 % (I3.7).

## 2026-11-12 · int32 offsets in the GEMV hot loop · kept
- Result: -2-3 % instructions in all 48 variants; decode C = 480 -1.4 / -0.8 / -0.1 % e2e (I4.21).

## 2026-11-12 / 13 · register prefetch in the direct GEMM (MLX staged schedule) · reverted
- Result: layer workload looked like a win up to 200 rows; in-model prefill 2 s +3-7 %, path to 150 rows +7.3 /
  +14.6 % (I4.24).

## 2026-11-13 · fixed cost per short GEMV (Mac) · analysis, not pursued (WRONG estimate: see the I4.35 entry below)
- Fit: SwiGLU GEMV 37.7 MB in 121 us, LM head 467 MB in 1269 us -> ~20 us + bytes / 374 GB/s; 112 GEMVs per step =
  ~1.9 ms = most of the decode gap. Barrier drain is only ~1 us (P5). No Metal equivalent of CUDA programmatic
  dependent launch; the safe emulation (SLC prefetch) lost. Retry only with a persistent / megakernel design.

## 2026-11-13 · merged single plane (32 hi + 16 lo bytes per 32 weights) in the Mac direct GEMM · reverted
- Idea: research-dequant-gemm-prefill.md #1: one stream, half the distinct cache lines -> relieve the load limit.
- Method: MG template variant of LkoW12LoaderB (identical vector loads, one stream), standalone Swift harness timing
  the real `lk_f16o_gemm_w12_*_ca` vs `_ca_mg` kernels from one metallib, A B x8 per case (scratch mg/mgbench.swift);
  random data, timing only (merged-variant outputs not checked).
- Result: 36 cases (qkv / gate|up / down x 16-401 rows x 32x32x64 / 64x32x64): 0 to +1.5 %, two -1.4 / -2.1 % points
  (noise). E.g. gate|up M = 50 0.572 vs 0.577 ms, down M = 401 1.581 vs 1.583.
- Decision: no gain -> reverted, format unchanged. The load limit is not the two streams (cache lines / L1).
  Retry only with fewer instructions per weight (shift-light unpack, #5) or a different tile structure.

## Open
- Shift-light unpack (research-dequant-gemm-prefill.md #5).

## 2026-11-13 · fixed cost per GEMV, measured (I4.35) · corrects the analysis entry above
- Method: Swift microbench of `lk_f16o_gemv_w12_4x2` (K = 2048, N = 1024-49152, distinct weight copies >= 256 MB per
  run), serial vs concurrent compute encoder, 7 rounds (scratch mg/gemvfixed.swift).
- Result: serial 14.0 / 21.5 / 38.0 / 67.4 / 98.2 / 192.5 / 392.4 us, concurrent 8.0 / 16.3 / 30.4 / 60.8 / 91.1 /
  185.5 / 388.3 us; fits 4.1 us + bytes / 392 GB/s vs ~0 + bytes / 390 GB/s: ~5-7 us per dependent dispatch.
- Decision: the "~20 us per GEMV" two-point fit was wrong; the in-model excess is the ops' extra dispatches (rmsnorm)
  and prologues, already attacked by I3.7 (lost). No Metal mechanism overlaps dependent dispatches. Closed.

## 2026-11-13 · 12-bit weights made opt-in (user decision) · default back to f16 [K, N]
- User: "disable them for now and put them behind an option". build_generate's default is "kn" on every device;
  `lm_weights="w12"` or `LOKINFER_QWEN_W12=1` re-enables. What 12-bit gave: decode Mac −15 %, iPhone 33.3 -> 26.7 ms
  (−19.9 %); e2e Mac −6.5..−12.6 %, iPhone −17 / −20 %; prefill +5-20 % Mac / +26-56 % iPhone; LM 2.8 -> 2.0 GB.
  Details: docs/models/qwen3-asr.md "12-bit weights (opt-in)".

