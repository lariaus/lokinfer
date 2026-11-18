# Llama 3 f16 on the iPhone GPU (Llama-3.2-1B-Instruct, iPhone 18 Pro Max)

Current state (2026-11-17): the 1B graph is the Mac's opt graph with the iPhone runtime settings of
`models/llama3/runtime_options.json` ("iphone-gpu"): few-row MMA GEMM at 2-16 rows, the thin tensor-API GEMM at 17-128
rows (now without the K split, `f16.gemm_thin_tile`), tensor-op tiles above, MPS from 1024 rows, certified LM head for
decode. Prefill 512 / 2048 run their GEMMs at the in-model compute peak (~9.0-9.4 TF/s, prof-lokinfer); prefill 128 is
GEMM-bound at 17-128 rows. Earlier iPhone entries (2026-11-15/16) are in `llama3-f16-mac-gpu.md`.

## 2026-11-17 · thin GEMM block / K split at 17-128 rows (f16.gemm_thin_tile) · kept (32x32_ks1)
- Idea: Core AI's one-call prefill re-time (L6a) put it ahead at prefill 128 (33.46 vs our 39.0 ms). Profile
  (prof-runs/20261117-095637-...prefill_128): GEMMs 34.3 of 39 ms at 6.0-7.5 TF/s vs ~9 TF/s at 512 rows; LM head
  5.1 ms at bandwidth. MLX's thin NAX kernel (matmul.cpp: thin for M <= 64 only, ks = 4 / sn) is what we run (MLX
  takes 128x128x512 4x4-simdgroup tiles at 128 rows on phones). Hypotheses: (a) a bigger block per simdgroup (fewer A
  / B re-reads), (b) a smaller K split (more threadgroups resident).
- Built: `lk_f16t_gemm_thin_nt<KS, OUTF, TSM, TSN>` (f16_tensor.metal; per-simdgroup block TSM x TSN, instantiations
  64x32 / 32x64 ks4 + ks2, 64x64 ks2, 32x32 ks1 / ks2 / ks4) + `f16.gemm_thin_tile` (a tune rule on rows,
  `<TSM>x<TSN>_ks<KS>`). nk kernel tests on the phone: every variant, plain + split SwiGLU at 44 / 150 rows: 672 passed.
- Method: `prof-lokinfer tune llama3_1b_prefill -d iphone-gpu -c "prefill 128"`, pairs alternating (A = incumbent),
  4 rounds x 20 calls. (A 7-variant grid killed LokiHost: 7 loaded 1B models; run pairs only on the phone.)
- Result (e2e ms, A vs B): 32x32_ks4 39.24 vs 64x32_ks4 47.68; 39.35 vs 32x64_ks4 41.05; 40.51 vs 64x64_ks2 84.96;
  39.37 vs **32x32_ks2 34.24**; 32x32_ks2 34.76 vs 64x32_ks2 44.04; 34.07 vs 32x64_ks2 38.10; 32x32_ks2 33.89 vs
  **32x32_ks1 32.83**. Bigger blocks lose (register pressure / fewer threadgroups); fewer simdgroups per threadgroup win:
  the phone's GPU keeps more 32-thread threadgroups resident, and the K-split reduction through threadgroup memory goes.
- Bench (bench_llama3_iphone.py --verify short medium --record, thermal nominal; decode with --token-io as before):
  prefill 16 / 128 / 512 / 2048 = 23.33 / **32.44** / 109.69 / 425.04 ms (was 23.33 / 38.89 / 109.22 / 423.92),
  decode C=128 / 1024 / 4096 / 8192 = 19.90 / 20.30 / 21.55 / 23.48 (unchanged). Core AI: 26.15 / 33.46 / 110.70 /
  449.16, decode 26.36. Verify: short identical, medium first difference at token 8, a near-tie (gap 0.0070).
- Decision: `f16.gemm_thin_tile = "*:32x32_ks1"` on iphone-gpu (Llama). The Qwen iPhone settings untouched (retune
  there with the same pairs). Retry the 64-wide blocks only with a different register layout (MLX's UM / UN = 4).
- Refs: L15, docs/impl-notes/llama3-f16-port-plan.md; MLX mlx/backend/metal/matmul.cpp (thin / NAX dispatch),
  kernels/steel/gemm/kernels/steel_gemm_thin_nax.h.

## 2026-11-17 · prefill 512 levers (thin to 512, MPS from 512, 128x128 tile, attention kb / gqa2) · closed, nothing kept
- Idea: Core AI 110.70 vs ours 109-118 ms (a tie). Profile: GEMMs 9.03-9.37 TF/s (SOL 100-104 %), LM head 4.7 ms at
  112 GB/s, attention 2.5 ms (75 % SOL): only attention has headroom.
- Result (prof-lokinfer tune pairs, prefill 512, e2e ms): thin ks1 to 512 rows 110.9 vs 138.5; MPS from 512 rows
  112.0 vs 111.5 (noise); tensor tile 64x128 vs 128x128 111.4 vs 124.7; attn_tensor_kb 32 vs 64 112.9 vs 114.4;
  attn_tensor_gqa2 0 vs 1 113.8 vs 114.7.
- Decision: nothing changed; prefill 512 is compute-bound at the measured peak for both engines (a measurement tie).
  Retry only with a GEMM above ~9.4 TF/s on the phone (no known kernel reaches it) or a cheaper attention.
