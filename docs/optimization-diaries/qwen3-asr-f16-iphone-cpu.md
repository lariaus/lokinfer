# Qwen3-ASR-1.7B, f16, iPhone CPU (iPhone 18 Pro Max, A19 Pro, SME2)

Current state (2026-11-13): prefill GEMMs `f16.cpu_gemm rows<=120:sme; *:sgemm` (our SME2 panel kernel at small row
counts, Accelerate f16 -> f32 + cblas_sgemm above). Prefill 2 / 5 / 10 / 30 / 60 / 111 / 300 s = 211 / 308 / 453 /
901 / 1729 / 4310 / 15216 ms (2026-11-12), ahead of llama.cpp (482 / 1218 / 22724 at 10 / 30 / 300 s). CPU work is
the lowest priority (guide).

## 2026-11-11 · Accelerate sgemm vs our SME2 kernel · kept (rule)
- Result (whole model): SME2 wins prefill 2 / 5 s (sgemm +58 / +18 %), sgemm wins 10 / 30 s (-10.5 / -23.6 %);
  BNNS on iOS 3x slower. Refs: I4.8, docs/impl-notes/research-iphone-cpu-f16-gemm.md.

## 2026-11-13 · pre-packed weights for the SME2 kernel (drop the in-loop zips) · bounded, not built
- Idea: the research report blamed the in-loop svzip1/svzip2 + strided row loads for SME2 losing at >= 149 rows.
- Method: timing-only build without the zips (wrong results; verified live on the phone: 2 GEMM tests fail with it),
  `prof-lokinfer autotune model:qwen3asr_prefill -d iphone-cpu` prefill 30 s, sme vs sgemm, 3 rounds.
- Result: SME2 1542 ms without zips vs 1514 ms with (sgemm 1079-1183 ms): the zips cost nothing measurable.
- Decision: pre-packing cannot close the 30-45 % gap; the gap is in Accelerate's own blocking / multi-core use (not
  investigated). Kernel restored, redeployed, iPhone CPU GEMM tests 57 passed. Refs: I4.9.
- Retry only if: a different SME2 kernel structure (tile shape, multi-cluster use) is on the table.
