# Gemma 4 31B QAT Q4_0, Mac GPU: E2E pipeline

Goal (user, 2026-12-19): working correctly E2E with every test passing; little optimization ("ok to be slower than the
references for now"). Forward pass: docs/optimization-diaries/gemma4-31b-q40-mac-gpu.md.

## 2026-12-19 · first E2E run · weights referenced in place
- The model folder references the fold's `.npy` files (`{file, offset, size}`) instead of 16 GB of blobs: folder
  ~10 MB, load 0.7 s warm / 4.1 s cold, phys_footprint 0.26 GiB (file-backed weights are not in the footprint).
- First greedy run identical to the 65-token reference; decode 20.3 tok/s (TPOT 49 ms, floor ~45 ms at 17.3 GB
  per token), prefill ~135 tok/s (23 tokens 332 ms TTFT, 2100 tokens 16 s).

## 2026-12-19 · recorded E2E session · lokinfer #1 on 6 / 6 vs llama.cpp
- Same GGUF, 2 rounds, alternating engines, cool-down before every block. TTFT 0.75-0.97x, TPOT 0.68-0.76x
  (prompt-xl 8192 tokens: 73.1 vs 97.2 s; multi-turn warm 705 vs 729 ms).
- Machine state: the GPU stayed at ~970 MHz while 97 % busy (prof-lokinfer power; bandwidth probe normal, 364 GB/s;
  no thermal warning): TPOT 66-74 ms in the session vs 46-49 ms standalone at 13:13 with the same binary. Both
  engines ran under the same state; noted, not gated (docs/benchmarking.md).
- Easy levers left (not taken: the goal was correctness): prefill throughput (~135 tok/s, attention-heavy at 8192
  tokens: 107 tok/s), the warm turn re-prefilling the previous answer (snapshot at the end of the reply would avoid
  it), MLX as a second reference once disk allows.
