# Qwen3.8 27B UD-Q5_K_M, Mac GPU: E2E pipeline

Goal (user, 2026-12-19): working correctly E2E with every test passing; little optimization ("ok to be slower than the
references for now"). Forward pass: docs/models/qwen38.md and its port plan.

## 2026-12-19 · first E2E run · recurrent state without rewind
- New in the generic pipeline: `kv_groups` of `"kind": "state"` (the Gated DeltaNet conv ring and the f32 recurrent
  state) and one state snapshot at the end of the prompt's last `<|im_start|>assistant\n`. Reuse = exact continuation
  or snapshot restore, else start over (llama.cpp context checkpoints, vLLM's prefix checkpoints for hybrid models).
- Folder: weights referenced in the fold (31 MB folder, 55 GiB referenced across three graphs: one mapping per file).
- First greedy run identical to the 65-token reference: TTFT 279 ms for 23 tokens, decode 17.9 tok/s (TPOT 55.9 ms).
  A 2104-token prompt prefills in ~13.7 s, the forward pass's own speed (13.5 s for 2048 rows): no host gap to chase,
  so no E2E profile was needed for easy wins.
- Snapshot cost: ~150 MB host memcpy after the chunk that ends at the assistant header (unified memory). Not measured
  as a separate line yet; a GPU blit on the queue would remove the host sync if it ever shows in TTFT.

## 2026-12-19 · baselines for the recorded session
- llama.cpp: the same GGUF file (worker config entry). Hybrid models refuse a partial `seq_rm`, so the worker's warm
  path falls back to cold (already handled).
- MLX: the local mlx-lm copy is a requantization with the GGUF's per-tensor bit widths (affine, group 32), not the same
  weights. Not recorded (3 engines need 3 rounds: ~55 min against a ~30 min budget). The MLX worker was still fixed
  for hybrids: `trim_prompt_cache` silently does nothing on an `ArraysCache`, which would have continued from a
  polluted state; a cache that cannot trim now runs cold.

## 2026-12-19 · recorded session (lokinfer + llama.cpp, 2 rounds) · machine state
- During round 1 the GPU ran at 598 MHz while 100 % active (`prof-lokinfer power -- sleep 15`, passive sample next to
  the session; max ~1398 MHz): lokinfer chat-short TPOT 82.5 ms vs 55.9 ms standalone. Both engines run under the
  same state; recorded, not gated (docs/benchmarking.md).
- Result (session 2026-12-19T14-53-12, 2434 s, recorded): lokinfer #1 on 6 / 6 vs llama.cpp b13039 on the same GGUF.
  TTFT ratio (ours / llama.cpp) 0.64-0.95, TPOT 0.56-0.65: chat-short 1198 / 1365 ms TTFT, 80.8 / 123.8 ms TPOT;
  prompt-xl (8192 tokens) 68.2 / 105.8 s; multi-turn warm 790 / 829 ms (both reuse the cached history: an exact
  continuation for both engines with thinking off). Absolute numbers are at the reduced GPU clock above (lokinfer TPOT
  80-100 ms here vs 56 ms standalone).
- Easy levers left (not taken: the goal was correctness): prefill (~150 tok/s at full clock: the 128-row K-quant GEMMs
  and the GDN prefill scan), the snapshot copy as a GPU blit.
