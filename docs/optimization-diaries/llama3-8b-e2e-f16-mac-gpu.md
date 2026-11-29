# Llama 3.1 8B Instruct, f16, Mac GPU: E2E pipeline

Current state (2026-11-29): forward pass ported and tuned (decode 40.3 ms at C = 128, at the bandwidth floor of
38.3-41.3 ms for 14.35-15.01 GB read per token at 364-375 GB/s; prefill 553-658 tok/s). The E2E pipeline is being
built (todo L, plan docs/impl-notes/llama3-e2e-plan.md); no E2E measurement yet.

Known levers to try (from the 2026-11-29 research pass; details doc "Generation Loop" §8.3, forward-pass and KV
sections): pipelined loop (expected < 1 % here), fused RoPE + KV-write decode attention in the f16 graph, no LM head on
non-final prefill chunks, no KV zero-fill, small-T key-split attention for warm turns, commit granularity under
pipelining, block-not-spin waits.

## 2026-11-29 · no LM head on non-final prefill chunks · kept (bit-identical by construction)
- Idea (KV/prefill research pass): every 2048-token chunk computed and copied back last-row logits that were thrown
  away; prompt-xl (4 chunks) paid 3 extra head passes (8B: ~1 GB read each). New graph variant model.no_head (output =
  the last hidden row, no final norm / head), exported as prefill_kv.gpu, used by the pipeline for non-final chunks.
- Result: 1B E2E tests incl. the 8169-token golden identical (16 passed); timing in the next recorded session.
- Note: Core AI cannot run the 8B f16 on the 32 GB Mac (specialized package ~31-43 GB): the card's baselines are
  llama.cpp and MLX.
