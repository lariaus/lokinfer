# Llama 3.1 8B Instruct, f16, Mac GPU: E2E pipeline

Current state (2026-11-29): forward pass ported and tuned (decode 40.3 ms at C = 128, at the bandwidth floor of
38.3-41.3 ms for 14.35-15.01 GB read per token at 364-375 GB/s; prefill 553-658 tok/s). The E2E pipeline is being
built (todo L, plan docs/impl-notes/llama3-e2e-plan.md); no E2E measurement yet.

Known levers to try (from the 2026-11-29 research pass; details doc "Generation Loop" §8.3, forward-pass and KV
sections): pipelined loop (expected < 1 % here), fused RoPE + KV-write decode attention in the f16 graph, no LM head on
non-final prefill chunks, no KV zero-fill, small-T key-split attention for warm turns, commit granularity under
pipelining, block-not-spin waits.
