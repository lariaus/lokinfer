# lokinfer-server S5: concurrency on the real model (Llama 3.2 1B Instruct)

Plan: the main session's S5 brief (after lokinfer-server-s4.md): pin the llama-server reference, fix the slot picker,
bench 2 concurrent clients (pi-like multi-turn, long 8k / 16k prompts) with `--slots 2`, profile the server path under
concurrency and fix what is slower than llama-server. Target: the fastest of llama-server / mlx_lm.server on every
cell, server overhead within noise.

## Decisions (main session, reversible)

- Reference pinned: llama-server built from the E2E dashboard's llama.cpp b13039 (`<baselines>/llama.cpp-e2e`,
  `build-server`, Release, static, Metal, `cmake --build --target llama-server`) for every number from S5 on (S4's
  numbers used the llama.cpp-mn5 build, master 3b72f5d).
- Slot picker: a cold request goes to an empty slot, else the least recently used one; a live prefix is never cut
  while a free slot exists; the prefix-similarity match stays for warm requests.
- No server results page / JSON (Q7): the numbers live here and in docs/todo.md.

## Decisions taken here (reversible)

- Warm vs cold: a request is warm on the idle slot with the longest reusable prefix when that prefix is >= 10 % of
  the prompt (llama.cpp's `--slot-prompt-similarity` 0.1) and reaches the slot's last prompt up to its last 4 ids (a
  continuation diverges only in the old generation-prompt tail or later; another conversation sharing a system prompt
  diverges before). A share of the slot's own cache (llama.cpp's `f_keep` 0.5) did not separate them: a 1.6k shared
  system prompt is > 90 % of a first turn.
- Cold with no empty slot: the similar idle slot (reused in place, llama.cpp's rule), else the LRU idle slot.
- Prefix copy (new): a cold request that shares >= 10 % of its prompt with another slot gets those K / V rows copied
  into its target slot (`Session::copyPrefixFrom`, host copies of shared memory: 32 KiB per token on the 1B) instead
  of prefilling them. Two coding agents with one system prompt + tools: the second one's first turn skips the shared
  prefill. llama.cpp re-prefills it (its RAM prompt cache would serve it only after a slot's state was saved there).
- Bench prompts: the pi-like scenario renders the tool schemas into the system prompt text instead of the `tools`
  field: with `tools` the 1B answers with tool calls (held until closed by lokinfer-server, S3 Option B: no
  per-token stream to time) and llama-server refuses `tools` + `ignore_eos` ("EOG tokens cannot be banned when a
  grammar is set").

## What was built

- **Step-wise generation** (`lk::text::Generation`, include/lokinfer/text/pipeline.h): `Session::begin(req)` then
  `step(maxPrefill)` until `done()`, then `finish()`. Each step is one prefill chunk (at most `maxPrefill` ids) or one
  decode step (one committed token; the callbacks run inside). `Session::generate` = begin + steps + finish: the
  same code in the same order as before (the old body split at its yield points), so every existing caller (goldens,
  CLI, E2E worker) runs unchanged.
- **Batched decode** (`decode_b2` graph, `Generation::stepBatch`): the token-io decode step of 2 sessions as one
  forward (models/llama3/model.py `build_decode_batch`): the projections and the MLP on the 2 rows at once (the
  few-row GEMMs), RoPE + KV write + attention per row on its own cache, the certified LM head per row. Each session's
  input token is its previous step's output in its own ring (in-order GPU queue), so batched and single steps mix
  freely while sessions join and leave.
- **Engine scheduler** (src/server/engine.cpp): admission FIFO while an idle slot exists; then rounds of one decode
  step for every decoding slot (one batched forward) followed by one prefill chunk for the oldest prefilling job,
  capped at `prefillChunkWhileDecoding` (512) while others decode (vLLM's decode-first steps with a token budget,
  llama.cpp's `n_ubatch`), the full chunk (2048) when alone.
- **Concurrent bench** `bench/server/concurrency.py` (2 clients, closed loop, per-turn TTFT / TPOT, tokens/s).

## Results (Llama 3.2 1B f16, M-series Mac, 2 slots, 2 concurrent clients)

`bench/server/concurrency.py`, 2 rounds, median of the rounds; references: llama-server b13039 (`-np 2 -c 33792`, the
E2E knobs) and mlx_lm.server (default prompt cache, continuous batching). TTFT cold = turn 1 (both clients at once),
TTFT warm = the later turns, TPOT per stream while the other client is also running, tok/s = both clients' output.
128 output tokens per turn (ignore_eos). Ratio = lokinfer-server / fastest reference on that cell (< 1 is better for
times, > 1 for tok/s).

| scenario | metric | lokinfer-server | llama-server | mlx_lm.server | ratio vs fastest |
|---|---|---|---|---|---|
| pi2 (1.6k shared system + tools, 6 turns) | TTFT cold ms | 421 | 651 | 853 | 0.65 |
| | TTFT warm ms | 55 | 70 | 102 | 0.79 |
| | TPOT ms | 9.2 | 10.4 | 16.7 | 0.89 |
| | tok/s | 200 | 175 | 113 | 1.14 |
| long8k (own 8k doc, 3 turns) | TTFT cold ms | 3027 | 4226 | 4515 | 0.72 |
| | TTFT warm ms | 61 | 80 | 152 | 0.77 |
| | TPOT ms | 11.1 | 12.7 | 19.3 | 0.88 |
| | tok/s | 93 | 75 | 63 | 1.23 |
| long16k (own 16k doc, 3 turns) | TTFT cold ms | 4529 | 6679 | 6367 | 0.71 |
| | TTFT warm ms | 75 | 107 | 224 | 0.70 |
| | TPOT ms | 12.8 | 15.8 | 22.5 | 0.81 |
| | tok/s | 70 | 53 | 50 | 1.31 |

Before S5 (one job at a time, same bench): pi2 warm TTFT 1244 ms, tok/s 118; long16k warm TTFT 1255 ms.

Server overhead under concurrency (LOKINFER_SERVER_TRACE, long scenarios, 3 rounds): a round of 2 batched decode
steps costs 11.05 ms median and the rounds follow each other every 11.06 ms (scheduler + streaming < 0.1 ms per
round); the clients' TPOT (9.9-13.1 ms) is that round. A single decode step alone: 7.8 ms. A cold 8k-16k prefill
alongside a decoding stream: rounds of decode + one 512-id chunk, 180 ms median.

## Open items

- Batched decode costs 1.4x a single step (trace, long contexts: 11.1 ms vs 7.8 ms; 1.6k prompts: 9.1 vs 7.6) where
  weight bandwidth alone predicts ~1.1x: the 2-row few-row GEMMs and the per-row attention / head are the lever
  (a kernel item for the main loop, not a server one).
- Prefill / decode interference: while one client cold-prefills 8k-16k tokens, the other client's stream pays one
  512-id chunk per token (dec + chunk round 180 ms median). llama-server pays the same on its cold turn (TPOT 33-51 ms
  on that turn vs 23-54 ms for lokinfer-server). A fused mixed batch (decode rows + a prefill chunk in one forward,
  Sarathi-Serve's stall-free batching) or a time budget for the chunk (largest chunk under a TBT target) would cut it;
  not needed to lead today, left open.
- decode_b2 is exported only for the 1B (`BATCH_DECODE` in models/llama3/export_text.py); a model folder exported
  without it runs the slots one decode step after the other (still correct, slower per round).
- Batched and single steps are not bit-identical in general (a 2-row GEMM may round differently from 1 row); the
  greedy streams matched single streams on the gate prompts and over 256 tokens in the probe, and the real-model gate
  checks this (`test_concurrent_greedy_streams_equal_single_streams`).
- Tool calls still stream as one held event (S3 Option B); pi2 therefore renders the tool schemas as text.
- Measurement hygiene: GPU / CPU jobs outside the lock (another agent's ASR and audio scripts) doubled TPOT in some
  rounds (24 ms on warm turns that run 10-13 ms on a quiet Mac); the numbers below were taken after waiting for a quiet CPU.

## Sources

- llama.cpp server slot choice (`server_slot_sched::select`: similarity = LCP / new prompt length vs
  `slot_prompt_similarity` 0.1, empty then LRU fallback, `f_keep` < 0.5 saves the slot to the RAM prompt cache) and
  batching (`update_slots`: decode tokens first, then prompt chunks up to `n_batch`; `n_ubatch` 512):
  https://github.com/ggml-org/llama.cpp/blob/5e6424ef90123734b8e31f952c86c5ff0b709900/tools/server/server-slot-sched.cpp,
  https://github.com/ggml-org/llama.cpp/blob/5e6424ef90123734b8e31f952c86c5ff0b709900/tools/server/server-context.cpp,
  https://github.com/ggml-org/llama.cpp/blob/5e6424ef90123734b8e31f952c86c5ff0b709900/common/common.h
- vLLM v1 scheduler (running requests first, prefill chunks fill the leftover `max_num_batched_tokens`,
  `long_prefill_token_threshold`):
  https://github.com/vllm-project/vllm/blob/628f5ce85be7dcb296b5d41c1b665ebff0ddea93/vllm/v1/core/sched/scheduler.py,
  https://github.com/vllm-project/vllm/blob/628f5ce85be7dcb296b5d41c1b665ebff0ddea93/vllm/config/scheduler.py
- SGLang chunked prefill / mixed chunk / LPM:
  https://github.com/sgl-project/sglang/blob/9ed41a9605e56c33736c410c3693967162b3defd/python/sglang/srt/managers/scheduler.py,
  bench_serving `generated-shared-prefix`: https://docs.sglang.io/developer_guide/bench_serving.html
- mlx_lm.server continuous batching (`BatchGenerator`: a decode forward for all sequences, then prefill steps of up to
  2048 tokens; batching off for seeds / draft models / kv-bits) and its trie prompt cache:
  https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/server.py,
  https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/generate.py,
  https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/cache.py
