# lokinfer-server S6: the target model (Gemma 4 26B-A4B-it QAT Q4_0) and pi end to end

Plan: the main session's S6 brief (after lokinfer-server-s5.md): the Gemma 4 tool-call parser checked against the
template and the other servers, decode_b2 for the 26B, the S4 correctness gates on it, a real pi coding session on it,
then the perf comparison with llama-server (b13039) and mlx_lm.server on the same Q4_0 weights, single client and 2
concurrent clients, pi-like and long prompts. Target: #1 on every cell.

## Decisions (main session, reversible)

- Context 32k for pi (`--ctx-size 32768`): 5 global layers x 20 KiB per token + the sliding ring (2048 rows) per slot,
  next to 14.6 GB of weights.
- Thinking off by default (the template's default: the generation prompt prefills an empty thought block), honored
  through `chat_template_kwargs` (`{"enable_thinking": true}`: the thoughts come back as `reasoning_content`).

## Decisions taken here (reversible)

- No request seed: a fresh seed per request (llama-server's default seed -1, the OpenAI API's behavior). The folder's
  fixed seed made every identical request identical: pi re-sending a context got the same sampled reply, and a
  sampled path that ended a turn early repeated on every retry.
- The comparison runs every engine with thinking off (`chat_template_kwargs {"enable_thinking": false}`):
  llama-server renders Gemma 4 with thinking on by default (`<|think|>` in the system turn), lokinfer-server and the
  template default to off.
- mlx_lm.server runs with the Gemma 4 MoE routers in mlx-lm's own convention (f16 router, 8-bit router.proj:
  `bench/server/mlx_server_launch.py`), as the E2E runner's MLX worker does; the Q4_0 MLX folder keeps the
  checkpoint's f32 routers, which promote MLX's residual stream to f32 (decode 41 vs 14.8 ms).
- decode_b2 on the 26B is not batch-invariant (see below); the gate checks that concurrent streams complete and stay
  equal for at least their first 16 tokens, not that they equal the request alone (the 1B keeps the strict check).

## Step 1: the Gemma 4 tool-call parser

Checked against the template (HF google/gemma-4-26B-A4B-it @ 4d7ae49, `chat_template.jinja`), llama.cpp
(`common/parsers/gemma4.cpp`, `chat-peg-parser.cpp` gemma4 mapper), mlx-lm (`tool_parsers/gemma4.py`) and vLLM
(`vllm/parser/gemma4.py`, `tool_parsers/gemma4_utils.py`). The S2 parser already covered: `<|tool_call>call:NAME{...}
<tool_call|>` with the argument syntax translated to JSON on the fly (bare / `<|"|>` / quoted keys, `<|"|>` strings
without escapes, numbers, booleans, null, nested objects and lists, bare words as strings), parallel calls, a call
from inside an unclosed thought (llama.cpp #32231, vLLM, mlx-lm all treat `<|tool_call>` as the end of the thought),
the stop set {`<eos>`, `<turn|>`, `<|tool_response>`} (generation_config.json; llama.cpp's EOG set), a prompt ending
inside an open thought starting in reasoning. Added (S6.1):

- A call whose arguments closed but whose `<tool_call|>` never came (the turn ended on `<turn|>` / `<eos>`, which some
  checkpoints emit instead) is complete (vLLM `gemma4_utils`).
- `<|tool_call>:NAME{` (no `call`) is accepted (vLLM: "some checkpoints emit" it).
- A reasoning label prefix still held when generation ends is dropped: the 26B sometimes ends its turn right after
  `<|channel>thought`, which used to come back as reasoning text "thought".

Gate (real model): `test_tool_call_round_trip`: non-streamed call (finish `tool_calls`, name, JSON arguments), the
same call streamed whole (held until closed, S3 Option B: the id + name delta then the complete arguments, back to
back), the tool result rendered back (`response:get_weather{value:...}`) and answered in text ("The current weather in
Paris is 21°C.").

Known model-side pitfalls left to the model (no grammar here): keys out of the template's alphabetical order
(llama.cpp #35022 drops arguments with its schema grammar; our translator keeps the model's order), JSON-quoted values
(llama.cpp #32561 loops; our translator copies JSON strings / objects).

## Step 2: decode_b2 on the 26B

`models/gemma4moe/model.py` `build_decode_batch`: the decode graph's ops on 2 rows (the Q4_0 projections as a few-row
GEMM, the MoE block with its fused dense MLP on both rows, the experts of each row), the attention per row on its own
caches (the T = 1 fused kernel, ring for the sliding layers), the LM head per row (`lm_head_last` on that row: the
same f32 logits, softcap and argmax as the 1-row graph). Exported as `decode_b2.gpu` (`BATCH_DECODE` in
`models/gemma4moe/export_text.py`); the pipeline now loads `decode_b<N>` next to ring groups (state groups still
refused). The 1B keeps its own `BATCH_DECODE = {"1b": (2,)}` in models/llama3/export_text.py (unchanged).

- Not batch-invariant: the few-row Q4_0 GEMM and the T = 2 MoE grids sum in another order than the 1-row GEMV
  (`runGemmQ8NoRes`: m = 1 -> GEMV, m >= 2 -> the few-row kernel). A greedy stream can split from the same request
  alone at a near-tie (seen at token 44 of 256 on one prompt; identical on others). One GEMV per row for the
  projections did not restore it (the MoE grids differ too) and was slower: dropped.
- Speed (batch probe, 256 tokens, 2 prompts): single TPOT 8.4-8.6 ms; 2 concurrent streams 15.8-17.0 ms each, i.e.
  a batched round costs ~1.9-2x a single step: on this MoE (8 of 128 experts per token, 2 rows read mostly different
  experts) and with the per-row head (2 x 0.4 GB), the shared reads are a small part. See the perf section.

Also: `Session::copyPrefixFrom` copies ring groups (the rows of positions max(0, n - rows) .. n - 1, when the source
still holds what continuing at n reads: `ringReusablePrefix` on the source), so a second agent with the same system
prompt starts from the first one's rows on the 26B too (gate `test_shared_system_prompt_copied_into_a_free_slot`).

## Step 3: correctness gates (tests/python/test_server_real_model.py, LK_SERVER_REAL_MODEL=gemma-4-26b-a4b-it-qat-q4_0)

14 / 14 pass (and 12 / 12 + 1 skip on the 1B): prompt ids = the in-process pipeline = the E2E goldens (chat-short,
balanced, multiturn-warm); greedy output ids through HTTP = the pipeline; stream = non-stream; warm turn = cold with
the prefix reused (up to Gemma's 4-id generation-prompt tail: the prefilled empty thought block is not part of the
assistant turn in history); the shared system prompt copied into a free slot = the pipeline's in-place reuse;
concurrent streams complete; tool round trip; thinking honored via chat_template_kwargs (1029 chars of reasoning,
answer "No"); cancel frees the slot; pi end to end (read tool, "The secret word is lighthouse.", later turns reuse
the slot's KV).

- The server and the reference worker never hold the model at once (`Exclusive` in the test): two processes with the
  26B's 14.6 GB of GPU-resident weights exceed the GPU working set of a 32 GB Mac; the second one's warm-up then fails
  with a GPU timeout (Metal error 1), reproduced outside the tests.
- Shutdown: the engine drains its slots on the engine thread before it exits (the GPU context's autorelease pool
  belongs to the thread that opened it; draining it from the main thread after the engine thread exited printed
  "autorelease pool page corrupted" at exit).

## Step 4: pi on the 26B (a real coding session)

A scratch git repo (stats.py with a median bug, test_stats.py with 3 tests; `python3 test_stats.py`), pi with its own
tools and system prompt, `--ctx-size 32768`, 2 slots, thinking off. Session 1 (2 prompts, `--continue`): "the tests
fail: run them, find the bug, fix it, run them again", then "add variance(xs) with a test, run the tests". Result:
pi exit 0 both times, 11 turns, every call parsed and executed (bash, read, edit), the median fix + variance + its
test, all 4 tests pass at the end; later turns reused the slot (cached 1409 -> 2637 tokens).

Repeated (prompt 1 alone, fresh repo each time, random seeds): 7 / 8 completed the task (bash ls, run the tests,
read, edit, run the tests: 4-7 turns, 4-8 s each); 1 / 8 ended its turn empty right after reading the file
(`<|channel>thought` then the end of turn: a sampled path at temperature 1). llama-server on the same task: 4 / 4
(thinking on, its default). With the folder's fixed seed this path repeated on every run with the same context
(0 / 8): the reason for the per-request seed above.

## Step 5: perf

`bench/server/concurrency.py --model gemma-4-26b-a4b-it-qat-q4_0` (new `--model` / `--slots`; single-client
scenarios pi1 / long8k1 / long16k1 next to the 2-client ones), 2 rounds, medians, all engines with thinking off,
`ignore_eos`, 128 output tokens per turn, under the GPU lock after a quiet-CPU wait (no process > 80 % for 30 s).
Engines: lokinfer-server (`--slots 2 --ctx-size 20480`), llama-server b13039 on the Q4_K_XL GGUF the fold came from
(`-np 2 -c 40960 -fa on`, f16 KV, its Metal build), mlx_lm.server on the Q4_0 MLX folder with mlx-lm's router
convention. M-series Mac, 32 GB.

| scenario | engine | TTFT cold ms | TTFT warm ms | TPOT ms | tok/s |
|---|---|---|---|---|---|
| pi1 (1 client) | lokinfer-server | **1410** | **305** | **9.8** | **76.0** |
| | llama-server | 1879 | 526 | 14.0 | 51.6 |
| | mlx_lm.server | 1917 | 401 | 16.6 | 45.1 |
| pi2 (2 clients) | lokinfer-server | **1851** | **481** | **18.8** | **82.5** |
| | llama-server | 4530 | 891 | 23.8 | 56.4 |
| | mlx_lm.server | 4858 | 791 | 29.8 | 49.3 |
| long8k1 (1 client) | lokinfer-server | **6335** | **365** | **10.1** | **35.1** |
| | llama-server | 9351 | 737 | 16.3 | 22.7 |
| | mlx_lm.server | 8958 | 464 | 17.9 | 22.8 |
| long8k (2 clients) | lokinfer-server | **12061** | **393** | **23.0** | **30.8** |
| | llama-server | 18950 | 761 | 31.4 | 22.4 |
| | mlx_lm.server | 21196 | 832 | 33.0 | 21.9 |
| long16k1 (1 client) | lokinfer-server | **16393** | **412** | **10.6** | **18.1** |
| | llama-server | 26494 | 885 | 16.3 | 11.2 |
| | mlx_lm.server | 22403 | 463 | 19.8 | 12.3 |
| long16k (2 clients) | lokinfer-server | **25440** | **451** | **24.3** | **17.6** |
| | llama-server | 41597 | 1018 | 33.6 | 11.6 |
| | mlx_lm.server | 45259 | 1003 | 37.9 | 12.5 |

lokinfer-server is #1 on 24 / 24 cells. Versus the fastest other server per cell: TTFT cold 0.41-0.75x, TTFT warm
0.45-0.89x, TPOT 0.62-0.79x, tokens/s 1.38-1.54x.

- Every scenario has its own texts (a seed salt and a "Session <name>." line before the system prompt). The first
  run used the same seeds in every scenario, so on the same server process a 2-client scenario's client 0 found its
  prompt cached by the 1-client scenario before it (and long16k1's document began with long8k's): lokinfer-server and
  mlx_lm.server reused it, which made those cold cells partly warm (pi2 cold 174 ms). Also #1 on 24 / 24 there, but
  that run is not the record.
- In that first run mlx_lm.server ran out of GPU memory on long16k with 2 clients ("Insufficient Memory", its
  generation thread died) with the earlier scenarios' entries still in its prompt cache; with fresh texts it ran.
- 2-client cold TTFT is about 2x the 1-client figure on every engine: the 2 documents prefill one after the other.
- Raw rows: scratch JSONL only (no results page, main session's Q7).

## Open items

- Batched decode costs ~2x a single step on this MoE (TPOT 18.8-24.3 ms with 2 streams vs 9.8-10.6 alone): the
  2-client aggregate tokens/s is only ~9 % above one client on pi (82.5 vs 76.0). Levers not tried: a 2-row LM head (one screen read for both rows, ~1 ms per
  round), the MoE expert union per round (2 rows often share some of the 8 experts), a T = 2 attention kernel.
- decode_b2 is not batch-invariant (Step 2): a concurrent greedy stream can differ from the same request alone.
- The 26B sometimes ends a turn empty right after `<|channel>thought` (1 / 8 pi runs at temperature 1, thinking
  off): model-side; pi then stops with no reply (re-prompting continues).
- Disk: the GGUF (13.3 GB) and the fold (13 GB) had been removed for space and were re-created for this step; the
  exported folder needs the fold only at export time.

## After S6: S7 dropped, branch finalized (2026-12-21)

- **S7 (dropped by the user before any change).** The plan was "optimize the server on the 26B, then compare again":
  first 2-client throughput (a 2-row LM head, the expert union of 2 rows, a T = 2 attention kernel), then, after the
  user's "there won't be 2 clients", single-client TTFT / TPOT, then only the layers Mistral 5 Nano will reuse (server
  path, text front end, sampling / detokenize, runtime host side, Session machinery) with a per-component table vs
  llama-server. The user dropped the phase; no S7 code or measurement was kept. The user guide and the architecture
  doc were written instead (`docs/server.md`, `docs/server-architecture.md`).
- **The empty turn after `<|channel>thought` (open item above), cause.** The Gemma 4 template (lines 381-389 at
  4d7ae49) prefills `<|channel>thought\n<channel|>` in the generation prompt when thinking is off, except right after
  a tool response, where it appends nothing; the model then has to write the empty block itself and sometimes ends the
  turn inside it (S6's failure was right after a `read` tool result). Other servers: llama.cpp renders the template
  unchanged and its Gemma 4 parser puts everything after `<|channel>thought` in reasoning (`content` ""), its only
  mitigation being the opt-in `reasoning_budget_tokens: 0` (forces `<channel|>` when a thought opens:
  `common/reasoning-budget.cpp`); mlx-lm 0.32.2 and vLLM route the text to reasoning too; vLLM issue 66430 measured
  110 / 110 self-written empty blocks after tool responses without an extra template branch, 0 / 110 with one (fix PR
  67597, unmerged); ollama prefills the block for the large models only and reports the empty content (issue 17823).
  Candidate fix (not done): prefill the empty block after tool responses too when thinking is off (26B / 31B; the
  small Gemma 4 models never prefill it) and / or ban id 100 (`<|channel>`) while sampling with thinking off.
- **Sampled decoding (temperature > 0) is not pipelined**: one-token prefill graph per step, the full logits row
  copied to the host, CPU sampling. All S4-S6 benchmarks are greedy (pipelined, argmax on the GPU); pi's default on
  Gemma 4 samples. Unmeasured.
- Raw rows of the S4 pilot E2E runs (dirty-tree versions) were moved out of `perf/e2e-raw/`; they were never records.

## Sources

- Gemma 4 chat template (tool declarations, calls, responses, generation prompt):
  https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/chat_template.jinja
- llama.cpp Gemma 4 parser and EOG set:
  https://github.com/ggml-org/llama.cpp/blob/50283ac0e2d0eb3ff3b7b12cbf24cb46ffad9abb/common/parsers/gemma4.cpp,
  https://github.com/ggml-org/llama.cpp/blob/50283ac0e2d0eb3ff3b7b12cbf24cb46ffad9abb/common/chat-peg-parser.cpp;
  issues #32231 / PR #32232 (call inside an unclosed thought), #35022 (key order), #32561 (JSON-quoted values),
  #21384 (braces inside strings)
- mlx-lm Gemma 4 tool parser:
  https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/tool_parsers/gemma4.py
- vLLM Gemma 4 parser (terminators, `:name{` headers, schema coercion):
  https://github.com/vllm-project/vllm/blob/3b733a57331029e66e2de6255e9164484dd0213c/vllm/parser/gemma4.py
- llama.cpp SWA / hybrid prompt-cache behavior: https://github.com/ggml-org/llama.cpp/issues/21690,
  https://github.com/ggml-org/llama.cpp/issues/24587
- Batched decode: Sarathi-Serve (stall-free batching, token budget): https://arxiv.org/abs/2403.02310
- Empty thought turn: vLLM https://github.com/vllm-project/vllm/issues/66430, ollama
  https://github.com/ollama/ollama/issues/17823, llama.cpp `common/reasoning-budget.cpp` and `common/parsers/gemma4.cpp`
  (https://github.com/ggml-org/llama.cpp/tree/3b72f5d9390999bf31b2484505f71a2c08d704c5/common)
