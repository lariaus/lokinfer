# lokinfer-server S4: a real model (Llama 3.2 1B Instruct)

Plan: docs/impl-notes/lokinfer-serve-research.md section 10 "S4". S2 built the server on a mock model
(lokinfer-server-s2.md), S3 optimized the server path (lokinfer-server-s3.md). S4 puts lokinfer's C++ text pipeline
behind it, adds Llama 3's JSON tool calls, checks correctness against lokinfer's own pipeline and measures the server
through HTTP against llama-server and mlx_lm.server on the same weights.

## Decisions (main session, reversible)

- Truncated tool calls: keep Option B (hold a call until it is closed; a call cut off by `max_tokens` is dropped,
  finish `length`).
- mlx-lm is a permanent baseline install in its own venv outside the repo: `<baselines>/mlx-lm-venv` (mlx-lm 0.32.2,
  mlx 0.33.0); never in the repo's `.venv`.
- S4 model: Llama 3.2 1B Instruct, f16 (the format of the E2E Llama 1B entry), re-exported with
  `models/llama3/export_text.py 1b` (HF revision 9213176726f5, fold on the CPU, graph build under the GPU lock).

## What was built

- **`lk::server::loadTextModel`** (include/lokinfer/server/text_engine.h, src/server/text_engine.cpp): the engine's
  `Model` over `lk::text::TextModel`, one `lk::text::Session` (its own KV) per slot.
  - Prompt ids: the pipeline's own `TextModel::renderIds` (template + tokenizer, tools in `kwargs["tools"]`).
  - Prefix reuse: the new `Session::reusablePrefix(ids)` (the same LCP / ring / state rules as `generate`, without
    running anything), so the slot picker sees what the session would reuse.
  - Load options and chat sampling defaults: the folder's `e2e_options.json` resolved by `E2EConfig("mac-gpu",
    "chat")`, as `lokinfer-decode` / `lokinfer-chat` resolve them (ctx 8448 for the 1B); request fields override.
  - Output format: the manifest's `"tool_format"` (new key, written by the export scripts: llama3 -> `llama3_json`,
    gemma4 / gemma4moe -> `gemma4`) and `"reasoning"` markers.
- **`lokinfer-server --model DIR|ID`** (+ `--ctx-size`, `--tool-format`); `--mock` stays.
- **`llama3_json` tool calls** (OutputParser): Llama 3.1 / 3.2 write a call as the whole reply, `{"name": ..,
  "parameters": {..}}`, optionally after `<|python_tag|>`; there is no close marker. A reply whose first non-whitespace
  text is `{` (or that reaches `<|python_tag|>`) is held and decided at the end: if every object is a call they become
  tool calls (several separated by `;` / whitespace, `arguments` accepted for `parameters`, stringified arguments
  decoded, the `{"type": "function", "function": {..}}` wrapper accepted), otherwise the reply is content; text after
  the calls is content (llama.cpp keeps it); an unbalanced trailing object counts as truncated (dropped, Option B).
  The server parses `llama3_json` only when the request has tools: a JSON answer to a plain question stays content.
- **`chat_template_kwargs`**: every key reaches the template, like llama.cpp's server (S2 had an allow-list, which
  dropped `date_string`: the template then used today's date and the prompt ids differed from the goldens). The
  variables the server sets (`messages`, `tools`, `add_generation_prompt`, `bos_token`, `eos_token`) are refused (400).
- **Servers in the E2E runner**: `bench/e2e/run.py` engines `http-lokinfer`, `http-llama`, `http-mlx`, `http-mlx-warm`
  (all `workers/openai_http_worker.py`; launch argv per model in `<engine>.knobs.json` with `{port}` / `{root}` /
  `{baselines}` placeholders). The runner's identical-ids gate, warm-up, alternated rounds and cool-downs apply to the
  servers too (mlx_lm.server exposes no prompt ids: gate skipped for it). Server rows are never recorded with
  `--record` next to the in-process rows.

## Correctness gates (tests/python/test_server_real_model.py, opt-in, under the GPU lock)

Run: `LK_SERVER_REAL_MODEL=llama-3.2-1b-instruct LOKINFER_PI_BIN=<pi> scripts/lk-lock /tmp/lokinfer-bigmodel.lock
python -m pytest -p no:cacheprovider tests/python/test_server_real_model.py`. The reference is the in-process C++
pipeline through the E2E worker protocol (`bench/e2e/workers/lokinfer_worker.py`, the same code path `lokinfer-decode`
and the E2E dashboard use). 2026-12-21, Llama 3.2 1B f16, M2 Max: **11 / 11 pass** (132 s, of which pi ~110 s).

| gate | how | result |
|---|---|---|
| prompt ids | `/lk/ids` == pipeline `render_ids` == scenario goldens (chat-short, balanced, multiturn-warm) | equal (3 / 3) |
| greedy output ids | 48 tokens, `ignore_eos`, `cache_prompt: false`, `lk_return_ids` vs the pipeline's `output_ids` | equal (3 / 3), text equal, `prompt_tokens` = golden length |
| stream == non-stream | same greedy request both ways | content, finish, completion tokens equal |
| warm == cold | turn 2 after turn 1 on the same `user` slot vs a cold pipeline run of turn 2 | output ids equal; `cached_tokens` >= turn 1's prompt - 1 |
| tool round trip | `get_weather` tool, "weather in Paris" | non-stream: finish `tool_calls`, `get_weather({"city":"Paris"})`; stream: same name and arguments arrive whole (Option B); the tool result (role `tool` -> template `ipython`) renders and the turn completes (the 1B calls the tool again: finish `tool_calls`) |
| no tools -> no parsing | "reply with exactly this JSON: {name, parameters}" without tools | finish not `tool_calls` |
| cancel | hang up after 8 chunks of a 4000-token stream | `running` 0, `cancelled` +1, next request served at once |

## pi end to end on the real model

pi 0.73.1 (`--mode json`, its full-OpenAI defaults: developer role, strict tools, `max_completion_tokens`,
`reasoning_effort`; its own system prompt and 4 tools: ~1.6k prompt tokens), task "Use the read tool to read
notes.txt, then tell me the secret word." Result (protocol): pi exited 0, no error message on any turn; turn 1 called
`read({"path": "notes.txt", "offset": "1", "limit": "2000"})`, pi executed it and the result reached the prompt (each
later turn prefilled ~20 tokens: the ipython header + "The secret word is lighthouse."). The greedy 1B then called
`read` again on every turn (Llama 3.2's tool system prompt pushes "respond with a function call"; numbers as strings,
which pi's tools accept) until the 8448-token context ended the 140th turn with finish `length`. Every turn after the
first reused the slot's KV: `cacheRead` grew 24 -> 8405 while `input` stayed ~20 tokens per turn. Answer quality is the
1B's; the transport, tool-call parsing, tool-result rendering and prefix reuse all worked for 140 turns.

## Perf through HTTP vs llama-server and mlx_lm.server

**What was compared.** Llama 3.2 1B Instruct, f16 weights everywhere, from the same HF revision (9213176726f5):
lokinfer's blobs; the F16 GGUF (converted by llama.cpp's `convert_hf_to_gguf.py`, bit-identical to lokinfer's f16
blobs, checked 2026-11-29); the f16 MLX folder. Greedy, `ignore_eos` (mlx: a -1e9 logit bias on the 3 stop ids),
f16 KV, context 8448 for all. Engines:
- `lokinfer`: the C++ pipeline in process (the E2E dashboard engine; no HTTP);
- `http-lokinfer`: lokinfer-server (this branch), `--slots 1`;
- `http-llama`: llama-server, llama.cpp master 3b72f5d (the llama.cpp-mn5 build: the only llama-server build in the
  baselines; the E2E dashboard's in-process llama.cpp worker is pinned to b13039), `-ngl 999 -fa on -ctk f16 -ctv f16
  -c 8448 -b 2048 -ub 2048 -t 4 -np 1 --jinja` (the E2E llama.cpp knobs);
- `http-mlx`: mlx_lm.server 0.32.2 / mlx 0.33.0, `--prompt-cache-size 0` (cold); `http-mlx-warm`: default cache.

Client: `bench/e2e/workers/openai_http_worker.py` (stdlib, one kept-alive connection, stamps when the request bytes
are written and when a chunk with content is read), driven by `bench/e2e/run.py --paired` (all engines loaded, each
timed request rotated across engines, short cool-downs). TTFT = request written -> first content chunk read (render,
tokenize, prefill, first token, serialization, socket); TPOT = (last - first content) / (n - 1). Scenarios: the E2E
dashboard's (chat-short 128 -> 256, balanced 1024 -> 512, prompt-long 2048 -> 128 cold; multiturn-warm: prime the
history, then the new turn, 1247 prompt tokens with ~1199 cached).

**Results** (2026-12-21, M-series Mac GPU, 17:46-17:55; run A: 3 cold scenarios x 2 rounds x 2 repeats; run B:
multiturn-warm x 2 rounds x 3 repeats; mean ± sd over the timed requests; no request resent, no row rejected):

| scenario | metric | lokinfer (in process) | http-lokinfer | http-llama | http-mlx | ours / fastest ref |
|---|---|---|---|---|---|---|
| chat-short | TTFT ms | 36.5 ± 1.8 | 43.0 ± 7.8 | 72.8 ± 28.4 | 123.3 ± 43.8 | 0.59 (llama) |
| chat-short | TPOT ms | 7.18 ± 0.55 | 7.21 ± 0.59 | 9.31 ± 1.32 | 9.07 ± 1.69 | 0.79 (mlx) |
| balanced | TTFT ms | 384.1 ± 6.7 | 364.2 ± 16.3 | 419.4 ± 46.1 | 474.0 ± 8.7 | 0.87 (llama) |
| balanced | TPOT ms | 8.67 ± 0.96 | 7.87 ± 0.14 | 10.26 ± 0.44 | 10.91 ± 2.32 | 0.77 (llama) |
| prompt-long | TTFT ms | 748.0 ± 4.7 | 756.3 ± 42.0 | 890.1 ± 16.2 | 878.4 ± 82.8 | 0.86 (mlx) |
| prompt-long | TPOT ms | 8.21 ± 1.22 | 8.38 ± 0.58 | 11.55 ± 0.82 | 11.26 ± 3.26 | 0.74 (mlx) |
| multiturn-warm | TTFT ms | 28.7 ± 7.1 | 32.5 ± 2.3 | 52.8 ± 0.7 | 34.3 ± 2.6 (warm) | 0.95 (mlx-warm) |
| multiturn-warm | TPOT ms | 7.98 ± 0.60 | 8.51 ± 0.49 | 13.50 ± 1.18 | 11.18 ± 2.35 (warm) | 0.76 (mlx-warm) |

Lower is better; the last column is http-lokinfer / the fastest HTTP reference for that cell. lokinfer-server is
fastest of the three servers on all 8 cells (TTFT 0.59-0.95x, TPOT 0.74-0.79x of the fastest reference).

**Server overhead.** Per-token (TPOT http-lokinfer - in process): +0.03, -0.80, +0.17, +0.53 ms: inside the run's
noise (sd 0.5-1.2 ms), i.e. no measurable per-token cost of the HTTP/SSE path. TTFT: the paired run's differences
(+6.5, -20, +8, +3.8 ms) are noise too; a dedicated probe (a throwaway script, alternating server and in-process, 5 each,
same prompts) measured server TTFT == in-process TTFT within 1 ms (chat-short ~31.5 vs ~31 ms, prompt-long ~441 vs
~441 ms) and client TTFT - the server's own `timings.prompt_ms` = 0.5-1 ms (HTTP parse + template render + tokenize +
SSE write + loopback).

**Token sanity.** http-lokinfer's output ids == the in-process pipeline's on every request of both runs. llama-server
diverges at token 132 of balanced (every repeat; f16 near-tie, same as the E2E dashboard's in-process llama.cpp),
identical on the others. mlx_lm.server exposes no ids (gate skipped). Cached tokens on the warm turn: in process
1199, ours 1200 (the slot keeps the whole primed reply; one more token matches), llama-server 1198, mlx-warm 1246 of
1247 (mlx's prompt cache keeps the rendered history including the generated reply, so it prefilled 1 token vs our
47: the warm TTFT cell is not equal work, mlx gets the easier job).

**The duplicate-request bug (found and fixed here).** The first paired runs showed llama-server TTFT bimodal (40 ms
or 2.3-5.3 s) and our server +200-650 ms. Cause: the HTTP worker stopped reading at `data: [DONE]` and left the
chunked terminator unread; on the next request `http.client` sent the bytes, then raised `ResponseNotReady`, and the
worker's retry sent the request again, so each server ran the generation twice (with one slot the timed copy waited
for the duplicate). On the mock server: 19/20 requests resent, 39 server requests for 20 before; 0/20 and 20 after the
fix (drain the body after `[DONE]`, reconnect only on a real `Connection: close`, flag any resend and reject the row).
Regression test: `tests/python/test_server_http_worker.py::test_worker_never_sends_a_request_twice`. All numbers above
are from after the fix; the earlier S4.3 numbers are void.

## Open items

- The 1B loops on tool calls in pi (it calls `read` again instead of answering): model quality, not protocol. A
  larger Llama (3.1 8B) would show a real agent loop; not in S4's scope.
- llama-server build: llama.cpp master 3b72f5d (the only server build in the baselines), not the E2E dashboard's
  pinned b13039. Pin a baseline llama-server build if the server numbers go on a page later.
- mlx_lm.server exposes no token ids, so its output-id gate is skipped; its warm turn prefills 1 token vs our 47 (it
  caches the generated reply); a fair warm comparison needs the same cached length.
- Slot choice for cold requests: with `--slots 2`, an unrelated request may land on a slot holding another
  conversation and evict it; the bench pins `--slots 1`. Revisit the picker (prefer an empty slot unless the reuse
  is large) when concurrency is benchmarked.
- Any earlier number taken with `openai_http_worker.py` over a kept-alive connection (before this fix) may include
  resent requests and should not be reused.
- Gemma-style tool format (Gemma 4 E2B) for a second real-model tool parser: next step after S4.
- Decisions taken by the coordinator (reversible): Option B kept; mlx-lm venv outside the repo; S4 model = Llama 3.2 1B
  Instruct f16; user decision Q7: no server results page or JSON yet (numbers here and in docs/todo.md only).

## Sources

- llama.cpp b6000 `common/chat.cpp` (Llama 3.x tool-call parsing: the reply must start with the JSON object,
  `parameters` only, one call) and `common/chat-parser.cpp`:
  https://raw.githubusercontent.com/ggml-org/llama.cpp/b6000/common/chat.cpp,
  https://raw.githubusercontent.com/ggml-org/llama.cpp/b6000/common/chat-parser.cpp;
  master `common/chat-auto-parser-generator.cpp`.
- vLLM v0.10.1 `llama_tool_parser.py` (`arguments` or `parameters`, optional `<|python_tag|>`, several calls
  separated by `; `): https://raw.githubusercontent.com/vllm-project/vllm/v0.10.1/vllm/entrypoints/openai/tool_parsers/llama_tool_parser.py
- Meta Llama 3.1 / 3.2 prompt formats (JSON tool calls, `<|python_tag|>` + `<|eom_id|>` with `Environment: ipython`,
  tool results in the `ipython` role):
  https://raw.githubusercontent.com/meta-llama/llama-models/main/models/llama3_1/prompt_format.md,
  https://raw.githubusercontent.com/meta-llama/llama-models/main/models/llama3_2/text_prompt_format.md
- llama.cpp server `tools/server/server-common.cpp` (every `chat_template_kwargs` item passed to the template):
  https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/server-common.cpp
- mlx-lm 0.32.2 `server.py` (`logit_bias`, `chat_template_kwargs`, `--prompt-cache-size`) and `models/cache.py`
  (`LRUPromptCache.insert_cache`: size 0 inserts then evicts) in the installed package.
