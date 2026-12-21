# lokinfer-serve: research and design (phase S1)

Phase S1 of SRV.1 in docs/todo.md. This is research only: no code was written. Goal: an OpenAI-compatible local
inference server over lokinfer's C++ text pipeline, so the `pi` coding agent (0.73.1) can code on the Mac. The first
target model is Gemma-4-26B-A4B-it QAT Q4_0. The server must be model-agnostic over the C++ text pipeline (Gemma 4,
Qwen3.8, Llama 3 ...), with a tool-call parser per family. It is Mac only. There is no Python-pipeline adapter: MN5
joins once its driver is in C++.

The user's phase plan:
1. this research;
2. a first implementation on a mock model;
3. optimize hard and compare with other servers;
4. a super-small real model (server perf and correctness);
5. optimize;
6. Gemma 4 26B-A4B;
7. optimize.

Testing runs through every phase.

Research date: 2026-12-21. Sources:
- the pi 0.73.1 package as installed (read from its `dist/` JS);
- the llama.cpp master (commit 38551e82), mlx-lm main (bd0c171d), vLLM main and Ollama main sources, read on GitHub;
- docs, issues and PRs cited inline;
- lokinfer's own docs and code;
- a small SSE latency micro-benchmark (cpp-httplib vs axum) run on this M2 Max (section 6.1).

**The user decides the C++ vs Rust question (section 6) before any code.**

---

## 0. Summary

**Findings**
- **What pi needs is small and well defined (section 2).**
  - It needs only `POST /v1/chat/completions`, always with `stream: true`. It never calls `GET /v1/models`.
  - It reads `delta.content`, then reasoning from `reasoning_content` / `reasoning` / `reasoning_text` (the first one
    present), and `tool_calls` deltas keyed by `index`.
  - It maps `finish_reason`, and it reads `usage` (including `prompt_tokens_details.cached_tokens`) from a final chunk
    with `choices: []`.
  - It cancels by closing the TCP connection.
  - A base URL that pi does not recognise (localhost) gets "full OpenAI" defaults. pi then sends the `developer` role,
    `store: false`, `max_completion_tokens`, `strict: false` in tools and `reasoning_effort`. The server must accept
    all of them, or a `compat` block in `~/.pi/agent/models.json` must switch them off.
- **Speed for an agent is decided by prefix reuse, not by the HTTP layer (sections 3 and 4).**
  - pi re-sends the whole conversation every turn. Every fast server (llama-server, mlx-lm, vLLM, SGLang, Ollama's
    MLX runner) keeps the previous KV and prefills only the new suffix.
  - lokinfer's `Session` already does longest-common-prefix (LCP) reuse, with ring-aware rules for Gemma 4's
    sliding-window layers.
- **Gemma 4 26B has one real hazard: a ring restart (section 4.3).**
  - Its 25 sliding layers keep a 2048-row ring (window 1024). The cache can continue only if the first divergence is
    at most ~1025 tokens before the cached end. Otherwise it starts over from position 0.
  - With thinking on, the Gemma template drops the previous tool loop's thoughts as soon as a new user message
    arrives. The divergence then sits at the start of the previous loop, usually far more than 1025 tokens back.
  - Without a fix, every new user message re-prefills the whole conversation: tens of seconds at 30-60k tokens.
  - Fix: a snapshot of the live window (~200 MiB, one GPU blit) at the generation point of every request whose last
    message is a user message. This is llama.cpp's "context checkpoint" idea, adapted to where the Gemma template
    actually diverges.
- **The HTTP/SSE layer costs well under 1% of a 10 ms token in C++ or Rust (section 6).**
  - Measured on this Mac: 62-66 µs p50 and 125-165 µs p99, from token produced to client `read()`, in both
    cpp-httplib and axum.
  - The language difference in that path is under 3 µs (< 0.03% of a token).
  - Every documented case of server overhead mattering (vLLM 33% API-server time, SGLang's Rust gateway) is Python
    plus the GIL at hundreds of concurrent requests. None of them is C++ vs Rust.
- **Tool calling needs a per-family parser working on token ids (section 5).**
  - Gemma 4 calls are made of special tokens: `<|tool_call>call:NAME{k:<|"|>v<|"|>}<tool_call|>`, then a stop on
    `<|tool_response>`.
  - lokinfer's streamed text skips special tokens, so the parser must see ids (or their raw bytes).
  - It belongs in the C++ library (`src/text`), whichever language the HTTP layer uses. The CLIs, the Python
    bindings and the tests can then share it.

**Recommendation (the user decides):** C++ for this repo. Performance is a tie, so the deciding points are friction
and safety, and in this repo they favour C++:
- every LLM-specific piece (template, tokenizer, LCP reuse, reasoning split, stop strings, the new tool parsers) must
  stay in C++ for byte-identity with the references;
- lokinfer already has its own JSON, socket server code and Catch2 + pytest;
- Rust would add only the HTTP/JSON shell, and would cost a C API, a cargo-to-CMake link of a Metal library (the first
  in the repo) and a second debugging surface.

Rust remains a sound choice with equal performance if the user prefers it. Section 6 has the full comparison and an
assessment of the user's hypothesis.

**Naming collision:** `lokinfer-serve` is already the binary of `tools/lokinfer_serve.cpp` (the remote executor that
speaks the LokiHost protocol; CMakeLists.txt line ~353). The new server needs another binary name, or that one must be
renamed (open question Q1). This doc keeps "lokinfer-serve" as the project name.

---

## 1. The workload

- **One user, one Mac** (M2 Max, 32 GB), one model resident, single GPU queue.
- **Usually one generation at a time.** Occasionally two requests overlap, e.g. a pi compaction/summary request, or
  a second pi window.
- **Agent turns are a growing transcript.** Each request is system prompt + tool schemas + the whole history + the new
  user message or tool results. Tool results (file reads, bash output) can be thousands of tokens. Outputs are short
  to medium; a median of ~60 tokens per request is typical for SWE agent traces
  ([modal-labs agentic mix](https://huggingface.co/datasets/modal-labs/autoinference-agentic-mix-v1)).
- **Time per request** = queue wait + parse + render/tokenize the whole conversation + LCP + prefill of the new suffix
  + decode + per-token streaming.
- **Gemma 4 26B on lokinfer today** (docs/models/gemma4-26b.md):
  - decode 9.1-11.1 ms/token (C = 128 to 16384);
  - prefill 2048 tokens in 2.09 s (~1000 tok/s);
  - #1 vs llama.cpp b13039 on all 6 E2E scenarios.
  - So a cold 30k-token prompt is ~30+ s of prefill, and every token that does not need prefilling counts.
- **Context: needs a decision (Q3).** The model folder's `ctx.size` default for mac-gpu is 8448 (sized for the
  dashboard scenarios). pi defaults `contextWindow` to 128000 and compacts near it.
  - KV for Gemma 4 26B: a 400 MiB ring plus 20 KiB/token for the 5 global layers. 64k = 1.25 GiB, 128k = 2.5 GiB per
    session, next to ~14-15 GB of weights.
  - The model's `max_positions` is 262144.
  - Decode at C = 64k+ and prefill at depth have not been measured (only up to C = 16384).

---

## 2. The OpenAI API surface pi needs

Everything in this section was read from pi 0.73.1's installed code.
- Provider: `@mariozechner/pi-ai` `dist/providers/openai-completions.js`. TypeScript source:
  [pi-mono packages/ai/src/providers/openai-completions.ts](https://github.com/badlogic/pi-mono/blob/main/packages/ai/src/providers/openai-completions.ts).
- pi sends requests through the official openai-node SDK 6.26.0.
- Docs: [models.md](https://unpkg.com/@mariozechner/pi-coding-agent@0.73.1/docs/models.md),
  [custom provider](https://pi.dev/docs/latest/custom-provider).

### 2.1 What pi sends

**Endpoint and headers**
- Only `POST {baseUrl}/chat/completions`. `baseUrl` must end in `/v1`.
- `Authorization: Bearer <apiKey>`; any non-empty dummy key works, and the provider needs `apiKey` set.
- The SDK also sends `X-Stainless-*` headers.

**Body fields, with pi's defaults for an unknown host**

| field | sent | notes |
|---|---|---|
| `model` | always | the `id` from models.json |
| `messages` | always | details below |
| `stream` | always `true` | pi never makes a non-streaming request |
| `stream_options.include_usage` | `true` unless `compat.supportsUsageInStreaming: false` | |
| `store` | `false` when `supportsStore` (the default) | ignore it |
| `max_completion_tokens` | default; `max_tokens` with `compat.maxTokensField: "max_tokens"` | value = min(model `maxTokens`, 32000); `maxTokens` defaults to 16384 |
| `temperature`, `top_p` | not sent by the coding agent | the server's model defaults apply (generation_config) |
| `tools` | when tools exist; `tools: []` when there are none but the history has tool calls | `{type: "function", function: {name, description, parameters, strict: false}}` |
| `tool_choice` | not sent by the coding agent | support `auto` / `none` / `required` / named anyway, for other clients |
| `reasoning_effort` | when the model has `reasoning: true` and `thinkingFormat` is `openai` (the default) | level `minimal` / `low` / `medium` / `high` / `xhigh`, or unset when thinking is off |
| `chat_template_kwargs: {enable_thinking, preserve_thinking: true}` | with `thinkingFormat: "qwen-chat-template"` | maps directly onto lokinfer's `template.thinking` and templateKwargs |
| `prompt_cache_key`, `prompt_cache_retention` | only for api.openai.com or with long retention | ignore them |

**Messages**
- **System:** role `developer` when the model has `reasoning: true` and `supportsDeveloperRole` is on; otherwise
  `system`. The content is a plain string.
- **User:** content is always an array of parts:
  - `{type: "text", text}`;
  - `{type: "image_url", image_url: {url: "data:..."}}` only when the model's `input` includes `"image"`, otherwise a
    text placeholder.
  - Consecutive user messages occur (bash output, then the prompt).
- **Assistant:** a string `content`, or `null` when there are only `tool_calls`.
  - `tool_calls: [{id, type: "function", function: {name, arguments: "<JSON string>"}}]`. The arguments are
    re-serialized by pi (`JSON.stringify`), not the raw streamed text.
  - **Reasoning is replayed** under the same key it arrived in (e.g. `reasoning_content`).
  - Aborted or errored turns are dropped from the replay.
- **Tool:** `{role: "tool", tool_call_id, content: "<string>"}`. `name` is added only with `requiresToolResultName`.
  - Images from tool results are re-sent as an extra user message.
  - A tool call without a result gets a synthetic "No result provided" result.

### 2.2 What pi parses

**Framing**
- SSE `data: <json>\n\n` events; `data: [DONE]` ends the stream (a stream that simply ends is also accepted).
- A `data:` payload with an `error` key throws, and the turn ends as an error.

**Fields**
- Only `choices[0]` is read.
- `delta.content` is appended only when it is a non-empty string.
- Reasoning comes from `delta.reasoning_content`, `reasoning` or `reasoning_text` (the first non-empty one). pi
  remembers which key it was and replays thoughts under it.
- `<think>` tags inside `content` are **not** parsed: they become visible text.
- `delta.tool_calls[]` are matched by `index`, then by `id`; a delta with neither starts a new call.
  - `function.arguments` fragments are concatenated and re-parsed with a tolerant partial-JSON parser.
  - Parallel calls are supported.

**`finish_reason`**

| server sends | pi records |
|---|---|
| `stop`, `end`, `null` | stop |
| `length` | length |
| `tool_calls`, `function_call` | tool use |
| anything else | a turn error ("Provider finish_reason: X") |

pi runs the tools whenever the message contains tool calls, whatever the stop reason (except error / aborted).

**`usage`**
- Read from any chunk that has it (normally the final chunk with `choices: []`).
- `cacheRead` = `prompt_tokens_details.cached_tokens`.
- Input = `prompt_tokens` − cached.
- pi's compaction uses it: a turn whose input + cacheRead exceeds `contextWindow` counts as an overflow.

**Errors**
- HTTP status plus `{"error": {"message", "type", "param", "code"}}`; the SDK builds the message `"<status> <message>"`.
- The SDK retries 408 / 409 / 429 / >= 500 twice before the stream starts, and pi's agent retries transient-looking
  errors 3 times (2 / 4 / 8 s). **Each retry re-does the prefill**, so use 5xx / 429 only for errors that really are
  transient.
- **Context overflow** must be a 400 whose message matches one of pi's overflow patterns
  (`AI/utils/overflow.js`), e.g. llama.cpp's "the request exceeds the available context size". pi then compacts
  instead of retrying.

**Timeouts**
- The SDK's 10-minute timeout runs only until response headers arrive. pi's CLI disables undici's 300 s body and
  headers timeouts.
- So **send the 200 and the SSE headers immediately**, before the prefill, and long prefills are safe.

**Cancellation:** Esc aborts the fetch, which closes the TCP connection. There is no cancel request. The server must
notice the disconnect and stop the GPU work.

### 2.3 The OpenAI streaming format to emit

Source: openai-node `resources/chat/completions/completions.ts`.

**Chunks**
- Shape: `{id, object: "chat.completion.chunk", created, model, system_fingerprint?, choices: [{index: 0, delta,
  logprobs: null, finish_reason}], usage?}`.
- `id` and `created` are the same on every chunk. `model` echoes the requested id.

**Order of chunks**
1. The first chunk carries `delta: {role: "assistant", content: ""}`. Send it as soon as the request is accepted, so
   the headers and the first byte go out before the prefill.
2. Content chunks: `delta.content`.
3. Reasoning chunks: `delta.reasoning_content` (llama.cpp's name) and/or `delta.reasoning` (vLLM's and LM Studio's
   newer name). pi accepts either; emit one, configurable.
4. Tool calls:
   - first delta per call: `{index, id: "call_<random>", type: "function", function: {name, arguments: ""}}`;
   - then `{index, function: {arguments: "<fragment>"}}`.
   - `arguments` is always a string of JSON text.
   - A unique `id` and an `index` on every delta are mandatory in practice: pi splits deltas without them into fake
     calls, and `tool_call_id: ""` collides on replay.
5. The final choice chunk: `delta: {}` and `finish_reason` = `stop` / `length` / `tool_calls`.
6. With `include_usage`: one chunk with `choices: []` and `usage: {prompt_tokens, completion_tokens, total_tokens,
   prompt_tokens_details: {cached_tokens}, completion_tokens_details: {reasoning_tokens}}`.
7. Then `data: [DONE]`.

**Errors after streaming started:** `data: {"error": {...}}`, then close.

**Non-streaming** (other clients and tests): `{id, object: "chat.completion", created, model, choices: [{index,
message: {role, content, reasoning_content?, tool_calls?}, finish_reason}], usage}`.

**`GET /v1/models`:** `{object: "list", data: [{id, object: "model", created, owned_by}]}`. pi does not need it, but
other clients and benchmark tools do.

### 2.4 How other local servers expose reasoning

| server | reasoning field | notes |
|---|---|---|
| llama.cpp | `reasoning_content` (`--reasoning-format deepseek`, default `auto`) | [server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) |
| vLLM | `reasoning` ("used to be called `reasoning_content`") | [reasoning outputs](https://docs.vllm.ai/en/latest/features/reasoning_outputs.html) |
| LM Studio | `reasoning` | [changelog](https://lmstudio.ai/docs/app/api-changelog) |
| Ollama `/v1` | `reasoning` | [openai.go](https://github.com/ollama/ollama/blob/main/openai/openai.go) |

### 2.5 Pitfalls checklist (from pi's code)

1. **Accept and ignore unknown fields.** Accept `developer` (map it to `system` when the template has no developer
   role), `store`, `max_completion_tokens`, `strict`, `reasoning_effort` and `stream_options`.
2. **Accept these message shapes:**
   - content as a parts array, flattened to text when the template wants a string;
   - assistant `content: null` with `tool_calls`;
   - extra assistant keys (`reasoning_content`, `reasoning`, `reasoning_details`);
   - consecutive user messages;
   - `tools: []`.
3. **`arguments` in the history is a JSON string.** The Gemma 4 template needs a parsed object, so parse it (Gemma
   renders `call:NAME{...}` from the object).
4. **Never put `<think>` / channel markers in `content`.**
5. **`finish_reason` must be `tool_calls`** after tool calls. Any unknown value becomes an error.
6. **Send the usage chunk,** including `cached_tokens`.
7. **Use OpenAI-shaped errors.** Context overflow → 400 with an overflow-matching message.
8. **Send headers immediately.** Stop on disconnect.

### 2.6 pi configuration for lokinfer-serve

The final file is written in phase S6. A generic `~/.pi/agent/models.json` provider:
- `baseUrl` `http://127.0.0.1:<port>/v1`, `api` `openai-completions`, `apiKey` any string;
- one model with `id` = the lokinfer model id, `reasoning: true`, `input: ["text"]`;
- `contextWindow` = the server's ctx size (Q3), `maxTokens` e.g. 16384;
- `compat: {thinkingFormat: "qwen-chat-template", supportsStore: false, supportsReasoningEffort: false}`.
  The server should also accept the defaults, so `compat` is optional.

With `qwen-chat-template`, pi sends `chat_template_kwargs.enable_thinking`. That is exactly Gemma 4's and Qwen's
template switch, so no effort-to-switch mapping is needed. The server also maps `reasoning_effort` (unset / `none` →
off, otherwise on) for clients that use the default format.

---

## 3. How existing servers work, and what makes them fast

### 3.1 llama.cpp `tools/server` (C++, cpp-httplib)

Read at master 38551e82 ([README-dev](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README-dev.md)).

**Threads**
- One inference thread runs `update_slots()`: it fills one batch from every active slot and calls `llama_decode`.
- HTTP pool threads (cpp-httplib) do JSON parsing, template rendering, tokenization, result → JSON and the
  incremental chat parser (reasoning / content / tool-call diffs).
- The two sides talk through `server_queue` (tasks) and `server_response` (results, woken by a condition variable).
- The README warns that heavy post-processing on the main thread "directly impacts multi-sequence throughput".

**Slot selection** ([server-slot-sched.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-slot-sched.cpp))
1. An explicit `id_slot` wins.
2. Otherwise it picks the idle slot with the best `LCP / len(new prompt)` above `--slot-prompt-similarity` (0.1).
3. Otherwise an empty slot, else the least recently used one.
4. A slot about to lose more than half of its tokens is first saved to the host-RAM cache.

**Prompt reuse**
- `cache_prompt` (default on): `n_past = common_prefix(cached, new)`, then `seq_rm(n_past, -1)`, then only the suffix
  is prefilled. At least one token is always evaluated.
- `--cache-reuse N` ([#9866](https://github.com/ggml-org/llama.cpp/pull/9866)) moves matching chunks of at least N
  tokens by a RoPE shift. It is off by default and never applies to SWA or recurrent memory.
- `--cache-ram` ([#16391](https://github.com/ggml-org/llama.cpp/pull/16391), default 8192 MiB) is an LRU of whole slot
  states in host RAM, keyed by tokens and restored when the LCP is better.
- `--cache-disk` (experimental) spills to disk. `/slots/{id}?action=save|restore` saves and restores (~50 ms in the
  README example).

**SWA models** ([#13194](https://github.com/ggml-org/llama.cpp/pull/13194),
[#15293](https://github.com/ggml-org/llama.cpp/pull/15293),
[#20288](https://github.com/ggml-org/llama.cpp/pull/20288),
[#24176](https://github.com/ggml-org/llama.cpp/pull/24176))
- An SWA cache holds only about `n_swa + n_ubatch` cells, so rolling back past the window forces a full re-process
  (log: "forcing full prompt re-processing due to lack of cache data").
- Fix 1, `--swa-full`: full-size SWA caches. For Gemma 4 26B that is 200 KiB/token, i.e. 25 GiB at 128k: impossible
  here.
- Fix 2, context checkpoints (`--ctx-checkpoints`, alias `--swa-checkpoints`):
  - up to 32 per slot, at least `--checkpoint-min-step` (8192) apart;
  - placed at 4 and `4 + n_ubatch` tokens before the prompt end, and at the starts of user messages (from the
    template's message spans).
  - Reuse picks the newest checkpoint whose `pos_min` covers the window.

**Per-token streaming**
- `common_token_to_piece` appends to the generated text.
- If `validate_utf8` sees an incomplete character, it holds back.
- Stop strings: a full match is searched only in the tail; `string_find_partial_stop` holds back a possible prefix of
  a stop string.
- The HTTP thread calls `result->update()`: an incremental re-parse plus a diff, giving `reasoning_content` /
  `content` / tool-call deltas.
- Then JSON is written to the SSE `set_chunked_content_provider` sink.
- `X-Accel-Buffering: no` is set. **TCP_NODELAY is on** via `CPPHTTPLIB_TCP_NODELAY=1` in llama.cpp's vendored
  CMake; cpp-httplib's own default is off.
- An empty partial goes out first, so the 200 headers leave before the prefill.

**Cancellation**
- The HTTP thread waits on results with a 1 s timeout (`HTTP_POLLING_SECONDS`) and checks `is_connection_closed`.
- So a disconnect is noticed in up to ~1 s, then a CANCEL task is pushed to the front of the queue.

**Observability**
- Every response has `timings` (`cache_n`, `prompt_n`, `prompt_ms`, `predicted_per_second`).
- `--metrics` exposes Prometheus counters, and `timings_per_token` adds timings to every chunk.

**Overhead vs the raw engine**
- A "server slower than CLI" report (103 vs 130 tok/s) was a measurement artifact: the CLI's rate excludes sampling.
  Counting to 1000 took 27.4 s in the CLI and 26.5 s in the server
  ([#9013](https://github.com/ggml-org/llama.cpp/issues/9013)).
- An extra HTTP proxy hop in front of llama-server measured +0.45-0.57 ms TTFT and 0-1.4% decode
  ([LlamaStash write-up](https://dev.to/deepu105/how-fast-is-llamastash-overhead-throughput-and-a-fair-comparison-with-ollama-and-lm-studio-2e7c)).

### 3.2 mlx-lm server (Python)

Read at main bd0c171d ([server.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/server.py)).

**HTTP and threads**
- stdlib `ThreadingHTTPServer`, HTTP/1.0 SSE with `wfile.write` + `flush` per event, Nagle not disabled.
- One generation thread owns MLX, with a queue per request.
- Batching via `BatchGenerator` ([#626](https://github.com/ml-explore/mlx-lm/pull/626)).

**Prompt cache** (`LRUPromptCache`, [models/cache.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py))
- A token trie. A fetch returns one of: an exact match, a longer entry trimmed to the common prefix (when the cache
  is trimmable), or the longest shorter prefix.
- Chat prompts are split into system / user / assistant-tail segments, with a snapshot at each boundary. That is what
  makes non-trimmable caches (rotating SWA, SSM) reusable at segment boundaries.
- Eviction is LRU, tiered so assistant entries go before user entries, which go before system entries. The cache has
  10 entries by default.

**Detokenizing and tools**
- The streaming detokenizer holds back while the text ends in U+FFFD.
- Tool calls are emitted **whole** once complete (a regex parser per family, chosen by sniffing the template:
  `<|tool_call>` → `gemma4`, [tool_parsers/gemma4.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tool_parsers/gemma4.py)).
- mlx-lm sends `: keepalive` comment lines during the prefill, which fools "first byte" TTFT timers.
- A FastAPI-based `server_v2` also exists, adding Anthropic `/v1/messages`
  ([SERVER_V2.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER_V2.md)).

### 3.3 vLLM (Python front end + engine process)

**Process layout**
- [AsyncLLM](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/async_llm.py) runs in the API process.
  EngineCore (scheduler plus GPU) is a separate process, linked over ZeroMQ.
- Detokenization, stop strings and logprobs run in the API process (`output_processor.py`), overlapping with the GPU.

**Why it is built that way**
- In v0.6.0, the API server took **33%** of the time on Llama 3 8B / H100, scheduling 29% and the GPU only 38%. The
  cause was GIL contention ([perf update blog](https://blog.vllm.ai/2024/09/05/perf-update.html)).
- Moving the API server to its own process fixed it.

**Prefix caching and parsers**
- **Automatic prefix caching**
  ([design](https://github.com/vllm-project/vllm/blob/main/docs/design/prefix_caching.md)): each full block is keyed
  by hash(parent hash, block tokens, extra keys). Eviction is LRU, and it costs under 1% at a 0% hit rate, so it is on
  by default.
- **Tool and reasoning parsers** are now one `Parser` with `parse` / `parse_delta`
  ([vllm/parser](https://github.com/vllm-project/vllm/tree/main/vllm/parser)). Gemma 4 has its own parser engine with
  token-id terminals.
- The Hermes streaming parser re-parses the whole text each step and emits the name once, then argument diffs.

**Streaming knobs and the Rust front end**
- `--stream-interval 10` (one SSE event per 10 tokens): +57% throughput at 1024 concurrent requests
  ([#27869](https://github.com/vllm-project/vllm/pull/27869)). This is a high-concurrency lever only.
- RFC "Rust front-end" ([#40846](https://github.com/vllm-project/vllm/issues/40846)), at concurrency 1024 on 4x GB200:
  - Rust gets 10% more throughput and 3.3x lower P50 TTFT than the default Python front end.
  - With 10k-token warm-prefix prompts, default Python reaches 19% of Rust's throughput; 32 Python API processes
    match one Rust front end.
  - Again: Python process scaling at datacenter concurrency.

### 3.4 SGLang, Ollama, LM Studio (brief)

- **SGLang:** RadixAttention keeps prompt and output KV in a radix tree, with LRU eviction of leaves
  ([blog](https://lmsys.org/blog/2024-01-17-sglang/), [arXiv 2312.07104](https://arxiv.org/abs/2312.07104)). Its Rust
  gateway moves tokenization and parsing out of Python because of the GIL. At concurrency 1, gRPC and HTTP "perform
  within noise" ([PyTorch blog](https://pytorch.org/blog/lightseek-smg/)).
- **Ollama:** Go; its OpenAI layer translates to its own API ([openai.go](https://github.com/ollama/ollama/blob/main/openai/openai.go)).
  - GGUF models now run on an upstream `llama-server` subprocess
    ([#16031](https://github.com/ollama/ollama/pull/16031)).
  - Its MLX runner has a prefix trie with snapshots every 8192 tokens, whole-state snapshots for rotating / recurrent
    layers, and disk checkpoints ([prefix_cache.go](https://github.com/ollama/ollama/blob/main/mlxrunner/prefix_cache.go)).
  - Tool calls are sent whole per chunk; there is no `tool_choice`.
- **LM Studio:** either the model's own template ("native" tools), or a fallback that injects
  `[TOOL_REQUEST]` instructions ([docs](https://lmstudio.ai/docs/developer/openai-compat/tools)). Its MLX engine wraps
  mlx-lm's prompt cache.
- **Measured on an M1 with Qwen2.5-0.5B** (LlamaStash write-up; one setup, single source):

  | server | decode (tok/s) | TTFT (ms) |
  |---|---|---|
  | raw llama-server | 91.5 | 21 |
  | LM Studio | 88.7 | 67 |
  | Ollama | 80.1 | 102 |

  Ollama's TTFT on a RAG prompt was ~2.8 s.

### 3.5 What makes a server fast, for this workload

1. **Prefix reuse that survives the template's history rewriting** (section 4). This dominates everything else.
2. **Nothing heavy on the inference thread.**
   - lokinfer's decode is pipelined (one step in flight, `decode.pipeline_depth` 1), so host work done in the
     per-token callback overlaps the GPU's next step. It is hidden as long as it stays well under the step time
     (~9-11 ms).
   - Measure that rather than assume it: a callback that blocks (a socket write to a full buffer) would stall the
     pipeline. Rule: callbacks never block.
3. **One SSE event per token, written immediately, TCP_NODELAY on.** No `stream_interval` batching at concurrency 1:
   it only helps throughput at hundreds of streams.
4. **Headers out immediately, then the prefill.**
5. **Cheap prompt preparation.** Rendering and tokenizing a 100k-token conversation every turn is not free:
   - lokinfer's Gemma tokenizer does 25k tokens in 17.4 ms, so ~70 ms at 100k, plus the Jinja render (not measured at
     that size).
   - That is comparable to prefilling ~70 new tokens. Cache the rendered and tokenized message prefix, as the details
     doc's "segment cache" recommends, once measurements show it matters.
6. **Fast disconnect detection** (kqueue/poll on the socket, not a 1 s poll), so Esc in pi frees the GPU at once.

---

## 4. Prefix (KV) reuse for agents

### 4.1 What lokinfer already has

Sources: docs/text-pipeline.md, `include/lokinfer/text/pipeline.h`, and the details doc sections "Sliding-window
layers: ring buffers", "Multi-turn reuse" and "History rewriting and multi-turn KV reuse".

- **`Session`** is one conversation's KV plus the ids it holds.
  - `generate()` renders, tokenizes, computes the LCP with the cached ids, truncates, does a chunked prefill of the
    rest, then runs the pipelined decode.
  - It reports `stats.cachedTokens` / `prefilledTokens`.
  - It is not thread-safe: one request at a time.
  - Each `Session` allocates its own KV (`ensureBuffers`, sized by the model's ctx; pages become resident as they are
    written), so several sessions = several slots.
- **Ring groups** (`kv_groups` with numeric `rows`) use `ringReusablePrefix`: the LCP is kept only if
  `max(0, lcp − W + 1) ≥ live − R`; otherwise it is 0 (start over).
- **State groups** (Qwen3.8 Gated DeltaNet) use `stateReusablePrefix`: an exact continuation, or one snapshot at the
  last assistant header (`state_snapshot.after`); otherwise 0.
- **Not built yet:**
  - ring snapshots (the details doc's option C);
  - terminal and periodic snapshots;
  - multiple sessions with LCP-based selection;
  - a host-RAM or disk prompt cache;
  - the rendered-message / segment cache.
- **Request fields the server needs** already exist:
  - `messages`, `templateKwargs`, `promptIds`, `maxOutputTokens`, `sampling`, `stopStrings`;
  - `onDelta` / `onReasoningDelta` / `onToken` callbacks;
  - `cancel` (an atomic, checked once per token and between prefill chunks);
  - `keepCache`.

### 4.2 Strategies seen elsewhere

| strategy | who | fit for lokinfer-serve |
|---|---|---|
| LCP with one cached sequence | llama.cpp `cache_prompt`, lokinfer `Session` | the base: covers ~all tool-loop turns |
| several slots, chosen by LCP similarity | llama.cpp slots (`-np`, `--slot-prompt-similarity`) | yes: keeps the main conversation warm while pi runs a compaction / summary / second-window request |
| host-RAM prompt cache of whole slot states | llama.cpp `--cache-ram`, mlx-lm `LRUPromptCache`, Ollama MLX runner | later (phases 5 / 7): swap a session's KV to host instead of discarding it |
| snapshots of non-rewindable state at likely divergence points | llama.cpp context checkpoints, mlx-lm segment snapshots, Ollama 8192-token snapshots, lokinfer's Qwen3.8 state snapshot | **required for Gemma 4 with thinking on** (4.3) |
| block-hash automatic prefix caching / radix tree | vLLM APC, SGLang | overkill at one user; a few slots plus snapshots cover the agent pattern |
| disk prompt cache | llama.cpp `--cache-disk`, Ollama | optional: restarting the server or the model mid-session |
| KV shifting / chunk reuse | llama.cpp `--cache-reuse` | no: it never applies to SWA / ring layers, and it changes outputs |

### 4.3 Gemma 4 26B: where the prompt diverges, and the ring rule

**Model facts** (docs/impl-notes/gemma4-26b-e2e-plan.md)
- 25 sliding layers: window W = 1024, a ring of R = 2048 rows (= W + the 1024 prefill chunk), 200 KiB/token, 400 MiB
  in total.
- 5 global layers: linear over the context, 20 KiB/token.

**Ring rule:** reuse survives only if `lcp ≥ live − R + W − 1 = live − 1025`. In words: the first token where the new
prompt differs from the cache must be at most ~1025 tokens before the end of what the cache holds. Otherwise the
session starts over from 0.

**Where the Gemma template diverges** (details doc "History rewriting", measured with HF 5.20.2; Google's prompt
format: [prompt-formatting-gemma4](https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4), the
[chat template](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/main/chat_template.jinja))

| situation | divergence vs the cache | ring rule | result today |
|---|---|---|---|
| tool loop, thinking off | P − 4: the pre-filled empty channel is not in the history | holds | reuse: only ~20 tokens + the tool result are prefilled |
| tool loop, thinking on | thoughts of turns after the last user message are kept, so close to the end (inside the last call's re-render if the key order or number format differs) | holds | reuse |
| **new user message, thinking on** | the template drops the reasoning of every assistant turn before the new user message, so the divergence is at the **first assistant turn after the previous user message** | **fails** whenever the previous tool loop was longer than ~1025 tokens (nearly always for a coding agent) | **full re-prefill of the whole conversation** (e.g. 40k tokens ≈ 40+ s) |
| new user message, thinking off | P − 4 at the previous answer's turn header | holds if the last answer is short; fails if the previous loop's last stretch is > ~1025 tokens after the divergence | usually reuse |
| pi compaction (a new summary replaces the history) | early: right after the system prompt | fails (and is a different conversation anyway) | a full prefill of the compacted prompt: unavoidable, but it must not evict the main session (use slots) |

**Fix 1 (needed for thinking on): ring snapshots at the start of each user turn.**
- When a request's last message is a user message, its prompt end (the generation prompt `<|turn>model\n`, before any
  channel) is exactly where the next user turn's re-render will diverge.
  - Thoughts are dropped only for turns *after* that point.
  - The template keeps everything up to the previous user message and its model header.
- At that point, copy the live window of every ring group. That is W − 1 = 1023 rows of 25 layers × K/V: ~200 MiB, or
  the whole 400 MiB ring for simplicity.
- The copy is one GPU blit encoded right after the prefill chunk that ends there (≈0.5-2 ms; no host sync needed).
- On the next user turn, restore it: set the length to the snapshot position and prefill only the stripped tool loop
  + the new message. The global layers need no copy, because rows below the snapshot are never rewritten.
- Same machinery as Qwen3.8's `state_snapshot.after`, generalized from recurrent state groups to ring groups. The
  snapshot point can come from:
  - the details doc's generic "probe render" (render the conversation plus a dummy assistant message and take the
    LCP), or
  - a manifest marker (`<|turn>model\n` after the last user turn).
- **Cost:** the stripped tool loop is re-prefilled once per user turn. That is the template's training format and the
  same cost llama.cpp pays. Not paid: the whole history before it.
- Keep the last 1-2 snapshots per session (memory: 200-400 MiB each).
- **Test:** a 5-turn tool conversation with thinking on gives identical greedy tokens with snapshots and with a cold
  full prefill. Also log `cached / prompt` per turn.

**Fix 2: a terminal snapshot** at the end of each reply. It helps only when an edit falls between the snapshot and the
end, which is rare for pi (it appends). Defer it; measure first.

**Fix 3: a larger ring.** R = W + C + slack extends the allowed rewind to R − W − 1. A 4096-row ring allows ~3k
tokens of rewind for +400 MiB per session. This is cheap insurance for thinking-off divergences after long answers.
It is an export-time knob; verify that the graphs accept any R ≥ W − 1 + C.

**Option: keep the thoughts in the history** (render the past reasoning instead of letting the template strip it).
This would avoid the divergence, but it deviates from the trained format; Google says to strip thoughts between turns.
Rejected as a default; possibly an opt-in experiment (Q5).

### 4.4 Other families (model-agnostic design)

Per the details doc's divergence table:
- **Llama 3.x:** no template divergence (only re-tokenization drift and the Llama 3.2 date). Linear KV, so plain LCP
  suffices.
- **Qwen3.8 (hybrid recurrent):** the existing state snapshot at the last assistant header. Thinking on: turn 2
  restored at 65 of 67 tokens (measured, Q38E.4).
- **Generic rule:** the server never needs model-specific code for reuse. It relies on:
  - the manifest's `kv_groups` (rings and states);
  - the snapshot point (state marker, or the "last user turn's generation point" for rings);
  - the `Session`'s LCP.

### 4.5 Slot policy for lokinfer-serve

- **N sessions** (default 2; 3 on smaller contexts). Each is a `Session` with its own KV, created lazily.
- **Request → session**, adapted from llama.cpp:
  1. If the client sends a conversation key (an `X-Session-Id` header or `user` field: optional; pi has
     `sendSessionAffinityHeaders`), use that session.
  2. Otherwise compute, per idle session, the *usable* reuse: the LCP after the ring / state rules, including
     snapshots.
  3. Pick the largest usable reuse if it is at least 10% of the prompt. Otherwise take an empty session, else the
     least recently used one.
- Usable reuse has to be computed before choosing, so `Session` needs a cheap "how much of these ids could you reuse"
  query (`reusablePrefix(ids)`, no GPU work).
- **Memory budget:** the server refuses to start if N × (ring + ctx × global bytes + snapshots) + weights exceeds the
  measured budget (the details doc's "Measured-memory budgeting").
- **Later (phase 5/7): host-RAM swap of an evicted session's KV** instead of a discard (llama.cpp `--cache-ram`). On
  unified memory this is a memcpy of the live rows.

---

## 5. Tool calling

### 5.1 Formats

**Gemma 4** (the target). Sources: details doc "Text Templates", Google's
[function-calling page](https://ai.google.dev/gemma/docs/capabilities/text/function-calling-gemma4), the HF
template, and llama.cpp's [parsers/gemma4.cpp](https://github.com/ggml-org/llama.cpp/blob/master/common/parsers/gemma4.cpp).
- **Declarations** go in the system turn: `<|tool>declaration:NAME{description:<|"|>...<|"|>,parameters:{...,
  type:<|"|>OBJECT<|"|>}}<tool|>`. Types are upper-case and keys are dict-sorted. The template renders this, and
  lokinfer's Jinja already renders tools byte-identically (tests/python/test_text_jinja.py has tool sets and
  tool-call conversations).
- **Model output:** `<|tool_call>call:NAME{key:<|"|>string<|"|>,n:42,flag:true,obj:{...},list:[...]}<tool_call|>`,
  possibly several in a row, then the stop id 50 `<|tool_response>`.
  - Strings are delimited by the special token `<|"|>`, and keys are bare. llama.cpp also accepts quoted keys.
  - Thinking (`<|channel>thought\n...<channel|>`) may come first. A tool call may also end an unclosed thought
    (llama.cpp [#32232](https://github.com/ggml-org/llama.cpp/pull/32232)).
- **History:** the tool response is rendered inside the same model turn (`<|tool_response>response:NAME{...}
  <tool_response|>`), with no new `<|turn>`. The template needs `arguments` as an object.
- **Machine-readable spec:** `tokenizer_config.json` has a `response_template` with start anchors, the thinking open
  and close markers, the content terminators, and a tool-call `open_pattern` / close with `unquoted_keys` and
  `string_delims`. It can drive a generic parser.

**Qwen3 / Qwen3.8**
- Qwen3 uses Hermes style: `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>`.
- Qwen3.5 / 3.8 coder-style templates use XML:
  `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>` (details doc template
  table).
- Tool results go in a user turn wrapped in `<tool_response>`.

**Llama 3.x**
- JSON `{"name": ..., "parameters": {...}}` as the whole reply (custom tools in the user message), or
  `<|python_tag|>` for built-in tools. The `ipython` role carries results.
- Llama 3.2 1B is weak at it (BFCL v2 25.7).

**gpt-oss and GLM** are in the details doc for completeness; not targets.

### 5.2 How parsers are built elsewhere

- **llama.cpp:**
  - hand-written PEG parsers per known template (gemma4, qwen3-coder, gpt-oss, ...);
  - otherwise an "autoparser" that renders the template with probe inputs and diffs the outputs to infer the
    reasoning and tool format ([autoparser.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/autoparser.md));
  - streaming re-parses the whole output each chunk with `is_partial` and diffs (O(n²) over a reply, cheap at these
    sizes);
  - the name is held back until complete, and ids are generated.
- **vLLM:** declarative parser engines with token-id terminals for special tokens, and `parse_delta`. The common test
  mixin checks that the streamed reconstruction equals the non-streamed parse.
- **mlx-lm / Ollama:** a regex on the complete call, emitted whole. Simple, but tool calls then arrive only at the
  end, and benchmark TTFT looks late.

### 5.3 Design for lokinfer: `lk::text::OutputParser` (C++ library)

- **Input: token ids** (via `onToken`, with the raw bytes from `Tokenizer::tokenBytes(id, false)`), so special tokens
  are visible.
  - The current streamed text (`onDelta`) skips special tokens, so `<|tool_call>` and `<|"|>` would vanish.
  - It takes over the role of `ReasoningSplitter` (thinking markers on ids) and composes with `StopMatcher` and the
    UTF-8 hold-back of the streaming detokenizer.
- **Output:** a stream of events:
  - `reasoning_delta(text)`;
  - `content_delta(text)`;
  - `tool_call_begin(index, name)` (the server assigns `call_<random>`);
  - `tool_call_args_delta(index, json_fragment)`;
  - `tool_call_end(index)`;
  - `done(finish)`.
- **Gemma args → JSON on the fly.** Gemma's arguments are not JSON, so the parser translates them incrementally: bare
  keys are quoted, `<|"|>...<|"|>` becomes a JSON string with escapes, and numbers / booleans / null / nested objects
  and lists are copied. The argument fragments are therefore valid JSON prefixes that pi's partial-JSON parser can
  show live.
  - Edge cases: `<|"|>` inside a string cannot occur (it is a special token); real `"` and `\` inside strings must be
    escaped; UTF-8 split across tokens.
- **Per-family state machines, selected by a manifest key** (e.g. `"tool_format": "gemma4" | "hermes_json" |
  "qwen_xml" | "llama3_json"`). This follows the details doc rule that model specifics live in the manifest, not in
  C++ branches. An optional generic driver can read Gemma's `response_template`.
- **Finish mapping:**
  - a tool call parsed, or a tool stop id (Gemma 50) → `tool_calls`;
  - EOS / stop string → `stop`;
  - length / context → `length`.
  - The details doc already reserves a `tool_call` finish.
- **Robustness:**
  - an unterminated call at EOS / length becomes content (llama.cpp does the same) and is logged;
  - unknown tool names are passed through (the client validates);
  - `tool_choice: none` keeps the tools in the prompt but suppresses parsing, so calls become text. llama.cpp uses a
    grammar for this; lokinfer has no grammar sampler, so it does not constrain generation.
  - `required` / named: soft. Document it; grammar-constrained decoding is out of scope (Q6).
- **Tests:**
  - golden outputs per family, fed id by id;
  - streamed reconstruction == non-streamed parse;
  - parallel calls, nested arguments, escaped characters, UTF-8 split across tokens;
  - a call inside or after thinking, an unterminated call;
  - a round trip: parse → OpenAI JSON → render the history with the template → the ids match the model's sampled ids
    (up to key-order / number-format drift, which is reported, not hidden).
  - Corpus seeds: llama.cpp `tests/test-chat.cpp` cases and vLLM `tests/tool_parsers` (read as references, not
    copied).

---

## 6. C++ vs Rust for the server

### 6.1 Performance evidence

**Local micro-benchmark** (2026-12-21, this M2 Max; throwaway code in a scratch directory, not in the repo)
- **The two servers** were built like the real ones:
  - C++: cpp-httplib 0.68 + nlohmann::json (llama.cpp b12845's vendored copies). A producer thread → mutex/condvar
    queue → an HTTP pool thread builds the JSON → one `sink.write` per chunk. This is llama-server's design.
  - Rust: axum 0.8.9 / tokio / serde_json. A `std::thread` producer → tokio unbounded channel → `Sse`. This is TGI's
    llama.cpp backend design.
- **The client** was a raw-socket C++ client.
- **The payload** was a ~181-byte `chat.completion.chunk`. Latency = token produced (`CLOCK_UPTIME_RAW` stamped in the
  chunk) → client `read()`.

| scenario | cpp-httplib + nlohmann | axum + serde_json |
|---|---|---|
| 300 tokens paced 10 ms: p50 / p90 / p99 | 64-66 / 89-91 / 126-164 µs | 62 / 82-90 / 127-141 µs |
| 2000 tokens paced 1 ms: p50 / p99 | 48.7 / 118 µs | 48.5 / 109 µs |
| connect → first chunk | 240-480 µs | 190-470 µs |
| burst of 50k chunks, cost per chunk | 22 µs (one `write()` per chunk) | 0.7-0.8 µs (hyper coalesces writes) |
| build + serialize one chunk | nlohmann 2.55 µs (dump only 0.7) | serde derive 0.31 µs, `json!` 0.70 µs |
| loopback TCP RTT, 200 B, NODELAY | p50 15.7 µs | same |

What the table shows:
- **Per token,** both stacks deliver in ~50-65 µs p50 including the loopback hop. That is ≈0.6% of a 10 ms Gemma
  token, and the language-attributable difference is < 3 µs (< 0.03%).
- **The burst gap** (22 vs 0.75 µs per chunk) is a write-coalescing design difference. It matters only above ~40k
  chunks/s (40x beyond 1000 tok/s).
- **TTFT added by the server layer** is ≈0.2-0.5 ms in both, against prefills of 0.1-30 s.

**Real LLM servers**
- **llama-server (C++):** no measurable server overhead vs the CLI once the measurements agree (#9013, above).
- **TGI's llama.cpp backend (Rust):** [backends/llamacpp](https://github.com/huggingface/text-generation-inference/tree/main/backends/llamacpp)
  - `bindgen` on `llama.h` via pkg-config ([build.rs](https://github.com/huggingface/text-generation-inference/blob/main/backends/llamacpp/build.rs));
  - a `spawn_blocking` decode loop, and a tokio channel per request into an SSE stream
    ([backend.rs](https://github.com/huggingface/text-generation-inference/blob/main/backends/llamacpp/src/backend.rs));
  - minijinja + pycompat for templates.
  - No published overhead comparison vs llama-server.
- **mistral.rs (Rust, axum, candle):** its benchmarks vs llama.cpp are engine/kernel numbers (decode tied 46.8 vs 46.4
  TPS on CUDA), not server numbers ([repo](https://github.com/EricLBuehler/mistral.rs)).
- **vLLM / SGLang:** the server-overhead stories (33% API time; a Rust front end at 3.3x lower TTFT; the SGLang Rust
  gateway) are all Python + GIL at hundreds to thousands of concurrent streams.
- **Ollama (Go):** a cgo call costs ~50-60 ns ([go#42469](https://go.dev/issue/42469)). Its speed gaps vs llama.cpp
  are versions and configuration, and it now runs llama-server itself.
- I found **no measurement anywhere** where C++ vs Rust in the HTTP/SSE/JSON layer of an LLM server made a
  user-visible difference.

**Costs specific to LLM serving**, per token at 100-1000 tok/s:

| cost | size per token | source |
|---|---|---|
| FFI call | 1-2 ns ([cxx](https://cxx.rs/): "zero or negligible overhead") | |
| cross-thread handoff | 0.5-20 µs (condvar or tokio mpsc) | |
| incremental detokenize | < 1 µs | lokinfer decodes 25k Gemma ids in 0.57 ms |
| tool-call delta parse | ~1-5 µs incremental; llama.cpp's full re-parse grows with the reply but is still µs-scale at hundreds of tokens | |
| JSON chunk | 0.3-2.5 µs | |
| SSE write syscall | ~8-20 µs | |
| **total** | **≤ ~0.05 ms = ≤ 0.5% of a 10 ms token in either language** | |

**Tokenizer speed:** not a factor. lokinfer has its own C++ tokenizer, required for byte-identity, and it beats HF
`tokenizers` (Rust): Gemma 2100 tokens 1.47 ms vs 2.12; 25k tokens 17.4 vs 26.1 ms. A Rust server would call
lokinfer's tokenizer through FFI anyway.

### 6.2 The user's hypothesis: "Rust is easier, perf should be the same"

**"Perf should be the same": confirmed.**
- Measured on this Mac: per-token delivery is within noise between the stacks, and both are < 1% of a token.
- Design decides performance, not language:
  - work off the GPU-feeding thread, or hidden in the pipelined callback;
  - wakeups by condvar / channel, not polling;
  - NODELAY;
  - headers before prefill;
  - prefix reuse.

**"Rust is easier": partly true, and less so in this repo.**

What Rust makes easier:
- **HTTP parsing safety.** hyper is memory-safe. cpp-httplib had 2025 CVEs: [CVE-2025-53628](https://nvd.nist.gov/vuln/detail/CVE-2025-53628)
  (header length), [CVE-2025-53629](https://nvd.nist.gov/vuln/detail/CVE-2025-53629) (chunked-request memory
  exhaustion), [CVE-2025-46728](https://nvd.nist.gov/vuln/detail/CVE-2025-46728),
  [CVE-2025-0825](https://nvd.nist.gov/vuln/detail/CVE-2025-0825). These matter little on a 127.0.0.1-only server,
  but they show the risk profile.
- **Typed JSON with serde derive**, versus hand-built `lk::json::Value` trees.
- **In-process HTTP tests** (`axum::Router` without a socket, `#[tokio::test]`, reqwest).
- Cargo's dependency management.

What Rust adds here:
- **All LLM logic stays in C++ for byte-identity:** template, tokenizer, LCP, reasoning split, stop strings, and the
  new output parser. The Rust part would be only the HTTP + JSON + slot glue, maybe 1.5-3k lines.
- **A C API (`extern "C"`) to design and maintain:**
  - load model; create / reset session; render ids; reusable-prefix query;
  - generate with callbacks (a function pointer plus a context: `rust::Fn` cannot capture);
  - a cancel flag; parser events; stats.
  - lokinfer's core is `-fno-exceptions` with `Expected<T>`, which maps cleanly to error codes, so this is
    straightforward but real work.
- **The first Rust↔C++ link in the repo.** `tools/prof-lokinfer-rs` is a standalone cargo crate (pinned toolchain
  1.95.0, built by the `tools/prof-lokinfer` wrapper) that does not link lokinfer.
  - Linking `lokinfer_text` + the runtime + Metal / Foundation frameworks + `c++` + the metallib location from cargo
    (the `cmake` crate, or pkg-config like TGI), or cargo from CMake ([Corrosion](https://corrosion-rs.github.io/corrosion/)),
    is solvable but new.
  - It is also a second build graph to keep in step with `build-xcode.sh`-style flows.
- **Async Rust complexity:** `Send` bounds across `.await`, `spawn_blocking`, and cancellation when the client drops
  the stream.
- **Debugging and profiling span two languages.** Instruments handles both, sanitizers less so.
- autocxx is archived (2026-09, [repo](https://github.com/google/autocxx)). cxx or bindgen-on-a-C-API are the options.

What C++ already has in the repo:
- `lk::json` (parse + dump);
- raw POSIX socket server code (`src/remote/server.cpp`: listen / accept, `SO_NOSIGPIPE`, shutdown handling);
- Catch2 unit tests;
- the pytest suite.

The pytest suite plus the official `openai` Python SDK test any server through HTTP, whatever its language. So the
test-ecosystem advantage of Rust is small here.

### 6.3 Library options, if C++

| option | model | notes |
|---|---|---|
| cpp-httplib | blocking, thread pool, `set_chunked_content_provider` | single header; llama.cpp's choice; define `CPPHTTPLIB_TCP_NODELAY`; uses exceptions (fine in a tool target; the core libraries stay `-fno-exceptions`); 1 `write()` per chunk is fine at our rates; disconnect via `is_connection_closed` |
| hand-written HTTP/1.1 on kqueue | event loop, loopback only | ~500-800 lines; full control of flush, NODELAY, disconnect (EV_EOF fires at once), zero dependencies; the parser is our own attack surface (localhost-only, size limits) |
| Boost.Beast / Asio, Drogon, oat++, uWebSockets | async | heavier dependencies; nothing we need that cpp-httplib lacks at this scale |

JSON: lokinfer's `lk::json` (std::map based) is fine per chunk. Measure the parse of a 100k-token request body
(~400 KB) in phase 3; yyjson / simdjson only if it shows up.

### 6.4 Library options, if Rust

- **axum on hyper + tokio**, `axum::response::Sse` (keep-alive configurable). Used by TGI and mistral.rs.
- **serde_json.**
- **FFI:** a thin C API plus `bindgen` (TGI's choice: simple, everything `unsafe`), or `cxx` (safe shared types,
  `UniquePtr`, no capturing callbacks).
- **Engine thread:** one `std::thread` owning the model and sessions (`Send` but not `Sync`), fed by a channel. Tokens
  go into per-request tokio mpsc channels. Metal command queues are thread-safe, but one thread owns encoding, as in
  llama-server.

### 6.5 Recommendation (the user decides)

**C++**, structured so the language choice stays cheap to revisit:
1. Put the output parsers, the slot / snapshot logic and a `ServeEngine` (queue + sessions + cancellation) in the C++
   library, with a small API. Python and the CLIs can then use it, and a Rust shell could be added later over a C API
   without rewriting anything.
2. The HTTP shell is a thin tool: cpp-httplib, or a small kqueue server. Decide in phase 2 with a 1-day spike;
   default cpp-httplib with TCP_NODELAY, bound to 127.0.0.1.
3. Protocol tests are pytest + the official `openai` SDK + pi itself, so they are language-neutral and would carry
   over unchanged.

If the user prefers Rust, items 1 and 3 are identical. The shell becomes axum + a bindgen'd C API, built by a cargo
crate next to `prof-lokinfer-rs`, linking the CMake-built static libraries. Expect +1-2 days of build/FFI setup in
phase 2. There is no performance cost.

---

## 7. Benchmarking servers against each other

### 7.1 Metrics and how tools measure them

**TTFT**
- Time it at the **first chunk carrying content, reasoning or a tool call**, as vLLM's `openai-chat` backend, AIPerf
  and GuideLLM's TTFOT do. Not at the first byte, which llama.cpp's k6 script and llama-benchy's `ttfr` use.
- mlx-lm's keepalive comments and our own immediate role chunk make the difference large.

**ITL / TPOT**
- Per-chunk ITL is biased whenever a server packs several tokens into one chunk (llama.cpp's UTF-8 / stop holdback,
  mlx-lm's whole tool calls).
- Report decode rate = (usage `completion_tokens` − 1) / (E2E − TTFT), plus chunk-gap percentiles as a jitter view.

**Token counts:** use the server's `usage` (needs `include_usage`). Re-tokenizing on the client inflates counts (vLLM
warns about this).

**Also record:** `cached_tokens` per request (proof of reuse), prefill rate = uncached prompt tokens / TTFT, E2E per
turn, total session time for agent replays, and peak memory.

### 7.2 Tools

| tool | use | notes |
|---|---|---|
| `vllm bench serve --backend openai-chat` | single-turn sweeps, `random` with `--random-prefix-len`, `prefix_repetition` | TTFT = first content/reasoning/tool chunk; `--ignore-eos` auto on `random`; `--max-concurrency 1`; warmups salted ([serve.py](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py), [docs](https://docs.vllm.ai/en/latest/benchmarking/cli/)) |
| vLLM `benchmarks/multi_turn` | multi-turn, history grows with real answers | [README](https://github.com/vllm-project/vllm/blob/main/benchmarks/multi_turn/README.md) |
| [llama-benchy](https://github.com/eugr/llama-benchy) | llama-bench-style `--pp/--tg/--depth` through HTTP for any OpenAI server | `--enable-prefix-caching`, `--latency-mode generation` |
| [GuideLLM](https://github.com/vllm-project/guidellm) | profiles (synchronous / concurrent / users / sweep), multi-turn, mocked tool turns | reports client event-loop lag ([metrics](https://github.com/vllm-project/guidellm/blob/main/docs/en/guides/metrics.md)) |
| [AIPerf](https://github.com/ai-dynamo/aiperf) (replaces genai-perf) | multi-process client, trace replay incl. agentic coding traces | |
| llama.cpp `tools/server/bench` (k6) | load tests | TTFT = first event |
| llmperf | avoid | archived 2025-12, Llama tokenizer for every model |

For the agentic workload, **write our own replay** (as AgentReplay [arXiv 2609.32283](https://arxiv.org/abs/2609.32283)
argues): off-the-shelf tools regenerate or synthesize the history, which changes what is reusable.
- Sources: recorded pi sessions (pi stores them under `~/.pi/agent/sessions`; strip anything private before committing
  a scenario) or [modal-labs/autoinference-agentic-mix-v1](https://huggingface.co/datasets/modal-labs/autoinference-agentic-mix-v1)
  (82 SWE trajectories, ≥34k-token prefixes, median 59 output tokens).
- Send the recorded history token-exact, each request in order, with forced output length.

### 7.3 A fair comparison with llama-server and mlx-lm server

**Same model**
- llama-server: the same GGUF lokinfer folds (Gemma 4 26B: unsloth UD-Q4_K_XL / Q4_0 matrices; built at
  `~/i/lokinfer-baselines/llama.cpp*`).
- mlx-lm server: the MLX QAT Q4_0 copy (`mlx-gemma-4-26B-A4B-it-qat-Q4_0`). Not bit-identical weights; label it as
  such, as the E2E dashboard does today.

**Same settings**
- Same ctx size; thinking off for ranked cells; greedy.
- Fixed output length:
  - `ignore_eos` for llama-server and ours;
  - an EOS `logit_bias` for mlx-lm (it has no `ignore_eos`);
  - drop runs whose `completion_tokens` differ.

**Same conditions**
- One server at a time, concurrency 1, quiet Mac (`scripts/mac_wait_cool.py`), a discarded warm-up.
- A unique nonce at the very start of the prompt for cold cells, and checked `cached_tokens` (0 cold, > 0 warm).
- Server-side flags recorded:
  - llama-server: `-np`, `--cache-ram`, `--ctx-checkpoints`, `-ub`, `--jinja`, `--reasoning-format`;
  - mlx-lm: `--prompt-cache-size`, `--prefill-step-size`.

**Workloads**
- (a) Cold: ISL 512 / 4k / 16k / 32k × OSL 128.
- (b) Warm prefix: the same with a cached prefix and a new suffix of 200 / 2000 tokens (the tool-result shape).
- (c) Agentic replay: 5-10 trajectories, each server's cache on as in real use, total wall time per trajectory, plus
  per-turn TTFT and `cached_tokens`.
- (d) Thinking-on new-user-turn cells, to show the ring-snapshot effect (llama.cpp checkpoints vs ours).

**Reporting:** speedups vs the fastest reference (the dashboard rule; memory "L1 = one metric"). Estimate wall time
first; each block under ~20 min.

### 7.4 Reusing lokinfer's E2E harness

`bench/e2e/` (README; details doc "E2E Text Models results Dashboard"):
- scenarios with exact ids (`bench/e2e/scenarios/<model>/`, incl. `multiturn-warm`: ISL 1231, expected cached 1180);
- one worker process per engine over a JSON-lines protocol (`load` / `ids` / `prime` / `run`);
- assertions (prompt ids equal, output ids equal or a near-tie);
- results in `perf/e2e.html`.

Reuse plan: add **one generic HTTP worker** (`workers/openai_http_worker.py`) that drives any OpenAI-compatible
server. Engines `lokinfer-serve`, `llama-server` and `mlx-server` are then configs of that one worker.
- `run` → a streaming chat request. `t_submit` = just before the request is written; `t_first_emit` = the first
  content chunk; ids from the text, or from llama-server's `/tokenize` and our own debug field.
- `prime` → the warm-up turn; `cold` → nonce / slot erase.
- The same scenarios and gates then compare servers *through HTTP*, next to the existing in-process rows.
- The difference "in-process lokinfer vs lokinfer-serve" is exactly the server overhead to drive to ~0.
- This is a new results page or section ("server" rows), never mixed into the engine rows (Q7).

---

## 8. Testing strategy

### 8.1 Phase 2 mock model (no GPU)

**The mock engine** implements the same engine interface as the real `Session`:
- `reusablePrefix(ids)` and `generate(request)` with the same callbacks, cancel and stats.
- It uses a **real tokenizer and chat template** (Gemma 4's `.lktok` + `chat_template.jinja`, both small files), so
  rendering, special tokens and the Gemma tool-call / thinking parser are exercised on real ids.
- **Output is scripted** by a JSON file keyed by a request matcher (last user text / tool result / regex). Each entry
  has:
  - `ids` or `text` (with special tokens) to emit;
  - optional `stop` (eos / tool / length);
  - per-token delay (default 9.7 ms, the Gemma 26B decode);
  - per-prefill-token delay (default 1 ms/token, the measured ~1000 tok/s);
  - injected faults (error mid-stream, stall).
- **It simulates the KV:** it keeps the "cached ids" and applies the same ring / state rules from the manifest. So
  `cached_tokens`, slot selection and snapshot logic are tested without a GPU.
- **Modes:**
  - deterministic replay;
  - "echo" (returns a hash of the prompt ids: catches template / tokenize drift between turns);
  - "fuzz" (random valid id streams incl. multi-byte UTF-8 and special tokens).

### 8.2 Test layers

1. **Unit (Catch2 + pytest on the bindings):**
   - output parsers per family: goldens, id-by-id streaming == whole parse, Gemma args → JSON, UTF-8 splits,
     unterminated calls, parallel calls;
   - OpenAI request → template messages mapping (developer role, content parts, `null` content, `reasoning_content`
     replay, arguments string → object, `tool_call_id`);
   - SSE framing; error mapping; slot selection; snapshot bookkeeping.
2. **Protocol conformance (pytest, the official `openai` Python SDK and raw httpx):**
   - streaming and non-streaming; the first chunk role; constant `id`; `finish_reason` values;
   - the usage chunk with `cached_tokens`; `[DONE]`;
   - `stop` strings incl. ones spanning tokens and a held partial stop flushed at the end;
   - `max_tokens` / `max_completion_tokens` 0 / 1;
   - unknown fields ignored; invalid JSON → 400; context overflow → 400 with pi's pattern (stream and non-stream);
   - `n > 1` → 400 (unsupported, explicit);
   - `/v1/models`;
   - tool calls streamed (deltas reassemble to the non-stream result), `tool_choice` none / auto;
   - streamed == non-streamed output; same seed → same output.
3. **Disconnect and concurrency:**
   - client closes mid-prefill and mid-decode → cancel within one prefill chunk / one token, the slot is reusable,
     the next request is correct;
   - two and four concurrent clients (queued, each gets its own correct stream);
   - pi-style retry after an error;
   - slow client (a full socket buffer never stalls the engine thread).
4. **pi itself, end to end:**
   - pi has a print / JSON mode for scripted runs (check its CLI for `-p` / `--mode json` in phase 2);
   - a fixed task in a temp git repo: read a file, edit it, run a command, answer;
   - checks: tools executed, files changed as scripted (mock), no turn errors, cancel via SIGINT works.
5. **Correctness vs llama-server (phases 4 and 6, real models):**
   - the same request → the same prompt ids (`/tokenize` / our debug echo);
   - greedy outputs equal, or a first difference at a near-tie (the E2E rule);
   - tool-call JSON equal for the same output ids;
   - a multi-turn tool conversation: per-turn `cached_tokens` ≥ llama-server's, and outputs identical to a
     cold-prefill run of ours.
6. **Tool-call accuracy (phase 6, information only):** a BFCL subset through our endpoint
   ([BFCL](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard),
   `--skip-server-setup`), vs llama-server on the same GGUF. It catches parser bugs that show up as accuracy drops.

Reference suites to read (not copy):
- llama.cpp `tools/server/tests/unit/test_chat_completion.py`, `test_completion.py` (incl. `test_cancel_request`, the
  streaming stop-string regression [#13780](https://github.com/ggml-org/llama.cpp/issues/13780)) and
  `test_tool_call.py`;
- `tests/test-chat.cpp`;
- vLLM `tests/tool_parsers/common_tests.py` and `tests/entrypoints/openai`.

**Rule from the CLAUDE.md test rules:** long-running live checks run open-ended loops, never self-chosen iteration
caps. pi runs are scripted CLI runs, not GUI automation.

---

## 9. Design

### 9.1 Components

```
src/text/output_parser.{h,cpp}   OutputParser per family (gemma4, hermes_json, qwen_xml, llama3_json); events on ids
src/text/serve_engine.{h,cpp}    ServeEngine: model + N Sessions (slots) + request queue + one engine thread +
                                 cancellation + snapshot policy + stats; engine interface also implemented by MockEngine
src/text/openai_map.{h,cpp}      OpenAI request JSON -> GenerateRequest (messages, kwargs, sampling, stops, tools);
                                 events -> OpenAI chunk JSON (pure functions, unit-tested)
tools/lokinfer_server.cpp        HTTP shell (or a Rust crate under tools/ if the user picks Rust): routes, SSE,
                                 disconnect watch, flags
tests/unit/test_text_output_parser.cpp, tests/python/test_serve_*.py
bench/e2e/workers/openai_http_worker.py
```

Pipeline changes (small, generic):
- a ring snapshot (generalizing `state_snapshot`);
- `Session::reusablePrefix(ids)`;
- per-request "emit raw ids" for the parser (already possible via `onToken` + `tokenBytes(id, false)`);
- a `tool_call` finish;
- optionally a rendered-message / segment cache.

### 9.2 Threads and data flow

**HTTP threads** (cpp-httplib pool, or one kqueue loop)
- Parse the JSON, validate, map to template messages.
- **Render + tokenize** (`TextModel::renderIds`; verify it is safe to call from several threads, i.e. no mutable
  caches; otherwise serialize it in the engine).
- Enqueue the request.
- Write `200` + SSE headers + the role chunk immediately.
- Then wait on the request's output queue (condvar) and write each SSE event as it arrives.

**Disconnect watcher**
- kqueue `EV_EOF` / poll on each streaming socket, or a failed write → set the request's `cancel` atomic.
- `Session::generate` checks it once per token and between prefill chunks.
- Expected stop latency: one decode step (~10 ms), or the rest of one prefill chunk. A 1024-row chunk is ~1 s on
  Gemma 26B; the knob `prefill.chunk` trades this off, and a smaller cancel granularity inside a chunk is not
  possible.

**Engine thread**, exactly one; it owns the GPU work. For each request:
1. pick a slot (4.5);
2. `generate()` with `promptIds`;
3. `onToken` → `OutputParser` → events → SSE bytes into the request's queue (no socket I/O on this thread).

Parser work is µs-scale and overlaps the next GPU step thanks to the pipelined decode.

**Queue:** FIFO, one generation at a time. lokinfer's graphs are batch-1 decode; continuous batching is out of scope
for a single user, and a second request waits. A `/slots`-like status endpoint shows the queue.

**Stats per response** (debug extension fields, llama.cpp-style `timings`):
- `cached_tokens`, `prefilled_tokens`;
- the snapshot restored;
- render / tokenize / prefill / decode ms, TTFT, TPOT;
- the server-side stamps (CLOCK_UPTIME_RAW, as the pipeline's), so client and server timings can be split.

### 9.3 Request mapping (OpenAI → lokinfer)

**Messages**
- `system` / `developer` → `system`, unless the template knows `developer`.
- Content parts → joined text. Images → 400 "not supported" (or a placeholder, matching pi's text-only models).
- Assistant `tool_calls[].function.arguments` (JSON string) → parsed object for the template, per family need.
  Invalid JSON → keep the raw string, plus a warning.
- `reasoning_content` / `reasoning` → the template's reasoning field.
- `tool` messages → the template's tool role (it renders Gemma's in-turn `<|tool_response>`).

**Generation knobs**
- `tools` → template `tools`.
- `chat_template_kwargs` → `templateKwargs` (S2: an allow-list `enable_thinking`, `preserve_thinking`, `reasoning_effort`; S4: every key except the server-set `messages`, `tools`, `add_generation_prompt`, `bos_token`, `eos_token`, like llama.cpp).
- `reasoning_effort` → `enable_thinking`.
- `max_completion_tokens` / `max_tokens` → `maxOutputTokens`, capped by ctx.
- `temperature` / `top_p` / `top_k` / `min_p` / `seed` / `presence_penalty` / `frequency_penalty` → `SamplingParams`.
  Absent → the model's `e2e_options` defaults (generation_config).
- `stop` (string or list) → `stopStrings`.
- Extensions: `ignore_eos` (benchmarks), `cache_prompt: false`.

**Overflow:** prompt + 1 > ctx → 400 `"the request exceeds the available context size (N tokens > ctx M)"`, which
matches pi's overflow regex.

### 9.4 Correctness rules

- Prefix-reused output == cold output (greedy), per family and per mode: the existing E2E "warm == cold" rule.
- The parser never emits a partial name. Argument fragments concatenate to valid JSON.
- Content never contains template markers.
- Every request ends with exactly one `finish_reason` chunk, then usage, then `[DONE]`, or an error event.

---

## 10. Phase plan (S2-S7)

**Rules for every step:**
- each step starts with its own targeted online research (CLAUDE.md);
- the docs/todo.md ↔ perf/todo.json sync applies;
- the user decides C++ vs Rust (Q2) before S2 starts.

### S2: first implementation on the mock model

**Milestones**
1. `OutputParser`: gemma4 + hermes_json first, with unit goldens.
2. `openai_map` + SSE framing, with unit tests.
3. `ServeEngine` with `MockEngine` (scripted ids, timings, simulated KV / ring rules, faults), slots, queue, cancel.
4. HTTP shell: `/v1/chat/completions` (stream + non-stream), `/v1/models`, `/health`, errors.
5. pytest conformance suite (8.2 layers 2-3) on the mock.
6. pi end to end on the mock (scripted tool loop).

**Exit:** all conformance tests green; pi completes the scripted task; cancel works (mock GPU stops within one token).

**Perf, measured with the mock at a 0 ms token delay:**
- server cost per token (engine event → client read) p50 ≤ 100 µs, p99 ≤ 300 µs;
- connect → role chunk ≤ 1 ms;
- disconnect → cancel flag ≤ 10 ms.

### S3: optimize the server path; compare with other servers

**Steps**
- Profile the per-token path (`prof-lokinfer sample` on the server process), allocations per token, JSON
  build / parse of large requests (100k tokens).
- Render + tokenize cost at 10k / 50k / 100k tokens: build the rendered-message / segment cache if it is > 1% of a
  typical warm turn.
- Compare transport overhead against llama-server and mlx-lm server, all with mock-like fixed workloads where
  possible:
  - llama-server on a tiny GGUF (e.g. stories260K / a 0.5B) to isolate the server path;
  - our mock at the same token rate.
- Add the generic HTTP worker to bench/e2e (7.4).

**Targets**
- per-token server overhead ≤ 50 µs p50;
- render + tokenize of a 50k-token conversation ≤ 20 ms;
- request parse of a 400 KB body ≤ 2 ms.

### S4: a super-small real model

**Model:** Llama 3.2 1B Instruct (already ported; scenarios exist; re-export ~1 min, 2.5 GB; its model folder is
currently empty). It is the fastest way to a real GPU path. Its tool format is JSON (`llama3_json` parser) and its tool
use is weak, so correctness checks are parser-level and against llama-server on the same ids.
- If a small model with a Gemma-style tool format is wanted, Gemma 4 E2B would need a port (Q4).

**Work**
- Real `Session` behind `ServeEngine`; slots; snapshots for rings are not needed (Llama is linear).

**Tests**
- 8.2 layer 5 vs llama-server (the same f16 GGUF of the 1B): prompt ids equal; greedy outputs equal or a near-tie;
  `cached_tokens` per turn.
- Multi-turn warm == cold.
- Cancel frees the GPU (watch `Session` stats).

**Perf targets (through HTTP)**
- TPOT within 1% of `lokinfer-decode`'s TPOT for the same request;
- TTFT within 1 ms + render/tokenize of in-process TTFT;
- faster than llama-server and mlx-lm server through HTTP on the cold, warm and agentic-replay workloads.

### S5: optimize (small model)

- Close any gap vs llama-server / mlx-lm found in S4, with Level-style per-component tables: receive / parse,
  render, tokenize, LCP + slot pick, prefill, decode, per-token emit, write.
- Host-RAM session swap if replays show slot evictions.
- Report wins vs the fastest reference on every cell.

### S6: Gemma 4 26B-A4B (the target)

**Prerequisite:** the Gemma 26B GGUF, fold and model folder are not on disk any more (`~/.cache/lokinfer/` has no
gemma4moe entries, and 57 GB is free). Re-download the 14.2 GB GGUF, re-fold, re-export (~6 s). Plan the disk (memory:
"Disk space for models").

**Work**
- ctx size decision (Q3) and its decode / prefill measurements at depth (C = 32k / 64k / 128k: not yet measured).
- The `gemma4` parser on real outputs.
- **Ring snapshots** (4.3) with the warm == cold test, thinking on and off.
- pi `models.json`; pi end to end on real coding tasks in a scratch repo.
- BFCL subset vs llama-server.

**Perf targets**
- a tool-loop turn prefills only the new tokens + ≤ 32;
- a new user turn with thinking on re-prefills only the previous loop (never the whole conversation);
- TPOT through HTTP within 1% of in-process;
- #1 vs llama-server (same GGUF) and mlx-lm server (MLX QAT copy) on cold, warm and agentic-replay cells.

### S7: optimize (Gemma 26B)

- Long-context decode / prefill (if C ≥ 32k is slow, it becomes kernel work under the normal L1 → L2 → L3 rules).
- Snapshot policy tuning, host-RAM swap, prefill chunk size vs cancel latency.
- Speculative decoding is out of scope unless asked (details doc open question).

---

## 11. Open questions for the user

- **Q1. Binary name.** `lokinfer-serve` is taken by the remote executor (`tools/lokinfer_serve.cpp`). Options: name the
  new one `lokinfer-server` / `lokinfer-openai`, or rename the remote executor.
- **Q2. C++ or Rust** for the HTTP shell (section 6). Recommendation: C++. Perf is equal either way.
- **Q3. Context size for pi** with Gemma 4 26B: 32k, 64k or 128k? (KV 0.6 / 1.25 / 2.5 GiB per session + the 400 MiB
  ring; long-context speed unmeasured.) pi's `contextWindow` must match.
- **Q4. The phase-4 "super-small" model:** Llama 3.2 1B (ported, JSON tools, weak), or port a small Gemma 4 (E2B) /
  Qwen3 0.6B first to exercise a native tool format on a real model?
- **Q5. Thinking default for coding with Gemma 4:** on (better answers; needs the ring snapshots) or off (cheaper
  reuse)? Also: allow an opt-in "keep thoughts in history" mode (non-reference)?
- **Q6. `tool_choice: required` / named:** soft (prompt only), or build grammar-constrained decoding later?
- **Q7. Results:** a separate "server" results page / section next to perf/e2e.html, ranked vs llama-server and
  mlx-lm server through HTTP?
- **Q8. Slots:** default 2 sessions OK (memory vs keeping the main conversation warm during pi compaction)?

---

## Sources

pi
- pi-ai openai-completions provider: https://github.com/badlogic/pi-mono/blob/main/packages/ai/src/providers/openai-completions.ts
  (read from the installed 0.73.1 `dist/`)
- pi docs: https://unpkg.com/@mariozechner/pi-coding-agent@0.73.1/docs/models.md, https://pi.dev/docs/latest/custom-provider
- openai-node chat completion types: https://github.com/openai/openai-node/blob/master/src/resources/chat/completions/completions.ts
- OpenAI error codes: https://developers.openai.com/api/docs/guides/error-codes

llama.cpp
- server README / README-dev: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md,
  https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README-dev.md
- slot scheduling and prompt cache: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-slot-sched.cpp
- server context / queue / http: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-context.cpp,
  https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-queue.cpp,
  https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-http.cpp
- vendored cpp-httplib NODELAY: https://github.com/ggml-org/llama.cpp/blob/master/vendor/cpp-httplib/CMakeLists.txt
- PRs: #9866 cache-reuse, #13194 / #13833 SWA cache, #15293 context checkpoints, #16382 hybrid checkpoints, #16391
  cache-ram, #20288 checkpoint placement, #24176 message spans, #12379 streaming tool calls, #17136 PEG parser,
  #18675 autoparser, #18462 own Jinja engine, #32232 Gemma 4 tool call during thinking
  (https://github.com/ggml-org/llama.cpp/pull/<n>)
- Gemma 4 parser: https://github.com/ggml-org/llama.cpp/blob/master/common/parsers/gemma4.cpp
- autoparser: https://github.com/ggml-org/llama.cpp/blob/master/docs/autoparser.md
- server vs CLI speed: https://github.com/ggml-org/llama.cpp/issues/9013
- tests: https://github.com/ggml-org/llama.cpp/tree/master/tools/server/tests,
  https://github.com/ggml-org/llama.cpp/blob/master/tests/test-chat.cpp, stop-string regression
  https://github.com/ggml-org/llama.cpp/issues/13780
- k6 bench: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/bench/README.md

mlx-lm, vLLM, SGLang, Ollama, LM Studio
- mlx-lm server and prompt cache: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/server.py,
  https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py, batching
  https://github.com/ml-explore/mlx-lm/pull/626, Gemma 4 tool parser
  https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tool_parsers/gemma4.py, server v2
  https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER_V2.md
- vLLM: https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/async_llm.py,
  https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/output_processor.py,
  https://github.com/vllm-project/vllm/blob/main/docs/design/prefix_caching.md,
  https://github.com/vllm-project/vllm/tree/main/vllm/parser, perf blog https://blog.vllm.ai/2024/09/05/perf-update.html,
  V1 blog https://blog.vllm.ai/2025/01/27/v1-alpha-release.html, stream interval
  https://github.com/vllm-project/vllm/pull/27869, Rust front-end RFC https://github.com/vllm-project/vllm/issues/40846,
  reasoning outputs https://docs.vllm.ai/en/latest/features/reasoning_outputs.html
- SGLang: https://lmsys.org/blog/2024-01-17-sglang/, https://arxiv.org/abs/2312.07104,
  https://pytorch.org/blog/lightseek-smg/
- Ollama: https://github.com/ollama/ollama/blob/main/openai/openai.go, https://github.com/ollama/ollama/pull/16031,
  https://github.com/ollama/ollama/blob/main/mlxrunner/prefix_cache.go, https://docs.ollama.com/api/openai-compatibility
- LM Studio: https://lmstudio.ai/docs/developer/openai-compat/tools, https://lmstudio.ai/docs/app/api-changelog
- server overhead comparison: https://dev.to/deepu105/how-fast-is-llamastash-overhead-throughput-and-a-fair-comparison-with-ollama-and-lm-studio-2e7c

Gemma 4
- prompt format: https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4
- function calling: https://ai.google.dev/gemma/docs/capabilities/text/function-calling-gemma4
- template / config: https://huggingface.co/google/gemma-4-26B-A4B-it/blob/main/chat_template.jinja,
  https://huggingface.co/google/gemma-4-26B-A4B-it/blob/main/config.json

C++ / Rust
- cxx: https://cxx.rs/, https://cxx.rs/binding/fn.html, https://cxx.rs/async.html
- autocxx (archived): https://github.com/google/autocxx
- Corrosion: https://corrosion-rs.github.io/corrosion/
- TGI llama.cpp backend: https://github.com/huggingface/text-generation-inference/tree/main/backends/llamacpp
- TGI chat templates (minijinja): https://github.com/huggingface/text-generation-inference/blob/main/router/src/infer/chat_template.rs
- minijinja compatibility: https://github.com/mitsuhiko/minijinja/blob/main/COMPATIBILITY.md
- llama-cpp-rs build: https://github.com/utilityai/llama-cpp-rs/blob/main/llama-cpp-sys-2/build.rs
- mistral.rs: https://github.com/EricLBuehler/mistral.rs, https://docs.rs/mistralrs-server-core
- cpp-httplib CVEs: https://nvd.nist.gov/vuln/detail/CVE-2025-53628, https://nvd.nist.gov/vuln/detail/CVE-2025-53629,
  https://nvd.nist.gov/vuln/detail/CVE-2025-46728, https://nvd.nist.gov/vuln/detail/CVE-2025-0825
- JSON library benchmarks: https://github.com/stephenberry/json_performance
- cgo call cost: https://go.dev/issue/42469; tokio channel latency: https://github.com/tokio-rs/tokio/discussions/3046
- Metal command queue thread safety: https://developer.apple.com/library/archive/documentation/Miscellaneous/Conceptual/MetalProgrammingGuide/Cmd-Submiss/Cmd-Submiss.html
- TechEmpower Round 23 (context only; throughput at high concurrency):
  https://www.techempower.com/blog/2025/03/17/framework-benchmarks-round-23/

Benchmarking and testing
- vLLM bench: https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py,
  https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/lib/endpoint_request_func.py,
  https://docs.vllm.ai/en/latest/benchmarking/cli/,
  https://github.com/vllm-project/vllm/blob/main/benchmarks/multi_turn/README.md
- GuideLLM: https://github.com/vllm-project/guidellm; AIPerf: https://github.com/ai-dynamo/aiperf,
  https://docs.nvidia.com/aiperf/v0.14.0/getting-started/migrating-from-gen-ai-perf
- llama-benchy: https://github.com/eugr/llama-benchy; llmperf (archived): https://github.com/ray-project/llmperf
- SGLang bench_serving: https://docs.sglang.io/docs/developer_guide/bench_serving
- AgentReplay: https://arxiv.org/abs/2609.32283; agentic traces:
  https://huggingface.co/datasets/modal-labs/autoinference-agentic-mix-v1
- client overhead: https://arxiv.org/html/2605.24217v2
- Apple Silicon comparisons: https://arxiv.org/abs/2511.05502, https://arxiv.org/abs/2609.19169,
  https://hardnumbers.dev/articles/mlx-vs-llama-cpp-on-apple-silicon-same-model-two-engines
- vLLM tool parser tests: https://github.com/vllm-project/vllm/blob/main/tests/tool_parsers/common_tests.py
- BFCL: https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard
- small models: https://huggingface.co/Qwen/Qwen3-0.6B, https://huggingface.co/google/functiongemma-270m-it,
  https://huggingface.co/HuggingFaceTB/SmolLM3-3B

lokinfer
- docs/text-pipeline.md; docs/how-to-port-transformer-model-details.md (Sliding-window layers, Multi-turn reuse, History
  rewriting, Text Templates, The Generation Loop, E2E Text Models results Dashboard, Tokenizer performance);
  docs/impl-notes/gemma4-26b-e2e-plan.md; docs/models/gemma4-26b.md; include/lokinfer/text/pipeline.h; bench/e2e/README.md
