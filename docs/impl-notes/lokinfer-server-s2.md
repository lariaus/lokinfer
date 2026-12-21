# lokinfer-server S2: the OpenAI-compatible server on a mock model

Phase S2 of the server plan (docs/impl-notes/lokinfer-serve-research.md section 10). Goal: an OpenAI-compatible
`/v1/chat/completions` server in C++, written against an engine interface that the real text pipeline implements later
(Gemma 4 26B first), proven on a mock model: conformance tests, pi end to end, and the S2 perf targets. Diary:
docs/optimization-diaries/lokinfer-server.md. Date: 2026-12-21.

## Exit criteria

| criterion | status |
|---|---|
| all conformance tests green | 35 / 35 (`tests/python/test_server_conformance.py`), 10 repeated runs green |
| pi completes the scripted task | yes: read -> edit -> bash -> answer, files changed as scripted (`tests/python/test_server_pi_e2e.py`) |
| cancel works (mock stops within one token) | yes: 0 tokens after the cancel flag in 30 / 30 bench runs; pi SIGINT cancels the job |
| per token p50 <= 100 us, p99 <= 300 us | met (table below) |
| connect -> role chunk <= 1 ms | met: p50 0.43 ms, p99 0.96 ms on a new connection; 0.10 / 0.20 ms on a kept-alive one |
| disconnect -> cancel flag <= 10 ms | met: p50 1.45 ms, max 2.5 ms |

## What was built

```
include/lokinfer/text/output_parser.h   src/text/output_parser.cpp    OutputParser: ids -> content / reasoning / tool calls
include/lokinfer/server/openai.h        src/server/openai.cpp         request validation + normalization, SSE / body writers
include/lokinfer/server/engine.h        src/server/engine.cpp         Model / Slot interface, ServeEngine (slots, FIFO, cancel)
include/lokinfer/server/mock.h          src/server/mock.cpp           the mock model
tools/lokinfer_server.cpp                                             HTTP shell (binary lokinfer-server)
bench/server/sse_bench.cpp                                            perf client (binary lokinfer-server-bench)
tests/unit/test_text_output_parser.cpp, test_server_openai.cpp, test_server_engine.cpp   Catch2 (32 cases)
tests/python/test_server_conformance.py, test_server_pi_e2e.py, _server_util.py         pytest (37 cases)
tests/data/server/{conformance,pi_loop,bench}.json                    mock scripts
```

CMake: `lokinfer_server_core` (static, exception-free like the other core libraries) holds openai / engine / mock;
the parser is in `lokinfer_text`. `lokinfer-server` and `lokinfer-server-bench` are dev tools. `lokinfer_server_tests`
is a small Catch2 target with the three server test files only (fast iteration); the same files are also in
`lokinfer_unit_tests`. The binary name is `lokinfer-server`: `lokinfer-serve` stays the remote executor.

### Usage

```
cmake --build build --target lokinfer-server
build/lokinfer-server --mock tests/data/server/pi_loop.json --port 8080 --verbose
```

pi (`~/.pi/agent/models.json`, or any dir through `PI_CODING_AGENT_DIR`); no `compat` block is needed, the server
accepts pi's full-OpenAI defaults:

```json
{"providers": {"lokinfer": {"baseUrl": "http://127.0.0.1:8080/v1", "api": "openai-completions", "apiKey": "local",
  "models": [{"id": "mock-gemma4", "reasoning": true, "input": ["text"], "contextWindow": 32768, "maxTokens": 4096}]}}}
```

Flags: `--host` (127.0.0.1), `--port` (0 = any free port; the ready line on stdout names it), `--slots` (2),
`--threads` (16), `--max-queue` (64), `--reasoning-key reasoning_content|reasoning`, `--poll-ms` (2),
`--mock-token-ms`, `--mock-prefill-us`, `--model-id`, `--verbose`. `--model DIR` is refused until S4.

Routes: `POST /v1/chat/completions` (also `/chat/completions`), `GET /v1/models`, `GET /health`, `GET /lk/stats`
(queue, slots and their cached tokens, the last 64 cancellations with `cancel_ns` / `stop_ns` stamps).

Request extensions: `ignore_eos`, `cache_prompt: false`, `user` / `X-Session-Id` (slot affinity), `lk_stamps: true`
(each SSE event is preceded by a comment `: lk_t <ns>`, the engine-side time it was produced: the perf client's clock).
Response extension: `timings` next to `usage` (cache_n, prompt_n, prompt_ms, predicted_n, predicted_ms, queue_ms).

## Design and decisions

### Threads and data flow

- **HTTP threads** (cpp-httplib pool, 16): parse the JSON, validate, normalize the messages, render + tokenize
  (`Model::renderIds`, thread-safe), check the context (400 before any byte goes out), queue the job. A stream then
  writes the role chunk at once and loops inside one content-provider call: it waits (untimed) on the job's condvar,
  takes every pending event, writes them in **one** `write()` and repeats. Events coalesce only when the client is
  behind; at decode speeds every token is its own write.
- **Engine thread** (exactly one): picks a slot, runs `Slot::generate`. Per generated id, inside `onToken`, it runs the
  `OutputParser` and the stop strings and appends the events (with a `nowNs` stamp) to the job's channel. This keeps
  `finish_reason`, `completion_tokens` and stop strings exact (the engine stops on the very token that matched). No
  socket I/O on this thread: a slow client never stalls generation (tested with a 4 KB receive buffer).
- **Watcher thread**: disconnect detection for every open request in one place. Every `--poll-ms` (only while
  requests are open) it calls each request's `is_connection_closed()` and cancels the job of a closed one (flag +
  condvar notify). A failed write and the provider's resource releaser (`success == false`, also when the stream never
  started) cancel too. The engine checks the flag once per token and between prefill chunks.
  - Why not a timed wait in each HTTP thread (the first version, llama.cpp's approach with a 1 s timeout): the 2 ms
    timed wake-ups of the token-path thread cost +70 us p50 per token at a 10 ms token pace (148 vs 77 us with a 50 ms
    poll). With the watcher the HTTP thread sleeps untimed: 48 us p50.

### Engine interface (model-agnostic)

`Model` (info: id, ctx, stop ids, output format; `vocab()`; `renderIds(messages, tools, kwargs)`; `newSlot()`) and
`Slot` (`reusablePrefix(ids)` with no GPU work, `cachedTokens()`, `generate(SlotRequest)`, `reset()`). `SlotRequest`
mirrors `lk::text::GenerateRequest`'s generation fields (prompt ids, max tokens, ignore_eos, keep cache, sampling,
`cancel`, `onToken`), so the S4 adapter is: `renderIds` = `TextModel::renderIds`, a `Slot` = a `Session` (+ the
`reusablePrefix` query the research doc asks for), `vocab()` = `TokenizerVocab`, the output format from the manifest
(`reasoning` + a new `tool_format` key). `SlotRequest::messages` is informational (only the mock's script reads it).

Slot choice (research doc 4.5): the `user` key's slot, else the slot with the largest usable reuse if >= 10% of the
prompt, else an empty slot, else the least recently used. Default 2 slots.

### OutputParser (`lk::text`, research doc 5.3)

- Works on ids with raw bytes (`Vocab::bytes`, special tokens included), so Gemma 4's `<|tool_call>` / `<|"|>` are
  visible; one pass per id, no re-parse and diff (vLLM's Gemma 4 streaming parser re-parses and has open chunk-split
  and leaked-delimiter bugs, vllm#42696 / #44522).
- **gemma4**: `call:NAME{` header (name emitted whole, once), then a char-level translator over an object / list stack:
  bare, `"`, `'` and `<|"|>` keys (llama.cpp's gemma4 parser accepts the same set), `<|"|>` strings JSON-escaped,
  numbers / booleans / null copied, a bare word that is not a JSON scalar becomes a string. Argument fragments are valid
  JSON prefixes, so pi's partial-JSON parser shows them live. A tool-call open marker also ends an unclosed thought.
- **hermes_json**: a JSON scanner over the body finds `name` and streams the `arguments` value's raw JSON text (held
  until the name is known; stringified arguments are decoded at the end; no arguments = `{}`).
- Reasoning: `ReasoningSplitter` (start state from the prompt), with whitespace at the block edges trimmed (Qwen writes
  `<think>\nR\n</think>\n\nA`; llama.cpp trims the same).
- Text deltas are whole UTF-8 characters; whitespace-only content between / after tool calls is dropped; special
  tokens never reach `content`.
- Malformed header -> the call's text becomes content. Closed before its braces -> the JSON is completed (counted as
  malformed). **Cut off by max_tokens / the context -> what was streamed stays (truncated JSON), finish `length`**:
  this is what the OpenAI API does, and it keeps "streamed == non-streamed". The research doc proposed turning it into
  content; that cannot be done once argument deltas were streamed. Open question below (pi runs tool calls whatever
  the stop reason).

### OpenAI mapping

Pure functions, unit-tested. Accepted and ignored: `store`, `strict`, `prompt_cache_key`, `prompt_cache_retention`,
`metadata`, `parallel_tool_calls`, unknown keys. `developer` -> system; content parts -> text joined with `\n`; image /
audio parts -> 400; assistant `arguments` (a JSON string) -> object for the template (kept as a string if not JSON);
`reasoning_content` / `reasoning` / `reasoning_text` -> `reasoning_content`; tool messages get `name` from the call
with the same id (Gemma 4 renders `response:NAME`). `reasoning_effort` maps to `enable_thinking` (`none` -> false)
unless `chat_template_kwargs.enable_thinking` is given (allow-list: enable_thinking, preserve_thinking,
reasoning_effort; superseded in S4: every key reaches the template except `messages`, `tools`,
`add_generation_prompt`, `bos_token`, `eos_token`). `max_completion_tokens` wins over `max_tokens`. Explicit 400s: `n != 1`, `logprobs`, a
`response_format` other than text, `tool_choice` required / named without tools or naming an unknown tool.
`tool_choice: none` turns tool parsing off (calls stay text); `required` / named are prompt-only (no grammar; Q6).

Chunks are written by hand into one string per write (no JSON tree per token). With `include_usage` every chunk has
`"usage": null` and a last chunk `choices: []` carries usage (+ `timings`), as the OpenAI reference documents.
Context overflow: 400, type `exceed_context_size_error`, code `context_length_exceeded`, message "the request exceeds
the available context size (N prompt tokens, M context), ..." (matches pi's `/exceeds the available context size/i`).
Errors after the stream started: `data: {"error": ...}` then the end of the body, no `[DONE]` (pi turns it into a turn
error). Engine faults are 500 `server_error`; a full queue is 503.

### HTTP library: cpp-httplib v0.72.0

The research doc's default (section 6.3); confirmed by the measurements below, so the kqueue alternative was not built
in S2. Vendored per Deps.cmake's convention (FetchContent of the release tarball, SHA256 pinned, `SOURCE_SUBDIR` to a
non-existent dir so only the header is used). `CPPHTTPLIB_TCP_NODELAY=true` and `set_tcp_nodelay(true)`; keep-alive max
count raised from 100 to 1e6 (pi keeps one connection; the default closed it every 100 requests). The tool target is
built with exceptions (cpp-httplib uses them); everything below it is `-fno-exceptions`.

Measured cost of the library itself: a trivial keep-alive `GET /health` round trip is 90-135 us p50 against an 18 us raw
loopback RTT; headers and the first SSE chunk leave in two writes ~50 us apart. Both are S3 items (below).

### The mock model

256 byte ids + the Gemma 4 and Qwen / Hermes special tokens (`Vocab` implementation); special tokens are matched
literally, every other byte is one id, so multi-byte UTF-8 characters are always split across ids. A chat renderer in
each format's style; the gemma4 one strips thoughts from assistant turns before the last user message, like the real
template, so prefix reuse diverges where it really would. Simulated KV: longest common prefix with
`lk::text::ringReusablePrefix` for script-declared rings (one token is always evaluated, as in llama.cpp). Prefill delay
per token in chunks (cancel between chunks), decode delay per token on a fixed schedule (no drift), scripted replies
matched on the last message (role / substring), native raw text or structured (reasoning, content, tool calls), echo
(a digest of the prompt ids), `end: none` (the reply repeats until max_tokens), filler after a stop id with
`ignore_eos`, faults (error after N tokens, stall). Script format: include/lokinfer/server/mock.h.

Deviation from the research doc 8.1: the mock does not load the real Gemma 4 tokenizer + template (not on disk; the
model folder was removed). Real-tokenizer coverage comes in S4 with the real `Model`; the parser already runs on
`TokenizerVocab` unchanged.

## Measurements (2026-12-21, M2 Max, a GPU benchmark running in another checkout, load average ~2)

Tool: `lokinfer-server-bench` (raw sockets, `CLOCK_UPTIME_RAW` like the server's stamps; one blocking reader, so the
client adds no event-loop latency). Server: `lokinfer-server --mock tests/data/server/bench.json --mock-token-ms D`.
"event -> read" = engine-side event stamp (`lk_stamps`) to the client's `recv()` return: the whole server path
(channel, wake-up, JSON, write) + loopback + the client wake-up.

| measurement | target | result |
|---|---|---|
| server cost per token at 0 ms token delay (send -> last event / tokens) | p50 <= 100 us | 0.3 us (2000 tokens), 0.2 us (20000 tokens), 5 runs each |
| per-token latency, event -> read, 1 ms token pace (3 x 3000 tokens) | p50 <= 100, p99 <= 300 us | p50 38.6, p90 48.8, p99 91.8, max 180.5 us |
| per-token latency, event -> read, 10 ms pace (Gemma 26B decode; 2 x 1000 tokens) | same | p50 47.7, p90 65.3, p99 107.1, max 180.1 us |
| connect -> role chunk, new connection (100 runs) | <= 1 ms | p50 428, p90 642, p99 960 us (of which `connect()` p50 298, p99 777 us) |
| request -> role chunk, kept-alive connection (pi's case, 100 runs) | (<= 1 ms) | p50 97, p90 119, p99 200 us |
| client close -> cancel flag set (30 runs, 5 ms tokens) | <= 10 ms | p50 1.45, p90 2.46, max 2.49 ms |
| client close -> engine stopped | (one token) | p50 4.94, max 6.07 ms; tokens generated after the flag: 0 in 30 / 30 |

Notes:
- At 0 ms delay the engine produces tokens far faster than any client reads them, so "event -> read" there is backlog
  (p50 363 us at 2000 tokens, 2.6 ms at 20000) rather than a per-token cost; the cost per token is the amortized wall
  time (events are batched into large writes when the client is behind: 20000 events, ~4.6 MB of SSE, in ~5 ms).
- The first per-token measurement at a 10 ms pace was p50 124 / p99 260 us (and 148 / 326 in a longer run): the
  per-stream 2 ms timed wait. The watcher thread (above) brought it to 48 / 107 us.
- `connect()` on this Mac is OS time: a bare Python listener measured the same (p50 173 us back to back, ~650 us when
  connections are 2 ms apart, idle wake-up). With connections spaced 2 ms apart connect -> role was p50 0.95-1.03 ms,
  of which the server's part (connected -> role) is ~0.23-0.34 ms. pi reuses its connection, so the kept-alive row is
  the one it sees.
- These are well inside the research doc's S1 micro-benchmark range (cpp-httplib 64-66 us p50 at a 10 ms pace).

## Tests

| suite | command | result |
|---|---|---|
| Catch2 (parser 15, openai 8, engine 9) | `build/lokinfer_server_tests` | 32 cases, 18124 assertions, all pass; engine cases 30 x repeated: 0 failures |
| conformance | `pytest tests/python/test_server_conformance.py` | 35 passed (0.6-1 s); 10 x repeated: 0 failures |
| pi end to end (slow tier) | `pytest tests/python/test_server_pi_e2e.py --run-slow` | 2 passed (2.6 s); 5 x repeated: 0 failures |

The pytest files use the standard library only (http.client, raw sockets), find the binary through
`LOKINFER_SERVER_BIN`, `LOKINFER_BUILD_DIR`, `build-server/` or `build/`, and skip when it is not built. The pi test
finds pi through `LOKINFER_PI_BIN` or PATH, runs it with `-p --mode json`, stdin from /dev/null (pi reads a non-TTY
stdin and waits otherwise) and `PI_CODING_AGENT_DIR` pointing at a temp dir.

## Open items for S3 and later

- **cpp-httplib overhead** (S3): ~90-135 us per keep-alive request round trip vs 18 us RTT; headers and the role chunk
  in two writes (~50 us apart); an `is_peer_alive` probe per provider call. A small kqueue server (research doc 6.3)
  could remove all three; profile first (`prof-lokinfer sample`).
- **Truncated tool calls** (cut by max_tokens): finish `length` with the truncated arguments, as OpenAI does; pi
  executes tool calls whatever the stop reason. Alternatives: an error event, or holding a call's deltas until it is
  closed (no live arguments). Needs a decision (below).
- **Render + tokenize per request** runs on the HTTP thread; measure at 10k-100k tokens in S3 (segment cache).
- Real model (S4): `Session::reusablePrefix`, the manifest's `tool_format`, `TokenizerVocab`, sampling params through
  `SlotRequest`, a ring snapshot for Gemma 4 thinking-on (research doc 4.3).
- `tool_choice: required` / named are prompt-only (no grammar), as decided.

## Sources

- pi 0.73.1 installed package: `@mariozechner/pi-ai` `dist/providers/openai-completions.js` (chunk parsing, tool deltas
  by index then id, `parseChunkUsage`, `mapStopReason`), `dist/utils/overflow.js` (overflow patterns),
  `@mariozechner/pi-coding-agent` `docs/models.md`, `docs/json.md`, `dist/config.js` (`PI_CODING_AGENT_DIR`),
  `dist/core/tools/edit.js` (edit tool schema).
- OpenAI chat API reference (streaming chunks, `include_usage`): https://developers.openai.com/api/reference/resources/chat
- llama.cpp: Gemma 4 parser https://github.com/ggml-org/llama.cpp/blob/master/common/parsers/gemma4.cpp; task queue
  https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-queue.cpp; server tests
  https://github.com/ggml-org/llama.cpp/blob/master/tools/server/tests/unit/test_chat_completion.py
- vLLM Gemma 4 tool parser docs https://docs.vllm.ai/en/stable/api/vllm/tool_parsers/gemma4_tool_parser/ and streaming
  issues https://github.com/vllm-project/vllm/issues/42696, https://github.com/vllm-project/vllm/issues/44522
- cpp-httplib v0.72.0: https://github.com/yhirose/cpp-httplib (README; `httplib.h` `write_content_chunked`,
  `is_connection_closed`, `ThreadPool`, keep-alive defaults)
- Measurement method: IETF draft "LLM Benchmarking Methodology" (record each chunk's arrival, microsecond resolution)
  https://datatracker.ietf.org/doc/html/draft-gaikwad-llm-benchmarking-methodology; client-side bias
  https://arxiv.org/html/2605.24217v2
- The S1 research: docs/impl-notes/lokinfer-serve-research.md
