# lokinfer-server architecture

How `lokinfer-server` (the OpenAI-compatible chat server, `tools/lokinfer_server.cpp`) is built inside: threads, the
path of one request, the scheduler, output parsing, the API surface, errors and cancellation, the mock model, and how
to extend it. The user side (build, run, options, pi setup, troubleshooting) is in `docs/server.md`. Design history
and measurements: `docs/impl-notes/lokinfer-serve-research.md` (the research and plan), `docs/impl-notes/lokinfer-server-s2.md` ..
`lokinfer-server-s6.md` (one file per phase), and the diary `docs/optimization-diaries/lokinfer-server.md`.

Not to be confused with `lokinfer-serve` (`tools/lokinfer_serve.cpp`), the remote executor used by the iPhone tools.

## 1. Components and source map

| layer | files | what it does |
|---|---|---|
| HTTP front | `tools/lokinfer_server.cpp` | argument parsing, cpp-httplib server and routes, request -> `Job`, SSE / JSON writing, the disconnect `Watcher`, `/lk/*` routes, the operator-new counter (`allocs` in `/lk/stats`) |
| OpenAI mapping | `include/lokinfer/server/openai.h`, `src/server/openai.cpp` | pure functions: `parseChatRequest`, `normalizeMessages`, the hand-written chunk / body / error writers. No I/O |
| engine | `include/lokinfer/server/engine.h`, `src/server/engine.cpp` | `ServeEngine`: the job queue, slots, slot choice, the single engine thread, per-token output parsing and stop strings, usage |
| real model | `include/lokinfer/server/text_engine.h`, `src/server/text_engine.cpp` | `loadTextModel`: a `lk::text::TextModel` folder as the engine's `Model`, one `lk::text::Session` per slot (`PipelineSlot`), batched decode |
| mock model | `include/lokinfer/server/mock.h`, `src/server/mock.cpp` | a scripted `Model` with no GPU (tests, protocol benches) |
| text pipeline | `include/lokinfer/text/pipeline.h`, `src/text/pipeline.cpp` | `TextModel` (folder load, render, tokenize), `Session` (KV + cached ids), `Generation` (step-wise prefill / decode) |
| output parsing | `include/lokinfer/text/output_parser.h`, `src/text/output_parser.cpp`, `reasoning.h/.cpp`, `stop.h/.cpp` | tool-call parsers, the reasoning split, stop strings |
| sampling | `include/lokinfer/text/sampler.h`, `src/text/sampler.cpp` | CPU sampler (temperature, top-k, top-p, min-p, penalties) for non-greedy requests |

CMake: `lokinfer_server_core` (static library: openai, engine, text_engine, mock; exception-free like the rest of the
core) and the `lokinfer-server` executable (built with exceptions: cpp-httplib uses them). cpp-httplib v0.72.0 is
fetched by `Deps.cmake` (release tarball, SHA256 pinned, header only). Unit tests: `lokinfer_server_tests` and
`lokinfer_unit_tests` (Catch2); bench tool: `lokinfer-server-bench` (`bench/server/sse_bench.cpp`).

## 2. Threads

| thread | count | runs | never does |
|---|---|---|---|
| HTTP workers | `--threads` (default 16, cpp-httplib `ThreadPool`) | JSON parse, `parseChatRequest`, render + tokenize (`Model::renderIds`, thread-safe), context check, `ServeEngine::submit`, then for a stream: wait on the job's channel, format SSE chunks, `write()` | GPU work, parsing model output |
| engine | exactly 1 (`ServeEngine::loop`) | admission, slot choice, every prefill chunk and decode step of every slot, `onToken` per generated id: `OutputParser`, `StopMatcher`, posting events to the job | socket I/O (a slow client never stalls generation) |
| watcher | 1 (`Watcher` in `tools/lokinfer_server.cpp`) | every `--poll-ms` (default 2 ms), only while requests are open: asks each open request's socket `is_connection_closed()` and cancels the job of a gone client | anything else |
| main | 1 | `listen_after_bind`; on SIGINT / SIGTERM stops the HTTP server, then `ServeEngine::shutdown()` | |

The GPU context (and its autorelease pool) belongs to the engine thread: at shutdown the engine drains its slots on
its own thread before exiting (draining from the main thread corrupted the pool at exit, S6).

### The job channel (engine -> HTTP handoff)

`Job` (`engine.h`) is shared by one HTTP thread and the engine:
- inputs are written by the HTTP thread before `submit()` and never touched again by it;
- `cancel` (atomic) is set by the HTTP side (`cancelJob`: also stamps `cancelNs` and notifies);
- the channel `events` (vector of `{OutputEvent, ns}`), `done`, `error`, `finish`, `usage` are guarded by `job.mu` and
  signalled with `job.cv`. The engine appends with `post()` (one lock + one notify per token batch); the HTTP thread's
  `Server::take()` waits **untimed** for events / done / cancel and swaps the whole vector out (no copy, no allocation
  in steady state).

A timed wait in each HTTP thread (the first S2 design) cost +70 us p50 per token at a 10 ms pace; the single watcher
thread replaced it (S2 notes "Threads and data flow").

## 3. One request, end to end

`POST /v1/chat/completions` (or `/chat/completions`), `Server::chat` in `tools/lokinfer_server.cpp`:

1. **JSON parse**: `lk::json::parse(req.body)`; invalid -> 400 `invalid JSON body`. Body limit 64 MiB
   (`set_payload_max_length`).
2. **`parseChatRequest`** (`openai.cpp`) validates and fills `ChatRequest` (fields: section 6). Messages go through
   `normalizeMessages`: `developer` -> `system`; content parts -> text joined with `\n` (image / audio parts -> 400);
   assistant `content: null` -> `""`; `tool_calls[].function.arguments` (a JSON string) -> the parsed object (kept as
   the raw string when it is not JSON); `reasoning_content` / `reasoning` / `reasoning_text` -> `reasoning_content`;
   a `tool` message gets `name` from the assistant call with the same `tool_call_id` (Gemma 4 renders
   `response:NAME`). `user` empty -> the `X-Session-Id` header (slot affinity key).
3. **Render + tokenize**: `Model::renderIds(messages, tools, templateKwargs)`. For the real model
   (`PipelineModel::renderIds`) the tools array is added to the template kwargs as `tools`, then
   `TextModel::renderIds(messages, kwargs, addGenerationPrompt=true, allowSpecialInUser=false)`: the folder's Jinja
   chat template (`src/text/jinja*.cpp`) renders segments; template text is encoded with special tokens parsed, user
   text holding a special-token string is encoded as plain text (`encodeTemplateSegments`). Template error -> 400
   `chat template: ...` (param `messages`).
4. **Context check**: `prompt ids + 1 > ctx` -> 400 `contextOverflow` (type `exceed_context_size_error`, code
   `context_length_exceeded`, message containing "exceeds the available context size", which pi matches to compact
   instead of retrying). Nothing has been written to the socket yet.
5. **Job**: prompt ids, normalized messages (only the mock reads them), max tokens, `ignore_eos`, `cache_prompt`,
   stop strings, sampling fields, seed, user, `parseTools` (false for `tool_choice: none`; for `llama3_json` also
   false when the request has no `tools`), `returnIds` (`lk_return_ids`).
6. **Submit**: `ServeEngine::submit` pushes to the FIFO unless `queued + running >= --max-queue` (default 64) -> 503
   `server_error` "the server is busy (request queue full), retry later".
7. **Response**: non-stream: the HTTP thread loops `take()`, accumulating events in a `MessageAccumulator`, then sends
   one `chat.completion` body (`completionBody`). Stream: headers (`text/event-stream`, `Cache-Control: no-cache`,
   `X-Accel-Buffering: no`), then inside one chunked content provider: the role chunk, then repeat {wait, take every
   pending event, format them all into one buffer, one `write()`} until done; at the end the finish chunk, the usage
   chunk (if `stream_options.include_usage`), the `: lk_output_ids` comment (if `lk_return_ids`), `data: [DONE]`.
   Events coalesce into one write only when the client is behind; at decode speed every token is its own write.

On the engine thread, in order:

8. **Admission** (`ServeEngine::loop`): while a queued job exists and fewer jobs are active than slots, `start(job)`:
   `chooseSlot` picks a slot (below); no idle slot -> the job goes back to the head of the queue (FIFO).
   `start` creates the job's `Active` record: an `OutputParser` (format from the model, the prompt ids decide the
   reasoning start state, hold-tool-calls on), a `StopMatcher` if the request has stop strings, and the `SlotRequest`
   with its `onToken` callback.
9. **Prefill begin** (`beginPrefill`, when it is the oldest job waiting to prefill): if another slot holds a longer
   reusable prefix of this prompt than the job's own slot (and >= `minReuseFraction` of the prompt), that prefix is
   copied into the job's slot first (`Slot::copyPrefixFrom` -> `Session::copyPrefixFrom`: host copies of the K / V
   rows, the GPU buffers are shared memory). Deferred to this point on purpose: two agents arriving together with the
   same system prompt then share the first one's freshly prefilled rows (SGLang defers such requests for the same
   reason). Then `Slot::begin` -> `Session::begin`.
10. **`Session::begin` / `Generation`** (`pipeline.cpp`): longest common prefix of the prompt with the session's
    cached ids (capped at P - 1: at least one row must run to get logits), then the KV-group rules: a ring group
    (sliding-window layers) is reusable only if the ring still holds the window before the prefix
    (`ringReusablePrefix`); state groups (recurrent state) only for an exact continuation or back to a snapshot
    (`stateReusablePrefix`). `keepCache` false (`cache_prompt: false`) -> no reuse. Then the chunked prefill.
11. **Prefill chunks** (`Generation::Impl::prefillChunk`, one per `Generation::step`): chunk = the manifest's
    `prefill_chunk` (capped at `prefillChunkWhileDecoding` = 512 when other slots are decoding). Non-final chunks run
    `prefill_kv.gpu` (KV writes only, no LM head) when the folder has it; the final chunk runs `prefill_tok.gpu`
    (token 0 straight from the GPU argmax, 8 bytes back) for a greedy request without logprobs, else `prefill.gpu`
    (the logits row back). The cancel flag is checked before each chunk.
12. **Decode** (`afterPrefill`, then `Generation::Impl::decodeStep`):
    - **Greedy** (temperature 0, no penalties: `SamplingParams::needsLogits()` false): the token-in / token-out ring.
      `decode.gpu` reads its input id from the session's GPU ring buffer (the previous step's output) and writes its
      argmax there. With pipeline depth 1 (the default) step i + 1 is enqueued (`runAsync`) before token i is read
      back, so the GPU never waits for the host: `waitCommit` waits on step i's ticket and commits its token while
      step i + 1 runs. A launched step whose token is discarded at the end still wrote K/V: the session keeps it.
    - **Sampled** (any non-greedy sampling): synchronous; each step runs the prefill graph on one token, copies the
      full logits row back and samples on the CPU (`sampleToken`, the request seed or a fresh random one). No
      pipelining and no batching: slower per token than greedy (a known limit, section 10).
13. **Per token** (`onToken`, set in `ServeEngine::start`): cancelled -> count `tokensAfterCancel`, return false
    (finish Interrupt). A stop id (unless `ignore_eos`) -> return true, the generation ends with finish Eos. Else
    record the id (`lk_return_ids`), `OutputParser::push(id)` -> events, `Active::route()` (content events through
    the `StopMatcher`; any other event first releases what the matcher holds, a match cannot span it), `post()` to
    the job. A completed stop string returns false (the generation stops on that very token).
14. **Finish** (`ServeEngine::finish`, after `Slot::done()`): `Slot::result()`, `OutputParser::finish` (releases held
    text; an unclosed held tool call is dropped), the matcher's held text, usage (prompt / completion / cached /
    reasoning tokens) and timings (`queue_ms` = start - submit, `prompt_ms` = prefill done - start, `predicted_ms` =
    end - prefill done), `finish_reason` (`length` for Length / Context; `tool_calls` if the parser completed a call
    and no stop string matched; else `stop`), the slot bookkeeping (last used, user, prompt length, cached count),
    then `done = true` and notify.

## 4. Slots and the scheduler

A slot is one conversation's KV cache (`PipelineSlot` = one `lk::text::Session`). `--slots` (default 2) slots are
created at start; each holds `ctx` positions for the linear (global) KV groups and its own rings.

### Slot choice (`ServeEngine::chooseSlot`, among idle slots; a busy slot can still be a copy source)

1. **Affinity**: an idle slot whose last user (`user` field or `X-Session-Id`) equals the job's.
2. **Warm**: the idle slot with the longest reusable prefix, if that prefix is >= `minReuseFraction` (0.10, like
   llama.cpp's `--slot-prompt-similarity`) of the prompt **and** covers the slot's last prompt up to its last
   `warmTailIds` (4) ids. The tail allowance exists because a template may render the generation prompt differently
   from the same turn in history (Gemma 4: the prefilled empty thought block is not part of the assistant turn in
   history, 4 ids). "Keeps >= 90 % of the slot" (llama.cpp's `f_keep` idea) was tried and rejected: a 1.6k shared
   system prompt is > 90 % of another agent's first turn, so it stole that agent's slot (S5.2).
3. **Cold**: an empty idle slot (a live conversation is never evicted while a slot is free); else the similar idle
   slot (reused in place); else the least recently used idle slot. `copyFrom` is set when another slot holds a longer
   similar prefix (applied later in `beginPrefill`, section 3 step 9).

### The round (`ServeEngine::loop`)

Decode-first rounds (vLLM's step with a prefill token budget; Sarathi-Serve's stall-free batching):
1. admit queued jobs while slots allow;
2. one decode step for every decoding slot: one slot -> `Slot::step(0)`; several -> `Model::decodeStep(slots)`. The
   real model groups the greedy, batchable ones (`Generation::batchable()`: ring running, depth >= 1, a `decode_b<n>`
   graph loaded) into one forward (`Generation::stepBatch` -> `launchGroup` runs `decode_b<n>.gpu` with every
   session's ring input, position and caches); sampled slots step one by one;
3. one prefill chunk for the oldest job still prefilling (capped at `prefillChunkWhileDecoding` = 512 ids when
   something was decoding this round, else the model's own chunk);
4. finish the jobs whose slot is done.

The batched forward is not batch-invariant on every model: the few-row GEMMs sum in another order than the one-row
GEMV, so a greedy stream run next to another can split from the same request run alone at a near-tie (seen on Gemma 4
26B; the 1B is identical; S6 step 2). A batched round costs ~1.9-2x a single step on the 26B MoE (2 rows read mostly
different experts), so 2 clients gain little aggregate throughput there.

`LOKINFER_SERVER_TRACE=<file>`: one JSON line per round (`t`, `decode` = slots decoded, `decode_ms`,
`prefill_slot`, `cap`, `prefill_ms`, `active`); zero cost when unset. With one decoding slot the round period equals
the decode forward (S5: 11.06 vs 11.05 ms on the 1B).

## 5. Output parsing: reasoning, tool calls, stop strings

`lk::text::OutputParser` works on token ids with their raw bytes (`Vocab::bytes`, special tokens included: Gemma 4's
tool markers and string delimiter are special tokens). One pass per id, no re-parse-and-diff.

### Reasoning (`ReasoningSplitter`, manifest key `reasoning`)

`{"open": "<|channel>", "close": "<channel|>", "label": "thought\n"}` (Gemma 4) or `{"open": "<think>", "close":
"</think>"}` (Qwen3.x). The start state comes from the prompt: a prompt whose last open marker is not closed starts in
reasoning. Marker ids are consumed; the label is removed from each block's text; whitespace at the block edges is
trimmed. A tool-call open marker also ends an unclosed reasoning block. Reasoning text is sent as `reasoning_content`
(or `reasoning`, `--reasoning-key`) and counted in `completion_tokens_details.reasoning_tokens`. A label still held
when generation ends is dropped (Gemma 4 sometimes ends its turn right after `<|channel>thought`, S6.1).

### Tool-call formats (manifest key `tool_format`, override `--tool-format`)

| format | models | model output | parsing |
|---|---|---|---|
| `gemma4` | Gemma 4 | `<|tool_call>call:NAME{key:<|"|>str<|"|>,n:42,flag:true,obj:{...},list:[...]}<tool_call|>` | header `call:NAME` (or `:NAME`), then a character-level translator to JSON over an object / list stack: bare / `"` / `'` / `<|"|>` keys, `<|"|>` strings escaped, numbers / booleans / null copied, a bare word that is not a JSON scalar becomes a string. Argument fragments are valid JSON prefixes. A call whose arguments closed but whose `<tool_call|>` never came (turn ended on `<turn|>` / `<eos>`) is complete |
| `hermes_json` | Qwen3 / Hermes | `<tool_call>\n{"name": NAME, "arguments": {...}}\n</tool_call>` | a JSON scanner finds `name` and streams the `arguments` value's raw text (held until the name is known; stringified arguments decoded at the end; none -> `{}`) |
| `llama3_json` | Llama 3.1 / 3.2 | `{"name": NAME, "parameters": {...}}` as the whole reply, optionally after `<|python_tag|>`; several separated by `;` / whitespace | no close marker: a reply starting with `{` is held and decided at `finish()` (calls if every object is a call, else content). Only enabled when the request has `tools` |
| `none` | any | | no tool parsing; markers dropped like any special token |

Guarantees (unit-tested): a call's name is emitted whole, once; argument fragments concatenate to the call's JSON;
text deltas are whole UTF-8 characters; content never contains special tokens; a malformed header becomes content;
whitespace-only content around calls is dropped.

**Hold until closed** (`OutputParser::holdToolCalls(true)`, `EngineOptions::holdToolCalls`, default on): a call's
events are released only at its close marker; a call cut off by `max_tokens` / the context is never sent (it counts
in `truncatedCalls()`, finish `length`). Reason: a coding agent executes tool calls whatever the finish reason, and
must never run a partial edit (S3 "Option B"). Cost: one write per call instead of per argument fragment.

`tool_choice`: `auto` (default); `none` -> tool parsing off; `required` / a named function are accepted but only
prompt-level (no grammar, no constrained decoding).

### Stop strings (`lk::text::StopMatcher`)

Byte-level KMP per pattern with hold-back: text that could still start a match is held, the rest released at once.
The earliest-completing match wins; the matched text is not emitted; the generation stops on that token
(`finish_reason: stop`). Stop ids (manifest `stop_ids`) are separate: checked on ids in `onToken`.

### How to add a tool-call format

1. `include/lokinfer/text/output_parser.h`: add a `ToolFormat` value; document its syntax in the header comment.
2. `src/text/output_parser.cpp`: `toolFormatFromName` / `toolFormatName` (the manifest string), `OutputFormat::make`
   (look up the marker ids in the vocabulary: an error names a missing marker), the per-character / per-id parsing in
   `OutputParser::push` (inside a call: emit `ToolBegin` once with the name, `ToolArgs` JSON fragments, end at the
   close marker via `endCall`), and `finish()` for the unterminated case. Keep the guarantees above.
3. Unit tests in `tests/unit/test_text_output_parser.cpp`: goldens of real model outputs (whole, then split at every
   byte / id boundary), malformed headers, cut-off calls, parallel calls, calls from inside reasoning. Every golden
   also runs in hold mode (the existing harness does this).
4. If the mock should speak it: a renderer and reply writer in `src/server/mock.cpp` (`format` script key), then a
   conformance case in `tests/python/test_server_conformance.py` with a script under `tests/data/server/`.
5. The model folder's exporter writes `"tool_format": "<name>"` into the manifest; a real-model round trip goes into
   `tests/python/test_server_real_model.py` (`test_tool_call_round_trip`).
6. Check the format against the model's chat template and against the reference servers' parsers (llama.cpp
   `common/chat*.cpp` / `common/parsers/`, vLLM `tool_parsers/`, mlx-lm `tool_parsers/`): cite them in the notes.

### How to add a reasoning format

Usually only the manifest: `"reasoning": {"open": ..., "close": ..., "label": ...}` (marker strings must be single
tokens of the vocabulary; `ReasoningFormat::fromJson` errors otherwise). Tests: `tests/unit/test_text_reasoning.cpp`
(start state from the prompt, labels, whitespace). Thinking on / off is the chat template's business
(`chat_template_kwargs.enable_thinking`, `reasoning_effort`), not the server's.

## 6. The OpenAI surface

### Endpoints

| route | method | body / result |
|---|---|---|
| `/v1/chat/completions`, `/chat/completions` | POST | chat completions, stream or not |
| `/v1/models` | GET | `{"object": "list", "data": [{"id": <model id>, "object": "model", "created", "owned_by": "lokinfer"}]}` |
| `/health` | GET | `{"status": "ok"}` |
| `/lk/ids` | POST | a chat request body -> `{"ids": [...]}`: the prompt ids the server would prefill (correctness gates, prompt parity with other servers) |
| `/lk/stats` | GET | `model`, `requests`, `queued`, `running`, `completed`, `cancelled`, `failed`, `slots[]` (`cached_tokens`, `last_used_ns`), `cancels[]` (last 64: `cancel_ns`, `stop_ns`, `tokens_after_cancel`), `allocs` (operator-new count of the process), `now_ns` |
| anything else | | 404 `not_found_error` "no such route" |

### Request fields

| field | handling |
|---|---|
| `model` | echoed in responses; not checked against the served id |
| `messages` | required, non-empty; roles system / developer / user / assistant / tool; text content or text parts only |
| `stream`, `stream_options.include_usage` | SSE; with include_usage every chunk has `"usage": null` and a last chunk with `choices: []` carries usage + timings |
| `max_tokens`, `max_completion_tokens` | the latter wins; unset = until a stop id or the context end |
| `stop` | string or array of strings |
| `temperature` [0, 2], `top_p` [0, 1], `min_p` [0, 1], `top_k` | override the folder's sampling defaults (`e2e_options.json` "*" profile, e.g. Gemma 4: 1.0 / 0.95 / 64); temperature 0 = greedy |
| `seed` | fixed sampling seed; absent = a fresh random seed per request (OpenAI / llama-server semantics, S6) |
| `presence_penalty`, `frequency_penalty` | validated ([-2, 2]) but not passed to the sampler at the moment (see section 10) |
| `tools`, `tool_choice` | section 5 |
| `chat_template_kwargs` | every key passed to the template (like llama-server), except the server-provided `messages`, `tools`, `add_generation_prompt`, `bos_token`, `eos_token` (400) |
| `reasoning_effort` | -> `enable_thinking` (`"none"` = false) unless `chat_template_kwargs.enable_thinking` is given |
| `user` / header `X-Session-Id` | slot affinity key |
| `n` | only 1 (else 400) |
| `logprobs: true` | 400 (not supported) |
| `response_format` | only `text` (else 400) |
| `store`, `strict`, `prompt_cache_key`, `metadata`, `parallel_tool_calls`, unknown keys | accepted and ignored |

Extensions (benchmarks and gates; invisible to clients that do not send them): `ignore_eos` (generate through stop
ids), `cache_prompt: false` (no KV reuse for this request), `lk_return_ids` (`: lk_output_ids a,b,c` SSE comment before
`[DONE]`; streaming only: the non-stream body does not carry them), `lk_stamps` (a `: lk_t <event_ns> <awake_ns>` comment before each event:
engine-side event time and the HTTP thread's wake-up, `CLOCK_UPTIME_RAW` ns). Every response carries llama.cpp-style
`timings`: `cache_n`, `prompt_n`, `prompt_ms`, `predicted_n`, `predicted_ms`, `queue_ms`.

### Response shapes

- Stream chunk: `data: {"id": "chatcmpl-...", "object": "chat.completion.chunk", "created", "model",
  "system_fingerprint": "lokinfer", "choices": [{"index": 0, "delta": {...}, "logprobs": null, "finish_reason":
  null}]}`. Deltas: role (first chunk: `{"role": "assistant", "content": ""}`), `content`, `reasoning_content`,
  `tool_calls` (`[{"index", "id", "type": "function", "function": {"name", "arguments": ""}}]` then argument
  fragments `[{"index", "function": {"arguments": "..."}}]`; with hold mode the name chunk and the complete arguments
  come back to back). Then a chunk with `finish_reason`, the usage chunk, `data: [DONE]`.
- Non-stream: `chat.completion` with `message` {`role`, `content` (null when only tool calls), `reasoning_content`,
  `tool_calls`}, `finish_reason`, `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`,
  `prompt_tokens_details.cached_tokens`, `completion_tokens_details.reasoning_tokens`), `timings`.
- Ids: `chatcmpl-` + 29 alphanumerics, tool calls `call_` + 24 alphanumerics (thread-local RNG).

### Not supported

`n > 1`, `logprobs` / `top_logprobs`, `response_format` json_object / json_schema, grammars / constrained decoding
(including for `tool_choice` required / named), presence / frequency penalties (parsed, not applied), image / audio
content parts, `/v1/completions` (legacy text completions), `/v1/embeddings`, `/v1/responses`, multiple models per
server, authentication (bind to 127.0.0.1, the default), TLS.

## 7. Errors and cancellation

All errors use OpenAI's shape `{"error": {"message", "type", "param", "code"}}` (`errorBody`; `code` = the HTTP status
as a number unless set).

| case | status | type / code |
|---|---|---|
| invalid JSON, invalid field, unsupported feature, template error | 400 | `invalid_request_error` (param names the field) |
| prompt does not fit the context | 400 | `exceed_context_size_error` / `context_length_exceeded` |
| queue full (`--max-queue`) | 503 | `server_error` |
| generation failure (GPU error, mock fault) | 500 | `server_error`, message from the slot |
| unknown route | 404 | `not_found_error` |

Before any byte is written, errors are normal HTTP responses. Once a stream started, an error is sent as
`data: {"error": ...}` and the body ends without `[DONE]` (pi turns it into a turn error).

Cancellation: a client that disconnects is detected by the watcher (within `--poll-ms`), by a failed write, or by the
content provider's releaser (`success == false`, also when the stream never started); all call `cancelJob` (flag +
notify). The engine checks the flag once per token (`onToken` returns false) and before every prefill chunk; a queued
job that was cancelled ends at admission without touching a slot. The slot is freed at the next round; its KV keeps
what was computed (a retry of the same conversation is warm). `/lk/stats` `cancels` records the cancel-to-stop latency
and the tokens generated after the cancel (at most one in-flight pipelined step).

## 8. The mock model (`--mock [SCRIPT.json]`)

A `Model` with no GPU (`src/server/mock.cpp`; script format in `include/lokinfer/server/mock.h`): a byte vocabulary +
the Gemma 4 and Qwen / Hermes special tokens, a chat renderer in each format's style (the gemma4 one strips thoughts
before the last user message like the real template, so prefix reuse diverges where it really would), scripted
replies matched on the last message (reasoning, content, tool calls, or raw native text), echo replies, simulated KV
(longest common prefix + the ring rule), simulated prefill / per-token delays (`--mock-token-ms`,
`--mock-prefill-us`), faults (error after N tokens, stalls). Uses: the conformance suite
(`tests/python/test_server_conformance.py`, scripts in `tests/data/server/`), pi end to end without a GPU
(`tests/python/test_server_pi_e2e.py`, `pi_loop.json`), and the protocol benches (`lokinfer-server-bench`).

## 9. Serving a new model family

The server is model-agnostic: anything `lk::text::TextModel::load` accepts is servable. A model folder
(`~/.cache/lokinfer/models/<id>/`, written by the model's `models/<family>/export_text.py`) needs:

| item | required | role in the server |
|---|---|---|
| `manifest.json` `"format": "lokinfer-text/1"` | yes | |
| `tokenizer` (`tokenizer.lktok`), `chat_template` (`chat_template.jinja`), `special_tokens` | yes | render + tokenize |
| `graphs.prefill.gpu` | yes | prefill chunks; sampled decode |
| `graphs.decode.gpu` (token io) | yes for fast greedy decode | the pipelined ring |
| `graphs.prefill_kv.gpu` | optional | non-final chunks without the LM head |
| `graphs.prefill_tok.gpu` | optional | final chunk of a greedy request: token 0 from the GPU |
| `graphs.decode_b<N>.gpu` | optional | N slots decoding in one forward (`BATCH_DECODE` in the exporter); refused with state KV groups |
| `kv_groups` | yes | per group: layers, width, `rows` (a number = a ring, `"ctx"` = linear), `window`; `"kind": "state"` for recurrent state |
| `stop_ids` | yes | end of generation (EOS, end of turn, Gemma 4's `<|tool_response>`) |
| `tool_format` | for tool calls | section 5 |
| `reasoning` | for thinking models | section 5 |
| `vocab`, `max_positions`, `prefill_chunk` | yes | |
| `sampling_defaults` + `e2e_options.json` | recommended | the server resolves `e2e_options.json` with the `mac-gpu` target and the `chat` profile: `ctx.size` (overridden by `--ctx-size`), `sampler.*` defaults |

Checklist for a new family: export the folder; check `/lk/ids` against the reference tokenizer + template (gate
`test_prompt_ids_equal_pipeline_and_golden`); run the real-model gates (`LK_SERVER_REAL_MODEL=<id>
tests/python/test_server_real_model.py`, under the big-model lock); if its tool-call or reasoning syntax is new,
section 5. Details of the export side: `docs/how-to-port-transformer-model-details.md`.

Other extension points: a new `Model` / `Slot` implementation (e.g. a model with its own C++ driver) plugs into
`ServeEngine` unchanged: implement `info()`, `vocab()`, thread-safe `renderIds()`, `newSlot()` (and optionally
`decodeStep()` for batching); a `Slot` must implement `reusablePrefix` (no work), `begin` / `step` / `done` /
`result` (step-wise, one unit of work per `step`, calling `onToken` per id and honoring `cancel`), `reset`, and
optionally `copyPrefixFrom`. Keep the per-token path allocation-free (S3: 0 allocations per token on our side).

## 10. Known limits

- Sampled requests (temperature > 0, e.g. pi's default with Gemma 4's `generation_config` 1.0 / 0.95 / 64) decode
  synchronously through the prefill graph with the full logits row copied to the CPU each step; greedy requests use
  the pipelined token-io decode graph. A GPU sampler tail is the fix.
- `presence_penalty` / `frequency_penalty` are validated but not forwarded to the sampler.
- Batched decode (`decode_b2`) is ~2x a single step on Gemma 4 26B and not batch-invariant there.
- Gemma 4 sometimes ends a turn right after `<|channel>thought` with thinking off (empty reply), mostly after a tool
  response: the template appends no empty thought block after a tool response. The reference servers do not handle
  it either (S7 research, `docs/impl-notes/lokinfer-server-s6.md` open items).
- One model per process; no grammar / JSON-schema decoding.
