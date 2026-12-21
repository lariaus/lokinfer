# lokinfer-server S3: optimize the server path, compare with other servers

Phase S3 of the server plan (docs/impl-notes/lokinfer-serve-research.md section 10). Builds on S2
(docs/impl-notes/lokinfer-server-s2.md). Diary: docs/optimization-diaries/lokinfer-server.md. Date: 2026-12-21.

## Truncated tool calls: Option B (hold until closed)

**Decision (decided by the main session, user may revisit):** a tool call's events (name, argument fragments) are held
until its close marker; a call cut off by `max_tokens` / the context is never sent. The response ends with
`finish_reason: "length"` and whatever text came before the call. Reason: a coding agent must never run a partial edit
(pi executes tool calls whatever the stop reason); live argument streaming is cosmetic.

- `lk::text::OutputParser::holdToolCalls(bool)`: per-call event buffer, released whole at the close marker, dropped
  at `finish()` if the call is still open (counted in `truncatedCalls()`, not in `toolCalls()`). The library default
  stays off (streamed arguments, as OpenAI does); `EngineOptions::holdToolCalls` defaults to on.
- Cost: a closed call's events arrive in one batch at the close (one SSE write per call instead of per fragment);
  text and reasoning are unaffected.
- Tests: every parser golden now also runs in hold mode (identical when nothing is cut; a cut-off last call is dropped
  whole; no ToolBegin while a call is open); conformance `test_truncated_tool_call_finishes_length` checks no
  `tool_calls` delta at all, finish `length`, the text before kept.
- Other servers: llama.cpp reports `length` at the token cap and its streaming PR salvages partial tool calls on
  `length`; client guidance is to parse arguments only on `finish_reason: tool_calls`. Ollama drops a cut-off call
  but keeps `length`, which clients can miss: our `length` is explicit.

## Per-token path: profile, allocations, OS floor

Method: docs/profiling.md, docs/prof-lokinfer.md. `prof-lokinfer sample` attaches to its own model workload (a Python
process importing lokinfer), so the same tool underneath, `sample(1)`, was attached to the server process directly.
New instruments (all in the dev tools):
- `lokinfer-server`: an operator-new counter (`/lk/stats` "allocs"); the `lk_stamps` comment line carries a second
  stamp, the HTTP thread's wake-up after the handoff (`: lk_t <event_ns> <awake_ns>`), written without a temporary.
- `lokinfer-server-bench stream --allocs 1`: allocations per token; `event_to_awake_us` / `awake_to_read_us` split.
- `lokinfer-server-bench floor [--direct 1]`: the OS floor of the same path without HTTP (producer -> mutex + condvar
  -> writer `send()` of a ~200 B SSE line on loopback TCP -> blocking reader); `--direct 1`: the producer sends itself.

Results (M2 Max, the GPU benchmark running in the other checkout; the floor and the server alternated back to back,
4 rounds each, p50 of 1000 / 300 events per round):

| pace | floor (handoff) | floor (direct send) | server | server - floor |
|---|---|---|---|---|
| 1 ms | 43.1-46.5 us | 39.4-46.7 us | 43.5-52.0 us | +0 to +8 us |
| 10 ms | 69.5-73.2 us | 62.8-67.8 us | 64.5-76.2 us | -6 to +6 us |

- Under a heavier load (load average ~3) every number moves up together: floor 51-74, server 71-90 us at 1 ms.
- The cost is the reader's wake-up: `awake_to_read` (send + loopback + client wake) is ~90 % of event -> read in both
  the floor and the server; the handoff itself (event -> HTTP thread awake) is 3-4 us p50 at the low load.
- At a 10 ms pace the bare OS floor is already ~70 us p50 on this Mac (an idle core's wake-up), so "event -> read
  <= 50 us" cannot hold there for any server; the server's own share is within the floor's noise. The S3 target
  "per-token server overhead <= 50 us p50" is met (server - floor <= 8 us).
- A direct send from the engine thread would save the handoff (~2-7 us p50) but puts a syscall on the decode thread
  and needs the socket outside cpp-httplib: not worth it now; revisit with the real decode loop (S4/S5), where the
  send can overlap the next step's GPU work.
- The 2 ms disconnect watcher costs nothing measurable (A/B `--poll-ms 2` vs `50`, alternated: same p50s).
- Allocations: our per-token path allocates nothing (events reuse the channel's swapped vectors, token text fits the
  small-string buffer, the SSE line is appended to a reused buffer). cpp-httplib's chunk writer copies each write
  twice (a payload string, then size + payload + CRLF): 2 allocations per write, 2.1 per token at one write per token,
  0.02 per token when the client is behind and events batch. Per request: ~170 (body parse, messages, render).
- `sample(1)` over 2 s of a keep-alive request flood (2-token streams back to back): threads are blocked ~99 % of the
  samples; the busiest user-space frame is the JSON writer (8 samples); `sendto` 236, `poll` 192. The per-request
  latency is wake-ups and syscalls, not code: hot request -> first byte p50 23 us, request -> role chunk p50 54 us.

## Large request parse (target: 400 KB body <= 2 ms)

Tool: `lokinfer-server-bench parse --kb 400` (in process, median of 30): a synthetic coding-agent conversation of
422,619 bytes: a 4 KB system prompt, 7 tool schemas, 46 turns of `read` tool calls whose results are a 9 KB code file
each (escaped quotes, tabs, newlines, raw and `\u`-free UTF-8).

| step | before | after |
|---|---|---|
| `lk::json::parse` | 1.27 ms (330 MB/s) | 0.47 ms (~900 MB/s), 0.64 in a noisy run |
| `parseChatRequest` (incl. message normalization) | 0.11 ms | 0.08 ms |
| total parse | 1.38 ms | **0.55 ms** (target 2 ms: met) |

- Change: `Parser::str` appends each run of plain bytes (no quote, backslash or control byte) with one `append`
  instead of a per-character `+=`; escapes and errors unchanged. New Catch2 case "json: string decoding around
  bulk-copied runs" (escapes between long runs, surrogates, lone surrogate, the error cases inside / after a run).
- A `std::map` DOM is fine at this size; simdjson / yyjson-class parsers (1-2.5 GB/s) would save ~0.3 ms per
  request at 400 KB, below the noise of a turn: not worth a dependency.

## Sources

- llama.cpp streaming tool calls + partial-output salvage: https://github.com/ggml-org/llama.cpp/pull/12379
- llama.cpp server tool-call tests (finish `length` at max_tokens):
  https://sources.debian.org/src/llama.cpp/7593%2Bdfsg-3/tools/server/tests/unit/test_tool_call.py
- Ollama empty / cut-off tool calls at the token cap: https://baeseokjae.github.io/posts/ollama-empty-tool-call-token-cap-2026/
- Allocation counting by replacing `operator new` (the approach of e.g. https://github.com/coderloganli/shardkv/pull/6
  and https://github.com/Sendspin/sendspin-cpp/pull/225); `sample(1)` man page (macOS).
- JSON parser throughput references: https://krabarena.com/battles/nlohmann-json-vs-rapidjson-vs-simdjson-for-c-json-parsing-under-real-workloads,
  https://json.nlohmann.me/home/blog/how_3_13_0_got_faster/, https://github.com/fox1245/neojson/releases/tag/v0.1.0
