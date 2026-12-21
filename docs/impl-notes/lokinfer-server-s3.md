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

## Sources

- llama.cpp streaming tool calls + partial-output salvage: https://github.com/ggml-org/llama.cpp/pull/12379
- llama.cpp server tool-call tests (finish `length` at max_tokens):
  https://sources.debian.org/src/llama.cpp/7593%2Bdfsg-3/tools/server/tests/unit/test_tool_call.py
- Ollama empty / cut-off tool calls at the token cap: https://baeseokjae.github.io/posts/ollama-empty-tool-call-token-cap-2026/
