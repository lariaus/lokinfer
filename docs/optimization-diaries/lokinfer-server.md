# lokinfer-server: OpenAI-compatible chat server

Goal: an OpenAI-compatible `/v1/chat/completions` server over lokinfer's C++ text pipeline, fast enough that the `pi`
coding agent sees no server overhead. Research and design: docs/impl-notes/lokinfer-serve-research.md (S1). Phase S2
(this diary's first part): the server on a mock model; notes in docs/impl-notes/lokinfer-server-s2.md.

## 2026-12-21 · S2.1 OutputParser (15:06-15:10)
- Research first: llama.cpp `common/parsers/gemma4.cpp` (keys may be bare, `"`, `'` or `<|"|>`-quoted; a thought block
  ends at `<channel|>` or at `<|tool_call>`), vLLM's gemma4 tool parser (accumulate, re-parse, diff the JSON; its open
  streaming bugs #42696 / #44522 are chunk-split and leaked-delimiter bugs: exactly what an id-level incremental
  translator cannot have).
- Built `lk::text::OutputParser` (src/text/output_parser.cpp): one pass per id, no re-parse; Gemma 4 arguments become
  JSON on the fly (a char-level state machine over an object / list stack, the `<|"|>` id as its own event); hermes_json
  scans the body and streams the `arguments` value's raw JSON text once the name is known.
- 14 Catch2 cases: every golden is fed whole, byte by byte, and in 40 random token splits (UTF-8 split inside
  characters); all give the same result, names whole and once, args only after their name. Green on the first build.

## 2026-12-21 · S2.2 OpenAI mapping + SSE framing (15:11-15:13)
- Research first: the OpenAI chat reference (chunk fields; with include_usage every chunk carries `"usage": null` and
  one extra chunk with `choices: []` precedes `[DONE]`), and pi 0.73.1's installed provider (tool deltas matched by
  `index` then `id`; `finish_reason` map; `parseChunkUsage` reads `prompt_tokens_details.cached_tokens`;
  utils/overflow.js: llama.cpp's "exceeds the available context size" is a recognised overflow).
- src/server/openai.cpp: request validation (n, stream, max_(completion_)tokens, stop, sampling ranges, tools,
  tool_choice, response_format, logprobs) and message normalization (developer -> system, parts joined, arguments
  string -> object, reasoning replay -> reasoning_content, tool name from the matching call id). Chunks are written by
  hand into one string (no JSON tree per token).
- 8 Catch2 cases (a pi-shaped request, 14 invalid bodies with their `param`, every SSE frame parsed back). One test
  bug on the way (a reference into a temporary parse result).
