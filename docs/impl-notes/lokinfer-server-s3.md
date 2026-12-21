# lokinfer-server S3: optimize the server path, compare with other servers

Phase S3 of the server plan (docs/impl-notes/lokinfer-serve-research.md section 10). Builds on S2
(docs/impl-notes/lokinfer-server-s2.md). Diary: docs/optimization-diaries/lokinfer-server.md. Date: 2026-12-21.

## Targets

| target | result |
|---|---|
| per-token server overhead <= 50 us p50 | met: within 0-8 us of the bare OS floor (event -> client read 43-52 us at a 1 ms pace; at a 10 ms pace the OS floor alone is ~70 us); 0 allocations per token on our side |
| render + tokenize of a 50k-token conversation <= 20 ms | met after the tokenizer work: 9.5 ms (was 22.7 with real files as tool results); 100k: 19.0 ms |
| request parse of a 400 KB body <= 2 ms | met: 0.55 ms parse + mapping (was 1.38) |
| vs llama-server / mlx_lm.server | per-request overhead ~70 us vs ~250-290 us (llama-server); mlx_lm.server adds ~3-4.5 ms per token over in-process mlx-lm |

Also: truncated tool calls held until closed (Option B); the generic HTTP E2E worker. Commits: S3.1-S3.6 on `server`.

## Open items

- HTTP worker: not wired into `run.py` / a "server" results section yet (meaningful with S4's real model).
- A direct send from the decode thread (saves the ~2-7 us handoff) and a segment cache: both measured as not worth it
  now; revisit with S4/S5 real-model tables.
- mlx_lm.server ran the bf16 SmolLM2-135M and llama-server a CPU stories260K: S4 compares all three on the same weights
  and the GPU.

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

## Render + tokenize at 10k / 50k / 100k tokens (target: 50k <= 20 ms)

Tool: `lokinfer-server-bench render` with the real Gemma 4 tokenizer (`tokenizer.json`, the same sha256 as the
committed goldens) and chat template, on the synthetic agent conversation grown to N prompt ids. `--corpus` makes the
tool results real files (24 source / doc files of this repo, frozen copies, ~3.1 bytes per token); without it the
synthetic code result is token-dense (~2.2 bytes per token) and flatters the tokenizer. Medians of 7 runs, ms:

| prompt ids | body | parse + map | render | encode before | encode after | total after |
|---|---|---|---|---|---|---|
| 9,925 | 34 KB | 0.08 | 0.26 | 4.46 | 1.81 | **2.1** |
| 50,586 | 164 KB | 0.28 | 0.57 | 21.79 | 8.63 | **9.5** (was 22.7: target missed, now met) |
| 102,712 | 325 KB | 0.55 | 1.14 | 42.81 | 17.30 | **19.0** |

Encode was 96 % of the cost (`sample(1)`: the BPE merge loop and its merge-table lookups). Changes in
`lk::text::Tokenizer` (all tokenizer families share the merge loop):
1. The merge table is an open-addressing hash table (linear probing, load <= 1/2) instead of `std::unordered_map`,
   and a heap candidate carries its merged id (one lookup per pair instead of two per applied merge): 21.8 -> 17.4 ms.
2. **Exact SPM pre-split** (Gemma 4 has no pre-tokenizer: a whole tool result was one heap of ~10k symbols). Only
   merges create multi-character tokens, so a boundary that no merge result can span splits a segment without
   changing the result. Computed at load from the merge results: newline / non-newline transitions (no Gemma 4 token
   mixes them) and before a space that follows a character X unless some merge result contains "X " (Gemma 4: only
   `> </`, so '>' keeps its space). Any other vocabulary turns the split off by itself. -> 11.2 ms.
3. ASCII characters' initial symbols from a 128-entry table (no string hash) -> 10.7 ms; merge scratch (symbols,
   heap) reused per thread instead of a `std::priority_queue` + vector allocated per call -> 8.6 ms.

Correctness (no Python: importing lokinfer would rebuild the main checkout):
- `lokinfer-server-bench tokcheck`: the committed HF goldens, all pass: Gemma 4 174 / 174, Qwen3.8 180 / 180,
  Llama 3 166 / 166, MN5 138 / 138 (the matching `tokenizer.json` downloaded by revision / sha256; MN5's `.lktok`).
- Chat-template goldens (`template_31b.json`, render + `encodeTemplateSegments` vs HF): 58 / 58 with
  `allowSpecialInUser` true (HF parity). With lokinfer's chat policy (false) the 4 `quotes_specials` cases differ by
  design (special-token strings typed by the user are text), before and after these changes.
- Before / after differential on the 10k / 50k / 100k conversations (real-file and synthetic corpora): identical ids.
- `encodeTemplateSegments` (new, `lokinfer/text/pipeline.h`): `TextModel::renderIds`' segment encoding as a free
  function, so the server's model (S4) and the bench use the exact pipeline path.

**Segment cache: not built (decision, reversible).** The plan's rule: build the rendered-message / segment cache if
render + tokenize is > 1 % of a typical warm turn. A warm agent turn on Gemma 4 26B is >= ~2 s (a tool result's
prefill + a few hundred decode tokens at ~10-20 ms), so 1 % >= 20 ms; we are at 9.5 ms (50k) / 19 ms (100k). If S6
shows otherwise: cache ids per special-token-delimited chunk (merges never cross a special token), keyed by the
chunk's bytes.

## HTTP library: keep cpp-httplib (decision, reversible)

S2's open item: cpp-httplib ~90-135 us per kept-alive request vs 18 us raw RTT, headers and the role chunk in two
writes ~50 us apart. Findings (research: cpp-httplib README / issues on keep-alive cost; its v0.72.0 source):
- The CPU it spends per request is negligible (`sample(1)` above: threads blocked ~99 % of samples). The S2 number
  was idle-machine wake-ups: under a hot back-to-back flood, request -> first byte is p50 23 us, -> role chunk 54 us.
- Headers and the first chunk are two writes because `write_response` sends the headers before calling the content
  provider; the client wakes twice (~30 us). The role chunk carries no text, so this is off the TTFT path (the first
  content token comes after prefill, milliseconds later). Not worth a fork or a patch.
- Per token: 2 allocations + 2 copies in `write_content_chunked` (above), < 1 us; the whole per-token path is within
  0-8 us of the bare OS floor.
- Idle keep-alive: cpp-httplib closes a connection idle for 5 s (`CPPHTTPLIB_KEEPALIVE_TIMEOUT_SECOND`); undici (pi's
  HTTP client) drops idle sockets after 4 s itself, so a long tool run costs one reconnect (~0.4 ms) either way.
- A custom kqueue server (research doc 6.3) would save < 10 us per token and ~30 us on the role chunk: not now.
  Revisit only if S4/S5's real-model tables show the HTTP layer in TTFT / TPOT.

## Generic HTTP worker for bench/e2e (research doc 7.4)

`bench/e2e/workers/openai_http_worker.py` (README section "Servers through HTTP"): load / ids / prime / run / quit
over any chat-completions server; kinds lokinfer / llama / mlx; optional `launch` (the worker starts and stops the
server). Server hooks added for it (benchmark extensions, opt-in, invisible otherwise):
- `POST /lk/ids`: a chat body -> its prompt ids (gate 1);
- `lk_return_ids: true`: an SSE comment `: lk_output_ids 1,2,...` before `[DONE]` (gate 2, exact ids).
Checked: tests/python/test_server_http_worker.py (protocol, stamps order, cold cached 0 / warm reuse, exact output ids,
`launch`), and by hand against llama-server (stories260K, CPU): `ids` = prefilled count (46), cold cached 0, warm
cached 45. Not yet wired into `run.py` / a "server" results section (needs the S4 real model to mean anything).

## Transport overhead vs llama-server and mlx_lm.server (fixed workloads)

Tool: `lokinfer-server-bench foreign` (raw sockets, one kept-alive connection, the same request each run: greedy,
`ignore_eos`, 200 tokens, include_usage; client stamps at `recv()`). Overhead where the server reports llama.cpp-style
`timings`: (request -> last content, client) - (prompt_ms + predicted_ms, server). mlx_lm.server reports no timings
(its server.py streams usage only), so its overhead is the HTTP run against the same model in process
(`mlx_lm.stream_generate`, same prompt / template / greedy / 200 tokens), back to back.

**llama-server vs lokinfer-server at a matched pace** (llama.cpp build 3b72f5d, stories260K GGUF on the CPU,
`--device none -ngl 0 --no-op-offload`, 1 slot: its decode is ~126 us per token, so the server path dominates;
lokinfer-server on the mock at `--mock-token-ms 0.1265`; alternated, 2 x 10 runs each, p50s):

| | lokinfer-server | llama-server |
|---|---|---|
| overhead beyond the server's own timings, per request | **69-73 us** | 249-292 us |
| ... per token (200 tokens) | 0.3-0.4 us | 1.2-1.5 us |
| request -> first content (prompt cached after run 1) | 236-246 us | 395-441 us |
| content gap p50 / p90 / p99 | 126 / 132 / 150-155 us | 118-127 / 138-154 / 188-211 us |

**mlx_lm.server** (mlx-lm 0.32.2, mlx 0.33.0, SmolLM2-135M-Instruct bf16, Metal, under the GPU lock; 2 x 10 HTTP runs
between two 10-run in-process baselines):

| | in process (`stream_generate`) | through mlx_lm.server | server cost |
|---|---|---|---|
| first token / request -> first content p50 | 16.1-16.5 ms | 18.8-23.9 ms | +2.3-7.8 ms |
| per-token gap p50 | 2.28-2.36 ms | 5.30-6.81 ms | **+2.9-4.5 ms per token** |

- mlx_lm.server's Python path (ThreadingHTTPServer, HTTP/1.0 SSE with a write + flush per event, a generation
  thread feeding a per-request queue, the batch generator) more than doubles the decode step of a tiny model. On a big
  model the absolute cost per token should stay of that order; it is the number to beat in S4 on equal weights.
- lokinfer-server's own cost (above the OS floor) is < 10 us per token and ~70 us per request: below llama-server's
  by ~4x per request and far below mlx_lm.server's.
- Caveats: llama-server ran on the CPU (no GPU lock needed, and its compute is ~126 us per token so its server path
  shows); llama.cpp's `timings` stop at its last token, ours at the engine's last token: both exclude the final write.
  Machine: the GPU benchmark of the other checkout was paused only while the mlx runs held the lock.

## Sources

- llama.cpp streaming tool calls + partial-output salvage: https://github.com/ggml-org/llama.cpp/pull/12379
- llama.cpp server tool-call tests (finish `length` at max_tokens):
  https://sources.debian.org/src/llama.cpp/7593%2Bdfsg-3/tools/server/tests/unit/test_tool_call.py
- Ollama empty / cut-off tool calls at the token cap: https://baeseokjae.github.io/posts/ollama-empty-tool-call-token-cap-2026/
- Allocation counting by replacing `operator new` (the approach of e.g. https://github.com/coderloganli/shardkv/pull/6
  and https://github.com/Sendspin/sendspin-cpp/pull/225); `sample(1)` man page (macOS).
- JSON parser throughput references: https://krabarena.com/battles/nlohmann-json-vs-rapidjson-vs-simdjson-for-c-json-parsing-under-real-workloads,
  https://json.nlohmann.me/home/blog/how_3_13_0_got_faster/, https://github.com/fox1245/neojson/releases/tag/v0.1.0
- BPE encoding: heap + linked list as the standard O(n log n) merge (https://github.com/futz12/ncnn_llm/pull/49,
  https://github.com/yashrajpge/bpe-hotpath, https://arxiv.org/html/2306.16837v2); faster encoders and their caches
  (https://github.com/github/rust-gems/blob/main/crates/bpe/README.md,
  https://dev.to/unica_2804/tokenbpe-a-editorial-on-how-tokenizers-can-be-sped-up-57j5)
- llama.cpp server timings / template endpoints: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- Gemma 4 chat template and tokenizer: https://huggingface.co/google/gemma-4-26B-A4B-it (chat_template.jinja,
  tokenizer.json)
- cpp-httplib keep-alive cost: https://github.com/yhirose/cpp-httplib (README, keep-alive parking),
  https://github.com/yhirose/cpp-httplib/issues/707, https://github.com/yhirose/cpp-httplib/issues/424
- llama-server keep-alive behavior: https://dev.to/homelabpm/llama-server-can-leave-a-keep-alive-connection-unread-until-another-closes-i71
- mlx_lm.server source (installed 0.32.2 `mlx_lm/server.py`: usage only, no timings, in its stream); timings fields
  of other MLX servers: https://github.com/Neywa-Labs/mlx-vlm/blob/main/README.md, https://github.com/ddalcu/mlx-serve/pull/1006,
  https://github.com/motsognirr/olmlx/pull/786
- Models: https://huggingface.co/ggml-org/models (tinyllamas/stories260K.gguf),
  https://huggingface.co/mlx-community/SmolLM2-135M-Instruct
