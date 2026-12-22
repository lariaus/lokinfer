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

## 2026-12-21 · S2.3 engine + mock model (15:16-15:19)
- Research first: llama.cpp `server-queue.cpp` (cancel tasks posted to the queue front, results routed per task id,
  HTTP readers poll with a timeout and a should-stop callback); the S1 notes on slot selection (sections 4.5, 9.2).
- `ServeEngine` (src/server/engine.cpp): N slots, a FIFO, one engine thread. Per id the engine thread runs the
  OutputParser and the stop strings and appends events (with a nowNs stamp) to the job's channel; HTTP threads only
  serialize and write. Slot pick: `user` key, else best usable reuse >= 10% of the prompt, else empty, else LRU.
- Mock model (src/server/mock.cpp): 256 byte ids + Gemma 4 / Qwen specials, a Gemma-style renderer that strips thoughts
  before the last user turn (the real template's divergence), simulated KV with `ringReusablePrefix`, prefill / decode
  delays, scripted replies (native text or structured), echo, filler, faults (error after N tokens, stall).
- Parser change found by the hermes mock test: Qwen writes `<think>\nR\n</think>\n\nA`; whitespace at reasoning edges is
  now trimmed (llama.cpp does the same), with a unit case.
- 9 engine cases (tool loop with reuse >= turn 1's prompt + output, the ring rule cutting reuse to 0 after a 3000-token
  divergence, 1 vs 2 slots, stop strings / max_tokens 0 / ignore_eos / tool_choice none, a fault -> 500, cancel ->
  <= 1 token and < 10 ms, FIFO + cancelled-while-queued). 30 repeated runs: 0 failures.

## 2026-12-21 · S2.4 HTTP shell (15:18-15:22)
- Research first: cpp-httplib v0.72.0 (released 2026-12-18) source: `set_chunked_content_provider` writes one
  `write()` per `sink.write` (chunk header + payload in one buffer), checks `is_peer_alive` before each provider call,
  `req.is_connection_closed()` = a socket liveness probe; `CPPHTTPLIB_TCP_NODELAY` defaults to false; a resource
  releaser runs when the stream ends (also when it never started).
- tools/lokinfer_server.cpp: cpp-httplib (FetchContent, pinned tarball + SHA256, header only), NODELAY on. The handler
  parses, renders + tokenizes, checks the context (400 overflow) and queues before any byte goes out; the stream's
  provider writes the role chunk at once, then loops inside one provider call: waits on the job (poll 2 ms), batches all
  pending events into one write, checks the socket every poll interval, cancels on a failed write / closed socket /
  releaser(false). Routes: /v1/chat/completions (+ /chat/completions), /v1/models, /health, /lk/stats.
- bench/server/sse_bench.cpp: raw-socket client for the perf targets (stamps from the server as SSE comments).
- Smoke test with curl: stream, non-stream, models, 404 shape; curl closing early was recorded as a cancel 0.96 ms after
  the flag.

## 2026-12-21 · S2.5 pytest conformance (15:24-15:25)
- Research first: llama.cpp tools/server/tests/unit/test_chat_completion.py (first-chunk role, constant id / model,
  one finish chunk, cached_tokens across shared prefixes, context exceeded = 400 exceed_context_size_error, stream and
  non-stream variants).
- tests/python/test_server_conformance.py (35 cases, stdlib http.client + raw sockets, no SDK) on
  tests/data/server/conformance.json: framing, usage chunk, tool calls (index + unique ids, name once, args live and
  parseable), parallel calls, pi's turn-2 replay with prefix reuse, tool_choice none, truncated call -> length,
  reasoning / thinking switch, stop strings, max_tokens 0 / 1 / 7, ignore_eos, UTF-8 across byte tokens, no special
  tokens in content, unknown fields, 6 bad bodies x stream / non-stream, overflow 400 with pi's pattern, mid-stream
  error event, disconnect during decode / stall / non-stream, 4 concurrent streams (FIFO, separate ids), a 4 KB
  receive-buffer client that does not stall the engine, 503 on a full queue, --reasoning-key reasoning.
- Two test-side fixes: the mock's "end: none" now repeats its reply (was filler text); a 20000-token stream ran into the
  mock's 4096 context (finish length at ~4060 tokens: correct behaviour, wrong test size).
- 10 repeated runs: 35 / 35 each time (0.6 s per run).

## 2026-12-21 · S2.6 pi end to end (15:26-15:27)
- Research first: pi 0.73.1's installed docs (models.md: custom providers, compat; json.md: `--mode json` event
  stream) and dist/config.js (`PI_CODING_AGENT_DIR` moves the whole agent dir, so the user's ~/.pi is never touched);
  the edit tool's schema (`{path, edits: [{oldText, newText}]}`: nested arrays of objects through the Gemma argument
  translator).
- First run hung: `pi -p` reads stdin when it is not a TTY; stdin from /dev/null fixed it.
- tests/python/test_server_pi_e2e.py (slow tier): pi with its full-OpenAI defaults (no compat block) runs read -> edit
  -> bash -> answer on tests/data/server/pi_loop.json; notes.txt ends as scripted (UTF-8 + quotes), 3 tool executions,
  stop reasons toolUse x3 + stop, turns 2-4 report cacheRead > 0 (server log: cached 5262 / 5298, 5438 / 5508,
  5561 / 5623). The abort test SIGINTs pi mid-stream: the server records the cancel, 0-1 tokens after it, engine stop
  < 25 ms after the flag (one 20 ms mock token; measured by hand 5.8 ms). 5 repeated runs green.

## 2026-12-21 · S2 perf targets (15:27-15:35)
- Research first: IETF draft "LLM Benchmarking Methodology" (record every chunk's arrival, microsecond resolution) and
  arXiv 2605.24217 (a saturated client inflates TPOT): stamps on the server at event production, a raw-socket C++
  client that stamps at `recv()`.
- First run: at a 10 ms token pace event -> read p50 124 / p99 260 us (148 / 326 in a longer run): over the p50 target.
  A/B on the disconnect poll interval: 2 ms -> p50 148, 50 ms -> p50 77 us: the token-path thread's timed wake-ups
  were the cost. Fix: one watcher thread checks every open request's socket and cancels + wakes the job; HTTP threads
  wait untimed. After: 10 ms pace p50 47.7 / p99 107.1 us, 1 ms pace 38.6 / 91.8 us.
- connect -> role looked like ~1 ms: `connect()` alone is 0.3-0.7 ms on this Mac (a bare Python listener measures the
  same). Server share ~0.23-0.34 ms. 100 back-to-back runs: p50 0.43 / p99 0.96 ms; kept-alive request -> role (pi's
  case) p50 97 / p99 200 us.
- Found on the way: cpp-httplib closes a kept-alive connection after 100 requests by default (raised to 1e6).
- Cancel: close -> flag p50 1.45 / max 2.49 ms, engine stop at the next 5 ms mock token, 0 tokens after the flag (30
  runs). 0 ms delay: 0.2-0.3 us per token amortized (events batched when the client is behind).
- All S2 exit criteria met; notes in docs/impl-notes/lokinfer-server-s2.md. Next (S3): cpp-httplib's own ~90-135 us
  per request and the two-write header / role chunk.

## 2026-12-21 · S3.1 truncated tool calls: hold until closed (15:36-15:42)
- Decision from the main session (user may revisit): Option B. Research first: llama.cpp PR 12379 (partial tool calls
  salvaged on `length`), its server tool-call tests, an Ollama write-up on cut-off calls at the token cap.
- `OutputParser::holdToolCalls`: a call's events are buffered and released at the close marker; an open call at
  `finish()` is dropped (truncatedCalls 1, toolCalls 0). The engine turns it on (`EngineOptions::holdToolCalls`).
- Every parser golden also runs in hold mode (8 extra splits each); Catch2 33 cases / 23519 assertions green;
  conformance 35 / 35 (truncate test: no tool_calls delta, finish length, "Writing." kept); pi E2E 2 / 2.

## 2026-12-21 · S3.2 per-token path: profile, allocations, OS floor (15:42-15:50)
- Read docs/profiling.md + docs/prof-lokinfer.md first; `prof-lokinfer sample` only drives its own model workload, so
  `sample(1)` on the server pid. Research: operator-new replacement counters (shardkv PR 6, sendspin-cpp PR 225).
- New: allocation counter in /lk/stats, a wake-up stamp next to the event stamp, `lokinfer-server-bench floor`
  (bare thread handoff + loopback send, `--direct 1` without the handoff).
- First run looked bad (server 88 us p50 at 1 ms vs S2's 38.6): load average 3 from the GPU bench; the floor measured
  in the same minutes was 52-74. Lesson (again): alternate floor and server back to back, compare per pair.
- Alternated: server - floor = +0..+8 us at 1 ms, -6..+6 at 10 ms; the 10 ms floor itself is ~70 us (idle reader
  wake-up). Watcher 2 ms vs 50 ms: no difference. Our side: 0 allocations per token; cpp-httplib 2 per write.

## 2026-12-21 · S3.3 large request parse (15:50-15:56)
- Research: JSON DOM parser throughput comparisons (nlohmann 3.13 post, simdjson / RapidJSON / nlohmann battle,
  neojson release): std::map DOMs run at tens to hundreds of MB/s, SIMD parsers 1-2.5 GB/s.
- `lokinfer-server-bench parse`: 413 KB agent body: json::parse 1.27 ms, request mapping 0.11 ms (target 2 ms met).
- Cheap win: bulk-append plain runs in `Parser::str`: parse 0.47 ms. New JSON string test; [text] [server] [json]
  suites green (55 cases).

## 2026-12-21 · S3.4 render + tokenize at 10k-100k (15:56-16:30)
- Research: llama.cpp server README (timings, /apply-template), BPE encoder write-ups (heap + linked list, rust-gems
  bpe, TokenBpe). Real Gemma 4 tokenizer + template downloaded (sha256 = the goldens' manifest).
- `lokinfer-server-bench render`: synthetic code results said 50k = 6 ms, but they are token-dense; with real repo
  files as tool results 50k = 22.7 ms: target missed. Encode = 96 %, all in the BPE merge loop.
- Flat merge table + merged id in the candidate (-20 %), exact SPM pre-split from the vocabulary (no merge result
  mixes newline with text; only "> </" spans a space) (-35 %), ASCII table + per-thread scratch (-20 %): 50k 9.5 ms,
  100k 19.0 ms. Goldens for 4 tokenizer families + 58 template cases + before / after differential: identical.
- Gotcha: the first differential "failed" because the corpus included tokenizer.cpp, which I was editing: froze copies.
- No segment cache (1 % of a ~2 s warm turn is 20 ms).

## 2026-12-21 · S3.5 HTTP layer decision + generic HTTP worker (16:00-16:15)
- cpp-httplib: per-request CPU negligible, the two-write role chunk is off the TTFT path: kept (notes).
- `bench/e2e/workers/openai_http_worker.py` + server hooks `/lk/ids`, `lk_return_ids`. Gotcha: llama-server's
  `/tokenize` of a rendered prompt needs `add_special` true (BOS) to equal what it prefills (45 vs 46 ids).
- Conformance 37 / 37 (2 new), worker tests 2 / 2.

## 2026-12-21 · S3.6 vs llama-server and mlx_lm.server (15:58-16:10)
- Research: mlx_lm server.py (no timings in its stream), MLX-server timings write-ups, llama-server README timings.
- `lokinfer-server-bench foreign`: first runs counted 1 of 3: the client stopped at [DONE] before the chunked
  terminator and the next request read a stale "0\r\n\r\n"; also handles close-delimited (HTTP/1.0) bodies now.
- llama-server (stories260K, CPU) vs our mock at its pace, alternated: overhead beyond own timings 70 vs 250-290 us per
  request; request -> first content 240 vs 400-440 us; gap p99 150 vs 190-210 us.
- mlx_lm.server (SmolLM2-135M, under the GPU lock, waited ~5 min for it): per-token gap 5.3-6.8 ms vs 2.3 ms in
  process (+3-4.5 ms per token), first content +2-8 ms.

## 2026-12-21 · S4.0 model + baselines (15:40-16:05)
- Decisions from the main session (reversible): keep Option B; mlx-lm 0.32.2 as a permanent baseline venv outside the
  repo (`<baselines>/mlx-lm-venv`); S4 model Llama 3.2 1B Instruct f16.
- Export without the main checkout's Python package: a worktree-local `.venv` (gitignored) borrowing the main venv's
  third-party packages through a plain `.pth` path, the worktree's lokinfer installed editable into it. Fold on the CPU
  (44 s), graph build under the GPU lock (~1 min). Manifest now carries `tool_format`.
- Baselines on disk: the F16 GGUF of the same HF revision (bit-identical to lokinfer's blobs, checked 2026-11-29), the
  f16 MLX folder, llama-server from the llama.cpp-mn5 checkout (3b72f5d).

## 2026-12-21 · S4.1 llama3_json + template kwargs (16:05-16:30)
- Research: llama.cpp b6000 chat.cpp / chat-parser.cpp, vLLM llama_tool_parser.py, Meta's 3.1 / 3.2 prompt format docs
  (sources in the S4 notes). No close marker: the reply is held when it starts with `{` / `<|python_tag|>` and decided
  at the end; parsed only when the request has tools.
- Gotcha: the first real-model gate run had every prompt id differ from the goldens: S2's `chat_template_kwargs`
  allow-list dropped `date_string`, so the template rendered today's date. Now every key passes (llama.cpp does the
  same), server-set variables are refused.
- Gotcha: `build-server` was configured with `LOKINFER_MODELS=kokoro` (an S2 leftover): the server could not load the
  Llama graphs ("lk_f16_embedding not in metallib"). Reconfigured with `all`.

## 2026-12-21 · S4.2 real engine + gates (16:30-16:45)
- `loadTextModel` (TextModel + one Session per slot), `Session::reusablePrefix`, `--model`. Gates vs the in-process
  pipeline (the E2E worker): prompt ids, greedy output ids, stream == non-stream, warm == cold, tool round trip,
  cancel, pi: 11 / 11. pi on the 1B: 140 turns of `read` (greedy loop of a weak model) until the context ended, every
  turn after the first reusing the slot (input ~20 tokens / turn): the protocol held for 140 turns.

## 2026-12-21 · S4.3 servers through HTTP in run.py (16:45-17:10)
- Engines http-lokinfer / http-llama / http-mlx(-warm) in `bench/e2e/run.py` (launch argv in knobs files), `--paired`.
- Gotcha: one block per engine: in-process TPOT 13.3 ms in one block, 7.0 ms minutes later (GPU state drift after the
  MN5 run): `--paired` rotates each request across all loaded engines.
- Gotcha: `mac_wait_cool.py` waited up to its 600 s cap per block (memory pressure 2 after MN5): short-card env
  `LOKINFER_COOL_MIN_S=15 LOKINFER_COOL_CAP_S=45` to keep GPU holds to minutes.
- Gotcha: llama-server TTFT 40 ms or 2.3-5.3 s, bimodal: its log showed the same request processed twice, and with
  one slot the timed copy waited for the duplicate 256-token generation. First guess (idle socket closed by the server,
  reconnect on EOF) was not enough; the real cause is in S4.4.
- Gotcha: with 2 slots our warm turn found the whole conversation of an earlier run in the other slot (1246 cached vs
  1199): bench runs our server with `--slots 1` like llama-server `-np 1`.

## 2026-12-21 · S4.4 duplicate requests fixed, final perf run (17:15-18:05)
- Root cause of the duplicates: the worker stopped reading at `data: [DONE]` and left the chunked terminator unread;
  `http.client` then sent the next request and raised `ResponseNotReady`, and the retry sent it again. Mock server:
  19/20 resent (39 server requests for 20) before, 0/20 after `r.read()` after `[DONE]`. Regression test added. Tip:
  with `http.client` keep-alive, always read a streamed response to the end before reusing the connection.
- TTFT probe (alternating server and in-process): server TTFT == in-process within 1 ms; client TTFT - the server's
  `prompt_ms` = 0.5-1 ms. A QoS class on the engine thread changed nothing (reverted).
- Paired run (all engines loaded, rotation, 15-45 s cool-downs): lokinfer-server fastest of the three servers on all 8
  TTFT / TPOT cells (TTFT 0.59-0.95x, TPOT 0.74-0.79x of the fastest of llama-server / mlx_lm.server); per-token HTTP
  overhead within noise. Table in docs/impl-notes/lokinfer-server-s4.md.
- Gotcha: stray servers from a crashed probe held GPU memory: test helper and worker now reap servers at exit.

## 2026-12-21 · S5.1 reference pin + concurrent bench (17:58-18:16)
- llama-server built from the dashboard's b13039 (`llama.cpp-e2e/build-server`, `--target llama-server`, ~2 min at
  -j4); `http-llama` knobs point at it. The tarball build reports "commit unknown" in `/props`: the pin is the folder's.
- `bench/server/concurrency.py`: 2 clients, closed loop. Gotcha: `tools` + `ignore_eos` on llama-server = HTTP 400
  ("EOG tokens cannot be banned when a grammar is set": the lazy tool-call grammar), and with `tools` the 1B answers
  with tool calls our server holds (no stream to time): the tool schemas go into the system prompt text instead.
- Baseline (old engine: one job at a time): pi2 warm TTFT 1244 ms vs llama-server 72 (the other client's whole
  generation in front), tokens/s 118 vs 165 (llama-server batches the 2 decode tokens); the second pi client evicted
  the first one's conversation (it matched the shared system prompt: cached 1557 vs 2062).

## 2026-12-21 · S5.2 slot rule + prefix copy (18:16-18:25)
- Gotcha: "warm = keeps >= 90 % of the slot's cache" (llama.cpp's f_keep idea) took the other agent's slot: a 1.6k
  shared system prompt is > 90 % of a first turn. Warm = the new prompt diverges only after the slot's last prompt
  (minus a 16-id generation-prompt tail: Gemma-style templates render it differently in history).
- `Session::copyPrefixFrom`: host copies of the K / V rows (shared memory, 32 KiB per 1B token). A cold job that
  shares a prefix with another slot starts from it; deferred to the job's prefill turn so two agents arriving together
  share the first one's fresh system prompt (SGLang defers such requests for the same reason).

## 2026-12-21 · S5.3 / S5.4 step-wise generation, scheduler, batched decode (18:25-18:50)
- `Generation` (begin / step / finish) = the old `Session::generate` body split at its yield points; generate = the
  loop over it (same code, same order).
- Engine rounds: one decode step per decoding slot (one `decode_b2` forward), then one prefill chunk (512 while others
  decode, 2048 alone). Mixing single and batched steps is safe: one in-order Metal queue, each session's token in its
  own ring.
- `decode_b2`: rows stacked with `concat_cols` + a view (the same bytes as a row concat); per-row attention on each
  session's cache; the certified head per row (2 x 197 MB screen reads < one dense 525 MB head pass).

## 2026-12-21 · S5.5 concurrent results (18:50-19:40)
- 2 slots, 2 clients, Llama 3.2 1B: lokinfer-server leads llama-server b13039 and mlx_lm.server on all 12 cells
  (TTFT cold 0.65-0.72x, warm 0.70-0.79x, TPOT 0.81-0.89x of the fastest; tok/s 1.14-1.31x). Table in
  docs/impl-notes/lokinfer-server-s5.md.
- Gotcha: CPU-heavy jobs outside the GPU lock (other agents' Python scripts) doubled TPOT on some rounds (24 ms on warm
  turns that run 10-13 ms): wait for a quiet CPU (no process > 80 % for 30 s) before the bench, then check the trace
  (round period = decode forward when clean).
- Scheduler overhead: round period 11.06 ms vs decode forward 11.05 ms (trace).

## 2026-12-21 · S6.1 Gemma 4 tool-call parser on the 26B
- Checked the S2 parser against the Gemma 4 template, llama.cpp's gemma4 parser, mlx-lm's and vLLM's: three additions
  (a call whose arguments closed but the turn ended on `<turn|>` / `<eos>` instead of `<tool_call|>` is complete;
  `<|tool_call>:NAME{` without `call`; a reasoning label still held at the end is dropped).
- Gotcha: the 26B sometimes ends a turn right after `<|channel>thought`: the held label came back as reasoning text
  "thought".

## 2026-12-21 · S6.2 decode_b2 for the 26B, ring prefix copy, real-model gates
- `build_decode_batch` in models/gemma4moe: projections as a few-row Q4_0 GEMM, MoE fused ops on T = 2, attention and
  the head per row. Not batch-invariant (m = 1 GEMV vs the few-row kernel, T = 2 MoE grids): a greedy stream can split
  from the request alone at a near-tie (token 44 / 256 on one prompt). One GEMV per row did not restore it and was
  slower.
- Batched round ~1.9-2x a single step (TPOT 15.8-17 ms vs 8.4-8.6): on a top-8-of-128 MoE the 2 rows read mostly
  different experts; the per-row head adds 2 x 0.4 GB.
- Gotcha: two processes holding the 26B (14.6 GB GPU-resident each) exceed the GPU working set of a 32 GB Mac: the
  second one's warm-up dies with a GPU timeout. The gates now never run the server and the reference worker at once.
- Gotcha: "autorelease pool page corrupted" at exit: the slots were drained on the main thread after the engine
  thread (which owns the GPU context's pool) had exited; drained on the engine thread now.

## 2026-12-21 · S6.3 / S6.4 gates and pi on the 26B
- 14 / 14 real-model gates (prompt ids = pipeline = goldens, greedy HTTP = pipeline, stream = non-stream, warm = cold,
  shared system prompt copy, tool round trip, thinking via chat_template_kwargs, cancel, pi).
- pi coding session (scratch repo, median bug + a new variance function): done, 4 / 4 tests pass, 11 turns.
- Gotcha: the folder's fixed sampling seed made identical requests identical: a sampled path that ended pi's turn
  early repeated on every retry (0 / 8). A fresh seed per request without `seed` (OpenAI / llama-server behavior):
  7 / 8.

## 2026-12-21 · S6.5 perf vs llama-server b13039 and mlx_lm.server on the 26B
- 1 and 2 clients, pi-like and 8k / 16k documents, thinking off everywhere: lokinfer-server #1 on 24 / 24 cells
  (TTFT cold 0.41-0.75x, warm 0.45-0.89x, TPOT 0.62-0.79x of the fastest other server; tokens/s 1.38-1.54x). Table
  in docs/impl-notes/lokinfer-server-s6.md.
- Gotcha: the bench reused its seeds across scenarios on one server process, so a later scenario's client 0 found
  its prompt already cached (pi2 "cold" 174 ms): each scenario now has its own texts.
- Gotcha: mlx_lm.server needs mlx-lm's router convention (f16 router + 8-bit router.proj) on the Q4_0 folder, else
  its decode is 41 vs 14.8 ms: `bench/server/mlx_server_launch.py` patches its loader.
- Gotcha: llama-server renders Gemma 4 with thinking on by default: the bench sends `enable_thinking: false` to all.

## 2026-12-21 · S7 dropped; docs and merge
- S7 (optimize the server on the 26B) was redirected three times (2-client throughput -> single client -> only the
  layers MN5 reuses) and then dropped by the user before any change. Nothing kept.
- Research kept for later: the empty turn after `<|channel>thought` comes from the template appending nothing after a
  tool response when thinking is off (every other server shows it too; details in lokinfer-server-s6.md).
- Gotcha found while documenting: sampled decoding (temperature > 0, pi's default) runs the unpipelined path (one-token
  prefill graph, logits to the host, CPU sampling); every server benchmark so far was greedy.
- Docs: `docs/server.md` (user guide, benches, tests, results), `docs/server-architecture.md` (internals).


## 2026-12-22 · MN5 behind the server: effort levels, sampled decode, pi tasks
- `reasoning_effort` now also reaches the template; a folder's `reasoning_effort_map` maps the OpenAI values to the
  template's own levels (MN5: low / high / max, no thinking-off). Real-model tests adapted for such templates.
- The gotcha noted on 12-21 (sampled decode = unpipelined path) mattered less than the sampler itself: a full-vocab
  heapsort per token (262k ids) was 45 % of MN5's sampled decode. min_p now filters on the logits before any sort.
- New benches: bench/server/depth.py (speed at context depth, llama-bench -d convention through the HTTP endpoints) and
  bench/server/pi_task.py (pi's real coding traffic against each server). docs/server.md 6.5a / 6.5b.
- 12:47: the per-request log line is now always on (was `--verbose` only) and carries rates like llama-server's
  timing lines: prefill ms + tok/s over the uncached tokens, decode ms / token + tok/s. Without it pi hides the
  server's `timings` and the decode speed inside a real agent session could not be read. First reading (MN5, pi tasks):
  54 ms / token (18.5 tok/s) vs llama-server 123 ms (8.1); lower than the depth bench's 27-35 tok/s because pi's turns
  are short and alternate reading and writing code, so more experts come from the SSD.
