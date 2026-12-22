# lokinfer-server: user guide, benchmarks and tests

`lokinfer-server` is an OpenAI-compatible chat-completions server over lokinfer's C++ text pipeline
(`docs/text-pipeline.md`). It was built so a coding agent (pi 0.73.1, `openai-completions` API) can run on lokinfer on
a Mac. It serves any exported lokinfer text model folder: the target model is Gemma 4 26B-A4B-it QAT Q4_0, the
development model is Llama 3.2 1B Instruct; a scripted mock model serves tests without a GPU.

- How it works inside (threads, request flow, scheduler, parsers, OpenAI surface, errors, cancellation, how to add a
  model family or a tool-call format): [server-architecture.md](server-architecture.md).
- Design research (phase S1): [impl-notes/lokinfer-serve-research.md](impl-notes/lokinfer-serve-research.md).
- Phase notes: [S2](impl-notes/lokinfer-server-s2.md) (mock model, OpenAI mapping, pi on the mock),
  [S3](impl-notes/lokinfer-server-s3.md) (server path perf), [S4](impl-notes/lokinfer-server-s4.md) (real model, 1B),
  [S5](impl-notes/lokinfer-server-s5.md) (concurrency), [S6](impl-notes/lokinfer-server-s6.md) (Gemma 4 26B, pi).
  Diary with every gotcha: [optimization-diaries/lokinfer-server.md](optimization-diaries/lokinfer-server.md).

## 1. Build

The server and its tools are CMake targets of the main build (any build dir; the server's own work used
`build-server/`, RelWithDebInfo):

```sh
cmake -S . -B build-server -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_OSX_DEPLOYMENT_TARGET=27.0
cmake --build build-server --target lokinfer-server lokinfer-server-bench lokinfer_server_tests
```

| target | what |
|---|---|
| `lokinfer-server` | the server binary (`tools/lokinfer_server.cpp`, HTTP by cpp-httplib, vendored by `Deps.cmake`) |
| `lokinfer_server_core` | static library: OpenAI mapping, engine, mock model (`src/server/*.cpp`) |
| `lokinfer-server-bench` | dev perf client: SSE stream timing, OS floor, request parse, render + tokenize (`bench/server/sse_bench.cpp`) |
| `lokinfer_server_tests` | small Catch2 binary with the server test files only (also part of `lokinfer_unit_tests`) |

The binary loads the `lokinfer.metallib` of its build (a path compiled in as `LOKINFER_DEFAULT_METALLIB`), or the one
named by `LOKINFER_METALLIB`.
`lokinfer-serve` (no trailing r) is a different tool: the remote executor for the iPhone.

## 2. Model folders

`--model` takes a lokinfer text model folder (format `lokinfer-text/1`, `docs/text-pipeline.md` "Model folders"), by
path or by id under `~/.cache/lokinfer/models/<id>/`. Export them once:

```sh
.venv/bin/python -m models.llama3.export_text 1b        # llama-3.2-1b-instruct (~1 min)
.venv/bin/python -m models.gemma4moe.export_text        # gemma-4-26b-a4b-it-qat-q4_0 (seconds; needs the fold)
.venv/bin/python -m models.gemma4.export_text           # gemma-4-31b-it-qat-q4_0
.venv/bin/python -m models.qwen38.export_text           # qwen3.8-27b-q5_k_m
```

The Gemma 4 26B export references the GGUF fold (`~/.cache/lokinfer/gemma4moe/weights_26b_q4_0`, ~14.6 GB, built once
from `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` by `models.gemma4moe.model.fold_checkpoint`): the folder itself is ~10 MB
and needs the fold at run time too (weights are mapped from it). Re-export after any change to a model's graph code or
its `runtime_options.json` (the folder bakes the tuned options into its graph skeletons).

What the server reads from a folder (all written by the export scripts):

| file / manifest key | used for |
|---|---|
| `manifest.json` `graphs` | `prefill`, `prefill_kv` (non-final chunks), `decode` (token in / token out), optional `decode_b<N>` (N slots decoding in one forward; Llama 3 1B and Gemma 4 26B export `decode_b2`) |
| `kv_groups`, `prefill_chunk`, `max_positions`, `vocab` | KV geometry (rings for sliding layers), chunk size |
| `stop_ids` | end-of-turn ids (finish `stop`) |
| `tool_format` | the tool-call parser: `gemma4`, `hermes_json`, `llama3_json` or `none` (overridable with `--tool-format`) |
| `reasoning` | the thinking markers (`open`, `close`, `label`; Gemma 4: `<|channel>`, `<channel|>`, `thought\n`) |
| `chat_template.jinja`, `special_tokens` | the prompt (rendered by lokinfer's own Jinja engine) |
| `tokenizer.lktok` | the tokenizer |
| `e2e_options.json` | defaults: sampling from `generation_config.json`, per-device `ctx.size` |

A model is servable when its folder has these; the per-family checklist is in
`docs/how-to-port-transformer-model-details.md` (E2E pipeline sections) and in
[server-architecture.md](server-architecture.md) ("Adding a model family").

## 3. Run

```sh
build-server/lokinfer-server --model gemma-4-26b-a4b-it-qat-q4_0 --ctx-size 32768 --slots 2 --port 8080
build-server/lokinfer-server --mock tests/data/server/pi_loop.json --port 8080      # no GPU: a scripted model
```

It prints a load line and `lokinfer-server listening on http://HOST:PORT (model ID, N slots)` on stdout when ready
(26B: ~5 s with the fold in the page cache, longer on a cold disk). Stop it with Ctrl-C / SIGINT / SIGTERM: running
requests are cancelled, the slots are drained on the engine thread, the process exits.

### Options (all of them; defaults in parentheses)

| option | meaning |
|---|---|
| `--model DIR\|ID` | a lokinfer text model folder, or an id under `~/.cache/lokinfer/models/` (one of `--model` / `--mock` is required) |
| `--mock [FILE]` | serve the mock model: a JSON script (`include/lokinfer/server/mock.h`; examples in `tests/data/server/`), or echo replies without a file |
| `--ctx-size N` | KV capacity per slot in tokens (the folder's `e2e_options.json` `ctx.size` for mac-gpu: 26B 8448, which is too small for pi: use 32768) |
| `--tool-format F` | override the manifest's `tool_format` (`gemma4`, `hermes_json`, `llama3_json`, `none`) |
| `--host HOST` | bind address (127.0.0.1). There is no authentication: keep it on loopback |
| `--port N` | port (8080; 0 = any free port, named in the ready line) |
| `--model-id ID` | the model id reported by `/v1/models` (the folder's name); a request's `model` is echoed back, not checked |
| `--slots N` | cached conversation slots (2). Each slot holds one conversation's KV; requests beyond the slots queue |
| `--threads N` | HTTP worker threads (16; at least 2) |
| `--max-queue N` | queued + running requests before HTTP 503 (64) |
| `--reasoning-key KEY` | field name of the thinking text in deltas / messages: `reasoning_content` (default, llama-server's) or `reasoning` |
| `--poll-ms MS` | how often open requests check for a client disconnect (2) |
| `--mock-token-ms MS`, `--mock-prefill-us US` | mock only: override the script's per-token delay / per-prompt-token prefill delay |
| `--verbose` | accepted, now the default: one line per request on stderr (slot, prompt / cached / completion tokens, finish, queue ms, prefill ms + tok/s over the uncached tokens, decode ms + ms / token + tok/s; like llama-server's timing lines) |

Environment: `LOKINFER_SERVER_TRACE=FILE` writes one JSON line per scheduler round (decode slots, decode ms, prefill
slot, chunk cap, prefill ms), for profiling the scheduler. The usual runtime variables (`LOKINFER_METALLIB`,
`LOKINFER_PROFILE`, runtime options, `docs/runtime.md`) apply.

### Memory and context

- Gemma 4 26B: ~14.6 GB of weights resident on the GPU; per slot the 5 global layers' KV take 20 KiB per token (32k
  context: 640 MiB) plus the sliding layers' ring (2048 rows, ~400 MiB). Two slots at 32k fit a 32 GB Mac.
- Never run two processes that each hold the 26B (e.g. the server and an in-process reference worker, or two
  servers): two 14.6 GB GPU-resident copies exceed the GPU working set of a 32 GB Mac and the second process's warm-up
  dies with a GPU timeout (Metal error 1). The real-model test keeps them apart.
- A prompt longer than the slot's context is refused with HTTP 400 `context_length_exceeded` (`exceed_context_size_error`,
  the llama-server type pi recognizes as an overflow).

### Slots and the prompt cache

A slot keeps its conversation's KV after a request. The next request is routed (in this order):
1. to the slot last used by the same `user` field (or `X-Session-Id` header), if idle;
2. to the idle slot whose cached prompt it continues ("warm": the new prompt diverges only after that slot's last
   prompt, minus a few ids of generation-prompt tail: Gemma 4 renders the prefilled empty thought block differently
   in history), reusing the common prefix;
3. else to an empty slot (copying a shared prefix from another slot first, e.g. the same system prompt), else to a
   similar idle slot, else to the least recently used one.
`cache_prompt: false` in a request runs it cold (no reuse; used by benchmarks). The reused count is reported as
`usage.prompt_tokens_details.cached_tokens` and `timings.cache_n`. On sliding-window models (Gemma 4) a prefix is
reusable only while the ring still holds the window before the divergence point; otherwise the request starts over.

### Sampling, seeds, thinking

- Sampling defaults come from the folder (`generation_config.json`; Gemma 4: temperature 1, top_p 0.95, top_k 64).
  Requests may set `temperature`, `top_p`, `top_k`, `min_p`, `seed`. `presence_penalty` / `frequency_penalty` are
  validated (-2..2) but not applied.
  `temperature: 0` is greedy and runs the pipelined token-in / token-out decode (argmax on the GPU).
- No `seed` = a fresh random seed per request (OpenAI and llama-server behavior). An agent that resends the same
  context must not get the same sampled reply; a fixed folder seed made a bad sampled path repeat on every retry.
- Thinking is OFF by default (the Gemma 4 template's default: the generation prompt prefills an empty thought block).
  Turn it on per request with `"chat_template_kwargs": {"enable_thinking": true}`; the thoughts then come back as
  `reasoning_content` (or `reasoning`, `--reasoning-key`), never in `content`. Note: llama-server renders Gemma 4 with
  thinking ON by default; send `enable_thinking` explicitly when comparing.
- Any other `chat_template_kwargs` key is passed to the template as is.
- `reasoning_effort` (OpenAI; pi sends it when the model has `"reasoning": true` in models.json) sets
  `enable_thinking` (off for `none`) and is also passed to the template as `reasoning_effort`. Templates with their own
  effort levels map it through the folder manifest's `reasoning_effort_map` (Mistral 5 Nano: none / minimal / low ->
  low, medium / high -> high, xhigh / max -> max; its template has no thinking-off and raises on other values; the same
  idea as vLLM's `--reasoning-effort-map`). An unmapped value falls back to the template's default.

### Tool calls

Send OpenAI `tools` (and optionally `tool_choice`: `auto`, `none`, `required` / named are prompt-only, no grammar). The
model's native call syntax is parsed by the folder's `tool_format` and returned as OpenAI `tool_calls` (finish
`tool_calls`). Streaming: a call is held until it is closed and then sent whole (id + name delta, then the complete
arguments): a call cut off by `max_tokens` or the context is dropped, the finish is `length`, the text before it is
kept. A coding agent must never execute a partial edit. Tool results (`role: tool`) are rendered back through the
template. Details per format: [server-architecture.md](server-architecture.md).

### Endpoints

| route | what |
|---|---|
| `POST /v1/chat/completions` (also `/chat/completions`) | chat completion, streamed (SSE) or not |
| `GET /v1/models` | the served model id |
| `GET /health` | liveness |
| `POST /lk/ids` | a chat request body -> `{"ids": [...]}`: the prompt ids the server would prefill (tests, benches) |
| `GET /lk/stats` | queue, running, completed / cancelled / failed counts, per slot cached tokens / last use / user, the last 64 cancellations, `allocs` (operator-new count) |

Request extensions (invisible unless asked for): `ignore_eos`, `cache_prompt`, `lk_return_ids` (streamed responses: an SSE comment
line `: lk_output_ids ...` before `[DONE]` with the exact output ids), `lk_stamps` (per-event server stamps as SSE comments),
`chat_template_kwargs`, and llama-server-style `timings` in the final usage chunk (`cache_n`, `prompt_n`, `prompt_ms`,
`predicted_n`, `predicted_ms`, `queue_ms`). Not supported (HTTP 400): `n` > 1, `logprobs`, `response_format` other
than `text`, image / audio content on a text model. The full surface is in
[server-architecture.md](server-architecture.md).

## 4. pi on lokinfer-server

pi reads its providers from `~/.pi/agent/models.json` (or `$PI_CODING_AGENT_DIR/models.json`). No `compat` block is
needed: the server accepts pi's full-OpenAI request defaults.

```json
{"providers": {"lokinfer": {
  "baseUrl": "http://127.0.0.1:8080/v1", "api": "openai-completions", "apiKey": "local",
  "models": [{"id": "gemma-4-26b-a4b-it-qat-q4_0", "reasoning": false, "input": ["text"],
              "contextWindow": 32768, "maxTokens": 4096}]}}}
```

```sh
build-server/lokinfer-server --model gemma-4-26b-a4b-it-qat-q4_0 --ctx-size 32768 --slots 2 --port 8080
pi --provider lokinfer --model gemma-4-26b-a4b-it-qat-q4_0          # interactive
pi --provider lokinfer --model gemma-4-26b-a4b-it-qat-q4_0 --mode json -p "run the tests and fix the bug"
```

- `contextWindow` must not exceed `--ctx-size` (pi compacts its context from it); `maxTokens` caps each reply.
- `reasoning: false` = thinking off (the server default). With `reasoning: true` pi sends a reasoning effort; thinking
  on is enabled per request through `chat_template_kwargs` by clients that send it.
- pi resends the whole conversation each turn: the slot's KV is reused (watch `cached` in the per-request log line).
- In scripts: run pi with stdin from `/dev/null` (with a non-TTY stdin it waits to read a prompt from it), and use
  `PI_CODING_AGENT_DIR` for a throwaway config. The automated pi tests: section 7.
- Result on the 26B (S6): a real coding session (find and fix a bug, add a function and its test) completed with
  every tool call parsed and executed; 7 / 8 repeated runs completed the task (the 8th: the empty turn below).

## 5. Troubleshooting

| symptom | cause / fix |
|---|---|
| `bind failed` / port in use | another server on the port: pick `--port 0` (any free port) or stop the old one; a crashed test can leave a server running: `pkill -f lokinfer-server` only for servers you started |
| load fails with a GPU timeout (Metal error 1) on the 26B | another process holds the model (a second server, a Python reference): one 26B process at a time on a 32 GB Mac |
| `missing <graph>` / manifest errors | the folder is older than the code: re-export it (section 2) |
| HTTP 400 `context_length_exceeded` | the prompt does not fit `--ctx-size`: raise it (memory above) or let the client compact |
| HTTP 503 | more than `--max-queue` requests queued + running |
| identical sampled replies on retries | the client sends a fixed `seed`; without `seed` every request gets a fresh one |
| the reply is empty, finish `stop`, right after a tool result (Gemma 4, thinking off, temperature 1) | model-side, see below |
| text arrives late, all at once | a tool call is held until it is closed (by design); plain text streams per token |
| llama-server comparison differs in prompt tokens | llama-server renders Gemma 4 with thinking on unless `enable_thinking: false` is sent |
| a test or bench hangs on first request after an idle period | an idle kept-alive socket was closed by the server (5 s keep-alive): clients must reconnect before sending (the bench worker does) |

**The empty turn after `<|channel>thought` (Gemma 4 26B, open).** At temperature 1 with thinking off, the 26B sometimes
opens a thought channel and ends its turn at once (1 / 8 pi runs in S6, right after a `read` tool result); the server
drops the bare label, so the reply is empty and pi stops (re-prompting continues). Cause (research after S6): the
Gemma 4 template prefills the empty thought block `<|channel>thought\n<channel|>` in the generation prompt when
thinking is off, except after a tool response, where it appends nothing; the model must then write the empty block
itself and sometimes ends the turn inside it. llama-server (the same template, its parser puts everything after
`<|channel>thought` in reasoning: `content` ""), mlx-lm, vLLM and ollama all show the same symptom (vLLM issue 66430:
110 / 110 self-written empty blocks after tool responses without an extra template branch, 0 / 110 with it; ollama
issue 17823). llama-server's only mitigation is opt-in: `reasoning_budget_tokens: 0` forces the channel closed when a
thought opens. Candidate fixes (not done): prefill the empty block after tool responses too when thinking is off
(26B / 31B only; the small Gemma 4 models never prefill it), and / or ban the `<|channel>` id (100) while sampling with
thinking off, or force `<channel|>` right after it.

## 6. Benchmarks

### 6.1 Servers side by side: `bench/server/concurrency.py`

Closed-loop multi-turn clients over kept-alive connections (`bench/e2e/workers/openai_http_worker.py`: stamps right
before the request bytes are written, greedy, `ignore_eos` (mlx_lm.server: an EOS logit bias), thinking off for every
engine). Each engine runs alone (one server at a time), `--rounds` times in rotation; the engines are launched by the
script (lokinfer-server from `build-server/`; llama-server b13039 from `<baselines>/llama.cpp-e2e/build-server`;
mlx_lm.server from `<baselines>/mlx-lm-venv` through `bench/server/mlx_server_launch.py`; `<baselines>` =
`$LOKINFER_BASELINES` or `scripts/lk-config baselines_dir`).

```sh
scripts/lk-lock /tmp/lokinfer-bigmodel.lock .venv/bin/python -m bench.server.concurrency \
    --model gemma-4-26b-a4b-it-qat-q4_0 --slots 1 --engines lokinfer,llama,mlx \
    --scenarios pi1,long8k1,long16k1 --rounds 2 --out /tmp/rows.jsonl
```

| scenario | shape |
|---|---|
| `pi1` / `pi2` | 1 / 2 clients; a pi-like system prompt with 4 tool schemas as text (~1.6k tokens, shared), 6 turns of ~40-token user messages, 128 output tokens per turn |
| `long8k1` / `long8k` | 1 / 2 clients; each its own ~8k-token document in turn 1, then 2 short turns, 128 output tokens |
| `long16k1` / `long16k` | the same with ~16k-token documents |

Output per engine and scenario: TTFT of turn 1 (cold), TTFT of the later turns (warm, the prefix cached), TPOT per
stream, aggregate output tokens/s, cached tokens of warm turns, resent requests (must be 0). Every scenario has its
own texts so one scenario never finds another's prompt in a server's cache. Rules learned the hard way: wait for a
quiet CPU before a run (other processes > 80 % CPU doubled TPOT on some rounds), check that `resent` is 0, and read
the cold rows only when `cached_tokens` of turn 1 is 0.

Engine settings: lokinfer-server `--slots N --ctx-size <scenario ctx>`; llama-server `-np N -c <N x ctx> -fa on -ctk
f16 -ctv f16 -b 2048 -ub 2048 -t 4 --jinja` on the Q4_K_XL GGUF the lokinfer fold comes from; mlx_lm.server on the
Q4_0 MLX conversion with mlx-lm's own router convention (f16 router + 8-bit router.proj; with the checkpoint's f32
routers its decode is ~3x slower). `tools` are rendered into the system prompt text instead of sent as `tools`
(llama-server refuses `tools` + `ignore_eos`).

### 6.2 Server rows in the E2E runner

`bench/e2e/run.py --engines lokinfer,http-lokinfer,http-llama,http-mlx[,-warm] --paired` runs the E2E scenarios
(chat-short, balanced, prompt-long, multiturn-warm) through the servers next to the in-process engines, with the E2E
assertions (prompt ids, output ids). Server rows are their own section and are never recorded into the dashboard
(`bench/e2e/README.md`, "Servers through HTTP").

### 6.3 Server path micro-benchmarks: `lokinfer-server-bench`

| command | measures |
|---|---|
| `lokinfer-server-bench stream [--allocs 1]` | per-token event -> client read latency on the mock model (`event_to_awake_us`, `awake_to_read_us`), allocations per token |
| `lokinfer-server-bench floor [--direct 1]` | the OS floor of the same path without HTTP (mutex + condvar handoff + loopback send) |
| `lokinfer-server-bench parse --kb 400` | JSON parse + request mapping of a large agent conversation |
| `lokinfer-server-bench render [--corpus]` | chat template render + tokenize at 10k / 50k / 100k tokens |
| `lokinfer-server-bench tokcheck` | tokenizer vs the committed HF goldens |

### 6.4 Results summary (all on an M-series Mac, 32 GB; medians)

| phase (date) | model | setup | result vs the fastest of llama-server / mlx_lm.server |
|---|---|---|---|
| S2 (2026-12-21) | mock | pi end to end on a scripted model | pi completes multi-turn tool loops; per-request ~90-135 us |
| S3 (2026-12-21) | mock / tiny | server path | per-token overhead within 0-8 us of the OS floor, 0 allocations per token; 400 KB request parse 0.55 ms; 50k-token render + tokenize 9.5 ms |
| S4 (2026-12-21) | Llama 3.2 1B f16 | 1 client, E2E scenarios | fastest on 8 / 8 TTFT / TPOT cells: TTFT 0.59-0.95x, TPOT 0.74-0.79x |
| S5 (2026-12-21) | Llama 3.2 1B f16 | 2 slots, 2 clients, pi2 / long8k / long16k | #1 on 12 / 12 cells: TTFT cold 0.65-0.72x, warm 0.70-0.79x, TPOT 0.81-0.89x, tok/s 1.14-1.31x |
| S6 (2026-12-21) | Gemma 4 26B-A4B Q4_0 | 1 and 2 clients, pi / 8k / 16k | #1 on 24 / 24 cells: TTFT cold 0.41-0.75x, warm 0.45-0.89x, TPOT 0.62-0.79x, tok/s 1.38-1.54x |

Single-client 26B numbers (S6): pi1 TTFT cold 1410 ms / warm 305 ms / TPOT 9.8 ms (llama-server 1879 / 526 / 14.0),
long8k1 6335 / 365 / 10.1 (9351 / 737 / 16.3), long16k1 16393 / 412 / 10.6 (26494 / 885 / 16.3). Full tables in the
phase notes.

### 6.5a Speed at context depth: `bench/server/depth.py`

How fast is a turn when the conversation already holds D tokens? The llama-bench `-d` convention (llama.cpp PR 13096,
discussion 16578), through the servers like llama-benchy `--enable-prefix-caching`: one real multi-turn conversation
per engine is grown to each depth with untimed turns, then one timed turn appends ~2048 tokens and generates 128.
Rows: TTFT of that turn (the new tokens read over the cached ones), decode tok/s, the server's `cached_tokens`
(a turn that re-read everything shows here), and optionally a cold re-read of the whole conversation (the cache-miss
case: server restart, another conversation on the single slot). The text is real prose / code (the docs): an MoE's
expert loads depend on the content, random ids would fake the expert cache. Pilot first (depths 0 and 4096, both
engines) and check `cached` = the depth before a long run.

MN5 (mn5-mxfp4-256k, 2026-12-22): a 2k-token turn starts in 6.1-6.6 s at every depth 0..229k, decode 27-35 tok/s
(229k: 27); llama-server 12.9-20 s and 8.3-8.7 tok/s at 0..33k. Cold re-read: 35k 74 s, 133k 318 s.

### 6.5b A coding agent's real traffic: `bench/server/pi_task.py`

pi runs small real coding tasks (fix a bug, add a function + tests) against each server, rounds alternating the
engines; per task: wall time, turns, solved (the task's own check), tokens. Outputs differ between engines (greedy
splits at near-ties), so compare wall time per solved task with the turns next to it.

MN5 (mn5-mxfp4-128k, both servers on the model's recommended sampling, 2026-12-22, 3 rounds, 12 / 12 solved):
fix-median 26.9 s vs llama-server 49.9 s, add-function 32.6 vs 66.7 s (same median turns and output tokens).
Decode inside pi (every request's timing line, 2026-12-22 12:42 rerun, lokinfer 24.0 / 33.1 s): lokinfer 54 ms / token
(18.5 tok/s) over 30 requests, llama-server 123 ms / token (8.1 tok/s) over 31; the first ~1,400-token prompt 5.6 s vs
10.2-11.7 s. Slower than the depth benchmark's 27-35 tok/s: pi's turns are short and switch between reading code and
writing, so more experts come from the SSD.

### 6.5 Known limits and open items

- **Two concurrent streams cost ~2x one on the 26B MoE.** `decode_b2` runs both rows in one forward, but the
  top-8-of-128 experts of two rows barely overlap, the few-row Q4_0 GEMM is not cheaper than two GEMVs, and the LM
  head runs per row: TPOT 18.8-24.3 ms with 2 streams vs 9.8-10.6 ms alone, so 2 clients give ~9 % more total tokens/s.
  Not pursued: the user dropped multi-client work (one client is the use case).
- **`decode_b2` is not batch-invariant on the 26B**: a concurrent greedy stream can split from the same request run
  alone at a near-tie (the few-row GEMM and the T = 2 MoE grids sum in another order). The 1B is batch-invariant.
- **The empty turn after a thought opener** (section 5).
- **Sampled decoding is not pipelined.** With `temperature` > 0 (pi's default on Gemma 4: the folder's temperature 1)
  each step runs the one-token prefill graph, copies the full logits row (262k floats on Gemma 4) to the host and
  samples on the CPU, with no token-in / token-out ring and no batching; the greedy path (all benchmarks above) runs
  pipelined with the argmax on the GPU. The sampled-path TPOT was never measured against llama-server (which also
  samples on the CPU by default). First thing to measure if single-client agent latency matters.
- **`presence_penalty` / `frequency_penalty`** are validated but not applied (no field reaches the sampler).
- **S7 (dropped by the user, 2026-12-21).** Planned: optimize the server on the 26B and re-compare (first 2-client
  throughput, then single-client TTFT / TPOT, then only the layers Mistral 5 Nano will reuse: server path, text front
  end, sampling / detokenize, runtime host side, Session machinery, with a per-component table vs llama-server). The
  user dropped it before any change; no S7 code exists. The research gathered for it (llama-server's per-token host
  path, the empty-turn cause) is summarized in this doc and in the S6 notes.

## 7. Tests

| suite | command | needs |
|---|---|---|
| Catch2: output parser, OpenAI mapping, engine (also in `lokinfer_unit_tests`) | `build-server/lokinfer_server_tests` | nothing |
| conformance (mock model over HTTP: streaming shapes, tool calls, errors, cancel, slots) | `.venv/bin/python -m pytest tests/python/test_server_conformance.py` | the built server |
| HTTP bench worker (mock) | `.venv/bin/python -m pytest tests/python/test_server_http_worker.py` | the built server |
| pi end to end on the mock | `.venv/bin/python -m pytest tests/python/test_server_pi_e2e.py --run-slow` | pi (`LOKINFER_PI_BIN` or PATH) |
| real-model correctness gates | `LK_SERVER_REAL_MODEL=<id> scripts/lk-lock /tmp/lokinfer-bigmodel.lock .venv/bin/python -m pytest -p no:cacheprovider tests/python/test_server_real_model.py` | an exported folder, the GPU lock |

The pytest files find the binary through `LOKINFER_SERVER_BIN`, `LOKINFER_BUILD_DIR`, `build-server/` or `build/`, and
skip when it is not built. They are part of the normal suite (`scripts/test.sh`); the real-model file skips unless
`LK_SERVER_REAL_MODEL` is set.

Real-model gates (`test_server_real_model.py`; 26B 14 / 14, 1B 12 / 12 + 1 skip at S6):
prompt ids (`/lk/ids`) = the in-process pipeline = the E2E scenario goldens; greedy output ids through HTTP = the
in-process pipeline (`lk_return_ids`); stream = non-stream; a warm turn = the cold run of the same prompt (up to the
generation-prompt tail); a shared system prompt copied into a free slot = in-place reuse; concurrent streams complete
(the 1B: and equal the request alone; the 26B: equal for at least 16 tokens, see 6.5); tool call round trip; thinking
via `chat_template_kwargs` (reasoning returned apart from content); cancel frees the slot; pi end to end on the real
model (reads a file, answers, later turns reuse the slot). The reference worker (`LK_REF_PYTHON`, default the repo's
`.venv` python) and the server never hold the model at the same time.

## 8. Tips and gotchas (from the diary)

- With `http.client` keep-alive, always read a streamed response to its end (past `data: [DONE]`) before reusing the
  connection; otherwise the next request fails after it was sent and a naive retry runs it twice on the server.
- A server bench must check for resent requests and for cached tokens on "cold" turns.
- Two-clients prefill cost is ~2x one client's cold TTFT on every engine: the documents prefill one after the other.
- The per-request log line and `/lk/stats` are the first things to look at for slot reuse problems (`cached` per request, per-slot
  cached tokens and users).
- Prompt-cache rule: "warm = keeps >= 90 % of the slot" (llama.cpp's idea) wrongly took another agent's slot when a
  long shared system prompt dominated a first turn; warm is "the new prompt continues the slot's last prompt".
- The engine thread owns the GPU context: slot cleanup at shutdown must run on it (draining from the main thread
  corrupted the autorelease pool at exit).
