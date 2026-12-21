# E2E text benchmark harness

Method: docs/how-to-port-transformer-model-details.md "E2E Text Models results Dashboard" (scenarios, measurement
points, adapters, assertions, protocol per card, result schema). Plan: docs/impl-notes/llama3-e2e-plan.md L6.

- `scenarios.py`: the scenario files (`scenarios/<model>/<id>.json`; prompts frozen in `prompts/`).
- `run.py`: the orchestrator (Mac): one worker process per engine, rounds with rotated engine order, warm-up, the
  assertions, raw records to `perf/e2e-raw/*.jsonl`, aggregated rows to `perf/e2e-results.json`.
- `workers/`: one worker per engine (Mac). iPhone: lokinfer runs through LokiHost's GENERATE (device stamps);
  baseline engines run in their own harness apps speaking the same messages.
- `iphone_baselines.py`: the iPhone session (lokinfer + llama.cpp + MLX Swift apps, per-block phone lock, cool-down to
  nominal, LokiHost relaunch); `workers/coreai_iphone.py`: Core AI's iPhone rows.

Usage:

```
.venv/bin/python -m bench.e2e.run --model llama-3.1-8b-instruct --device mac-gpu --engines lokinfer,llamacpp,mlx --rounds 2 --repeats 2 --record
.venv/bin/python -m bench.e2e.iphone_baselines --model llama-3.2-1b-instruct --engines lokinfer,llamacpp,mlx-swift --rounds 2 --repeats 2 --record
.venv/bin/python -m bench.e2e.run --model llama-3.2-1b-instruct --device iphone-gpu --engines lokinfer --quick \
    --scenarios prompt-xl --lk-settings f16.attn_tensor_variant=0     # a settings A/B arm (never recorded)
```

- `--quick` (1 round x 2 repeats) is a correctness / iteration run, never a ranking. `--lk-settings` arms go into the
  lokinfer worker's `settings` and every load line prints the effective knobs (2026-11-30: before that fix the flag
  was silently ignored; check the printed knobs before trusting a null result).
- A Mac recording needs a quiet Mac: no builds (hold `/tmp/lokinfer-build.lock`), no phone test step computing float64
  references, no LokiHost deploy. A killed session resumes the paused media daemons (SIGTERM handler).

## Worker protocol (JSON lines on stdin / stdout; logs on stderr)

Every worker is a separate process (never two engines in one process; never the weights twice). Requests and replies
are one JSON object per line. Timestamps are nanoseconds of `CLOCK_UPTIME_RAW` taken **inside the worker** (Python:
`time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)`; C / Swift: `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)`).

| request | reply | notes |
|---|---|---|
| `{"cmd": "load", "model": ID, "files": {...}, "knobs": {...}}` | `{"ok": true, "engine", "version", "load_ms", "knobs"}` | untimed; `knobs` = the engine's committed best lossless settings (`workers/<engine>.knobs.json`) |
| `{"cmd": "ids", "messages", "kwargs", "add_generation_prompt": true}` | `{"ids": [...]}` | the engine's own render + tokenize path, untimed (assertion 1) |
| `{"cmd": "prime", "messages", "kwargs"}` | `{"ok": true, "cached_tokens"}` | warm scenario only: the conversation so far (ending with the last assistant message) through the engine's chat request path, untimed, `add_generation_prompt` false, 1 output token at most; the engine's own prefix reuse must hold it |
| `{"cmd": "run", "messages", "kwargs", "osl", "cold": bool}` | `{"t_submit", "t_first_emit", "t_last_emit", "n_out", "output_ids", "cached_tokens", "prefilled_tokens", "text"}` | the timed request: `cold` flushes the engine's cache first (untimed); `t_submit` is stamped right before handing the **messages** to the engine (template + tokenize inside TTFT); `t_first_emit` / `t_last_emit` at the first / last **non-empty** decoded text the engine hands over; greedy; exactly `osl` tokens (EOS ignored with "don't stop" semantics where the engine allows it); `cached_tokens` = the engine's own report (null if it has none) |
| `{"cmd": "quit"}` | (exit 0) | |

### Audio requests (speech-to-text models, kind "audio"; Qwen3-ASR E2E plan S7)

| request | reply | notes |
|---|---|---|
| `{"cmd": "ids", "audio": PATH, "messages", "assistant_prefix"}` | `{"ids": [...]}` | `audio` = raw 16 kHz mono f32 file; ids with every audio embedding row as `<\|audio_pad\|>` |
| `{"cmd": "run", "audio": PATH, "messages", "assistant_prefix", "max_new", "cold": true}` | `{"t_submit", "t_first_emit", "t_last_emit", "t_done", "stages": {"features", "encoded", "prefill_done", "first_token"}, "n_out", "output_ids", "cached_tokens", "text"}` | the PCM file is read before `t_submit` (untimed, every engine); the engine's own mel, encoder, prefill and greedy decode run **to EOS** (EOS included in `output_ids`) inside the span; `stages` optional (engine-exposed stage ends; llama.cpp: summed over its per-window encode / prefill calls) |

The results page ranks audio rows on TTFT and TPOT only, like text rows (the guide's two metrics; user, 2026-12-09:
no Final / E2E-latency chart, it equals TTFT + TPOT x (n_out - 1) here). The raw records also keep
`final_ms = (t_done or t_last_emit) - t_submit`, RTFx and the stage times `front_end` / `encoder` / `prefill`
(tooltip / profiling only). Growing scenarios (`dictation-growing`: one take re-sent as it grows, prefixes 2, 4 .. 16 s
and the whole 17.6 s, each a cold request with its own reference) carry `steps`; a timed run sends every step in
order, gates each, and counts the median step TTFT / TPOT (the iPhone harness apps get each step as its own scenario
`<id>@<seconds>`, merged into one row on the host). Gates: prompt ids equal; output ids equal to the reference's or first
different at a reference near-tie (top-2 margin < 0.05); cold = `cached_tokens` 0. Audio workers: lokinfer
(`lokinfer_worker.py`; ranked Mac set since 2026-12-09: mlx-qwen3-asr, mlx-audio, transcribe.cpp, llama.cpp,
mlx-audio-swift; transformers and CrispASR adapters kept for spot checks, not recorded: s7-bench.md), llama.cpp (`llamacpp/worker.cpp` with libmtmd, `files.mmproj`), transformers MPS f16
(`transformers_asr_worker.py`), transcribe.cpp (`transcribecpp/`, C API + a trace patch for ids / stamps),
CrispASR (`crispasr/`, its CLI's qwen3 sequence over the C API), mlx-qwen3-asr (`mlx_qwen3_asr_worker.py`),
mlx-audio (`mlx_audio_worker.py`), mlx-audio-swift (harness `--worker`; iPhone: `iphone_baselines.py`, plan mode
`--asr-e2e`); iPhone harness apps for llama.cpp (`llamacpp-e2e-ios`, mtmd) and transcribe.cpp
(`transcribecpp-e2e-ios`, `--transcribe-e2e`); Apple SpeechAnalyzer for information only
(`speechanalyzer_live.py`, never ranked). A prompt-ids mismatch rejects only that scenario (listed with the reason,
never timed). Research +
decisions per adapter: docs/impl-notes/research-asr-e2e/s7-bench.md.

### Live streaming: a profiling script, not on the results page

Live streaming (audio pushed at 1x, per-update latency, finalization latency, real-time margin) is not ranked on
perf/e2e.html (user, 2026-12-09): the page compares engines on identical requests, while live numbers depend on pacing,
chunk size and the streaming algorithm, and most engines have no streaming API. The live-like request pattern that is
ranked is `dictation-growing`. To benchmark / profile live mode:

- `bench/e2e/live.py --model qwen3-asr-1.7b [--device iphone-gpu] [--lk-settings stream.window_reuse=0] [--record]`:
  the live-* scenarios (`run.py --live`), every update gated against the reference trace; prints update p50 / p90 /
  max, real-time margin, worst lag, finalize; `--record` writes perf/e2e-live.json (its own file).
- `bench/e2e/speechanalyzer_live.py`: Apple SpeechAnalyzer on the same pacing (information only,
  perf/e2e-live-info.json).
- `build/lokinfer-transcribe --live [--format json] file.wav` (per-update timings) or `--mic` (real microphone).
- Mic and loopback testing strategies: docs/how-to-port-transformer-model-details.md, "Testing with a real microphone".

Errors: `{"error": "message"}` on the reply line; the orchestrator records nothing for that engine x scenario.

Derived by the orchestrator, identically for every engine: `ttft_ms = (t_first_emit - t_submit) / 1e6`,
`tpot_ms = (t_last_emit - t_first_emit) / 1e6 / (n_out - 1)`.

### Servers through HTTP (`workers/openai_http_worker.py`)

One generic worker drives any OpenAI-compatible chat server with the same protocol, so lokinfer-server, llama-server
and mlx_lm.server are configurations of one client (knobs `{"kind": "lokinfer" | "llama" | "mlx", "url",
"served_model", "launch": [argv] (optional)}`; stdlib only). `t_submit` is stamped right before the request bytes are
written on a kept-alive connection (render + tokenize run inside the server, inside TTFT). Cold = `cache_prompt: false`
(lokinfer-server, llama-server; mlx_lm.server has no per-request switch: `cold_supported` false). Prompt ids:
lokinfer-server `POST /lk/ids`, llama-server `/apply-template` + `/tokenize` (add_special, parse_special); output ids:
lokinfer-server's `lk_return_ids` extension (exact), llama-server `/tokenize` of the text (`output_ids_exact` false).
Server rows are a separate results section, never mixed with the in-process engine rows (never `--record` them).
Engines in `run.py` (S4, docs/impl-notes/lokinfer-server-s4.md): `http-lokinfer`, `http-llama`, `http-mlx` (prompt
cache off: every request cold), `http-mlx-warm` (default cache: multiturn-warm only); each `<engine>.knobs.json` holds
the launch argv per model (`{port}` = a free port, `{root}`, `{baselines}` = `$LOKINFER_BASELINES` or lk-config,
`~/`), and `eos_bias` stands in for `ignore_eos` on mlx_lm.server. `--paired` (Mac) keeps every engine loaded and
rotates each timed request across them (small models): one block per engine let the GPU state drift between blocks
(the same in-process TPOT read 13.3 then 7.0 ms minutes apart). The worker reads every response body to its end (stopping
at `[DONE]` left the response open: http.client then failed the next request after sending it and the resend ran it
twice on the server), reconnects before stamping a request when the server closed the idle kept-alive socket, and
flags (run.py rejects) any request it still had to resend. Example:
`LOKINFER_COOL_MIN_S=15 LOKINFER_COOL_CAP_S=45 scripts/lk-lock /tmp/lokinfer-bigmodel.lock .venv/bin/python -m
bench.e2e.run --model llama-3.2-1b-instruct --engines lokinfer,http-lokinfer,http-llama,http-mlx --scenarios
chat-short,balanced,prompt-long --rounds 2 --repeats 2 --paired`. Test: tests/python/test_server_http_worker.py.

## Assertions (a row is recorded only if all pass)

1. `ids` equals the scenario's stored `prompt_ids` (once per engine x scenario, untimed).
2. `n_out == osl` on every timed run.
3. Token sanity: `output_ids` vs lokinfer's, first divergence index stored (not a gate; < 5 is held for review).
4. Cold means cold: `cached_tokens` is 0 (or null) on cold runs.
5. Warm means warm: `cached_tokens >= expected_cached - 4` on the warm scenario.
6. Same weights: every engine runs the same f16 values (a one-time weight check per engine's converted files).

## Kernel shape list from the scenarios (S10 / S11 scorecards)

`asr_shapes.py` runs every Qwen3-ASR scenario once through the lokinfer worker with `LOKINFER_PROFILE=2` and writes
every kernel name + shape args with its call count per scenario (and the union) to `perf/qwen3-asr-shapes.json`; raw
profile logs go to `perf/e2e-raw/shapes/` (gitignored, regenerated). It uses the GPU (serialized profile): never during a recorded run. The
kernel and forward-pass scorecards take their shapes from this file, never from a hand-picked list.
