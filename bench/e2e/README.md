# E2E text benchmark harness

Method: docs/how-to-port-transformer-model-details.md "E2E Text Models results Dashboard" (scenarios, measurement
points, adapters, assertions, protocol per card, result schema). Plan: docs/impl-notes/llama3-e2e-plan.md L6.

- `scenarios.py`: the scenario files (`scenarios/<model>/<id>.json`; prompts frozen in `prompts/`).
- `run.py`: the orchestrator (Mac): one worker process per engine, rounds with rotated engine order, warm-up, the
  assertions, raw records to `perf/e2e-raw/*.jsonl`, aggregated rows to `perf/e2e-results.json`.
- `workers/`: one worker per engine (Mac). iPhone: lokinfer runs through LokiHost's GENERATE (device stamps);
  baseline engines run in their own harness apps speaking the same messages.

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

Errors: `{"error": "message"}` on the reply line; the orchestrator records nothing for that engine x scenario.

Derived by the orchestrator, identically for every engine: `ttft_ms = (t_first_emit - t_submit) / 1e6`,
`tpot_ms = (t_last_emit - t_first_emit) / 1e6 / (n_out - 1)`.

## Assertions (a row is recorded only if all pass)

1. `ids` equals the scenario's stored `prompt_ids` (once per engine x scenario, untimed).
2. `n_out == osl` on every timed run.
3. Token sanity: `output_ids` vs lokinfer's, first divergence index stored (not a gate; < 5 is held for review).
4. Cold means cold: `cached_tokens` is 0 (or null) on cold runs.
5. Warm means warm: `cached_tokens >= expected_cached - 4` on the warm scenario.
6. Same weights: every engine runs the same f16 values (a one-time weight check per engine's converted files).
