# The E2E text pipeline

lokinfer's text layer turns a text LLM's compiled forward pass into a chat / completion engine: messages or raw text
in, streamed text out, on the Mac GPU and fully on the iPhone. Method and design: docs/how-to-port-transformer-model.txt
(the guide) and docs/how-to-port-transformer-model-details.md (the details); the first port is Llama 3
(docs/impl-notes/llama3-e2e-plan.md).

## Pieces

| piece | where | what |
|---|---|---|
| tokenizer | `include/lokinfer/text/tokenizer.h`, `src/text/tokenizer*.cpp` | byte-level BPE from a compact `.lktok` file (Qwen2 / Llama 3 split schemes, NFC or none, `ignore_merges`), identical to Hugging Face `tokenizers`; streaming detokenizer with UTF-8 hold-back |
| chat templates | `include/lokinfer/text/jinja.h`, `src/text/jinja*.cpp` | a Jinja-subset interpreter with transformers' environment (byte-identical renders), segments tagged template / user text |
| sampler | `include/lokinfer/text/sampler.h` | bias, penalties, temperature, top-k, top-p, min-p, Gumbel-max with a counter RNG keyed by (seed, position, token) |
| stop strings | `include/lokinfer/text/stop.h` | byte KMP with hold-back on the streamed text |
| pipeline | `include/lokinfer/text/pipeline.h`, `src/text/pipeline.cpp` | `TextModel::load(dir)`, `Session::generate(request)`: render, tokenize, longest-common-prefix KV reuse, chunked prefill, the pipelined decode loop (token in / token out on the GPU, one step in flight), stop ids / strings, stamps |
| config | `include/lokinfer/text/options.h` | knob registry, model defaults (`e2e_options.json`), precedence built-in < model < `--config` < `LOKINFER_E2E_*` < CLI with override warnings, bench-mode constraints, config hash |
| CLIs | `tools/lokinfer_decode.cpp`, `tools/lokinfer_chat.cpp` | `lokinfer-decode` (one request), `lokinfer-chat` (interactive) |
| device | `src/remote/server.cpp` | LokiHost messages `LOAD_PIPELINE` / `GENERATE` / `FREE_PIPELINE`: the whole pipeline on the phone, device stamps |

## Model folders

`models/<family>/export_text.py` writes `~/.cache/lokinfer/models/<model id>/` (format `lokinfer-text/1`):
`manifest.json` (stop ids, KV geometry, prefill chunk, sha256 of the source files), `tokenizer.lktok`,
`chat_template.jinja`, `e2e_options.json` (defaults: `generation_config.json` imported, per-device context sizes),
`prefill.gpu.skel` + `prefill_kv.gpu.skel` (non-final chunks: no LM head) + `decode.gpu.skel` (graph skeletons with every target's tuned runtime options) over shared
`blobs/<sha256>` weights.

```
.venv/bin/python -m models.llama3.export_text 1b     # llama-3.2-1b-instruct (~1 min, 2.5 GB)
.venv/bin/python -m models.llama3.export_text 8b     # llama-3.1-8b-instruct (~4 min, 15 GB)
```

## CLIs

```
build/lokinfer-decode -m llama-3.2-1b-instruct -p "Explain how a bicycle works." -n 128 --dump-stats
build/lokinfer-decode -m llama-3.1-8b-instruct --raw -f prompt.txt --greedy --stats-json -
build/lokinfer-decode -m llama-3.2-1b-instruct --print-config --mode bench
build/lokinfer-chat -m llama-3.2-1b-instruct            # Ctrl+C stops an answer; twice (or Ctrl+D) exits
```

stdout carries only model text; banners, warnings and stats go to stderr. Exit codes: 0 done, 1 runtime error,
2 invalid arguments / configuration, 130 interrupted. `--mode bench` forces greedy + ignore-EOS and rejects overrides.

## Python

```python
from lokinfer import _lokinfer as C
m = C.text.TextModel.load(path)                    # ctx_size=, pipeline_depth=, warmup=
s = C.text.Session(m)
r = s.generate(messages=json.dumps([{"role": "user", "content": "Hi"}]), max_output_tokens=64,
               temperature=0.6, top_p=0.9, seed=1, stop=["\n\n"], on_delta=print)
r["text"], r["output_ids"], r["finish"], r["stats"]["ttft_ms"], r["stats"]["tpot_ms"]
```

On the phone (`lokinfer.remote.RemoteDevice`): `pid, ms = dev.load_pipeline(folder)` (uploads only the blobs the
phone lacks), `dev.generate(pid, messages=[...], ...)` (same fields; every stamp is the device's clock).

## Measurement points

`t_submit` before the template; TTFT ends at the first non-empty text delta; TPOT = (last emit - first emit) /
(n - 1). All stamps `CLOCK_UPTIME_RAW`, taken in the process that runs the pipeline (LokiHost on the phone).

## Tests

| file | what |
|---|---|
| `tests/python/test_text_tokenizer.py` | goldens (both special-token modes), fuzz vs HF, converters identical, linear-time repetitive inputs |
| `tests/python/test_text_jinja.py`, `tests/unit/test_text_jinja.cpp` | templates of 10 families byte-identical to transformers |
| `tests/python/test_text_sampler.py` | llama.cpp / HF sampler tables, chi-square, seeds, stop matcher |
| `tests/models/test_llama3_e2e.py` | greedy goldens with teacher-forced near-tie continuation (O1), pipelined == sync, warm == cold, stop / context, chat templates + sanitized ids, sampled seeds, logits-path == GPU greedy, stop strings, teacher-forced KL gate (O5), injected-fault check; `--device=iphone` runs them on the phone |
| `tests/python/test_text_cli.py`, `tests/python/test_text_config.py` | CLI I/O contract, exit codes, pty Ctrl+C, config precedence |

## Benchmarks

`bench/e2e/` (README there): scenarios with exact ISL / OSL and stored ids, the orchestrator `run.py` (rounds,
rotation, warm-up, assertions), one worker per engine, results on the dashboard page `perf/e2e.html`. Model-specific pipeline facts and results: docs/models/llama3.md "E2E pipeline".
