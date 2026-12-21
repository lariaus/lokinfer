# The E2E text pipeline

lokinfer's text layer turns a text LLM's compiled forward pass into a chat / completion engine: messages or raw text
in, streamed text out, on the Mac GPU and fully on the iPhone. Method and design: docs/how-to-port-transformer-model.txt
(the guide) and docs/how-to-port-transformer-model-details.md (the details); the first port is Llama 3
(docs/impl-notes/llama3-e2e-plan.md).

## Pieces

| piece | where | what |
|---|---|---|
| tokenizer | `include/lokinfer/text/tokenizer.h`, `src/text/tokenizer*.cpp` | byte-level BPE from a compact `.lktok` file (Qwen2 / Llama 3 split schemes, NFC or none, `ignore_merges`) or SentencePiece-style BPE (Gemma 4: byte fallback, `▁` read as a space, no pre-split), identical to Hugging Face `tokenizers`; streaming detokenizer with UTF-8 hold-back |
| chat templates | `include/lokinfer/text/jinja.h`, `src/text/jinja*.cpp` | a Jinja-subset interpreter with transformers' environment (byte-identical renders), segments tagged template / user text |
| sampler | `include/lokinfer/text/sampler.h` | bias, penalties, temperature, top-k, top-p, min-p, Gumbel-max with a counter RNG keyed by (seed, position, token) |
| stop strings | `include/lokinfer/text/stop.h` | byte KMP with hold-back on the streamed text |
| reasoning | `include/lokinfer/text/reasoning.h` | thinking output split from the answer on ids (manifest `reasoning`: open / close markers + label); start state from the prompt; `result.reasoning`, `onReasoningDelta`; `--think on|off|auto` (knob `template.thinking`) sets the template's `enable_thinking` |
| pipeline | `include/lokinfer/text/pipeline.h`, `src/text/pipeline.cpp` | `TextModel::load(dir)`, `Session::generate(request)`: render, tokenize, longest-common-prefix KV reuse, chunked prefill, the pipelined decode loop (token in / token out on the GPU, one step in flight), stop ids / strings, stamps |
| media input | `include/lokinfer/audio/audio.h`, `src/audio/*.cpp`, `pipeline.cpp` | audio items of a request (S3): decode / resample / log-mel (streaming == batch), the model's encoder graph, placeholder expansion, rows spliced in the prefill, media-keyed prefix reuse, encoder-output cache |
| post-processors | `include/lokinfer/text/postprocess.h` | the manifest's `post_process` on the output (`qwen3_asr`: language + transcription, repetition fix) |
| config | `include/lokinfer/text/options.h` | knob registry, model defaults (`e2e_options.json`), precedence built-in < model < `--config` < `LOKINFER_E2E_*` < CLI with override warnings, bench-mode constraints, config hash |
| CLIs | `tools/lokinfer_decode.cpp`, `tools/lokinfer_chat.cpp` | `lokinfer-decode` (one request), `lokinfer-chat` (interactive) |
| device | `src/remote/server.cpp` | LokiHost messages `LOAD_PIPELINE` / `GENERATE` / `FREE_PIPELINE`: the whole pipeline on the phone, device stamps |

## Model folders

`models/<family>/export_text.py` writes `~/.cache/lokinfer/models/<model id>/` (format `lokinfer-text/1`):
`manifest.json` (stop ids, KV geometry, prefill chunk, sha256 of the source files), `tokenizer.lktok`,
`chat_template.jinja`, `e2e_options.json` (defaults: `generation_config.json` imported, per-device context sizes),
`prefill.gpu.skel` + `prefill_kv.gpu.skel` (non-final chunks: no LM head) + `decode.gpu.skel` (graph skeletons with every target's tuned runtime options) over shared
`blobs/<sha256>` weights.

- **KV groups** (`kv_groups`, G31E): one graph input per group, `f16[layers, 2, rows, width]` in order; `rows` a number
  = a ring (position p at row p % rows; its layers attend over the last `window` positions; rows >= window - 1 + the
  prefill chunk), `"ctx"` = linear over the context. Prefix reuse checks every ring (`ringReusablePrefix`: the ring
  must still hold the window before the common prefix, else start over). The older `kv` object = one linear group.
- **State groups** (`"kind": "state"`, Q38E): a recurrent state of any dtype / shape (`{"name", "kind": "state",
  "dtype": "f16"|"f32", "shape": [...]}`), one graph input like a KV group. It cannot rewind: reuse only for an exact
  continuation, or from the snapshot taken where `state_snapshot.after` (an id sequence: the assistant header) last
  ends in the prompt (`stateReusablePrefix` / `stateSnapshotPoint`). Stats: `state_snapshots`, `state_restores`.
- **Weights in place** (G31E): a `constants` entry may be `{"file", "offset", "size"}` instead of a blob path: a byte
  range of another file, mapped once per file (`readModelSplit` with `ConstantRange`). The Gemma 4 / Qwen3.8 folders reference
  the fold's `.npy` files this way (models/text_export.py; no second copy on disk or in memory); re-export after a
  re-fold. The export builds the graphs over `lk.from_numpy(arr, device="gpu", alias=True)` constants (a GPU tensor
  over the memory-mapped array, wrapped zero-copy when bound) so `lkm_split` sees the file's own memory.

```
.venv/bin/python -m models.llama3.export_text 1b     # llama-3.2-1b-instruct (~1 min, 2.5 GB)
.venv/bin/python -m models.llama3.export_text 8b     # llama-3.1-8b-instruct (~4 min, 15 GB)
.venv/bin/python -m models.gemma4.export_text        # gemma-4-31b-it-qat-q4_0 (~6 s, 10 MB: weights stay in the fold)
.venv/bin/python -m models.qwen38.export_text        # qwen3.8-27b-q5_k_m (~15 s, 31 MB: weights stay in the fold)
```

### Media input (audio models; S3, docs/impl-notes/qwen3-asr-e2e-plan.md)

Extra manifest keys: `inputs.audio` (the front-end recipe, `lk::audio::AudioSpec` JSON: sample rate, resampler, log-mel
knobs, token formula, encoder window; unknown keys fail), `inputs.audio_encoder` (`graph`, `placeholder_id`,
`rows_dim`), per graph `inputs` (default `["ids", "pos", "kv"]`; a graph that splices media: `["ids", "media", "pos",
"kv"]`), `post_process`. Qwen3-ASR's folder (`python -m models.qwen3_asr.export`, `--text-only` rewrites the manifest
without rebuilding graphs; the C++ `ModelStore` writes the same manifest) is `lokinfer-text/1` and still carries the
speech `recipe` for `lk::speech::SpeechToText`, which runs every GPU pass through this pipeline
(`LOKINFER_STT_LEGACY=1`: its own loop, for A/B runs).

Request: chat content parts `{"type": "audio"}` (one placeholder each, the model's chat template), `media` (PCM at
any rate / channel count, or precomputed features), `assistant_prefix` (e.g. `language English<asr_text>`),
`media_cache`. Result: `output` / `language` (post-processed), `stats.media_tokens`, stamps `features` / `encoded`.

```python
r = s.generate(json.dumps([{"role": "system", "content": "Glossary: ..."},
                           {"role": "user", "content": [{"type": "audio"}]}]),
               audio=[pcm.tolist()], audio_rates=[16000], assistant_prefix="language English<asr_text>")
r["output"], r["language"], r["stats"]["media_tokens"]
```

## Knobs (the registry of `src/text/options.cpp`; tests/python/test_transcribe_config.py checks every key is here)

Scope: load (at creation) / session / request / ux. Tag: exact (same tokens), lossless (same math up to reassociation),
lossy (changes the output: refused in bench mode), - (an input of the request, not a pipeline change). Env:
`LOKINFER_E2E_<KEY>` (upper case, `.` -> `_`).

| key | flag | scope | type | built-in | tag | what |
|---|---|---|---|---|---|---|
| `ctx.size` | `-c, --ctx-size` | load | int | 8192 | exact | KV capacity in positions (Qwen3-ASR: the longest one pass; mac-gpu 25600, iphone-gpu 6656) |
| `decode.pipeline_depth` | `--pipeline-depth` | load | 0 / 1 | 1 | exact | decode steps launched before the previous token is read (Qwen3-ASR default 0: P5) |
| `kv.prefix_reuse` | `--no-prefix-reuse` | load | bool | true | exact | reuse the KV cache up to the longest common prefix |
| `media.cache` | `--no-media-cache` / `--media-cache` | load | bool | true | exact | encoder-output cache keyed by the audio content (Qwen3-ASR default false; bench: forced false) |
| `prefill.chunk` | `--prefill-chunk` | load | int | 0 | lossless | prompt rows per prefill pass, 0 = the model's default (read by the Mistral 5 Nano Python pipeline: 1024) |
| `moe.gpu_cache_gb` / `moe.host_cache_gb` | `--expert-cache-gb` / `--expert-host-gb` | load | float | 0 / 0 | exact | out-of-core MoE expert cache: GPU slot pool (0 = what fits next to the resident weights) and the host-RAM second level (Mistral 5 Nano: 6) |
| `moe.prefetch` | `--no-expert-prefetch` | load | bool | true | exact | read each MoE block's predicted experts while the previous block runs |
| `template.date` | `--date` | session | string | today | - | the chat template's date |
| `template.thinking` | `--think` | session | auto / on / off | auto | - | thinking switch |
| `template.reasoning_effort` | `--reasoning-effort` | session | string | "" | - | the template's `reasoning_effort` kwarg, empty = the template's default (Mistral 5 Nano: low / high / max, default high) |
| `asr.language` | `--language` | session | string | English | - | forced language name, or `auto` (detected) |
| `asr.context` | `--context`, `--context-file`, `--prompt` | session | string | "" | - | context (system message) |
| `sampler.temperature` | `--temp` | request | float | 0 | - | 0 = greedy |
| `sampler.top_k` / `top_p` / `min_p` | `--top-k` / `--top-p` / `--min-p` | request | | 0 / 1 / 0 | - | off at the built-in values |
| `sampler.repeat_penalty` / `presence_penalty` / `frequency_penalty` | `--repeat-penalty` / ... | request | float | 1 / 0 / 0 | - | |
| `sampler.seed` | `-s, --seed` | request | int | 0 | - | counter RNG seed |
| `gen.max_output_tokens` | `-n, --max-output-tokens` (`--max-new-tokens` in lokinfer-transcribe) | request | int | -1 | - | -1 = unlimited (transcribe: the asr rule) |
| `asr.max_new_base` / `asr.max_new_per_second` | `--max-new-base` / `--max-new-per-second` | request | int | 128 / 8 | - | per pass output cap = base + per_second x seconds |
| `asr.pass_seconds` | `--max-pass-seconds` | request | float | 0 | lossy | split longer audio at quiet points (0 = one pass unless beyond ctx.size) |
| `asr.fix_repetitions` | `--no-fix-repetitions` | request | bool | true | - | the reference's repetition clean-up |
| `asr.stream_chunk_s` | `--chunk-s` | session | float | 2 | - | live (S8): audio seconds per update; each update re-reads all audio so far |
| `asr.stream_unfixed_chunks` | `--unfixed-chunks` | session | int | 2 | - | live: updates before the previous output is fed back as a fixed prefix |
| `asr.stream_unfixed_tokens` | `--unfixed-tokens` | session | int | 5 | - | live: tokens at the end of the previous output each update may revise |
| `stop.ignore_eos` | `--ignore-eos` | request | bool | false | - | text bench: forced true; Qwen3-ASR bench: forced false (to EOS) |
| `out.stream` | `--no-stream` | ux | bool | true | ux | stream text as it is generated |

A model changes or extends bench mode's forced values with `"_bench_forced"` in its `e2e_options.json` (Qwen3-ASR:
`stop.ignore_eos` false, `media.cache` false, greedy): its benchmark protocol is the model's, not the text LLMs'.

## CLIs

```
build/lokinfer-decode -m llama-3.2-1b-instruct -p "Explain how a bicycle works." -n 128 --dump-stats
build/lokinfer-decode -m llama-3.1-8b-instruct --raw -f prompt.txt --greedy --stats-json -
build/lokinfer-decode -m llama-3.2-1b-instruct --print-config --mode bench
build/lokinfer-chat -m llama-3.2-1b-instruct            # Ctrl+C stops an answer; twice (or Ctrl+D) exits
```

stdout carries only model text; banners, warnings and stats go to stderr. Exit codes: 0 done, 1 runtime error,
2 invalid arguments / configuration, 130 interrupted. `--mode bench` forces greedy + ignore-EOS and rejects overrides.

Python-loop models: a model folder whose `manifest.json` says `"format": "lokinfer-python/1"` (with `python`, `root`,
`module`) makes `lokinfer-decode` / `lokinfer-chat` exec that module's runner (`python -m <module> decode|chat <the same
arguments>`, tools/python_runner.h) before
parsing anything. The runner mirrors the flags, output, exit codes, stats block and stats JSON, and refuses flags that
do not apply. Mistral 5 Nano (out of core, models/mn5/cli.py): `.venv/bin/python -m models.mn5.cli install`, then
`build/lokinfer-decode -m mn5 -p "..." --reasoning-effort low --dump-stats`, `build/lokinfer-chat -m mn5`. Chat keeps each
answer's reasoning in the history (the template replays it) and reuses the cached prefix between turns.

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
| `tests/python/test_text_tokenizer_gemma4.py` | the same for Gemma 4's SPM BPE (+ decode of every fuzz case, byte-fallback streaming) |
| `tests/python/test_text_jinja.py`, `tests/unit/test_text_jinja.cpp` | templates of 10 families byte-identical to transformers |
| `tests/python/test_text_sampler.py` | llama.cpp / HF sampler tables, chi-square, seeds, stop matcher |
| `tests/models/test_llama3_e2e.py` | greedy goldens with teacher-forced near-tie continuation (O1), pipelined == sync, warm == cold, stop / context, chat templates + sanitized ids, sampled seeds, logits-path == GPU greedy, stop strings, teacher-forced KL gate (O5), injected-fault check; `--device=iphone` runs them on the phone |
| `tests/python/test_text_cli.py`, `tests/python/test_text_config.py` | CLI I/O contract, exit codes, pty Ctrl+C, config precedence |
| `tests/python/test_text_audio.py` | audio through the pipeline (Qwen3-ASR): S1 offline goldens (context / detected language) + every clip golden (2 s - 20 min, near-tie rule), media-keyed prefix reuse, encoder cache, two items, 48 kHz input, errors |
| `tests/python/test_text_postprocess.py` | `qwen3_asr` post-processor vs transformers' parser (cases + 3000-string fuzz) |
| `tests/python/test_audio_frontend.py`, `tests/unit/test_audio.cpp` | the audio front end (S2): recipes vs transformers, streaming == batch (Mac + iPhone), decoder vs ffmpeg |

## Benchmarks

`bench/e2e/` (README there): scenarios with exact ISL / OSL and stored ids, the orchestrator `run.py` (rounds,
rotation, warm-up, assertions), one worker per engine, results on the dashboard page `perf/e2e.html`. Model-specific pipeline facts and results: docs/models/llama3.md "E2E pipeline".
