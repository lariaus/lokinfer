# Mistral 5 Nano Preview (NemoChonk-Nano-95B-A7B, MXFP4 GGUF) on lokinfer, Mac GPU

`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` / `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (53.4 GB): 95 B
parameters, ~6.7 B active per token, on a 32 GB Mac (M2 Max). The model does not fit in RAM: the 47.9 GB of routed
experts are streamed from the SSD through a two-level expert cache (GPU pool + host RAM); the 5.45 GB trunk stays
resident. Plan and port steps: `docs/impl-notes/mn5-port-plan.md`; ops research: `docs/impl-notes/mn5-ops-research.md`;
C++ driver: `docs/impl-notes/mn5-cpp-driver-plan.md`; scorecards: `docs/impl-notes/mn5-mac-l1-scorecard.md`,
`docs/impl-notes/mn5-mac-l2-scorecard.md`; every experiment (kept and rejected):
`docs/optimization-diaries/mn5-mxfp4-mac-gpu.md`; what made the out-of-core path beat llama.cpp, as a checklist for the
next expert-streaming model: `docs/big-models.md` ("Out-of-core MoE").

Status (2026-12-22): Level 1 64 / 64 kernel cells, Level 2 7 / 7 (truncated 8-block GGUF, every expert resident), Level 3
12 / 12 (full model, experts from the SSD) ahead of llama.cpp (the only engine that streams this model's experts; MLX
would swap). L3 approved by the user 09:10. Serving through pi (lokinfer-server) done the same day.

## Level 3: the full model end to end (record 5, perf/e2e.html)

Same GGUF, same machine, llama.cpp with its MoE cache (`-cmoe --no-repack --moe-cache-mib 10000`), greedy.

| scenario | lokinfer TTFT / TPOT | llama.cpp TTFT / TPOT |
|---|---|---|
| chat-short | 2.73 s / 44.4 ms | 4.01 s / 118.9 ms |
| answer-long | 2.99 s / 41.9 ms | 4.97 s / 117.5 ms |
| balanced | 5.01 s / 31.4 ms | 13.30 s / 120.0 ms |
| prompt-long | 6.12 s / 29.0 ms | 27.05 s / 121.3 ms |
| prompt-xl | 17.03 s / 31.5 ms | 108.3 s / 113.7 ms |
| multiturn-warm | 1.62 s / 41.7 ms | 2.28 s / 120.3 ms |

## The model

| | value |
|---|---|
| blocks | 40: 4 GDP + dense FFN, 8 GDP only, 8 DSA + MoE, 20 GDP + MoE |
| residual | wide, 3 streams (hyper-connection read / write / mix per sublayer) |
| GDP mixer | Gated DeltaProduct linear attention: 24 heads, dk 128, dv 64, 3 Householder steps, conv k=4; fp32 state 24x64x128 per layer (fixed size: 28 MB total) |
| DSA mixer | sparse MQA: 16 query heads x 256, 1 KV head, no RoPE; lightning indexer (4 x 128) picks the top 2048 keys (dense up to 2048) |
| MoE | 512 experts, top 10, sigmoid router + bias, latent 768 (down 3072 -> 768, experts 768 -> 4096 -> 768, up 768 -> 3072), clamped relu^2, shared expert |
| weights | experts MXFP4 (one expert = 3.34 MB, 2 contiguous reads); everything else Q8_0 / F32 / BF16 |
| vocabulary | 262,144 (gpt2 BPE, tekken-num3), logits fp32 |
| KV | 8 DSA layers x (256 + 256 + 128) f16 = 10 KB / token (128k = 1.34 GB) |

## Files

| path | what |
|---|---|
| `models/mn5/` | reference, export (`export_text.py`), pipeline, CLI, `e2e_options.json` |
| `src/text/runners/moe_stream.{h,cpp}` | the C++ runner: segments, expert cache, prefetch, layer-major prefill, prefill window |
| `kernels/gpu/mn5_gpu.cpp` + Metal | the fused kernels (GDP, DSA + indexer, MXFP4 experts, wide residual) |
| `~/.cache/lokinfer/models/mn5-mxfp4*` | exported folders; `mn5` -> `mn5-mxfp4` (context 8448, the benchmark one); `mn5-mxfp4-32k / 64k / 128k / 256k` for long contexts (the runner's context = the folder's capacity) |

## Using it

```sh
build-server/lokinfer-server --model mn5-mxfp4-128k --ctx-size 131072 --slots 1 --port 8080
pi --provider lokinfer --model mn5-mxfp4-128k --thinking low
```

pi's `models.json`: `"reasoning": true`, `"contextWindow": 131072` (docs/server.md section 4). Notes:

- **Thinking**: the template always thinks; `reasoning_effort` (pi's thinking level) maps to its low / high / max through
  the manifest's `reasoning_effort_map` (none / minimal / low -> low, medium / high -> high, xhigh -> max).
- **Sampling**: chat defaults to Mistral's recommended temperature 1.0, top_p 1.0, min_p 0.005 (`e2e_options.json`
  `*/chat`); sampled decode runs as fast as greedy. Benchmarks are greedy.
- **Tool calls**: `[TOOL_CALLS]name[ARGS]{json}`, parallel calls supported (`tool_format: mistral`).
- **Context size**: 128k recommended for pi. Speed barely depends on how full the context is (a 2k-token turn starts in
  6.1-6.6 s and decodes at 27-35 tok/s from 0 to 229k cached tokens); the cost of a big window is a cache miss (server
  restart, another conversation on the one slot): the whole conversation is re-read, 74 s at 35k, 318 s at 133k.
- **Memory**: one slot (one expert cache; never two processes with the model). The host expert level sizes itself at
  load from memory that is free without squeezing other apps (minus the KV and the forward's arenas); it shrinks under
  memory pressure. Big buffers live in a per-command-buffer residency set (`runtime_settings: gpu.detach_min_mb 64`):
  without it decode slowed with the configured context (256k: 362 ms / token) once the GPU working set passed ~13 GB.

## Serving results (2026-12-22, docs/server.md 6.5a / 6.5b)

| | lokinfer | llama-server |
|---|---|---|
| 2k-token turn over a 33k conversation: wait / decode | 6.6 s / 32 tok/s | 15.7 s / 8.7 tok/s |
| pi task "fix a bug" (median of 3, all solved) | 26.9 s | 49.9 s |
| pi task "add a function + tests" | 32.6 s | 66.7 s |
| decode inside those pi tasks (every request) | 54 ms / token = 18.5 tok/s | 123 ms / token = 8.1 tok/s |
| pi's first prompt (~1,400 tokens) | 5.6 s | 10.2-11.7 s |

## Correctness

Goldens generated once piece by piece from the GGUF (one block in memory at a time); the forward pass matches them
(tests/models), greedy E2E output = llama.cpp's on the golden prompts up to near-ties (MN5.18). Server gates:
`LK_SERVER_REAL_MODEL=mn5 scripts/lk-lock /tmp/lokinfer-bigmodel.lock .venv/bin/python -m pytest
tests/python/test_server_real_model.py` (13 pass; cross-slot prefix copy is skipped: recurrent state can't be copied).

## Measuring this model

- L2: `bench/models/bench_mn5.py` (truncated 8-block GGUF, `bench/models/mn5_truncate_gguf.py`).
- L3: the E2E runner with the mn5 scenarios (`bench/e2e/scenarios/mn5/`), one engine at a time, `scripts/mac_wait_cool.py`
  between arms; the SSD's state matters (docs/big-models.md "Machine state").
- Decode profile: command-buffer timeline + runner counters (expert hits / SSD loads / waits per token).
- Serving: `bench/server/depth.py` (context depth) and `bench/server/pi_task.py` (pi tasks), both servers alternated.
