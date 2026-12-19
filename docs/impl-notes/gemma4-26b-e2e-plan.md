# Gemma 4 26B-A4B E2E text pipeline: plan (G26E)

Method: docs/how-to-port-transformer-model.txt + docs/how-to-port-transformer-model-details.md, on the generic text
layer (docs/text-pipeline.md) as extended for Gemma 4 31B (docs/impl-notes/gemma4-31b-e2e-plan.md: kv_groups, ring-aware
reuse, weights referenced in place) and Qwen3.8 (state groups, models/text_export.py). Every feature follows
docs/implementation-instructions.txt. Started 2026-12-19.

**Status (2026-12-19 15:59): G26E.0-.8 done** (commits 352e23c + the recorded page): E2E tests 16 / 16, lokinfer #1
on 6 / 6 E2E scenarios vs llama.cpp. User summary: docs/models/gemma4-26b.md "E2E pipeline". Deviations: the goldens'
gen_ids are the teacher-forced sequence (the f64 argmax kept apart); MLX not recorded (G26E.8 line).

## Goal (user, 2026-12-19 12:35)

"gemma-4-26b-a4b-it-qat GGUF UD-Q4_K_XL ... The goal is just to get it working correctly E2e passing all tests, spend
little amount of time optimizing to not be too slow, it's ok for now to be slow than other references." Mac GPU only.
The forward pass is ported (docs/impl-notes/gemma4-26b-port-plan.md; its optimization is paused by the user, so this
port changes model.py only for the E2E graph variants).

## Facts (checked 2026-12-19)

| item | value |
|---|---|
| weights | the GGUF (unsloth UD-Q4_K_XL, Q4_0 matrices), fold `~/.cache/lokinfer/gemma4moe/weights_26b_q4_0` (memory-mapped) |
| layers | 30: 25 sliding (8 KV heads x 256, window 1024) + 5 global (2 KV heads x 512); MoE (128 experts, top 8) + a dense MLP per layer |
| KV | sliding 25 x 2 x 2048 x 2 B = 200 KiB / token (a 2048-row ring: 400 MiB); global 5 x 2 x 1024 x 2 B = 20 KiB / token |
| tokenizer / template | `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json`: byte-identical to the 31B's (sha256 cc8d3a0c / 9f4fec4b / ae53464b; generation_config diff empty) |
| reasoning / stops | as G31E: `<\|channel>` / `<channel\|>`, label "thought\n"; stop ids [1, 106, 50] |
| goldens | `models/gemma4moe/goldens.py` -> `~/.cache/lokinfer/gemma4moe/ref/q4_0_26b_{short,medium,long}.npz`, incl. `g_true_router_gap` (router near-ties) |
| graphs | opt: a general graph (any T) and a T = 1 decode graph (dense MLP fused into the experts' grids, G26.14) |
| baselines | llama.cpp on the same GGUF; MLX copy `mlx-gemma-4-26B-A4B-it-qat-Q4_0` (15 GB, the QAT Q4_0 weights) |

## Steps

- G26E.0 this plan. Research: llama.cpp gemma4 MoE support notes, mlx-lm gemma4 MoE (switch layers), vLLM MoE batch
  invariance (routing per token, independent of the chunk).
- G26E.1 reference artifacts: `greedy_26b.json` from the npz goldens (rendered prompt, prompt ids, gen ids, margins),
  template goldens reused (same template: the 31B's `template_31b.json` applies; one check that the files are
  identical). Research: none beyond the 31B's (same files).
- G26E.2 tokenizer: the 31B's (identical `tokenizer.json`); a test that pins the sha256 equality. Research: none.
- G26E.3 template: identical file; the Jinja-vs-HF matrix gains the 26B snapshot id (one line). Research: none.
- G26E.4 model folder: `token_io` + `model.no_head` in `_build_opt_graph` (decode = the T = 1 graph with token in /
  token out; prefill = the general graph; prefill_kv = the general graph without the head);
  `models/gemma4moe/export_text.py` over `models/text_export.py` (kv_groups as the 31B's, ring 2048). Smoke: 65
  greedy tokens vs the golden. Research: mlx-lm / llama.cpp MoE decode paths (token-in graphs).
- G26E.5 loop + CLIs: generic; check chat + multi-turn (ring rule). Research: none new (G31E).
- G26E.6 config: e2e_options (sampling from generation_config, bench constraints, mac-gpu ctx 8448), bench registry +
  `_Ref` adapter + scenarios, llama.cpp worker entry, MLX models-e2e link. Research: model card sampling.
- G26E.7 tests `tests/models/test_gemma4_26b_e2e.py` as the 31B's; O1 near-tie rule extended with the router gap
  (a row whose router 8th / 9th gap is below the threshold may flip). Research: MoE KL tests (vLLM / SGLang MoE
  accuracy checks).
- G26E.8 light perf: recorded session lokinfer + llama.cpp (same GGUF, 2 rounds, as G31E / Q38E). MLX left for when optimization resumes: the goal accepts being slower than references, so its ranking changes no decision now; 3 engines need 3 rounds (~35 min). Research: llama.cpp /
  mlx-lm MoE E2E numbers on Apple Silicon.
- G26E.9 wrap-up: docs, normal suite, commit.

## Research notes (G26E.0)

- Expected range on Apple Silicon (community numbers, mixed quality): llama.cpp on an M1 Max 64 GB ~58 tok/s decode and
  ~300 tok/s prefill; MLX-based servers 75-85 tok/s on newer chips. Only active experts are read per token (~4B
  parameters), so decode should be several times the 31B's 20 tok/s. Sources: learn.arm.com "macos-hermes-gemma4-
  llamacpp" benchmark page, llmcheck.net gemma-4-26b-a4b, omlx.ai community benchmarks.
- MoE routing is per token: a chunked prefill and the T = 1 decode graph select the same experts up to f16 rounding;
  near-ties in the router (8th vs 9th expert) are the extra source of allowed divergence (the goldens' router gaps).
