# Gemma 4 31B E2E text pipeline: plan (G31E)

Method: docs/how-to-port-transformer-model.txt (the user's guide) + docs/how-to-port-transformer-model-details.md (its
agent-facing companion), on top of the generic text layer built for Llama 3 (docs/impl-notes/llama3-e2e-plan.md,
docs/text-pipeline.md). Every feature below follows docs/implementation-instructions.txt (7 steps). Started
2026-12-19.

**Status (2026-12-19 14:10): G31E.0-.8 done** (commits 2004288, 7a2979f, 52ce5a9, 60a464c, 09ccf94 + the recorded
page): every E2E test green (16 slow tests), lokinfer #1 on 6 / 6 E2E scenarios vs llama.cpp. User summary:
docs/models/gemma4.md "E2E pipeline". Deviations from the plan: MLX not benchmarked (disk), goldens live in
tests/data/text/gemma4/ (one dir for both Gemma 4 models).

## Goal (user, 2026-12-19 12:35)

"Port gemma-4-31b-it-qat GGUF UD-Q4_K_XL on Mac GPU (unsloth/gemma-4-31B-it-qat-GGUF/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf)
with the how-to-port-transformer-model doc. The goal is just to get it working correctly E2e passing all tests, spend
little amount of time optimizing to not be too slow, it's ok for now to be slow than other references."

So: step 1 of the guide (everything correct, every test green), plus a short step 2 (easy wins only). No race to
beat the references. The forward pass is already ported and tuned (docs/models/gemma4.md, 72 / 72 L1 cells). Mac GPU
only (M2 Max 32 GB). Gemma 4 26B-A4B (G26E) comes later and reuses the tokenizer, template and KV work of this port:
same `tokenizer.json` (sha1 ba27496b), same `chat_template.jinja`.

## Facts this plan rests on (research 2026-12-19; sources at the end)

| item | value |
|---|---|
| weights | the GGUF (17.3 GB, every matrix Q4_0, norms F32), folded once to `~/.cache/lokinfer/gemma4/weights_31b_q4_0` (planar Q4_0 .npy, memory-mapped) by `models/gemma4/model.py` |
| layers | 60: 50 sliding (16 KV heads x 256, window 1024) + 10 global (i % 6 == 5: 4 KV heads x 512, k_eq_v) |
| KV bytes / token | sliding 50 x 2 x 4096 x 2 = 800 KiB (bounded by the ring); global 10 x 2 x 2048 x 2 = 80 KiB |
| tokenizer | `tokenizer.json` BPE, normalizer `Replace(" " -> "▁")` only (no dummy prefix), pre-tokenizer `Split(" ")` (never matches after the normalizer: BPE runs over each whole segment between added tokens), `byte_fallback: true`, `fuse_unk: true`, 262144 ids, 514906 merges (ranks not id-ordered), decoder `Replace(▁ -> " ") -> ByteFallback -> Fuse` (no Strip), no post-processor BOS |
| template | `<bos><|turn>user\nHi<turn|>\n<|turn>model\n` + thinking off: `<|channel>thought\n<channel|>` appended to the generation prompt (26B / 31B only); thinking on: `<|think|>\n` opens a system turn; `assistant` role renders as `model`; history goes through `strip_thinking` |
| stop ids | generation_config `[1, 106, 50]` = `<eos>`, `<turn|>`, `<|tool_response>`; bos 2 |
| sampling defaults | temperature 1.0, top_k 64, top_p 0.95 |
| logits | `30 tanh(z / 30)` soft cap (in the graph; monotonic, so greedy = argmax of z) |

## Architecture: what changes in the generic layer

The Llama-era pipeline assumes one KV tensor `[layers, 2, P, W]`, one tokenizer family (byte-level BPE) and blob files
holding a copy of every weight. Gemma 4 needs three generalizations; none of them is Gemma-specific code in C++.

1. **Tokenizer: a SentencePiece-style BPE scheme** (G31E.2). `tokenizer_convert.cpp` refuses `byte_fallback` today.
   New scheme: normalizer replace (`" " -> "▁"`), no pre-split (segments are the text between added tokens), merges
   with explicit ranks (O(n log n) heap merge, which already exists), unknown symbols -> `<0xHH>` byte tokens,
   decoder replace + byte fallback + fuse. `.lktok` gets a scheme field; the Python converter stays byte-identical
   with the C++ one. Streaming detokenization: a byte token may end mid-character; the existing UTF-8 hold-back in
   `StreamDecoder` covers it once byte tokens decode to raw bytes.
2. **KV groups** (G31E.4). Manifest `kv_groups`: an ordered list, each `{name, layers, width, rows, window}` where
   `rows` is `"ctx"` (linear, grows with the context) or a fixed ring size. The graphs take one KV input per group,
   in that order. The old `kv` object stays readable (one linear group). Gemma: `sliding` (50 layers, width 4096,
   rows 2048, window 1024) then `global` (10 layers, width 2048, rows ctx).
   - Prefill chunks must satisfy `rows >= window - 1 + chunk`: chunk 1024 with a 2048-row ring (manifest
     `prefill_chunk` 1024; the graph's own check already errors otherwise).
   - **Prefix reuse with a ring.** Truncating the cache to n tokens is valid only if the keys n - window + 1 .. n - 1
     are still in the ring: `live - n <= rows - window` (1024 with these sizes). Otherwise the LCP is cut to 0 and the
     prompt is prefilled from scratch (correct, slower). With thinking off, the next turn's re-render diverges right
     after the previous `<|turn>model\n`, so a previous answer of up to ~1000 tokens rewinds for free. Ring snapshots
     (details doc "Multi-turn reuse", option C: 800 MiB each here) are a later optimization, not part of this port.
3. **Zero-copy model folder** (G31E.4). The export writes each constant as a blob file today: here that would be a
   second 17 GB copy of the weights (rule: never hold weights twice; the disk has ~22 GB free). New manifest constant
   form `{"file": <absolute path>, "offset": N, "size": M}`: `readModelSplit` maps the file once (its file cache
   already shares mappings) and points into it; `wrapConstantStorage` already wraps unaligned pointers through the
   page base + offset. The export emits this form for every constant that aliases a memory-mapped `.npy` of the fold
   (detected from the numpy memmap: filename + byte offset), and a blob for the small rest (norm gains, tables).

Graphs exported (opt variant, mac-gpu runtime options baked in):

| graph | inputs | output |
|---|---|---|
| `prefill.gpu` | ids i64[T], pos i64[1], kv_sliding, kv_global | f32[1, V] soft-capped logits of the last row |
| `prefill_kv.gpu` | same | the last hidden row (never read): non-final chunks, no head (`model.no_head`) |
| `decode.gpu` | ids i64[1] read on the GPU, pos, kv... | i64[1]: `argmax_f32_gpu` over the head's logits (token in / token out) |

`models/gemma4/model.py` gains `token_io` and `model.no_head` like the Llama build; the sampled path keeps running the
prefill graph on one token (the Llama pipeline's synchronous logits path).

## Steps (todo items G31E.0-.9)

| step | content | exit criteria | estimate |
|---|---|---|---|
| .0 plan | this doc; research pass (template, tokenizer, cache reuse, bench parity); todo items | plan checked against the code | 1 h |
| .1 reference | `models/gemma4/pipeline_reference.py`: HF tokenizer + `apply_chat_template` at a pinned revision of `google/gemma-4-31B-it` (template / tokenizer goldens); greedy goldens from the torch reference on the GGUF weights (`reference_gguf.py`, CPU f32) and a llama.cpp cross-check on the same GGUF; goldens in `tests/data/text/gemma4-31b/` with manifests | the reference reproduces itself; goldens committed | 2 h |
| .2 tokenizer | the SPM-BPE scheme (C++ + Python converter); unit tests; corpus check vs HF `tokenizers` (0 mismatches, both directions, edge cases: spaces runs, newlines, byte fallback, emoji, CJK, control-token text); speed vs HF | 0 mismatches; encode not a TTFT bottleneck | 4 h |
| .3 template | render `chat_template.jinja` with the C++ Jinja subset: byte-identical to HF on the test matrix (system / no system, multi-turn, thinking on / off, history with thoughts, tool turns); the `<bos>` text maps to id 2 once (no extra BOS) | 0 diffs; ids equal | 2 h |
| .4 folder + KV | `kv_groups`, ring-aware LCP, zero-copy constants, `models/gemma4/export_text.py`, `model.py` token_io / no_head; unit tests (ring LCP rule, constant offsets, manifest back-compat) | `lokinfer-decode` loads the folder and greedy-decodes; memory = weights + KV only | 5 h |
| .5 loop + CLIs | greedy + sampler (V 262144), stop ids, stop strings, streaming, interrupt, multi-turn reuse; `lokinfer-decode` / `lokinfer-chat` (`--thinking`) on this model | manual chat works; CLI tests green | 3 h |
| .6 config | `models/gemma4/e2e_options.json` (sampling defaults from generation_config, bench: greedy + thinking off, ctx.size 8448 on mac-gpu) | config tests green | 1 h |
| .7 tests | `tests/models/test_gemma4_31b_e2e.py` (slow): greedy golden vs the reference (top-k overlap per step: the forward is not bit-identical to torch f32), pipelined == sync, chunked == unchunked, warm multi-turn == cold, teacher-forced KL / same-top-token vs the reference on a fixed text; template + tokenizer tests in the default tier | slow tier green; each gate fails on an injected bug (`LOKINFER_TEXT_FAULT=pos+1`) | 3 h |
| .8 light perf | E2E scenarios for this model on perf/e2e.html: lokinfer + llama.cpp (same GGUF) + MLX (the exact Q4_0 -> affine conversion of the forward port, if disk allows); one profile for host gaps; easy wins only | page recorded, every cell measured | 3 h |
| .9 wrap-up | docs/models/gemma4.md E2E section, docs/text-pipeline.md, details doc, diaries, normal suite | step 7 of implementation-instructions | 1 h |

Order: .1 -> .2 -> .3 (no GPU), then .4 needs the fold (big-model lock; ~17 GB; disk checked first), then .5-.9.

## Memory budget (M2 Max 32 GB)

Weights 17.3 GB (one mapping) + sliding ring 50 x 2 x 2048 x 4096 x 2 B = 1.68 GB + global KV at ctx 8448 = 0.66 GB +
activations (prefill chunk 1024) < 1 GB: ~20.5 GB. No second weight copy anywhere (export = file references; the
Python reference runs in its own process, never alongside the pipeline).

## Risks

- Disk: the fold needs ~17 GB of the ~22 GB free; the export must not copy (zero-copy constants above). MLX's converted
  weights for .8 would be another 17 GB: measure llama.cpp first, convert for MLX only if space allows, delete after.
- The torch reference is slow on CPU (31B f32): goldens stay short (<= 32 tokens) and are generated once.
- Jinja subset gaps (macros with keyword defaults, `namespace`, `dictsort`, `map('upper')`, block `set`): found by
  rendering the whole test matrix, fixed in the engine (generic).

## Sources

- google/gemma-4-31B-it: `chat_template.jinja`, `tokenizer.json`, `generation_config.json`, model card ("the model will
  still generate the tags but with an empty thought block"; earlier thoughts must not be re-sent).
- llama.cpp master: `src/llama-vocab.cpp` (Gemma 4 PRs #21343 newline tokens, #21406 newline split, #21488 byte-token
  detokenization, #21500 add_bos), issue #21471 (`</s>` is text), `src/llama-kv-cache-iswa.cpp` (SWA cache =
  n_swa + n_ubatch cells), server context checkpoints (#15293).
- mlx-lm: `mlx_lm/models/cache.py` (RotatingKVCache trim only while offset < max_size), `server.py` prompt-cache
  segments, issue #1352 (thinking output split).
- details doc sections "The Tokenizer", "Sliding-window layers: ring buffers", "Multi-turn reuse", "Text Templates".
