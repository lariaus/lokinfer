# Qwen3.8 27B E2E text pipeline: plan (Q38E)

Method: docs/how-to-port-transformer-model.txt + docs/how-to-port-transformer-model-details.md, on the generic text
layer (docs/text-pipeline.md) as extended for Gemma 4 (docs/impl-notes/gemma4-31b-e2e-plan.md: kv_groups, ring-aware
reuse, weights referenced in place). Every feature follows docs/implementation-instructions.txt. Started 2026-12-19.

## Status

- 14:38 Q38E.0-.4 done: tokenizer (kTokMarks), template, model folder (`models/qwen38/export_text.py`, weights in the
  fold), state groups + one snapshot (as designed below). First greedy run identical to the 65-token golden (TTFT
  279 ms, 17.9 tok/s); thinking-on multi-turn restores the snapshot and matches a cold run. Measured: the template keeps
  an empty think block on history turns, so thinking-off multi-turn is an exact continuation (no restore needed).
- 14:53 Q38E.5-.7 done: chat CLI (multi-turn + /regen through the snapshot), e2e_options + bench registry +
  scenarios, tests/models/test_qwen38_e2e.py 16 / 16 (goldens identical, KL at the torch f16 level, every reuse path ==
  cold, fault caught). The tools template case exposed a renderIds bug for every model (user text encoded apart from
  the surrounding template text): fixed.
- 15:34 Q38E.8 recorded: lokinfer #1 on 6 / 6 vs llama.cpp on the same GGUF (TTFT 0.64-0.95x, TPOT 0.56-0.65x). MLX
  not recorded (its local copy is a requantization, not the same weights). User summary: docs/models/qwen38.md
  "E2E pipeline".

## Goal (user, 2026-12-19 12:35)

"qwen3.8-27b GGUF UD-Q5_K_M (unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q5_K_M.gguf) ... The goal is just to get it
working correctly E2e passing all tests, spend little amount of time optimizing to not be too slow, it's ok for now to
be slow than other references." Mac GPU only. The forward pass is ported and tuned (docs/models/qwen38.md).

## Facts (checked 2026-12-19 on the pinned snapshot Qwen/Qwen3.8-27B@3756181)

- 64 layers: 16 full-attention (every 4th; 4 KV heads x 256, f16 KV over the context) and 48 Gated DeltaNet layers
  with a conv ring f16[4, 10240] and a recurrent state f32[6144, 128] each (48 x 3 MiB = 144 MiB). Vocab 248320.
- Tokenizer: byte-level BPE, NFC, 248044 vocab rows + 33 added tokens. Its split regex is the Qwen2 one with combining
  marks: `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` and ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`. lokinfer's converter accepts only
  the Qwen2 / Llama 3 regexes today: a new flag (kTokMarks) is needed.
- generation_config: eos [248046, 248044], T 1.0, top-k 20, top-p 0.95, do_sample.
- chat_template.jinja (sha1 6df32aa6): Qwen3.5-style thinking (`enable_thinking`, `<think>` blocks stripped from
  history). The C++ Jinja engine already renders the Qwen3.5 family identical to HF (tests/python/test_text_jinja.py
  qwen35_*); Qwen3.8's file is a different template: check it the same way.

## Architecture: what changes in the generic layer

1. **State groups that cannot rewind.** kv_groups gain `"kind": "state"` (any shape + dtype, e.g. f32): valid only
   for an exact continuation of the cached ids. The conv ring is a ring group (rows 4, window 4). Reuse rule: a
   state group allows the common prefix only if lcp == live (nothing to rewind), else 0 (or a snapshot, below).
2. **One snapshot at the template's divergence point** (llama.cpp context checkpoints; vLLM's application-directed
   prefix checkpoints for GDN / Mamba): the manifest names a marker id sequence (`<|im_start|>assistant\n`); the
   prefill splits its chunk there and copies the state groups (conv + recurrent, ~150 MB, a GPU blit) before going on.
   The next turn's re-render diverges right after that marker (thinking stripped from history), so reuse = the
   attention KV prefix + the snapshot. Without a snapshot the turn re-prefills from 0: correct, just slower.
3. **Graphs**: `model.py` gets `token_io` (decode: i64 token in, argmax out) and `model.no_head` like Gemma 4;
   export_text.py writes prefill / prefill_kv / decode over the fold's `.npy` files in place (20 GB fold, no copy).
   `_consts` uses `from_numpy(..., alias=True)` at export.
4. **Tokenizer**: kTokMarks in the C++ + Python converters and the encoder's split; 0 mismatches vs HF.

## Steps (todo items Q38E.0-.9)

| step | content | exit criteria |
|---|---|---|
| .0 plan | this doc, research | plan checked against the code |
| .1 reference | `models/qwen38/pipeline_reference.py` (pinned snapshot): tokenizer / template / greedy goldens (from models/qwen38/goldens.py npz) in tests/data/text/qwen38/ | goldens committed |
| .2 tokenizer | kTokMarks; goldens + fuzz 0 mismatches; speed vs HF | 0 mismatches |
| .3 template | C++ Jinja vs HF on the matrix (thinking on / off / history, tools); reasoning markers `<think>` / `</think>` | 0 diffs |
| .4 folder + state | state groups, snapshot, export, token_io / no_head; unit tests | greedy == golden via lokinfer-decode |
| .5 loop + CLIs | multi-turn reuse through the snapshot; chat on this model | CLI checks |
| .6 config | e2e_options (top-k 20), bench thinking off | --print-config test |
| .7 tests | tests/models/test_qwen38_e2e.py (slow): goldens, equivalences, snapshot reuse == cold, KL, fault | green |
| .8 light perf | bench scenarios + llama.cpp on the same GGUF | recorded page |
| .9 wrap-up | docs, normal suite | step 7 of implementation-instructions |

## Memory (M2 Max 32 GB)

Weights ~20 GB mapped once + attention KV at ctx 8448: 16 x 2 x 8448 x 1024 x 2 B = 0.55 GB + state 0.15 GB +
snapshot 0.15 GB + prefill activations: ~21.5 GB.

## Sources

- llama.cpp issues #22384, #24587, #18497 (hybrid / recurrent prompt-cache re-processing, context checkpoints)
- vLLM forum RFC "Application-Directed Prefix Checkpoints for Hybrid GDN/Mamba"
- details doc "Non-rewindable state (SWA rings, recurrent + conv state): snapshots"
