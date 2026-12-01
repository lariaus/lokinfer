# Llama 3 E2E text pipeline: plan (L)

Method: docs/how-to-port-transformer-model.txt (the user's guide) + docs/how-to-port-transformer-model-details.md (its
agent-facing companion: "Overall planning / implementation process", phases E0-E9). Every feature follows
docs/implementation-instructions.txt (7 steps). Started 2026-11-29 in the `next` worktree, while the v0.0.3 full test
is paused (it resumes on main afterwards; `next` is then rebased onto the tag).

## Goal (user, 2026-11-29)

Two first E2E ports, which are also the first real test of the guide and of the details doc:

| id | model | variant | device | forward pass |
|---|---|---|---|---|
| L1 | `meta-llama/Llama-3.1-8B-Instruct` | f16 (bf16 checkpoint folded to f16) | Mac GPU (M2 Max 32 GB) | ported + tuned (docs/models/llama3.md) |
| L2 | `meta-llama/Llama-3.2-1B-Instruct` | f16 (same) | iPhone GPU (iPhone 18 Pro Max), whole pipeline on the phone | ported + tuned |

"Optimize the hell out of this model and completely explode the fastest reference frameworks, and surpass yourself."
So all three steps of the guide apply: (1) correct, (2) easy wins, (3) profile / optimize every part until lokinfer
leads every E2E metric (TTFT, TPOT) on every scenario, then keep beating its own best.

User rules carried into this work: deep online search before every step; update the details doc during the work (not at
the end) with every new fact / advice / idea; optimization diaries for every experiment
(`llama3-8b-e2e-f16-mac-gpu.md`, `llama3-1b-e2e-f16-iphone-gpu.md`, `pipeline-<component>.md`); never edit the user's
.txt docs; no vendor-specific (Modular / MAX / Mojo) content in the repo.

## Architecture

One generic text layer in C++, used by the CLIs, the Python API, LokiHost (iPhone) and the benchmark adapter. Nothing in
it is Llama-specific: the model folder carries the tokenizer, template, stop set and graphs.

```
messages + options ──► Template (Jinja subset, HF env) ──► segments (template | user)
                                                             │
                                Tokenizer (byte-level BPE, .lktok v2, mmapped) ◄┘──► prompt ids
                                                             │
Session: KvState (ids in cache, capacity) ── LCP ──► prefill suffix (chunked; prefill graph)
                                                             │ first token (last row, sampler)
Decode loop: decode graph (token in/out on the GPU), one step in flight ──► commit(token)
   commit: stop ids ► StreamDecoder (UTF-8 hold-back) ► StopMatcher (KMP hold-back) ► on_delta
                                                             │
Result: text, ids, finish_reason, stats (stamps t_submit .. t_last_emit, CLOCK_UPTIME_RAW)
```

### Files (new unless noted)

| area | files |
|---|---|
| tokenizer | `include/lokinfer/text/tokenizer.h`, `src/text/tokenizer*.cpp` (promoted from `src/speech/tokenizer*`; `lk::speech::Tokenizer` stays as an alias so Qwen3-ASR is untouched); scheme table (Qwen2 / Llama 3 regex arms), `ignore_merges`, added-token union with `special` flags, O(n log n) merge, piece memo; `.lktok` v2 (mmappable sections); `python/lokinfer/text/tokenizer_data.py` (converter, byte-identical with the C++ one) |
| template | `include/lokinfer/text/jinja.h`, `src/text/jinja*.cpp`: lexer, parser, evaluator for the HF template subset (statements, filters, methods listed in the details doc), HF environment (trim_blocks, lstrip_blocks, `tojson` Python-style, `raise_exception`, `strftime_now` from an injected clock), segment tagging (template vs user text) |
| streaming | `src/text/stream.cpp`: `StreamDecoder` (moved), `StopMatcher` (byte KMP / Aho-Corasick with hold-back) |
| sampler | `include/lokinfer/text/sampler.h`, `src/text/sampler.cpp`: CPU reference chain (bias, penalties, temperature, top-k, top-p, min-p, top-nσ; counter RNG keyed by (seed, pos, id)); greedy = the decode graph's certified argmax (exists); GPU sampled tail later (E7/E8) |
| KV | `src/text/kv.cpp`: `KvState` (one Full group for Llama: `[layers, 2, P, Hkv·hd]` f16, ids in cache, LCP, truncate, capacity from the measured budget) |
| pipeline | `include/lokinfer/text/pipeline.h`, `src/text/pipeline.cpp`: `TextModel::load(dir)` (manifest `lokinfer-text/1`), `Session` (conversation + KV), `generate(request, callbacks) -> Result`; the pipelined decode loop (runAsync + ticket wait, token ring on the GPU); stats |
| config | `include/lokinfer/text/options.h`, `src/text/options.cpp`: knob registry, `models/<m>/e2e_options.json` defaults (per device / mode), precedence built-in < model < file < env < CLI with the override warning, config hash |
| export | `models/llama3/export_text.py`: model folder (`~/.cache/lokinfer/models/llama-3.x-…`): manifest, `tokenizer.lktok`, `chat_template.jinja`, stop set, sampling defaults (from `generation_config.json`), graphs `prefill.gpu` (T symbolic) + `decode.gpu` (token_io) sharing one set of weight blobs. The skeletons bake each target's runtime options at export: re-export after every runtime_options.json change (2026-12-01: two sessions ran stale defaults) |
| reference | `models/llama3/pipeline_reference.py` (HF tokenizer + template + greedy generate; no lokinfer import), goldens in `tests/data/text/llama3/` |
| CLIs | `tools/lokinfer_decode.cpp`, `tools/lokinfer_chat.cpp` (+ CMake targets) |
| Python | `python/lokinfer/text/` (nanobind bindings of the pipeline for tests and the bench adapter) |
| iPhone | `src/remote/server.cpp`: `LOAD_PIPELINE`, `GENERATE` (streams deltas with device stamps), `CANCEL`, `RESULT`; `python/lokinfer/remote.py` client side |
| bench | `bench/e2e/` (scenario builder, prompts, scenario JSON per model, adapters: lokinfer, llama.cpp, MLX / MLX Swift, Core AI; orchestrator), `bench/e2e_perfdb.py`, `perf/e2e.html`, `perf/e2e-results.json`, `perf/e2e-raw/` |
| tests | `tests/unit/test_text_*.cpp` (Catch2 `[text]`, also on the phone), `tests/python/test_text_*.py` (vs HF), `tests/models/test_llama3_e2e.py`, `tests/python/test_text_cli.py` |
| docs | `docs/text-pipeline.md` (user-facing), `docs/models/llama3.md` (E2E section), docs/benchmarking.md, docs/correctness-testing.md, the details doc (continuously) |

## Phases (details doc E0-E9, with this port's exit criteria)

| phase | content | exit criteria | wall-time estimate |
|---|---|---|---|
| L0 plan | this doc, todo items, research pass per section (5 agents) | plan verified against the code; todo.md + todo.json in sync | 2 h |
| L1 reference | pin revisions; `pipeline_reference.py`; tokenizer / template / greedy goldens (1B + 8B); fixed date | HF reproduces itself; goldens carry manifests | 2 h |
| L2 vertical slice (Mac GPU, 1B then 8B) | Llama 3 tokenizer (scheme + ignore_merges + union) + Jinja subset + export + pipeline + greedy loop + StreamDecoder + stop ids + `lokinfer-decode` | default tier green; O1 greedy golden passes; decoded text == HF | 10 h |
| L3 correctness breadth | sampler set + chi-square; stop strings; interrupt; multi-turn LCP; `lokinfer-chat`; O2 / O3 / O5; tiny model | slow tier green on the Mac; every gate shown to fail on an injected bug | 10 h |
| L4 iPhone on-device | LOAD_PIPELINE / GENERATE / CANCEL / RESULT; C++ text suite on the phone; O1 / O3 on device | same tests green on the phone; no weights held twice | 6 h |
| L5 configuration | knob registry, e2e_options.json, precedence + warnings, hash | config tests green | 3 h |
| L6 benchmarking | scenarios + prompts; adapters: lokinfer, llama.cpp (F16 GGUF), MLX / MLX Swift (fp16), Core AI (f16); E2E dashboard page | every card filled, assertions pass | 8 h |
| L7 easy wins | component benches (tokenizer, sampler, detok) + E2E profile; pipelining, in-graph greedy for token 0, prefill chunk, KV prealloc, keep-alive | each lever A/B'd with its gate | 6 h |
| L8 beat the references, then beat ourselves | floors (TPOT bandwidth floor, TTFT compute floor); per-scenario attack; repeat | #1 on every card by a clear margin (tied is NOT enough: "explode"); ladder recorded; keep improving | open-ended (the main effort) |
| L9 release + doc sweep | long tier on both devices (<= 30 min), docs, diaries, details doc, closing | step 7 of implementation-instructions | 3 h |

Order: L1 and L2 start on the **1B on the Mac** (the smallest model of the family: default-tier tests, fast iteration),
then the 8B Mac (L1's target) and the 1B iPhone (L2's target) share everything above the forward pass.

## Decisions (with reasons; each may be revisited with evidence)

- **Reimplement the tokenizer** (guide: famous model). Llama 3's `tokenizer.json` is byte-identical between 3.1-8B and
  3.2-1B (md5, details doc). HF `tokenizers` stays the test oracle.
- **Jinja interpreter, not hand-coded templates**: generic CLIs; byte-for-byte goldens against HF.
- **Greedy for TTFT's first token**: the prefill graph returns last-row logits (f32 [1, V]); argmax on the host (vDSP)
  for now; moving it into the prefill graph is an L7 item (saves the 0.5 MB readback + host argmax).
- **Decode**: the token_io graph (certified-head argmax on the GPU) with one step in flight (pipelined loop, as
  Qwen3-ASR's opt-in path) as the default once pipelined == synchronous is proven.
- **KV**: one preallocated Full group sized from `ctx.size` (defaults: Mac 8B 8192, iPhone 1B 8192; checked against the
  measured budget); multi-turn reuse by LCP of token ids; no paging, no quantized KV (lossy).
- **Date pinning**: the template clock is an input (session start in chat; a fixed date in tests and benchmarks).

## Goal definition

**Mac 8B COMPLETE (user, 2026-12-01)** on the recorded state: kernels at every E2E shape, forward pass 19 / 19, E2E session 8 12 / 12 (TTFT geomean x1.085, TPOT x1.057). Remaining: iPhone 1B every-shape scorecards (L8.22) and the E2E re-record after them.

**What "explode the references" means (user, revised 2026-12-01)** - (1) lead the fastest references on all three levels independently: kernels, forward pass, E2E pipeline (the leads compound into a faster E2E); (2) have tried really hard to beat ourselves, not only the references, and be close to the hardware ceilings (measured: bandwidth floor for decode, compute peak for prefill). A tie is acceptable only at a proven ceiling (see below).
The same method applies to every device / model of the phase (user, 2026-12-01: "same approach of 1 2 3 optimizations for iphone"): the iPhone 1B goes kernels -> forward pass -> E2E too, with the same definition and tie rule.
**NEVER SKIP AHEAD (user, 2026-12-01, asked many times):** Level 1 kernels at every E2E shape must win before the Level 2 forward pass starts, Level 2 before Level 3 E2E -- no "quick" E2E record with losers open; every step begins with its own online research pass; status updates go level by level with the open losers.
**Every shape, every state (user, 2026-12-01: "update the doc to mention that explicitly, that it's every shape"):** the kernel and forward-pass scorecards must cover EVERY op shape that ANY E2E scenario executes on that device -- derived from the scenarios, never hand-picked; measured the standard way (warm, steady state, idle GPU; user, 2026-12-01: kernel benches in a post-decode state are "terrible, no one does that"). Per scenario: every prefill chunk (its row count AND its cached-key position: prompt-xl = chunks at keys 0 / 2k / 4k / 6k; multiturn-warm = the new tokens over the cached prefix), every decode position up to isl + osl, every op of the layer (qkv, attention, o, gate|up + SwiGLU, down, norms, LM head, sampling) and each engine's own chunking for the reference side. A level is "led" only when every case on that list wins; a lead on a subset says nothing about E2E (2026-12-01: kernels + forward pass "all ahead" from an idle GPU and 2k-token prefills only, while the Mac long prompts tied after a decode and iPhone prompt-xl led by only x1.05 -- long-context prefill attention and the post-decode state were never raced).
**Slow E2E cell -> its shapes at kernel level first (user, 2026-12-01: "as soon as you see a slow E2E, test those shapes at kernel level and optimize them first"):** a tie or thin lead on an E2E cell is answered by racing that scenario's op shapes at kernel level against the reference and optimizing the losers there, then the forward pass at those shapes, then re-recording E2E -- never by E2E-level experiments first.
Earlier wording (2026-11-30, superseded by the above): **What "explode the references" means (user, 2026-11-30)** - a port beats the fastest reference frameworks at all three levels, each by its own margin, so the wins compound into a much larger overall lead:
1. kernel level: every kernel beats the references' kernels at every shape the scenarios use (prefill rows, KV lengths, decode), measured sustained (under the device's power cap), not only on a cool first run;
2. forward-pass level: the whole forward pass (prefill chunk, decode step) beats the references' forward pass at every shape of the scenarios;
3. E2E pipeline level: the recorded E2E scenarios beat the references' pipelines on every scenario (TTFT and TPOT).
Winning (3) alone is possible without (1) and (2), but is not the goal: a win on each level is required. A tie at any level is not done; the recorded result pages decide.
**Work the levels in order (user, 2026-12-01: "kernels first to finish, then forward pass, then E2E; do things in order to go faster"):** finish the kernel scorecard (every kernel ahead at every scenario shape), then the forward-pass scorecard, then the E2E scorecard. E2E sessions are long and noisy; a kernel or forward-pass loss shows up there anyway and is far cheaper to find and fix at its own level. Re-record E2E only once levels 1 and 2 are won.
**A tie is acceptable only at a proven hardware ceiling (user, 2026-12-01):** when a kernel is bound by a hardware limit that the references hit too (e.g. Llama 8B decode gate|up / down GEMVs: every engine streams f16 weights at ~338 GB/s vs a ~357 GB/s pure-read ceiling on the M2 Max), a tie at that level is accepted, but only when it is proven: the limit measured directly (a pure read / pure FMA kernel), the references measured at the same limit, and the best attempts (several structurally different kernels, fusions) giving no improvement beyond ~1 % (which could be noise). Otherwise a tie is not done.

## Status

| item | state | notes |
|---|---|---|
| L0 | done | 5 research passes (+ GEMM mid-M, iPhone prefill attention later); findings in the details doc |
| L1 | done | goldens in tests/data/text/llama3 (+ the forward-pass .npz at their pinned dates) |
| L2 | done | tokenizer (0 mismatches vs HF), Jinja engine (10 families byte-identical), pipeline, lokinfer-decode |
| L3 | done | sampler, stop strings, chat, O1 / O2 / O5 gates + injected fault; tiny model not needed |
| L4 | done | LOAD_PIPELINE / GENERATE / CANCEL on the phone, E2E tests --device=iphone green, on-device CANCEL passed (2026-11-30) |
| L5 | done | config registry, e2e_options.json, precedence + warnings, bench constraints, hash; both CLIs |
| L6 | recorded | iPhone: lokinfer #1 in 6 / 6 scenarios (TTFT + TPOT) vs llama.cpp / MLX Swift / Core AI; Mac 8B: TTFT #1 everywhere, TPOT behind MLX on 4 / 6 on a throttled Mac -> re-recording with ks8x2 |
| L7 | in progress | fused hd64 / hd128 decode attention kept, prefill_kv done; steel swizzle A/B void (run.py dropped --lk-settings), redo queued |
| L8 | in progress | Mac small-T extend attention (warm TTFT 8B -19..-34 %); iPhone tensor attention variant 7 (prompt-xl TTFT -2.6 %); iPhone small-T paths and decode-loop levers rejected; Mac decode energy: K-split GEMV fixed cost -> Mac GEMV default ks8x2 (-7..-15 % TPOT warm, -6 % W); iPhone keeps ks8x1; 8B Mac session re-recording |
| L9 | partly | docs/text-pipeline.md, models/llama3.md, correctness-testing.md, benchmarking.md written |

## L7 / L8 candidates (research passes 2026-11-29; scratchpad reports gemm_mid_m.md, sampler_loop.md, kv_prefill.md)

| # | lever | device | expected | status |
|---|---|---|---|---|
| 1 | fused RoPE + KV-write decode attention in the f16 graph (hd128) + new hd64 kernel | both | -0.7 % (8B) / ~-1 % (1B) TPOT | kept (bit-exact; 1B Mac -4.8 % TPOT, noisy) |
| 2 | 8B prefill: walk M tiles fastest for weights > the 48 MB SLC (steel swizzle; split-K kernel too), behind a setting | Mac | 3-10 % at 128-512 rows (fewer DRAM re-reads under the power cap) | built (`f16.steel_swizzle_mb`, 1832 GEMM tests); valid re-A/B: no gain on the throttled Mac, opt-in |
| 3 | per-op GEMM tiles (64x64 / 64x32 for gate-up and qkv at 256+ rows) | Mac | 2-5 % at 512 | todo |
| 4 | one-loop SwiGLU on interleaved gate / up rows (the iPhone 4-bit kernel's structure) | Mac | 2-4 % | todo |
| 5 | commit granularity under pipelining (one command buffer per step) | iPhone | measure | rejected (early_commit 0 = base, 2 +2 %) |
| 6 | block-not-spin waits in the pipelined loop (thermal) | iPhone | measure (sustained) | rejected (iPhone and Mac: no consistent effect) |
| 7 | no LM head on non-final prefill chunks | both | ~3-5 ms per extra chunk (prompt-xl) | done (prefill_kv graph) |
| 8 | small-T key-split attention for warm turns (T = 2..16 on a long cache) | both | measure first (estimated 10-40 ms of a warm 8B turn) | done on the Mac (rows T <= 8 + key-split flash T <= 64; warm TTFT 8B -19..-34 %); rejected on the iPhone (tensor kernel already fast) |
| 9 | GPU argmax for token 0 (no 0.5 MB logits readback) | both | < 1 ms TTFT | todo |

The 8B prefill rows on the forward-pass dashboard (309 / 1064 ms at 128 / 512 rows) were recorded at 16:18 while
the phone benches loaded the Mac; the diary's clean numbers are 202.6 / 777.9 ms (ahead of llama.cpp 221.9 / 929.0
and MLX 242.0 / 857.3): the E2E session decides.

## Ladder (L7 / L8): one row per rung

| rung | lever | device | scenario | protocol | TTFT before -> after | TPOT before -> after | gate | artifact |
|---|---|---|---|---|---|---|---|---|
| 1 | prefill_kv graph (no head on non-final chunks) | both | prompt-xl | 1B E2E tests identical | in the recorded sessions | = | O1 identical | diary 8B |
| 2 | small-T rows + key-split flash | Mac | warm turn at pos 4000, T = 4..48 | in-model, one process per arm (8B), 2 pairs | 8B 85.9..191.9 -> 56.9..154.7 ms | = | 171 + 510 attention tests, E2E green | diary 8B |
| 3 | tensor attention variant 7 | iPhone | prompt-xl / prompt-long | run.py --lk-settings, 2 alternating passes | 2111 -> 2056 / 428 -> 424 ms | = | 120 device tests | diary 1B |

## Closing (2026-11-30)

| device / model | vs fastest reference | state |
|---|---|---|
| iPhone 18 Pro Max, Llama 3.2 1B f16 | #1 in 6 / 6 scenarios on TTFT and TPOT vs llama.cpp, MLX Swift, Core AI (TTFT 1.3-1.7x, TPOT 1.13-1.19x) | done |
| M2 Max, Llama 3.1 8B f16 | TPOT ahead of MLX on 4 / 6, of llama.cpp everywhere; TTFT ahead on short prompts / warm turns; long-prompt prefill tied with MLX (cool and hot, power-limited at ~86 % of the FP16 peak) | done at the hardware limit for 1-2k; 8k attention kernel open |

What moved the numbers, in order of effect: the token-in / token-out pipelined loop and certified head (L2-L4), the
iPhone tensor attention variant 7 (-2.6 % prompt-xl), the Mac small-T extend attention (warm turns -19..-34 %), the
Mac decode GEMV ks8x2 (decode energy: -7..-15 % warm TPOT), prefill_kv (no head on non-final chunks). Rejected with
measurements: steel swizzle, decode-loop levers, iPhone small-T paths, tile threshold / 128x64 tiles / chunk size /
attention settings for long prefill, one-loop SwiGLU (opt-in).

Open, not blocking: an MFA-style long-key prefill attention kernel for the Mac (~5 % on prompts >= 4k:
docs/impl-notes/llama3-mac-prefill-attention-research.md, experiment E1 first); the iPhone full --run-long tier
(~2.5 h) and the 8-bit 8B tests under memory pressure go to the test audit (A) / the full test (T).
