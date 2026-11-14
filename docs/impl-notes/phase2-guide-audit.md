# Phase 2 vs the optimization guide: audit (2026-11-11)

The user's guide (`docs/model-inference-optimization-guide.txt`) re-read line by line against what phase 2 actually did
(docs/todo.md P0-P18, I2.x, I3.x; docs/worklog.md; the web-lookup log of the sessions). Done = there is code or a
measured verdict; partial = the "what" was done but not the guide's "how"; missed = not done.

## Missed or only partially done

| guide (line) | instruction | what happened | status |
|---|---|---|---|
| 11-13, 34, 43, 60, 115, 129, 140, 152, 176, 185, 227, 341, 366-367, 374 | research online first and throughout: repos, kernels' source, issues, posts, papers; Nvidia ideas; vLLM / SGLang / ThunderKittens named explicitly | 7 web lookups in 3 days (all 2026-11-09: Metal ICB searches + 4 MLX source files); none on 11-10 / 11-11; vLLM / SGLang / ThunderKittens / FlashInfer never looked at; P10's "research paged / blocked layouts" closed by a verdict without research | **missed** |
| 15, 22 | every section several passes until the best performance | 2 review iterations, but most sections got one pass and a verdict | partial |
| 341 | extract the fused-kernel list of Qwen3 (or a similar model) in other frameworks and compare with ours, imitate their fusions | never done (our fusion audit only looked at our own IR) | **missed** |
| 370 | shader compiler options / math modes, function constants vs templates | listed in P8, marked done, but no experiment exists (no code ever sets a math mode or compile option; no function-constant variant measured) | **missed** |
| 125 | fuse the third MLP matmul too (whole MLP in one kernel), maybe only for some shapes | decode: bounded by the dispatch-removal results, not built; prefill: never considered | partial |
| 133-136 | RoPE + KV-cache update + masking + attention in one kernel | decode bound measured (qknorm/RoPE skip <= 1.5 %), not built; prefill not considered; no research on how others fuse it | partial |
| 60 | replay: "go to the end of that story", search people with the same issues | P4 measured + 3 searches; verdict "no gain" without a deep online pass | partial |
| 203 | per model / device runtime config also used through the native API (e.g. from english-practice) | runtime_options.json is loaded by the Python benches / profiler only; the C++ API and the app's Kokoro path don't load it | **missed** |
| 367 | profile libraries of optimized Apple GPU kernels to learn (MLX, MPS, metal-flash-attention...) | MLX source read (twice, locally / 4 fetches), MPS timed; metal-flash-attention and others never studied | partial |
| 80, 93 | use multi-graph / scratch features to optimize models | multi-entry graphs and scratch built; Qwen uses scratch for some ops; audio_cnn private memory not converted; no model uses separate prefill / decode entries for perf | partial |

## Done as the guide asked (for the record)

Encode-time audit (P3, multi-thread encoding not needed: encode overlapped), commit strategy (commit growth), double
buffering verdict (P16), replay measured (P4), multi-entry graphs (I2.6), scratch buffers (P12), memory / copy audits
(P13, P6), KV layout verdict (P10), MLP dual-GEMM (gate|up + SwiGLU), fusion audit (P11), padding / alignment support
(I2.7), weight packing ([N, K], w12), lossless compression (w12, P15), concurrent dispatch audit (P5), runtime options
+ per-model config (P2), profiling tools (P1, counters, AIR / native inspection, speed of light, overhead, report),
dev-speed tiers (P0), CPU / iPhone priorities followed, no megakernels, init hoisting, I/O static specs (P14),
autotuning infrastructure (I3.4), shape-specific kernels and tune rules.

## Process fixes

- CLAUDE.md (english-practice and lokinfer): research online first; every todo item carries a specific "Search online
  first:" line; work from the guide, not just the todo list; **re-read the guide before starting every new step of
  the phase** (user, 2026-11-11), not only the item's section.
- The new todo items below (I4.x) come from this table.

## Close of phase 2 (re-audit 2026-11-14 17:17)

Guide re-read in full. Every gap in the table above has a closed item with a measurement (I4.x; I4.0c audit of
2026-11-13), and the revisit round I4.53-I4.60 (replay done properly, encode QoS, per-graph re-tune, Apple's closed stack
as baselines and kernel references) is closed. docs/todo.md: phase 2 166 / 166 checked; phase 3 (speech-to-text, user
starts it) 0 / 10; deferred CPU work in docs/todo-lower-priority.md (L1, L2).

Dashboard check (perf/results.json, Qwen3-ASR GPU, every case with a baseline row; "Core AI pipelined" excluded as
not like-for-like): 45 cases, lokinfer ahead in all 45. Thin margins (<= 2 %): iPhone decode 2 / 10 / 60 / 111 / 300 s vs
llama.cpp (+2.0 / +2.0 / +2.0 / +1.0 / +0.9 %), iPhone prefill 300 s vs Core AI (+1.1 %). Known remaining headroom,
bounded and parked: Mac decode ~77 % of speed of light (dependent-dispatch drain, I4.55 combine bound <= 3 %); iPhone
prefill GEMMs at the measured peak; Mac 2048-row GEMM vs MPSGraph (in-model <= 0.3 %).

Guide line 22 ("keep iterating until we really squeezed the most"): the remaining levers are each bounded at <= ~3 %
and were tried at least once; the thin iPhone decode margins are the place to look first if a regression appears.
