# MN5 C++ driver (L3.8): plan and research

Goal: run MN5 (experts streamed from the SSD) from C++, as an opt-in model runner of the C++ text pipeline, so
lokinfer-decode / lokinfer-chat / lokinfer-server run it without Python, the host share of the decode gaps drops, and
measurements and profiles are taken on the code path that ships. The default runtime and every other model stay
unchanged. Started 2026-12-21 (user: "should we just do that already? ... profiling / perf / estimation").

## Where we start (2026-12-21 map of the repo)

- The C++ text pipeline (src/text/pipeline.cpp, `lokinfer-text/1` model folders) runs fixed graph roles (prefill.gpu,
  decode.gpu, ...) with KV / state groups; it has no host code between graphs ("Generic: nothing in here is
  model-specific"). MN5 runs today through the `lokinfer-python/1` manifest (the CLIs exec the Python runner).
- The runtime already has what a runner needs: multi-entry executables (`Executable::entry(name)`, .lkm v3),
  `run()` with caller-owned outputs, `runAsync` / `wait`, caller storage (`rt::allocateStorage` / `rt::wrapStorage`:
  host memory wrapped as a no-copy shared MTLBuffer, the same thing the Python pool uses).
- Missing: an MN5 export (one multi-entry .skel; constants aliased to the fold's files, not copied: today dsa_all /
  gdp_all / ssm_ba are packed in memory), a "segments" runner role in the manifest, state groups for the DSA tensors,
  an async reader pool (src/ has no pread / F_NOCACHE code), and the ExpertCache port (~325 lines of Python logic,
  ~110 lines of forward / prefill / reset / snapshot; estimate 900-1300 lines of C++).

## What others do (research 2026-12-21; [S] = read in source, [P] = prose only)

- llama.cpp MoE cache (src/llama-moe-cache.cpp): on Metal the lookup is a per-layer host round trip (slot map as a host
  weight -> a scheduler split per MoE layer; the copy callback reads the ids, plans eviction, uploads misses) [S]. An
  in-graph path (device-side map + LRU state, two passes: cached experts compute while misses copy) exists for CUDA
  only, -3..-6 % ms / token [S/P]. Reader: 8 pread threads into 32 x 2 MiB staging slots, F_NOCACHE on macOS [S].
- A C++ / Metal NVMe-streaming MoE engine (undertow) reached ONE command buffer per token: a GPU kernel resolves the
  router's top-k into slots from a device-side key -> slot map and writes indirect dispatch arguments; cached experts run
  in the same command buffer; misses go through MTLIOCommandQueue and an MTLSharedEvent gates the miss phase; command
  buffers encoded one layer ahead; the CPU sets the event itself when everything is cached [S+P]. Measured: 42 round
  trips x ~0.23 ms = 9-10 ms of a 37 ms token; GPU-side resolve 40 -> 61 tok/s all-cached, no change when SSD-bound [P].
  Prefetch must go through cache admission straight into slots; a competing prefetch queue was a net loss [P].
- Others (oMLX, flash-moe, MoE-Infinity, Mixtral-offloading, AdapMoE, Fiddler) read the ids on the host every layer.
  KTransformers (CUDA) puts host hand-offs inside the stream (cudaLaunchHostFunc), one CUDA graph per decode step.
- MTLIOCommandQueue (Metal fast resource loading): loads file ranges straight into MTLBuffers, signals MTLSharedEvents;
  reported 3.3 GB/s at 1 load per IO command buffer, 7.0 at 32 (M5), vs pread F_NOCACHE 6.5 GB/s at 4 threads; fills
  the page cache unless the file has F_GLOBAL_NOCACHE; ~0.5 ms latency per miss batch [P].
- Submit cost on Apple GPUs: commit ~2 us, but commit -> GPU start ~78 us and GPU end -> host wake ~58 us (one M5 Pro
  probe): the round trip, not the commit, is the cost; ~0.15-0.23 ms x ~60 = 9-14 ms per token [P].
- A shared event can reach the CPU 60-90 us sooner than command-buffer completion (polling signaledValue) [P].

## Plan (each step starts with its own online research pass)

1. Export: MN5 multi-entry .skel + manifest role `segments` + `expert_cache` geometry; constants aliased (pack the DSA /
   GDP blobs in the fold); state groups for GDP / DSA. Test: the C++ loader runs `start` and one `mix` / `ffn` entry
   against Python outputs.
2. C++ ExpertCache (opt-in runner, src/text/runners/): GPU pool + host level (caller storage), LRU maps, cold prefill,
   pf_cold, pf_read prediction, 4 F_NOCACHE pread workers (later: MTLIOCommandQueue A/B). Unit tests on a small fake
   expert file.
3. Segment driver: decode (start -> per MoE block begin / prefetch / mix / finish / ffn) and layer-major prefill, inside
   Session (prefix reuse, snapshot). Correctness gate: the same greedy token ids as the Python driver
   (answer-long 1024 tokens).
4. Measure with the component tool (bench/models/mn5_components.py) and a Metal trace: host share per block before / after.
5. Then the design that removes round trips: device-side slot table + GPU resolve kernel, cached / miss phases gated by
   shared events, encode-ahead; re-measure one pool vs two levels.

## Sources

- llama.cpp: src/llama-moe-cache.cpp, docs/moe-cache.md, PRs #29887 #30966 #33963 #33698 #34226 #34165 #34984
- undertow: github.com/nik1t7n/undertow (docs/decisions.md D2 D5 D7 D27 D28, engine/q4mob_engine.mm, stage0/RESULTS.md)
- KTransformers kt-kernel/cpu_backend/cpuinfer.h; oMLX omlx/patches/moe_expert_offload.py; danveloper/flash-moe
- WWDC22 10104 "Load resources faster with Metal 3"; gpustack/genie PR #1 (MTLIO transport)
- Papers: ProMoE, HOBBIT, PowerInfer-2, LLM in a flash, DALI (2602.03495), Speculating Experts (2603.19289),
  MoE-CORE (2610.01950), FATE (2502.12224), 2511.10676

## Design (2026-12-21 22:08)

The C++ text pipeline stays generic; a model folder may declare an opt-in **runner** that owns the forward pass:

- Manifest (`lokinfer-text/1`): `"runner": {"kind": "moe_stream", "graphs": "mn5.gpu", ...}` instead of the
  prefill / decode graph roles. `graphs["mn5.gpu"]` = ONE multi-entry skeleton (entries `start`, `mix_<i>`, `ffn_<i>`
  per MoE block, the same `_segments` the Python driver compiles; one arena, constants bound once), constants as byte
  ranges of the fold's files (aliased, not copied). `expert_cache`: experts.bin path + geometry (slot bytes, n_expert,
  MoE block list), GPU slots, host slots, readers, options (cold_prefill, pf_cold, pf_read is in the graphs).
  `state`: the GDP layers (recurrent, `kind: state`, snapshot after the assistant header as Qwen3.8) and the DSA
  layers (positional KV, three tensors per layer).
- `TextModel::Impl` gets `std::shared_ptr<ModelRunner> runner` (src/text/runner.h): `prefill(ids, pos) -> logits row`,
  `decode(id, pos) -> logits row`, `reset()`, `snapshot()` / `restore()`. When a runner exists, Generation uses the
  synchronous logits path for every step (host argmax / sampler; the GPU-ring token-in/token-out path is for whole-
  model decode graphs), `kv_groups` are empty and `hasState` follows the runner (stateReusablePrefix logic unchanged).
- `src/text/runners/moe_stream.cpp`: the ExpertCache (GPU pool = one rt storage, host level = malloc'd slots, LRU
  maps, cold prefill, pf_cold, reader threads with F_NOCACHE pread, copy threads optional) + the segment driver
  (decode: start -> per MoE block begin / prefetch / mix / finish / ffn; prefill: layer-major over chunks).
- Gate: identical greedy token ids to the Python driver (answer-long 1024 tokens, sha 8310f5bc3616 at pf_read on), then
  the component table (bench/models/mn5_components.py gets a C++ engine) and the L3 scenarios.

## Results and next levers (2026-12-21 23:10)

- Gate passed (22:42): same 1024 greedy ids as the Python driver; load 0.4-1.7 s (Python 7.06, llama.cpp 3.13),
  bookkeeping 0.42 ms / token (Python 2.2).
- The cold TTFT is SSD bytes: 8338 prefill expert reads = 27.87 GB at ~6.45 GB/s (the SSD's flat ceiling) = 3.6 s of
  a 4.45 s TTFT. A pool pre-fault changed nothing (3609.6 vs 3606.3 ms of prefill wait).
- Decode: 45.8 ms / token in 57 graph calls (~38 ms of GPU work) + 17.2 ms of exposed expert wait.
- Levers, each behind an A/B knob (env overrides the manifest's expert_cache value):
  - `pf_votes` (LOKINFER_MN5_PF_VOTES): multi-row prefetch only for experts >= N rows predict (Fix B v1).
  - `pf_ssd_rank` (LOKINFER_MN5_PF_SSD_RANK): one-row SSD prefetch only for ranks < k (Fix C). -18 % reads but the
    exposed wait does not drop (the skipped ranks come back as demand misses).
  - `pf_cancel` (LOKINFER_MN5_PF_CANCEL): begin() cancels the block's still-queued wrong SSD prefetches; the evicted
    victim (bytes untouched) gets its slot back, its host demotion is released; a job a host promotion depends on is
    never cancelled (Fix B v2; closest prior work: ProMoE's early preemption of prefetches).
  - `async_mix` (LOKINFER_MN5_ASYNC_MIX): decode commits each mixer with runAsync (no CPU wait); the FFN queues behind
    it on the same queue: 29 CPU waits / token instead of 57 (step 8a). Step 8b: commit the FFN before its experts
    land, the GPU waiting on a shared event the readers signal (MTL4 queue waitForEvent; a timed-out wait unblocks
    the queue, so it needs a fallback).

## Decode expert wait, 2026-12-22 (levers measured, next design)

Accepted (gate ABBA, same tokens): waiter_help 3 (-2.2 %), pf_defer + pf_defer_rank 5 (median -2.2 %), mix_shared
(-3.8 %). Rejected: keep_host (inclusive host level: +37 % SSD reads, +23 % TPOT), splitting one SSD read into
parallel chunks (no latency gain). Remaining decode wait on the gate ~12 ms / token: SSD demand ~7.7, prefetch still
in flight ~3.5-4.6, host copies ~1.2. 38 % of the blocks wait for at least one SSD read (~0.72 ms each), with ~9 of
their 10 experts already in GPU memory.

Next: start the routed experts already present, add the late ones after (ProMoE "reordered inference"), made exact.
- Today `lk_mn5_moe_down_dec` sums w_k * part_k per lane over the 10 experts, then one simd_sum: splitting the experts
  over two dispatches would change the rounding. Exact form: per (token, expert) a partial s_k = simd_sum(part_k)
  into P[T, 10, 768] (f32), then a combine y = sum_k w_k s_k in k order. The split and unsplit paths then give the
  same bits; the numerics change once (validate the tokens against the reference goldens, near-tie rule) and the new
  down kernel must not lose at Level 1 (decode T = 1, prefill keeps its grouped kernels).
- Graphs per MoE block: ffnA_i (z, pool, slots, g) -> P_A: up + down partial for the experts with g[k] = 0 (ready);
  ffnB_i (s, shared, z, P_A, pool, slots, g, wts, ...) -> the rest: up + down partial for g[k] = 1, the combine (P_A
  where g = 0, P_B where g = 1), the routed norm, latent_up + shared, hc_write, the following blocks, the next router.
- Runner (decode, early_mix): after begin(i), g from the job states; commit ffnA_i at once (behind mix_i), wait only
  for the late jobs, commit ffnB_i. All ready: commit both back to back (no extra wait).
- Cost to check: +1 command buffer per block (28 / token); kernels early-exit on the other group.
- Expected: up to ~0.3 ms per waiting block (the routed experts' compute) -> ~3 ms / token (~7 %) if the wait is long
  enough to cover it; measure with mn5_cb.py before / after.
