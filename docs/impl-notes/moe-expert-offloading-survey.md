# Survey: running MoE LLMs larger than memory by streaming / caching experts

Status: research survey, written 2026-12-19. Nothing here was run or measured by us: every number is
**reported by the cited source** unless it is explicitly marked **(estimate)** (arithmetic done for this survey)
or **(fig-only)** (the source shows the value only in a plot). Many of the Mac numbers come from single-author
READMEs, PR descriptions, or forum posts. They are useful as orders of magnitude, but they were not reproduced, and some
authors have retracted earlier claims (noted where known).

Scope: Mixture-of-Experts decoders whose weights do not fit in RAM (or in GPU memory), run by keeping the dense part plus a
set of "hot" experts resident and fetching the rest from SSD / flash / host RAM at execution time. Apple Silicon first,
then phones, NVIDIA + CPU hybrids and CPUs.

---

## 1. Summary: how the strategy works

### 1.1 What lives where

A routed-MoE transformer layer has: attention (plus KV cache), norms, a router (gate) matrix, optionally one or more
shared experts, and `E` routed experts, of which only `K` run per token (e.g. Qwen3-30B-A3B: E=128, K=8, 48 layers;
Qwen3.5-397B-A17B: E=512, K=4, 60 layers; gpt-oss-120b: E=128, K=4). The routed experts are typically 90-97 % of the
bytes but each token touches only K/E of them per layer.

Every working system splits the weights the same way:

| Tier | Contents | Why |
|---|---|---|
| Always resident (RAM / VRAM, often pinned / wired) | embeddings, attention, norms, router matrices, shared experts, KV cache, scratch | touched by every token; small relative to experts |
| Expert cache (RAM or GPU memory; slots of fixed size) | the hot routed experts, chosen by recency / frequency / prediction | most tokens re-use a minority of experts |
| Backing store (SSD / UFS flash, or host DRAM when the cache is in VRAM) | all experts, laid out so that one expert (or one expert's gate+up+down) is one contiguous read | read on a miss |

Examples: flash-moe keeps ~5.5 GB of non-expert weights resident and streams 209 GB of 4-bit experts on a 48 GB M3 Max
([README](https://github.com/danveloper/flash-moe)); the llama.cpp MoE cache keeps all host experts in RAM/mmap and a
device-side slot cache ([docs/moe-cache.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md)).

### 1.2 Data flow per decoded token (batch 1)

For each layer `l`:

1. Run attention (resident weights) and the post-attention norm.
2. Run the router GEMV on the normalized hidden state, take top-K (`ffn_moe_topk` in llama.cpp graphs). This is the first
   moment the exact expert ids for layer `l` are known.
3. Look the K ids up in the expert cache. Hits are used in place; misses are scheduled as reads from the backing store
   into free (or evicted) cache slots.
4. Compute the shared expert and the hit experts while the misses are in flight; compute each missing expert as soon as
   its bytes land (per-expert completion flags or events); combine with router weights.
5. Optionally, before or during step 3-4, predict layer `l+1`'s (or `l+d`'s) experts and start speculative reads, so they
   are already in flight when layer `l+1`'s router runs.

What triggers a load is therefore always a **router decision** (demand miss) or a **prediction** (speculative read).
What overlaps with the load: the rest of the current layer (shared expert, hit experts, partially arrived experts) and,
with prediction, the whole of the previous layer(s). Without prediction, the exposed latency per layer is roughly
`max(0, read_time(misses) - compute_time(hits + shared))`, and since decode compute per layer is sub-millisecond on a
Mac GPU, demand misses are mostly exposed. flash-moe measures this directly: of a 4.28 ms layer, 2.41 ms is the parallel
`pread` of K=4 experts ([README](https://github.com/danveloper/flash-moe)).

Concrete implementations of this loop:

- llama.cpp-based engines hook the graph at the routing node: BigMoeOnEdge sets `cb_eval` and requests the
  `ffn_moe_topk-<il>` node, receives the ids, fills the cache, rebinds the expert tensors' data pointers, and lets
  `MUL_MAT_ID` run ([docs/architecture.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/architecture.md)).
  The llama.cpp Metal RFC instead adds a Metal "interceptor" kernel that writes the selected ids to shared memory, a CPU
  sidecar thread resolves slots with LRU and `pread`s misses, then signals an `MTLSharedEvent` the GPU waits on before
  an unchanged `MUL_MAT_ID` runs against the compact slot pool
  ([discussion #23324](https://github.com/ggml-org/llama.cpp/discussions/23324)).
- Hand-written Metal engines (flash-moe) split each layer into command buffers: CMD1 attention, CMD2 o_proj + norm + router
  + shared expert, CPU top-K, parallel `pread` of K experts, CMD3 expert FFN + combine, with CMD3 submitted without waiting
  so the GPU runs it while the CPU prepares the next layer ([README](https://github.com/danveloper/flash-moe)).

### 1.3 Prefill is different

A prefill batch of N tokens touches the union of all routed experts across N tokens: for N in the hundreds, practically
every expert of every layer. FlashMoE measured ~47 % of experts loaded at 32 prompt tokens and 58 / 64 / 67 % at 64 / 128 /
256 tokens on its models ([arXiv 2601.17063](https://arxiv.org/html/2601.17063v2) §4.2). So prefill degenerates into
streaming the whole expert set once per layer per ubatch, and the right strategy switches to **layer-sequential
streaming with double buffering** (read layer `l+1`'s experts into buffer B while computing layer `l` from buffer A), with
large ubatches to amortize each read over many tokens:

- ds4: the prefill reserve holds two layers of experts; Metal computes one layer while the next is read; only experts
  missing from the cache are read ([SSD_STREAMING.md](https://raw.githubusercontent.com/antirez/ds4/master/docs/SSD_STREAMING.md)).
- BigMoeOnEdge: `device_arena` holds one or two layer slots filled from flash during prefill; the ubatch width sweep on a
  16 GB Mac shows prefill of a 10,850-token prompt going 61.7 s (width 512) -> 31.8 s (1024) -> 17.3 s (4096)
  ([hardware-planning.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/main/docs/hardware-planning.md)).
- PowerInfer-2 runs prefill on the NPU as a dense cluster while one big core reads the next layer sequentially
  ([arXiv 2406.06282](https://arxiv.org/abs/2406.06282)).
- The llama.cpp MoE cache: batches above 8 tokens bypass the cache lookup and upload the experts each ubatch uses
  ([docs/moe-cache.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md)).
- Fiddler / DAOP reverse the direction for small batches (compute the missed expert on the CPU instead of moving
  weights) but copy weights to the GPU for long prefills ([arXiv 2402.07033](https://arxiv.org/html/2402.07033),
  [arXiv 2501.10375](https://arxiv.org/abs/2501.10375)).

### 1.4 Memory budget math (estimates)

Per-token cold read for decode = `layers x K x bytes_per_expert x miss_rate`.

- Qwen3-30B-A3B Q4_K_M: ~18.5 GB file, experts ~95 % -> ~2.9 MB per expert (gate+up+down); 48 x 8 x 2.9 MB ~= 1.1 GB per
  token at 0 % hits **(estimate)**. BigMoeOnEdge measured 1051 MiB/token with cache 0 on a phone, 480 MiB at 53 % hits,
  225 MiB at 76 % hits ([benchmarks.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/benchmarks.md)),
  consistent with the estimate.
- Qwen3.5-397B-A17B 4-bit: 60 x 4 x 6.75 MB = 1.62 GB of experts per token cold, matching Anemll's "about 1.7 GB read
  (1.62 GB experts + 89 MB dense)" ([Anemll/flash-moe README](https://github.com/Anemll/flash-moe)).
- I/O-only upper bound: `tok/s <= SSD_bandwidth / (bytes_per_token x miss_rate)`. At ~5 GB/s (M1 Pro F_NOCACHE single
  stream, reported 5.14-5.34 GB/s by [awas-k/flash-moe-M1](https://github.com/awas-k/flash-moe-M1)), Qwen3-30B-A3B at
  0 % hits is bounded near 4.5 tok/s and at 76 % hits near 19 tok/s **(estimate)**; measured systems land below this
  because reads are not perfectly overlapped and small reads do not reach peak bandwidth.
- Cache floor: the cache must hold at least one token's worth of experts for every layer it covers (`K x bytes_per_expert`
  per layer), otherwise it evicts experts the same token still needs; BigMoeOnEdge calls this the "one token cycle" and
  forces it as the minimum ([hardware-planning.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/main/docs/hardware-planning.md)).
  A forced 536 MiB cache on a 16 GB Mac gave 0.0 % hits and was slower (6.3 tok/s) than no cache (8.6 tok/s) for the same reason.
- Hit-rate curves have diminishing returns: on M3 Pro 36 GB (Qwen3-30B-A3B Q6_K, slots per layer of 128):
  8 / 16 / 32 / 64 / 80 / 128 slots -> 12 / 15.7 / 22.1 / 27.5 / 29.1 / 30 tok/s vs 38.1 fully resident
  ([#23324](https://github.com/ggml-org/llama.cpp/discussions/23324)). The fully-cached slot path is itself ~20 % slower
  than resident, which is the cost of the indirection.
- Over-sizing the cache is as bad as under-sizing: on Macs the page cache, the compressor and wired memory compete with
  it (section 5).

---

## 2. Projects and papers

Ordered: Apple Silicon implementations first, then llama.cpp-family, then phones, then GPU+CPU research systems.

### 2.1 Apple Silicon: full model implementations

#### llama.cpp mainline MoE cache with direct I/O (merged Dec 2026)

- What: an expert cache in device memory (`--moe-cache-mib`) for host-resident experts (`-cmoe`, `-ncmoe`, `-ot`); when
  unpinned mmapped experts exceed 1.2x available memory, misses and prefill uploads are read by 8 threads with direct I/O
  into a 64 MiB staging ring that overlaps reads with uploads: `O_DIRECT` on Linux, unbuffered overlapped reads on
  Windows, `F_NOCACHE` on Apple ([docs/moe-cache.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md)).
  Batches of up to 8 tokens use the cache; larger batches upload the experts they use. `--moe-cache-cpu-share` lets the
  CPU compute a share of misses; `scripts/moe-cache-tune.py` replays recorded routing through a copy of the cache logic
  to recommend size and share. Code: `src/llama-moe-cache.cpp`.
- History: GPU LRU cache [PR #29887](https://github.com/ggml-org/llama.cpp/pull/29887) (merged 2026-10-07), CPU share
  [PR #30966](https://github.com/ggml-org/llama.cpp/pull/30966) (2026-11-07), iOS `F_NOCACHE`
  [PR #34038](https://github.com/ggml-org/llama.cpp/pull/34038) (2026-12-08), macOS
  [PR #34226](https://github.com/ggml-org/llama.cpp/pull/34226) (2026-12-10). On Mac the log shows the cache on `MTL0`
  and an unchanged unified-memory host buffer ([#34226](https://github.com/ggml-org/llama.cpp/pull/34226)).
- Mac numbers ([PR #34226](https://github.com/ggml-org/llama.cpp/pull/34226)), Qwen3.6-35B-A3B UD-Q4_K_M (20.6 GiB file,
  18.2 GiB host experts), `--moe-cache-mib 4500`, 587-token prompt, 128 generated:
  - M2 Pro 16 GB (1.94 GiB available): mmap baseline 9.11 pp / 1.90 tg -> direct I/O auto 47.81 pp / 9.63 tg tok/s.
  - M4 Max 36 GB (6.1 GiB available): 8.33 / 1.97 -> 104.10 / 14.63 tok/s.
  - A later comment, Mac mini M4 16 GB: 23.8 / 5.4 -> 69.2 / 6.6 tok/s; a 4-hour agent session averaged 6.7 tg / 91 pp.
- iPhone ([PR #34038](https://github.com/ggml-org/llama.cpp/pull/34038)), iPhone 17e, 1.5 GB device cache: Qwen3-30B-A3B
  Q4_K_M 1.03 -> 2.63 tok/s generation, 18.4 -> 50.4 tok/s prompt.
- NVIDIA numbers (PR #29887): Qwen3.8-Flash-Next Q4_0 (93.7 GiB, 65.4 GiB experts), EPYC 7742, PCIe 4: RTX 4090
  25.0 -> 40.7 tok/s (77 % hits, 11000 MiB cache); RTX 5090 30.8 -> 67.8 tok/s (89 % hits, 19000 MiB)
  ([PR #29887](https://github.com/ggml-org/llama.cpp/pull/29887)).
- Takeaway: on a Mac, the 5x jump comes from replacing mmap page-fault paging (one 16 KiB fault at a time, serialized)
  with parallel uncached large reads, not from the cache policy.

#### BigMoeOnEdge (C++, built on unmodified llama.cpp; Android, iOS, macOS, Linux, Windows)

- Repo: [Helldez/BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge). Design doc:
  [docs/architecture.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/architecture.md).
- How: hooks the routing node through `cb_eval` (`core/src/moe/router_hook.cpp`); maps each expert tensor to
  (shard, offset) with `gguf_get_tensor_offset` (`core/src/moe/gguf_offsets.cpp`); reads misses with positioned reads on
  2-8 parallel "lanes" (`core/src/moe/expert_stream_io.cpp`, `core/src/io/file_reader.cpp`); cache with byte budget,
  LRU or decayed-frequency order, pins and eviction (`core/src/moe/expert_cache.cpp`); next-layer prediction by running
  the next layer's router GEMV on the current hidden state, with an int8 mirror of the gate matrix where memory bandwidth
  is scarce (`core/src/moe/router_predict.cpp`, `gate_gemv.cpp`); speculative reads inserted at the cold end of the LRU so a
  wrong guess is evicted first (`expert_cache.cpp`, `expert_stream_spec.cpp`); `--overlap` lets the CPU MoE kernel wait per
  expert rather than per layer (needs a ~25-line llama.cpp hook); optional lossy "cache-aware dropping" of low-weight
  missed experts (`router_drop.cpp`); a "cache brake" halves the budget when the OS starts reclaiming cache pages
  (`cache_brake.cpp`); prefill on a device arena of one or two layers (`device_arena.cpp`).
- Apple-specific code (`core/src/io/pio_file.cpp`, `core/src/io/pio_vm.cpp`): uncached reads use `F_NOCACHE` on the fd
  (Darwin has no `O_DIRECT`); evicted cache pages are released by mapping fresh anonymous pages over the range, because
  Darwin's `MADV_DONTNEED` frees nothing (the source comment reports a 16 GB machine with 8.4 GB of the process in the
  compressor and decode at a third of its rate before this fix); cold cache entries can be offered to the kernel as
  purgeable memory (`vm_allocate` with `VM_FLAGS_PURGABLE` + `vm_purgable_control`), state change ~0.5 us vs ~25 us per
  1.7 MB for `MADV_FREE_REUSE` (source comment). It also pins the cache with `mlock` up to the wired limit and shrinks the
  budget when a pin is refused part way (comment: 0.27 tok/s with an over-asked cache vs 3.0 with a fitting one).
- Mac numbers (16 GB Apple Silicon laptop, chip not named;
  [hardware-planning.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/main/docs/hardware-planning.md),
  [README](https://github.com/Helldez/BigMoeOnEdge)): Qwen3.6-35B-A3B Q4_K_M: mmap ("declined and mapped") 0.26 tok/s,
  streamed without cache 7.4, 5.9 GB cache at 81 % hits 17.8, pinned cache 23.1-23.5 tok/s; prefill ~340 tok/s
  (10,850 tokens in 31.8 s) and 433 tok/s with the prefill device armed. Qwen3.8-Flash-Next 125B (62 GB on disk):
  14 tok/s from flash + GPU cache (README). A 91 GB 2-bit model: 0.27 tok/s with a 4.1 GB cache ask, 2.48 tok/s after the
  budget was stepped down to 3.2 GB (wired / compressor pressure).
- Phone numbers (12 GB Android, UFS 4.x, 11.3 GB usable;
  [benchmarks.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/benchmarks.md)): Qwen3-30B-A3B
  Q4_K_M (18.5 GB) mmap 2.00 tok/s -> 4 lanes + 4000 MiB cache (76 % hits, 225 MiB/token) + overlap 3.98, best 5.23
  tok/s; gpt-oss-120b (~60 GB, 5.2x RAM) mmap 0.09 -> 1.3 tok/s lossless (k=4), 2.2 with lossy k=2
  ([community summary of the Reddit post](https://prismix.dev/news/22f477823acb)). iPhone 12 GB, Qwen3.6-35B-A3B,
  2.3 GiB cache: 3.0 / 2.6 tok/s, later 5.56 tok/s (benchmarks.md).

#### flash-moe (C / Objective-C / Metal) and forks

- [danveloper/flash-moe](https://github.com/danveloper/flash-moe): `metal_infer/infer.m` (`parallel_pread_experts`,
  `async_pread_start`, `infer_pread_thread_fn`; the disabled `ExpertLRUCache`), `shaders.metal`, write-up
  `paper/flash_moe.tex`. Qwen3.5-397B-A17B (512 experts, K=4), M3 Max 48 GB.
- Mechanism: dense weights resident (~5.5 GB); per layer, the K=4 experts (~6.75 MB each at 4-bit) are read with parallel
  `pread` via GCD dispatch groups; no application cache: the OS page cache (~35 GB) is the cache, ~71 % hit rate. The
  expert read is deliberately **not** overlapped with GPU work: the README argues SSD DMA and GPU compute share the memory
  controller and that background DMA causes large GPU latency spikes ("F_RDADVISE prefetch: net 0 %, SSD DMA slowed the
  GPU by 73 %").
- Numbers ([README](https://github.com/danveloper/flash-moe)): 4-bit (209 GB) 4.36 tok/s; 2-bit (120 GB) 5.74 tok/s
  (breaks JSON / tool calls), 7.05 peak. Per layer at 4-bit: 1.22 ms attention, 0.55 ms o_proj/router/shared,
  2.41 ms expert `pread`. Kept: removing the custom Metal LRU in favour of the page cache +38 %; FMA dequant kernel +12 %;
  F_NOCACHE +3 % (2-bit only). Discarded: mmap of expert files 5x slower, `dispatch_io` -70 %, LZ4 expert compression
  -13 %, temporal expert prediction -18 % (25 % hit rate), speculative early routing -38 %, MTP break-even, expert file
  clustering 0 %. From the write-up (per the survey of `flash_moe.tex`): MLX mmap baseline 1.03 tok/s; consecutive-token
  expert overlap only 8-34 %; simulated per-layer LRU hit rate 49 / 59 / 68 / 71 % at 16 / 32 / 64 / 128 entries.
- Caveat: the README's "17.5 GB/s sequential" SSD figure is disputed by the M1 fork author, who says it was never
  measured and exceeds a PCIe 4 x4 link ([awas-k/flash-moe-M1](https://github.com/awas-k/flash-moe-M1)).
- [Anemll/flash-moe](https://github.com/Anemll/flash-moe) (M5 Max 128 GB): Q3 GGUF experts (163 GB) with
  `--cache-io-split 4` (page-aligned `pread` fan-out) 12.9 tok/s, 1.3 GB read/token, expert I/O 27 ms of 77 ms/token;
  MLX 4-bit 9.5 tok/s; 2-bit 14.5 tok/s. An iOS branch reportedly ran the 397B 2-bit at ~0.6 tok/s on an iPhone 17 Pro
  ([Simon Willison's note](https://simonwillison.net/2026/Mar/24/streaming-experts/); not in the README).
- [tayoun/flash-moe](https://github.com/tayoun/flash-moe): Qwen3.5-35B-A3B 4-bit, M4 Mac mini 16 GB, 11.5 tok/s (K=6).
- [awas-k/flash-moe-M1](https://github.com/awas-k/flash-moe-M1): Qwen3.5-35B-A3B 4-bit, M1 Pro 16 GB, 12.22 tok/s (K=4),
  8.28 (K=8); ~283 MB read/token; F_NOCACHE single-stream reads 5.14-5.34 GB/s; per-layer time 65 % GPU sync, 31 % expert
  I/O. The author withdrew an earlier "SSD is the bottleneck" claim and an 11.91 tok/s number.

#### ds4 / DwarfStar (C, Metal and CUDA)

- [docs/SSD_STREAMING.md](https://raw.githubusercontent.com/antirez/ds4/master/docs/SSD_STREAMING.md). Byte-budgeted
  routed-expert cache (`--ssd-streaming-cache-experts 32GB`), non-routed weights resident; on Metal the next layer's router
  is run on the current layer's FFN input and up to four likely experts are sent to macOS readahead, confirmed reads first;
  prediction stops once the file is warm; prefill double-buffers two layers; experts already resident are submitted with
  the shared expert and each missing expert is computed as soon as its matrices arrive, results written to their router
  slot so completion order does not change the sum.
- Numbers (M5 Max 128 GB, automatic cache): GLM 5.3 Flash Q4_K (177.77 GiB) 121 tok/s prefill, 11.9 / 14.9 tok/s
  generation; DeepSeek Flash Vision Exp MXFP4 (145.26 GiB, 86.2 GiB cache) 300 prefill, 11.9 / 19.3 generation;
  GLM 5.3 IQ2_XXS (196.58 GiB) 4.09 -> 5.11 tok/s with prompt caching.

#### paged-moe (MLX + C reader pool)

- [noahclark556/paged-moe](https://github.com/noahclark556/paged-moe), design in `docs/DESIGN.md`. Experts live in fixed
  GPU slab slots (views into one buffer, credited +11 % decode on Qwen3-235B); reads by a C pool, GIL released, bypassing the
  page cache, demand misses ahead of speculation; the next few layers' routers run on the current hidden state; a
  governor measures prediction on/off and keeps the faster; frequency-aware eviction with a "second chance" so one
  prefill sweep cannot flush the working set. "Speed" mode skips low-weight experts that would need a disk read (lossy);
  "exact" mode is bit-identical.
- Numbers (M5 Pro 48 GB, peak ~31.5 GB, coding-agent replay with ~12k-token context): Qwen3-Coder-Next 6-bit (65 GB)
  827 pp / 30.5 speed / 21.8 exact tok/s; Qwen3-235B-A22B 4-bit (132 GB) 307 / 7.0 / 2.9; GLM-4.7 4-bit (199 GB)
  210 / 5.9 / 1.4. On an M5 Max 128 GB, Qwen3-235B 9.4 exact / 11.9 speed.

#### MLX community engines (Python / Swift)

- [agastya-choudhary123/moe-stream](https://github.com/agastya-choudhary123/moe-stream): MLX allocates a slot pool (a real
  `MTLBuffer`), `preadv` reads straight into it (`ext/` C++ extension); `repack.py` writes each expert as one contiguous,
  page-aligned blob; LFU instead of LRU because experts are visited cyclically over layers so LRU evicts just before
  reuse; next-layer router on the current hidden state gives 85-88 % recall. M4 16 GB, page cache bypassed: Qwen3-30B-A3B
  4-bit 19.0 tok/s, hit rate 68.7 / 76.4 / 90.7 / 97.4 % at 1536 / 2048 / 2560 / 3072 slots (read/token 344 -> 32 MB);
  gpt-oss-120b 4-bit (65.8 GB) 2.35 tok/s at ~1.1 GB/token, "SSD maxes out at 3.4 GB/s".
- [ryohji/mlx-moe-streaming](https://github.com/ryohji/mlx-moe-streaming): M1 Air 8 GB, Qwen3-30B 3.5-3.8 tok/s from internal
  SSD (2.5-3.2 GB/s for 1-4 MB random reads), 1.2-1.5 tok/s from USB SSD; repack with `F_PREALLOCATE`, `preadv` + F_NOCACHE.
- [SharpAI/SwiftLM](https://github.com/SharpAI/SwiftLM) (`ssd_streamer.mm`): concurrent `pread` at queue depth 24; an
  application LRU hurt so it relies on the page cache; M1 Ultra 64 GB Qwen3.5-122B 4-bit 5.2 tok/s.
- [walter-grace/expert-sniper](https://github.com/walter-grace/expert-sniper): M4 mini 16 GB Qwen3-Coder-30B 4-bit 4.0 tok/s,
  72.5 % hits; oversizing the cache caused swap and 0.21 tok/s (hit-rate accounting was later corrected by the author).
- [Anemll/anemll-flash-mlx](https://github.com/Anemll/anemll-flash-mlx): M5 Max, 35B: slot bank of 128 47.1 tok/s at 82.7 %
  hits vs ~95-102 tok/s resident.
- [mlx-lm PR #1588](https://github.com/ml-explore/mlx-lm/pull/1588) (closed unmerged 2026-08-21 for review capacity):
  opt-in `enable_offload(resident_slots, fetch_fn)` on `SwitchLinear` / `QuantizedSwitchLinear`, dict-keyed LRU, experts
  fetched by byte range from safetensors at ~0.3-0.6 ms each; Qwen3.6-35B-A3B 8-bit on a 32 GB Mac ran at 12.7 GB peak,
  7.15 -> 8.09 tok/s after a barrier fix, hit rate ~0.51 in one configuration.
- [MLX PR #4249](https://github.com/ml-explore/mlx/pull/4249) (`mx.mmap_weights`, closed 2026-08-14: "At the moment we are
  not considering using mmap"): important negative result, see section 5.
- Hugging Face forum: aiistream (MLX), M5 Air 16 GB, Qwen3.6-35B-A3B 4-bit 15.0 tok/s (11.8 with other apps open), ~1.7 GB
  MLX memory, +72.6 % from next-layer prediction over plain streaming
  ([post](https://discuss.huggingface.co/t/running-qwen3-6-35b-a3b-on-a-8-16-gb-mac-at-15-token-s/182775)).

#### Rust / other Mac engines

- [gpustack/genie](https://github.com/gpustack/genie/pull/1) (Rust): the only project found that uses
  `MTLIOCommandQueue` (Metal fast resource loading) for experts (`crates/metal/src/io.rs`: `MetalIoTransport`, with a
  `PreadTransport` fallback using `F_NOCACHE` + `F_RDAHEAD=0`; `crates/metal/src/nn/moe_pool.rs` `MoeSlotPool`;
  `crates/models/blocks/src/moe_cache.rs` scan-resistant epoch-pinned cache). The PR reports verified M5 Max MTLIO vs
  `pread` speedups of 1.21x-1.94x; the per-residency breakdown (1.21 / 1.48 / 1.94x at 54 / 26 / 7 % of experts resident)
  is from its spec file as summarized by our research pass, not re-read here.
- [t8/hypura](https://github.com/t8/hypura) (Rust wrapper around llama.cpp, `src/compute/nvme_backend.rs`): GPU / RAM /
  NVMe tiers, F_NOCACHE `pread`, co-activation prefetch; Mixtral 8x7B Q5_K_M (30.9 GB) on M1 Max 32 GB 2.2 tok/s at 99.5 %
  hits (stock llama.cpp OOM); README and benchmark table disagree on the machine.
- [doramirdor/mbolt](https://github.com/doramirdor/mbolt) (llama.cpp patch): experts re-laid out by co-activation +
  prefetcher, Qwen3-Next-80B (33 GB) on M5 Pro 5.8 -> 9.0 tok/s; reads per token 1418 -> ~370, average read 450 KB -> 1.5 MB.
- rustane (Rust, ANE + Metal): Kimi-K2 1T on M4 Max 128 GB 1.7 tok/s, ~187 MB `pread`/token, F_NOCACHE 1.15 -> 1.68 tok/s
  ([blog](https://themenonlab.blog/blog/kimi-k2-1t-macbook-rustane)).
- [PhilipJohnBasile/iliria](https://github.com/PhilipJohnBasile/iliria) (C): GLM-5.2 744B int4 (~370 GB) on M5 Max 128 GB,
  ~1.5 tok/s warm decode (README); per our research pass, `docs/ENGINE_GUIDE.md` records one coalesced ~19 MB `pread` per
  expert, ~11 GB/token cold, and router-lookahead prefetch measured as a regression (-7 %) on that engine.
- npanj llama.cpp fork: M5 Pro 64 GB, Qwen3.8-Flash-Next 95.5 GiB, ~367 pp / 18-18.6 tg tok/s with direct expert reads;
  a 38 GiB cache led to swapping and 3.7 tok/s ([summary](https://prismix.dev/news/ad3aaa720620)).
- tarekziade/moe-expert-streaming (transformers on MPS): Qwen3.8-Flash-Next on an M5 32 GB 13.9 tok/s, prefill 228
  (reported by our research pass; not re-read).

### 2.2 llama.cpp family, without an expert cache

- mmap (`src/llama-mmap.cpp`): maps the GGUF read-only shared; Linux gets `POSIX_FADV_SEQUENTIAL` and optionally
  `MAP_POPULATE`; prefetch uses `madvise(WILLNEED)`; there is no `MADV_DONTNEED`. Prefetch is disabled when the model is
  larger than RAM with GPU layers ([llama-mmap.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-mmap.cpp),
  [llama-model-loader.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-model-loader.cpp)). On Metal the
  mapping is wrapped zero-copy with `newBufferWithBytesNoCopy` and split into overlapping views when longer than
  `maxBufferLength` (`ggml_metal_buffer_map` in
  [ggml-metal-device.m](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/ggml-metal-device.m)); on
  macOS 15+ residency sets keep it wired (`GGML_METAL_RESIDENCY_KEEP_ALIVE_S`, `GGML_METAL_NO_RESIDENCY`). Consequence:
  Metal must wire buffers before command execution, so "let the OS page" works much worse on a Mac than on Linux
  ([#23324](https://github.com/ggml-org/llama.cpp/discussions/23324)); oversize models fail with
  `kIOGPUCommandBufferCallbackErrorOutOfMemory` or swap ([#29465](https://github.com/ggml-org/llama.cpp/issues/29465),
  [#19825](https://github.com/ggml-org/llama.cpp/issues/19825)). CPU-side mmap paging does work but slowly:
  GLM-5.1 IQ1_M (176 GB) on a 16 GB Ryzen PC at 0.05 tok/s
  ([HF forum](https://discuss.huggingface.co/t/i-ran-glm-5-1-754b-176gb-gguf-on-a-16gb-ram-apu-machine-heres-what-happened/176096)).
  mmap paging reaches ~377 MB/s vs ~2.8 GB/s for overlapped 16 MiB reads on the same NVMe
  ([#23324](https://github.com/ggml-org/llama.cpp/discussions/23324), koren1712).
- `-ot` / `--override-tensor` ([PR #11397](https://github.com/ggml-org/llama.cpp/pull/11397)) and `--cpu-moe` /
  `--n-cpu-moe` ([PR #15077](https://github.com/ggml-org/llama.cpp/pull/15077)) are static placement: matched expert
  tensors stay in host memory and are computed by the CPU. DeepSeek R1 Q6 with `-ot exps=CPU` on a 24 GB GPU:
  4.65-6.95 tok/s depending on `-ngl` ([PR #11397](https://github.com/ggml-org/llama.cpp/pull/11397)). On a Mac with
  unified memory the benefit is only that CPU-placed tensors are not wired by Metal.
- Open PRs: disk streaming with `--moe-stream-cache` and `O_DIRECT`
  ([#25294](https://github.com/ggml-org/llama.cpp/pull/25294); GB10 128 GB, GLM-5.2 UD-Q2_K_XL ~254 GB 1.83-2.20 tok/s
  at 73-79 % hits; Metal validated only with a model that fits); `--pin-hot-experts N`
  ([#26414](https://github.com/ggml-org/llama.cpp/pull/26414), mlocks hot experts in the page cache: GLM-5.2 decode
  2.0 -> 3.0 tok/s on a 152 GiB PC).
- [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp): fused MoE, Smart Expert Reduction (`-ser`, lossy dropping
  of low-weight experts, +5-7 % decode, [PR #239](https://github.com/ikawrakow/ik_llama.cpp/pull/239)), MoE-aware offload
  threshold, a port of the MoE cache (+23.6 % on 2x3090, [PR #2644](https://github.com/ikawrakow/ik_llama.cpp/pull/2644)).
  Metal is not supported for these features.

### 2.3 Phones

- **PowerInfer-2** ([arXiv 2406.06282](https://arxiv.org/abs/2406.06282)): neuron-cluster granularity (not whole
  experts) on dense-ReLU-sparsified models incl. TurboSparse-Mixtral-47B; prefill on NPU, decode with NPU hot clusters +
  CPU cold neurons with predictors; a three-region neuron cache (fixed attention, cluster-level LRU hot, neuron-level LRU
  cold), evicted weights discarded; Gate-Up-Down bundles read as one 24 KB (fp16) or 8 KB (int4) read, Gate first and
  Up/Down only if needed; I/O on a single big core because UFS has one command queue. OnePlus 12 (19 GB available):
  11.68 tok/s on TurboSparse-Mixtral-47B (3.12x vs LLMFlash, 21.2x vs llama.cpp); 7 GB available: 2.13 tok/s; miss
  rate 3.5 % average. UFS 4.0 reads: 4 KB sequential 450 MB/s, 512 KB sequential 4 GB/s, 512 KB random 3.5 GB/s, 4 KB
  random in 128 MB ~1 GB/s. The phone engine is not open source; the related released code is SmallThinker's
  `moe_sparse_pipeline` (`expert_cache.cpp` `ExpertCache::async_fetch`, `iou.hpp` io_uring reads, `pipeline.hpp`)
  in [Tiiny-AI/PowerInfer](https://github.com/SJTU-IPADS/PowerInfer), reporting e.g. SmallThinker-21B under an 8 GB
  limit at 15.50 tok/s on a OnePlus 13.
- **Mixture of Cache-Conditional Experts** ([arXiv 2412.00099](https://arxiv.org/html/2412.00099v2), Qualcomm): llama.cpp
  CPU on Snapdragon / Android 14 phones, Qwen1.5-MoE-A2.7B 4/8-bit, 30 or 45 cached experts per layer out of 60, LRU;
  "Cache-Prior" adds `lambda x average logit range` to the logits of cached experts when *selecting* experts (weights
  still from the original logits). Over 2x throughput vs LRU with original routing; miss rate on Wikitext 35 -> 16 %
  (Qwen1.5-MoE), 28 -> 7 % (DeepSeek-V2-Lite), 40 -> 21 % (Mixtral, 4/8 cached) with ~0.5 % perplexity cost.
- **EdgeMoE** ([arXiv 2308.14352](https://arxiv.org/abs/2308.14352)): per-expert bit width (INT2/4/8) by importance,
  predictor from previous layers' choices, eviction by frequency and layer distance; Jetson TX2, Raspberry Pi 4B,
  Xiaomi 14; 2.64-3.03x vs on-demand loading; code in mllm's v1 branch.
- **SliceMoE** ([arXiv 2512.12990](https://arxiv.org/html/2512.12990v1)): caches bit slices (MSB / LSB) of experts; cold
  experts run on MSB only; prefill-informed cache warmup; up to 1.81x / 1.64x decode speedup on DeepSeek-V2-Lite /
  Qwen1.5-MoE in a modelled XPU + LPDDR4 + UFS 3.1 system (not stated as real-device).
- **Routide / "Paging the Experts"** ([arXiv 2609.29032](https://arxiv.org/pdf/2609.29032),
  [MusaShams/Routide](https://github.com/MusaShams/Routide), Swift/MLX, `Sources/RoutideRuntime/ExpertCache.swift`):
  iPhone 17 Pro Max, Qwen3.6-35B-A3B 4-bit, footprint 1.9-2.7 GiB: 2.25 / 3.05 / 3.17 tok/s at 512 / 576 / 1024 MiB
  cache; LRU hit 0 / 38.6 / 47.6 % (oracle 54-68 %); prefetch did not help.
- LLM Hub (built on BigMoeOnEdge): iPhone 15 Pro Max 8 GB, LFM2.5-24B-A2B Q2 4.20 tok/s decode, 230 tok/s prefill
  ([blog](https://www.llm-hub.app/blog/flash-streaming-run-26b-moe-models-8gb-phone)).

### 2.4 Research systems on GPU + host memory (algorithms transferable to SSD)

- **Mixtral-offloading** ([arXiv 2312.17238](https://arxiv.org/html/2312.17238),
  [dvmazur/mixtral-offloading](https://github.com/dvmazur/mixtral-offloading)): per-layer LRU of k experts on GPU (k=2 on
  12 GB, 4 on 16 GB); speculative loading by applying the *next* layer's gate to the current hidden state (paper; the repo
  README says prefetch is not yet in the code); each expert one contiguous pinned buffer copied in one transfer;
  HQQ 4-bit attention + 2/3-bit experts. Code: `src/expert_cache.py` (`ExpertCache.load_experts`, `_swap`,
  `EvictionGroupInfo.choose_expert_to_evict`). Mixtral-8x7B 2-bit experts: A100 3.06, RTX 3080 Mobile 2.66, RTX 3060 2.28,
  T4 2.09 tok/s (Table 2); 2.2-3.2x vs naive accelerate offload.
- **MoE-Infinity** ([arXiv 2401.14361](https://arxiv.org/abs/2401.14361),
  [EfficientMoE/MoE-Infinity](https://github.com/EfficientMoE/MoE-Infinity)): per-request Expert Activation Matrices,
  matched by cosine similarity to a stored collection, drive both prefetch and cache priority, with early layers favoured in
  the cache. Code: `moe_infinity/memory/expert_tracer.py` (`find_most_similar`), `expert_predictor.py`,
  `expert_priority_score.py`; C++ `core/prefetch/archer_prefetch_handle.cpp`, `core/prefetch/eviction_policy.cpp`
  (LRU, LFU, ARC, S3FIFO, SIEVE, W-TinyLFU...), `core/aio/` SSD async I/O. DeepSeek-V2-Lite on an A5000: 155 ms TPOT vs
  485 (vLLM) and 1250 (Mixtral-offloading).
- **Fiddler** ([arXiv 2402.07033](https://arxiv.org/html/2402.07033), [efeslab/fiddler](https://github.com/efeslab/fiddler)):
  on a miss, move activations to the CPU and compute the expert there instead of moving weights; static popularity
  placement on GPU; per-layer brute-force of CPU/GPU assignment from a latency model (`src/fiddler/mixtral.py`,
  `FiddlerMixtral.mixtral_forward`). >3 tok/s Mixtral fp16 on a 24 GB GPU; 1.26x vs llama.cpp (v3).
- **DAOP** ([arXiv 2501.10375](https://arxiv.org/abs/2501.10375), [ecolab-nus/DAOP](https://github.com/ecolab-nus/DAOP)):
  Fiddler-like CPU execution of misses during decode, swaps only in prefill, one-layer-ahead start; Mixtral 4.52 tok/s on
  an A6000; moving one expert 39.87 ms vs 1.24 ms GPU compute.
- **ProMoE** ([arXiv 2410.22134](https://arxiv.org/abs/2410.22134),
  [promoe-opensource/promoe](https://github.com/promoe-opensource/promoe), `src/cpp_worker/cache.hpp`, `prefetcher.hpp`):
  learned predictor, stride prefetch, chunked preemptible prefetch; 2.07x decode / 2.20x prefill vs offloading
  frameworks; 84.7 % predictor accuracy; with 50 % experts cached, 85.6 % of TPOT is fetch time.
- **HOBBIT** ([arXiv 2411.01433](https://arxiv.org/abs/2411.01433)): on a miss, load *less important* experts at INT4/INT2
  (or skip) instead of fp16; multi-layer gate lookahead; built on llama.cpp; Jetson Orin 13.0x / 18.9x vs llama.cpp,
  RTX 4090 3.21x vs Mixtral-offloading. No code.
- **AdapMoE** ([arXiv 2408.10284](https://arxiv.org/abs/2408.10284), [PKU-SEC-Lab/AdapMoE](https://github.com/PKU-SEC-Lab/AdapMoE)):
  adaptive gating (~25 % fewer experts), 2-3-layer prefetch, DP cache allocation across layers; Mixtral 4-bit on 4090
  0.392 -> 0.288 s/token.
- **SwapMoE** ([arXiv 2308.15030](https://arxiv.org/abs/2308.15030)): route only to a resident set of "virtual experts"
  (lossy).
- **Pre-gated MoE** ([arXiv 2308.12066](https://arxiv.org/abs/2308.12066),
  [ranggihwang/Pregated_MoE](https://github.com/ranggihwang/Pregated_MoE)): fine-tunes so layer N's gate picks layer N+1's
  experts, making prefetch exact.
- **SiDA-MoE** ([arXiv 2310.18859](https://arxiv.org/abs/2310.18859)): offline hash network predicts experts for the
  whole sequence ahead.
- **ExpertFlow** ([arXiv 2410.17954](https://arxiv.org/abs/2410.17954)): routing-path predictor + locality-aware cache,
  hit rate 85.9-91.9 % vs LRU 58.4-76.6 %.
- **fMoE / FineMoE** ([arXiv 2502.05370](https://arxiv.org/abs/2502.05370),
  [IntelliSys-Lab/FineMoE-EuroSys26](https://github.com/IntelliSys-Lab/FineMoE-EuroSys26)): semantic- and
  trajectory-matched "expert maps" for prefetch and eviction; -27 % TPOT vs ProMoE, -22 % vs MoE-Infinity.
- **MoE-Lightning** ([arXiv 2411.11217](https://arxiv.org/abs/2411.11217)) and **MoE-Gen**
  ([arXiv 2503.09716](https://arxiv.org/abs/2503.09716)): throughput-oriented (large batches, CPU attention + GPU FFN
  pipeline); not batch-1 relevant.
- **KTransformers** ([repo](https://github.com/kvcache-ai/ktransformers),
  [SOSP'25 paper](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf)):
  routed experts on CPU (AMX for prefill, AVX-512 for decode; `kt-kernel/operators/amx/moe.hpp`), attention + shared
  experts on GPU, "Expert Deferral" (some experts' outputs added one layer later so CPU and GPU overlap, +33 % decode).
  DeepSeek-V3 Q4_K_M, 4090D + 2x Xeon, 1 TB DRAM: 13.69 decode / 97 prefill tok/s (6 experts) vs llama.cpp 4.51 / 10.31
  ([tutorial](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/DeepseekR1_V3_tutorial.md)). Everything is in
  DRAM; no SSD tier. **HybriMoE** ([arXiv 2504.05897](https://arxiv.org/abs/2504.05897)) adds dynamic CPU/GPU split and
  score-aware caching on top (1.70x decode).
- **Buddy / substitution methods**: SMoE ([arXiv 2508.18983](https://arxiv.org/html/2508.18983),
  [goingshr/SMoE](https://github.com/goingshr/SMoE)) replaces a low-score missing expert by a similarly-scored cached one
  (24-48 % lower TPOT, negligible accuracy change at alpha <= 0.35); BuddyMoE ([arXiv 2511.10054](https://arxiv.org/html/2511.10054))
  substitutes co-activation "buddies" (7-10 % faster but visible accuracy drops).
- **FlashMoE** ([arXiv 2601.17063](https://arxiv.org/html/2601.17063v2)): SSD offload on a desktop (Ryzen 9600X,
  RTX 5070 Ti, PCIe 5 SSD 7.4 GB/s, ~1 GB DRAM left free); a small per-layer MLP trained on Belady labels picks evictions
  from recency + frequency features; +21 % hit rate vs LRU on OLMoE; decode only +7 % vs LRU on Qwen3-30B-A3B; one SSD
  expert load ~3 ms vs ~158 us FFN; Belady 86 % vs LRU 73 % hit rate.
- **Learned / cross-layer predictors**: Fate ([arXiv 2502.12224](https://arxiv.org/abs/2502.12224), adjacent-layer gate
  inputs, "shallow-favoring" cache, 99 % hit rate claimed); MoE-Beyond ([arXiv 2508.17137](https://arxiv.org/html/2508.17137v1),
  small transformer predictor, 17 -> 72 % hit rate at 10 % capacity in simulation).
- **Energy**: "SSD Offloading for LLM MoE Weights Considered Harmful in Energy Efficiency"
  ([arXiv 2508.06978](https://arxiv.org/html/2508.06978v1)) estimates ~4.9x energy per token for DeepSeek-R1 with experts
  on SSD vs HBM (3.1x vs host DRAM); prefetching hides latency but not read energy.
- **Apple "LLM in a Flash"** ([arXiv 2312.11514](https://arxiv.org/html/2312.11514)): dense models (OPT-6.7B, Falcon-7B,
  Llama 2 7B), not MoE, but the I/O ideas are the foundation: resident attention (~1/3), a low-rank predictor of active
  ReLU FFN neurons, a sliding window of the last k=5 tokens' neurons so each token only reads the delta, row-column
  bundling (up-proj column i next to down-proj row i, one read double the size), preallocated DRAM matrix with
  move-last-into-hole deletion, 32 reader threads, reads >= 32 KiB. M1 Max: >6 GiB/s for 1 GiB sequential uncached reads;
  OPT-6.7B I/O per token 2196 ms naive -> 87 ms with predictor + windowing + bundling (sparse read throughput 1.25 GB/s,
  2.25 GB/s with bundling); end-to-end 565 ms/token Metal M1 vs 2389 naive. No official code.

---

## 3. Table of measured results

All values reported by the linked source; "-" = not reported. "pp" = prefill / prompt tokens/s, "tg" = decode tokens/s.

### 3.1 Apple Silicon Macs (model larger than, or near, available memory)

| Project | Device / RAM | Model | Quant | Size | tg tok/s | pp tok/s | Notes | Source |
|---|---|---|---|---|---|---|---|---|
| llama.cpp MoE cache + direct I/O | M2 Pro 16 GB | Qwen3.6-35B-A3B | UD-Q4_K_M | 20.6 GiB | 9.63 (mmap: 1.90) | 47.81 (mmap: 9.11) | 4500 MiB cache, F_NOCACHE | [PR #34226](https://github.com/ggml-org/llama.cpp/pull/34226) |
| llama.cpp MoE cache + direct I/O | M4 Max 36 GB | Qwen3.6-35B-A3B | UD-Q4_K_M | 20.6 GiB | 14.63 (mmap: 1.97) | 104.10 (mmap: 8.33) | 6.1 GiB available | [PR #34226](https://github.com/ggml-org/llama.cpp/pull/34226) |
| llama.cpp MoE cache + direct I/O | Mac mini M4 16 GB | Qwen4-35B-A3B | UD-Q4_K_M | ~19 GiB experts | 6.6 (master 5.4) | 69.2 (master 23.8) | comment in PR | [PR #34226](https://github.com/ggml-org/llama.cpp/pull/34226) |
| BigMoeOnEdge | 16 GB Apple laptop | Qwen3.6-35B-A3B | Q4_K_M | 21 GB | 17.8-23.5 (mmap: 0.26) | ~340-433 | 81 % hits at 5.9 GB cache | [hardware-planning.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/main/docs/hardware-planning.md) |
| BigMoeOnEdge | 16 GB Apple laptop | Qwen3.8-Flash-Next 125B | - | 62 GB | 14 | - | flash + GPU cache | [README](https://github.com/Helldez/BigMoeOnEdge) |
| flash-moe | M3 Max 48 GB | Qwen3.5-397B-A17B | 4-bit | 209 GB | 4.36 | - | page cache ~71 % hits, 2.41 ms/layer I/O | [README](https://github.com/danveloper/flash-moe) |
| flash-moe | M3 Max 48 GB | Qwen3.5-397B-A17B | 2-bit | 120 GB | 5.74 | - | breaks tool calling | [README](https://github.com/danveloper/flash-moe) |
| Anemll/flash-moe | M5 Max 128 GB | Qwen3.5-397B-A17B | Q3 GGUF | 163 GB | 12.9 | - | 1.3 GB read/token, 27 ms I/O of 77 ms | [README](https://github.com/Anemll/flash-moe) |
| Anemll/flash-moe | M5 Max 128 GB | Qwen3.5-397B-A17B | 4-bit MLX | 209 GB | 9.5 | - | 45 ms I/O/token | [README](https://github.com/Anemll/flash-moe) |
| tayoun/flash-moe | M4 mini 16 GB | Qwen3.5-35B-A3B | 4-bit | - | 11.5 | - | K=6, TTFT 2.5 s | [repo](https://github.com/tayoun/flash-moe) |
| awas-k/flash-moe-M1 | M1 Pro 16 GB | Qwen3.5-35B-A3B | 4-bit | - | 12.22 (K=4) / 8.28 (K=8) | - | ~283 MB/token, 5.1-5.3 GB/s reads | [repo](https://github.com/awas-k/flash-moe-M1) |
| ds4 | M5 Max 128 GB | GLM 5.3 Flash | Q4_K | 177.77 GiB | 11.9 / 14.9 | 121 | auto cache | [SSD_STREAMING.md](https://raw.githubusercontent.com/antirez/ds4/master/docs/SSD_STREAMING.md) |
| ds4 | M5 Max 128 GB | DeepSeek Flash Vision Exp | MXFP4 | 145.26 GiB | 11.9 / 19.3 | 300 | 86.2 GiB cache | [SSD_STREAMING.md](https://raw.githubusercontent.com/antirez/ds4/master/docs/SSD_STREAMING.md) |
| paged-moe | M5 Pro 48 GB | Qwen3-Coder-Next | 6-bit | 65 GB | 21.8 exact / 30.5 speed | 827 | peak ~31.7 GB | [README](https://github.com/noahclark556/paged-moe) |
| paged-moe | M5 Pro 48 GB | Qwen3-235B-A22B | 4-bit | 132 GB | 2.9 exact / 7.0 speed | 307 | speed mode skips cold low-weight experts | [README](https://github.com/noahclark556/paged-moe) |
| paged-moe | M5 Pro 48 GB | GLM-4.7 | 4-bit | 199 GB | 1.4 exact / 5.9 speed | 210 | | [README](https://github.com/noahclark556/paged-moe) |
| moe-stream | M4 16 GB | Qwen3-30B-A3B | 4-bit MLX | 16.0 GB | 19.0 | - | 97.4 % hits at 3072 slots | [README](https://github.com/agastya-choudhary123/moe-stream) |
| moe-stream | M4 16 GB | gpt-oss-120b | 4-bit MLX | 65.8 GB | 2.35 | - | ~1.1 GB/token, SSD cap 3.4 GB/s | [README](https://github.com/agastya-choudhary123/moe-stream) |
| mlx-moe-streaming | M1 Air 8 GB | Qwen3-30B-A3B | 4-bit | - | 3.5-3.8 | - | internal SSD 2.5-3.2 GB/s | [repo](https://github.com/ryohji/mlx-moe-streaming) |
| llama.cpp Metal RFC PoC | M3 Pro 36 GB | Qwen3-30B-A3B | Q6_K | ~27 GiB wired resident | 38.1 resident; 29.1 @80 slots; 22.1 @32; 12 @8 | - | slot pool + LRU + pread + MTLSharedEvent | [#23324](https://github.com/ggml-org/llama.cpp/discussions/23324) |
| llama.cpp Metal RFC PoC | M1 Pro 16 GB | Qwen3-30B-A3B | Q6_K | - | ~13 | - | | [#23324](https://github.com/ggml-org/llama.cpp/discussions/23324) |
| CPU benchmark in RFC | M1 Air 16 GB | Qwen3-30B-A3B | f16 experts | - | 1.43 (0 % hits) -> 3.81 (75 %) -> 4.45 (100 %) | - | pipelined vs sequential I/O | [#23324](https://github.com/ggml-org/llama.cpp/discussions/23324) |
| Hypura | M1 Max 32 GB | Mixtral 8x7B | Q5_K_M | 30.9 GB | 2.2 | - | 99.5 % hits | [repo](https://github.com/t8/hypura) |
| mbolt | M5 Pro (RAM n/r) | Qwen3-Next-80B | - | 33 GB | 9.0 (stock 5.8) | - | co-activation layout | [repo](https://github.com/doramirdor/mbolt) |
| SwiftLM | M1 Ultra 64 GB | Qwen3.5-122B | 4-bit | - | 5.2 | - | qd 24 pread, page cache | [repo](https://github.com/SharpAI/SwiftLM) |
| aiistream | M5 Air 16 GB | Qwen3.6-35B-A3B | 4-bit | - | 15.0 | - | ~1.7 GB MLX memory | [HF forum](https://discuss.huggingface.co/t/running-qwen3-6-35b-a3b-on-a-8-16-gb-mac-at-15-token-s/182775) |
| rustane | M4 Max 128 GB | Kimi-K2 1T | - | - | 1.7 | - | ~187 MB pread/token | [blog](https://themenonlab.blog/blog/kimi-k2-1t-macbook-rustane) |
| iliria | M5 Max 128 GB | GLM-5.2 744B | int4 | ~370 GB | ~1.5 | - | | [README](https://github.com/PhilipJohnBasile/iliria) |
| npanj llama.cpp fork | M5 Pro 64 GB | Qwen3.8-Flash-Next | - | 95.5 GiB | 18-18.6 | ~367 | | [summary](https://prismix.dev/news/ad3aaa720620) |
| mlx-lm PR #1588 | 32 GB Mac | Qwen3.6-35B-A3B | 8-bit | ~33.8 GB experts | 8.09 | - | 12.7 GB peak | [PR #1588](https://github.com/ml-explore/mlx-lm/pull/1588) |

### 3.2 iPhone and Android

| Project | Device / RAM | Model | Quant | Size | tg tok/s | pp tok/s | Notes | Source |
|---|---|---|---|---|---|---|---|---|
| llama.cpp MoE cache + F_NOCACHE | iPhone 17e | Qwen3-30B-A3B | Q4_K_M | ~18.5 GB | 2.63 (off: 1.03) | 50.4 (off: 18.4) | 1.5 GB cache | [PR #34038](https://github.com/ggml-org/llama.cpp/pull/34038) |
| BigMoeOnEdge | iPhone 12 GB | Qwen3.6-35B-A3B | - | ~22 GB | 3.0 / 2.6, later 5.56 | - | 2.3 GiB cache | [benchmarks.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/benchmarks.md) |
| Routide | iPhone 17 Pro Max | Qwen3.6-35B-A3B | 4-bit | - | 2.25 / 3.05 / 3.17 | - | 512 / 576 / 1024 MiB cache | [arXiv 2609.29032](https://arxiv.org/pdf/2609.29032) |
| LLM Hub | iPhone 15 Pro Max 8 GB | LFM2.5-24B-A2B | Q2 | - | 4.20 | 230 | BigMoeOnEdge engine | [blog](https://www.llm-hub.app/blog/flash-streaming-run-26b-moe-models-8gb-phone) |
| BigMoeOnEdge | Android 12 GB, UFS 4.x | Qwen3-30B-A3B | Q4_K_M | 18.5 GB | 3.98-5.23 (mmap: 2.00) | - | 76 % hits, 225 MiB/token | [benchmarks.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/benchmarks.md) |
| BigMoeOnEdge | Android 12 GB | gpt-oss-120b | Q4_K_M | ~60 GB | 1.3 lossless (mmap: 0.09) | - | 2.2 with lossy k=2 | [summary](https://prismix.dev/news/22f477823acb), [benchmarks.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/benchmarks.md) |
| BigMoeOnEdge | Android 12 GB | Gemma-4-26B-A4B | Q4_K_M | 17.0 GB | 2.78-4.09 (mmap: 0.36) | - | 58 % hits | [benchmarks.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/benchmarks.md) |
| PowerInfer-2 | OnePlus 12, 19 GB avail | TurboSparse-Mixtral-47B | INT4 | - | 11.68 | - | neuron-level, 3.5 % miss | [arXiv 2406.06282](https://arxiv.org/abs/2406.06282) |
| PowerInfer-2 | OnePlus 12, 7 GB avail | TurboSparse-Mixtral-47B | INT4 | - | 2.13 | - | 400 MB cache | [arXiv 2406.06282](https://arxiv.org/abs/2406.06282) |
| Cache-Prior | Snapdragon phones 12 / 16 GB | Qwen1.5-MoE-A2.7B | 4 / 8-bit | - | >2x vs LRU (relative only) | - | 30 / 45 of 60 experts cached | [arXiv 2412.00099](https://arxiv.org/html/2412.00099v2) |

### 3.3 NVIDIA / x86 (selected)

| Project | Device | Model | Quant | tg tok/s | pp tok/s | Notes | Source |
|---|---|---|---|---|---|---|---|
| llama.cpp MoE cache | RTX 5090 + EPYC 7742 | Qwen3.8-Flash-Next (93.7 GiB) | Q4_0 | 67.8 (no cache 30.8) | - | 89 % hits | [PR #29887](https://github.com/ggml-org/llama.cpp/pull/29887) |
| llama.cpp MoE cache | RTX 4090 + EPYC 7742 | same | Q4_0 | 40.7 (25.0) | - | 77 % hits | [PR #29887](https://github.com/ggml-org/llama.cpp/pull/29887) |
| llama.cpp PR #25294 (open) | GB10 128 GB | GLM-5.2 (~254 GB) | UD-Q2_K_XL | 2.20 | 5.69 | 79 % hits, O_DIRECT | [PR #25294](https://github.com/ggml-org/llama.cpp/pull/25294) |
| koren1712 fork | RTX 4080 16 GB, 32 GB RAM | GLM-4.5-Air (73.5 GB) | Q4_K_M | 0.75 (mmap 0.43) | - | 4.13 GB/token | [#23324](https://github.com/ggml-org/llama.cpp/discussions/23324) |
| Mixtral-offloading | RTX 3060 | Mixtral-8x7B | HQQ 4/2-bit | 2.28 | - | LRU + spec | [arXiv 2312.17238](https://arxiv.org/html/2312.17238) |
| Mixtral-offloading | T4 | Mixtral-8x7B | HQQ 4/2-bit | 2.09 | - | | [arXiv 2312.17238](https://arxiv.org/html/2312.17238) |
| MoE-Infinity | A5000 24 GB | DeepSeek-V2-Lite | - | 6.5 (155 ms TPOT) | - | | [arXiv 2401.14361](https://arxiv.org/abs/2401.14361) |
| DAOP | A6000 | Mixtral-8x7B | - | 4.52 | - | | [arXiv 2501.10375](https://arxiv.org/abs/2501.10375) |
| KTransformers | 4090D + 2x Xeon 6454S, 1 TB | DeepSeek-V3 | Q4_K_M | 13.69 | 97.32 | 6 experts; all in DRAM | [tutorial](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/DeepseekR1_V3_tutorial.md) |
| BigMoeOnEdge | Windows laptop 16 GB, NVMe | Qwen3.6-35B | - | 7.3 | - | overlap + lossy dropping | [benchmarks.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/benchmarks.md) |
| CPU mmap only | Ryzen 5600G 16 GB | GLM-5.1 (176 GB) | IQ1_M | 0.05 | 0.21 | worst case | [HF forum](https://discuss.huggingface.co/t/i-ran-glm-5-1-754b-176gb-gguf-on-a-16gb-ram-apu-machine-heres-what-happened/176096) |

(MoE-Infinity's 6.5 tok/s is 1000/155 **(estimate from TPOT)**.)

---

## 4. Techniques catalogue

### 4.1 Caching

| Technique | Notes | Used by |
|---|---|---|
| Per-layer LRU slots | simplest; each layer gets N slots | Mixtral-offloading, llama.cpp Metal RFC, mlx-lm #1588, Routide, expert-sniper |
| Global byte-budgeted cache (all layers share) | lets hot layers take more | ds4, BigMoeOnEdge, paged-moe, llama.cpp MoE cache |
| LFU / decayed frequency instead of LRU | with a single cache shared across layers, the access pattern is cyclic over layers, so plain LRU evicts just before reuse | moe-stream (LFU), BigMoeOnEdge (decayed-frequency option), paged-moe ("second chance"), MoE-Infinity (priority scores), FlashMoE (learned) |
| Scan resistance for prefill | stop one prefill sweep from flushing the decode working set | paged-moe, genie (epoch-pinned), BigMoeOnEdge (promote by last use in batch), ik_llama.cpp ClassLRU |
| OS page cache as the cache | no app cache, `pread` without F_NOCACHE; the kernel keeps hot experts | flash-moe (+38 % vs its own LRU), SwiftLM |
| Pinned / wired cache | `mlock` or Metal residency to avoid compression / reclaim | BigMoeOnEdge, llama.cpp `--pin-hot-experts` (#26414) |
| Purgeable / discardable cache entries | cold entries offered to the kernel, reclaimed without swap | BigMoeOnEdge (`vm_purgable_control` on Darwin, `MADV_FREE` on Linux) |
| Early layers favoured | prefetch helps them least | MoE-Infinity, Fate ("shallow-favoring") |
| Learned eviction | MLP on recency/frequency trained from Belady labels | FlashMoE |
| Speculative entries enter at the cold end | wrong guesses evicted first | BigMoeOnEdge |

Measured hit-rate references: Qwen3-30B-A3B 53 % at 2 GB / 76 % at 4 GB of cache (phone, BigMoeOnEdge); 68.7-97.4 % at
1536-3072 slots (moe-stream, M4); flash-moe page cache 71 % for a 397B model with 35 GB; LRU per-layer for Mixtral 8 experts with 4
cached: 60 % (Cache-Prior paper, 40 % miss).

### 4.2 Prediction and prefetch

| Technique | Notes | Used by |
|---|---|---|
| Next-layer gate on current hidden state (training-free) | residual stream changes slowly; reported recall 85-88 % for Qwen3-30B (moe-stream) | Mixtral-offloading (paper), ds4, paged-moe (several layers), BigMoeOnEdge, moe-stream, aiistream (+72.6 %), Fate, HOBBIT, AdapMoE, DAOP |
| Learned predictors | small MLP / transformer / LSTM | ProMoE (84.7 %), MoE-Beyond, SiDA-MoE, DuoServe-MoE, EdgeMoE |
| Trajectory / request-similarity tables | match current routing history to stored ones | MoE-Infinity (EAM), fMoE / FineMoE, ExpertFlow |
| Architectural pre-gating | requires fine-tuning or a model designed for it | Pre-gated MoE, Read-ME |
| Co-activation-based prefetch | experts that fire together | Hypura, mbolt (layout) |
| Measure, keep only if faster | prediction can hurt | paged-moe governor; negative results: flash-moe (temporal -18 %, early routing -38 %), iliria (lookahead -7 %), Routide (no gain) |
| Limit prefetch to experts that will actually be read | uncapped prefetch tripled flash traffic and halved tok/s when combined with lossy dropping | BigMoeOnEdge (`router_predict.cpp` comment: 78 -> 244 MB/token) |

### 4.3 I/O

| Technique | Notes | Used by |
|---|---|---|
| Explicit `pread`/`preadv` instead of mmap faults | mmap faults are 16 KiB (Apple page) one at a time and serialized; 5x faster on Mac in llama.cpp, 5x in flash-moe, 0.26 -> 7.4 tok/s in BigMoeOnEdge | all fast Mac engines |
| Uncached reads (`F_NOCACHE` on Darwin, `O_DIRECT` on Linux/Android) | avoid double-buffering in page cache and page-cache pressure; but loses the "free" page cache: mixed results on Mac (+46 % rustane, +3 % flash-moe 2-bit, required in llama.cpp direct I/O) | llama.cpp MoE cache, BigMoeOnEdge, paged-moe, moe-stream, Hypura, genie fallback |
| Many parallel readers / queue depth | Apple NVMe needs concurrency; LLM in a Flash used 32 threads; SwiftLM qd 24; llama.cpp 8 threads; BigMoeOnEdge picks the smallest lane count within 5 % of peak | |
| Big contiguous reads | repack so each expert (gate+up+down) is one page-aligned blob; LLM in a Flash: >= 32 KiB chunks; mbolt: 450 KB -> 1.5 MB average read gave 5.8 -> 9.0 tok/s; mlx-lm #1438: +32 % from contiguous expert side file | moe-stream `repack.py`, ryohji, Mixtral-offloading, PowerInfer-2 bundles, flash-moe |
| Split one expert read into page-aligned chunks across threads | `--cache-io-split` | Anemll/flash-moe (from rustane) |
| Read directly into GPU-visible slots | unified memory: `pread` into an `MTLBuffer`'s contents, no staging copy | moe-stream, paged-moe, llama.cpp Metal RFC |
| `MTLIOCommandQueue` | GPU-timeline file loads, sync by `MTLSharedEvent`; 1.21-1.94x vs pread reported | genie, undertow, smol-metal |
| Readahead hints for predicted experts | `F_RDADVISE` / macOS readahead | ds4 (used), flash-moe (0 %) |
| Per-expert completion signalling | compute each expert as soon as its bytes land | ds4, BigMoeOnEdge `--overlap`, genie (waves) |
| Avoid DMA during GPU-bound phases | flash-moe measured SSD DMA slowing GPU kernels on the shared memory controller and chose a serial schedule | flash-moe |
| Single I/O core on phones | UFS has one command queue; multi-core I/O loses up to 40 % | PowerInfer-2 |

### 4.4 Quantization and lossy shortcuts

| Technique | Used by |
|---|---|
| Lower bits for experts than attention (fewer bytes per miss) | Mixtral-offloading (HQQ 2/3-bit experts), flash-moe 2-bit (but breaks tool calling), Anemll Q3 |
| Per-expert / per-miss precision: cold or unimportant experts loaded at INT2/INT4 | HOBBIT, EdgeMoE, D2MoE, SliceMoE (bit slices), FloE |
| Drop low-weight missed experts (top-k override / threshold) | BigMoeOnEdge cache-aware dropping and `--n-expert-used`, paged-moe speed mode, ik_llama.cpp SER, AdapMoE adaptive gating |
| Bias routing toward cached experts | Cache-Prior (Qualcomm), ExpertFlow 2025 cache-aware routing |
| Substitute a cached "buddy" expert | SMoE, BuddyMoE, SwapMoE |
| Compression of experts on SSD (LZ4) | flash-moe: -13 % (decompression cost > I/O saved) |

### 4.5 Scheduling / compute placement

| Technique | Used by |
|---|---|
| Compute missed expert on CPU instead of moving weights | Fiddler, DAOP, llama.cpp `--moe-cache-cpu-share`, KTransformers, HybriMoE |
| Defer some experts' outputs one layer to overlap CPU and GPU | KTransformers Expert Deferral |
| Layer-sequential double-buffered prefill with large ubatches | ds4, BigMoeOnEdge, PowerInfer-2, llama.cpp (upload per ubatch) |
| Separate prefill device / arena | BigMoeOnEdge (`prefill_device`) |
| Static hot-expert placement from profiling | Fiddler, DAOP, llama.cpp `-ot` patterns, PowerInfer hot/cold neurons |

---

## 5. Mac-specific findings

1. **mmap + Metal does not stream.** Metal wires a buffer before a command buffer uses it, and residency is per buffer,
   not per touched page. In MLX's mmap experiment a one-expert `gather_qmm` (3 MB logical) faulted the whole 1.2 GB
   stacked expert tensor; touched buffers beyond `max_recommended_working_set_size` failed with OOM mid-pass at ~112 GB on
   a 128 GB machine ([MLX PR #4249](https://github.com/ml-explore/mlx/pull/4249)). llama.cpp maps the whole GGUF to Metal
   zero-copy and keeps it resident ([ggml-metal-device.m](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/ggml-metal-device.m)),
   so oversize models OOM or swap ([#29465](https://github.com/ggml-org/llama.cpp/issues/29465),
   [#19825](https://github.com/ggml-org/llama.cpp/issues/19825)). Measured mmap baselines on oversize MoE are 1.9-2 tok/s
   for Qwen3.6-35B on 16-36 GB Macs ([PR #34226](https://github.com/ggml-org/llama.cpp/pull/34226)) and 0.26 tok/s in
   BigMoeOnEdge's 16 GB run. Therefore expert tensors must be **slot pools** (small buffers the engine fills), not views
   into a mapped file.
2. **Wired memory limit.** GPU-usable memory is capped by `recommendedMaxWorkingSetSize` (default about 75 % of RAM,
   adjustable with `sysctl iogpu.wired_limit_mb`, reset at reboot); llama.cpp reports this as device total
   ([ggml-metal-device.m](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/ggml-metal-device.m)); MLX
   exposes `mx.set_wired_limit` (errors above the system limit). Asking to pin 98 % of the lockable total dropped
   BigMoeOnEdge to 7.4-14.6 tok/s vs 23.1-23.5 at 95 %
   ([hardware-planning.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/main/docs/hardware-planning.md)).
   The "about 75 %" default is community-reported; we did not find an Apple document stating it.
3. **Buffer size limit.** `maxBufferLength` is device-dependent and only queryable at runtime; llama.cpp splits mapped
   regions into overlapping views so every tensor fits in one view
   ([ggml-metal-device.m](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/ggml-metal-device.m)).
   `newBufferWithBytesNoCopy` requires page-aligned pointer and length (16 KiB pages on Apple Silicon); safetensors offsets
   are not aligned, so files must be repacked before mapping or reading into slots
   ([MLX PR #4249](https://github.com/ml-explore/mlx/pull/4249)).
4. **Memory compressor and Darwin `madvise`.** `MADV_DONTNEED` on anonymous memory frees nothing on Darwin, so an
   "evicted" cache keeps growing and the kernel compresses it, live cache included; BigMoeOnEdge remaps zero-fill pages over
   evicted ranges and uses purgeable VM objects for discardable entries (`core/src/io/pio_vm.cpp`, source comments with
   measurements). Over-sized caches collapse throughput on every Mac engine that tried (expert-sniper 0.21 tok/s; npanj fork
   3.7 tok/s with a 38 GiB cache; mlx-lm #1438 GLM-5.2 best at a 30-35 GB cache and collapsing at 60-75 GB per our
   research pass). The page cache is part of the budget when the engine relies on it.
5. **SSD bandwidth.** Apple: M1 Max >6 GiB/s for a 1 GiB uncached sequential read; random reads need >= 32 KiB chunks and
   many threads ([LLM in a Flash §2.2](https://arxiv.org/html/2312.11514)). Engine-reported: M1 Pro F_NOCACHE single stream
   5.14-5.34 GB/s ([awas-k](https://github.com/awas-k/flash-moe-M1)); M4 base 3.4 GB/s ceiling
   ([moe-stream](https://github.com/agastya-choudhary123/moe-stream)); M1 Air 8 GB 2.5-3.2 GB/s at 1-4 MB random reads
   ([ryohji](https://github.com/ryohji/mlx-moe-streaming)); a 16 GB laptop: 850 MiB/s through the mapping vs 2843 MiB/s for one
   lane of expert-slice reads ([hardware-planning.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/main/docs/hardware-planning.md)).
   Base-storage Macs with fewer NAND packages are slower (forum reports only). flash-moe's 17.5 GB/s figure is disputed
   (section 2.1).
6. **Page cache vs F_NOCACHE is workload-dependent on Mac.** Relying on the unified page cache gave flash-moe +38 % and
   SwiftLM a win, because the page cache is a large free LRU; F_NOCACHE gave rustane +46 % and was required for llama.cpp's
   5x gain. The difference is likely whether an explicit cache exists (double caching) and how much RAM is left
   **(our interpretation)**. F_NOCACHE is a hint on the descriptor, not an I/O mode, and has no alignment contract
   (BigMoeOnEdge `pio_file.cpp` comment); macOS cannot drop a file's cache on demand, which complicates cold measurements.
7. **SSD DMA vs GPU.** flash-moe reports that background SSD DMA slowed GPU kernels (shared memory controller) and found a
   serial GPU -> read -> GPU schedule best; other engines (ds4, paged-moe, BigMoeOnEdge, genie) do overlap successfully.
   Unresolved; it likely depends on how bandwidth-bound the overlapped kernels are **(our interpretation)**.
8. **MTLIOCommandQueue** (WWDC22 "Load resources faster with Metal 3",
   [video](https://developer.apple.com/videos/play/wwdc2022/10104/)) loads file ranges into buffers on the GPU timeline,
   synchronized by `MTLSharedEvent`; only genie reports a comparison against `pread` (1.21-1.94x, M5 Max).
9. **CPU vs GPU for batch-1 experts on unified memory.** BigMoeOnEdge measured on a 16 GB laptop: 1-token-wide expert
   matmul bandwidth CPU 109 GiB/s vs GPU 64-71 GiB/s, but at 128 wide GPU 1512-1558 vs CPU 198 (prefill)
   ([hardware-planning.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/main/docs/hardware-planning.md)).
   On a Mac the "compute misses on CPU" idea (Fiddler) is not about avoiding a transfer (memory is shared) but about
   avoiding GPU synchronization: awas-k measured 65 % of layer time in GPU sync.

---

## 6. Algorithms from other devices worth transferring to Apple Silicon

- **Bundled, contiguous expert layout** (PowerInfer-2 Gate-Up-Down bundles, LLM in a Flash row-column bundling, moe-stream
  repack, mbolt co-activation layout): one read per expert, page-aligned, ideally >= 1 MB.
- **Next-layer gate on current hidden state** (Mixtral-offloading, Fate, HOBBIT): training-free, ~85 % recall; but gate it
  with a measured on/off governor (paged-moe) since several Mac engines measured losses.
- **Cache-aware routing bias** (Cache-Prior, [arXiv 2412.00099](https://arxiv.org/html/2412.00099v2)): halves miss rate at
  ~0.5 % perplexity cost; lossy, so opt-in.
- **Mixed precision on miss** (HOBBIT, SliceMoE): read a low-bit slice for low-weight missed experts.
- **CPU computes misses** (Fiddler, DAOP, llama.cpp cpu-share): on Mac, mainly to avoid GPU round trips for single misses.
- **Expert Deferral** (KTransformers): add some experts' outputs one layer late to hide their latency; small accuracy cost.
- **Learned eviction from Belady labels** (FlashMoE) and request-similarity tables (MoE-Infinity, fMoE): modest gains
  (+7 % decode on Qwen3-30B-A3B for FlashMoE).
- **Single I/O thread when the device has one queue** (PowerInfer-2 for UFS) vs many queues on NVMe: measure the
  rate(size, lanes) curve per device as BigMoeOnEdge does.
- **Replay-based tuning** (llama.cpp `moe-cache-tune.py`, BigMoeOnEdge `routing.h`): record routing traces once, replay
  through the cache model to pick sizes instead of sweeping live.

---

## 7. Open questions and what an Apple Silicon implementation would need

Requirements (synthesized from the systems above):

1. **Offline repack**: per layer, each expert's gate/up/down quantized blocks contiguous and 16 KiB aligned in one file,
   plus an index (layer, expert) -> (offset, length). Keep dense weights in a separate resident file.
2. **Resident part** loaded normally (and wired); expert tensors replaced by per-layer or global **slot pools** in
   `MTLBuffer`s, with the MoE kernel taking a slot-index indirection (as `MUL_MAT_ID` / `gather_qmm` already do).
3. **Router readback**: CPU must see top-K ids per layer, which forces a GPU->CPU sync per layer in decode (flash-moe CMD2
   then CPU top-K; llama.cpp RFC interceptor kernel + `MTLSharedEvent`). Minimizing this sync cost is a first-order item
   (65 % of layer time was GPU sync on M1 Pro, [awas-k](https://github.com/awas-k/flash-moe-M1)).
4. **Reader**: a pool of 8-32 threads doing `pread` with `F_NOCACHE` into slot memory (or an `MTLIOCommandQueue` path),
   with per-expert completion flags so compute can start on arrived experts; demand reads always ahead of speculative ones.
5. **Cache**: global byte budget, frequency-aware or scan-resistant policy (not plain LRU when shared across layers),
   speculative entries at the cold end, budget sized from `recommendedMaxWorkingSetSize`, free RAM and page-cache needs, with
   a brake when the compressor starts taking pages; never below one token's working set.
6. **Prefill path**: layer-sequential double-buffered whole-layer reads (or only experts used by the ubatch), large ubatch,
   cache warmed from the prompt tail.
7. **Prediction** optional and measured.
8. **Exactness**: lossless by default (same routed experts, same math); any dropping, substitution or routing bias opt-in.

Open questions:

- Is overlapping SSD DMA with Metal kernels a net loss on some chips (flash-moe) or a win (ds4, paged-moe, BigMoeOnEdge)?
  Needs a controlled measurement per chip generation.
- `pread` vs `MTLIOCommandQueue`: only one project measured it (genie, M5 Max).
- Real random-read bandwidth vs read size and queue depth per chip (M1-M5, base vs Pro/Max, small-SSD configurations):
  no controlled public table was found; numbers above are engine-side.
- Page cache vs F_NOCACHE vs own cache: contradictory results; depends on free memory and double caching.
- How much the per-layer GPU->CPU router sync costs on each chip, and whether a GPU-side cache lookup (no CPU round trip,
  misses handled by a later wave) is better.
- Prefill: at which prompt length does whole-layer streaming beat per-expert reads; how large a ubatch the memory budget
  allows.
- Energy: SSD reads cost several times DRAM per byte ([arXiv 2508.06978](https://arxiv.org/html/2508.06978v1)); relevant on
  laptops and phones.
- iPhone: per-app memory limits and jetsam behaviour with a pinned cache; only a few reports exist (llama.cpp #34038,
  BigMoeOnEdge, Routide).

---

## Items not verified

- Several Mac numbers were collected by a research pass reading READMEs and PRs and were not re-opened for this write-up:
  tayoun, awas-k details, ryohji, SwiftLM, expert-sniper, Hypura, mbolt, rustane, npanj fork (secondary summary site),
  tarekziade, mlx-lm issue #1438, genie's per-residency breakdown, iliria's ENGINE_GUIDE details, the flash-moe write-up
  numbers from `paper/flash_moe.tex`. The rows directly re-checked are llama.cpp PRs #34226 / #34038 / #29887 /
  docs/moe-cache.md, discussion #23324, BigMoeOnEdge docs and source, flash-moe README, Anemll/flash-moe README, ds4
  SSD_STREAMING.md, paged-moe README, moe-stream README, MLX PR #4249, mlx-lm PR #1588.
- No primary-source tok/s found for stock llama.cpp (mmap) running DeepSeek-R1/V3, Qwen3-235B, Kimi K2 or Mixtral on a
  Mac with less RAM than the model; the Unsloth R1 blog was not reachable (HTTP 403).
- Absolute tok/s for Fiddler v3, HOBBIT, ProMoE, HybriMoE, fMoE are in figures only.
- Official code for LLM in a Flash and the PowerInfer-2 phone engine is not public.
- An Apple document for the ~75 % default `recommendedMaxWorkingSetSize`, per-chip `maxBufferLength`, and a claimed
  F_NOCACHE 1 MB threshold (paged-moe README) were not confirmed.
