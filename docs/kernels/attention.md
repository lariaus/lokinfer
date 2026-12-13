# Attention kernels

> **Before any kernel work, read [how-to-optimize-kernels.txt](../how-to-optimize-kernels.txt)** (the user's kernel optimization checklist).

> Profiling tools: `tools/prof-lokinfer` (Rust) is the profiler; `tools/prof-lokinfer-legacy` is the Python tool it replaced (the same commands and run format, kept as the reference of the parity tests); see [docs/profiling.md](../profiling.md) "Two profilers".

Kernel docs: [convolution](convolution.md) · [gemm](gemm.md) · [elementwise](elementwise.md) ·
[reductions](reductions.md) · **attention**

Every scaled-dot-product attention in lokinfer, CPU and GPU: full (non-causal) attention for Kokoro's ALBERT,
causal prefill for GPT-2, and decode / chunked attention over persistent KV caches with the cache writes. All f32,
row-major. The QKV and output projections around them are GEMMs ([gemm.md](gemm.md)); the add + bias + LayerNorm
after them is in [reductions.md](reductions.md).

Devices: **Mac** = M2 Max (30-core GPU), **iPhone** = iPhone 18 Pro Max ([baselines.md](../baselines.md)).

Sources: `kernels/cpu/kokoro_misc.cpp` (prefill / full attention), `kernels/cpu/decode.cpp` (KV caches),
`kernels/gpu/kokoro_tok.metal` (all GPU attention), `kernels/gpu/kokoro_lc.cpp` and `kernels/gpu/transformer_gpu.cpp`
(dispatch). Python defs: `python/lokinfer/ops/{kokoro,kokoro_gpu,transformer}.py`. Models: `models/gpt2.py`,
`models/kokoro/model.py`.

## 1. Overview

Common input: the **fused QKV projection** `qkv [T, 3D]` (`q | k | v`, D = heads × head_dim), so no split / transpose
kernels exist. On the CPU the QKV GEMM has the bias fused, so `qkv` arrives biased; on the GPU the QKV GEMM is a
plain MPS GEMM and the attention kernels add the q / k / v biases on read (`bias [3D]` operand). Scale is
1/√head_dim. Output `[T, D]`, heads interleaved like the input.

| registered name | device | kernel | inputs | mask | used by | constraints / selection |
|---|---|---|---|---|---|---|
| `attention_f32_cpu` | CPU | `attention_f32` | separate q, k, v `[T, D]` | none | kernel tests only | – |
| `attention_qkv_f32_cpu` | CPU | `attention_qkv_f32` | qkv (biased) | none | Kokoro ALBERT (CPU build) | heads on the pool when T²·hd·heads ≥ 2²¹ |
| `attention_qkv_causal_f32_cpu` | CPU | same, causal | qkv | causal | GPT-2 CPU `cpu="basic"`, or `cattn=None` | same |
| `attention_qkv_causal_blk_f32_cpu` | CPU | `attention_qkv_causal_blk_f32` | qkv | causal, key-trimmed | GPT-2 CPU prefill (default `cattn=(128, 0)`) | attrs `qb` (query block, clamped to 1..256; Python default 64, GPT-2 passes 128), `mode` 0 = pool, 1 = sequential |
| `attention_qkv_f32_gpu`, `attention_qkv_causal_f32_gpu` | GPU | `lk_attention_qkv_flash` | qkv + bias | none / causal | GPT-2 GPU `attn="flash"`; kernel tests | head_dim 64; one 128-thread threadgroup per (32-query block, head); Python def also checks T ≤ 1024 |
| `attention_qkv_sg_f32_gpu`, `attention_qkv_sg_causal_f32_gpu` | GPU | `lk_attention_qkv_sg{2,4,8}` | qkv + bias | none / causal | Kokoro ALBERT GPU (non-causal), GPT-2 GPU prefill (default `attn="sg"`, causal), `build_generate` prefill at pos 0 | head_dim 64; `nsg` ∈ {2, 4, 8} simdgroups (8 queries each) per threadgroup, default 4 |
| `kv_write_f32_cpu` | CPU | memcpy | caches `[P, D]` (inout), qkv `[1, 3D]`, pos `i64[1]` | – | GPT-2 CPU `build_decode` | pos < P |
| `attention_decode_f32_cpu` | CPU | NEON | qkv `[1, 3D]`, caches, pos | rows 0..pos | GPT-2 CPU `build_decode` | heads on the pool when (pos+1)·D ≥ 16 384 |
| `kv_write_rows_f32_cpu` | CPU | memcpy | caches (inout), qkv `[T, 3D]`, pos | – | GPT-2 CPU `build_generate` | pos + T ≤ P |
| `attention_cache_f32_cpu` | CPU | 2 sgemm + vDSP softmax per head | qkv `[T, 3D]`, caches, pos | query i: rows 0..pos+i | GPT-2 CPU `build_generate` | heads on the pool when T·(pos+T)·hd·heads ≥ 2²¹ |
| `kv_write_f32_gpu` | GPU | `lk_kv_write` | caches (inout), qkv, pos, bias | – | GPT-2 GPU `build_decode(attn="old")` | adds k / v bias |
| `attention_decode_f32_gpu` | GPU | `lk_attention_decode` | qkv, caches, pos, bias | rows 0..pos | GPT-2 GPU `build_decode(attn="old")` | head_dim 64, cap ≤ 1024 |
| `attention_decode_kvw_f32_gpu` | GPU | `lk_attention_decode_kvw` | qkv, caches (inout), pos, bias | rows 0..pos | GPT-2 GPU `build_decode` (default `attn="kvw"`), `build_generate` T = 1 | head_dim 64, cap ≤ 1024; fuses the cache write |
| `kv_write_rows_f32_gpu` | GPU | `lk_kv_write_rows` | caches (inout), qkv `[T, 3D]`, pos, bias | – | `build_generate` T > 1 | adds k / v bias |
| `attention_cache_f32_gpu` | GPU | `lk_attention_cache_flash` | qkv, caches, pos, bias | query i: rows 0..pos+i | `build_generate` T > 1 with pos > 0, and `kernels="old"` | head_dim 64 |
| `attention_gen_f32_gpu` | GPU | dispatcher | qkv, caches (inout), pos, bias | causal over cache | GPT-2 GPU `build_generate` (default `kernels="auto"`) | per call: T = 1 → `attention_decode_kvw`; T > 1 → `kv_write_rows`, then `attention_qkv_sg_causal` (nsg 4) if pos = 0 else `attention_cache` |

`lk_attention_qkv` (one 128-thread threadgroup per (query, head), all scores in threadgroup memory, T ≤ 1024) was
removed from `kokoro_tok.metal` (2026-11-02; nothing dispatched it): `attention_qkv_f32_gpu` runs the flash kernel.

## 2. How each works

### CPU full / causal attention (`kokoro_misc.cpp`)

`attention_qkv_f32` (and `attention_f32` on separate q, k, v): per head, `S = scale · Q_h K_hᵀ` (`detail::sgemm` with
`CblasTrans` on the strided qkv view, ld = 3D), a vectorized row softmax (`vDSP_maxv`, `vDSP_vsadd`, `vvexpf`,
`vDSP_sve`, `vDSP_vsmul`; causal rows only over their prefix and zero-filled after it), then `O_h = S V_h`. Heads are
independent: one per pool task with single-threaded BLAS each (`parallelForSt`) once T²·hd·heads ≥ 2²¹, else
sequential.

`attention_qkv_causal_blk_f32` (GPT-2 prefill): work items (head, query block of `qb` rows), largest (last) blocks
first. Each item computes scores only against keys `0 .. i1` (the block's causal extent: half the T×T work), a NEON
softmax (`exp4`, two accumulators) that returns 1/sum instead of scaling the row, the `P V` GEMM, then the 1/sum
scale applied to the 64-wide output rows. Mode 0 runs items on the pool (single-threaded BLAS each), mode 1
sequentially.

### CPU decode and chunked attention (`decode.cpp`)

- `kv_write` / `kv_write_rows`: copy k and v rows of `qkv` (biases already added by the CPU QKV GEMM) into cache rows
  `pos .. pos+T-1`, in place (`inout` operands); the position is a runtime `i64[1]` input and is range-checked (the
  kernel sets `ctx.error` if it is out of the cache).
- `attention_decode`: one query, plain NEON, one head per pool task (sequential while (pos+1)·D < 16 384): scores
  `K_h q_h` with 4 accumulators of 4 lanes (hd % 16 = 0), max, NEON `exp4` with the sum, then `out_h = Σ p_r V_h[r]`
  with 16 vector accumulators for hd = 64.
- `attention_cache`: T queries at positions `pos0 + i`; per head one sgemm for `Q Kᵀ` over the `n = pos0 + T` visible
  cache rows, vDSP softmax over each row's visible prefix (zero after it), one sgemm for `P V`.

### GPU flash attention, scalar (`lk_attention_qkv_flash`, `lk_attention_cache_flash`)

One threadgroup (128 threads) per (32-query block, head). Each 32-key K/V tile is loaded into threadgroup memory once
(biases added; rows padded to 65 floats) and reused by the 32 queries. 4 threads per query split the 64 dims (16
each), partial dots reduced with two `simd_shuffle_xor`; online softmax per query (running max `m`, sum `l`,
accumulator rescaled by `exp(m - m_new)`). Causal: the block stops at its last query's key, the diagonal tile is
masked. `lk_attention_cache_flash` is the same scheme reading K/V from the cache (`kmax = pos0 + min(T, block end)`,
mask `j ≤ pos0 + i`); only q gets its bias on read since the cache rows are already biased.

### GPU flash attention on simdgroup matrices (`lk_attention_qkv_sg{NSG}`)

One threadgroup of NSG simdgroups per (8·NSG-query block, head); simdgroup s owns query rows 8s..8s+7 and keeps its
Q fragments (8 × `simdgroup_float8x8`, bias and `scale · log2 e` applied) in registers. Per 32-key tile, K and V go
through threadgroup memory as float4 loads (shared by the simdgroups, row stride 68). `S = Q Kᵀ` with 4 independent
accumulators (8 MMAs each, K loaded transposed), online softmax in the exp2 domain directly on the fragment elements
(each lane holds 2 adjacent columns of one row; a row lives on lanes {x, x^1, x^8, x^9}, so row max is two
`simd_shuffle_xor`), `O = diag(corr) O + P V` with 8 independent accumulators; row sums stay per lane until the end.
Biases: k's is dropped (q·b_k is constant over keys, softmax-invariant), v's is added to the output (weights sum
to 1). Causal grids run the longest (last) query blocks first; a simdgroup skips tiles past its own rows but still
helps load them. Every loop is fully unrolled (`clang loop unroll(full)`); results are f32 (Apple GPUs have no TF32)
up to summation order.

### GPU decode attention (`lk_attention_decode`, `lk_attention_decode_kvw`)

- `lk_attention_decode` (+ separate `lk_kv_write`): one 128-thread threadgroup per head, scores for all cache rows in
  threadgroup memory (cap ≤ 1024), max / sum by SIMD reductions, then `Σ p_j v_j` split over (dim, key half).
- `lk_attention_decode_kvw` (fused): one 1024-thread threadgroup (32 simdgroups) per head. Lane = 2 dims (float2,
  coalesced 256-byte row reads); simdgroup sg takes keys sg, sg+32, … with 4 keys per iteration (`UN = 4`); dots by
  `simd_sum`. This step's own k / v come from the qkv row (+ bias) and are written to cache row `pos` by simdgroup 0
  of the same threadgroup, so the write and the read need no barrier between kernels. Pass 1: scores to threadgroup
  memory + per-simdgroup max; pass 2: `p = exp2(s - max)` and `p·v` partial sums per simdgroup, combined through
  threadgroup memory.

### Persistent KV caches and `build_generate`

`lk.persistent_buffer(f32, [1024, 768], device)` per layer for K and V (GPT-2: 12 layers × 2): model-lifetime state,
never freed or planned into the arena, written in place by `inout` kernels ([python-api.md](../python-api.md),
[compiler.md](../compiler.md)). `build_decode` runs one token per call (`kv_write` + `attention_decode`, or the fused
`attention_decode_kvw`). `build_generate` compiles one graph with symbolic T so prefill and decode share the caches;
on the GPU `attention_gen_f32_gpu` prepares its four delegates and picks per call: T = 1 → the fused decode kernel;
T > 1 → `kv_write_rows`, then, if the chunk starts at position 0 (pos is a graph input, readable at encode time), the
simdgroup-matrix kernel over qkv itself (the chunk only attends to its own rows), else the cache-tile flash kernel.
The CPU `build_generate` path always uses `kv_write_rows` + `attention_cache`.

### Kokoro ALBERT

12 layers sharing one set of weights, 12 heads × 64, non-causal, T = tokens + 2 (≤ 512). CPU build: fused QKV GEMM with
bias (`gemm_bias_f32_cpu_accelerate`) → `attention_qkv_f32_cpu`. GPU build (`albert_gpu`): fused QKV MPS GEMM →
`attention_qkv_sg_f32_gpu` (nsg 4) with the biases folded into the reads; the CPU TextEncoder overlaps it through async
commit ([kokoro.md](../models/kokoro.md)).

### Qwen3-ASR f16 attention (`attention_gqa_opt_f16_gpu`, `attention_window_qkv_opt_f16_gpu`) [2026-11-05 .. 11-10]

Causal GQA (16 q heads / 8 kv heads x 128) over the caller's KV cache, and the encoder's windowed attention.
- **Prefill (T > 1), Mac and other GPUs**: `lko_flash` (`f16_fused.metal`), simdgroup-matrix flash attention, 8 query
  rows per simdgroup, 4 simdgroups per threadgroup, 32-key K / V tiles staged in threadgroup memory, online softmax in
  the exp2 domain, float P against half V. ~4.9 TF/s on the M2 Max (GEMMs 7.9); counters: ALU limiter 74 %,
  occupancy 12 % (register-bound). Tried and not faster (each measured in-model): Q as half fragments, 2 row blocks
  per simdgroup (spills), MLX-style phased 64-key tiles, head-dim split (`f16.attn_hd_split`, opt-in), both q heads of
  a kv head per threadgroup (`f16.attn_gqa_pair`, opt-in: Mac +1.3 %, iPhone +2.7 %), K stored transposed (neutral).
- **`lko_flash2` variants (2026-11-11, `f16.attn_flash2`; Mac: past 2048 keys)**: MLX `steel_attention`'s register / ALU savings
  (docs/impl-notes/mlx-attention-vs-lokinfer.md) as template knobs: key tile BK 8 / 16 / 32, Q staged in threadgroup
  memory (`_q1`), `simdgroup_barrier` fences around fragment loads (`_f1`); always: loader offsets computed once,
  bounds checks on the tail tile only, `-FLT_MAX` init without per-element selects, `fast::exp2`,
  `max_total_threads_per_threadgroup(128)`. The setting takes a variant, `off`, or a rule on `keys` (pos + T). Mac,
  attention alone: 16-key tiles −4 to −11 % at long context (T = 2048 at pos 2048..13570, T = 3900 at pos 0), mixed
  within +-5 % on short prompts; whole model prefill 10 / 30 / 300 s within +-1 % (attention is a small share below
  2048 keys). Mac tuned setting (models/qwen3_asr/runtime_options.json) `keys<=2048:off; *:bk16_q0_f0`: prefill
  1200 s (chunks at growing positions), alternating processes, 4 pairs: −0.3 / −4.7 / −4.8 / −3.8 %.
- **Prefill on Apple10+ GPUs (the iPhone)**: `lk_f16t_attn_gqa_nax_hd{64,128}` (`f16_tensor.metal`, default there,
  `f16.attn_tensor`): Metal 4 `matmul2d` on the neural accelerators in MLX's `_nax` fragment layout, 16 query rows per
  simdgroup, S = Q K^T and O += P V as tensor ops, softmax in registers, K / V fragments straight from device memory
  (no threadgroup memory, no barriers). P is rounded to half before P V (at most 2^-11 max|v| more error per output;
  tests carry that term). iPhone prefill 300 s 900 -> 827 ms (A/B), 30 s −1.8 %. Not valid on the M2 (other layout).
  2026-11-14 (I4.60d): full blocks (inside the causal range) load K / V with unguarded vector loads (`lkt_fload`;
  edge blocks keep `lkt_fload_safe`): prefill 111 / 300 s −3.4 / −2.4 %. Opt-in `f16.attn_tensor_gqa2`
  (`lk_f16t_attn_gqa2_nax_hd*`, template G = 2): both q heads of a kv head in one simdgroup, each K / V fragment loaded
  once for both (A/B pending).
- **Encoder windows on Apple10+**: `lk_f16t_attn_window_nax_hd{64,128}` (same structure over the packed qkv rows,
  non-causal within the window; `f16.attn_tensor_window`, default there): iPhone enc 30 / 300 s −2.9 / −2.5 %.
- **Decode (T = 1)**: key-split attention (`lk_f16o_attn_decode_hd*_g{1,2}`: G q heads of one kv head per
  threadgroup share every K / V row) + `lk_f16o_attn_combine`. Split count: auto, ceil(n / 128) splits up to 16
  (default 2026-11-10; vs 256 keys per split: Mac C = 480 / 4096 / 8192 / 15600 −0.7 / 0 / −2.7 / −5.3 %, iPhone
  −0.1 / −0.4 %). The partials are the op's scratch result (compiler-planned). C = 15600 on the Mac: 289 GB/s (77 % of
  SOL), 40 % of the step. Not faster: 8 keys in flight per simdgroup (+3 %), more splits (cap 64: +2 %), the last split
  merging the partials instead of a combine dispatch (0 %, removed), streaming the next GEMV's weights into the SLC
  during attention (+0.6 to +3.2 %, removed).

### Qwen3-ASR fused QK-norm + RoPE + KV write (`attention_qkv_opt_f16_gpu`, `lk_f16o_attn_decode_qkr`) [2026-11-13]

The generate graph calls one op per layer, `attention_qkv_opt(qkv, qn, kn, pos, kc, vc)`. For T > 1 it runs
`lk_f16o_qknorm_rope_kv` into a scratch q and then the attention path above. For T = 1 (head dim 128,
`f16.attn_fuse_qkr`, default on), `lk_f16o_attn_decode_qkr` does the QK-norm / RoPE / KV write in the decode kernel's
prologue: each threadgroup builds the 64 cos / sin and its q heads in threadgroup memory with the same roundings, and
the split that holds the new position writes k / v. Output and caches are bit-identical to the two-op path. Decode
gains 0.3-0.6 %; the bound without the dispatch was 1.7-2.3 %, the prologue costs the rest. On the CPU it is the
two-op composition. Opt-in `lk_f16o_attn_decode_ne4` (`f16.attn_decode_ne4`, 4 keys per simdgroup step,
llama.cpp's Apple10 layout) is slower on the M2 Max (+0.5..+1.8 %).

### Llama 3 RoPE from a frequency table (`rope_tab_f16_{cpu,gpu}`, `rope_kv_opt_f16_gpu`) [2026-11-15]

Llama 3 scales its RoPE frequencies ("llama3" rule: low / high frequency bands, factor 8 on the 8B, 32 on the 1B),
so the frequencies come from a precomputed f32 `inv_freq` table (transformers `ROPE_INIT_FUNCTIONS["llama3"]`, folded
with the weights) instead of θ: `rope_tab(x, pos, inv_freq)` (basic op, CPU + GPU, `lk_f16_rope_tab`: angle = pos ·
inv_freq in f32, the half-split rotation of HF's `rotate_half`). Llama has no QK-norm, so the optimized graph fuses
only RoPE + the KV write: `rope_kv_opt` (`lk_f16o_rope_kv<HD>`, head dim 64 and 128) rotates q in place and writes
the rotated k and v rows into the caches at pos .. pos + T - 1, bit-identical to `rope_tab` + `kv_write`
(tests/kernels/test_f16_fused_gpu.py `test_rope_kv_opt_equals_basic`); then `attention_gqa_opt`. Llama decode
attention: GQA 4:1 (32 q / 8 kv heads), head dim 128 (8B) / 64 (1B).

Decode GQA groups (2026-11-17, the 8-bit port's 3B: 24 q / 8 kv heads): `lk_f16o_attn_decode<HD, G>` takes G q heads
of one kv head per threadgroup (they share every K / V row read). G was 2 for even groups and 1 otherwise, so the 3B's
3-head groups read every K / V row 3 times (decode attention at 60 GB/s on the iPhone, C=8192). G = 3 / 4 kernels +
`f16.attn_decode_full_gqa` (default 1: the whole group): iPhone 3B decode C=8192 47.2 -> 40.2 ms, 1B -2.9 %; the M2
Max reads each row twice for free (cache), so Llama's mac-gpu options keep G = 2. llama.cpp's fa_vec does not share
K / V across heads at all; its speed comes from 32 keys of loads in flight per simdgroup step (research agent): our
`f16.attn_decode_un` (8 / 16 keys per step) measured no gain once the rows are read once.

Llama RoPE + KV write in the decode prologue (2026-11-18, the 4-bit port): `attention_rope_kv_opt_f16_gpu` =
rope_kv_opt + attention_gqa_opt in one op; at T = 1, head dim 128, `lk_f16o_attn_decode_rkv_hd128_g{1..4}` (the qkr
kernel with `NORM = false`, angles from the f32 inv_freq table in buffer 8) does the RoPE and the KV write in its
prologue (bit-identical; 8B 4-bit decode -2.5 %). With one key split (`f16.attn_keys_per_split` covering n), it writes
`half(o / L)` itself (the combine's arithmetic for one split) and the combine dispatch is skipped. Mac keys per split
(Llama shapes, microbench): auto up to 2048 keys, 768 up to 8192 (C=4096 -14 %), 1024 beyond (C=16384 -4 %), one
split up to 256 keys: llama3 mac-gpu `keys<=256:256; keys<=2048:0; keys<=8192:768; *:1024`.

### iPhone tensor-op prefill attention variants (`f16.attn_tensor_variant`, default 7) [2026-11-29 / 30]

`lk_f16t_attn_gqa_nax` gains a variant bitmask: 1 = K / V block pointers advanced per block (bit-identical), 2 = lazy
rescale (the running max moves only when a row's block max exceeds it by > 8 in the log2 domain; O rescaled only when
some row moved; FlashAttention-4 / llama.cpp fa_tensor), 4 = the scale folded into the exp2 fma (FlashAttention-2).
iPhone, Llama 1B T = 2048 at pos 0 / 2048 / 4096 / 6144: v7 -4.7 / -6.8 / -12.4 / -9.4 %; in-model prompt-xl TTFT
-2.6 %. Research: docs/impl-notes/llama3-iphone-prefill-attention-research.md.

### Small T on a long cache: rows + key-split flash (`f16.attn_small_t_rows`, `f16.attn_split_flash_max_t`) [2026-11-29]

The T > 1 flash kernel (`lk_f16o_attn_gqa`) has a grid of query blocks x heads and no key split: at T <= 64 that is
~32 threadgroups walking the whole cache (8B, pos 8000: ~1.85 ms per layer for any T <= 32, K / V at ~18 GB/s). Two
paths, both merged by `lk_f16o_attn_combine` (now grid q_heads x T; partials part[row][head][split]):
- **rows** (T <= 8 on the Mac): `lk_f16o_attn_decode` with grid z = row, row r a decode at pos + r, splits so that
  T x splits <= 32. Every row re-reads K / V, so it scales with T (-84 % at T = 2, +40 % at T = 32 on 8k keys).
- **key-split flash** (T <= 64, keys >= 32 T + 1024): `lk_f16o_attn_gqa_ksplit` = lko_flash with `PART` (writes
  unnormalized m, l, O per row) over keys [s * chunk, (s + 1) * chunk), <= 16 splits of >= 256 keys, as many as the
  partials scratch (q_heads x 256 x (HD + 4) floats) holds; a graph compiled with the older 32-split scratch falls back
  to the unsplit kernel.
Measured (M2 Max, alternating arms): docs/optimization-diaries/llama3-8b-e2e-f16-mac-gpu.md; 1B warm turn at pos 4000
TTFT -12..-33 %. Tests: `test_attention_gqa_small_t_rows` (both modes vs float64).

## 3. Measured performance

Attention timings in the sources are mostly e2e model deltas; kernel-only numbers are marked as such. Per-kernel
times in any model: `tools/prof-lokinfer` ([profiling.md](../profiling.md)).

| what | device | case | result | source |
|---|---|---|---|---|
| CPU softmax vectorized + heads on the pool (Kokoro attention, kernel total) | Mac | Kokoro CPU | 122 → 12 ms | [todo.md](../todo.md) M3 |
| CPU causal blocked attention (e2e) | Mac / iPhone | GPT-2 prefill T = 512 | 74.6 → 70.3 ms / 87.5 → 79.0 ms (tuning-log row: iPhone 77.4 → 75.0) | [gpt2.md](../models/gpt2.md) |
| CPU GPT-2 attention (kernel, before) | iPhone | prefill T = 128 | 1.6 ms | [gpt2.md](../models/gpt2.md) |
| CPU old per-head `cblas_sgemv` + vDSP decode attention (kernel, 12 layers) | iPhone | P = 512 | 0.96 ms, single-threaded → replaced by NEON per head on the pool | `decode.cpp` |
| CPU fused decode step (K-split GEMVs + parallel NEON attention, e2e) | Mac / iPhone | GPT-2 decode | 10.9 → 7.9 ms / 6.68 → 5.46 ms | [gpt2.md](../models/gpt2.md) |
| GPU scalar flash vs one-query-per-threadgroup (e2e) | Mac | GPT-2 prefill T = 512 | 23.5 → 20.9 ms | [todo.md](../todo.md) M4 |
| GPU simdgroup-matrix flash (kernel) | Mac | GPT-2 prefill T = 512 | 6.4 → 1.36 ms | [gpt2.md](../models/gpt2.md), [todo.md](../todo.md) M6 |
| same (e2e) | Mac / iPhone | GPT-2 T = 128 / 512 | 6.1 → 5.4 / 19.9 → 14.9 ms; 11.8 → 11.46 / 43.3 → 39.2 ms | [gpt2.md](../models/gpt2.md) |
| same for Kokoro ALBERT | Mac | rand510 | ~10 ms → below the profile's top 12 | [todo.md](../todo.md) M6 |
| GPU fused kv-write + 1024-thread decode attention (kernel, per step) | Mac | GPT-2 decode | 1.29 → 0.26 ms | [gpt2.md](../models/gpt2.md) |
| same (e2e decode step) | Mac / iPhone | GPT-2 decode | 3.55 → 2.70 ms / 6.9 → 6.85 ms | [gpt2.md](../models/gpt2.md) |
| `lk_attention_decode_kvw` UN = 4 vs 8 (per step) | Mac | GPT-2 decode | 0.258 vs 0.288 ms | `kokoro_tok.metal`, [gpt2.md](../models/gpt2.md) |
| `attention_gen` + `gemm_auto` (e2e decode step) | Mac | `build_generate`, P = 512 | 6.0 → 2.05 ms | [gpt2.md](../models/gpt2.md) |
| GPT-2 GPU dashboard (e2e, all kernels) | Mac / iPhone | T = 128 / 512 / decode | 4.99 / 15.1 / 2.01 ms; 11.45 / 39.2 / 5.57 ms | [gpt2.md](../models/gpt2.md) |

Not measured: CPU ALBERT attention as a separate kernel number after the pool change, `nsg` 2 / 8 vs 4, the scalar
cache-tile kernel vs the simdgroup kernel on later prefill chunks.

## 4. Tried and rejected

- **`lk_attention_qkv`** (one threadgroup per (query, head)): re-read all K/V per query, memory-bound; replaced by the
  32-query flash kernel (GPT-2 T = 512 e2e 23.5 → 20.9 ms) ([todo.md](../todo.md) M4, `kokoro_tok.metal`).
- **Scalar flash as the default**: replaced by the simdgroup-matrix kernel for GPT-2 and ALBERT (6.4 → 1.36 ms at
  T = 512); still selectable with `build(attn="flash")` ([gpt2.md](../models/gpt2.md)).
- In the simdgroup kernel: **register prefetch of the next K/V tile** and **K/V straight from device memory** (no
  threadgroup memory) — both slower; **without full unrolling** the fragment arrays spill (3× slower)
  ([gpt2.md](../models/gpt2.md), [profiling.md](../profiling.md)).
- **Separate `kv_write` + 128-thread decode attention** on the GPU: replaced by the fused 1024-thread kernel (1.29 →
  0.26 ms per step); **8-deep key unrolling** in it was slower (0.288 vs 0.258 ms) ([gpt2.md](../models/gpt2.md)).
  The old path stays selectable (`build_decode(attn="old")`).
- **MPS + scalar cache attention for every T** in `build_generate` (`kernels="old"`): decode step 6.0 ms vs 2.05 ms
  with the per-call dispatch ([gpt2.md](../models/gpt2.md)).
- **CPU**: the per-head `cblas_sgemv` + vDSP decode loop (single-threaded, 0.96 ms for 12 layers at P = 512 on the
  iPhone) → NEON per head on the pool (`decode.cpp`); the full T×T causal kernel → the key-trimmed blocked kernel
  ([gpt2.md](../models/gpt2.md)).

## 5. Open ideas

From [todo.md](../todo.md) (M6) and [research-kernels.md](../impl-notes/research-kernels.md) §2.5; none is built.
- `build_generate` on the GPU: later prefill chunks (pos > 0) still use the scalar cache-tile attention, not the
  simdgroup-matrix kernel.
- Mac decode attention uses one threadgroup per head (12 threadgroups on the GPU); split the keys across threadgroups
  (~0.2 ms/step noted as the target).
- Re-check whether the old scalar decode kernels were only missing the full-unroll fix before calling them slower.
- iPhone GPU: f32 Metal 4 tensor ops (todo M2, Kokoro GPU agent's list); the research note expects TensorOps-based
  flash attention to win on the iPhone's GPU (not measured).
- Known limit (not a todo item): the GPU decode kernels (`lk_attention_decode`, `lk_attention_decode_kvw`) hold the
  scores in a 1024-float threadgroup array, so cache capacity is ≤ 1024 (GPT-2's context). The research note's
  reference design for long caches is MLX's `sdpa_vector` with a 2-pass split over keys (research-kernels.md §2.5).
