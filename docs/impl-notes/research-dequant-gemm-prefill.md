# Research: dequantizing GEMMs at prefill sizes, applied to w12 (2026-11-11)

Question: how do others get mixed-input (quantized-weight x f16-activation) GEMMs close to f16 GEMM speed at
M = 30..2048 rows, and what does that mean for our lossless 12-bit planes (`hi` u8[N, K] + `lo` nibbles u8[N, K/2] +
a sparse correction list) on the M2 Max (Apple8, simdgroup_matrix on shader ALUs) and the iPhone 18 Pro Max (Apple10,
Metal 4 tensor ops)?

Labels: **[E]** = evidence (read in a source or measured by us, cited), **[I]** = my inference.

## 0. Where we stand (our own data, for scale)

- [E] Mac gate|up [12288 x 2048], same 32x32x32 steel tile for all three (docs/kernels/gemm.md): M = 401: f16 2.60 ms,
  unpack + f16 2.82, direct w12 4.07; direct with the unpack replaced by a plain bit copy (wrong values) 3.77. So on
  the Mac the direct kernel's gap is mostly **loads / memory pipeline**, not unpack ALU (~0.3 ms of 1.46).
- [E] The prize on the Mac above ~50 rows is bounded by unpack + f16 vs pure f16: ~8 % of GEMM time at M = 401
  (prefill 30 s: 182 vs 168-171 ms in-model). On the iPhone the full unpack is 41 ms of a 185 ms prefill 30 s (22 %).
  **The iPhone is the bigger prize.** [I]
- [E] Already tried and lost: 64x64 / 64x32 direct tiles on the Mac (registers), 64 rows per simdgroup in the `_nax`
  w12 kernel (+70-89 %, registers), a threadgroup-shared B tile tensor kernel `lk_f16t_gemm_w12s_nax` (128x128, 512
  threads, BK 32; "never wins, +12 to +136 %", worklog 2026-11-11), overlapping the next layer's unpack with the GEMM
  on the Mac (w12u: no gain, traffic competes).

## 1. Sources and what they say

### MLX (Apple)
- `mlx/backend/metal/kernels/quantized.h` (https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/quantized.h)
  [E]: non-tensor `qmm_t` = steel `BlockMMA` + `QuantizedBlockLoader` that dequantizes straight into threadgroup memory
  (`scale * q + bias`), BM = BN = BK = 32, 2x2 simdgroups, loop = barrier / load X + W / barrier / mma, **no double
  buffering, no register prefetch**. So MLX re-dequantizes B per 32-row M tile, exactly like our direct kernel.
- `mlx/backend/metal/quantized.cpp` (dispatch) [E]: non-NAX: `qmv_mma` for 3..16 rows (simdgroups split K, BK 128),
  `qmm` 32x32x32 above; for 4-bit fp modes (`Fp4HalfLoader`) it switches to 64x64 tiles when M > 256 (gen < 15) and the
  64-tile grid has >= 160 threadgroups. NAX (tensor ops): `qmm_t_nax` with **`qmm_t_nax_staged_impl` as the default**
  for transposed, N-aligned f16/bf16 inputs: BM = 64, BN = 64, BK = 64, WM = 4, WN = 1 (each of 4 simdgroups owns 16
  rows x all 64 columns), flat 128-thread threadgroup ("A flat threadgroup runs the 16-row schedule faster").
- `quantized_nax.h` `QuantizedBlockLoaderStaged` + `qmm_t_nax_staged_impl`
  (https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/quantized_nax.h) [E]: `fetch(k + BK)` reads the
  next step's raw words into registers **before** the MMAs of step k, `store()` dequantizes them into the other of two
  threadgroup buffers **after** the MMAs, one barrier per K step; A is read from device memory straight into fragment
  registers and also prefetched (`a_next`). B fragments are read from threadgroup memory with `vec<T,4>` loads, rows
  padded to BK + 8. Source comment: "Fetching step k + 1 before the MMAs of step k hides the device reads behind the
  matrix work."
- `fp_quantized.h` `Fp4HalfLoader` [E]: fp4 -> half with masks / shifts on a whole u32 producing **two halves per
  32-bit op** (`as_type<half2>(((q & 0x00070007) << 9) | ...)`), writes one `uint4` of 8 halves per step.
- MLX issue #3584 (https://github.com/ml-explore/mlx/issues/3584) [E]: 4-bit g64, N = 2048, K = 8192: qmm / fp16 time
  ratio 0.99-1.09 on M5 Max for M = 160..256 (no split-K), 0.94-1.01 on M3 Max (M = 64..256), 0.92-1.14 on M2 / M3
  Pro. i.e. MLX's fused dequant GEMM is ~at f16 parity at these M. Mid-M regressions came from the split-K dispatch.
  (Which NAX kernel variant ran in that report is not stated.)
- MLX issue #3251 (https://github.com/ml-explore/mlx/issues/3251) [E]: user proposal "dequantize then GEMM for large M"
  never answered by maintainers; the reporter's experiment of pre-dequantizing layers at load (replacing, not
  duplicating) gave prefill ~+10 % but generation -14.7 %.

### llama.cpp (Metal)
- Local `ggml/src/ggml-metal/kernels/mul_mm.metal` (= upstream) [E]: legacy (simdgroup_matrix) `kernel_mul_mm`: tile
  64 weight rows x 32 tokens, NK = 32, 128 threads; each thread dequantizes 16 weights (`dequantize_func`) **before**
  the first barrier (its device loads overlap the wait), stores them to threadgroup memory in an 8x8-block layout, then
  8 `simdgroup_multiply_accumulate` per 8-k step. Weights are re-dequantized per 32 tokens. Same kernel for f16 (the
  "dequantize" is a copy), so quantized vs f16 is a like-for-like comparison.
- Tensor path (Apple10, `GGML_METAL_HAS_TENSOR`) [E]: weights dequantized into threadgroup memory (64 weight rows x 32
  k per step), activations read **directly from device memory** by `matmul2d`, threadgroup tile 64 weight rows x
  **128 tokens** (`N_MM_BLOCK_X 4, SIMD_GROUP_X 2, SZ_SIMDGROUP 16`): dequant amortized over 128 tokens.
- Discussion #4167, Apple Silicon table (https://github.com/ggml-org/llama.cpp/discussions/4167) [E], LLaMA-7B pp512:
  M2 Max 38c F16 755.7 t/s, Q8_0 677.9 (0.897x), Q4_0 671.3 (0.888x); M1 Max 0.89x; M3 Max 0.97x; M4 Max 0.97x.
  So the dequant-in-loader GEMM costs ~10 % on M1/M2 but ~3 % on M3/M4. [I] M3+ runs integer / FP16 work
  concurrently better (philipturner's MFA README notes M3 "different compute units may run at once"); the M2 is the
  worst case for in-loader dequant.

### NVIDIA mixed-input GEMMs
- Marlin, arXiv 2408.11743 (https://arxiv.org/abs/2408.11743) [E]: weights **reshuffled offline** into 16x64 tiles laid
  out contiguously so each thread's single 16-byte load holds exactly the 8 int4 weights of its tensor-core fragments
  (nibble order "64207531" so two values dequantize per 32-bit op via lop3 / magic-number tricks), dequant in registers
  straight into the mma fragment layout, 4-stage `cp.async` pipeline for A and B, B loaded with evict_first. A threadblock
  covers the whole batch M (in 64-row segments). Speedup falls to ~1.5x at batch 128; on A100 "nearly identical to an
  uncompressed compute-bound matmul up to batch size 1024", ~10 % slower beyond.
- Machete (https://developers.redhat.com/articles/2024/10/14/introducing-machete-mixed-input-gemm-kernel) [E]: same
  offline pre-shuffle (so one 32-bit / 128-bit load per thread instead of four 8-bit loads), registers-only upconvert,
  computes Y^T = W^T X^T so the quantized operand is the register-sourced wgmma operand; TMA + warp specialization;
  "competitive with FP16" at batch >= 128.
- CUTLASS mixed-input, Google Research blog (https://research.google/blog/mixed-input-matrix-multiplication-performance-optimizations/)
  [E]: two problems: type conversion (U8->F16 in ~6 packed ops via `prmt` instead of ~10) and layout conformance (either
  offline reorder, or `ldmatrix` + register shuffles); result "slightly below or on par with" f16 at m=3456 n=4096
  k=2048 on A100.
- FLUTE, arXiv 2407.10960 (https://arxiv.org/abs/2407.10960) [E]: offline restructuring into MMA layout; for 3-bit it
  **bit-slices into a 1-bit and a 2-bit plane loaded by two vectorized copies** and recombined in registers (closest
  analogue of our hi / lo planes); vectorized LUT duplicated across smem banks; Stream-K. Targets small batch;
  "performance tends to degrade with larger batch sizes". LUT-GEMM is likewise a small-batch design.

### Pre-dequantizing for large batches (what others ship)
- exllamav2 `q_gemm.cu` + `config.h` (https://github.com/turboderp-org/exllamav2) [E]: `MAX_Q_GEMM_ROWS 32`: above 32
  rows it **reconstructs an f16 matrix into a temp buffer and calls cuBLAS** (`b->reconstruct(...)` then `cublasHgemm`).
- vLLM AWQ (v0.6.0 `awq.py`) [E]: `FP16_MATMUL_HEURISTIC_CONDITION = x.shape[:-1].numel() >= 256` -> `awq_dequantize`
  then `torch.matmul`.
- llama.cpp CUDA [E] chooses between MMQ (quantized tiles) and dequantize-to-f16 + cuBLAS per type / batch
  (`ggml_cuda_should_use_mmq`). The Metal backend never pre-dequantizes.
- [I] Transient per-call dequant (our unpack + f16) is standard practice; keeping a persistent f16 copy is rare (doubles
  memory) and nobody above does it.

### Apple GPU specifics
- philipturner/metal-benchmarks (https://github.com/philipturner/metal-benchmarks) [E], Apple7/8: BITWISE32 ~1 cycle,
  IADD16/32 1, **LSHIFT32 / BITEXTRACT32 ~4, RSHIFT32 ~7.9**; 16-bit ops need dual dispatch for full rate; data cache
  (L1) **8 KB**, global cache line **128 B**, ~208 KB registers per core, ALU utilization maxes out at 24 simds/core;
  "Apple also reduces the amount of threadgroup memory bandwidth".
- philipturner/metal-flash-attention README [E]: ~80-86 % ALU utilization for mixed-precision on M1; on M3 different
  compute units "may run at once".
- WWDC26 session 330, Metal tensor API (https://nonstrict.eu/wwdcindex/wwdc2026/330/) [E]: TensorOps natively take
  4/8-bit int (OS 26) and fp4/fp8/int2 + E8M0 block scales (OS 27); for custom formats, either dequantize to f16 in
  threadgroup memory ("requires extra loads and stores through threadgroup memory") or **dequantize into a
  cooperative tensor and pass it to matmul2d** (registers only). Preferred: feed native quantized types.
- BaseRT, arXiv 2607.19438 (https://arxiv.org/abs/2607.19438) [E]: M5 tensor-op prefill GEMMs read 4/8-bit packed
  weights in the same layout as their SIMD GEMM; claims "threadgroup-memory staging is not necessary for peak GEMM on
  Apple Silicon: kernels are fastest reading operands straight from device memory" (for the tensor path). No dequant
  details beyond that.

## 2. What applies to w12

Common recipe in every fast mixed-input GEMM above [E]: (a) **offline weight layout chosen for the loader** (one wide,
contiguous load per thread; bit order chosen so the upconvert works on whole 32-bit words), (b) **device reads for
step k + 1 issued before the math of step k** (cp.async / TMA on NVIDIA; register staging in MLX staged and
llama.cpp), (c) dequant amortized over as many M rows as the register budget allows (64 for Marlin / MLX NAX, 128 for
llama.cpp tensor), (d) for large M on weak hardware, transient dequant + dense GEMM.

### Apple8 (M2 Max, no tensor ops)
- [I] Our direct kernel is MLX `qmm_t` (32x32x32, no prefetch), which MLX reports at ~f16 parity on M2 for 4-bit. The
  difference is the B stream: MLX 4-bit reads one plane, 16 B per row per K tile; we read **two planes** (32 B hi + 16
  B lo per row per tile) as two narrow loads (8 B + 4 B per thread). Per 32-row tile that is 64 distinct 128 B lines
  (8 KB = the whole L1) touched at 25 % / 12.5 % utilization, plus A's lines. The bit-copy diagnostic (3.77 vs 2.60 ms)
  says this memory side, not the ALU, is the gap. Merging the planes and prefetching attack exactly that.
- [E] The unpack ALU is shift-heavy (`lko_w12_unpack4`: ~18 shifts per 4 weights, shifts 4-8x a bitwise op on Apple8),
  but the diagnostic bounds it to ~7 % of the direct kernel.
- [I] Larger M tiles stay a register problem on Apple8; retest only after the load side is fixed.
- [E] At large M the most we can win over unpack + f16 is ~8 % of GEMM time. exllamav2 / vLLM switch to dequant +
  dense GEMM at 32 / 256 rows, so our `rows<=50:direct; *:unpack` rule is in line with practice.

### Apple10 (iPhone, tensor ops)
- [E] Apple's guidance for custom formats is register (cooperative-tensor) dequant. Our `_nax` w12 kernel already does
  that, and it wins to 112 rows. Its cost grows with M because each 32-row simdgroup block unpacks its own B. Narrow
  per-lane loads (u32 hi + u16 lo per row) are the same layout issue as on the Mac.
- [E] MLX's answer for large M on NAX is the staged threadgroup-shared tile (64 rows / dequant, 4 x 16-row simdgroups,
  register-staged fetch, double buffer, 1 barrier per step). llama.cpp's is a threadgroup B tile shared by 128 tokens.
  Our shared-tile kernel lost, but it differs from MLX's in at least six ways: 512 threads / 16 simdgroups, BK 32 (twice
  the barriers), loads + unpack + threadgroup stores issued back to back (no fetch / store split around the MMAs),
  scalar fragment reads from threadgroup memory (`lkt_fload_tg` reads element by element), a single buffer for SwiGLU,
  and a 40-half row stride. [I] That kernel's loss therefore does not close the question.
- [I] On the iPhone the large-M GEMMs run on the neural accelerators (compute-bound) while the unpack is
  bandwidth-bound. Overlapping them (w12u) is more plausible there than on the M2, where both compete for the same
  shader ALUs and memory.

## 3. Ranked changes

| # | change | target | expected effect | effort | evidence |
|---|---|---|---|---|---|
| 1 | **Interleaved single-plane w12 layout**: per row, each 8 weights = 8 hi bytes + 4 lo bytes contiguous (12 B; 48 B per 32-k segment), optionally tile-blocked (BN x BK blocks contiguous). One wide load per thread, half the distinct cache lines, no second stream. Pack-time bit order chosen for word-wise unpack (see #5). | both (GEMM direct, `_nax`, GEMV, unpack, embed) | Mac: most of the direct kernel's load-side gap (bit-copy 3.77 vs f16 2.60 ms) is the target, so it could move the direct/unpack crossover well above 50 rows; iPhone: wider loads in `_nax` w12. Size unknown [I] | medium (pack + 5 kernels' indexing; first a test-only repack + direct-loader variant at M = 149 / 401, ~1-2 h) | Marlin / Machete pre-shuffle, CUTLASS layout-conformance, MLX single-plane 4-bit at ~f16 parity on M2 (#3584), 8 KB L1 / 128 B line (metal-benchmarks), our bit-copy diagnostic |
| 2 | **Register-staged prefetch + double-buffered B tile in the Mac direct GEMM**: `fetch(k+1)` raw bytes to registers before `mma(k)`, unpack + threadgroup store after, two B buffers, one barrier per K step. A as steel (or also staged). Then retest BM 64 (64 tokens x 32 weights) since unpacks per weight halve | Mac (also iPhone shared-tile, #3) | hides device latency of the B stream (the measured limit); [I] 10-25 % on the direct kernel at 100-400 rows, worth more combined with #1 | low-medium (loader split into fetch / store; 2x 2.3 KB tile fits easily) | MLX `qmm_t_nax_staged_impl` + its comment; llama.cpp issues dequant loads before the barrier; Marlin 4-stage cp.async |
| 3 | **iPhone: re-implement the shared-tile kernel as a faithful port of MLX `qmm_t_nax_staged_impl`**: 128 flat threads, 4 simdgroups x 16 rows, BM = BN = BK = 64, WN = 1, fetch/store split as #2, `vec4` fragment reads from threadgroup memory, BK + 8 row padding, A from device with prefetch; SwiGLU with BK 32 (or BN 32 per half) so gate + up still double-buffer within 32 KB | iPhone, M > 112 | target: replace unpack + f16 above 112 rows (up to the 41 ms / 22 % of prefill 30 s) if it reaches MLX-like parity [I] | medium | MLX's default NAX qmm; #3584 parity at M = 160-256 on M5 Max; llama.cpp tensor path (B in threadgroup, 128 tokens/tile) |
| 4 | **iPhone: A/B w12u (next layer's unpack concurrent with this layer's GEMM)** | iPhone, M > 112 | if the neural-accelerator GEMM and the bandwidth-bound unpack overlap, hides part of the 41 ms [I] | low (existing `lm_weights="w12u"`; one alternating A/B) | our Mac w12u result (no gain, but shader-ALU GEMM); BaseRT / WWDC: tensor ops run on separate units on M5 / A19 |
| 5 | **Shift-light unpack**: produce two halves per 32-bit op (half2-pair masks, as MLX `Fp4HalfLoader`), with the hi/lo byte order fixed at pack time so sign / exponent / mantissa bits land with at most one shift per pair; prefer masks + 16-bit ops | both | bounded: ≤ ~7 % of the Mac direct kernel (bit-copy diag); helps more once #1/#2 remove the load bound [I] | low | metal-benchmarks shift costs; MLX `Fp4HalfLoader`; CUTLASS `prmt` converters; Marlin "two INT4 per INT32" |
| 6 | **Stop rule, not a change**: keep transient unpack + f16 above the crossover; do not keep a persistent f16 copy (w12f) for prefill | both | Mac ceiling for any direct kernel at large M ≈ 8 % of GEMM time; a persistent copy costs +0.8 GB for at most that | none | exllamav2 (32 rows), vLLM AWQ (256 tokens), MLX #3251, our M = 401 numbers |

Suggested order: #4 (minutes), then #2 and the #1 test-only variant on the Mac direct kernel (they are independent and
each measurable with the existing `f16.w12_path` sweeps), #5 folded into #1's repack, #3 last (biggest prize, biggest
build).

## 4. Open questions

- Why exactly is the bit-copy direct kernel 45 % slower than f16 at the same tile? Candidates [I]: L1 thrash from two
  planes (64 lines per tile vs an 8 KB L1), load-instruction count (2 narrow vs 1 wide), exposed latency (no prefetch).
  A loader-only microbench (plain f16 vs hi + lo vs interleaved 12 B, with / without prefetch) would separate them
  before committing to the layout change.
- Is the 8 KB L1 figure (measured on A14 / M1) still right for the M2 Max, and what does Apple10 have? (M3+ "dynamic
  caching" changed the on-core memory.)
- Which MLX NAX kernel produced the #3584 parity numbers (tgp or staged)? A direct run of MLX's 4-bit `qmm_t_nax` vs
  `mx.matmul` on the iPhone at M = 149 / 401 / 2048 would calibrate what #3 can reach.
- Does a new w12 layout hurt the decode GEMVs (currently 99 % of SOL on the LM head)? A per-row interleaved plane keeps
  each row contiguous, so [I] it should not, but a tile-blocked layout would need GEMV changes.
- Native TensorOps int8 (OS 26) cannot hold w12 directly (per-element exponents, no affine scale). Is there an exact
  split of w12 into a native-typed operand plus a cheap correction that matmul2d could consume? None found.
- M3/M4 (Apple9) show only ~3 % dequant overhead in llama.cpp vs ~10 % on M1/M2. If lokinfer ever targets those Macs,
  re-measure the crossover there; the M2 numbers will be pessimistic.
