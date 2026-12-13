# GEMM and GEMV kernels

> **Before any kernel work, read [how-to-optimize-kernels.txt](../how-to-optimize-kernels.txt)** (the user's kernel optimization checklist).

> Profiling tools: `tools/prof-lokinfer` (Rust) is the profiler; `tools/prof-lokinfer-legacy` is the Python tool it replaced (the same commands and run format, kept as the reference of the parity tests); see [docs/profiling.md](../profiling.md) "Two profilers".

Kernel docs: [convolution](convolution.md) · **gemm** · [elementwise](elementwise.md) · [reductions](reductions.md) ·
[attention](attention.md)

Every matrix multiply in lokinfer: CPU (hand-written NEON, Accelerate with lokinfer's blocking and fused epilogues,
the LSTM's per-step GEMV) and GPU (hand-written simdgroup-matrix tiles, steel GEMM with fused epilogues, split-K, MPS
on lokinfer's encoder, decode GEMVs). All f32, row-major. Conv-as-GEMM (im2col, implicit GEMM, Winograd, ConvTranspose
as GEMM + gather) is in [convolution.md](convolution.md); attention's internal GEMMs are in
[attention.md](attention.md).

Devices: **Mac** = M2 Max (30-core GPU), **iPhone** = iPhone 18 Pro Max ([baselines.md](../baselines.md)). LPM =
Low Power Mode on (the early research numbers; re-measure before relying on them).

Sources: `kernels/cpu/gemm.cpp`, `kernels/cpu/decode.cpp`, `kernels/cpu/kokoro_lstm.cpp`, `kernels/cpu/sme2_conv.cpp`
(`gemvT`), `kernels/cpu/sme2_gemm.{h,cpp}` (shared SME2 GEMM engine), `kernels/cpu/kokoro_common.h` (`detail::sgemm`, `parallelForSt`), `kernels/gpu/gemm.metal`,
`kernels/gpu/gemm_steel.metal`, `kernels/gpu/kokoro_tok.metal` (GEMVs), `kernels/gpu/vision.metal` (`lk_rowdot`),
`kernels/gpu/mps.mm`, `kernels/gpu/dispatch.cpp`, `kernels/gpu/kokoro_lc.cpp` (steel / bias / GEMV dispatch),
`kernels/gpu/transformer_gpu.cpp`. Python defs: `python/lokinfer/ops/{gemm,transformer,kokoro,kokoro_gpu,vision}.py`.

## 1. Overview

Layouts: `a [M, K]`, `b [K, N]` unless marked NT (`b [N, K]`, read transposed: GPT-2's tied LM head reads `wte`
directly, no transposed copy). Epilogues are applied before the store (GPU) or per output block while it is in
cache (CPU).

### CPU

| registered name | layout | prologue / epilogue | used by | selection |
|---|---|---|---|---|
| `gemm_f32_cpu`, `gemm_bias_f32_cpu`, `gemm_bias_relu_f32_cpu` | NN | bias, bias+ReLU (in registers) | MNIST `cpu` variant | explicit variant; NEON 4×16 tiles, single-threaded |
| `gemm_f32_cpu_accelerate` | NN | – | DCGAN G (convT GEMM) | iPhone, M ≥ 16, N ≥ 512, ≥ 50 MFLOP: 2 row blocks; else `sgemm()` (below) |
| `gemm_bias_f32_cpu_accelerate`, `gemm_bias_relu_f32_cpu_accelerate` | NN | bias / bias+ReLU as a separate NEON pass (iPhone row blocks: per block) | Kokoro (ALBERT fused QKV + all Linears, style bank GEMV), MNIST, ResNet-18 / MobileNetV2 FC, DCGAN, GPT-2 `cpu="basic"`, `build_generate` CPU | same as above |
| `gemm_bias_act_f32_cpu_accelerate`, `gemm_split_f32_cpu_accelerate` (Python: `gemm_accel_f32_cpu`) | NN | bias, gelu_tanh (NEON exp, or `vvtanhf` = `act="gelu_vv"`), ReLU, fused per block | GPT-2 CPU prefill (`cpu="fused"`, default), GPT-2 CPU decode step | `split` attr: 0 = `autoSplit` (below), 6000 = one multithreaded call, > 0 column blocks, < 0 row blocks, 5000 + t = K split over t tasks |
| `gemm_nt_f32_cpu_accelerate` | NT | – | GPT-2 LM head (all CPU builds) | M ≤ 8 and N·K·4 ≥ 4 MB: row blocks of B on the pool; else one `CblasTrans` call |
| `lstm_bidir_f32_cpu`, `lstm_bidir_t_f32_cpu` | x `[T, I]`, w_ih `[8H, I]`, w_hh `[8H, H]` or w_hhᵀ `[H, 8H]` | input projection + bias (b_ih + b_hh folded) as one GEMM; per step a GEMV + fused gates | Kokoro's 6 BiLSTMs (both builds) | `_t` only with `LOKINFER_KOKORO_LSTM_T=1` (off by default, see §4) |

CPU blocking rules (`gemm.cpp`):

- `sgemm()` (the `*_accelerate` NN kernels): **M ≤ 8, N·K·4 ≥ 4 MB, N ≥ 256** → `min(4·threads, N/64)` column blocks,
  each a single-threaded Accelerate call on a pool task (`splitN`); otherwise `ThreadPool::park()` then one
  multithreaded `cblas_sgemm`.
- `autoSplit()` (the `gemm_accel_f32_cpu` kernels, split = 0):
  - M ≤ 8 and N·K·4 ≥ 1 MB → **K split** into `3·threads` (Mac) / `2·threads` (iPhone) contiguous row ranges of B;
    partial `[M, N]` sums reduced by 256-element column chunks on the pool, with the epilogue;
  - iPhone, M > 8: `iphoneRowSplit` (M ≥ 16, N ≥ 512, 2·M·N·K ≥ 5e7) → **4 row blocks**, else 0;
  - else 0: `park()`, one multithreaded call, then the epilogue — on the pool only for gelu with M·N ≥ 65 536.
- `LOKINFER_GEMM_SPLIT=<split>` (experiment knob) routes the generic `*_accelerate` kernels through the same blocked
  path with that split, to A/B blockings in a model.
- Inside other CPU kernels (attention, LSTM input projection, convs), `detail::sgemm` runs GEMMs below 50 MFLOP
  single-threaded and parks the pool before multithreaded ones; `detail::parallelForSt` gives every pool task
  single-threaded BLAS (one Accelerate stream per core).

### GPU

| registered name | Metal function(s) | layout | epilogue | used by | selection |
|---|---|---|---|---|---|
| `gemm_f32_gpu` | `gemm_f32` (`gemm.metal`) | NN | – | runtime unit tests and the basic E2E / lit graphs | explicit; 32×32 tiles, 4 simdgroups |
| `gemm_bias_f32_gpu`, `gemm_bias_relu_f32_gpu` | `gemm_bias[_relu]_smallm_f32`, `lk_gemm_f32_{64x64,32x32}`, `gemm_bias[_relu]_f32` | NN | bias, bias+ReLU | MNIST GPU, ResNet-18 / MobileNetV2 FC, DCGAN G layer 1 | M ≤ 8 → split-K small-M kernel; Mac M > 8 → steel; iPhone 8 < M ≤ 256 → steel, M > 256 → 32×32 tiled |
| `gemm_steel_f32_gpu`, `gemm_steel_bias_f32_gpu`, `gemm_steel_bias_gelu_f32_gpu`, `gemm_steel_bias_relu_f32_gpu`, `gemm_steel_bias_res_f32_gpu` | `lk_gemm_f32_{64x64,32x32}` (`gemm_steel.metal`) | NN | bias, gelu_tanh, ReLU, + residual | ResNet-18 GPU stem (bias+ReLU); GPT-2 `gemm="steel"` | 32×32 tiles when the 64×64 grid has < 128 threadgroups (`kSmallGrid`), else 64×64 |
| `gemm_nt_steel_f32_gpu` | `lk_gemm_nt_f32_{64x64,32x32}` | NT | – | GPT-2 `gemm="steel"` LM head | same |
| `gemm_splitk_f32_gpu` | `lk_gemm_splitk_f32_{64x64,32x32}` | NN → partials `[S, M, N]` | none (consumer sums) | GPT-2 GPU prefill attn / MLP output projections (`build(sk=(2, 4), sk_tile=32)`) | Mac: split when ⌈M/64⌉·⌈N/64⌉ < 48, else MPS into plane 0; iPhone: always MPS |
| `add_bias_layernorm2_sk_f32_gpu` | `lk_add_bias_ln2_sk` | parts `[S, R, C]` | sums S partials + bias + residual, LayerNorm | consumer of the split-K partials | same tile rule as the producer ([reductions.md](reductions.md)) |
| `gemm_f32_gpu_mps` | MPS `MPSNDArrayMatrixMultiplication` | NN | – | GPT-2 GPU prefill (default `gemm="mps"`), `build_generate` T > 1, Kokoro ALBERT GPU (4 GEMMs/layer), Kokoro GPU ConvTranspose GEMMs, DCGAN G GPU | explicit |
| `gemm_nt_f32_gpu_mps` | same, B through a transposed descriptor | NT | – | GPT-2 GPU LM head (prefill, decode, generate) | explicit |
| `gemm_auto_f32_gpu`, `gemm_auto_bias_gelu_f32_gpu` | delegates to `gemv4_*` or MPS (+ `bias_gelu_f32_gpu`) | NN | bias + gelu (fused in `gemv4`, separate pass after MPS) | GPT-2 `build_generate` GPU (`kernels="auto"`) | per call from runtime M: M = 1 → `gemv4` (auto cw), else MPS |
| `gemv4_f32_gpu`, `gemv4_bias_f32_gpu`, `gemv4_bias_gelu_f32_gpu`, `gemv4_bias_res_f32_gpu` | `lk_gemv4_c{2,4,8,16}` (`kokoro_tok.metal`) | x `[1, K]`, W `[K, N]`, N % 4 = 0 | bias, gelu_tanh, + residual | GPT-2 GPU decode (default `gemm="gemv4"`) | `cw` attr; 0 = auto: Mac 4, iPhone 8 |
| `gemv_f32_gpu`, `gemv_bias_f32_gpu`, `gemv_bias_gelu_f32_gpu` | `lk_gemv` | x `[1, K]`, W `[K, N]` | bias, gelu_tanh (residual slot unused by registrations) | GPT-2 decode `gemm="gemv"` (slower, kept for A/B) | explicit |
| `gemv_rows_f32_gpu` | `lk_gemv_rows` | x `[1, K]`, W `[N, K]` | – | GPT-2 decode `gemm="gemv"` LM head | explicit |
| `gemv1_bias_f32_gpu`, `gemv1_bias_sigmoid_f32_gpu` | `lk_rowdot` (`vision.metal`) | x `[R, K]`, w `[K, 1]` | + b, sigmoid | DCGAN D last layer (sigmoid), Kokoro GPU F0 / N projections | explicit |

Model-level selection: GPT-2 prefill defaults to MPS (`build(gemm="mps")`), decode to `gemv4` with the LM head on MPS
(`build_decode(gemm="gemv4")`), generation to the per-call `gemm_auto_*` ops ([gpt2.md](../models/gpt2.md)).
Kokoro: CPU GEMMs are `gemm_bias_f32_cpu_accelerate`; the GPU build runs ALBERT's GEMMs on MPS
([kokoro.md](../models/kokoro.md)).

## 2. How each works

### CPU NEON GEMM (`gemm_f32_cpu` family)

Register-blocked micro-kernel: a 4×16 output tile (16 `float32x4_t` accumulators) streams one row of B (4 vectors) per
k and broadcasts one A element per row; the bias / ReLU epilogue is applied on the accumulators. Row tails use the
same tile with R = 1..3 rows (so small-M / GEMV shapes stay vectorized); column tails (N % 16) fall back to 4-wide
vectors then scalars. Single-threaded, no packing. It exists as the hand-written baseline: for M ≥ ~8 Accelerate
(AMX) is 10–30× faster than the best single-core NEON GEMM on the M2 (LPM,
[research-kernels.md §1.1](../impl-notes/research-kernels.md)).

### Accelerate GEMMs with lokinfer blocking (`*_cpu_accelerate`, `gemm_accel_f32_cpu`)

The math is `cblas_sgemm`; lokinfer owns the blocking, the threading and the epilogue:

- **One multithreaded call** (Mac default for M > 8): Accelerate spreads it over both P-clusters' AMX units. The pool
  is `park()`ed first: workers still spinning from the previous `parallelFor` otherwise compete with Accelerate's
  threads. The epilogue (`epilogueBlock`: bias, gelu_tanh via NEON `exp`, or via `vvtanhf`, ReLU) is a pass over the
  output while it is in cache, split over the pool only when it is heavy (gelu, M·N ≥ 65 536).
- **Row blocks** (iPhone, M ≥ 16, N ≥ 512, ≥ 50 MFLOP): each block is a single-threaded Accelerate stream on a pool
  task with its own epilogue. `gemm_accel_f32_cpu` (GPT-2) uses 4 blocks, the generic `*_accelerate` kernels (Kokoro's
  ALBERT, weights shared across layers and cache-hot) use 2.
- **Column blocks** (small M on big weights in the generic kernels; `split > 0` in `gemm_accel_f32_cpu`): blocks of
  ≥ 16 columns, single-threaded Accelerate each, so every core streams its share of B.
- **K split** (`split = 5000 + t`, the small-M auto choice of `gemm_accel_f32_cpu`): each task multiplies a contiguous
  range of B's rows (streams whole rows, unlike column blocks); the partial `[M, N]` vectors land in scratch and are
  summed by 256-element chunks on the pool, which also apply the epilogue.
- **NT** (`gemm_nt_f32_cpu_accelerate`): `CblasTrans`; for GEMV-like calls (M ≤ 8, ≥ 4 MB, the decode LM head over
  50 257 vocab rows) B's row blocks are contiguous, one block per pool task.

The Kokoro **style bank** is a GEMV through this path: every `<root>.*.fc` style projection (AdaIN1d /
AdaLayerNorm) of a model root is concatenated into one `[128, total]` weight + bias (`W.style_bank` in
`models/kokoro/model.py`; decoder 37 396 + predictor 12 288 outputs), multiplied once per style vector with
`gemm_bias_f32_cpu_accelerate` (M = 1, so the column-block `splitN` path), and each AdaIN reads a zero-copy view
of its slice. The GPU build copies the CPU bank to the GPU once per bank (`style_vec_gpu`).

The ALBERT **fused QKV** GEMM (CPU and GPU): `[T, 768] × [768, 2304]` with `[Wqᵀ | Wkᵀ | Wvᵀ]` built once
(`_qkv_w`); attention reads q / k / v from the fused output ([attention.md](attention.md)). GPT-2's `c_attn` is
already fused in the checkpoint.

### LSTM: the recurrent GEMV (`lstm_bidir[_t]_f32_cpu`)

One GEMM projects every timestep of both directions: `gx[T, 8H] = x[T, I] · w_ihᵀ + b` (`detail::sgemm`, the
`b_ih + b_hh` sum folded offline). Then each direction runs its recurrence on its own pool task (two concurrent
single-threaded streams, each keeping its 4H×H `w_hh` block in its core's cache; sequential when T < 4). Per step:
`gates[0:4H] = gx[t] + w_hh · h` (`cblas_sgemv`, beta = 1), then sigmoid (vvexpf + NEON divide) on i/f/o, tanh
(`vvtanhf`) on g and c, `c = f·c + i·g`, `h = o·tanh(c)` written straight into the output row. The `_t` variant
stores `w_hhᵀ [H, 8H]`: on SME2 (A19) with 4H % 64 = 0 and 4H ≤ 1024 the step GEMV is `sme2::gemvT` (all 4H gates
accumulate in ZA, one multi-vector FMLA per 64 gates and hidden unit); elsewhere `cblas_sgemv` on the transposed
matrix. LSTMs run on the CPU in both builds (decided by measurement, §3).

### GPU 32×32 tiled kernel (`gemm.metal`: `gemm_f32`, `gemm_bias[_relu]_f32`)

One threadgroup (128 threads = 4 simdgroups) per 32×32 output tile; each simdgroup owns a 16×16 block as 2×2
`simdgroup_float8x8` accumulators. A 32×16 slab of A and 16×32 of B are staged through threadgroup memory with zero
fill at the edges (BK = 16); results go through threadgroup memory for the bounds-checked store and epilogue.

### GPU split-K small-M kernel (`gemm_bias[_relu]_smallm_f32`)

For M ≤ 8 a 32-column tile grid gives ⌈N/32⌉ threadgroups that each walk all of K. Here a threadgroup (32 × 16
threads) owns 32 columns of an 8-row block and splits K into 16 strided slices: each thread accumulates all ≤ 8 rows
of one column over its slice (B reads coalesced across the simdgroup, A reads broadcast), then thread (x, y) sums
the 16 slices of row y through threadgroup memory and applies the epilogue.

### Steel GEMM (`gemm_steel.metal`: `lk_gemm`, `lk_gemm_splitk`)

Built on lokinfer's own tile core `kernels/gpu/lk_mma.h` (`lkm::Loader` / `BlockMMA` / `Gemm`, written 2026-12-03 when
the vendored MLX steel code was removed: docs/impl-notes/mlx-removal.md): the tile loop mirrors
steel's `GEMMKernel::run` (aligned fast path per tile, safe loads at the edges) without its function constants.
Configs: 64×64×16 and 32×32×16 tiles, 2×2 simdgroups (128 threads); `TB = true` instantiates the transposed-B
loader (`lk_gemm_nt_*`). Epilogue on the accumulators before the store: + bias, then gelu_tanh or ReLU, then
+ residual (`D = act(A·op(B) + bias) [+ R]`). The dispatcher (`runGemmSteel`) picks 32×32 tiles when the 64×64
grid would have fewer than 128 threadgroups; `swizzle_log` is 0.

**Split-K** (`lk_gemm_splitk`): grid z = split s computes `A[:, s·kc:(s+1)·kc] · B[s·kc:(s+1)·kc, :]` into plane s
of `[S, M, N]` with no epilogue (kc % 16 = 0, checked by the Python def). `add_bias_layernorm2_sk_f32_gpu` sums the
S planes while it loads them, adds bias + residual and produces both the new residual stream and its LayerNorm, so
the reduction costs no extra pass. Both kernels share `splitKEffective` (the consumer only knows M and N): when the
64×64 tiles already fill the GPU (≥ 48 tiles on the Mac; always on the iPhone, `kSplitKMaxTiles = 0`) the producer
runs MPS into plane 0 and the consumer reads one plane.

### f16 tensor-op GEMM (`f16_tensor.metal`: `lk_f16t_gemm`, `lk_f16t_gemm_swiglu`) [built 2026-11-07]

The M > 1 path of the Qwen3-ASR f16 optimized GEMM ops (`gemm*_opt_f16_gpu`, `gemm_swiglu_opt_f16_gpu`,
`rmsnorm_gemm*_opt_f16_gpu` for M > 1, `audio_cnn_opt`'s convs) on GPUs with neural accelerators: Metal 4 tensor ops
(`mpp::tensor_ops::matmul2d`, MetalPerformancePrimitives), half in, float accumulation (`relaxed_precision = false`),
the same fused epilogues as the steel f16 kernels (+ bias, GELU(erf), + residual, clamp; SwiGLU) on the float
accumulators, one rounding. Structure after MLX's NAX GEMM (mlx 0.33 `steel/gemm/nax.h`): no threadgroup memory, each
simdgroup owns a 32×32 output block held in the destination cooperative tensor of one
`matmul2d<(32, 32, 32), execution_simdgroup>` across the K loop, and fills the input cooperative tensors straight
from device memory each K step of 32; a `mem_none` threadgroup barrier every BK = 512 keeps the simdgroups in
lockstep. Tiles 64×128 (2×4 simdgroups) when its grid has ≥ 32 threadgroups, else 64×64 (2×2); 128×128 (4×4, MLX's
iPhone choice) only when forced: in-model on the iPhone 64×128 won (prefill 30 s 150.6 vs 165.3 ms, 300 s 1,922 vs
2,064, enc 300 s 565 vs 590; re-checked 2026-11-14 with today's kernels at >= 1473 rows: 128×128 still +8..+11 %).
MLX's swizzle (1 once the grid has > 3 row blocks; `f16.tensor_swizzle` forces it: 0 / 2 / 3 no gain on the phone,
2026-11-14); `_nt` variants for B^T (audio_cnn).

Large-row LM GEMMs on the iPhone (2026-11-14, I4.60f): MPS's NDArray matmul beats this kernel by ~1.5-2 % in-model at
>= 1024 rows (prefill 111 / 300 s), and our levers (tensor split-K, swizzle, 128×128) failed, so iphone-gpu routes the
[N, K] GEMMs with no epilogue or a residual (qkv / o / down) of the LM graphs there to MPS (`gpu.native_apple_kernels`
+ `f16.mps_gemm_min_rows = 1024`; encoder stays on this kernel). Path: `encodeMpsF16GemmNt` (kernels/gpu/mps.mm),
residual through MPS's third source (beta 1).

Selection (`f16_gpu.cpp`, at model load; `kTensorGemmDefault = true` since 2026-11-07 21:17, after the phone ran the
kernel slow tier and the Qwen model tests): on when the GPU is in the Apple10 family or later (A19 / M5 and newer: the
iPhone 18 Pro Max); the M2 Max keeps steel (tensor ops run on its shader ALUs there: 1.8–2.2× slower than steel at
M = 2048). `LOKINFER_F16_GEMM=tensor | steel` overrides (the Mac tests force it on, `tests/kernels/
test_f16_fused_gpu.py`'s `gemm_path`); `LOKINFER_F16T_TILE=128x128 | 64x128 | 64x64` forces a tile (tuning).

Two kernel flavours. The layout-agnostic one fills / reads the cooperative tensors element by element through
`get_multidimensional_index` (correct on any GPU: the Mac tests force it). `_nax` is MLX's scheme exactly: 16×16
register fragments in the neural accelerators' lane layout (4 contiguous halves per row: vector loads) copied into
`matmul2d<(16, 32, 16)>` operands; only correct where that layout holds (wrong on the M2). On the iPhone `_nax` is
~2× faster (the element-wise fills were the cost) and passes the same tests; `LOKINFER_F16T_KERNEL=generic | nax`
overrides the per-device choice (default: `_nax` on Apple10+, validated on the phone 2026-11-07), `naxr` adds `relaxed_precision = true` (MLX's setting) on the 128×128 GEMM: no gain
on the phone (qkv M = 401 0.932 vs 0.933 ms), so the f32-accumulation contract costs nothing.

iPhone 18 Pro Max, kernel bench (`bench_f16_fused_gpu.py --iphone --opt-only`, 2026-11-07, nominal → fair), ms:

| case | steel (2026-11-06) | tensor, layout-agnostic | tensor, `_nax` | `_nax` vs steel | `_nax` TF/s |
|---|---|---|---|---|---|
| gemm qkv M=44 [2048x4096] | 0.432 | 0.257 | 0.152 | 2.8× | 4.9 |
| gemm qkv M=401 [2048x4096] | 3.21 | 1.85 | 0.933 | 3.4× | 7.2 |
| gemm qkv M=2048 [2048x4096] | 13.1 | 8.38 | 4.24 | 3.1× | 8.1 |
| gemm_add o M=2048 [2048x2048] | 7.38 | 4.24 | 2.24 | 3.3× | 7.7 |
| gemm_swiglu M=2048 [2048x2x6144] | 39.8 | 24.2 | 13.4 | 3.0× | 7.7 |
| gemm_add down M=2048 [6144x2048] | 19.6 | 12.8 | 6.83 | 2.9× | 7.5 |
| gemm_bias enc qkv M=3900 [1024x3072] | 9.73 | 7.14 | 3.56 | 2.7× | 6.9 |
| gemm_bias_add enc o M=3900 [1024x1024] | 3.72 | 2.37 | 1.14 | 3.3× | 7.2 |
| gemm_bias_gelu enc fc1 M=3900 [1024x4096] | 13.3 | 9.09 | 5.92 | 2.2× | 5.5 |
| gemm_bias_add_clamp enc fc2 M=3900 [4096x1024] | 12.5 | 8.12 | 4.04 | 3.1× | 8.1 |

Two pitfalls (2026-11-07): (1) MLX copies 16×16 register fragments into the cooperative tensors assuming the
neural-accelerator lane layout; on the M2 that layout is different and every result was wrong. lokinfer fills and
reads the cooperative tensors through `get_multidimensional_index` (index 0 = column, 1 = row), so one kernel is
correct on both. (2) A BK loop nested around the K-step loop lost the accumulator between iterations on the M2 (only
the last K step survived); the kernel uses one flat K loop with the barrier every BK / 32 steps.

### Steel tile variants (`f16_fused.metal`: `lk_f16o_gemm[_swiglu]_<BM>x<BN>x<BK>_<WM>x<WN>[_nt]`) [built 2026-11-09]

Tuning knobs for the f16 steel GEMMs (plain + epilogues, transposed B, SwiGLU, transposed SwiGLU): settings
`f16.steel_small` (the tile for M < 1024 rows on the Mac: prefill chunks up to 1023 rows and the encoder's ~380-row
passes run entirely on it) and `f16.steel_big`, values `BMxBNxBK_WMxWN` from 32x32x32_2x2 (small default),
32x32x16_2x2, 32x64x16_1x2, 32x64x32_2x2, 64x32x32_2x2, 64x64x16_2x2, 64x64x16_1x2, 64x64x32_2x2 (big default),
and (2026-11-11, small-M shapes: few prompt rows x many weight rows, wider N per simdgroup) 32x128x32_1x4,
32x128x16_1x4, 32x64x32_1x2, 64x128x32_2x4, 64x128x16_2x4. Autotuned on the Qwen3-ASR LM layer (unpack + f16 GEMM
path) at 44 / 100 / 401 rows: the default 32x32x32_2x2 wins every shape (the new tiles +4 to +58 %).
Why: MLX uses 64x64x16 (2x2) for half GEMMs on M2 Pro / Max-class GPUs, 64x32x32 for transposed B elsewhere; our BK = 32
was chosen on one plain [2048 x 2048] @ [2048 x 4096] GEMM. Tests: tests/kernels/test_f16_steel_tiles.py (every tile in
both slots on all four kernels vs float64, odd shapes: 104 passed). In-model sweep (`prof-lokinfer tune`): pending a
quiet GPU.

Partial last M tile (2026-11-13, `f16.steel_shift_m`, Qwen mac-gpu default): the last row tile, when partial and
M >= BM, is moved up to end at row M so it runs the aligned loop (no load_safe per K step), recomputing the overlap and
storing only its own rows (store_result_slice). In lk_f16o_gemm, lk_f16o_gemm_swiglu and lk_f16o_gemm_sk_nt. Prefill
T = 50 / 90 / 149 / 401: -7.4 / -5.6 / -2.9 / -1.1 %.

### f16 GEMVs on [N, K] weights (`f16_fused.metal`: `lk_f16o_[rms_]gemv_nk_*`) [built 2026-11-09; in-model speed pending]

Ops `gemm_add_nk_opt_f16_gpu`, `rmsnorm_gemm_nk_opt_f16_gpu`, `rmsnorm_gemm_swiglu_nk_opt_f16_gpu`: the Qwen3-ASR LM's
GEMMs with the weights in HF Linear's own layout `[N, K]` (`models/qwen3_asr/model.py: fold_nk`, written once; the
GPU's optimized LM uses them by default). M = 1 (decode): one simdgroup per R output columns (SwiGLU: R gate rows and
R up rows), SG simdgroups per threadgroup, each lane loading 16 contiguous halves (32 B) of a weight row per step,
`simd_sum` at the end; the rms variants normalize the row into threadgroup memory first (`lk_f16o_rms_gemv`'s
prologue). Odd K (rows not 8-byte aligned) takes a scalar path. M > 1: the steel / tensor-op GEMMs with B transposed
(`_nt`; the SwiGLU GEMMs got `_nt` variants in all three flavours). Shape: `RuntimeOptions` `f16.gemv_nk` = 4x2
(default), 8x2, 4x4, 2x4.

Why: the `[K, N]` GEMV streams 128-byte column strips over K rows 4–24 KB apart with 8-byte loads; MLX and llama.cpp
stream `[N, K]` rows. Microbench (M2 Max, 2026-11-09, 28 distinct weights per decode shape so every read is DRAM;
scratchpad `gemv_layout.mm`), best `[K, N]` -> best `[N, K]`: qkv 2048x4096 310 -> 356 GB/s, gate|up 2048x12288
342 -> 373, o 2048x2048 292 -> 313, down 6144x2048 325 -> 342; about -0.7 ms per Qwen3-ASR decode step if it holds
in-model. Correctness: tests/kernels/test_f16_nk_gpu.py (165 cases vs float64, every shape and GEMM family); decode
logits vs the `[K, N]` LM max |diff| 0.009 (|logit| <= 8.8), same argmax. **In-model (2026-11-09, alternating
pairs): decode C = 480 −2.6 % with the separate rmsnorm dispatch (+7 % with the in-threadgroup prologue), prefill
10 / 30 s +2 %.** Not the default (too small for a prefill regression); `lm_weights="nk"`.

### K-split f16 GEMVs on [N, K] weights (`f16_fused.metal`: `lk_f16o_[rms_]gemv_ks_<SG>x<R>[_swiglu]`) [built 2026-11-13, Qwen Mac GPU default]

Why: the user's rule "beat llama.cpp in every shape" (I4.48). llama.cpp's own decode GEMV, `kernel_mul_mv_f16_f32_4`
(b12125, compiled from its source into a standalone metallib and dispatched with its exact function constants and
grid: 2 rows per threadgroup, 4 simdgroups splitting K, each lane 16 contiguous halves), beat every GEMV we had on cold
Qwen decode weights (distinct copies >= 256 MB, variants interleaved in the same command buffers, GPU timestamps):
our [K, N] `gemv_c*` +5 to +27 %, our [N, K] `gemv_nk_*` +0 to +4 %. The difference is structural: our [N, K]
simdgroups own whole rows and loop over all of K, so a row is streamed by one simdgroup (4 passes at K = 2048); with K
split across the threadgroup, every row is one pass by 4-8 simdgroups (4x more requests in flight).
Kernel: NR rows per threadgroup; simdgroup s reads the K blocks s, s + SG, ... of 512 halves (lane: 16 contiguous
halves = 32 B per row), float sums, `simd_sum`, the SG partials per row through threadgroup memory; our epilogues
(residual add, SwiGLU rows n and n + N, the rmsnorm prologue variant). Needs K % 16 == 0 and 8-byte-aligned rows (the
host falls back to `gemv_nk_4x2` / `rms_gemv_nk_16x4`). Setting `f16.gemv_nk = ks<SG>x<R>` (docs/runtime.md).
Cold-weight microbench vs llama.cpp's kernel (M2 Max): q / o 2048x2048 ks8x1 -5.7 %, k / v 2048x1024 ks4x1 -10.2 %,
qkv 4096 -3.7..-4.1 %, gate / up 6144 -3.8 %, gate|up 12288 -3.3 %, down (K 6144) -7.9 % (377 GB/s). In-model (Qwen
decode, interleaved with llama.cpp f16 Metal, 3 rounds): -2.5..-12.5 %. Tests: tests/kernels/test_f16_nk_gpu.py
(ks variants incl. the fused rmsnorm one; 330 passed). Harness: the session's gemv_vs_llama.swift (llama metallib from
ggml/src/ggml-metal/kernels/mul_mv.metal with -I ggml/src).
One-pass rmsnorm variant `lk_f16o_rmsi_gemv_ks_<SG>x<R>[_swiglu]` (f16.rms_gemv_fused = 2): the K-split threadgroup
reads all of x once, so each lane also accumulates x^2 and feeds x * gamma to the dots; the epilogue scales by
r = rsqrt(sum / K + eps). Replaces the separate rmsnorm dispatch before qkv and gate|up: decode -4 % in-model; closer
to exact math than the two-step path (no half-rounded normalized row). The threadgroup-prologue variant
(f16.rms_gemv_fused = 1) is +14..+23 % here.

### Decode GEMVs at the bandwidth ceiling; when a tie is acceptable (2026-12-01, Llama 3.1 8B, M2 Max)
- The `v8` K step (8 halves per lane per step; `ks<SG>x<R>v8`, `<SG>x<R>v8` / `v4` nk kernels): fewer registers
  (22-39 GPRs vs 35-106), -10..-15 % GPU energy at equal speed; Llama Mac default `ks4x4v8`.
- Race decode GEMVs as dependent chains (rms + gate|up + SwiGLU -> down + residual), never as a batch of independent
  GEMVs: MLX's concurrent encoders overlap independent kernels and the batch measures dispatch concurrency.
- Chained, the gate|up / down GEMVs of every engine run at ~338 GB/s; a pure read (MLX row sum) reaches ~357 GB/s; six
  structurally different lokinfer kernels (K split 4x4 / 8x4 / 8x2 at V 8 / 16, MLX-layout nk 8x4 / 8x8 at V 8 / 4)
  all land within 0.5 %. A whole-MLP fusion (gate|up -> down) was measured at 0 % on Qwen decode (phase 2,
  impl-notes/phase2-fusion-and-io-audit.md: no byte saving, only one dispatch).
- **Rule (user, 2026-12-01): a tie with the references is acceptable for a kernel only at a proven hardware ceiling**:
  the limit measured directly (pure read / pure FMA kernel), the references measured at the same limit, and the best
  attempts (structurally different kernels, fusions) giving no improvement beyond ~1 % (could be noise). Without that
  proof, a tie is not done.

### 8-bit weights: MLX affine int8, group 64 (`f16_fused.metal` `lk_q8_*`, `f16_tensor.metal` `lk_f16t_gemm*_q8*_nax`) [built 2026-11-17, Llama 3 8-bit]

Weights q u8 [N, K] + scales / biases f16 [N, K / 64], `w = s * q + b` (docs/models/llama3-8bit.md). Paths:
- **M = 1** `lk_q8_gemv_ks<SG, R>` (`f16.q8_gemv`, 8x1): the f16 K-split GEMV with 16 bytes per lane per step (a quarter
  group) and `acc = fma(s, sum(x q), fma(b, sum(x), acc))` in float; 94 % of the decode bound on the M2 Max. An
  rmsnorm folded into it (`lk_q8_rmsi_gemv_ks`) was 14 % slower: the int8 GEMV is already ALU-heavy.
- **2-16 rows** `lk_q8_gemm_fr<NT, RT>`: llama.cpp PR #29869's few-row MMA (int8 straight into 8x8 float fragments, K
  split across simdgroups); a lane's 16 bytes per 64-chunk are one group. 8B prefill 16: 155 -> 40 ms.
- **17-1024 rows, Mac** `lk_q8_gemm<BM, BN, BK, WM, WN, SWIGLU, HD, OT>`: steel's A loader + MMA with a B loader that
  dequantizes 8-16 bytes per thread per K tile to half in threadgroup memory (MLX qmm_t's design); 64x64 tiles from 64
  rows (32x32 dequantizes each weight 4x at M = 128: +16 %). Tried without a gain: next-tile prefetch, exact half
  dequant (bit-identical, ALU not the limiter), 128-row tiles, split-K (`lk_q8_gemm_sk`).
- **17-1024 rows, Apple10+** `lk_f16t_gemm_q8_nax`: the w12 tensor kernel with int8 B fragments; the shared-B-tile
  variant (`lk_f16t_gemm_q8s_nax`) was slower (the int8 dequant is cheap). iPhone 3B prefill 128: 287 -> 107 ms.
- **above 1024 rows**: `dequant_q8` into an f16 scratch + the f16 GEMM (its traffic amortized over the rows).
- **gate|up SwiGLU**: one float-output GEMM over the 2N rows (`lk_q8_gemm_*_f32`, `lk_f16t_gemm_q8_nax_*_f32`) +
  `lk_f16o_swiglu_rows` (`f16.q8_swiglu_split`): the fused two-K-loop kernels ran at 5.7 vs 7.7 TF/s on the iPhone.
Every M > 1 path computes `x @ f16(w)^T` (`half(fma(s, q, b))`, the `dequant_q8` value). Certified 8-bit LM head:
`lm_head_argmax_cert_q8_opt` (docs/models/llama3-8bit.md).

### 4-bit weights: MLX affine 4-bit, group 64 (the 8-bit kernels with `BITS = 4`: `lk_q4_*`, `lk_f16t_gemm*_q4_nax*`) [built 2026-11-18, Llama 3 4-bit]

q packed u8 [N, K / 2] (byte i = values 2i low nibble, 2i + 1 high), scales / biases as 8-bit (docs/models/llama3-4bit.md).
Each 8-bit kernel takes a `BITS` template parameter; only the weight read changes:
- **M = 1** `lk_q8_gemv_ks<.., 4, VPL>`: MLX's no-shift nibble dot (x pre-scaled by 1, 1/16, 1/256, 1/4096 against
  nibbles masked in place in `ushort`s, exact). Bytes in flight matter more than at 8 bits: 8 B per lane x 1 row (the
  8x1 shape) read 110-171 GB/s; `f16.q4_gemv` / `f16.q4_gemv_swiglu` (own settings) 4x4 = ~300 GB/s; `v32` (32 values
  = 16 B per lane per row) 4x2v32 = 328-340 GB/s on the SwiGLU GEMV (the Mac llama3 setting). 8-row and v32 x 8-row
  SwiGLU shapes spill. `lk_q4_rmsi_gemv_ks` (rmsnorm folded) exists, opt-in, no gain.
- **2-16 rows** `lk_q8_gemm_fr<.., 4>`: 8 bytes per lane = the same 16 values of the group.
- **17-1024 rows** Mac `lk_q8_gemm<.., 4>` (`LkQ4LoaderB`: 8 nibbles per word, float or exact-half dequant);
  Apple10+ `lk_f16t_gemm_q8_nax<.., 4, HD>` (a `ushort` of 4 nibbles per fragment row; HD = exact half dequant, -2 %,
  iPhone llama3 setting). A 128 x 128 tile and MLX's staged dequantize-once tile were both 2x slower here.
- LM head `lk_q4_gemv_ks_4x4_f32` (368-370 GB/s); embedding `lk_q4_embedding`; certified rescore
  `lk_q4_cert_rescore_ks_8` (exists, but at 4 bits the dense head + argmax is faster: the 6-bit screen tables are
  larger than the head).

### Q8_0 weights: llama.cpp GGUF, blocks of 32 (the 8-bit kernels with `BITS = 80`: `lk_q80_*`, `lk_f16t_gemm*_q80_nax*`) [built 2026-11-19, Llama 3 GGUF ports]

q int8 [N, K] (signed) + one f16 scale d per 32 values, `w = d * q`, no bias: llama.cpp's 34-byte blocks repacked
planar at fold time (`models/llama3/model.py fold_checkpoint_gguf`; lossless, the same 8.5 bits per weight; the
interleaved blocks are only 2-byte aligned). Every 8-bit kernel takes `BITS = 80` (`lk_qgs(BITS)` = 32 values per
scale): `char4` instead of `uchar4` loads, no `b * sum(x)` term; a 16-value lane slice / an 8-, 16- or 32-byte loader
segment always lies in one block. The ops `*_q80_opt` take `(x, q, scales, ...)` and pass the scales in the kernels'
biases slot too (never read), so the host code is the q8 ops' with `bits = 80` (`prepareQBits`); own settings
`f16.q80_gemv`, `f16.q80_half_dequant` (exact `(q ^ 0x80) | 0x6400 - 1152` + one half multiply), `f16.q80_swiglu_gu`,
`f16.q80_tensor_tile`, `f16.q80_tensor_small_rows`, `f16.q80_rms_gemv_fused`; every other `f16.q8_*` applies.
Tests: `tests/kernels/test_q80_gpu.py` (every path / option vs float64; Apple10+ variants with `--device=iphone`).

### Few-row f16 GEMM on [N, K] weights (`f16_fused.metal`: `lk_f16o_gemm_fr_<NT>x<RT>[_swiglu]`) [built 2026-11-16, Llama default Mac + iPhone]

2 <= M <= 16 activation rows (small prefills, verify / speculative steps), `f16.gemm_few_max_rows` (default 0 = off;
Llama 3 `runtime_options.json` 16 on both devices). The structure of llama.cpp's `kernel_mul_mv_mma` (pinned b12125,
kernels/mul_mv_mma.metal, PR #29869): 8x8 float simdgroup MMA, weights loaded straight from device memory into the A
fragments (each lane 16 contiguous halves of one row per 64-wide K chunk: no threadgroup staging, no barrier in the K
loop), activations (f16) converted into the B fragments, the threadgroup's NSG simdgroups splitting K (chunks sg,
sg + NSG, ...), one reduction of the partial 8·NT x 8·RT tiles through <= 16 KB of threadgroup memory, residual or
SwiGLU (gate and up tiles in the same pass) in the store. Tiles (host, `encodeFewRows`): RT = 2 above 8 rows; NSG 16
up to N = 6144 else 8, halved while above K / 64; NT from 4, halved while fewer than 128 threadgroups or the
reduction tile would exceed 16 KB. Needs K % 64 == 0 and 16-byte-aligned x / w (else the steel / thin path).
Measured: Llama 3.1 8B prefill 16 on the M2 Max 68.9 -> 45.5 ms (steel 32x32 tiles before: half of each M tile
wasted, ~230 GB/s); Llama 1B iPhone prefill 16 24.0 -> 23.3 ms (vs the thin tensor-API GEMM). Tests:
tests/kernels/test_f16_nk_gpu.py (variant `f16.gemm_few_max_rows=16`).

### 12-bit weights ("w12": `lk_f16o_[rms_]gemv_w12_*`, `lk_f16o_gemm_w12_*`, `lk_f16o_w12_unpack`, `lk_f16o_lm_head_w12_*`, `lk_f16o_embed_w12`) [built 2026-11-09; Qwen3-ASR GPU default 2026-11-09 ~20:30 .. 2026-11-13, opt-in since (user): docs/models/qwen3-asr.md "12-bit weights (opt-in)"]

Qwen3-ASR's checkpoint is bf16, so its f16 weights have their low 3 mantissa bits zero (all but 0.12 %: bf16 values in
f16's subnormal range fill them), and every LM weight has |w| < 2 (f16 exponent <= 15). Entropy over the LM weights:
exponent 2.62 of 5 bits, sign + mantissa 7.99 of 11, order-0 10.55 of 16. A 12-bit format holds them exactly:
`hi` u8[N, K] = sign, 4-bit exponent, top 3 mantissa bits; `lo` u8[N, K/2] = 4 more mantissa bits (element 2j in the
low nibble); decode = `s 0 eeee mmmmmmm 000` (3 shifts / masks per weight); the rest goes into an exact per-row
correction list (rowptr i32[N + 1], cols i16[E], delta f16[E] = w - approx, exactly representable). Lossless:
`lokinfer.w12_pack` / `w12_unpack` round-trip bit for bit; a matrix with |w| >= 2 stays f16. Qwen3-ASR: `fold_w12`
(12.7 s once, LM weights 2.0 GB instead of 2.8, 1,670,969 corrections ≈ 3 per row).

Kernels / ops: decode (M = 1) GEMVs on the planes + corrections, with the rmsnorm as a separate dispatch
(`f16.rms_gemv_fused` = 0, default: in-threadgroup normalization cost 12–16 % on qkv / gate|up because the [N, K]
GEMVs run 8–16x more threadgroups); prefill (M > 1): `lk_f16o_gemm_w12_*` (steel with a B loader unpacking 12-bit
tiles) up to `f16.w12_direct_max_rows` (32) rows, above that `lk_f16o_w12_unpack` into a scratch f16 [N, K] + the f16
GEMM. `build_generate(lm_weights=...)`: "w12" (planes only), "w12u" (planes only, the next layer's weights unpacked
right after this layer's gate|up GEMM), "w12f" (planes + an f16 copy: duplicates the weights, tests only).

**Measured (M2 Max, in-model, alternating pairs in one process, 2026-11-09)**, vs the default [K, N] f16 LM:

| case | [K, N] f16 | w12 | w12u |
|---|---|---|---|
| decode C = 480 | 11.7–11.9 ms | 9.9 (−15.5 %) | 9.9–10.1 (−15.3 / −16.4 %) |
| prefill 10 s (M = 149) | 62.0 ms | 73.2 (+18 %) | 74.1–74.7 (+19–20 %) |
| prefill 30 s (M = 401) | 168–171 ms | 182 (+8.3 %) | 180–183 (+5–7.5 %) |

Per GEMM (gate|up [12288 x 2048], ms; f16 / unpack + f16 / direct 32x32 / direct 64x64): M = 64 0.77 / 0.81 / 0.82 /
0.81, M = 149 1.15 / 1.38 / 1.75 / 1.92, M = 401 2.60 / 2.82 / 4.07 / 3.82. The direct GEMM first ran 3x slower
(12.6 ms): an accumulator picked through a runtime-selected reference (`pass ? acc1 : acc0`) left the registers;
static accumulators fixed it. Overlapping the next layer's unpack with the gate|up GEMM (w12u) did not hide it:
with the corrections in the unpack dispatch the unpacks are barrier-free (224 instead of 336 barriers per prefill 30 s
call) but the time stayed: the ~4 GB of unpack traffic per prefill call competes with the GEMMs.

**Verdict, updated 2026-11-09 ~20:30 (user: "be autonomous, what's best E2E"): w12 is the GPU default** (2026-11-13, user: disabled for now, opt-in via `lm_weights="w12"` / `LOKINFER_QWEN_W12=1`) (planes
only, no weight duplication). Measured e2e kn -> w12 (alternating processes): Mac 5 s 291 -> 272 ms (−6.5 %), 30 s
~1255 -> ~1130 (−10 %), 300 s 16.1 -> 14.1 s (−12.6 %); iPhone 5 s 781 -> 653 ms (−17 %), 30 s 3030 -> 2438 (−20 %),
300 s 41.3 -> 38.6 s. Prefill pays a constant full unpack (Mac ~10 ms per call, iPhone ~38 ms), net positive from
~7 decoded tokens. iPhone s300 lands on the documented f16 near-tie at token 48 (accepted, qwen3-asr.md).

**Tied embedding / LM head in w12 (2026-11-09 ~21:10)**: the [151936, 2048] table (0.62 GB in f16, 23 % of a decode
step's bytes) is folded to planes too (`embed.w12.*`, 369,316 corrections, packed in 8192-row chunks); the gather is
`lk_f16o_embed_w12` (exact rows, one thread per 8 weights, the row's corrections applied in place) and the head
`lk_f16o_lm_head_w12_<SG>x<R>` (the w12 GEMV body with float output, the last row bound at its offset; setting
`f16.lm_head_w12`, default 8x4; 8x2 equal). The f16 table is then never captured. Mac head 1.70 -> 1.26 ms (373 GB/s,
99 % of SOL), decode 30 s 10.0 -> 9.7 ms, e2e 5 s 262 -> 254 ms; iPhone decode 30 s 27.06 -> 25.36 ms (−6.3 %), e2e
5 s 651 -> 624 (−4.2 %), 30 s 2436 -> 2333 (−4.3 %). A/B: `--lm-weights w12-f16head`.

**Corrections after the K loop (2026-11-11, `f16.w12_corr_after`)**: the direct GEMM's B loader patched each row's
corrections into the unpacked tiles through a per-row cursor (registers + a compare per segment); now the loader only
unpacks and `lko_w12_corr_after` adds x[m][c] * delta for each thread's own accumulator elements after the K loop
(steel BlockMMA layout), in float. LM layer (4 w12 ops), Mac: direct 10-15 % faster at every row count (44 rows 1.83
-> 1.60 ms, 401 rows 9.11 -> 8.11); with BK 64 it beats unpack + f16 up to ~50 rows (33 rows −9.2 %, 50 rows −6.6 %;
64+ rows unpack wins) -> Mac tuned settings `f16.w12_corr_after` 1, `f16.w12_bk` 64, `f16.w12_path` `rows<=50:direct;
*:unpack`: prefill 2 s (T = 50) GPU busy 48.2 -> 43.1 ms (−10.5 %). Found on the way: the 64x64x64 tile's loader (32
weights per thread) filled only 16 and read garbage (NaN; reachable only with BK 64 at >= 1024 rows): fixed, and
tests now cover BK 64 and both correction placements.

**12-bit tensor-op GEMM on Apple10+ (2026-11-10)**: `lk_f16t_gemm[_swiglu]_w12_nax_{64x128,64x64}` (f16_tensor.metal)
is the `_nax` GEMM with its B fragments unpacked from the planes as they load (per lane: one u32 of hi + one u16 of lo
per row for 4 consecutive k) and the corrections added after the K loop, in float, to each lane's own output columns
(x[m][col] * delta for that row's corrections), before the SwiGLU / residual epilogue. Used for 33..112 rows
(`f16.w12_tensor`, `f16.w12_tensor_max_rows`), N % 64 == 0, K % 32 == 0; iPhone vs unpack + f16 GEMM: T = 50 / 90 /
149 / 401 / 2048 = −34.6 / −9.3 / +11 / +43 / +77 % (each 64-row tile re-unpacks B, so the unpack work grows with M;
64 rows per simdgroup was +70-89 %, registers). Recorded: iPhone prefill 2 s 78.0 -> 50.7 ms, 5 s 88.4 -> 80.7.
On the iPhone the full unpack is 41 ms of prefill 30 s (22 %) above that range.

The earlier verdict (kept for the record): not the default; decode-heavy uses could opt in. What would make it a pure win: a
dequantizing GEMM that costs ~nothing at M = 100–2048 (cheaper unpack: two weights per 32-bit op; unpack amortized
over 64+ rows of A), so prefill never needs an f16 [N, K] copy. Diagnostics (gate|up, M = 401, ms): the direct
GEMM with the unpack replaced by a plain bit copy (wrong values) still takes 3.77 (4.07 with it, f16 2.61): the loads,
not the unpack ALU, are the limit; a 64-wide K tile (`f16.w12_bk` = 64: 64 B hi + 32 B lo per row per tile) gets
3.61–3.96. Next idea: MLX's quantized-matmul loaders (qmm) as the model for a 12-bit B loader. Correctness: tests/kernels/test_f16_w12_gpu.py
(76 cases), Qwen model tests `gpu-w12`, decode logits vs [K, N] max |diff| 0.0037.

### MPS on lokinfer's encoder (`mps.mm`)

`MPSNDArrayMatrixMultiplication` (α = 1, β = 0), prepared once per op, encoded with
`encodeWithMTL4CommandEncoder` into lokinfer's own Metal 4 compute encoder (no separate command buffer). Operands
are `MPSNDArray`s wrapping the existing buffers (`preferPackedRows`, no copy); NT uses a `[N, K]` descriptor with
dimensions 0 and 1 transposed. Metal 4 command buffers don't retain resources, so the arrays are kept alive by the
GPU context until the segment completes.

### rmsnorm sums of squares (`*_w12_ss` ops, decode) [built 2026-11-11, opt-in `f16.rms_ss`]

A decode step runs two standalone rmsnorm dispatches per LM layer (before qkv and gate|up): 56 of its 256
dispatches. Timing-only bound (skip them, wrong results; GPU busy, alternating `overhead --ab`): −0.31 to −0.57 ms of
~9.8 ms (3-6 %, the spread is the daytime noise). The barrier-free fused GEMV (`f16.rms_gemv_fused`) loses it all:
split into its parts, the g * x in its dot loop costs ~0, the per-simdgroup re-reduction of x (2048 simdgroups x 4
KB after the dot loop) all of it. So the sum of squares now comes from the op that produced x: `gemm_add_w12_ss`
(the residual GEMV) returns ss f32[N + 1] and `rmsnorm_gemm[_swiglu]_w12_ss` takes it after x
(`lk_f16o_gemv_w12_ss` / `lk_f16o_rmsss_gemv_w12`, f16_fused.metal). Two ways to finish the reduction:
- `f16.rms_ss = 1`: each producer threadgroup writes its partial, the last to arrive (device-scope fence + counter in
  the op's private memory, reset by it) sums them in a fixed order into ss[0]; the consumer reads one float.
  Measured: no gain (busy +0.6 % to +1 % vs off): the fence + atomic cost ~5.7 us per producer (a variant without it,
  reading a garbage ss[0], timing only, landed on the bound).
- `f16.rms_ss = 2`: partials only; every consumer simdgroup sums them (loaded before its dot loop): +2.4 % to +4.5 %.
Correct and deterministic (tests: the producer's y is bit-identical to gemm_add_w12, three calls per model for the
counter reset; Qwen model tests pass with 1 and 2). The Qwen graph uses the `_ss` ops; default 0 runs the plain
kernels, so a quiet-machine A/B is one setting away. Gamma folded into the weights instead is out (LM norm gammas
span 1e-6 .. 153: w12's |w| < 2 and f16 range).

### Decode GEMVs (`kokoro_tok.metal`, `vision.metal`)

- `lk_gemv4_c{CW}` (`gemv4_*`): one 256-thread threadgroup per `4·CW` output columns; thread = (float4 column
  `tid % CW`, K slice `tid / CW`), so 256/CW K slices each read CW consecutive float4 per W row, unrolled 4 rows deep
  with 4 independent accumulators. Partials reduce by `simd_shuffle_xor` within a simdgroup, then through
  threadgroup memory; bias / gelu_tanh / residual fused. Every CW variant's pipeline is prepared; the run picks one.
- `lk_gemv` (`gemv_*`): one 256-thread threadgroup per 32 columns, lane = column (coalesced 128-byte reads of each W
  row), the 8 simdgroups split K, partials summed in threadgroup memory.
- `lk_gemv_rows` (`gemv_rows_f32_gpu`): W `[N, K]`, one simdgroup per row (8 rows per threadgroup), float4 dots,
  `simd_sum`.
- `lk_rowdot` (`gemv1_*`): a GEMV with one output column: one 256-thread threadgroup per row of x, SIMD reduction,
  `+ b[0]`, optional sigmoid.

### Runtime-dispatched GEMMs (`transformer_gpu.cpp`)

`build_generate` compiles one graph with symbolic T for both prefill and decode. `gemm_auto_f32_gpu` /
`gemm_auto_bias_gelu_f32_gpu` prepare the kernels they delegate to and choose per call from the runtime M: M = 1 →
`gemv4` (auto cw, fused bias + gelu), else MPS, followed for the gelu variant by `bias_gelu_f32_gpu` in place.

## 3. Measured performance

All numbers as recorded; where a source gives an end-to-end model time rather than a kernel time it says so.

### CPU

| what | device | case / shape | result | source |
|---|---|---|---|---|
| Accelerate `cblas_sgemm`, 1 thread | Mac (LPM) | M ≥ 64 | ~1.0–1.1 TF/s | [research-kernels.md §1.1](../impl-notes/research-kernels.md) |
| Accelerate, its own threading / 3 concurrent 1-thread streams | Mac (LPM) | – | ~2.0 / 3.4 TF/s aggregate | same |
| Accelerate default threads vs 1 thread vs NEON 8×12 (1T) | Mac (LPM) | 512×768×768 | 858–1985 / 973–1108 / 66 GF/s | same |
| same | Mac (LPM) | 64×768×768 | 1093 / 907 / 60 GF/s | same |
| same | Mac (LPM) | 200×1024×512 (LSTM W_ih over T) | 812 / 374 / – GF/s | same |
| same | Mac (LPM) | 1×768×768 (GEMV via sgemm) | 137 / 145 / – GF/s | same |
| `cblas_sgemv` | Mac (LPM) | 768×768 / 1024×256 / 50256×768 | 11.5 µs (206 GB/s) / 7.9 µs / 3.6–4.2 ms (37–43 GB/s) | [research-kernels.md §1.5](../impl-notes/research-kernels.md) |
| GPT-2 CPU GEMMs | iPhone | prefill T = 128, before row blocks | 20.5 ms, 1.06 TF/s; LM head 1.6 ms (154 MB at ~100 GB/s) | [gpt2.md](../models/gpt2.md) |
| single SME stream | iPhone | GPT-2 shapes | ~1.5–1.9 TF/s | [gpt2.md](../models/gpt2.md) |
| P-cluster SME unit | iPhone | FMOPA-only microbench | ≈ 2.0 TF/s | [iphone-cpu-sme2.md](../impl-notes/iphone-cpu-sme2.md) |
| `gemm_accel_f32_cpu` 4 row blocks (e2e) | iPhone | GPT-2 prefill T = 128 / 512 | 26.7 → 23.0 ms / 80.1 → 77.4 ms | [gpt2.md](../models/gpt2.md), `gemm.cpp` |
| K-split decode GEMVs (e2e decode step) | Mac / iPhone | GPT-2 decode | 10.9 → 7.9 ms / 6.2 vs 6.0 ms (wash) | [gpt2.md](../models/gpt2.md), `gemm.cpp` |
| GPT-2 CPU dashboard (e2e) | Mac / iPhone | T = 128 / 512 / decode | 26.3 / 69.5 / 7.92 ms; 23.16 / 75.06 / 5.46 ms | [gpt2.md](../models/gpt2.md) |
| generic iPhone row blocks (2 vs 4 vs MT Accelerate) | iPhone | ALBERT-like encoder T = 59 / T = 141 | 8.9 / 9.8 / 11.0 ms; 18.4 / 20.7 / 18.7 ms | `gemm.cpp` (A/B 2026-11-01) |
| ALBERT QKV `[59,768]×[768,2304]` | Mac | in model vs alone | 224 µs vs 112 µs | `gemm.cpp` comment, [todo.md](../todo.md) M6 |
| ALBERT fused QKV vs 3 GEMMs | Mac | T ≈ 60 | ~112 µs vs 3 × 117 µs | `models/kokoro/model.py` |
| ALBERT GEMMs (prof) | Mac | Kokoro app59f | 0.6–0.93 TF/s | [todo.md](../todo.md) M6 |
| MNIST `cpu-accelerate` | iPhone | B = 1 / 64 / 1024 | 1.5 / 11.2 / 161 µs (ExecuTorch 1.7 / 12.1 / 173); ~1.4 TF/s at B = 1024 | [mnist-mlp.md](../models/mnist-mlp.md) |
| MNIST Accelerate vs PyTorch CPU | Mac (LPM) | B = 1 / 1024 | 0.004 vs 0.027 ms / 0.43 vs 0.77 ms | [mnist-mlp.md](../models/mnist-mlp.md) |
| style projections batched | Kokoro | – | 151 → 77 GEMM calls (time was small) | [todo.md](../todo.md) M3 |
| LSTM basic (sequential directions) | Mac | 130 / 512 / 1101 steps × 640 | 4.1 / 14.6 / 31.9 ms (torch 5.0 / 18.4 / 40.2); ~29–31.5 µs per step | [m2-conv-proof.md](../impl-notes/m2-conv-proof.md) |
| LSTM fused (directions concurrent, vectorized gates) | Mac (LPM) | Kokoro rand510, all LSTMs | 150 → 51 ms | [todo.md](../todo.md) M3 |
| LSTM step (CPU) | – | 1 MB w_hh from L2 + gates | ≈ 8–12 µs | [todo.md](../todo.md) M2 |
| `lstm_bidir_t` (SME2 / transposed sgemv) | iPhone / Mac | T = 59; T = 161 | 0.51 → 0.39 / 0.74 → 0.52 ms; 1.22 → 0.90 / 1.66 → 1.05 ms | [iphone-cpu-sme2.md](../impl-notes/iphone-cpu-sme2.md) |

### GPU

| what | device | case / shape | result | source |
|---|---|---|---|---|
| MPS f32 | Mac (LPM) | 512×768×768 / 64×768×768 / 512×3072×768 / 2048³ | 5.7 / 0.46 / 2.4 / 8.0 TF/s | [research-kernels.md §2.1](../impl-notes/research-kernels.md) |
| steel GEMM through lokinfer's runtime | Mac | 128 × 132 096 × 1 408 | 5.45 ms, 8.7 TF/s (MLX matmul 7.3) | [m2-conv-proof.md](../impl-notes/m2-conv-proof.md) |
| old simple kernel (code comment) | Mac | – | ~1.5 TF/s | `gemm_steel.metal` header |
| steel vs 32×32 tiled (`gemm_bias_f32_gpu`) | Mac | M = 64..1024 | steel 1.2–1.9× faster | `kokoro_lc.cpp`, [todo.md](../todo.md) M6 |
| small-M kernel | Mac | MNIST 784→128 at M = 1 | 192 µs (32×32 tiles, 4 threadgroups) → small-M kernel | `gemm.metal`, [profiling.md](../profiling.md) |
| MNIST GPU (e2e) | Mac | B = 1 / 64 / 1024 | 0.205 / 0.257 / 0.152 ms (torch MPS 0.306 / 0.430 / 0.390) | [todo.md](../todo.md) M6 |
| MNIST GPU (e2e) | iPhone | B = 1 / 64 / 1024 | 0.27 → 0.13–0.14 ms; 0.37 → 0.09–0.28 ms (noisy); steel 0.49–0.52 vs tiled 0.43 ms at B = 1024 (MLX Swift 0.26) | `kokoro_lc.cpp`, [todo.md](../todo.md) M6 |
| MPS on GPT-2's N = 768 projections | Mac | T = 128 (24 tiles of 64×64) | 4–4.5 TF/s | [gpt2.md](../models/gpt2.md) |
| split-K N = 768 projections | Mac | GPT-2 T = 128, 24 GEMMs | 2.0 → 1.55 ms; e2e 5.45 → 4.95 ms (dashboard 4.99) | [gpt2.md](../models/gpt2.md), `transformer_gpu.cpp` |
| split-K vs MPS | iPhone | GPT-2 T = 128 (e2e) | 11.89 vs 11.43 ms (MPS kept) | same |
| MPS vs steel (e2e) | Mac | GPT-2 prefill T = 512 | 23.5 vs 26.1 ms | `models/gpt2.py` |
| `gemv4` vs MPS (e2e decode step) | Mac / iPhone | GPT-2 decode | 2.05 vs 2.7 ms / 5.6 vs 6.9 ms | `models/gpt2.py` |
| `gemv4` decode GEMVs | Mac | GPT-2 decode, all GEMVs | MPS 1.34 → 1.17 ms | [gpt2.md](../models/gpt2.md) |
| `gemv4` cw (e2e decode, P = 512) | Mac / iPhone | cw 4 vs 8/16, MPS / cw 8 vs 4, MPS | 2.2 vs 2.6, 2.8 ms / 5.60 vs 6.01, 6.91 ms | `transformer_gpu.cpp` |
| `lk_gemv` vs MPS (e2e decode) | Mac | GPT-2 decode | 5.2 vs 3.6 ms | `models/gpt2.py` |
| MPS LM head (`gemm_nt`) | Mac | GPT-2 decode | ~385 GB/s | [gpt2.md](../models/gpt2.md) |
| `gemm_auto_*` in `build_generate` (e2e decode) | Mac | P = 512 | 6.0 → 2.05 ms (= `build_decode` 2.07) | [gpt2.md](../models/gpt2.md) |
| naive GPU GEMV (research, not lokinfer's kernels) | Mac (LPM) | 768×768 / 1024×256 / 50256×768 | 22 / 15 / 437 µs (MPS 23 / 18 / 435) | [research-kernels.md §2.3](../impl-notes/research-kernels.md) |
| `gemv1_bias_sigmoid_f32_gpu` | – | DCGAN D last layer | 1.5 ms → µs (D GPU ≈ MLX) | [todo.md](../todo.md) M6 |

Per-kernel TF/s for any GEMM / GEMV in a model: `tools/prof-lokinfer` ([profiling.md](../profiling.md)).

## 4. Tried and rejected

CPU:
- **Hand-written NEON for M ≥ 8**: 10–30× slower than Accelerate on one core (LPM); kept only as the baseline variant
  ([research-kernels.md §1.1](../impl-notes/research-kernels.md)).
- **iPhone GPT-2 prefill blockings** (T = 128, against 4 row blocks at 23.0 ms): multithreaded Accelerate + pool
  epilogue 26.7; column blocks 2 / 6 / 12 / 24: 24.3 / 25.4 / 24.6 / 26.5; 2 row blocks 23.7, 3 row blocks 25.8 (T = 512:
  2 blocks 87.5 vs 77.4); one single-threaded stream 28.1; a pipelined GEMM (one thread streams column blocks, the
  others apply the epilogues) 30.0 / 26.5; a `QOS_CLASS_UTILITY` helper thread to reach the E-cluster's SME (no gain);
  prefetching the next GEMM's weights from the other cores 26.8; `vvtanhf` gelu instead of NEON exp (same speed, kept
  as `act="gelu_vv"`) ([gpt2.md](../models/gpt2.md), `gemm.cpp`).
- **Decode**: column-block GEMVs vs K split on the iPhone 6.2 vs 6.0 ms (wash; K split kept for the Mac's 10.9 → 7.9)
  ([gpt2.md](../models/gpt2.md)).
- **Mac in-model blockings**: none beat one multithreaded Accelerate call; best was 16 column blocks at ≈ 1 % e2e.
  `park()` before multithreaded BLAS helps standalone (168 → 120 µs after a `parallelFor`) but did not change Kokoro
  (148.4 ms) ([todo.md](../todo.md) M6).
- **MNIST iPhone CPU** (vs 1.5 / 11.2 / 161 µs at B = 1 / 64 / 1024): single-threaded Accelerate 1.8 / 11.8 / 164
  (wash); 2 row or column blocks (B = 64: 53 µs; B = 1024: 178–208 µs); a pool epilogue after the multithreaded GEMM
  (B = 1024: 292 µs; now only gelu epilogues go to the pool); a fused 3-layer kernel 1.7 / 12.8 / 173 µs
  ([mnist-mlp.md](../models/mnist-mlp.md)). Two row blocks on the generic kernel: B = 64 / 1024 53 / 208 µs vs
  12 / 162 µs (`gemm.cpp`), hence the 50 MFLOP floor of `iphoneRowSplit`.
- **SME2 GEMM for ALBERT** (59 × 768 × 2304 etc.): 0.19 vs Accelerate 0.12 ms standalone
  ([iphone-cpu-sme2.md](../impl-notes/iphone-cpu-sme2.md)).
- **LSTM**: one direction split over 2 cores by hidden unit with a per-step spin barrier — 8.1 vs 10.4 µs/step in a
  microbench, but slower in the kernel (T = 147: 1.52 → 1.88 ms; 4 sgemv calls per step + pool hand-off)
  (`kokoro_lstm.cpp`, [todo.md](../todo.md) M6). LSTMs on the GPU: a per-step dispatch alone costs more than the CPU
- **w12 unpack two weights per 32-bit op** (2026-11-11; ~17 integer ops per 4 weights instead of ~42, bit-identical,
  every w12 kernel): two alternating build pairs, GPU busy: decode C = 480 −1.1 / 0.0 %, prefill 2 s +0.6 / +5.0 %,
  prefill 10 s +4.0 / +2.4 % -> reverted (the compiler handles the uint4 form well; the reorder swizzle costs).
  step and a persistent kernel can't sync threadgroups per step → CPU in both builds ([todo.md](../todo.md) M2).
  `lstm_bidir_t` (SME2 / transposed sgemv) is faster but **off by default**: the reordered sums move app47m's audio
  SNR 37.8 → 36.1 dB vs the f64 golden (test limit 37.5) ([iphone-cpu-sme2.md](../impl-notes/iphone-cpu-sme2.md)).

GPU:
- **Hand-written 32×32 kernel as the general GEMM**: replaced by steel for M > 8 (Mac); stays on the iPhone above
  M = 256 where steel was slower (B = 1024: 0.49–0.52 vs 0.43 ms) (`kokoro_lc.cpp`).
- **Small-M kernel for any M** (row blocks of 8): loses from M = 16 on the Mac and at M = 64 on the iPhone (0.19 vs
  0.34 ms for MNIST B = 64), so the threshold stays 8 (`kokoro_lc.cpp`, [todo.md](../todo.md) M6).
- **iOS small-grid threshold 32** (instead of 128 threadgroups): no gain on MNIST / ResNet-18 / MobileNetV2
  (`kokoro_lc.cpp`, [todo.md](../todo.md) M6).
- **Steel as GPT-2's default GEMM**: slower than MPS on GPT-2's shapes (T = 512 prefill 26.1 vs 23.5 ms); kept
  behind `gemm="steel"` ([todo.md](../todo.md) M4).
- **Split-K at large M / on the iPhone**: at T = 512 (96 tiles) split-K steel is slower than MPS (not measured as a
  separate number); iPhone T = 128 11.89 vs 11.43 ms → MPS above 48 tiles and always on the iPhone
  (`transformer_gpu.cpp`).
- **First decode GEMV `lk_gemv`**: slower than MPS on the M2 Max (5.2 vs 3.6 ms per step); replaced by `gemv4`
  (`models/gpt2.py`). gemv4 tile widths: Mac cw 8 / 16 2.6 ms vs cw 4 2.2; iPhone cw 4 6.01 vs cw 8 5.60
  (`transformer_gpu.cpp`).
- **Naive f32 simdgroup GEMM without threadgroup staging** (research): 0.2–0.75 TF/s, register pressure
  ([research-kernels.md §2.1](../impl-notes/research-kernels.md)).

## 5. Open ideas

From [todo.md](../todo.md) and the "Open" sections of the impl notes; none of these is built.
- Split-K for the other underfilled N = 768 GEMMs on the Mac GPU (todo M6).
- Re-check the old "slower than MPS" verdicts on the scalar decode kernels and the steel GEMM: they may only lack the
  full-unroll fix that made the attention kernels fast (todo M6).
- iPhone GPU: f32 Metal 4 tensor ops (`matmul2d`) experiment, on the Kokoro GPU agent's list (todo M2).
- In-model Accelerate GEMMs cost ~2× their standalone time (ALBERT QKV 224 vs 112 µs on the Mac); open on the
  gemm.cpp threading / `park()` side ([iphone-cpu-sme2.md](../impl-notes/iphone-cpu-sme2.md), todo M6).
- iPhone CPU GEMM throughput: the shared SME2 engine below exists; wiring it where it wins needs the phone (todo M6).
  MNIST iPhone CPU sits at Accelerate's limit; the engine's microbench has its fc layer at 7.7 vs 9.3 µs (B = 64) and
  123 vs 145 µs (B = 1024) with A pre-packed — not wired (needs an in-model A/B on the phone).
- MNIST: NEON GEMM for large M; re-bench out of LPM (todo M6).
- LSTMs (the remaining ≈ 8 ms GPU-idle window at app59f, latency-bound at ~10–12 µs/step): overlap the TextEncoder
  LSTM with a duration LSTM (independent), pack `w_hh` per core at prepare time (todo M6).
- Re-verify the multi-stream AMX finding (3 concurrent single-thread `sgemm` = 3.4 TF/s) out of LPM (todo M0).

## Shared SME2 GEMM engine (`kernels/cpu/sme2_gemm.{h,cpp}`) **[built; opt-in, needs iPhone validation]**

One engine for every SME2 GEMM (vision convs, and the Kokoro agent's conv tile is to move onto it). Compiled with
`-march=armv8.6-a+sme2` on every Apple target (CMakeLists; no `+sve`), used only when `sme2::available()`
(`hw.optional.arm.FEAT_SME2`: the iPhone 18 Pro Max yes, the M2 Max no — callers fall back to Accelerate; on CPUs
without SME2 the engine's own entry points run a scalar reference, which is what the Mac unit tests exercise).

- `C[m, n] = epi(A · B)`: FMOPA outer products into the four 16×16 f32 ZA tiles, one 32 × 32 block of C per pass over
  K (per k: one 2-vector load of A, one of B, four FMOPAs; K unrolled by 2).
- A (C's rows) is always packed k-major in 32-row panels `[⌈m/32⌉][k][32]`: `packPanels` (ZA transposes: rows loaded
  as horizontal slices, stored as vertical slices), `packPanelsGather` (implicit im2col: per-row segment pointers),
  or pre-packed weights.
- B is read in place through `BOperand{b, ldb, panel, taps, dil}`: plain row-major `[k, n]`, k-major panels from
  `packPanelsKMajor`, or Kokoro-style channel-first conv windows (tap kk of channel c at `c·ldb + kk·dil`).
- Epilogue: ZA starts from 0 / C (`accumulate`) / the residual; bias (per column or per row) is one more outer
  product `ones ⊗ bias`; tiles are stored straight from ZA (horizontal slices); the activation (ReLU / ReLU6 / leaky)
  is a NEON pass per ≤ 256 KiB chunk of C. (Reading ZA back into Z registers for the epilogue cost ~3× on K = 24.)
- Loop order: A panels in ≤ 4 MiB chunks, B 32-column blocks outside the chunk's panels (weights stream once).

iPhone microbench (`[sme2bench]`, 2026-11-02, µs; one stream, A pre-packed vs single-threaded Accelerate):

| shape (m × n × k) | Accelerate 1 thread | Accelerate MT | SME2 (pack incl.) | SME2 A pre-packed | 2 / 6 pool streams |
|---|---|---|---|---|---|
| ResNet 56×56 3×3 (3136 × 64 × 576) | 157 | 157 | 169 | 128 (1.8 TF/s) | 176 / 211 |
| ResNet 28×28 (784 × 128 × 1152) | 151 | 150 | 149 | 129 | 161 / 195 |
| ResNet 14×14 (196 × 256 × 2304) | 143 | 171 | 147 | 140 | 151 / 193 |
| ResNet 7×7 (49 × 512 × 4608) | 183 | 269 | 179 | 168 (B packed 157) | 170 / 233 |
| MobileNetV2 pw 56×56 (3136 × 144 × 24) | 17.5 | 17.5 | 57 | 54 (old in-ZA epilogue) | 37 / 52 |
| MNIST fc (64 × 128 × 784) | 9.3 | 9.2 | 8.8 | 7.7 | 39 / 42 |

More streams lose: the SME unit is per cluster (two P-core threads share one). Weights pre-packed into panels gain
3-6 % over reading them in place.

### Index types (2026-11-12)

Inner-loop device offsets are `int`, not `size_t` / `uint` (Apple, WWDC16 session 606: an offset that must be proven
to fit a signed int to use the hardware addressing path; otherwise the compiler computes the 64-bit address in ALU).
w12 GEMVs −2-3 % instructions, decode −0.1 to −1.4 %; all buffer offsets in these loops are < 2^31 (LM head 311 M
weights). Check with `prof-lokinfer metal regs` (instruction counts).

## MX weights (BITS 88 / 84)

MLX's microscaling modes (the MX ports G / H, docs/impl-notes/llama3-mx-port-plan.md): q u8 [N, K] FP8 E4M3 codes
(mxfp8, BITS 88) or u8 [N, K / 2] FP4 E2M1 nibbles (mxfp4, BITS 84; element 2i = low nibble of byte i = the 4-bit
pair order), scales u8 [N, K / 32] E8M0 (2^(e - 127)), no bias: the weights exactly as MLX stores them (the uint32
words are the bytes in order). Ops `*_mx8_opt` / `*_mx4_opt` (`gemm_add`, `rmsnorm_gemm[_swiglu]`, `embedding`,
`lm_head_last`) take `(x, q, scales, ...)`; `dequant_mx8 / mx4` (CPU + GPU).

- Decoders (kernels/gpu/lk_mx.h, MLX fp8.h / fp4.h bit tricks): `lk_mx8_raw4` builds half2 pairs straight from the
  code bits (2 values per 32-bit op chain; raw = value * 2^-8, subnormals exact); `lk_mx4_raw8` decodes a word of 8
  nibbles as 4 half2 (j, j + 4) pairs (~3 int ops per value; raw = value * 2^-14); `lk_mx_scale` folds the power of
  two into the group scale `as_type<float>((e + 8 | 14) << 23)` (exact for every code e, e = 0 included).
- M = 1: `lk_q8_gemv_ks<.., 88 | 84>` (float dot of x with the raw halves, one fma with the group scale per 16-value
  slice; mxfp4 also `v32`: one 32-value group per lane per step from one uint4). Shapes `f16.mx8_gemv` /
  `f16.mx4_gemv` (default 4x4); heads `lk_mx*_gemv_ks_*_f32` via `f16.qk_head_gemv`.
- M > 1: Apple10 tensor loaders (`lkt_fload_q8` BITS 88 / 84: exact f16(w) = half(float(raw) * scale)), tiles
  `lk_f16t_gemm[_swiglu]_mx*_nax_*`, gate-up `lk_f16t_gemm_gu_mx*_nax` (`f16.mx_swiglu_gu`, default 1024),
  `f16.mx_tensor_tile`, `f16.mx_tensor_small_rows`; everything else (the Mac, > tensorMax rows) dequant + the f16
  GEMM (no steel / few-row MX kernels: the Mac is not an MX target).
- 2-16 rows: Apple10 few-row tensor GEMV `lk_f16t_gemv[_gu]_mx*_nax[_v32]` (lk_f16t_gemv_q80_nax's structure:
  k-permuted fragments, each lane VL contiguous values of its two rows per 4 VL-k step, 8 simdgroups over K;
  `f16.mx_gemv_nax_rows` (default 0), `f16.mx_gemv_nax_vl` 16 / 32; iPhone MXFP8 prefill 16: 60.05 -> 33.43 /
  32.73 ms); else the few-row MMA `lk_mx*_gemm_fr_*` (Mac + iPhone fallback, `f16.q8_few_max_rows`).
- Staged tensor GEMM `lk_f16t_gemm[_gu]_mx*st_nax_m16 / _m64` (lk_f16t_gemm_q4st_nax's double-buffered staging, MLX's
  qmm_t_nax_staged structure; one loader chunk = one 32-value MX block) behind `f16.mx_staged_max_rows` (default 0),
  `f16.mx_staged_min_rows`, `f16.mx_staged_m16_max_rows`.
- The rmsnorm-folded decode GEMV `lk_mx*_rmsi_gemv_ks_*` (16 values per lane) behind `f16.mx_rms_gemv_fused`
  (default 0; 1 = both rms ops, 2 = qkv only).
- Tests: tests/kernels/test_mx_gpu.py (every path vs float64 from models/llama3/mx.py; every element code and scale
  exponents 100-135 bit-exact in dequant / embedding): 691 passed on the Mac (2026-11-28).
