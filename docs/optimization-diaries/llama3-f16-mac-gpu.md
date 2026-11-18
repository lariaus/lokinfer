# Optimization diary: Llama 3.1 8B f16, Mac GPU (M2 Max, 32 GB)

The Llama 3 f16 port (docs/impl-notes/llama3-f16-port-plan.md). Every experiment, wins and failures, newest last.

## 2026-11-15 · first baselines and the first lokinfer numbers · measurement lessons
- Baselines (bench/models/bench_llama3_baselines.py, each verified on the golden tokens / text): llama.cpp (GGUF F16,
  llama-bench), MLX (mlx-lm 0.32.2 f16; prefill = the faster of mlx-lm's two-pass loop and one pass), torch MPS
  (transformers f16, SDPA).
- **Memory.** An f16 8B is 16 GB: building graphs from load_weights() copies the weights to GPU memory (16 GB) on top of
  the mmapped source pages (clean file cache, reclaimable); a second copy of anything (two weight sets, big attention
  transients of the baselines at 16k context) pushes the 32 GB Mac into swap and timings become garbage. One model
  per process, check `vm.swapusage` before / after a run.
- **Early commit makes the 8B's decode bimodal.** Default `gpu.early_commit` (2 kernels, then growth, 2 command-buffer
  slots): 40-60 % of decode steps took 180-210 ms instead of ~55. Command-buffer times (gpu_record_cb_times): GPU busy
  ~41 ms in both fast and slow steps, but the span grew to 183 ms: the GPU idled between the step's 5 command buffers
  while the CPU waited for a free slot, and the clock dropped in the gaps. Profiling mode (no early commit) and
  powermetrics sampling (keeps the GPU awake) both hid it. `gpu.early_commit = 0`: 41.3 ms, 0 / 120 slow steps. A 41 ms
  step gains nothing from early commit (the CPU encodes it all long before the GPU finishes); Qwen's 10 ms steps do.
- **The work budget is needed with it off.** One command buffer for a 2048-token prefill (~33 TFLOP, ~3.8 s) trips the
  GPU watchdog: `gpu.work_budget_gflop = 1000` (~0.1 s per buffer) splits prefill; decode stays one buffer.
- **Copied weights beat mmapped no-copy weights for an 8B.** The same graph from the saved .lkm (weights mmapped
  MAP_SHARED and wrapped for the GPU): decode 51-63 ms, prefill 2048 3784 ms; from GPU-allocated copies: 41 ms /
  3300-3700 ms. MAP_PRIVATE behaves like MAP_SHARED (A/B). Hypothesis: 16 KB file pages for the GPU's 16 GB working set
  (address translation misses) vs Metal's own allocations. Also: the .lkm's stored gpu.* runtime options were not all
  applied on load (early commit off, work budget not: watchdog timeout); passing options at load works. Both to
  investigate (L12); also check Qwen's app path (SpeechToText wraps mmapped blobs).
- **Re-test (same day): not reproduced, both were swap artifacts.** The .lkm loaded with no caller options reports
  gpu.early_commit 0 / gpu.work_budget_gflop 1000 / f16.* from the file (`g._exe.setting`), prefill 2048 runs without a
  watchdog timeout (3267-3335 ms), decode C=2048 42.5 ms median (copy path ~42 at that context). The first runs had
  GBs of the 16 GB file paged out (several 16 GB jobs back to back, swap full). Lesson: check `vm.swapusage` and the
  file-cache state before reading anything into an mmapped-vs-copied A/B.
- **Case order matters (the GPU power budget).** Prefill cases first (seconds of compute each, repeated) leave the clock
  down for the decode cases: decode C=1024 49.9 ms after the prefills vs 41.1 ms with an 8 s idle before each case
  (LOKINFER_BENCH_COOL_S=8, now honored by the MLX worker too). Comparisons use the same protocol for every engine.
- Result, 8 s cool-down per case (ms; lokinfer / MLX / llama.cpp): prefill 16 69.2 / 103.1 / 53.8, 128 202.6 / 242.0 /
  221.9, 512 795.2 / 878.5 / 898.7, 2048 3706.8 / 3968.4 / 4346.8; decode C=128 40.3 / 44.2 / 48.5, 1024 41.1 / 45.1 /
  57.9, 4096 42.4 / 46.2 / 61.0, 16384 49.3 / 51.6 / 64.2. Ahead on 7 / 8; prefill 16 behind llama.cpp (+29 %).

## 2026-11-15 L14: prefill 16 (few-row GEMMs)

- **Research first.** llama.cpp's pinned b12125 runs f16 matmuls with 3-16 activation rows on a dedicated few-row
  kernel (`kernel_mul_mv_mma_*`, kernels/mul_mv_mma.metal, PR #29869, 2026-10): 8x8 float simdgroup MMA with the
  weights loaded straight into registers (each lane 16 contiguous halves = 32 B of one row per 64-wide K chunk, no
  threadgroup staging, no barrier in the K loop), K split across 8-16 simdgroups of the threadgroup, one reduction
  through <= 16 KB of threadgroup memory at the end, residual fused into the store. Tiles: RT = 2 (16 rows) above 8
  rows, NSG 16 up to N = 6144 else 8, NT from 4 halved until >= 128 threadgroups. MLX has no such path (gemv only at
  M = 1, then steel 64x64 tiles: 75 % of the M tile wasted at M = 16).
- **Ours before:** steel 32x32 tiles at M = 16 (half of each M tile wasted, weights staged through threadgroup memory):
  16 GB of weights in 69 ms = ~230 GB/s of the M2 Max's ~400.
- **Built `lk_f16o_gemm_fr`** (same structure; f16 activations converted in registers, float accumulation; plain +
  residual and a SwiGLU variant reading the gate and up tiles in one pass), behind `f16.gemm_few_max_rows` (default
  0; Llama mac-gpu 16). Op tests: tests/kernels/test_f16_nk_gpu.py (one-rounding GEMM bound, N not a multiple of 8,
  RT 1 and 2, K = 64).
- **Result:** 8B prefill 16 68.9 -> **45.5 ms** (A/B, 8 s cool-down; llama.cpp 53.8): ahead on all 8 Mac cases.
- **Certified LM head on the 8B Mac decode: neutral** (C=128 39.5 vs 39.7 ms, C=16384 46.5 vs 46.3; A/B, 8 s
  cool-down). Decode already streams 16 GB in 39.5 ms = ~405 GB/s, the M2 Max's bandwidth; the screen's unpack costs
  what the smaller head read saves (Qwen's Mac result too). Dense head stays on the Mac; the iPhone 1B gains (below).
- **iPhone 1B decode with the certified head:** 22.7 -> 19.9 ms (C=128), 26.2 -> 23.5 (C=8192): -12 %, the tie with
  llama.cpp (23.1 / 26.1) broken. Few-row GEMM on the iPhone: prefill 16 24.0 -> 23.3 ms (3 interleaved runs).

## 2026-11-15 L14-L15: large prefills (GEMM-bound)

- **Profile** (prof-lokinfer, new targets llama3_{8b,1b}_{prefill,decode}): 8B prefill 2048 = 94 % GEMMs at
  7.65-7.91 TF/s (SwiGLU GEMM 51 %, o / down + residual 32 %, QKV 11 %), attention 5.7 % at 50 % SOL, GPU 99.7 % busy.
- **Tile autotune, explicit set** (prefill 2048, 6 configs alternating): incumbent 64x64x32_2x2 best; 64x32x32 +1.2 %,
  32x64x32 +1.4 %, 64x64x16 +4.0 %, 64x64x16_1x2 +10.4 %, llama.cpp-structured mm_nt +0.8 %. No tile win.
- **Research** (agent: MFA, MLX, llama.cpp, ThunderMittens on M1 / M2): MFA's async-copy 48x48x32 GEMM reaches
  ~86 % of peak on M1 Max (9.1 TF/s). But our own async-copy GEMM was already tried (kernel-f16-gemv-gemm.md I4.60d:
  +12..+31 % slower than steel; MFA at parity) and the intrinsics need an IR rename on macOS 27: not repeated. The same
  entry measured MPS's NDArrayMatrixMultiplyNNA14 (async-copy tiles) 2-5 % ahead of steel at M = 2048 -> MPS A/B next
  (Apple-kernels policy: allowed after our own attempt failed).
- **iPhone 1B prefill 128** (profile: o / down GEMMs + residual at 67 % SOL vs 85 % for the wider GEMMs; LM head
  4.7 ms = 12 %, at bandwidth): explicit autotune of tensor_splitk 2 / 4, MPS from 128 rows, thin GEMM only to 64 rows:
  all within +-0.3 % except thin-to-64 (+75 %: the thin tensor-API GEMM is essential at 65-128 rows). Nothing to take.
- **MPS for the >= 1024-row GEMMs (2026-11-16):** explicit autotune on prefill 2048, alternating: MPS 3817.6 vs ours
  3824.2 ms (-0.2 %, noise); with the split SwiGLU too +1.4 %. Not taken: on the Llama shapes MPS's async-copy kernel
  is no better than our steel tiles (I4.60d had it 2-5 % ahead on Qwen's K = 2048 shapes).

## 2026-11-16 Core AI added as a baseline (L6a)

- User rule: the baselines are the frameworks likely to be fastest; Core AI (expected fastest on Apple devices) had
  been skipped. Measured on both devices: behind lokinfer on every case (Mac 8B: prefill 16 64.3 vs 44.3, decode
  C=128 54.6 vs 40.3; iPhone 1B: prefill 2048 488 vs 424, decode C=128 26.4 vs 19.9). Details: baselines.md § 9.
- Memory lessons (big-models.md "Never hold the weights twice"): Core AI's two entry points = two 16 GB copies on a
  32 GB Mac; even one `main` specializes into a 31 GB package; per-shape specializations in one process page; the
  specialization caches filled ~170 GB of disk in a day.
- **Decode attention at long context (2026-11-16):** explicit autotune at C=16384 (sustained, alternating): keys per
  split 256 / 512, 4 simdgroups + 512, `f16.attn_decode_ne4` (llama.cpp's 4-keys-per-step layout) +-2 %; cooled A/B
  of ne4 via bench_llama3 (2 x 2 alternating): C=4096 42.1 / 42.3 vs 42.9 / 42.0 ms, C=16384 47.6 / 47.7 vs 46.4 /
  47.6: noise, default kept. Decode at C=16384 spends ~7 ms over C=128 on attention + the 2.1 GB KV read (~5.4 ms at
  bandwidth): little left.

## 2026-11-16 prefill 512: the weak case (power-bound under sustained load)

- Single runs swing 780-1270 ms. Interleaved 4 rounds (lokinfer / llama.cpp / MLX each round, 8 s cool-down, warm
  machine, the user's native server up): median of rounds 1030 / 1001 / 955 ms; lokinfer swings most (821-1161).
- 512-row config A/B under sustained load (steel big tile from 512, small tiles 64x32x32 / 32x64x32 / 64x64x16,
  llama.cpp mm, split SwiGLU to 640 rows): all within +-1 % except mm_nt +2.6 %, 64x64x16 +4 %: nothing to take.
- prof-lokinfer run said GPU 57 % busy (444 ms idle): a profiling artifact. prof-lokinfer overhead at full speed:
  974 / 986 ms busy, 12 ms idle (7 command buffers); one command buffer (budget 100000) 966 ms (-2 %); early commit
  2: 1025 ms. Key fact: with the profiler's small gaps the kernels need ~600 ms of GPU time, back to back ~970 ms:
  the GPU is power-limited under sustained load and our kernels lose more to it than MLX's. Next: GEMM energy per
  FLOP (ours vs MLX's steel at 512 x 4096 x 14336 etc., sustained), not tiles or scheduling.
- **Power measurement refutes "we throttle more"** (powermetrics gpu_power, 1 s samples, 20 s of back-to-back
  prefill 512 per engine, own process each): lokinfer 982.6 ms median, 29.0 W, 1119 MHz (~28.5 J per call); MLX
  (one pass) 1085.4 ms, 31.3 W, 1211 MHz (~34 J). lokinfer is faster and more energy-efficient sustained, and faster
  from a cool start (first calls 800-831 vs 936-979). The ~10 s bench window depends on the thermal state at the
  case's start (8 s idle is not enough after a big job): re-measuring with 30 s idle before each case, interleaved.
- **Result, 30 s idle before each case, 3 interleaved rounds:** lokinfer 777.9 / 780.5 / 777.7, MLX 897.0 / 857.3 /
  856.7, llama.cpp 929.0 / 937.3 / 920.7 ms -> recorded (median of rounds): 777.9 vs MLX 857.3 (-9 %). Lesson: for
  ~1 s cases, 8 s of idle does not reset the GPU's thermal state after a 16 GB job; compare at 30 s, interleaved.
