# The runtime

> Profiling tools: `tools/prof-lokinfer` (Rust) is the profiler; `tools/prof-lokinfer-legacy` is the Python tool it replaced (the same commands and run format, kept as the reference of the parity tests); see [docs/profiling.md](profiling.md) "Two profilers".

The runtime executes a compiled model. It is simple and explicit: the compiler already decided memory and hoisting,
the Python graph wrote the device boundaries, and the runtime only interprets a flat instruction list.

Code: `include/lokinfer/runtime/` and `src/runtime/` (executable, Metal 4 GPU context, kernel registry, thread pool).
Sections are marked **[built]** or **[planned]**.

## Loading (`Executable::create`) [built]

1. Each `kernel` op is resolved by name in the kernel registry (`findKernel`). This happens once, never per call. The
   registry's device for each kernel must agree with the device its name says (the compiler relies on names).
2. Kernel arguments are precomputed: pointers come from a **slot table** (one slot per IR value), and integer args
   (shape dims, int attrs) are evaluated once when static and recorded for per-call evaluation when symbolic.
3. Kernels with a `prepare` hook create their state here (GPU pipeline states, MPS kernel objects).
4. `init` runs once (including GPU work such as weight transposes). Its results become the exec region's state
   slots, and any symbols it defined persist across calls. Persistent buffers (`lk.persistent_buffer`, e.g.
   GPT-2's KV caches) are allocated here as init state; `inout` kernels write them in place on every call.

## A call (`Executable::run`) [built]

1. Input shapes bind the signature's symbols: a dim linear in one unbound symbol solves for it (`[N, N]`,
   `[600*F, 9]`), then every dim is checked. A dim that can't be bound, or a size of the wrong form, is an error.
2. The instructions run in order:
   - kernels go through one indirect call each. A kernel that detects invalid data-dependent input (an id out of
     range, `frames ≠ Σdur`) sets `ExecCtx::error` (a static string) instead of producing garbage, and the call
     returns that error right after the kernel;
   - `view` is pointer arithmetic (dynamic views are bounds-checked; static ones are checked by the verifier);
   - symbolic dims (kernel int args, view offsets, sizes) go through a per-call memo: each distinct dim is computed
     once per call (`DimEvaluator`);
   - `mem.plan` looks its result up in a per-plan cache keyed by symbol values, else runs the greedy planner on the
     evaluated sizes; the plans of a call share one grow-only arena per pool (CPU-touched / `gpu_only`), grown only
     at the pool's first plan of a call (`docs/compiler.md` "Memory planning at run time");
   - `dim.read` binds a data-dependent symbol, checked against any input-bound value;
   - `%y = sync gpu_to_cpu %x` commits the GPU segment and waits; `cpu_to_gpu` needs nothing (unified memory);
   - a CPU kernel that follows open GPU work first commits it without waiting (`GpuContext::commitAsync`): a CPU
     kernel never reads GPU results without an explicit `sync gpu_to_cpu`, so the two overlap.
3. Outputs are returned as owned tensors, **without copying**: each output is this call's own storage, so results
   stay valid after the next call (zero-offset views of it, e.g. reshapes, too). The only copies are outputs that
   *are* an input, a constant or init state, so callers never alias model memory.
   **Caller-provided outputs** [built 2026-11-02] (`run(inputs, outputs, callerOutputs)`, Python `model(x, out=y)`):
   the output's alloc is bound to the caller's memory (wrapped for the GPU like inputs, cached per output), so the
   model computes straight into it; outputs the model doesn't compute are copied into it.

**Asynchronous calls** [built 2026-11-15, phase 3 P5] (`Executable::runAsync(inputs, callerOutputs)` -> ticket,
`wait(ticket)`): the call commits its GPU work without the final wait. Every non-scalar input must already be GPU
memory (`mtlBuffer`: nothing is copied into runtime memory that a later call reuses while this one may still read
it), every output goes to a GPU-visible caller tensor, and both stay untouched by the CPU until `wait`. The GPU runs
calls in submission order, so a later call can take an earlier call's output as its input (the pipelined decode:
token in, token out on the GPU). A graph with a `sync gpu_to_cpu`, or an output that can't be written in place, still
runs correctly but waits. `GpuContext::waitUpTo` waits for the segments up to a ticket and leaves later ones in flight.

Overhead (M2 Max, LPM off, 2026-11-02): a one-kernel CPU graph costs ≈ 320 ns per call on top of the direct kernel
call (379 vs 58 ns for a 1 024-float add); a one-kernel GPU graph ≈ 94 µs per call (`bench/runtime_overhead.cpp`,
[benchmarking.md](benchmarking.md) "Runtime overhead").

## Kernel ABI [built]

Every kernel is two layers (`include/lokinfer/runtime/kernel.h`):
- a **typed function** (`kernels::cpu::gemm_bias_f32(a, b, bias, out, m, n, k)`), the thing that's optimized and
  benchmarked directly;
- a **registry adapter** `run(ExecCtx&, const KernelArgs&)`, where `ptrs` = operands then outs, `ints` = every
  operand's shape dims, then every out's shape dims, then int/bool/int-list/dim attrs by attribute name, and
  `floats` = float attrs by attribute name. Structural attrs (`nohoist`, `inplace`, `inout`, `output`, `arena`,
  `device`, `persistent`, `gpu_only`; `isStructuralAttr`) are compiler-only and never passed.

Op signatures and output-type rules live **only in Python** (`python/lokinfer/ops/`). The C++ side maps names to code.
`tests/python/test_registry.py` checks the two agree (every Python op is registered on the device its name says,
every registered kernel has a Python definition).

## Runtime options [built 2026-11-09]

Settings can be **tune rules** (a value per shape range, e.g. `rows<=16:direct; *:unpack`) and are searched with
`prof-lokinfer autotune`: docs/autotuning.md.

Every runtime / kernel knob is a named **setting** of `RuntimeOptions::settings` (C++), `lk.compile(..., options=)`,
`lk.load(path, options=)`, `CompiledModel.set_options()` (re-creates the executable: A/B runs in one process) and
`RemoteDevice.load(model, options=)` (default: the CompiledModel's own options; server feature `runtime_options`,
sent in LOAD_MODEL's tail). Resolution per key: its **environment variable** (non-empty; for one-off A/B runs) >
the setting > the built-in default. Unknown keys are rejected by `Executable::create`. `lk.runtime_settings()` lists
them (`runtimeSettings()` in C++):

| key | env | scope | meaning |
|---|---|---|---|
| `gpu.replay` | `LOKINFER_GPU_REPLAY` | model | ICB record / replay (0 / 1 / 2 = replay a fresh private copy of the ICB each call; default 0) |
| `gpu.early_commit` | `LOKINFER_GPU_EARLY_COMMIT` | model | commit the first N GPU kernels at once (default 2; 0 off; Qwen iphone-gpu 16: the 2-kernel segment left the phone's GPU idle 2.4-3.4 ms per decode step, I4.50) |
| `gpu.encode_qos` | `LOKINFER_GPU_ENCODE_QOS` | model | QoS class set on the thread that calls run (it encodes the GPU work): keep (default) / user-interactive / user-initiated / default / utility. Added for I4.53: the iPhone server's thread has no QoS set (a low QoS can put the CPU encode on an efficiency core); a Mac Python main thread is already user-interactive |
| `gpu.work_budget_gflop` | `LOKINFER_GPU_WORK_BUDGET_GFLOP` | model | GFLOPs per command buffer (iOS 200, macOS none); set for this model's calls only |
| `gpu.keep_alive_s` | `LOKINFER_GPU_KEEP_ALIVE_S` | process | residency keep-alive: for this many seconds after the last commit a heartbeat thread re-requests residency every 5 ms (macOS unwires an idle residency set after ~1 s: Qwen decode's first call after a 5 s pause 96 -> 48 ms; llama.cpp PR 17766); 0 = off (default 180) |
| `gpu.detach_min_mb` | `LOKINFER_GPU_DETACH_MIN_MB` | process | GPU allocations of at least N MB created after this model's load go into a second residency set attached to every command buffer instead of the queue's set. macOS 27 re-wires a whole queue-attached set before the next command buffer once part of it lapsed; past ~13 GB wired every submit pays it (MN5 at 256k context: 69 % of decode in `IOGPUCommandQueueSubmitCommandBuffers`, TPOT 362 -> 58 ms; 8k / 32k unchanged). Model folders turn it on through the manifest's `runtime_settings` (MN5: 64); 0 = one queue set (default) |
| `gpu.resident_chunk_mb` | `LOKINFER_GPU_RESIDENT_CHUNK_MB` | process | environment only: host-allocated GPU buffers are committed + requested resident every N MB while they are created, so a multi-GB weight load is wired as it goes (2026-12-18, Qwen3.8 27B: without it 18 GB of fresh weight copies were packed by the memory compressor before the build wired them; pressure "warn", desktop frozen); 0 = only at model build (default 1024) |
| `gpu.wait_spin_ms` | `LOKINFER_GPU_WAIT_SPIN_MS` | process | how long a GPU wait spins on the event before blocking (default 2). Spinning keeps the waiting core busy, so the OS keeps the CPU clock up through a call's GPU waits: a call after a short pause otherwise runs its CPU kernels at the idle clock (iPhone Kokoro: CPU kernels 7 -> 35 ms after 50 ms idle; with 500: after 50 ms idle +1 ms instead of +28; 2026-11-18, prof-lokinfer idle-gap). Costs a spinning core while the GPU works; default stays 2 (user decision, 2026-11-18) |
| `gpu.resident_at_load` | `LOKINFER_GPU_RESIDENT_AT_LOAD` | model | `1` (default): commit + request the residency of the model's GPU buffers when it is created, so loading pays the wiring (~240 ms per 2.6 GB of weights, per byte not per buffer) instead of the first call (Mac, Qwen decode: load 60 -> 310 ms, first call 300 -> 48 ms; I4.37); `0`: on the first call |
| `gpu.inflight` | `LOKINFER_GPU_INFLIGHT` | process | command buffers in flight (1-4, default 2); applied to the shared context when given |
| `gemm.target_tgs` | `LOKINFER_GEMMB_TGS` | model | generic f32 GEMM (`gemm_bias[_relu]_f32`; MNIST, GPT-2, Kokoro, vision models): split K until the grid has about this many threadgroups (default 64 macOS, 32 iOS) |
| `gemm.sk_max_m` / `gemm.small_max_m` / `gemm.min_kc` | `LOKINFER_GEMMB_SKMAX` / `_SMALLM` / `_MINKC` | model | generic f32 GEMM: split-K steel tiles up to this M (256); the small-M kernel up to this M (8); at least this K per split (64) |
| `gemm.mid_cfg` / `gemm.big_cfg` | `LOKINFER_GEMMB_MID` / `_BIG` | model | generic f32 GEMM tile for M <= sk_max_m / above: 0..7 (32x32x16, 64x64x16, 64x32x16, 64x32x32, 32x64x16, 32x32x32, 16x32x16, 16x64x16), -1 lk_gemm, -3 / -5 the BK 16 / 32 tiled kernel (defaults 0; -1 macOS, -5 iOS) |
| `gemm.legacy` | `LOKINFER_GEMMB_LEGACY` | model | generic f32 GEMM: 1 = the 2026-11-01 dispatch rules |
| `f16.gemm` | `LOKINFER_F16_GEMM` | model | `tensor` / `steel` for f16 GEMMs with M > 1 |
| `f16.tensor_kernel` | `LOKINFER_F16T_KERNEL` | model | tensor-op GEMM flavour `nax` / `generic` / `naxr` |
| `f16.tensor_tile` | `LOKINFER_F16T_TILE` | model | force one tensor-op tile (e.g. `64x128`) |
| `f16.gemm_frag16` | `LOKINFER_F16_GEMM_FRAG16` | model | tiled f16 GEMMs (default 64x64 / 32x32 tiles, plain + SwiGLU): `1` = half A / B register fragments with float accumulators (lkm::HalfFrag in kernels/gpu/lk_mma.h; exact); default `0` |
| `f16.gemv_nk` | `LOKINFER_F16_GEMV_NK` | model | [N, K] / w12 GEMV shape `4x2` (default) / `8x2` / `4x4` / `2x4` / `8x4` / `16x2` / `16x4`; f16 [N, K] only: `ks<SG>x<R>` = K split across SG simdgroups, R rows per threadgroup (`lk_f16o_gemv_ks`, llama.cpp's structure: `ks8x1` / `ks4x1` / `ks4x2` / `ks4x4` / `ks2x2` / `ks2x4` / `ks8x2` / `ks8x4` / `ks4x8` / `ks2x8`; a `v8` suffix (`ks8x2v8` / `ks4x2v8` / `ks4x4v8` / `ks2x4v8` / `ks8x4v8`, also for `f16.gemv_nk_rms` and the folded-rmsnorm kernels) = 8 halves per lane per K step instead of 16: about half the registers, more K steps per thread, -13..-15 % GPU energy per GEMV at +1-3 % full-clock time (2026-11-30); Qwen mac-gpu: `ks8x1`; Llama 3 mac-gpu: `ks4x4v8` since 2026-11-30 late (same sustained decode speed as `ks8x2` at -10 % GPU energy per token; `ks8x2` before, which tied ks8x1 cool at -6 % W); a w12 GEMV ignores `ks` values) |
| `f16.attn_decode_ne4` | `LOKINFER_F16_ATTN_DECODE_NE4` | model | decode attention hd 128: 1 = 4 keys per simdgroup step (`lk_f16o_attn_decode_ne4`; M2 Max +0.5..+1.8 %, iPhone candidate), 0 = default |
| `f16.attn_prefill_nsg` | `LOKINFER_F16_ATTN_PREFILL_NSG` | model | prefill attention lko_flash path: simdgroups per threadgroup (8 query rows each) or a rule on rows; default 4 (no in-model gain from 1 / 2) |
| `f16.steel_shift_m` | `LOKINFER_F16_STEEL_SHIFT_M` | model | steel f16 GEMMs (plain, SwiGLU, split-K float): 1 = the partial last M tile moves up to end at row M (aligned loads, sliced store; Qwen mac-gpu default, prefill -1..-7 %), 0 = bounds-checked loads (default) |
| `f16.attn_decode_nsg` | `LOKINFER_F16_ATTN_DECODE_NSG` | model | decode attention (T = 1) simdgroups per threadgroup, 4 or 8 (default 8; MLX-style 4 measured no gain on the iPhone, I4.52) |
| `f16.attn_decode_pos_free` | `LOKINFER_F16_ATTN_DECODE_POS_FREE` | model | decode attention (T = 1): 1 = split count from the cache capacity, split size computed on the GPU from pos, so the encoding doesn't depend on pos (replay-safe; I4.54); default 0 |
| `f16.attn_fuse_qkr` | `LOKINFER_F16_ATTN_FUSE_QKR` | model | attention_qkv_opt at T = 1 (head dim 128): 1 = QK-norm + RoPE + KV write in the decode attention prologue (default; bit-identical, decode -0.3..-0.6 %), 0 = separate qknorm_rope_kv kernel |
| `f16.lm_head_ks` | `LOKINFER_F16_LM_HEAD_KS` | model | f16 LM head: `<NSG>x<NR>` = K-split kernel (Qwen mac-gpu / iphone-gpu 4x2), unset = lk_f16o_lm_head |
| `f16.gemm_few_max_rows` | `LOKINFER_F16_GEMM_FEW_MAX_ROWS` | model | [N, K] f16 GEMMs (+ residual / SwiGLU) with 2 <= M <= this (max 16): lk_f16o_gemm_fr, llama.cpp's few-row 8x8 simdgroup-MMA structure (docs/kernels/gemm.md); 0 = off (default); Llama 3 mac-gpu / iphone-gpu 16 (8B prefill 16 -35 %) |
| `f16.attn_decode_full_gqa` | `LOKINFER_F16_ATTN_DECODE_FULL_GQA` | model | decode attention: 1 (default) = one threadgroup takes the whole GQA group (<= 4 q heads: each K / V row read once; Llama 3.2 3B iPhone decode C=8192 47.2 -> 40.2 ms, 1B -2.9 %); 0 = groups of 2 / 1 (Llama mac-gpu: G = 2 measured as good or better on the M2 Max) |
| `f16.attn_decode_un` | `LOKINFER_F16_ATTN_DECODE_UN` | model | decode attention keys per simdgroup step: 4 (default), 8, 16 (no gain measured on Mac or iPhone, 2026-11-17) |
| `f16.q8_gemv` | `LOKINFER_F16_Q8_GEMV` | model | 8-bit decode GEMV shape `<SG>x<R>`: 8x1 (default), 4x1, 4x2, 8x2, 2x4, 4x4 |
| `f16.q4_half_dequant` / `f16.q4_rms_gemv_fused` | `LOKINFER_F16_Q4_HALF_DEQUANT` / `_RMS_GEMV_FUSED` | model | 4-bit: exact half dequant in the few-row / steel / tensor loaders (default 1); the rmsnorm folded into the decode GEMV (0 / 1 both / 2 qkv only; Llama 3 mac-gpu 2) |
| `f16.q4_gemv` / `f16.q4_gemv_swiglu` | `LOKINFER_F16_Q4_GEMV` / `_SWIGLU` | model | 4-bit decode GEMV shapes `<SG>x<R>[v32]` (plain ops / the gate\|up SwiGLU op): 4x4 (default); `v32` = 32 values per lane per step; Llama 3 mac-gpu 4x2v32 / 4x2v32. Every other `f16.q8_*` setting applies to 8-bit and 4-bit (`f16.q8_half_dequant` also selects the 4-bit tensor loader's exact half dequant) |
| `f16.q8_few_max_rows` | `LOKINFER_F16_Q8_FEW_MAX_ROWS` | model | 8-bit GEMMs with 2 <= M <= this: `lk_q8_gemm_fr` (default 16) |
| `f16.q8_direct_max_rows` / `f16.q8_big_min_rows` / `f16.q8_tile_small` / `f16.q8_tile_big` / `f16.q8_bk` | `LOKINFER_F16_Q8_DIRECT_MAX_ROWS` / `_BIG_MIN_ROWS` / `_TILE_SMALL` / `_TILE_BIG` / `_BK` | model | Mac 8-bit steel GEMM `lk_q8_gemm`: up to 1024 rows (above: dequant + f16 GEMM), 64x64 tiles from 64 rows, small tile 32x32, big 64x64 (128x64 / 128x32 slower), K tile 32 |
| `f16.q8_tensor_max_rows` / `f16.q8_tensor_shared_min_rows` | `LOKINFER_F16_Q8_TENSOR_MAX_ROWS` / `_SHARED_MIN_ROWS` | model | Apple10+: 8-bit tensor-op GEMM `lk_f16t_gemm_q8_nax` up to 1024 rows; the shared-B-tile variant (off: slower) |
| `f16.q8_swiglu_split` | `LOKINFER_F16_Q8_SWIGLU_SPLIT` | model | 8-bit gate\|up SwiGLU up to this many rows: one float-output GEMM over the 2N rows + `lk_f16o_swiglu_rows` (default 1024; Mac -2 %, iPhone tensor -13 % at prefill 512) |
| `f16.q8_splitk` / `f16.q8_half_dequant` / `f16.q8_rms_gemv_fused` | `LOKINFER_F16_Q8_SPLITK` / `_HALF_DEQUANT` / `_RMS_GEMV_FUSED` | model | 8-bit options measured without a gain (default off): split-K of the steel GEMM, exact half-precision dequant, rmsnorm folded into the GEMV (1 both ops, 2 qkv only) |
| `gpu.commit_growth` | `LOKINFER_GPU_COMMIT_GROWTH` | model | further early commits at g×, g²× the first segment (default 4 on macOS, 0 on iOS) |
| `f16.attn_keys_per_split` | `LOKINFER_F16_ATTN_KPS` | model | decode attention: keys per split (max 32 splits); 0 = auto, ceil(n / 128) splits up to 16 (default); a rule per key count, e.g. Llama 3 mac-gpu `keys<=256:256; keys<=2048:0; keys<=8192:768; *:1024` (one split up to 256 keys: attention_rope_kv_opt then writes its output directly, no combine) |
| `f16.attn_hd_split` | `LOKINFER_F16_ATTN_HD_SPLIT` | model | prefill attention HD 128: 1 = two simdgroups per query block, each half the head dim (default 0) |
| `f16.steel_small` / `f16.steel_big` | `LOKINFER_F16_STEEL_SMALL` / `_BIG` | model | steel GEMM tile `BMxBNxBK_WMxWN` for M < 1024 / big grids (docs/kernels/gemm.md) |
| `f16.steel_big_min_rows` | `LOKINFER_F16_STEEL_BIG_MIN_ROWS` | model | the big steel tile only from this many rows (default 1024 macOS, 0 iOS; I4.56) |
| `gpu.native_apple_kernels` | `LOKINFER_GPU_NATIVE_APPLE_KERNELS` | model | master switch for Apple-library GPU kernels (MPS): 1 lets per-op settings such as `f16.mps_gemm_min_rows` route ops to them; 0 (default) = lokinfer's own kernels only. Policy (user, 2026-11-14): only for ops where we tried and failed to beat Apple's kernel, with that evidence next to the default |
| `f16.mps_gemm_min_rows` | `LOKINFER_F16_MPS_GEMM_MIN_ROWS` | model | f16 [N, K] GEMMs (no epilogue / residual add) with at least this many rows on Apple's `MPSNDArrayMatrixMultiplication` (residual = its third source, beta 1; needs `gpu.native_apple_kernels` = 1); 0 = off (default; I4.60d: 5-8 % faster than steel at M = 2048 on the M2 Max) ; iphone-gpu default 1024 for the LM graphs (with gpu.native_apple_kernels = 1; encoder 0), I4.60f |
| `f16.tensor_splitk` | `LOKINFER_F16_TENSOR_SPLITK` | model | Apple10+ tensor-op GEMMs on [N, K] weights with K >= 3 max(M, N) (MLX's split-K NAX rule; Qwen's down projection): K split into S = 2 / 4 slices of float partials (`lk_f16t_gemm_sk_nax_*_nt`) + `lk_f16o_sk_reduce` (+ residual); 0 = off (default; I4.57) |
| `f16.tensor_swizzle` | `LOKINFER_F16_TENSOR_SWIZZLE` | model | Apple10+ tensor-op GEMMs: forced swizzle_log (tile order: 2^s row blocks swept per column block) once the grid has > 3 row blocks; -1 = 1 (default, MLX's generic NAX rule; MLX's current matmul.cpp uses 2 on its 's' / 'c' device classes). I4.60f A/B on the iPhone: see qwen3-asr-f16-iphone-gpu diary |
| `f16.gemv_nk_rms` | `LOKINFER_F16_GEMV_NK_RMS` | model | shape of the rmsnorm-prologue [N, K] / w12 GEMVs (default 16x4) |
| `f16.rms_gemv_fused` | `LOKINFER_F16_RMS_GEMV_FUSED` | model | [N, K] / w12 decode: 1 = rmsnorm inside each GEMV threadgroup (prologue), 2 = f16 [N, K] only: rmsnorm folded into one pass of the K-split GEMV (`lk_f16o_rmsi_gemv_ks`; Qwen mac-gpu default since 2026-11-13, decode -4 %), 0 = a separate rmsnorm dispatch (default) |
| `f16.rms_gemv_fused_kn` | `LOKINFER_F16_RMS_GEMV_FUSED_KN` | model | [K, N] decode: 1 = fused rmsnorm (default), 0 = separate dispatch |
| `f16.w12_direct_max_rows` | `LOKINFER_F16_W12_DIRECT` | model | w12 GEMMs up to this many rows read 12-bit tiles directly; above: unpack + f16 GEMM (default 32) |
| `f16.w12_bk` / `f16.w12_big_min_rows` | `LOKINFER_F16_W12_BK` / `_BIG` | model | direct w12 GEMM: K tile 32 / 64; 64x64 tiles from this many rows (default 1024) |
| `f16.w12_corr_after` | `LOKINFER_F16_W12_CORR_AFTER` | model | direct w12 GEMM: 1 = the w12 corrections added after the K loop (the B loader only unpacks; Mac tuned setting), 0 (default) = patched into the B tiles |
| `f16.w12_tile_small` | `LOKINFER_F16_W12_TILE_SMALL` | model | direct w12 GEMM below `f16.w12_big_min_rows`: 32x32 (default) or 64x32 tiles (64x32 measured slower, 2026-11-11) |
| `f16.swiglu_split` | `LOKINFER_F16_SWIGLU_SPLIT` | model | w12 gate\|up SwiGLU (M > 1): `fused` (default: both K loops in one kernel) or `split` (one plain GEMM over the 2N rows, float out, + an elementwise SwiGLU; same single rounding), or a rule on rows (Mac tuned: `rows<=50:split; *:fused`) |
| `f16.steel_splitk` | `LOKINFER_F16_STEEL_SPLITK` | model | split-K for small steel grids: target threadgroup count, 0 (default) = off (no gain measured on the M2 Max, 2026-11-11) |
| `f16.cpu_gemm` | `LOKINFER_F16_CPU_GEMM` | model | CPU f16 GEMMs (M >= 16): `sme` (default), `amx` (BNNS, else convert + sgemm), `sgemm` (convert + cblas_sgemm), or a rule on rows (iPhone CPU tuned: `rows<=120:sme; *:sgemm`) |
| `f16.im2col_v8` | `LOKINFER_F16_IM2COL_V8` | model | audio_cnn im2col 16 bytes per thread (default; 0 = 8 bytes) |
| `f16.gemv_w12_rmsop` | `LOKINFER_F16_GEMV_W12_RMSOP` | model | w12 decode GEMV shape of the rmsnorm ops after their separate rmsnorm (default: `f16.gemv_nk`) |
| `f16.w12_path` | `LOKINFER_F16_W12_PATH` | model | w12 GEMM path for M > 1, a tune rule on rows: direct / tensor / shared / unpack (docs/autotuning.md; Qwen iPhone: `rows<=16:direct; rows<=112:tensor; *:unpack`) |
| `f16.w12_tensor_shared` | `LOKINFER_F16_W12_TENSOR_SHARED` | model | legacy: `*:shared` in the default w12 path rule (the shared-tile kernel never won) |
| `f16.w12_tensor` / `f16.w12_tensor_max_rows` | `LOKINFER_F16_W12_TENSOR` / `_ROWS` | model | Apple10+: 12-bit tensor-op GEMM up to 112 rows (default on) |
| `f16.attn_tensor` | `LOKINFER_F16_ATTN_TENSOR` | model | Apple10+: tensor-op prefill attention (default on; ignored elsewhere) |
| `f16.attn_tensor_sg` | `LOKINFER_F16_ATTN_TENSOR_SG` | model | its simdgroups (16 query rows each) per threadgroup: 1 / 2 / 4 (default) / 8 |
| `f16.attn_tensor_gqa2` | `LOKINFER_F16_ATTN_TENSOR_GQA2` | model | tensor-op prefill attention: 1 = both q heads of a kv head per simdgroup, sharing every K / V fragment load (`lk_f16t_attn_gqa2_nax_*`; I4.60d); 0 (default) |
| `f16.attn_tensor_kb` | `LOKINFER_F16_ATTN_TENSOR_KB` | model | its keys per block: 32 (default) / 64 |
| `f16.attn_tensor_variant` | `LOKINFER_F16_ATTN_TENSOR_VARIANT` | model | its inner-loop variant bits (KB 32): 1 block pointer advance (bit-identical), 2 lazy rescale (threshold 8, log2), 4 scale folded into the exp2 fma; default 7 (iPhone A/B 2026-11-29: -5..-12 % per prefill chunk); 0 = original |
| `f16.attn_small_t_rows` | `LOKINFER_F16_ATTN_SMALL_T_ROWS` | model | prefill attention with 2 <= T <= this (max 32): T rows of the key-split decode kernel (row r at pos + r); default 8 on the Mac, 0 on the iPhone |
| `f16.attn_split_flash_max_t` | `LOKINFER_F16_ATTN_SPLIT_FLASH_MAX_T` | model | larger T up to this: the flash kernel with a key split + the combine, on caches of >= 32 T + 1024 keys; default 64 on the Mac, 0 on the iPhone |
| `f16.swiglu_one_loop` | `LOKINFER_F16_SWIGLU_ONE_LOOP` | model | prefill SwiGLU GEMM (steel, default 64x64 / 32x32 tiles): 1 = one K loop staging A once for gate and up (`lk_f16o_gemm_swiglu1_*`); 0 = two loops (default; the one-loop kernel measured -2 % at 1k rows, neutral at 2k, same energy, 2026-11-30) |
| `f16.steel_swizzle_mb` | `LOKINFER_F16_STEEL_SWIZZLE_MB` | model | steel GEMMs: walk M tiles fastest for weights above this many MB (fewer DRAM re-reads); 0 = off (default; no gain measured on the throttled M2 Max, 2026-11-30) |
| `f16.attn_tensor_window` | `LOKINFER_F16_ATTN_TENSOR_WINDOW` | model | Apple10+: tensor-op encoder window attention (default on) |
| `f16.rms_ss` | `LOKINFER_F16_RMS_SS` | model | decode: the `*_w12_ss` ops' rmsnorm sum of squares from the producing GEMV (no rmsnorm dispatch): 1 = a total by its last threadgroup, 2 = partials summed by the consumer, 0 (default) = off |
| `f16.tensor_tile_swiglu` | `LOKINFER_F16T_TILE_SWIGLU` | model | tensor-op SwiGLU (gate\|up) GEMM tile forced for every shape (plain GEMMs keep the automatic tile); Llama 3 iphone-gpu: `64x64` (2026-12-01: -4 % on gate\|up at 512 rows; forcing it on down too was +15 %) |
| `f16.attn_flash2` | `LOKINFER_F16_ATTN_FLASH2` | model | prefill attention (simdgroup path): a `lko_flash2` variant `bk{8,16,32}_q{0,1}_f{0,1}` (key tile, Q in threadgroup memory, load fences; bk8 has q0_f0, q0_f1, q1_f1), `off` (= `lko_flash`, the default) or a rule of them on `keys` (pos + T) |
| `f16.attn_gqa_pair` | `LOKINFER_F16_ATTN_GQA_PAIR` | model | prefill attention: both q heads of a kv head per threadgroup (opt-in; slower on Mac and iPhone) |
| `f16.tensor_96` | `LOKINFER_F16_TENSOR_96` | model | Apple10+: 64x96 tensor tile for N % 96 == 0 (opt-in) |
| `f16.cnn_batch` | `LOKINFER_F16_CNN_BATCH` | model | audio_cnn chunks per batch (default 8 macOS, 4 iOS) |
| `f16.lm_head_w12` | `LOKINFER_F16_LM_HEAD_W12` | model | w12 tied LM head GEMV shape (default 8x4; 4x2 / 8x2 / 4x4) |
| `f16.swiglu_il` | `LOKINFER_F16_SWIGLU_IL` | model | fused SwiGLU on [N, K] weights: `lk_f16o_gemm_swiglu_il_<tile>` (the loader interleaves gate / up rows: one accumulator set, A read once); tiles 64x64x16_1x2, 64x64x32_2x2, 32x64x32_2x2, 32x32x32_2x2; Llama mac-gpu 64x64x32_2x2 (2026-12-03) |
| `f16.attn_own_rows` | `LOKINFER_F16_ATTN_OWN_ROWS` | model | with an `f16.attn_own` keys rule: a rule on rows checked first, choosing an own variant or `keys` (defer); Llama mac-gpu `rows<=64:sg4_lzflf; *:keys` (2026-12-03) |
| `f16.cert_k` | `LOKINFER_F16_CERT_K` | model | certified LM head (lm_head_argmax_cert_opt) survivor cap: 256 (default), 16384, 32768; Llama mac-gpu 32768 (2026-12-04: ~8k survivors on a hard 8B token) |
| `f16.cert_dense` | `LOKINFER_F16_CERT_DENSE` | model | `1`: lm_head_argmax_cert_opt runs the dense head + lk_argmax_f32 (same token); default `0` |
| `f16.gemm_db` | `LOKINFER_F16_GEMM_DB` | model | `1`: aligned 64x64 big-tile f16 GEMMs (B transposed) run the double-buffered K loop (`lk_f16o_gemm_64x64_nt_db`, 66 GPRs, 2x threadgroup memory, bit-identical); `0` (default) = off (2026-12-07, under A/B) |
| `f16.steel_mid` / `f16.steel_mid_max_rows` / `f16.steel_mid_max_n` | `LOKINFER_F16_STEEL_MID*` | model | a third steel tile (default 64x32x32_2x2) for plain GEMMs that would take the big tile with m < max_rows and n <= max_n (4096); 0 rows (default) = off (2026-12-06: o / down at 256 rows +2.4-2.9 %) |
| `f16.gemm_aligned` | `LOKINFER_F16_GEMM_ALIGNED` | model | `1` (default): lk_f16o_gemm with M, N, K tile multiples runs the aligned variant (function constant 41, no edge code: 64x64 nt 69 -> 62 GPRs; prefill GEMMs 1.4-3.9 % faster from 512 rows, 2026-12-06); `0` = always the edge-checked kernel |
| `f16.rope_kv_v4` | `LOKINFER_F16_ROPE_KV_V4` | model | `1`: rope_kv_opt (head dim 128) with half4 per thread, 16 threads per head (bit-identical); Llama mac-gpu `1` (2026-12-04) |

Kernels read settings in their prepare hook (`kernelSetting(pc, key, def)`; `PrepareCtx::options`). **Tuned values
per model and device** live in `models/<model>/runtime_options.json` (`{"mac-gpu": {key: value, "_why": ...}}`;
`lk.runtime_options(model, target)`); the Qwen3-ASR benches and prof-lokinfer targets load it (prof runs record the
settings used in `settings.runtime_options`). An empty entry means the built-in defaults are the tuned ones. A key may be
scoped to one graph of a multi-graph model with a `<graph>:` prefix (Qwen3-ASR: `"encoder:f16.cnn_batch": "16"`):
the model's builder applies its own scoped keys over the plain ones and drops the others
(`models/qwen3_asr/model.py` `graph_options`; 2026-11-14, the encoder and the LM prefill want different steel tiles).
Environment variables still apply to every graph. CPU
knobs (`LOKINFER_THREADS`, `LOKINFER_POOL_QOS`, `LOKINFER_GEMM_SPLIT`, `LOKINFER_SME2`, `LOKINFER_WINO_MIN_TILES`)
are still environment-only (phase 2 is GPU work).

**Threadgroup size guard [built 2026-11-10]**: a dispatch whose threadgroup exceeds the pipeline's
`maxTotalThreadsPerThreadgroup` (register use can push it below 1024; a 512-thread GEMV variant did) is not run by
Metal and leaves garbage silently. `GpuContext::dispatch` / `dispatchThreadgroups` check it and fail the call through
the command-buffer error path, naming the function (`threadgroupFits`; test `[gpu]` in tests/unit/test_runtime.cpp).

### Per-model settings in the model file [built 2026-11-12]

A model's tuned settings per device (`models/<m>/runtime_options.json`, `{"mac-gpu": {key: value}, ...}`) travel
inside its `.lkm` (format version 4: string metadata, `Model::metadata`): `CompiledModel.save(path,
runtime_options=<dict or json path>)` stores them as `runtime_options.<device>.<key>` = value (unknown keys refused,
`_` comment keys dropped). `Executable::create` applies the entries of the device it runs on
(`runtimeDeviceKey(gpu)`: mac-gpu / mac-cpu / iphone-gpu / iphone-cpu, by platform and whether the model has GPU
kernels) for every key the caller did not set; the caller's settings and the environment variables still win;
`RuntimeOptions::modelSettings = false` ignores them. So the native API (the app) gets each model's tuned
configuration with `Executable::create(model, {}, {})`, no copy of the JSON in the app. `Executable::setting(key)` /
Python `exe.setting(key)` return a setting's effective value. Same idea as ONNX Runtime's session config read from
the model's metadata (`ORT_LOAD_CONFIG_FROM_MODEL`, `inference_session.cc`); llama.cpp / MLX compile per-device
tables in instead.

## Memory (no copies of graph inputs, outputs or weights) [built]

All runtime memory is 16 KiB page-aligned host memory. When a model uses the GPU, memory is wrapped without copying
as a shared-storage `MTLBuffer` (unified memory: CPU and GPU see the same bytes):
- **runtime-allocated storage** comes from a size-class pool (pages up to 1 MiB, then 8 classes per power of two),
  because wrapping memory and changing the residency set are too expensive per call;
- **constants**: every `.lkm` weight (mmapped, 16 KiB-aligned) and every captured tensor are wrapped in place,
  **once per process** [built 2026-11-09]: the wrap is shared by every model whose constants are the same memory
  (`wrapConstantStorage`, keyed by page range), and `.lkm` / blob files already mapped by the process map to the same
  pages (`mapFile` cache keyed by device, inode, size and mtime). Before, each model wrapped its own: three Qwen3-ASR
  decode graphs over the same blobs on the iPhone took 3 x 3.44 GB of GPU allocations and hit the GPU watchdog
  (test: `test_remote.py::test_models_over_the_same_blobs_share_gpu_memory`, +8.4 MB per extra 8 MB model before);
- **inputs**: GPU tensors are used as is; any other caller memory that comes with an owner (every Python tensor)
  is wrapped in place, the enclosing page range with an offset, so alignment doesn't matter. The wrap is cached
  per input, so calling again with the same tensor costs nothing. Only ownerless raw memory (C++ callers that pass
  no owner) is copied, because the runtime couldn't keep it mapped. The remote executor (`lokinfer-serve`, LokiHost)
  copies a RUN's inputs once into owned page-aligned memory before its timed calls, so they are wrapped like a
  Python caller's (before 2026-11-02 every timed iPhone GPU call copied them: MNIST B=1024, 3.2 MB per call).
  Its **device tensors** (`ALLOC_TENSOR`; RUN2 input kind 3) are owned page-aligned memory too, bound with no copy
  at all: the view points at the device tensor, with its owner, so a GPU model wraps it once and keeps the wrap
  across calls. A mutable input (`buffer<...> mutable`, e.g. Qwen3-ASR's KV cache) must be one: RUN / RUN2 refuse
  any other input for a mutable arg ("input i is mutable: pass a device tensor") instead of running it on a copy
  whose writes would be lost [built 2026-11-05].

Releasing a GPU buffer while a segment is open is deferred until that segment completes (no commit + wait mid-call).
Buffers only GPU kernels touch are planned in their own arena by the compiler (`gpu_only`, `docs/passes/bufferize.md`),
which keeps Kokoro's GPU arenas small (rand510 7.7 GB → 0.7 GB).

## GPU (Metal 4, `src/runtime/gpu.cpp`) [built]

- There is one process-wide context: device, `MTL4CommandQueue`, one argument table, one residency set holding
  every buffer, and **segment slots** (each a command allocator, a command buffer and a parameter ring buffer:
  Metal 4 has no `setBytes`; 2 on macOS and iOS).
- **Residency commits** [built 2026-11-06]: wrap / release only mark the residency set dirty; it is committed at the
  next encode. An uncommitted removal keeps the allocation alive, so `GpuContext::trim()` (commitAndWait + commit
  the set) must follow big frees outside a run: the remote server calls it when a client disconnects and on
  FREE_TENSOR. Before, a freed Qwen3-ASR model's 3.6 GB stayed allocated until the next GPU call (on the iPhone,
  through a following CPU-only session).
- **Thread safety** [built 2026-11-03]: the context is one shared encoder, guarded by a recursive mutex.
  `Executable::run` of a GPU executable holds it for the whole call; `commitAndWait`, buffer wrap/release and
  pipeline lookup take it themselves. So calls of different models (or `submit()` on a worker thread plus
  `Tensor.numpy()` on the caller's) never interleave their encoding; GPU calls from several threads serialize.
- One compute encoder per GPU segment. A segment ends at a `sync gpu_to_cpu` or at the end of the call (commit
  and wait), or before a CPU kernel (`commitAsync`: commit without waiting, its keep-alive objects and deferred
  releases held until it completes). **Several segments in flight** [built 2026-11-02]: with two slots
  (`LOKINFER_GPU_INFLIGHT`, 1-4; default 2 on macOS and iOS) the next segment is encoded while the previous one
  still runs (while nothing is in flight the last slot is reused, so single-segment calls behave as with one); its
  first dispatch then waits for the queue's earlier work (`barrierAfterQueueStages`, since Metal 4 doesn't order
  command buffers), and one autorelease pool spans all open / in-flight segments (pools are LIFO). Kokoro app59f
  Mac GPU (prof-lokinfer, interleaved): 1 slot 50.72 / 50.69 ms, 2 slots 50.18 / 50.09 ms, 3 slots 50.17 ms. The
  profile shows why the gain is small: with one slot the CPU waited 13.6 ms per call for the in-flight segment
  before encoding the next; with two that wait drops to 1-3 ms but reappears at the next `sync gpu_to_cpu`
  (24.6 → 36 ms): the call is GPU-bound. GPT-2 Mac GPU (prof-lokinfer, interleaved): prefill T=128 5.04 → 4.90 ms,
  decode 2.17 → 2.03 ms. iPhone 18 Pro Max (remote executor, interleaved): Kokoro app59f 65.6 → 64.9 ms, GPT-2
  decode 5.81 → 5.59 ms, but GPT-2 prefill T=128 bimodal at 2 slots (11.3 or 12.9 ms vs a steady 11.56 at 1), so iOS
  keeps one slot (the dashboard goal: Kokoro and GPT-2 must never regress). Waits spin on the shared event for up to
  2 ms before blocking (the blocking wait added ~100 µs of wake-up latency per call).
- **GPU failures** [built 2026-11-02]: every commit carries a Metal 4 commit-feedback handler; a command buffer
  that fails (GPU fault, timeout, out of memory) is recorded, waits stop blocking on the event it would never
  signal, and the call (or the next `sync gpu_to_cpu`, before any CPU kernel reads its results) returns
  `GPU command buffer failed: ...` instead of hanging the process. A timeout (Metal error 1) gets a hint (split the
  work: smaller chunks / fewer rows per call).
  **Each commit gets a fresh `MTL4::CommitOptions`** [fixed 2026-11-05]: a reused options object delivered feedback
  for its first commit only, so every later failure was silent and the call returned zeros as a success.
  **Sentinel** [2026-11-05, user's choice: correct per call, no latency]: the completion event can signal ~50 µs
  before a failed buffer's feedback arrives. The last dispatch of every command buffer, `lk_runtime_sentinel`
  (`kernels/gpu/elementwise.metal`), copies a per-segment marker into a shared 4096-slot buffer. A failed buffer is
  aborted before reaching it, so after the event wait, `commitAndWait` checks the markers: all present, success with
  no wait; one missing, it waits for that buffer's feedback (spin, then a bounded block), so the error belongs to
  the call that caused it. Cost ≈ 0.01 ms per call (GPT-2 decode 2.05 vs 2.04 ms); a per-call feedback wait cost
  +0.05 ms (2.5 %).
- **Barriers**: before each GPU kernel, the executable compares its read and write **byte ranges** with those of
  the dispatches since the last barrier. It inserts a barrier only on a RAW, WAW or WAR conflict. Independent
  dispatches run concurrently.
  The tracker resets with each new segment (command buffer), and the first kernel of a new segment always gets a
  barrier [fixed 2026-11-06]: a commit inside a kernel (work budget, params ring full) puts that kernel's later
  dispatches into the new buffer, where the next kernel would otherwise race them.
- **GPU work budget** [built 2026-11-06, iOS]: heavy kernels report their FLOPs (`GpuContext::addWork`: the steel
  GEMMs, prefill and window attention); once the open command buffer holds more than the budget (iPhone 2e11 FLOPs
  ≈ 0.1 s; none on the Mac; `LOKINFER_GPU_WORK_BUDGET_GFLOP` overrides), it is committed. iOS aborts command buffers
  that run too long (`MTL4CommandQueueErrorDomain` 1): a 1473-row Qwen3-ASR prefill had ~0.6 s of GPU work per
  buffer when only the params ring split them. Decode GEMVs report ~no work, so decode gets no extra commits.
- **Metal 4 command buffers don't retain resources.** Library kernels (MPS) hand their temporary objects to
  `GpuContext::keepAlive`, and the segment holds an autorelease pool until completion. Without this, MPS crashed
  after encoding.
- MPS kernels encode straight into lokinfer's encoder (`encodeWithMTL4CommandEncoder:`). They are ordinary kernels
  such as `gemm_f32_gpu_mps`.
- **Record / replay** [built 2026-11-02, opt-in: `LOKINFER_GPU_REPLAY=1` (`=verbose` logs the decision) or
  `RuntimeOptions::gpuReplay`; `Executable::gpuStrategy()` says what a model uses] (`src/runtime/gpu_replay.*`).
  **Known bug (2026-11-14, I4.50):** a kernel whose host code reads an input's *value* (Qwen3-ASR's attention reads
  the position to size its key splits) is recorded with the first call's value; Qwen3-ASR's greedy loop under
  `gpu.replay=1` diverged at token 2 on the iPhone. Don't enable replay on such models until eligibility checks it.
  Fix for Qwen3-ASR decode (2026-11-14, I4.54): `f16.attn_decode_pos_free = 1` (split count from the cache capacity,
  split size computed from pos on the GPU): with it, replay = 1 decodes the same tokens as direct encoding (Mac, 6 / 6
  runs). `gpu.replay = 2` still diverges with it (a separate bug in the private-copy mode, open).
  Eligible: no `dim.read` (every size of a call is a function of its input shapes) and all GPU kernels in one
  segment (no CPU kernel or `gpu_to_cpu` sync between the first and the last). The first call with a given set of
  input shapes runs normally while the context tees every dispatch (pipeline, bound buffers, parameters, grid,
  barrier) into a recorder; the commands are then written once into an indirect command buffer (pipelines rebuilt
  with `supportIndirectCommandBuffers` and made resident, parameters copied into a buffer the replay owns). Later
  calls with the same shapes still interpret the non-GPU instructions (views, allocations, syncs), but a GPU kernel
  only compares its argument buffers with the recorded ones and re-binds the ICB commands whose argument moved
  (inputs, fresh outputs: one `setKernelBuffer` each), adds a barrier if the hazard tracker now wants one the
  recording didn't have, and the last GPU kernel encodes one `executeCommandsInBuffer`. Up to 4 shape signatures
  are kept. MPS kernels (they encode their own work) or a params-ring flush during the recording turn it off for
  that executable. Results are bit-identical to direct encoding (unit tests, incl. the barrier stress graph and
  moving inputs/outputs). **Measured: it loses, so it stays opt-in.** MobileNetV2 GPU N=1 on the Mac
  (prof-lokinfer, the runtime-overhead case): direct 1.117-1.128 ms, replay 1.152 / 1.152 ms (+3 %). As the
  research predicted (`impl-notes/research-metal-runtime.md` §3), direct encoding already overlaps the GPU, and an
  ICB's dependent chain runs slower on the GPU (≈2.6 vs 2.05 µs per dependent dispatch) than the CPU encode it
  saves. iPhone 18 Pro Max (remote executor, 3 interleaved rounds of 500 calls): direct 1.007-1.009 ms, replay
  1.048-1.049 ms (+4 %). It could still pay off where the CPU is the bottleneck (tiny graphs, energy).
  **Root cause, investigated 2026-11-02** (Metal System Trace, per-call command-buffer GPU time, no per-dispatch
  timestamps): the GPU itself runs the replayed call ~5.5 % slower (0.994 vs 0.942 ms; ≈1 µs more per command for
  55 dispatches). Ruled out by A/B: ICB-capable pipelines in the direct path (no change: 1.112 / 1.106 vs 1.116 /
  1.102 ms), `optimizeIndirectCommandBuffer` (1.141 vs replay 1.136 ms), dropping every ICB barrier (no gain, and
  incorrect). So it's the indirect execution's per-command cost, while the CPU work replay can save is only the
  ~55 µs of encoding (the interpreter still walks the graph) — on GPU-bound models they cancel.
- **Early commit** [built 2026-11-02, default `kEarlyCommit = 2`, `LOKINFER_GPU_EARLY_COMMIT=N`, 0 = off]: the
  investigation above showed the real per-call overhead is serial — CPU encodes every dispatch, then commits, then
  the GPU starts ~75 µs later. Committing the first 2 GPU kernels of the call right away lets the GPU start while
  the CPU encodes the rest into the next segment (2 in flight). Mac GPU: MNIST B=1 0.262 → 0.216 ms, GPT-2 decode
  2.10 → 2.04, prefill T=128 5.21 → 4.90, MobileNetV2 N=1 1.106 → 1.088, Kokoro app59f unchanged (49.2 / 49.1). iPhone: GPT-2 prefill T=128 11.44 →
  11.30 ms, MNIST B=1024 0.68 → 0.66, but a 3-kernel graph got slower (MNIST B=1 0.15 → 0.17), so on iOS only graphs
  with ≥ 8 GPU kernels commit early (`kEarlyMinKernels`).
  **Commit growth** [built 2026-11-09; default 4 on macOS, off on iOS until measured there; `gpu.commit_growth`]:
  after the first early commit of N kernels, further commits at segments of 4N, 16N, ... kernels. With one early
  commit, the GPU finished the 2-kernel first segment long before the CPU had encoded the rest, then waited for the
  second buffer (Qwen3-ASR decode: 0.08-0.37 ms per call). `prof-lokinfer overhead` (alternating, one process): GPT-2
  decode 2.25 -> 2.18 ms, prefill T=128 6.97 -> 6.74, Qwen3-ASR decode C=480 idle 1.08 -> 0.67 ms (e2e -2.8 %),
  Kokoro app59f 58.3 -> 57.1 (loaded machine); MNIST B=1 and Qwen enc unchanged. 2 slots in flight suffice
  (3 / 4: no better).
- **Small inputs are copied, not wrapped** [built 2026-11-09]: a GPU input ≤ 64 KiB that is not the cached object of
  the previous call (Python makes a new tensor per call for token ids, positions, an embedding row) is copied into
  pooled runtime memory. Wrapping it meant a new MTLBuffer and a residency-set add / remove, i.e. one residency-set
  commit per call (Qwen3-ASR decode: 1.00 -> 0.00 per call). Bigger inputs are still wrapped (Qwen prefill / enc
  inputs: one residency commit per call remains; not measured as a cost).
- **Where a synchronous call's GPU idle goes** (`prof-lokinfer overhead`, Mac, 2026-11-09): start (call -> first
  command buffer running on the GPU) 0.10 ms for MNIST, 0.17-0.19 for GPT-2, 0.28-0.35 for Qwen3-ASR decode (Python
  argument conversion 20 µs, binding + plan ~50 µs to the first encode, the rest between the commit and the GPU
  starting: not explained yet, not the residency set's size); tail (last GPU end -> the call returns) 0.04-0.14 ms.
  Both only disappear when calls don't wait for each other (pipelined decode: phase 3, E2E). (An overlapped GPU→CPU readback of Kokoro's `F` is no longer needed: the duration predictor
  runs on the CPU in both builds.)

## Memory footprint per model [measured 2026-11-02]

`bench/models/measure_memory.py [mac|iphone]`: every (model, graph, case) runs in a **fresh executor process**
(Release `lokinfer-serve` on the Mac; LokiHost on the phone, restarted through SHUTDOWN + the deploy watchdog), with
the model blob uploaded beforehand so the upload buffer isn't counted; three calls; numbers are MiB above the idle
executor, read from the remote MEMORY message. **footprint** = `phys_footprint` (what iOS's per-app memory limit
counts; clean mmapped weight pages are not in it), **resident** = RSS (includes the mmapped weights once touched),
**GPU** = `MTLDevice.currentAllocatedSize` (includes the no-copy wraps of mmapped weights and of runtime memory, so
it overlaps the other two: unified memory).

| model | graph | case | Mac peak footprint | Mac peak resident | Mac GPU | iPhone peak footprint | iPhone peak resident | iPhone GPU |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Kokoro-82M | CPU | app59f | 166 | 633 | – | 542 (steady 96) | 932 | – |
| Kokoro-82M | CPU | s28f | 834 | 1301 | – | 815 | 1282 | – |
| Kokoro-82M | GPU | app59f | 134 | 131 | 706 | 138 | 127 | 706 |
| Kokoro-82M | GPU | s28f | 318 | 316 | 1396 | 329 | 317 | 1396 |
| MNIST MLP | CPU | B=1 | 0.6 | 1.5 | – | 0.2 | 1.5 | – |
| MNIST MLP | GPU | B=1 | 7.4 | 7.6 | 3.6 | 9.4 | 3.4 | 3.4 |
| ResNet-18 | CPU | N=1 | 13.5 | 59 | – | 12.1 | 58 | – |
| ResNet-18 | GPU | N=1 | 9.7 | 10.1 | 93 | 18.9 | 5.8 | 93 |
| MobileNetV2 | CPU | N=1 | 13.3 | 28 | – | 11.3 | 27 | – |
| MobileNetV2 | GPU | N=1 | 9.6 | 10.1 | 27 | 15.6 | 5.6 | 27 |
| DCGAN G | CPU | N=1 | 2.1 | 16.3 | – | 1.5 | 16.0 | – |
| DCGAN G | GPU | N=1 | 10.2 | 11.3 | 18.4 | 17.7 | 6.1 | 18.4 |
| DCGAN D | CPU | N=1 | 2.5 | 13.6 | – | 2.1 | 13.5 | – |
| DCGAN D | GPU | N=1 | 7.3 | 7.7 | 13.8 | 11.7 | 3.5 | 13.8 |
| GPT-2 124M | CPU | prefill T=128 | 7.0 | 480 | – | 5.6 | 479 | – |
| GPT-2 124M | GPU | prefill T=128 | 21.5 | 23 | 633 | 22.0 | 11.9 | 633 |

Reading it: weights never count against the footprint (mmapped `.lkm`, wrapped without copies; GPT-2's 480 MiB
resident is its weights). Kokoro's footprint is activations and grows with the frame count: the CPU graph holds
834 / 815 MiB (Mac / iPhone) at s28f, the GPU graph 318 / 329 MiB (its `gpu_only` arena is planned separately and
freed at last use). The iPhone CPU app59f peak (542 MiB) is a transient of the first call (steady 96 MiB; Mac 166 for
both), not seen on the Mac — not investigated further. Everything is far below the phone's limit (LokiHost has the
increased-memory-limit entitlement).

## Memory pressure (remote executor) [built 2026-11-07]

Under system memory pressure iOS reclaims the cheapest memory first: clean file-backed pages, i.e. a CPU model's
memory-mapped weights, which then come back from flash at the next step (Qwen3-ASR's CPU decode: 2-3 s steps, then a
`fc-thrashing` jetsam; docs/models/qwen3-asr.md "Memory under pressure"). The executor makes that visible and
optionally prevents it:

- **MEMORY** (feature `memory_pressure`) adds `available` (`os_proc_available_memory()`: bytes before this app's
  jetsam limit; iOS only, -1 on macOS), `pressure` (the last level of a process-wide `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`
  source: normal / warn / critical; it only fires on transitions) and `pressure_events`, `pageins`
  (`task_events_info`: a weight re-read from flash is a page-in; a warm timed region has none), `weights` /
  `weights_resident` / `weights_locked` (the loaded models' mapped constants, `mincore`), `system_free` /
  `_file_backed` / `_compressor` / `_wired` (`host_statistics64`). `RemoteDevice.memory_check()` = (pressure is
  normal, a one-line summary). The iPhone Qwen bench never records a case that starts or ends under pressure or
  pages in more than the weights; the test harness prints a warning at connect.
- **PIN_MODEL** (feature `pin_model`), per model: `willneed` (madvise read-ahead, no protection), `lock` (mlock: works
  on iOS, but wired pages are charged to `phys_footprint`, i.e. against the app's limit, and on the Mac the footprint
  stays after munlock), `gpu` (no-copy MTLBuffers over the constant pages in a residency set of their own, committed
  + `requestResidency()`: not charged to the footprint on the Mac, but charged like mlock on iOS (Qwen3-ASR: +3.2
  GB); the GPU graphs' weights are held for free only by the queue's own set while GPU work runs), `unlock`. All or nothing; the pins go with FREE_MODEL / disconnect
  (before the mappings). Not on by default in the runtime; the iPhone Qwen bench pins its CPU graphs ("gpu": 0
  page-ins under pressure, no speed cost in an alternating A/B; on iOS the footprint grows by the weights' size).

## CPU kernels and the thread pool [built]

`rt::ThreadPool::global()` (`src/runtime/thread_pool.cpp`): persistent workers at `QOS_CLASS_USER_INTERACTIVE`, sized
to the P-core count, plus the E-cores on chips with < 4 P-cores (iPhone: 6 workers); the caller participates in
`parallelFor`, workers spin 50 µs before sleeping, the hand-off is lock-free, and `park()` puts spinning workers to
sleep before a multithreaded library call. Kernels decide themselves (user decision): small work runs inline on the
calling thread, work above a per-kernel threshold goes to the pool (e.g. the fused convs: 4 M MACs). The executor
itself runs ops one at a time. Variants for benchmarking (read once at pool creation): `LOKINFER_THREADS=N`
(pool size incl. the caller; 1 = mono-thread) and `LOKINFER_POOL_QOS=default|utility|user-initiated|user-interactive`.
Mac comparison (2026-11-02): the pool is 2.5× faster than mono-thread on MobileNetV2 / Kokoro, and user-interactive
QoS 6 % faster than default QoS on MobileNetV2 ([benchmarking.md](benchmarking.md) "CPU runtime variants"; iPhone
pending).

## Mixed CPU/GPU graphs [built]

Allowed, with **device boundaries written explicitly by the Python graph** (user decision 2026-11-01: devices are
explicit in the IR, never inferred). Constants live on their tensor's device; `ops.to_cpu` / `ops.to_gpu` emit
`%y = sync ... %x`. Memory is unified, so nothing is copied. The compiler only verifies residency
(`docs/verifier.md`). A GPU model is normally GPU end to end, with weight preparation hoisted into init.

## Profiling [built]

`Executable::setProfile(ProfileOptions{1, gpuSerialize})` records every following call: per kernel the CPU wall time
and int arguments, for GPU kernels two Metal 4 counter-heap timestamps (`GpuContext::profileStart` /
`profileKernelBegin` / `profileKernelEnd`; the begin stamp goes after the kernel's first barrier) and the time spent
waiting for the in-flight segment, plus syncs, every dispatch (pipeline function, grid) and every `mem.plan` /
`buffer.alloc`. `takeProfileJson()` returns and clears the records. Off by default (one branch per instruction and
per dispatch). `LOKINFER_PROFILE=1|2` still prints the per-kernel table to stderr (serializing GPU kernels).
The remote executor exposes it as `PROFILE` / `TAKE_PROFILE`, and `rt::gpuInspectJson` (pipeline statistics, native
binary archives) as `GPU_INSPECT`. Tools and formats: [profiling.md](profiling.md).
`Greedy` (22, feature "greedy", I4.50) runs a whole greedy decode loop on the device: model id, KV device tensor,
first token, start position, max new tokens, width, EOS ids -> tokens + on-device time. Steps run back to back with
the argmax on the device's CPU, as the llama.cpp / MLX Swift harnesses loop; one RPC per step left the GPU idle
between steps (+4 ms per token on the iPhone). `RemoteDevice.greedy()` in python/lokinfer/remote.py.
`LOKINFER_DEBUG_SKIP_KERNELS=name[,name...]` (timing-only, WRONG results): dispatches of kernels whose function name
contains one of the strings are not encoded. It bounds what removing a kernel would save before building the fusion
(guide-details "Fuse a lot more kernels": bound by deletion; I4.55).

## Untrusted input [built]

The `.lkm` loader and the remote executor (the iPhone test host listens on the network) treat their bytes as
hostile: overflow-safe bounds, validated enums, ids and constant sizes, frame-size caps (and a payload buffer that
grows as bytes arrive, never to the claimed size up front), tensor shape ↔ byte-count checks, Metal function names
restricted to identifiers, and `verifyModel` before any model is executed. Device tensors are capped (4 GiB of
live device tensors, at most 4096, each ≤ the 2 GiB frame cap so READ_TENSOR fits one reply; memory is anonymous
pages, zeroed, committed only when touched), handles are looked up (an unknown or freed handle is an error), and a
WRITE_TENSOR must match the device tensor's dtype and shape exactly with no trailing bytes. The protocol is fuzzed in
the unit suite (`tests/unit/test_remote_fuzz.cpp`, docs/correctness-testing.md).
The executor serves one client at a time; a client that disappears without closing (Mac asleep, USB tunnel reset)
is detected by TCP keepalive (~25 s: 10 s idle, 3 probes 5 s apart) and the next client is accepted, and writes to
a closed client fail instead of raising SIGPIPE (`SO_NOSIGPIPE`) [built 2026-11-03].
