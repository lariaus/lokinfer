# Research: weight packing, lossless compression, Apple GPU profiling (2026-11-11)

> Profiling tools: `tools/prof-lokinfer` (Rust) is the profiler; `tools/prof-lokinfer-legacy` is the Python tool it replaced (the same commands and run format, kept as the reference of the parity tests); see [docs/profiling.md](../profiling.md) "Two profilers".

Scope: the guide's sections "Weight Packing", "Lossless weight compression", "Have better tooling around profiling",
"General I/O kernels static spec optimization" and "General kernel performance optimization", applied to Qwen3-ASR on
the M2 Max (Apple8, simdgroup_matrix) and the iPhone (Apple10, Metal 4 tensor ops). Prefill dequantizing GEMMs are
covered in [research-dequant-gemm-prefill.md](research-dequant-gemm-prefill.md) and small-M GEMMs in
[research-small-m-gemm-apple.md](research-small-m-gemm-apple.md); this note does not repeat them.

Labels: **[E]** = evidence (read in a source or measured by us, cited), **[I]** = my inference.

## 0. Where we stand (for scale)

- [E] w12 = 12.0 bits per LM weight + ~3 exact corrections per row (docs/kernels/gemm.md "12-bit weights"). The
  entropy floor we measured: exponent 2.62 of 5 bits, sign + mantissa 7.99 of 11, order-0 10.55 of 16 bits
  (worklog 2026-11-09). So **no lossless format can take off more than ~12 % of w12's bytes**, and a fixed-length
  one realistically 3-6 % (section 2).
- [E] Mac decode in-model, C = 480: the whole step moves 2.73 GB in 10.4 ms = 263 GB/s = 70 % of 375 GB/s; gate|up
  292 GB/s, o / down 280, qkv (+ rms) 236, LM head 358-373 (worklog 2026-11-09 20:40; gemm.md). The in-model
  efficiency gap (~30 %) is larger than anything compression can still give on the Mac. On the iPhone the GEMVs are
  already at the bus (todo.md: "iPhone at the bus"), so **byte savings convert ~1:1 there**.
- [E] Already tried and closed (don't redo): [K, N] -> [N, K] GEMV layout, GEMV shapes per op, SLC prefetch of the
  next GEMV's weights during attention (+0.6..+3.2 %), two-step loads, vector x loads, 1 row per simdgroup, split
  planes vs interleaved planes for the GEMM B loader (no difference), math modes (I4.3).

## 1. Weight packing / layout reordering

### Sources

- **Marlin** (IST-DASLab; https://github.com/IST-DASLab/marlin, Red Hat write-up
  https://developers.redhat.com/articles/2024/04/17/how-marlin-pushes-boundaries-mixed-precision-llm-inference) [E]:
  weights and group scales are reshuffled offline so that each thread's tensor-core fragment is one wide contiguous
  load and shared-memory accesses are conflict-free; plus async global loads (bypassing L1), a circular smem queue,
  Stream-K-like K partitioning. Near the ideal 3.87x over f16 up to batch ~16-32.
- **Machete** (vLLM, https://developers.redhat.com/articles/2024/10/14/introducing-machete-mixed-input-gemm-kernel)
  [E]: the same "pre-shuffle" rationale spelled out: `ldmatrix` cannot rearrange 4-bit data, so without reordering a
  thread needs four 8-bit loads per MMA; after reordering one 32-bit load, and interleaving four MMAs' data gives one
  128-bit load per thread. Interleaving also lets several values be converted in parallel with shifts/masks. Weights
  are the A operand (Y^T = W^T X^T) so the upconverted weights never go back to shared memory.
- **TensorRT-LLM / FlashInfer** (`preprocess_weights_for_mixed_gemm`,
  https://docs.flashinfer.ai/generated/flashinfer.fused_moe.interleave_moe_weights_for_sm90_mixed_gemm.html) [E]:
  the mixed-input kernels require an interleaved layout prepared at load time; T-MAC (https://arxiv.org/pdf/2407.00088)
  permutes weights "to align the weight load with the memory transaction" and to avoid reordering after unpacking.
- **MLX qmv / qmm** (https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/quantized.h) [E]: decode
  GEMVs read plain row-major packed rows (2 simdgroups x 4 rows, each lane 2 packs; e.g. 8 B per lane per row for
  4-bit), no reordering; non-power-of-two widths (3/5/6-bit) use 3- or 5-byte packs. Trick: x is pre-divided by 16,
  256, 4096 so masked (not shifted) weight fields can be multiplied directly; the affine bias becomes `bias * sum(x)`.
  qmm dequantizes into threadgroup memory per tile (no fragment-order packing).
- **llama.cpp Metal** (ggml-metal-impl.h, master) [E]: `N_R0` rows per simdgroup / `N_SG` simdgroups per threadgroup
  per type (Q8_0 2/4, Q4_0 4/2, new `*_SPLIT` 8-row variants for iq types); row-major blocks, no GPU repacking (the
  repacking `Q4_0_4x8` etc. is CPU-only).
- **Apple microarchitecture** [E]: a device load moves at most 4 x 32 bit per thread per instruction (dougallj,
  https://dougallj.github.io/applegpu/docs.html), global cache line 128 B
  (https://github.com/philipturner/metal-benchmarks). Shifts are slow relative to bitwise ops on M1-class GPUs:
  LSHIFT32 ~4 cycles, RSHIFT32 ~7.9, BITWISE32 ~1.06, POPCOUNT32 4 (metal-benchmarks).
- **Apple, "Metal Compute on MacBook Pro"** (https://developer.apple.com/videos/play/tech-talks/10580/) [E]: "Due to
  the wrapping characteristics of uint in the shader language spec, this disables vectorized loads"; use signed
  indices. Also: separate L1s for buffer and texture reads; private textures get lossless compression automatically.

### What applies to us

- [I] **GEMV**: our w12 GEMV already reads contiguous 512 B (hi) + 256 B (lo) per simdgroup-row step with 16 B / 8 B
  lane loads, i.e. fully coalesced 128 B lines, the same pattern MLX and llama.cpp use. Neither framework repacks
  for GPU GEMV, and our CPU "packed linear stream" test was neutral (97 vs 95 GB/s). Expect nothing from GEMV
  re-tiling on Apple; the in-model gap is dispatch ramp / tail / dependency, not access pattern.
- [I] **Mixed-input GEMM**: Marlin / Machete's fragment-order pre-shuffle is the one packing idea we have not tried.
  It matters where a lane loads its own MMA fragment from device memory with narrow loads: the iPhone
  `lk_f16t_gemm_w12_nax` loads one u32 of hi + one u16 of lo per row for 4 consecutive k (gemm.md), i.e. 4 B + 2 B
  loads. Pre-shuffling the planes so that a lane's data for 4 k-steps is contiguous turns these into 16 B + 8 B loads.
  The Mac direct GEMM is load-limited too ("loads, not the unpack ALU", gemm.md), but its loader already uses 16 B.
- [I] The shift cost table supports the existing "two weights per 32-bit op" unpack and suggests one more step: lay
  the planes out (at pack time) so the f16 bits land with masks + one shift, MLX-style (already listed as #5 in
  research-dequant-gemm-prefill.md).

## 2. Lossless weight compression

### Sources

- **DFloat11** (Zhang et al., NeurIPS 2025, https://arxiv.org/abs/2504.11651, code
  https://github.com/LeanModels/DFloat11) [E]: Huffman on the bf16 exponent (entropy ~2.6 of 8 bits; ~40 exponent
  values used), sign + mantissa raw, 10.8-11.1 bits per weight (67.6-69.5 %). GPU decoder: hierarchical 256-entry
  LUTs in shared memory (unused codes 240-255 as LUT pointers), each thread decodes 8 B, a 5-bit gap array per
  thread, two-phase (count + Blelloch prefix sum, then decode into smem and write HBM). Decompresses a whole
  transformer block to HBM before its matmuls: a **capacity** win, not a bandwidth win; diffusion models with
  no offload run 4-5.5 % slower than bf16.
- **ZipNN** (IBM, https://arxiv.org/html/2411.05239v2) [E]: byte grouping (exponent stream vs mantissa stream) +
  Huffman; bf16 models -> ~66 % size; the exponent stream compresses to ~33 %, mantissa bytes ~100 %; LZ adds nothing
  (shuffling weights did not change zstd's ratio); "clean" (rounded) models compress further; FSE only 0-2 % better
  than Huffman but >2x slower. CPU decode 1.65 GB/s per thread, up to 80 GB/s with 16 workers. Hugging Face's Xet
  storage adopted byte grouping.
- **Huff-LLM** (https://arxiv.org/abs/2502.00922) [E]: Huffman on subsets of weight bits with a hardware decoder
  (<6 % area), up to 32 % smaller, up to 31 % lower latency, simulated / FPGA only (no GPU kernel).
- **ZipServ / ZipGEMM** (ASPLOS '26, https://www.cse.ust.hk/~weiwa/papers/zipserv-asplos26.pdf) [E], the most
  relevant: in 99.6 % of 3,875 matrices the top-7 exponents are **numerically contiguous**, covering 96-97 % of
  weights; entropy 2.57-2.74 bits. Format TCA-TBE: per 8x8 tile three 64-bit bitplanes hold a 3-bit code (1..7 =
  base exponent + offset, 0 = fallback), a packed sign+mantissa byte array for covered weights only, full bf16 for
  fallbacks; position of each element in the packed arrays via popcount over the bitmap prefix. Expected cost
  `r(n+8) + (1-r)(n+16)`: 3-bit codes 11.3 bits/weight vs 12.1 for 4-bit codes and 12.4 for 2-bit. Fused
  decode-in-registers GEMM: 1.31x (RTX4090) / 1.36x (L40S) average over cuBLAS at batch 8-32, max 2.21x, slower on
  small layers (0.79x on Llama-8B o_proj); decoupled decompressors (DietGPU, nvCOMP, DFloat11) reach only
  0.17-0.34x of cuBLAS, and their decoders reach 43.7 % / 76.5 % of peak bandwidth (DietGPU / DFloat11, L40S).
- **NyoomFloat12** (preprint, https://www.alphaxiv.org/abs/2610.nyoomfloat12) [E, self-reported]: per-matrix
  power-of-two scale puts 99.7 % of exponents in one 16-value window; 8 weights in 12 bytes, escaped groups stored
  verbatim; fused GEMV 13 register ops + 3-op escape check, 1.26x a matched bf16 GEMV on H100; DFloat11 decode only
  27 % of peak bandwidth on the same tensor. **This is essentially our w12** (we get the window for free because
  |w| < 2 and the f16 exponent is shifted).
- **Entropy coding near the Shannon bound** (https://arxiv.org/html/2606.15789) [E]: tile-aligned rANS substreams
  (DietGPU-based, lane-owned states, table in smem), fused with a CUTLASS GEMM via a decoder warp + double buffer;
  up to ~1.2x CUTLASS at large batch, and "degrades gracefully to an unfused decode-then-GEMM schedule at low batch"
  (i.e. it does not help batch-1 decode). Also: other 12-bit fused GEMV repos (github.com/dfytensor/bfloat16x:
  parity with bf16 on a 1B model), and a review (https://wavect.io/blog/lossless-llm-weight-compression-production/)
  that found an end-to-end serving retest 64.6 % slower than bf16.

### What applies to us

- [E] Everyone who wins at batch 1 uses a **fixed-length** format decoded in registers (NF12, lossless-bf16 / 12-bit
  repos, ZipServ). Variable-length (Huffman / ANS) decoders sit at 27-76 % of peak bandwidth on NVIDIA and are only
  used decoupled (capacity) or at large batch. On the Mac our GEMVs already need 74-86 % of 375 GB/s.
- [I] The only fixed-length step below w12 is ZipServ's **3-bit base + offset exponent** (7 contiguous exponents +
  fallback). For our f16 planes: 3-bit code + 8-bit sign/mantissa byte = 11 bits for covered weights. Two ways to
  hold the ~3-4 % fallbacks:
  - (a) ZipServ-style compaction (packed byte array without the fallbacks, popcount prefix per lane): ~11.3 bits,
    −5.8 % bytes vs w12, but each lane's byte stream starts unaligned (Apple device loads round unaligned addresses
    down, dougallj), so it costs funnel shifts + a `simd_prefix_exclusive_sum` per step.
  - (b) keep every weight's sign/mantissa byte in place, code 0 = "exponent from the exception list", exception
    entries = (u8 position within a 256-weight segment, u8 exponent) applied after the K loop like today's
    corrections: 11 + 0.035 x 16 ≈ 11.6 bits, −3.5 % bytes, aligned loads, decode = 1 add + 1 select per weight.
  Ceiling on the iPhone (decode at the bus, LM GEMVs + head ≈ most of decode bytes): decode −3..−5 %; Mac smaller
  (gap is not bytes). The exact gain depends on our coverage `r3`, which we have not measured (section 4, #3).
- [I] Entropy coding (DFloat11-style Huffman, ANS) to ~10.6 bits (−12 %) is not worth it at batch 1 on either
  device given the evidence above; its only practical use for us is **download / data-pack size** (the app ships the
  model in data packs): ZipNN-style byte grouping + Huffman/zstd on the `hi` plane (the `lo` nibble plane is
  incompressible) would shrink the 2.0 GB of planes by roughly 10 % [I], decoded once at install.

## 3. Apple GPU profiling and kernel optimization

### Sources (Apple)

- **"Discover new Metal profiling tools for M3 and A17 Pro"** (https://developer.apple.com/videos/play/tech-talks/111374/)
  [E]: Shader Cost Graph (flame graph of costly functions + source), **per-line cost annotations with executed
  instruction counts per instruction category**, heat maps (shader execution cost, thread divergence, instruction
  count, by compute thread ID), occupancy-manager target counter, limiter vs utilization reading (FP16 limiter at
  ~100 %: occupancy won't help; LLC limiter >> utilization: thrashing; MMU limiter >> utilization: TLB misses). The
  cost graph / heat maps need Apple family 9+ (M3 / A17 Pro and later): **available on our iPhone, not on the M2 Max.**
- **"Boost your graphics performance with the M5 and A19 GPUs"** (https://developer.apple.com/videos/play/tech-talks/111431/)
  [E] (Apple10 = our iPhone's family): occupancy target counter (100 % = no throttling) and **occupancy-target
  influence counters: register pressure (register caches thrashing), L1 pressure, stalls**; "high stack bandwidth
  with high residency" = register spills; the Metal debugger shows the **live register count per shader line**;
  "if both occupancy target and ALU utilization are low ... increasing occupancy will boost performance".
- **"Explore GPU advancements in M3 and A17 Pro"** (https://developer.apple.com/videos/play/tech-talks/111375/) [E]:
  dynamic caching: registers, threadgroup, tile, stack and buffer data share one on-chip cache; before M3 (our M2
  Max) "the amount allocated would be equal to the maximum register usage at any point in the program", so the peak
  register count caps occupancy on Apple8; FP16 / FP32 / integer pipes can co-issue across simdgroups (up to 2x ALU).
- **"Metal Compute on MacBook Pro"** (https://developer.apple.com/videos/play/tech-talks/10580/) [E]: low occupancy +
  low limiters = spare capacity; check "spilled bytes" and temporary registers in compiler statistics; registers are
  allocated in blocks; set the max threads per threadgroup at pipeline creation so the compiler can spill better;
  avoid dynamically indexed stack arrays; signed indices for vectorized loads (section 1).
- **"Optimize GPU renderers with Metal"** (WWDC23, https://developer.apple.com/videos/play/wwdc2023/10127/) [E]:
  `maxTotalThreadsPerThreadgroup` on `MTLComputePipelineDescriptor` and on `MTLCompileOptions` (macOS 13.3 / iOS
  16.4) is an **occupancy / register-budget hint**; Blender Cycles shows a sweet spot below the maximum, tuned per
  device; function constants removed spills and ALU in the uber-shader example.
- **"Scale compute workloads across Apple GPUs"** (WWDC22, https://developer.apple.com/videos/play/wwdc2022/10159) [E]:
  "max theoretical occupancy" in the compiler statistics (Xcode 14+); top limiter workflow; LLC / MMU limiters mean
  reduce memory span; concurrent dispatch needs manual barriers.
- **Xcode docs** [E]: per-line performance metrics in the Shader editor after profiling a capture, with an
  ALU / memory / control flow / synchronization (wait memory, barrier, atomics) breakdown on Apple4+ GPUs
  (https://developer.apple.com/documentation/xcode/inspecting-shaders.md — so the M2 Max gets per-line costs from a
  GPU capture, just not the M3+ cost graph); Pipeline Statistics = compiler instruction counts by category + timing
  (https://developer.apple.com/documentation/xcode/analyzing-draw-command-and-compute-dispatch-performance-with-pipeline-statistics.md);
  spilled bytes appear in a GPU trace (Apple DTS, https://developer.apple.com/forums/thread/762510).
- **WWDC26 "Find and fix performance issues in your Metal games"** (https://developer.apple.com/videos/play/wwdc2026/388)
  [E]: new `metalperftrace` CLI (collect / overview, `--json` "for regression scripts or AI agents") — frame /
  game-level metrics only, nothing per kernel. Not useful for us beyond noting a JSON CLI exists.

### Sources (third party)

- **philipturner/metal-benchmarks** (https://github.com/philipturner/metal-benchmarks) [E]: Apple7/8 per core:
  ~208 KB register file, ~60 KB threadgroup memory, 8 KB L1D, 24 simds max; M2 Max L2 ~1 MB, SLC 48 MB; instruction
  throughputs (FFMA16/32 1 cycle on M1 Max, IMUL32 4, shifts 4-8, popcount 4, simd SUM<F32> 14.5, simdgroup_matrix
  8x8 f16 ~17 cycles).
- **Alyssa Rosenzweig, "Dissecting the Apple M1 GPU, part III"** (https://alyssarosenzweig.ca/blog/asahi-gpu-part-3.html)
  [E]: registers (16-bit halves) vs `maxTotalThreadsPerThreadgroup`: <= 104 -> 1024, 112 -> 896, 120-128 -> 832,
  136 -> 768, 144 -> 704, 152-160 -> 640, 168-184 -> 576, 192-208 -> 512, 216-232 -> 448, 240-256 -> 384; spills only
  above 256. Verified with a disassembler. [I] holds for Apple7/8 (static allocation), not for Apple9+.
- **dougallj/applegpu** (https://github.com/dougallj/applegpu) [E]: G13 ISA docs + `compiler_explorer.py` that
  compiles MSL (or takes a `metal-tt -arch applegpu_g13g` binary) and disassembles it; 128 GPRs per thread, 256
  uniform registers, `device_load` up to 4 x 32 bit. Only G13 (M1) is named; [I] M2's G14 is a close relative and
  should mostly decode, A20-class GPUs likely not.
- **Headless replay of `.gputrace` captures**: `fasterthanlime/gputrace-rs` (`gputrace report X.gputrace` runs Apple's
  headless `MTLReplayer.app`, writes `timing.md`, `shaders.md`, `counters.md`, profiler streams under
  `X.gputrace/gputrace-profile/`), `tmc/gputrace` (https://pkg.go.dev/github.com/tmc/gputrace: `profiler`,
  `shader-source` = source-level attribution, `ExtractPipelineStats` = "instruction counts, register allocation";
  needs traces with `.gpuprofiler_raw/streamData`) [E, unreviewed tools, private formats]. MTLReplayer aborts were
  reported on macOS 26 (MLX issue #2846).
- **Asahi / Mesa** (https://docs.mesa3d.org/drivers/asahi.html) [E]: `wrap.dylib` (`DYLD_INSERT_LIBRARIES`) intercepts
  the macOS AGX IOKit calls and agxdecode dumps submitted work, including shader binaries.
- **simdgroup_async_copy on M4** (https://ighoshsubho.bearblog.dev/reverse-engineering-apples-simdgroup-async-copy-on-m4/)
  [E]: still lowers on M4 via hand-written LLVM IR (`air.simdgroup_async_copy_2d.read...`), the new workgroup-level
  `air.async_wg_copy` does not lower; manual cooperative float4 loads beat async copy on bandwidth (1454 vs ~950
  GB/s, threadgroup copies), async copy's value is overlap with MMAs. Undocumented, may change.
- **Libraries to learn from** [E]: MLX (steel GEMM, qmv / qmm, NAX tensor kernels), llama.cpp ggml-metal,
  metal-flash-attention (philipturner; intentional register spilling + a third blocking dimension at large head
  dims), ThunderMittens (https://hazyresearch.stanford.edu/blog/2024-11-28-tk-mlx; 8x8 base tiles), uzu
  (https://github.com/trymirai/uzu, Rust + Metal), BaseRT (https://huggingface.co/blog/basecompute/basert-release;
  per-type fused-dequant GEMVs, per-chip launch geometry M1-M5; closed?), percisely.xyz/gemm (async-copy GEMM on M2
  at MPS speed), DFloat11 / ZipServ (lossless decoders, CUDA).

### Gaps in our tooling vs this (docs/profiling.md)

- [E] We have: per-kernel timing, Mac Metal GPU counters per kernel, AIR + static mix, native binary size,
  `maxTotalThreadsPerThreadgroup`, speed of light. Missing: register count / spills, disassembly, per-line costs,
  the Apple10 occupancy-target / register-pressure counters on the iPhone, capture-based pipeline statistics.

## 4. Ranked experiments and tool additions

| # | what | expected effect | effort | evidence |
|---|---|---|---|---|
| 1 | Register estimate + native disassembly (tool) | answers "registers suspected" questions in minutes (w12 direct GEMM, 512-thread fused SwiGLU GEMV, tensor kernels) | 0.5-1 d | E (Rosenzweig, dougallj); G14 coverage I |
| 2 | Headless capture -> replay -> per-line cost + pipeline stats (tool), incl. iPhone Apple10 counters | per-line memory-wait vs ALU vs barrier time, spilled bytes, live registers per line | 1-2 d, risky | E (Apple docs / talks); third-party replayer I |
| 3 | Exponent-window coverage, then "w11" base + 3-bit offset format for decode GEMVs + unpack | iPhone decode −3..−5 %, LM planes −3.5..−6 % bytes; Mac ≤ −2 % | 1 h analysis; 2-3 d build | E (ZipServ, NF12); our r3 unknown |
| 4 | `maxTotalThreadsPerThreadgroup` compile hint as an autotune dimension | unknown, a few % on register-heavy kernels | 0.5-1 d | E (WWDC23, 10580) |
| 5 | Marlin-style fragment-order prepacking for the iPhone `_nax` w12 GEMM | wider lane loads (4+2 B -> 16+8 B); may raise the 112-row tensor threshold | 2-3 d | E (Marlin / Machete); effect on Apple I |
| 6 | Signed-index / vector-load audit of w12 loaders + x loads | small, cheap | hours | E (Apple 10580) |
| 7 | Data-pack download compression of the w12 planes (byte grouping + Huffman / zstd) | ~10 % smaller download, no runtime change | 0.5 d | E (ZipNN); ratio I |
| 8 | Weights in private textures (hardware lossless compression, texture L1) | probably none; cheap to falsify | 0.5 d | I only |

### 1. Register estimate + native disassembly in `prof-lokinfer metal`
- What: (a) `metal stats` prints a register band from `maxTotalThreadsPerThreadgroup` with Rosenzweig's table (Apple7/8
  only; compile a variant without our `max_total_threads_per_threadgroup` attribute, which clamps the value, and note
  that the w12 GEMVs have none). (b) `metal disasm FUNC`: run dougallj's `compiler_explorer.py` on the `applegpu_g14*`
  slice that `metal native` already extracts (or on `xcrun metal-tt -arch applegpu_g14?` output), report the highest
  GPR used, instruction mix, stack loads/stores (spills), `wait` counts. Validate on a kernel with a known register
  issue (the 2026-11-09 "runtime-selected accumulator" 3x slowdown) before trusting it.
- Why first: the guide's "PTX / SASS / registers" ask, and three open "registers suspected" diagnoses in gemm.md.
- Search online first: dougallj/applegpu issues/commits mentioning G14 / M2, `metal-tt` arch names (`xcrun metal-tt
  --help`), Asahi Mesa `agx_disassemble` for G14 differences, Rosenzweig's later posts on M2.

### 2. Capture -> headless replay -> per-line + pipeline statistics
- What: a `kcase:` target that wraps N iterations of one kbench kernel in `MTLCaptureManager`
  (`MTLCaptureDestinationGPUTraceDocument`, needs `MTL_CAPTURE_ENABLED=1` or the Info.plist key), then
  `gputrace report` (gputrace-rs) or `tmc/gputrace profiler / shader-source` to get per-pipeline time, per-line
  ALU / memory / sync shares, spilled bytes, instruction counts, into our report. On the iPhone, add the Apple10
  occupancy-target, register-pressure, L1-pressure and stall counters to `counters --iphone` (xctrace on device)
  even if the capture path fails. Fallback: the `.gputrace` opened in Xcode by the user (GUI; only on request).
- Expected: the missing "ncu source view". Risk: private formats, MTLReplayer crashes on macOS 26; time-box to 1 d.
- Search online first: gputrace-rs / tmc/gputrace READMEs and issues, MLX `metal_capture` issue #2846 (MTLReplayer
  aborts), Apple "Capturing a Metal workload programmatically", "Replaying a GPU trace file", xctrace Metal GPU
  Counters on iOS devices.

### 3. Exponent-window analysis, then a w11 format (iPhone-first)
- Step 1 (an hour, numpy over the LM planes): per matrix (and per row / per 256-weight segment) the coverage of the
  best 7 and 8 contiguous f16 exponents, the fallback rate, and the bits/weight of variants (a) compacted and (b)
  in-place + (pos, exp) exception list (section 2). Go on only if (b) ≤ 11.7 bits.
- Step 2: pack + unpack + the decode GEMV (`lk_f16o_gemv_*`) only; prefill keeps unpack + f16 GEMM (the unpack kernel
  learns the new format; the direct / tensor GEMM paths stay on w12 until it wins). A/B decode on the iPhone first
  (bus-bound), then the Mac.
- Search online first: ZipServ artifact code (TCA-TBE packer / decompressor), NyoomFloat12 code, lossless-bf16 /
  bfloat16x repos, follow-ups citing ZipServ (2026) for Apple / mobile GPUs.

### 4. `maxTotalThreadsPerThreadgroup` as a tuning knob
- What: add the attribute / `MTLCompileOptions.maxTotalThreadsPerThreadgroup` value as a `prof-lokinfer tune`
  dimension for the w12 GEMVs (no attribute today), the flash-attention kernels and the direct w12 GEMM; per device.
- Search online first: Blender Cycles Metal `maxTotalThreadsPerThreadgroup` tuning commits, MLX / llama.cpp use of
  the attribute, Apple docs on `MTLCompileOptions.maxTotalThreadsPerThreadgroup`.

### 5. Fragment-order prepacking for the iPhone tensor-op w12 GEMM
- What: at fold time, permute the hi / lo planes so each lane's 4-k fragment data for several consecutive K steps is
  contiguous and 16 B aligned (Machete's "interleave four MMAs"); GEMV and unpack must read the same layout (or the
  permutation stays within 64-weight row segments so row-major GEMVs are unaffected). Measure the 33-149 row sweep.
- Search online first: Marlin `Layer.pack()` permutation, Machete prepack (vLLM `machete_prepack_B`), MLX
  `quantized_nax.h` fragment loads, Apple Metal 4 `cooperative_tensor` load layouts.

### 6. Signed-index / vector-load audit
- What: switch loop / index variables in the w12 loaders and the x loads (`lko_x4w`) to `int`, check the AIR
  (`metal air-stats`) for vector loads, A/B only where AIR changed.
- Search online first: Apple MSL spec on integer overflow and address computation, MLX kernels' index types.

### 7. Download-size compression of the planes (app side)
- What: compress `hi` with Huffman / zstd after byte grouping, keep `lo` raw, decode at data-pack install.
- Search online first: ZipNN library (pip `zipnn`), HF Xet byte grouping, Apple `Compression` framework (LZFSE /
  zstd availability on iOS).

### 8. Weights as private textures (speculative)
- What: one microbench: a GEMV reading the hi plane from an `r8Uint` / `r16Uint` private texture vs a buffer; read
  "Compression ratio (texture memory read)" (M5 / A19 talk) on the iPhone. Expect ~1.0 (mantissa bits are noise).
- Search online first: Apple "Optimizing texture data" (lossless compression eligibility), any ML framework storing
  weights in textures on Apple GPUs (Core ML GPU path, older MPSCNN).

## 5. Open questions

- Our `r3` (7-exponent coverage) on Qwen3-ASR and on Kokoro's weights (Kokoro is f32-origin: is there an
  exponent window at all?).
- Does dougallj's disassembler decode M2 (G14) binaries fully? Does the iPhone (Apple10) have any public disassembler?
- Can MTLReplayer profile captures from a command-line tool process (no app bundle) on macOS 27 / iOS 27?
