# iPhone CPU f16 prefill GEMMs: why llama.cpp is ahead, and what to do (research, 2026-11-11)

> Profiling tools: `tools/prof-lokinfer` (Rust) is the profiler; `tools/prof-lokinfer-legacy` is the Python tool it replaced (the same commands and run format, kept as the reference of the parity tests); see [docs/profiling.md](../profiling.md) "Two profilers".

Context: Qwen3-ASR-1.7B LM prefill on the iPhone 18 Pro Max CPU, lokinfer vs llama.cpp (qwen3-asr.md "On the iPhone"):
10 s (M = 149) 599 vs 482 ms, 30 s (M = 401) 1561 vs 1218, 60 s 3048 vs 2555. Read-only research: no code changed,
nothing built or benchmarked. Labels: **[E]** = evidence (source read / file inspected / published number),
**[I]** = my inference.

## 0. Two corrections to the premise

1. **lokinfer's iPhone CPU prefill does not use Accelerate / BNNS.** [E] `kernels/cpu/f16_fused.cpp` `gemmOpt()`
   (~l. 585): M ≤ `kGemvMaxM` → K-split GEMV; M ≥ 5 on an SME2 CPU → `gemmSme()` (our widening f16 FMOPA kernel,
   `kernels/cpu/f16_sme2.cpp`); `gemmAmx` / `gemmBnns` are compiled only under `#if !TARGET_OS_IPHONE`. So on the
   phone the comparison is **our SME2 f16 kernel vs llama.cpp**, not Accelerate vs llama.cpp.
2. **llama.cpp's iPhone CPU baseline most likely ran its batched matmuls through Accelerate `cblas_sgemm`** (the
   ggml BLAS backend), not through NEON f16. `docs/baselines.md` l. 333 says the framework was built with
   `GGML_BLAS=OFF`; the build tree says otherwise:
   - [E] `<baselines>/llama.cpp/build-ios-device/CMakeCache.txt` l. 383: `GGML_BLAS:BOOL=ON`, l. 386:
     `GGML_BLAS_DEFAULT:UNINITIALIZED=OFF`. `option(GGML_BLAS ... ${GGML_BLAS_DEFAULT})` (`ggml/CMakeLists.txt` l. 194)
     does not override an already-cached value, so passing `GGML_BLAS_DEFAULT=OFF` to a build dir that had been
     configured before with the default ON left BLAS on [I: the CMake mechanism; E: the cache content].
   - [E] `build-ios-device/ggml/src/ggml-blas/Release-iphoneos/libggml-blas.a` exists, and the shipped
     `build-apple/llama.xcframework/ios-arm64/llama.framework/llama` (linked by `llamacpp-ios/project.yml`) contains
     `ggml_backend_blas_*` symbols (`blas_backend_i`, `ggml_backend_blas_graph_compute`, ...).
   - [E] llama.cpp adds every ACCEL device (BLAS) to the context even with `mp.devices = {nullptr}` /
     `n_gpu_layers = 0` (`src/llama-context.cpp` l. 491-500, "add ACCEL backends (such as BLAS)";
     `llamacpp-ios/core/qwen3asr_llama.cpp` l. 138-140 only removes GPU devices).
   - [E] The iPhone CPU logs show `sched_reserve: graph (pp bs=512, tg bs=1): nodes = 989 / 989, splits = 282 / 1`
     (`results/qwen3asr_llamacpp_iphone_cpu_20261106.log` l. 2164, same in `_long_` and `_e2e300_`). A CPU-only
     graph is 1 split (the tg graph is); 282 splits for the prefill graph ≈ 10 per layer × 28 = the scheduler
     alternating CPU ↔ BLAS around every large matmul [I, strong].
   - [E] `ggml-blas` takes a MUL_MAT when src1 is f32, all of ne0 / ne1 / ne10 ≥ 32 and src0 has `to_float`
     (`ggml/src/ggml-blas/ggml-blas.cpp` l. 408-433), i.e. every LM prefill projection at M ≥ 32.
   - (`llama_print_system_info` cannot confirm either way: the BLAS registry exposes no feature list.)

   **Verification needed** (cheap, phone needed): rebuild the framework from a clean `build-ios-device` with
   `GGML_BLAS_DEFAULT=OFF` (or `-DGGML_BLAS=OFF` explicitly), check the pp graph reports `splits = .. / 1`-like
   small numbers, and re-record llama.cpp CPU prefill. Then both "llama.cpp CPU" variants (BLAS and pure ggml-cpu)
   are worth keeping as rows: the BLAS one is llama.cpp's default Apple build anyway.

## 1. What llama.cpp runs for F16 weights × F32 activations (b12125, `<baselines>/llama.cpp`)

### 1a. With the BLAS backend (what the iPhone numbers most likely measured)
[E] `ggml/src/ggml-blas/ggml-blas.cpp` `ggml_backend_blas_mul_mat` (l. 31-147):
- **Converts the whole f16 weight matrix to f32 on every call** (`to_float` per row into a `ne01 × ne00` f32 work
  buffer, l. 66-115), split over `n_threads` with `std::async` (6 threads in our runs), min 4096 elements per thread.
- Then **one `cblas_sgemm(RowMajor, NoTrans, Trans, ne1, ne01, ne10, ...)`** (l. 142-146): activations `[M, K]` ×
  f32 weights `[N, K]ᵀ`, f32 accumulation, Accelerate's own threading (SME on the iPhone).
- No packing cache, no f16 compute; full f32 precision.
- Cost model [I]: per prefill pass the LM's 1.41 G weights are read as f16 (2.8 GB), written as f32 (5.6 GB) and read
  again by sgemm: at ~100 GB/s that is ~80-110 ms of the 482 ms (10 s case). The FLOPs (2 × 1.41 G × 149 = 420
  GFLOP at M = 149) then must run at ≳ 1.5 TF/s for 482 ms total, i.e. Accelerate's sgemm runs near the SME unit's
  ~2 TF/s. At M = 401 (1131 GFLOP, 1218 ms) the same picture: whole-prefill effective rate 0.93 TF/s.

### 1b. Pure ggml-cpu path (what the docs assumed; also what runs below M = 32)
- [E] `armv8.6-a` implies i8mm → `__ARM_FEATURE_MATMUL_INT8` → **`GGML_USE_LLAMAFILE` is `#undef`d** in
  `ggml/src/ggml-cpu/ggml-cpu.c` l. 46-48, so **tinyBLAS (llamafile/sgemm.cpp) never runs** in this build, even though
  `GGML_LLAMAFILE:BOOL=ON` in the cache. The iPhone log's system info confirms it: `NEON, ARM_FMA, FP16_VA,
  MATMUL_INT8, DOTPROD, ACCELERATE, REPACK` — no `LLAMAFILE`.
- [E] The F16 tiled path is not used: `ggml_compute_forward_mul_mat_tiled` (`tiled/tiled.cpp` l. 605-630) only takes
  K-quants / IQ types. KleidiAI is OFF (`GGML_CPU_KLEIDIAI:BOOL=OFF`). The repack buffer has no F16 layout.
- [E] So `ggml_compute_forward_mul_mat` (ggml-cpu.c l. 1264-1470): `vec_dot_type` of F16 is F16 (type traits l.
  225-230), so **activations are converted f32 → f16** into `wdata` (l. 1336-1372, split over K by thread), then
  chunked dot products: chunk_size 16 (l. 1426), `nchunk0 × nchunk1` chunks claimed dynamically by an atomic counter,
  re-chunked by thread if < 4·nth chunks (l. 1442); each chunk runs `ggml_compute_forward_mul_mat_one_chunk`
  (l. 1174) = blocks of 16 weight rows × 16 tokens, each output one `ggml_vec_dot_f16` (`vec.cpp` l. 264).
- [E] `ggml_vec_dot_f16` with `__ARM_FEATURE_FP16_VECTOR_ARITHMETIC` (`simd-mappings.h` l. 284-323):
  `GGML_F16_STEP 32`, `GGML_F16_EPR 8` → 4 `float16x8_t` accumulators, `vfmaq_f16` (**f16 accumulation**), f32 only
  in the final reduce. No register blocking over rows/tokens (1 × 1 outputs per dot): weight and activation rows
  are re-read from L1/L2 for every output.
- If LLAMAFILE were active (e.g. an armv8.2-a+fp16 build without i8mm): `llamafile_sgemm` F16 case
  (`llamafile/sgemm.cpp` l. 4048-4075) requires f16 B, so the first call (B = f32) fails, activations are converted to
  f16, and the second call runs `tinyBLAS<8, float16x8_t, float16x8_t, fp16, fp16, float>`: f16 FMA with **f16
  accumulators**, `RM × RN = 4 × 6` register tile (24 accumulators of 32 NEON regs, `VECTOR_REGISTERS 32`, l. 66-70),
  `BM = 4` when `m % 16 == 0 && m/16 ≥ nth` (16 weight rows per job), `BN = 12` column tiles per job, jobs claimed
  via the threadpool chunk counter (l. 558-718). Operands read in place in dot layout (k contiguous), no packing.

### Why NEON f16 cannot be the explanation on this phone [E + I]
M4 P-core NEON f32 FMLA peak ≈ 107 GFLOP/s per core (uni-jena micro page); f16 FMLA doubles that (~214), E-cores
~46/92. The iPhone (2 P + 4 E) NEON f16 peak is therefore ~0.6-0.8 TF/s [I], below the single P-cluster SME unit
(~2.0 TF/s f32, measured on our phone: `iphone-cpu-sme2.md`). The pure-ggml path also accumulates in f16, which our
contract forbids. So the lead comes from **Accelerate's SME sgemm being more efficient than our SME2 f16 kernel**,
large enough to also pay for llama.cpp's per-call f16 → f32 weight conversion.

## 2. Our own kernel: where the efficiency goes [E: our numbers; I: attribution]

iPhone kernel table (`docs/models/qwen3-asr.md` "Q5 CPU kernels", gemmSme):

| op | shape | ms | TF/s |
|---|---|---|---|
| qkv | M 401 × K 2048 × N 4096 | 5.4 | 1.25 |
| o + res | M 2048 × 2048 × 2048 | 9.95 | 1.73 |
| gate\|up SwiGLU | M 2048 × 2048 × 12288 | 109 | 0.95 |
| down + res | M 2048 × 6144 × 2048 | 65.2 | 0.79 |

Peak: one P-cluster SME unit ≈ 2.0 TF/s (FMOPA-only microbench on this phone); M4 published: widening
FP16→FP32 FMOPA = **2010 GFLOP/s, the same as FP32** (uni-jena micro) — f16 buys no extra compute on SME, only half
the operand bytes. The o_proj case shows the kernel *can* reach ~87 % of peak; gate|up and down lose ~half.

Likely causes [I], in order:
1. **In-loop B re-layout in streaming mode.** `panelSme` (f16_sme2.cpp l. 39-55) does, per 2 k-pairs: 2 two-vector A
   loads, **4 strided single-vector W row loads** (row stride `ldw` = 4 KB for o/down, 24 KB for gate|up, 8 KB for
   qkv) and **4 `svzip1/2`** to build the k-pair-interleaved B vectors, for 8 FMOPAs. Plain SVE vector ops in
   streaming mode are very slow on Apple's SME unit: SSVE `FMLA` reaches only ~31 GFLOP/s on M4 (≈ 1 vector op per
   ~4 cycles), vs SME2 multi-vector FMLA into ZA ~250-500 [E: tzakharko overview, uni-jena micro]. If `ZIP` runs at a
   similar rate, 4 zips cost about as much as the 8 FMOPAs → ~50 % efficiency, matching the 0.8-1.25 TF/s cases.
2. **Strided / large-stride B rows** (gate|up 24 KB stride, two separate `panelGemm` passes for gate and up): poor
   TLB/prefetch behaviour; SME loads into Z are much faster as 4-register grouped contiguous loads
   (~900 GB/s vs ~375 single-register, uni-jena / MpGEMM).
3. **Long K, 32 × 32 block per pass with ZA stored every 32 columns**: down (K = 6144) streams a 384 KB A panel per
   32-column block; L2 blocking is weaker than Accelerate's.
4. Only one SME unit used (the E-cluster unit is skipped by `runPerfTasks`): costs ~10-18 % of the chip's SME peak
   (E unit 357 vs P 2008 GFLOP/s on M4; "+~10 %" measured on our phone for f32 convs).

## 3. Online sources (key numbers)

- **uni-jena "SME micro-benchmarks" (M4)** — https://scalable.uni-jena.de/opt/sme/micro.html [E]:
  FMOPA FP32 2008 GFLOP/s P-core / 357 E-core with 4 tiles (1 tile 503, 2 tiles 1005); FP16→FP32 2010 / 358;
  BF16→FP32 2011 / 357; I8→I32 4020 / 716; FP64 503. SSVE FMLA 31 GFLOP/s (P), SME2 FMLA (ZA) 502, NEON FMLA 107 per
  P-core. FMOPAs per SMSTART/SMSTOP block: 8 → 434, 16 → 845, 32 → 1606, 64 → 1891, 128 → 1947 GFLOP/s (mode-switch
  cost is amortized after ~64 FMOPAs). Multithread: SME 1 thread 2009, 8 threads 2343 (P + E units).
  Loads: LD1W ×4 regs up to 925 GiB/s, ×1 reg 376, LDR into ZA 375.
- **uni-jena "SME GEMM"** — https://scalable.uni-jena.de/opt/sme/gemm.html [E]: Accelerate `cblas_sgemm`, one P core,
  square sizes: 64: 1024-1431 GFLOP/s, 128: 1431-1688, 256: 1606-1781, 512: 1748-1825 (91 % of peak),
  1024-2048: 1512-1604. TransB = 1 (llama.cpp's call shape) is consistently faster. E-core: 70-82.
- **"Hello SME!" (Remke, Breuer; arXiv 2409.18779)** — https://arxiv.org/abs/2409.18779 [E]: M4 SME is FP32-centric,
  > 2.3 TF/s achievable; JIT small-GEMM kernels beat vendor BLAS in almost all tested configs; loads/stores to ZA
  need two steps for full bandwidth.
- **MpGEMM, "Demystifying ARM SME to Optimize GEMM" (arXiv 2512.21473, M4 Pro)** —
  https://arxiv.org/html/2512.21473v1 [E]: peak per unit 2006 GFLOP/s for FP32/FP16/BF16, 4010 GOPS I8; two P
  clusters 4012. Load-to-ZA bandwidth 375 GB/s (1 Z reg) → ~900 GB/s (4 Z regs); > 8 MB working set ~230 GB/s,
  > 16 MB ~145. FP32 GEMM: **1.21× / 1.18× over Accelerate on one SME unit**, 1.24× / 1.22× multi-unit; 2.34× over
  KleidiAI (single unit). FP16-in/FP32-out: 1.7× over KleidiAI's BF16 path. Techniques: six-level cache blocking from
  an L2/TLB model (~1.62×), packing A and B (A transposed through ZA, first-round online packing of B), 4-register
  grouped loads (~1.17×), 16×64 / 64×16 micro-kernels using all four ZA tiles with software pipelining, dynamic task
  distribution across SME units, ≤ 2 threads per cluster.
- **tzakharko/m4-sme-exploration** — https://github.com/tzakharko/m4-sme-exploration (reports/01-sme-overview.md)
  [E]: one SME block per cluster, shared by the cluster's cores, one core can saturate it; SSVE FMLA ~31 GFLOP/s vs
  ZA-accumulating ~250; f16 only with f32 accumulation; data reaches SME through L2; load into Z registers rather
  than directly into ZA.
- **KleidiAI micro-kernel tables** — https://github.com/ARM-software/kleidiai/blob/main/docs/microkernel_tables.md
  [E]: f16 SME2 GEMMs `kai_matmul_clamp_f16_f16p2vlx2_f16p2vlx2_2vlx2vl_sme2_mopa` (LHS `kai_lhs_pack_x16p2vlx2_x16_sme`,
  RHS `kai_rhs_pack_kxn_x16p2vlx2b_x16_x16_sme` / `..._nxk_...`) and the newer
  `kai_matmul_clamp_f16_f16p4vsx2_f16p4vsx2bf16_{4vsx4vs ... 16vsx4vs}_sme2_mopa` family; f32 SME2
  `..._f32p4vsx1_..._sme2_mopa` + SME2.1 `mop4` variants. Both operands are **pre-packed in k-pair ("x2")
  interleaved panels**, i.e. exactly the layout our kernel builds with zips at run time. Output is f16 (clamp
  epilogue); accumulation type not stated on the page (widening FMOPA → f32 ZA [I]).
- **llama.cpp KleidiAI F16 path (local source, `ggml/src/ggml-cpu/kleidiai/`)** [E]: for F16 weights it uses the
  **BF16** SME2 kernel `kai_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa` with
  `kai_rhs_pack_kxn_bf16p2vlx2b_f32_x32_sme` (kernels.cpp ~l. 470-520), and reserves `k·n·4` bytes of f32 scratch per
  call (kleidiai.cpp l. 767-810): weights go f16 → f32 → packed bf16 at run time. Lower precision (bf16) than our
  contract allows; useful only as an existence proof. Arm's Android numbers for llama.cpp + SME2 are for Q4_0
  (+50 % at 1-2 threads), not f16 — https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/performance_llama_cpp_sme2/run_llm/.
- **Accelerate has no f16 BLAS GEMM** [E]: no `hgemm` / f16 cblas symbol in the iPhoneOS 27.2 SDK vecLib headers
  (grep); online search found none either (only non-Apple `cblas_hgemm`, e.g. Huawei KML). The f16 route is BNNS
  (`BNNSMatMul`, deprecated for BNNSGraph), which we use on the Mac at ~2.4-2.6 TF/s (AMX) but have never measured on
  the iPhone.
- **XNNPACK / ExecuTorch SME2** [E, weak]: Arm's "KleidiAI in XNNPACK" post claims SME2 F32/F16/Int8 matmul gains
  without f16 numbers (https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/arm-kleidiai-in-xnnpack);
  a PyTorch/ExecuTorch SqueezeSAM post reports ~3.9× single-core FP16 with SME2 on, smaller at 4 cores because SME
  is shared (https://pytorch.org/?p=7299). Device and baseline unclear: no transferable number.

## 4. Ranked options for our iPhone CPU prefill GEMMs

| # | option | expected effect | effort | evidence |
|---|---|---|---|---|
| 1 | **Pre-pack W for the SME2 kernel** (k-pair-interleaved column panels, KleidiAI `x16p2vlx2b` style: `[N/32][K/2][32 cols × 2 k]` or `[N/64]...` for 16×64 tiles), drop the in-loop zips and strided row loads, 4-register grouped loads, gate and up in one pass over A | GEMM 0.8-1.25 → ~1.7-1.9 TF/s (o_proj already 1.73 with less zip pressure); LM GEMM time −30-45 % → prefill 10 s / 30 s roughly 599 → ~420-470, 1561 → ~1050-1200 ms, i.e. **ahead of llama.cpp** | medium: prepare-time repack (CPU iPhone weights only), kernel rewrite of `panelSme`, and the **GEMV (M ≤ 4) and NEON-tile paths must read the same packed layout** (no second 3.4 GB copy on the phone); the panel layout is still contiguous per 32-column strip, so a K-split GEMV over it streams fine [I] | o vs gate/up/down spread (ours); SSVE vector-op cost (uni-jena, tzakharko); KleidiAI / MpGEMM pack both operands; our f32 engine measured +3-6 % from pre-packed panels (smaller because f32 needs no zip) |
| 2 | **One-day A/B: llama.cpp's own recipe on the phone** — enable `gemmAmx` / `gemmBnns` on iOS behind a flag (they are `#if !TARGET_OS_IPHONE` today): (a) BNNS f16×f16→f32, (b) panel-wise f16→f32 convert + multithreaded `cblas_sgemm` | (b) should reproduce llama.cpp's GEMM speed (it *is* llama.cpp's path, and ours converts in L2-sized panels instead of the whole matrix); (a) unknown on SME — if BNNS f16 maps to widening FMOPA at Accelerate's efficiency it beats (b) by skipping the conversion | low (code exists; drop the gate, add a runtime switch, one bench run) | llama.cpp BLAS backend analysis above; Accelerate sgemm 1.5-1.8 TF/s single unit (uni-jena GEMM); BNNS f16 2.4-2.6 TF/s on the Mac AMX (ours) |
| 3 | **Use the E-cluster SME unit too** (dynamic task queue over both clusters: P tasks big, E tasks small; ≤ 1-2 threads per cluster) | +10-15 % on GEMM throughput at large M (E unit ≈ 18 % of P on M4; our f32 conv measurement +~10 %) | low-medium (runPerfTasks currently excludes E cores; needs load balancing so the slow unit never holds the tail) | uni-jena multithread table (2009 → 2343); MpGEMM dynamic distribution across units; iphone-cpu-sme2.md |
| 4 | **Adopt KleidiAI's f16 SME2 MOPA kernels** (`kai_matmul_clamp_f16_f16p2vlx2_f16p2vlx2_2vlx2vl_sme2_mopa` or the `f16p4vsx2` 4vs×16vs family) instead of our panel kernel | similar to option 1 if the Apple SME unit behaves like Arm's reference; MpGEMM measured KleidiAI 2.3× *below* its own FP32 GEMM on M4 Pro, so not clearly better than doing 1 ourselves | medium: new dependency (Apache-2.0), f16 output with only a clamp epilogue (our bias / SwiGLU / residual epilogues must become a separate pass or need the f32 path), check the accumulation precision | KleidiAI tables; MpGEMM vs KleidiAI numbers |
| 5 | NEON f16 (tinyBLAS / `vec_dot_f16` style) | **reject**: whole-chip NEON f16 peak (~0.6-0.8 TF/s) is below one SME unit, and llama.cpp's NEON paths accumulate in f16 (contract violation) | – | uni-jena peak table; ggml source above |

Suggested order: run option 2 first (cheap, tells us what Accelerate's SME path achieves on our exact shapes and
whether BNNS f16 is the free answer), plus a 30-minute microbench of `panelSme` with B pre-zipped vs zipped in the
loop (confirms or kills the zip hypothesis behind option 1). Then option 1 (+3).

## 5. Open questions

- Was the llama.cpp iPhone CPU baseline really on BLAS? (evidence strong but indirect; a clean `GGML_BLAS=OFF` build
  and its split count settle it, and give a second, pure-ggml baseline row.) If yes, `docs/baselines.md` l. 333 and
  `impl-notes/iphone-baselines.md` need correcting.
- Does the A20-class SME unit run widening f16 FMOPA at the f32 rate (M4: yes, 2010 vs 2008 GFLOP/s), and what is
  the SSVE `ZIP1/ZIP2` / single-vector `LD1H` throughput in streaming mode on this phone? (one microbench)
- Does BNNS f16 matmul on iOS 27 use SME (FMOPA) or fall back to NEON? (MLX / Julia forum anecdotes say f16 on
  Accelerate can land on NEON on older chips — unverified, https://forums.macrumors.com/threads/apple-silicon-in-sciences.2374458/page-15)
- How many threads does Accelerate's sgemm use on the iPhone, and does it use the E-cluster SME unit?
- Repacked weights: do they hurt the M ≤ 4 GEMV (decode, bandwidth-bound) on the phone? Keep the decode within
  ±1 % or keep the repack CPU-prefill-only — memory forbids two copies on the phone.
- Is the remaining prefill gap partly outside the GEMMs (attention, norms, f16 epilogues)? A per-op `prof-lokinfer
  iphone-cpu` profile of prefill 30 s next to llama.cpp's would split it.
