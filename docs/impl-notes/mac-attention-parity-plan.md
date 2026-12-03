# Mac own prefill attention: parity plan (2026-12-03)

Goal order (user, 2026-12-03): **first parity with MLX at every shape, then beat it.** Item: Llama 3.1 8B prefill
attention on the M2 Max (32 q heads, 8 kv heads, head dim 128), our own kernel `lk_f16g_attn_gqa`
(`kernels/gpu/f16_attn_own.metal`) replacing the vendored MLX steel kernel. No MLX code runs inside lokinfer; MLX's own
kernel is measured outside lokinfer (its own process). Nothing else is worked on until this item reaches parity.

## 1. Parity criterion

Parity = our median time <= MLX's median time + 1 % at every shape below, measured by the protocol of section 2.
Shapes (prefill chunks of the E2E scenarios): T = 512 @ 0, 2048 @ 0, 2048 @ 2048, 2048 @ 6144.

## 2. Measurement protocol

- **Reference (MLX vs ours):** MLX's `mx.fast.scaled_dot_product_attention` in its own process
  (`scratchpad ref_mlx_attn.py`, `$LOKINFER_MLX_PYTHON`) and our kernel (`ref_own_attn.py`), same method: wall time of
  synced calls, median over 2 s after a 1 s warm-up. Problem found 2026-12-03: the Mac drifts up to 10 % between runs
  (our own kernel 32.9 vs 36.0 ms at 2048 @ 6144 in two A/Bs minutes apart), so a few sequential rounds can hide or
  invent the gap. Fix first (step 0): alternate the two processes for >= 6 rounds, report per-round ratios
  (ours / MLX of the same round) and their median.
- **Own variant vs own variant:** in-process interleaved A/B (`ab_attn.py`: 1 s alternating blocks, GPU command-buffer
  times, medians), or `prof-lokinfer autotune llama8b_attn_prefill` (GPU time, base = our own kernel) for >2 variants,
  then confirm the winner with the interleaved A/B.
- **Evidence tools:** `prof-lokinfer counters` (ours) vs `prof-lokinfer trace ext:mlx_sdpa:... -t gpu-counters` (MLX),
  ablation variants (`dbg_nopv`, `dbg_nosm`), `prof-lokinfer lines --out` (disassembly; static counts only).

- **Reference v2 (2026-12-03, replaces the alternating-process method for all parity numbers):** MLX and our kernel
  in ONE Python process (`scratchpad ab_vs_mlx.py`, a scratch venv with mlx 0.32.5 + our editable build; MLX stays
  a separate library, nothing of it runs inside lokinfer), alternating 1 s blocks after a 2 s warm-up, wall time of
  synced calls, median per block, ours / MLX per block. Per-block spread at 512 @ 0: 0.805-0.835 (the alternating
  processes drifted up to +-15 %).
- MLX's kernel at these shapes (Metal trace, mlx 0.32.5):
  `steel_attention_float16_bq32_bk16_bd128_bv128_wm4_wn1_..._align_Q_t_align_K_t_..._do_causal_t`: compile-time
  aligned, no bounds checks -> our best kernel got an aligned twin (`<variant>_a`, AL: no per-slot key check), chosen
  per call when (pos + t) % 32 == 0 (72 accuracy tests green).

### Current gap (reference v2, 2026-12-03, sg8_lzflf incl. the aligned twin, 10 blocks per shape)

| shape | MLX ms | ours ms | ours / MLX | per-block | status |
|---|---|---|---|---|---|
| 512 @ 0 | 0.571 | 0.471 | 0.825 | 0.805-0.835 | ahead |
| 2048 @ 0 | 5.119 | 4.953 | 0.968 | 0.946-0.997 | ahead |
| 2048 @ 2048 | 14.852 | 14.961 | 1.007 | 0.955-1.047 | parity (<= +1 %) |
| 2048 @ 6144 | 35.234 | 37.032 | **1.051** | 0.939-1.113 | **behind 5 %: the open item** |

## 3. Where we are (best own = `sg8_lzflf`: lazy rescale + float Q / K fragments + longest-first)

Same-method rounds (2026-12-03, 2 rounds, before the drift was understood), ms, MLX vs ours:

| shape | MLX | ours | status |
|---|---|---|---|
| 512 @ 0 | 0.572 / 0.574 | 0.476 / 0.477 | ahead 17 % |
| 2048 @ 0 | 4.93 / 5.21 | 4.97 / 4.92 | parity |
| 2048 @ 2048 | 13.77 / 15.28 | 14.24 / 14.96 | unclear (drift) |
| 2048 @ 6144 | 31.44 / 34.69 | 35.90 / 36.14 | behind 4-14 % |

The open gap is long KV: the steady per-key-block loop when thousands of prefix keys are unmasked.

### Step 0 result: the true gap (6 alternating rounds, order swapped each round; `scratchpad ref_parity.py`)

| shape | median ours / MLX | spread | status |
|---|---|---|---|
| 512 @ 0 | 0.829 | 0.825-0.838 | ahead 17 % |
| 2048 @ 0 | 0.998 | 0.986-1.014 | parity |
| 2048 @ 2048 | 0.980 | 0.937-1.045 | parity |
| 2048 @ 6144 | **1.046** | 0.949-1.155 | **behind 4.6 %: the only shape failing parity** |

## 4. Evidence so far (2026-12-03)

- GPU counters at 2048 @ 6144, ours vs MLX: same ALU total (82 / 81 %), same occupancy (16 / 14 %), F32 pipe 69 / 76 %:
  ~8 % of our ALU is non-math (integer / address / converts).
- Ablations: ~11 of our 13 non-math points sit in the Q K^T half; P V is clean; softmax ~2 points.
- Disassembly: our K fragments are scalar threadgroup loads, each after an iadd; steel's are xy loads with immediate
  offsets from a transposed K tile. Per key our loop issues FEWER instructions (24.3 vs 27.5).
- Removing the counted overhead did not speed us up (sg8_lzts: loop 777 -> 608 instructions, all xy loads, +13 %).

Ruled out (each measured, all slower or neutral): transposed K staging in 5 designs (lzkt, lzts, lzkt16, lzkt16f,
lzktlb32 / 16), pointer-increment fetch, lane-base reads, shared K / V buffer (32: neutral, 64: +40 % spills), Q in
threadgroup memory, 2 O sets, 4 S sets, split-D, fences around fragment loads, BK 16, double buffering, 4 / 16
simdgroups (on older bases).

Gains kept: lazy rescale (-1 %), float fragments (-0.7 %), longest-first (-2.4 % at 2048 @ 0, -7.6 % at 512 @ 0).

## 5. Steps to parity (in order; each: research -> variant -> tests -> own-vs-own -> reference check -> diary)

0. **Fix the reference measurement** (section 2): >= 6 alternating rounds, per-round ratios. Re-measure all 4 shapes
   for the true gap. Exit: a gap number per shape with its spread.
1. **H1 barrier gating with 8 simdgroups.** Steel runs 4-simdgroup threadgroups, 2 per core, so one threadgroup's
   barrier wait is covered by the other; ours is one 8-simdgroup threadgroup that waits for its slowest simdgroup twice
   per block. Test: sg4 variant of the best kernel (G = 4 packing kept, 8 tokens per threadgroup); counters: does ALU
   utilization rise at 2048 @ 6144? Exit: long-KV time vs sg8_lzflf.
   **Result (2026-12-03): refuted.** Interleaved A/B vs sg8_lzflf at 2048 @ 6144: sg4 + shared K / V buffer (8.7 KB)
   1.108, sg4 1.099 (bit-identical) -> 4-simdgroup threadgroups are 10 % slower for us; the 8-simdgroup GQA-packed
   threadgroup stays.
2. **H2 register prefetch pressure.** We hold the next block's K / V in registers across the math (PF); steel loads
   after the barrier. Test PF = false on the best kernel at long KV.
   **Result (2026-12-03): refuted.** sg8_lzflf_nopf vs sg8_lzflf at 2048 @ 6144: 0.992, then 1.014 in a second run
   (2048 @ 2048 / @ 0: 0.995 / 0.995), bit-identical -> neutral within noise.
3. **H3 accumulator sets.** SPL = 2 doubles the S accumulators; at long KV the registers may cost more than the
   chain-length gain. Test SPL = 1 on the best kernel.
   **Result (2026-12-03): refuted.** sg8_lzflf_spl1 vs sg8_lzflf, 2 runs: 2048 @ 6144 0.998 / 0.993, @ 2048 0.998 / 0.996
   (max|diff| 1.5e-5) -> neutral.
   Long-KV time split of the base kernel (sg8 ablations at 2048 @ 6144, interleaved A/B): full 36.7 ms, without P V 19.2
   (P V ~48 %), without softmax 34.1 (softmax ~8 %) -> Q K^T ~44 %. Both matmul halves carry the gap.
4. If 1-3 leave a gap: new research pass aimed at long-KV FlashAttention steady state on Apple GPUs (MFA's traversal
   block, llama.cpp's ncpsg), with the counter deltas of 1-3 as input.

   **Step 4 research (2026-12-03; MLX sdpa.cpp: steel on M2 Max hd 128 = BQ 32, BK 16, WM 4, WN 1; steel_attention.h P V
   = output fragment outer / key inner + simdgroup_barrier pair per V load; metal-benchmarks + dougallj register cache;
   MFA half Q / K / V on M1 / M2).** Tested: steel's P V order on our best kernel (pvo1) 2048 @ 6144 1.016 / 1.002,
   @ 2048 0.975 / 0.998 (bit-identical) = neutral -- the compiler already issues our P V as consecutive MMAs per O
   fragment (2026-12-01 native-code note); + steel's fences (pvo2) 1.665-1.697 = no.
5. **Faithful own replica of steel's whole structure, then bisect.** Single steel features moved into our GQA-packed
   kernel have not transferred (K transpose x5, Q in threadgroup memory, fences, P V order, 4 simdgroups): each works
   inside steel's whole design. Write `lk_f16g_attn_rep` from scratch in our own code with steel's complete structure
   (1 q head x 32 queries per threadgroup, 4 simdgroups x 8 rows, 16-key blocks, Q staged in threadgroup memory,
   K written transposed during the device -> threadgroup copy, one shared K / V buffer, 4 barriers per block, V copy
   issued before the softmax, float fragments, fences as steel). Exit A: replica ~= MLX at 2048 @ 6144 -> parity with own
   code. Exit B: replica slower -> its own code differs in detail; compare its disassembly with steel's. Then bisect
   replica vs sg8_lzflf one difference at a time to find what our kernel misses at long KV.

   **Step 5 progress (2026-12-03):** replica `lk_f16g_attn_rep` (f16.attn_own=rep, 8 accuracy tests green). Ratio to MLX
   at 2048 @ 6144 (2-round checks): first version 3.47 (loops indexing register arrays not unrolled) -> 1.43 (full
   unroll) -> 1.35 (compile-time trip counts for the K / Q copies, as steel's loader) -> 1.31 (pointer-advanced K / V
   sources) -> 1.35 (lane-base fragment reads: integer ops went UP 185 -> 236) -> 1.38 (fast math like the steel file:
   no effect) -> 1.44 (V copied device -> threadgroup after Q K^T like steel instead of a register prefetch: worse).
   Counters vs MLX at 2048 @ 6144: ALU 69 / 81 %, F32 54 / 76 %, occupancy 12 / 14 % -> the replica STALLS (lower
   utilization, lower occupancy), it does not do extra work. Not yet faithful; not usable for bisecting.

   **Step 5 result: PARITY REACHED with own code (2026-12-03).** Source review of rep vs steel (agent) -> replica v2
   `lk_f16g_attn_rep2` (f16.attn_own=rep2*): steel's loader mapping (thread = 16 contiguous halves of one key row, one
   source pointer per tensor, fixed destinations), no per-simdgroup `act` branch, finite -FLT_MAX (no -inf guards),
   aligned twin -> 1.22-1.25; NO STACK SPILL in the K transpose (a `(const thread half*)&uint4` cast had put the loads on
   the stack: 4 stack_loads per block; `as_type<half4>` instead) -> 1.055-1.078; hardware `simdgroup_load` for the half
   Q / K fragments (HL: no per-lane address math) -> 1.033-1.037; hardware `simdgroup_load` for V (half) widened to
   float in registers (HV) -> 1.006-1.007. Confirmation, in-process vs MLX, 16 blocks, `rep2hlv` (8 accuracy tests):

   | shape | MLX ms | rep2hlv ms | ours / MLX | per-block |
   |---|---|---|---|---|
   | 512 @ 0 | 0.578 | 0.508 | 0.879 | 0.870-0.899 |
   | 2048 @ 0 | 5.419 | 5.365 | 0.990 | 0.927-1.033 |
   | 2048 @ 2048 | 15.311 | 15.370 | 1.004 | 0.950-1.050 |
   | 2048 @ 6144 | 35.139 | 35.478 | 1.010 | 0.944-1.159 (at the limit) |

   Lessons: the replica's gap was CODEGEN, not structure: register arrays in non-unrolled loops (3.47x), runtime trip
   counts, a stack spill from a pointer cast, per-lane address math (hardware simdgroup_load removes it). The failed
   transposed-K variants of the GQA-packed kernel (lzkt / lzkt16 / lzktlb) used the same spilling pointer cast ->
   their losses are suspect; retest with as_type.
6. **Next (goal 2: beat MLX):** (a) bring the codegen fixes into the GQA-packed kernel (as_type transposed K, hardware
   Q / K / V loads, no act branch, finite max) and retest the transposed-K designs; (b) per-shape rule: sg8_lzflf for
   short chunks (512 @ 0: 0.825), rep2hlv / the improved packed kernel for long; (c) make the winner the mac-gpu
   default (f16.attn_own) after the forward-pass check, removing the vendored steel attention from the default path.

   **Step 6a (2026-12-03): codegen fixes into the GQA-packed kernel.** Hardware V loads widened in registers
   (sg8_lzflfhv): vs MLX 512 @ 0 0.818, 2048 @ 0 0.986, 2048 @ 6144 1.022 (from 1.051). Transposed K with as_type stores
   + hardware half Q / K loads (sg8_lzlfkthv): 2048 @ 6144 1.039 -> transposed K still loses in the packed kernel
   (even without the spill). Head-to-head own vs own (rep2hlv / sg8_lzflfhv): 512 @ 0 1.111, 2048 @ 0 1.017, 2048 @ 2048
   0.997, 2048 @ 6144 0.984 -> packed for short key counts, replica for long. New: `f16.attn_own` accepts a rule on
   keys (pos + t), one configured variant per choice, picked per call (8 accuracy tests on
   "keys<=4096:sg8_lzflfhv; *:rep2hlv"). Rule vs MLX: keys<=4096: 0.733 / 0.981 / 1.032 / 1.007 (512@0 / 2048@0 /
   2048@2048 / 2048@6144); keys<=3072 (2048 @ 2048 -> replica): 2048 @ 2048 1.016, 2048 @ 0 0.985 (24 blocks).
   **Honest status:** short chunks ahead (0.73-0.82 at 512, ~0.98 at 2048 @ 0); the long shapes sit at 1.00-1.03 =
   parity within the measurement's resolution (per-block spread +-5 %, median ~+-1.5 %), not reliably below +1 %.
   To BEAT MLX at long KV the kernels need another 3-5 %.

   **Step 6b (2026-12-03):** replica + lazy rescale + longest-first (rep3) vs rep2hlv own-vs-own: 2048 @ 6144 1.017,
   @ 2048 0.991, @ 0 1.000 -> no (steel's plain softmax is already cheap in this structure; 4-simdgroup threadgroups
   make the dispatch order matter less).

   **Step 6c (2026-12-03):** replica with 32-key blocks (rep2bk32; mlx-mfa's STEEL V2 uses 32 on M1 / M2) vs rep2hlv:
   1.035 / 1.023 / 1.039 (2048 @ 6144 / 2048 / 0) -> MLX's 16 is right here. Replica with Q in registers (rep2qr: half
   fragments loaded once, no Qs tile, threadgroup memory 14.8 -> 6.1 KB; aligned twin only, the host now requires
   t % 32 == 0 for every aligned twin): 1.036 / 1.039 / 1.039, bit-identical -> no (16 more live registers cost more
   than the freed threadgroup memory). 416 own-attention tests green. Three beat-tries without a win (rep3, bk32, qr)
   -> back online for ideas MLX does not use (rule).

   **Step 6d (2026-12-03; research pass 7: no published Apple kernel fairly beats MLX SDPA at causal hd 128 on M1 / M2;
   ranked: 2 q heads per simdgroup, MFA 128-key / D-32 tiling, V straight from device, async copy, softmax trims).**
   rep4 (replica, 2 q heads per simdgroup: each K / V fragment feeds 2 matmuls; 8 tests green) vs rep2hlv: 1.388 /
   1.363 / 1.360 -> no: 13 stack spill instructions (two float O sets at hd 128 do not fit; the replica has 0).

   rep2vd (aligned twin: P V reads V fragments straight from device memory, no V staging, 2 barriers per block) vs
   rep2hlv: 1.944 / 1.786 / 1.790 -> no (device-memory fragment loads are far slower than staging on the M2, as the
   direct-load GEMM was).

   rep2sf (max on raw scores, scale folded into the exp2 fma; research #5) vs rep2hlv: 0.994 / 1.002 / 0.999 -> neutral
   (as the research predicted: softmax is ~3.5 % of the block). Remaining ranked idea: MFA's M1 / M2 tiling (128-key
   traversal, head dim in 32-wide chunks, O out of registers) -- a new kernel family, high effort.

   **MFA M1 / M2 forward structure (research 2026-12-03, source read: AttentionDescriptor+Parameters.swift forwardMixed,
   AttentionKernel+OuterProduct / +Accumulate / +Softmax / +Precisions):** R 32, C 128 keys, D-chunk 32, 4 simdgroups,
   only Q in registers; K / V re-staged per 32-dim chunk by simdgroup 0's async copy (wait right after, no double
   buffer, ~16 barriers per 128 keys); O read-modify-written in FP32 DEVICE memory every 128 keys; S and P in FP16 on
   the fast path (lossy: S error 5e-3 -> 5e-2). Not adoptable: half S / P breaks our float-softmax rule, and device
   round trips measured 1.8-1.9x slower here (rep2vd). -> The best known float design on M2 is MLX steel's, which the
   replica now matches (parity). Beating it at long KV by 5 %+ has no researched lever left; open.

   **Every E2E prefill-attention shape (2026-12-03, rule "keys<=3072:sg8_lzflfhv; *:rep2hlv", in-process vs MLX):**
   128 @ 0 0.744, 256 @ 0 1.016 vs MLX's best (MLX is bimodal there: 0.302 / 0.602 ms across runs; ours 0.307-0.309),
   512 @ 0 0.73-0.82, 1024 @ 0 0.916, 48 @ 1202 0.873, 2048 @ 0 0.98-0.99, 2048 @ 2048 1.00-1.02, 2048 @ 4096 1.003,
   2048 @ 6144 1.007-1.010. -> parity or better at every shape; ahead at 6 of 9; 256 @ 0 / 2048 @ 2048-6144 at parity.
   **CORRECTION (2026-12-03 17:55, re-measured after the MLX removal; own kernels and rule unchanged):** 128 @ 0 1.167-1.179
   (30 blocks, MLX 0.208 ms vs ours 0.244 ms), 48 @ 1202 1.004, 256 @ 0 0.995, 512 @ 0 0.819, 1024 @ 0 0.921, 2048 @ 0 0.970,
   2048 @ 2048 1.005, 2048 @ 4096 1.012, 2048 @ 6144 1.016. The earlier 128 @ 0 0.744 / 48 @ 1202 0.873 caught MLX in its
   slow mode (bimodal at short shapes, seen at 256 @ 0 too): our time did not change. -> LOSERS: 128 @ 0 (+17 %),
   2048 @ 4096 (+1.2 %), 2048 @ 6144 (+1.6 %); ties 256 @ 0, 48 @ 1202, 2048 @ 2048. Lesson: at short shapes report MLX's
   absolute time next to the ratio and repeat until MLX's mode is stable (>= 30 blocks).

Each step's result goes into this file and the Mac diary the same day; the status line reports the gap per shape.
