# Qwen3.8 27B UD-Q5_K_M, Mac GPU (M2 Max): optimization diary

Port plan: [impl-notes/qwen38-27b-port-plan.md](../impl-notes/qwen38-27b-port-plan.md). Forward pass only (L1 kernels,
L2 forward pass). Every experiment, win or failure, with its research line and measured numbers.

## 2026-12-17

- 19:35 study: the GGUF is a 6-format mix (Q5_K / Q6_K / Q4_K / Q8_0 / IQ4_XS / IQ4_NL), so the kernel family needs three
  new decoders (Q5_K, IQ4_XS, IQ4_NL) and per-matrix format dispatch (as the Llama Q4_K_M port's formats.json).
  48 of 64 layers are Gated DeltaNet: no KV cache there, a fixed 128 x 128 f32 state per value head (48 heads x 64 KB =
  3 MB per layer, 144 MB in all), so decode cost barely grows with context; only 16 layers have a KV cache (64 KB per
  token in f16).
- 19:43 reference done (models/qwen38/reference_gguf.py): equals transformers' Qwen3_5 modules to 4.5e-7 on 4 real
  layers and llama.cpp's greedy "Paris". Research: every Metal engine keeps the GDN recurrent (even prefill); the
  GDN core is ~0.6 % of the FLOPs, so prefill = six-format quantized GEMMs and decode = GEMV bandwidth. The recurrence
  must still be good: per decode token it reads + writes 151 MB of f32 state (~0.8 ms at the DRAM roof).
- 19:46-19:53 first goldens run killed: the MPS f16 reference dequantized whole matrices (int32 planes of a 17408 x
  5120 matrix ~ GBs, kept by the MPS caching allocator): the process reached 27 GB next to 19.6 GB of raw weights and
  the Mac swapped at ~200 MB/s in + out. Fix: reference matmuls dequantize 2048 weight rows at a time
  (reference_gguf.MM_ROWS). Lesson for every big-model torch reference: bound the dequant temporaries, and watch the
  swap-in RATE (vm_stat Swapins over 10 s), not swap used (WindowServer keeps ~16 GB parked there on this Mac).
- 19:53 Q38.7 basic kernels (kernels/gpu/qwen38_basic.metal + qwen38_gpu.cpp): rmsnorm_q38 (f32 gain), dequant_q5k /
  dequant_iq4 (fold layouts: Q4_K stored as Q5_K with zero 5th bits; IQ4_NL + IQ4_XS as nibbles + an exact f32 scale per
  32), gdn_conv (one thread per channel owns its 3-row history), gdn_rec (one simdgroup per state row, 4 f32 per lane,
  llama.cpp / MLX's generic layout), gdn_gated_norm, sigmoid_mul. tests/kernels/test_qwen38_gpu.py: 64 pass first run
  (the recurrence vs float64 within 1e-5 x sqrt(T) of its scale, state carried across 70 tokens).
- 19:57 MLX baseline converter: MLX has no group 16 (Q6_K's scales) and no codebook (IQ4): those matrices requantize at the
  same bits; the rest is exact up to f16 scales. Converter self-check on random blocks: exact formats within f16
  output rounding, Q6_K / IQ4 requant 3-6 % on deliberately extreme random blocks. Goldens relaunched 19:53 with the
  row-sliced reference: swap-in 0-290 MB/s spikes while 19.6 GB of raw weights move to the GPU (watching).
- 19:55-19:58 second goldens run killed too: 19.6 GB of raw weights resident on MPS + WindowServer's ~16 GB = ~280 MB/s
  swap-in. Fix: QMat keeps the raw tensor as a CPU view of the GGUF mmap and copies only the rows a matmul needs to the
  device per call (the page cache keeps them hot, nothing is held twice). Greedy check: load 0.7 s, "Paris" in 26 s,
  swap-in ~0 MB/s. Lesson: a torch reference for a model near the Mac's free RAM streams weights from the mmap; never
  .to(device) the whole checkpoint. Third run started 19:58.
- 20:01 tests/models/test_qwen38.py (Q38.8) written from the Gemma 4 pattern (state = kv + conv + ssm, rebuilt per
  check since the recurrence is sequential).
- 20:14 goldens short case: torch f16 64 tokens coherent (935 s incl. teacher-forced pass, ~13 s/token streamed). Remaining estimate: medium + long torch ~15-20 min, float64 CPU pass ~15-25 min.
- 20:43 goldens done (44 min total: torch f16 MPS streamed ~13 s/token, then float64 CPU teacher-forced 1-5 min per case).
  f16 greedy = f64 argmax on all 136 decode positions; min top-2 gaps 0.055 / 0.038 / 0.097 (medium has one near-tie
  row). Fold started.
- 20:47 fold: 19 GB in 111 s. First basic build failed: "GPU memory exhausted 26.79 GB > 26.80 GB" (this Mac: 32 GB,
  GPU working-set limit 26.8 GB; weights 20.7 GB on the GPU). Cause: hoist-init moves kernels on constants into init,
  so the per-matrix dequants became 52 GB of f16 weights. Gemma 4's dequant_q40 was already nohoist; fix: dequant_q5k /
  dequant_iq4 declared nohoist, and a per-call `_nohoist` kernel_op attr (dequant_q80 / dequant_qk(q6k) nohoist=True only
  from this model; other models unchanged).
- 20:56 basic graph = golden: short greedy 64/64 tokens, logits worst 1.29x torch f16's error; 2 s / token (every matrix
  dequantized per call), prefill 23 tokens 2.8 s. Op + python tests 638 pass. Q38.7 + Q38.8 done; next Q38.6 baselines.
- 20:58 Q38.6 llama.cpp pilot (3c7ab9a, greedy = golden): prefill 16 = 298.8 ms, decode C=128 = 115.7 ms/token (8.6 t/s; ~165 GB/s effective on 19 GB). MLX conversion started.
- 21:06 llama.cpp prefill (llama-bench -r 5): 16 = 295.9 ms, 128 = 1209 ms, 512 = 4852 ms, 2048 = 19814 ms (~105 t/s, ~5.6 TFLOPS: compute-bound prefill). Decode with -d up to 16384 re-prefills the depth per repetition (~15+ min for 16k).
- 21:07 status: L0 correctness done (goldens, basic = golden, model test). Baselines recording (llama.cpp prefill in,
  decode + MLX running). Pilots put MLX ahead of llama.cpp (prefill 16: 202 vs 299 ms; decode C=128: 88 vs 116 ms):
  the fastest reference per cell decides the L1 targets. Kernel plan: Q5_K = BITS 51 in the k-quant templates (5th
  bit as a masked second dot with x pre-scaled by 16 * 2^-v, the Q6_K high-bit trick at 1 bit), Q4_K native (fold v2).
- 21:11 llama.cpp decode (tg16 at depth): C=128 122.85, C=1024 124.82, C=4096 133.09, C=16384 164.95 ms/token. MLX cases running.
- 21:15 MLX recorded: prefill 16 = 261.2 ms (pilot 201.6: suspect), 128 = 1315.8, 512 = 4890.3, 2048 = 22482.9 (run under
  150-330 MB/s swap-in), decode C=128 / 1024 / 4096 = 72.4 / 67.3 / 68.1 ms/token (~285 GB/s on 19.5 GB). MLX is the
  decode target by far (llama.cpp 123-133). Swap-affected MLX cells get re-measured alone on a quiet box.

### Measurement / tooling review (2026-12-17 21:00-21:25), EXPERIMENTAL until proven on this model

A full review of how I measure, checked against the tools already here; each item is marked verified / to test.
- **Already covered (verified, nothing to add):** real register counts and spill ops per source line (`prof-lokinfer
  lines` / `metal regs`, native disassembly) beat counting `alloca` in the AIR (an AIR alloca count does not predict
  spills: fragment-building allocas are folded away by the backend); a threadgroup bigger than the pipeline's
  `maxTotalThreadsPerThreadgroup` is already a hard error (`GpuContext::threadgroupFits`); ABBA block order, warm-up,
  per-pair ratios and a quiet-pair filter are in `ab_gpu_time.py`; a pure-read DRAM ceiling + access-pattern probe
  (`prof-lokinfer peaks` / `access-pattern`); clock + power per measured window (`--power`).
- **New, experimental: machine-state stamp** `scripts/mac_box_state.py` (swap-in / swap-out MB/s sampled every 0.5 s
  during a window, free + purgeable + inactive GB, die max, thermal state + pressure, other processes above 50 % CPU).
  Swap *used* is useless (17 GB used at 0 MB/s traffic); the swap-in *rate* during the window is the signal. Wired into
  `bench_qwen38_baselines.py` behind `LOKINFER_BOX_STAMP=1`: each MLX case prints its box line and a noisy case is NOT
  recorded. First reading 21:20: swap-in 0.2 MB/s but thermal pressure 1 at die 63 C after the 2-h baseline run.
- **New, experimental: per-pair statistics in ab_gpu_time** (`AB_STATS=1` prints, RESULTS JSON always carries
  `ci95` = bootstrap 95 % interval of the median paired ratio, `win_frac` = share of pairs ours wins). Rule to try: a
  cell is flipped only when the whole ci95 is below 1 and win_frac >= 0.75; an A/A arm (the same options twice in
  ARMS) gives the noise floor when an arm race is marginal.
- **Process checks to apply on every Qwen3.8 kernel step (to test for usefulness):** (1) is the path reached: confirm
  from the profile's kernel names that the new kernel ran at that shape (a win landed on a path the model never calls
  is the classic waste); (2) does the instrument read the edit: metallib rebuilt after the .metal change (stale-build
  check) and, for a big change, a deliberate positive control; (3) can the gate fail: op tests on random / real
  weights, never constant fills (a constant fill hides any K re-association); (4) quiet box + control: box stamp, and
  a cell that should not move must not move.
- **Hypotheses to test here (not trusted yet):** first call / first block of a fresh process reads 15-35 % slow (GPU
  clock ramp from idle): discard it (timeit already warms 1 s); a sustained multi-minute load caps the GPU clock
  (~1240 -> ~700 MHz) independent of die temperature, so long races drift: keep races short and look at `--power` MHz;
  for k-quant GEMVs: a runtime-indexed small array in the K loop lands on the stack (check `prof-lokinfer lines` spill
  ops on the Q5_K GEMV: the hp5[4] table must stay in registers), hoist loop-invariant row bases by hand, 64-thread
  threadgroups with more of them can feed DRAM better; the hint `threadGroupSizeIsMultipleOfThreadExecutionWidth` on
  pipelines (Dawn sets it; no public numbers) as an A/B once the opt graph exists.
- **Rejected for here:** fusing the attention into the QKV GEMV (kills the GEMV's grid: needs hundreds of threadgroups to
  stream DRAM); replaying through indirect command buffers (barrier-ordered replay is slower than live encoding);
  norm folded into a GEMM where each column block recomputes the row statistic (only cheap in a GEMV prologue).
- 21:27 research before the Q5_K GEMV step: a one-line fix of a register spill in a reference Q5_K decode GEMV gave
  +6-11 % decode across models (llama.cpp PR #20399, found through an Xcode GPU capture). The 5th-bit plane is the extra
  live state that pushes a k-quant GEMV over the edge: gate for my BITS 51 GEMV = `prof-lokinfer lines` shows 0 spill
  ops in the K loop at every NSG x NR instantiation before any race.
- 21:23-21:33 Q5_K kernels (BITS 51 in the k-quant templates: GEMV, few-row MMA, steel loader, dequant) built; op tests
  tests/kernels/test_qk_gpu.py now cover q5k on every path (GEMV / few-row / direct steel / big tile / split-K / SwiGLU
  split / rmsnorm): 93 pass first try (bounds as q4k: M = 1 exact weights + per-sub-block float term, M > 1 f16 w).
  gguf.planar_q5_k shared by the fold and the tests. Spill gate (prof-lokinfer lines / metal regs): 0 spill ops in all
  12 q5k GEMV variants; 4x2 = 38 GPRs / 386 instructions (q4k 33 / 253, q6k 41 / 384), 4x4 = 75 GPRs (640 threads
  max). The 5th-bit dot is ~37 % of the instructions (73 + 68 of 386): if the GEMV turns out issue-bound rather than
  DRAM-bound at the race, that line is the lever (e.g. fold the 5th bit into the nibble value before one dot).
- 21:28-21:36 fold v2 (112 s) + basic model test = golden (2 pass). Opt graph v1: projections on gemm_qk_opt /
  gemm_q80_opt (new no-residual registrations for q4k / q6k / q80) and gemm_add_*_opt for o / out / down; op tests
  2034 pass. Norm gains: 256 374 / 674 816 values are not f16-exact (the GGUF norms carry +1 in f32), so the f16-gain
  fused rmsnorm-GEMMs would be lossy: norms stay rmsnorm_q38 for now; an f32-gain fused variant is an L1 item.
  ab_gpu_time MODEL=qwen38 (CASE FMT:PROJ, pairs zout / gatedown / qo for N < K): ours vs MLX quantized_matmul g32 at
  the conversion's bits. Note: a monitor whose `pgrep -f NAME` loop contains NAME matches itself and never exits
  (the baseline monitor ran on after its job): match on the pid instead.

### 2026-12-17 21:41-21:58 · L1 decode GEMVs: Q5_K subnormal decode ("4x4s") · flips every q5k decode cell
- Pilot L1 (ab_gpu_time MODEL=qwen38, M = 1, ours / MLX): q4k gate 0.938, q80 qkv 0.872, q6k gate 1.021, q5k gate
  1.210 (226 us = 271 GB/s on 61 MB; MLX 6-bit g32 187 us = 358 GB/s). q5k took the same time as q6k with 16 % fewer
  bytes: issue-bound. Cause (prof-lokinfer lines): the 5th bit = 16 AND + 16 int->float converts (4-cycle
  quarter-rate pipe) per row step, on top of the same for the nibbles.
- Fix (the Gemma 4 Q4_0 lesson, own diary 12-15 / 12-17): nibbles through lk_q40_sn2_acc8 (same bit layout: value v at
  bits 4 v of the uint), 5th bits loaded as packed_uchar2 (bytes zero-extended into the two halves of a uint: one load),
  8 ANDs give 16 f16 subnormals bit 2^(b-24), x pre-scaled by 2^(8-b) once per step; everything in 2^-20 units, x 2^20
  after the K loop. Lossless (power-of-two scalings). Bug on the way: lo (2^-24 units) needs x 16 into 2^-20, not / 16
  (caught by the variant tests + a numpy emulation that reproduced the GPU bit for bit).
- Native: 4x4 644 instr / 75 GPRs / 640 threads -> 4x4s 426 / 57 / 832; swiglu 1177 / 105 -> 752 / 97; 0 spills.
- L1 (ARMS old / new, M = 1, ours / MLX, ci95 inside 1 % unless noted): gate 1.200 -> 0.909 (169.8 us = 361 GB/s, the
  DRAM probe ceiling 363.6), qkv 1.176 -> 0.897, z 1.165 -> 0.914, q 1.157 -> 0.890, zout 1.109 -> 0.847, gatedown
  1.136 -> 0.880. k (N = 1024) invalid: its output cannot feed the next link, so the chain is independent repeats that
  MLX overlaps (playbook bias): small-N projections to be raced as pairs.
- Next: default 4x4s for q5k; the same decode for Q6_K (2-bit highs via packed_uchar4: fields at bits <= 7 stay
  subnormal).
- 21:58-22:06 same decode for Q6_K (2-bit highs as packed_uchar4: 4 bytes into 4 halves, 8 ANDs give 16 subnormal
  fields hi 2^(2t-24), x pre-scaled 2^(8-2t)) and Q4_K (nibbles only). Native: q6k 4x4 640 / 71 GPRs -> 4x4s 422 / 56
  (704 -> 896 threads); q4k 400 / 57 -> 296 / 48 (832 -> 1024). Tests 679 pass (variant test over q4k / q5k / q6k x
  7 shapes x 3 ops).
  L1 M = 1 (old -> new, ours / MLX): q6k gate 1.024 -> 0.897 (199 us = 367 GB/s), qkv 1.000 -> 0.877, zout 0.987 ->
  0.863, gatedown 0.998 -> 0.856, qo 0.986 -> 0.864; q4k gate 0.938 -> 0.888, qkv 0.928 -> 0.875, gatedown 0.911 ->
  0.872, zout 0.895 -> 0.829. Llama 3 Q4_K_M shapes (same kernel, own time old -> new): 6144x4096 45.5 -> 41.9 us,
  14336x4096 97.2 -> 90.8, 4096x4096 38.6 -> 35.9, 28672x4096 187.6 -> 176.9: faster everywhere -> 4x4s default for
  q4k / q5k / q6k (f16.q4k_gemv / q5k_gemv / q6k_gemv; old 4x4 still selectable). test_llama3_q4km 8 / 8 pass.
  Note: these flips also hold at full clock, i.e. the k-quant GEMVs were issue-bound even cool (unlike Q4_0, which was
  only issue-bound at the dropped clock): the 5th-bit / 2-bit planes add a second decode stream per weight.

### 2026-12-17 22:06-22:20 · few-row subnormal decode (16 rows) + prefill survey start
- Few-row MMA (lk_q8_gemm_fr) K-quant branch on the subnormal decode (f16.qk_fr_sn, default 1; old shift decode kept):
  L1 16 rows, both arm orders: q5k gate 1.28 -> 1.025-1.03 (still a small loser), q6k gate 1.43 -> 0.96, q4k gate
  0.961 -> 0.896, q5k zout 1.118 -> 0.929. Tests 762 pass; opt graph 5 / 5.
- Research for the q5k 16-row cell: llama.cpp routes 2..8 rows of K-quants to a mul_mv_ext float4x4 path and has a
  dedicated few-row MMA kernel for Q5_K (PR #29869), and fixed a q5_k mul_mv register spill (#20399). MLX issues
  #3553 / #3852 / #3251: MLX's affine path goes qmv_wide up to a batch limit of ~10-12 rows, then qmm (flat cost from
  the limit up to 32 rows: 16 rows pays the 32-row price); g32 is notably slower than g128. So at 16 rows MLX is in its
  qmm tile kernel; our edge must come from the few-row MMA tile shape. Next experiment: the RT = 2 column tile NT
  (Q4_0 + half decode won with NT 2; K-quants still use NT 4), raced on q5k / q6k / q4k gate at 16 rows.
- Tool gotcha: in zsh `$f:gate` applies the `:g` history modifier to $f; write `${f}:gate` in race loops.

### 2026-12-17 22:15-22:32 · prefill survey (gate) + llama.cpp kernel harness + loader counters
- L1 gate vs MLX (ab_gpu_time, 6 blocks, ours / MLX): 128 rows q5k 0.997 / q6k 0.999 / q4k 0.978; 512 rows 0.962 /
  0.962 / 0.943; 2048 rows 0.800 / 0.785 / 0.868. 128 rows = a tie: both at ~7.7 TF/s (q4k 8.2) where Gemma's Q4_0
  loader reached 8.9 TF/s on the same chip.
- New harness bench/llama_compare/mm_qk_vs_llama.swift (llama.cpp's own kernels compiled from the baseline commit,
  dispatched with its M2 Max choices: mul_mv / mul_mv_mma few-row / mul_mm 64x32; same weights in both layouts; all
  120 format x shape x M cells checked; cold weights, interleaved, GPU time). q5k gate ours / llama.cpp: M 1 0.697
  (170 vs 244 us), 16 0.361 (its Q5_K few-row MMA runs at ~2 TF/s), 128 0.821, 512 0.778. Its `--alts` leads: few-row
  NT 2 (fr_2x2_hd) -13 % at 16 rows; direct 128x64 tile -8 % at 512 rows.
- Counters at 128 rows (kernel bench "gemm_q5k q38 gate M=128" vs "gemm f16 q38 gate M=128"): q5k ALU limiter 87.7 %,
  F32 (MMA) 76.9 %, occupancy 22 %; f16 GEMM 97.2 / 87.5 / 41 %. Registers (function constants pinned in a scratch
  copy, docs/prof-lokinfer.md workaround): q5k 64x64 loader 68 GPRs / 736 instr (768 threads), q6k 65 / 751, q4k
  63 / 660, Q4_0 hd 63 / 629. The loader is the gap: 16 nibble + 16 high-bit int->float converts per 16 weights.
- Built (default off, f16.qk_steel_sn): the steel loader's subnormal decode (nibble pairs (v, v + 4) masked in
  place; Q5_K high bits from the byte duplicated into both halves, Q6_K from the two bytes in the halves; one f32 fma
  per pair rebuilds the exact integer, then the same single-rounding scale fma with the scale x 2^24 / 2^20):
  bit-identical weights. Tests: 180 new path cases pass (6 option sets x 3 formats x shapes).

### 2026-12-17 22:32-22:43 · steel subnormal loader raced + flipped on; 128x64 from 512 rows (q5k / q6k); IQ4 GEMV
- f16.qk_steel_sn race (gate, ours / MLX; forward order old -> sn): 128 rows q5k 0.996 -> 0.974 (2974 -> 2908 us,
  MLX equal in both arms), q6k 0.999 -> 0.959, q4k 0.978 -> 0.956. 512 rows drifted with heat (MLX 7-8 % slower in the
  later arm): forward ratios q5k 0.934 -> 0.885, q6k 0.926 -> 0.874, q4k 0.905 -> 0.890; reversed order (sn+128x64,
  sn, old): q5k 0.919 / 0.948 / 0.933, q6k 0.902 / 0.934 / 0.934, q4k 0.937 / 0.923 / 0.894 -> sn wins on the mean of
  both orders everywhere -> default on (old loader kept: f16.qk_steel_sn=0).
- 128x64 vs 64x64 tile at 512 rows (same arm block, same MLX): q5k -3.1 %, q6k -3.3 %, q4k +1.5 % -> new per-shape
  rule f16.qk_big2_min_rows (default 512 for Q5_K / Q6_K, off for Q4_K): the 128x64 pipelines next to the 64x64 ones.
- K-quant few-row column tile option f16.qk_fr_nt2 (default 0) built for the 16-row race (harness lead: -13 %).
- IQ4 (21 matrices: gate 9, up 7, z 3, down 2) ran dequant + f16 GEMM even at decode (a 178 MB f16 write + read per
  gate matrix per token). New op gemm_iq4_opt / gemm_add_iq4_opt (kernels/gpu/qwen38_opt.metal): M = 1 GEMV with a
  256-entry threadgroup half2 table indexed by a whole byte (one table read per two weights, the f32 fma reads the
  halves for free, codebook values exact in half; no converts, no shifts), NSG x NR variants via f16.iq4_gemv; M > 1
  dequant + the steel f16 GEMM inside the op (one graph serves every T). Tests: 144 GEMV cases (6 variants x 6 shapes
  x 2 formats x add) + 12 row cases pass; qk / qwen38 / q80 suites 2175 pass. Research: llama.cpp's mul_mv_iq4_xs
  stages a 16-float table in threadgroup memory and reads it per nibble (read for the idea only).
- 22:43-22:50 IQ4 GEMV L1 (M = 1, ours / MLX 4-bit g32): gate 0.957 (151 vs 158 us, ~369 GB/s on our 55.7 MB), z 0.906,
  gatedown 0.945: wins. Next lever: our planar s plane is f32 per 32 (0.75 bit / weight over the GGUF's 4.25): d f16
  per 256 + the 6-bit ls bytes would cut ~13 % of the bytes (fold v3).
- Few-row column tile NT 2 at 16 rows (f16.qk_fr_nt2, gate): q5k 1.028 -> 0.896 (509 -> 444 us; the last open 16-row
  loser flipped), q6k 0.958 -> 0.841, q4k 0.884 -> 0.884 (tie) -> default NT 2 for Q5_K / Q6_K only; guard race on
  zout / gatedown / qkv / qo at 16 rows running.
- GDN race case added to ab_gpu_time (CASE gdn, MODEL=qwen38): conv -> recurrence -> gated norm vs mlx-lm qwen3_5's own
  sequence (conv1d, normalize_qk, gated_delta_update with its packed kernel, RMSNormGated), one link per layer with
  its own states (16 rotated copies of the 3 MB ssm state), z = the previous link's output.

### 2026-12-17 23:04-23:19 · per-op profile -> decode attention G 6; IQ4 few-row kernel
- Per-op profile of the opt forward (decode 1@1024): attention_g4_f16_gpu (the basic kernel: grid T / 4 x q heads, no
  key splits, every q head re-reads its kv head) = 90.8 of 152 ms of kernel time per token (5.7 ms per layer). Prefill
  16: gemm_iq4 34.5 ms of 19 calls = the dequant path (1.8 ms each).
- Decode attention: the key-split decode kernel (lk_g4_attn_decode) is generic in G; added GS 3 (float3 score vectors)
  and seven hd 256 G 6 instantiations (GS 1 / 2 / 3 x KS 1 / 2, GS 3 KS 4); attention_g4_dec_f16_gpu takes G 6 (the
  flash prefill assumes G | 32, so G 6 runs the decode kernel at every row count in 16-row blocks); setting g4.dec_g6
  "VAR,MIN_SPLITS,SPLIT_KEYS". Research: MLX's sdpa_vector_2pass GQA variant loads each K / V row once for the whole
  group; split-K over 64-256 partitions per kv head + one LSE combine is the usual long-context answer.
- L1 race (q38a = 24 q / 4 kv heads, scale 1/16, MLX sdpa; 7 variants x 4 contexts, then the top 4 again): gs2 ks2 +
  15 splits (60 threadgroups = 2 per core, the Gemma hd 512 lesson) wins every context: 1@128 / 1024 / 4096 / 16384
  0.79 / 0.65 / 0.72 / 0.77 (36 us at 1024 keys vs 5.7 ms before). gs1 ks2 and 8 splits lose at 4096+ (0.99-1.27);
  30 splits lose 4-17 %.
- Prefill rows on the same op: 16 rows 0.25 vs MLX; 128 / 512 / 2048 rows 1.79 / 2.47 / 2.96 (still 5x faster than
  the basic kernel at 512 rows): open losers -> a G 6 flash prefill kernel (24 rows x 6 heads = 144 matrix rows or
  32-row tiles of (row, head) pairs) is the next attention item.
- IQ4 few-row kernel (BITS 44 in lk_q8_gemm_fr: byte-indexed half2 codebook table in threadgroup memory, f32 scale per
  32, w = half(s kv)), host rule = the K-quant few-row NSG / NT rule + thread cap, setting f16.iq4_fr. 16 rows vs MLX:
  gate 4.39 -> 0.885, z 3.97 -> 0.943, gatedown 4.23 -> 0.899. Tests: 200 iq4 cases (fr on / off, m 2 / 5 / 9 / 16 /
  130); opt model tests 5 / 5.

### 2026-12-17 23:19-23:55 · attention G 6 flash prefill; GDN recurrence opt (staged kernel lost, v3 won)
- Per-op profile after the decode attention (decode 1@1024): wall 221 -> 96-102 ms, kernel sum 152 -> 82 ms; every
  GEMM read ~45 % slower than at 23:04 in the same run (q5k decode 21 -> 29 ms) while the L1 ratios held (q5k gate M 1
  0.867, 512 rows 0.907): a slower machine, not a regression (swap 17.4 / 18.4 GB from earlier jobs, memory 89 % free).
- G 6 flash prefill: the hd 256 flash kernel assumed G | 32 (32 matrix rows = G heads x 32 / G rows). Research: FA3's
  PackGQA maps M-block row m -> (query row m / G, head m % G). Our template now packs (row, head) pairs row-major when
  32 % G != 0 (5.33 query rows per threadgroup, every lane used); grid ceil(T G / 32) x kv heads. q38a vs MLX (bk 16 /
  bk 32 / the decode kernel): 16 rows 0.31 / 0.45 / 0.23, 128 1.02 / 1.76 / 2.79, 512 0.84 / 1.51 / 2.77, 2048 1.33 /
  2.41 / 3.01; crossover race 16 / 24 / 32 / 48 / 64 rows -> g4.pf6_min_rows 24 (decode kernel below). Open: 128
  rows (~1.02-1.07, MLX range 0.76-1.31) and 2048 rows 1.33.
- GDN recurrence (the basic kernel: one simdgroup per state row redoing the q / k norms (3 simd_sums), 4 precise
  transcendentals and 2 more simd_sums per token per row: 6144 simdgroups x T). Research: mlx-lm's packed kernel = 4
  lanes per value row, 32 contiguous state floats per lane, shuffle_xor 1 / 2, q / k normalized beforehand in the model
  dtype, g / beta precomputed, per-token device reads, no chunking.
  1. Staged kernel (C tokens of q / k / v / gates in threadgroup memory, norms + gates once per token, 4 lanes per row):
     512 tokens 8384 -> 2390 us but still 1.72x MLX. 103 registers (2 waves of threadgroups over T); tree partials +
     decay folding + simdgroup_barrier pacing (75 regs), half staging (71 regs = one wave) each made it SLOWER (2.1-2.5x).
     Counters (new kernel-bench case "gdn_rec q38 T=512"): ALU limiter 87 %, F32 utilization 17 %, threadgroup loads
     7.7 %: neither occupancy nor threadgroup bandwidth was the limit. Deleted.
  2. v3: a prep kernel (q / k norm scales + beta / decay once per (token, head), f32) + a 4-lane recurrence reading raw
     half q / k from the conv output per token (device / cache reads, no barriers), scales applied after the dots.
     GDN cell vs MLX (conv + recurrence + gated norm): 16 tokens 0.78-0.89, 128 0.93-0.95, 512 0.98 (1343 vs 1375 us);
     T 1 1.30 (90 vs 69 us: 4 dependent dispatches; the kernels alone ~45 us) -> next: fused decode path. NSG 1 / 2 / 4
     tie; default v3_4. Lesson: on this GPU the per-token cache reads of a sequential scan cost less than staging +
     barriers; measure counters before theorizing (3 wrong theories: occupancy, threadgroup bandwidth, registers).

### 2026-12-17 23:56 - 2026-12-18 00:06 · gdn_core_opt (one op for the GDN core), fused decode path
- New op gdn_core_opt_f16_gpu = conv -> v3 scan -> gated norm (the opt graph's three GDN ops in one; scratch holds y, o,
  the norm scales and gates). T = 1 (q38.gdn_dec 1): two dispatches: lk_q38_gdn_dec_a (grid key head x channel group:
  conv + state shift + the q / k norm scale or the value head's gates; first version walked 5 groups per thread over
  16 threadgroups: 30 us alone -> 18 us) and lk_q38_gdn_dec_b (one threadgroup = a value head's 128 state rows: the scan
  step, then the gated norm from threadgroup memory).
- Test lesson: the conv output is rounded to f16, and two kernels computing the same 4-tap sum may contract it into
  FMAs differently -> a value on a rounding boundary lands one f16 ulp apart (seen: one v of 6144; that state row's
  delta moves by ulp(v) beta, implied dv = -0.000488 = exactly one ulp). Both conv kernels now use the same explicit fma
  chain; the op test allows rare one-ulp flips (>= 99 % of rows at float distance, all within a loose bound).
- L1 GDN cell vs MLX: 1 token fused 1.05 (39.1 vs 37.2 us; MLX 32-40 us across blocks, range 0.66-1.33) vs unfused
  1.31; 16 / 128 / 512 tokens 0.82 / 0.91 / 0.97. Open (T = 1): dec_b runs 48 whole-head threadgroups at 84 registers
  (1 per core, 2 waves): leads = a half-head threadgroup + last-arriving-threadgroup norm (atomic counter + device
  fence), or a 4-row ring conv state (pos % 4: the writer never touches the rows other threadgroups read) to fold
  dec_a into dec_b (one dispatch).

### 2026-12-18 00:07 - 00:28 · IQ4 17+ rows: steel tiles with a direct IQ4 B loader
- Before: 17+ rows went through dequant into an f16 scratch + the f16 GEMM: ours / MLX gate 32 / 128 / 512 rows 2.36 /
  1.28 / 0.96, z 2.37 / 1.25 / 0.97.
- New LkIq4LoaderB (BITS 44 in LkQLoaderSel): LkQ8LoaderB's tile / thread split; one byte = two codebook values via a
  256-entry half2 table in threadgroup memory placed right after the B tile (the kernel declares Bs 512 halves longer
  for BITS 44; the loader's constructor fills it, the K loop's first barrier publishes it); w = half(s * kv) in f32 =
  the dequant kernel's value (bit-identical weights). Instantiated as lk_iq4_gemm_{32x32, 64x32, 64x64, 128x64}
  (+ aligned twins via function constant 40). Settings f16.iq4_steel_max_rows (default 1024, 0 = old path),
  f16.iq4_big2_min_rows (512), f16.iq4_tile (race knob).
- L1 vs MLX after (default rule): gate 32 / 128 / 512 = 0.97 / 0.97 / 0.88-0.89; z 1.03 / 0.99 / 0.94-0.98.
- Tried and deleted: BK 64 tiles (z 32 rows 1.03 -> 1.12, 128 rows -> 1.02); a 16-float codebook table (one
  conflict-free lookup per value instead of one byte lookup per 2 values: 1.03 -> 1.07). Counters (new kernel-bench
  cases "gemm_iq4 q38 z M=32/128" + the f16 GEMM of the same shape): ALU limiter 72 % (f16 GEMM 87 %), compute
  occupancy 23 % vs 36 %: the decode adds ALU and registers. prof-lokinfer metal regs fails (air-tt) on kernels with
  function constants -> open item for the tool.
- Tile rule (race): 64x64 only when its grid has >= 256 tiles (z 6144 @ 128 rows = 192 tiles: 32x32 0.989 vs 64x64
  1.024), 128x64 from 512 rows (gate 512: 10.99 vs 11.13 ms).
- Open: z @ 32 rows 1.03 (decode-bound: one M tile, every weight decoded for 32 rows). Lead: apply the f32 scale after
  the MMA per 32-wide K block (weights = exact small integers in half, no per-weight multiply), which changes rounding
  (more accurate than f16 weights) -> needs its own reference in the test.

### 2026-12-18 00:30 - 00:51 · G 6 flash prefill: fragment loads by hand, pair-interleaved K
- Research (MLX steel attention source, ideas only): its D 256 kernel (bq 32, bk 16 on this chip, 8 simdgroups = 4
  row groups x 2 D halves, S partials exchanged through threadgroup memory, K stored transposed, Q in threadgroup
  memory, 1 threadgroup per core) is used only for long causal prefill; shorter rows go unfused. That is why we led at
  512 rows (0.84) and lost at 2048 (1.33): the same structure as ours.
- Tried and deleted: reversed threadgroup order (longest causal rows first: 1.33 -> 1.38); K tile stored transposed
  (scatter stores: 1.35 -> 1.40).
- prof-lokinfer lines + the disassembly: the P V loop spent ~10 integer instructions of address math per
  simdgroup_load (4 loads + 5 MMA per step); ~40 % of the kernel's 1067 instructions. Variant ML (fragments read by
  hand from one per-lane tile pointer, lane (fr, fc) = elements (fr, fc .. fc + 1)): 857 instructions, 104 -> 84
  registers; 512 / 2048 rows 0.84 / 1.32 -> 0.71 / 1.15. KP (K tile pair-interleaved: half2 = keys 2 p, 2 p + 1 at one
  dim, pair-row stride HD + 8 words = conflict-free; a K^T fragment = one 32-bit load): 0.70 / 1.135.
- The loop body (538 instructions per 16 keys, 64 MMA) still had: the ring modulo k0 % cap through a float-division
  sequence every block (ring or not; now incremental), 16-deep dependent S MMA chains (now even / odd dim chains), O
  rescale every block (now skipped when no row max of the simdgroup moved: alpha exactly 1, same values). kp 0.68 /
  1.094 (8.45 ms vs MLX 7.72). Default g4.pf6_ml = kp; Gemma's kernels unchanged (template flags).
- Counters at 2048 rows: ALU limiter 79 %, F32 50 -> 58 %, occupancy 16-18 % (576 threads per core = 2 threadgroups).

### 2026-12-18 00:51 - 00:57 · G 6 flash prefill: bk 32 kp kernel from 512 rows
- Tried and deleted: P4 (dims permuted inside the K / V tiles so one 128-bit load = four fragments): 759 instructions
  but 104 registers and scattered stores; 512 / 2048 rows 0.68 / 1.10 -> 0.73 / 1.14.
- bk 32 on the kp kernel (half the barriers and S exchanges per key; 25 KB threadgroup memory = 1 threadgroup per
  core, the occupancy MLX's kernel runs at; 97 registers): 2048 rows 8452 -> 7994 us (1.091 -> 1.035 vs MLX), 512
  596 -> 590; 32 / 64 / 128 rows ~tie -> new rule g4.pf6_bk32_min_rows 512 (bk 16 kp below).
- Seen in passing: 128 rows at position 1000 (a chunked prefill, not a forward-pass shape here) 1.26-1.35 vs MLX:
  96 threadgroups over 30 cores each walking 1128 keys; key splits would fix it if chunked prefill becomes a target.
- Open: 2048 rows 1.03.
- P4 retried with conflict-free strides (V rows 136 words = 8 mod 32, K pair rows 272 = 16 mod 32) and jj-outer loops:
  bk 16 still loses (512 rows 593 -> 650 us, 2048 7987 -> 8861); bk 32 spills 49 registers (1060 / 14676 us).
  Lesson: on this GPU 128-bit threadgroup fragment loads are slower than 32-bit ones even without bank conflicts;
  the instruction count was not the limiter. Deleted.

### 2026-12-18 00:57 - 01:15 · GDN decode (T 1): one dispatch on a ring conv state, coalesced state rows
- Ring conv state: the opt op's conv state is f16[4, C], input row q in slot q % 4. A T 1 step reads slots
  (pos - 3 .. pos - 1) % 4 and writes slot pos % 4, which no reader of the same step touches, so conv + norms + gates +
  recurrence + gated norm fit in one dispatch (lk_q38_gdn_dec_r: one threadgroup of 512 per value head) with no
  ordering between the value heads that share a key head. The basic graph views rows 0-2 of the same buffer.
- First race: ring 73.2 vs two fused dispatches 74.8 us (MLX ~69): almost nothing. 77 registers = 1 threadgroup per
  core, so I wrote a 4-threadgroups-per-head variant (256 threads, 16 state floats per lane, 49 registers, last
  arrival runs the head's gated norm): 79 us, worse. Occupancy was not the limiter.
- The arithmetic said so: 6 MB of state traffic in 75 us = ~85 GB/s. Each lane owned 8 consecutive float4 of a state
  row, so one load instruction touched 32 different cache lines. Interleaving the columns (lane l owns float4 i L + l)
  makes each instruction read whole runs.
- Measuring lesson: with CHAIN 16 the per-pair spread was 0.43-1.40 and the unchanged arm moved 75 -> 38 us between
  runs; CHAIN 48 (the model's 48 GDN layers) gave 9/10 quiet pairs. Race GDN decode at CHAIN 48.
- CHAIN 48, T 1 vs MLX: two fused dispatches 28.8 us 0.99; ring + coalesced 21.3 us 0.72 (~295 GB/s); quarter-head
  21.8 us 0.735 (deleted). Default q38.gdn_dec = ring; lk_q38_gdn_dec_a / _b deleted (a 3-row state at T 1 takes the
  4-dispatch path).

### 2026-12-18 01:14 - 01:25 · Why the attention loop is 1/3 integer adds: threadgroup offsets not folded
- The bk 32 kp loop: 290 iadd, 136 threadgroup_load, 128 simd_matrix_fmadd32 per 32 keys. Each fragment load was
  `iadd rX, base, uniform_const` then `threadgroup_load ..., rX, -8`.
- The ISA docs (reverse-engineered) say nothing on threadgroup load offsets, so I probed with compile-only kernels
  (xcrun metal + prof-lokinfer metal --metallib ... regs) and counted iadd / loads in the disassembly:
  - fully unrolled loops: loads take base register + immediate offset (in element units; 528 for 264 words of
    half2 seen), no iadd. Partially unrolled loops: runtime offsets, iadd per load (expected).
  - base = tile + lane term: folded (2 iadd for 64 loads). base = tile + lane term + simdgroup term (both runtime,
    32-bit arithmetic): NOT folded (77 iadd for 64 loads), also when the sum goes through simd_shuffle.
  - the same sum computed as one ushort, or as an OR of disjoint bit fields: folded (3 iadd).
  Rule: compute each per-lane threadgroup index as one 16-bit value (ushort) before adding it to the tile pointer;
  then every compile-time fragment offset rides in the load's immediate.
- Applied to lk_g4_attn_pf (ML / KP tile bases as one ushort each; bit-identical): bk 32 kp 1163 -> 1001
  instructions (iadd 290 -> 159, the rest is tile fill / global loads), bk 16 kp 825 -> 702. Race (8/8 quiet pairs,
  nominal pressure) ours / MLX: 2048 rows 7994 -> 7569 us = 1.035 -> 0.978 (flipped), 512 rows 590 -> 561 us =
  0.639; a hot run (pressure 2) at 32 / 64 / 128 rows read 0.39 / 0.58 / 0.71 (all below the earlier numbers).
- Survey with the same counting (other Qwen kernels): decode attention 102 iadd / 8 tg loads, GDN, IQ4 few-row and
  GEMV look normal; the steel GEMMs can't be disassembled yet (function-constant kernels fail in metal regs).
- Process lesson: this rule was already item 26 of how-to-port-transformer-model-details.md (2026-12-03, Llama). I
  re-derived it with probes because I skipped re-reading that doc before this kernel step. Item 26 now carries the
  "one ushort index" refinement.

### 2026-12-18 01:25 - 01:27 · IQ4 z @ 32 rows (1.03): not the decode, not occupancy
- Hypothesis: the 1 KB codebook table makes the tile ~6 KB of threadgroup memory = 5 threadgroups per core = 190
  slots for z's 192 tiles (2 in a second wave), MLX's ~5 KB tile fits 6. Timing-only hack (arithmetic nibbles, no
  table, wrong values, reverted): 1.037 vs 1.038 with the table (8/8 quiet). Neither the table's memory nor the
  decode cost is the difference. MLX: 303 us = 6.6 TFLOP/s (compute-bound, both).
- Parked until the full L1 sweep ranks every Qwen cell (the checklist: measure everything, then pick the order).

### 2026-12-18 01:27 - 01:50 · L1 sweep batches 1-2 + split-K at 128 rows
- Role x format list from the GGUF header (gate / up / down mostly q5k + q6k, qkv / z q5k + q6k, out q6k, k / v /
  alpha / beta q8_0, a few iq4 / q4k). Results: perf/l1/qwen38-mac-l1.jsonl (ab_gpu_time RESULTS=).
- Batch 1 (FFN, 20 cells) + batch 2 (qkv, z->out, attention q 12288; 30 cells), 6 pairs each, ~5 min per batch:
  every cell 0.78-0.97 except 128 rows: q5k z->out 1.071, qkv 1.049, gate->down 1.052, attention q 1.006; q6k
  1.058 / 1.034 / 0.953 (quiet 1.036) / 0.99; and q5k z->out 512 1.002.
- Research (MLX quantized.cpp qmm_splitk / dispatch_qmm_t, ideas only): at these shapes MLX splits K so its grid
  reaches ~512 threadgroups; ours ran 160-320 threadgroups of 64x64 on 30 cores.
- Arms at 128 rows: 32x32 tiles 1.058 (worse); f16.q8_splitk 384 / 768 with the plain loader 1.012-1.058 (better, not
  flipped). The split-K kernel lacked the steel tiles' subnormal decode (-2..-4 % at 128 rows): lk_q8_gemm_sk got an
  HD flag (_hd twins for q4k / q5k / q6k, bit-identical weights). With it, target 768: q5k z->out 0.954, qkv 0.962,
  gate->down 0.946; q6k 0.943 / 0.953 / 0.935 (all 6/6 quiet). 1152 / 1536: no better.
- Guard race of every other cell the 768 target splits: all faster (gate 128 0.974 -> 0.961 / 0.959 -> 0.951,
  attention q 128 1.006 -> 0.977 / 0.991 -> 0.967, z->out 512 1.002 -> 0.982 / 0.984 -> 0.968, gate->down 512 0.967
  -> 0.943 / 0.950 -> 0.931). Set in models/qwen38/runtime_options.json (mac-gpu), so other models keep their
  defaults; ab_gpu_time now loads it for MODEL=qwen38. Opt model test 5/5.

### 2026-12-18 01:50 - 02:06 · Sweep batch 3 (q8_0 / iq4 / q4k) + measuring small kernels
- Batch 3 (55 cells): q6k / q5k / q8_0 qo, q8_0 z->out, iq4 gate / z / gatedown, q4k gatedown / qkv all 0.79-0.99.
- IQ4 split-K (f16.iq4_splitk, the K-quant split kernel with the IQ4 table): z 32 rows 1.030 -> 1.054, gate 32 0.970
  -> 1.034, only z 128 0.991 -> 0.969 (inside the spread). Reverted. z 32 rows (the few-row -> steel edge, not a fixed
  sweep shape) parked after three tries (table, BK 64, split-K).
- Measuring lesson: decode cells with ~20 us kernels at CHAIN 1 (one link, one weight copy that stays in the 48 MB
  SLC) read q8_0 k 1.59 with pair spreads 0.93-1.88; at CHAIN 48 (the model's layer count, weights rotated through
  DRAM) 9/10 quiet pairs: ours 17.3 us vs MLX 33.0 = 0.52. Rule: tiny cells (< ~50 us) race at CHAIN 48, 10 pairs.
  iq4 z decode 1.023 -> 0.903 the same way.
- alpha (N 48 < K: links cannot chain, they repeat on one x): CHAIN 48 ours 8.4 us vs MLX 1.6 us per call (MLX runs
  the 48 independent GEMVs concurrently; 1.6 us for 250 KB is not one kernel's latency); 16 rows 0.33, 128 rows 1.37
  (10/10 quiet), 512 0.74, 2048 0.66. In the model only beta and alpha are independent (same x): next lever = one
  N 96 beta|alpha projection or computing both inside the GDN decode kernel.

### 2026-12-18 02:06 - 02:16 · LM head: subnormal-decode f32 GEMV
- q6k head 248320 x 5120 (CHAIN 4, 8 pairs) was 1.045: the head kept the plain f32-output GEMV, while every other
  q6k decode GEMV already used the subnormal decode (gate 1.02 -> 0.90 the day before). Added f32-output subnormal
  instantiations (lk_<q6k|q4k>_gemv_ks_<SG>x<R>s_f32, f16.qk_head_gemv "<SG>x<R>s").
- Arms: 4x4s 0.921, 8x2s 0.900, 4x2s 0.98, 8x1s 1.43, 2x4s noisy. Measuring gotcha: with a 1 GB weight the 2nd and
  3rd arms of one run drift up (1.1-1.4, few quiet pairs) while the 1st arm stays tight; race each candidate as the
  first arm (or in its own run). Picked 8x2s in models/qwen38/runtime_options.json; recorded 0.902 (8/8 quiet).
  Head tests 22 pass, opt model 5/5.

### 2026-12-18 02:17 - 02:26 · q8_0 alpha / beta at 128 rows: more K slices on 32x32 tiles
- alpha (N 48, K 5120) 128 rows was 1.365: f16.q8_splitk 768 gave 2 tiles of 64x64 x at most 8 slices = 16
  threadgroups. Research (MLX quantized.cpp qmm_splitk, ideas only): 32x32 tiles, split_k = 512 / tiles (64 here).
- New options f16.q8_splitk_smax (most slices, default 8) and f16.q8_splitk_small_n (N <= this splits on 32x32
  tiles). Arms (CHAIN 48, 10 pairs, each first in its run): smax 64 + small_n 64 = 0.804 (S 40, 320 threadgroups);
  smax 16 alone ~1.0, small_n alone ~0.92 (drifting run). Guard: q8_0 k 128 0.590 -> 0.552, alpha 512 0.741 ->
  0.607, alpha 2048 same. qwen38 runtime option; recorded alpha 128 / 512 / 2048 0.810 / 0.605 / 0.657, k 128 0.554.
- Tests: q80 1083 pass (new (128, 5120, 48) shape + a smax 64 path, S up to 48 on the 3072-K shape); opt model 5/5.
- Left on alpha: the decode cell (48 independent GEMVs on one x: MLX overlaps them, 1.6 vs 8.4 us). In the model
  only beta and alpha are independent; the lever there is computing beta / alpha inside the GDN decode kernel.

### 2026-12-18 02:27 - 02:39 · Independent GEMVs were serialized by their scratch: barrier fix
- alpha decode (CHAIN 48: 48 GEMVs on one x) 8.4 vs MLX 1.6 us per call (5.29). GEMV shape arms (4x1 / 2x4 / 4x2):
  no change, and per-call time did not fall with the chain (CHAIN 1 / 8 / 48: 18.2 / 10.2 / 8.4 us) while MLX's did
  (40.7 / 5.7 / 1.6): our independent dispatches were not overlapping.
- Cause: the q8-family GEMM ops declare a scratch f16[N, K] (the dequantized weight of the big-M path). Plan-memory
  frees a scratch right after its kernel, so the next op's scratch lands at the same arena offset; the hazard tracker
  counts scratch outs as writes -> write-after-write -> a barrier between every pair of independent GEMMs, even at
  M = 1 where the GEMV never touches the scratch. In the model this serializes the GDN qkv / z / beta / alpha GEMVs
  (same x) of every decode step, and attention q / k / v.
- Research: llama.cpp's Metal backend tracks per-op source / destination ranges the same way (barrier only on
  overlap); the gap was ours: declared-but-idle workspaces.
- Fix: KernelEntry::scratchIdle(args) (optional hook): true when the call leaves its scratch untouched; the hazard
  tracker then drops those outs. Registered for gemm[_add]_{q8,q4,q80,q40,q4k,q5k,q6k,iq4}_opt with M == 1 (always
  the GEMV: x, w, [res,] out only). Not for M > 1: the split-K path writes a shared partials buffer the tracker cannot
  see, which today is ordered only thanks to this same scratch overlap (kept on purpose).
- Check (gpu_counts over 16 independent GEMVs): barriers 0 (were 15). alpha decode 8.4 -> 2.9 us (5.29 -> 1.86);
  GEMV shapes under overlap: 4x1 1.76, 8x2 1.83, 8x1 1.86, 4x4 1.90 (no clear winner). Kernel tests 3456 + 1083 pass.
- Left: the synthetic 48-way overlap cell is still 1.8 (MLX's 64-thread qmv launches faster under heavy overlap);
  the model-level gain (4 GDN GEMVs + q / k / v overlapping per layer) shows at L2.

### 2026-12-18 03:06 - 03:26 · Re-record of stale cells, row-split GEMV (lost), q8_0 k 512 rows
- Full suite after the barrier change: 17646 passed (unit 95/95, lit OK); qwen38 model tests 7/7 (--run-long).
- New bench/external/l1_summary.py (latest default row per cell): it showed the split-K flips had been recorded only
  as option arms. Re-recorded with the defaults: q5k / q6k z->out 128 0.954 / 0.943, q5k gate->down 128 0.950, qkv
  128 0.962 / 0.949, q5k attention q 128 0.977, q5k z->out 512 0.982; q8_0 k 512 1.010 (tight, real), alpha decode 1.866.
- Row-split q80 GEMV (each simdgroup owns R rows over all of K, MLX's qmv shape; the template's unused RS flag):
  2x4r 2.28, 1x4r 2.28, 2x2r 2.09 vs the default 8x1 1.85 on the alpha decode cell. Reverted.
- q8_0 k 512 rows (N 1024, K 5120; MLX: 32x32 qmm, no K split): ours 64x64 x 5 slices 1.010. Arms: 32x32 tiles
  no split 1.21, 32x32 + split 1.20, no split 64x64 1.13, 4 slices 1.038, 2 slices 1.148, 10 slices 1.029, BK 64
  1.009, half dequant (+ new q80 _hd split-K twins) 1.026 (reverted). 5 slices is the sweet spot; next: counters.

### 2026-12-18 03:20 - 03:53 · Fused split-K reduce (lost), MLX quantized trace target, GDN + attention cells recorded
- Tooling: bench/external/mlx_matmul_loop.py takes an optional BITS (quantized_matmul, group 32), so
  `prof-lokinfer trace ext:mlx_matmul:512:1024:5120:8 -d mac-gpu -t gpu-counters --time-limit 2s` profiles MLX's
  quantized GEMM (affine_qmm_t ... bm_32_bn_32): ALU limiter 85 %, F32 71 %, buffer read 50 %, occupancy 28 %. Keep
  --time-limit at 2 s: the default 10 s produced a 3.4 GB counter export that never finished summarizing.
  Ours (saved .lkm, 64x64 + split-K): F32 72 %, ALU 75 %: the same efficiency class.
- Fused split-K reduce (the last-arriving slice of a tile sums the S partials in slice order: bit-identical, one
  dispatch, 30 bit-exact tests): q8_0 k 512 1.010 -> 1.074, q5k qkv 128 tie, q6k z->out 128 0.943 -> 0.954. The tail
  tile reduce by one threadgroup costs more than the separate all-core reduce. Deleted.
- q8_0 k 512 more arms: exact half dequant on 32x32 / 64x64 direct tiles 1.22 / 1.15. Still 1.010; research agent
  comparing MLX's 32x32 qmm_t with our 32x32 Q8 tile (ours 20 % slower at the same tile).
- Recorded (CHAIN 48 decode, 4 prefill; 6 pairs): GDN core T 1 / 16 / 128 / 512 / 2048: 0.718 / 0.704 / 0.888 /
  0.947 / 0.955. Attention decode 1@128 / 1024 / 4096 / 16384: 0.713 / 0.739 / 0.914 / 0.998 (thin); prefill 16 / 128
  / 512 / 2048 rows: 0.217 / 0.843 / 0.642 / 0.979.

### 2026-12-18 03:47 - 04:06 · B loader: a runtime guard serialized the weight loads behind the activation loads
- Research agent (source + offline disassembly of MLX's 8-bit 32x32 qmm_t vs our 32x32 Q8_0 tile, ideas only):
  same MMA loop, same tile layout, ours has fewer loop instructions; but our B loader's
  `if (ri + i * TROWS >= BN) continue;` (always false at 128 threads, not provable at compile time) makes a divergent
  region, so the compiler waits for the A loads + stores before issuing the B reads: two memory round trips per K
  step; MLX's guard is compile-time false and its loads issue back to back with one wait.
- Fix: `NROWS * TROWS > BN && ...` (same values). Raced per loader (specialize, never regress): Q8_0 k 512 1.010 ->
  1.003, our 32x32 tile 1.21 -> 1.11; IQ4 z 512 0.999 -> 0.980, z 128 0.989 -> 0.961, gate->down 128 0.991 -> 0.966;
  but the K-quant loader regressed q5k z->out 512 0.983 -> 1.026 / 1.008 (interleaved old / new A/B), so it keeps
  the runtime test; the 4-bit loader (other models, not raced) too; the Q8 loader only for its Q8_0 instantiation.
- Tried and deleted: fetch-first for Q8_0 (B bytes + scales into registers before the A loads, dequantize after;
  bit-exact): k 512 1.004 -> 1.056 (more registers).
- Recorded: q8_0 k 512 1.003 (still lost, by 0.3 %), iq4 z 512 0.980, z 128 0.960, gate->down 128 0.966.

### 2026-12-18 04:08 - 04:38 · Small ops: new L1 case, opt rmsnorm, fused head norm + RoPE
- New harness case q38s:OP (bench/external/ab_gpu_time.py make_q38_small): rms, qnr (q head norm + RoPE), knr,
  sigmul, silumul, kvw, emb; MLX = mlx-lm qwen3_5 / qwen3_next's ops (fast.rms_norm, fast.rope(dims 64), sigmoid
  gate, compiled swiglu, KVCache slice update with donation, QuantizedEmbedding). Rows <= 128 race at CHAIN 48.
- First sweep (old kernels): rms 1 / 16 / 128 rows 2.08 / 2.39 / 1.15; qnr 128-2048 2.5-2.6; knr 512 / 2048 2.0 / 2.8.
  Cause: the port's basic kernels: lk_q38_rmsnorm = one threadgroup of 256 threads per group with scalar loads and a
  second read of x (a 256-wide head got a whole threadgroup); rope_tab rotates all 128 pairs of a 256 head (96 are
  identity pairs of the partial-rotary table) as a second dispatch.
- Research: the usual norm design (vector loads, simd_sum, one float per simdgroup; MLX / llama.cpp, ideas only).
- New (q38.rmsnorm opt, default): lk_q38_rmsnorm_r<V> (layer width: V half4 per thread kept in registers, W / 4V
  threads, x read once) and lk_q38_rmsnorm_h256 (one simdgroup per head group, lane = dims 4l..4l+3 and +128, simd_sum
  only). New op rmsnorm_rope_q38_f16_gpu (opt graph's q / k): the h256 norm, rounded to f16, then the rotate-half
  RoPE in registers (pair j, j + 128 sits in one lane); inv = 0 pairs take c = 1, s = 0 without trig (= cos(0),
  sin(0)): bit-identical to rope_tab(rmsnorm_q38 opt) (test), within the norm's tolerance of the basic chain.
- Recorded: rms 1 / 16 / 128 / 512 / 2048: 0.655 / 0.671 / 0.474 / 0.548 / 0.563; qnr 0.511 / 0.235 / 0.404 / 0.571 /
  0.479; knr 0.485 / 0.334 / 0.353 / 0.478 / 0.589. Opt vs basic norm (same run): faster at every row count
  (2048: 109 vs 126 us); V 2 vs 4 mixed: V 4 kept. Model tests 7/7 (--run-long).

### 2026-12-18 04:39 - 04:51 · Small ops batch B: vectorized embedding, KV write, sigmoid_mul
- Batch B (old kernels) vs MLX: sigmul 0.92 / 0.52 / 0.81 / 1.05 / 0.67 (1 / 16 / 128 / 512 / 2048 rows), silumul
  0.87 / 0.77 / 0.79 / 0.93 / 0.98, kvw 1.48 / 0.99 / 0.97 / 0.86 / 1.45, emb 0.09 / 0.30 / 0.95 / 2.03 / 1.99.
- Cause (all three losers): one element per thread, scalar 2-byte loads / stores; the Q4_K gather also re-decoded the
  sub-block scale / offset (6-bit packed meta) for every value. Research: MLX's elementwise kernels give large arrays
  several elements per thread; llama.cpp's get_rows dequantizes a 16-value chunk per thread (ideas only).
- New, beside the old kernels (options, models/qwen38/runtime_options.json):
  - f16.qk_emb_v 8 -> lk_q4k_embedding8: 8 values per thread = one 32-bit nibble load + one (s, o) decode (8 values
    never cross a 32-value sub-block) + two half4 stores; same fma per value: bit-identical (test_embedding_qk ev).
  - f16.kv_write_v 8 -> lk_f16_kv_write8: one uint4 copy per thread for k and v (D % 8, 16-byte aligned offsets
    checked on the host, else the scalar kernel).
  - q38.sigmoid_mul_v 4 / 8 -> lk_q38_sigmoid_mul4 / 8: half4 math, same per-element formula (bit-identical test).
- Race (new arm first): emb 512 rows 82 -> 42 us, 2048 rows 198 -> 70 us; kvw 2048 rows 94 -> 52 us, 1 row tie
  (5.6 vs 5.3 us: 128 vs 1024 threads, both launch-bound); sigmul 512 rows v8 ~ties v1 (MLX itself swings 108-121 us
  at this size; v4 no better).
- 05:06: recorded with the defaults: emb 0.08 / 0.13 / 0.25 / 0.58 / 0.31; kvw 128 / 512 / 2048 0.71 / 0.63 / 0.69. But
  sigmul 1 row went 0.92 -> 1.52 (v 8 = 768 threads in 3 threadgroups for a launch-bound op). Width race (CHAIN 48,
  10 pairs): v 1 best at 1 / 16 / 128 rows (5.7 / 7.8 / 16.4 us vs v 8 8.8 / 8.2 / 18.4), v 8 best at 512 / 2048
  (68 / 229 vs 72 / 233). kvw: scalar better at 1 row (5.4 vs 5.6), tie at 16. Specialized by size in the run
  functions: sigmoid_mul vector from 2^20 elements, kv write from T * D >= 32768 (lesson: a vectorized elementwise
  kernel is not free at tiny sizes: fewer threadgroups = less latency hiding on a launch-bound op; race every size).

### 2026-12-18 05:10 - 05:11 · Decode attention at 16384 keys: split count
- Cell 1:16384 was 0.998 vs MLX (thin). Research: split-K decoding picks the split count to fill the GPU (FA2's
  num_splits heuristic: whole waves over the SMs; a 2026 paper on low-head-count decode: more splits -> lower latency).
  Ours ran a fixed 15 key splits per kv head (60 threadgroups on 30 cores, ~1092 keys each).
- Race (existing g4.dec_g6 option, first arm each): minimum 38 splits 236.9 us, 76 splits 250.6, cap 344 keys 247.3,
  cap 432 keys 236.8 / 237.4 (both arm orders, default 264.5), cap 544 258.5. Chosen: cap 432 keys per split
  (models/qwen38/runtime_options.json g4.dec_g6 "4,15,432"): only contexts > 6480 get more than 15 splits, so the
  recorded 128 / 1024 / 4096 cells keep their kernels. Recorded 0.893 (was 0.998).
- L1 now 152 / 154 won, geomean 0.772 (l1_summary). Open: q80:alpha decode 1.866 (48-way overlap cell), q80:k 512 rows
  1.003.

### 2026-12-18 05:15 - 05:42 · Alpha decode: command buffers, packed beta | alpha, small-N GEMV shape
- Cell q80:alpha 1 (N 48, K 5120; CHAIN 48 independent calls) 1.866: ours 2.9 us per call vs MLX 1.6. Counters (new
  SAVE_LKM hook in ab_gpu_time.py -> prof-lokinfer trace): ALU 20 %, buffer read 22 %, occupancy 13 % while active:
  neither bound. gpu_counts() around one call: 48 dispatches, 0 barriers, but 4 COMMITS: the early commit (2 kernels,
  growth 4) cut the chain into 4 command buffers and the GPU idled while the CPU encoded the next one.
  gpu.early_commit 0: 2.9 -> 1.9 us (kernels unchanged). The early commit is a wall-time feature (GPU starts while the
  CPU encodes); MLX evaluates a chain this size as one command buffer. Harness change: our arm runs with
  gpu.early_commit 0 for MODEL=qwen38 (docs/benchmarking.md; L1_EARLY_COMMIT=1 opts out); earlier records were taken
  with it on (pessimistic for us, kept). The early commit is judged at Level 2.
- Still 1.16 inside one command buffer: at 48 x 5120 the GEMV is dispatch-rate bound (~1.6 us per dispatch for MLX).
  Fewer dispatches: vLLM runs Qwen3.5's b and a as one in_proj_ba ([b, a], chunk(2)). New: the opt graph concatenates
  the beta and alpha q8_0 rows once in host memory (packed_ba; no re-fold) and runs one N 96 GEMM; gdn_core_opt
  accepts the packed f16[T, 2 HV] as both b and a (alpha bound HV halves in; prep kernel row stride bs; T = 1 kernel
  unchanged): bit-identical to separate b, a (test_gdn_core_opt_packed_ba).
- q80:ba (ours one N 96 GEMM vs MLX in_proj_b + in_proj_a), decode, one command buffer: 8x1 3.3 us, 4x2 / 2x4 2.9,
  4x4 2.8 (MLX 3.3-3.4); 4x4 vs 8x1 2.8 vs 3.3 in both arm orders. New option f16.q8_gemv_small "SGxR:MAXN" (plain
  GEMVs with N <= MAXN on their own shape); qwen38 "4x4:128" (4x2 on qo / zout was 2 % slower: big N keeps 8x1).
- Recorded q80:ba 1 / 16 / 128 / 512 / 2048: 0.846 / 0.137 / 0.362 / 0.927 / 0.672; q80:alpha retired (the model no
  longer runs it; l1_summary lists retired cases). L1: 153 / 154 won, geomean 0.762. Open: q80:k 512 rows 1.003.
- 05:54 correction: this M2 Max has 30 GPU cores (system_profiler: "Total Number of Cores: 30"), not 38; the entries above
  are fixed. Older diaries / impl notes (llama3 q8, f16 GEMV, prefill attention, research notes) also say 38: their
  measured choices stand, only the threadgroups-per-core arithmetic is off.

### 2026-12-18 05:55 - 06:12 · q8_0 k at 512 rows (1.003 recorded, 1.017-1.019 now): eight more structures, no flip
- Cell: M 512, N 1024, K 5120, CHAIN 8. Ours 64x64 tiles + split-K toward 768 threadgroups (S 6) ~658 us, MLX ~646.
- Lost or no change (each a first arm, both orders where close): split targets 384 / 512 / 1024 / 1536 (S 2 / 4 / 8 /
  10): 1.16 / 1.045 / 1.024 / 1.044; no split with 32x32 / 64x32 tiles 1.12 / 1.14; 128x64 / 128x32 tiles 1.02-1.03;
  hybrid row split (direct tiles + a split-K tail of 64 / 128 / 192 / 256 rows) 683 / 663 / 664 / 691 us; a
  double-buffered split-K loader 782 us; an aligned split-K twin (63 GPRs, 832-thread class) 658 us (no change);
  dequantize to f16 + the f16 GEMM 710 us. All code reverted.
- Probe: our f16 [N, K] GEMM (gemm_add_nk_opt_f16_gpu) at this shape, `prof-lokinfer run` per-op GPU time: 827 us
  per call. A wall-time probe (8 independent calls) had suggested ~600: wall over independent calls misleads, GPU time
  per op is the measure. The f16 path is no lever for q8_0.
- Research (agent, ideas only): MLX runs qmm_t 32x32 tiles, 512 threadgroups, no split-K, half output
  (github.com/ml-explore/mlx mlx/backend/metal/kernels/quantized.h, quantized.cpp); llama.cpp's kernel_mul_mm loads the
  next K block into registers before the barrier (ggml/src/ggml-metal/ggml-metal.metal); stream-K
  (arxiv.org/abs/2301.03598) needs a fixup the fused-reduce try above already priced (lost at 03:20).
- Status: 153 / 154 won; q80:k 512 is the only loser, at 1.7 %.

### 2026-12-18 06:12 - 06:42 · q8_0 k 512 flipped: the GEMMs were serialized by a shared scratch range
- Tool fix: ab_gpu_time.py SAVE_LKM now stores the arm's options in the .lkm (runtime_options metadata). Before, a
  saved split-K arm was profiled with default settings (the trace showed the unsplit 64x64 kernel, no reduce).
- Tool gap: `prof-lokinfer metal regs / lines` fail on kernels with function constants (applegpu-nt: "cannot lower
  module with unresolved function constants"). The pipeline script takes them as
  `libraries.specialized_functions: [{label, specialized_name, function, constant_values: [{value_type:
  "ConstantBool", value: {data: true}, id_type: "FunctionConstantIndex", id: {data: 40}}]}]` (key names read from the
  toolchain's parser errors), but this toolchain then fails ("cannot find private metadata") even for plain kernels.
  Workaround used: a scratch copy of the source with the constant hard-wired, compiled with -gline-tables-only.
- Disassembly, 32x32 K loop: ours 92 instructions per iteration, MLX's 32x32 qmm_t 109 (both 16 simdgroup MMAs, 24
  threadgroup loads, 2 barriers). Ours is leaner per iteration yet 12 % slower at the same grid: the gap is outside the
  loop.
- Cause: gpu_counts() over one call of the cell (8 independent GEMMs on one x): 8 dispatches, 7 BARRIERS (split-K: 16 /
  15). Every q8-family GEMM op declares an f16 scratch [N, K] (the dequantize + f16 GEMM path); all of them are one
  arena range, so the hazard tracker saw a write-after-write on every op and serialized the GEMMs. MLX runs
  independent kernels concurrently, filling each kernel's partial last wave.
- Fix (options, default off): f16.q8_overlap = scratchIdleQ8: a call that takes a direct path (few rows / tensor /
  steel tile, M <= f16.q8_direct_max_rows) without a K split declares the scratch idle. Split-K calls stay busy (their
  shared partial buffer is ordered by that conflict). f16.q8_splitk_direct "MAXN:MINROWS": N <= MAXN at M >= MINROWS
  never splits K (q8SkSlices, one function for the encoder and the predicate). qwen38: "1024:512".
- Race (new arm first, same run): q80:k 512 1.018 -> 0.973 (628.9 vs MLX 646.2 us); 2048 ours 2590 -> 2493 us
  (ratio 0.878 -> 0.901, MLX moved; recorded 0.951); q80:ba 512 0.960 -> 0.733, 16 0.167 -> 0.123; k 16 0.457 ->
  0.458, k 128 0.566 -> 0.549, ba 128 0.363 -> 0.362, ba 2048 0.672 -> 0.670.
- Also tried, no gain (deleted): half(q) * half(d) dequant in the split-K loader (bit-identical): 657.6 -> 656.1 us; split-K on 32x32 tiles (S 2): 1.20. Our f16 [N, K] GEMM at this shape: 827 us GPU (a wall-time probe of
  independent calls had suggested ~600).
- Tests: test_overlap_mixed_paths_q80 (split-K, direct, few rows, dequant path and a dependent link in one graph:
  bit-identical with overlap on / off), a new GEMMS variant.
- 06:49-06:51 recorded with the model's defaults (both options on): q80:k 512 / 2048 / 16: 0.973 / 0.957 / 0.458;
  q80:ba 512 / 2048 / 16: 0.741 / 0.674 / 0.133. k 2048 and ba 2048 re-recorded 0.006 / 0.002 above their old values:
  the same-race A/B had ours 2590 -> 2493 us at k 2048, MLX moved between runs (2547-2950 us); kept as recorded.
  q8-family test files: 3860 passed (q8 / q4 / q40 / qk / qwen38) + q80 1199. L1: 154 / 154 won, geomean 0.757,
  max 0.990 (l1_summary). Next: Level 2 (bench/models/bench_qwen38.py vs the recorded fastest reference per case).

## 2026-12-18 06:52 · L2 research (forward pass), before the first L2 record
Research agent (llama.cpp b13039 checkout src/models/qwen35.cpp, delta-net-base.cpp, ggml-metal fusion table and
gated_delta_net.metal; mlx-lm 0.32.2 kernels/gated_delta.py, models/qwen3_5; MLX core gated_delta_update). Ideas only.
- References: both run the GDN recurrence token-sequentially for prefill and decode on Metal (llama.cpp: one value row
  per simdgroup, two simd_sum per token; mlx-lm: 8 rows per simdgroup, 4 lanes per row, mlx-lm#1559 ~1.9x per layer).
  MLX core has a chunk-parallel kernel (ml-explore/mlx#4020, C = 8 on M1 / M2; #5074 cheaper inverse) that mlx-lm does
  not call. llama.cpp Metal fuses RMS_NORM+MUL(+ADD), RMS_NORM+SCALE (q / k L2 norm), ADD chains, SSM_CONV+SILU,
  GDN+CPY (state into the cache); runs ops concurrently with range-tracked barriers + a reorder pass; llama-bench
  n_ubatch 512 (a 2048 prefill = 4 ubatches).
- Ranked levers for us: (1) chunk-parallel GDN prefill on simdgroup matrices (CUDA ggml-org/llama.cpp#34615 1.65x per
  op); (2) GDN prologue (q / k norm, gate softplus, sigmoid beta) inside the recurrence (llama.cpp#33868, CUDA +3.3 %
  decode); (3) conv state concat + conv + SiLU fused, in place (#34386); (4) state written straight to the cache
  (#25788); (5) barrier-minimal concurrent dispatch, independent projections adjacent (#15929 +10-17 % TG, #19555 +11 %
  qwen3next); (6) gated norm and attention output gate fusions (#34808, #16143, #28948 +4-5 % TG qwen35 27B);
  (7) chunked commits for decode (#32947: flat on a 27B); (8) projections merged at load (#31532); (9) residual in the
  GEMM epilogue (#29869); (10) residency sets.
- Note: compare prefill with llama.cpp's recorded setting (bench_qwen38_baselines.py) when reading the gap.

## 2026-12-18 07:00 · L2 first measurement and decode diagnosis
- First L2 measurement (bench/models/bench_qwen38.py, model defaults; not recorded), ours vs the fastest recorded
  reference: prefill 16 / 128 / 512 / 2048: 171.6 / 915.2 / 3409.7 / 13574.3 ms vs MLX 261.2 / llama.cpp 1209.0 /
  4852.0 / 19814.4 (0.66 / 0.76 / 0.70 / 0.69); decode C=128 / 1024 / 4096 / 16384: 100.8 / 98.0 / 97.1 / 90.0 ms vs
  MLX 72.4 / 67.3 / 68.1 / 71.0 (1.39 / 1.46 / 1.42 / 1.27): every decode case lost although every decode kernel wins.
- New tool bench/models/prof_qwen38_decode.py (overhead.measure + gpu_counts + profile level 1, host and GPU side).
  decode C=1024: e2e 90.9 ms, command buffers busy 55.0 ms, 6 buffers, 27.5 ms of gaps BETWEEN buffers; the host
  encodes all 803 dispatches in 1.8 ms and then only waits. Kernels sum 58.9 ms (q5k GEMV 36 %, q6k 30 %, q5k + add
  12 %, LM head 4.7 %, GDN core 2 %).
- gpu.early_commit 0 (one command buffer per step): decode C=1024 e2e 92.5 -> 55.8 ms, gaps 0 (MLX 67.3: 0.83). Each
  extra command buffer cost ~5 ms of GPU idle on this 20 GB working set. Prefill check running before it becomes the
  qwen38 default.
- 07:10-07:30 the bench (timeit) gave decode C=1024 88.6 ms with gpu.early_commit 0, the tool 55.8 ms for the same
  call. Not the protocol: within one process the same call ran 56 ms for 15 calls, then ~78-82 ms for the next 30
  (GPU busy time itself 79 ms), then 55-58 ms again for 60 calls (die 61-65 C, thermal pressure 0). Slow phases of
  tens of calls come and go; heat and thermal pressure do not track them. A per-call vm_stat probe (subprocess each
  call) made calls take seconds: removed. Dropping the memory-mapped host weights after the build
  (bench_qwen38.py --drop-host; the graph holds the GPU copies) helped the bench (88.7 -> 80.5 ms) but is not the cause.
- Consequence: single-engine timings minutes apart do not compare engines here. New bench/l2/qwen38_fwd.py: balanced
  rounds ours / MLX / MLX / ours, one process per engine (both 20 GB models cannot share 32 GB), median per case.

## 2026-12-18 07:50-09:20 · decode C=16384: the slow phase was not the prefill
- Balanced round 07:30-07:44 (gpu.early_commit 0): decode C=128 0.718 vs MLX, decode C=16384 1.279 (ours 93.1 / 88.7 ms).
- prof_qwen38_decode.py gained --settle S (idle after the untimed prefill) and --series-only (per-call series right
  after the prefill). decode C=16384 straight after its 16K-token prefill: 59-60 ms from call 1 (GPU 58.5-60 ms),
  with or without a 12 s settle. So the ~90 ms bench phases are not a post-prefill effect: the steady-state step is
  ~60 ms vs MLX 71.
- At 08:05 the machine had 18.6 GB of swap in use (20 GB swap file) with the 20 GB model loaded: the drifting slow
  phases (GPU busy time itself +40 %) match pages of other processes being paged against our working set. After a
  reboot (09:15) swap was 0. Rule for this model: check `sysctl vm.swapusage` before every L2 measurement and do not
  record while swap is in use.
- Gotcha after a reboot: the agent shell lost /opt/homebrew/bin from PATH, so the editable install's rebuild hook
  failed (`cmake` not found) and every bench process died silently in the L2 harness. Prefix PATH.

## 2026-12-18 09:35-09:52 · decode: the GPU clock, not the kernels, sets the sustained step time
- Balanced round 09:16-09:31 (gpu.early_commit 0, MLX also slowed by post-reboot background services): decode C=1024
  ours 73.9 / MLX 96.8 = **0.763**, decode C=16384 ours 88.9 / MLX 81.9 = **1.085** (not recorded).
- Load spike (the user's desktop froze during a run): memory sampler (vm_stat every 2 s) showed the 20 GB weight copies
  packed by the memory compressor (18 GB compressed, swap growing, pressure "warn") before the build wired them.
  Fix: host-allocated GPU buffers are committed + requested resident every 1 GB as they are created
  (gpu.resident_chunk_mb, environment only, default 1024): peak compressed 18 -> 6.3 GB, pressure stays normal, swap
  flat. Steady state: 23.7 GB wired.
- Back-to-back decode calls (prof_qwen38_decode.py --quiet): C=1024 56 ms for ~20 calls, then 80-90 ms; C=16384 60 ->
  93 ms. 2 ms idle between calls changes nothing. The earlier "fast" series read SMC sensors every 5 calls (die_max
  65 ms + pressure 14 ms = ~21 % idle), which alone kept it fast.
- powermetrics (gpu_power, 250 ms) during the series: the first ~1 s at 1398 MHz (26-35 W GPU), then the clock falls
  to ~680 MHz at ~13 W and stays there. MLX's decode does the same (1100-1300 MHz while warming, then 780-860 MHz at
  ~13 W; MLX decode C=1024 87 ms at 09:50 vs 67.3 recorded). On AC power, low power mode off, die 57-69 C: a sustained
  GPU power / DVFS cap, not heat or memory.
- Consequence: under the cap the step time is set by energy per token, not by peak-clock speed. Our L1 races run short
  bursts at full clock; ALU-heavy dequant GEMVs that are DRAM-bound at 1398 MHz become ALU-bound at ~700 MHz (our
  clock under the cap is ~15 % lower than MLX's at the same ~13 W, i.e. more energy per unit of work). Next lever:
  energy per token of the decode GEMVs (q5k 34 %, q6k 28 % of decode GPU time), measured per kernel with power capture.

## 2026-12-18 10:00 · research: ALU per weight in K-quant GEMVs (for the capped clock)
- Apple GPU throughput costs (philipturner/metal-benchmarks): FFMA16/32, IADD, AND/OR, CMPSEL ~1 cycle; LSHIFT 4,
  RSHIFT ~8, BITEXTRACT 4, int->float CONVERT ~4, IMUL 4. Shifts and converts, not instruction count, set the cost.
- llama.cpp Metal Q5_K GEMV (mul_mv.metal): 1 row per simdgroup (PR #20399 lowered 2 -> 1 for a register spill, +7-11 %),
  nibbles masked in place (0x0F / 0xF0, the 1/16 folded per partial sum), 5th bit as a select-add (shift-free),
  sum(y) per sub-block for the min term: ~9 cycles per weight. Q6_K: shift + OR + add -32 + convert + 2 AND per weight,
  ~13 cycles. Its few-row MMA kernel converts with the 0x6400 / -1024 half magic number (exact, no convert op).
- Transferable lossless tricks, ranked: magic-number OR + subtract instead of int->float converts; masks in place with
  the power-of-two factors folded into the per-sub-block scale; Q6_K -32 folded into a sum(x) term; 5th / 6th bits
  assembled on 32-bit words (1 shift per 4 weights) or repacked at load so no shift is left; sum(x) shared across rows.
  int8 activations (CUDA mmvq dp4a) are lossy: out.
- Sustained decode power: llama.cpp #22745 (M4 Max ~37 W GPU, GPU P-state drops under sustained load, closed stale);
  no MLX issue. Nothing authoritative on the cap.
- Ours already: Q5_K / Q6_K HX paths decode nibbles and high bits as f16 subnormals read by f32 fmas (no shifts, no
  integer converts). Next: counters at the capped clock to see whether q5k / q6k are ALU- or latency-bound there.

## 2026-12-18 10:15-10:45 · decode under the cap: rounds, counters, 8-row GEMVs
- gpu.early_commit 0 made the qwen38 default (runtime_options.json, measured _why_).
- Balanced round (default options, MLX alongside): decode C=4096 0.852, C=16384 1.015 (ours 92.6 / 76.0, MLX 79.2 /
  86.9: +-10 % between runs of one engine; MLX's C=16384 often measures faster than its C=4096 in the same process).
- bench/l2/qwen38_fwd.py --record: records both engines' medians of the same session (a reference row from another
  day / clock state is not comparable).
- prof-lokinfer counters 'gemm_q5k q38 gate M=1 [5120x17408]': GPU performance state "Minimum" for the whole run;
  ALU limiter 93 %, buffer read limiter 40 %, F32 utilization 38 %: at the low clock the decode GEMV is ALU-bound
  and most ALU work is not the dot-product fmas. prof-lokinfer lines lk_q5k_gemv_ks_4x4s (426 instructions): fmas 34 %
  (half of them the 5th bits: 16 fmas per 16 values next to 16 for the nibbles), 5th-bit masks 11 %, per-step x
  pre-scale + addressing ~15 % shared by only 4 rows.
- 8-row variants added (lk_q5k / lk_q6k_gemv_ks_4x8s, 2x8s): 728 instructions per 128 values per step vs 426 per 64
  (-15 % per value), 97 GPRs (512 threads) vs 57 (832), no spills. Raced at L2 under the cap (A B C C B A).
- Next idea if it helps only a bit: fold the 5th bit into the nibble before the fma (one fma per value instead of
  two) via a load-time repack of the 5th-bit plane so no shift is needed.

## 2026-12-18 19:25-20:17 · steady-state racing; 4x8s adopted; SwiGLU GEMV fusion lost (deleted)
- Racing method for decode under the cap: prof_qwen38_decode.py --series 150 --tail 100 (median of the last 100
  back-to-back calls = the capped steady state; a 60-call median straddles the clock drop and swung 60 <-> 78 ms for
  one arm). Balanced A B C C B A, one process per arm (~30 s each at C=1024).
- 8-row GEMVs: C=1024 81.7 / 80.5 / 79.4 ms (4x4s / q5k 4x8s / q5k + q6k 4x8s), C=16384 94.6 / 93.7 / 93.5:
  f16.q5k_gemv = f16.q6k_gemv = 4x8s for qwen38 (2x8s variants deleted, never raced).
- Gate / up GEMVs + silu_mul as one SwiGLU GEMV over packed [gate ; up] (44 of 64 layers share a K-quant format):
  gemm_swiglu_{q4k,q5k,q6k} on the existing pre-normalized path, tests passed, golden passed. Raced twice
  (A B C C B A x2): unfused 79.1, fused 4x4s twin 79.5, fused 4x8s twin (118 GPRs, 384 threads) 80.8 ms. No gain:
  the two GEMVs already overlap (independent, no barrier) and silu_mul is 0.4 ms per token. Deleted (op, option,
  wiring). The rmsnorm fusion was not tried: Qwen3.8's norm gains are f32 and none of the 128 is f16-exact (the
  fused op takes an f16 gain: lossy). Sources: llama.cpp #16715 (CUDA GLU-fused GEMV +5 % tg), ds4 PR 15 (Metal
  gate+up pairing slower).

### 2026-12-18 20:20-20:28: 8-row GEMVs lose at L1, reverted

- L1 guard race of the 12 q5k / q6k M = 1 cells with 4x8s (CHAIN 48, normal full clock): every q5k cell and most
  q6k cells got worse, q5k:gate 0.920 -> 1.001 (a loser). Same-session A B B A: q5k:gate 4x4s 169.5 / 170.2 us,
  4x8s 185.6 / 186.3 (MLX 185); q5k:qo 127.8 / 127.6 vs 141.7 / 142.0. At full clock the GEMV is not ALU-bound and
  4x8s halves the threads per row (16 instead of 32): less latency hiding.
- 8x8s (8 rows, 8 simdgroups splitting K = 32 threads per row): q5k:gate 212.6 us (1.148), qo 161 us (1.09): worse
  still (register pressure: llama.cpp fixed a Q5_K GEMV register spill in #20399; its Q5_K / Q6_K GEMVs keep 2
  rows per simdgroup).
- Reverted: f16.q5k_gemv / f16.q6k_gemv back to the default 4x4s, 4x8s / 8x8s deleted. The capped-clock gain
  (1-3 % at L2) does not pay for a 9 % L1 loss at full clock; never regress a recorded cell.

### 2026-12-18 20:25-20:46: sustained-state L2 decode; one-butterfly attention scores (lost)

- Both engines' timeit (bench_qwen3asr_baselines / bench_qwen38_baselines) warmed 1 s and timed <= 2 s: exactly the
  window where the GPU clock drops (~1 s into sustained work), so decode C=16384 swung +-10 % per run and ours / MLX
  read 1.015 in one round. New LOKINFER_BENCH_WARM_S (default 1.0, both timers): 6 s of back-to-back calls first.
  Pilot round (ours / MLX / MLX / ours): decode C=1024 ours 79.9 / 81.5, MLX 112.8 / 107.9 ms = 0.732; C=16384 ours
  91.7 / 88.7, MLX 115.0 / 111.7 = 0.796 (+-2 % within an engine). MLX loses more than we do once the clock drops.
- Decode attention at 16384 keys scales with the clock (3.8 ms full clock -> 6.67 ms capped over 16 layers): issue
  bound. Tried scoring all GS x UN (3 x 4) partial dots with one transposing butterfly (send half, keep half per xor
  step, then read each score back from its lane) instead of one vector simd_sum per key: 1075 vs 887 instructions,
  115 vs 110 GPRs, no spills, q38a 1:16384 237 -> 503-533 us (gs2 variant 322 us). The shuffle chain is dependent
  and the native simd_sum is cheaper. Deleted. (Search: no published multi-value warp reduce beats per-value
  reductions; MLX issue 3837 reports its vector SDPA at ~25 % of bandwidth for this hd 256 / 4 kv-head shape.)

### 2026-12-18 20:47-21:15: L2 recorded, 8 / 8

- bench/l2/qwen38_fwd.py --record, LOKINFER_BENCH_WARM_S=6, one round (ours / ref / ref / ours), both engines in the
  session. vs MLX: prefill 16 181.8 / 216.9 ms (0.838), decode C=128 79.7 / 99.6 (0.800), C=1024 81.3 / 99.4
  (0.818), C=4096 85.1 / 100.5 (0.847), C=16384 89.7 / 112.1 (0.800). vs llama.cpp: prefill 128 871.0 / 1197.1
  (0.728), 512 3345.4 / 4795.0 (0.698), 2048 13152.6 / 19450.0 (0.676). perf/summary.json: won 8 / 8.
- The MLX arms spread more than ours (decode C=128 93.7 / 105.5 ms vs 77.5 / 81.8).

### 2026-12-18 21:20-22:00: Q5_K 5th bits merged into the nibble halves ("p" order)

- Research (agent reading llama.cpp mul_mv.metal Q5_K / Q6_K, MLX quantized.h qmv bits 5 / 6, the metal-benchmarks
  throughput tables and the applegpu ISA notes): both references accumulate in f32 and pay an int -> float convert per
  weight (llama.cpp Q5_K ~6 ALU ops per weight, MLX ~4.5); FFMA16 and FFMA32 issue at the same rate on M1 / M2;
  the integer add takes a free left shift of 1..4 (applegpu `iadd ... lsl n`).
- Our GEMV paid one fma for the nibble and one for the 5th bit per weight. New plane order: per 16 values the two
  5th-bit bytes hold values {0, 2, 8, 10, 1, 3, 9, 11} / {4, 6, 12, 14, 5, 7, 13, 15}, so each bit sits in its nibble's
  half at a position one shifted add moves right above the nibble (lk_q5p_merge): the 5-bit q is one exact f16
  subnormal, one fma per weight. Disassembly: 48 `iadd ... lsl` and no separate shifts; 426 -> 394 instructions,
  57 -> 59 GPRs (832 threads either way).
- Prototype race (GEMV only, sustained decode, last 100 of 150 calls): C=1024 A B B A 81.2 / 80.4 / 81.0 / 82.8 ms
  (-1.6 %), C=16384 B A A B 87.3 / 89.2 / 89.4 / 87.4 (-2.2 %).
- Tried for every consumer (one weight copy, fold v3): GEMV (merged + the mask path with permuted x), few-row and
  steel loaders (merged halves; the plain path via lk_q5p_bit), the value / dequant kernels, models/llama3/gguf.py
  Q5P_VAL, the Swift comparison bench. Tests: qk + qwen38 kernels 1536 passed; refold + tests/models/test_qwen38.py
  --run-slow 7 passed (golden tokens).
- L1 guard race of the 30 q5k cells with the p order: every M = 1 cell faster (gate 0.920 -> 0.904, qkv 0.957 ->
  0.902, qo 0.906 -> 0.861, zout 0.943 -> 0.855), but cross-session drift was +-13-29 % on both engines for the first
  cells, so the 16 / 128-row cells were re-raced against the old layout in one session (HEAD kernels in a second
  metallib + plain-order planes): qo / zout 16 rows 375 vs 366.5 us (+2.3 %), gate 16 +0.5 %, 128 rows +0.4 %. The
  few-row kernel's merged decode waits on the 5th-bit load before converting (the old one added the bits after the
  nibble floats), and lk_q5k_gemm_fr_2x2_hd went 72 -> 74 GPRs; the fma-per-bit loader on the p order was no better
  (78 GPRs). A shared layout that slows the 16-row kernels breaks "never regress": the p order was reverted (fold v2
  kept).
- Same trick without a layout change (GEMV only): per uint of 8 nibbles, wa = 5th-bit byte * 0x1001 puts bit t in the
  low half and bit 4 + t in the high half, wb = wa << 4; then A {0, 4} = wa bit 0 << 4, C {2, 6} = wa bit 2 << 2,
  B {1, 5} = wb bit 5 << 3, D {3, 7} = wb bit 7 << 1 (all free shifts). lk_q5k_gemv_ks_4x4s 57 -> 49 GPRs, 426 -> 418
  instructions, 832 -> 1024 threads per threadgroup. Racing against HEAD in sustained decode (thermal pressure 2 at
  22:38: arms swing 80 <-> 88 ms; re-racing in alternation).
- Result (no layout change, fold v2): sustained decode C=1024 old 79.7 / 88.5 / 90.3 / 84.9 / 81.8 vs new 81.8 / 83.6 /
  80.3 / 80.8 / 82.1 ms (median 84.9 -> 81.8); C=16384 108.4 / 103.7 vs 93.7 / 97.1 (thermal pressure 2, both arms in
  alternation). L1 guard of the 6 q5k M = 1 cells in one session, O N N O: gate 194.6 / 182.6 / 179.2 / 180.8 us
  (0.941 -> 0.907), gatedown 357.7 / 350.1 / 348.1 / 349.9, nk12288_5120 / qkv / qo / zout equal within 1 %. No cell
  worse: kept. Tests: qk + qwen38 kernels 1536 passed.

### 2026-12-18 22:58-23:37 · Q6_K GEMV: 2-bit highs merged into the f16 subnormal halves
- Research: llama.cpp's Q6_K mul_mv masks the high bits (kmask) and converts each field on its own; the planar Q6_K
  layout lets the Q5_K trick apply with no layout change: hw = the two high bytes zero-extended into the halves, then
  A {0, 4} field 0 << 4, C {2, 6} field 2 in place, B {1, 5} field 1 << 6 (hw << 4 shared + a free << 2), D {3, 7}
  field 3 << 2 (lk_q6k_sn_acc8; largest pattern 16 x 63 = 1008 < 1024, exact). One fma per weight (was 2).
- lk_q6k_gemv_ks_4x4s 56 -> 48 GPRs, 422 -> 390 instructions (896 -> 1024 threads); _swiglu 84 -> 78 GPRs, 743 -> 695.
- L1 guard (q6k M = 1 cells, one session, O N N O): every cell equal within 0.5 % (full clock: memory-bound), e.g. gate
  197.0 / 197.4 / 198.1 / 197.8 us, qo 147.2 / 147.1 / ... .
- Sustained decode C=1024 (thermal pressure 0 -> 1), O N N O O N N O: 77.5 / 78.1 / 78.8 / 80.7 / 81.3 / 80.4 / 80.6 /
  81.9 ms: N -0.9 % per ABBA pair. An earlier round under thermal pressure 2 drifted 83 -> 118 ms (void). Kept.
- Tests: qk + qwen38 kernels 1536 passed; tests/models/test_qwen38.py --run-slow 7 passed (golden tokens).
- Tried: per-row 32-bit plane offsets hoisted out of the K loop (Q5_K / Q6_K HX GEMVs): the 21 `imadd` per step stayed
  (8 are the 16-bit byte x 0x1001, the rest meta indexing), GPRs 49 -> 55 (swiglu 83 -> 99). Reverted untested.
- Q5_K merge, second form (2026-12-18 23:45-00:12): the disassembly showed LLVM rewriting `(wb & m) << 3 / << 1` of the
  B / D patterns (16 x pattern, bits 7 / 5 above wa) as standalone shift adds (4 per uint, 32 per loop step). New
  form: every pattern = nibble pair moved down (u >> 4 t) + wa bit t moved up to bit 4 (lsl 4 / 3 / 2 / 1, all fused
  into the add), both chains in 2^-24 units, dh = (lo + hi) x 16. 418 -> 406 instructions (standalone shifts 2, fused
  33), swiglu 751 -> 727. L1 guard (6 q5k M = 1 cells, O N N O) equal within noise (qkv 102.8 / 102.8 / 102.8 / 102.3
  us); decode C=1024 ABBA pairs 81.0 -> 80.9 and 87.6 -> 86.9 ms (heat drift 77 -> 88 within the round). Kept: fewer
  instructions, no cell worse. Tests: kernels 1536 passed, test_qwen38 --run-slow 7 passed.
- The same rewrite for Q6_K stayed at 390 instructions (LLVM shares one hw << 2 for B and D): dropped.

### 2026-12-19 00:12-00:33 · prefill: the bit merge in the few-row and tiled loaders
- Per-op profile prefill 16 (190 ms): q5k GEMMs 75 ms (39 %), q6k 58 ms (30 %), q5k add 26 ms, iq4 10 ms; the 16-row
  GEMMs cost ~2.8x their decode time (the few-row loader spends one fma per 5th bit / high field).
- Few-row loader (lk_q8_gemm_fr HD), no layout change: lk_q5k_sn_pat / lk_q6k_sn_pat (the GEMV patterns) give the exact
  integer q per value, then the same float formula and one rounding to half (bit-identical weights). Q6_K: 86 -> 73
  GPRs (576 -> 640 threads), 449 -> 441 instructions; 16-row L1 (O N N O): gate 453.2 -> 441.2 us, gatedown 972 ->
  939, nk12288_5120 331.5 -> 323.7, qkv 272 -> 266, qo 393 -> 372, zout 391 -> 372 (-2.5 .. -4.9 %). Q5_K: 72 -> 75
  GPRs, qo 366 -> 372 / zout 366 -> 373 (+1.7 %), others equal: Q5_K keeps its fma per bit in this loader.
- Tiled B loader (128+ rows, LkQ8LoaderB QK HD): Q5_K / Q6_K patterns merged the same way (Q5_K all four in 2^-24
  units, scaled by s24). 128-row L1 (12 cells, O N N O): all within +-0.5 % (MMA-bound there; e.g. q5k:zout 2123.6 /
  2118.2 / 2118.6 / 2123.8 us); guard of the cells nearest 1 at 512 rows: q5k:qo 8617 / 8226 / 8292 / 8347, q5k:zout
  8337 / 8231 / 8241 / 8271, q6k:zout / qo equal: kept (fewer instructions, no cell worse). Tests: kernels 1536
  passed, test_qwen38 --run-slow 7 passed.
- Tried: half x / w fragments (simdgroup_matrix<half>) with the float accumulator in the few-row kernel: identical
  registers and instructions (the compiler already feeds the MMA from 16-bit registers; mixed sources are native,
  simd_matrix_fmadd32 on half registers). Reverted.
- Diagnosis (new bench case `gemm_q5k q38 o M=16 [6144x5120]`, prof-lokinfer counters): the few-row kernel is
  ALU-bound (ALU limiter 81 %, F32 utilization 61 %, buffer read 40 %, occupancy 19 %). `lines`: the MMA 44
  instructions, the dequant fma with its free half output 42, one fmul per value 32 (the subnormal patterns scaled
  back to integers by 2^24 / 2^20), the 5th-bit fmas 33.
- Folded the unit into the scale: fma(s x 2^24 | 2^20, q x 2^-24 | 2^-20, -o) is the same exact product and one
  rounding (bit-identical weights); Q6_K s6 (q - 32) = fma(s6 / u, q u, -32 s6) (exact -32 s6, one rounding: also
  bit-identical); the Q5_K 5th bits are added in each component's unit (constants 16 / 128 / 4 / 32 / 1 / 8 / 0.25 / 2).
  Instructions: q5k 430 -> 402, q6k 441 -> 383, q4k 372 -> 344. 16-row L1 (O N N O, one session): q6k gate 442 ->
  415 us (0.820 -> 0.768), qo 373 -> 347, zout 371 -> 346 (-7 %); q5k gate 443 -> 430, gatedown 932 -> 914,
  nk12288_5120 324 -> 316, qkv 266 -> 259, qo / zout -0.5 %; q4k gatedown 855 -> 823, qkv 260.5 -> 249.7 (-4 %).
  Tests: kernels 1536 passed, test_qwen38 --run-slow 7 passed. L1 154 / 154 (geomean 0.753).
- Q5_K bit merge in the few-row loader again, now on top of the unit fold (patterns all in 2^-24 units, su = 2^24):
  73 -> 71 GPRs (640 -> 704 threads), 402 -> 396 instructions (swiglu / 4x2 634 -> 620 / 611 -> 597). 16-row L1:
  gate 430.2 -> 424, gatedown 915 -> 896, nk12288_5120 316 -> 311, qkv 259 -> 256, qo 364.5 -> 354, zout 365 -> 355
  (-1.2 .. -3 %). The merge that lost at 01:00 lost on registers; the fold freed them. Tests: kernels 1536,
  test_qwen38 --run-slow 7 passed.
- L2 prefill 16 after the unit fold (not recorded, 2 rounds): ours 178.0 vs MLX 209.8 ms (0.849; recorded 181.8 vs
  216.9).

### 2026-12-19 02:05-02:36 · L2 re-recorded (8 / 8)
- bench/l2/qwen38_fwd.py --record (LOKINFER_BENCH_WARM_S=6, one round ours / ref / ref / ours, both engines in one
  session; thermal pressure 1 -> 2 during the run, both engines slower than at 21:15). vs MLX: prefill 16 201.8 / 252.2
  (0.800), decode C=128 91.7 / 119.9 (0.765), C=1024 89.4 / 120.8 (0.740), C=4096 89.4 / 124.6 (0.718), C=16384
  99.8 / 132.3 (0.754); vs llama.cpp: prefill 128 1003 / 1337, 512 3654 / 5227, 2048 14095 / 21667 (0.651). The page
  keeps each case's fastest recorded reference, so prefill 128 / 512 compare with the cooler 21:15 MLX rows (0.762 /
  0.747): results.html 8 / 8.
- Research (agent reading MLX quantized.h / quantized.cpp, llama.cpp mul_mm.metal / mul_mv_mma.metal, metal-flash-attention
  GEMM descriptors, metal-benchmarks): on M1 / M2 simdgroup MMA runs on the F32 pipes (f16 = f32 rate), threadgroup
  bandwidth is weak; ideas: weight fragments in registers (WM = 1), MMA on raw quants with scales after, loads before
  the barrier, M-tiles adjacent in the grid (llama.cpp dispatches token tiles fastest), MLX qmm fixed 32x32 tiles.
- Tried: M-tiles adjacent in the grid for the direct K-quant GEMM (swizzle_log 2, setting f16.qk_swizzle): q5k:gate
  128 rows 2854.3 / 2853.6 / 2853.7 / 2856.3 us, qo 128 equal, qo 512 8245 / 8416 / 8593 / 8564 (noise): no gain
  (MMA-bound, weight tiles already shared through the cache). Reverted.
- Tile options at 128 rows (f16.qk_big2_min_rows 128, f16.q8_tile_big 128x32): identical times (q6k:nk12288_5120
  2078.9 / 2080.6 / 2078.5 us): at 128 rows the K-quant projections take the split-K path (f16.q8_splitk 768), which
  does not read those settings. Positive control: f16.qk_steel_sn 0 moved q4k:qkv 1667 -> 1705 us (OURS_OPTS works).
- Q8_0 decode GEMV with the subnormal decode (lk_q80_sn_acc4, variants `<NSG>x<NR>s`, setting f16.q80_gemv): the
  int8 ^ 0x80 bytes are masked into f16 subnormal halves (exact), accumulated in 2^-24 units and folded into one
  fma with -128 * sum(x). No converts: 8x1 26 GPRs / 127 instr -> 8x1s 25 / 134; 4x4 49 / 293 -> 4x4s 47 / 273.
  L1 M=1 (same session): ba 2.8 -> 2.0 us, k 18.9 -> 18.5 us, qo / zout equal (~179 us, bandwidth-bound).
  Sustained decode C=1024 in three cooled pairs: 76.0 / 77.6, 76.4 / 78.7, 76.9 / 79.8 ms (neutral, noise).
  Adopted for qwen38 only (f16.q80_gemv 8x1s in runtime_options.json): small-shape gain, no loss.
- 128-row K-quant GEMM (q6k:nk12288_5120, counters): ALU limiter 86 %, F32 utilization 79 % (the MMAs), ~7.7 TFLOPS
  at 2.08 ms = ~72 % of the f32 peak. Same-session race: current split-K 0.963, split-K off + 128x64 big2 tile 0.971,
  split-K off 0.978 (vs MLX). Kept. Little headroom left at this shape.
- 2026-12-19 04:05-05:20: re-ran the 2026-12-18 8-row GEMV experiment without first reading this diary (its revert
  is above, 20:20): same outcome. Sustained decode, order-balanced pairs: q5k + q6k 4x8s C=128 76.9 / 75.7 -> 73.6 /
  71.9 ms, C=1024 ~77.2 -> ~74.2, C=4096 79.2 -> 76.5, C=16384 noise (85.3 vs 86.8 mean of three pairs); L1 M=1 at
  full clock worse again (qkv 102.1 -> 105.4 us, zout 127.4 -> 133.1). Reverted again (never regress a recorded L1
  cell). Lesson, now a rule for this port: grep this diary for the variant / setting name before any experiment.

### 2026-12-19 05:00-05:35 · Q5_K decode GEMV: 32 values per lane (v32s)
- Loop of lk_q5k_gemv_ks_4x4s (applegpu disassembly, one step = 4 rows x 16 values): 72 fmadd32, 65 and, 54 iadd,
  32 bfeil, 21 imadd, 19 fadd32, 13 fmul32, 10 icmpsel, 8 convert, 18 loads: ~4.8 instructions per weight, of which
  ~1.25 are per row and per 16 values (64-bit row addresses, the 6-bit scale / min decode with selects + converts).
- New variant: one lane = one whole 32-value sub-block per row (uint4 of nibbles + uint of 5th bits, same
  lk_q5k_sn_acc8 patterns, one lk_q4k_so per 32 weights): `lk_q5k_gemv_ks_<NSG>x<NR>v32s` (f16.q5k_gemv "4x4v32s").
  4x4v32s 70 GPRs (704 threads), 641 instructions per 128 weights per step vs 406 per 64 (-21 % per weight). Unlike
  4x8s (above) it keeps 32 threads per row.
- L1 M=1 at full clock (same position in the race, both orders): gate 169.3 vs 169.4 us (equal), qkv 102.7-104.0 vs
  101.9-102.1 (+1 %). 5x4v32s (K 5120 in one pass) and 4x2v32s: no better in a drifting-clock race (not kept).
- Sustained decode C=1024 (A V V A): 4x4s 75.9 / 76.6, 4x4v32s 73.7 / 73.8 ms (-3.3 %).
- Full-clock L1 with 4x4v32s, both orders (ci95 of ours / MLX): gate, gatedown, zout, qo equal (overlapping), but
  z +1.3 % ([0.883, 0.889] -> [0.895, 0.906]) and qkv +1 %: K = 5120 is 1.25 passes of the 4-simdgroup v32 shape
  (4096 values per pass). 5x4v32s (K 5120 = exactly one pass) on those cells, both orders: z 63.3 / 63.6 -> 60.9 / 61.0
  us (-4 %), qkv 101.6 / 102.9 -> 98.3 / 99.2 (-3 %). Rule (host, encodeGemvQ8): with a v32s GEMV, K = 1024 NSG for
  NSG 5 / 6 dispatches the NSG x R twin (gemvOne). Keeping x in half registers: same 70 GPRs (the compiler already
  does it), reverted. Tests: test_qk_gpu gained M = 1 shapes with K 5120 / 6144 (plain + SwiGLU).
- 06:00-06:45: with the one-pass rule, order-balanced L1 (first position): qo 126.9 -> 122.6 us, zout 127.0 -> 122.7,
  gate 168.8 -> 163.5, gatedown 344.3 -> 342.1, nk12288_5120 118.4 -> 116.8 (noise level). Sustained decode C=1024
  (A V V A) 75.6 / 75.9 -> 73.2 / 73.4 ms (-3.2 %). Adopted for qwen38 (f16.q5k_gemv 4x4v32s); golden --run-slow
  7 passed; the 7 q5k M=1 L1 rows recorded. The Q6_K twin was not built: the user closed the perf work
  ("perf goals reached", 2026-12-19). Retry only if Q6_K decode work reopens: same one-sub-block-per-lane layout
  (two 16-value scales per 32 values) with NSG = K / 1024.
