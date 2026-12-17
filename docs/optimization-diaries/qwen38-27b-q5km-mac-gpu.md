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
