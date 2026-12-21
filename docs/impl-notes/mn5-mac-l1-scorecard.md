# Level 1 scorecard -- Mistral 5 Nano (NemoChonk 95B-A7B MXFP4) kernels at the E2E shapes, Mac GPU (M2 Max) (MN5.13)

## Status: each cell vs its fastest reference (the one L1 number; `bench/models/mn5_l1_summary.py`)

Goals (user, 2026-12-21), per cell vs its fastest reference: **#1 beat every kernel (< 1.00): 64 / 64; #2 >= 5 %
faster (<= 0.95): 64 / 64; #3 >= 10 % faster (<= 0.90): 64 / 64; lm_head T1 is a user-approved exception for #2 / #3
(DRAM-bound).** (12:57)

12:57: the llama.cpp column is now re-timed live next to ours (bench/models/mn5_l1.py LIVE_REF=1: the cell's own
exported ops through test-backend-ops, alternating 3 times, equal ~1 s load windows, nominal thermal pressure only;
the stored export was off both ways and the GPU clock caps after ~3 s of load). lm_head T1 0.958: 855.6 MB at ~399
GB/s, above the measured pure-read peak (365 GB/s) -> exception. dense_down T1 0.909 -> 0.895 (f16.q8_gemv_long
8x1:8192). latent_down 512 0.926 -> 0.848 (f16.q80_sk_serial: split K only when the dispatch follows a barrier;
overlapped MLX cell unchanged).


10:58: the DP + split-K hybrid as two barrier-free dispatches (f16.q80_hy2: 67 GPRs each instead of 69 for the one
kernel, 768 threads per core): gdp_out 512 / 1024 vs MLX 0.889 / 0.900 -> 0.876 / 0.880, latent_up 512 0.909 -> 0.894;
latent_up 1024 now gains from the hybrid too (1024x3072x768:14:3): 0.904 -> 0.882. Misses #2: lm_head T 1 0.968
(llama.cpp, DRAM ceiling). Misses #3: latent_down 512 0.929 / 1024 0.900, idx_qb 1024 0.917 (all llama.cpp).

10:15: latent_up 512 on the DP + split-K hybrid (512x3072x768:5:3): 0.921 -> 0.909 vs MLX (still a #3 miss).

09:40: the aligned 64x32 tiles on the lean loop too (f16.q80_pt32, 45 GPRs): latent_down 512 vs llama.cpp 0.986 ->
0.929 (passes #2), latent_up 512 / 1024 vs MLX 0.942 / 0.926 -> 0.921 / 0.904; latent_down 1024 re-recorded 0.900
(this process read 585.5 us; see the noise note below). Misses #2: lm_head T 1 0.968. Misses #3: latent_down 512 0.929
/ 1024 0.900 (0.9005), latent_up 512 0.921 / 1024 0.904, idx_qb 1024 0.917. bench/models/mn5_l1.py now has an ARMS
mode (in-process A / B; the harness spreads +-10 % between processes on unchanged code, never within one).

09:24: the Q8_0 64x64 pt / skpt / hybrid tiles on 32-bit offsets (f16.q80_pt 2, f16.q80_sk_pf 3; 71 / 72 / 73 -> 67 /
68 / 69 GPRs = 6 resident tiles per core instead of 5; diary 12-21 09:00). Every prefill MLX cell and the Q8_0
llama.cpp cells re-recorded (pressure 0). Flipped to <= 0.90: gdp_qkv|ba|gate 512 0.873, dsa_q|k|v|idx_k 512 / 1024
0.888 / 0.876, shexp_up+relu2c 512 / 1024 0.887 / 0.888, gdp_out 512 / 1024 0.891 / 0.900, latent_down 1024 vs MLX
0.872. Misses #2: latent_down 1024 0.997 / 512 0.986 (llama.cpp), lm_head T 1 0.968. Misses #3: latent_up 512 / 1024
0.942 / 0.926 (MLX), idx_qb 1024 0.917 (llama.cpp). Noise note: latent_down 1024 (unchanged 64x32 direct path) reads
585-649 us in separate processes of the llama.cpp harness (0.90-1.00; batching calls did not steady it), 512 is
steady at 328.5; the row records what this run gave (07:18: 0.947). All six misses run on the 64x32 tile (or are
lm_head): the same register cut there is next.

08:27: gdp_out 512 / 1024 on the DP + split-K hybrid (f16.q80_hy): 555.8 / 1080.4 us, vs MLX 0.913 / 0.920 (llama.cpp
0.803 / 0.776). #3 fell 52 -> 51: gdp_out 512's earlier MLX row (02:01, 0.857) had MLX at 668.8 us; today's eight runs
all read 608-609 us, so that row was an optimistic outlier, not a regression (ours 573 -> 556 us).

08:30: every prefill MLX cell re-recorded in one pass on the current code (pressure 0; the old rows dated 02:00-07:18,
some before kernel changes, some outliers in either direction): still 51 / 64 at #3. Now passing: dense_up+relu2c 512
(0.918 -> 0.863). Newly missing: gdp_qkv|ba|gate 512 (0.911). Misses #3: latent_down 1024 0.947 (llama.cpp),
latent_up 512 / 1024 0.941 / 0.925, dsa_q|k|v|idx_k 512 / 1024 0.925 / 0.915, shexp_up+relu2c 512 / 1024 0.922 /
0.918, gdp_out 1024 / 512 0.920 / 0.913, idx_qb 1024 0.913, gdp_qkv|ba|gate 512 0.911.

07:27 (superseded): #3 52 / 64.

07:27: latent_up 512 0.970 -> 0.942 (64x32 unsplit tile), router 1024 0.969 -> 0.887 (clean re-record; the old row ran at
thermal pressure 1), gdp_out T 1 0.976 -> 0.799 (every T 1 MLX cell re-recorded at CHAIN 48, see Method). Misses #2:
latent_down 512 0.972 (llama.cpp), lm_head T 1 0.968 (llama.cpp; 855 MB at ~397 GB/s, the DRAM ceiling). Misses #3
also: latent_down 1024 0.947, latent_up 512 0.942, gdp_out 1024 0.929, shexp_up+relu2c 1024 / 512 0.925 / 0.923,
latent_up 1024 0.925, dsa_q|k|v|idx_k 512 / 1024 0.924 / 0.915, dense_up+relu2c 512 0.918, idx_qb 1024 0.913.

07:18 (superseded):

07:18: latent_down 512 1.034 -> 0.972 (now llama.cpp-bound), latent_down 1024 1.000 -> 0.947, idx_qb 1024 1.020 ->
0.913 (f16.q8_overlap + f16.q8_splitk_direct 768:512: independent N <= 768 projections overlap instead of serializing
behind the shared split-K partial buffer; diary 12-21 07:08). Misses #2: gdp_out T 1 0.976, latent_down 512 0.972,
latent_up 512 0.970, router 1024 0.969, lm_head T 1 0.968. Misses #3 also: latent_down 1024 0.947, gdp_out 1024 0.929,
shexp_up+relu2c 1024 / 512 0.925 / 0.923, latent_up 1024 0.925, dsa_q|k|v|idx_k 512 / 1024 0.924 / 0.915,
dense_up+relu2c 512 0.918, idx_qb 1024 0.913.

Earlier (07:04):

2026-12-21 07:04: 22 kernels, 64 cells (21 kernels x T 1 / 512 / 1024 + lm_head T 1). Per cell the ratio is ours / the
fastest reference that exists for it (MLX where it has the op, else llama.cpp). **Faster 61 / 64, <= 0.90 50 / 64.**
Not faster: latent_down 512 (1.034), idx_qb 1024 (1.020), latent_down 1024 (1.000). Faster but above 0.90: gdp_out T 1
(0.976), latent_up 512 (0.970), router 1024 (0.969, llama.cpp), lm_head T 1 (0.968, llama.cpp), gdp_out 1024 (0.929),
shexp_up+relu2c 1024 / 512 (0.925 / 0.923), latent_up 1024 (0.925), dsa_q|k|v|idx_k 512 / 1024 (0.924 / 0.915),
dense_up+relu2c 512 (0.918). Earlier lines below that count "vs llama.cpp" and "vs MLX" separately are superseded
(they double-counted the 30 MLX cells and missed router 1024).

## Method

MLX decode cells (T 1, 2026-12-21 07:27): dependent chains of 48 calls (bench/models/mn5_l1_mlx.py; prefill rows keep
CHAIN 16). At CHAIN 16 one evaluation lasted ~0.45 ms and the GPU stayed at low clocks: MLX's gdp_out T 1 read 26-43 us
between blocks (ci95 > 10 %, void by docs/benchmarking.md's rule). Every T 1 MLX cell was re-recorded at 48 together.

Reference (MN5.6): llama.cpp master's own ops at its MN5 graph shapes: `test-export-graph-ops` on the truncated GGUF
(ubatch 512 and 1024 + the decode graph), then `test-backend-ops perf -b MTL0` (bench/models/mn5_l1_llamacpp.py; each
op repeated as one graph node, time per op). Ours: bench/models/mn5_l1.py, the lokinfer kernel repeated in one compiled
graph with a barrier before every dispatch (gpu.barrier_all = 1, the same serialization as a repeated ggml node),
GPU time of the command buffer per call, median of 9 runs after a warm-up. A cell = one lokinfer kernel against every
llama.cpp op doing the same work (its unfused elementwise ops, concats and state copies included). T = 1 (decode),
512, 1024 (ours prefills 1024-row chunks); attention and indexer at the export's 4096-cell context (ours: position
4095, top-2048 keys). Ratio = ours / llama.cpp GPU time (< 1 = lokinfer faster).
MLX (12-21): every Q8_0 projection cell against MLX quantized_matmul (8-bit, group 32) over the same shapes,
bench/models/mn5_l1_mlx.py through bench/external/ab_gpu_time.py (MODEL=mn5, CHAIN 16 dependent links, MLX in its own
interleaved arm, GPU time per call; packed cells run MLX as the separate projections): perf/l1/mn5-mac-l1-mlx.jsonl.
The experts cell's MLX reference is gather_qmm mxfp4 (ab_gpu_time CASE experts).

## Scorecard (12-21 01:52; MLX column 02:02): 76 / 76 won vs llama.cpp, 74 / 76 <= 0.90; vs MLX 22 / 36 <= 0.90

Gate (user 12-20): every cell <= 0.90 against the fastest reference before Level 2. NOT met.
- vs llama.cpp, above 0.90: lm_head 1 (0.951: 855 MB at ~400 GB/s, the DRAM ceiling; the reference runs at 384 GB/s)
  and emb 1024 (0.901 here; 0.83 with its neighbours in one process: noise).
- vs MLX, above 0.90: the Q8_0 prefill GEMMs: latent_down 0.99 / 1.01, gdp_gate 1.00 / 0.96, idx_qb 0.92 / 1.04,
  dsa_q|shexp_up 0.93 / 0.92, dense_up 512 0.91, gdp_qkv 512 0.91, gdp_out 1024 0.91, dsa_k|v|idx_k 1024 0.91.
  At T 1 MLX's side moves between runs (gdp_out 28.6 -> 39 us; latent_up 20.9 -> 26.3): gdp_out 1 0.69-0.98,
  latent_up 1 0.88-1.04.
- Ceiling: this M2 Max has 30 GPU cores (~10.7 TFLOPS f16 MMA). Our big Q8_0 cells run at 9.2-9.5 TFLOPS (86-88 %),
  MLX's at ~8.4 (78 %); the split-K cells (latent_down, gdp_gate, idx_qb) at 8.0-8.4. 0.90 vs MLX on every cell needs
  ~9.3 TFLOPS on every shape, the small ones included.
- Tried and lost on these cells (12-21): dequant hoisted out of the loop (1.03-1.17x), stream-K (3-4 % slower than
  split-K), 32 values per thread on emb, see the diary.
Update 02:32 (per-shape K slices, f16.q80_sk_s; rows appended to both jsonl records): dsa_k|v|idx_k 512 0.504 vs
llama.cpp / 0.468 vs MLX, latent_up 0.737 / 0.674 vs llama.cpp and 0.970 / 0.946 vs MLX, dsa_o|shexp_down 512 0.790,
idx_qb 0.841 / 0.819 (MLX 0.913 / 1.020), latent_down 0.874 / 0.881 (MLX 1.034 / 1.000).
Update 02:57: short-K decode GEMV (f16.q8_gemv_short 2x4:768): latent_up 1 0.462 vs llama.cpp / 0.779 vs MLX;
unsplit 64x32 tiles for gdp_out 1024 (0.783 / 0.929) and latent_up 1024 (0.658 / 0.925). MLX's prefill side drifts
~4 % over an hour (gdp_out 1024 MLX 1224 -> 1175 us), so the MLX column is only comparable within one session window.
Research (MFA, metal-benchmarks): the 8x8 f16 MMA sustains ~94 % of the paper peak, so the big Q8_0 cells (9.2-9.5
TFLOPS) are at 92-94 % of what the hardware can reach. Lost on the Q8_0 GEMM core (12-21): dequant hoist, stream-K,
128x64 prefetch tile, 64x32 prefetch tile, grid swizzle.
Update 04:48 (one interleaved recording per cell, pressure 0, fraction of the 10.7 TFLOPS peak): the 7 MLX loser
cells, ours / MLX: latent_down 512 75.0 / 77.7 % (1.036), 1024 78.0 / 77.4 % (0.991); idx_qb 512 70.1 / 63.9 %
(0.912), 1024 76.2 / 77.8 % (1.022); latent_up 512 74.8 / 72.6 % (0.971), 1024 81.7 / 75.5 % (0.925); dsa_q|k|v|idx_k
512 82.6 / 76.3 % (0.925); shexp_up+relu2c 512 81.7 / 75.3 % (0.922); dense_up+relu2c 512 83.9 / 76.9 % (0.916);
gdp_out 512 78.3 / 73.9 % (0.944), 1024 77.4 / 72.1 % (0.931). 0.90 at latent_down and idx_qb 1024 needs ~86 % of peak
on N 512-768 with 8-16 row tiles (our biggest cells reach 86-88 %). Re-raced and lost again: half dequant in the k-major
tiles (neutral), K slices on gdp_out 512 (S 1-4), idx_qb 512 (S 4-8) and latent_up 512 (S 2-3): the current table wins.
Update 05:35 (T 1 row re-recorded): the L1 tool capped repeats at 64 (~0.4 ms of GPU work per decode call), so the
GPU idled between calls at 979 MHz while llama.cpp's export held 1327 (prof-lokinfer power on both). Cap now 1024
(~4 ms per call). T 1 vs llama.cpp: gdp_out 0.602, dsa_q|k|v|idx_k 0.460, shexp_up+relu2c 0.524, dsa_o|shexp_down
0.721, latent_down 0.571, latent_up 0.376, idx_qb 0.577, dense_up+relu2c 0.599, dense_down 0.771, emb 0.613, router
0.717, experts 0.543, gdp_conv 0.070, gdp_rec 0.087, gated_norm 0.431, hc_read 0.882, hc_write 0.247, dsa_attn 0.814,
indexer 0.868, kv_write 0.413. gdp_qkv|ba|gate 1 and lm_head 1 were re-checked at 05:37 at 1295 MHz: 0.845 / 0.968. The
first re-check at 05:34 ran with the GPU at ~910 MHz from heat (1.10 / 1.34; the pressure flag still read 0).
Ceiling (05:45, metal-benchmarks): the simdgroup MMA sustains 102.5 of 128 FMAs per core-cycle, ~80 % of the paper
peak. MLX already runs latent_down 512 / 1024 and idx_qb 1024 at 77-78 %, so 0.90 vs MLX there would need ~86 %:
out of reach for the small-N shapes on this GPU (our own best, on big-N cells, is 86-88 %). Cells with room left:
idx_qb 512, latent_up, gdp_out (MLX 64-76 %).
Update 05:57: idx_qb 512 now 0.900 (9 K slices). Fraction of the 10.7 TFLOPS paper peak each remaining MLX loser needs
for 0.90: latent_down 512 / 1024 86.4 / 86.0 %, idx_qb 1024 86.5 %, latent_up 512 / 1024 80.7 / 83.9 %,
dsa_q|k|v|idx_k 512 84.8 %, shexp_up+relu2c 512 83.7 %, dense_up+relu2c 512 85.4 %, gdp_out 512 / 1024 82.1 / 80.1 %.
Ours today: 75-84 %. Per-shape K slices re-swept with rotated rounds (latent_down 1024, dsa 512): no change.
Update 03:09 (one packed GDP input projection): the model now runs [qkv 16896 | beta 72 | alpha 24 | zero 32 | gate
1536] as one N 18560 Q8_0 GEMM (vLLM's in_proj_qkvz + in_proj_ba idea); the conv, the recurrence and the gated norm
read their columns of it. Cell gdp_qkv|ba|gate replaces gdp_qkv, gdp_beta|alpha and gdp_gate: 0.733 / 0.733 / 0.722
vs llama.cpp (its q, k, v GEMMs + concats + gate, beta, alpha GEMMs), 0.873 / 0.894 / 0.850 vs MLX on the same packed
N 18560 matrix (one matmul, its strongest form). The gdp_gate loser (MLX 1.00 / 0.96) is gone. The 32 zero rows keep
N a multiple of 64: unpadded N 18528 missed the aligned GEMM path and was 5-6 % SLOWER than the three GEMMs; padded it
is 1 % faster (6407 -> 6333 us at 512 rows, 12700 -> 12610 at 1024, 139 -> 136 at T 1). Cells: 70 vs llama.cpp (68 <=
0.90), 30 vs MLX (~20 <= 0.90). Still above 0.90 vs MLX: latent_down, idx_qb, dsa_q|shexp_up, gdp_out 1024,
latent_up, dense_up 512.
Update 03:16: emb re-measured 0.626 / 0.712 / 0.828 (the 0.901 at 1024 was noise): vs llama.cpp 70 / 70 won, 69 / 70
<= 0.90 (only lm_head 1, the DRAM ceiling). Q8_0 small-N knobs re-raced (split S, 64x32 / 32x32 unsplit): the current
table wins everywhere (worklog 03:11).
Update 03:36 (up projection + clamped squared ReLU in one op, gemm_relu2c_q80_opt): cells shexp_up+relu2c 0.372 /
0.731 / 0.728 and dense_up+relu2c 0.519 / 0.716 / 0.674 vs llama.cpp (its MUL_MAT + SCALE, TANH, RELU, SQR), 0.79 /
0.92 / 0.93 and 0.86 / 0.92 / 0.85 vs MLX (quantized_matmul + the activation through mx.compile); dsa_q alone 0.446 /
0.782 / 0.766 vs llama.cpp, 0.78 / 0.93 / 0.92 vs MLX. They replace dsa_q|shexp_up, dense_up, relu2_4096 and
relu2_12288. Cells: 67 vs llama.cpp (66 <= 0.90), 33 vs MLX (~21 <= 0.90).
Update 03:42 (one packed DSA input projection [q | k | v | indexer k], N 4736): cell dsa_q|k|v|idx_k 0.362 / 0.713 /
0.739 vs llama.cpp (its four GEMMs), 0.856 / 0.924 / 0.915 vs MLX on the same packed matrix; replaces dsa_q and
dsa_k|v|idx_k. Our side: -12 % (T 1) / -1.6 % / -2.7 % vs the two GEMMs. Cells: 64 vs llama.cpp (63 <= 0.90), 30 vs
MLX (~19 <= 0.90; the packed cells compare against MLX's packed form, its strongest).
Update 03:47 (decode GEMV + activation in one dispatch): shexp_up+relu2c 1 0.34-0.44 vs llama.cpp (17.4 or 22.4 us,
bimodal across processes; in-process A/B -10.6 %), 0.79 vs MLX; dense_up+relu2c 1 0.53 / 0.84.
Note 04:02: two full-table re-records (03:50, 03:58; the L1 tool is now time-based and records the thermal pressure
per row) ran on a heat-soaked Mac (pressure 1-2, GPU ~1000 MHz busy, bandwidth cells 1.3-1.4x slow). Their rows are
tagged in perf/l1/mn5-mac-l1.jsonl and not used here: the figures above stay the nominal-state record.
Changes since 12-20 23:47: [beta | alpha] packed into one N 96 projection (cell gdp_beta|alpha), DSA [k | v | indexer
k] packed into one N 640 projection + one fused cache write (cell dsa_k|v|idx_k; kv_write now the fused write), Q8_0
split-K k-major staging (f16.q80_sk_pf 2), prefetch + k-major unsplit 64x64 tiles (f16.q80_pt), decode GEMV shapes
(f16.q80_gemv 8x1s, f16.q8_gemv_small 4x4:8192).

| cell | T | ours us | llama.cpp us | ours / llama.cpp | MLX us | ours / MLX |
|---|---|---|---|---|---|---|
| gdp_qkv | 1 | 119.1 | 157.6 | 0.755 | 162.3 | 0.869 |
| gdp_qkv | 512 | 5771.8 | 7770.9 | 0.743 | 6341.3 | 0.910 |
| gdp_qkv | 1024 | 11485.8 | 15829.3 | 0.726 | 14333.1 | 0.848 |
| gdp_beta\|alpha | 1 | 3.1 | 7.9 | 0.398 | 2.8 | 0.857 |
| gdp_beta\|alpha | 512 | 60.3 | 215.0 | 0.281 | 89.6 | 0.730 |
| gdp_beta\|alpha | 1024 | 102.2 | 311.4 | 0.328 | 155.1 | 0.652 |
| gdp_gate | 1 | 7.8 | 15.6 | 0.499 | 20.8 | 0.803 |
| gdp_gate | 512 | 572.5 | 655.2 | 0.874 | 574.9 | 0.997 |
| gdp_gate | 1024 | 1106.5 | 1334.3 | 0.829 | 1149.6 | 0.962 |
| gdp_out | 1 | 8.3 | 19.9 | 0.414 | 28.6 | 0.976 |
| gdp_out | 512 | 573.1 | 692.0 | 0.828 | 668.8 | 0.857 |
| gdp_out | 1024 | 1113.6 | 1395.3 | 0.798 | 1224.8 | 0.908 |
| dsa_q\|shexp_up | 1 | 17.5 | 39.3 | 0.446 | 52.6 | 0.821 |
| dsa_q\|shexp_up | 512 | 1473.0 | 1882.5 | 0.782 | 1579.0 | 0.930 |
| dsa_q\|shexp_up | 1024 | 2870.4 | 3746.0 | 0.766 | 3106.5 | 0.923 |
| dsa_o\|shexp_down | 1 | 18.1 | 33.3 | 0.542 | 80.5 | 0.494 |
| dsa_o\|shexp_down | 512 | 1512.3 | 1847.9 | 0.818 | 2711.2 | 0.557 |
| dsa_o\|shexp_down | 1024 | 2883.9 | 3697.6 | 0.780 | 6868.5 | 0.468 |
| latent_down | 1 | 5.0 | 9.3 | 0.538 | 11.9 | 0.899 |
| latent_down | 512 | 299.5 | 337.9 | 0.886 | 304.0 | 0.986 |
| latent_down | 1024 | 572.1 | 650.3 | 0.880 | 566.7 | 1.012 |
| latent_up | 1 | 6.8 | 17.8 | 0.381 | 20.9 | 1.043 |
| latent_up | 512 | 312.5 | 412.5 | 0.758 | 347.1 | 0.891 |
| latent_up | 1024 | 590.6 | 848.0 | 0.696 | 648.3 | 0.899 |
| idx_qb | 1 | 4.3 | 7.8 | 0.552 | 9.7 | 0.660 |
| idx_qb | 512 | 212.9 | 254.0 | 0.838 | 233.2 | 0.918 |
| idx_qb | 1024 | 399.6 | 479.2 | 0.834 | 386.9 | 1.036 |
| dsa_k\|v\|idx_k | 1 | 4.7 | 14.7 | 0.318 | 11.1 | 0.757 |
| dsa_k\|v\|idx_k | 512 | 265.8 | 481.7 | 0.552 | 324.1 | 0.831 |
| dsa_k\|v\|idx_k | 1024 | 498.0 | 686.6 | 0.725 | 544.6 | 0.912 |
| dense_up | 1 | 85.7 | 135.7 | 0.631 | 120.3 | 0.858 |
| dense_up | 512 | 4240.2 | 5605.4 | 0.756 | 4638.2 | 0.914 |
| dense_up | 1024 | 8351.2 | 11348.5 | 0.736 | 10853.7 | 0.843 |
| dense_down | 1 | 65.1 | 131.8 | 0.494 | 220.5 | 0.481 |
| dense_down | 512 | 4291.9 | 5724.4 | 0.750 | 9538.8 | 0.467 |
| dense_down | 1024 | 8509.6 | 11911.5 | 0.714 | 23045.3 | 0.449 |
| lm_head | 1 | 2115.2 | 2223.6 | 0.951 | - | - |
| emb | 1 | 5.7 | 9.1 | 0.621 | - | - |
| emb | 512 | 17.3 | 24.1 | 0.717 | - | - |
| emb | 1024 | 32.7 | 36.3 | 0.901 | - | - |
| router | 1 | 35.4 | 48.7 | 0.727 | - | - |
| router | 512 | 352.3 | 419.6 | 0.840 | - | - |
| router | 1024 | 667.5 | 753.1 | 0.886 | - | - |
| experts | 1 | 153.6 | 277.3 | 0.554 | - | - |
| experts | 512 | 9844.7 | 14038.5 | 0.701 | - | - |
| experts | 1024 | 17004.0 | 27798.3 | 0.612 | - | - |
| relu2_4096 | 1 | 1.6 | 12.0 | 0.135 | - | - |
| relu2_4096 | 512 | 20.3 | 128.4 | 0.158 | - | - |
| relu2_4096 | 1024 | 41.1 | 242.6 | 0.169 | - | - |
| relu2_12288 | 1 | 1.9 | 12.4 | 0.155 | - | - |
| relu2_12288 | 512 | 61.0 | 390.6 | 0.156 | - | - |
| relu2_12288 | 1024 | 120.4 | 1178.6 | 0.102 | - | - |
| gdp_conv | 1 | 2.8 | 56.6 | 0.050 | - | - |
| gdp_conv | 512 | 329.7 | 886.9 | 0.372 | - | - |
| gdp_conv | 1024 | 730.8 | 1908.0 | 0.383 | - | - |
| gdp_rec | 1 | 8.0 | 96.2 | 0.083 | - | - |
| gdp_rec | 512 | 1242.4 | 4051.2 | 0.307 | - | - |
| gdp_rec | 1024 | 2478.1 | 8287.8 | 0.299 | - | - |
| gated_norm | 1 | 1.9 | 8.8 | 0.216 | - | - |
| gated_norm | 512 | 7.7 | 70.1 | 0.110 | - | - |
| gated_norm | 1024 | 18.4 | 113.6 | 0.162 | - | - |
| hc_read | 1 | 6.1 | 8.6 | 0.715 | - | - |
| hc_read | 512 | 45.0 | 130.8 | 0.344 | - | - |
| hc_read | 1024 | 125.7 | 249.9 | 0.503 | - | - |
| hc_write | 1 | 2.3 | 16.0 | 0.144 | - | - |
| hc_write | 512 | 66.0 | 4173.1 | 0.016 | - | - |
| hc_write | 1024 | 218.8 | 8375.5 | 0.026 | - | - |
| dsa_attn | 1 | 50.9 | 62.5 | 0.815 | - | - |
| dsa_attn | 512 | 5220.5 | 7552.3 | 0.691 | - | - |
| dsa_attn | 1024 | 10114.2 | 15474.6 | 0.654 | - | - |
| indexer | 1 | 26.4 | 31.4 | 0.841 | - | - |
| indexer | 512 | 750.6 | 1344.9 | 0.558 | - | - |
| indexer | 1024 | 1473.4 | 2677.6 | 0.550 | - | - |
| kv_write | 1 | 2.2 | 14.1 | 0.159 | - | - |
| kv_write | 512 | 4.0 | 44.2 | 0.091 | - | - |
| kv_write | 1024 | 6.2 | 71.7 | 0.086 | - | - |

## Previous: Scorecard (12-20 23:24, experts re-measured 23:47): 82 / 82 won, 81 / 82 at <= 0.90 (the gate)

Gate (user 12-20): every cell <= 0.90 before Level 2. Above it: lm_head 1 (0.955): it reads its 855 MB at ~400 GB/s,
the M2 Max DRAM ceiling (0.90 would need ~427 GB/s); the reference runs at 384 GB/s.
experts (23:47): the cell now routes every token to experts 0-9 like the reference (test-backend-ops fills an exported
MUL_MAT_ID's ids with a shuffle of i % n_expert for i < n_used, tests/test-backend-ops/main.cpp); the 23:24 row (1.039
at 512) drew 10 of the 512 experts uniformly per token, a different workload (0.8 GB of weights streamed per
projection vs 15 MB cache-resident). On uniform routing both sides (llama.cpp's harness patched to draw ids uniformly,
a side build): llama.cpp up + down 13.15 + 12.75 ms at 512, 17.57 + 16.96 at 1024 (+ its activation ops) vs ours
14.6 / 22.3 ms for the whole cell: ~0.52 / ~0.6.
Since 23:05: router split K + half tiles (0.94 / 0.96 -> 0.84 / 0.89 at 512 / 1024), gdp_rec batched form (0.91 / 0.90 ->
0.31 / 0.30), Q8_0 split-K register prefetch + 6 K slices (latent_down 0.95 / 0.92 -> 0.90 / 0.90, gdp_gate 512 0.91 ->
0.89, every Q8_0 cell -1..-3 %).
Earlier (22:23 -> 23:05): gated_norm vectorized (1024: 0.985 -> 0.17), Q8_0 split K (MN5 options f16.q8_splitk 1024 +
f16.q8_splitk_small_n 128), one-exp relu^2 in the expert kernels.

| cell | T | ours us | llama.cpp us | ours / llama.cpp |
|---|---|---|---|---|
| gdp_qkv | 1 | 129.4 | 157.6 | 0.821 |
| gdp_qkv | 512 | 5958.0 | 7770.9 | 0.767 |
| gdp_qkv | 1024 | 11864.8 | 15829.3 | 0.750 |
| gdp_beta | 1 | 2.5 | 4.0 | 0.624 |
| gdp_beta | 512 | 59.2 | 127.9 | 0.463 |
| gdp_beta | 1024 | 100.2 | 170.1 | 0.589 |
| gdp_alpha | 1 | 2.3 | 3.8 | 0.597 |
| gdp_alpha | 512 | 28.2 | 87.1 | 0.323 |
| gdp_alpha | 1024 | 37.9 | 141.4 | 0.268 |
| gdp_gate | 1 | 12.4 | 15.6 | 0.798 |
| gdp_gate | 512 | 582.7 | 655.2 | 0.889 |
| gdp_gate | 1024 | 1127.9 | 1334.3 | 0.845 |
| gdp_out | 1 | 15.6 | 19.9 | 0.785 |
| gdp_out | 512 | 584.0 | 692.0 | 0.844 |
| gdp_out | 1024 | 1134.4 | 1395.3 | 0.813 |
| dsa_q|shexp_up | 1 | 29.6 | 39.3 | 0.753 |
| dsa_q|shexp_up | 512 | 1499.7 | 1882.5 | 0.797 |
| dsa_q|shexp_up | 1024 | 2960.3 | 3746.0 | 0.790 |
| dsa_kv | 1 | 3.8 | 10.4 | 0.369 |
| dsa_kv | 512 | 113.8 | 349.5 | 0.326 |
| dsa_kv | 1024 | 216.6 | 510.8 | 0.424 |
| dsa_o|shexp_down | 1 | 28.0 | 33.3 | 0.841 |
| dsa_o|shexp_down | 512 | 1542.6 | 1847.9 | 0.835 |
| dsa_o|shexp_down | 1024 | 2940.5 | 3697.6 | 0.795 |
| latent_down | 1 | 7.3 | 9.3 | 0.781 |
| latent_down | 512 | 303.7 | 337.9 | 0.899 |
| latent_down | 1024 | 583.1 | 650.3 | 0.897 |
| latent_up | 1 | 13.6 | 17.8 | 0.763 |
| latent_up | 512 | 317.5 | 412.5 | 0.770 |
| latent_up | 1024 | 602.8 | 848.0 | 0.711 |
| idx_qb | 1 | 5.6 | 7.8 | 0.724 |
| idx_qb | 512 | 215.8 | 254.0 | 0.850 |
| idx_qb | 1024 | 407.8 | 479.2 | 0.851 |
| idx_k | 1 | 2.8 | 4.2 | 0.668 |
| idx_k | 512 | 72.3 | 132.2 | 0.547 |
| idx_k | 1024 | 129.6 | 175.8 | 0.737 |
| dense_up | 1 | 87.6 | 135.7 | 0.646 |
| dense_up | 512 | 4376.2 | 5605.4 | 0.781 |
| dense_up | 1024 | 8622.5 | 11348.5 | 0.760 |
| dense_down | 1 | 75.2 | 131.8 | 0.571 |
| dense_down | 512 | 4376.5 | 5724.4 | 0.765 |
| dense_down | 1024 | 8682.6 | 11911.5 | 0.729 |
| lm_head | 1 | 2123.5 | 2223.6 | 0.955 |
| emb | 1 | 5.8 | 9.1 | 0.632 |
| emb | 512 | 17.2 | 24.1 | 0.715 |
| emb | 1024 | 32.5 | 36.3 | 0.895 |
| router | 1 | 35.4 | 48.7 | 0.728 |
| router | 512 | 351.4 | 419.6 | 0.837 |
| router | 1024 | 668.2 | 753.1 | 0.887 |
| experts | 1 | 153.4 | 277.3 | 0.553 |
| experts | 512 | 9877.8 | 14038.5 | 0.704 |
| experts | 1024 | 17009.1 | 27798.3 | 0.612 |
| relu2_4096 | 1 | 1.6 | 12.0 | 0.137 |
| relu2_4096 | 512 | 19.9 | 128.4 | 0.155 |
| relu2_4096 | 1024 | 40.8 | 242.6 | 0.168 |
| relu2_12288 | 1 | 1.9 | 12.4 | 0.157 |
| relu2_12288 | 512 | 77.6 | 390.6 | 0.199 |
| relu2_12288 | 1024 | 132.0 | 1178.6 | 0.112 |
| gdp_conv | 1 | 2.9 | 56.6 | 0.052 |
| gdp_conv | 512 | 329.9 | 886.9 | 0.372 |
| gdp_conv | 1024 | 730.5 | 1908.0 | 0.383 |
| gdp_rec | 1 | 8.2 | 96.2 | 0.085 |
| gdp_rec | 512 | 1242.6 | 4051.2 | 0.307 |
| gdp_rec | 1024 | 2477.4 | 8287.8 | 0.299 |
| gated_norm | 1 | 1.9 | 8.8 | 0.218 |
| gated_norm | 512 | 7.8 | 70.1 | 0.111 |
| gated_norm | 1024 | 18.6 | 113.6 | 0.164 |
| hc_read | 1 | 6.1 | 8.6 | 0.716 |
| hc_read | 512 | 45.0 | 130.8 | 0.344 |
| hc_read | 1024 | 124.6 | 249.9 | 0.498 |
| hc_write | 1 | 2.3 | 16.0 | 0.142 |
| hc_write | 512 | 62.4 | 4173.1 | 0.015 |
| hc_write | 1024 | 221.5 | 8375.5 | 0.026 |
| dsa_attn | 1 | 50.8 | 62.5 | 0.813 |
| dsa_attn | 512 | 5225.3 | 7552.3 | 0.692 |
| dsa_attn | 1024 | 10112.6 | 15474.6 | 0.653 |
| indexer | 1 | 26.5 | 31.4 | 0.845 |
| indexer | 512 | 750.0 | 1344.9 | 0.558 |
| indexer | 1024 | 1472.5 | 2677.6 | 0.550 |
| kv_write | 1 | 3.3 | 7.6 | 0.435 |
| kv_write | 512 | 5.6 | 32.3 | 0.175 |
| kv_write | 1024 | 7.7 | 54.4 | 0.142 |

### Scorecard (22:23): 81 / 82 cells won vs llama.cpp

Loser: experts 512 (1.052). Flipped since 21:03: dsa_attn x3, indexer x3, emb 512 / 1024,
router 512 / 1024, latent_down 512, experts 1024. MLX experts reference (ab_gpu_time.py MODEL=mn5 CASE experts, same
MXFP4 bytes): ours / MLX 0.72 (T 1) / 0.72 (512) / 0.69 (1024).

| cell | T | ours us | llama.cpp us | ours / llama.cpp |
|---|---|---|---|---|
| gdp_qkv | 1 | 133.5 | 157.6 | 0.847 |
| gdp_qkv | 512 | 5960.5 | 7770.9 | 0.767 |
| gdp_qkv | 1024 | 11866.8 | 15829.3 | 0.750 |
| gdp_beta | 1 | 2.5 | 4.0 | 0.623 |
| gdp_beta | 512 | 104.3 | 127.9 | 0.816 |
| gdp_beta | 1024 | 139.4 | 170.1 | 0.820 |
| gdp_alpha | 1 | 2.3 | 3.8 | 0.595 |
| gdp_alpha | 512 | 82.0 | 87.1 | 0.941 |
| gdp_alpha | 1024 | 98.1 | 141.4 | 0.694 |
| gdp_gate | 1 | 12.4 | 15.6 | 0.798 |
| gdp_gate | 512 | 635.1 | 655.2 | 0.969 |
| gdp_gate | 1024 | 1212.1 | 1334.3 | 0.908 |
| gdp_out | 1 | 15.6 | 19.9 | 0.784 |
| gdp_out | 512 | 609.2 | 692.0 | 0.880 |
| gdp_out | 1024 | 1153.1 | 1395.3 | 0.826 |
| dsa_q|shexp_up | 1 | 29.5 | 39.3 | 0.752 |
| dsa_q|shexp_up | 512 | 1586.1 | 1882.5 | 0.843 |
| dsa_q|shexp_up | 1024 | 2960.2 | 3746.0 | 0.790 |
| dsa_kv | 1 | 3.8 | 10.4 | 0.369 |
| dsa_kv | 512 | 141.4 | 349.5 | 0.405 |
| dsa_kv | 1024 | 235.0 | 510.8 | 0.460 |
| dsa_o|shexp_down | 1 | 28.0 | 33.3 | 0.840 |
| dsa_o|shexp_down | 512 | 1611.1 | 1847.9 | 0.872 |
| dsa_o|shexp_down | 1024 | 3053.6 | 3697.6 | 0.826 |
| latent_down | 1 | 7.3 | 9.3 | 0.781 |
| latent_down | 512 | 328.6 | 337.9 | 0.973 |
| latent_down | 1024 | 635.7 | 650.3 | 0.978 |
| latent_up | 1 | 13.6 | 17.8 | 0.761 |
| latent_up | 512 | 311.9 | 412.5 | 0.756 |
| latent_up | 1024 | 586.6 | 848.0 | 0.692 |
| idx_qb | 1 | 5.7 | 7.8 | 0.728 |
| idx_qb | 512 | 231.9 | 254.0 | 0.913 |
| idx_qb | 1024 | 438.7 | 479.2 | 0.915 |
| idx_k | 1 | 2.8 | 4.2 | 0.665 |
| idx_k | 512 | 104.4 | 132.2 | 0.790 |
| idx_k | 1024 | 141.4 | 175.8 | 0.804 |
| dense_up | 1 | 86.5 | 135.7 | 0.637 |
| dense_up | 512 | 4376.4 | 5605.4 | 0.781 |
| dense_up | 1024 | 8625.1 | 11348.5 | 0.760 |
| dense_down | 1 | 68.3 | 131.8 | 0.518 |
| dense_down | 512 | 4824.0 | 5724.4 | 0.843 |
| dense_down | 1024 | 9165.8 | 11911.5 | 0.769 |
| lm_head | 1 | 2121.7 | 2223.6 | 0.954 |
| emb | 1 | 5.6 | 9.1 | 0.616 |
| emb | 512 | 8.7 | 24.1 | 0.361 |
| emb | 1024 | 32.1 | 36.3 | 0.886 |
| router | 1 | 37.0 | 48.7 | 0.761 |
| router | 512 | 410.6 | 419.6 | 0.978 |
| router | 1024 | 725.9 | 753.1 | 0.964 |
| experts | 1 | 154.8 | 277.3 | 0.558 |
| experts | 512 | 14763.7 | 14038.5 | 1.052 |
| experts | 1024 | 22576.3 | 27798.3 | 0.812 |
| relu2_4096 | 1 | 1.6 | 12.0 | 0.136 |
| relu2_4096 | 512 | 20.1 | 128.4 | 0.156 |
| relu2_4096 | 1024 | 41.3 | 242.6 | 0.170 |
| relu2_12288 | 1 | 1.9 | 12.4 | 0.152 |
| relu2_12288 | 512 | 62.9 | 390.6 | 0.161 |
| relu2_12288 | 1024 | 128.6 | 1178.6 | 0.109 |
| gdp_conv | 1 | 2.8 | 56.6 | 0.049 |
| gdp_conv | 512 | 330.3 | 886.9 | 0.372 |
| gdp_conv | 1024 | 733.5 | 1908.0 | 0.384 |
| gdp_rec | 1 | 9.6 | 96.2 | 0.100 |
| gdp_rec | 512 | 1243.8 | 4051.2 | 0.307 |
| gdp_rec | 1024 | 2476.6 | 8287.8 | 0.299 |
| gated_norm | 1 | 2.9 | 8.8 | 0.325 |
| gated_norm | 512 | 54.4 | 70.1 | 0.775 |
| gated_norm | 1024 | 111.9 | 113.6 | 0.985 |
| hc_read | 1 | 6.1 | 8.6 | 0.714 |
| hc_read | 512 | 45.7 | 130.8 | 0.349 |
| hc_read | 1024 | 124.5 | 249.9 | 0.498 |
| hc_write | 1 | 2.2 | 16.0 | 0.136 |
| hc_write | 512 | 68.8 | 4173.1 | 0.016 |
| hc_write | 1024 | 221.5 | 8375.5 | 0.026 |
| dsa_attn | 1 | 49.3 | 62.5 | 0.789 |
| dsa_attn | 512 | 5223.4 | 7552.3 | 0.692 |
| dsa_attn | 1024 | 10105.4 | 15474.6 | 0.653 |
| indexer | 1 | 26.5 | 31.4 | 0.846 |
| indexer | 512 | 749.7 | 1344.9 | 0.557 |
| indexer | 1024 | 1470.8 | 2677.6 | 0.549 |
| kv_write | 1 | 3.3 | 7.6 | 0.437 |
| kv_write | 512 | 5.7 | 32.3 | 0.175 |
| kv_write | 1024 | 7.7 | 54.4 | 0.142 |

## Previous record

### Scorecard (21:03): 70 / 82 cells won vs llama.cpp

Losers: latent_down 512 (1.00), emb 512 (1.32), emb 1024 (3.69), router 512 (1.11), router 1024 (1.06), experts 512 (1.15), dsa_attn 1 (24.30), dsa_attn 512 (2.29), dsa_attn 1024 (2.18), indexer 1 (6.50), indexer 512 (2.68), indexer 1024 (2.52).

| cell | T | ours us | llama.cpp us | ours / llama.cpp |
|---|---|---|---|---|
| gdp_qkv | 1 | 127.9 | 157.6 | 0.811 |
| gdp_qkv | 512 | 5959.3 | 7770.9 | 0.767 |
| gdp_qkv | 1024 | 11864.5 | 15829.3 | 0.750 |
| gdp_beta | 1 | 2.5 | 4.0 | 0.624 |
| gdp_beta | 512 | 104.4 | 127.9 | 0.817 |
| gdp_beta | 1024 | 139.1 | 170.1 | 0.818 |
| gdp_alpha | 1 | 2.3 | 3.8 | 0.596 |
| gdp_alpha | 512 | 82.1 | 87.1 | 0.943 |
| gdp_alpha | 1024 | 98.3 | 141.4 | 0.696 |
| gdp_gate | 1 | 12.4 | 15.6 | 0.797 |
| gdp_gate | 512 | 634.9 | 655.2 | 0.969 |
| gdp_gate | 1024 | 1212.0 | 1334.3 | 0.908 |
| gdp_out | 1 | 15.7 | 19.9 | 0.787 |
| gdp_out | 512 | 609.6 | 692.0 | 0.881 |
| gdp_out | 1024 | 1153.3 | 1395.3 | 0.827 |
| dsa_q|shexp_up | 1 | 29.5 | 39.3 | 0.752 |
| dsa_q|shexp_up | 512 | 1587.9 | 1882.5 | 0.843 |
| dsa_q|shexp_up | 1024 | 2960.2 | 3746.0 | 0.790 |
| dsa_kv | 1 | 3.8 | 10.4 | 0.369 |
| dsa_kv | 512 | 141.5 | 349.5 | 0.405 |
| dsa_kv | 1024 | 234.9 | 510.8 | 0.460 |
| dsa_o|shexp_down | 1 | 28.0 | 33.3 | 0.841 |
| dsa_o|shexp_down | 512 | 1611.0 | 1847.9 | 0.872 |
| dsa_o|shexp_down | 1024 | 3051.4 | 3697.6 | 0.825 |
| latent_down | 1 | 7.3 | 9.3 | 0.781 |
| latent_down | 512 | 338.2 | 337.9 | 1.001 |
| latent_down | 1024 | 635.6 | 650.3 | 0.977 |
| latent_up | 1 | 13.6 | 17.8 | 0.763 |
| latent_up | 512 | 311.4 | 412.5 | 0.755 |
| latent_up | 1024 | 586.9 | 848.0 | 0.692 |
| idx_qb | 1 | 5.7 | 7.8 | 0.729 |
| idx_qb | 512 | 235.1 | 254.0 | 0.926 |
| idx_qb | 1024 | 438.8 | 479.2 | 0.916 |
| idx_k | 1 | 2.8 | 4.2 | 0.669 |
| idx_k | 512 | 104.5 | 132.2 | 0.790 |
| idx_k | 1024 | 141.2 | 175.8 | 0.803 |
| dense_up | 1 | 86.4 | 135.7 | 0.636 |
| dense_up | 512 | 4376.8 | 5605.4 | 0.781 |
| dense_up | 1024 | 8623.0 | 11348.5 | 0.760 |
| dense_down | 1 | 67.7 | 131.8 | 0.514 |
| dense_down | 512 | 4827.4 | 5724.4 | 0.843 |
| dense_down | 1024 | 9171.3 | 11911.5 | 0.770 |
| lm_head | 1 | 2120.7 | 2223.6 | 0.954 |
| emb | 1 | 5.0 | 9.1 | 0.547 |
| emb | 512 | 31.8 | 24.1 | 1.320 |
| emb | 1024 | 133.8 | 36.3 | 3.690 |
| router | 1 | 36.9 | 48.7 | 0.758 |
| router | 512 | 467.0 | 419.6 | 1.113 |
| router | 1024 | 798.1 | 753.1 | 1.060 |
| experts | 1 | 213.6 | 277.3 | 0.770 |
| experts | 512 | 16117.1 | 14038.5 | 1.148 |
| experts | 1024 | 27522.2 | 27798.3 | 0.990 |
| relu2_4096 | 1 | 1.6 | 12.0 | 0.135 |
| relu2_4096 | 512 | 19.8 | 128.4 | 0.154 |
| relu2_4096 | 1024 | 41.2 | 242.6 | 0.170 |
| relu2_12288 | 1 | 1.9 | 12.4 | 0.157 |
| relu2_12288 | 512 | 62.2 | 390.6 | 0.159 |
| relu2_12288 | 1024 | 123.8 | 1178.6 | 0.105 |
| gdp_conv | 1 | 2.9 | 56.6 | 0.051 |
| gdp_conv | 512 | 330.2 | 886.9 | 0.372 |
| gdp_conv | 1024 | 732.9 | 1908.0 | 0.384 |
| gdp_rec | 1 | 9.6 | 96.2 | 0.100 |
| gdp_rec | 512 | 1243.8 | 4051.2 | 0.307 |
| gdp_rec | 1024 | 2476.6 | 8287.8 | 0.299 |
| gated_norm | 1 | 2.8 | 8.8 | 0.320 |
| gated_norm | 512 | 54.8 | 70.1 | 0.781 |
| gated_norm | 1024 | 112.1 | 113.6 | 0.986 |
| hc_read | 1 | 6.1 | 8.6 | 0.715 |
| hc_read | 512 | 45.7 | 130.8 | 0.349 |
| hc_read | 1024 | 124.1 | 249.9 | 0.497 |
| hc_write | 1 | 2.0 | 16.0 | 0.125 |
| hc_write | 512 | 56.6 | 4173.1 | 0.014 |
| hc_write | 1024 | 218.6 | 8375.5 | 0.026 |
| dsa_attn | 1 | 1519.1 | 62.5 | 24.300 |
| dsa_attn | 512 | 17279.8 | 7552.3 | 2.288 |
| dsa_attn | 1024 | 33673.3 | 15474.6 | 2.176 |
| indexer | 1 | 203.8 | 31.4 | 6.498 |
| indexer | 512 | 3600.6 | 1344.9 | 2.677 |
| indexer | 1024 | 6744.6 | 2677.6 | 2.519 |
| kv_write | 1 | 3.3 | 7.6 | 0.434 |
| kv_write | 512 | 5.6 | 32.3 | 0.174 |
| kv_write | 1024 | 7.6 | 54.4 | 0.140 |
