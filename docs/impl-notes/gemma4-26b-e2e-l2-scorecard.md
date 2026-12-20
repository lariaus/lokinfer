# Gemma 4 26B-A4B E2E explode: Level 2 forward-pass scorecard (Mac GPU, G26X.6)

Shapes = the Level 1 E2E shapes (docs/impl-notes/gemma4-26b-e2e-l1-scorecard.md): prefill chunks T@P (a T-token chunk
over P cached tokens, llama-bench `pp T @ d P`) and decode positions C. Tools: bench/models/bench_gemma4.py and
bench_gemma4_baselines.py `--case e2e` (one process per engine, every case in turn), balanced rounds with
bench/l2/qwen38_fwd.py `--model gemma4moe` (ours / REF / REF / ours, LOKINFER_BENCH_WARM_S=6). llama.cpp: best of
ubatch 512 / 2048 per prefill cell; MLX: mlx-lm with its own router convention, cache restored to P after every call.

## First pass (2026-12-19 21:45-21:55, one process per engine, 1 s warm-up; ms per call, lower = better)

| case | lokinfer | llama.cpp | MLX | ours / fastest |
|---|---|---|---|---|
| prefill 51@1180 | 101.03 | 137.97 | 202.05 | 0.732 |
| prefill 128@0 | 167.44 | 170.80 | 258.00 | 0.980 |
| prefill 256@0 | 296.81 | 345.91 | 542.42 | 0.858 |
| prefill 1024@0 | 1035.56 | 1198.03 | 1754.35 | 0.864 |
| prefill 1024@1024 | 1099.16 | 1401.56 | 1903.67 | 0.784 |
| prefill 1024@3072 | 1155.30 | 1620.64 | 2064.21 | 0.713 |
| prefill 1024@5120 | 1201.41 | 1953.87 | 2085.22 | 0.615 |
| prefill 1024@7168 | 1269.75 | 2265.33 | 2216.85 | 0.573 |
| decode C=128 | 10.45 | 11.17 | 16.70 | 0.936 |
| decode C=383 | 15.02 | 11.35 | 17.91 | 1.323 |
| decode C=1023 | 11.12 | 12.18 | 19.80 | 0.913 |
| decode C=1535 | 11.17 | 12.43 | 18.13 | 0.899 |
| decode C=2175 | 11.50 | 12.29 | 18.59 | 0.936 |
| decode C=8319 | 12.49 | 13.53 | 19.48 | 0.923 |

Sanity: decode C=383 15.02 ms is off-trend (10.45 at C=128, 11.12 at C=1023); re-run 10.90 / 10.76. prefill 128@0
re-run after decode cases: 212.7 / 286.0 ms (vs 167.4): the clock state after the previous case moves single runs by
tens of percent, so the doubtful cells (128@0, every decode) go through balanced rounds with the sustained warm-up.

## Balanced round vs llama.cpp (2026-12-19 21:57-22:02, bench/l2/qwen38_fwd.py --model gemma4moe, ours / llama.cpp / llama.cpp / ours, LOKINFER_BENCH_WARM_S=6)

| case | ours ms | llama.cpp ms | ours / llama.cpp | runs (ours; ref) |
|---|---|---|---|---|
| prefill 128@0 | 179.34 | 171.38 | **1.046 (loser)** | 180.4, 178.2; 172.4, 170.3 |
| decode C=128 | 9.88 | 11.25 | 0.877 | 10.1, 9.7; 11.2, 11.3 |
| decode C=383 | 10.26 | 11.57 | 0.886 | 10.6, 9.9; 11.8, 11.3 |
| decode C=1023 | 10.14 | 12.67 | 0.800 | 10.4, 9.9; 13.3, 12.0 |
| decode C=1535 | 10.59 | 12.59 | 0.841 | 11.0, 10.2; 12.8, 12.3 |
| decode C=2175 | 11.16 | 12.48 | 0.895 | 11.1, 11.2; 12.6, 12.4 |
| decode C=8319 | 12.18 | 13.53 | 0.900 | 12.4, 11.9; 13.7, 13.3 |

L2 status (22:02): 13 / 14 ahead; loser: prefill 128@0 1.046 (every Level 1 kernel at 128 rows wins: the gap is
outside the raced kernels). Next: the per-kernel table of our 128@0 forward pass.

## The 128@0 "loser" was an unmatched clock state (2026-12-19 22:02-22:36)

Re-run 22:17-22:22 (2 rounds, same protocol): 128@0 1.063 (178.8 vs 168.3), 51@1180 1.000 (120.7 vs 120.7). The
experts are not the cause: new L1 cell moex (experts only on real routing captured from a prompt): 0.835 vs llama.cpp,
0.770 vs MLX at 128@0. A Metal System Trace of each engine's own benchmark process (per-call GPU busy) showed both
engines slow ~20 % once the GPU has run ~5 s of sustained work: ours 146 ms per call for 30 calls, then 175-183;
llama-bench 167 ms for 36 reps, then 195-203. Our timeit (and MLX's) timed after a 6 s warm-up; llama-bench -r 5 timed
its first second. Matched states: 0.87 (fast vs fast) / 0.89 (sustained vs sustained). Fix: the llama.cpp runner
honours LOKINFER_BENCH_WARM_S (reps sized by a -r 5 pass; samples count only after W s of back-to-back reps).

Matched round 22:38-22:43 (1 round): 128@0 0.973 (204.7 vs 210.4; ours 183.7, 225.7; ref 206.2, 214.6), 51@1180 0.922
(137.1 vs 148.7). The thermal drift across processes is large (ours 183.7 -> 225.7 in one round), so the record needs
the balanced round over all 14 cases (below).

## L2 record: matched balanced round, all 14 E2E shapes (2026-12-19 22:39-23:09): 14 / 14 won vs llama.cpp

bench/l2/qwen38_fwd.py --model gemma4moe --ref llama.cpp, LOKINFER_BENCH_WARM_S=6 on every engine (llama.cpp runner:
samples after 6 s of back-to-back reps), one round ours / llama.cpp / llama.cpp / ours; ratio = median ours / median
llama.cpp. MLX: 1.5-2.2x slower than ours on every cell of the first pass (same 6 s warm-up), not re-raced.

| case | ours ms | llama.cpp ms | ours / llama.cpp | runs (ours; ref) |
|---|---|---|---|---|
| prefill 51@1180 | 130.91 | 157.81 | 0.829 | 122.5, 139.3; 163.0, 152.7 |
| prefill 128@0 | 191.66 | 228.91 | 0.837 | 176.4, 206.9; 233.6, 224.2 |
| prefill 256@0 | 323.59 | 376.44 | 0.860 | 301.6, 345.6; 381.3, 371.6 |
| prefill 1024@0 | 1142.05 | 1357.72 | 0.841 | 1063.6, 1220.5; 1400.3, 1315.1 |
| prefill 1024@1024 | 1199.74 | 1573.44 | 0.762 | 1116.2, 1283.3; 1581.8, 1565.1 |
| prefill 1024@3072 | 1250.12 | 1748.63 | 0.715 | 1156.3, 1344.0; 1792.2, 1705.0 |
| prefill 1024@5120 | 1316.33 | 1988.87 | 0.662 | 1217.0, 1415.7; 1997.0, 1980.7 |
| prefill 1024@7168 | 1372.59 | 2263.53 | 0.606 | 1271.7, 1473.4; 2210.8, 2316.3 |
| decode C=128 | 12.38 | 14.19 | 0.873 | 9.8, 14.9; 12.9, 15.5 |
| decode C=383 | 11.61 | 14.01 | 0.829 | 10.0, 13.2; 13.4, 14.7 |
| decode C=1023 | 12.61 | 15.00 | 0.841 | 10.7, 14.6; 14.4, 15.6 |
| decode C=1535 | 12.99 | 15.35 | 0.847 | 10.5, 15.5; 14.8, 15.9 |
| decode C=2175 | 14.11 | 15.72 | 0.897 | 10.7, 17.5; 15.3, 16.2 |
| decode C=8319 | 15.49 | 16.90 | 0.917 | 11.4, 19.6; 16.8, 17.0 |

Thermal soak over the 30-minute round: the closing ours process ran 10-70 % slower than the opening one (decode most),
both llama.cpp runs sat in between; the ABBA order cancels a linear drift. Thinnest: decode C=8319 0.917, C=2175 0.897.

## G26X.8 surpass: balanced round of the cells the G26X.8 defaults touch (2026-12-20 01:20-01:33): 6 / 6 won

Defaults added since the 14 / 14 record: decode attention split rule (g4.dec_split_keys / g4.dec_min_splits), one-row
router K-split (moe.router_ks 4), size-bucketed expert tiles at >= 1024 rows (moe.grouped_big 64:1024). Same method as
the record (ours / llama.cpp / llama.cpp / ours, LOKINFER_BENCH_WARM_S=6).

| case | ours ms | llama.cpp ms | ours / llama.cpp | record before | runs (ours; ref) |
|---|---|---|---|---|---|
| prefill 1024@0 | 1217.83 | 1469.58 | 0.829 | 0.841 | 1061.9, 1373.8; 1237.6, 1701.5 |
| prefill 1024@3072 | 1286.48 | 1989.84 | 0.647 | 0.715 | 1086.3, 1486.6; 1738.6, 2241.1 |
| prefill 1024@7168 | 1370.96 | 2597.42 | 0.528 | 0.606 | 1183.3, 1558.7; 2471.5, 2723.3 |
| decode C=128 | 14.00 | 15.73 | 0.890 | 0.873 | 9.6, 18.4; 12.5, 18.9 |
| decode C=383 | 13.67 | 16.52 | 0.828 | 0.829 | 11.2, 16.1; 12.8, 20.2 |
| decode C=1023 | 14.75 | 17.77 | 0.831 | 0.841 | 11.5, 18.0; 13.5, 22.1 |

The second half of the round drifted hard (the second llama.cpp process 30-50 % slower than the first, the closing ours
up to 1.9x the opening one). The prefill gains hold in both halves. Decode C=128 reads 0.890 against the record's 0.873,
but its opening pair reads 0.77, so the drift sets the median ratio; re-measure it on a quiet machine before it counts.

## G26X.8: balanced round after the full-tile expert kernels + global decode splits (2026-12-20 02:44-02:59): 7 / 7 won

| case | ours ms | llama.cpp ms | ours / llama.cpp | runs (ours; ref) |
|---|---|---|---|---|
| prefill 1024@0 | 1108.44 | 1653.70 | 0.670 | 952.1, 1264.8; 1614.6, 1692.8 |
| prefill 1024@3072 | 1210.58 | 2124.39 | 0.570 | 1068.7, 1352.5; 2138.1, 2110.7 |
| prefill 1024@7168 | 1309.31 | 2709.43 | 0.483 | 1178.1, 1440.5; 2831.2, 2587.7 |
| decode C=1023 | 14.44 | 21.74 | 0.664 | 10.7, 18.2; 18.2, 25.3 |
| decode C=1535 | 14.07 | 22.33 | 0.630 | 10.6, 17.5; 19.4, 25.3 |
| decode C=2175 | 14.32 | 22.52 | 0.636 | 10.8, 17.9; 19.8, 25.3 |
| decode C=8319 | 15.24 | 24.63 | 0.619 | 11.4, 19.0; 22.5, 26.8 |

The machine degraded after the opening ours process: both llama.cpp processes decoded at 18-27 ms (13-15 ms on a
quiet machine) and the closing ours at 17.5-19 ms (10.6-11.4 opening). The decode ratios are flattered by the drift
and are not a record; the prefill gains show in the opening process (1024@0 1062 -> 952 ms vs the 01:20 round). Two
stray root `powermetrics --samplers gpu_power -i 200` samplers (left over from a power measurement, not killable
without a password) ran through this and the 01:20 round.

## G26X.8: balanced round after moe.single_max 3 (2026-12-20 05:17-05:29): 4 / 4 won

| case | ours ms | llama.cpp ms | ours / llama.cpp | runs (ours; ref) |
|---|---|---|---|---|
| prefill 51@1180 | 133.68 | 181.20 | 0.738 | 100.3, 167.1; 153.0, 209.4 |
| prefill 128@0 | 213.13 | 226.09 | 0.943 | 168.8, 257.5; 203.5, 248.7 |
| prefill 256@0 | 350.32 | 373.43 | 0.938 | 289.7, 411.0; 331.0, 415.9 |
| prefill 1024@0 | 1156.71 | 1471.53 | 0.786 | 948.1, 1365.3; 1239.0, 1704.0 |

Drift again: the closing ours process ran 1.4-1.7x the opening one, so the medians mix clock states. The opening
pair (both engines fresh) reads 128@0 168.8 vs 203.5 (0.83), 256@0 289.7 vs 331.0 (0.88), 51@1180 100.3 vs 153.0.


The moe.single_max 3 default behind this round was turned off again at 06:15: with the package re-exported it fails
the medium greedy golden (token 31, router gap 2.05e-3 over the 1e-3 tolerance). The prefill cells at the shipped
default are the 02:44 round's and the earlier rounds'.

## G26X.8: balanced decode round after f16.q40_gemv 4x4s (2026-12-20 06:13-06:16): 3 / 3 won

Shipped defaults (q40_gemv 4x4s, single_max 0), package re-exported, 6 s sustained warm-up.

| case | ours ms | llama.cpp ms | ours / llama.cpp | runs (ours; ref) |
|---|---|---|---|---|
| decode C=128 | 9.89 | 12.72 | 0.777 | 9.0, 10.8; 12.5, 12.9 |
| decode C=1023 | 10.08 | 13.44 | 0.750 | 9.7, 10.4; 13.4, 13.5 |
| decode C=8319 | 11.27 | 14.66 | 0.768 | 10.5, 12.1; 14.6, 14.8 |

Opening ours vs opening ref (both fresh): 0.716 / 0.729 / 0.720 (0.877 / 0.800 / 0.900 in the first balanced round).

## G26X.8: balanced prefill round at moe.single_max 1 (2026-12-20 06:53-07:06): 4 / 4 won

| case | ours ms | llama.cpp ms | ours / llama.cpp | runs (ours; ref) |
|---|---|---|---|---|
| prefill 51@1180 | 152.31 | 182.84 | 0.833 | 158.1, 146.5; 187.3, 178.4 |
| prefill 128@0 | 231.38 | 268.67 | 0.861 | 241.1, 221.7; 273.5, 263.8 |
| prefill 256@0 | 381.25 | 439.30 | 0.868 | 394.6, 367.9; 448.3, 430.3 |
| prefill 1024@0 | 1249.84 | 1557.84 | 0.802 | 1303.8, 1195.8; 1602.8, 1512.8 |

mediaanalysisd ran at ~110 % CPU through the first three processes (both engines ~1.3x slower than at 05:17); paused
by hand for the last one. The L2 harness now pauses the background ML daemons for its rounds, as the E2E one does.

## Decode round after the hoisted end-of-layer norm + vectorized attention merge (2026-12-20 09:11-09:17): 3 / 3 won

bench/l2/qwen38_fwd.py --model gemma4moe --ref llama.cpp, LOKINFER_BENCH_WARM_S=6, ours / llama.cpp / llama.cpp / ours.
Strong in-round drift (our closing run 1.45x our opening one at C=128; llama.cpp's second run +0-19 %): the opening
pairs read 0.665 / 0.754 / 0.718.

| case | ours ms | llama.cpp ms | ours / llama.cpp | runs (ours; ref) |
|---|---|---|---|---|
| decode C=128 | 10.70 | 13.07 | 0.819 | 8.73, 12.66; 13.13, 13.00 |
| decode C=1023 | 12.37 | 14.73 | 0.840 | 10.42, 14.32; 13.82, 15.64 |
| decode C=8319 | 13.92 | 16.48 | 0.845 | 10.82, 17.02; 15.07, 17.88 |

**Final (2026-12-20 10:20, phase closed by the user): 7 / 7 won** (prefill rows as recorded above, decode 0.82-0.85).
