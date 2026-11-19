# Optimization diary: Llama 3.2 3B 4-bit (MLX affine 4-bit), iPhone GPU

The Llama 3 4-bit port's iPhone model (docs/impl-notes/llama3-q4-port-plan.md). Every experiment, wins and failures,
newest last.

Current state (2026-11-18, port in progress): the 8-bit port's iPhone graph with the `*_q4_opt` ops (the q8 kernels
with BITS = 4: tensor-op GEMM at 17-1024 rows + split SwiGLU, few-row MMA at 2-16, K-split GEMV, certified head on
the token-io decode, full GQA). Baselines recorded below; lokinfer numbers to come. Kernel details:
kernel-q8-gemm-gemv.md (the 4-bit entries), kernel-decode-attention.md.

## 2026-11-18 · baselines · recorded
- llama.cpp Q4_0 (llamacpp-ios --llama-llm; GGUF = llama-quantize Q4_0 of the f16 GGUF of
  meta-llama/Llama-3.2-3B-Instruct, the tied output kept q6_K by llama-quantize; verify differs from the q4 goldens:
  another 4-bit quantization): prefill 16 / 128 / 512 / 2048 = 53.69 / 118.90 / 431.90 / 1844.83 ms, decode C=128 /
  1024 / 4096 / 8192 = 19.74 / 20.59 / 23.46 / 27.73 ms.
- MLX Swift (llama3-mlx-swift on the mlx-community 4-bit dir itself; verify = the goldens: match): prefill 86.48 /
  116.74 / 349.60 / 1403.03, decode 18.06 / 19.11 / 22.31 / 26.88 ms (C=8192 runs at 4 bits; it died at 8).
- Fastest per case: prefill 16 llama.cpp; 128 / 512 / 2048 MLX Swift; decode MLX Swift (18.06 ms = ~100 GB/s on
  1.81 GB per token). MLX Swift is much stronger at 4 bits than at 8 (8-bit 3B: 387.4 / 1508.0 / 32.8 ms).
- The first run of both died at load with signal 9: the LokiHost watchdog (scripts/ios_deploy.sh) relaunches LokiHost
  with --terminate-existing when it isn't running, killing the baseline app. Stop it first
  (`pkill -f lokinfer-ios-watchdog`); reinstall LokiHost.app + `--serve` afterwards.

## 2026-11-18 · first lokinfer run (the 8-bit port's iPhone paths + f16.q4_gemv 4x4) · baseline for the iPhone work
- Verify short / medium: 64 tokens identical. Prefill 16 / 128 / 512 / 2048 = 39.04 / 101.60 / 382.19 / 1381.41 ms
  (ahead at 16 / 128 / 2048; 512 9 % behind MLX Swift 349.60), decode (certified head) 18.52 / 19.62 / 22.95 / 27.24
  (2-3 % behind MLX Swift 18.06 / 19.11 / 22.31 / 26.88).
- f16.q4_gemv on the phone (decode C=1024 / 4096): 4x4 19.51 / 22.91, 2x4 19.58 / 23.02, 4x2 21.69 / 23.50, 8x2
  20.95 / 23.82 -> 4x4 (as the Mac).
- Profile decode C=1024 (dense head): GEMVs 107 GB/s = 95 % of the 112 GB/s peak, qkv 90 GB/s (80 %), attention 80
  GB/s, LM head 2.0 ms at 110 GB/s; GPU busy 100 %.

## 2026-11-18 · dense LM head + argmax on the token-io decode at 4 bits · kept
- Idea: the certified head's 6-bit screen tables (codes 0.30 GB on the 3B's 128256 x 3072 head) are bigger than the
  4-bit head itself (0.22 GB + scales): at 4 bits screening costs more bytes than it saves.
- Method: token-io graph with lm_head_last_q4_opt + argmax_f32_gpu vs lm_head_argmax_cert_q4_opt (LLAMA3_Q4_CERT_HEAD
  env A/B), 2 alternating rounds, separate processes, bench_llama3_iphone --token-io.
- Result (C=128 / 1024): dense 17.94 / 18.87, 17.73 / 18.90 ms; certified 18.68 / 19.72, 18.69 / 19.80 ms (-4.5 %).
  Tokens identical (verify short).
- Decision: 4-bit token-io = dense head + argmax (models/llama3/model.py); the 8-bit port keeps the certified head.
  Retry a screen at 4 bits only with tables smaller than the head (e.g. 2-3-bit codes with a provable bound).

## 2026-11-18 18:50: measured iPhone DRAM ceiling + access-pattern probe (prof-lokinfer peaks / access-pattern)

- Idea: before more prefill-512 work, measure what the phone's memory system gives a streaming read, and what a
  per-row read order costs vs a tiled one (metal-perf's probe; the tensor-op loader reads per-row fragments).
- Measured (GPU timestamps, serialized, medians): read 110-112 GB/s at 16 K-1 M threads (111.7 peak; 4 x 128 MiB
  rotated, > 32 MB SLC); access pattern 34816 x 2560 B: row-wise 81 GB/s, tiled 110 GB/s (73 %), flat over 16-128 B
  per lane step. Mac for reference: 363.6 read, 268 vs 355 (76 %).
- Reading: decode is at the ceiling (GEMVs 103-111 GB/s, the LM head 111). Prefill 512 is compute-bound at 3B, so the
  73 % is an upper bound on what a tiled weight repack could save in the loader's memory phase, not a prediction;
  next: run `prof-lokinfer access-pattern -d iphone-gpu --rows <N> --row-bytes <K/2>` at the real 3B GEMM shapes and
  compare with the prefill kernels' GB/s in a profile before writing a repack.

## 2026-11-18 20:00-20:45 · prefill 512: shared-B tile (reverted), gate-up paired SwiGLU (kept), 64 x 64 tiles (kept)
- Profile (prof-lokinfer, prefill 512, 371 ms): 98 % in the three 4-bit tensor GEMMs, compute-bound at 3.7-4.0
  TF/s (the 8-bit ones ran 7.7: the nibble unpack halves the throughput); the SwiGLU op 187 ms at 3.72 TF/s (its split
  path writes and re-reads a float [512, 2N] intermediate, ~1.9 GB per call). The access-pattern probe does not apply:
  6-10 GB/s, compute-bound. Online: MLX #3251 / llama.cpp / vLLM switch fused dequant to dequant+GEMM by batch size;
  for this model that costs ~113 ms of extra traffic: not tried.
- Shared-B tile at 4 bits (lk_f16t_gemm[_swiglu]_q4s_nax[_f32], one dequant per 128 rows; hypothesis: the nibble
  dequant is expensive enough to pay for sharing, unlike int8): 376.4 vs 501.1 ms: reverted (option, off).
- Fused SwiGLU tensor kernel at 4 bits (f16.q8_swiglu_split = 0): 717 ms: no.
- Gate-up paired SwiGLU tensor kernel (lk_f16t_gemm_gu_q4_nax_hd, f16.q4_swiglu_gu): 64 x 128 tile = 64 output
  columns, simdgroups 0-1 on gate rows j0.., 2-3 on up rows N + j0..; silu * mul through 16 KB threadgroup memory.
  Prefill 512 376.4 -> 352.2 ms (-6.4 %), 128 101.1 -> 96.1 (-5 %); SwiGLU now 4.25 TF/s. Kept (iPhone default <= 1024).
- 64 x 64 tiles for the plain tensor GEMMs (f16.q4_tensor_tile; 2x the threadgroups at N = 3072 / 5120): 512 355.0 ->
  347.8 (-2 %), 128 96.4 -> 94.2 (-2.3 %). Kept.
- Recorded (thermal nominal, verify OK): prefill 16 / 128 / 512 = 36.46 / 92.71 / 344.92 ms; MLX Swift re-run in the
  same window: 512 349.2 / 348.8, 128 116.9. All 8 iPhone cases ahead. Op tests on the phone: 827 passed.
- 20:45-20:55: a warm-phone run had recorded prefill 2048 = 1418.4 (behind MLX Swift 1403.0: the dashboard showed 7 / 8
  until the re-record); cool re-record 1357.88 (neither change touches the > 1024-row path: thermal). v32 GEMVs on
  the phone (decode C=1024, alternating): 4x4 18.74, 4x2v32 18.78, 4x4v32 21.12 ms -> the iPhone keeps 4x4.

## 2026-11-18 21:15-22:00 · re-baseline vs MLX main (PR #4682); prefill 16 on 16-row tensor tiles · kept
- MLX Swift on MLX main (14dc9c6, split-K NAX quantized matmul): prefill 22.60 / 99.55 / 337.78 / 1373.92, decode
  18.06 / 19.08 / 22.29 / 26.72 (verify = goldens) -> lokinfer behind at prefill 16 (36.46) and 512 (344.92). The
  MLX release build (3.33.0) is as fast as the old baseline but its tokens now differ from the goldens.
- Prefill 16 profile: the few-row simdgroup-MMA kernels at 46-49 GB/s (latency-bound). Tensor path at 16 rows on the
  64-row tiles: 52 ms (3/4 of each tile wasted). New 16-row tiles (lk_f16t_gemm_q4_nax_16x64_hd + a 16-row gate-up
  paired kernel; f16.q4_tensor_small_rows = 16): 36.45 -> 23.45 ms (A/B), recorded 23.35 (verify short / medium OK).
  Kernels now 79-84 GB/s = the row-wise access-pattern ceiling measured on this phone (81 GB/s).
- 32-column tiles (2x threadgroups): 23.54 vs 23.59: no. Parallelism is not the limit; the 2-byte-per-lane fragment
  reads are. Next: a tiled / cooperative weight loader (110 GB/s pattern) for the small-M kernels.
- 22:05-22:25 · staged 4-bit tensor kernels (lk_f16t_gemm[_gu]_q4st_nax_m16 / _m64, f16.q4_staged_max_rows; MLX main's
  QuantizedBlockLoaderStaged structure: contiguous 16-byte weight fetches per thread, next step prefetched into
  registers, double-buffered padded threadgroup tile, 16-row simdgroups; op tests on the phone pass): prefill 16
  23.33 -> 30.41 ms, 512 348.2 -> 751.7 ms: reverted (option, off). The third staged / shared-tile port to lose
  1.3-2.2x on this phone (w12 staged 11-11, q8s / q4s shared tiles): the threadgroup-tile path of our tensor-op
  fragments (lkt_fload_tg72 + lkt_fmma) costs far more than MLX's (its NAX loads / mpp fragments from threadgroup
  memory). Next step = research, not another variant: read how MLX's qmm_t_nax_staged_impl feeds the tensor ops
  from threadgroup memory (fragment load instructions, layout), and compare instruction counts if a non-MPP path exists.

## 2026-11-18 22:30-23:00 · MLX's source studied line by line; the staged kernel re-done · kept (17-1024 rows)
- Study (MLX main quantized.cpp / quantized_nax.h / steel nax.h): (1) the fragment layer is the same as ours (16x32x16
  matmul2d, same lane coordinates: our tensor kernels came from it); (2) for f16 activations with aligned N, MLX runs
  qmm_t_nax_staged_impl at EVERY M (bm 64, 4 x 16-row simdgroups, flat 128 threads; split-K only when the grid is
  small), so its staged structure is what gives 22.6 / 337.8 ms; our staged port's 30.4 / 752 was a port defect.
- Differences found: our port loaded activations with lkt_fload_safe (per-element guards: scalar loads) where MLX
  loads half4s from row pointers clamped once; it ran the MMAs in simdgroups without rows (MLX skips them); and it
  fetched / stored through lambdas capturing thread arrays by reference (spill-prone; the w12 staged port had the
  same pattern and the same 2x loss).
- v2 of lk_f16t_gemm[_gu]_q4st_nax (those three fixed; gate-up pairing and our exact dequant kept): prefill 512 346.8
  -> 315.5 ms (-9 %), 128 93.7 -> 83.4 (-11 %); 16 rows: 25.3 (m16) / 24.6 (m64, MLX's choice) vs 23.6 on the 16-row
  tiles; 2048 (warm phone): 1846 -> 2087. Default: staged for 17-1024 rows (f16.q4_staged_min_rows / _max_rows).
- Lesson: when a port of a known-fast structure loses 2x, diff it against the source before concluding the
  structure does not suit our kernels (it was the third such conclusion, and it was wrong).

## 2026-11-19 09:15-09:40 · prefill 16: a few-row tensor "GEMV" after MLX's affine_qmv_nax · kept
- Study: MLX main routes 6-16 rows on NAX to affine_qmv_nax (#4781): the fragment's k index is permuted so each lane
  owns 32 contiguous values of its two rows per 128-k step (one 16-byte load per row; a matmul only needs A and B
  to agree on the permutation), no threadgroup staging, no barrier in the K loop, 8 simdgroups split K and reduce
  through threadgroup memory.
- lk_f16t_gemv[_gu]_q4_nax[_hd] (our format, our exact dequant, gate-up paired SwiGLU; f16.q4_gemv_nax_rows):
  prefill 16 23.75 -> 20.81 ms (-12 %). Op tests on the phone pass.
- Recorded (cool, verify short / medium OK): prefill 20.81 / 80.58 / 309.26 / 1350.33 ms vs MLX Swift main 22.60 /
  99.55 / 337.78 / 1373.92: 8 / 8 on the iPhone against MLX main. Op tests on the phone: 979 passed.

