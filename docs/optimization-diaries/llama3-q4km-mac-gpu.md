# Optimization diary: Llama 3.1 8B Q4_K_M (llama.cpp GGUF), Mac GPU (M2 Max)

The GGUF Q4_K_M port (docs/impl-notes/llama3-gguf-port-plan.md "Q4_K_M (F)"). Every experiment, wins and failures,
newest last.

Starting point (2026-11-19): the Q8_0 port's graph and kernels with BITS = 41 (Q4_K) / 61 (Q6_K) per matrix
(formats.json), the weights repacked planar at fold time (Q4_K: pair-order nibbles + a meta plane; Q6_K: low nibbles,
a 2-bit high plane, a 20-byte meta per 256), exact f32 per-sub-block scales. Kernel details: kernel-q8-gemm-gemv.md.

## 2026-11-19 · baselines and first run
- llama.cpp b12125 (the only framework with K-quants; MLX has none): prefill 52.05 / 274.41 / 1312.92 / 5678.31,
  decode 29.84 / 31.56 / 30.71 / 36.05 ms (recorded).
- lokinfer first run (not recorded): prefill 44.42 / 246.64 / 908.24 / 4017.97, decode 24.16 / 24.75 / 26.95 / 31.10:
  ahead on 8 / 8, but decode is at ~56 % of the bandwidth ceiling (4.9 GB per token).

## 2026-11-28 · decode profile: the Q4_K scale decode is a third of the step
- prof-lokinfer, decode C=128: e2e 24.80 ms, speed of light 13.40 (54 %). rmsnorm_gemm_swiglu_q4k (gate|up GEMV)
  12.19 ms at 193 GB/s (51 % of 375), gemm_add_q4k 3.78 at 245, gemm_add_q6k 2.95 at 264, rmsnorm_gemm_q4k 2.48 at 186.
- lk_q4k_gemv_ks_*v32 (one Q4_K sub-block = 32 values = 16 bytes per lane per row and step, one scale decode per lane
  and row: llama.cpp kernel_mul_mv_q4_K_f32's per-thread layout, read in mul_mv.metal): tune 5 rounds, 4x2v32 25.40
  vs 4x4 (old default) 27.02 ms (-6 %; the tune's overhead protocol reads higher than run). Not the main cost.
- Timing hack (lk_q4k_so returning d, a constant offset: wrong output, timing only): e2e 24.80 -> 16.64 ms; the
  SwiGLU GEMV 6.43 ms at 366 GB/s (98 % SOL), gemm_add_q4k 350 GB/s. The packed 6-bit get_scale_min_k4 decode (half2
  load, 2-4 byte loads, shifts, a divergent branch per lane) costs ~8 ms per token.
- Fix: the fold unpacks the scales / mins: Q4_K meta = {f16 d, f16 dmin, (u8 sc, u8 m) x 8} per 256 values (20 bytes
  instead of 16: +2.8 % of the Q4_K bytes, lossless); lk_q4k_so = one half2 + one uchar2 load and a float2 multiply.
  Fold version 2 (DONE holds "2"). Kernel tests 207 passed. In-model numbers: next entry.

## 2026-11-28 · fold v2 (unpacked Q4_K scales): decode -31 %
- prof run decode C=128: e2e 24.80 -> 17.12 ms (4x2v32; 4x4 17.74). SwiGLU GEMV 6.74 ms at 366 GB/s (98 % SOL),
  gemm_add_q4k 356 GB/s, rmsnorm_gemm_q4k (qkv) 261 GB/s. Speed of light 13.90 ms: now 81 %.
- Left: the Q6_K GEMVs (gemm_add_q6k 2.93 ms at 266 GB/s, lm_head_last_q6k 1.52 at 286, rmsnorm_gemm_q6k (v) 0.56
  at 99) and the qkv GEMV (1.86 at 261).
- mac-gpu runtime_options: f16.q4k_gemv = 4x2v32.
- Mac Q6_K timing stub (lk_q6k_hdot16 -> 0): decode C=128 17.12 -> 16.42 ms (gemm_add_q6k 266 -> 314 GB/s, lm_head_last_q6k 286 -> 385): the high-bit dot is ~0.7 ms of ALU; parked behind the iPhone decode work (the Mac is ~43 % ahead of llama.cpp).
- Masked Q6_K high-bit dot (x pre-scaled by 16 * 2^-(8i + 2t) once per step; per row h & mask -> float -> fma, no shifts / byte extracts; llama.cpp mul_mv_q6_K's mask idea): decode C=128 17.12 -> 16.64 ms (stub floor 16.42); gemm_add_q6k 266 -> 308 GB/s, lm_head_last_q6k 286 -> 326. Kernel tests 207 passed.

## 2026-11-28 · fused qkv on the Mac, certified head analysis
- lk_qkv_rmsi_gemv (decode rmsnorm + q|k Q4_K + v in one dispatch, 4x4, 16 values per lane), 2 rounds each:
  fused 16.32 / 17.85 ms vs separate 16.35 / 17.26 (round 2 noisy: concurrent iPhone builds); kernels: fused
  1.36 (q4k+q6k) + 1.17 (q4k) = 2.54 ms at 184-199 GB/s vs separate 1.84 + 0.54 + 0.06 concat = 2.44 ms: no gain on
  the Mac (the M2 Max wants 32 values per lane, and the folded rmsnorm costs ALU per step). Per-device decision after
  the iPhone A/B.
- Certified Q6_K head (offline on the goldens, 180 decoded positions per size, the slack of lk_f16o_cert_screen):
  a 4-bit top-plane screen is too loose (8B median 1802 candidates, 130 / 180 tokens over the 256 cap: 1.42x the dense
  bytes); a 5-bit screen is clean (8B median 11, max 352; exact argmax always a candidate) but reads 0.86x the dense
  head: ~-1.3 % of the 8B decode. Parked.
- Certified Q6_K head (q6h layout, 5-bit screen + exact rescore; fold v3): kernel tests (random, near-ties, duplicates,
  > 512-row fallback, exact ties with ulp-different sums) pass; 3B Mac greedy = goldens with it on and off; 8B model
  tests 8 / 8 (+ token-io decode with it on). Mac default off (model.qk_cert_head = 0) until the prof A/B.

## 2026-11-28 · the q6h head on the Mac: reverted for the 8B
- Certified q6h head on the Mac, prof run C=128, 2 rounds: cert on 19.35 / 19.76 vs off 17.28 / 17.32 ms (the screen
  kernel at 73-107 GB/s), and even the q6h DENSE head read 221-251 GB/s (1.73-1.98 ms) vs the q6k head's 326-350
  (1.24-1.33): the q6h layout is a Mac regression. The 8B never runs on the iPhone, so the q6h layout is now only for
  CERT_HEAD_SIZES = (3b-q4_k_m,): the 8B refolds to version 4 with its q6k head: decode 16.63 ms again (head 1.24 ms,
  350 GB/s). tests/models/test_llama3_q4km.py --run-slow 8 passed, test_qk_gpu.py 253 passed.
