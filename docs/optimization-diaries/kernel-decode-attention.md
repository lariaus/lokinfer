# Kernel: decode attention (T = 1), `lk_f16o_attn_decode` + combine (kernels/gpu/f16_fused.metal)

Current state (2026-11-13): key-split (auto splits = ceil(n / 128) capped at 16; iPhone 512 keys per split above
4096), 8 B per lane, 4 keys' K / V loads issued before the math (UN = 4), duplication-free GQA (2 q heads per
threadgroup), one softmax update per 4-key tile. Mac C = 480 / 4096 / 15600: 19.4-20 / 66 / 204 us per call (100 /
254 / 313 GB/s; the LM head reaches 375). iPhone 103-108 GB/s = at bandwidth. Disassembly: 59 registers, 0 spills.
Research: docs/impl-notes/research-decode-attention.md.
Update 2026-11-17: G = the whole GQA group (<= 4) per threadgroup by default (`f16.attn_decode_full_gqa`; G was 2 / 1,
so 3-head groups read K / V 3x: the Llama 3B iPhone decode C=8192 47.2 -> 40.2 ms); Llama's mac-gpu keeps G = 2.
K / V held as half in registers; keys per step UN = 4 (8 / 16 measured no gain).

## 2026-11-09 / 10 · keys per split 32-512, more splits, UN = 8 / 2 · reverted
- Result: auto + UN = 4 best (UN = 8 +3-10 %, 11 splits +4-7 %, 19 splits no better).

## 2026-11-10 · no combine dispatch (last split merges) · reverted
- Result: 0 % on Mac and iPhone (I2.12).

## 2026-11-10 · SLC prefetch of the next GEMV's weights during attention · reverted
- Result: +0.6 to +3.2 % in-model (P5).

## 2026-11-12 · int32 offsets · reverted
- Result: 59 -> 56 registers, time in noise (I4.21).

## 2026-11-13 · head-major K / V layout ([kv head][pos][hd]) · closed, no gain
- Idea: each threadgroup works on one kv head; token-major gives it 256 B every 2 KB, head-major one contiguous
  stream (MLX's layout).
- Method: address-only prototype (`LKO_KV_HM`: same bytes read, writer unchanged, so timing is valid), A B A with the
  per-kernel profile (scratch attn_dec.sh).
- Result: C = 480 19.8 vs 20.2 / 20.0 us; 4096 66.0 vs 67.8 / 65.7; 15600 204.3 vs 207.1 / 201.3: noise.
- Decision: not built (would also change the caller's KV shape). Retry only if KV goes 8-bit (128 B rows + scales).

## 2026-11-13 · 16-byte K / V loads · not tried (evidence)
- MLX (main and PR 4294) and llama.cpp use 8 B per lane at head dim 128; 16 B only at 256. Skipped.

## 2026-11-13 · 4 keys per simdgroup step (lk_f16o_attn_decode_ne4, llama.cpp's NE = 4) · kept opt-in (Mac: no gain)
- Method: lane = 8 * key group + il, 16 dims (32 B of K and V) per lane, 3-level reductions, per-group online softmax
  merged in-simdgroup (2 shuffle rounds), then the usual cross-simdgroup merge / combine. Tests: GQA attention
  --run-slow 235 passed with it forced (LOKINFER_F16_ATTN_DECODE_NE4=1).
- Result (in-model, process-level A/B, cooled, 2 rounds): C = 480 / 1882 / 4096 +0.5 / +1.1 / +1.3 % median.
  Matches llama.cpp's tuning: NE = 1 on Apple8 (M2), NE = 4 only on Apple10 from 1024 keys.
- Retry: on the iPhone (Apple10) at C >= 1024 (f16.attn_decode_ne4 = 1 in iphone-gpu if it wins there).

## 2026-11-13 · QK-norm + RoPE + KV write folded into decode attention (attention_qkv_opt) · kept (default on)
- Bound first (timing-only hack skipping the qknorm_rope_kv dispatch at T = 1): decode -1.7..-2.3 %.
- Built: op attention_qkv_opt_f16_gpu (qkv, qg, kg, pos, kc, vc) -> out: T > 1 runs the two kernels as before (q via
  a scratch); T = 1 runs lk_f16o_attn_decode_qkr: per threadgroup the 64 RoPE cos / sin, q normalized + rotated into
  threadgroup memory (qknorm_rope_kv's exact roundings), the split holding the new position writes k / v, then the
  unchanged decode body + combine. Output and caches bit-identical to the two-op path (test_attention_qkv_opt, 12
  cases incl. fused off); CPU: the composition in lk.ops.f16. Setting f16.attn_fuse_qkr (default 1).
- Result in-model: -0.3 / -0.6 % at C = 480 / 1882 (median): the per-threadgroup prologue (sin / cos of 64 angles + q
  norm) gives back most of the saved dispatch. Retry: compute the cos / sin table once per step (e.g. in the qkv GEMV
  epilogue's spare threads) if the prologue shows up in a capture.


## 2026-11-14 · I4.52 MLX-style small decode threadgroups (f16.attn_decode_nsg = 4) · no gain on the iPhone
- Source: MLX sdpa_vector_2pass (scaled_dot_product_attention.cpp: 32 blocks per kv head on iPhone-class GPUs,
  threadgroups of 32 x gqa threads) vs ours (8 simdgroups x <= 16 splits).
- Change: setting f16.attn_decode_nsg (4 / 8, default 8) for both decode kernels; tests: test_attention_gqa_decode_nsg
  + test_attention_qkv_opt[nsg 4] (fused vs split bit-identical).
- Result (iPhone, 2 rounds, decode 30 / 111 / 300 s): nsg 4 -0.1 / +0.1 / +0.1 %, + kps 152 (32 splits at C = 4860)
  -0.1 / -0.1 / +0.7 %, + kps 64 0 / +0.4 / +0.7 %. Kept 8. Long-context attention is at ~90 % of peak; the
  split / threadgroup shape is not what limits it.

## 2026-11-17 · settings sweep on the iPhone at head dim 128 (Llama 3.2 3B 8-bit) · nothing kept
- Idea: iPhone 3B decode C=8192 47.1 ms vs llama.cpp 40.8; profile: attention 15.7 ms at 60 GB/s (53 % SOL, +7.3 ms)
  while the GEMVs run at 101-111 GB/s. The kernel had been tuned at head dim 64 (Llama 1B) and on Qwen.
- Result (decode C=4096 / 8192, one process each): ne4=1 37.29 / 46.74, keys per split 256 39.45 / 48.26, baseline
  37.32 / 47.29 ms (the phone at "fair" / "serious" thermal during the sweep).
- Decision: no setting change: the gap was structural (next entry).

## 2026-11-17 · the whole GQA group per threadgroup (G = 3 / 4, f16.attn_decode_full_gqa) · kept (default on), Llama mac-gpu off
- Idea: the host picked G = 2 if (q_heads / kv_heads) is even, else 1: the 3B's 3-head groups ran G = 1, reading
  every K / V row 3 times (4-head groups: twice).
- Change: `lk_f16o_attn_decode_hd{64,128}_g{3,4}` + the setting (default 1: G = the group, <= 4, plain kernel; the
  ne4 kernel keeps G <= 2). Tests: test_attention_gqa_opt + 3B / 1B / 8B decode shapes (314 passed).
- Result: iPhone 3B decode C=4096 / 8192 37.39 / 47.16 -> 36.10 / 40.25 ms (rep 40.21; llama.cpp 36.59 / 40.81).
  iPhone 1B (f16, 4-head groups): C=1024 22.99 -> 23.03, C=8192 26.13 -> 25.37 (-2.9 %). Mac 8B (8-bit, separate
  processes, 2 rounds, C=1024 / 4096 / 16384): G = 2 24.73 / 26.19 / 30.22 vs G = 4 24.97 / 26.22 / 31.55.
- Decision: default 1; models/llama3/runtime_options.json mac-gpu = 0 (the M2 Max serves the second read of a row
  from cache; G = 4 costs registers and threadgroup memory). Retry G = 4 on the Mac only with a lighter merge.
- Refs: B11, docs/kernels/attention.md "Decode GQA groups".

## 2026-11-17 · keys per simdgroup step 8 / 16 (f16.attn_decode_un) · no gain
- Idea: research agent (llama.cpp fa_vec_f16.metal / ggml-metal-ops.cpp; MLX sdpa_vector.h): llama.cpp does not share
  K / V across GQA heads (one q head per threadgroup, repeats from cache) and reaches ~110 GB/s by keeping 32 keys of
  loads in flight per simdgroup step (C = 32, unrolled half4 loads, the softmax once per 32 keys, nwg = 32 interleaved
  splits); MLX 2-pass: TK = 4 rows prefetched, 3 heads as 3 simdgroups of one threadgroup. Ours: UN = 4, K / V held
  as half now (`half kr[UN][PER]`).
- Result: iPhone 3B (full GQA) C=1024 / 8192: UN 4 / 8 / 16 = 32.71 / 32.78 / 32.91, 40.33 / 40.49 / 40.79 ms. Mac
  8B (G = 4): UN 8 25.13 / 27.02 / 33.74 vs UN 4 24.97 / 26.22 / 31.55. Attention tests pass with each UN.
- Decision: UN = 4 stays (option kept). Once each K / V row is read once, more loads in flight only add registers.
  Retry llama.cpp's C = 32 structure (lane = key softmax, interleaved splits) only if attention shows headroom again.

## 2026-11-18 · RoPE + KV write in the Llama decode attention prologue (attention_rope_kv_opt) · kept (Llama 4-bit)
- Idea: Qwen's decode attention already folds QK-norm + RoPE + the KV write into its prologue
  (lk_f16o_attn_decode_qkr); Llama ran rope_kv_opt as a separate dispatch per layer (32 per 8B decode token).
- Change: lk_f16o_attn_decode_qkr<G, NORM = false> (no norm, angles from the f32 inv_freq table in buffer 8: the
  rope_kv kernel's arithmetic), instantiated as lk_f16o_attn_decode_rkv_hd128_g{1..4}; op attention_rope_kv_opt
  (T > 1 or head dim 64: rope_kv + attention as before). tests/kernels/test_attention_rope_kv_gpu.py: output and both
  caches bit-identical to the two-op composition (27 cases: G 1-4, hd 64 / 128, T 1 / 5 / 17, full GQA on / off).
- Result (Mac 8B 4-bit decode C=1024, prof-lokinfer p10, 2 alternating rounds): fused 13.821 / 13.908 vs separate
  14.113 / 14.350 ms (-2.5 %); model tests pass.
- Decision: kept for the 4-bit Llama graph (models/llama3/model.py); to apply to the f16 / 8-bit graphs after their
  own measurement (bit-identical, so only speed is at stake).

## 2026-11-18 · keys per split at long contexts (Mac, Llama 8B shapes) · kept (llama3 mac-gpu rule)
- Method: decode attention microbench (scratch attn_mb.py: 8 layers' distinct caches per call, 32 q / 8 kv heads,
  hd 128, G = 2, 6 interleaved rounds x 30 calls, p10). The earlier sweep (2026-11-09/10) was on Qwen's 2-head groups.
- Result (p10 ms): C=1024 auto 0.347, 768 0.376, 1024 0.375; C=4096 auto 0.721, 768 0.623, 1024 0.670, 2048 0.717,
  4096 0.914; C=16384 auto 2.007, 768 2.010, 1024 1.933, 2048 2.128, 4096 1.995. G = 4 (full GQA) at the same
  shapes: 2.020 / 0.727 vs G = 2 1.935 / 0.691 (G = 2 stays on the Mac).
- Decision: models/llama3/runtime_options.json mac-gpu f16.attn_keys_per_split = "keys<=2048:0; keys<=8192:768;
  *:1024" (results unchanged: a dispatch-size choice). In-model check: the next interleaved rounds.

## 2026-11-18 · one split at short contexts writes the output directly (no combine dispatch) · kept (Llama mac-gpu)
- Idea (research agent: fewer dispatches / barriers per layer): with one key split, lko_attn_combine_head reduces to
  out = half(o / L) (w = exp2(0) = 1); the fused decode kernel writes that itself (`direct`, attention_rope_kv_opt
  only; posFree excluded) and the host skips the combine.
- Tests: test_attention_rope_kv_gpu.py one-split variants bit-identical (50 passed); Qwen's attention_qkv tests pass.
- Result (8B 4-bit decode C=128, rule keys<=256:256 vs auto's 2 splits, prof p10, 2 rounds): 13.288 / 13.446 vs
  13.386 / 13.542 ms (-0.1 ms); the attention op 0.51-0.60 vs 0.78-0.90 ms (profiled).
- Decision: mac-gpu f16.attn_keys_per_split = "keys<=256:256; keys<=2048:0; keys<=8192:768; *:1024".

## 2026-11-18 · settings sweep at Llama shapes + a lane-per-key kernel · nothing kept
- Sweep (attention microbench, 32 q / 8 kv heads, hd 128, p10 ms) at C=4096 (768 keys / split) / 16384 (1024): base
  0.628 / 1.952; UN 8 0.911 / 2.569; nsg 4 (half the keys per split) 0.778 / 2.029; ne4 0.628 / 1.951; ne4 with half
  splits 0.714 / 2.009; G = 4 0.626 / 1.946. G = 4 (rows read once) = G = 2 (rows read twice): not bandwidth-bound.
- Lane-per-key kernel (lk_f16o_attn_decode_lk: one key per lane, whole-row dot products, one simd_max / simd_sum per
  32 keys, P V via one simd_shuffle per key): C=1024 / 4096 / 16384 = 0.767 / 1.321 / 3.796 vs 0.345 / 0.635 / 1.939 ms
  (2x slower: per-lane strided K rows and the serial shuffle loop). Removed.
- Retry the "fewer reductions" idea only with keys spread over a few lanes per key AND coalesced loads (llama.cpp
  fa_vec's NE / 8-lanes layout is what ne4 already is: no gain at these shapes).

## 2026-12-07 · Research before tuning decode attention for the Mac 8B decode C=4096 cell (x1.01 vs MLX)
- llama.cpp tunes its fa-vec (decode attention) per chip with a `ggml-metal-tuning fa-vec` utility into
  `fa_vec_tuned_table`: M2 Max via PR #28015 (b10739), M2 Pro via PR #28122 (b10743); our llama.cpp baseline is b12845,
  so the reference we race on this M2 Max already runs chip-tuned decode attention. MLX v0.32.2 changed how decode
  attention reads K / V for gqa-8. Plan: autotune our own decode-attention knobs (f16.attn_decode_nsg, keys-per-split,
  split count) at the E2E decode key counts with prof-lokinfer autotune (budgeted), lokinfer's own kernels only.
- Decode-attention grid (2026-12-07, prof-lokinfer autotune llama8b_attn_decode_chain, 8 dependent calls, 3 rounds,
  base full_gqa 0; current Mac rule keys<=2048:0 / <=8192:768 / *:1024, nsg 8): nsg 8 best vs current: 1280 keys
  *:512 0.204 vs 0.248 ms (x1.22), 2176 x1.00, 4096 *:2048 0.474 vs 0.506 (x1.07), 8320 x1.00, 16384 *:768 x1.01.
  nsg 4 wins from 2176 keys (0.285 / 0.466 / 1.148 / 2.212 ms) but has an open E2E bug (multiturn-warm decode timed
  388 ms then 4.97 ms per token on 12-01) -> not used until reproduced. Candidate rule (nsg 8): keys<=256:256;
  keys<=2048:512; keys<=3072:768; keys<=6144:2048; *:1024 -> forward-pass A/B (balanced) running.
- Forward-pass A/B of the candidate split rule (balanced new / old / old / new, cooled, decode C=1280 / 1536 / 4096 /
  8320 ms): new 44.29 / 43.30 / 44.50 / 45.28 and 42.36 / 42.53 / 44.56 / 45.30; old 42.31 / 42.55 / 44.60 / 46.21 and
  42.32 / 43.34 / 43.70 / 47.00 -> NEUTRAL (8320 uses the same split in both rules: its 2-3.5 % gap = the noise floor;
  the first arm's 44.29 is an outlier). Attention is too small a share of a decode token at these lengths for the
  chain-level x1.07-1.22 to show. Not adopted. Decode stays at the bandwidth ceiling.

## 2026-12-07 · transpose-reduce decode kernel (f16.attn_decode_tr) · kernel win, forward-pass A/B running
- Why: Mac margin pass. Decode attention alone (8B: 32 q / 8 kv heads, hd 128, 8 dependent calls, the llama3 mac-gpu
  rule) ran at 222 GB/s at C=16384 (0.30 ms / layer vs a 0.186 ms DRAM floor: ~3.7 ms of the 4-bit 21.2 ms token),
  213 GB/s at C=4096.
- Research: Flash-Decoding parallelism at long context (arXiv 2610.28223: "the kernel does not expose sufficient
  parallelism"), split-KV on Metal (arXiv 2610.31479), llama.cpp flash_attn_ext_vec (NE / nwg / reduce; ne4 here
  already copies its layout idea), Apple GPU instruction costs (github.com/philipturner/metal-benchmarks: FFMA32 1,
  shuffle ~2, EXP2 4, SIMD SUM<F32> ~14.5 cycles per simdgroup).
- Tooling first: `prof-lokinfer counters 'attention_gqa llama8b decode pos=16384'` (new kernel-bench case; run the
  worktree's own tools/prof-lokinfer, the ~/.local/bin one points at the main checkout): ALU limiter 79 %, buffer read
  limiter 33 %, compute occupancy 21 % -> ALU-bound, which is why G = 4 (rows read once) never beat G = 2.
  `prof-lokinfer lines` + the disassembly: the key loop = 161 instructions per 4 keys (G = 2): 64 FFMA (the math),
  8 simd_fadd, 10 exp2, 29 integer, 26 others. Weighted by the table: ~300 cycles, 39 % simd_sum, 13 % exp2.
- Change (own kernel; lko_decode_tr_loop shared by lk_f16o_attn_decode_tr and the fused lk_f16o_attn_decode_rkv_tr):
  same coalesced loads (lane = PER dims of each key row), 8 contiguous keys per simdgroup step; the 8 partial dots are
  folded by recursive halving (shuffle xor 16 / 8 / 4, keeping the half picked by the lane bit) + xor 2 / 1 = 9
  shuffles per 8 keys and head instead of 8 simd_sums; lane l then owns key u(l) = 4 b16 + 2 b8 + b4. Block max over
  xor 4 / 8 / 16, ONE exp2 per lane, weights broadcast to the P V loop; per-lane l reduced once at the end. Rows past
  the split end are clamped (min) and masked. Option f16.attn_decode_tr: 0 off / 1 always / N = from N keys on (host
  picks per call; both decode paths: attention_gqa_opt and attention_rope_kv_opt).
- Accuracy: float64 reference, 120 cases (hd 64 / 128, G 1-4, pos 0-16383, split sizes, nsg 4): max error 9.7e-4,
  the same as the plain kernel; the fused rkv tests (bit-identical to rope_kv + gqa) pass with tr off / on / 2048.
- Kernel result (in-process alternating arms, 8 rounds x 1 s, ms per call, plain vs tr): 1024 keys 0.0431 vs 0.0444
  (x0.97), 2176 0.0508 vs 0.0422 (x1.20), 4096 0.0807 vs 0.0630 (x1.28), 8320 0.1762 vs 0.1432 (x1.23), 16384 0.3485
  vs 0.3060 (x1.14). Key-split sizes 512 / 2048 for tr: no better than the current rule.
- Tips: (1) read the instruction mix weighted by per-instruction cost, not the count: 8 simd_fadd were 5 % of the
  instructions and ~39 % of the cycles. (2) A "same time at G = 2 and G = 4" result means ALU-bound, not
  bandwidth-bound. (3) Sequential runs drifted ~10 % with heat within minutes: rank kernel variants only in one
  process with alternating arms (bench/external-style), never back-to-back processes.
- Forward pass (8B f16 decode, bench_llama3.py, balanced on (tr = 2048) / off / off / on, mac_wait_cool + 8 s per case,
  ms per token, on vs off means): C=384 / 1280 / 1536 / 2176 unchanged (42.7 / 42.4 / 43.4 / 43.5), C=4096 43.86 vs
  44.20 (x1.008, noisy: 43.38 / 44.33 on), C=8320 45.68 vs 46.09 (x1.009), C=16384 48.69 vs 49.28 (x1.012). Small
  but consistent on both pairs; adopted as the llama3 mac-gpu default (f16.attn_decode_tr = "2048").
- Why the forward pass gains ~0.6 ms where the chained kernel bench predicts ~1.4 ms at C=16384: the forward pass's
  attention share is smaller (C=4096 -> 16384 adds ~5.5 ms per token = ~0.17 ms per layer, below the standalone
  chain's 0.27 ms): in the model the attention overlaps with / waits on the surrounding GEMVs, so the ALU win only
  shows where attention is on the critical path. Lesson: size a kernel win by the forward-pass delta between two
  context lengths before expecting the chained-bench ratio.
- Test note: tests/kernels test_attention_gqa_opt[25600-25536-64] timed out (GPU timeout) 3 times right after an hour
  of heavy GPU benchmarking, then passed 3 / 3 with the same code after a rebuild (bisect: passes at HEAD and with
  each half of the patch). Its float reference kernel runs close to the GPU watchdog; a flake to watch, not this change.
- iPhone: not yet measured (phone back 2026-12-07); the 1B attnchain cases (384-8320 keys) are the A/B to run there.
