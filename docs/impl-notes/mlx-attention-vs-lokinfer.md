# MLX prefill attention vs lokinfer `lko_flash` (f16, head_dim 128, M2 Max)

Read-only source comparison, 2026-11-11. No new measurements; register numbers are hand estimates from the source
(to be confirmed against the compiled pipeline, see change 2).

Paths: `MLXK` = `lokinfer-baselines/other/mlx/build/spm/checkouts/mlx-swift/Source/Cmlx/mlx-generated/metal/steel/attn/`,
`MLXH` = `.../Cmlx/mlx/mlx/backend/metal/scaled_dot_product_attention.cpp`, ours = `kernels/gpu/f16_fused.metal` (`F`).

## 1. MLX's structure (what runs on M2 Max)

- **Which kernel.** `sdpa_full_self_attention_metal` (MLXH:166) takes the NAX path only when `metal::is_nax_available()`
  (MLXH:177; M5-class neural accelerators), so the M2 Max runs `steel_attention` (MLXK/kernels/steel_attention.h).
  `scaled_dot_product_attention.metal` only instantiates the `sdpa_vector*` decode kernels (lines 17-43); the prefill
  kernel instantiations live in MLXK/kernels/steel_attention.metal:14-17.
- **Tile sizes for hd 128.** `bq = 32`, `bk = bd < 128 ? 32 : 16` -> **BK = 16**, `wm = 4`, `wn = 1` (MLXH:194-199;
  instantiation `32, 16, 128, 4, 1` at steel_attention.metal:15). Threadgroup = 4 simdgroups = 128 threads
  (`group_dims (32, wm, wn)`, MLXH:324), one simdgroup per 8 query rows (TQ = 1, static_assert at
  steel_attention.h:194). Grid `(NQ, H, B)` in natural q-block order (MLXH:323), kv head = `tid.y / gqa_factor`
  (steel_attention.h:104). Kernel carries `max_total_threads_per_threadgroup(WM*WN*32)` (steel_attention.h:80).
  Alignment / causal / mask are **function constants** (steel_attention.h:11-16, MLXH:213-218), so the aligned path has
  no bounds code at all.
- **What lives where.**
  - **Q: threadgroup memory**, not registers. `Q_smem[BQ * (BD + 8)]` (steel_attention.h:133), loaded once and scaled
    in place by `scale * log2(e)` in half (`TransformScale<T>`, :176, :225). Each head-dim step reloads one 8x8 Q
    fragment from TG memory (:274-275). Qtile = 1 fragment.
  - **K and V share one TG buffer** `KV_smem[max((BK+8)*BD, BK*(BD+8))]` (:129-138). K is written **transposed**
    (`BlockLoaderT` with `kDstStrRow = 1, kDstStrCol = LDK_tgp`, :151-158), V row-major. TG memory total
    = 8,704 B (Q) + 6,144 B (K/V) = **14.8 KB**.
  - **Registers per thread:** O = TD = 16 fragments x 2 floats = 32; S = TK = 2 fragments = 4; Q 2, K 4, V 2;
    max / sum 1 each -> **~46 floats** of tile state (MMATile declarations :196-200).
- **Data types.** `AccumType = float` for *every* tile: Qtile, Ktile, Vtile, Stile, Otile are all
  `MMATile<float, ...>` (:180, :196-200). Half TG data is converted to float at fragment-load time
  (`static_cast<T>` in `BaseMMAFrag::load`, mma.h:80-88) and the MMA is float x float -> float. P stays in float (the
  softmax overwrites Stile in place). Output rounded once at the store (:474).
- **Loop order per 16-key block** (:256-457):
  1. barrier; load K tile (transposed) into KV_smem; barrier (:258-268).
  2. `S = Q K^T`: `for dd in 0..16` { `simdgroup_barrier(mem_none)`; load Q frag + 2 K frags; `simdgroup_barrier`;
     2 MMAs } (:270-282). `tile_matmad` uses a serpentine n order (mma.h:443-455).
  3. Masking (only on the boundary blocks, see below).
  4. barrier; **issue the V tile load into the same buffer** (:372-379) *before* the softmax, so the device-read
     latency of V overlaps the softmax ALU work of the 4 simdgroups.
  5. Online softmax: row max via `row_reduce` (2 `simd_shuffle_xor`, mma.h:200-212), `fast::exp2(s - m)` (:56-61, :395),
     `factor = fast::exp2(m_old - m_new)` (:400), row sum, `O *= factor` (:420). **No rescale skipping**, no special
     `-inf` handling: max is initialised to `finite_min` (:236), so `exp2(finite_min - finite_min) = 1` and there is
     no per-element select.
  6. barrier; `O += P V`: `for id in 0..16 { for ik in 0..2 { simdgroup_barrier; load V frag; simdgroup_barrier;
     mma } }` (:425-452) — head-dim outer, keys inner, the `simdgroup_barrier(mem_none)` pair is emitted
     **only for BD == 128** (:431-443), i.e. it is a register-pressure / scheduling fence specifically for this shape.
  7. Loaders advance by pointer increment (`next()`, :455-456; `tile_stride` precomputed, loader.h ctor ~:171-183).
- **Loader.** `BlockLoaderT`: per-thread `(bi, bj)` computed once in the constructor; each thread moves
  `BK*BD/128 = 16` halves per tile with constant `short` offsets from a pre-offset pointer (`load_unsafe`,
  loader.h ~:199-207). No per-element bounds checks except on the single tail block (`load_safe`, gated by the
  `align_K` function constant, :259-263).
- **Causal.** Threadgroup-uniform block limit `kb_lim = ceil(((tid.x+1)*BQ + qL_off) / BK)` (:249-253): blocks fully
  above the diagonal are never loaded. The element mask (`row_pos < col_pos` -> `finite_min`) runs only for the last
  `ceil(BQ/BK) + !align_K` = 2-3 blocks (:306-326). No per-simdgroup skip: all 4 simdgroups compute every block up to
  `kb_lim`, including the parts fully masked for the upper rows.
- **Tricks summary:** exp2 with log2(e) folded into Q (in TG memory, once); `fast::exp2`; `finite_min` instead of
  `-inf`; transposed K in TG; shared K/V buffer with V load issued before the softmax; `simdgroup_barrier(mem_none)`
  fences around fragment loads; function-constant specialisation of all edge handling; `max_total_threads_per_threadgroup`.
  No swizzles (plain `+8` half padding), no rescale skipping, no async copies.

## 2. Side by side

| | MLX `attention<half,32,16,128,4,1>` | lokinfer `lko_flash<128,1>` (F:999-1115) |
|---|---|---|
| Threads / rows per TG | 128 / 32 rows (4 sg x 8) | 128 / 32 rows (4 sg x 8), `nsg = 4` (f16_gpu.cpp:1410) |
| Key tile | **16** | 32 (`LKO_BK`, F:980) |
| Q | **TG memory**, half, pre-scaled; 1 frag reloaded per head-dim step | **registers**, 16 float frags = 32 floats (F:1006-1019) |
| K / V in TG | one shared buffer, K transposed, V loaded after QK^T | two buffers, both loaded together at tile start (F:1025-1034) |
| TG memory | 14.8 KB | 17.4 KB (`2 * 32 * 136 * 2`, F:1298-1299) |
| Tile registers / thread | ~46 floats (O 32, S 4, Q 2, K 4, V 2) | ~74 floats (Q 32, O 32, S 8, K 1, m/l) |
| MMA operand types | float x float (convert at load) | float Q x half K / float P x half V (F:1046-1049, 1094-1097) |
| Barriers per key | 4 per 16 keys (0.25 / key) | 2 per 32 keys (0.06 / key) |
| Loader address math | pointer + constant `short` offsets, pointer bump per tile | per half4: `e / 32`, `e % 32`, two `size_t(j) * ldk` 64-bit multiplies, `j < k_end` compare (F:1025-1031) — every tile |
| Edge / bounds | function constants; checks only on tail / diagonal blocks | runtime `edge` flag per tile (F:1056), loads always bounds-checked |
| Softmax init / empty rows | `finite_min`, no selects | `-INFINITY` + `none ? 0 : exp2(...)` select on every S element (F:1071-1078) |
| exp | `fast::exp2` | `exp2` (fast only if the library is built with fast math) |
| Causal skipping | TG-uniform `kb_lim`; mask on last 2-3 blocks | TG range `k_end` + per-simdgroup `k_mine` skip (F:1036) — finer than MLX |
| Scheduling fences | `simdgroup_barrier(mem_none)` around every frag load at BD 128 | none (fully unrolled 16x4 QK / 4x16 PV, compiler free to hoist all loads) |
| `max_total_threads_per_threadgroup` | yes (128) | no on `lk_f16o_attn_*` (only the GEMMs have it, F:89/142/764) |
| q-block order | natural | longest-first (F:1303) — ours better for causal tail |

Where the time likely goes in ours: the kernel is register-bound (occupancy 12 %) and ALU-limited (74 %). MLX's design
is almost entirely about **keeping per-thread state small** (Q out of registers, BK = 16 so S is 4 floats, fences so
the unrolled loops don't keep many fragments live) and **keeping non-MMA ALU minimal** (no per-element bounds / select,
cheap address math). It pays for that with ~4x more barriers per key and re-reading Q from TG memory; it does *not*
have anything we lack on the causal side.

## 3. Changes worth trying (ranked; none are in the already-measured list)

1. **Q in threadgroup memory, pre-scaled (MLX :133, :225, :274), with BK = 16.** New angle vs the measured "Q as half
   fragments" (that only halves Q's 32 registers to 16 and keeps them live across the whole key loop) and vs the
   head-dim split (which paid an S exchange through TG memory): here Q's live state drops to one 2-float fragment,
   ~32 registers freed per thread, and BK = 16 frees 4 more (Sf[2]) — the ~74 -> ~46 float drop is the single
   biggest structural difference and the most direct attack on 12 % register-bound occupancy. Keep our two separate
   Ks/Vs buffers and our causal skipping; TG memory becomes 8.7 KB (Q, 32 x 136 x 2) + 2 x 16 x 136 x 2 = 17.4 KB,
   same as today. Try both BK = 16 and BK = 32 with Q-in-TG (BK = 32 keeps our 0.06 barriers/key). Q fragment
   re-reads cost +16 TG fragment loads per tile per simdgroup (~+25 % TG read traffic), cheap next to an occupancy
   doubling. Effort: ~1-2 h (stage Q once before the key loop, replace `Qf[rb][c]` with a `simdgroup_load` from
   `Qs + (sg*8)*LQ + c*8` inside the c loop; P/O unchanged).
2. **Compiler-level register control: `simdgroup_barrier(mem_flags::mem_none)` fences around the fragment loads in the
   unrolled QK and PV loops (MLX :272/:279, :431-443) + `max_total_threads_per_threadgroup(128)` on
   `lk_f16o_attn_gqa/window` (MLX :80).** Our QK loop is 64 unrolled `simdgroup_load(Kf)` + MMAs and PV 64 `Vf` loads
   (F:1043-1051, F:1090-1099); without a fence the scheduler is free to hoist many loads ahead of their MMAs for
   latency hiding, which inflates peak live registers — exactly the failure mode MLX guards against only at BD = 128.
   The attribute tells the compiler the real threadgroup size so its register budget matches the dispatch. Check
   `pipeline.maxTotalThreadsPerThreadgroup` before / after (and the shader profiler's register count / spill bytes)
   to see the effect even before timing. Effort: ~15 min; also apply on top of change 1.
3. **Strip non-MMA ALU from the hot loop (ALU limiter 74 %).** (a) Loader: precompute each thread's `(row, col)` once
   (tid -> `r = tid / 32`, `c = (tid % 32) * 4`, step `nthreads / 32` rows) and use 32-bit offsets from a pointer
   bumped by `LKO_BK * ldk` per tile (MLX loader ctor + `next()`), instead of `e / (HD/4)`, `e % (HD/4)` and two
   64-bit `size_t(j) * ldk` multiplies per half4 (64-bit integer math is multi-instruction on Apple GPUs);
   (b) bounds-check loads only on the tail tile (`k0 + LKO_BK > k_end`, threadgroup-uniform branch) — every tile
   today pays `j < k_end` per half4; (c) initialise `m` to `-FLT_MAX` (MLX `finite_min`, :236) and drop the
   `none ? 0 : exp2(...)` selects (F:1071-1078): with a finite init, fully-masked rows give `exp2(-inf - (-FLT_MAX)) =
   0` and `corr = 1` naturally (rows past `r_end` read Q = 0 so S = 0, not -inf; check that `l` stays > 0 for stored
   rows — it does, every stored row sees key 0); (d) use `fast::exp2` explicitly. Each piece is small; together they
   remove ~2 selects + compare per S element and ~10 integer ops per staged half4. Effort: ~1 h.
4. **Issue the V tile load after QK^T, before the softmax, into the same tile buffer as K (MLX :372-379), at BK = 16
   / 32 — *not* the 64-key variant already measured.** The measured 1.3-1.5x regression used 64-key tiles, which
   doubles S (16 floats) and the tile footprint on a register-bound kernel; at BK = 16 the S tile is 4 floats and the
   point is different: the V device read latency overlaps the softmax (exp2 work is where our F32 pipe sits), and
   one shared buffer cuts TG memory to ~4.4 KB of K/V (+8.7 KB Q with change 1 = ~13 KB), which helps if TG memory
   becomes the next occupancy limiter once registers drop. Only worth trying after 1-2 land and the counters show
   occupancy no longer register-bound. Effort: ~1-2 h (adds one barrier per tile).

Not recommended from MLX: float x float MMA with conversion at load (same conversions as ours, just earlier, and costs
registers), dropping our per-simdgroup causal skip or longest-first ordering (ours is strictly better there).

## Measured 2026-11-14: MLX's decode threadgroup size on the iPhone

MLX sdpa_vector_2pass runs 32 x gqa threads per threadgroup (32 blocks per KV head on the iPhone). Ours with 4
simdgroups (`f16.attn_decode_nsg = 4`, auto / 152 / 64 keys per split) vs 8: -0.1..+0.7 % at decode 30 / 111 / 300 s
-> default 8 kept, the setting stays. Details: optimization-diaries/kernel-decode-attention.md.
