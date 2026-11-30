// Causal GQA prefill attention on MLX's steel attention building blocks (2026-11-30, E2E L8.15: MLX's
// steel_attention beat lokinfer's lko_flash / lko_flash2 by 7-30 % on the Llama 3.1 8B prefill shapes, M2 Max).
//
// The kernel body follows MLX v0.32.4 mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h
// (`attention`, MIT License, (c) 2024-26 Apple Inc., see third_party/mlx_steel/LICENSE), specialized to lokinfer's
// prefill: f16, WN = 1, causal, no mask / sinks / logsumexp; MLX's function constants (align_Q / align_K / do_causal)
// become runtime values or are fixed, since lokinfer's pipelines take no function constants. The loaders, MMA tiles
// and transforms are the vendored, unmodified steel/attn headers. Its own file: steel/attn/mma.h and steel/gemm/mma.h
// define the same names, and f16_fused.metal includes the gemm one.
//
// Layout (lokinfer's, as lk_f16o_attn_gqa): q, out [t, q_heads * HD] (row stride q_heads * HD); kc, vc [cap, kv_heads
// * HD]; query row i is at position pos + i and attends to cache rows 0 .. pos + i (MLX's bottom-right causal with
// qL_off = kL - qL = pos). Grid (ceil(t / 32), q_heads); threadgroup 32 x 4. (64-row blocks, 8 simdgroups: no gain, 2026-11-30.)
// HEAVY = 1: query blocks in reverse order (the longest rows first, lokinfer's lko_flash order); 0 = MLX's order.

#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/attn/attn.h"

using namespace mlx::steel;

struct LkF16oGqaParams {  // = f16_fused.metal's
  uint t, q_heads, kv_heads, cap;
  float scale;
};

namespace lks {
struct MaxOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return metal::max(x, y); }
};
struct SumOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return x + y; }
};
struct MulOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return x * y; }
};
struct ExpSubOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return fast::exp2(x - y); }
};
struct DivOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return x / y; }
};
}  // namespace lks

template <int BD, int BK, int HEAVY, int AL = 0, int VAR = 0>
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_f16o_attn_steel(
    const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]], const device half* vc [[buffer(2)]],
    const device long* pos [[buffer(3)]], device half* out [[buffer(4)]], constant LkF16oGqaParams& p [[buffer(5)]],
    uint simd_lane_id [[thread_index_in_simdgroup]], uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  using T = half;
  using AccumType = float;
  constexpr int BQ = 32, BV = BD, WM = 4, WN = 1;
  const long pos0 = pos[0];
  if (tg.y >= p.q_heads || pos0 < 0 || pos0 + long(p.t) > long(p.cap)) return;

  const int qL = int(p.t), kL = int(pos0) + qL, qL_off = int(pos0);
  const int NQ = (qL + BQ - 1) / BQ, NK = (kL + BK - 1) / BK;
  const int NQ_aligned = qL / BQ, NK_aligned = kL / BK;
  const int qL_rem = qL - NQ_aligned * BQ, kL_rem = kL - NK_aligned * BK;
  // AL = 1: the host saw t % BQ == 0 and (pos + t) % BK == 0: the safe loads / length masks compile out (MLX's
  // align_Q / align_K function constants)
  const bool align_Q = AL || qL_rem == 0, align_K = AL || kL_rem == 0;
  const int qb = HEAVY ? NQ - 1 - int(tg.x) : int(tg.x);  // this threadgroup's query block
  const int ldq = int(p.q_heads) * BD, ldk = int(p.kv_heads) * BD;
  const int kv_head = int(tg.y) / int(p.q_heads / p.kv_heads);

  const device T* Q = q + size_t(tg.y) * BD + size_t(qb) * BQ * ldq;
  const device T* K = kc + size_t(kv_head) * BD;
  const device T* V = vc + size_t(kv_head) * BD;
  device T* O = out + size_t(tg.y) * BD + size_t(qb) * BQ * ldq;

  constexpr short padQ = 16 / sizeof(T), padK = 16 / sizeof(T), padV = 16 / sizeof(T);
  constexpr short LDQ_tgp = BD + padQ, LDK_tgp = BK + padK, LDV_tgp = BV + padV;
  constexpr short tgp_mem_0 = (BK + padK) * (BD);
  constexpr short tgp_mem_1 = BK * (BV + padV);
  constexpr short tgp_mem_s = tgp_mem_0 > tgp_mem_1 ? tgp_mem_0 : tgp_mem_1;

  threadgroup T Q_smem[BQ * (BD + padQ)];
  // VAR bit 1 ("_s"): V in its own buffer, loaded with K at the block start (2 barriers per key block instead of 4;
  // the V load overlaps Q K^T); bit 2 ("_l"): lazy O rescale (skipped while no row max of the simdgroup moved)
  constexpr bool SEP = (VAR & 1) != 0, LAZY = (VAR & 2) != 0;
  threadgroup T KV_smem[tgp_mem_s];
  threadgroup T V_smem[SEP ? BK * (BV + padV) : 1];
  threadgroup T* Qs = Q_smem;
  threadgroup T* Ks = KV_smem;
  threadgroup T* Vs = SEP ? V_smem : KV_smem;

  using QBlockLoader = BlockLoaderT<T, BQ, BD, LDQ_tgp, 1, 1, WM * WN * 32>;
  using KBlockLoader = BlockLoaderT<T, BK, BD, 1, LDK_tgp, 0, WM * WN * 32>;  // K loaded transposed
  using VBlockLoader = BlockLoaderT<T, BK, BV, LDV_tgp, 1, 0, WM * WN * 32>;
  QBlockLoader loader_q(Q, ldq, Qs, simd_group_id, simd_lane_id);
  KBlockLoader loader_k(K, ldk, Ks, simd_group_id, simd_lane_id);
  VBlockLoader loader_v(V, ldk, Vs, simd_group_id, simd_lane_id);

  const AccumType scale = p.scale * M_LOG2E_F;

  constexpr short kFragSize = 8;
  using MMAFrag_acc_t = BaseMMAFrag<AccumType, kFragSize, kFragSize>;
  using MMAInType = AccumType;  // WN = 1
  using MMAFrag_in_t = BaseMMAFrag<MMAInType, kFragSize, kFragSize>;
  constexpr int TQ = BQ / (WM * kFragSize);
  constexpr int TK = BK / kFragSize;
  constexpr int TD = BD / kFragSize;
  constexpr int TVh = BV / kFragSize;
  static_assert(TQ == 1, "Check TQ");

  MMATile<MMAInType, TQ, 1, MMAFrag_in_t> Qtile;
  MMATile<MMAInType, 1, TK, MMAFrag_in_t> Ktile;
  MMATile<AccumType, TQ, TK, MMAFrag_acc_t> Stile;
  MMATile<MMAInType, 1, 1, MMAFrag_in_t> Vtile;
  MMATile<AccumType, TQ, TVh, MMAFrag_acc_t> Otile;
  Otile.clear();

  const short2 simd_coord = MMAFrag_acc_t::get_coord(simd_lane_id);
  const short sm = simd_coord.y, sn = simd_coord.x;
  const short tm = kFragSize * TQ * short(simd_group_id);
  const short Qs_offset = (tm + sm) * LDQ_tgp + sn;
  const short Ks_offset = sm * LDK_tgp + sn;
  const short Vs_offset = sm * LDV_tgp + sn;
  constexpr short Qs_tile_stride = kFragSize;
  constexpr short Ks_tile_stride = kFragSize * LDK_tgp;

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!align_Q && qb == NQ_aligned) loader_q.load_safe(short2(BD, qL_rem));
  else loader_q.load_unsafe();

  constexpr short kRowsPT = decltype(Stile)::kRowsPerThread;
  AccumType max_score[kRowsPT];
  AccumType sum_score[kRowsPT] = {0};
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) max_score[i] = Limits<AccumType>::finite_min;

  // causal: key blocks past this query block's last row are skipped; blocks from kb_min_causal on are masked
  const int q_max = (qb + 1) * BQ + qL_off;
  const int kb_lim = min(NK, (q_max + BK - 1) / BK);
  const int kb_min_causal = max(0, qb * BQ + qL_off) / BK;

  for (int kb = 0; kb < kb_lim; kb++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!align_K && kb == NK_aligned) loader_k.load_safe(short2(BD, kL_rem));
    else loader_k.load_unsafe();
    if (SEP) {
      if (!align_K && kb == NK_aligned) loader_v.load_safe(short2(BV, kL_rem));
      else loader_v.load_unsafe();
    }

    Stile.clear();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < TD; dd++) {
      simdgroup_barrier(mem_flags::mem_none);
      Qtile.template load<T, 1, 1, LDQ_tgp, 1>(&Qs[Qs_offset + dd * Qs_tile_stride]);
      Ktile.template load<T, 1, 1, LDK_tgp, 1>(&Ks[Ks_offset + dd * Ks_tile_stride]);
      simdgroup_barrier(mem_flags::mem_none);
      tile_matmad(Stile, Qtile, Ktile, Stile);
    }

    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) Stile.elems()[ii] *= scale;

    using stile_t = decltype(Stile);
    using selem_t = typename stile_t::elem_type;
    constexpr auto neg_inf = Limits<selem_t>::finite_min;
    if (!align_K && kb == NK_aligned) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < stile_t::kTileRows; i++) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < stile_t::kTileCols; j++) {
          const short col_pos = sn + (j * stile_t::kFragCols);
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++)
            if ((col_pos + jj) >= kL_rem) Stile.frag_at(i, j)[jj] = neg_inf;
        }
      }
    }
    if (kb >= kb_min_causal) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < stile_t::kTileRows; i++) {
        const int row_pos = qb * BQ + qL_off + tm + sm + (i * stile_t::kFragRows);
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < stile_t::kTileCols; j++) {
          const int col_pos = kb * BK + sn + (j * stile_t::kFragCols);
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++)
            if (row_pos < (col_pos + jj)) Stile.frag_at(i, j)[jj] = neg_inf;
        }
      }
    }

    if (!SEP) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!align_K && kb == NK_aligned) loader_v.load_safe(short2(BV, kL_rem));
      else loader_v.load_unsafe();
    }

    AccumType new_max[kRowsPT];
    AccumType factor[kRowsPT];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) new_max[i] = max_score[i];
    Stile.template row_reduce<lks::MaxOp>(new_max);
    Stile.template row_bin_op<lks::ExpSubOp>(new_max);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) factor[i] = fast::exp2(max_score[i] - new_max[i]);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) max_score[i] = new_max[i];
    AccumType sum_score_tmp[kRowsPT] = {0};
    Stile.template row_reduce<lks::SumOp>(sum_score_tmp);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) sum_score[i] = sum_score[i] * factor[i] + sum_score_tmp[i];
    if (LAZY) {
      bool moved = false;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kRowsPT; ++i) moved |= factor[i] != AccumType(1);
      if (simd_any(moved)) Otile.template row_bin_op<lks::MulOp>(factor);
    } else {
      Otile.template row_bin_op<lks::MulOp>(factor);
    }

    if (!SEP) threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (short iq = 0; iq < TQ; iq++) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TVh; id++) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          if (BD >= 128) simdgroup_barrier(mem_flags::mem_none);
          const short kk = ik * kFragSize, dd = id * kFragSize;
          Vtile.template load<T, 1, 1, LDV_tgp, 1>(&Vs[Vs_offset + kk * LDV_tgp + dd]);
          if (BD >= 128) simdgroup_barrier(mem_flags::mem_none);
          MMAFrag_acc_t::mma(Otile.frag_at(iq, id), Stile.frag_at(iq, ik), Vtile.frag_at(0, 0), Otile.frag_at(iq, id));
        }
      }
    }
    loader_k.next();
    loader_v.next();
  }

  Otile.template row_bin_op<lks::DivOp>(sum_score);
  threadgroup_barrier(mem_flags::mem_none);

  O += (tm + sm) * ldq + sn;
  if (!align_Q && qb == NQ_aligned) {
    const short2 dst_tile_dims = short2(BV - sn, qL_rem - (tm + sm));
    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0) return;
    Otile.template store_safe<T, 1, 1>(O, ldq, dst_tile_dims);
  } else {
    Otile.template store<T, 1, 1>(O, ldq);
  }
}

#define LKO_ATTN_STEEL_V(BD, BK, H, V, NAME)                                                                       \
  template [[host_name("lk_f16o_attn_steel_hd" #BD "_bk" #BK "_h" #H NAME)]] [[kernel]]                            \
  decltype(lk_f16o_attn_steel<BD, BK, H, 0, V>) lk_f16o_attn_steel<BD, BK, H, 0, V>;                               \
  template [[host_name("lk_f16o_attn_steel_hd" #BD "_bk" #BK "_h" #H NAME "_a")]] [[kernel]]                       \
  decltype(lk_f16o_attn_steel<BD, BK, H, 1, V>) lk_f16o_attn_steel<BD, BK, H, 1, V>;
LKO_ATTN_STEEL_V(128, 16, 0, 1, "_s")
LKO_ATTN_STEEL_V(128, 16, 0, 2, "_l")
LKO_ATTN_STEEL_V(128, 16, 0, 3, "_sl")
#define LKO_ATTN_STEEL(BD, BK, H)                                                                                  \
  template [[host_name("lk_f16o_attn_steel_hd" #BD "_bk" #BK "_h" #H)]] [[kernel]]                                 \
  decltype(lk_f16o_attn_steel<BD, BK, H>) lk_f16o_attn_steel<BD, BK, H>;                                           \
  template [[host_name("lk_f16o_attn_steel_hd" #BD "_bk" #BK "_h" #H "_a")]] [[kernel]]                            \
  decltype(lk_f16o_attn_steel<BD, BK, H, 1>) lk_f16o_attn_steel<BD, BK, H, 1>;
LKO_ATTN_STEEL(128, 16, 0)
LKO_ATTN_STEEL(128, 16, 1)
LKO_ATTN_STEEL(128, 32, 1)
LKO_ATTN_STEEL(64, 32, 0)
LKO_ATTN_STEEL(64, 32, 1)
