// Causal GQA prefill attention on MLX's NAX (Metal 4 tensor-op) tiles (2026-12-01, E2E L8.20: on the iPhone 18 Pro
// Max, MLX Swift's steel_attention_nax beat lokinfer's lk_f16t_attn_gqa_nax by 11-14 % on the Llama 3.2 1B prompt-xl
// chunks at cached keys 2048 / 4096 / 6144: 5.47 / 8.75 / 12.21 vs 6.05 / 9.97 / 13.82 ms).
//
// The kernel body follows MLX v0.32.4 mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h
// (`attention_nax`, MIT License, (c) 2024-26 Apple Inc., see third_party/mlx_steel/LICENSE), specialized to lokinfer's
// prefill: f16, BQ = 64, BK = 32, WM = 4, WN = 1 (MLX's choice for every head dim), causal, no mask / sinks /
// logsumexp. MLX's function constants (align_Q / align_K / do_causal / has_mask / has_sinks / save_lse) become
// template values or are fixed, since lokinfer's pipelines take no function constants. The NAX tiles are the vendored,
// unmodified steel/attn/nax.h. Structure (MLX): no threadgroup memory; each simdgroup owns 16 query rows and loads K /
// V 16 x 16 fragments straight from device memory; S = Q K^T and O += P V on matmul2d; scale * log2(e) folded into S,
// exp2; causal mask math only on the key blocks that cross the diagonal.
//
// Layout (lokinfer's, as lk_f16t_attn_gqa_nax): q, out [t, q_heads * BD] (row stride q_heads * BD); kc, vc [cap,
// kv_heads * BD]; query row i is at position pos + i and attends to cache rows 0 .. pos + i (bottom-right causal, qL_off
// = pos). Grid (ceil(t / 64), q_heads); threadgroup 32 x 4. AL = 1: the host saw t % 64 == 0 and (pos + t) % 32 == 0 (no
// partial query / key block: the row-limited loads and the length mask compile out).

#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/attn/nax.h"

using namespace mlx::steel;

struct LkF16tNaxParams {  // = f16_fused.metal's LkF16oGqaParams
  uint t, q_heads, kv_heads, cap;
  float scale;
};

namespace lkn {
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
}  // namespace lkn

template <int BD, int AL, int HM = 0>
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_f16t_attn_nax(
    const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]], const device half* vc [[buffer(2)]],
    const device long* pos [[buffer(3)]], device half* out [[buffer(4)]], constant LkF16tNaxParams& p [[buffer(5)]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  using T = half;
  using AccumType = float;
  constexpr int BQ = 64, BK = 32, BV = BD, WM = 4, WN = 1;
  const long pos0 = pos[0];
  if (tg.y >= p.q_heads || pos0 < 0 || pos0 + long(p.t) > long(p.cap)) return;

  const int qL = int(p.t), kL = int(pos0) + qL, qL_off = int(pos0);
  const int NK = (kL + BK - 1) / BK;
  const int NQ_aligned = qL / BQ, NK_aligned = kL / BK;
  const int qL_rem = qL - NQ_aligned * BQ, kL_rem = kL - NK_aligned * BK;
  const bool align_Q = AL || qL_rem == 0, align_K = AL || kL_rem == 0;
  // HM = 1 (2026-12-01, layout experiment): K / V head-major [kv_heads, cap, BD] (MLX's [B, H, L, D]: a 16-row fragment
  // spans 16 x 128 B instead of 16 x kv_heads * 128 B)
  // HM bit 2 (layout experiment): Q / O head-major [q_heads, t, BD] as MLX's queries
  const int ld = (HM & 2) ? BD : int(p.q_heads) * BD, ldk = (HM & 1) ? BD : int(p.kv_heads) * BD;
  const int kv_head = int(tg.y) / int(p.q_heads / p.kv_heads);

  const device T* Q = q + ((HM & 2) ? size_t(tg.y) * p.t * BD : size_t(tg.y) * BD) + size_t(tg.x) * BQ * ld;
  const device T* K = kc + ((HM & 1) ? size_t(kv_head) * p.cap * BD : size_t(kv_head) * BD);
  const device T* V = vc + ((HM & 1) ? size_t(kv_head) * p.cap * BD : size_t(kv_head) * BD);
  device T* O = out + ((HM & 2) ? size_t(tg.y) * p.t * BD : size_t(tg.y) * BD) + size_t(tg.x) * BQ * ld;

  const float scale2 = p.scale * 1.44269504089f;

  constexpr short kU = 16;
  constexpr int kNWarps = WM * WN;
  static_assert(BQ >= (kNWarps * kU) && BQ % (kNWarps * kU) == 0, "one 16-row fragment per simdgroup");
  constexpr int TQ = BQ / (kNWarps * kU);
  constexpr int TD = BD / kU;
  constexpr int TV = BV / kU;
  static_assert(BD % kU == 0 && BV % (2 * kU) == 0, "Invalid head dimensions");
  constexpr short TK = BK / kU;
  static_assert(TQ == 1, "Check TQ");

  using otile_t = NAXTile<AccumType, TQ, TV>;
  otile_t Otile;
  Otile.clear();

  const short tm = kU * TQ * simd_group_id;
  Q += tm * ld;

  const short2 simd_coord = otile_t::NAXFrag_t::get_coord();
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;

  constexpr short kRowsPT = otile_t::kRowsPerThread;
  metal::vec<AccumType, kRowsPT> max_score;
  metal::vec<AccumType, kRowsPT> sum_score{0};
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) max_score[i] = Limits<AccumType>::finite_min;

  // causal (always): the key blocks this query block needs, and the first one that crosses the diagonal
  int kb_lim = (int(tg.x + 1) * BQ + qL_off + BK - 1) / BK;
  kb_lim = min(NK, kb_lim);
  const int kb_min_causal = max(0, int(tg.x) * BQ + qL_off) / BK;

  const bool is_last_q = int(tg.x) == NQ_aligned;
  const short lim_rows_q = qL_rem - tm;
  const short lim_rows_k = kL_rem;

  for (int kb = 0; kb < kb_lim; kb++) {
    const int is_last_k = (kb == NK_aligned);

    // S = Q @ K.T
    using stile_t = NAXTile<AccumType, TQ, TK>;
    stile_t Stile;
    Stile.clear();
    STEEL_PRAGMA_UNROLL
    for (short iq = 0; iq < TQ; iq++) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik += 2) {
#pragma clang loop unroll_count(4)
        for (short id = 0; id < TD; id++) {
          NAXTile<T, 1, 1> Qtile;
          NAXTile<T, 2, 1> Ktile;
          const int Q_load_off = iq * kU * ld + id * kU;
          const int K_load_off = ik * kU * ldk + id * kU;
          if (!align_Q && is_last_q)
            Qtile.load_rows(Q + Q_load_off, ld, lim_rows_q - iq * kU);
          else
            Qtile.load(Q + Q_load_off, ld);
          if (!align_K && is_last_k)
            Ktile.load_rows(K + K_load_off, ldk, lim_rows_k - ik * kU);
          else
            Ktile.load(K + K_load_off, ldk);
          stile_t::NAXFrag_t::mma(Stile.frag_at(iq, ik), Stile.frag_at(iq, ik + 1), Qtile.frag_at(0, 0),
                                  metal::false_type{}, Ktile.frag_at(0, 0), Ktile.frag_at(1, 0), metal::true_type{});
        }
      }
    }

    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < stile_t::kElemsPerTile; ii++) Stile.elems()[ii] *= scale2;

    // mask out the key length tail
    if (!align_K && is_last_k) {
      constexpr auto neg_inf = Limits<AccumType>::finite_min;
      STEEL_PRAGMA_UNROLL
      for (short iq = 0; iq < TQ; iq++) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          const short col_pos = ik * kU + sn;
          thread auto& fg = Stile.frag_at(iq, ik);
          STEEL_PRAGMA_UNROLL
          for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
              const auto loc = ii * stile_t::kFragThrCols + jj;
              fg[loc] = ((col_pos + jj) < kL_rem) ? fg[loc] : neg_inf;
            }
          }
        }
      }
    }

    // causal mask (only the blocks that cross the diagonal)
    if (kb >= kb_min_causal) {
      constexpr auto neg_inf = Limits<AccumType>::finite_min;
      const int base_row = int(tg.x) * BQ + qL_off + tm;
      const int base_col = kb * BK;
      STEEL_PRAGMA_UNROLL
      for (short iq = 0; iq < TQ; iq++) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          thread auto& fg = Stile.frag_at(iq, ik);
          STEEL_PRAGMA_UNROLL
          for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
              const auto r = base_row + iq * kU + ii * stile_t::kFragRowsJump + sm;
              const auto c = base_col + ik * kU + jj + sn;
              const auto loc = ii * stile_t::kFragThrCols + jj;
              fg[loc] = (r < c) ? neg_inf : fg[loc];
            }
          }
        }
      }
    }

    // online softmax
    metal::vec<AccumType, kRowsPT> new_max;
    metal::vec<AccumType, kRowsPT> factor;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) new_max[i] = max_score[i];
    Stile.template row_reduce<lkn::MaxOp>(new_max);
    Stile.template row_bin_op<lkn::ExpSubOp>(new_max);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
    }
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) sum_score[i] = sum_score[i] * factor[i];
    Stile.template row_reduce<lkn::SumOp>(sum_score);
    Otile.template row_bin_op<lkn::MulOp>(factor);

    simdgroup_barrier(mem_flags::mem_none);

    // O += P @ V
    STEEL_PRAGMA_UNROLL
    for (short iq = 0; iq < TQ; iq++) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TV; id += 2) {
        if constexpr (BV == 128) {
          if (id == 4) threadgroup_barrier(mem_flags::mem_none);
        }
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          NAXTile<T, 1, 2> Vtile;
          const int V_load_off = ik * kU * ldk + id * kU;
          if (!align_K && is_last_k)
            Vtile.load_rows(V + V_load_off, ldk, lim_rows_k - ik * kU);
          else
            Vtile.load(V + V_load_off, ldk);
          otile_t::NAXFrag_t::mma(Otile.frag_at(iq, id), Otile.frag_at(iq, id + 1), Stile.frag_at(iq, ik),
                                  metal::false_type{}, Vtile.frag_at(0, 0), Vtile.frag_at(0, 1), metal::false_type{});
        }
      }
    }

    K += BK * ldk;
    V += BK * ldk;
  }

  threadgroup_barrier(mem_flags::mem_none);
  metal::vec<AccumType, kRowsPT> rcp;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) rcp[i] = 1.f / sum_score[i];
  Otile.template row_bin_op<lkn::MulOp>(rcp);

  O += tm * ld;
  if (!align_Q && is_last_q) {
    if (lim_rows_q <= 0) return;
    Otile.store_rows(O, ld, lim_rows_q);
  } else {
    Otile.store(O, ld);
  }
}

#define LKT_ATTN_NAX(BD, AL, sfx)                                                                                    \
  LKT_ATTN_NAX_HM(BD, AL, 0, sfx)
#define LKT_ATTN_NAX_HM(BD, AL, HM, sfx)                                                                             \
  template [[host_name("lk_f16t_attn_nax_hd" #BD sfx)]] [[kernel]] void lk_f16t_attn_nax<BD, AL, HM>(                \
      const device half*, const device half*, const device half*, const device long*, device half*,                  \
      constant LkF16tNaxParams&, uint, uint2);
LKT_ATTN_NAX(64, 0, "")
LKT_ATTN_NAX(64, 1, "_a")
LKT_ATTN_NAX(128, 0, "")
LKT_ATTN_NAX(128, 1, "_a")
// head-major K / V (layout experiment, f16.attn_nax_hm; the KV cache stays token-major in the model)
LKT_ATTN_NAX_HM(64, 0, 1, "_hm")
LKT_ATTN_NAX_HM(64, 1, 1, "_hm_a")
LKT_ATTN_NAX_HM(64, 0, 2, "_hmq")
LKT_ATTN_NAX_HM(64, 1, 2, "_hmq_a")
