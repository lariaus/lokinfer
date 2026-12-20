// lokinfer's own simdgroup-matrix GEMM core (2026-12-03, MLX removal: docs/impl-notes/mlx-removal.md). No MLX code.
// Building blocks for every tiled GEMM-family kernel (f16 / 8-bit / 12-bit / f32 GEMMs, split-K, SwiGLU, implicit-GEMM
// conv):
//   lkm::Tile        TM x TN 8x8 accumulator fragments in registers (2 elements per lane)
//   lkm::Loader      device -> threadgroup copy of one BROWS x BCOLS tile (one contiguous VW-element run per thread)
//   lkm::BlockMMA    a threadgroup's BM x BN output tile on WM x WN simdgroups; mma() over one staged BK step,
//                    epilogues on the float accumulators, (safe / slice) stores
//   lkm::Gemm        the tile set of one GEMM configuration + its K loop (gemm_loop)
//   lkm::ConvLoaderA / ConvLoaderB   implicit-GEMM NHWC conv loaders (A = im2col rows gathered on the fly)
// Conventions (shared with the own dequantizing B loaders in f16_fused.metal): tiles are row-major in threadgroup
// memory with 16 bytes of padding per row (A: [BM][BK + pad]; B: [BN][BK + pad] when B is [N, K], else [BK][BN + pad]).
// Simdgroup s owns fragment rows (s / WN) * 8 + i * 8 * WM and columns (s % WN) * 8 + j * 8 * WN (i < TM, j < TN):
// neighbouring simdgroups read neighbouring 8-row / 8-column strips of the staged tiles. Fragment element layout of
// an 8x8 simdgroup_matrix (Apple GPU hardware): lane l holds row (q & 4) + (l / 2) % 4, columns (q & 2) * 2 + (l % 2) * 2
// and + 1, q = l / 4 (as kernels/gpu/winograd.metal / f16_attn_own.metal).
// Fragments are loaded per lane in the accumulator type (half inputs widened exactly), then multiplied with
// simdgroup_multiply_accumulate.
#pragma once

#include <metal_simdgroup_matrix>
#include <metal_stdlib>

#define LKM_UNROLL _Pragma("clang loop unroll(full)")
#define LKM_CONST static constant constexpr const
#define LKM_MMA_HINT() simdgroup_barrier(mem_flags::mem_none)

namespace lkm {

using namespace metal;

// (column, row) of this lane's first fragment element
METAL_FUNC short2 lane_coord(ushort lane) {
  const short q = short(lane >> 2);
  return short2(short((q & 2) * 2 + (lane & 1) * 2), short((q & 4) + ((lane >> 1) & 3)));
}

template <typename T, int TM, int TN>
struct Tile {
  LKM_CONST short kElemsPerFrag = 2;
  LKM_CONST short kElemsPerTile = TM * TN * 2;
  vec<T, 2> f[TM * TN];

  METAL_FUNC thread vec<T, 2>& frag_at(short i, short j) thread { return f[i * TN + j]; }
  METAL_FUNC const thread vec<T, 2>& frag_at(short i, short j) const thread { return f[i * TN + j]; }
  METAL_FUNC thread T* elems() thread { return reinterpret_cast<thread T*>(f); }
  METAL_FUNC const thread T* elems() const thread { return reinterpret_cast<const thread T*>(f); }
  METAL_FUNC void clear() thread {
    LKM_UNROLL
    for (short i = 0; i < TM * TN; ++i) f[i] = vec<T, 2>(T(0));
  }
};

// c += a b on one 8x8 fragment triple (F = fragment type: half A / B with a float C is exact, half x half fits in float)
template <typename C, typename F>
METAL_FUNC void frag_mma(thread vec<C, 2>& c, const thread vec<F, 2>& a, const thread vec<F, 2>& b) {
  simdgroup_matrix<F, 8, 8> am, bm;
  simdgroup_matrix<C, 8, 8> cm;
  am.thread_elements()[0] = a.x;
  am.thread_elements()[1] = a.y;
  bm.thread_elements()[0] = b.x;
  bm.thread_elements()[1] = b.y;
  cm.thread_elements()[0] = c.x;
  cm.thread_elements()[1] = c.y;
  simdgroup_multiply_accumulate(cm, am, bm, cm);
  c = vec<C, 2>(cm.thread_elements()[0], cm.thread_elements()[1]);
}

// Accumulator selector for Gemm / BlockMMA: a plain type = accumulators AND A / B fragments in it (half inputs widened);
// HalfFrag = half A / B fragments with float accumulators (2026-12-03, research: llama.cpp mul_mm and
// metal-flash-attention keep fragments in the memory precision; fewer registers and converts per MMA).
struct HalfFrag {};
template <typename A>
struct AccOf {
  using acc = A;
  using frag = A;
};
template <>
struct AccOf<HalfFrag> {
  using acc = float;
  using frag = half;
};


// largest power of two <= per (elements per thread) dividing cols, at most 16
constexpr short run_width(short per, short cols) {
  short v = 1;
  while (v < 16 && v * 2 <= per && cols % (v * 2) == 0) v *= 2;
  return v;
}

// Copies a BROWS x BCOLS tile (row stride ld in device memory, DLD in threadgroup memory). Each thread moves runs of
// VW contiguous elements of one column position, rows bi, bi + TROWS, ... (PASSES row passes; the last pass may be
// partial). RED_COLS: the K loop advances along the columns (A, or B as [N, K]); else along the rows (B as [K, N]).
template <typename T, short BROWS, short BCOLS, short DLD, bool RED_COLS, short TGP>
struct Loader {
  LKM_CONST short VW = run_width(short(BROWS * BCOLS / TGP), BCOLS);
  LKM_CONST short TCOLS = BCOLS / VW;
  LKM_CONST short TROWS = TGP / TCOLS;
  LKM_CONST short PASSES = (BROWS + TROWS - 1) / TROWS;
  LKM_CONST bool EVEN = PASSES * TROWS == BROWS;
  LKM_CONST bool ALL = TGP % TCOLS == 0;  // else threads past TROWS * TCOLS idle
  static_assert(TROWS >= 1, "lkm::Loader: tile / threads");
  struct Run {
    T v[VW];
  };
  const int ld;
  const short bi, bj;
  threadgroup T* dst;
  const device T* src;

  METAL_FUNC Loader(const device T* src_, const int ld_, threadgroup T* dst_, ushort sg, ushort lane)
      : ld(ld_), bi(short((sg * 32 + lane) / TCOLS)), bj(short(VW * ((sg * 32 + lane) % TCOLS))),
        dst(dst_ + bi * DLD + bj), src(src_ + size_t(bi) * ld_ + bj) {}

  METAL_FUNC bool row_in(short r) const { return (EVEN && ALL) || bi + r * TROWS < min(BROWS, short(TROWS * (r + 1))); }

  METAL_FUNC void load_unsafe() const {
    LKM_UNROLL
    for (short r = 0; r < PASSES; ++r)
      if (row_in(r))
        *reinterpret_cast<threadgroup Run*>(dst + r * TROWS * DLD) =
            *reinterpret_cast<const device Run*>(src + size_t(r * TROWS) * ld);
  }

  // dims = (valid columns, valid rows) of the tile; the rest is zero-filled
  METAL_FUNC void load_safe(short2 dims) const {
    LKM_UNROLL
    for (short r = 0; r < PASSES; ++r) {
      const short row = bi + r * TROWS;
      if (!row_in(r)) continue;
      threadgroup T* d = dst + r * TROWS * DLD;
      const device T* s = src + size_t(r * TROWS) * ld;
      if (row < dims.y && bj + VW <= dims.x) {
        *reinterpret_cast<threadgroup Run*>(d) = *reinterpret_cast<const device Run*>(s);
      } else {
        LKM_UNROLL
        for (short e = 0; e < VW; ++e) d[e] = row < dims.y && bj + e < dims.x ? s[e] : T(0);
      }
    }
  }

  // all columns valid (K % BK == 0); rows >= valid_rows zero-filled
  METAL_FUNC void load_rows(short valid_rows) const {
    LKM_UNROLL
    for (short r = 0; r < PASSES; ++r) {
      if (!row_in(r)) continue;
      threadgroup Run* d = reinterpret_cast<threadgroup Run*>(dst + r * TROWS * DLD);
      if (bi + r * TROWS < valid_rows) *d = *reinterpret_cast<const device Run*>(src + size_t(r * TROWS) * ld);
      else *d = Run{};
    }
  }

  METAL_FUNC void next() thread { src += RED_COLS ? size_t(BCOLS) : size_t(BROWS) * ld; }
};

// One threadgroup's BM x BN tile: LDA / LDB = threadgroup row strides of the staged A / B tiles; TA: A staged as
// [BK][BM]; TB: B staged as [BN][BK] (B is [N, K]).
template <typename T, typename U, int BM, int BN, int BK, int WM, int WN, bool TA, bool TB, short LDA, short LDB,
          typename AT = float>
struct BlockMMA {
  using AccT = typename AccOf<AT>::acc;
  using FragT = typename AccOf<AT>::frag;
  LKM_CONST short TM = BM / (8 * WM);
  LKM_CONST short TN = BN / (8 * WN);
  LKM_CONST short TM_stride = 8 * WM;
  LKM_CONST short TN_stride = 8 * WN;
  static_assert(TM * 8 * WM == BM && TN * 8 * WN == BN && BK % 8 == 0, "lkm::BlockMMA: tile / simdgroups");
  // threadgroup strides of A (m, k) and B (k, n)
  LKM_CONST short A_m = TA ? 1 : LDA;
  LKM_CONST short A_k = TA ? LDA : 1;
  LKM_CONST short B_k = TB ? 1 : LDB;
  LKM_CONST short B_n = TB ? LDB : 1;

  Tile<AccT, TM, TN> Ctile;
  short sm, sn;          // this lane's first output row / column inside the tile
  short a_off, b_off;    // this lane's first A (row sm, k = kc) / B (k = kr, column sn) element

  METAL_FUNC BlockMMA(ushort sg, ushort lane) thread {
    const short2 c = lane_coord(lane);
    sm = short(8 * (sg / WN)) + c.y;
    sn = short(8 * (sg % WN)) + c.x;
    a_off = sm * A_m + c.x * A_k;  // A fragment: row c.y, k columns c.x, c.x + 1
    b_off = c.y * B_k + sn * B_n;  // B fragment: k row c.y, columns c.x, c.x + 1
    Ctile.clear();
  }

  // TBs: the staged B tile's type (default T); a half B tile with float A (wav2vec2's f16-exact weights) converts in
  // the fragment loads
  template <typename TBs = T>
  METAL_FUNC void mma(const threadgroup T* As, const threadgroup TBs* Bs) thread {
    As += a_off;
    Bs += b_off;
    LKM_UNROLL
    for (short kk = 0; kk < BK; kk += 8) {
      vec<FragT, 2> a[TM], b[TN];
      LKM_MMA_HINT();
      LKM_UNROLL
      for (short i = 0; i < TM; ++i)
        a[i] = vec<FragT, 2>(FragT(As[i * TM_stride * A_m]), FragT(As[i * TM_stride * A_m + A_k]));
      LKM_MMA_HINT();
      LKM_UNROLL
      for (short j = 0; j < TN; ++j)
        b[j] = vec<FragT, 2>(FragT(Bs[j * TN_stride * B_n]), FragT(Bs[j * TN_stride * B_n + B_n]));
      LKM_MMA_HINT();
      LKM_UNROLL
      for (short i = 0; i < TM; ++i) {
        LKM_UNROLL
        for (short j = 0; j < TN; ++j) {
          const short jj = (i & 1) ? short(TN - 1 - j) : j;  // serpentine: the last B fragment is reused
          frag_mma(Ctile.frag_at(i, jj), a[i], b[jj]);
        }
      }
      As += 8 * A_k;
      Bs += 8 * B_k;
    }
  }

  // mma() over the first nfr fragment rows only (uniform per simdgroup: row fragments past a partial tile's real rows
  // skip their loads and MMAs; the grouped MoE GEMMs, 2026-12-19). No LKM_MMA_HINT barriers: with them the BM 16
  // grouped experts ran 129 vs 92 ms (prefill 128, 30 layers)
  METAL_FUNC void mma_rows(const threadgroup T* As, const threadgroup T* Bs, const short nfr) thread {
    As += a_off;
    Bs += b_off;
    LKM_UNROLL
    for (short kk = 0; kk < BK; kk += 8) {
      vec<FragT, 2> a[TM], b[TN];
      LKM_UNROLL
      for (short i = 0; i < TM; ++i)
        if (i < nfr) a[i] = vec<FragT, 2>(FragT(As[i * TM_stride * A_m]), FragT(As[i * TM_stride * A_m + A_k]));
      LKM_UNROLL
      for (short j = 0; j < TN; ++j)
        b[j] = vec<FragT, 2>(FragT(Bs[j * TN_stride * B_n]), FragT(Bs[j * TN_stride * B_n + B_n]));
      LKM_UNROLL
      for (short i = 0; i < TM; ++i) {
        if (i >= nfr) continue;
        LKM_UNROLL
        for (short j = 0; j < TN; ++j) {
          const short jj = (i & 1) ? short(TN - 1 - j) : j;
          frag_mma(Ctile.frag_at(i, jj), a[i], b[jj]);
        }
      }
      As += 8 * A_k;
      Bs += 8 * B_k;
    }
  }

  // ---- epilogues on the accumulators: op.apply(v) / op.apply(v, c) ----
  template <typename Op>
  METAL_FUNC void apply_epilogue(const thread Op& op) thread {
    LKM_UNROLL
    for (short e = 0; e < Tile<AccT, TM, TN>::kElemsPerTile; ++e) Ctile.elems()[e] = op.apply(Ctile.elems()[e]);
  }

  // element (r, c) of the tile combines with C[r * ldc + c * fdc] (ldc = 0: a row vector such as a bias)
  template <typename CT, typename Op>
  METAL_FUNC void apply_epilogue(const device CT* C, const int ldc, const int fdc, const thread Op& op) thread {
    C += sm * ldc + sn * fdc;
    CT cv[TM][TN][2];  // all reads issued before any is used (see apply_epilogue_safe)
    LKM_UNROLL
    for (short i = 0; i < TM; ++i) {
      LKM_UNROLL
      for (short j = 0; j < TN; ++j) {
        const int o = i * TM_stride * ldc + j * TN_stride * fdc;
        cv[i][j][0] = C[o];
        cv[i][j][1] = C[o + fdc];
      }
    }
    LKM_UNROLL
    for (short i = 0; i < TM; ++i) {
      LKM_UNROLL
      for (short j = 0; j < TN; ++j) {
        thread auto& f = Ctile.frag_at(i, j);
        f.x = op.apply(f.x, cv[i][j][0]);
        f.y = op.apply(f.y, cv[i][j][1]);
      }
    }
  }

  // as apply_epilogue, reading C only inside dims = (valid columns, valid rows)
  template <typename CT, typename Op>
  METAL_FUNC void apply_epilogue_safe(const device CT* C, const int ldc, const int fdc, short2 dims,
                                      const thread Op& op) thread {
    C += sm * ldc + sn * fdc;
    dims -= short2(sn, sm);
    if (dims.x <= 0 || dims.y <= 0) return;
    // All of this thread's C reads are issued before any is used, and a thread whose fragments are all in range takes
    // no per-element branch (2026-12-07: the interleaved read / apply with a branch per element made the residual
    // GEMMs of the Qwen3-ASR encoder 9-13 % slower on the M2 Max than the earlier load-all-then-apply epilogue)
    const bool full = dims.x > (TN - 1) * TN_stride + 1 && dims.y > (TM - 1) * TM_stride;
    CT cv[TM][TN][2];
    LKM_UNROLL
    for (short i = 0; i < TM; ++i) {
      LKM_UNROLL
      for (short j = 0; j < TN; ++j) {
        const int o = i * TM_stride * ldc + j * TN_stride * fdc;
        const short c0 = j * TN_stride;
        const bool row = full || i * TM_stride < dims.y;
        cv[i][j][0] = (row && (full || c0 < dims.x)) ? C[o] : CT(0);
        cv[i][j][1] = (row && (full || c0 + 1 < dims.x)) ? C[o + fdc] : CT(0);
      }
    }
    LKM_UNROLL
    for (short i = 0; i < TM; ++i) {
      LKM_UNROLL
      for (short j = 0; j < TN; ++j) {
        thread auto& f = Ctile.frag_at(i, j);
        const short c0 = j * TN_stride;
        const bool row = full || i * TM_stride < dims.y;
        if (row && (full || c0 < dims.x)) f.x = op.apply(f.x, cv[i][j][0]);
        if (row && (full || c0 + 1 < dims.x)) f.y = op.apply(f.y, cv[i][j][1]);
      }
    }
  }

  // ---- stores (D points at the tile's first element) ----
  METAL_FUNC void store_result(device U* D, const int ldd) const thread {
    D += sm * ldd + sn;
    LKM_UNROLL
    for (short i = 0; i < TM; ++i) {
      LKM_UNROLL
      for (short j = 0; j < TN; ++j) {
        const thread auto& f = Ctile.frag_at(i, j);
        device U* d = D + i * TM_stride * ldd + j * TN_stride;
        d[0] = U(f.x);
        d[1] = U(f.y);
      }
    }
  }

  METAL_FUNC void store_result_safe(device U* D, const int ldd, short2 dims) const thread {
    store_result_slice(D, ldd, short2(0, 0), dims);
  }

  // stores the elements with start <= (column, row) < stop
  METAL_FUNC void store_result_slice(device U* D, const int ldd, short2 start, short2 stop) const thread {
    D += sm * ldd + sn;
    start -= short2(sn, sm);
    stop -= short2(sn, sm);
    if (stop.x <= 0 || stop.y <= 0) return;
    LKM_UNROLL
    for (short i = 0; i < TM; ++i) {
      const short r = i * TM_stride;
      if (r < start.y || r >= stop.y) continue;
      LKM_UNROLL
      for (short j = 0; j < TN; ++j) {
        const thread auto& f = Ctile.frag_at(i, j);
        const short c0 = j * TN_stride;
        device U* d = D + r * ldd + c0;
        if (c0 >= start.x && c0 < stop.x) d[0] = U(f.x);
        if (c0 + 1 >= start.x && c0 + 1 < stop.x) d[1] = U(f.y);
      }
    }
  }
};

// One GEMM configuration: D[M, N] = A[M, K] @ op(B); T = staged element type, U = output type, AccT = accumulator.
template <typename T, typename U, int BM, int BN, int BK, int WM, int WN, bool TA, bool TB, typename AT = float>
struct Gemm {
  LKM_CONST short pad = 16 / sizeof(T);
  LKM_CONST short lda_tgp = TA ? BM + pad : BK + pad;
  LKM_CONST short ldb_tgp = TB ? BK + pad : BN + pad;
  LKM_CONST short tgp_mem_size_a = TA ? BK * (BM + pad) : BM * (BK + pad);
  LKM_CONST short tgp_mem_size_b = TB ? BN * (BK + pad) : BK * (BN + pad);
  LKM_CONST short tgp_size = WM * WN * 32;

  using loader_a_t = Loader<T, TA ? BK : BM, TA ? BM : BK, lda_tgp, !TA, tgp_size>;
  using loader_b_t = Loader<T, TB ? BN : BK, TB ? BK : BN, ldb_tgp, TB, tgp_size>;
  using mma_t = BlockMMA<T, U, BM, BN, BK, WM, WN, TA, TB, lda_tgp, ldb_tgp, AT>;

  // k_iters full BK steps, then (K_ALIGNED false) one last step of lbk columns; M_FULL / N_FULL: the tile has BM rows
  // / BN columns inside the matrix (unchecked loads)
  template <bool M_FULL, bool N_FULL, bool K_ALIGNED>
  static METAL_FUNC void gemm_loop(threadgroup T* As, threadgroup T* Bs, const int k_iters, thread loader_a_t& la,
                                   thread loader_b_t& lb, thread mma_t& mma, const short tgp_bm, const short tgp_bn,
                                   const short lbk) {
    const short2 da = TA ? short2(tgp_bm, BK) : short2(BK, tgp_bm);
    const short2 db = TB ? short2(BK, tgp_bn) : short2(tgp_bn, BK);
    for (int k = 0; k < k_iters; ++k) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (M_FULL) la.load_unsafe();
      else la.load_safe(da);
      if (N_FULL) lb.load_unsafe();
      else lb.load_safe(db);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma.mma(As, Bs);
      la.next();
      lb.next();
    }
    if (!K_ALIGNED && lbk > 0) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      la.load_safe(TA ? short2(tgp_bm, lbk) : short2(lbk, tgp_bm));
      lb.load_safe(TB ? short2(lbk, tgp_bn) : short2(tgp_bn, lbk));
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma.mma(As, Bs);
    }
  }

  // Double-buffered K loop (full tiles, K % BK == 0; As / Bs hold TWO tiles each): the loads of tile k + 1 go to the
  // other buffer while tile k is multiplied, one barrier per K step (gemm_loop: two). 2026-12-07, research: software
  // pipelining with multi-buffered threadgroup tiles (ThunderMittens, an M4 Pro Metal GEMM shader); lokinfer's own code.
  static METAL_FUNC void gemm_loop_db(threadgroup T* As, threadgroup T* Bs, const int k_iters, thread loader_a_t& la,
                                      thread loader_b_t& lb, thread mma_t& mma) {
    la.load_unsafe();
    lb.load_unsafe();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0; k < k_iters; ++k) {
      const bool odd = k & 1;
      if (k + 1 < k_iters) {
        la.next();
        lb.next();
        la.dst += odd ? -tgp_mem_size_a : tgp_mem_size_a;
        lb.dst += odd ? -tgp_mem_size_b : tgp_mem_size_b;
        la.load_unsafe();
        lb.load_unsafe();
      }
      mma.mma(As + (odd ? tgp_mem_size_a : 0), Bs + (odd ? tgp_mem_size_b : 0));
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
};

// ---- implicit-GEMM NHWC conv ------------------------------------------------------------------------------------
// out[n, oh, ow, o] = sum over (kh, kw, c) of in[n, oh * sh - ph + kh * dh, ow * sw - pw + kw * dw, c] * w[o, kh, kw, c]
// as a GEMM: rows m = (n, oh, ow), columns o, K walked as (kh, kw, channel block of BK); channels past C read as 0.
struct ConvParams {
  int N, C, O, H, W, KH, KW, Ho, Wo, sh, sw, ph, pw, dh, dw;
  int M, k_iters, tiles_n, tiles_m, swizzle_log;
};

// A tile [BM rows][BK channels]: thread = one row segment of VW channels. CA (2026-12-04): C % BK == 0 (the host checks):
// vector loads under the (kh, kw) mask only -- the per-element channel tail path doubled the main loop (138 vs 68
// instructions) and its branches slowed small-grid convs (MobileNetV2 / DCGAN-D / ResNet N = 1) by 7-20 %
template <typename T, short BM, short BK, short DLD, short TGP, bool CA = false>
struct ConvLoaderA {
  LKM_CONST short VW = BM * BK / TGP;
  LKM_CONST short TCOLS = BK / VW;
  static_assert(VW >= 1 && BK % VW == 0 && TGP / TCOLS == BM, "lkm::ConvLoaderA: tile / threads");
  struct Run {
    T v[VW];
  };
  const constant ConvParams* p;
  const device T* base;  // in[n] at channel bj
  threadgroup T* dst;
  // 2026-12-04 (regression after the MLX removal: MobileNetV2 / DCGAN-D N=1 +11-20 %): bounds of every (kh, kw) as
  // precomputed bit masks and a row offset advanced by additions (research: MLX's small-filter loader keeps per-row
  // pointers + h / w masks; ours recomputed ih / iw, the bounds and the address multiply on every load). KH, KW <= 32.
  int rowoff;           // ((ih0 + kh dh) W + iw0 + kw dw) C
  uint mh = 0, mw = 0;  // bit kh / kw: that filter row / column is inside the image for this output pixel
  short bj, kh = 0, kw = 0;
  int c0 = 0;

  METAL_FUNC ConvLoaderA(const device T* in, threadgroup T* dst_, int row0, const constant ConvParams* p_, ushort sg,
                         ushort lane)
      : p(p_) {
    const short tid = short(sg * 32 + lane);
    const short bi = tid / TCOLS;
    bj = short(VW * (tid % TCOLS));
    dst = dst_ + bi * DLD + bj;
    const int m = row0 + bi;
    const bool row_ok = m < p->M;
    const int mm = row_ok ? m : 0;
    const int hw = p->Ho * p->Wo;
    const int n = mm / hw, r = mm - n * hw;
    const int oh = r / p->Wo, ow = r - oh * p->Wo;
    const int ih0 = oh * p->sh - p->ph, iw0 = ow * p->sw - p->pw;
    for (int k = 0; k < p->KH; ++k) {
      const int ih = ih0 + k * p->dh;
      mh |= uint(row_ok && ih >= 0 && ih < p->H) << k;
    }
    for (int k = 0; k < p->KW; ++k) {
      const int iw = iw0 + k * p->dw;
      mw |= uint(iw >= 0 && iw < p->W) << k;
    }
    rowoff = (ih0 * p->W + iw0) * p->C;
    base = in + size_t(n) * p->H * p->W * p->C + bj;
  }

  METAL_FUNC void load() const {
    const bool ok = ((mh >> kh) & (mw >> kw) & 1u) != 0;
    const device T* s = base + rowoff + c0;
    if (CA) {
      Run r;
      if (ok) r = *reinterpret_cast<const device Run*>(s);
      else {
        LKM_UNROLL
        for (short e = 0; e < VW; ++e) r.v[e] = T(0);
      }
      *reinterpret_cast<threadgroup Run*>(dst) = r;
      return;
    }
    const int cl = p->C - c0 - bj;  // channels left from this thread's first
    if (ok && cl >= VW) {
      *reinterpret_cast<threadgroup Run*>(dst) = *reinterpret_cast<const device Run*>(s);
      return;
    }
    LKM_UNROLL
    for (short e = 0; e < VW; ++e) dst[e] = ok && e < cl ? s[e] : T(0);
  }

  METAL_FUNC void next() thread {
    c0 += BK;
    if (c0 >= p->C) {
      c0 = 0;
      if (++kw == p->KW) {
        kw = 0;
        ++kh;
        rowoff += (p->dh * p->W - (p->KW - 1) * p->dw) * p->C;
      } else {
        rowoff += p->dw * p->C;
      }
    }
  }
};

// B tile [BN output channels][BK channels] from w [O, KH, KW, C]
template <typename T, short BN, short BK, short DLD, short TGP, bool CA = false>
struct ConvLoaderB {
  LKM_CONST short VW = BN * BK / TGP;
  LKM_CONST short TCOLS = BK / VW;
  static_assert(VW >= 1 && BK % VW == 0 && TGP / TCOLS == BN, "lkm::ConvLoaderB: tile / threads");
  struct Run {
    T v[VW];
  };
  const constant ConvParams* p;
  const device T* base;  // w[o] at channel bj
  threadgroup T* dst;
  short bj, kh = 0, kw = 0;
  int c0 = 0, koff = 0;  // koff = (kh KW + kw) C, advanced by additions
  bool row_ok;

  METAL_FUNC ConvLoaderB(const device T* w, threadgroup T* dst_, int col0, const constant ConvParams* p_, ushort sg,
                         ushort lane)
      : p(p_) {
    const short tid = short(sg * 32 + lane);
    const short bi = tid / TCOLS;
    bj = short(VW * (tid % TCOLS));
    dst = dst_ + bi * DLD + bj;
    const int o = col0 + bi;
    row_ok = o < p->O;
    base = w + size_t(row_ok ? o : 0) * p->KH * p->KW * p->C + bj;
  }

  METAL_FUNC void load() const {
    const device T* s = base + koff + c0;
    if (CA) {
      Run r;
      if (row_ok) r = *reinterpret_cast<const device Run*>(s);
      else {
        LKM_UNROLL
        for (short e = 0; e < VW; ++e) r.v[e] = T(0);
      }
      *reinterpret_cast<threadgroup Run*>(dst) = r;
      return;
    }
    const int cl = p->C - c0 - bj;
    if (row_ok && cl >= VW) {
      *reinterpret_cast<threadgroup Run*>(dst) = *reinterpret_cast<const device Run*>(s);
      return;
    }
    LKM_UNROLL
    for (short e = 0; e < VW; ++e) dst[e] = row_ok && e < cl ? s[e] : T(0);
  }

  METAL_FUNC void next() thread {
    c0 += BK;
    if (c0 >= p->C) {
      c0 = 0;
      koff += p->C;
      if (++kw == p->KW) {
        kw = 0;
        ++kh;
      }
    }
  }
};

}  // namespace lkm
