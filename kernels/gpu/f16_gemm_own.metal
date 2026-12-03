// lokinfer's own f16 GEMM for GPUs without tensor ops (M1 / M2 class), D[M, N] = epilogue(A[M, K] @ W^T), W = [N, K]
// (2026-12-01, L8.23: lokinfer ships no MLX kernel; this replaces the vendored steel GEMM and must beat it).
// No MLX code. Design (research: docs/optimization-diaries/llama3-8b-e2e-f16-mac-gpu.md L8.23):
//  * tile BM x BN x 32, 4 simdgroups (2 x 2), each owning (BM / 2) x (BN / 2) as 8x8 float accumulators; K step 32
//    (our autotune winner; MLX runs 64x64x16 on the M2 Max, measured +4 % slower);
//  * threadgroup memory as contiguous 8x8 blocks (llama.cpp's mul_mm idea): every simdgroup_load has stride 8; A and
//    W both stored with half4 writes ([row][k] blocks), W read through transposed fragment loads;
//  * register prefetch: the next K tile's device loads are issued before the current tile's MMA loop;
//  * rows past M / N are clamped to the last valid row (no bounds checks in the loop), never stored;
//  * epilogue on the float accumulators straight from the registers: + bias, GELU(erf), + residual, clamp (the steel
//    kernel's order), one rounding to half. K % 32 == 0, K / N / lda / ldb multiples of 4 (the host checks).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// The same layout as LkF16oGemmParams (f16_fused.metal): the host fills one struct for both kernels.
struct LkF16gGemmParams {
  int M, N, K, lda, ldb, ldd, ldr, tiles_n, tiles_m, swizzle_log, gemm_k_iterations;
  uint has_bias, act, has_res, has_clamp;
  float lim;
  uint shift_m;  // unused here (rows are clamped instead)
};

inline float lkg_erfc(float z) {  // Numerical Recipes' erfcc, relative error < 1.2e-7 (as f16_fused.metal)
  const float a = fabs(z);
  const float t = 1.0f / (1.0f + 0.5f * a);
  const float poly =
      -1.26551223f +
      t * (1.00002368f +
           t * (0.37409196f +
                t * (0.09678418f +
                     t * (-0.18628806f +
                          t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f))))))));
  const float r = t * exp(-a * a + poly);
  return z >= 0.0f ? r : 2.0f - r;
}
inline float lkg_gelu(float x) { return 0.5f * x * lkg_erfc(-x * 0.70710678118654752f); }

// load mapping: LKG_CONTIG 1 = each thread's slots adjacent in one row (32 contiguous bytes per thread at 64x64, as
// steel's loader), 0 = slots NT apart (rows 32 apart)
#ifndef LKG_FULLPTR
#define LKG_FULLPTR 0  // 1 (one base pointer + row stride): plain 1.04-1.085x steel time, SwiGLU 1.006-1.02 (2026-12-01)
#endif
#ifndef LKG_CONTIG
#define LKG_CONTIG 0  // 1 measured 1.05-1.06x steel time at 256 rows (0: 1.02-1.04)
#endif
#ifndef LKG_SGB
#define LKG_SGB 1
#endif
#ifndef LKG_ILV
#define LKG_ILV 1
#endif
#ifndef LKG_FRAG_FLOAT
#define LKG_FRAG_FLOAT 1
#endif
// fragment type: float (steel's choice: half from threadgroup memory widened per element, float x float MMA) or half
#define LKG_FRAG metal::conditional_t<LKG_FRAG_FLOAT, simdgroup_float8x8, simdgroup_half8x8>

// Tile geometry shared by the kernels below.
template <int BM, int BN>
struct LkgTile {
  static constexpr constant short BK = 32, NT = 128, LD = BK + 8;  // padded row-major tiles (16 bytes per row)
  static constexpr constant short SM = BM / 2, SN = BN / 2, FM = SM / 8, FN = SN / 8;  // per-simdgroup tile / fragment counts
  static constexpr constant short QA = BM * BK / 8, QB = BN * BK / 8;  // 16-byte (8-half) slots per tile: thread t: t, t + NT, ...
  static constexpr constant short NA = (QA + NT - 1) / NT, NB = (QB + NT - 1) / NT;
  // fragment ownership: interleaved (LKG_ILV 1: simdgroup (sy, sx) owns fragment rows sy * 8 + 16 i and columns
  // sx * 8 + 16 j) or contiguous blocks (0)
  static constexpr constant short RS = LKG_ILV ? 16 : 8;
};

// The K loop: C[FM][FN] += A[rows, K] . W[wrows, K]^T for one BM x BN tile. A / W point at the tile's first row; rows
// at or past mrows / nrows (>= 1) are clamped to the last valid one (computed, never stored).
// v4 (2026-12-01, research: per-lane fragment reads from padded row-major tiles, no simdgroup_load, no register
// prefetch -- the layout the fastest M1 / M2 GEMMs use). v1-v3 (8x8-block tiles + simdgroup_load, register prefetch,
// smem or register epilogue) all ran ~8.2 vs steel's 9.3 TF/s on qkv 2048. Then float fragments, 16-byte loads,
// interleaved ownership and llama.cpp / steel's simdgroup fences: steel parity (in-process A/B, bit-identical).
template <int BM, int BN, bool DB = false>
// DB (2026-12-02, research pass 3: steel and MFA run single-stage 2-barrier K loops on M1 / M2; double buffering is the
// open gap): As / Bs hold 2 stages; step kt stores into stage kt & 1 and needs ONE barrier (a thread storing stage
// (kt + 1) & 1 has passed step kt's barrier, so every thread finished reading that stage at step kt - 1).
// W2 != nullptr (the one-loop SwiGLU): tile rows BN / 2.. come from W2 (the up rows), rows below from W (the gate
// rows); nrows then counts valid rows per half.
METAL_FUNC void lkg_kloop(const device half* A, int lda, int mrows, const device half* W, int ldb, int nrows, int K,
                          threadgroup half* As, threadgroup half* Bs, ushort tidx, short sm0, short sn0, short fr, short fc,
                          thread simdgroup_float8x8 (&C)[LkgTile<BM, BN>::FM][LkgTile<BM, BN>::FN],
                          const device half* W2 = nullptr) {
  using T = LkgTile<BM, BN>;
  constexpr short BK = T::BK, NT = T::NT, LD = T::LD, FM = T::FM, FN = T::FN, QA = T::QA, QB = T::QB, NA = T::NA,
                  NB = T::NB, RS = T::RS;
  const device half* pa[NA];
  const device half* pw[NB];
  short sa[NA], sb[NB];  // threadgroup offsets
  _Pragma("clang loop unroll(full)") for (short i = 0; i < NA; i++) {
    const short q = min(short(LKG_CONTIG && NA * NT == QA ? tidx * NA + i : tidx + i * NT), short(QA - 1)), r = q / (BK / 8),
                k = (q % (BK / 8)) * 8;
    pa[i] = A + size_t(min(int(r), mrows - 1)) * lda + k;
    sa[i] = r * LD + k;
  }
  _Pragma("clang loop unroll(full)") for (short i = 0; i < NB; i++) {
    const short q = min(short(LKG_CONTIG && NB * NT == QB ? tidx * NB + i : tidx + i * NT), short(QB - 1)), r = q / (BK / 8),
                k = (q % (BK / 8)) * 8;
    if (W2 && r >= BN / 2)
      pw[i] = W2 + size_t(min(int(r) - BN / 2, nrows - 1)) * ldb + k;
    else
      pw[i] = W + size_t(min(int(r), nrows - 1)) * ldb + k;
    sb[i] = r * LD + k;
  }
  const threadgroup half* fa0 = As + (sm0 + fr) * LD + fc;  // A fragment (i, kk): + RS i LD + 8 kk
  const threadgroup half* fb0 = Bs + (sn0 + fc) * LD + fr;  // W^T fragment (kk, j): k = fr, n = fc / fc + 1
  // Full tiles (2026-12-01, LKG_FULLPTR): every slot of a thread has the same k and rows 32 apart (NT / (BK / 8)), so
  // one base pointer per operand + a fixed row stride replaces the per-slot pointer arrays (steel's loader keeps one
  // pointer; fewer live registers). With W2 (one-loop SwiGLU) slots in the upper half of the tile read the up rows.
  constexpr short RSTEP = NT / (BK / 8);
  const bool fullp = LKG_FULLPTR && !LKG_CONTIG && NA * NT == QA && NB * NT == QB && mrows >= BM &&
                     nrows >= (W2 ? BN / 2 : BN) && (!W2 || (BN / 2) % RSTEP == 0);
  const device half* pa0 = pa[0];
  const device half* pw0 = pw[0];
  const device half* pu0 = W2 ? W2 + (pw[0] - W) - size_t(0) : pw[0];  // the same row / k offset in the up rows
  const size_t sA = size_t(RSTEP) * lda, sW = size_t(RSTEP) * ldb;
  const int nk = K / BK;
  for (int kt = 0; kt < nk; kt++) {
    uint4 va[NA], vb[NB];  // 8 halves each (16-byte loads / stores; half4 was -2..-6 % vs steel)
    if (fullp) {
      _Pragma("clang loop unroll(full)") for (short i = 0; i < NA; i++) va[i] = *(const device uint4*)(pa0 + i * sA);
      _Pragma("clang loop unroll(full)") for (short i = 0; i < NB; i++) {
        const bool up = W2 && i * RSTEP >= BN / 2;
        vb[i] = *(const device uint4*)((up ? pu0 + (i - (BN / 2) / RSTEP) * sW : pw0 + i * sW));
      }
      pa0 += BK;
      pw0 += BK;
      pu0 += BK;
    } else {
      _Pragma("clang loop unroll(full)") for (short i = 0; i < NA; i++) { va[i] = *(const device uint4*)pa[i]; pa[i] += BK; }
      _Pragma("clang loop unroll(full)") for (short i = 0; i < NB; i++) { vb[i] = *(const device uint4*)pw[i]; pw[i] += BK; }
    }
    const short so = DB ? short((kt & 1) * (BM > BN ? BM : BN) * LD) : short(0);  // this step's stage offset
    if (!DB) threadgroup_barrier(mem_flags::mem_threadgroup);  // the previous step's fragment reads are done
    _Pragma("clang loop unroll(full)") for (short i = 0; i < NA; i++)
      if (NA * NT == QA || tidx + i * NT < QA) *(threadgroup uint4*)(As + so + sa[i]) = va[i];
    _Pragma("clang loop unroll(full)") for (short i = 0; i < NB; i++)
      if (NB * NT == QB || tidx + i * NT < QB) *(threadgroup uint4*)(Bs + so + sb[i]) = vb[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)") for (short kk = 0; kk < BK / 8; kk++) {
      LKG_FRAG fa[FM], fb[FN];
      if (LKG_SGB) simdgroup_barrier(mem_flags::mem_none);  // llama.cpp / steel fence placement around the fragment reads
      _Pragma("clang loop unroll(full)") for (short i = 0; i < FM; i++) {
        thread auto& e = fa[i].thread_elements();
        const threadgroup half* q = fa0 + so + RS * i * LD + 8 * kk;
        const half2 v2 = *(const threadgroup half2*)q;  // one 4-byte read (fc even, LD even); 2 scalar reads before
        e[0] = v2.x;
        e[1] = v2.y;
      }
      if (LKG_SGB) simdgroup_barrier(mem_flags::mem_none);
      _Pragma("clang loop unroll(full)") for (short j = 0; j < FN; j++) {
        thread auto& e = fb[j].thread_elements();
        const threadgroup half* q = fb0 + so + RS * j * LD + 8 * kk;
        e[0] = q[0];
        e[1] = q[LD];
      }
      if (LKG_SGB) simdgroup_barrier(mem_flags::mem_none);
      _Pragma("clang loop unroll(full)") for (short i = 0; i < FM; i++)
        _Pragma("clang loop unroll(full)") for (short j = 0; j < FN; j++) {
          const short jj = (i % 2) ? FN - 1 - j : j;  // serpentine: reuse the last B fragment across rows
          simdgroup_multiply_accumulate(C[i][jj], fa[i], fb[jj], C[i][jj]);
        }
    }
  }
}

// D = epilogue(A @ W^T): + bias, GELU, + residual, clamp (the steel kernel's order), one rounding to half.
template <int BM, int BN, bool DB = false>
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_f16g_gemm_nt(
    const device half* A [[buffer(0)]], const device half* W [[buffer(1)]], const device half* bias [[buffer(2)]],
    device half* D [[buffer(3)]], const device half* R [[buffer(4)]], const constant LkF16gGemmParams* p [[buffer(5)]],
    ushort tidx [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  using T = LkgTile<BM, BN>;
  constexpr short FM = T::FM, FN = T::FN, RS = T::RS;
  constexpr int STG = (DB ? 2 : 1) * (BM > BN ? BM : BN) * T::LD;  // DB: 2 stages, each sized for the larger side
  threadgroup half As[DB ? STG : BM * T::LD];  // [BM rows][BK k] (+ pad)
  threadgroup half Bs[DB ? STG : BN * T::LD];  // [BN weight rows][BK k] (+ pad)
  const int tx = int(tid.x) >> p->swizzle_log;
  const int ty = (int(tid.y) << p->swizzle_log) + (int(tid.x) & ((1 << p->swizzle_log) - 1));
  if (p->tiles_n <= tx || p->tiles_m <= ty) return;
  const int row0 = ty * BM, col0 = tx * BN;
  // an 8x8 fragment gives each lane 2 adjacent elements: row fr, columns fc / fc + 1 (the Apple simdgroup-matrix layout)
  const ushort lane = tidx % 32, qid = lane / 4;
  const short fr = (qid & 4) + (lane / 2) % 4, fc = (qid & 2) * 2 + (lane % 2) * 2;
  const short sm0 = LKG_ILV ? (sg / 2) * 8 : (sg / 2) * T::SM, sn0 = LKG_ILV ? (sg % 2) * 8 : (sg % 2) * T::SN;
  simdgroup_float8x8 C[FM][FN];
  _Pragma("clang loop unroll(full)") for (short i = 0; i < FM; i++)
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FN; j++) C[i][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
  const short nr = short(min(BM, p->M - row0)), nc = short(min(BN, p->N - col0));
  lkg_kloop<BM, BN, DB>(A + size_t(row0) * p->lda, p->lda, nr, W + size_t(col0) * p->ldb, p->ldb, nc, p->K, As, Bs, tidx,
                        sm0, sn0, fr, fc, C);
  _Pragma("clang loop unroll(full)") for (short i = 0; i < FM; i++) {
    const short r = sm0 + RS * i + fr;
    if (r >= nr) continue;
    const int row = row0 + r;
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FN; j++) {
      const short c = sn0 + RS * j + fc;
      if (c >= nc) continue;
      const int col = col0 + c;
      const thread auto& el = C[i][j].thread_elements();
      float2 v(el[0], el[1]);
      const bool two = c + 1 < nc;
      if (p->has_bias) v += two ? float2(*(const device half2*)(bias + col)) : float2(bias[col], 0.f);
      if (p->act == 1) v = float2(lkg_gelu(v.x), lkg_gelu(v.y));
      if (p->has_res) {
        const device half* rp = R + size_t(row) * p->ldr + col;
        v += two ? float2(*(const device half2*)rp) : float2(rp[0], 0.f);
      }
      if (p->has_clamp) v = clamp(v, -p->lim, p->lim);
      device half* dp = D + size_t(row) * p->ldd + col;
      if (two)
        *(device half2*)dp = half2(v);
      else
        dp[0] = half(v.x);
    }
  }
}

// SwiGLU GEMM, W = [gate ; up] [2N, K] rows (p->N = N output columns, ldb = K): the threadgroup runs the K loop for the
// gate rows c_col.. and then the up rows N + c_col.. of the same tile (A's second pass mostly from cache), then
// D = silu(g) * u on the float accumulators, one rounding (the contract of lk_f16o_gemm_swiglu).
template <int BM, int BN>
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_f16g_gemm_swiglu_nt(
    const device half* A [[buffer(0)]], const device half* W [[buffer(1)]], device half* D [[buffer(2)]],
    const constant LkF16gGemmParams* p [[buffer(3)]], ushort tidx [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  using T = LkgTile<BM, BN>;
  constexpr short FM = T::FM, FN = T::FN, RS = T::RS;
  threadgroup half As[BM * T::LD];
  threadgroup half Bs[BN * T::LD];
  const int tx = int(tid.x) >> p->swizzle_log;
  const int ty = (int(tid.y) << p->swizzle_log) + (int(tid.x) & ((1 << p->swizzle_log) - 1));
  if (p->tiles_n <= tx || p->tiles_m <= ty) return;
  const int row0 = ty * BM, col0 = tx * BN;
  const ushort lane = tidx % 32, qid = lane / 4;
  const short fr = (qid & 4) + (lane / 2) % 4, fc = (qid & 2) * 2 + (lane % 2) * 2;
  const short sm0 = LKG_ILV ? (sg / 2) * 8 : (sg / 2) * T::SM, sn0 = LKG_ILV ? (sg % 2) * 8 : (sg % 2) * T::SN;
  simdgroup_float8x8 G[FM][FN], U[FM][FN];
  _Pragma("clang loop unroll(full)") for (short i = 0; i < FM; i++)
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FN; j++) {
      G[i][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
      U[i][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
  const short nr = short(min(BM, p->M - row0)), nc = short(min(BN, p->N - col0));
  const device half* Ar = A + size_t(row0) * p->lda;
  lkg_kloop<BM, BN>(Ar, p->lda, nr, W + size_t(col0) * p->ldb, p->ldb, nc, p->K, As, Bs, tidx, sm0, sn0, fr, fc, G);
  lkg_kloop<BM, BN>(Ar, p->lda, nr, W + size_t(p->N + col0) * p->ldb, p->ldb, nc, p->K, As, Bs, tidx, sm0, sn0, fr, fc, U);
  _Pragma("clang loop unroll(full)") for (short i = 0; i < FM; i++) {
    const short r = sm0 + RS * i + fr;
    if (r >= nr) continue;
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FN; j++) {
      const short c = sn0 + RS * j + fc;
      if (c >= nc) continue;
      const thread auto& g = G[i][j].thread_elements();
      const thread auto& u = U[i][j].thread_elements();
      const float2 v(float(g[0]) / (1.0f + exp(-float(g[0]))) * float(u[0]),
                     float(g[1]) / (1.0f + exp(-float(g[1]))) * float(u[1]));
      device half* dp = D + size_t(row0 + r) * p->ldd + col0 + c;
      if (c + 1 < nc)
        *(device half2*)dp = half2(v);
      else
        dp[0] = half(v.x);
    }
  }
}


// One-loop SwiGLU (2026-12-01, L8.23: steel's SwiGLU and lk_f16g_gemm_swiglu_nt run the K loop twice, reading A twice):
// the BN-row weight tile holds BN / 2 gate rows and the matching BN / 2 up rows, so A is staged once per K step and
// the threadgroup outputs BM x BN / 2. With interleaved ownership (LKG_ILV) a simdgroup's fragment columns
// sn0 + 16 j, j < FN / 2, are gate columns and j + FN / 2 the matching up columns: silu(g) * u in registers.
template <int BM, int BN>
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_f16g_gemm_swiglu1_nt(
    const device half* A [[buffer(0)]], const device half* W [[buffer(1)]], device half* D [[buffer(2)]],
    const constant LkF16gGemmParams* p [[buffer(3)]], ushort tidx [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  using T = LkgTile<BM, BN>;
  constexpr short FM = T::FM, FN = T::FN, RS = T::RS, HN = BN / 2;
  static_assert(LKG_ILV && FN % 2 == 0, "gate / up fragment pairing needs interleaved ownership");
  threadgroup half As[BM * T::LD];
  threadgroup half Bs[BN * T::LD];
  const int tx = int(tid.x) >> p->swizzle_log;
  const int ty = (int(tid.y) << p->swizzle_log) + (int(tid.x) & ((1 << p->swizzle_log) - 1));
  if (p->tiles_n <= tx || p->tiles_m <= ty) return;
  const int row0 = ty * BM, col0 = tx * HN;  // output columns col0 .. col0 + HN
  const ushort lane = tidx % 32, qid = lane / 4;
  const short fr = (qid & 4) + (lane / 2) % 4, fc = (qid & 2) * 2 + (lane % 2) * 2;
  const short sm0 = (sg / 2) * 8, sn0 = (sg % 2) * 8;
  simdgroup_float8x8 C[FM][FN];
  _Pragma("clang loop unroll(full)") for (short i = 0; i < FM; i++)
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FN; j++) C[i][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
  const short nr = short(min(BM, p->M - row0)), nc = short(min(int(HN), p->N - col0));
  lkg_kloop<BM, BN>(A + size_t(row0) * p->lda, p->lda, nr, W + size_t(col0) * p->ldb, p->ldb, nc, p->K, As, Bs, tidx, sm0,
                    sn0, fr, fc, C, W + size_t(p->N + col0) * p->ldb);
  _Pragma("clang loop unroll(full)") for (short i = 0; i < FM; i++) {
    const short r = sm0 + RS * i + fr;
    if (r >= nr) continue;
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FN / 2; j++) {
      const short c = sn0 + RS * j + fc;  // < HN: gate column; its up partner is fragment j + FN / 2 (column c + HN)
      if (c >= nc) continue;
      const thread auto& g = C[i][j].thread_elements();
      const thread auto& u = C[i][j + FN / 2].thread_elements();
      const float2 v(float(g[0]) / (1.0f + exp(-float(g[0]))) * float(u[0]),
                     float(g[1]) / (1.0f + exp(-float(g[1]))) * float(u[1]));
      device half* dp = D + size_t(row0 + r) * p->ldd + col0 + c;
      if (c + 1 < nc)
        *(device half2*)dp = half2(v);
      else
        dp[0] = half(v.x);
    }
  }
}

#define LKG_GEMM_NT(BM, BN)                                                                                         \
  template [[host_name("lk_f16g_gemm_nt_" #BM "x" #BN)]] [[kernel]] void lk_f16g_gemm_nt<BM, BN>(                  \
      const device half*, const device half*, const device half*, device half*, const device half*,                 \
      const constant LkF16gGemmParams*, ushort, ushort, uint3);
LKG_GEMM_NT(64, 64)
LKG_GEMM_NT(32, 32)
LKG_GEMM_NT(48, 48)  // metal-flash-attention's M1 / M2 f16 tile (2 x 2 simdgroups of 24 x 24)
LKG_GEMM_NT(64, 32)
LKG_GEMM_NT(32, 64)

#define LKG_GEMM_SWIGLU_NT(BM, BN)                                                                                  \
  template [[host_name("lk_f16g_gemm_swiglu_nt_" #BM "x" #BN)]] [[kernel]] void lk_f16g_gemm_swiglu_nt<BM, BN>(    \
      const device half*, const device half*, device half*, const constant LkF16gGemmParams*, ushort, ushort, uint3);
LKG_GEMM_SWIGLU_NT(64, 64)
LKG_GEMM_SWIGLU_NT(32, 32)
#define LKG_GEMM_SWIGLU1_NT(BM, BN)                                                                                 \
  template [[host_name("lk_f16g_gemm_swiglu1_nt_" #BM "x" #BN)]] [[kernel]] void lk_f16g_gemm_swiglu1_nt<BM, BN>(  \
      const device half*, const device half*, device half*, const constant LkF16gGemmParams*, ushort, ushort, uint3);
LKG_GEMM_SWIGLU1_NT(64, 64)
LKG_GEMM_SWIGLU1_NT(32, 64)

// ---- direct-load GEMM (2026-12-02, L8.23 Mac GEMM gap): no threadgroup memory, no barriers -------------------------
// Research: ThunderMittens (HazyResearch, blog 2024-11-28 "tk-mlx", matmul_custom.metal): M2 loads A / B fragments
// straight from device memory into registers, float accumulators, ~9 % faster than MLX's GEMM on an M2 Pro; Philip
// Turner's register-only M1 Max GEMM (gists 40052a70, 3bda14e8) beat MPS the same way. Re-reads hit L1 / L2 instead of
// threadgroup memory. Each of the 4 simdgroups owns a contiguous (BM / 2) x (BN / 2) block of the BM x BN tile (the
// grid / parameter block of lk_f16g_gemm_nt); per 8-wide K step it loads FM A fragments and FN transposed W fragments
// (simdgroup_load from device), KU steps per loop iteration. Full tiles only (the host checks M % BM, N % BN, K % 8KU).
template <int BM, int BN, int KU>
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_f16g_gemm_direct_nt(
    const device half* A [[buffer(0)]], const device half* W [[buffer(1)]], const device half* bias [[buffer(2)]],
    device half* D [[buffer(3)]], const device half* R [[buffer(4)]], const constant LkF16gGemmParams* p [[buffer(5)]],
    ushort tidx [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short SM = BM / 2, SN = BN / 2, FM = SM / 8, FN = SN / 8;
  const int tx = int(tid.x) >> p->swizzle_log;
  const int ty = (int(tid.y) << p->swizzle_log) + (int(tid.x) & ((1 << p->swizzle_log) - 1));
  if (p->tiles_n <= tx || p->tiles_m <= ty) return;
  const int row0 = ty * BM, col0 = tx * BN;
  const ushort lane = tidx % 32, qid = lane / 4;
  const short fr = (qid & 4) + (lane / 2) % 4, fc = (qid & 2) * 2 + (lane % 2) * 2;
  const short sm0 = (sg / 2) * SM, sn0 = (sg % 2) * SN;
  const int lda = p->lda, ldb = p->ldb, K = p->K;
  const device half* Ap = A + size_t(row0 + sm0) * lda;
  const device half* Wp = W + size_t(col0 + sn0) * ldb;
  simdgroup_float8x8 C[FM][FN];
  _Pragma("clang loop unroll(full)") for (short i = 0; i < FM; i++)
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FN; j++) C[i][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
  for (int k = 0; k < K; k += 8 * KU) {
    _Pragma("clang loop unroll(full)") for (short u = 0; u < KU; u++) {
      simdgroup_half8x8 a[FM], b[FN];
      _Pragma("clang loop unroll(full)") for (short i = 0; i < FM; i++)
        simdgroup_load(a[i], Ap + size_t(i * 8) * lda + k + u * 8, ulong(lda));
      _Pragma("clang loop unroll(full)") for (short j = 0; j < FN; j++)
        simdgroup_load(b[j], Wp + size_t(j * 8) * ldb + k + u * 8, ulong(ldb), ulong2(0, 0), true);
      _Pragma("clang loop unroll(full)") for (short i = 0; i < FM; i++)
        _Pragma("clang loop unroll(full)") for (short j = 0; j < FN; j++)
          simdgroup_multiply_accumulate(C[i][j], a[i], b[j], C[i][j]);
    }
  }
  _Pragma("clang loop unroll(full)") for (short i = 0; i < FM; i++) {
    const int row = row0 + sm0 + 8 * i + fr;
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FN; j++) {
      const int col = col0 + sn0 + 8 * j + fc;
      const thread auto& el = C[i][j].thread_elements();
      float2 v(el[0], el[1]);
      if (p->has_bias) v += float2(*(const device half2*)(bias + col));
      if (p->act == 1) v = float2(lkg_gelu(v.x), lkg_gelu(v.y));
      if (p->has_res) v += float2(*(const device half2*)(R + size_t(row) * p->ldr + col));
      if (p->has_clamp) v = clamp(v, -p->lim, p->lim);
      *(device half2*)(D + size_t(row) * p->ldd + col) = half2(v);
    }
  }
}
#define LKG_DIRECT(BM, BN, KU)                                                                                        \
  template [[host_name("lk_f16g_gemm_direct_nt_" #BM "x" #BN "_k" #KU)]] [[kernel]] void                              \
  lk_f16g_gemm_direct_nt<BM, BN, KU>(const device half*, const device half*, const device half*, device half*,      \
                                     const device half*, const constant LkF16gGemmParams*, ushort, ushort, uint3);
LKG_DIRECT(64, 64, 1)
LKG_DIRECT(64, 64, 2)
LKG_DIRECT(64, 128, 1)
LKG_DIRECT(128, 64, 1)
LKG_DIRECT(32, 32, 2)

// DB plain GEMM (2026-12-02): 2-stage tiles, one barrier per K step (f16.gemm_own_tile=db_64x64)
template [[host_name("lk_f16g_gemm_nt_db_64x64")]] [[kernel]] void lk_f16g_gemm_nt<64, 64, true>(
    const device half*, const device half*, const device half*, device half*, const device half*,
    const constant LkF16gGemmParams*, ushort, ushort, uint3);
