// lokinfer's own causal GQA prefill attention for GPUs without tensor ops (M1 / M2 class), f16 in / out, float math
// (2026-12-01, L8.23: lokinfer ships no MLX kernel; this replaces lk_f16o_attn_steel and must beat it). No MLX code.
//
// Research (docs/optimization-diaries/llama3-8b-e2e-f16-mac-gpu.md, L8.23 attention): MLX's M2 kernel for hd 128 runs
// one query head per threadgroup (32 rows, 4 simdgroups x 8), reloads Q from threadgroup memory every 16-key block and
// pays 3 barriers per 16 keys; neither MLX's prefill nor llama.cpp's flash_attn_ext shares K / V tiles between the
// query heads of a GQA group. Design:
//  * GQA packing: one threadgroup = one kv head, NSG simdgroups x 8 query rows; simdgroup s takes query head
//    kv * G + s % G and the 8-token block s / G: every K / V tile serves G x (NSG / G) x 8 rows (NSG 8, G 4: 64 rows);
//  * Q in registers (float 8x8 fragments, HD / 8 of them), O in registers (float), S per 32-key block in registers;
//  * K and V tiles of BK = 32 keys in separate padded row-major buffers, loaded together with 16-byte loads (rows past
//    the chunk's last key zero-filled: garbage x 0 probability would still be NaN): 2 barriers per 32 keys;
//  * S = Q K^T (per-lane transposed K fragment reads), scaled by scale * log2(e), online softmax with exp2, row
//    reductions over the 4 lanes holding a row (simd_shuffle_xor 1, 8), P kept as float fragments for P V; fast::exp2
//    (the hardware exp2, as MLX: the precise exp2 under math_mode(safe) made the kernel ~20 % slower);
//  * the causal mask only on blocks crossing the diagonal; output O / l stored as half2.
// Layout (lokinfer's, as lk_f16o_attn_steel): q, out [t, q_heads * HD]; kc, vc [cap, kv_heads * HD]; query row i is
// at position pos + i and attends to cache rows 0 .. pos + i. Grid (ceil(t / TOK), kv_heads), threadgroup 32 x NSG,
// TOK = 8 * NSG / G tokens per threadgroup.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

struct LkF16gGqaParams {  // = LkF16oGqaParams (f16_fused.metal)
  uint t, q_heads, kv_heads, cap;
  float scale;
};

template <int HD, int G, int NSG, bool KT = false, bool PF = true, int BKT = 32, bool SGB = false, int SPL = 2, bool QH = true, bool SGL = true, int DBG = 0, int OSPL = 1, bool SKV = false, bool QTG = false, bool LZ = false, bool PI = false, bool LB = false, bool TS = false, bool LF = false, int PVO = 0, bool AL = false, bool HVM = false, bool HKM = false>
[[kernel, max_total_threads_per_threadgroup(32 * NSG)]] void lk_f16g_attn_gqa(
    const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]], const device half* vc [[buffer(2)]],
    const device long* posp [[buffer(3)]], device half* out [[buffer(4)]], constant LkF16gGqaParams& p [[buffer(5)]],
    ushort tidx [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  using QFrag = metal::conditional_t<QH, simdgroup_half8x8, simdgroup_float8x8>;
  constexpr short BK = BKT, LD = HD + 8, NT = 32 * NSG, FD = HD / 8, FK = BK / 8, TOK = 8 * NSG / G;
  constexpr short QV = BK * HD / 8;  // 16-byte slots per K (or V) tile
  static_assert(NSG % G == 0, "whole GQA groups per threadgroup");
  constexpr short LDT = BK + 8;  // the transposed K tile's row stride (KT: Kt[dim][key])
  threadgroup half Ks[KT ? HD * LDT : BK * LD];
  // SKV (2026-12-02, research: MLX steel_attention shares one K / V tile buffer, PR #1899, ~15 KB -> 2 threadgroups per
  // core): V is staged into the K buffer after Q K^T (2 more barriers per block), halving threadgroup memory (BK 32:
  // 17.4 -> 8.7 KB) for more resident threadgroups
  threadgroup half Vs[SKV ? 1 : BK * LD];
  threadgroup half* const Vp = SKV ? Ks : Vs;
  // TS (2026-12-03; disassembly: our K fragment reads are scalar i16 loads + an iadd each, steel's are xy loads with
  // immediate offsets from a K^T tile): every block's K tile is transposed ONCE by the simdgroups (8x8 simdgroup_load
  // + transposed simdgroup_store) into Kt [HD][BK + 8], then the Q K^T loop reads each lane's 2 K elements as one half2
  threadgroup half Kt[TS ? HD * (BK + 8) : 1];

  const int pos = int(posp[0]);
  // G = query heads packed per threadgroup (tid.y = a group of G heads); kv head = qh / (q_heads / kv_heads). G = 4 for
  // Llama: one kv head's 4 heads share each K / V tile; G = 1: one head per threadgroup (MLX's arrangement)
  // kvh: the threadgroup is one GQA group when G == q_heads / kv_heads (the host's G = 4 routes require it): kvh =
  // tid.y, no runtime integer division (2026-12-03, prof-lokinfer lines: 317 of 1107 native instructions on this line)
  // G == 2 on a ratio-2 model (Qwen 16 / 8, 2026-12-09) takes the same division-free path
  const uint qh = tid.y * G + sg % G,
             kvh = G == 4 || (G == 2 && p.q_heads == 2 * p.kv_heads) ? tid.y : qh / (p.q_heads / p.kv_heads);
  // LF (2026-12-03, research pass 4 lever 5: FA3 tile_scheduler longest-first): the last token blocks (most keys under
  // the causal mask) launch first, so short blocks fill the tail instead of a few long ones finishing alone
  const int nTB = (int(p.t) + TOK - 1) / TOK;
  const int tok0 = (LF ? nTB - 1 - int(tid.x) : int(tid.x)) * TOK, tokS = tok0 + (sg / G) * 8;  // this simdgroup's first token
  const int qstride = int(p.q_heads) * HD, kvstride = int(p.kv_heads) * HD;
  const ushort lane = tidx % 32, qid = lane / 4;
  const short fr = (qid & 4) + (lane / 2) % 4, fc = (qid & 2) * 2 + (lane % 2) * 2;  // this lane's fragment row / col
  const int myTok = tokS + fr;                                                        // the query row this lane holds
  const int nKeys = pos + int(p.t);                                                   // keys of the chunk's last row
  const float sl2 = p.scale * 1.44269504088896340736f;                                 // scale * log2(e)

  // Q fragments (float) of the simdgroup's 8 rows; rows past t clamped (computed, never stored)
  // QH: Q and K fragments in half (lossless: the inputs are f16, the MMA accumulates S in float) -- no per-element
  // converts, half the registers for Q
  // QTG (2026-12-02, research: MLX steel_attention re-reads Q from threadgroup memory every K block -- registers go to O
  // and S; ours is register-bound at hd 128): Q staged once per simdgroup in threadgroup memory [8][HD + 8], loaded per
  // fragment in the Q K^T loop; frees FD fragments for OSPL 2 / SPL 4
  constexpr short LDQ = HD + 8;
  threadgroup half Qs[QTG ? NSG * 8 * LDQ : 1];
  threadgroup half* const Qm = Qs + (QTG ? sg * 8 * LDQ : 0);
  QFrag Q[QTG ? 1 : FD];
  if (QTG) {
    const device half* qr = q + size_t(min(myTok, int(p.t) - 1)) * qstride + qh * HD + fc;
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++)
      *(threadgroup half2*)(Qm + fr * LDQ + 8 * d + fc) = *(const device half2*)(qr + 8 * d);
  } else {
    const device half* qr = q + size_t(min(myTok, int(p.t) - 1)) * qstride + qh * HD + fc;
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      const half2 v = *(const device half2*)(qr + 8 * d);
      thread auto& e = Q[d].thread_elements();
      e[0] = v.x;
      e[1] = v.y;
    }
  }
  simdgroup_float8x8 O[FD], O2[OSPL > 1 ? FD : 1];  // OSPL 2: odd key steps accumulate into O2 (independent chains)
  _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
    O[d] = make_filled_simdgroup_matrix<float, 8>(0.f);
    if (OSPL > 1) O2[d] = make_filled_simdgroup_matrix<float, 8>(0.f);
  }
  float mrow = -INFINITY, lrow = 0.f;  // this lane's row: running max (log2 units) and sum

  // keys this threadgroup needs: up to its last valid token's position
  const int tgLastTok = min(tok0 + TOK, int(p.t)) - 1;
  const int kEnd = pos + tgLastTok + 1;            // exclusive
  const int kDiag = pos + tok0;                    // blocks entirely below this key index need no mask
  const int sgLastKey = pos + min(tokS + 7, int(p.t) - 1);  // this simdgroup's last key (inclusive)
  // PF: register prefetch -- the next block's K / V rows are loaded into registers before this block's math, stored to
  // threadgroup memory at the next iteration's start (MLX overlaps its V load with the softmax; v1 loaded K and V
  // together right before the barrier: the load latency was fully exposed)
  constexpr short NS = (QV + NT - 1) / NT;
  uint4 pk[NS], pv[NS];
  // PI (2026-12-03; GPU counters vs MLX steel: ~8 % of our ALU is non-math; steel's loader advances one pointer per
  // block instead of a 64-bit row * stride product per slot per block, which Apple GPUs emulate with several 32-bit
  // ops): per-slot K / V pointers set once, advanced by BK rows after every fetch (fetches run in key order)
  const device half* kp[PI ? NS : 1];
  const device half* vp[PI ? NS : 1];
  if (PI)
    _Pragma("clang loop unroll(full)") for (short i = 0; i < NS; i++) {
      const short slot = tidx + i * NT;
      const short r = slot / (HD / 8), c = (slot % (HD / 8)) * 8;
      const size_t off = size_t(r) * kvstride + kvh * HD + c;
      kp[i] = kc + off;
      vp[i] = vc + off;
    }
  const size_t kstep = size_t(BK) * kvstride;
  auto fetch = [&](int kb) {
    _Pragma("clang loop unroll(full)") for (short i = 0; i < NS; i++) {
      const short slot = tidx + i * NT;
      const short r = slot / (HD / 8), c = (slot % (HD / 8)) * 8;
      pk[i] = uint4(0);
      pv[i] = uint4(0);
      // AL (2026-12-03; MLX runs steel_attention ..._align_Q_t_align_K_t: no bounds checks when the keys fill whole
      // blocks): the host picks this twin only when (pos + t) % BK == 0, so every fetched row is a written key
      if (((QV % NT) == 0 || slot < QV) && (AL || kb + r < nKeys)) {
        if (PI) {
          pk[i] = *(const device uint4*)kp[i];
          pv[i] = *(const device uint4*)vp[i];
        } else {
          const size_t off = size_t(kb + r) * kvstride + kvh * HD + c;
          pk[i] = *(const device uint4*)(kc + off);
          pv[i] = *(const device uint4*)(vc + off);
        }
      }
      if (PI) {
        kp[i] += kstep;
        vp[i] += kstep;
      }
    }
  };
  if (PF) fetch(0);
  const threadgroup half* const klane = Ks + fc * LD + fr;  // LB: this lane's K^T fragment element base
  const threadgroup half* const ktlaneKT = Ks + (KT ? fr * LDT + fc : 0);  // LB + KT: lane base in the K^T tile
  const threadgroup half* const ktlane = Kt + (TS ? fr * (BK + 8) + fc : 0);  // TS: this lane's K^T element pair base
  for (int k0 = 0; k0 < kEnd; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);  // the previous block's fragment reads are done
    if (!PF) fetch(k0);
    _Pragma("clang loop unroll(full)") for (short i = 0; i < NS; i++) {
      const short slot = tidx + i * NT;
      if ((QV % NT) != 0 && slot >= QV) break;
      const short r = slot / (HD / 8), c = (slot % (HD / 8)) * 8;
      if (KT) {  // transposed: Kt[c + e][r] (scalar stores: SLOWER, 2026-12-01: sg8 2048 @ 0 5.03 -> 5.51 ms)
        // 2026-12-03: as_type (register-only); the old `(const thread half*)&pk[i]` cast put pk on the STACK -- the
        // reason the transposed-K variants (lzkt / lzkt16 / lzktlb) measured slower
        const half4 k0h = as_type<half4>(pk[i].xy), k1h = as_type<half4>(pk[i].zw);
        threadgroup half* kd = Ks + c * LDT + r;
        _Pragma("clang loop unroll(full)") for (short e = 0; e < 4; e++) {
          kd[e * LDT] = k0h[e];
          kd[(4 + e) * LDT] = k1h[e];
        }
      } else {
        *(threadgroup uint4*)(Ks + r * LD + c) = pk[i];
      }
      if (!SKV) *(threadgroup uint4*)(Vs + r * LD + c) = pv[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (TS) {  // transpose the K tile once: (BK / 8) x (HD / 8) 8x8 blocks over the simdgroups
      constexpr short LT = BK + 8, NBK = BK / 8, NB = NBK * (HD / 8);
      for (short b = sg; b < NB; b += NSG) {
        const short kb = b % NBK, db = b / NBK;
        simdgroup_half8x8 f;
        simdgroup_load(f, Ks + (kb * 8) * LD + db * 8, LD);
        simdgroup_store(f, Kt + (db * 8) * LT + kb * 8, LT, ulong2(0, 0), true);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!SKV && PF && k0 + BK < kEnd) fetch(k0 + BK);  // in flight during this block's math
    if (!SKV && k0 > sgLastKey) continue;  // the whole block is in this simdgroup's future (barriers stay uniform)
    const bool act = SKV ? k0 <= sgLastKey : true;

    // S [8 rows][32 keys] = Q K^T, accumulated in SPL independent sets over interleaved dim steps, summed at the end.
    // v1 (one accumulator per key fragment): the compiler ran each S column's 16 dim steps as ONE dependent MMA chain
    // (native code: 4 MMAs into the same registers between load batches; MMA latency ~2x its issue interval), half the
    // matrix unit's throughput.
    simdgroup_float8x8 SA[SPL][FK];
    _Pragma("clang loop unroll(full)") for (short u = 0; u < SPL; u++)
      _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) SA[u][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
    if (act) _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      _Pragma("clang loop unroll(full)") for (short jj = 0; jj < FK; jj++) {
        QFrag kf;  // (k = dim, n = key): element (fr, fc / fc + 1) = K[key jj*8 + fc (+1)][dim d*8 + fr]
        thread auto& e = kf.thread_elements();
        if constexpr (HKM && KT && QH) {  // 2026-12-03: K^T tile -> hardware simdgroup_load (half), no per-lane math
          simdgroup_load(kf, Ks + (d * 8) * LDT + jj * 8, LDT);
        } else if constexpr (TS) {
          const half2 kk = *(const threadgroup half2*)(ktlane + (d * 8) * (BK + 8) + jj * 8);
          e[0] = kk.x;
          e[1] = kk.y;
        } else if constexpr (LB && KT) {  // 2026-12-03: steel's full pattern -- K stored transposed during the fetch (no
                                         // extra barrier) + one lane base with compile-time offsets (half2 / xy loads)
          const half2 kk = *(const threadgroup half2*)(ktlaneKT + (d * 8) * LDT + jj * 8);
          e[0] = kk.x;
          e[1] = kk.y;
        } else if constexpr (LB) {  // 2026-12-03 (disassembly vs steel: our transposed simdgroup_load = scalar i16 loads each
                   // after its own iadd; steel = base register + immediate offsets): one lane base, compile-time offsets
          e[0] = klane[(jj * 8) * LD + d * 8];
          e[1] = klane[(jj * 8 + 1) * LD + d * 8];
        } else if constexpr (SGL && QH) {  // one fused transposed load of the 8 keys x 8 dims block
          simdgroup_load(kf, Ks + (jj * 8) * LD + d * 8, LD, ulong2(0, 0), true);
        } else if constexpr (KT) {
          const half2 kk = *(const threadgroup half2*)(Ks + (d * 8 + fr) * LDT + jj * 8 + fc);
          e[0] = kk.x;
          e[1] = kk.y;
        } else {
          const threadgroup half* kp = Ks + (jj * 8 + fc) * LD + d * 8 + fr;
          e[0] = kp[0];
          e[1] = kp[LD];
        }
        if constexpr (QTG) {
          QFrag qf;
          simdgroup_load(qf, Qm + d * 8, LDQ);
          simdgroup_multiply_accumulate(SA[d % SPL][jj], qf, kf, SA[d % SPL][jj]);
        } else {
          simdgroup_multiply_accumulate(SA[d % SPL][jj], Q[d], kf, SA[d % SPL][jj]);
        }
      }
    }
    if (SKV) {  // stage V into the (now free) K buffer; the next block's fetch overlaps the softmax and P V
      threadgroup_barrier(mem_flags::mem_threadgroup);
      _Pragma("clang loop unroll(full)") for (short i = 0; i < NS; i++) {
        const short slot = tidx + i * NT;
        if ((QV % NT) != 0 && slot >= QV) break;
        const short r = slot / (HD / 8), c = (slot % (HD / 8)) * 8;
        *(threadgroup uint4*)(Ks + r * LD + c) = pv[i];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (PF && k0 + BK < kEnd) fetch(k0 + BK);
      if (!act) continue;
    }
    simdgroup_float8x8 S[FK];
    _Pragma("clang loop unroll(full)") for (short jj = 0; jj < FK; jj++) {
      S[jj] = SA[0][jj];
      thread auto& a = S[jj].thread_elements();
      _Pragma("clang loop unroll(full)") for (short u = 1; u < SPL; u++) {
        const thread auto& b2 = SA[u][jj].thread_elements();
        a[0] = a[0] + b2[0];
        a[1] = a[1] + b2[1];
      }
    }
    float alpha = 1.f;
    bool resc = true;
    if (DBG != 2) {
    // scale, causal mask (only blocks crossing the diagonal), row max
    const bool masked = k0 + BK > kDiag;
    const int rowLast = pos + myTok;  // this row's last key
    float bmax = -INFINITY;
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
      thread auto& e = S[j].thread_elements();
      const int key = k0 + j * 8 + fc;
      float s0 = float(e[0]) * sl2, s1 = float(e[1]) * sl2;
      if (masked) {
        if (key > rowLast) s0 = -INFINITY;
        if (key + 1 > rowLast) s1 = -INFINITY;
      }
      e[0] = s0;
      e[1] = s1;
      bmax = max(bmax, max(s0, s1));
    }
    bmax = max(bmax, simd_shuffle_xor(bmax, 1));
    bmax = max(bmax, simd_shuffle_xor(bmax, 8));
    float mnew = max(mrow, bmax);
    // LZ (2026-12-03, research: FlashAttention-4's conditional rescaling, arXiv 2603.05451): keep the stale row max
    // unless some row of the simdgroup grew by more than 8 (log2 units) -> P <= 2^8, exact in float; the O rescale
    // below is skipped (simdgroup-uniform branch). Steel / v1 rescale O on every block.
    resc = true;
    if (LZ) {
      resc = simd_any(mnew > mrow + 8.f);
      if (!resc) mnew = mrow;
    }
    alpha = (!resc || mnew == -INFINITY) ? 1.f : fast::exp2(mrow - mnew);  // mrow = -inf at start: exp2(-inf) = 0
    float bsum = 0.f;
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
      thread auto& e = S[j].thread_elements();
      const float p0 = mnew == -INFINITY ? 0.f : fast::exp2(float(e[0]) - mnew);
      const float p1 = mnew == -INFINITY ? 0.f : fast::exp2(float(e[1]) - mnew);
      e[0] = p0;
      e[1] = p1;
      bsum += p0 + p1;
    }
    bsum += simd_shuffle_xor(bsum, 1);
    bsum += simd_shuffle_xor(bsum, 8);
    lrow = lrow * alpha + bsum;
    mrow = mnew;
    }
    // O = O * alpha + P V
    if (!LZ || resc) _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      thread auto& e = O[d].thread_elements();
      e[0] *= alpha;
      e[1] *= alpha;
      if (OSPL > 1) {
        thread auto& e2 = O2[d].thread_elements();
        e2[0] *= alpha;
        e2[1] *= alpha;
      }
    }
    // DBG (measurement only, wrong output): 1 = no P V, 2 = no softmax
    if (DBG != 1) {
    // P V: per key step, the FD V fragments in groups of VG reads then VG MMAs
    constexpr short VG = 1;  // 8 reads then 8 MMAs (+ fences): 2048 @ 0 5.0 -> 8.0 ms (2026-12-01)
    // PVO (parity plan step 4, 2026-12-03; research: MLX steel's P V loop is output-fragment OUTER, key-fragment inner,
    // so each O fragment takes its key steps back to back and stays in the register cache (dougallj applegpu "Register
    // Cache"; metal-benchmarks: FMA with one changing operand = 2x the issue rate); ours changed O on every MMA):
    // 1 = d outer / jj inner; 2 = + steel's simdgroup_barrier(mem_none) pair around each V load (BD >= 128)
    if constexpr (PVO > 0) {
      _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
        _Pragma("clang loop unroll(full)") for (short jj = 0; jj < FK; jj++) {
          simdgroup_float8x8 vf;
          if (PVO > 1) simdgroup_barrier(mem_flags::mem_none);
          thread auto& e = vf.thread_elements();
          const half2 v = *(const threadgroup half2*)(Vp + (jj * 8 + fr) * LD + d * 8 + fc);
          e[0] = float(v.x);
          e[1] = float(v.y);
          if (PVO > 1) simdgroup_barrier(mem_flags::mem_none);
          simdgroup_multiply_accumulate(O[d], S[jj], vf, O[d]);
        }
      }
    } else
    _Pragma("clang loop unroll(full)") for (short jj = 0; jj < FK; jj++) {
      _Pragma("clang loop unroll(full)") for (short d0 = 0; d0 < FD; d0 += VG) {
        simdgroup_float8x8 vf[VG];  // (k = key, n = dim): element (fr, fc / fc + 1) = V[key jj*8 + fr][dim d*8 + fc (+1)]
        if (SGB) simdgroup_barrier(mem_flags::mem_none);
        _Pragma("clang loop unroll(full)") for (short d = 0; d < VG; d++) {
          thread auto& e = vf[d].thread_elements();
          if constexpr (HVM) {  // 2026-12-03 (parity work, replica HV: -2.5 %): hardware simdgroup_load (half), widened
            simdgroup_half8x8 vh;  // in registers -- no per-lane address math
            simdgroup_load(vh, Vp + (jj * 8) * LD + (d0 + d) * 8, LD);
            const thread auto& eh = vh.thread_elements();
            e[0] = float(eh[0]);
            e[1] = float(eh[1]);
          } else {
          const half2 v = *(const threadgroup half2*)(Vp + (jj * 8 + fr) * LD + (d0 + d) * 8 + fc);
          e[0] = float(v.x);
          e[1] = float(v.y);
          }
        }
        if (SGB) simdgroup_barrier(mem_flags::mem_none);
        _Pragma("clang loop unroll(full)") for (short d = 0; d < VG; d++)
          if (OSPL > 1 && (jj & 1))
            simdgroup_multiply_accumulate(O2[d0 + d], S[jj], vf[d], O2[d0 + d]);
          else
            simdgroup_multiply_accumulate(O[d0 + d], S[jj], vf[d], O[d0 + d]);
      }
    }
    }
  }
  if (myTok >= int(p.t)) return;
  if (OSPL > 1) {
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      thread auto& e = O[d].thread_elements();
      const thread auto& e2 = O2[d].thread_elements();
      e[0] = e[0] + e2[0];
      e[1] = e[1] + e2[1];
    }
  }
  const float inv = 1.f / lrow;
  device half* orow = out + size_t(myTok) * qstride + qh * HD + fc;
  _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
    const thread auto& e = O[d].thread_elements();
    *(device half2*)(orow + 8 * d) = half2(float(e[0]) * inv, float(e[1]) * inv);
  }
}

#define LKG_ATTN_GQA(HD, G, NSG)                                                                                    \
  template [[host_name("lk_f16g_attn_gqa_hd" #HD "_g" #G "_sg" #NSG)]] [[kernel]] void lk_f16g_attn_gqa<HD, G, NSG, false, true>( \
      const device half*, const device half*, const device half*, const device long*, device half*,                 \
      constant LkF16gGqaParams&, ushort, ushort, uint3);
LKG_ATTN_GQA(128, 4, 8)
LKG_ATTN_GQA(128, 4, 16)
LKG_ATTN_GQA(128, 4, 4)
LKG_ATTN_GQA(64, 4, 8)
LKG_ATTN_GQA(64, 4, 16)
template [[host_name("lk_f16g_attn_gqa_hd128_g1_sg4")]] [[kernel]] void lk_f16g_attn_gqa<128, 1, 4, false, true, 32>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_gqa_hd128_g2_sg8")]] [[kernel]] void lk_f16g_attn_gqa<128, 2, 8, false, true, 32>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_bk16")]] [[kernel]] void lk_f16g_attn_gqa<128, 4, 8, false, true, 16>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg4_bk16")]] [[kernel]] void lk_f16g_attn_gqa<128, 4, 4, false, true, 16>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
// SKV: one shared K / V tile buffer (2026-12-02)
#define LKG_ATTN_SKV(NSG, BKT)                                                                                     \
  template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg" #NSG "_bk" #BKT "_skv")]] [[kernel]] void                     \
  lk_f16g_attn_gqa<128, 4, NSG, false, true, BKT, false, 2, true, true, 0, 1, true>(                                 \
      const device half*, const device half*, const device half*, const device long*, device half*,                 \
      constant LkF16gGqaParams&, ushort, ushort, uint3);
LKG_ATTN_SKV(4, 32)
LKG_ATTN_SKV(8, 32)
LKG_ATTN_SKV(4, 16)
// QTG / SGB variants (2026-12-02): Q from threadgroup memory (+ 2 O sets / 4 S sets), fences around single V loads
#define LKG_ATTN_V(NAME, NSG, SGB, SPL, OSPL, QTG, SKV)                                                                \
  template [[host_name("lk_f16g_attn_gqa_hd128_g4_" NAME)]] [[kernel]] void                                       \
  lk_f16g_attn_gqa<128, 4, NSG, false, true, 32, SGB, SPL, true, true, 0, OSPL, SKV, QTG>(                       \
      const device half*, const device half*, const device half*, const device long*, device half*,                 \
      constant LkF16gGqaParams&, ushort, ushort, uint3);
// sg8 + QTG needs the shared K / V buffer (Q 17.4 KB + separate K and V 17.4 KB > the 32 KB threadgroup limit)
LKG_ATTN_V("sg8_sgb", 8, true, 2, 1, false, false)
LKG_ATTN_V("sg8_qtg", 8, false, 2, 1, true, true)
LKG_ATTN_V("sg8_qtg_o2", 8, false, 2, 2, true, true)
LKG_ATTN_V("sg8_qtg_s4", 8, false, 4, 1, true, true)
LKG_ATTN_V("sg4_qtg", 4, false, 2, 1, true, false)
LKG_ATTN_V("sg4_qtg_o2", 4, false, 2, 2, true, false)
// LZ: lazy O rescaling (2026-12-03)
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lz")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, false, true, 32, false, 2, true, true, 0, 1, false, false, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
// PI: pointer-increment K / V fetch (+ lazy rescale), 2026-12-03
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzpi")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, false, true, 32, false, 2, true, true, 0, 1, false, false, true, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
// KT + LZ (2026-12-03): K tile stored transposed (steel's BlockLoaderT: per-element stores), plain per-lane K reads,
// lazy rescale; counters put ~11 of our 13 non-math ALU points in the Q K^T half
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzkt")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, true, true, 32, false, 2, true, false, 0, 1, false, false, true, false>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
// LB + LZ (2026-12-03): lane-base K fragment reads with immediate offsets
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzlb")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, false, true, 32, false, 2, true, false, 0, 1, false, false, true, false, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
// TS + LZ (2026-12-03): simdgroup-op K transpose per block, half2 K reads
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzts")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, false, true, 32, false, 2, true, false, 0, 1, false, false, true, false, false, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
// KT on fetch with steel's 16-key blocks + lazy rescale, sg 8 / 4 (2026-12-03)
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzkt16")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, true, true, 16, false, 2, true, false, 0, 1, false, false, true, false, false, false>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg4_lzkt16")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 4, true, true, 16, false, 2, true, false, 0, 1, false, false, true, false, false, false>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
// + float Q / K fragments (steel WN = 1: MMAInType = float), 2026-12-03
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzkt16f")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, true, true, 16, false, 2, false, false, 0, 1, false, false, true, false, false, false>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg4_lzkt16f")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 4, true, true, 16, false, 2, false, false, 0, 1, false, false, true, false, false, false>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
// KT on fetch + lane-base half2 K reads + lazy rescale (2026-12-03: both halves of steel's K pattern)
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzktlb32")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, true, true, 32, false, 2, true, false, 0, 1, false, false, true, false, true, false>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzktlb16")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, true, true, 16, false, 2, true, false, 0, 1, false, false, true, false, true, false>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
// float Q / K fragments on the best kernel (2026-12-03: our loop issues FEWER instructions per key than steel's but the
// F32 pipe runs at 69 vs 76 %: steel multiplies float x float (WN = 1), ours half x half -> float)
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzf")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, false, true, 32, false, 2, false, false, 0, 1, false, false, true, false, false, false>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzflf")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, false, true, 32, false, 2, false, false, 0, 1, false, false, true, false, false, false, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
// best own (lz + float frags + longest-first) with the shared K / V buffer at 64 / 32 keys (MFA traverses 128-key blocks on
// M1 / M2: fewer per-block fixed costs at long KV), 2026-12-03
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzflf_skv64")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, false, true, 64, false, 2, false, false, 0, 1, true, false, true, false, false, false, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzflf_skv32")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, false, true, 32, false, 2, false, false, 0, 1, true, false, true, false, false, false, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
// parity plan step 1 (H1 barrier gating): 4-simdgroup threadgroups; with the shared K / V buffer (8.7 KB) 2-3 fit per
// core, as steel's 4-simdgroup ~15 KB threadgroups (2026-12-03)
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg4_lzflf")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 4, false, true, 32, false, 2, false, false, 0, 1, false, false, true, false, false, false, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg4_lzflf_skv32")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 4, false, true, 32, false, 2, false, false, 0, 1, true, false, true, false, false, false, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
// parity plan step 2 (H2 register prefetch pressure): the best kernel with PF = false (K / V loaded after the barrier,
// as steel), 2026-12-03
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzflf_nopf")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, false, false, 32, false, 2, false, false, 0, 1, false, false, true, false, false, false, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
// parity plan step 3 (H3 accumulator sets): the best kernel with SPL = 1 (one S accumulator set), 2026-12-03
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzflf_spl1")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, false, true, 32, false, 1, false, false, 0, 1, false, false, true, false, false, false, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
// parity plan step 4: steel's P V order on the best kernel (pvo1), + V-load fences (pvo2), 2026-12-03
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzflf_pvo1")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, false, true, 32, false, 2, false, false, 0, 1, false, false, true, false, false, false, true, 1>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzflf_pvo2")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, false, true, 32, false, 2, false, false, 0, 1, false, false, true, false, false, false, true, 2>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
// aligned twin of the best kernel (no per-slot key bounds check), 2026-12-03
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzflf_a")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, false, true, 32, false, 2, false, false, 0, 1, false, false, true, false, false, false, true, 0, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
// best packed kernel + hardware V loads (step 6a), 2026-12-03
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzflfhv")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, false, true, 32, false, 2, false, false, 0, 1, false, false, true, false, false, false, true, 0, false, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzflfhv_a")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, false, true, 32, false, 2, false, false, 0, 1, false, false, true, false, false, false, true, 0, true, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
// the best packed kernel for GQA ratio 2 (Qwen3-ASR LM 16 / 8; S10 2026-12-09: rep2mh only tied MLX at 161-515 rows)
template [[host_name("lk_f16g_attn_gqa_hd128_g2_sg8_lzflfhv")]] [[kernel]] void
lk_f16g_attn_gqa<128, 2, 8, false, true, 32, false, 2, false, false, 0, 1, false, false, true, false, false, false, true, 0, false, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_gqa_hd128_g2_sg8_lzflfhv_a")]] [[kernel]] void
lk_f16g_attn_gqa<128, 2, 8, false, true, 32, false, 2, false, false, 0, 1, false, false, true, false, false, false, true, 0, true, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_gqa_hd128_g2_sg4_lzflfhv")]] [[kernel]] void
lk_f16g_attn_gqa<128, 2, 4, false, true, 32, false, 2, false, false, 0, 1, false, false, true, false, false, false, true, 0, false, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_gqa_hd128_g2_sg4_lzflfhv_a")]] [[kernel]] void
lk_f16g_attn_gqa<128, 2, 4, false, true, 32, false, 2, false, false, 0, 1, false, false, true, false, false, false, true, 0, true, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
// packed kernel: K^T tile (as_type stores) + hardware half Q / K loads + hardware V loads (step 6a), 2026-12-03
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzlfkthv")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, true, true, 32, false, 2, true, false, 0, 1, false, false, true, false, false, false, true, 0, false, true, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_gqa_hd128_g4_sg8_lzlfkthv_a")]] [[kernel]] void
lk_f16g_attn_gqa<128, 4, 8, true, true, 32, false, 2, true, false, 0, 1, false, false, true, false, false, false, true, 0, true, true, true>(
    const device half*, const device half*, const device half*, const device long*, device half*,
    constant LkF16gGqaParams&, ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_gqa_dbg_nopv")]] [[kernel]] void lk_f16g_attn_gqa<128, 4, 8, false, true, 32, false, 2, true, true, 1>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_gqa_dbg_nosm")]] [[kernel]] void lk_f16g_attn_gqa<128, 4, 8, false, true, 32, false, 2, true, true, 2>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);

// ---- v2: metal-flash-attention-style head-dimension blocking (2026-12-01, L8.23) -----------------------------------
// Research (MFA AttentionDescriptor+Parameters.swift, FP16 forward on M1 / M2, hd 128: 32 rows per threadgroup, 128 keys
// per traversal block, 32-wide head blocks, only Q cached in registers, O NOT in registers; README ~85 % ALU on M1;
// steel and lk_f16g_attn_gqa (v1) sit at ~50-56 % of the M2 Max peak and v1's register budget (102 GPRs) left no room).
// Here, with lokinfer's GQA packing on top: NSG = G simdgroups = the G query heads of one kv head x 8 tokens.
//  * per 128-key block: S [8][128] (16 float fragments) accumulated over four 32-dim blocks, each staging one K tile
//    [128 keys][32 dims] in threadgroup memory (Q in registers as half fragments);
//  * softmax on S in registers (as v1);
//  * P V per 32-dim block: stage the V tile, read the simdgroup's O slice [8][32] (float, threadgroup memory), rescale
//    by alpha, accumulate the 16 key steps into 4 independent fragments, write back;
//  * O / l stored at the end. Threadgroup memory: K / V tile 128 x 40 halves (10 KB) + O G x 8 x HD floats (16 KB).
template <int HD, int G>
[[kernel, max_total_threads_per_threadgroup(32 * G)]] void lk_f16g_attn_db(
    const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]], const device half* vc [[buffer(2)]],
    const device long* posp [[buffer(3)]], device half* out [[buffer(4)]], constant LkF16gGqaParams& p [[buffer(5)]],
    ushort tidx [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short NSG = G, NT = 32 * NSG, BK = 128, DB = 32, LDT = DB + 8, FD = HD / 8, FK = BK / 8, FDB = DB / 8;
  constexpr short SLOTS = BK * DB / 8;  // 16-byte slots per K / V tile
  threadgroup half T[BK * LDT];                 // the current K or V tile [key][32 dims]
  threadgroup float Os[NSG * 8 * HD];           // O per simdgroup [8 rows][HD]
  threadgroup float* Om = Os + sg * 8 * HD;

  const int pos = int(posp[0]);
  const uint kvh = tid.y, qh = kvh * G + sg;
  const int tok0 = int(tid.x) * 8;
  const int qstride = int(p.q_heads) * HD, kvstride = int(p.kv_heads) * HD;
  const ushort lane = tidx % 32, qid = lane / 4;
  const short fr = (qid & 4) + (lane / 2) % 4, fc = (qid & 2) * 2 + (lane % 2) * 2;
  const int myTok = tok0 + fr;
  const int nKeys = pos + int(p.t);
  const float sl2 = p.scale * 1.44269504088896340736f;

  simdgroup_half8x8 Q[FD];
  {
    const device half* qr = q + size_t(min(myTok, int(p.t) - 1)) * qstride + qh * HD + fc;
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      const half2 v = *(const device half2*)(qr + 8 * d);
      thread auto& e = Q[d].thread_elements();
      e[0] = v.x;
      e[1] = v.y;
    }
  }
  for (short i = lane; i < 8 * HD; i += 32) Om[i] = 0.f;
  float mrow = -INFINITY, lrow = 0.f;

  const int tgLastTok = min(tok0 + 8, int(p.t)) - 1;
  const int kEnd = pos + tgLastTok + 1;
  const int kDiag = pos + tok0;
  const int rowLast = pos + myTok;
  auto loadTile = [&](const device half* base, int k0, int d0) {
    _Pragma("clang loop unroll(full)") for (short i = 0; i < (SLOTS + NT - 1) / NT; i++) {
      const short slot = tidx + i * NT;
      if ((SLOTS % NT) != 0 && slot >= SLOTS) break;
      const short r = slot / (DB / 8), c = (slot % (DB / 8)) * 8;
      uint4 v = uint4(0);
      if (k0 + r < nKeys) v = *(const device uint4*)(base + size_t(k0 + r) * kvstride + kvh * HD + d0 + c);
      *(threadgroup uint4*)(T + r * LDT + c) = v;
    }
  };
  for (int k0 = 0; k0 < kEnd; k0 += BK) {
    // S = Q K^T over the 4 head blocks
    simdgroup_float8x8 S[FK];
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) S[j] = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (short db = 0; db < FD / FDB; db++) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loadTile(kc, k0, db * DB);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
        _Pragma("clang loop unroll(full)") for (short dd = 0; dd < FDB; dd++) {
          simdgroup_half8x8 kf;  // (k = dim, n = key), K tile transposed on load
          simdgroup_load(kf, T + (j * 8) * LDT + dd * 8, LDT, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(S[j], Q[db * FDB + dd], kf, S[j]);
        }
      }
    }
    // scale, mask, online softmax (as v1)
    const bool masked = k0 + BK > kDiag;
    float bmax = -INFINITY;
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
      thread auto& e = S[j].thread_elements();
      const int key = k0 + j * 8 + fc;
      float s0 = float(e[0]) * sl2, s1 = float(e[1]) * sl2;
      if (masked) {
        if (key > rowLast) s0 = -INFINITY;
        if (key + 1 > rowLast) s1 = -INFINITY;
      }
      e[0] = s0;
      e[1] = s1;
      bmax = max(bmax, max(s0, s1));
    }
    bmax = max(bmax, simd_shuffle_xor(bmax, 1));
    bmax = max(bmax, simd_shuffle_xor(bmax, 8));
    const float mnew = max(mrow, bmax);
    const float alpha = mnew == -INFINITY ? 1.f : fast::exp2(mrow - mnew);
    float bsum = 0.f;
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
      thread auto& e = S[j].thread_elements();
      const float p0 = mnew == -INFINITY ? 0.f : fast::exp2(float(e[0]) - mnew);
      const float p1 = mnew == -INFINITY ? 0.f : fast::exp2(float(e[1]) - mnew);
      e[0] = p0;
      e[1] = p1;
      bsum += p0 + p1;
    }
    bsum += simd_shuffle_xor(bsum, 1);
    bsum += simd_shuffle_xor(bsum, 8);
    lrow = lrow * alpha + bsum;
    mrow = mnew;
    // O[:, db] = O[:, db] * alpha + P V[:, db]
    for (short db = 0; db < FD / FDB; db++) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loadTile(vc, k0, db * DB);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      simdgroup_float8x8 o[FDB];
      _Pragma("clang loop unroll(full)") for (short dd = 0; dd < FDB; dd++) {
        simdgroup_load(o[dd], Om + db * DB + dd * 8, HD);
        thread auto& e = o[dd].thread_elements();
        e[0] *= alpha;
        e[1] *= alpha;
      }
      _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
        _Pragma("clang loop unroll(full)") for (short dd = 0; dd < FDB; dd++) {
          simdgroup_float8x8 vf;  // (k = key, n = dim)
          thread auto& e = vf.thread_elements();
          const half2 v = *(const threadgroup half2*)(T + (j * 8 + fr) * LDT + dd * 8 + fc);
          e[0] = float(v.x);
          e[1] = float(v.y);
          simdgroup_multiply_accumulate(o[dd], S[j], vf, o[dd]);
        }
      }
      _Pragma("clang loop unroll(full)") for (short dd = 0; dd < FDB; dd++) simdgroup_store(o[dd], Om + db * DB + dd * 8, HD);
    }
  }
  if (myTok >= int(p.t)) return;
  const float inv = 1.f / lrow;
  device half* orow = out + size_t(myTok) * qstride + qh * HD + fc;
  _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
    const float2 v = *(const threadgroup float2*)(Om + fr * HD + d * 8 + fc);
    *(device half2*)(orow + 8 * d) = half2(v.x * inv, v.y * inv);
  }
}
template [[host_name("lk_f16g_attn_db_hd128_g4")]] [[kernel]] void lk_f16g_attn_db<128, 4>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);

// ---- v3 (2026-12-01, L8.23): v1 evolved per the MFA source study (diary) ------------------------------------------
// Same GQA packing as v1 (NSG simdgroups x 8 rows = G heads x 8 * NSG / G tokens); changes:
//  * BK = 16 keys, K and V tiles DOUBLE-BUFFERED in threadgroup memory (2 x 2 x 16 x (HD + 8) halves = 17.4 KB at
//    hd 128) with a register prefetch two blocks ahead: ONE barrier per 16 keys (steel: 3; v1: 2 per 32);
//  * S accumulated in SA independent sets of the 2 key fragments (8 chains at SA = 4: the v1 native code showed the
//    compiler chaining dependent MMAs); scores scaled before the max (v1's rounding);
//  * Q in half fragments; P and V stay float (no lossy P rounding: MFA rounds P to half, steel keeps float).
template <int HD, int G, int NSG, int SA>
[[kernel, max_total_threads_per_threadgroup(32 * NSG)]] void lk_f16g_attn_v3(
    const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]], const device half* vc [[buffer(2)]],
    const device long* posp [[buffer(3)]], device half* out [[buffer(4)]], constant LkF16gGqaParams& p [[buffer(5)]],
    ushort tidx [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short BK = 16, LD = HD + 8, NT = 32 * NSG, FD = HD / 8, FK = BK / 8, TOK = 8 * NSG / G;
  constexpr short QV = BK * HD / 8, NS = (QV + NT - 1) / NT;  // 16-byte slots per K (or V) tile, per thread
  threadgroup half Kb[2][BK * LD];
  threadgroup half Vb[2][BK * LD];

  const int pos = int(posp[0]);
  // kvh: the threadgroup is one GQA group when G == q_heads / kv_heads (the host's G = 4 routes require it): kvh =
  // tid.y, no runtime integer division (2026-12-03, prof-lokinfer lines: 317 of 1107 native instructions on this line)
  // G == 2 on a ratio-2 model (Qwen 16 / 8, 2026-12-09) takes the same division-free path
  const uint qh = tid.y * G + sg % G,
             kvh = G == 4 || (G == 2 && p.q_heads == 2 * p.kv_heads) ? tid.y : qh / (p.q_heads / p.kv_heads);
  const int tok0 = int(tid.x) * TOK, tokS = tok0 + (sg / G) * 8;
  const int qstride = int(p.q_heads) * HD, kvstride = int(p.kv_heads) * HD;
  const ushort lane = tidx % 32, qid = lane / 4;
  const short fr = (qid & 4) + (lane / 2) % 4, fc = (qid & 2) * 2 + (lane % 2) * 2;
  const int myTok = tokS + fr;
  const int nKeys = pos + int(p.t);
  const float sl2 = p.scale * 1.44269504088896340736f;

  simdgroup_half8x8 Q[FD];
  {
    const device half* qr = q + size_t(min(myTok, int(p.t) - 1)) * qstride + qh * HD + fc;
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      const half2 v = *(const device half2*)(qr + 8 * d);
      thread auto& e = Q[d].thread_elements();
      e[0] = v.x;
      e[1] = v.y;
    }
  }
  simdgroup_float8x8 O[FD];
  _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) O[d] = make_filled_simdgroup_matrix<float, 8>(0.f);
  float mrow = -INFINITY, lrow = 0.f;

  const int tgLastTok = min(tok0 + TOK, int(p.t)) - 1;
  const int kEnd = pos + tgLastTok + 1;
  const int kDiag = pos + tok0;
  const int sgLastKey = pos + min(tokS + 7, int(p.t) - 1);
  const int rowLast = pos + myTok;

  uint4 pk[NS], pv[NS];
  auto fetch = [&](int kb) {
    _Pragma("clang loop unroll(full)") for (short i = 0; i < NS; i++) {
      const short slot = tidx + i * NT;
      const short r = slot / (HD / 8), c = (slot % (HD / 8)) * 8;
      pk[i] = uint4(0);
      pv[i] = uint4(0);
      if (((QV % NT) == 0 || slot < QV) && kb + r < nKeys) {
        const size_t off = size_t(kb + r) * kvstride + kvh * HD + c;
        pk[i] = *(const device uint4*)(kc + off);
        pv[i] = *(const device uint4*)(vc + off);
      }
    }
  };
  auto stash = [&](short buf) {
    _Pragma("clang loop unroll(full)") for (short i = 0; i < NS; i++) {
      const short slot = tidx + i * NT;
      if ((QV % NT) != 0 && slot >= QV) break;
      const short r = slot / (HD / 8), c = (slot % (HD / 8)) * 8;
      *(threadgroup uint4*)(Kb[buf] + r * LD + c) = pk[i];
      *(threadgroup uint4*)(Vb[buf] + r * LD + c) = pv[i];
    }
  };
  // prologue: block 0 staged, block 1 in registers
  fetch(0);
  stash(0);
  if (BK < kEnd) fetch(BK);
  short cur = 0;
  for (int k0 = 0; k0 < kEnd; k0 += BK, cur ^= 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);  // block k0 staged in buf cur; everyone done with buf cur ^ 1
    if (k0 + BK < kEnd) {
      stash(cur ^ 1);                               // block k0 + BK (in registers) -> the other buffer
      if (k0 + 2 * BK < kEnd) fetch(k0 + 2 * BK);   // two ahead, in flight during this block's math
    }
    if (k0 > sgLastKey) continue;
    const threadgroup half* Ks = Kb[cur];
    const threadgroup half* Vs = Vb[cur];
    simdgroup_float8x8 SS[SA][FK];
    _Pragma("clang loop unroll(full)") for (short u = 0; u < SA; u++)
      _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) SS[u][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
        simdgroup_half8x8 kf;  // (k = dim, n = key): K rows transposed by the load
        simdgroup_load(kf, Ks + (j * 8) * LD + d * 8, LD, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(SS[d % SA][j], Q[d], kf, SS[d % SA][j]);
      }
    }
    simdgroup_float8x8 S[FK];
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
      S[j] = SS[0][j];
      thread auto& a = S[j].thread_elements();
      _Pragma("clang loop unroll(full)") for (short u = 1; u < SA; u++) {
        const thread auto& b2 = SS[u][j].thread_elements();
        a[0] = a[0] + b2[0];
        a[1] = a[1] + b2[1];
      }
    }
    const bool masked = k0 + BK > kDiag;
    float bmax = -INFINITY;
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
      thread auto& e = S[j].thread_elements();
      const int key = k0 + j * 8 + fc;
      float s0 = float(e[0]) * sl2, s1 = float(e[1]) * sl2;  // scale first (v1's rounding; folding it into exp2 left 2 / 819200 outputs past tolerance)
      if (masked) {
        if (key > rowLast) s0 = -INFINITY;
        if (key + 1 > rowLast) s1 = -INFINITY;
      }
      e[0] = s0;
      e[1] = s1;
      bmax = max(bmax, max(s0, s1));
    }
    bmax = max(bmax, simd_shuffle_xor(bmax, 1));
    bmax = max(bmax, simd_shuffle_xor(bmax, 8));
    const float mnew = max(mrow, bmax);
    const float alpha = mnew == -INFINITY ? 1.f : fast::exp2(mrow - mnew);
    float bsum = 0.f;
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
      thread auto& e = S[j].thread_elements();
      const float p0 = mnew == -INFINITY ? 0.f : fast::exp2(float(e[0]) - mnew);
      const float p1 = mnew == -INFINITY ? 0.f : fast::exp2(float(e[1]) - mnew);
      e[0] = p0;
      e[1] = p1;
      bsum += p0 + p1;
    }
    bsum += simd_shuffle_xor(bsum, 1);
    bsum += simd_shuffle_xor(bsum, 8);
    lrow = lrow * alpha + bsum;
    mrow = mnew;
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      thread auto& e = O[d].thread_elements();
      e[0] *= alpha;
      e[1] *= alpha;
    }
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
      _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
        simdgroup_float8x8 vf;  // (k = key, n = dim)
        thread auto& e = vf.thread_elements();
        const half2 v = *(const threadgroup half2*)(Vs + (j * 8 + fr) * LD + d * 8 + fc);
        e[0] = float(v.x);
        e[1] = float(v.y);
        simdgroup_multiply_accumulate(O[d], S[j], vf, O[d]);
      }
    }
  }
  if (myTok >= int(p.t)) return;
  const float inv = 1.f / lrow;
  device half* orow = out + size_t(myTok) * qstride + qh * HD + fc;
  _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
    const thread auto& e = O[d].thread_elements();
    *(device half2*)(orow + 8 * d) = half2(float(e[0]) * inv, float(e[1]) * inv);
  }
}
#define LKG_ATTN_V3(HD, G, NSG, SA)                                                                                   \
  template [[host_name("lk_f16g_attn_v3_hd" #HD "_g" #G "_sg" #NSG "_sa" #SA)]] [[kernel]] void                   \
  lk_f16g_attn_v3<HD, G, NSG, SA>(const device half*, const device half*, const device half*, const device long*,     \
                                  device half*, constant LkF16gGqaParams&, ushort, ushort, uint3);
LKG_ATTN_V3(128, 4, 8, 4)
LKG_ATTN_V3(128, 4, 8, 2)
LKG_ATTN_V3(128, 4, 4, 4)
LKG_ATTN_V3(128, 4, 8, 1)

// ---- split-D own attention (2026-12-03, research pass 4 lever 1: MLX attention_split / sdpa WN = 2, PRs #4723 #4505)
// Two simdgroups (a pair) share the same 8 query rows; each owns HD / 2 of the head dims for Q, the Q K^T partial and
// O, halving the Q / O registers per simdgroup (v1 is register-bound at hd 128). Per 32-key block: both partial S tiles
// go to threadgroup memory (1 KB per simdgroup), one barrier, each adds its peer's partial, then both run the same
// online softmax (duplicated, cheap) and P V for their own dims. GQA packing as v1: NP pairs per threadgroup, pair p =
// query head kv * G + p % G, token block p / G (8 tokens). Float S / P (as MLX / llama.cpp), half Q / K / V fragments.
template <int HD, int G, int NP>
[[kernel, max_total_threads_per_threadgroup(64 * NP)]] void lk_f16g_attn_sd(
    const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]], const device half* vc [[buffer(2)]],
    const device long* posp [[buffer(3)]], device half* out [[buffer(4)]], constant LkF16gGqaParams& p [[buffer(5)]],
    ushort tidx [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short NSG = 2 * NP, BK = 32, LD = HD + 8, NT = 32 * NSG, HH = HD / 2, FD = HH / 8, FK = BK / 8,
                  TOK = 8 * NP / G, QV = BK * HD / 8, NS = (QV + NT - 1) / NT;
  static_assert(NP % G == 0, "whole GQA groups per threadgroup");
  threadgroup half Ks[BK * LD];
  threadgroup half Vs[BK * LD];
  threadgroup float Sx[NSG * FK * 64];  // each simdgroup's partial S [FK fragments][8 x 8]
  const int pos = int(posp[0]);
  const short pr = sg / 2, hf = sg % 2;  // pair, which half of the head dims
  const uint qh = tid.y * G + pr % G, kvh = qh / (p.q_heads / p.kv_heads);
  const int tok0 = int(tid.x) * TOK, tokS = tok0 + (pr / G) * 8;
  const int qstride = int(p.q_heads) * HD, kvstride = int(p.kv_heads) * HD;
  const ushort lane = tidx % 32, qid = lane / 4;
  const short fr = (qid & 4) + (lane / 2) % 4, fc = (qid & 2) * 2 + (lane % 2) * 2;
  const int myTok = tokS + fr;
  const int nKeys = pos + int(p.t);
  const float sl2 = p.scale * 1.44269504088896340736f;
  simdgroup_half8x8 Q[FD];
  {
    const device half* qr = q + size_t(min(myTok, int(p.t) - 1)) * qstride + qh * HD + hf * HH + fc;
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      const half2 v = *(const device half2*)(qr + 8 * d);
      thread auto& e = Q[d].thread_elements();
      e[0] = v.x;
      e[1] = v.y;
    }
  }
  simdgroup_float8x8 O[FD];
  _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) O[d] = make_filled_simdgroup_matrix<float, 8>(0.f);
  float mrow = -INFINITY, lrow = 0.f;
  const int tgLastTok = min(tok0 + TOK, int(p.t)) - 1;
  const int kEnd = pos + tgLastTok + 1;
  const int kDiag = pos + tok0;
  const int sgLastKey = pos + min(tokS + 7, int(p.t) - 1);
  uint4 pk[NS], pv[NS];
  auto fetch = [&](int kb) {
    _Pragma("clang loop unroll(full)") for (short i = 0; i < NS; i++) {
      const short slot = tidx + i * NT;
      const short r = slot / (HD / 8), c = (slot % (HD / 8)) * 8;
      pk[i] = uint4(0);
      pv[i] = uint4(0);
      if (((QV % NT) == 0 || slot < QV) && kb + r < nKeys) {
        const size_t off = size_t(kb + r) * kvstride + kvh * HD + c;
        pk[i] = *(const device uint4*)(kc + off);
        pv[i] = *(const device uint4*)(vc + off);
      }
    }
  };
  fetch(0);
  threadgroup float* const mySx = Sx + sg * FK * 64;
  threadgroup float* const peerSx = Sx + (sg ^ 1) * FK * 64;
  for (int k0 = 0; k0 < kEnd; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)") for (short i = 0; i < NS; i++) {
      const short slot = tidx + i * NT;
      if ((QV % NT) != 0 && slot >= QV) break;
      const short r = slot / (HD / 8), c = (slot % (HD / 8)) * 8;
      *(threadgroup uint4*)(Ks + r * LD + c) = pk[i];
      *(threadgroup uint4*)(Vs + r * LD + c) = pv[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + BK < kEnd) fetch(k0 + BK);
    const bool act = k0 <= sgLastKey;  // both simdgroups of a pair share the rows: same value
    simdgroup_float8x8 S[FK];
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) S[j] = make_filled_simdgroup_matrix<float, 8>(0.f);
    if (act) {
      _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++)
        _Pragma("clang loop unroll(full)") for (short jj = 0; jj < FK; jj++) {
          simdgroup_half8x8 kf;  // (k = dim, n = key)
          simdgroup_load(kf, Ks + (jj * 8) * LD + hf * HH + d * 8, LD, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(S[jj], Q[d], kf, S[jj]);
        }
      _Pragma("clang loop unroll(full)") for (short jj = 0; jj < FK; jj++) simdgroup_store(S[jj], mySx + jj * 64, 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // partials visible (uniform: every simdgroup reaches it)
    if (!act) continue;
    _Pragma("clang loop unroll(full)") for (short jj = 0; jj < FK; jj++) {
      simdgroup_float8x8 o;
      simdgroup_load(o, peerSx + jj * 64, 8);
      thread auto& a = S[jj].thread_elements();
      const thread auto& b = o.thread_elements();
      a[0] = a[0] + b[0];
      a[1] = a[1] + b[1];
    }
    const bool masked = k0 + BK > kDiag;
    const int rowLast = pos + myTok;
    float bmax = -INFINITY;
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
      thread auto& e = S[j].thread_elements();
      const int key = k0 + j * 8 + fc;
      float s0 = float(e[0]) * sl2, s1 = float(e[1]) * sl2;
      if (masked) {
        if (key > rowLast) s0 = -INFINITY;
        if (key + 1 > rowLast) s1 = -INFINITY;
      }
      e[0] = s0;
      e[1] = s1;
      bmax = max(bmax, max(s0, s1));
    }
    bmax = max(bmax, simd_shuffle_xor(bmax, 1));
    bmax = max(bmax, simd_shuffle_xor(bmax, 8));
    float mnew = max(mrow, bmax);
    const bool resc = simd_any(mnew > mrow + 8.f);  // lazy rescale (FA4), as sg8_lz
    if (!resc) mnew = mrow;
    const float alpha = (!resc || mnew == -INFINITY) ? 1.f : fast::exp2(mrow - mnew);
    float bsum = 0.f;
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
      thread auto& e = S[j].thread_elements();
      const float p0 = mnew == -INFINITY ? 0.f : fast::exp2(float(e[0]) - mnew);
      const float p1 = mnew == -INFINITY ? 0.f : fast::exp2(float(e[1]) - mnew);
      e[0] = p0;
      e[1] = p1;
      bsum += p0 + p1;
    }
    bsum += simd_shuffle_xor(bsum, 1);
    bsum += simd_shuffle_xor(bsum, 8);
    lrow = lrow * alpha + bsum;
    mrow = mnew;
    if (resc)
      _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
        thread auto& e = O[d].thread_elements();
        e[0] *= alpha;
        e[1] *= alpha;
      }
    _Pragma("clang loop unroll(full)") for (short jj = 0; jj < FK; jj++)
      _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
        simdgroup_float8x8 vf;  // (k = key, n = dim)
        thread auto& e = vf.thread_elements();
        const half2 v = *(const threadgroup half2*)(Vs + (jj * 8 + fr) * LD + hf * HH + d * 8 + fc);
        e[0] = float(v.x);
        e[1] = float(v.y);
        simdgroup_multiply_accumulate(O[d], S[jj], vf, O[d]);
      }
  }
  if (myTok >= int(p.t)) return;
  const float inv = 1.f / lrow;
  device half* orow = out + size_t(myTok) * qstride + qh * HD + hf * HH + fc;
  _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
    const thread auto& e = O[d].thread_elements();
    *(device half2*)(orow + 8 * d) = half2(float(e[0]) * inv, float(e[1]) * inv);
  }
}
template [[host_name("lk_f16g_attn_sd_hd128_g4_p4")]] [[kernel]] void lk_f16g_attn_sd<128, 4, 4>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
// (p8 = 16 simdgroups: 17.4 KB K / V + 16 KB partial S > the 32 KB threadgroup limit)

// The replica compiles with Metal's DEFAULT math (fast, FMA contraction on) like the vendored steel file, which sets no
// math pragma; this file's other kernels use math_mode(safe) + contract(off) (2026-12-03: suspected codegen difference)
#pragma METAL fp math_mode(fast)
#pragma METAL fp contract(fast)
// ---- steel-structure replica in our own code (2026-12-03, Mac attention parity plan step 5) ----------------------
// Written from scratch after reading MLX's steel_attention.h (inspiration only, no MLX code): the WHOLE steel design,
// to learn whether its structure alone reaches MLX's long-KV speed, then bisect against our GQA-packed kernel.
// One q head x BQ = 32 queries per threadgroup, 4 simdgroups x 8 rows, BK = 16 keys per block, Q staged once in
// threadgroup memory [32][HD + 8]; per block: barrier, K copied device -> threadgroup TRANSPOSED (Kt [HD][BK + 8]),
// barrier, S = Q K^T (float fragments, fences around the fragment reads, head-dim outer, 2 S fragments alternating),
// V fetched into registers before the softmax, plain online softmax (exp2, scale folded), barrier, V stored row-major
// into the same buffer, barrier, O += P V (output fragment outer, fences around each V read). Float S / P / O.
template <int HD>
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_f16g_attn_rep(
    const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]], const device half* vc [[buffer(2)]],
    const device long* posp [[buffer(3)]], device half* out [[buffer(4)]], constant LkF16gGqaParams& p [[buffer(5)]],
    ushort tidx [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short BQ = 32, BK = 16, NT = 128, LDQ = HD + 8, LDK = BK + 8, LDV = HD + 8, FD = HD / 8, FK = BK / 8;
  constexpr short KVBUF = (HD * LDK > BK * LDV) ? HD * LDK : BK * LDV;
  threadgroup half Qs[BQ * LDQ];
  threadgroup half KV[KVBUF];
  const int pos = int(posp[0]);
  const uint qh = tid.y, kvh = qh / (p.q_heads / p.kv_heads);
  const int q0 = int(tid.x) * BQ;
  const int qstride = int(p.q_heads) * HD, kvstride = int(p.kv_heads) * HD;
  const ushort lane = tidx % 32, qid = lane / 4;
  const short fr = (qid & 4) + (lane / 2) % 4, fc = (qid & 2) * 2 + (lane % 2) * 2;
  const int r0 = q0 + sg * 8;           // this simdgroup's first query row
  const int myTok = r0 + fr;            // this lane's row
  const int nKeys = pos + int(p.t);
  const float sl2 = p.scale * 1.44269504088896340736f;
  // Q -> threadgroup memory (rows past t clamped: computed, never stored)
  constexpr short QSL = BQ * HD / 8;    // 16-byte slots
  _Pragma("clang loop unroll(full)") for (short i = 0; i < QSL / NT; i++) {
    const short s = tidx + i * NT, r = s / (HD / 8), c = (s % (HD / 8)) * 8;
    *(threadgroup uint4*)(Qs + r * LDQ + c) =
        *(const device uint4*)(q + size_t(min(q0 + r, int(p.t) - 1)) * qstride + qh * HD + c);
  }
  simdgroup_float8x8 O[FD];
  _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) O[d] = make_filled_simdgroup_matrix<float, 8>(0.f);
  float mrow = -INFINITY, lrow = 0.f;
  // per-lane fragment bases computed once (steel: Qs_offset / Ks_offset / Vs_offset): every fragment read below is
  // base + a compile-time offset (2026-12-03 disassembly: (dd * 8 + fr) * LDK was recomputed per unrolled step)
  const threadgroup half* const qlane = Qs + (sg * 8 + fr) * LDQ + fc;
  const threadgroup half* const klane = KV + fr * LDK + fc;
  const threadgroup half* const vlane = KV + fr * LDV + fc;
  const int kEnd = pos + min(q0 + BQ, int(p.t));          // keys of the threadgroup's last row (exclusive)
  const int sgLastKey = pos + min(r0 + 7, int(p.t) - 1);   // this simdgroup's last key
  const int kDiag = pos + r0;
  constexpr short KSL = BK * HD / 8;   // 16-byte slots per K or V block (= 256: 2 per thread)
  // per-slot K / V source pointers set once and advanced by BK rows per block (steel's loader: src += tile stride;
  // no per-block 64-bit row * stride products)
  const device half* ksrc[KSL / NT];
  const device half* vsrc[KSL / NT];
  _Pragma("clang loop unroll(full)") for (short i = 0; i < KSL / NT; i++) {
    const short sl = tidx + i * NT, r = sl / (HD / 8), c = (sl % (HD / 8)) * 8;
    ksrc[i] = kc + size_t(r) * kvstride + kvh * HD + c;
    vsrc[i] = vc + size_t(r) * kvstride + kvh * HD + c;
  }
  const size_t kvstep = size_t(BK) * kvstride;
  for (int k0 = 0; k0 < kEnd; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);  // previous block's V reads done
    // K block -> Kt [dim][key] (transposed during the copy, element stores)
    // compile-time trip count per thread (KSL / NT = 2 slots), as steel's loader (n_reads): unrolled, no inner loop
    _Pragma("clang loop unroll(full)") for (short i = 0; i < KSL / NT; i++) {
      const short sl = tidx + i * NT, r = sl / (HD / 8), c = (sl % (HD / 8)) * 8;
      uint4 v = uint4(0);
      if (k0 + r < nKeys) v = *(const device uint4*)ksrc[i];
      ksrc[i] += kvstep;
      const thread half* hv = (const thread half*)&v;
      threadgroup half* dst = KV + c * LDK + r;
      _Pragma("clang loop unroll(full)") for (short e = 0; e < 8; e++) dst[e * LDK] = hv[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool act = k0 <= sgLastKey;
    simdgroup_float8x8 S[FK];
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) S[j] = make_filled_simdgroup_matrix<float, 8>(0.f);
    if (act) {
      _Pragma("clang loop unroll(full)") for (short dd = 0; dd < FD; dd++) {
        simdgroup_barrier(mem_flags::mem_none);
        simdgroup_float8x8 qf;
        {
          thread auto& e = qf.thread_elements();
          const half2 v = *(const threadgroup half2*)(qlane + dd * 8);
          e[0] = float(v.x);
          e[1] = float(v.y);
        }
        simdgroup_float8x8 kf[FK];
        _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
          thread auto& e = kf[j].thread_elements();  // (k = dim dd*8 + fr, n = key j*8 + fc (+1))
          const half2 v = *(const threadgroup half2*)(klane + (dd * 8) * LDK + j * 8);
          e[0] = float(v.x);
          e[1] = float(v.y);
        }
        simdgroup_barrier(mem_flags::mem_none);
        _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) simdgroup_multiply_accumulate(S[j], qf, kf[j], S[j]);
      }
    }
    // steel's order: barrier (everyone done reading Kt), V copied device -> threadgroup directly (no registers held
    // across the math), then the softmax, then a barrier before P V
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)") for (short i = 0; i < KSL / NT; i++) {
      const short sl = tidx + i * NT, r = sl / (HD / 8), c = (sl % (HD / 8)) * 8;
      uint4 v = uint4(0);
      if (k0 + r < nKeys) v = *(const device uint4*)vsrc[i];
      vsrc[i] += kvstep;
      *(threadgroup uint4*)(KV + r * LDV + c) = v;
    }
    float alpha = 1.f;
    if (act) {
      const bool masked = k0 + BK > kDiag;
      const int rowLast = pos + myTok;
      float bmax = -INFINITY;
      _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
        thread auto& e = S[j].thread_elements();
        const int key = k0 + j * 8 + fc;
        float s0 = e[0] * sl2, s1 = e[1] * sl2;
        if (masked) {
          if (key > rowLast) s0 = -INFINITY;
          if (key + 1 > rowLast) s1 = -INFINITY;
        }
        e[0] = s0;
        e[1] = s1;
        bmax = max(bmax, max(s0, s1));
      }
      bmax = max(bmax, simd_shuffle_xor(bmax, 1));
      bmax = max(bmax, simd_shuffle_xor(bmax, 8));
      const float mnew = max(mrow, bmax);
      alpha = mnew == -INFINITY ? 1.f : fast::exp2(mrow - mnew);
      float bsum = 0.f;
      _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
        thread auto& e = S[j].thread_elements();
        const float p0 = mnew == -INFINITY ? 0.f : fast::exp2(e[0] - mnew);
        const float p1 = mnew == -INFINITY ? 0.f : fast::exp2(e[1] - mnew);
        e[0] = p0;
        e[1] = p1;
        bsum += p0 + p1;
      }
      bsum += simd_shuffle_xor(bsum, 1);
      bsum += simd_shuffle_xor(bsum, 8);
      lrow = lrow * alpha + bsum;
      mrow = mnew;
      _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
        thread auto& e = O[d].thread_elements();
        e[0] *= alpha;
        e[1] *= alpha;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // V stores visible
    if (!act) continue;
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
        simdgroup_barrier(mem_flags::mem_none);
        simdgroup_float8x8 vf;
        thread auto& e = vf.thread_elements();  // (k = key j*8 + fr, n = dim d*8 + fc (+1))
        const half2 v = *(const threadgroup half2*)(vlane + (j * 8) * LDV + d * 8);
        e[0] = float(v.x);
        e[1] = float(v.y);
        simdgroup_barrier(mem_flags::mem_none);
        simdgroup_multiply_accumulate(O[d], S[j], vf, O[d]);
      }
    }
  }
  if (myTok >= int(p.t)) return;
  const float inv = 1.f / lrow;
  device half* orow = out + size_t(myTok) * qstride + qh * HD + fc;
  _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
    const thread auto& e = O[d].thread_elements();
    *(device half2*)(orow + 8 * d) = half2(e[0] * inv, e[1] * inv);
  }
}
template [[host_name("lk_f16g_attn_rep_hd128")]] [[kernel]] void lk_f16g_attn_rep<128>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);

// ---- replica v2 (2026-12-03, parity plan step 5; source review of steel_attention.h / loader.h vs rep) ---------------
// The three biggest differences fixed, all inspiration from steel, own code:
//  (1) loader: thread t copies 16 contiguous halves of key row t / 8, columns 16 * (t % 8) (steel's BlockLoaderT
//      mapping); ONE source pointer per tensor set once and advanced by BK rows; destinations fixed per thread with
//      compile-time offsets; no per-block bounds check in the aligned twin (AL);
//  (2) no per-simdgroup `act` skip: every simdgroup computes every block of the threadgroup's range, the causal mask
//      zeroes the rest (straight-line code the scheduler can overlap the V load with the softmax in);
//  (3) finite -FLT_MAX for the running max and the mask (steel's finite_min): no -inf guards in the softmax. Safe:
//      the loop starts at key 0 and every row sees key 0, so no row's first block is fully masked.
// MH (2026-12-03, L1 Mac long attention): with HL / HV, fill the half fragments with ONE per-lane half2 load from the
// hoisted lane pointers (qlane / klane / vlane) + compile-time offsets instead of the simdgroup_load intrinsic, which
// recomputes every lane's address per call (disassembly: 80 loads from 51 base registers, 106 iadds per key block vs
// MLX's 34 with immediates up to 722 from 18 bases). Same lane mapping as simdgroup_load: row fr, columns fc, fc + 1.
template <int HD, bool AL, bool HL = false, bool HV = false, bool LZ = false, bool LF = false, int BKR = 16, bool QR = false, bool VD = false, bool SF = false, bool MH = false>
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_f16g_attn_rep2(
    const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]], const device half* vc [[buffer(2)]],
    const device long* posp [[buffer(3)]], device half* out [[buffer(4)]], constant LkF16gGqaParams& p [[buffer(5)]],
    ushort tidx [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short BQ = 32, BK = BKR, NT = 128, LDQ = HD + 8, LDK = BK + 8, LDV = HD + 8, FD = HD / 8, FK = BK / 8;
  constexpr short KVBUF = (HD * LDK > BK * LDV) ? HD * LDK : BK * LDV;
  constexpr short TPR = NT / BK, NR = HD / TPR;  // threads per key row (8 / 4 at BK 16 / 32), halves per thread (16 / 32)
  // QR (2026-12-03): Q as half fragments in registers, loaded once (hardware simdgroup_load from device); no Qs tile
  // -> threadgroup memory 14.8 -> 6.1 KB (more resident threadgroups). Steel keeps Q in registers in its WN = 2 mode.
  threadgroup half Qs[QR ? 1 : BQ * LDQ];
  threadgroup half KV[KVBUF];
  const int pos = int(posp[0]);
  const uint qh = tid.y, kvh = qh / (p.q_heads / p.kv_heads);
  // LF (longest-first, FA3 tile scheduler; -2.4 % / -7.6 % on the packed kernel): the last query blocks (most keys)
  // launch first
  const int nQB = (int(p.t) + BQ - 1) / BQ;
  const int q0 = (LF ? nQB - 1 - int(tid.x) : int(tid.x)) * BQ;
  const int qstride = int(p.q_heads) * HD, kvstride = int(p.kv_heads) * HD;
  const ushort lane = tidx % 32, qid = lane / 4;
  const short fr = (qid & 4) + (lane / 2) % 4, fc = (qid & 2) * 2 + (lane % 2) * 2;
  const int myTok = q0 + sg * 8 + fr;
  const int nKeys = pos + int(p.t);
  const float sl2 = p.scale * 1.44269504088896340736f;
  simdgroup_half8x8 Qr[QR ? FD : 1];
  if (QR) {
    // aligned twin only: the host dispatches it when t % 32 == 0, so every 8-row Q tile is inside the chunk
    const device half* qsrc = q + size_t(q0 + sg * 8) * qstride + qh * HD;
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) simdgroup_load(Qr[QR ? d : 0], qsrc + d * 8, qstride);
  }
  if (!QR) _Pragma("clang loop unroll(full)") for (short i = 0; i < BQ * HD / 8 / NT; i++) {
    const short s = tidx + i * NT, r = s / (HD / 8), c = (s % (HD / 8)) * 8;
    *(threadgroup uint4*)(Qs + r * LDQ + c) =
        *(const device uint4*)(q + size_t(min(q0 + r, int(p.t) - 1)) * qstride + qh * HD + c);
  }
  const short lrow = tidx / TPR, lcol = (tidx % TPR) * NR;  // this thread's key row / first column in a block
  const device half* ksrc = kc + size_t(lrow) * kvstride + kvh * HD + lcol;
  const device half* vsrc = vc + size_t(lrow) * kvstride + kvh * HD + lcol;
  const int kvstep = BK * kvstride;
  const device half* const vdev = vc + kvh * HD;  // VD: this kv head's V rows
  threadgroup half* const kdst = KV + lcol * LDK + lrow;  // K^T [dim][key]: element e -> kdst[e * LDK]
  threadgroup half* const vdst = KV + lrow * LDV + lcol;  // V [key][dim]
  // MH: 16-bit lane offsets (threadgroup addresses are 16-bit; short math lets the compiler fold constants)
  const short qoff = short((sg * 8 + fr) * LDQ + fc), koff = short(fr * LDK + fc), voff = short(fr * LDV + fc);
  const threadgroup half* const qlane = Qs + (sg * 8 + fr) * LDQ + fc;
  const threadgroup half* const klane = KV + fr * LDK + fc;
  const threadgroup half* const vlane = KV + fr * LDV + fc;
  simdgroup_float8x8 O[FD];
  _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) O[d] = make_filled_simdgroup_matrix<float, 8>(0.f);
  float mrow = -FLT_MAX, lsum = 0.f;
  const int kEnd = pos + min(q0 + BQ, int(p.t));
  const int rowLast = pos + myTok;
  const int kMaskFrom = pos + q0;  // blocks ending past this key can hold keys after some row: mask them
  for (int k0 = 0; k0 < kEnd; k0 += BK, ksrc += kvstep, vsrc += kvstep) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      // NR / 8 16-byte loads; register-only reinterpretation (a pointer cast to thread half* put them on the stack)
      _Pragma("clang loop unroll(full)") for (short u = 0; u < NR / 8; u++) {
        uint4 a = uint4(0);
        if (AL || k0 + lrow < nKeys) a = *(const device uint4*)(ksrc + 8 * u);
        const half4 h0 = as_type<half4>(a.xy), h1 = as_type<half4>(a.zw);
        _Pragma("clang loop unroll(full)") for (short e = 0; e < 4; e++) {
          kdst[(8 * u + e) * LDK] = h0[e];
          kdst[(8 * u + 4 + e) * LDK] = h1[e];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 S[FK];
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) S[j] = make_filled_simdgroup_matrix<float, 8>(0.f);
    _Pragma("clang loop unroll(full)") for (short dd = 0; dd < FD; dd++) {
      simdgroup_barrier(mem_flags::mem_none);
      if constexpr (HL) {  // hardware fragment loads (one instruction each, no per-lane address math): half Q / K
        simdgroup_half8x8 qh8, kh8[FK];
        if (QR) qh8 = Qr[QR ? dd : 0];
        else if (MH) { const half2 v = *(const threadgroup half2*)(&Qs[short(qoff + short(dd * 8))]); qh8.thread_elements()[0] = v.x; qh8.thread_elements()[1] = v.y; }
        else simdgroup_load(qh8, Qs + (sg * 8) * LDQ + dd * 8, LDQ);
        _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
          if (MH) { const half2 v = *(const threadgroup half2*)(&KV[short(koff + short((dd * 8) * LDK + j * 8))]); kh8[j].thread_elements()[0] = v.x; kh8[j].thread_elements()[1] = v.y; }
          else simdgroup_load(kh8[j], KV + (dd * 8) * LDK + j * 8, LDK);
        }
        simdgroup_barrier(mem_flags::mem_none);
        _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) simdgroup_multiply_accumulate(S[j], qh8, kh8[j], S[j]);
      } else {
      simdgroup_float8x8 qf, kf[FK];
      {
        thread auto& e = qf.thread_elements();
        const half2 v = *(const threadgroup half2*)(qlane + dd * 8);
        e[0] = float(v.x);
        e[1] = float(v.y);
      }
      _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
        thread auto& e = kf[j].thread_elements();
        const half2 v = *(const threadgroup half2*)(klane + (dd * 8) * LDK + j * 8);
        e[0] = float(v.x);
        e[1] = float(v.y);
      }
      simdgroup_barrier(mem_flags::mem_none);
      _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) simdgroup_multiply_accumulate(S[j], qf, kf[j], S[j]);
      }
    }
    // V copy (steel: after the Q K^T barrier, before the softmax), straight-line code around it
    // VD (2026-12-03, research idea 3): no V staging at all -- P V reads V fragments straight from device memory (the 4
    // simdgroups read the same rows: cache hits), 2 barriers per block instead of 4. Aligned twin only (no reads past
    // the cache); the general kernel stays staged.
    if (!VD) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!VD) {
      _Pragma("clang loop unroll(full)") for (short u = 0; u < NR / 8; u++) {
        uint4 a = uint4(0);
        if (AL || k0 + lrow < nKeys) a = *(const device uint4*)(vsrc + 8 * u);
        *(threadgroup uint4*)(vdst + 8 * u) = a;
      }
    }
    const bool masked = k0 + BK > kMaskFrom;  // threadgroup-uniform
    float bmax = -FLT_MAX;
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
      thread auto& e = S[j].thread_elements();
      const int key = k0 + j * 8 + fc;
      // SF (2026-12-03, research #5): the max on the RAW scores (scale > 0) and the scale folded into the exp2's fma --
      // one op less per score; float throughout
      float s0 = SF ? e[0] : e[0] * sl2, s1 = SF ? e[1] : e[1] * sl2;
      if (masked) {
        s0 = key > rowLast ? -FLT_MAX : s0;
        s1 = key + 1 > rowLast ? -FLT_MAX : s1;
      }
      e[0] = s0;
      e[1] = s1;
      bmax = max(bmax, max(s0, s1));
    }
    bmax = max(bmax, simd_shuffle_xor(bmax, 1));
    bmax = max(bmax, simd_shuffle_xor(bmax, 8));
    float mnew = max(mrow, bmax);
    // LZ (FA4 lazy rescale, tau = 8 log2 units; -1 % on the packed kernel): keep the stale max unless some row of the
    // simdgroup grew by more than 8 -> P <= 2^8 stays exact in float, the O rescale is skipped (uniform branch)
    bool resc = true;
    if (LZ) {
      resc = simd_any(mnew > mrow + 8.f);
      if (!resc) mnew = mrow;
    }
    const float alpha = resc ? fast::exp2(SF ? (mrow - mnew) * sl2 : mrow - mnew) : 1.f;
    float bsum = 0.f;
    _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
      thread auto& e = S[j].thread_elements();
      e[0] = SF ? fast::exp2(fma(e[0], sl2, -mnew * sl2)) : fast::exp2(e[0] - mnew);
      e[1] = SF ? fast::exp2(fma(e[1], sl2, -mnew * sl2)) : fast::exp2(e[1] - mnew);
      bsum += e[0] + e[1];
    }
    bsum += simd_shuffle_xor(bsum, 1);
    bsum += simd_shuffle_xor(bsum, 8);
    lsum = lsum * alpha + bsum;
    mrow = mnew;
    if (!LZ || resc)
      _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
        thread auto& e = O[d].thread_elements();
        e[0] *= alpha;
        e[1] *= alpha;
      }
    if (!VD) threadgroup_barrier(mem_flags::mem_threadgroup);  // V visible
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
        simdgroup_barrier(mem_flags::mem_none);
        simdgroup_float8x8 vf;
        thread auto& e = vf.thread_elements();
        if constexpr (VD) {  // straight from device: row k0 + 8 j of this kv head, dims 8 d
          simdgroup_half8x8 vh;
          simdgroup_load(vh, vdev + size_t(k0 + j * 8) * kvstride + d * 8, ulong(kvstride));
          const thread auto& eh = vh.thread_elements();
          e[0] = float(eh[0]);
          e[1] = float(eh[1]);
        } else if constexpr (HV) {  // hardware fragment load (half), widened in registers: no per-lane address math
          simdgroup_half8x8 vh;
          if (MH) { const half2 v = *(const threadgroup half2*)(&KV[short(voff + short((j * 8) * LDV + d * 8))]); vh.thread_elements()[0] = v.x; vh.thread_elements()[1] = v.y; }
          else simdgroup_load(vh, KV + (j * 8) * LDV + d * 8, LDV);
          const thread auto& eh = vh.thread_elements();
          e[0] = float(eh[0]);
          e[1] = float(eh[1]);
        } else {
          const half2 v = *(const threadgroup half2*)(vlane + (j * 8) * LDV + d * 8);
          e[0] = float(v.x);
          e[1] = float(v.y);
        }
        simdgroup_barrier(mem_flags::mem_none);
        simdgroup_multiply_accumulate(O[d], S[j], vf, O[d]);
      }
    }
  }
  if (myTok >= int(p.t)) return;
  const float inv = 1.f / lsum;
  device half* orow = out + size_t(myTok) * qstride + qh * HD + fc;
  _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
    const thread auto& e = O[d].thread_elements();
    *(device half2*)(orow + 8 * d) = half2(e[0] * inv, e[1] * inv);
  }
}
template [[host_name("lk_f16g_attn_rep2_hd128")]] [[kernel]] void lk_f16g_attn_rep2<128, false>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_rep2_hd128_a")]] [[kernel]] void lk_f16g_attn_rep2<128, true>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_rep2hlv_hd128")]] [[kernel]] void lk_f16g_attn_rep2<128, false, true, true>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_rep2hlv_hd128_a")]] [[kernel]] void lk_f16g_attn_rep2<128, true, true, true>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_rep2mh_hd128")]] [[kernel]] void lk_f16g_attn_rep2<128, false, true, true, false, false, 16, false, false, false, true>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_rep2mh_hd128_a")]] [[kernel]] void lk_f16g_attn_rep2<128, true, true, true, false, false, 16, false, false, false, true>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_rep3_hd128")]] [[kernel]] void lk_f16g_attn_rep2<128, false, true, true, true, true>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_rep3_hd128_a")]] [[kernel]] void lk_f16g_attn_rep2<128, true, true, true, true, true>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
// 32-key blocks (mlx-mfa's STEEL V2 choice on M1 / M2 for hd 128; MLX: 16), 2026-12-03
template [[host_name("lk_f16g_attn_rep2bk32_hd128")]] [[kernel]] void lk_f16g_attn_rep2<128, false, true, true, false, false, 32>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_rep2bk32_hd128_a")]] [[kernel]] void lk_f16g_attn_rep2<128, true, true, true, false, false, 32>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_rep2qr_hd128_a")]] [[kernel]] void lk_f16g_attn_rep2<128, true, true, true, false, false, 16, true>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_rep2vd_hd128_a")]] [[kernel]] void lk_f16g_attn_rep2<128, true, true, true, false, false, 16, false, true>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_rep2sf_hd128")]] [[kernel]] void lk_f16g_attn_rep2<128, false, true, true, false, false, 16, false, false, true>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_rep2sf_hd128_a")]] [[kernel]] void lk_f16g_attn_rep2<128, true, true, true, false, false, 16, false, false, true>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_rep2hl_hd128")]] [[kernel]] void lk_f16g_attn_rep2<128, false, true>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_rep2hl_hd128_a")]] [[kernel]] void lk_f16g_attn_rep2<128, true, true>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);

// ---- replica + 2 q heads per simdgroup (2026-12-03, beat phase; research: GQA rows folded per fragment -- MLX's split
// kernel n_rows = gqa * qL, NVIDIA long-context attention co-design (attention matrix height = ISL x G), fast Apple
// GEMMs reuse each fragment load ~4x): rep2hlv's structure, but each simdgroup owns the same 8 query rows of 2 q heads
// of one kv head, so every K / V fragment loaded from threadgroup memory feeds 2 matmuls and the K / V tile is staged
// once per 2 heads. Threadgroup = 2 q heads x 32 queries, 4 simdgroups; Q tiles of both heads staged (17.4 KB) + the
// shared K / V buffer (6.1 KB). Aligned twin (AL) as rep2.
template <int HD, bool AL>
[[kernel, max_total_threads_per_threadgroup(128)]] void lk_f16g_attn_rep4(
    const device half* q [[buffer(0)]], const device half* kc [[buffer(1)]], const device half* vc [[buffer(2)]],
    const device long* posp [[buffer(3)]], device half* out [[buffer(4)]], constant LkF16gGqaParams& p [[buffer(5)]],
    ushort tidx [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short BQ = 32, BK = 16, NT = 128, LDQ = HD + 8, LDK = BK + 8, LDV = HD + 8, FD = HD / 8, FK = BK / 8, NH = 2;
  constexpr short KVBUF = (HD * LDK > BK * LDV) ? HD * LDK : BK * LDV;
  constexpr short TPR = NT / BK, NR = HD / TPR;
  threadgroup half Qs[NH * BQ * LDQ];
  threadgroup half KV[KVBUF];
  const int pos = int(posp[0]);
  const uint qh0 = tid.y * NH, kvh = qh0 / (p.q_heads / p.kv_heads);  // both heads share the kv head (gqa % 2 == 0)
  const int q0 = int(tid.x) * BQ;
  const int qstride = int(p.q_heads) * HD, kvstride = int(p.kv_heads) * HD;
  const ushort lane = tidx % 32, qid = lane / 4;
  const short fr = (qid & 4) + (lane / 2) % 4, fc = (qid & 2) * 2 + (lane % 2) * 2;
  const int myTok = q0 + sg * 8 + fr;
  const int nKeys = pos + int(p.t);
  const float sl2 = p.scale * 1.44269504088896340736f;
  _Pragma("clang loop unroll(full)") for (short h = 0; h < NH; h++)
    _Pragma("clang loop unroll(full)") for (short i = 0; i < BQ * HD / 8 / NT; i++) {
      const short s = tidx + i * NT, r = s / (HD / 8), c = (s % (HD / 8)) * 8;
      *(threadgroup uint4*)(Qs + h * BQ * LDQ + r * LDQ + c) =
          *(const device uint4*)(q + size_t(min(q0 + r, int(p.t) - 1)) * qstride + (qh0 + h) * HD + c);
    }
  const short lrow = tidx / TPR, lcol = (tidx % TPR) * NR;
  const device half* ksrc = kc + size_t(lrow) * kvstride + kvh * HD + lcol;
  const device half* vsrc = vc + size_t(lrow) * kvstride + kvh * HD + lcol;
  const int kvstep = BK * kvstride;
  threadgroup half* const kdst = KV + lcol * LDK + lrow;
  threadgroup half* const vdst = KV + lrow * LDV + lcol;
  simdgroup_float8x8 O[NH][FD];
  _Pragma("clang loop unroll(full)") for (short h = 0; h < NH; h++)
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) O[h][d] = make_filled_simdgroup_matrix<float, 8>(0.f);
  float mrow[NH], lsum[NH];
  _Pragma("clang loop unroll(full)") for (short h = 0; h < NH; h++) mrow[h] = -FLT_MAX, lsum[h] = 0.f;
  const int kEnd = pos + min(q0 + BQ, int(p.t));
  const int rowLast = pos + myTok;
  const int kMaskFrom = pos + q0;
  for (int k0 = 0; k0 < kEnd; k0 += BK, ksrc += kvstep, vsrc += kvstep) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)") for (short u = 0; u < NR / 8; u++) {
      uint4 a = uint4(0);
      if (AL || k0 + lrow < nKeys) a = *(const device uint4*)(ksrc + 8 * u);
      const half4 h0 = as_type<half4>(a.xy), h1 = as_type<half4>(a.zw);
      _Pragma("clang loop unroll(full)") for (short e = 0; e < 4; e++) {
        kdst[(8 * u + e) * LDK] = h0[e];
        kdst[(8 * u + 4 + e) * LDK] = h1[e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 S[NH][FK];
    _Pragma("clang loop unroll(full)") for (short h = 0; h < NH; h++)
      _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) S[h][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
    _Pragma("clang loop unroll(full)") for (short dd = 0; dd < FD; dd++) {
      simdgroup_barrier(mem_flags::mem_none);
      simdgroup_half8x8 kh8[FK], qh8[NH];
      _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) simdgroup_load(kh8[j], KV + (dd * 8) * LDK + j * 8, LDK);
      _Pragma("clang loop unroll(full)") for (short h = 0; h < NH; h++)
        simdgroup_load(qh8[h], Qs + h * BQ * LDQ + (sg * 8) * LDQ + dd * 8, LDQ);
      simdgroup_barrier(mem_flags::mem_none);
      _Pragma("clang loop unroll(full)") for (short h = 0; h < NH; h++)
        _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++)
          simdgroup_multiply_accumulate(S[h][j], qh8[h], kh8[j], S[h][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)") for (short u = 0; u < NR / 8; u++) {
      uint4 a = uint4(0);
      if (AL || k0 + lrow < nKeys) a = *(const device uint4*)(vsrc + 8 * u);
      *(threadgroup uint4*)(vdst + 8 * u) = a;
    }
    const bool masked = k0 + BK > kMaskFrom;
    _Pragma("clang loop unroll(full)") for (short h = 0; h < NH; h++) {
      float bmax = -FLT_MAX;
      _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
        thread auto& e = S[h][j].thread_elements();
        const int key = k0 + j * 8 + fc;
        float s0 = e[0] * sl2, s1 = e[1] * sl2;
        if (masked) {
          s0 = key > rowLast ? -FLT_MAX : s0;
          s1 = key + 1 > rowLast ? -FLT_MAX : s1;
        }
        e[0] = s0;
        e[1] = s1;
        bmax = max(bmax, max(s0, s1));
      }
      bmax = max(bmax, simd_shuffle_xor(bmax, 1));
      bmax = max(bmax, simd_shuffle_xor(bmax, 8));
      const float mnew = max(mrow[h], bmax);
      const float alpha = fast::exp2(mrow[h] - mnew);
      float bsum = 0.f;
      _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
        thread auto& e = S[h][j].thread_elements();
        e[0] = fast::exp2(e[0] - mnew);
        e[1] = fast::exp2(e[1] - mnew);
        bsum += e[0] + e[1];
      }
      bsum += simd_shuffle_xor(bsum, 1);
      bsum += simd_shuffle_xor(bsum, 8);
      lsum[h] = lsum[h] * alpha + bsum;
      mrow[h] = mnew;
      _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
        thread auto& e = O[h][d].thread_elements();
        e[0] *= alpha;
        e[1] *= alpha;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      _Pragma("clang loop unroll(full)") for (short j = 0; j < FK; j++) {
        simdgroup_barrier(mem_flags::mem_none);
        simdgroup_half8x8 vh;
        simdgroup_load(vh, KV + (j * 8) * LDV + d * 8, LDV);
        simdgroup_float8x8 vf;
        thread auto& e = vf.thread_elements();
        const thread auto& eh = vh.thread_elements();
        e[0] = float(eh[0]);
        e[1] = float(eh[1]);
        simdgroup_barrier(mem_flags::mem_none);
        _Pragma("clang loop unroll(full)") for (short h = 0; h < NH; h++)
          simdgroup_multiply_accumulate(O[h][d], S[h][j], vf, O[h][d]);
      }
    }
  }
  if (myTok >= int(p.t)) return;
  _Pragma("clang loop unroll(full)") for (short h = 0; h < NH; h++) {
    const float inv = 1.f / lsum[h];
    device half* orow = out + size_t(myTok) * qstride + (qh0 + h) * HD + fc;
    _Pragma("clang loop unroll(full)") for (short d = 0; d < FD; d++) {
      const thread auto& e = O[h][d].thread_elements();
      *(device half2*)(orow + 8 * d) = half2(e[0] * inv, e[1] * inv);
    }
  }
}
template [[host_name("lk_f16g_attn_rep4_hd128")]] [[kernel]] void lk_f16g_attn_rep4<128, false>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
template [[host_name("lk_f16g_attn_rep4_hd128_a")]] [[kernel]] void lk_f16g_attn_rep4<128, true>(
    const device half*, const device half*, const device half*, const device long*, device half*, constant LkF16gGqaParams&,
    ushort, ushort, uint3);
