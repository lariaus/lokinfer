// Llama-3.2-1B f16 decode megakernel, v0 "phase program" (docs/megakernels/llama3-1b-iphone-plan.md, K3 design).
// One persistent grid of 256-thread threadgroups runs one decode step: embedding row, then per layer the phases
//   0 QKV rows (rmsnorm folded) | 1 attention units (RoPE + KV write) | 2 split combine (splits > 1) | 3 O rows + residual
//   4 gate/up rows + SwiGLU | 5 down rows + residual
// with a grid barrier after each phase, then the final RMSNorm into `out`. Units go round robin over threadgroups;
// each unit is one threadgroup's work in the graph kernel it replaces (bodies.h), so outputs match it bit for bit.
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

#include "../common/mk_grid.h"
#include "bodies.h"
#include "head.h"

// Address table (ulong GPU addresses, in the params ring: written by the host every call): fixed slots, then 6 per layer.
constant constexpr uint MK_A_IDS = 0, MK_A_POS = 1, MK_A_KV = 2, MK_A_EMBED = 3, MK_A_INVF = 4, MK_A_NORM = 5,
                        MK_A_OUT = 6, MK_A_LAYER0 = 8, MK_A_PER_LAYER = 6;  // ln1, qkv, o, ln2, gateup, down
// K6 v12 (llama3_1b_step_mk_gpu): the certified head's codes / scales / norms after the 16 layers' slots
constant constexpr uint MK_A_HEAD = MK_A_LAYER0 + 16 * MK_A_PER_LAYER;

constant constexpr uint MK_D = 2048, MK_QKV = 3072, MK_FF = 8192, MK_QH = 32, MK_KVH = 8, MK_HD = 64, MK_G = 4;
// scratch (halves): residual h | qkv | attention out | mlp; then the attention partials (floats)
constant constexpr uint MK_S_H = 0, MK_S_QKV = MK_D, MK_S_ATT = MK_S_QKV + MK_QKV, MK_S_MLP = MK_S_ATT + MK_D,
                        MK_S_HALVES = MK_S_MLP + MK_FF,  // 15360 (the debug dump)
                        MK_S_H2 = MK_S_HALVES;           // the residual's second buffer (2048 halves after the dump range)
// The residual stream ping-pongs inside a layer: O reads h, writes h2; down reads h2, writes h (a layer starts and ends
// in h). K6 diagnosis 2026-12-13: reading + writing h[row] in the same phase (out aliasing res, rows of one cache line
// written from several cores) made O ~4x and down ~1.5x slower than their bytes; the rmsnorm phases run at bandwidth.
constant constexpr uint MK_MAX_SPLITS = 32;  // partials: MK_QH x MK_MAX_SPLITS x (MK_HD + 4) floats (host: kPartFloats)

struct MkL1bParams {
  uint layers;      // 16 (fewer: tests)
  uint stop_layer;  // debug: after phase stop_phase of layer stop_layer, dump the scratch halves to out and stop
  uint stop_phase;  // (stop_layer = 0xffffffff: a full step); phase 6 = after the embedding (layer ignored)
  uint spin_limit;
  float eps;
  uint cap;         // KV capacity P (rows)
  uint vocab;
  uint tr_min_keys;            // f16.attn_decode_tr
  uint kps_steps;              // f16.attn_keys_per_split as steps: keys <= kps_max[i] -> kps_val[i]; the last = fallback
  uint kps_max[4];
  uint kps_val[4];             // 0 = auto: min(16, ceil(n / 128)) splits
  float scale, two_pi_hi, two_pi_lo;
  uint phase_begin, phase_end;
  uint preload;                 // mk.preload: rows per simdgroup of the next GEMV phase touched between a grid barrier's
                                // arrive and wait (0 off; + 16: not simdgroup 0, the one that spins)
  uint fixed_splits;            // mk.attn_splits: the decode attention's split count (0 = the kps rule above)
  uint skip_mask;               // diagnosis (mk.skip_phases): phases whose work is skipped, barriers kept (WRONG outputs)  // this dispatch's phases, flat (layer * 6 + phase): a step = several dispatches
  uint head;                    // K6 v12: 1 = the certified LM head runs in the step's last dispatch; out = the token (i64);
                                // 2 = the same with every row rescored (the fallback path, tests)
};

// sync[MK_SYNC_TIMEOUTS]: barrier timeouts so far (outside the words mk_grid_reset clears; the host reports new ones)
constant constexpr uint MK_SYNC_TIMEOUTS = kMkSlots;

constant constexpr uint MK_PHASE_EMBED = 6;

static inline uint mk_splits(uint n, constant MkL1bParams& p) {
  if (p.fixed_splits) return min(p.fixed_splits, n);  // chunk = ceil(n / splits): the graph at keys per split ceil(n / s)
  uint kps = p.kps_val[p.kps_steps - 1];
  for (uint i = 0; i + 1 < p.kps_steps; ++i)
    if (n <= p.kps_max[i]) {
      kps = p.kps_val[i];
      break;
    }
  if (kps == 0) return min(16u, max(1u, (n + 127) / 128));
  return min(MK_MAX_SPLITS, max(1u, (n + kps - 1) / kps));
}

template <typename T>
static inline device T* mk_addr(constant ulong* a, uint i) {
  return reinterpret_cast<device T*>(a[i]);
}

// ATTN = false: a timing-only variant without the attention body (mk.variant = noattn; WRONG outputs): how much the
// attention body's registers cost the other phases (K4 diagnosis, 2026-12-13).
template <bool ATTN, uint PARTS>
static inline void mk_l1b_body(constant ulong* addr, device atomic_uint* sync, device coherent(device) half* scr,
                               device coherent(device) float* part, device coherent(device) uint* hs,
                               constant MkL1bParams& p, uint tg, uint G, uint tid,
                               uint lane, uint sg, threadgroup float* red, threadgroup MkAttnShared& ash,
                               threadgroup half* xs, threadgroup half* rs_tg, threadgroup uint& tg_ok) {
  const uint W = G * MK_NSG, w0 = tg * MK_NSG + sg;  // GEMV rows: one per simdgroup, round robin over the grid
  const long pos0 = mk_addr<const long>(addr, MK_A_POS)[0];
  const long id = mk_addr<const long>(addr, MK_A_IDS)[0];
  device half* out = mk_addr<half>(addr, MK_A_OUT);
  chalf* h = scr + MK_S_H;
  chalf* h2 = scr + MK_S_H2;
  chalf* qkv = scr + MK_S_QKV;
  chalf* att = scr + MK_S_ATT;
  chalf* mlp = scr + MK_S_MLP;
  // the store side of the same buffers: plain device pointers (K6 v10, bodies.h: a coherent(device) store in the phase
  // loop costs ~0.63 us x n^2 per dispatch of n loop iterations on the A20); every cross-group read stays coherent(device)
  // and the grid barrier (threadgroup_barrier(mem_device) + device-scope fence) publishes the stores: checked bit for bit
  // on the A20 (test_step_decode_sequence: 20 steps vs the graph)
  device half* const hw = reinterpret_cast<device half*>(h);
  device half* const h2w = reinterpret_cast<device half*>(h2);
  device half* const qkvw = reinterpret_cast<device half*>(qkv);
  device half* const attw = reinterpret_cast<device half*>(att);
  device half* const mlpw = reinterpret_cast<device half*>(mlp);
  device float* const partw = reinterpret_cast<device float*>(part);
  uint k = 0;  // grid barriers passed
  bool ok = pos0 >= 0 && pos0 < long(p.cap);

  // the attention schedule of this step, from pos on the GPU (the graph's host-side rule, same constants)
  const uint n = uint(max(pos0, 0l)) + 1;
  MkAttnArgs aa;
  aa.q_heads = MK_QH;
  aa.kv_heads = MK_KVH;
  aa.cap = p.cap;
  aa.splits = mk_splits(n, p);
  aa.chunk = (n + aa.splits - 1) / aa.splits;
  aa.scale = p.scale;
  aa.two_pi_hi = p.two_pi_hi;
  aa.two_pi_lo = p.two_pi_lo;
  aa.direct = aa.splits == 1;
  const bool tr = p.tr_min_keys && n >= p.tr_min_keys;
  const uint attn_units = (MK_QH / MK_G) * aa.splits;

  auto dump = [&]() {  // debug stop: every threadgroup copies its share of the scratch halves
    for (uint i = tg * 256 + tid; i < MK_S_HALVES; i += G * 256) out[i] = scr[i];
  };

  // ---- embedding row (embedding_dev: an id outside the table gives a zero row): the step's first dispatch
  const bool first = p.phase_begin == 0;
  const uint total = p.layers * 6;
  if (((PARTS >> 8) & 1u) == 0u && first && ok && tg == 0) {  // PARTS bit 8: no embedding (diagnosis)
    const bool in = id >= 0 && id < long(p.vocab);
    const device half* row = mk_addr<const half>(addr, MK_A_EMBED) + size_t(in ? id : 0) * MK_D;
    for (uint c = tid; c < MK_D; c += 256) hw[c] = in ? row[c] : half(0.0h);
  }
  float pf = 0.0f;  // mk.preload's loaded values (kept alive below)
  // grid barrier after phase `ph` of layer L (ph = -1: none, e.g. after the embedding): with mk.preload, between the
  // arrive and the wait every simdgroup loads one half per 128-byte line of its first rows of the next GEMV phase's
  // weights (they never depend on this step's activations), so DRAM keeps streaming through the phase's tail + the wait.
  // mk.preload: one half per 128-byte line of this simdgroup's first rows of the GEMV phase after phase `ph` of layer
  // L (its weights never depend on this step's activations), so DRAM keeps streaming through waits.
  auto touch = [&](uint L, uint ph, uint i0 = 0, uint np = 0) {
    if (np == 0) np = p.preload & 15u;
    if ((p.preload & 16u) && sg == 0) return;  // the simdgroup that spins
    // next GEMV: ph 0..2 -> O (rows D, K D), 3 -> gate/up (rows FF and FF + row, K D), 4 -> down (K FF), 5 -> next QKV
    const uint nl = ph == 5 ? L + 1 : L;
    if (nl >= p.layers) return;
    const uint b = MK_A_LAYER0 + nl * MK_A_PER_LAYER;
    const uint slot = ph <= 2 ? 2u : ph == 3 ? 4u : ph == 4 ? 5u : 1u;
    const uint rows = ph <= 2 ? MK_D : ph == 3 ? MK_FF : ph == 4 ? MK_D : MK_QKV;
    const uint kk = ph == 4 ? MK_FF : MK_D;
    const device half* w = mk_addr<const half>(addr, b + slot);
    for (uint i = i0, r = w0 + i0 * W; i < i0 + np && r < rows; ++i, r += W) {
      for (uint c = lane * 64u; c < kk; c += 32u * 64u) {
        pf += float(w[size_t(r) * kk + c]);
        if (ph == 3) pf += float(w[size_t(rows + r) * kk + c]);
      }
    }
  };
  // grid barrier after phase `ph` of layer L (ph = -1: none, e.g. after the embedding): with mk.preload, the barrier is
  // split (arrive, touch, wait)
  auto gbar = [&](uint L, int ph) {
    if ((p.preload & 15u) == 0u || ph < 0) return mk_grid_barrier(sync, k++, G, p.spin_limit, tid, &tg_ok);
    mk_grid_arrive(sync, tid);
    touch(L, uint(ph));
    return mk_grid_wait(sync, k++, G, p.spin_limit, tid, &tg_ok);
  };

  // K6 v12: the head's survivor counter, cleared at the start of the step (>= 97 grid barriers before the select)
  if (p.head && first && tg == 0 && tid == 0)
    atomic_store_explicit(reinterpret_cast<device atomic_uint*>(reinterpret_cast<device uint*>(hs) + MK_HS_CNT), 0u,
                          memory_order_relaxed);
  if (first && !gbar(0, -1)) ok = false;
  if (first && ok && p.stop_phase == MK_PHASE_EMBED) {
    dump();
    ok = false;
  }

  device half* kv = mk_addr<half>(addr, MK_A_KV);
  const device float* invf = mk_addr<const float>(addr, MK_A_INVF);
  for (uint f = p.phase_begin; ok && f < p.phase_end; ++f) {
    if (PARTS == 0u || (p.skip_mask & 128u)) continue;  // diagnosis: the bare phase loop (PARTS 0: compiled out)
    const uint L = f / 6, ph = f % 6;
    const uint b = MK_A_LAYER0 + L * MK_A_PER_LAYER;
    const device half* ln1 = mk_addr<const half>(addr, b + 0);
    const device half* wqkv = mk_addr<const half>(addr, b + 1);
    const device half* wo = mk_addr<const half>(addr, b + 2);
    const device half* ln2 = mk_addr<const half>(addr, b + 3);
    const device half* wgu = mk_addr<const half>(addr, b + 4);
    const device half* wd = mk_addr<const half>(addr, b + 5);
    device half* kc = kv + size_t(L * 2 + 0) * p.cap * (MK_KVH * MK_HD);
    device half* vc = kv + size_t(L * 2 + 1) * p.cap * (MK_KVH * MK_HD);
    {
      if (ph == 2 && aa.direct) continue;  // one split: the attention units wrote the output themselves
      if (((p.skip_mask >> ph) & 1u) == 0u)
      switch (ph) {
        case 0:
          if ((PARTS >> 0) & 1u) {
          mk_stage(h, xs, MK_D, tid);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const float rs = mk_rms_scale(xs, MK_D, p.eps, lane, sg, red);
          for (uint u = w0; u < MK_QKV; u += W) mk_rmsi_row<false>(xs, ln1, wqkv, qkvw, MK_D, MK_QKV, rs, u, lane);
          break;
        }
        case 1:
          if ((PARTS >> 1) & 1u)
          if (ATTN)
          for (uint u = tg; u < attn_units; u += G) {
            const uint hx = u % (MK_QH / MK_G), s = u / (MK_QH / MK_G);
            if (tr) mk_attn_unit<MK_G, true>(qkv, pos0, kc, vc, partw, aa, invf, attw, hx, s, lane, sg, ash);
            else mk_attn_unit<MK_G, false>(qkv, pos0, kc, vc, partw, aa, invf, attw, hx, s, lane, sg, ash);
          }
          // mk.preload + 64: a group with fewer units than the busiest touches O rows past the barrier's prefix
          if (((PARTS >> 1) & 1u) && (p.preload & 64u) && (attn_units + G - 1 - tg) / G < (attn_units + G - 1) / G)
            touch(L, 1, p.preload & 15u, ((p.preload >> 8) & 15u) ? ((p.preload >> 8) & 15u) : 4u);
          break;
        case 2:
          if ((PARTS >> 2) & 1u)
          for (uint u = tg; u < MK_QH / MK_NSG; u += G) mk_attn_combine_head(part, attw, aa.splits, u * MK_NSG + sg, lane);
          if (((PARTS >> 2) & 1u) && (p.preload & 64u) && tg >= MK_QH / MK_NSG) touch(L, 2, (p.preload & 15u) + (((p.preload >> 8) & 15u) ? ((p.preload >> 8) & 15u) : 4u), 4);
          break;
        case 3:
          if ((PARTS >> 3) & 1u) {  // (the guard covered only the first statement until K6 v10: every pXX had O)
          mk_stage(att, xs, MK_D, tid);
          mk_stage(h, rs_tg, MK_D, tid);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint u = w0; u < MK_D; u += W) mk_gemv_res_row(xs, wo, h2w, rs_tg, MK_D, u, lane);
          }
          break;
        case 4:
          if ((PARTS >> 4) & 1u) {
          mk_stage(h2, xs, MK_D, tid);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const float rs = mk_rms_scale(xs, MK_D, p.eps, lane, sg, red);
          for (uint u = w0; u < MK_FF; u += W) mk_rmsi_row<true>(xs, ln2, wgu, mlpw, MK_D, MK_FF, rs, u, lane);
          break;
        }
        case 5:
          if ((PARTS >> 5) & 1u) {  // (same: every pXX had down until K6 v10)
          mk_stage(mlp, xs, MK_FF, tid);
          mk_stage(h2, rs_tg, MK_D, tid);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint u = w0; u < MK_D; u += W) mk_gemv_res_row(xs, wd, hw, rs_tg, MK_FF, u, lane);
          }
          break;
      }
      // the dispatch's last phase needs no grid barrier (the dispatch boundary orders it), unless the final norm or
      // a debug dump follows in this dispatch
      const bool stop = L == p.stop_layer && ph == p.stop_phase;
      if (((PARTS >> 6) & 1u) && (f + 1 < p.phase_end || f + 1 == total || stop) && (p.skip_mask & 64u) == 0u && !gbar(L, int(ph)))
        ok = false;
      if (((PARTS >> 7) & 1u) && ok && stop) {
        dump();
        ok = false;
      }
    }
  }
  // mk.preload + 32: a dispatch that ends inside the step touches the next phase's first rows before it exits (its
  // early-finishing groups would idle until the slowest one ends; the next dispatch finds those lines cached)
  if ((p.preload & 32u) && ok && p.phase_end < total && p.phase_end > p.phase_begin)
    touch((p.phase_end - 1) / 6, (p.phase_end - 1) % 6);
  if (pf == -1.0f && p.skip_mask == 0xdeadu) out[0] = half(pf);  // keeps mk.preload's loads (never taken)
  // ---- final RMSNorm (a full step's last dispatch only)
  if (((PARTS >> 9) & 1u) == 0u && !p.head && ok && p.phase_end == total && tg == 0) mk_rmsnorm_row(  // bit 9: no norm
      h, mk_addr<const half>(addr, MK_A_NORM), out, MK_D, p.eps, tid, red);
  // ---- K6 v12: the certified LM head (head.h) in the step's last dispatch
  if (((PARTS >> 9) & 1u) == 0u && p.head && ok && p.phase_end == total) {
    // every group normalizes the row itself (the final norm's own arithmetic: the graph head's input, same bits)
    mk_rmsnorm_row(h, mk_addr<const half>(addr, MK_A_NORM), xs, MK_D, p.eps, tid, red);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint* codes = mk_addr<const uint>(addr, MK_A_HEAD + 0);
    const device half* hscale = mk_addr<const half>(addr, MK_A_HEAD + 1);
    const device float* hnorm = mk_addr<const float>(addr, MK_A_HEAD + 2);
    device float* const hsf = reinterpret_cast<device float*>(hs);  // stores (plain: K6 v10)
    device uint* const hsu = reinterpret_cast<device uint*>(hs);
    const device coherent(device) float* hcf = reinterpret_cast<const device coherent(device) float*>(hs);  // reads
    const device coherent(device) uint* hcu = hs;
    device atomic_uint* cnt = reinterpret_cast<device atomic_uint*>(hsu + MK_HS_CNT);
    // screen
    {
      const float xn = mk_head_xnorm(xs, lane);
      half4 xh[16];
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 16; ++i) xh[i] = *reinterpret_cast<threadgroup const half4*>(xs + lane * 64 + 4 * i);
      float best = -INFINITY;
      for (uint v = w0; v < p.vocab; v += W) {
        const float c = mk_head_screen_row(codes, hscale, v, xh, lane);
        if (lane == 0) {
          const float sl = mk_head_slack(c, xn, hnorm[2 * size_t(v)], hnorm[2 * size_t(v) + 1]);
          hsf[MK_HS_UP + v] = c + sl;
          best = fmax(best, c - sl);
        }
      }
      if (lane == 0) hsf[MK_HS_SGMAX + w0] = best;
    }
    if (!gbar(0, -1)) ok = false;
    // select
    if (ok) {
      float T = -INFINITY;
      for (uint i = lane; i < W; i += 32) T = fmax(T, hcf[MK_HS_SGMAX + i]);
      T = simd_max(T);
      for (uint v = tg * 256 + tid; v < p.vocab; v += G * 256)
        if (!(hcf[MK_HS_UP + v] < T)) {
          const uint kk = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed);
          if (kk < MK_HEAD_K) hsu[MK_HS_IDX + kk] = v;
        }
    }
    if (ok && !gbar(0, -1)) ok = false;
    // rescore (all rows when none or more than MK_HEAD_K survived)
    const uint nn = atomic_load_explicit(cnt, memory_order_relaxed);
    const bool fb = p.head == 2u || nn == 0 || nn > MK_HEAD_K;  // mk.head = 2: forced (tests)
    const uint m = fb ? p.vocab : nn;
    if (ok) {
      const device half* table = mk_addr<const half>(addr, MK_A_EMBED);
      for (uint i = w0; i < m; i += W) {
        const uint row = fb ? i : hcu[MK_HS_IDX + i];
        const float val = mk_head_rescore_row(xs, table, row, lane);
        if (lane == 0) {
          hsf[MK_HS_VALS + i] = val;
          hsu[MK_HS_ROWS + i] = row;
        }
      }
    }
    if (ok && !gbar(0, -1)) ok = false;
    // argmax (group 0)
    if (ok && tg == 0) {
      float bv = -INFINITY;
      uint br = 0xFFFFFFFFu;
      for (uint i = tid; i < m; i += 256) {
        const float vv = hcf[MK_HS_VALS + i];
        const uint rr = hcu[MK_HS_ROWS + i];
        if (mk_head_better(vv, rr, bv, br)) { bv = vv; br = rr; }
      }
      for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(bv, off);
        const uint orr = simd_shuffle_down(br, off);
        if (lane + off < 32 && mk_head_better(ov, orr, bv, br)) { bv = ov; br = orr; }
      }
      threadgroup float* sv = reinterpret_cast<threadgroup float*>(rs_tg);
      threadgroup uint* sr = reinterpret_cast<threadgroup uint*>(rs_tg) + MK_NSG;
      if (lane == 0) { sv[sg] = bv; sr[sg] = br; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0) {
        bv = lane < MK_NSG ? sv[lane] : -INFINITY;
        br = lane < MK_NSG ? sr[lane] : 0xFFFFFFFFu;
        for (ushort off = 16; off > 0; off >>= 1) {
          const float ov = simd_shuffle_down(bv, off);
          const uint orr = simd_shuffle_down(br, off);
          if (lane + off < 32 && mk_head_better(ov, orr, bv, br)) { bv = ov; br = orr; }
        }
        if (lane == 0) mk_addr<long>(addr, MK_A_OUT)[0] = br == 0xFFFFFFFFu ? 0 : long(br);
      }
    }
  }

  if (tid == 0 && mk_grid_exit(sync, G)) {
    if (atomic_load_explicit(&sync[kMkTimeout], memory_order_relaxed) != 0u)
      atomic_fetch_add_explicit(&sync[MK_SYNC_TIMEOUTS], 1u, memory_order_relaxed);
    mk_grid_reset(sync);
  }
}

#define MK_ATTR_PERSISTENT [[kernel, persistent, forward_progress_usage(simdgroup_parallel)]]
#define MK_ATTR_PLAIN [[kernel]]
#define MK_L1B_ENTRY(NAME, ATTN) MK_L1B_ENTRY_A(NAME, ATTN, 0xffu, MK_ATTR_PERSISTENT)
#define MK_L1B_ENTRY_A(NAME, ATTN, PARTS, ...)                                                                              \
  __VA_ARGS__ void NAME(                                                                                                     \
      constant ulong* addr [[buffer(0)]], device atomic_uint* sync [[buffer(1)]],                                     \
      device coherent(device) half* scr [[buffer(2)]], device coherent(device) float* part [[buffer(3)]],             \
      constant MkL1bParams& p [[buffer(4)]], device coherent(device) uint* hs [[buffer(5)]], uint tg [[threadgroup_position_in_grid]],                                \
      uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]],                                     \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                          \
    threadgroup float red[(2 + 1) * MK_NSG];                                                                           \
    threadgroup MkAttnShared ash;                                                                                      \
    threadgroup half xs[MK_FF]; /* the staged activation vector of a GEMV phase */                                    \
    threadgroup half rs_tg[MK_D]; /* the staged residual (O, down) */                                                  \
    threadgroup uint tg_ok;                                                                                            \
    mk_l1b_body<ATTN, PARTS>(addr, sync, scr, part, hs, p, tg, G, tid, lane, sg, red, ash, xs, rs_tg, tg_ok);                            \
  }
MK_L1B_ENTRY(mk_llama3_1b, true)
MK_L1B_ENTRY(mk_llama3_1b_noattn, false)
// diagnosis only (mk.variant = plain): the same kernel as an ordinary compute kernel (no persistent / forward-progress
// attributes; grid barriers can deadlock without co-residency: bounded spins, timing only)
MK_L1B_ENTRY_A(mk_llama3_1b_plain, true, 0xffu, MK_ATTR_PLAIN)
// diagnosis only (mk.variant = minimal / pXX): the phase loop with only the parts of hex mask XX compiled in (bits 0-5
// the phases' bodies, 6 the grid barrier, 7 the debug stop; minimal = none): timing only
MK_L1B_ENTRY_A(mk_llama3_1b_minimal, true, 0x00u, MK_ATTR_PERSISTENT)
MK_L1B_ENTRY_A(mk_llama3_1b_p01, true, 0x01u, MK_ATTR_PERSISTENT)
MK_L1B_ENTRY_A(mk_llama3_1b_p02, true, 0x02u, MK_ATTR_PERSISTENT)
MK_L1B_ENTRY_A(mk_llama3_1b_p04, true, 0x04u, MK_ATTR_PERSISTENT)
MK_L1B_ENTRY_A(mk_llama3_1b_p08, true, 0x08u, MK_ATTR_PERSISTENT)
MK_L1B_ENTRY_A(mk_llama3_1b_p10, true, 0x10u, MK_ATTR_PERSISTENT)
MK_L1B_ENTRY_A(mk_llama3_1b_p20, true, 0x20u, MK_ATTR_PERSISTENT)
MK_L1B_ENTRY_A(mk_llama3_1b_p40, true, 0x40u, MK_ATTR_PERSISTENT)
MK_L1B_ENTRY_A(mk_llama3_1b_p80, true, 0x80u, MK_ATTR_PERSISTENT)
// bit 8 = without the embedding, bit 9 = without the final norm
MK_L1B_ENTRY_A(mk_llama3_1b_p180, true, 0x180u, MK_ATTR_PERSISTENT)
MK_L1B_ENTRY_A(mk_llama3_1b_p280, true, 0x280u, MK_ATTR_PERSISTENT)
MK_L1B_ENTRY_A(mk_llama3_1b_p380, true, 0x380u, MK_ATTR_PERSISTENT)
