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

// Address table (ulong GPU addresses, in the params ring: written by the host every call): fixed slots, then 6 per layer.
constant constexpr uint MK_A_IDS = 0, MK_A_POS = 1, MK_A_KV = 2, MK_A_EMBED = 3, MK_A_INVF = 4, MK_A_NORM = 5,
                        MK_A_OUT = 6, MK_A_LAYER0 = 8, MK_A_PER_LAYER = 6;  // ln1, qkv, o, ln2, gateup, down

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
  uint skip_mask;               // diagnosis (mk.skip_phases): phases whose work is skipped, barriers kept (WRONG outputs)  // this dispatch's phases, flat (layer * 6 + phase): a step = several dispatches
};

// sync[MK_SYNC_TIMEOUTS]: barrier timeouts so far (outside the words mk_grid_reset clears; the host reports new ones)
constant constexpr uint MK_SYNC_TIMEOUTS = kMkSlots;

constant constexpr uint MK_PHASE_EMBED = 6;

static inline uint mk_splits(uint n, constant MkL1bParams& p) {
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
template <bool ATTN>
static inline void mk_l1b_body(constant ulong* addr, device atomic_uint* sync, device coherent(device) half* scr,
                               device coherent(device) float* part, constant MkL1bParams& p, uint tg, uint G, uint tid,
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
  if (first && ok && tg == 0) {
    const bool in = id >= 0 && id < long(p.vocab);
    const device half* row = mk_addr<const half>(addr, MK_A_EMBED) + size_t(in ? id : 0) * MK_D;
    for (uint c = tid; c < MK_D; c += 256) h[c] = in ? row[c] : half(0.0h);
  }
  if (first && !mk_grid_barrier(sync, k++, G, p.spin_limit, tid, &tg_ok)) ok = false;
  if (first && ok && p.stop_phase == MK_PHASE_EMBED) {
    dump();
    ok = false;
  }

  device half* kv = mk_addr<half>(addr, MK_A_KV);
  const device float* invf = mk_addr<const float>(addr, MK_A_INVF);
  for (uint f = p.phase_begin; ok && f < p.phase_end; ++f) {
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
        case 0: {
          mk_stage(h, xs, MK_D, tid);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const float rs = mk_rms_scale(xs, MK_D, p.eps, lane, sg, red);
          for (uint u = w0; u < MK_QKV; u += W) mk_rmsi_row<false>(xs, ln1, wqkv, qkv, MK_D, MK_QKV, rs, u, lane);
          break;
        }
        case 1:
          if (ATTN)
          for (uint u = tg; u < attn_units; u += G) {
            const uint hx = u % (MK_QH / MK_G), s = u / (MK_QH / MK_G);
            if (tr) mk_attn_unit<MK_G, true>(qkv, pos0, kc, vc, part, aa, invf, att, hx, s, lane, sg, ash);
            else mk_attn_unit<MK_G, false>(qkv, pos0, kc, vc, part, aa, invf, att, hx, s, lane, sg, ash);
          }
          break;
        case 2:
          for (uint u = tg; u < MK_QH / MK_NSG; u += G) mk_attn_combine_head(part, att, aa.splits, u * MK_NSG + sg, lane);
          break;
        case 3:
          mk_stage(att, xs, MK_D, tid);
          mk_stage(h, rs_tg, MK_D, tid);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint u = w0; u < MK_D; u += W) mk_gemv_res_row(xs, wo, h2, rs_tg, MK_D, u, lane);
          break;
        case 4: {
          mk_stage(h2, xs, MK_D, tid);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const float rs = mk_rms_scale(xs, MK_D, p.eps, lane, sg, red);
          for (uint u = w0; u < MK_FF; u += W) mk_rmsi_row<true>(xs, ln2, wgu, mlp, MK_D, MK_FF, rs, u, lane);
          break;
        }
        case 5:
          mk_stage(mlp, xs, MK_FF, tid);
          mk_stage(h2, rs_tg, MK_D, tid);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint u = w0; u < MK_D; u += W) mk_gemv_res_row(xs, wd, h, rs_tg, MK_FF, u, lane);
          break;
      }
      // the dispatch's last phase needs no grid barrier (the dispatch boundary orders it), unless the final norm or
      // a debug dump follows in this dispatch
      const bool stop = L == p.stop_layer && ph == p.stop_phase;
      if ((f + 1 < p.phase_end || f + 1 == total || stop) && !mk_grid_barrier(sync, k++, G, p.spin_limit, tid, &tg_ok))
        ok = false;
      if (ok && stop) {
        dump();
        ok = false;
      }
    }
  }
  // ---- final RMSNorm (a full step's last dispatch only)
  if (ok && p.phase_end == total && tg == 0) mk_rmsnorm_row(h, mk_addr<const half>(addr, MK_A_NORM), out, MK_D, p.eps, tid, red);

  if (tid == 0 && mk_grid_exit(sync, G)) {
    if (atomic_load_explicit(&sync[kMkTimeout], memory_order_relaxed) != 0u)
      atomic_fetch_add_explicit(&sync[MK_SYNC_TIMEOUTS], 1u, memory_order_relaxed);
    mk_grid_reset(sync);
  }
}

#define MK_L1B_ENTRY(NAME, ATTN)                                                                                       \
  [[kernel, persistent, forward_progress_usage(simdgroup_parallel)]] void NAME(                                        \
      constant ulong* addr [[buffer(0)]], device atomic_uint* sync [[buffer(1)]],                                     \
      device coherent(device) half* scr [[buffer(2)]], device coherent(device) float* part [[buffer(3)]],             \
      constant MkL1bParams& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],                                \
      uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]],                                     \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                          \
    threadgroup float red[(2 + 1) * MK_NSG];                                                                           \
    threadgroup MkAttnShared ash;                                                                                      \
    threadgroup half xs[MK_FF]; /* the staged activation vector of a GEMV phase */                                    \
    threadgroup half rs_tg[MK_D]; /* the staged residual (O, down) */                                                  \
    threadgroup uint tg_ok;                                                                                            \
    mk_l1b_body<ATTN>(addr, sync, scr, part, p, tg, G, tid, lane, sg, red, ash, xs, rs_tg, tg_ok);                            \
  }
MK_L1B_ENTRY(mk_llama3_1b, true)
MK_L1B_ENTRY(mk_llama3_1b_noattn, false)
