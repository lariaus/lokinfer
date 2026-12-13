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
                        MK_S_HALVES = MK_S_MLP + MK_FF;  // 15360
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
};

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

[[kernel, persistent, forward_progress_usage(simdgroup_parallel)]] void mk_llama3_1b(
    constant ulong* addr [[buffer(0)]], device atomic_uint* sync [[buffer(1)]],
    device coherent(device) half* scr [[buffer(2)]], device coherent(device) float* part [[buffer(3)]],
    constant MkL1bParams& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
    uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[(2 + 1) * MK_NSG];
  threadgroup MkAttnShared ash;
  threadgroup uint tg_ok;
  const long pos0 = mk_addr<const long>(addr, MK_A_POS)[0];
  const long id = mk_addr<const long>(addr, MK_A_IDS)[0];
  device half* out = mk_addr<half>(addr, MK_A_OUT);
  chalf* h = scr + MK_S_H;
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

  // ---- embedding row (embedding_dev: an id outside the table gives a zero row)
  if (ok && tg == 0) {
    const bool in = id >= 0 && id < long(p.vocab);
    const device half* row = mk_addr<const half>(addr, MK_A_EMBED) + size_t(in ? id : 0) * MK_D;
    for (uint c = tid; c < MK_D; c += 256) h[c] = in ? row[c] : half(0.0h);
  }
  if (!mk_grid_barrier(sync, k++, G, p.spin_limit, tid, &tg_ok)) ok = false;
  if (ok && p.stop_phase == MK_PHASE_EMBED) {
    dump();
    ok = false;
  }

  device half* kv = mk_addr<half>(addr, MK_A_KV);
  const device float* invf = mk_addr<const float>(addr, MK_A_INVF);
  for (uint L = 0; ok && L < p.layers; ++L) {
    const uint b = MK_A_LAYER0 + L * MK_A_PER_LAYER;
    const device half* ln1 = mk_addr<const half>(addr, b + 0);
    const device half* wqkv = mk_addr<const half>(addr, b + 1);
    const device half* wo = mk_addr<const half>(addr, b + 2);
    const device half* ln2 = mk_addr<const half>(addr, b + 3);
    const device half* wgu = mk_addr<const half>(addr, b + 4);
    const device half* wd = mk_addr<const half>(addr, b + 5);
    device half* kc = kv + size_t(L * 2 + 0) * p.cap * (MK_KVH * MK_HD);
    device half* vc = kv + size_t(L * 2 + 1) * p.cap * (MK_KVH * MK_HD);
    for (uint ph = 0; ph < 6 && ok; ++ph) {
      if (ph == 2 && aa.direct) continue;  // one split: the attention units wrote the output themselves
      switch (ph) {
        case 0:
          for (uint u = tg; u < MK_QKV; u += G) mk_rmsi_gemv_row<false>(h, ln1, wqkv, qkv, MK_D, MK_QKV, p.eps, u, lane, sg, red);
          break;
        case 1:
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
          for (uint u = tg; u < MK_D; u += G) mk_gemv_res_row(att, wo, h, h, MK_D, MK_D, u, lane, sg, red);
          break;
        case 4:
          for (uint u = tg; u < MK_FF; u += G) mk_rmsi_gemv_row<true>(h, ln2, wgu, mlp, MK_D, MK_FF, p.eps, u, lane, sg, red);
          break;
        case 5:
          for (uint u = tg; u < MK_D; u += G) mk_gemv_res_row(mlp, wd, h, h, MK_FF, MK_D, u, lane, sg, red);
          break;
      }
      if (!mk_grid_barrier(sync, k++, G, p.spin_limit, tid, &tg_ok)) ok = false;
      if (ok && L == p.stop_layer && ph == p.stop_phase) {
        dump();
        ok = false;
      }
    }
  }
  // ---- final RMSNorm (a full step only)
  if (ok && tg == 0) mk_rmsnorm_row(h, mk_addr<const half>(addr, MK_A_NORM), out, MK_D, p.eps, tid, red);

  if (tid == 0 && mk_grid_exit(sync, G)) mk_grid_reset(sync);
}
