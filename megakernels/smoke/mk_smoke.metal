// K1 smoke megakernel: one persistent grid, `rounds` x 2 grid barriers. Round r: each threadgroup writes
// (r + 1) * (tg + 1) to its slot; barrier; each threadgroup sums every slot and checks it against
// (r + 1) * G (G + 1) / 2; barrier. Exercises the persistent pipeline, the sync protocol (mk_grid.h), cross-threadgroup
// visibility and the reset-on-exit that makes back-to-back runs (and later decode steps) start clean.
#include "../common/mk_grid.h"

struct MkSmokeParams {
  uint rounds;
  uint spin_limit;
};

// out i64[4]: x + sum of the final slots (= x + rounds * G (G + 1) / 2), G, slot-sum mismatches, timeouts
[[kernel, persistent, forward_progress_usage(simdgroup_parallel)]] void mk_smoke(
    device const long* x [[buffer(0)]], device long* out [[buffer(1)]], device atomic_uint* sync [[buffer(2)]],
    device coherent(device) uint* slots [[buffer(3)]], constant MkSmokeParams& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint tg_ok;
  uint k = 0, bad = 0;
  for (uint r = 0; r < p.rounds; ++r) {
    if (tid == 0) slots[tg] = (r + 1u) * (tg + 1u);
    if (!mk_grid_barrier(sync, k++, G, p.spin_limit, tid, &tg_ok)) break;
    if (tid == 0) {
      uint s = 0;
      for (uint i = 0; i < G; ++i) s += slots[i];
      if (s != (r + 1u) * G * (G + 1u) / 2u) ++bad;
    }
    if (!mk_grid_barrier(sync, k++, G, p.spin_limit, tid, &tg_ok)) break;
  }
  if (tid != 0) return;
  if (bad) atomic_fetch_add_explicit(&sync[kMkErrors], bad, memory_order_relaxed);
  if (!mk_grid_exit(sync, G)) return;
  long s = 0;
  for (uint i = 0; i < G; ++i) s += slots[i];
  out[0] = x[0] + s;
  out[1] = G;
  out[2] = atomic_load_explicit(&sync[kMkErrors], memory_order_relaxed);
  out[3] = atomic_load_explicit(&sync[kMkTimeout], memory_order_relaxed);
  mk_grid_reset(sync);
}
