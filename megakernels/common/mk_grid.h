// Grid-wide synchronization for lokinfer's persistent megakernels (MSL). docs/megakernels/apple-gpus.md
// "Memory model" has the protocol and why each step is needed.
//
// Sync buffer layout (uint words, zero at rest; the last threadgroup to leave resets it):
//   [0] barrier arrivals, [1] exits, [2] timeouts, [3] user error count; [kMkSlots..] per-kernel scratch.
// Barrier k (0-based, counted per threadgroup) completes when arrivals >= (k + 1) * G. Every wait is bounded
// (spin_limit polls): a threadgroup that never starts (no co-residency) gives a timeout flag, never a hang.
#pragma once
#include <metal_stdlib>
using namespace metal;

constant constexpr uint kMkArrive = 0, kMkExit = 1, kMkTimeout = 2, kMkErrors = 3, kMkSlots = 16;

// All threads of the threadgroup call it. Returns false (in every thread) once any barrier of this run timed out.
static inline bool mk_grid_barrier(device atomic_uint* sync, uint k, uint G, uint spin_limit, uint tid,
                                   threadgroup uint* tg_ok) {
  threadgroup_barrier(mem_flags::mem_device);  // this threadgroup's device stores are issued
  if (tid == 0) {
    // release: order the stores before the arrival (device scope)
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    atomic_fetch_add_explicit(&sync[kMkArrive], 1u, memory_order_relaxed);
    const uint target = (k + 1u) * G;
    uint n = 0;
    bool ok = true;
    while (atomic_load_explicit(&sync[kMkArrive], memory_order_relaxed) < target) {
      if (++n > spin_limit || atomic_load_explicit(&sync[kMkTimeout], memory_order_relaxed) != 0u) {
        ok = false;
        break;
      }
    }
    if (!ok) atomic_store_explicit(&sync[kMkTimeout], 1u, memory_order_relaxed);
    // acquire: later reads (through coherent(device) pointers) see the other threadgroups' stores
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    *tg_ok = ok ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return *tg_ok != 0u;
}

// The same barrier split in two (K6 v3): mk_grid_arrive (all threads; the threadgroup's stores, then its arrival), then
// independent work that touches no other threadgroup's output (e.g. loads of the next phase's weights, mk.preload),
// then mk_grid_wait (all threads). mk_grid_barrier == arrive + wait.
static inline void mk_grid_arrive(device atomic_uint* sync, uint tid) {
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    atomic_fetch_add_explicit(&sync[kMkArrive], 1u, memory_order_relaxed);
  }
}

static inline bool mk_grid_wait(device atomic_uint* sync, uint k, uint G, uint spin_limit, uint tid,
                                threadgroup uint* tg_ok) {
  if (tid == 0) {
    const uint target = (k + 1u) * G;
    uint n = 0;
    bool ok = true;
    while (atomic_load_explicit(&sync[kMkArrive], memory_order_relaxed) < target) {
      if (++n > spin_limit || atomic_load_explicit(&sync[kMkTimeout], memory_order_relaxed) != 0u) {
        ok = false;
        break;
      }
    }
    if (!ok) atomic_store_explicit(&sync[kMkTimeout], 1u, memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    *tg_ok = ok ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return *tg_ok != 0u;
}

// Thread 0 of every threadgroup calls it once, last thing. Returns true in the last threadgroup to leave (all others
// are done with the sync buffer); that one reads the counters, then calls mk_grid_reset.
static inline bool mk_grid_exit(device atomic_uint* sync, uint G) {
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  const bool last = atomic_fetch_add_explicit(&sync[kMkExit], 1u, memory_order_relaxed) == G - 1u;
  if (last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  return last;
}

static inline void mk_grid_reset(device atomic_uint* sync) {
  for (uint i = 0; i < kMkSlots; ++i) atomic_store_explicit(&sync[i], 0u, memory_order_relaxed);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}
