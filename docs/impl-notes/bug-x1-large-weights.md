# Bug X1: all-zero logits from an 8B 8-bit opt graph built next to the basic one (fixed 2026-11-28)

## Symptom

`scripts/repro/llama3_q8_basic_then_opt.py basic_then_opt norun`: the 8B 8-bit opt graph built while the 8-bit
basic graph is alive returned all-zero logits, with no error. Alone, or after freeing the basic graph, it was
correct. The 3B 8-bit and 8B 4-bit cases were fine.

## Root cause: GPU memory past the OS wire limit, not a runtime bug in offsets or aliasing

The earlier "17 GB of a 26.8 GB working set" estimate counted only the weight files. The basic graph also dequantizes
every 8-bit matrix to f16 (`dequant_q8(..., transpose=True)`), and init hoisting keeps those results as persistent
buffers. Measured and computed (GB):

| case | basic: 8/4-bit weights + f16 dequant | opt | total |
|---|---|---|---|
| 8B 8-bit | 8.53 + 16.06 = 24.6 | 8.94 | **33.5** |
| 8B 4-bit | 4.52 + 16.06 = 20.6 | 4.93 | 25.5 |
| 3B 8-bit | 3.41 + 6.43 (+0.8 tied table) | 3.72 | ~14 |

Evidence: on the 3B 8-bit, `vm.page_wired_count` grew by 10.7 GB at the basic build (3.4 GB of weights) and by
3.5 GB at the opt build. On the 8B 8-bit, wired memory reached 29 GB after the opt build and
`vm.add_wire_count_over_global_limit` went from 78 to 278 (the kernel refused about 200 wire requests). The
limits on this 32 GB M2 Max are `vm.global_user_wire_limit` = 27.1 GB and `recommendedMaxWorkingSetSize` = 26.8 GB.
So only the 8B 8-bit case goes over, which is why it looked like a byte threshold.

Every GPU allocation goes into the context's single MTLResidencySet, so the GPU must wire all of it. Past the limit,
`newBuffer` (no-copy, over pageable memory) still succeeds, which is why the null-buffer check never fired. The OS then
leaves part of the memory unwired. The GPU read zeros from it, with no command-buffer error. In one run under heavy
swap (35 GB), it hit a GPU watchdog timeout instead.

Earlier per-op runs were correct because they kept far less than 33.5 GB alive.

## Fix

The runtime refuses GPU memory past the working-set limit with an error, so you get an error instead of zeros:

- `gpuWorkingSetCheck()` (src/runtime/gpu.cpp, declared in gpu_internal.h): `currentAllocatedSize + bytes` against
  `recommendedMaxWorkingSetSize` on macOS. It is off on iOS, where jetsam limits apply instead.
  `$LOKINFER_GPU_WORKING_SET_LIMIT_MB` overrides the limit (0 = off). Measured: `currentAllocatedSize` counts no-copy
  wrapped buffers.
- Where it is checked: `allocateStorage` and `wrapStorage` (src/runtime/executable.cpp), which cover runtime buffers,
  arenas, GPU tensors and wrapped constants. `allocSlot` reports the reason. `lk.from_numpy(..., device="gpu")` and
  `lk.empty` raise RuntimeError "GPU memory exhausted ... working-set limit" (python/ext/module.cpp). Pool reuse
  allocates nothing and is not checked. Small kernel scratch buffers (`wrapNoCopy` direct) are not checked either.

### Second defect found on the way: freed GPU memory held until the next GPU call

`releaseAllocation` removes a freed buffer from the residency set, but the removal only takes effect at the set's
next `commit()` (the next command buffer). Until then the set keeps the MTLBuffer alive, together with its wired
pages. Measured: compile a model over a 671 MB GPU tensor, then free both: `currentAllocatedSize` stayed at 673 MB
until any GPU call. This is how the 8B tests first failed with the new check. The class-scoped basic fixture had
been freed, yet the opt build saw 26.75 GB allocated. Fix: `GpuContext::commitPendingResidency()`, which
`gpuWorkingSetCheck` calls before refusing. Pending removals only ever cover allocations that no open or in-flight
work uses, so committing them is safe at any time. Test: `test_freed_model_memory_counts_as_free_before_the_next_gpu_call`.

The basic + opt 8B 8-bit pair simply does not fit on a 32 GB Mac. tests/models/test_llama3.py keeps the
class-scoped basic fixture, which is required and not a workaround. Regression test:
tests/python/test_gpu_working_set.py, which lowers the limit in a subprocess and checks for an error instead of a
run.

## Sources

- MLX `set_wired_limit` (macOS wired limit, `iogpu.wired_limit_mb`):
  https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_wired_limit.html
- mlx-lm issue 883 (default wiring of 75 % of RAM): https://github.com/ml-explore/mlx-lm/issues/883
- Apple, residency sets (requestResidency may defer making allocations resident):
  https://developer.apple.com/documentation/metal/mtlresidencyset
