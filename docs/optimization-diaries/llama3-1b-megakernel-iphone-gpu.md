# Llama 3.2 1B Instruct, f16, iPhone GPU: decode megakernel (phase K, experimental)

Current state (2026-12-13): K1 infrastructure done (option-gated library, persistent pipelines, grid barrier, smoke
op, tests on Mac + phone). Next: K2 A20 Pro microbenchmarks. Baseline to beat: lokinfer's graph decode 20.05-22.53 ms
per token (docs/megakernels/llama3-1b-iphone-plan.md section 1). Docs: docs/megakernels/.

## 2026-12-13 · K1 infrastructure + smoke persistent op · done
- Research: CMake's built-in `WHOLE_ARCHIVE` link feature maps to `-force_load` on Apple
  (https://cmake.org/cmake/help/v4.0/variable/CMAKE_LINK_LIBRARY_USING_FEATURE.html). I chose an OBJECT library
  instead: it always links every object, with no linker flag. Apple's `optimizeForPersistentKernel` page: it can't be
  combined with `forwardProgressUsage = weak`; size the grid with `recommendedPersistentThreadgroupsPerGrid`
  (https://developer.apple.com/documentation/metal/mtlcomputepipelinedescriptor/optimizeforpersistentkernel).
- Built: `megakernels/` (OBJECT lib + megakernels.metallib, option LOKINFER_BUILD_MEGAKERNELS OFF), `mk_grid.h`
  (bounded-spin grid barrier, timeout flag, the last group resets the sync buffer so back-to-back runs start clean),
  `mk_pipeline` (own metallib next to lokinfer.metallib, persistent descriptor, cached PSOs), smoke op
  `mk_smoke_gpu`, pytest category `megakernels` (`--run-megakernels`), Catch2 checks in lokinfer_unit_tests / LokiHost.
- iPhone: recommended grid = 21 x 1024 threads for the smoke pipeline (the 2026-11-30 GEMV probe got 7: the count
  follows the pipeline's registers, so K2 measures it for the real kernel). 25,600 grid barriers over 200 runs, 0
  errors, 0 timeouts.
- Mac M2 Max: recommended = 0, and 2 groups deadlock until the bounded spin gives up (the second group is scheduled only
  after the first leaves). Fallback 1 group: Mac runs are functional checks only.
- Lesson: never assume co-residency off Apple11; every wait must stay bounded. The timeout flag turned a would-be hang
  into a clean test failure on the Mac on the first try.
