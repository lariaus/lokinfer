// Catch2 checks of the megakernels library (built only with -DLOKINFER_BUILD_MEGAKERNELS=ON; in lokinfer_unit_tests
// and LokiHost): kernels registered, metallib found, persistent pipelines build.
#include <catch2/catch_test_macros.hpp>

#include "../../src/runtime/gpu_internal.h"
#include "../common/mk_pipeline.h"
#include "lokinfer/runtime/kernel.h"

using namespace lk;

TEST_CASE("megakernels: ops are registered", "[megakernels]") {
  const rt::KernelEntry* e = rt::findKernel("mk_smoke_gpu");
  REQUIRE(e != nullptr);
  CHECK(e->device == rt::Device::Gpu);
}

TEST_CASE("megakernels: persistent pipeline builds from megakernels.metallib", "[megakernels]") {
  auto gpu = rt::GpuContext::shared();
  REQUIRE(gpu.isOk());
  rt::PrepareCtx pc{nullptr, *gpu};
  auto pp = mk::persistentPipeline(pc, "mk_smoke", 1024, 1);
  if (!pp.isOk()) FAIL(pp.status().message());
  CHECK(pp->pso != nullptr);
  CHECK(pp->threads == 1024);
  CHECK(pp->groups >= 1);
  // Apple11 (A20 Pro) recommends a co-resident grid; GPUs without persistent support report 0 and use the fallback
  CHECK(pp->groups == (pp->recommended ? pp->recommended : 1u));
  auto missing = mk::persistentPipeline(pc, "mk_no_such_function", 1024, 1);
  CHECK_FALSE(missing.isOk());
}
