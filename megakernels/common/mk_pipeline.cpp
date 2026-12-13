#include <cstdio>
#include "mk_pipeline.h"

#include <Metal/Metal.hpp>

#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>

#include "../../src/runtime/gpu_internal.h"
#include "lokinfer/runtime/kernel.h"

namespace lk::mk {

std::string metallibPath() {
  if (const char* env = std::getenv("LOKINFER_MK_METALLIB")) return env;
  std::string p = rt::currentMetallibPath();
  const size_t slash = p.find_last_of('/');
  return (slash == std::string::npos ? std::string() : p.substr(0, slash + 1)) + "megakernels.metallib";
}

namespace {

struct Cache {
  std::mutex mu;
  MTL::Device* device = nullptr;
  MTL::Library* library = nullptr;
  std::map<std::pair<std::string, uint32_t>, PersistentPipeline> pipelines;
};
Cache& cache() {
  static Cache c;
  return c;
}

std::string errText(NS::Error* e) {
  return e && e->localizedDescription() ? e->localizedDescription()->utf8String() : "unknown error";
}

}  // namespace

Expected<PersistentPipeline> persistentPipeline(rt::PrepareCtx& pc, const std::string& function, uint32_t threads,
                                                uint32_t fallbackGroups) {
  Cache& c = cache();
  std::lock_guard<std::mutex> lock(c.mu);
  MTL::Device* dev = pc.gpu->device();
  if (c.device != dev) {
    if (c.library) c.library->release();
    c.library = nullptr;
    c.pipelines.clear();
    c.device = dev;
  }
  PersistentPipeline pp;
  auto it = c.pipelines.find({function, threads});
  if (it != c.pipelines.end()) {
    pp = it->second;
  } else {
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    NS::Error* err = nullptr;
    if (!c.library) {
      const std::string path = metallibPath();
      c.library = dev->newLibrary(NS::URL::fileURLWithPath(NS::String::string(path.c_str(), NS::UTF8StringEncoding)),
                                  &err);
      if (!c.library) {
        std::string msg = "cannot load megakernels metallib '" + path + "': " + errText(err) +
                          " (build with -DLOKINFER_BUILD_MEGAKERNELS=ON)";
        pool->release();
        return Status::error(msg);
      }
    }
    MTL::Function* fn = c.library->newFunction(NS::String::string(function.c_str(), NS::UTF8StringEncoding));
    if (!fn) {
      pool->release();
      return Status::error("missing megakernel function " + function);
    }
    MTL::ComputePipelineDescriptor* d = MTL::ComputePipelineDescriptor::alloc()->init();
    d->setComputeFunction(fn);
    const bool plain = function.size() > 6 && function.compare(function.size() - 6, 6, "_plain") == 0;  // diagnosis
    if (!plain) {
      d->setOptimizeForPersistentKernel(true);
      d->setForwardProgressUsage(MTL::ForwardProgressUsageSIMDGroupParallel);
    }
    d->setMaxTotalThreadsPerThreadgroup(threads);
    pp.pso = dev->newComputePipelineState(d, MTL::PipelineOptionNone, nullptr, &err);
    d->release();
    fn->release();
    if (!pp.pso) {
      std::string msg = "megakernel pipeline " + function + ": " + errText(err);
      pool->release();
      return Status::error(msg);
    }
    pool->release();
    if (pp.pso->maxTotalThreadsPerThreadgroup() < threads)
      return Status::error("megakernel " + function + ": needs " + std::to_string(threads) +
                           " threads per threadgroup, the pipeline allows " +
                           std::to_string(pp.pso->maxTotalThreadsPerThreadgroup()));
    pp.threads = threads;
    pp.recommended = plain ? 0u : static_cast<uint32_t>(pp.pso->recommendedPersistentThreadgroupsPerGrid(MTL::Size(threads, 1, 1)));
    c.pipelines[{function, threads}] = pp;
  }
  const std::string forced = rt::kernelSetting(pc, "mk.groups");  // env LOKINFER_MK_GROUPS (options.cpp)
  pp.groups = !forced.empty() ? static_cast<uint32_t>(std::atoi(forced.c_str()))
              : pp.recommended ? pp.recommended
                               : fallbackGroups;
  if (pp.groups == 0) return Status::error("megakernel " + function + ": grid of 0 threadgroups");
  std::fprintf(stderr, "megakernel %s: %u threads/group, recommended %u groups, using %u\n", function.c_str(),
               pp.threads, pp.recommended, pp.groups);
  return pp;
}

MTL::Buffer* newZeroedBuffer(rt::GpuContext& g, size_t bytes) {
  MTL::Buffer* b = g.newSharedBuffer(bytes);
  if (b) std::memset(b->contents(), 0, bytes);
  return b;
}

void releaseBuffer(rt::GpuContext* g, MTL::Buffer* b) {
  if (!b) return;
  if (g) g->releaseBuffer(b);
  else b->release();
}

}  // namespace lk::mk
