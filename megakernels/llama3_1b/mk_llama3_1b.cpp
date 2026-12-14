// Host side of the Llama-3.2-1B decode megakernel (mk_llama3_1b.metal; docs/megakernels/llama3-1b-iphone-plan.md).
//
// Ops (python/lokinfer/megakernels/__init__.py):
//   llama3_1b_layers_mk_gpu(ids i64[1], pos i64[1], kv f16[16, 2, P, 512] (inout), embed f16[V, 2048],
//                           inv_freq f32[32], norm_g f16[2048], 16 x (ln1.g, qkv.wt, o.wt, ln2.g, gateup.wt, down.wt);
//                           eps) -> f16[1, 2048]: the final normalized row (the graph's certified head follows)
//   llama3_1b_step_mk_gpu(the same operands, then the certified head's codes i32[V, 384], scales f16[V, 32], norms
//                           f32[V, 2]; eps) -> i64[1]: the next token, the head inside the megakernel (K6 v12, head.h)
//   llama3_1b_layers_mk_debug_gpu(same operands; eps, layers, stop_layer, stop_phase) -> f16[15360]: the scratch (h |
//                           qkv | attention out | mlp) after one phase (tests compare it with the graph kernels)
#include <Metal/Metal.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../../src/runtime/gpu_internal.h"
#include "../common/mk_pipeline.h"
#include "lokinfer/runtime/kernel.h"
#include "lokinfer/runtime/tune_rule.h"

namespace lk::mk {
namespace {

constexpr uint32_t kThreads = 256;  // one unit of the graph kernels per threadgroup (bodies.h)
constexpr uint32_t kFallbackGroups = 1;
constexpr uint32_t kLayers = 16, kPerLayer = 6, kFixed = 6;  // operands: ids, pos, kv, embed, inv_freq, norm_g
constexpr uint32_t kOperands = kFixed + kLayers * kPerLayer;  // + out
constexpr uint32_t kHeadOperands = 3;                          // codes, scales, norms (llama3_1b_step_mk_gpu)
constexpr uint32_t kAddrSlots = 8 + kLayers * kPerLayer + kHeadOperands;  // MK_A_* (mk_llama3_1b.metal)
constexpr uint32_t kScratchHalves = 15360 + 2048,  // + the residual's second buffer (MK_S_H2)
                   kPartFloats = 32 * 32 * 68;
constexpr uint32_t kHeadVMax = 131072, kHeadK = 4096, kHeadWords = 3 * kHeadVMax + kHeadK + 1024 + 64;  // head.h MK_HS_*

struct Params {  // MkL1bParams
  uint32_t layers, stopLayer, stopPhase, spinLimit;
  float eps;
  uint32_t cap, vocab, trMinKeys, kpsSteps, kpsMax[4], kpsVal[4];
  float scale, twoPiHi, twoPiLo;
  uint32_t phaseBegin, phaseEnd;
  uint32_t preload;
  uint32_t fixedSplits;
  uint32_t skipMask;
  uint32_t head;
};
constexpr uint32_t kSyncWords = 64, kSyncTimeouts = 16;  // MK_SYNC_TIMEOUTS (mk_llama3_1b.metal) = kMkSlots
constexpr uint32_t kPhaseEmbed = 6;

struct State {
  rt::GpuContext* gpu;
  PersistentPipeline pp;
  MTL::Buffer *sync, *scratch, *part, *hs;  // hs: the head's scratch (step op only; else nullptr)
  Params p;
  uint32_t phasesPerDispatch;
  mutable uint32_t timeoutsSeen = 0;
};

bool attrInt(const Op& op, const char* name, int64_t* v) {
  for (const NamedAttr& a : op.attrs)
    if (a.name == name)
      if (auto* i = std::get_if<int64_t>(&a.attr.value)) return *v = *i, true;
  return false;
}
bool attrFloat(const Op& op, const char* name, double* v) {
  for (const NamedAttr& a : op.attrs)
    if (a.name == name)
      if (auto* f = std::get_if<double>(&a.attr.value)) return *v = *f, true;
  return false;
}

Status prepare(rt::PrepareCtx& pc, const Op& op, void** state, bool debug, bool head = false) {
  const std::string variant = rt::kernelSetting(pc, "mk.variant", "");
  if (!variant.empty() && variant != "noattn" && variant != "plain" && variant != "minimal" &&
      !(variant.size() >= 3 && variant.size() <= 4 && variant[0] == 'p'))
    return Status::error("llama3_1b megakernel: unknown mk.variant " + variant);
  auto pp = persistentPipeline(pc, variant.empty() ? "mk_llama3_1b" : "mk_llama3_1b_" + variant, kThreads, kFallbackGroups);
  if (!pp) return pp.status();
  Params p{};
  double eps = 1e-5;
  if (!attrFloat(op, "eps", &eps)) return Status::error("llama3_1b megakernel: missing eps");
  p.eps = static_cast<float>(eps);
  int64_t layers = kLayers, stopLayer = -1, stopPhase = 0;
  if (debug && (!attrInt(op, "layers", &layers) || !attrInt(op, "stop_layer", &stopLayer) ||
                !attrInt(op, "stop_phase", &stopPhase)))
    return Status::error("llama3_1b_layers_mk_debug_gpu: needs layers, stop_layer, stop_phase");
  p.layers = static_cast<uint32_t>(layers);
  p.stopLayer = stopLayer < 0 ? 0xffffffffu : static_cast<uint32_t>(stopLayer);
  p.stopPhase = static_cast<uint32_t>(stopPhase);
  p.spinLimit = static_cast<uint32_t>(std::strtoul(rt::kernelSetting(pc, "mk.spin", "4194304").c_str(), nullptr, 10));
  // Default: the whole step in one dispatch (96 phases) on a GPU with persistent support. Without it (the Mac's
  // one-group fallback: one threadgroup runs every row) a whole step in one dispatch can hit the OS GPU watchdog under
  // load, so the fallback defaults to one layer (6 phases) per dispatch.
  const char* ppdDefault = pp->recommended ? "96" : "6";
  const uint32_t ppd = static_cast<uint32_t>(std::strtoul(rt::kernelSetting(pc, "mk.phases_per_dispatch", ppdDefault).c_str(), nullptr, 10));
  if (ppd == 0) return Status::error("llama3_1b megakernel: mk.phases_per_dispatch must be >= 1");
  p.skipMask = static_cast<uint32_t>(std::strtoul(rt::kernelSetting(pc, "mk.skip_phases", "0").c_str(), nullptr, 10));
  p.scale = 1.0f / std::sqrt(64.0f);
  const double twoPi = 2.0 * M_PI;
  p.twoPiHi = static_cast<float>(twoPi);
  p.twoPiLo = static_cast<float>(twoPi - double(p.twoPiHi));
  // the decode attention's rules, from the same settings as attention_rope_kv_opt (kernels/gpu/f16_gpu.cpp)
  p.trMinKeys = uint32_t(std::strtoul(rt::kernelSetting(pc, "f16.attn_decode_tr", "0").c_str(), nullptr, 10));
  if (rt::kernelSetting(pc, "f16.attn_decode_nsg", "8") != "8" || rt::kernelSetting(pc, "f16.attn_decode_full_gqa", "1") == "0" ||
      rt::kernelSetting(pc, "f16.attn_decode_short_keys", "0") != "0" || rt::kernelSetting(pc, "f16.attn_decode_un", "4") != "4")
    return Status::error("llama3_1b megakernel: v0 implements the decode attention at nsg 8, full GQA, UN 4, no short-key "
                         "path (the iPhone settings)");
  auto rule = rt::parseTuneRule(rt::kernelSetting(pc, "f16.attn_keys_per_split", "0"));
  if (!rule) return rule.status();
  if (rule->steps.size() > 3) return Status::error("llama3_1b megakernel: f16.attn_keys_per_split has > 4 steps");
  for (const auto& [bound, choice] : rule->steps) {
    p.kpsMax[p.kpsSteps] = static_cast<uint32_t>(bound);
    p.kpsVal[p.kpsSteps++] = uint32_t(std::strtoul(choice.c_str(), nullptr, 10));
  }
  p.kpsVal[p.kpsSteps++] = uint32_t(std::strtoul((rule->constant() ? rule->pick(0) : rule->otherwise).c_str(), nullptr, 10));
  // K6 v2 (2026-12-13, iPhone A/B): 3 splits beat the graph's rule (12 at C = 1536, 17 at 8320) in the persistent grid:
  // 20.77 vs 21.62 ms at C = 1536, 22.84 vs 23.64 at 8320, = at 128 (each unit's fixed cost: RoPE, staging, 3 barriers,
  // partials); 2 splits: 8320 23.40, 4: every context slower
  p.fixedSplits = static_cast<uint32_t>(std::strtoul(rt::kernelSetting(pc, "mk.attn_splits", "3").c_str(), nullptr, 10));
  if (p.fixedSplits > 32) return Status::error("llama3_1b megakernel: mk.attn_splits > 32");
  p.preload = static_cast<uint32_t>(std::strtoul(rt::kernelSetting(pc, "mk.preload", "3186").c_str(), nullptr, 10));
  rt::GpuContext& g = *pc.gpu;
  MTL::Buffer* sync = newZeroedBuffer(g, kSyncWords * 4);
  MTL::Buffer* scratch = newZeroedBuffer(g, kScratchHalves * 2);
  MTL::Buffer* part = newZeroedBuffer(g, kPartFloats * 4);
  p.head = head ? (rt::kernelSetting(pc, "mk.head", "1") == "2" ? 2u : 1u) : 0u;  // 2: forced all-rows rescore
  MTL::Buffer* hs = head ? newZeroedBuffer(g, size_t(kHeadWords) * 4) : nullptr;
  if (!sync || !scratch || !part || (head && !hs)) return Status::error("llama3_1b megakernel: scratch allocation failed");
  *state = new State{pc.gpu, *pp, sync, scratch, part, hs, p, ppd};
  return Status::ok();
}
Status prepareStep(rt::PrepareCtx& pc, const Op& op, void** state) { return prepare(pc, op, state, false); }
Status prepareDebug(rt::PrepareCtx& pc, const Op& op, void** state) { return prepare(pc, op, state, true); }
Status prepareHead(rt::PrepareCtx& pc, const Op& op, void** state) { return prepare(pc, op, state, false, true); }

void destroy(void* s) {
  auto* st = static_cast<State*>(s);
  releaseBuffer(st->gpu, st->sync);
  releaseBuffer(st->gpu, st->scratch);
  releaseBuffer(st->gpu, st->part);
  if (st->hs) releaseBuffer(st->gpu, st->hs);
  delete st;
}

uint64_t addrOf(const rt::KernelArgs& a, uint32_t i) {
  return static_cast<MTL::Buffer*>(a.bufs[i].mtlBuffer)->gpuAddress() + a.bufs[i].offset;
}

// ints: the operands' and the result's dims in order: ids(1), pos(1), kv(16, 2, P, 512), embed(V, D), ...
void run(rt::ExecCtx& ctx, const rt::KernelArgs& a) {
  const auto* st = static_cast<const State*>(a.state);
  const uint32_t nIn = kOperands + (st->p.head ? kHeadOperands : 0);
  if (a.numPtrs != nIn + 1) {
    ctx.error = "llama3_1b megakernel: wrong operand count";
    return;
  }
  Params p = st->p;
  p.cap = static_cast<uint32_t>(a.ints[4]);    // kv dims at ints[2..5]: 16, 2, P, 512
  p.vocab = static_cast<uint32_t>(a.ints[6]);  // embed (V, D)
  if (p.head) {
    // operand dims: ids 1, pos 1, kv 4, embed 2, inv_freq 1, norm_g 1, 96 layer weights, then codes 2, scales 2, norms 2
    if (p.vocab > kHeadVMax || a.ints[7] != 2048) {
      ctx.error = "llama3_1b_step_mk_gpu: needs D = 2048 and V <= 131072";
      return;
    }
  }
  std::vector<uint64_t> addr(kAddrSlots, 0);
  addr[0] = addrOf(a, 0);  // ids
  addr[1] = addrOf(a, 1);  // pos
  addr[2] = addrOf(a, 2);  // kv
  addr[3] = addrOf(a, 3);  // embed
  addr[4] = addrOf(a, 4);  // inv_freq
  addr[5] = addrOf(a, 5);  // norm_g
  addr[6] = addrOf(a, nIn);  // out
  for (uint32_t i = 0; i < kLayers * kPerLayer; ++i) addr[8 + i] = addrOf(a, kFixed + i);
  if (p.head)
    for (uint32_t i = 0; i < kHeadOperands; ++i) addr[8 + kLayers * kPerLayer + i] = addrOf(a, kOperands + i);
  // A barrier timeout of an earlier call (the kernel counts them in the sync buffer; that call's outputs are garbage)
  const uint32_t timeouts = static_cast<const uint32_t*>(st->sync->contents())[kSyncTimeouts];
  if (timeouts != st->timeoutsSeen) {
    st->timeoutsSeen = timeouts;
    std::fprintf(stderr, "llama3_1b megakernel: %u grid barrier timeouts so far\n", timeouts);
    ctx.error = "llama3_1b megakernel: a grid barrier timed out in an earlier call: its outputs are invalid";
    return;
  }
  rt::GpuContext& g = *ctx.gpu;
  // Guard: the address table is params data, which a record / replay (gpu.replay, off by default) would freeze at the
  // recorded call's ids / pos / kv / out addresses (and cap), and a replay runs the persistent pipeline from an
  // indirect command buffer it isn't built for.
  g.disableReplay("megakernel: operand addresses in a params block");
  // The step as several persistent dispatches of mk.phases_per_dispatch phases (flat index layer * 6 + phase).
  // Default 96 = the whole step in one dispatch (K6 v10). History: 2026-12-13 one dispatch of 3+ layers (~0.4 s then)
  // was killed by iOS as a GPU timeout, and shorter dispatches ran faster; both were the A20's cost of a coherent(device)
  // store in the phase loop (~0.63 us x n^2 per dispatch of n phases). With plain stores the empty step is flat in n and
  // one dispatch is the fastest (normed C = 128: 17.87-17.94 vs 18.00 ms at 6). The first dispatch also runs the
  // embedding, the last one the final RMSNorm; a debug stop ends the list at its phase.
  const uint32_t last = p.stopPhase == kPhaseEmbed ? 0
                        : p.stopLayer == 0xffffffffu ? p.layers * 6
                                                     : std::min(p.layers * 6, p.stopLayer * 6 + p.stopPhase + 1);
  uint32_t b = 0;
  do {
    const uint32_t e = std::min(last, b + st->phasesPerDispatch);
    Params q = p;
    q.phaseBegin = b;
    q.phaseEnd = e;
    g.beginDispatch();
    g.bindParams(0, addr.data(), addr.size() * sizeof(uint64_t));
    g.bind(1, st->sync, 0);
    g.bind(2, st->scratch, 0);
    g.bind(3, st->part, 0);
    g.bindParams(4, &q, sizeof q);
    g.bind(5, st->hs ? st->hs : st->part, 0);  // unused without the head
    g.dispatchThreadgroups(st->pp.pso, st->pp.groups, 1, 1, st->pp.threads, 1, 1);
    b = e;
  } while (b < last);
}

[[maybe_unused]] const bool registered = [] {
  rt::registerKernel({"llama3_1b_layers_mk_gpu", rt::Device::Gpu, prepareStep, run, destroy});
  rt::registerKernel({"llama3_1b_layers_mk_debug_gpu", rt::Device::Gpu, prepareDebug, run, destroy});
  rt::registerKernel({"llama3_1b_step_mk_gpu", rt::Device::Gpu, prepareHead, run, destroy});
  return true;
}();

}  // namespace
}  // namespace lk::mk
