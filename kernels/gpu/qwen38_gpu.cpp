// Qwen3.8 27B basic GPU kernels: dispatch of kernels/gpu/qwen38_basic.metal (the UD-Q5_K_M GGUF port,
// docs/impl-notes/qwen38-27b-port-plan.md Q38.7). Python ops: python/lokinfer/ops/f16_gpu.py ("Qwen3.8" section).
// KernelArgs.ints: the operands' dims in order (inputs, outputs, scratch), then the int attributes in name order.
#include <Metal/Metal.hpp>

#include <algorithm>
#include <cstdint>
#include <string>

#include "../../src/runtime/gpu_internal.h"
#include "lokinfer/runtime/kernel.h"

namespace lk::rt {

namespace {

struct PsoState {
  MTL::ComputePipelineState* pso;
};

template <const char* Function>
Status preparePso(PrepareCtx& pc, const Op&, void** state) {
  MTL::ComputePipelineState* pso = pc.gpu->pipeline(Function);
  if (!pso) return Status::error(std::string("missing GPU kernel function ") + Function);
  *state = new PsoState{pso};
  return Status::ok();
}
void destroyPso(void* s) { delete static_cast<PsoState*>(s); }
MTL::ComputePipelineState* psoOf(const KernelArgs& a) { return static_cast<const PsoState*>(a.state)->pso; }
void bindArg(GpuContext& g, uint32_t slot, const KernelArgs& a, uint32_t i) {
  g.bind(slot, static_cast<MTL::Buffer*>(a.bufs[i].mtlBuffer), a.bufs[i].offset);
}
uint32_t u32(int64_t v) { return static_cast<uint32_t>(v); }
int64_t readI64(const KernelArgs& a, uint32_t i) { return static_cast<const int64_t*>(a.ptrs[i])[0]; }

// rmsnorm_q38: ptrs x, g, out. ints x(R, C), g(W), out(R, C); floats eps. Groups = R * C / W.
void runRmsNormQ38(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const uint32_t w = u32(a.ints[2]);
  struct {
    uint32_t rows, cols;
    float eps;
  } p{u32(a.ints[0] * a.ints[1] / w), w, static_cast<float>(a.floats[0])};
  if (p.rows == 0) return;
  const uint32_t threads = std::min<uint32_t>(256, std::max<uint32_t>(32, (w + 31) / 32 * 32));
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  g.bindParams(3, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), p.rows, 1, 1, threads, 1, 1);
}

// dequant_q5k: ptrs q, h, meta, out. ints q(N, K / 2) 0-1, h 2-3, meta 4-5, out 6-7, transpose 8.
void runDequantQ5k(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t n = a.ints[0], k = 2 * a.ints[1];
  if (n == 0 || k == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t p[3] = {u32(n), u32(k), a.ints[8] != 0 ? 1u : 0u};
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bindParams(4, p, sizeof p);
  g.dispatch(psoOf(a), uint64_t(k), uint64_t(n), 1, 256, 1, 1);
}

// dequant_iq4: ptrs q, s, out. ints q(N, K / 2) 0-1, s 2-3, out 4-5, transpose 6.
void runDequantIq4(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t n = a.ints[0], k = 2 * a.ints[1];
  if (n == 0 || k == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t p[3] = {u32(n), u32(k), a.ints[6] != 0 ? 1u : 0u};
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  g.bindParams(3, p, sizeof p);
  g.dispatch(psoOf(a), uint64_t(k), uint64_t(n), 1, 256, 1, 1);
}

// gdn_conv: ptrs x, w, st, pos, y. ints x(T, C) 0-1, w(C, 4) 2-3, st(3, C) 4-5, pos 6, y 7-8.
void runGdnConv(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], c = a.ints[1];
  if (t == 0 || c == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t p[3] = {u32(t), u32(c), readI64(a, 3) == 0 ? 1u : 0u};
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  bindArg(g, 3, a, 4);
  g.bindParams(4, p, sizeof p);
  g.dispatch(psoOf(a), uint64_t(c), 1, 1, 256, 1, 1);
}

// gdn_rec_opt: q38.gdn_rec "v3_NSG" (default v3_4: lk_q38_gdn_prep + lk_q38_gdn_rec_v3_NSG) or "basic"; gdn_rec = the
// basic kernel
struct GdnRecState {
  MTL::ComputePipelineState* pso = nullptr;
  MTL::ComputePipelineState* prep = nullptr;  // null: the basic kernel
  uint32_t nsg = 0;
};
Status prepareGdnRecImpl(PrepareCtx& pc, void** state, bool opt) {
  auto* s = new GdnRecState;
  const std::string var = opt ? kernelSetting(pc, "q38.gdn_rec", "v3_4") : "basic";
  std::string name = "lk_q38_gdn_rec";
  if (var != "basic") {
    if (var.rfind("v3_", 0) != 0) {
      delete s;
      return Status::error("q38.gdn_rec: v3_1 | v3_2 | v3_4 | basic, got " + var);
    }
    s->nsg = uint32_t(std::stoul(var.substr(3)));
    name = "lk_q38_gdn_rec_" + var;
    s->prep = pc.gpu->pipeline("lk_q38_gdn_prep");
  }
  if (!(s->pso = pc.gpu->pipeline(name)) || (var != "basic" && !s->prep)) {
    delete s;
    return Status::error("missing " + name + " / lk_q38_gdn_prep");
  }
  *state = s;
  return Status::ok();
}
Status prepareGdnRec(PrepareCtx& pc, const Op&, void** state) { return prepareGdnRecImpl(pc, state, true); }
Status prepareGdnRecBasic(PrepareCtx& pc, const Op&, void** state) { return prepareGdnRecImpl(pc, state, false); }
void destroyGdnRec(void* s) { delete static_cast<GdnRecState*>(s); }

// gdn_rec_opt: ptrs y, b, a, ssm_a, dt, st, pos, out, scratch. ints y(T, W) 0-1, b 2-3, a 4-5, ssm_a 6, dt 7, st 8-9,
// pos 10, out 11-12, scratch(T, 2 HK + 2 HV) 13-14, hk 15.
void runGdnRecOpt(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], hv = a.ints[3], hk = a.ints[15];
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const auto* st = static_cast<const GdnRecState*>(a.state);
  const uint32_t p[4] = {u32(t), u32(hk), u32(hv), readI64(a, 6) == 0 ? 1u : 0u};
  if (!st->prep) {  // q38.gdn_rec basic
    g.beginDispatch();
    for (uint32_t i = 0; i < 6; ++i) bindArg(g, i, a, i);
    bindArg(g, 6, a, 7);
    g.bindParams(7, p, sizeof p);
    g.dispatchThreadgroups(st->pso, 128 / 4, u32(hv), 1, 128, 1, 1);
  } else {
    const uint64_t scB = uint64_t(t) * uint64_t(2 * hk) * 4;  // scratch: sc f32[T, 2 HK] then g f32[T, 2 HV]
    const BufRef& sb = a.bufs[8];
    g.beginDispatch();
    for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
    g.bind(5, static_cast<MTL::Buffer*>(sb.mtlBuffer), sb.offset);
    g.bind(6, static_cast<MTL::Buffer*>(sb.mtlBuffer), sb.offset + scB);
    g.bindParams(7, p, 3 * sizeof(uint32_t));
    g.dispatchThreadgroups(st->prep, u32(t), u32(2 * hk + 1), 1, 32, 1, 1);
    g.setNextBarrier(true);
    g.beginDispatch();
    bindArg(g, 0, a, 0);
    g.bind(1, static_cast<MTL::Buffer*>(sb.mtlBuffer), sb.offset);
    g.bind(2, static_cast<MTL::Buffer*>(sb.mtlBuffer), sb.offset + scB);
    bindArg(g, 3, a, 5);
    bindArg(g, 4, a, 7);
    g.bindParams(5, p, sizeof p);
    g.dispatchThreadgroups(st->pso, 128 / (8 * st->nsg), u32(hv), 1, st->nsg * 32, 1, 1);
  }
  g.addWork(8.0 * 128 * 128 * double(hv) * double(t));
}

// gdn_rec: ptrs y, b, a, ssm_a, dt, st, pos, out. ints y(T, W) 0-1, b(T, HV) 2-3, a 4-5, ssm_a 6, dt 7, st 8-9, pos 10,
// out 11-12, hk 13.
void runGdnRec(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], hv = a.ints[3];
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t p[4] = {u32(t), u32(a.ints[13]), u32(hv), readI64(a, 6) == 0 ? 1u : 0u};
  g.beginDispatch();
  for (uint32_t i = 0; i < 6; ++i) bindArg(g, i, a, i);
  bindArg(g, 6, a, 7);
  g.bindParams(7, p, sizeof p);
  g.dispatchThreadgroups(static_cast<const GdnRecState*>(a.state)->pso, 128 / 4, u32(hv), 1, 128, 1, 1);
  g.addWork(8.0 * 128 * 128 * double(hv) * double(t));
}

// gdn_gated_norm: ptrs o, z, w, out. ints o(R, C) 0-1, z 2-3, w 4, out 5-6; floats eps.
void runGdnGatedNorm(ExecCtx& ctx, const KernelArgs& a) {
  const uint32_t groups = u32(a.ints[0] * a.ints[1] / 128);
  if (groups == 0) return;
  GpuContext& g = *ctx.gpu;
  struct {
    uint32_t groups;
    float eps;
  } p{groups, static_cast<float>(a.floats[0])};
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bindParams(4, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), (groups + 7) / 8, 1, 1, 256, 1, 1);
}

// sigmoid_mul: ptrs x, g, out. ints x(R, C), g, out.
void runSigmoidMul(ExecCtx& ctx, const KernelArgs& a) {
  const uint32_t n = u32(a.ints[0] * a.ints[1]);
  if (n == 0) return;
  GpuContext& g = *ctx.gpu;
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  g.bindParams(3, &n, sizeof n);
  g.dispatch(psoOf(a), n, 1, 1, 256, 1, 1);
}

constexpr char kRmsNormQ38[] = "lk_q38_rmsnorm";
constexpr char kDequantQ5k[] = "lk_q38_dequant_q5k";
constexpr char kDequantIq4[] = "lk_q38_dequant_iq4";
constexpr char kGdnConv[] = "lk_q38_gdn_conv";
constexpr char kGdnGatedNorm[] = "lk_q38_gated_norm";
constexpr char kSigmoidMul[] = "lk_q38_sigmoid_mul";

}  // namespace

void registerGpuQwen38Kernels() {
  registerKernel({"rmsnorm_q38_f16_gpu", Device::Gpu, preparePso<kRmsNormQ38>, runRmsNormQ38, destroyPso});
  registerKernel({"dequant_q5k_f16_gpu", Device::Gpu, preparePso<kDequantQ5k>, runDequantQ5k, destroyPso});
  registerKernel({"dequant_iq4_f16_gpu", Device::Gpu, preparePso<kDequantIq4>, runDequantIq4, destroyPso});
  registerKernel({"gdn_conv_f16_gpu", Device::Gpu, preparePso<kGdnConv>, runGdnConv, destroyPso});
  registerKernel({"gdn_rec_f16_gpu", Device::Gpu, prepareGdnRecBasic, runGdnRec, destroyGdnRec});
  registerKernel({"gdn_rec_opt_f16_gpu", Device::Gpu, prepareGdnRec, runGdnRecOpt, destroyGdnRec});
  registerKernel({"gdn_gated_norm_f16_gpu", Device::Gpu, preparePso<kGdnGatedNorm>, runGdnGatedNorm, destroyPso});
  registerKernel({"sigmoid_mul_f16_gpu", Device::Gpu, preparePso<kSigmoidMul>, runSigmoidMul, destroyPso});
}

}  // namespace lk::rt
