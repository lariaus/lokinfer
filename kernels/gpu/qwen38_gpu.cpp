// Qwen3.8 27B basic GPU kernels: dispatch of kernels/gpu/qwen38_basic.metal (the UD-Q5_K_M GGUF port,
// docs/impl-notes/qwen38-27b-port-plan.md Q38.7). Python ops: python/lokinfer/ops/f16_gpu.py ("Qwen3.8" section).
// KernelArgs.ints: the operands' dims in order (inputs, outputs, scratch), then the int attributes in name order.
#include <Metal/Metal.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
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

// rmsnorm_q38 / rmsnorm_rope_q38 pipelines. q38.rmsnorm (2026-12-18): basic = lk_q38_rmsnorm (one threadgroup of up
// to 256 threads per group, scalar loads); opt (default) = lk_q38_rmsnorm_r<V> for layer widths (x in registers, V
// half4 per thread, W / (4 V) threads; q38.rmsnorm_v, default 4) and lk_q38_rmsnorm_h256 (one simdgroup per 256-wide
// head group); other widths keep the basic kernel.
struct RmsQ38State {
  MTL::ComputePipelineState *basic = nullptr, *rv[3] = {}, *h256 = nullptr, *ropeH256 = nullptr;
  bool opt = true;
  uint32_t v = 4;
};
Status prepareRmsQ38(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new RmsQ38State;
  *state = s;
  s->basic = pc.gpu->pipeline("lk_q38_rmsnorm");
  s->opt = kernelSetting(pc, "q38.rmsnorm", "opt") == "opt";
  s->v = u32(std::atoi(kernelSetting(pc, "q38.rmsnorm_v", "4").c_str()));
  if (s->v != 1 && s->v != 2 && s->v != 4) return Status::error("q38.rmsnorm_v: 1, 2 or 4");
  const char* rv[3] = {"lk_q38_rmsnorm_r1", "lk_q38_rmsnorm_r2", "lk_q38_rmsnorm_r4"};
  for (int i = 0; i < 3; ++i) s->rv[i] = pc.gpu->pipeline(rv[i]);
  s->h256 = pc.gpu->pipeline("lk_q38_rmsnorm_h256");
  s->ropeH256 = pc.gpu->pipeline("lk_q38_rmsnorm_rope_h256");
  if (!s->basic || !s->rv[0] || !s->rv[1] || !s->rv[2] || !s->h256 || !s->ropeH256)
    return Status::error("rmsnorm_q38: missing GPU kernels");
  return Status::ok();
}
void destroyRmsQ38(void* s) { delete static_cast<RmsQ38State*>(s); }

struct RmsQ38Params {
  uint32_t groups, cols;
  float eps;
  uint32_t heads;
  float hi, lo;
};

// rmsnorm_q38: ptrs x, g, out. ints x(R, C), g(W), out(R, C); floats eps. Groups = R * C / W.
void runRmsNormQ38(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const auto& s = *static_cast<const RmsQ38State*>(a.state);
  const uint32_t w = u32(a.ints[2]);
  RmsQ38Params p{u32(a.ints[0] * a.ints[1] / w), w, static_cast<float>(a.floats[0]), 1u, 0.f, 0.f};
  if (p.groups == 0) return;
  if (s.opt && w == 256) {  // one simdgroup per head group, 8 per threadgroup
    g.beginDispatch();
    bindArg(g, 0, a, 0);
    bindArg(g, 1, a, 1);
    bindArg(g, 2, a, 0);  // pos / inv: unused by the norm-only variant
    bindArg(g, 3, a, 1);
    bindArg(g, 4, a, 2);
    g.bindParams(5, &p, sizeof p);
    g.dispatchThreadgroups(s.h256, (p.groups + 7) / 8, 1, 1, 256, 1, 1);
    return;
  }
  const uint32_t vt = w / (4 * s.v);
  if (s.opt && w % (4 * s.v) == 0 && vt % 32 == 0 && vt <= 1024) {
    const int vi = s.v == 4 ? 2 : s.v == 2 ? 1 : 0;
    g.beginDispatch();
    for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
    g.bindParams(3, &p, sizeof p);
    g.dispatchThreadgroups(s.rv[vi], p.groups, 1, 1, vt, 1, 1);
    return;
  }
  const uint32_t threads = std::min<uint32_t>(256, std::max<uint32_t>(32, (w + 31) / 32 * 32));
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  g.bindParams(3, &p, sizeof p);  // the basic kernel reads the first three fields
  g.dispatchThreadgroups(s.basic, p.groups, 1, 1, threads, 1, 1);
}

// rmsnorm_rope_q38 (2026-12-18, the opt graph's q / k path): rope_tab(rmsnorm_q38(x, g), pos, inv) in one dispatch.
// ptrs x, g, pos, inv, out. ints x(T, C) 0-1, g(W = 256) 2, pos(1) 3, inv(128) 4, out(T, C) 5-6; floats eps.
void runRmsRopeQ38(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const auto& s = *static_cast<const RmsQ38State*>(a.state);
  if (a.ints[2] != 256 || a.ints[4] != 128 || a.ints[1] % 256 != 0) {
    ctx.error = "rmsnorm_rope_q38_f16_gpu: needs g f32[256], inv f32[128], x f16[T, H * 256]";
    return;
  }
  if (readI64(a, 2) < 0) {
    ctx.error = "rmsnorm_rope_q38_f16_gpu: negative position";
    return;
  }
  const double twoPi = 2.0 * M_PI;
  RmsQ38Params p{u32(a.ints[0] * a.ints[1] / 256), 256u, static_cast<float>(a.floats[0]), u32(a.ints[1] / 256),
                 static_cast<float>(twoPi), 0.f};
  p.lo = static_cast<float>(twoPi - double(p.hi));
  if (p.groups == 0) return;
  g.beginDispatch();
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  g.bindParams(5, &p, sizeof p);
  g.dispatchThreadgroups(s.ropeH256, (p.groups + 7) / 8, 1, 1, 256, 1, 1);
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

// gdn_conv: ptrs x, w, st, pos, y. ints x(T, LDX) 0-1, w(C, 4) 2-3, st(3, C) 4-5, pos 6, y 7-8. LDX >= C: x may be a
// wider packed projection whose first C columns are the conv input.
void runGdnConv(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], c = a.ints[2];
  if (t == 0 || c == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t p[4] = {u32(t), u32(c), readI64(a, 3) == 0 ? 1u : 0u, u32(a.ints[1])};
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
    const uint32_t pp[4] = {u32(t), u32(hk), u32(hv), u32(hv)};
    g.bindParams(7, pp, sizeof pp);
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

// gdn_core_opt: ptrs x, cw, cs, b, a, ssm_a, dt, ss, z, nw, pos, out, scratch. ints x(T, C) 0-1, cw 2-3, cs 4-5, b(T, HV)
// 6-7, a 8-9, ssm_a 10, dt 11, ss 12-13, z 14-15, nw 16, pos 17, out 18-19, scratch 20-21, hk 22; floats eps.
// Packed (2026-12-18): b and a f16[T, 2 HV] (the model passes one [b | a] projection as both): beta = b's columns
// [0, HV), alpha = a's columns [HV, 2 HV) (a bound HV halves in, row stride 2 HV).
// scratch: y f16[T, C] | o f32[T, HV 128] | sc f32[T, 2 HK] | g f32[T, 2 HV], packed (the op's T x (C / 2 + HV 128 +
// 2 HK + 2 HV) words).
struct GdnCoreState {
  MTL::ComputePipelineState *conv = nullptr, *prep = nullptr, *rec = nullptr,
                            *norm = nullptr, *decR = nullptr, *convRing = nullptr;
  uint32_t nsg = 4;
  bool ring = true;  // q38.gdn_dec ring (default): a 4-row conv state (cs f16[4, C]) is the ring; T = 1 = lk_q38_gdn_dec_r
};
void destroyGdnCore(void* s) { delete static_cast<GdnCoreState*>(s); }
Status prepareGdnCore(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new GdnCoreState;
  const std::string var = kernelSetting(pc, "q38.gdn_rec", "v3_4");
  s->ring = kernelSetting(pc, "q38.gdn_dec", "ring") == "ring";
  s->decR = pc.gpu->pipeline("lk_q38_gdn_dec_r");
  s->convRing = pc.gpu->pipeline("lk_q38_gdn_conv_ring");
  s->nsg = var.rfind("v3_", 0) == 0 ? uint32_t(std::stoul(var.substr(3))) : 4;
  s->conv = pc.gpu->pipeline("lk_q38_gdn_conv");
  s->prep = pc.gpu->pipeline("lk_q38_gdn_prep");
  s->rec = pc.gpu->pipeline("lk_q38_gdn_rec_v3_" + std::to_string(s->nsg));
  s->norm = pc.gpu->pipeline("lk_q38_gated_norm");
  if (!s->conv || !s->prep || !s->rec || !s->norm || !s->decR || !s->convRing) {
    delete s;
    return Status::error("gdn_core_opt: missing pipelines (q38.gdn_rec must be v3_1 / v3_2 / v3_4)");
  }
  *state = s;
  return Status::ok();
}
void runGdnCoreOpt(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], c = a.ints[1], hv = a.ints[10], hk = a.ints[22], bs = a.ints[7];
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const auto& st = *static_cast<const GdnCoreState*>(a.state);
  const uint64_t aSkip = bs == 2 * hv ? uint64_t(hv) * 2 : 0;  // packed: alpha = columns [HV, 2 HV) of a
  const uint32_t fresh = readI64(a, 10) == 0 ? 1u : 0u;
  const float eps = static_cast<float>(a.floats[0]);
  const BufRef& sb = a.bufs[12];
  auto* sbuf = static_cast<MTL::Buffer*>(sb.mtlBuffer);
  // parts in words: y T C / 2, o T HV 128, sc T 2 HK, g T 2 HV (C, HV 128 multiples of 128 words: sc starts aligned)
  const uint64_t oOff = sb.offset + uint64_t(t) * uint64_t(c) * 2, scOff = oOff + uint64_t(t) * uint64_t(hv) * 512,
                 gOff = scOff + uint64_t(t) * uint64_t(2 * hk) * 4;
  auto bindB = [&](uint32_t slot, uint32_t i) {
    g.bind(slot, static_cast<MTL::Buffer*>(a.bufs[i].mtlBuffer), a.bufs[i].offset + (i == 4 ? aSkip : 0));
  };
  const bool ring = st.ring && a.ints[4] == 4;  // the ring needs cs f16[4, C]; 3 rows = the linear state
  const int64_t pos = readI64(a, 10);
  if (t == 1 && ring) {
    struct {
      uint32_t hk, hv;
      int32_t pos;
      float eps;
    } p{u32(hk), u32(hv), int32_t(pos), eps};
    g.beginDispatch();
    for (uint32_t i = 0; i < 7; ++i) bindB(i, i);  // x cw cs b a ssm_a dt
    bindB(7, 7);                                    // ss
    bindB(8, 8);                                    // z
    bindB(9, 9);                                    // nw
    bindB(10, 11);                                  // out
    g.bindParams(11, &p, sizeof p);
    g.dispatchThreadgroups(st.decR, u32(hv), 1, 1, 512, 1, 1);
    return;
  }
  {  // conv
    // ring: {t, c, pos}; lk_q38_gdn_conv: {t, c, fresh, ldx = c}
    const uint32_t p[4] = {u32(t), u32(c), ring ? uint32_t(int32_t(pos)) : fresh, u32(c)};
    g.beginDispatch();
    bindB(0, 0);
    bindB(1, 1);
    bindB(2, 2);
    g.bind(3, sbuf, sb.offset);
    g.bindParams(4, p, sizeof p);
    g.dispatch(ring ? st.convRing : st.conv, uint64_t(c), 1, 1, 256, 1, 1);
  }
  g.setNextBarrier(true);
  const uint32_t pr[4] = {u32(t), u32(hk), u32(hv), fresh}, pp[4] = {u32(t), u32(hk), u32(hv), u32(bs)};
  g.beginDispatch();  // prep
  g.bind(0, sbuf, sb.offset);
  for (uint32_t i = 1; i < 5; ++i) bindB(i, i + 2);  // b 3, a 4, ssm_a 5, dt 6
  g.bind(5, sbuf, scOff);
  g.bind(6, sbuf, gOff);
  g.bindParams(7, pp, sizeof pp);
  g.dispatchThreadgroups(st.prep, u32(t), u32(2 * hk + 1), 1, 32, 1, 1);
  g.setNextBarrier(true);
  g.beginDispatch();  // the scan
  g.bind(0, sbuf, sb.offset);
  g.bind(1, sbuf, scOff);
  g.bind(2, sbuf, gOff);
  bindB(3, 7);
  g.bind(4, sbuf, oOff);
  g.bindParams(5, pr, sizeof pr);
  g.dispatchThreadgroups(st.rec, 128 / (8 * st.nsg), u32(hv), 1, st.nsg * 32, 1, 1);
  g.setNextBarrier(true);
  struct {
    uint32_t groups;
    float eps;
  } pn{u32(t * hv), eps};
  g.beginDispatch();  // gated norm
  g.bind(0, sbuf, oOff);
  bindB(1, 8);
  bindB(2, 9);
  bindB(3, 11);
  g.bindParams(4, &pn, sizeof pn);
  g.dispatchThreadgroups(st.norm, (pn.groups + 7) / 8, 1, 1, 256, 1, 1);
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

// sigmoid_mul: ptrs x, g, out. ints x(R, C), g, out. q38.sigmoid_mul_v 4 / 8: 4 or 8 halves per thread
// (lk_q38_sigmoid_mul4 / 8) when n % v == 0 and the buffers are 8-byte aligned; 1 = one element per thread.
struct SigMulState {
  MTL::ComputePipelineState* basic;
  MTL::ComputePipelineState* vec[2];
  uint32_t v;
};
Status prepareSigMul(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new SigMulState;
  *state = s;
  s->basic = pc.gpu->pipeline("lk_q38_sigmoid_mul");
  s->vec[0] = pc.gpu->pipeline("lk_q38_sigmoid_mul4");
  s->vec[1] = pc.gpu->pipeline("lk_q38_sigmoid_mul8");
  s->v = u32(std::atoi(kernelSetting(pc, "q38.sigmoid_mul_v", "1").c_str()));
  if (s->v != 1 && s->v != 4 && s->v != 8) return Status::error("q38.sigmoid_mul_v: 1, 4 or 8");
  if (!s->basic || !s->vec[0] || !s->vec[1]) return Status::error("sigmoid_mul: missing GPU kernels");
  return Status::ok();
}
void destroySigMul(void* s) { delete static_cast<SigMulState*>(s); }
void runSigmoidMul(ExecCtx& ctx, const KernelArgs& a) {
  const auto& s = *static_cast<const SigMulState*>(a.state);
  const uint32_t n = u32(a.ints[0] * a.ints[1]);
  if (n == 0) return;
  GpuContext& g = *ctx.gpu;
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  g.bindParams(3, &n, sizeof n);
  // From 2^20 elements only: below that (<= 128 rows of 6144) one element per thread wins (more threadgroups for
  // a launch-bound op; 2026-12-18 race: 1 row 5.7 vs 8.8 us, 128 rows 16.4 vs 18.4), above it v 8 (512 rows 68 vs 72).
  bool vec = s.v > 1 && n % s.v == 0 && n >= (1u << 20);
  for (uint32_t i = 0; i < 3 && vec; ++i) vec = a.bufs[i].offset % 8 == 0;
  if (vec)
    g.dispatch(s.vec[s.v == 8], n / s.v, 1, 1, 256, 1, 1);
  else
    g.dispatch(s.basic, n, 1, 1, 256, 1, 1);
}

constexpr char kDequantQ5k[] = "lk_q38_dequant_q5k";
constexpr char kDequantIq4[] = "lk_q38_dequant_iq4";
constexpr char kGdnConv[] = "lk_q38_gdn_conv";
constexpr char kGdnGatedNorm[] = "lk_q38_gated_norm";

}  // namespace

void registerGpuQwen38Kernels() {
  registerKernel({"rmsnorm_q38_f16_gpu", Device::Gpu, prepareRmsQ38, runRmsNormQ38, destroyRmsQ38});
  registerKernel({"rmsnorm_rope_q38_f16_gpu", Device::Gpu, prepareRmsQ38, runRmsRopeQ38, destroyRmsQ38});
  registerKernel({"dequant_q5k_f16_gpu", Device::Gpu, preparePso<kDequantQ5k>, runDequantQ5k, destroyPso});
  registerKernel({"dequant_iq4_f16_gpu", Device::Gpu, preparePso<kDequantIq4>, runDequantIq4, destroyPso});
  registerKernel({"gdn_conv_f16_gpu", Device::Gpu, preparePso<kGdnConv>, runGdnConv, destroyPso});
  registerKernel({"gdn_rec_f16_gpu", Device::Gpu, prepareGdnRecBasic, runGdnRec, destroyGdnRec});
  registerKernel({"gdn_rec_opt_f16_gpu", Device::Gpu, prepareGdnRec, runGdnRecOpt, destroyGdnRec});
  registerKernel({"gdn_core_opt_f16_gpu", Device::Gpu, prepareGdnCore, runGdnCoreOpt, destroyGdnCore});
  registerKernel({"gdn_gated_norm_f16_gpu", Device::Gpu, preparePso<kGdnGatedNorm>, runGdnGatedNorm, destroyPso});
  registerKernel({"sigmoid_mul_f16_gpu", Device::Gpu, prepareSigMul, runSigmoidMul, destroySigMul});
}

}  // namespace lk::rt
