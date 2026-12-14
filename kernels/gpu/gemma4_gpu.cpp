// Gemma 4 basic GPU kernels: dispatch of kernels/gpu/gemma4_basic.metal (the 31B QAT Q4_0 GGUF port,
// docs/impl-notes/gemma4-31b-port-plan.md G4.7). Python ops: python/lokinfer/ops/f16_gpu.py ("Gemma 4" section).
// KernelArgs.ints: the operands' dims in order (inputs, outputs, scratch), then the int attributes in name order.
#include <Metal/Metal.hpp>

#include <algorithm>
#include <cmath>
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

struct EltParams {
  uint32_t n;
  float s;
};

// dequant_q40: ptrs q, scales, out. ints q(N, K / 2), scales(N, K / 32), out(.., ..), transpose.
void runDequantQ40(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t n = a.ints[0], k = 2 * a.ints[1], g = a.ints[3];
  if (k % 32 != 0 || g * 32 != k) {
    ctx.error = "dequant_q40_f16_gpu: K must be 32 * blocks";
    return;
  }
  if (n == 0 || k == 0) return;
  GpuContext& gc = *ctx.gpu;
  const uint32_t p[3] = {u32(n), u32(k), a.ints[6] != 0 ? 1u : 0u};
  gc.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(gc, i, a, i);
  gc.bindParams(3, p, sizeof p);
  gc.dispatch(psoOf(a), uint64_t(k), uint64_t(n), 1, 256, 1, 1);
}

// embedding_q40_scaled: ptrs ids, q, scales, out. ints ids(T), q(V, D / 2), scales(V, D / 32), out(T, D); floats s.
void runEmbeddingQ40(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], v = a.ints[1], d = 2 * a.ints[2];
  if (t == 0) return;
  if (d % 32 != 0 || a.ints[4] * 32 != d) {
    ctx.error = "embedding_q40_scaled_f16_gpu: D must be 32 * blocks";
    return;
  }
  GpuContext& g = *ctx.gpu;
  const struct {
    uint32_t t, d, v;
    float s;
  } p{u32(t), u32(d), u32(v), static_cast<float>(a.floats[0])};
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bindParams(4, &p, sizeof p);
  g.dispatch(psoOf(a), uint64_t(d), uint64_t(t), 1, 256, 1, 1);
}

// qkv_norm_rope_kv_g4: ptrs qkv, qg, kg, inv, pos, kc, vc, out. ints qkv(T, C), qg(hd), kg(hd), inv(hd / 2), pos(1),
// kc(P, W), vc(P, W), out(T, Cq), kv_heads, q_heads; floats eps. has_v from the widths (C = Cq + W or Cq + 2 W).
void runQkvNormRopeKvG4(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], c = a.ints[1], hd = a.ints[2], cap = a.ints[6], w = a.ints[7];
  const int64_t kvh = a.ints[12], qh = a.ints[13], ring = a.ints[14], pos = readI64(a, 4);
  if (pos < 0 || (ring ? t > cap : pos + t > cap)) {
    ctx.error = "qkv_norm_rope_kv_g4_f16_gpu: pos + T exceeds the cache";
    return;
  }
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const double twoPi = 2.0 * M_PI;
  struct {
    uint32_t t, qHeads, kvHeads, hd, hasV, cap;
    float eps, hi, lo;
    uint32_t zero, ring;
  } p{u32(t), u32(qh), u32(kvh), u32(hd), c == qh * hd + 2 * w ? 1u : 0u, u32(cap), static_cast<float>(a.floats[0]),
      static_cast<float>(twoPi), 0.f, 0u, ring ? 1u : 0u};
  p.lo = static_cast<float>(twoPi - double(p.hi));
  g.beginDispatch();
  for (uint32_t i = 0; i < 8; ++i) bindArg(g, i, a, i);
  g.bindParams(8, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), u32(t), 1, 1, 256, 1, 1);
}

// attention_g4_dec (the opt graph): ptrs q, kc, vc, pos, out, part. ints q(T, Hq hd) 0-1, kc(cap, W) 2-3, vc 4-5,
// pos 6, out 7-8, part 9, kv_heads 10, q_heads 11, ring 12, window 13; floats scale. Rows in blocks of kG4DecRows
// (the partials scratch holds one block): per block lk_g4_attn_decode over (kv heads, splits, rows) + the combine.
// partials scratch: kG4ScratchSlots (row, split) pairs per q head (the op's scratch: 16 x 32)
constexpr int64_t kG4DecRows = 16, kG4MaxSplits = 256, kG4ScratchSlots = 512;
// decode variants (runtime setting g4.dec_var "V256,V512"): kernel + simdgroups per threadgroup (G / GS x KS)
constexpr int kG4DecVars = 7;
struct G4DecVar {
  const char* name;
  uint32_t nsg;
};
constexpr G4DecVar kG4DecVar[2][kG4DecVars] = {
    {{"lk_g4_attn_decode_hd256_g2_ks1_u4", 2}, {"lk_g4_attn_decode_hd256_g2_ks2_u4", 4},
     {"lk_g4_attn_decode_hd256_g2_ks4_u4", 8}, {"lk_g4_attn_decode_hd256_g2_ks4_u8", 8},
     {"lk_g4_attn_decode_hd256_g2_ks1_u4_gs2", 1}, {"lk_g4_attn_decode_hd256_g2_ks2_u4_gs2", 2},
     {"lk_g4_attn_decode_hd256_g2_ks4_u4_gs2", 4}},
    {{"lk_g4_attn_decode_hd512_g8_ks1_u4", 8}, {"lk_g4_attn_decode_hd512_g8_ks1_u2", 8},
     {"lk_g4_attn_decode_hd512_g8_ks1_u8", 8}, {"lk_g4_attn_decode_hd512_g8_ks1_u4_gs2", 4},
     {"lk_g4_attn_decode_hd512_g8_ks1_u2_gs2", 4}, {"lk_g4_attn_decode_hd512_g8_ks1_u8_gs2", 4},
     {"lk_g4_attn_decode_hd512_g8_ks1_u2_gs4", 2}}};
struct G4DecState {
  MTL::ComputePipelineState* dec[2][kG4DecVars] = {};  // [hd 256 / 512][variant]
  MTL::ComputePipelineState* comb[2] = {};
  MTL::ComputePipelineState* pf[2] = {};  // flash prefill hd 256 (bk 32) / 512 (bk 16)
  int64_t splitKeys[2] = {128, 128}, var[2] = {1, 0}, pfMin = 8;  // runtime settings g4.dec_split_keys / g4.dec_var / g4.pf_min_rows
};
Status prepareG4Dec(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new G4DecState;
  for (int i = 0; i < 2; ++i)
    for (int v = 0; v < kG4DecVars; ++v) s->dec[i][v] = pc.gpu->pipeline(kG4DecVar[i][v].name);
  s->comb[0] = pc.gpu->pipeline("lk_g4_attn_combine_hd256");
  s->comb[1] = pc.gpu->pipeline("lk_g4_attn_combine_hd512");
  {
    // "K" or "K256,K512": keys per split of the decode kernel (splits <= kG4MaxSplits)
    const std::string sk = kernelSetting(pc, "g4.dec_split_keys", "128");
    const auto comma = sk.find(',');
    s->splitKeys[0] = std::max<int64_t>(8, std::stoll(sk.substr(0, comma)));
    s->splitKeys[1] = comma == std::string::npos ? s->splitKeys[0] : std::max<int64_t>(8, std::stoll(sk.substr(comma + 1)));
    const std::string dv = kernelSetting(pc, "g4.dec_var", "1,0");
    const auto c2 = dv.find(',');
    s->var[0] = std::clamp<int64_t>(std::stoll(dv.substr(0, c2)), 0, kG4DecVars - 1);
    s->var[1] = c2 == std::string::npos ? 0 : std::clamp<int64_t>(std::stoll(dv.substr(c2 + 1)), 0, kG4DecVars - 1);
    s->pfMin = std::max<int64_t>(1, std::stoll(kernelSetting(pc, "g4.pf_min_rows", "8")));
  }
  s->pf[0] = pc.gpu->pipeline("lk_g4_attn_pf_hd256_g2_bk32");
  s->pf[1] = pc.gpu->pipeline("lk_g4_attn_pf_hd512_g8_bk16");
  if (!s->pf[0] || !s->pf[1]) {
    delete s;
    return Status::error("missing lk_g4_attn_pf pipelines");
  }
  for (int i = 0; i < 2; ++i)
    for (int v = 0; v < kG4DecVars; ++v)
      if (!s->dec[i][v] || !s->comb[i]) {
        delete s;
        return Status::error("missing lk_g4_attn_decode / combine pipelines");
      }
  *state = s;
  return Status::ok();
}
void destroyG4Dec(void* s) { delete static_cast<G4DecState*>(s); }
void runAttentionG4Dec(ExecCtx& ctx, const KernelArgs& a) {
  const auto& st = *static_cast<const G4DecState*>(a.state);
  const int64_t t = a.ints[0], cap = a.ints[2], w = a.ints[3], pos = readI64(a, 3);
  const int64_t kvh = a.ints[10], qh = a.ints[11], ring = a.ints[12], window = a.ints[13];
  const int64_t hd = w / kvh;
  if (hd != 256 && hd != 512) {
    ctx.error = "attention_g4_dec_f16_gpu: head dim 256 (G 2) or 512 (G 8)";
    return;
  }
  if (qh / kvh != (hd == 256 ? 2 : 8)) {
    ctx.error = "attention_g4_dec_f16_gpu: q_heads / kv_heads must be 2 (hd 256) or 8 (hd 512)";
    return;
  }
  // ring: rows pos .. pos + T - 1 are all written before the attention reads: the oldest key still needed
  // (pos - window + 1) must not be overwritten, so window + T - 1 <= cap unless nothing wraps (pos + T <= cap)
  if (pos < 0 || (ring ? (window <= 0 || (window + t - 1 > cap && pos + t > cap)) : pos + t > cap)) {
    ctx.error = "attention_g4_dec_f16_gpu: pos + T exceeds the cache (ring: window + T - 1 > cap)";
    return;
  }
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const int hi = hd == 512 ? 1 : 0;
  // prefill chunks: the flash kernel (one threadgroup = 32 matrix rows = G heads x 32 / G rows of one kv head)
  const int64_t bk = hi ? 16 : 32;
  if (t >= st.pfMin && (!ring || cap % bk == 0)) {
    struct {
      uint32_t t, qHeads, kvHeads, cap, window, ring;
      float scale;
    } p{u32(t), u32(qh), u32(kvh), u32(cap), u32(window), ring ? 1u : 0u, static_cast<float>(a.floats[0])};
    const int64_t rr = 32 / (qh / kvh);
    g.beginDispatch();
    for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
    bindArg(g, 4, a, 4);
    g.bindParams(5, &p, sizeof p);
    g.dispatchThreadgroups(st.pf[hi], u32((t + rr - 1) / rr), u32(kvh), 1, u32(32 * 4 * (hd / 128)), 1, 1);
    return;
  }
  // variant (ks): 256: ks 2 (4 simdgroups); 512: ks 1 (8 simdgroups = the group)
  const int var = int(st.var[hi]);
  const uint32_t nsg = kG4DecVar[hi][var].nsg;
  // splits from the keys of the last row; rows per block so that rows x splits fits the partials scratch
  const int64_t nAll = window ? std::min<int64_t>(pos + t, window) : pos + t;
  const uint32_t splits = u32(std::clamp<int64_t>((nAll + st.splitKeys[hi] - 1) / st.splitKeys[hi], 1, kG4MaxSplits));
  const int64_t blk = std::clamp<int64_t>(kG4ScratchSlots / splits, 1, kG4DecRows);
  for (int64_t r0 = 0; r0 < t; r0 += blk) {
    const uint32_t rows = u32(std::min<int64_t>(blk, t - r0));
    struct {
      uint32_t t, qHeads, kvHeads, cap, window, ring, splits;
      float scale;
      uint32_t r0;
    } p{rows, u32(qh), u32(kvh), u32(cap), u32(window), ring ? 1u : 0u, splits, static_cast<float>(a.floats[0]), u32(r0)};
    const uint64_t qoff = uint64_t(r0) * uint64_t(qh * hd) * 2;
    g.beginDispatch();
    g.bind(0, static_cast<MTL::Buffer*>(a.bufs[0].mtlBuffer), a.bufs[0].offset + qoff);
    for (uint32_t i = 1; i < 4; ++i) bindArg(g, i, a, i);
    bindArg(g, 4, a, 5);
    g.bindParams(5, &p, sizeof p);
    g.dispatchThreadgroups(st.dec[hi][var], u32(kvh), splits, rows, nsg * 32, 1, 1);
    g.beginDispatch();  // reads the partials: barrier
    bindArg(g, 0, a, 5);
    g.bind(1, static_cast<MTL::Buffer*>(a.bufs[4].mtlBuffer), a.bufs[4].offset + qoff);
    g.bindParams(2, &p, sizeof p);
    g.dispatchThreadgroups(st.comb[hi], u32(qh), rows, 1, 32, 1, 1);
    if (r0 + blk < t) g.setNextBarrier(true);  // the next block overwrites the partials
  }
}

// gelu_tanh_mul: ptrs g, u, out. ints g(R, C), ...
void runGeluTanhMul(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  EltParams p{u32(a.ints[0] * a.ints[1]), 0.f};
  if (p.n == 0) return;
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  g.bindParams(3, &p, sizeof p);
  g.dispatch(psoOf(a), p.n, 1, 1, 256, 1, 1);
}

// scale / softcap: ptrs x, out. ints x(R, C), out(R, C); floats s (cap).
void runUnaryS(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  EltParams p{u32(a.ints[0] * a.ints[1]), static_cast<float>(a.floats[0])};
  if (p.n == 0) return;
  g.beginDispatch();
  for (uint32_t i = 0; i < 2; ++i) bindArg(g, i, a, i);
  g.bindParams(2, &p, sizeof p);
  g.dispatch(psoOf(a), p.n, 1, 1, 256, 1, 1);
}

// rmsnorm_g4: ptrs x, g, out. ints x(R, C), g(W), out(R, C); floats eps. Groups = R * C / W.
void runRmsNormG4(ExecCtx& ctx, const KernelArgs& a) {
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

// postnorm_add_g4: ptrs x, g, res, out. ints x(R, C), g(C), res(R, C), out(R, C); floats eps, s. The threadgroup
// size of runRmsNormG4 (the same sum of squares order: bit-identical to rmsnorm_g4 + add (+ scale)).
void runPostNormAddG4(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const uint32_t w = u32(a.ints[1]);
  const float s = static_cast<float>(a.floats[1]);
  struct {
    uint32_t rows, cols;
    float eps, s;
    uint32_t hasS, zero;
  } p{u32(a.ints[0]), w, static_cast<float>(a.floats[0]), s, s != 1.0f ? 1u : 0u, 0u};
  if (p.rows == 0) return;
  const uint32_t threads = std::min<uint32_t>(256, std::max<uint32_t>(32, (w + 31) / 32 * 32));
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bindParams(4, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), p.rows, 1, 1, threads, 1, 1);
}

// attention_g4: ptrs q, kc, vc, pos, out, st. ints q(T, Hq * hd) 0-1, kc(cap, Hkv * hd) 2-3, vc 4-5, pos 6, out 7-8,
// st 9-10, kv_heads 11, q_heads 12, window 13; floats scale.
void runAttentionG4(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], cap = a.ints[2], pos = readI64(a, 3);
  if (pos < 0 || pos + t > cap) {
    ctx.error = "attention_g4_f16_gpu: pos + T exceeds the cache";
    return;
  }
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t kvHeads = u32(a.ints[11]), qHeads = u32(a.ints[12]), hd = u32(a.ints[1]) / qHeads;
  const uint32_t window = u32(a.ints[13]);
  struct {
    uint32_t t, qHeads, kvHeads, hd, window, cap;
    float scale;
    uint32_t k0, k1, first, last;
  } p{u32(t), qHeads, kvHeads, hd, window, u32(cap), static_cast<float>(a.floats[0]), 0, 0, 0, 0};
  constexpr int64_t kKeys = 1024;  // key chunks (GPU timeouts: see lk_f16_attention_gqa)
  const int64_t keys = pos + t, kStart = window ? std::max<int64_t>(0, pos - int64_t(window) + 1) / kKeys * kKeys : 0;
  for (int64_t k0 = kStart; k0 < keys; k0 += kKeys) {
    const int64_t k1 = std::min(keys, k0 + kKeys);
    p.k0 = u32(k0);
    p.k1 = u32(k1);
    p.first = k0 == kStart;
    p.last = k1 == keys;
    g.beginDispatch();
    for (uint32_t i = 0; i < 6; ++i) bindArg(g, i, a, i);
    g.bindParams(6, &p, sizeof p);
    g.dispatchThreadgroups(psoOf(a), u32((t + 3) / 4), qHeads, 1, 128, 1, 1);
    g.addWork(4.0 * hd * qHeads * double(t) * double(k1 - k0));
  }
}

constexpr char kEmbQ40[] = "lk_g4_embedding_q40";
constexpr char kQkvRopeG4[] = "lk_g4_qkv_norm_rope_kv";
constexpr char kPostNormG4[] = "lk_g4_postnorm_add";
constexpr char kDequantQ40[] = "lk_g4_dequant_q40";
constexpr char kGeluTanhMul[] = "lk_g4_gelu_tanh_mul";
constexpr char kScale[] = "lk_g4_scale";
constexpr char kSoftcap[] = "lk_g4_softcap";
constexpr char kRmsNormG4[] = "lk_g4_rmsnorm";
constexpr char kAttentionG4[] = "lk_g4_attention";

}  // namespace

void registerGpuGemma4Kernels() {
  registerKernel({"dequant_q40_f16_gpu", Device::Gpu, preparePso<kDequantQ40>, runDequantQ40, destroyPso});
  registerKernel({"attention_g4_dec_f16_gpu", Device::Gpu, prepareG4Dec, runAttentionG4Dec, destroyG4Dec});
  registerKernel({"postnorm_add_g4_f16_gpu", Device::Gpu, preparePso<kPostNormG4>, runPostNormAddG4, destroyPso});
  registerKernel({"qkv_norm_rope_kv_g4_f16_gpu", Device::Gpu, preparePso<kQkvRopeG4>, runQkvNormRopeKvG4, destroyPso});
  registerKernel({"embedding_q40_scaled_f16_gpu", Device::Gpu, preparePso<kEmbQ40>, runEmbeddingQ40, destroyPso});
  registerKernel({"gelu_tanh_mul_f16_gpu", Device::Gpu, preparePso<kGeluTanhMul>, runGeluTanhMul, destroyPso});
  registerKernel({"scale_f16_gpu", Device::Gpu, preparePso<kScale>, runUnaryS, destroyPso});
  registerKernel({"softcap_f32_gpu", Device::Gpu, preparePso<kSoftcap>, runUnaryS, destroyPso});
  registerKernel({"rmsnorm_g4_f16_gpu", Device::Gpu, preparePso<kRmsNormG4>, runRmsNormG4, destroyPso});
  registerKernel({"attention_g4_f16_gpu", Device::Gpu, preparePso<kAttentionG4>, runAttentionG4, destroyPso});
}

}  // namespace lk::rt
