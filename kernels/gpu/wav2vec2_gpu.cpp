// wav2vec2 GPU kernels: dispatch of kernels/gpu/wav2vec2_basic.metal (the basic graph, W2V.7) and
// kernels/gpu/wav2vec2_opt.metal + the steel GEMM tiles of gemm_steel.metal (the optimized graph, W2V.10) for the
// wav2vec2-base-960h CTC port (docs/impl-notes/wav2vec2-port-plan.md). Python ops: python/lokinfer/ops/f16_gpu.py ("wav2vec2" section).
// KernelArgs.ints: the operands' dims in order (inputs, outputs, scratch), then the int attributes in name order.
#include <Metal/Metal.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>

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

// w2v_normalize: ptrs x, y. ints x(N), y(N); floats eps.
void runNormalize(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t n = a.ints[0];
  if (n == 0) return;
  GpuContext& g = *ctx.gpu;
  const struct {
    uint32_t n;
    float eps;
  } p{u32(n), static_cast<float>(a.floats[0])};
  g.beginDispatch();
  bindArg(g, 0, a, 0);
  bindArg(g, 1, a, 1);
  g.bindParams(2, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), 1, 1, 1, 1024, 1, 1);
}

// w2v_normalize_mt: ptrs x, y, scratch. ints x(N), y(N), scratch(512); floats eps. Three dispatches (partial sums,
// partial squared deviations, apply) over G = min(256, ceil(N / 2048)) threadgroups of 256 threads.
struct NormMtState {
  MTL::ComputePipelineState* pso[3];
};
Status prepareNormMt(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new NormMtState{};
  for (int i = 0; i < 3; ++i)
    if (!(s->pso[i] = pc.gpu->pipeline("lk_w2v_norm_mt" + std::to_string(i)))) {
      delete s;
      return Status::error("missing GPU kernel function lk_w2v_norm_mt" + std::to_string(i));
    }
  *state = s;
  return Status::ok();
}
void destroyNormMt(void* s) { delete static_cast<NormMtState*>(s); }
void runNormalizeMt(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t n = a.ints[0];
  if (n == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t groups = u32(std::min<int64_t>(256, (n + 2047) / 2048));
  const struct {
    uint32_t n, g;
    float eps;
  } p{u32(n), groups, static_cast<float>(a.floats[0])};
  const auto* st = static_cast<const NormMtState*>(a.state);
  for (int stage = 0; stage < 3; ++stage) {
    g.beginDispatch();
    for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
    g.bindParams(3, &p, sizeof p);
    g.dispatchThreadgroups(st->pso[stage], groups, 1, 1, 256, 1, 1);
  }
}

// w2v_conv1d: ptrs x, w, b, out. ints x(L, Ci) 0-1, w(Co, Cg, K) 2-4, b(Co) 5,
// out(Lo, Co) 6-7, then the attrs groups 8, pad 9, stride 10, trim 11.
void runConv(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t l = a.ints[0], ci = a.ints[1], co = a.ints[2], k = a.ints[4], lo = a.ints[6];
  const int64_t groups = a.ints[8], pad = a.ints[9], stride = a.ints[10];
  if (lo <= 0 || l == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t p[8] = {u32(l), u32(ci), u32(co), u32(k), u32(stride), u32(pad), u32(groups), u32(lo)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bindParams(4, p, sizeof p);
  g.dispatch(psoOf(a), uint64_t(co), uint64_t(lo), 1, 64, 4, 1);
  g.addWork(2.0 * double(co) * double(lo) * double(a.ints[3]) * double(k));  // the command-buffer work budget
}

// w2v_groupnorm_time: ptrs x, g, b, y. ints x(T, C), g(C), b(C), y(T, C); floats eps.
void runGroupNormTime(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], c = a.ints[1];
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const struct {
    uint32_t t, c;
    float eps;
  } p{u32(t), u32(c), static_cast<float>(a.floats[0])};
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bindParams(4, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), uint64_t(c), 1, 1, 256, 1, 1);
}

// w2v_ctc_head: ptrs h, w, b, logits, logp. ints h(T, K), w(K, V), b(V), logits(T, V), logp(T, V).
void runCtcHead(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], k = a.ints[1], v = a.ints[3];
  if (v > 32) {
    ctx.error = "w2v_ctc_head_f32_gpu: at most 32 classes";
    return;
  }
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t p[3] = {u32(t), u32(k), u32(v)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  g.bindParams(5, p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), uint64_t(t), 1, 1, 32, 1, 1);
}

// w2v_layernorm: ptrs x, g, b, y. ints x(T, C), g(C), b(C), y(T, C); floats eps.
void runLayerNorm(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], c = a.ints[1];
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const struct {
    uint32_t t, c;
    float eps;
  } p{u32(t), u32(c), static_cast<float>(a.floats[0])};
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bindParams(4, &p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), uint64_t(t), 1, 1, 256, 1, 1);
}

// w2v_gelu_f32: ptrs x, y. ints x(N...), y(N...) (any rank: the element count is the product of x's dims).
void runGelu(ExecCtx& ctx, const KernelArgs& a) {
  const size_t rank = a.numInts / 2;
  int64_t n = 1;
  for (size_t i = 0; i < rank; ++i) n *= a.ints[i];
  if (n == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t nn = u32(n);
  g.beginDispatch();
  bindArg(g, 0, a, 0);
  bindArg(g, 1, a, 1);
  g.bindParams(2, &nn, sizeof nn);
  g.dispatch(psoOf(a), uint64_t(n), 1, 1, 256, 1, 1);
}

// w2v_gemm_bias: ptrs x, w, b, out. ints x(M, K), w(K, N), b(N), out(M, N).
void runGemm(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t m = a.ints[0], k = a.ints[1], n = a.ints[3];
  if (m == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t p[3] = {u32(m), u32(k), u32(n)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bindParams(4, p, sizeof p);
  g.dispatch(psoOf(a), uint64_t(n), uint64_t(m), 1, 64, 4, 1);
  g.addWork(2.0 * double(m) * double(n) * double(k));
}

// w2v_attention (all f32): ptrs q, k, v, out. ints q(T, C), k(T, C), v(T, C), out(T, C), heads.
void runAttention(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], c = a.ints[1], heads = a.ints[8];
  const int64_t hd = c / heads;
  if (hd > 128 || hd * heads != c) {
    ctx.error = "w2v_attention_f32_gpu: head_dim must be <= 128 and divide C";
    return;
  }
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  struct {
    uint32_t t, heads, hd;
    float scale;
    uint32_t row0;
  } p{u32(t), u32(heads), u32(hd), 1.0f / std::sqrt(static_cast<float>(hd)), 0};
  // query rows in chunks, each its own dispatch charged to the work budget: one 30 s dispatch can trip the watchdog
  constexpr int64_t kRows = 256;
  for (int64_t r0 = 0; r0 < t; r0 += kRows) {
    const int64_t rows = std::min(kRows, t - r0);
    p.row0 = u32(r0);
    g.beginDispatch();
    for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
    g.bindParams(4, &p, sizeof p);
    g.dispatch(psoOf(a), uint64_t(rows), uint64_t(heads), 1, 64, 1, 1);
    g.addWork(4.0 * double(rows) * double(t) * double(c));
  }
}

// ---- optimized graph -------------------------------------------------------------------------------------------

// ---- the W2V GEMM family (wav2vec2_opt.metal lk_w2v_gemm_*) ----
struct LkW2vGemmParams {
  int M, N, K, lda, ldb, ldd, ldr, tiles_n, tiles_m, swizzle_log, k_iters;
  uint32_t has_bias, act, has_res;
};
struct W2vTile {
  const char* name;
  int bm, bn, bk, threads;
};
// the tile set (lk_w2v_gemm_h_<name>, and its shifted-last-tile twin <name>_sh)
// the per-shape picks only (raced and deleted 2026-12-20: 64x64x32, 64x32x16, 64x32x32, 32x32x16, 16x32x16; W2V.12:
// 48x48x32 / 48x48x24 lost 10-37 % at 10-30 s: scalar fragment loads give 3x3 fragments no reuse win)
constexpr W2vTile kW2vTiles[] = {{"64x64x16_2x2", 64, 64, 16, 128}, {"32x64x16_2x2", 32, 64, 16, 128},
                                 {"32x32x32_2x2", 32, 32, 32, 128}, {"16x32x32_1x2", 16, 32, 32, 64},
                                 {"32x64x32_2x2", 32, 64, 32, 128}};
constexpr int kW2vNumTiles = int(sizeof kW2vTiles / sizeof kW2vTiles[0]);
int w2vTile(std::string_view name) {
  for (int i = 0; i < kW2vNumTiles; ++i)
    if (name == kW2vTiles[i].name) return i;
  return -1;
}
// prepare state: every tile's pipelines + the forced choice (runtime setting w2v.gemm = "TILE[:swzS]", for racing
// candidates per shape; empty = the per-shape table in w2vPick)
struct W2vGemmState {
  MTL::ComputePipelineState* pso[kW2vNumTiles];
  MTL::ComputePipelineState* sh[kW2vNumTiles];
  MTL::ComputePipelineState* pso_ah[kW2vNumTiles];  // A staged f16 (w2v.gemm_a16)
  MTL::ComputePipelineState* sh_ah[kW2vNumTiles];
  uint32_t a16 = 0;  // bit per GEMM kind (w2vKind) whose A is staged f16
  int forced = -1, forcedSwz = 0;
  bool shift = true;  // w2v.gemm_shift
};
// half_out: the f16-output twins (w2v_gemm_f16o_gpu: the qkv projection feeding the f16 attention)
Status prepareW2vGemmImpl(PrepareCtx& pc, void** state, bool half_out) {
  auto* s = new W2vGemmState{};
  for (int i = 0; i < kW2vNumTiles; ++i) {
    const std::string f = std::string("lk_w2v_gemm_h_") + kW2vTiles[i].name + (half_out ? "_ho" : "");
    if (!(s->pso[i] = pc.gpu->pipeline(f)) || !(s->sh[i] = pc.gpu->pipeline(f + "_sh")) ||
        !(s->pso_ah[i] = pc.gpu->pipeline(f + "_ah")) || !(s->sh_ah[i] = pc.gpu->pipeline(f + "_ah_sh"))) {
      delete s;
      return Status::error("missing GPU kernel function " + f + "[_sh]");
    }
  }
  s->shift = kernelSetting(pc, "w2v.gemm_shift", "1") != "0";
  // w2v.gemm_a16 (W2V.12): the GEMM kinds whose A tile is staged f16 (half x half MMAs, f32 accumulation): a comma
  // list of qkv, out, fc1, fc2, fp, conv, or "all"; empty = none
  {
    const std::string v = kernelSetting(pc, "w2v.gemm_a16", "");
    static const char* kKinds[] = {"qkv", "out", "fc1", "fc2", "fp", "conv"};
    size_t b = 0;
    while (b <= v.size() && !v.empty()) {
      const size_t e = std::min(v.find(',', b), v.size());
      const std::string k = v.substr(b, e - b);
      bool ok = k == "all" || k == "1";
      if (ok) s->a16 = 0x3f;
      for (int i = 0; i < 6; ++i)
        if (k == kKinds[i]) s->a16 |= 1u << i, ok = true;
      if (!ok && k != "0" && !k.empty()) {
        delete s;
        return Status::error("w2v.gemm_a16: unknown GEMM kind '" + k + "' (qkv, out, fc1, fc2, fp, conv, all)");
      }
      b = e + 1;
    }
  }
  if (std::string v = kernelSetting(pc, "w2v.gemm"); !v.empty()) {
    const auto c = v.find(":swz");
    s->forced = w2vTile(std::string_view(v).substr(0, c));
    if (s->forced < 0) {
      delete s;
      return Status::error("w2v.gemm: unknown tile '" + v + "'");
    }
    if (c != std::string::npos) s->forcedSwz = std::atoi(v.c_str() + c + 4);
  }
  *state = s;
  return Status::ok();
}
Status prepareW2vGemm(PrepareCtx& pc, const Op&, void** state) { return prepareW2vGemmImpl(pc, state, false); }
Status prepareW2vGemmF16o(PrepareCtx& pc, const Op&, void** state) { return prepareW2vGemmImpl(pc, state, true); }
void destroyW2vGemm(void* s) { delete static_cast<W2vGemmState*>(s); }

// the GEMM kind of a shape (bit of W2vGemmState::a16): 0 qkv, 1 out, 2 fc1, 3 fc2, 4 fp, 5 conv
int w2vKind(int N, int K) {
  if (N == 2304) return 0;
  if (N == 3072) return 2;
  if (N == 512) return 5;
  if (N == 768 && K == 3072) return 3;
  if (N == 768 && K == 512) return 4;
  return 1;
}

// the per-shape choice (tile index, swizzle log), from the W2V.11 tile races (bench/external/ab_gpu_time.py ARMS,
// GPU time vs the reference, shifted last tile on; frames M = 49 / 249 / 499 / 999 / 1499 for 1 / 5 / 10 / 20 / 30 s):
// small M wants small tiles (more threadgroups on 38 cores), large M 32x64x16 or 32x32x32 (64x64 tiles leave a
// ragged last wave); the conv stack's M (3199..95999 rows, N 512) as fe raced.
std::pair<int, int> w2vPick(int M, int N, int K) {
  const char* t = "32x32x32_2x2";
  if (N == 768 && M < 128) {
    t = "16x32x32_1x2";  // fc2 / out / fp at 1 s: 24 x 4 threadgroups of 16 rows
  } else if (N == 3072) {  // fc1 (W2V.12 16:57: 32x64x32 at 10 / 20 / 30 s 0.876 / 0.918 / 0.928 vs 0.903 / 0.957 / 0.950)
    t = M < 384 ? "32x32x32_2x2" : "32x64x32_2x2";
  } else if (N == 2304) {  // qkv (W2V.12: 32x64x32 0.742 / 0.940 / 0.934 vs 0.784 / 0.964 / 0.960)
    t = M < 384 ? "32x32x32_2x2" : "32x64x32_2x2";
  } else if (N == 768 && K == 3072) {  // fc2 (W2V.12: 32x64x32 at 20 / 30 s 0.906 / 0.912 vs 0.967 / 0.945; 10 s no win)
    t = M < 384 ? "32x32x32_2x2" : M < 768 ? "32x64x16_2x2" : "32x64x32_2x2";
  } else if (N == 768 && K == 512) {  // fp
    t = M < 384 ? "32x32x32_2x2" : M < 1280 ? "32x64x16_2x2" : "32x32x32_2x2";
  } else if (N == 768) {  // out (K 768)
    t = M < 384 ? "32x32x32_2x2" : M < 768 ? "32x64x16_2x2" : "32x32x32_2x2";
  } else if (N == 512) {  // conv1-6 (K 1536 / 1024): 64x64x16 only at the 20 / 30 s conv1-2 sizes (race 14:27; at 10 s
    // conv1 M 15999 it cost fe 0.86 -> 0.96, 14:48)
    t = M < 8192 ? "32x32x32_2x2" : M < 24000 ? "32x64x16_2x2" : "64x64x16_2x2";
  }
  return {w2vTile(t), 0};
}

struct BufAt {
  MTL::Buffer* buf;
  uint64_t off;
};
BufAt at(const KernelArgs& a, uint32_t i, uint64_t bytes = 0) {
  return {static_cast<MTL::Buffer*>(a.bufs[i].mtlBuffer), a.bufs[i].offset + bytes};
}

// D[M, N] (row stride ldd) = A (row stride lda, K columns) @ B[K, N] (+ bias) then exact GELU (act 1) or + R[M, N]
void w2vGemm(GpuContext& g, const W2vGemmState& st, BufAt A, BufAt B, const BufAt* bias, const BufAt* R, BufAt D,
             int M, int N, int K, int lda, int ldd, uint32_t act) {
  if (M <= 0 || N <= 0) return;
  // a forced tile whose BK does not divide K (the kernel needs K % BK == 0) falls back to the per-shape pick
  auto [ti, swz] = st.forced >= 0 && K % kW2vTiles[st.forced].bk == 0
                       ? std::pair<int, int>{st.forced, st.forcedSwz} : w2vPick(M, N, K);
  const W2vTile& t = kW2vTiles[ti];
  const int tn = (N + t.bn - 1) / t.bn, tm = (M + t.bm - 1) / t.bm;
  if ((1 << swz) > tm) swz = 0;
  // shifted last row tile: every tile full (needs M >= BM, N % BN == 0, K % BK == 0, D distinct from R)
  const bool sh = st.shift && M >= t.bm && N % t.bn == 0 && K % t.bk == 0 &&
                  !(R && R->buf == D.buf && R->off == D.off);
  LkW2vGemmParams p{M, N, K, lda, N, ldd, N, tn, tm, swz, K / t.bk, bias ? 1u : 0u, act, R ? 1u : 0u};
  g.beginDispatch();
  g.bind(0, A.buf, A.off);
  g.bind(1, B.buf, B.off);
  g.bind(2, bias ? bias->buf : D.buf, bias ? bias->off : D.off);
  g.bind(3, D.buf, D.off);
  g.bind(4, R ? R->buf : D.buf, R ? R->off : D.off);
  g.bindParams(5, &p, sizeof p);
  const int sw = 1 << swz;
  const bool ah = (st.a16 >> w2vKind(N, K)) & 1u;
  g.dispatchThreadgroups(sh ? (ah ? st.sh_ah[ti] : st.sh[ti]) : (ah ? st.pso_ah[ti] : st.pso[ti]), uint64_t(tn) * sw, uint64_t((tm + sw - 1) / sw), 1,
                         uint64_t(t.threads), 1, 1);
  g.addWork(2.0 * M * N * double(K));
}

// w2v_gemm: ptrs a, b, bias, [res], out. ints a(M, K) 0-1, b(K, N) 2-3, bias(N) 4, [res(M, N) 5-6], out(M, N), act.
void runW2vGemm(ExecCtx& ctx, const KernelArgs& a) {
  const bool res = a.numPtrs == 5;
  const int64_t M = a.ints[0], K = a.ints[1], N = a.ints[3];
  const uint32_t act = uint32_t(a.ints[a.numInts - 1]);
  const BufAt bias = at(a, 2), r = at(a, 3);
  w2vGemm(*ctx.gpu, *static_cast<const W2vGemmState*>(a.state), at(a, 0), at(a, 1), &bias, res ? &r : nullptr,
          at(a, res ? 4 : 3), int(M), int(N), int(K), int(K), int(N), act);
}

// conv0 stats state: the generic kernel + the K 10 / stride 5 specialization (wav2vec2's conv0, W2V.12)
struct Conv0State {
  MTL::ComputePipelineState* generic;
  MTL::ComputePipelineState* k10s5;
};
Status prepareConv0Stats(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new Conv0State{pc.gpu->pipeline("lk_w2v_conv0_stats"), pc.gpu->pipeline("lk_w2v_conv0_stats_k10s5")};
  if (!s->generic || !s->k10s5) {
    delete s;
    return Status::error("missing GPU kernel function lk_w2v_conv0_stats[_k10s5]");
  }
  *state = s;
  return Status::ok();
}
void destroyConv0Stats(void* s) { delete static_cast<Conv0State*>(s); }

// w2v_conv0_stats: ptrs x, w, y, stats. ints x(N) 0, w(C, K) 1-2, y(L0, C) 3-4, stats(chunks, C, 2) 5-7, stride 8.
void runConv0Stats(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t c = a.ints[1], k = a.ints[2], l0 = a.ints[3], chunks = a.ints[5], stride = a.ints[8];
  if (c > 1024 || k > 16 || stride > 8) {
    ctx.error = "w2v_conv0_stats_f32_gpu: C <= 1024, K <= 16, stride <= 8";
    return;
  }
  if (l0 <= 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t p[5] = {u32(a.ints[0]), u32(l0), u32(c), u32(k), u32(stride)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bindParams(4, p, sizeof p);
  const auto* st = static_cast<const Conv0State*>(a.state);
  g.dispatchThreadgroups(k == 10 && stride == 5 ? st->k10s5 : st->generic, uint64_t(chunks), 1, 1,
                         uint64_t((c + 31) / 32 * 32), 1, 1);
  g.addWork(2.0 * double(l0) * double(c) * double(k));
}

// w2v_gn_affine: ptrs y (unread: its rows = L0), stats, g, b, affine. ints y(L0, C) 0-1, stats 2-4, g 5, b 6,
// affine(3, C) 7-8; floats eps.
void runGnMerge(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t l0 = a.ints[0], c = a.ints[1], chunks = a.ints[2];
  GpuContext& g = *ctx.gpu;
  const struct {
    uint32_t l0, c, chunks;
    float eps;
  } p{u32(l0), u32(c), u32(chunks), static_cast<float>(a.floats[0])};
  g.beginDispatch();
  for (uint32_t i = 1; i < 5; ++i) bindArg(g, i - 1, a, i);
  g.bindParams(4, &p, sizeof p);
  g.dispatch(psoOf(a), uint64_t(c), 1, 1, 256, 1, 1);
}

// w2v_gn_gelu: ptrs y, affine, out. ints y(L0, C) 0-1, affine 2-3, out 4-5.
void runGnGelu(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t rows = a.ints[0], c = a.ints[1];
  if (c % 4) {
    ctx.error = "w2v_gn_gelu_f32_gpu: C % 4 != 0";
    return;
  }
  if (rows == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t p[2] = {u32(rows), u32(c)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  g.bindParams(3, p, sizeof p);
  g.dispatch(psoOf(a), uint64_t(rows * c / 4), 1, 1, 256, 1, 1);
}

// w2v_conv_gemm (gelu_erf(conv1d) of a time-major input, stride s, kernel k, no bias, as one GEMM with lda = s Ci):
// ptrs x, w, out. ints x(L, Ci) 0-1, w(k Ci, Co) 2-3, out(Lo, Co) 4-5, k 6, stride 7.
void runConvGemm(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t ci = a.ints[1], co = a.ints[3], lo = a.ints[4], k = a.ints[6], stride = a.ints[7];
  w2vGemm(*ctx.gpu, *static_cast<const W2vGemmState*>(a.state), at(a, 0), at(a, 1), nullptr, nullptr, at(a, 2),
          int(lo), int(co), int(k * ci), int(stride * ci), int(co), 1);
}

// w2v_group_pad: ptrs x, xg. ints x(T, C) 0-1, xg(G, T + 2 pad, C / G) 2-4, groups 5, pad 6.
void runGroupPad(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], c = a.ints[1], groups = a.ints[5], pad = a.ints[6];
  GpuContext& g = *ctx.gpu;
  const uint32_t p[4] = {u32(t), u32(c), u32(groups), u32(pad)};
  g.beginDispatch();
  bindArg(g, 0, a, 0);
  bindArg(g, 1, a, 1);
  g.bindParams(2, p, sizeof p);
  g.dispatch(psoOf(a), uint64_t(a.ints[2] * a.ints[3] * a.ints[4]), 1, 1, 256, 1, 1);
}

// w2v_flash_attn: ptrs qkv, out. ints qkv(T, 3D) 0-1, out(T, D) 2-3, heads 4.
// Variant lk_w2v_fa_r<R>_s<NS>_k<BK>_t<KT> per shape (runtime setting w2v.attn forces one, for races).
struct FaVariant {
  const char* name;
  int bq, threads;
};
constexpr FaVariant kFaVariants[] = {{"s8_k32_t1", 64, 256}, {"s4_k16_t1", 32, 128}};
constexpr int kFaN = int(sizeof kFaVariants / sizeof kFaVariants[0]);
int faVariant(std::string_view name) {
  for (int i = 0; i < kFaN; ++i)
    if (name == kFaVariants[i].name) return i;
  return -1;
}
struct FaState {
  MTL::ComputePipelineState* pso[kFaN];
  int forced = -1;
};
Status prepareFa(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new FaState{};
  for (int i = 0; i < kFaN; ++i)
    if (const std::string fn = std::string("lk_w2v_fah_") + kFaVariants[i].name;
        !(s->pso[i] = pc.gpu->pipeline(fn))) {
      delete s;
      return Status::error("missing GPU kernel function " + fn);
    }
  if (std::string v = kernelSetting(pc, "w2v.attn"); !v.empty() && (s->forced = faVariant(v)) < 0) {
    delete s;
    return Status::error("w2v.attn: unknown variant '" + v + "'");
  }
  *state = s;
  return Status::ok();
}
void destroyFa(void* s) { delete static_cast<FaState*>(s); }
// per shape, from the W2V.11 attention races (ab_gpu_time mha ARMS, 14:05-14:56): fa2 (hoisted addresses + peeled
// tail) with 8 simdgroups sharing a 32-key tile from 10 s (mha 10 / 20 / 30 s 0.60 / 0.99 / 0.95), the first kernel
// with K transposed at 5 s (0.75), fa2 K transposed at 1 s (all variants ~0.42-0.45 there)
int faPick(int64_t t) { return faVariant(t < 384 ? "s8_k32_t1" : "s4_k16_t1"); }

void runFlashAttn(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], d = a.ints[3], heads = a.ints[4];
  if (heads * 64 != d) {
    ctx.error = "w2v_flash_attn_gpu: head_dim must be 64";
    return;
  }
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const auto& st = *static_cast<const FaState*>(a.state);
  const FaVariant& v = kFaVariants[st.forced >= 0 ? st.forced : faPick(t)];
  const struct {
    uint32_t t, d;
    float qscale;
  } p{u32(t), u32(d), 1.4426950408889634f / 8.0f};
  g.beginDispatch();
  bindArg(g, 0, a, 0);
  bindArg(g, 1, a, 1);
  g.bindParams(2, &p, sizeof p);
  g.dispatchThreadgroups(st.pso[&v - kFaVariants], uint64_t((t + v.bq - 1) / v.bq), uint64_t(heads), 1,
                         uint64_t(v.threads), 1, 1);
  g.addWork(4.0 * double(t) * double(t) * double(d));
}

// w2v_ctc_head_mma: ptrs h, w, b, logits, logp. ints h(T, K) 0-1, w(K, 32) 2-3, b(32) 4, logits, logp.
void runCtcHeadMma(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[0], k = a.ints[1], v = a.ints[3];
  if (v != 32 || k % 32 != 0) {
    ctx.error = "w2v_ctc_head_mma_f32_gpu: 32 classes, K a multiple of 32";
    return;
  }
  if (t == 0) return;
  GpuContext& g = *ctx.gpu;
  const uint32_t p[2] = {u32(t), u32(k)};
  g.beginDispatch();
  for (uint32_t i = 0; i < 5; ++i) bindArg(g, i, a, i);
  g.bindParams(5, p, sizeof p);
  g.dispatchThreadgroups(psoOf(a), uint64_t((t + 7) / 8), 1, 1, 128, 1, 1);
  g.addWork(2.0 * double(t) * double(k) * 32.0);
}

// w2v_ln_rows: ptrs x, g, b, y. ints x(R, C 768 / 512) 0-1, g 2, b 3, y 4-5; floats eps. One simdgroup per row
// (lk_w2v_ln_rows_768 / _512); runtime setting w2v.ln_simd = 0 runs the generic 256-thread row kernel instead (races).
struct LnState {
  MTL::ComputePipelineState *simd, *simd512, *generic;
  bool useSimd;
};
Status prepareLn(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new LnState{pc.gpu->pipeline("lk_w2v_ln_rows_768"), pc.gpu->pipeline("lk_w2v_ln_rows_512"),
                        pc.gpu->pipeline("lk_layernorm_rows"),
                        kernelSetting(pc, "w2v.ln_simd", "1") != "0"};
  if (!s->simd || !s->simd512 || !s->generic) {
    delete s;
    return Status::error("missing GPU kernel function lk_w2v_ln_rows_768 / lk_layernorm_rows");
  }
  *state = s;
  return Status::ok();
}
void destroyLn(void* s) { delete static_cast<LnState*>(s); }
void runLnRows(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t rows = a.ints[0], c = a.ints[1];
  if (c != 768 && c != 512) {
    ctx.error = "w2v_ln_rows_f32_gpu: C must be 768 or 512";
    return;
  }
  if (rows == 0) return;
  GpuContext& g = *ctx.gpu;
  const auto& st = *static_cast<const LnState*>(a.state);
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  if (st.useSimd) {
    const struct {
      uint32_t rows;
      float eps;
    } p{u32(rows), static_cast<float>(a.floats[0])};
    g.bindParams(4, &p, sizeof p);
    g.dispatchThreadgroups(c == 768 ? st.simd : st.simd512, uint64_t((rows + 3) / 4), 1, 1, 128, 1, 1);
  } else {
    const struct {
      uint32_t rows, cols;
      float eps;
    } p{u32(rows), u32(c), static_cast<float>(a.floats[0])};
    g.bindParams(4, &p, sizeof p);
    g.dispatchThreadgroups(st.generic, uint64_t(rows), 1, 1, 256, 1, 1);
  }
}

// the positional conv's split-K count (both pos ops must agree; partials are allocated for 4). Race 14:20 (pos,
// 1-30 s): 4 splits best or tied at every shape (1 s 1.07 -> 0.39 vs 1 split), so 4 always; runtime setting
// w2v.pos_splits forces 1 / 2 / 4.
int posSplits(int64_t t, int forced) {
  (void)t;
  return forced > 0 ? forced : 4;
}
struct PosState {
  MTL::ComputePipelineState* pso;
  int splits;
};
template <const char* Fn>
Status preparePos(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new PosState{pc.gpu->pipeline(Fn), std::atoi(kernelSetting(pc, "w2v.pos_splits", "0").c_str())};
  if (!s->pso || (s->splits != 0 && s->splits != 1 && s->splits != 2 && s->splits != 4)) {
    delete s;
    return Status::error(std::string("w2v pos: missing ") + Fn + " or w2v.pos_splits not 1 / 2 / 4");
  }
  *state = s;
  return Status::ok();
}
void destroyPos(void* s) { delete static_cast<PosState*>(s); }

// w2v_pos_partial: ptrs xg, v, scale, P. ints xg(G, Tp, cg) 0-2, v(G, k cg, cg) 3-5, scale(k) 6, P(4, T, C) 7-9.
void runPosPartial(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t groups = a.ints[0], tp = a.ints[1], cg = a.ints[2], k = a.ints[6], t = a.ints[8], c = a.ints[9];
  if (cg != 48 || k % 4 != 0) {
    ctx.error = "w2v_pos_partial_f32_gpu: cg must be 48, k a multiple of 4";
    return;
  }
  if (t <= 0) return;
  const auto& st = *static_cast<const PosState*>(a.state);
  const int sp = posSplits(t, st.splits), tm = int((t + 31) / 32);
  const struct {
    int M, lda, ldd, tiles_m, taps;
    uint32_t a_stride, b_stride, p_stride, splits;
  } p{int(t), int(cg), int(c), tm, int(k / sp), u32(tp * cg), u32(k * cg * cg), u32(t * c), u32(sp)};
  GpuContext& g = *ctx.gpu;
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bindParams(4, &p, sizeof p);
  g.dispatchThreadgroups(st.pso, 1, uint64_t(tm), uint64_t(groups * sp), 128, 1, 1);
  g.addWork(2.0 * double(t) * double(c) * double(k * cg));
}

// w2v_pos_reduce_ln: ptrs P, bias, h, g, b, y. ints P(4, T, C) 0-2, bias 3, h(T, C) 4-5, g 6, b 7, y 8-9; floats eps.
void runPosReduceLn(ExecCtx& ctx, const KernelArgs& a) {
  const int64_t t = a.ints[1], c = a.ints[2];
  if (c != 768) {
    ctx.error = "w2v_pos_reduce_ln_f32_gpu: C must be 768";
    return;
  }
  if (t <= 0) return;
  const auto& st = *static_cast<const PosState*>(a.state);
  const struct {
    uint32_t rows, splits, p_stride;
    float eps;
  } p{u32(t), u32(posSplits(t, st.splits)), u32(t * c), static_cast<float>(a.floats[0])};
  GpuContext& g = *ctx.gpu;
  g.beginDispatch();
  for (uint32_t i = 0; i < 6; ++i) bindArg(g, i, a, i);
  g.bindParams(6, &p, sizeof p);
  g.dispatchThreadgroups(st.pso, uint64_t((t + 3) / 4), 1, 1, 128, 1, 1);
}

constexpr char kNormalize[] = "lk_w2v_normalize";
constexpr char kGemm[] = "lk_w2v_gemm_bias";
constexpr char kLayerNorm[] = "lk_w2v_layernorm";
constexpr char kGelu[] = "lk_w2v_gelu_f32";
constexpr char kAttention[] = "lk_w2v_attention";
constexpr char kConv[] = "lk_w2v_conv1d";
constexpr char kGroupNormTime[] = "lk_w2v_groupnorm_time";
constexpr char kCtcHead[] = "lk_w2v_ctc_head";
constexpr char kGnMerge[] = "lk_w2v_gn_merge";
constexpr char kGnGelu[] = "lk_w2v_gn_gelu";
constexpr char kGroupPad[] = "lk_w2v_group_pad";
constexpr char kCtcHeadMma[] = "lk_w2v_ctc_head_mma";
constexpr char kPosPartial[] = "lk_w2v_pos_partial_32x48";
constexpr char kPosReduceLn[] = "lk_w2v_pos_reduce_ln";

}  // namespace

void registerGpuWav2vec2Kernels() {
  registerKernel({"w2v_normalize_f32_gpu", Device::Gpu, preparePso<kNormalize>, runNormalize, destroyPso});
  registerKernel({"w2v_normalize_mt_f32_gpu", Device::Gpu, prepareNormMt, runNormalizeMt, destroyNormMt});
  registerKernel({"w2v_conv1d_f32_gpu", Device::Gpu, preparePso<kConv>, runConv, destroyPso});
  registerKernel({"w2v_layernorm_f32_gpu", Device::Gpu, preparePso<kLayerNorm>, runLayerNorm, destroyPso});
  registerKernel({"w2v_gelu_f32_gpu", Device::Gpu, preparePso<kGelu>, runGelu, destroyPso});
  registerKernel({"w2v_groupnorm_time_f32_gpu", Device::Gpu, preparePso<kGroupNormTime>, runGroupNormTime, destroyPso});
  registerKernel({"w2v_gemm_bias_f32_gpu", Device::Gpu, preparePso<kGemm>, runGemm, destroyPso});
  registerKernel({"w2v_attention_f32_gpu", Device::Gpu, preparePso<kAttention>, runAttention, destroyPso});
  registerKernel({"w2v_ctc_head_f32_gpu", Device::Gpu, preparePso<kCtcHead>, runCtcHead, destroyPso});
  registerKernel({"w2v_conv0_stats_f32_gpu", Device::Gpu, prepareConv0Stats, runConv0Stats, destroyConv0Stats});
  registerKernel({"w2v_gn_affine_f32_gpu", Device::Gpu, preparePso<kGnMerge>, runGnMerge, destroyPso});
  registerKernel({"w2v_gn_gelu_f32_gpu", Device::Gpu, preparePso<kGnGelu>, runGnGelu, destroyPso});
  registerKernel({"w2v_conv_gemm_f32_gpu", Device::Gpu, prepareW2vGemm, runConvGemm, destroyW2vGemm});
  registerKernel({"w2v_gemm_f32_gpu", Device::Gpu, prepareW2vGemm, runW2vGemm, destroyW2vGemm});
  registerKernel({"w2v_gemm_f16o_gpu", Device::Gpu, prepareW2vGemmF16o, runW2vGemm, destroyW2vGemm});
  registerKernel({"w2v_gemm_res_f32_gpu", Device::Gpu, prepareW2vGemm, runW2vGemm, destroyW2vGemm});
  registerKernel({"w2v_group_pad_f32_gpu", Device::Gpu, preparePso<kGroupPad>, runGroupPad, destroyPso});
  registerKernel({"w2v_ctc_head_mma_f32_gpu", Device::Gpu, preparePso<kCtcHeadMma>, runCtcHeadMma, destroyPso});
  registerKernel({"w2v_ln_rows_f32_gpu", Device::Gpu, prepareLn, runLnRows, destroyLn});
  registerKernel({"w2v_pos_partial_f32_gpu", Device::Gpu, preparePos<kPosPartial>, runPosPartial, destroyPos});
  registerKernel({"w2v_pos_reduce_ln_f32_gpu", Device::Gpu, preparePos<kPosReduceLn>, runPosReduceLn, destroyPos});
  registerKernel({"w2v_flash_attn_gpu", Device::Gpu, prepareFa, runFlashAttn, destroyFa});
}

}  // namespace lk::rt
