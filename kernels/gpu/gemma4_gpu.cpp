// Gemma 4 basic GPU kernels: dispatch of kernels/gpu/gemma4_basic.metal (the 31B QAT Q4_0 GGUF port,
// docs/impl-notes/gemma4-31b-port-plan.md G4.7). Python ops: python/lokinfer/ops/f16_gpu.py ("Gemma 4" section).
// KernelArgs.ints: the operands' dims in order (inputs, outputs, scratch), then the int attributes in name order.
#include <Metal/Metal.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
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
  if (a.numInts > 15 && a.ints[15] && t == 1) return;  // skip_t1: attention_qkv_g4_dec does this row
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
  const uint32_t slots = u32(qh + 2 * kvh);  // q heads, k heads, v heads (k_eq_v: v from the k head)
  g.dispatchThreadgroups(psoOf(a), u32(t), (slots + 7) / 8, 1, 256, 1, 1);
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
constexpr G4DecVar kG4DecVar[3][kG4DecVars] = {
    {{"lk_g4_attn_decode_hd256_g2_ks1_u4", 2}, {"lk_g4_attn_decode_hd256_g2_ks2_u4", 4},
     {"lk_g4_attn_decode_hd256_g2_ks4_u4", 8}, {"lk_g4_attn_decode_hd256_g2_ks4_u8", 8},
     {"lk_g4_attn_decode_hd256_g2_ks1_u4_gs2", 1}, {"lk_g4_attn_decode_hd256_g2_ks2_u4_gs2", 2},
     {"lk_g4_attn_decode_hd256_g2_ks4_u4_gs2", 4}},
    {{"lk_g4_attn_decode_hd512_g8_ks1_u4", 8}, {"lk_g4_attn_decode_hd512_g8_ks1_u2", 8},
     {"lk_g4_attn_decode_hd512_g8_ks1_u8", 8}, {"lk_g4_attn_decode_hd512_g8_ks1_u4_gs2", 4},
     {"lk_g4_attn_decode_hd512_g8_ks1_u2_gs2", 4}, {"lk_g4_attn_decode_hd512_g8_ks1_u8_gs2", 4},
     {"lk_g4_attn_decode_hd512_g8_ks1_u2_gs4", 2}},
    // hd 256 G 6 (Qwen3.8 27B: 24 q / 4 kv heads), setting g4.dec_g6 "VAR,MIN_SPLITS,SPLIT_KEYS"
    {{"lk_g4_attn_decode_hd256_g6_ks1_u4_gs1", 6}, {"lk_g4_attn_decode_hd256_g6_ks1_u4_gs2", 3},
     {"lk_g4_attn_decode_hd256_g6_ks1_u4_gs3", 2}, {"lk_g4_attn_decode_hd256_g6_ks2_u4_gs2", 6},
     {"lk_g4_attn_decode_hd256_g6_ks2_u4_gs3", 4}, {"lk_g4_attn_decode_hd256_g6_ks2_u4_gs1", 12},
     {"lk_g4_attn_decode_hd256_g6_ks4_u4_gs3", 8}}};
// the blocked hd 512 prefill's scratch: two kv-head slots (Sd float + per (row, tile) stats), process lifetime,
// shared by every attention op (dependent dispatches never overlap): 1024 rows x 8 heads x 2048 keys fit
constexpr size_t kG4BqSlotBytes = size_t(68) << 20;  // one slot: 1024 rows x 8 heads x 2048 keys (Sd float + stats)
// slotB: bytes per slot (kG4BqSlotBytes, or more with g4.pf_bq_chunk_mb > 64: G26X 2026-12-19, a whole kv head per
// chunk at long keys)
MTL::Buffer* g4BqBuffer(PrepareCtx& pc, int slots, size_t slotB = kG4BqSlotBytes) {
  static void* mem = nullptr;
  static MTL::Buffer* buf = nullptr;
  static size_t have = 0;
  const size_t bytes = size_t(slots) * slotB;
  if (bytes > have) {  // grows to the largest size asked for (the old buffer stays alive: ops may hold it)
    if (posix_memalign(&mem, 16384, bytes) == 0) {
      std::memset(mem, 0, bytes);
      buf = pc.gpu->wrapNoCopy(mem, bytes);
      have = bytes;
    }
  }
  return buf;
}
struct G4DecState {
  MTL::ComputePipelineState* dec[3][kG4DecVars] = {};  // [hd 256 G 2 / hd 512 G 8 / hd 256 G 6][variant]
  MTL::ComputePipelineState* decQkv[3][kG4DecVars] = {};
  int64_t g6Var = 4, g6MinSplits = 15, g6SplitKeys = 0;  // g4.dec_g6  // the same variants, _qkv (one fused decode row)
  MTL::ComputePipelineState* comb[2] = {};
  MTL::ComputePipelineState* combV[2] = {};  // g4.dec_comb_vec (default 1): HD / 4 threads per head, float4 each
  MTL::ComputePipelineState* pf[2] = {};  // flash prefill hd 256 (bk g4.pf_bk256, default 32) / 512 (bk 16)
  MTL::ComputePipelineState* pf6 = nullptr;
  MTL::ComputePipelineState* pf256b32 = nullptr;  // G 2 hd 256: the bk 32 kp kernel from g4.pf_bk32_min_rows256 rows
  // g4.pf_splits256 "S,MAXTG,MINKEYS" (G26X.5 2026-12-19): the G 2 bk 16 kp flash prefill with S key splits + the
  // combine when its grid has <= MAXTG threadgroups and the last row sees >= MINKEYS keys (sliding 51@1180: 32
  // threadgroups on 38 cores; 128@0's 128 keys lose to the extra combine); "0" = off
  MTL::ComputePipelineState* pf256Spl = nullptr;
  int64_t pfSplits = 0, pfSplitMaxTgs = 0, pfSplitMinKeys = 0;
  int64_t pf256B32Min = 512;
  MTL::ComputePipelineState* pf6b32 = nullptr;  // the bk 32 kp kernel from g4.pf6_bk32_min_rows rows (0 = off)
  int64_t pf6B32Min = 512;  // hd 256 G 6 (packed rows), from g4.pf6_min_rows rows (0 = off), bk g4.pf6_bk
  int64_t pf6Min = 24, pf6Bk = 16;  // L1 2026-12-17 q38a vs MLX: 16 rows decode kernel 0.22 vs flash 0.26, 24 tie, 32 0.41 vs 0.68
  int64_t pfBk[2] = {32, 16};
  // g4.pf_blocked512 (rows, default 512; 0 = off): hd 512 linear-cache chunks of at least this many rows on the blocked path
  // (lk_g4_gqk + lk_g4_gpv, gemma4_basic.metal) when its scratch fits kG4BqBytes
  int64_t bqMin = 0;
  // g4.pf_blocked512_long "ROWS:KEYS" (default off): also the blocked path for chunks of >= ROWS rows whose keys
  // (pos + T) reach KEYS (G26X 2026-12-19: the 51-row multiturn suffix at 1231 keys, g4agq 51@1180 vs MLX flash 1.339
  // -> blocked 1.029; at 128@0 = 128 keys the flash kernel stays: 0.914 vs blocked 1.022)
  int64_t bqLongRows = 0, bqLongMinKeys = 0;
  int64_t bqSlots = 2;  // g4.pf_bq_slots: scratch slots = chunks in flight (2..4)
  // g4.pf_bq_overlap (2026-12-19): 0 = every dispatch after a barrier (the default barrier policy serialized the
  // pipeline below), 1 = P V of chunk c without a barrier (runs beside the score GEMM of chunk c + S - 1), 2 = 1 + when
  // every chunk has its own slot, all score GEMMs together, one barrier, all P V together
  int bqOverlap = 0;
  // P V kernels (g4.pf_bq_bn short, g4.pf_bq_bn_long from g4.pf_bq_long_keys keys): pso, output columns per
  // threadgroup, threads
  struct Gpv {
    MTL::ComputePipelineState* pso = nullptr;
    int64_t bn = 64, threads = 128;
  } gpvv[2];
  int64_t bqLongKeys = 1536;
  // g4.pf_bq_hm = 1: scores by lk_g4_gqk_hm (one query head x 64 positions per tile, lkm::Gemm 64x64x32 2x2)
  MTL::ComputePipelineState* gqkHm = nullptr;
  // g4.pf_bq_e16: E stored as half by lk_g4_gqk_hm_eh, read by lk_g4_gpv_h128_eh (only when the P V kernel is h128)
  MTL::ComputePipelineState *gqkHmEh = nullptr, *gpvH128 = nullptr, *gpvH128Eh = nullptr;
  // g4.pf_blocked256 (rows, default 0 = off with the kp flash kernel, else 1024; 2026-12-17): hd 256 sliding chunks of at least this many rows whose
  // keys outrun the window (pos + T > window) and whose ring rows do not wrap (pos + T <= cap) on the same blocked path
  // with the window mask + band tile skipping
  int64_t bq256Min = 0;
  MTL::ComputePipelineState* gqk256 = nullptr;
  MTL::ComputePipelineState* gpv256 = nullptr;
  size_t bqChunkB = size_t(64) << 20;  // g4.pf_bq_chunk_mb (L1 2026-12-15: 64 = one kv head per chunk, 1024 @ 1024 1.025 vs MLX; 32 1.064, 12 1.244, 6 1.336: more phases cost more than the SLC saves)
  MTL::ComputePipelineState* gqk = nullptr;
  MTL::Buffer* bqBuf = nullptr;
  size_t bqSlotB = kG4BqSlotBytes;  // bytes per scratch slot: Sd (<= bqChunkB) + its stats (1 / 32 of Sd), >= 68 MB
  int64_t minSplits[2] = {1, 15};  // g4.dec_min_splits "S256,S512"
  int64_t splitKeys[2] = {128, 0}, var[2] = {1, 0}, pfMin = 8;  // runtime settings g4.dec_split_keys / g4.dec_var / g4.pf_min_rows
  // g4.dec_full_split_keys: keys per split once a sliding layer reads its whole window (L1 2026-12-17 g4asq 1@1024 =
  // 1024 keys: 128 -> 8 splits 64.1 us, 160 60.7, 176 63.0, 208 (5 splits) 58.8, 344 59.4, 512 68.6; shorter windows
  // keep splitKeys: 208 at 256 / 384 keys +7 / +4 %)
  int64_t fullSplitKeys = 208;
  // g4.dec_mma (default 1): hd 512 one-row decode from g4.dec_mma_splits "MIN,SLO,K,SHI" keys on lk_g4_attn_dec_mma
  // (+ _qkv) with clamp(keys / K, SLO, SHI) splits (>= 8 keys each). L1 2026-12-17 g4agq vs the vector kernel (us):
  // 1@1024 50.8 vs 56.5, 1@4096 123.5 (30 splits) vs 152.8, 1@16384 423 (60) vs 531-621; 1@256 36.1 vs 36.3 (tie:
  // the vector kernel below 512 keys). Splits per context: 1024 15 best (30: 57.4), 4096 30 (15: 128.6, 60: 147.9),
  // 16384 60 (15: 462.8, 30: 447.8).
  MTL::ComputePipelineState* mma[2] = {};  // plain / qkv
  int64_t mmaMinKeys = 512, mmaSplitsLo = 15, mmaSplitKeys = 136, mmaSplitsHi = 60;
};
Status prepareG4Dec(PrepareCtx& pc, const Op&, void** state) {
  auto* s = new G4DecState;
  for (int i = 0; i < 3; ++i)
    for (int v = 0; v < kG4DecVars; ++v) {
      s->dec[i][v] = pc.gpu->pipeline(kG4DecVar[i][v].name);
      s->decQkv[i][v] = pc.gpu->pipeline(std::string(kG4DecVar[i][v].name) + "_qkv");
    }
  s->comb[0] = pc.gpu->pipeline("lk_g4_attn_combine_hd256");
  s->comb[1] = pc.gpu->pipeline("lk_g4_attn_combine_hd512");
  if (kernelSetting(pc, "g4.dec_comb_vec", "1") != "0") {
    s->combV[0] = pc.gpu->pipeline("lk_g4_attn_combine_v_hd256");
    s->combV[1] = pc.gpu->pipeline("lk_g4_attn_combine_v_hd512");
    if (!s->combV[0] || !s->combV[1]) {
      delete s;
      return Status::error("missing GPU kernel function lk_g4_attn_combine_v_hd*");
    }
  }
  {
    // "K" or "K256,K512": keys per split of the decode kernel (splits <= kG4MaxSplits)
    // 0 = no cap (the min-splits rule alone)
    const std::string sk = kernelSetting(pc, "g4.dec_split_keys", "128,0");
    const auto comma = sk.find(',');
    auto keys = [](int64_t v) { return v <= 0 ? int64_t(0) : std::max<int64_t>(8, v); };
    s->splitKeys[0] = keys(std::stoll(sk.substr(0, comma)));
    s->splitKeys[1] = comma == std::string::npos ? s->splitKeys[0] : keys(std::stoll(sk.substr(comma + 1)));
    s->fullSplitKeys = std::max<int64_t>(8, std::stoll(kernelSetting(pc, "g4.dec_full_split_keys", "208")));
    const std::string ms = kernelSetting(pc, "g4.dec_min_splits", "1,15");
    const auto c4 = ms.find(',');
    s->minSplits[0] = std::max<int64_t>(1, std::stoll(ms.substr(0, c4)));
    s->minSplits[1] = c4 == std::string::npos ? s->minSplits[0] : std::max<int64_t>(1, std::stoll(ms.substr(c4 + 1)));
    const std::string dv = kernelSetting(pc, "g4.dec_var", "1,0");
    const auto c2 = dv.find(',');
    s->var[0] = std::clamp<int64_t>(std::stoll(dv.substr(0, c2)), 0, kG4DecVars - 1);
    s->var[1] = c2 == std::string::npos ? 0 : std::clamp<int64_t>(std::stoll(dv.substr(c2 + 1)), 0, kG4DecVars - 1);
    s->pfMin = std::max<int64_t>(1, std::stoll(kernelSetting(pc, "g4.pf_min_rows", "8")));
    int64_t g6[3] = {4, 15, 0};
    if (std::sscanf(kernelSetting(pc, "g4.dec_g6", "4,15,0").c_str(), "%lld,%lld,%lld", (long long*)&g6[0],
                    (long long*)&g6[1], (long long*)&g6[2]) == 3) {
      s->g6Var = std::clamp<int64_t>(g6[0], 0, kG4DecVars - 1);
      s->g6MinSplits = std::max<int64_t>(1, g6[1]);
      s->g6SplitKeys = g6[2] <= 0 ? 0 : std::max<int64_t>(8, g6[2]);
    }
  }
  // g4.pf_bk256: keys per block of the hd 256 flash prefill (default 16 = 12.5 KB threadgroup memory = 2 threadgroups
  // per core: L1 g4as 16 / 128 / 512 / 2048 rows 0.248 / 0.952 / 0.848 / 0.595 vs MLX (bk 32 0.403 / 1.705 / 1.562 /
  // 1.128), 2026-12-15; 32 = 25 KB, 1 threadgroup per core)
  // 16: 12.5 KB = 2)
  s->pfBk[0] = kernelSetting(pc, "g4.pf_bk256", "16") == "32" ? 32 : 16;
  // g4.pf_ml256: the Qwen3.8 ML / KP fragment loads on the G 2 kernel ("0" = simdgroup_load, "1" = ml, "kp").
  // L1 2026-12-19 g4as ours us, simdgroup_load / kp bk 16 / kp bk 32: 16@0 32 / 27 / 38, 128@0 71.2 / 54.8 / -,
  // 512@0 516 / 399 / 379, 1024@0 1845 / 1400 / 1374 (MLX 110 / 73 / 596 / 2238)
  // g4.pf_bk32_min_rows256 (default 512, 0 = off): the bk 32 kp kernel from this many rows (kp + bk 16 only)
  {
    const std::string ml2 = kernelSetting(pc, "g4.pf_ml256", "kp");
    s->pf256B32Min = std::max<int64_t>(0, std::stoll(kernelSetting(pc, "g4.pf_bk32_min_rows256", "512")));
    {
      const std::string v = kernelSetting(pc, "g4.pf_splits256", "0");
      const size_t c = v.find(',');
      s->pfSplits = std::clamp<int64_t>(std::stoll(v.substr(0, c)), 0, 64);
      const auto c2 = c == std::string::npos ? c : v.find(',', c + 1);
      s->pfSplitMaxTgs = c == std::string::npos ? 64 : std::stoll(v.substr(c + 1, c2 == std::string::npos ? c2 : c2 - c - 1));
      s->pfSplitMinKeys = c2 == std::string::npos ? 512 : std::stoll(v.substr(c2 + 1));
      if (s->pfSplits > 1 && ml2 == "kp" && s->pfBk[0] == 16) s->pf256Spl = pc.gpu->pipeline("lk_g4_attn_pf_hd256_g2_bk16_kp_spl");
    }
    if (ml2 == "kp" && s->pfBk[0] == 16 && s->pf256B32Min > 0) s->pf256b32 = pc.gpu->pipeline("lk_g4_attn_pf_hd256_g2_bk32_kp");
    const std::string sfx = ml2 == "kp" ? "_kp" : ml2 == "1" ? "_ml" : "";
    s->pf[0] = pc.gpu->pipeline((s->pfBk[0] == 16 ? std::string("lk_g4_attn_pf_hd256_g2_bk16") : std::string("lk_g4_attn_pf_hd256_g2_bk32")) + sfx);
  }
  // g4.pf_bk512: keys per block of the hd 512 flash prefill (16: 24.6 KB = 1 threadgroup per core; 8: 12.3 KB = 2)
  // (L1 2026-12-15 vs MLX, flash at 16 / 128 rows: bk 8 0.192 / 0.958, bk 16 0.346 / 1.071; 512+ rows: blocked path)
  s->pf6Bk = kernelSetting(pc, "g4.pf6_bk", "16") == "32" ? 32 : 16;
  // g4.pf6_ml: K / V fragments by hand from per-lane tile pointers (bk 16 only): 1 = on, kp = + pair-interleaved K.
  // L1 2026-12-18 q38a ours / MLX at 512 / 2048 rows: simdgroup_load 0.84 / 1.32, ml 0.71 / 1.15, kp 0.70 / 1.135,
  // + no rescale when no max moved, incremental ring row, two S MMA chains: ml 0.69 / 1.12, kp 0.68 / 1.09
  const std::string mlv = kernelSetting(pc, "g4.pf6_ml", "kp");
  s->pf6 = pc.gpu->pipeline(s->pf6Bk == 32 ? (mlv == "kp" ? "lk_g4_attn_pf_hd256_g6_bk32_kp" : "lk_g4_attn_pf_hd256_g6_bk32")
                            : mlv == "kp" ? "lk_g4_attn_pf_hd256_g6_bk16_kp" : mlv == "1" ? "lk_g4_attn_pf_hd256_g6_bk16_ml" : s->pf6Bk == 16 ? "lk_g4_attn_pf_hd256_g6_bk16" : "lk_g4_attn_pf_hd256_g6_bk32");
  s->pf6Min = std::max<int64_t>(0, std::stoll(kernelSetting(pc, "g4.pf6_min_rows", "24")));
  // L1 2026-12-18 q38a bk 32 kp vs bk 16 kp (us): 512@0 590 / 596, 2048@0 7994 / 8452 (vs MLX 1.035 / 1.091),
  // 32@0 47 / 50, 64@0 77 / 73, 128@0 ~tie (noisy)
  s->pf6B32Min = std::max<int64_t>(0, std::stoll(kernelSetting(pc, "g4.pf6_bk32_min_rows", "512")));
  if (s->pf6B32Min > 0 && s->pf6Bk == 16 && mlv == "kp") s->pf6b32 = pc.gpu->pipeline("lk_g4_attn_pf_hd256_g6_bk32_kp");
  if (!s->pf6) s->pf6Min = 0;
  s->pfBk[1] = kernelSetting(pc, "g4.pf_bk512", "8") == "16" ? 16 : 8;
  s->pf[1] = pc.gpu->pipeline(s->pfBk[1] == 8 ? "lk_g4_attn_pf_hd512_g8_bk8" : "lk_g4_attn_pf_hd512_g8_bk16");
  if (kernelSetting(pc, "g4.dec_mma", "1") == "1") {
    s->mma[0] = pc.gpu->pipeline("lk_g4_attn_dec_mma_hd512");
    s->mma[1] = pc.gpu->pipeline("lk_g4_attn_dec_mma_hd512_qkv");
    if (!s->mma[0] || !s->mma[1]) s->mma[0] = s->mma[1] = nullptr;
    const std::string ms = kernelSetting(pc, "g4.dec_mma_splits", "512,15,136,60");
    int64_t v[4] = {512, 15, 136, 60};
    size_t at = 0;
    for (int i = 0; i < 4 && at != std::string::npos; ++i) {
      const auto c = ms.find(',', at);
      v[i] = std::max<int64_t>(1, std::stoll(ms.substr(at, c == std::string::npos ? c : c - at)));
      at = c == std::string::npos ? c : c + 1;
    }
    s->mmaMinKeys = std::max<int64_t>(8, v[0]);
    s->mmaSplitsLo = v[1];
    s->mmaSplitKeys = v[2];
    s->mmaSplitsHi = std::clamp<int64_t>(v[3], v[1], kG4MaxSplits);
  }
  s->bqMin = std::max<int64_t>(0, std::stoll(kernelSetting(pc, "g4.pf_blocked512", "512")));
  if (const std::string v = kernelSetting(pc, "g4.pf_blocked512_long", ""); !v.empty()) {
    const auto c = v.find(':');
    s->bqLongRows = std::max<int64_t>(0, std::stoll(v.substr(0, c)));
    s->bqLongMinKeys = c == std::string::npos ? 0 : std::stoll(v.substr(c + 1));
  }
  s->bqChunkB = size_t(std::max<int64_t>(1, std::stoll(kernelSetting(pc, "g4.pf_bq_chunk_mb", "64")))) << 20;
  s->bqSlotB = std::max(kG4BqSlotBytes, (s->bqChunkB + s->bqChunkB / 32 + (size_t(1) << 20) + 16383) / 16384 * 16384);
  if (s->bqMin > 0) {
    // g4.pf_bq_hm (default 1): scores by lk_g4_gqk_hm when one kv head fits a chunk (L1 2026-12-15 vs MLX, 512@0 /
    // 1024@0 / 1024@1024: 0.705 / 0.833 / 0.978; folded lk_g4_gqk_pf16 0.723 / 0.859 / 1.008-1.044)
    if (kernelSetting(pc, "g4.pf_bq_hm", "1") == "1") s->gqkHm = pc.gpu->pipeline("lk_g4_gqk_hm");
    if (kernelSetting(pc, "g4.pf_bq_e16", "0") == "1") {
      s->gqkHmEh = pc.gpu->pipeline("lk_g4_gqk_hm_eh");
      s->gpvH128Eh = pc.gpu->pipeline("lk_g4_gpv_h128_eh");
    }
    // g4.pf_bq_qk: the folded score kernel, pf16 (default: next K slice prefetched into registers) or bk16 (BK 16 plain:
    // 0.730 / 0.864 / 1.036; also tried and rejected: BK 32, 128-row tiles - diary)
    s->gqk = pc.gpu->pipeline(kernelSetting(pc, "g4.pf_bq_qk", "pf16") == "bk16" ? "lk_g4_gqk" : "lk_g4_gqk_pf16");
    // g4.pf_bq_bn (default 64) / g4.pf_bq_bn_long (default t256, from g4.pf_bq_long_keys = 1536 keys): P V kernel,
    // 64 = lk_g4_gpv (64 x 64), t256 = lk_g4_gpv8 (64 x 128, 256 threads) (L1 2026-12-15 vs MLX, 512@0 / 1024@0 /
    // 1024@1024: 64 0.723 / 0.859 / 1.036-1.047, t256 0.751 / 0.862 / 1.005-1.016; ten other P V designs lost: diary)
    for (int l = 0; l < 2; ++l) {
      const std::string v = kernelSetting(pc, l ? "g4.pf_bq_bn_long" : "g4.pf_bq_bn", l ? "t256" : "64");
      // h128 = lk_g4_gpv_h128 (half P on the stock half GEMM loop, 64 x 128; G26X.5 2026-12-19)
      s->gpvv[l] = v == "t256"   ? G4DecState::Gpv{pc.gpu->pipeline("lk_g4_gpv8"), 128, 256}
                   : v == "h128" ? G4DecState::Gpv{s->gpvH128 = pc.gpu->pipeline("lk_g4_gpv_h128"), 128, 256}
                                 : G4DecState::Gpv{pc.gpu->pipeline("lk_g4_gpv"), 64, 128};
    }
    s->bqLongKeys = std::stoll(kernelSetting(pc, "g4.pf_bq_long_keys", "1536"));
    s->bqSlots = std::clamp<int64_t>(std::stoll(kernelSetting(pc, "g4.pf_bq_slots", "2")), 2, 4);
    s->bqOverlap = std::clamp(std::atoi(kernelSetting(pc, "g4.pf_bq_overlap", "0").c_str()), 0, 2);
    s->bqBuf = g4BqBuffer(pc, int(s->bqSlots), s->bqSlotB);
    if (!s->gqk || !s->gpvv[0].pso || !s->gpvv[1].pso || !s->bqBuf) s->bqMin = 0;
  }
  // default 0 (off) with the kp flash kernel: L1 2026-12-19 g4as ours us, blocked / flash kp bk 32: 1024@1024 2830 /
  // 2645, 2048@0 4345 / 3884 (MLX 4460 / 8908); 1024 with the simdgroup_load flash kernel
  s->bq256Min = std::max<int64_t>(
      0, std::stoll(kernelSetting(pc, "g4.pf_blocked256", kernelSetting(pc, "g4.pf_ml256", "kp") == "kp" ? "0" : "1024")));
  if (s->bq256Min > 0) {
    s->gqk256 = pc.gpu->pipeline("lk_g4_gqk_hm_hd256_g2");
    s->gpv256 = pc.gpu->pipeline("lk_g4_gpv_hd256_g2");
    if (!s->bqBuf) s->bqBuf = g4BqBuffer(pc, int(s->bqSlots), s->bqSlotB);
    if (!s->gqk256 || !s->gpv256 || !s->bqBuf) s->bq256Min = 0;
  }
  if (!s->pf[0] || !s->pf[1]) {
    delete s;
    return Status::error("missing lk_g4_attn_pf pipelines");
  }
  for (int i = 0; i < 3; ++i)
    for (int v = 0; v < kG4DecVars; ++v)
      if (!s->dec[i][v] || !s->decQkv[i][v] || !s->comb[i == 1 ? 1 : 0]) {
        delete s;
        return Status::error("missing lk_g4_attn_decode / combine pipelines");
      }
  *state = s;
  return Status::ok();
}
void destroyG4Dec(void* s) { delete static_cast<G4DecState*>(s); }
// operand / attr positions of attention_g4_dec (q, kc, vc, pos, out, part) and attention_qkv_g4_dec (q, kc, vc, pos,
// qkv, qg, kg, inv, out, part): out / part buffers, kv_heads / q_heads / ring / window ints, scale float, qkv buffer
struct G4DecIx {
  uint32_t out, part, kvh, qh, ring, window, scale;
  int qkv;  // -1: plain op
};
static void runAttentionG4DecImpl(ExecCtx& ctx, const KernelArgs& a, const G4DecIx& ix) {
  const auto& st = *static_cast<const G4DecState*>(a.state);
  const int64_t t = a.ints[0], cap = a.ints[2], w = a.ints[3], pos = readI64(a, 3);
  const int64_t kvh = a.ints[ix.kvh], qh = a.ints[ix.qh], ring = a.ints[ix.ring], window = a.ints[ix.window];
  const int64_t hd = w / kvh;
  if (hd != 256 && hd != 512) {
    ctx.error = "attention_g4_dec_f16_gpu: head dim 256 (G 2) or 512 (G 8)";
    return;
  }
  if (qh / kvh != (hd == 256 ? 2 : 8) && !(hd == 256 && qh == 6 * kvh)) {
    ctx.error = "attention_g4_dec_f16_gpu: q_heads / kv_heads must be 2 or 6 (hd 256) or 8 (hd 512)";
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
  const bool g6 = qh == 6 * kvh;  // Qwen3.8: the decode kernel at every row count (the flash prefill assumes G | 32)
  // prefill chunks: the flash kernel (one threadgroup = 32 matrix rows = G heads x 32 / G rows of one kv head)
  const int64_t bk = st.pfBk[hi];
  // (L1 2026-12-17 g4as vs MLX, flash / blocked: 1024@1024 0.75-0.77 / 0.62, 2048@0 0.56 / 0.48; but 512@0 0.85 /
  // 1.44, 1024@0 0.79-0.81 / 0.84-0.85: only chunks whose keys outrun the window (band tiles skipped) gain)
  const bool bq256 = !hi && st.bq256Min > 0 && t >= st.bq256Min && pos + t > window && qh / kvh == 2 &&
                     (!ring || pos + t <= cap);
  const bool bqLong = st.bqLongRows > 0 && t >= st.bqLongRows && pos + t >= st.bqLongMinKeys;
  if (!g6 && ((hi && !ring && st.bqMin > 0 && (t >= st.bqMin || bqLong)) || bq256)) {
    const int64_t gg = qh / kvh, nk = pos + t, nt = (nk + 63) / 64;
    // g4.pf_bq_hm: head-major scratch rows (g * Tp + t, Tp = T rounded up to 64) when one kv head fits a chunk
    const int64_t mp = (t * gg + 63) / 64 * 64;
    const bool hm = (hi ? st.gqkHm != nullptr : true) && size_t(mp) * size_t(nt) * 256 <= st.bqChunkB;  // a whole kv head per chunk
    // row chunks of rc rows (a multiple of 64) per kv head with Sd <= g4.pf_bq_chunk_mb (default 64 MB = a whole kv head at 1024 rows x 2048 keys; smaller chunks keep Sd in the
    // 48 MB SLC but lost: more barrier phases); two scratch slots: chunk c + 1's lk_g4_gqk runs alongside chunk c's
    // lk_g4_gpv
    const size_t rowB = size_t(nt) * 64 * 4;
    const int64_t rc = std::max<int64_t>(64, std::min<int64_t>(mp, int64_t(st.bqChunkB / rowB) / 64 * 64));
    const size_t sdB = size_t(rc) * rowB, stB = size_t(rc) * nt * 8;
    const size_t stOff = (sdB + 255) / 256 * 256, slotB = (stOff + stB + 16383) / 16384 * 16384;
    if (slotB <= st.bqSlotB && (hi || (hm && rc == mp))) {
      struct {
        uint32_t t, qHeads, kvHeads, pos, nk, nt, mp;
        float scale;
        uint32_t h, mb, window;
      } p{u32(t), u32(qh), u32(kvh), u32(pos), u32(nk), u32(nt), u32(mp), static_cast<float>(a.floats[ix.scale]), 0u, 0u,
          hi ? 0u : u32(window)};
      const int64_t per = (mp + rc - 1) / rc, chunks = kvh * per;
      auto setChunk = [&](int64_t c) {
        p.h = u32(c / per);
        p.mb = u32((c % per) * rc);
        return u32((std::min<int64_t>(mp, int64_t(p.mb) + rc) - int64_t(p.mb)) / 64);
      };
      // E as half (g4.pf_bq_e16) only on the whole-head score kernel feeding the half-P P V
      const auto pvk = hi ? st.gpvv[nk >= st.bqLongKeys ? 1 : 0] : G4DecState::Gpv{st.gpv256, 64, 128};
      const bool eh = hi && hm && rc == mp && st.gqkHmEh && st.gpvH128Eh && pvk.pso == st.gpvH128;
      auto qk = [&](int64_t c) {
        const uint32_t gy = setChunk(c);
        const size_t base = size_t(c % st.bqSlots) * st.bqSlotB;
        g.beginDispatch();
        bindArg(g, 0, a, 0);
        bindArg(g, 1, a, 1);
        g.bind(2, st.bqBuf, base);
        g.bind(3, st.bqBuf, base + stOff);
        g.bindParams(4, &p, sizeof p);
        if (!hi) g.dispatchThreadgroups(st.gqk256, u32(nt), u32((t + 63) / 64), u32(gg), 128, 1, 1);
        else if (hm && rc == mp)
          g.dispatchThreadgroups(eh ? st.gqkHmEh : st.gqkHm, u32(nt), u32((t + 63) / 64), u32(gg), 128, 1, 1);
        else g.dispatchThreadgroups(st.gqk, u32(nt), gy, 1, 128, 1, 1);
      };
      auto pv = [&](int64_t c) {
        const uint32_t gy = setChunk(c);
        const size_t base = size_t(c % st.bqSlots) * st.bqSlotB;
        g.beginDispatch();
        g.bind(0, st.bqBuf, base);
        g.bind(1, st.bqBuf, base + stOff);
        bindArg(g, 2, a, 2);
        bindArg(g, 3, a, ix.out);
        g.bindParams(4, &p, sizeof p);
        g.dispatchThreadgroups(eh ? st.gpvH128Eh : pvk.pso, u32(hd / pvk.bn), gy, 1, u32(pvk.threads), 1, 1);
      };
      // S slots: the scores of chunks c + 1 .. c + S - 1 are computed while chunk c's output runs; a slot is rewritten
      // only after the barrier that follows its lk_g4_gpv
      const int64_t S = st.bqSlots;
      if (st.bqOverlap == 2 && chunks <= S) {  // one slot per chunk: no slot is reused
        for (int64_t c = 0; c < chunks; ++c) {
          if (c > 0) g.setNextBarrier(false);
          qk(c);
        }
        for (int64_t c = 0; c < chunks; ++c) {
          g.setNextBarrier(c == 0);  // after the scores; the P V dispatches are independent of each other
          pv(c);
        }
        return;
      }
      for (int64_t c = 0; c < std::min(chunks, S - 1); ++c) {
        if (c > 0 && st.bqOverlap) g.setNextBarrier(false);  // distinct slots, nothing reads them yet
        qk(c);
      }
      for (int64_t c = 0; c < chunks; ++c) {
        g.setNextBarrier(true);  // chunk c's scores written; chunk c - 1's lk_g4_gpv done with its slot
        const bool issued = c + S - 1 < chunks;
        if (issued) qk(c + S - 1);
        // its scores were complete at the barrier above; it reads slot c % S, the score GEMM writes another slot
        if (issued && st.bqOverlap) g.setNextBarrier(false);
        pv(c);
      }
      return;
    }
  }
  const bool pf6b32 = st.pf6b32 && t >= st.pf6B32Min;
  const bool pf6 = g6 && st.pf6Min > 0 && t >= st.pf6Min && (!ring || cap % (pf6b32 ? 32 : st.pf6Bk) == 0);
  const bool pf2b32 = !g6 && !hi && st.pf256b32 && t >= st.pf256B32Min && (!ring || cap % 32 == 0);
  if (pf6 || pf2b32 || (!g6 && t >= st.pfMin && (!ring || cap % bk == 0))) {
    struct {
      uint32_t t, qHeads, kvHeads, cap, window, ring;
      float scale;
      uint32_t splits;
    } p{u32(t), u32(qh), u32(kvh), u32(cap), u32(window), ring ? 1u : 0u, static_cast<float>(a.floats[ix.scale]), 1u};
    const int64_t rr = 32 / (qh / kvh);
    const int64_t tgs = pf6 ? (t * 6 + 31) / 32 : (t + rr - 1) / rr;  // G 6: 32 packed (row, head) pairs each
    const int64_t lastKeys = window > 0 ? std::min<int64_t>(pos + t, window) : pos + t;
    const bool spl = !pf6 && !pf2b32 && !hi && st.pf256Spl && tgs * kvh <= st.pfSplitMaxTgs &&
                     lastKeys >= st.pfSplitMinKeys && t * st.pfSplits <= kG4ScratchSlots;
    if (spl) {
      p.splits = u32(st.pfSplits);
      g.beginDispatch();
      for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
      bindArg(g, 4, a, ix.out);
      g.bindParams(5, &p, sizeof p);
      bindArg(g, 6, a, ix.part);
      g.dispatchThreadgroups(st.pf256Spl, u32(tgs), u32(kvh), p.splits, u32(32 * 4 * (hd / 128)), 1, 1);
      struct {
        uint32_t t, qHeads, kvHeads, cap, window, ring, splits;
        float scale;
        uint32_t r0, direct, hasV, zero;
        float eps, twoPiHi, twoPiLo;
      } pc2{u32(t), u32(qh), u32(kvh), u32(cap), u32(window), ring ? 1u : 0u, p.splits, p.scale, 0u, 0u, 0u, 0u, 0.f, 0.f, 0.f};
      g.beginDispatch();  // reads the partials: barrier
      bindArg(g, 0, a, ix.part);
      bindArg(g, 1, a, ix.out);
      g.bindParams(2, &pc2, sizeof pc2);
      g.dispatchThreadgroups(st.comb[0], u32(qh), u32(t), 1, 32, 1, 1);  // the vector merge ties here (816 threadgroups)
      return;
    }
    g.beginDispatch();
    for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
    bindArg(g, 4, a, ix.out);
    g.bindParams(5, &p, sizeof p);
    g.dispatchThreadgroups(pf6 ? (pf6b32 ? st.pf6b32 : st.pf6) : pf2b32 ? st.pf256b32 : st.pf[hi], u32(tgs), u32(kvh), 1, u32(32 * 4 * (hd / 128)), 1, 1);
    return;
  }
  // variant (ks): 256: ks 2 (4 simdgroups); 512: ks 1 (8 simdgroups = the group)
  const int gi = g6 ? 2 : hi;
  const int var = int(g6 ? st.g6Var : st.var[hi]);
  const uint32_t nsg = kG4DecVar[gi][var].nsg;
  // splits from the keys of the last row; rows per block so that rows x splits fits the partials scratch
  const int64_t nAll = window ? std::min<int64_t>(pos + t, window) : pos + t;
  // keys per split: splitKeys, lowered to reach minSplits splits on short contexts (>= 16 keys per split): L1
  // 2026-12-15 g4ag 1@128 (hd 512, 4 kv heads = 4 threadgroups at one split) 128 keys 39.9 us vs MLX 28.9, 16 keys
  // 31.8 us; 1@1024 / 4096 keep 128 (16 keys: 1.33x slower at 4096)
  // 2026-12-17 (L1 g4agq, hd 512 = 4 kv heads): 15 splits = 60 threadgroups = 2 per core at every context >= 240
  // keys (no key cap: g4.dec_split_keys "128,0"): 1@512 / 1024 / 4096 / 16384 -17 / -23 / -22 / -15..-20 % vs 128-key
  // splits; 16+ keys per split below that (129 keys: 8 splits as before)
  // few rows (t > 1, hd 512): the 2026-12-15 rule (8 splits / 128-key cap; 15 splits: 4@1024 +1 %)
  const bool rows1 = t == 1 || !hi;
  const bool mma = hi && t == 1 && st.mma[0] != nullptr && !ring && !window && pos + 1 >= st.mmaMinKeys;
  const int64_t sk0 = g6 ? st.g6SplitKeys : window && nAll >= window ? st.fullSplitKeys : rows1 ? st.splitKeys[hi] : 128;
  const int64_t sk = sk0 > 0 ? sk0 : nAll;
  const int64_t minS = std::clamp<int64_t>(nAll / 16, 1, g6 ? st.g6MinSplits : rows1 ? std::max<int64_t>(1, st.minSplits[hi]) : 8);
  const int64_t ks = std::max<int64_t>(1, std::min<int64_t>((nAll + minS - 1) / minS, sk));
  const uint32_t splits = mma ? u32(std::min<int64_t>(std::clamp<int64_t>(nAll / st.mmaSplitKeys, st.mmaSplitsLo,
                                                                         st.mmaSplitsHi), std::max<int64_t>(1, nAll / 8)))
                             : u32(std::clamp<int64_t>((nAll + ks - 1) / ks, 1, kG4MaxSplits));
  const int64_t blk = std::clamp<int64_t>(kG4ScratchSlots / splits, 1, kG4DecRows);
  for (int64_t r0 = 0; r0 < t; r0 += blk) {
    const uint32_t rows = u32(std::min<int64_t>(blk, t - r0));
    struct {
      uint32_t t, qHeads, kvHeads, cap, window, ring, splits;
      float scale;
      uint32_t r0, direct, hasV, zero;
      float eps, twoPiHi, twoPiLo;
    } p{rows, u32(qh), u32(kvh), u32(cap), u32(window), ring ? 1u : 0u, splits, static_cast<float>(a.floats[ix.scale]), u32(r0),
        splits == 1 ? 1u : 0u, 0u, 0u, 0.f, 0.f, 0.f};
    const bool fused = ix.qkv >= 0 && t == 1;  // attention_qkv_g4_dec at one row: norms + RoPE + cache row in the kernel
    if (fused) {
      const double twoPi = 2.0 * M_PI;
      p.hasV = a.ints[8] == qh * hd + 2 * kvh * hd ? 1u : 0u;  // qkv(T, C): C = Hq hd + W (+ W)
      p.eps = static_cast<float>(a.floats[0]);
      p.twoPiHi = static_cast<float>(twoPi);
      p.twoPiLo = static_cast<float>(twoPi - double(p.twoPiHi));
    }
    const uint64_t qoff = uint64_t(r0) * uint64_t(qh * hd) * 2;
    g.beginDispatch();
    if (fused) bindArg(g, 0, a, uint32_t(ix.qkv));
    else g.bind(0, static_cast<MTL::Buffer*>(a.bufs[0].mtlBuffer), a.bufs[0].offset + qoff);
    for (uint32_t i = 1; i < 4; ++i) bindArg(g, i, a, i);
    bindArg(g, 4, a, ix.part);
    g.bindParams(5, &p, sizeof p);
    g.bind(6, static_cast<MTL::Buffer*>(a.bufs[ix.out].mtlBuffer), a.bufs[ix.out].offset + qoff);
    if (fused)
      for (uint32_t i = 0; i < 3; ++i) bindArg(g, 7 + i, a, uint32_t(ix.qkv) + 1 + i);  // qg, kg, inv
    if (mma) g.dispatchThreadgroups(st.mma[fused ? 1 : 0], u32(kvh), splits, rows, u32(32 * hd / 128), 1, 1);
    else g.dispatchThreadgroups(fused ? st.decQkv[gi][var] : st.dec[gi][var], u32(kvh), splits, rows, nsg * 32, 1, 1);
    if (p.direct) {  // one split: the decode kernel wrote the output
      if (r0 + blk < t) g.setNextBarrier(true);
      continue;
    }
    g.beginDispatch();  // reads the partials: barrier
    bindArg(g, 0, a, ix.part);
    g.bind(1, static_cast<MTL::Buffer*>(a.bufs[ix.out].mtlBuffer), a.bufs[ix.out].offset + qoff);
    g.bindParams(2, &p, sizeof p);
    if (st.combV[hi]) g.dispatchThreadgroups(st.combV[hi], u32(qh), rows, 1, u32(hd / 4), 1, 1);
    else g.dispatchThreadgroups(st.comb[hi], u32(qh), rows, 1, 32, 1, 1);
    if (r0 + blk < t) g.setNextBarrier(true);  // the next block overwrites the partials
  }
}

void runAttentionG4Dec(ExecCtx& ctx, const KernelArgs& a) { runAttentionG4DecImpl(ctx, a, {4, 5, 10, 11, 12, 13, 0, -1}); }
// attention_qkv_g4_dec: ptrs q, kc, vc, pos, qkv, qg, kg, inv, out, part. ints q 0-1, kc 2-3, vc 4-5, pos 6, qkv 7-8,
// qg 9, kg 10, inv 11, out 12-13, part 14, kv_heads 15, q_heads 16, ring 17, window 18; floats eps, scale. One row:
// the fused kernel from qkv (qkv_norm_rope_kv_g4 with skip_t1 dispatched nothing); more rows: attention_g4_dec on q.
void runAttentionQkvG4Dec(ExecCtx& ctx, const KernelArgs& a) {
  runAttentionG4DecImpl(ctx, a, {8, 9, 15, 16, 17, 18, 1, 4});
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
// row kernels' threadgroup: the VEC path (half4 chunks, <= 2 per thread, 1024 threads at most) when every row
// buffer is 8-byte aligned and cols % 4 == 0, cols <= 8192; else 256 threads, scalar strided.
static uint32_t g4RowThreads(const KernelArgs& a, uint32_t cols, std::initializer_list<int> bufs, uint32_t& vec) {
  bool ok = cols % 4 == 0 && cols <= 8192;
  for (int b : bufs) ok = ok && a.bufs[b].offset % 8 == 0;
  vec = ok ? 1u : 0u;
  if (ok) return std::min<uint32_t>(1024, std::max<uint32_t>(32, (cols / 4 + 31) / 32 * 32));
  return std::min<uint32_t>(256, std::max<uint32_t>(32, (cols + 31) / 32 * 32));
}

void runRmsNormG4(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const uint32_t w = u32(a.ints[2]);
  struct {
    uint32_t rows, cols;
    float eps;
    uint32_t vec;
  } p{u32(a.ints[0] * a.ints[1] / w), w, static_cast<float>(a.floats[0]), 0u};
  if (p.rows == 0) return;
  const uint32_t threads = g4RowThreads(a, w, {0, 1, 2}, p.vec);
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
    uint32_t hasS, zero, vec;
  } p{u32(a.ints[0]), w, static_cast<float>(a.floats[0]), s, s != 1.0f ? 1u : 0u, 0u, 0u};
  if (p.rows == 0) return;
  const uint32_t threads = g4RowThreads(a, w, {0, 1, 2, 3}, p.vec);
  g.beginDispatch();
  for (uint32_t i = 0; i < 4; ++i) bindArg(g, i, a, i);
  g.bindParams(4, &p, sizeof p);
  bindArg(g, 5, a, 3);  // unread (NEXT = false)
  bindArg(g, 6, a, 3);
  g.dispatchThreadgroups(psoOf(a), p.rows, 1, 1, threads, 1, 1);
}

// postnorm_add_rms_g4: ptrs x, g, res, g2, h, y. ints x(R, C) 0-1, ...; floats eps, s. h as postnorm_add_g4, y = the
// next block's rmsnorm_g4(h, g2) (same eps).
void runPostNormAddRmsG4(ExecCtx& ctx, const KernelArgs& a) {
  GpuContext& g = *ctx.gpu;
  const uint32_t w = u32(a.ints[1]);
  const float s = static_cast<float>(a.floats[1]);
  struct {
    uint32_t rows, cols;
    float eps, s;
    uint32_t hasS, zero, vec;
  } p{u32(a.ints[0]), w, static_cast<float>(a.floats[0]), s, s != 1.0f ? 1u : 0u, 0u, 0u};
  if (p.rows == 0) return;
  const uint32_t threads = g4RowThreads(a, w, {0, 1, 2, 3, 4, 5}, p.vec);
  g.beginDispatch();
  for (uint32_t i = 0; i < 3; ++i) bindArg(g, i, a, i);
  bindArg(g, 3, a, 4);
  g.bindParams(4, &p, sizeof p);
  bindArg(g, 5, a, 3);
  bindArg(g, 6, a, 5);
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
constexpr char kPostNormRmsG4[] = "lk_g4_postnorm_add_rms";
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
  registerKernel({"attention_qkv_g4_dec_f16_gpu", Device::Gpu, prepareG4Dec, runAttentionQkvG4Dec, destroyG4Dec});
  registerKernel({"postnorm_add_g4_f16_gpu", Device::Gpu, preparePso<kPostNormG4>, runPostNormAddG4, destroyPso});
  registerKernel({"postnorm_add_rms_g4_f16_gpu", Device::Gpu, preparePso<kPostNormRmsG4>, runPostNormAddRmsG4, destroyPso});
  registerKernel({"qkv_norm_rope_kv_g4_f16_gpu", Device::Gpu, preparePso<kQkvRopeG4>, runQkvNormRopeKvG4, destroyPso});
  registerKernel({"embedding_q40_scaled_f16_gpu", Device::Gpu, preparePso<kEmbQ40>, runEmbeddingQ40, destroyPso});
  registerKernel({"gelu_tanh_mul_f16_gpu", Device::Gpu, preparePso<kGeluTanhMul>, runGeluTanhMul, destroyPso});
  registerKernel({"scale_f16_gpu", Device::Gpu, preparePso<kScale>, runUnaryS, destroyPso});
  registerKernel({"softcap_f32_gpu", Device::Gpu, preparePso<kSoftcap>, runUnaryS, destroyPso});
  registerKernel({"rmsnorm_g4_f16_gpu", Device::Gpu, preparePso<kRmsNormG4>, runRmsNormG4, destroyPso});
  registerKernel({"attention_g4_f16_gpu", Device::Gpu, preparePso<kAttentionG4>, runAttentionG4, destroyPso});
}

}  // namespace lk::rt
