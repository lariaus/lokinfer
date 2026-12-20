// wav2vec2 basic GPU kernels (the wav2vec2-base-960h CTC port, docs/impl-notes/wav2vec2-port-plan.md W2V.7): one kernel
// per reference step, no fusion. Weights f16, every activation f32 (float math): one frame of real speech is chaotic
// enough that f16 activations anywhere (even the conv stack's) blow its logits up by > 1
// (docs/impl-notes/wav2vec2-port-plan.md "Correctness"). Time-major
// [T, C] (a conv's output row t = frame t). Host side: kernels/gpu/wav2vec2_gpu.cpp; Python ops:
// python/lokinfer/ops/f16_gpu.py ("wav2vec2" section).
#include <metal_stdlib>
using namespace metal;

#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// One threadgroup's sum (any thread count up to 1024): simd sums, then the simdgroup partials in order.
inline float lk_w2v_tgsum(float s, threadgroup float* sh, uint sg, uint lane, uint nthreads) {
  s = simd_sum(s);
  if (lane == 0) sh[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  for (uint k = 0; k < (nthreads + 31) / 32; ++k) t += sh[k];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}

// ---- the processor's normalization: y = (x - mean) / sqrt(var + 1e-7), population variance, f32 -------------------
// One threadgroup (basic): pass 1 the sum, pass 2 the sum of squared deviations (two-pass, like numpy's x.var()).
struct LkW2vNormParams {
  uint n;
  float eps;
};
kernel void lk_w2v_normalize(const device float* x [[buffer(0)]], device float* y [[buffer(1)]],
                             constant LkW2vNormParams& p [[buffer(2)]], uint lid [[thread_position_in_threadgroup]],
                             uint nthreads [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sh[32];
  float s = 0.0f;
  for (uint i = lid; i < p.n; i += nthreads) s += x[i];
  const float mean = lk_w2v_tgsum(s, sh, sg, lane, nthreads) / float(p.n);
  float q = 0.0f;
  for (uint i = lid; i < p.n; i += nthreads) {
    const float d = x[i] - mean;
    q = fma(d, d, q);
  }
  const float var = lk_w2v_tgsum(q, sh, sg, lane, nthreads) / float(p.n);
  const float den = sqrt(var + p.eps);
  for (uint i = lid; i < p.n; i += nthreads) y[i] = (x[i] - mean) / den;
}

// ---- 1-D convolution, time-major: x f32[L, Ci], w[Co, Ci / groups, K] (PyTorch layout), b[Co] ->
// out f32[Lo, Co], out[t, o] = b[o] + sum_{c, k} w[o, c, k] x[t s + k - pad, g Cg + c] (zero outside [0, L)),
// Lo = (L + 2 pad - K) / s + 1 - trim (trim: SamePad's dropped last frame). One thread per output, f32 accumulation.
struct LkW2vConvParams {
  uint l, ci, co, k, stride, pad, groups, lo;
};
kernel void lk_w2v_conv1d(const device float* x [[buffer(0)]], const device half* w [[buffer(1)]],
                          const device half* b [[buffer(2)]], device float* out [[buffer(3)]],
                          constant LkW2vConvParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint o = gid.x, t = gid.y;
  if (o >= p.co || t >= p.lo) return;
  const uint cg = p.ci / p.groups, og = p.co / p.groups, g = o / og;
  float acc = 0.0f;
  for (uint c = 0; c < cg; ++c) {
    const device half* wr = w + (size_t(o) * cg + c) * p.k;
    for (uint k = 0; k < p.k; ++k) {
      const int src = int(t * p.stride + k) - int(p.pad);
      if (src < 0 || src >= int(p.l)) continue;
      acc = fma(float(wr[k]), x[size_t(src) * p.ci + g * cg + c], acc);
    }
  }
  out[size_t(t) * p.co + o] = acc + float(b[o]);
}

// ---- GroupNorm with one group per channel (the first conv layer's): per channel c, mean / population variance over
// the T rows of x f32[T, C], y = (x - mean) / sqrt(var + eps) * g[c] + b[c]. One threadgroup per channel, two passes.
struct LkW2vGnParams {
  uint t, c;
  float eps;
};
kernel void lk_w2v_groupnorm_time(const device float* x [[buffer(0)]], const device half* g [[buffer(1)]],
                                  const device half* b [[buffer(2)]], device float* y [[buffer(3)]],
                                  constant LkW2vGnParams& p [[buffer(4)]], uint ch [[threadgroup_position_in_grid]],
                                  uint lid [[thread_position_in_threadgroup]],
                                  uint nthreads [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sh[32];
  float s = 0.0f;
  for (uint t = lid; t < p.t; t += nthreads) s += x[size_t(t) * p.c + ch];
  const float mean = lk_w2v_tgsum(s, sh, sg, lane, nthreads) / float(p.t);
  float q = 0.0f;
  for (uint t = lid; t < p.t; t += nthreads) {
    const float d = x[size_t(t) * p.c + ch] - mean;
    q = fma(d, d, q);
  }
  const float var = lk_w2v_tgsum(q, sh, sg, lane, nthreads) / float(p.t);
  const float r = 1.0f / sqrt(var + p.eps), gg = float(g[ch]), bb = float(b[ch]);
  for (uint t = lid; t < p.t; t += nthreads) {
    const size_t i = size_t(t) * p.c + ch;
    y[i] = (x[i] - mean) * r * gg + bb;
  }
}

// ---- CTC head: logits[t, v] = b[v] + sum_k h[t, k] w[k, v] (f32 out, no rounding to half), log_probs = log_softmax
// over the V (<= 32) logits of the row. One simdgroup per row, lane v owns logit v.
struct LkW2vHeadParams {
  uint t, k, v;
};
kernel void lk_w2v_ctc_head(const device float* h [[buffer(0)]], const device half* w [[buffer(1)]],
                            const device half* b [[buffer(2)]], device float* logits [[buffer(3)]],
                            device float* logp [[buffer(4)]], constant LkW2vHeadParams& p [[buffer(5)]],
                            uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.t) return;
  const bool on = lane < p.v;
  float acc = 0.0f;
  if (on) {
    const device float* hr = h + size_t(row) * p.k;
    for (uint k = 0; k < p.k; ++k) acc = fma(hr[k], float(w[size_t(k) * p.v + lane]), acc);
    acc += float(b[lane]);
  }
  const float m = simd_max(on ? acc : -INFINITY);
  const float e = on ? exp(acc - m) : 0.0f;
  const float lse = m + log(simd_sum(e));
  if (on) {
    logits[size_t(row) * p.v + lane] = acc;
    logp[size_t(row) * p.v + lane] = acc - lse;
  }
}

// ---- GEMM + bias: out[m, n] = b[n] + sum_k x[m, k] w[k, n], x f32[M, K], w f16[K, N], b f16[N]. One thread per output, f32 accumulation in k order.
struct LkW2vGemmParams {
  uint m, k, n;
};
kernel void lk_w2v_gemm_bias(const device float* x [[buffer(0)]], const device half* w [[buffer(1)]],
                             const device half* b [[buffer(2)]], device float* out [[buffer(3)]],
                             constant LkW2vGemmParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint j = gid.x, i = gid.y;
  if (j >= p.n || i >= p.m) return;
  float acc = 0.0f;
  const device float* xr = x + size_t(i) * p.k;
  for (uint k = 0; k < p.k; ++k) acc = fma(xr[k], float(w[size_t(k) * p.n + j]), acc);
  out[size_t(i) * p.n + j] = acc + float(b[j]);
}

// ---- LayerNorm over the last axis: x f32[T, C], g, b f16[C]; per row the mean and population
// variance (two passes, f32), y = (x - mean) / sqrt(var + eps) * g + b. One threadgroup (256 threads) per row.
struct LkW2vLnParams {
  uint t, c;
  float eps;
};
kernel void lk_w2v_layernorm(const device float* x [[buffer(0)]], const device half* g [[buffer(1)]],
                             const device half* b [[buffer(2)]], device float* y [[buffer(3)]],
                             constant LkW2vLnParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                             uint lid [[thread_position_in_threadgroup]], uint nthreads [[threads_per_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sh[32];
  const device float* xr = x + size_t(row) * p.c;
  float s = 0.0f;
  for (uint c = lid; c < p.c; c += nthreads) s += xr[c];
  const float mean = lk_w2v_tgsum(s, sh, sg, lane, nthreads) / float(p.c);
  float q = 0.0f;
  for (uint c = lid; c < p.c; c += nthreads) {
    const float d = xr[c] - mean;
    q = fma(d, d, q);
  }
  const float var = lk_w2v_tgsum(q, sh, sg, lane, nthreads) / float(p.c);
  const float r = 1.0f / sqrt(var + p.eps);
  device float* yr = y + size_t(row) * p.c;
  for (uint c = lid; c < p.c; c += nthreads) yr[c] = (xr[c] - mean) * r * float(g[c]) + float(b[c]);
}

// erfc(z), relative error < 1.2e-7 for every z (a Chebyshev fit), so 1 + erf(z) = erfc(-z) keeps its relative accuracy
// in GELU's negative tail.
inline float lk_w2v_erfc(float z) {
  const float a = fabs(z);
  const float t = 1.0f / (1.0f + 0.5f * a);
  const float poly =
      -1.26551223f +
      t * (1.00002368f +
           t * (0.37409196f +
                t * (0.09678418f +
                     t * (-0.18628806f +
                          t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f))))))));
  const float r = t * exp(-a * a + poly);
  return z >= 0.0f ? r : 2.0f - r;
}

// ---- exact-erf GELU on f32: y = 0.5 x erfc(-x / sqrt 2). One thread per element.
kernel void lk_w2v_gelu_f32(const device float* x [[buffer(0)]], device float* y [[buffer(1)]],
                            constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  const float v = x[i];
  y[i] = 0.5f * v * lk_w2v_erfc(-v * 0.70710678118654752f);
}

// ---- full bidirectional attention, all f32: q, k, v [T, C], heads x hd (C = heads hd), scale 1 / sqrt(hd);
// out[t, h] = softmax_j(q_t . k_j * scale) v_j over ALL T rows -> f32[T, C]. One thread per (row, head): an online
// softmax over the keys in order. (wav2vec2-base's last layer has scores up to ~1.9e4: f16 q / k would move the
// softmax by percents.)
struct LkW2vAttnParams {
  uint t, heads, hd;
  float scale;
  uint row0;  // first query row of this dispatch (the host splits long passes: GPU watchdog)
};
kernel void lk_w2v_attention(const device float* q [[buffer(0)]], const device float* k [[buffer(1)]],
                             const device float* v [[buffer(2)]], device float* out [[buffer(3)]],
                             constant LkW2vAttnParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint t = gid.x + p.row0, h = gid.y;
  if (t >= p.t || h >= p.heads) return;
  const uint c = p.heads * p.hd, off = h * p.hd;
  const device float* qr = q + size_t(t) * c + off;
  float m = -INFINITY, l = 0.0f;
  float acc[128];
  for (uint d = 0; d < p.hd; ++d) acc[d] = 0.0f;
  for (uint j = 0; j < p.t; ++j) {
    const device float* kr = k + size_t(j) * c + off;
    float s = 0.0f;
    for (uint d = 0; d < p.hd; ++d) s = fma(qr[d], kr[d], s);
    s *= p.scale;
    const float mn = max(m, s), corr = exp(m - mn), e = exp(s - mn);
    l = l * corr + e;
    const device float* vr = v + size_t(j) * c + off;
    for (uint d = 0; d < p.hd; ++d) acc[d] = fma(e, vr[d], acc[d] * corr);
    m = mn;
  }
  device float* o = out + size_t(t) * c + off;
  for (uint d = 0; d < p.hd; ++d) o[d] = acc[d] / l;
}
